"""Re-evaluate best checkpoints to add missing query metrics to best_result.json."""
import argparse
import glob
import json
import os
import sys

import pandas as pd
import torch as T

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.pag import PAGPipeline
from src.pag.data import binary_table_probability_table, compute_query_bounds


QUERY_METRIC_KEYS = [
    'val_exact_query_prob', 'val_sampled_query_prob',
    'val_sampled_query_max', 'val_sampled_query_min',
    'val_exact_table_query_max', 'val_exact_table_query_min',
    'val_gt_query_max', 'val_gt_query_min',
]


def _records_to_df(records):
    return pd.DataFrame(records)


def _load_pipeline_from_checkpoint(hyperparams, train_data, val_data,
                                   variable_names, gt_prob_table,
                                   ckpt_path, device):
    """Create a PAGPipeline and load checkpoint weights."""
    model = PAGPipeline(
        train_data=train_data,
        val_data=val_data,
        variable_names=variable_names,
        ground_truth_prob_table=gt_prob_table,
        hyperparams=hyperparams,
    )
    state = T.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state['state_dict'])
    model.eval()
    model = model.to(device)
    return model


def _evaluate_query_metrics(pipeline, device):
    """Run query evaluation methods and return a dict of metrics."""
    pipeline.eval()
    results = {}

    with T.no_grad():
        exact_query_prob = pipeline._eval_model_query_prob()
        if exact_query_prob is not None:
            results['val_exact_query_prob'] = exact_query_prob

        sampled_query_prob = pipeline._sample_interventional_query_prob()
        if sampled_query_prob is not None:
            results['val_sampled_query_prob'] = sampled_query_prob

        sampled_table = None
        try:
            sampled = pipeline.model.sample_chain(
                sample_count=pipeline.validation_sample_count,
                depth=pipeline.validation_depth,
                device=device,
            )
            sampled_table = binary_table_probability_table(sampled, pipeline.variable_names)
        except Exception as e:
            print("  Warning: could not sample chain: {}".format(e))

        exact_table = None
        if pipeline.validation_exact_mc_samples > 0:
            try:
                exact_table, exact_total_mass = pipeline._exact_probability_table()
                results['val_exact_total_mass'] = exact_total_mass
            except Exception as e:
                print("  Warning: could not compute exact table: {}".format(e))

        direction = pipeline.query_direction
        bk = 'upper' if direction == 'maximize' else 'lower'
        blabel = 'max' if bk == 'upper' else 'min'

        if sampled_table is not None:
            sampled_bounds = pipeline._compute_query_bounds_from_table(sampled_table)
            if sampled_bounds is not None:
                results['val_sampled_query_{}'.format(blabel)] = sampled_bounds[bk]

        if exact_table is not None:
            exact_bounds = pipeline._compute_query_bounds_from_table(exact_table)
            if exact_bounds is not None:
                results['val_exact_table_query_{}'.format(blabel)] = exact_bounds[bk]

        if pipeline.query_bounds is not None:
            results['val_gt_query_{}'.format(blabel)] = pipeline.query_bounds[bk]

    return results


def reeval_sub_dir(sub_dir, data_info, device, force=False):
    """Re-evaluate a single direction sub-directory."""
    best_result_path = os.path.join(sub_dir, 'best_result.json')
    hyperparams_path = os.path.join(sub_dir, 'hyperparams.json')
    ckpt_path = os.path.join(sub_dir, 'checkpoints', 'best-post-freeze-exact.ckpt')
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(sub_dir, 'checkpoints', 'best.ckpt')
        print("  Warning: no best-post-freeze-exact.ckpt, falling back to best.ckpt")

    if not os.path.exists(best_result_path):
        print("  Skipping {} (no best_result.json)".format(sub_dir))
        return None
    if not os.path.exists(ckpt_path):
        print("  Skipping {} (no checkpoint)".format(sub_dir))
        return None
    if not os.path.exists(hyperparams_path):
        print("  Skipping {} (no hyperparams.json)".format(sub_dir))
        return None

    with open(best_result_path) as f:
        best_result = json.load(f)

    has_query_metrics = best_result.get('val_exact_query_prob') is not None
    if has_query_metrics and not force:
        print("  Skipping {} (already has query metrics)".format(sub_dir))
        return best_result

    with open(hyperparams_path) as f:
        hyperparams = json.load(f)

    for key in ('query-do-values', 'query-target-values'):
        if key in hyperparams and hyperparams[key] is not None:
            hyperparams[key] = {int(k): v for k, v in hyperparams[key].items()}

    print("  Re-evaluating {} (ckpt: {})...".format(sub_dir, os.path.basename(ckpt_path)))

    train_data = data_info['train_data']
    val_data = data_info['val_data']
    variable_names = data_info['columns']
    gt_prob_table = binary_table_probability_table(data_info['data'], variable_names)

    pipeline = _load_pipeline_from_checkpoint(
        hyperparams, train_data, val_data, variable_names,
        gt_prob_table, ckpt_path, device,
    )

    metrics = _evaluate_query_metrics(pipeline, device)
    print("    Computed metrics: {}".format(
        {k: "{:.6f}".format(v) for k, v in metrics.items()}))

    for key in QUERY_METRIC_KEYS:
        if key in metrics:
            best_result[key] = metrics[key]

    with open(best_result_path, 'w') as f:
        json.dump(best_result, f, indent=2)
    print("    Updated {}".format(best_result_path))

    del pipeline
    T.cuda.empty_cache()

    return best_result


def reeval_trial_dir(trial_dir, device, force=False):
    """Re-evaluate all directions in a trial/rerun directory."""
    data_path = os.path.join(trial_dir, 'data.pt')
    if not os.path.exists(data_path):
        print("  Skipping {} (no data.pt)".format(trial_dir))
        return

    data_info = T.load(data_path, map_location='cpu')

    sub_dirs = []
    for d in ['maximize', 'minimize']:
        sd = os.path.join(trial_dir, d)
        if os.path.isdir(sd):
            sub_dirs.append(sd)

    if not sub_dirs:
        if os.path.exists(os.path.join(trial_dir, 'best_result.json')):
            sub_dirs = [trial_dir]

    if not sub_dirs:
        return

    all_best = {}
    has_both = (os.path.isdir(os.path.join(trial_dir, 'maximize'))
                and os.path.isdir(os.path.join(trial_dir, 'minimize')))

    for sd in sub_dirs:
        best_result = reeval_sub_dir(sd, data_info, device, force=force)
        if best_result is None:
            continue

        if has_both:
            direction_name = os.path.basename(sd)
            prefix = 'max' if direction_name == 'maximize' else 'min'
            for k, v in best_result.items():
                all_best['{}_{}'.format(prefix, k)] = v
        else:
            all_best = best_result

    if all_best:
        top_best_path = os.path.join(trial_dir, 'best_result.json')
        with open(top_best_path, 'w') as f:
            json.dump(all_best, f, indent=2)
        print("  Updated top-level {}".format(top_best_path))


def main():
    parser = argparse.ArgumentParser(description="Re-evaluate best checkpoints to add query metrics")
    parser.add_argument('--exp', nargs='+', help="experiment directories to process (e.g. out/pag_lqmax0.1_lqmin0.1_lc1.0)")
    parser.add_argument('--gpu', type=int, default=0, help="GPU to use")
    parser.add_argument('--force', action='store_true', help="re-evaluate even if query metrics exist")
    args = parser.parse_args()

    device = T.device('cuda:{}'.format(args.gpu) if T.cuda.is_available() and args.gpu >= 0 else 'cpu')
    print("Using device: {}".format(device))

    if args.exp:
        exp_dirs = args.exp
    else:
        exp_dirs = sorted(glob.glob('out/pag_lqmax*'))

    for exp_dir in exp_dirs:
        print("Processing experiment: {}".format(exp_dir))
        trial_dirs = sorted(glob.glob(os.path.join(exp_dir, 'chain', 'trial=*', '*')))
        if not trial_dirs:
            trial_dirs = sorted(glob.glob(os.path.join(exp_dir, '*', 'trial=*', '*')))
        for trial_dir in trial_dirs:
            print(" Trial dir: {}".format(trial_dir))
            reeval_trial_dir(trial_dir, device, force=args.force)

    print("\nDone.")


if __name__ == '__main__':
    main()
