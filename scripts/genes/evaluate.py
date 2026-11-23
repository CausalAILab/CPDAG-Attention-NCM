#!/usr/bin/env python
"""Evaluate a colour-MNIST genes experiment: decisions, regret and bound accuracy.

Reads the gold standard of a make_color_dataset.py dataset and the trained
runs of run_color_experiment.sh (one genes_do<set> folder per gene set, each
with a maximising and a minimising model), and reports, per training seed:

  1. Decisions. Each policy picks one option (doing nothing or one of the
     seven gene sets) and is scored by the option's true value:
         oracle      best true value under the true DAG
         do nothing  value P(R=1), observed
         cautious    largest LEARNED lower bound   (ours)
         optimistic  largest LEARNED upper bound   (ours)
         naive       largest observed rate P(R=1 | S=1)
     Regret = true value of the oracle's option - true value of the pick.
  2. Bounds. Learned vs true bounds per gene set, the true value and the
     observed rate, plus error summaries.
  3. Structure. Whether the gene ordering of each frozen mask attains its end
     of the true bound (only for sets whose query depends on the ordering).

With --latex DIR it writes the decision table (main paper) and the bounds
table (appendix) as LaTeX for the first seed found.

Usage: python scripts/genes/evaluate.py <dataset_dir> <exp_dir> [--latex DIR]
  e.g. python scripts/genes/evaluate.py \\
           dat/genes_color/story/graph=genes_color-n_samples=100000-trial_index=0 \\
           out/color_story_code16
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mechanism import GENE_WORDS, GENES, INTERVENTIONS, set_name  # noqa: E402

VARS = ['I_1', 'X', 'Y', 'Z', 'I_2', 'R']     # column order of the adjacency matrices
ORDER_OF_SETS = [set_name(s) for s in INTERVENTIONS]
POLICIES = ('oracle', 'nothing', 'cautious', 'optimistic', 'naive')
POLICY_WORDS = {'oracle': 'Oracle', 'nothing': 'Do nothing', 'cautious': 'Cautious (ours)',
                'optimistic': 'Optimistic (ours)', 'naive': 'Naive'}


def words(opt):
    if opt == 'none':
        return 'nothing'
    if opt == 'X+Y+Z':
        return 'all three'
    return ' + '.join(GENE_WORDS[g] for g in opt.split('+'))


def ordering(adjacency):
    """Gene ordering of a frozen mask (genes without gene parents first), or None."""
    if adjacency is None:
        return None
    order, left = [], list(GENES)
    while left:
        ready = [g for g in left if not any(adjacency[VARS.index(h)][VARS.index(g)] > 0.5 for h in left if h != g)]
        if not ready:
            return None
        order += ready
        left = [g for g in left if g not in ready]
    return ''.join(order)


def load_runs(exp_dir):
    """{rerun: {set: result dict}} from <exp_dir>/genes_do<set>/trial=0/<rerun>/finalvalidation_result.json."""
    runs = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(exp_dir, 'genes_do*', 'trial=*', '*', 'finalvalidation_result.json'))):
        res = json.load(open(path))
        if res.get('min_val_sampled_query_prob') is None or res.get('max_val_sampled_query_prob') is None:
            print("  skipping {} (missing a direction; rerun with QUERY_DIRECTION=both)".format(path))
            continue
        letters = path.split(os.sep + 'genes_do')[1].split(os.sep)[0].upper()
        rerun = int(os.path.basename(os.path.dirname(path)))
        runs[rerun]['+'.join(letters)] = res
    return runs


def evaluate_seed(truth_by_set, results):
    """Decisions, bound errors and structure checks for one training seed."""
    est = {'none': (truth_by_set['none']['truth'],) * 2}
    for s, res in results.items():
        lo, hi = res['min_val_sampled_query_prob'], res['max_val_sampled_query_prob']
        est[s] = (min(lo, hi), max(lo, hi))
    options = [o for o in ORDER_OF_SETS if o in est]
    true = {o: truth_by_set[o]['truth'] for o in options}
    picks = {'oracle': max(options, key=true.get), 'nothing': 'none',
             'cautious': max(options, key=lambda o: est[o][0]),
             'optimistic': max(options, key=lambda o: est[o][1]),
             'naive': max(options, key=lambda o: truth_by_set[o]['naive'])}
    best = true[picks['oracle']]
    decisions = {p: {'option': o, 'true_value': true[o], 'regret': best - true[o]} for p, o in picks.items()}
    decisions['naive']['observed_rate'] = truth_by_set[picks['naive']]['naive']

    bounds, errors, signed_harmful, inside = {}, [], [], 0
    structure = []
    for o in options:
        if o == 'none':
            continue
        t = truth_by_set[o]
        lo, hi = est[o]
        bounds[o] = {'learned': [lo, hi], 'true': [t['lower'], t['upper']], 'truth': t['truth'], 'naive': t['naive']}
        errors += [abs(lo - t['lower']), abs(hi - t['upper'])]
        if 'X' in o or 'Y' in o:
            signed_harmful += [lo - t['lower'], hi - t['upper']]
        inside += int(lo - 1e-9 <= t['truth'] <= hi + 1e-9)
        if t['upper'] - t['lower'] > 1e-9:          # query depends on the ordering
            for direction, end in (('min', 'lower'), ('max', 'upper')):
                order = ordering(results[o].get('{}_loaded_best_adjacency_matrix'.format(direction)))
                value = t['by_ordering'].get(order) if order else None
                structure.append({'set': o, 'direction': direction, 'ordering': order,
                                  'miss': None if value is None else abs(value - t[end])})
    summary = {'mae': float(np.mean(errors)), 'max_error': float(np.max(errors)),
               'mean_signed_error_sets_with_X_or_Y': float(np.mean(signed_harmful)),
               'learned_contains_truth': inside, 'n_sets': len(bounds),
               'structure_attains_true_bound': sum(1 for s in structure if s['miss'] is not None and s['miss'] < 1e-6),
               'structure_runs': len(structure)}
    return {'decisions': decisions, 'bounds': bounds, 'structure': structure, 'summary': summary}


def print_seed(rerun, ev):
    print("\n== training seed (rerun) {}".format(rerun))
    print("  {:<18} {:<24} {:>10} {:>8}".format('policy', 'activates', 'true value', 'regret'))
    for p in POLICIES:
        d = ev['decisions'][p]
        extra = '   (observed rate {:.1%})'.format(d['observed_rate']) if p == 'naive' else ''
        print("  {:<18} {:<24} {:>9.1%} {:>8.1f}{}".format(
            POLICY_WORDS[p], words(d['option']), d['true_value'], 100 * d['regret'], extra))
    print("\n  {:<8} {:>17} {:>17} {:>7} {:>9}".format('set', 'learned', 'true', 'truth', 'observed'))
    for o, b in ev['bounds'].items():
        print("  {:<8} [{:.3f}, {:.3f}]   [{:.3f}, {:.3f}]   {:.3f}   {:.3f}".format(
            o, *b['learned'], *b['true'], b['truth'], b['naive']))
    s = ev['summary']
    print("\n  bound error: MAE {:.4f}, max {:.4f}; mean signed error on sets with X or Y {:+.4f}".format(
        s['mae'], s['max_error'], s['mean_signed_error_sets_with_X_or_Y']))
    print("  learned bounds contain the true value for {} of {} sets".format(s['learned_contains_truth'], s['n_sets']))
    print("  frozen mask attains its end of the true bound in {} of {} ordering-dependent runs".format(
        s['structure_attains_true_bound'], s['structure_runs']))
    for st in ev['structure']:
        if st['miss'] is None or st['miss'] >= 1e-6:
            print("    {} {}: ordering {} misses by {}".format(
                st['set'], st['direction'], st['ordering'], 'n/a' if st['miss'] is None else '{:.3f}'.format(st['miss'])))


def write_latex(ev, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for p in POLICIES:
        d = ev['decisions'][p]
        regret = '---' if p == 'oracle' else ('\\textbf{{{:.1f}}}'.format(100 * d['regret']) if p == 'cautious'
                                             else '{:.1f}'.format(100 * d['regret']))
        rows.append("    {:<18} & {:<22} & {:.1f}\\% & {} \\\\".format(
            POLICY_WORDS[p], words(d['option']), 100 * d['true_value'], regret))
    with open(os.path.join(out_dir, 'table_decisions.tex'), 'w') as fh:
        fh.write("\\begin{tabular}{lllr}\n    \\toprule\n    Policy & Activating genes & True value & Regret \\\\\n"
                 "    \\midrule\n" + "\n".join(rows) + "\n    \\bottomrule\n\\end{tabular}\n")
    rows = []
    for o, b in ev['bounds'].items():
        s = '\\(\\{{{}\\}}\\)'.format(', '.join(o.split('+')))
        fmt = (lambda a: '\\({:.3f}\\)'.format(a[0])) if abs(b['true'][1] - b['true'][0]) < 1e-9 else \
              (lambda a: '\\([{:.3f}, {:.3f}]\\)'.format(*a))
        rows.append("    {:<20} & {} & {} & {:.3f} & {:.3f} \\\\".format(
            s, fmt(b['learned']), fmt(b['true']), b['truth'], b['naive']))
    with open(os.path.join(out_dir, 'table_bounds.tex'), 'w') as fh:
        fh.write("\\begin{tabular}{lcccc}\n    \\toprule\n"
                 "    \\(S\\) & Learned bounds & True bounds & True value & Observed rate \\\\\n"
                 "    \\midrule\n" + "\n".join(rows) + "\n    \\bottomrule\n\\end{tabular}\n")
    print("\nwrote {}/table_decisions.tex and table_bounds.tex".format(out_dir))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset_dir', help="make_color_dataset.py output folder (holds the gold standard)")
    ap.add_argument('exp_dir', help="out/<EXP_NAME> of run_color_experiment.sh")
    ap.add_argument('--latex', default=None, help="folder to write the LaTeX tables to")
    ap.add_argument('--json', default=None, help="file to write all numbers to")
    args = ap.parse_args()

    gt = json.load(open(os.path.join(args.dataset_dir, 'genes_color_ground_truth_bounds.json')))
    truth_by_set = {e['intervention']: e for e in gt['bounds_by_treatment_event'].values()}
    runs = load_runs(args.exp_dir)
    if not runs:
        sys.exit("no complete runs under {}".format(args.exp_dir))
    out = {}
    for rerun in sorted(runs):
        if len(runs[rerun]) < len(INTERVENTIONS) - 1:
            print("\n(seed {}: only {} of 7 gene sets finished)".format(rerun, len(runs[rerun])))
        out[rerun] = evaluate_seed(truth_by_set, runs[rerun])
        print_seed(rerun, out[rerun])
    if len(out) > 1:
        print("\n== across {} seeds".format(len(out)))
        for p in POLICIES:
            regrets = [100 * ev['decisions'][p]['regret'] for ev in out.values()]
            picks = sorted({words(ev['decisions'][p]['option']) for ev in out.values()})
            print("  {:<18} regret {:.1f} +- {:.1f}   picks: {}".format(
                POLICY_WORDS[p], np.mean(regrets), np.std(regrets), '; '.join(picks)))
    if args.latex:
        write_latex(out[min(out)], args.latex)
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump({str(k): v for k, v in out.items()}, fh, indent=2)


if __name__ == '__main__':
    main()
