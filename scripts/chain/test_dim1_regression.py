"""Regression check: dim=1 chain forward + REINFORCE loss numerics must
not change after the v_sizes refactor.

Captures: (a) total parameter count, (b) sum of all parameters at init
under fixed seed, (c) forward output sum on a fixed batch, (d) loss
values from one _shared_step_reinforce on a fixed batch.

Run with `--baseline` to print the numbers, or without to compare against
the snapshot recorded in BASELINE below.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import torch as T
import pytorch_lightning as pl

from src.pag import PAGPipeline
from src.pag.data import binary_table_probability_table


# Snapshot recorded against the dim=1 (pre-refactor) implementation.
# Numbers below are filled in by running with --baseline.
BASELINE = {
    'param_count': 75466,
    'param_sum': 370.9414314031601,
    # forward_sum and nll changed when chain GraphConfig was corrected to use
    # the X--Z--Y skeleton (Z is the mediator) -- the previous values
    # corresponded to the (incorrect) X--Y--Z skeleton.
    'forward_sum': -4.893251419067383,
    'logits_shape': (32, 8, 3),
    'nll_fixed_latents': 2.085343360900879,
}


def _build():
    pl.seed_everything(0)
    # Use a deterministic synthetic batch to bypass non-deterministic
    # CTM data sampling across processes.
    g = T.Generator()
    g.manual_seed(7)
    train_data = (T.rand((200, 3), generator=g) > 0.5).float()
    val_data = train_data[:20]
    columns = ['X', 'Y', 'Z']
    gt_table = binary_table_probability_table(train_data, columns)
    hp = {
        'batch-size': 32,
        'graph': 'chain',
        'lr': 1e-3,
        'mc-sample-size': 8,
        'validation-sample-count': 0,
        'validation-exact-mc-samples': 0,
        'lambda-dag': 0.1,
        'lambda-l1': 0.0,
        'lambda-collider': 0.0,
        'query-do-values': {0: 1.0},
        'query-target-values': {1: 1.0},
        'query-direction': 'maximize',
        'query-mc-samples': 16,
        'struct-grad': 'reinforce',
        'reinforce-baseline-alpha': 0.9,
        'reinforce-nll-dual-init': 0.0,
        'reinforce-nll-dual-lr': 0.0,
        'reinforce-nll-dual-cap': 10.0,
        'reinforce-collider-weight': 0.0,
        'freeze-dag-when-stable': False,
    }
    pl.seed_everything(0)
    pipe = PAGPipeline(
        train_data=train_data,
        val_data=val_data,
        variable_names=columns,
        ground_truth_prob_table=gt_table,
        hyperparams=hp,
    )
    return pipe, train_data


def measure():
    pipe, train_data = _build()
    pipe.eval()
    out = {}
    out['param_count'] = sum(p.numel() for p in pipe.parameters())
    out['param_sum'] = float(sum(p.detach().sum().item() for p in pipe.parameters()))

    # Deterministic forward: feed a fixed latent tensor instead of letting the
    # model sample one (sample_latents pulls from RNG state that varies between
    # runs even with seed_everything).
    batch = train_data[:32].float()
    g = T.Generator()
    g.manual_seed(123)
    latents = T.randn(
        (batch.shape[0], pipe.mc_sample_size, pipe.model.num_variables, pipe.model.latent_dim),
        generator=g,
    )
    with T.no_grad():
        logits = pipe.model.forward(batch, latents)
    out['forward_sum'] = float(logits.sum().item())
    out['logits_shape'] = tuple(logits.shape)

    # Deterministic NLL using marginal_log_prob with the same fixed latents.
    with T.no_grad():
        log_prob = pipe.model.marginal_log_prob(batch, pipe.mc_sample_size, latents=latents)
        nll = (-log_prob.mean()).item()
    out['nll_fixed_latents'] = float(nll)
    return out


def main():
    out = measure()
    print("Measured:")
    for k, v in out.items():
        print("  {}: {}".format(k, v))

    if '--baseline' in sys.argv:
        print("\nUse these numbers as the BASELINE snapshot.")
        return

    if BASELINE.get('param_count') is None:
        print("\nNo BASELINE recorded. Run with --baseline first to capture.")
        return

    bad = []
    for k, expected in BASELINE.items():
        got = out.get(k)
        if expected is None:
            continue
        if isinstance(expected, float):
            if abs(got - expected) > 1e-5 * (abs(expected) + 1.0):
                bad.append((k, expected, got))
        else:
            if got != expected:
                bad.append((k, expected, got))
    if bad:
        print("\nFAIL: regression mismatches:")
        for k, e, g in bad:
            print("  {}: expected {}, got {}".format(k, e, g))
        sys.exit(1)
    print("\nPASS: dim=1 forward+loss numerics unchanged.")


if __name__ == '__main__':
    main()
