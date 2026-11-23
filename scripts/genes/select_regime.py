#!/usr/bin/env python
"""How the parameters of the paper's regime (Regime C, 'story') were chosen.

A grid search over the mechanism parameters, using exact bounds from the
mechanism alone (mechanism.exact_table: no images, perfect measurement), for
settings in which the three policies separate:

    the cautious choice (best lower bound) is not "do nothing" and truly helps,
    the optimistic choice (best upper bound) differs from it and is truly worse,
    the naive choice (best observed rate) is truly worse than doing nothing.

Grid (10,125 settings): defect probabilities p_k in {0.4, ..., 0.8}^3, defect
costs s_k in {0.5, 0.7, 0.9}^3, lean-back cost h in {0.1, 0.2, 0.3}; recolour
harms a green digit by s_Y and renumber never harms; the gene model is fixed
at beta_0 = -2, beta_1 = 4.5, gamma = -1.5 for every pair.

Passing settings are ranked by min(gain of the cautious choice over doing
nothing, gap between the cautious and the optimistic choice); 946 pass. The
paper uses the 4th-ranked setting, p = (0.8, 0.5, 0.4), s = (0.9, 0.9, 0.5),
h = 0.1, picked by hand among the top candidates (no formal tie-break was
recorded). Its policies choose the same gene sets as #1-#3, and its naive
policy loses more (true value 0.537 vs 0.693).

The image dataset adds rendering and classifier noise, so its exact values
(make_color_dataset.py) differ from these by up to about 0.005.

Usage: python scripts/genes/select_regime.py [--top 6]
"""
import argparse
import itertools
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mechanism import INTERVENTIONS, exact_table, option_values, set_name  # noqa: E402

GRID_PREV = (0.4, 0.5, 0.6, 0.7, 0.8)
GRID_SEV = (0.5, 0.7, 0.9)
GRID_HARM = (0.1, 0.2, 0.3)
FIXED = dict(base=-2.0, track=4.5, reg_zx=-1.5, reg_zy=-1.5, reg_xy=-1.5, noise=0.03)
CHOSEN = ((0.8, 0.5, 0.4), (0.9, 0.9, 0.5), 0.1)     # Regime C / 'story' in make_color_dataset.py


def evaluate(cfg):
    prev, sev, harm_x = cfg
    p = dict(prev=prev, sev=sev, **FIXED)
    opts = option_values(exact_table(p, (harm_x, sev[1], 0.0)))
    pick = lambda key: max(INTERVENTIONS, key=lambda s: opts[s][key])
    return cfg, pick('upper'), pick('lower'), pick('naive'), opts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--top', type=int, default=6, help="number of ranked settings to print")
    ap.add_argument('--workers', type=int, default=48)
    args = ap.parse_args()

    grid = [(pr, sv, h) for pr in itertools.product(GRID_PREV, repeat=3)
            for sv in itertools.product(GRID_SEV, repeat=3) for h in GRID_HARM]
    with Pool(args.workers) as pool:
        results = pool.map(evaluate, grid, chunksize=16)

    passing = []
    for cfg, opt, cau, nai, opts in results:
        none, truth = opts[()]['truth'], lambda s: opts[s]['truth']
        gain_cautious = truth(cau) - none
        gap_optimistic = truth(cau) - truth(opt)
        naive_loss = none - truth(nai)
        if cau != () and opt != cau and gain_cautious > 0 and gap_optimistic > 0 and naive_loss > 0:
            passing.append((min(gain_cautious, gap_optimistic), cfg, opt, cau, nai, opts))
    passing.sort(key=lambda t: -t[0])

    print("settings searched {}; cautious helps, optimistic is worse than cautious, naive hurts: {}".format(
        len(results), len(passing)))
    for rank, (score, cfg, opt, cau, nai, opts) in enumerate(passing, 1):
        if rank > args.top and cfg != CHOSEN:
            continue
        prev, sev, h = cfg
        print("#{:<4} p = {}  s = {}  h = {}  | do nothing {:.3f}{}".format(
            rank, prev, sev, h, opts[()]['truth'], "   <- Regime C (paper)" if cfg == CHOSEN else ""))
        for label, s in (('optimistic', opt), ('cautious', cau), ('naive', nai)):
            o = opts[s]
            print("      {:<10} {:<6} bounds [{:.3f}, {:.3f}]  truth {:.3f}  observed rate {:.3f}".format(
                label, set_name(s), o['lower'], o['upper'], o['truth'], o['naive']))


if __name__ == '__main__':
    main()
