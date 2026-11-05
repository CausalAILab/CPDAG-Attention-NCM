#!/usr/bin/env python
"""Summarise a scripts/genes/run_reinforce_genes.sh experiment.

For every intervention set (X, XZ, XYZ, ...) / trial / rerun, prints the
learned interval for P(R=1 | do(set=1)) -- the minimize run's estimate to
the maximize run's estimate -- next to the ground-truth interval, and the
gene ordering each run committed to. Then, per trial, the option each
decision rule picks from the learned intervals.

Usage: python scripts/genes/summarize.py out/<EXP_NAME>
"""
import glob
import os
import sys

import json

VARS = ['I_1', 'X', 'Y', 'Z', 'I_2', 'R']
GENES = ['X', 'Y', 'Z']


def _ordering(adjacency):
    """Gene ordering implied by the committed graph (genes with no gene parents first)."""
    if adjacency is None:
        return '?'
    order, left = [], list(GENES)
    while left:
        ready = [g for g in left if not any(adjacency[VARS.index(h)][VARS.index(g)] > 0.5 for h in left if h != g)]
        if not ready:
            return 'cycle'
        order += ready
        left = [g for g in left if g not in ready]
    return ''.join(order)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    pattern = os.path.join(sys.argv[1], 'genes_do*', 'trial=*', '*', 'finalvalidation_result.json')
    paths = sorted(glob.glob(pattern))
    if not paths:
        sys.exit("no results under {}".format(pattern))
    learned = {}   # (trial, rerun) -> set -> (lo, hi)
    print("{:<5} {:<6} {:<6} {:>17} {:>17}  {:<9} {:<9}  {}".format(
        'force', 'trial', 'rerun', 'learned [min,max]', 'truth [min,max]', 'order min', 'order max', 'frozen'))
    for path in paths:
        res = json.load(open(path))
        graph = res.get('max_graph', res.get('min_graph', res.get('graph', '')))
        genes = graph.split('genes_do')[-1].upper()
        trial = res.get('max_trial', res.get('min_trial', res.get('trial')))
        rerun = res.get('max_rerun', res.get('min_rerun', res.get('rerun')))
        lo, hi = res.get('min_val_sampled_query_prob'), res.get('max_val_sampled_query_prob')
        gt_lo = res.get('max_val_gt_query_min', res.get('min_val_gt_query_min'))
        gt_hi = res.get('max_val_gt_query_max', res.get('min_val_gt_query_max'))
        fmt = lambda a, b: "[{}, {}]".format(*("{:.3f}".format(v) if v is not None else ' n/a ' for v in (a, b)))
        print("{:<5} {:<6} {:<6} {:>17} {:>17}  {:<9} {:<9}  {}/{}".format(
            genes, trial, rerun, fmt(lo, hi), fmt(gt_lo, gt_hi),
            _ordering(res.get('min_loaded_best_adjacency_matrix')),
            _ordering(res.get('max_loaded_best_adjacency_matrix')),
            res.get('min_dag_frozen_epoch'), res.get('max_dag_frozen_epoch')))
        if lo is not None and hi is not None:
            learned.setdefault((trial, rerun), {})[genes] = (min(lo, hi), max(lo, hi))

    print()
    for (trial, rerun), by_set in sorted(learned.items()):
        best_lower = max(by_set, key=lambda k: by_set[k][0])
        best_upper = max(by_set, key=lambda k: by_set[k][1])
        print("trial {} rerun {} ({} options): best lower bound -> force {} [{:.3f}, {:.3f}];"
              " best upper bound -> force {} [{:.3f}, {:.3f}]".format(
                  trial, rerun, len(by_set), best_lower, *by_set[best_lower], best_upper, *by_set[best_upper]))


if __name__ == '__main__':
    main()
