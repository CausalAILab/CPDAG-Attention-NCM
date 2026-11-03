#!/usr/bin/env python
"""Summarise a scripts/genes/run_reinforce_genes.sh experiment.

For every gene / trial / rerun, prints the learned interval for
P(R=1 | do(gene=1)) -- the minimize run's estimate to the maximize run's
estimate -- next to the ground-truth interval, plus the parent set each
run committed to. Then, per trial, says which gene (if any) is best for
certain: its learned lower end clears both other genes' upper ends.

Usage: python scripts/genes/summarize.py out/<EXP_NAME>
"""
import glob
import json
import os
import sys

VARS = ['I_1', 'X', 'Y', 'Z', 'I_2', 'R']
GENES = ['X', 'Y', 'Z']


def _parents(adjacency, gene):
    if adjacency is None:
        return '?'
    col = VARS.index(gene)
    pa = [g for g in GENES if g != gene and adjacency[VARS.index(g)][col] > 0.5]
    return '{' + ','.join(pa) + '}'


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    exp_dir = sys.argv[1]
    learned = {}   # (trial, rerun) -> gene -> (lo, hi)
    pattern = os.path.join(exp_dir, 'genes_do*', 'trial=*', '*', 'finalvalidation_result.json')
    paths = sorted(glob.glob(pattern))
    if not paths:
        sys.exit("no results under {}".format(pattern))
    print("{:<5} {:<6} {:<6} {:>17} {:>17}  {:<8} {:<8}  {}".format(
        'gene', 'trial', 'rerun', 'learned [min,max]', 'truth [min,max]', 'Pa(min)', 'Pa(max)', 'frozen'))
    for path in paths:
        res = json.load(open(path))
        graph = res.get('max_graph', res.get('min_graph', res.get('graph', '')))
        gene = graph[-1].upper()
        trial = res.get('max_trial', res.get('min_trial', res.get('trial')))
        rerun = res.get('max_rerun', res.get('min_rerun', res.get('rerun')))
        lo = res.get('min_val_sampled_query_prob')
        hi = res.get('max_val_sampled_query_prob')
        gt_lo = res.get('max_val_gt_query_min', res.get('min_val_gt_query_min'))
        gt_hi = res.get('max_val_gt_query_max', res.get('min_val_gt_query_max'))
        fmt = lambda a, b: "[{}, {}]".format(*("{:.3f}".format(v) if v is not None else ' n/a ' for v in (a, b)))
        print("{:<5} {:<6} {:<6} {:>17} {:>17}  {:<8} {:<8}  {}/{}".format(
            gene, trial, rerun, fmt(lo, hi), fmt(gt_lo, gt_hi),
            _parents(res.get('min_loaded_best_adjacency_matrix'), gene),
            _parents(res.get('max_loaded_best_adjacency_matrix'), gene),
            res.get('min_dag_frozen_epoch'), res.get('max_dag_frozen_epoch')))
        if lo is not None and hi is not None:
            learned.setdefault((trial, rerun), {})[gene] = (min(lo, hi), max(lo, hi))

    print()
    for (trial, rerun), by_gene in sorted(learned.items()):
        if set(by_gene) != set(GENES):
            print("trial {} rerun {}: incomplete ({} of 3 genes)".format(trial, rerun, len(by_gene)))
            continue
        winners = [g for g in GENES
                   if all(by_gene[g][0] > by_gene[o][1] for o in GENES if o != g)]
        if winners:
            print("trial {} rerun {}: best gene is {} (its interval lies above the others)".format(
                trial, rerun, winners[0]))
        else:
            print("trial {} rerun {}: no gene is best for certain (intervals overlap)".format(trial, rerun))


if __name__ == '__main__':
    main()
