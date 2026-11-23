#!/usr/bin/env python
"""Combine a maximize run and a separately run minimize run into one result.

run_reinforce_genes.sh with QUERY_DIRECTION=both writes
    <exp>/<graph>/trial=T/R/{maximize,minimize}/finalvalidation_result.json
plus a combined trial=T/R/finalvalidation_result.json with max_/min_ keys,
which summarize.py and plot_policies.py read. When the two directions were
run separately (e.g. after moving a run to another GPU), this rebuilds the
combined file from <exp>/.../maximize/ and the single-direction result in
<min_exp>/.../finalvalidation_result.json, and copies the latter to
<exp>/.../minimize/.

Usage: python scripts/genes/legacy/merge_directions.py out/<exp> out/<min_exp>
"""
import glob
import json
import os
import shutil
import sys


def main(exp_dir, min_dir):
    for min_result in sorted(glob.glob(os.path.join(min_dir, 'genes_do*', 'trial=*', '*', 'finalvalidation_result.json'))):
        rel = os.path.relpath(os.path.dirname(min_result), min_dir)
        target = os.path.join(exp_dir, rel)
        max_result = os.path.join(target, 'maximize', 'finalvalidation_result.json')
        if not os.path.isfile(max_result):
            print("skip {}: no maximize result at {}".format(rel, max_result))
            continue
        merged = {'max_' + k: v for k, v in json.load(open(max_result)).items()}
        merged.update({'min_' + k: v for k, v in json.load(open(min_result)).items()})
        with open(os.path.join(target, 'finalvalidation_result.json'), 'w') as fp:
            json.dump(merged, fp, indent=2)
        dst = os.path.join(target, 'minimize')
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(os.path.dirname(min_result), dst,
                        ignore=shutil.ignore_patterns('data.pt'))
        print("merged {}".format(rel))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
