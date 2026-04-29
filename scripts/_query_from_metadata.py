"""Auto-extract the canonical (do, target) query from a paper-bound dataset.

This helper reads the precomputed ground-truth bounds JSON shipped under
``dat/paper_bound_datasets/graph=<graph>-n_samples=<N>-dim=<D>-trial_index=<i>/``
for each requested trial, parses the canonical ``acceptance_treatment_value``
entry's ``query`` field (e.g. ``"P(Y=1 | do(X=0))"``), and prints two
shell-eval-friendly assignments to stdout::

    DO=X=0
    TARGET=Y=1

It also verifies that the precomputed observational data file
(``<graph>_dat.th`` or ``dat.th``) exists for every requested trial so that
the training run is guaranteed to LOAD data rather than re-generate it via
the CTM. If a data file is missing, the helper exits with a non-zero status
and a descriptive error to stderr.

Additionally validates that the canonical query is consistent across all
trials -- if trial 0 ships ``P(Y=1 | do(X=0))`` but trial 3 ships
``P(Y=1 | do(X=1))`` we want to know NOW, not after spending hours training
on inconsistent data.

Usage:
    python scripts/_query_from_metadata.py <graph> [num_trials] [num_rows] [dim]

Arguments default to: ``num_trials=5``, ``num_rows=10000``, ``dim=1``
(matching the existing chain/backdoor/square sweep scripts).

Wiring it into a bash sweep script::

    QUERY_INFO=$(python scripts/_query_from_metadata.py chain) || exit 1
    eval "${QUERY_INFO}"
    # ... in args:
    --query-do "${DO}" --query-target "${TARGET}"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys


QUERY_RE = re.compile(
    r'^\s*P\(\s*(\w+)\s*=\s*(\d+)\s*\|\s*do\(\s*(\w+)\s*=\s*(\d+)\s*\)\s*\)\s*$'
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASETS_ROOT = os.path.join(REPO_ROOT, "dat", "paper_bound_datasets")


def _trial_dir(graph, trial_index, num_rows, dim):
    # ``trial_index`` may be a literal placeholder (e.g. ``"<i>"``) when used
    # in error-message paths, so don't coerce it to int unconditionally.
    return os.path.join(
        DATASETS_ROOT,
        "graph={}-n_samples={}-dim={}-trial_index={}".format(
            graph, int(num_rows), int(dim), trial_index),
    )


def _gt_bounds_path(graph, trial_index, num_rows, dim):
    base = _trial_dir(graph, trial_index, num_rows, dim)
    candidates = [
        os.path.join(base, "{}_ground_truth_bounds.json".format(graph)),
        os.path.join(base, "ground_truth_bounds.json"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _data_file_path(graph, trial_index, num_rows, dim):
    base = _trial_dir(graph, trial_index, num_rows, dim)
    candidates = [
        os.path.join(base, "{}_dat.th".format(graph)),
        os.path.join(base, "data.pt"),
        os.path.join(base, "data.pth"),
        os.path.join(base, "data.csv"),
        os.path.join(base, "data.npy"),
        os.path.join(base, "data.npz"),
        os.path.join(base, "dat.pt"),
        os.path.join(base, "dat.pth"),
        os.path.join(base, "dat.th"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _parse_canonical_query(payload, source_path):
    treat_key = payload.get("acceptance_treatment_value")
    if treat_key is None:
        raise ValueError(
            "{} does not declare 'acceptance_treatment_value'.".format(source_path))
    bounds_by = payload.get("bounds_by_treatment_value", {})
    entry = bounds_by.get(str(treat_key))
    if entry is None:
        raise ValueError(
            "{} has acceptance_treatment_value={} but no matching"
            " bounds_by_treatment_value entry.".format(source_path, treat_key))
    query_str = entry.get("query")
    if not query_str:
        raise ValueError(
            "{} entry for treatment={} is missing 'query'.".format(
                source_path, treat_key))
    m = QUERY_RE.match(query_str)
    if not m:
        raise ValueError(
            "{} 'query' field {!r} does not match expected"
            " 'P(<T>=<v> | do(<D>=<v>))' format.".format(source_path, query_str))
    target_var, target_val, do_var, do_val = m.group(1), m.group(2), m.group(3), m.group(4)
    return {
        "do_var": do_var,
        "do_val": int(do_val),
        "target_var": target_var,
        "target_val": int(target_val),
        "query_str": query_str,
        "source": source_path,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", help="graph name (chain, backdoor, square, ...)")
    parser.add_argument("num_trials", nargs="?", type=int, default=5)
    parser.add_argument("num_rows", nargs="?", type=int, default=10000)
    parser.add_argument("dim", nargs="?", type=int, default=1)
    parser.add_argument(
        "--quiet", action="store_true",
        help="suppress the human-readable summary on stderr",
    )
    args = parser.parse_args(argv)

    queries = []
    missing_data = []
    missing_gt = []
    for t in range(args.num_trials):
        gt_path = _gt_bounds_path(args.graph, t, args.num_rows, args.dim)
        if gt_path is None:
            missing_gt.append(t)
            continue
        with open(gt_path, "r") as fp:
            payload = json.load(fp)
        try:
            queries.append((t, _parse_canonical_query(payload, gt_path)))
        except ValueError as exc:
            print("error: {}".format(exc), file=sys.stderr)
            return 2

        data_path = _data_file_path(args.graph, t, args.num_rows, args.dim)
        if data_path is None:
            missing_data.append(t)

    if missing_gt:
        print(
            "error: missing ground-truth bounds JSON for trial(s) {} of graph"
            " '{}'. Expected one of <{}_ground_truth_bounds.json,"
            " ground_truth_bounds.json> under {}.".format(
                missing_gt, args.graph, args.graph,
                _trial_dir(args.graph, "<i>", args.num_rows, args.dim)),
            file=sys.stderr)
        return 2

    if missing_data:
        print(
            "error: missing precomputed data file for trial(s) {} of graph"
            " '{}'. Expected one of <{}_dat.th, dat.th, ...> under {}."
            " Refusing to launch -- generating data on the fly would silently"
            " desynchronise from the shipped GT bounds.".format(
                missing_data, args.graph, args.graph,
                _trial_dir(args.graph, "<i>", args.num_rows, args.dim)),
            file=sys.stderr)
        return 3

    if not queries:
        print("error: no trials found.", file=sys.stderr)
        return 2

    canonical = queries[0][1]
    inconsistent = [t for t, q in queries
                    if (q["do_var"], q["do_val"], q["target_var"], q["target_val"])
                    != (canonical["do_var"], canonical["do_val"],
                        canonical["target_var"], canonical["target_val"])]
    if inconsistent:
        print(
            "error: canonical query is inconsistent across trials for graph"
            " '{}'. Trial 0 ships {!r} but trial(s) {} ship a different query."
            " Either the dataset directory is corrupted or it was generated"
            " in multiple sessions with different settings.".format(
                args.graph, canonical["query_str"], inconsistent),
            file=sys.stderr)
        return 4

    if not args.quiet:
        print(
            "ok: graph='{}', {} trials verified, canonical query={!r}".format(
                args.graph, len(queries), canonical["query_str"]),
            file=sys.stderr)

    print("DO={}={}".format(canonical["do_var"], canonical["do_val"]))
    print("TARGET={}={}".format(canonical["target_var"], canonical["target_val"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
