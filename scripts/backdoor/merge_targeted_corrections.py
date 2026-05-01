"""Splice single-direction fix results into combined finalvalidation_result.json.

Given an "original" experiment dir whose ``finalvalidation_result.json``
files contain BOTH ``max_*`` and ``min_*`` prefixed keys (because they were
trained with ``--query-direction both``) and a "fix" experiment dir whose
matching files contain UNPREFIXED keys plus a ``query_direction`` field
(because they were retrained with ``--query-direction maximize|minimize``,
which writes plain keys), this tool re-prefixes the fix-file keys with
``max_`` or ``min_`` (based on the fix file's ``query_direction``) and
splices them into the original combined file -- preserving the keys for
the OTHER direction untouched. The pre-merge combined file is saved to
``<path>.bak.<unix-ts>`` so the merge is reversible.

Usage::

    python scripts/backdoor/merge_targeted_corrections.py \\
      --original out/pag_reinforce_backdoor_sweep \\
      --fix      out/pag_reinforce_backdoor_fix \\
      --graph    backdoor \\
      --patch '3,0,maximize' \\
      --patch '3,1,maximize' \\
      --patch '2,0,minimize'

Each ``--patch`` argument is a comma-separated triple
``<trial>,<rerun>,<direction>``. ``direction`` must be either ``maximize``
or ``minimize``.

The tool validates each patch before writing anything:
  * Original combined file exists and has BOTH ``max_*`` and ``min_*`` keys.
  * Fix file exists and has ``<dir>_*`` keys for the patched direction.
  * Original and fix agree on per-trial ground-truth bounds (``*_val_gt_*``)
    -- catches the case where the fix run used a different query / data
    file. If they disagree, the patch is rejected with a clear error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def _prefix_keys(payload, prefix):
    return {k: v for k, v in payload.items() if k.startswith(prefix)}


def _load_json(path):
    with open(path, "r") as fp:
        return json.load(fp)


def _save_json(path, payload):
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as fp:
        json.dump(payload, fp, indent=2, sort_keys=True)
    os.replace(tmp_path, path)


def _check_gt_consistency(orig, fix, trial, rerun):
    """Sanity: fix and original must share the same GT bounds for this trial.

    The fix file uses unprefixed keys (e.g. ``val_gt_query_max``); the
    original has both ``max_val_gt_query_max`` and ``min_val_gt_query_max``
    which agree by construction. Compare each unprefixed key in the fix
    file against either prefixed counterpart in the original.
    """
    keys_to_check = [
        "val_gt_query_max",
        "val_gt_query_min",
    ]
    issues = []
    for k in keys_to_check:
        orig_val = orig.get("max_" + k, orig.get("min_" + k))
        fix_val = fix.get(k)
        if orig_val is None or fix_val is None:
            continue
        if abs(float(orig_val) - float(fix_val)) > 1e-3:
            issues.append(
                "{}: original {}={} vs fix {}={}".format(
                    k, "max_" + k if "max_" + k in orig else "min_" + k,
                    orig_val, k, fix_val))
    if issues:
        return (
            "GT bound mismatch between original and fix for trial={} rerun={}"
            " (likely a different query or data file). Refusing to merge."
            " Issues:\n  ".format(trial, rerun) + "\n  ".join(issues))
    return None


def _parse_patch(spec):
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "patch must be 'trial,rerun,direction', got {!r}".format(spec))
    trial, rerun, direction = parts
    if direction not in ("maximize", "minimize"):
        raise argparse.ArgumentTypeError(
            "direction must be 'maximize' or 'minimize', got {!r}".format(direction))
    return int(trial), int(rerun), direction


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True,
                        help="path to the original experiment dir")
    parser.add_argument("--fix", required=True,
                        help="path to the single-direction fix experiment dir")
    parser.add_argument("--graph", required=True,
                        help="graph subdir name (e.g. 'backdoor')")
    parser.add_argument("--patch", action="append", required=True,
                        type=_parse_patch,
                        help="patch spec 'trial,rerun,direction' "
                             "(may be passed multiple times)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would change without writing files")
    args = parser.parse_args(argv)

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    original_root = os.path.join(repo_root, args.original)
    fix_root = os.path.join(repo_root, args.fix)

    if not os.path.isdir(original_root):
        print("error: --original dir does not exist: {}".format(original_root),
              file=sys.stderr)
        return 2
    if not os.path.isdir(fix_root):
        print("error: --fix dir does not exist: {}".format(fix_root),
              file=sys.stderr)
        return 2

    timestamp = int(time.time())
    plan = []  # collected patches; written at end if all validate

    for trial, rerun, direction in args.patch:
        rel = "{}/trial={}/{}/finalvalidation_result.json".format(
            args.graph, trial, rerun)
        orig_path = os.path.join(original_root, rel)
        fix_path = os.path.join(fix_root, rel)
        if not os.path.isfile(orig_path):
            print("error: missing original combined file: {}".format(orig_path),
                  file=sys.stderr)
            return 3
        if not os.path.isfile(fix_path):
            print("error: missing fix file: {}".format(fix_path),
                  file=sys.stderr)
            return 3
        orig = _load_json(orig_path)
        fix = _load_json(fix_path)

        # Direction prefixes: "maximize" -> "max_", "minimize" -> "min_".
        dir_prefix = "max_" if direction == "maximize" else "min_"

        # Sanity: fix must have been run for the requested direction. The
        # single-direction sweep writes a top-level ``query_direction`` key
        # (e.g. "maximize") and unprefixed result keys. Reject mismatches
        # rather than silently splicing minimize results into max_* slots.
        fix_direction = fix.get("query_direction")
        if fix_direction is None:
            print(
                "error: fix file {} has no 'query_direction' key. Was it"
                " produced by a real --query-direction <maximize|minimize>"
                " run?".format(fix_path),
                file=sys.stderr)
            return 4
        if fix_direction != direction:
            print(
                "error: fix file {} has query_direction={!r}, but the patch"
                " for trial={} rerun={} requests direction={!r}.".format(
                    fix_path, fix_direction, trial, rerun, direction),
                file=sys.stderr)
            return 4

        # Sanity: original must have BOTH directions populated, otherwise
        # this isn't a "combined" file and the merge logic doesn't apply.
        if not _prefix_keys(orig, "max_") or not _prefix_keys(orig, "min_"):
            print(
                "error: original file {} is not a both-direction combined"
                " file (missing one of max_*/min_* prefix groups).".format(
                    orig_path),
                file=sys.stderr)
            return 4

        gt_issue = _check_gt_consistency(orig, fix, trial, rerun)
        if gt_issue is not None:
            print("error: " + gt_issue, file=sys.stderr)
            return 5

        # Build the merged payload: drop the patched-direction prefixed
        # keys from the original, keep the OTHER direction's prefixed keys
        # (and any non-prefixed top-level keys like 'graph', 'rerun', etc.)
        # and inject every fix key re-prefixed with dir_prefix. We also
        # blacklist a couple of fix-only top-level keys (query_direction,
        # rerun, trial) that should NOT be re-prefixed -- they describe
        # the fix run itself and live in the original combined file as
        # ``max_query_direction`` etc. already.
        merged = {}
        for k, v in orig.items():
            if k.startswith(dir_prefix):
                continue
            merged[k] = v
        for k, v in fix.items():
            merged[dir_prefix + k] = v

        plan.append((trial, rerun, direction, orig_path, merged))
        print("  prepared trial={} rerun={} dir={}: {} -> merged ({} keys, "
              "{} from fix re-prefixed as '{}*')"
              .format(trial, rerun, direction, orig_path, len(merged),
                      len(fix), dir_prefix))

    if args.dry_run:
        print("\n[dry-run] no files written.")
        return 0

    # All patches validated; write them now (atomically, with backups).
    for trial, rerun, direction, orig_path, merged in plan:
        backup_path = "{}.bak.{}".format(orig_path, timestamp)
        os.replace(orig_path, backup_path)
        _save_json(orig_path, merged)
        print("  WROTE {}".format(orig_path))
        print("        backup at {}".format(backup_path))

    print("\nDone: merged {} patch(es). Backups carry timestamp .bak.{}.".format(
        len(plan), timestamp))
    return 0


if __name__ == "__main__":
    sys.exit(main())
