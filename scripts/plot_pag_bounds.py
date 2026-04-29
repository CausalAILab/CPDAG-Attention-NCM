"""Plot query bounds for PAG experiments.

Usage examples:
    python scripts/plot_pag_bounds.py --exp out/pag_lqmax1.0_lqmin0.01_lc10.0
    python scripts/plot_pag_bounds.py --exp out/pag_lqmax1.0_lqmin0.01_lc10.0 --result best --table exact --method formula
    python scripts/plot_pag_bounds.py --exp out/pag_lqmax1.0_lqmin0.01_lc10.0 --result final --table sampled --method direct
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pag.data import compute_query_bounds


TRIAL_RE = re.compile(r"trial=(\d+)")
RERUN_RE = re.compile(r"trial=\d+/(\d+)$")


def _parse_var_val_pairs(specs):
    """Parse ['X=1'] into {'X': 1}."""
    result = {}
    for s in specs:
        name, val = s.split("=")
        result[name.strip()] = int(val.strip())
    return result


def _get_variable_names(payload, prefix):
    """Extract variable names from the result payload."""
    for table_key in ["{}ground_truth_prob_table".format(prefix), "{}true_table".format(prefix)]:
        if table_key in payload and payload[table_key]:
            return [k for k in payload[table_key][0].keys() if k != "P(V)"]
    vn_key = "{}variable_names".format(prefix)
    return payload.get(vn_key, [])


def _extract_upper_lower_direct(payload, prefix, table_type):
    """Extract direct interventional probability from the result payload.

    table_type is 'sampled' or 'exact'. Determines which logged key to use.
    Returns None if the key is not present.
    """
    if table_type == "sampled":
        val_key = "{}val_sampled_query_prob".format(prefix)
    else:
        val_key = "{}val_exact_query_prob".format(prefix)

    val = payload.get(val_key)
    if val is None:
        raise KeyError(
            "Key '{}' not found in result file. "
            "Direct query probabilities may not be available in best_result.json from older runs. "
            "Try --method formula instead.".format(val_key)
        )
    return val


def _extract_upper_lower_formula(payload, prefix, table_type, do_vars, query_vars, variable_names):
    """Extract formula-based bound from the result payload.

    First tries the pre-computed keys. If not present, computes from the
    probability table stored in the result file.
    """
    if table_type == "sampled":
        max_key = "{}val_sampled_query_max".format(prefix)
        min_key = "{}val_sampled_query_min".format(prefix)
    else:
        max_key = "{}val_exact_table_query_max".format(prefix)
        min_key = "{}val_exact_table_query_min".format(prefix)

    upper = payload.get(max_key)
    lower = payload.get(min_key)

    if upper is not None and lower is not None:
        return lower, upper

    table = _get_probability_table(payload, prefix, table_type)
    if table is not None:
        bounds = compute_query_bounds(table, do_vars, query_vars, variable_names)
        return bounds["lower"], bounds["upper"]

    if upper is None and lower is None:
        raise KeyError(
            "Keys '{}' and '{}' not found and no probability table available to compute them.".format(
                max_key, min_key
            )
        )
    return lower, upper


def _get_probability_table(payload, prefix, table_type):
    """Try to extract a probability table DataFrame from the payload.

    Handles both finalvalidation_result.json and best_result.json key formats.
    """
    candidates = []
    if table_type == "sampled":
        candidates = [
            "{}estimated_table".format(prefix),
        ]
    else:
        candidates = [
            "{}exact_estimated_table".format(prefix),
            "{}post_freeze_exact_estimated_table".format(prefix),
        ]

    for key in candidates:
        table_data = payload.get(key)
        if table_data is not None:
            return pd.DataFrame(table_data)
    return None


def _extract_gt_bounds(payload, prefix):
    """Extract ground truth bounds from the result payload.

    Checks both finalvalidation_result format (val_gt_query_max/min keys)
    and best_result format (query_bounds dict).
    """
    upper = payload.get("{}val_gt_query_max".format(prefix))
    lower = payload.get("{}val_gt_query_min".format(prefix))

    if upper is None or lower is None:
        qb = payload.get("{}query_bounds".format(prefix))
        if qb is not None:
            upper = upper if upper is not None else qb.get("upper")
            lower = lower if lower is not None else qb.get("lower")

    return lower, upper


def _extract_kl(payload, prefix, result_type, table_type):
    """Extract KL divergence for the given direction prefix."""
    if result_type == "best":
        kl = payload.get("{}best_post_freeze_exact_kl".format(prefix))
        if kl is not None:
            return kl
        if table_type == "sampled":
            return payload.get("{}best_kl".format(prefix))
        else:
            return payload.get("{}best_exact_kl".format(prefix))
    else:
        if table_type == "sampled":
            return payload.get("{}final_val_sample_kl".format(prefix))
        else:
            return payload.get("{}final_val_exact_kl".format(prefix))


def load_results(base_dir, result_type, table_type, method, do_vars, query_vars):
    """Load all trial/rerun results from the experiment directory.

    Args:
        base_dir: Path to experiment directory (e.g. out/pag_lqmax1.0_lqmin0.01_lc10.0)
        result_type: 'best' or 'final'
        table_type: 'sampled' or 'exact'
        method: 'direct' or 'formula'
        do_vars: dict {var: val} for the intervention
        query_vars: dict {var: val} for the query target
    """
    if result_type == "best":
        filename = "best_result.json"
    else:
        filename = "finalvalidation_result.json"

    records = []

    for result_path in sorted(base_dir.rglob("**/trial=*/*/{}".format(filename))):
        rel = str(result_path.relative_to(base_dir))
        trial_match = TRIAL_RE.search(rel)
        rerun_dir = result_path.parent
        rerun_match = RERUN_RE.search(str(rerun_dir.relative_to(base_dir)))
        if not trial_match or not rerun_match:
            continue

        trial_idx = int(trial_match.group(1))
        rerun_idx = int(rerun_match.group(1))

        with result_path.open() as fp:
            payload = json.load(fp)

        has_max_prefix = any(k.startswith("max_") for k in payload)
        has_min_prefix = any(k.startswith("min_") for k in payload)

        # Single-direction runs (--query-direction maximize|minimize) store
        # un-prefixed keys plus a 'query_direction' field. Treat them as the
        # corresponding side with an empty prefix; the opposite side stays
        # empty, which renders as no dots on that half of each trial slot.
        single_direction = payload.get("query_direction")
        if not has_max_prefix and not has_min_prefix:
            if single_direction == "maximize":
                has_max_prefix = True
                max_prefix = ""
                has_min_prefix = False
                min_prefix = ""
            elif single_direction == "minimize":
                has_max_prefix = False
                max_prefix = ""
                has_min_prefix = True
                min_prefix = ""
            else:
                continue
        else:
            max_prefix = "max_" if has_max_prefix else ""
            min_prefix = "min_" if has_min_prefix else ""

        has_max = has_max_prefix
        has_min = has_min_prefix

        variable_names = _get_variable_names(payload, max_prefix if has_max else min_prefix)

        record = {
            "trial": trial_idx,
            "rerun": rerun_idx,
            "path": rel,
        }

        gt_upper = None
        gt_lower = None
        if has_max:
            gl, gu = _extract_gt_bounds(payload, max_prefix)
            if gu is not None:
                gt_upper = gu
            if gl is not None:
                gt_lower = gl
        if has_min:
            gl, gu = _extract_gt_bounds(payload, min_prefix)
            if gu is not None and gt_upper is None:
                gt_upper = gu
            if gl is not None:
                gt_lower = gl
        record["gt_upper_bound"] = gt_upper
        record["gt_lower_bound"] = gt_lower

        if method == "direct":
            if has_max:
                record["estimated_upper"] = _extract_upper_lower_direct(
                    payload, max_prefix, table_type
                )
            if has_min:
                record["estimated_lower"] = _extract_upper_lower_direct(
                    payload, min_prefix, table_type
                )
        else:
            if has_max:
                _, upper = _extract_upper_lower_formula(
                    payload, max_prefix, table_type, do_vars, query_vars, variable_names
                )
                record["estimated_upper"] = upper
            if has_min:
                lower, _ = _extract_upper_lower_formula(
                    payload, min_prefix, table_type, do_vars, query_vars, variable_names
                )
                record["estimated_lower"] = lower

        if has_max:
            record["kl_upper"] = _extract_kl(payload, max_prefix, result_type, table_type)
        if has_min:
            record["kl_lower"] = _extract_kl(payload, min_prefix, result_type, table_type)

        records.append(record)

    return records


def _median(values):
    vals = sorted(v for v in values if v is not None)
    n = len(vals)
    if n == 0:
        return None
    if n % 2 == 1:
        return vals[n // 2]
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def summarize_trials(records, outlier_threshold=None):
    """Group records by trial and optionally drop DGP-outlier reruns.

    A rerun is flagged as an outlier when its empirical ground-truth query
    bound (val_gt_query_max / val_gt_query_min) deviates from the per-trial
    median by more than outlier_threshold. This catches reruns that were
    generated from a different synthetic DGP (e.g. when the upstream
    RNG-seeding bug caused the data resample loop to pick a different seed).

    Returns (summarized_trials, dropped_records). dropped_records is a list
    of (trial, rerun, side, reason) tuples for logging.
    """
    # First pass: bucket records by trial so we can compute per-trial medians.
    per_trial_records = {}
    for r in records:
        per_trial_records.setdefault(r["trial"], []).append(r)

    dropped = []
    trials = {}

    for trial, recs in per_trial_records.items():
        gt_uppers = [r.get("gt_upper_bound") for r in recs]
        gt_lowers = [r.get("gt_lower_bound") for r in recs]
        med_upper = _median(gt_uppers)
        med_lower = _median(gt_lowers)

        trials[trial] = {
            "trial": trial,
            "gt_upper_bound": med_upper,
            "gt_lower_bound": med_lower,
            "estimated_upper": [],
            "estimated_lower": [],
            "upper_paths": [],
            "lower_paths": [],
            "dropped_upper": 0,
            "dropped_lower": 0,
        }

        for r in recs:
            upper_is_outlier = False
            lower_is_outlier = False
            if outlier_threshold is not None and outlier_threshold > 0:
                gu = r.get("gt_upper_bound")
                gl = r.get("gt_lower_bound")
                if gu is not None and med_upper is not None and abs(gu - med_upper) > outlier_threshold:
                    upper_is_outlier = True
                if gl is not None and med_lower is not None and abs(gl - med_lower) > outlier_threshold:
                    lower_is_outlier = True

            if r.get("estimated_upper") is not None and not upper_is_outlier:
                trials[trial]["estimated_upper"].append(r["estimated_upper"])
                trials[trial]["upper_paths"].append({
                    "rerun": r["rerun"],
                    "value": r["estimated_upper"],
                    "path": r["path"],
                    "kl": r.get("kl_upper"),
                })
            elif r.get("estimated_upper") is not None and upper_is_outlier:
                trials[trial]["dropped_upper"] += 1
                dropped.append((trial, r["rerun"], "upper",
                                "gt_upper={:.4f} deviates from trial median {:.4f} by {:.4f} (> {:.3f})".format(
                                    r["gt_upper_bound"], med_upper,
                                    abs(r["gt_upper_bound"] - med_upper),
                                    outlier_threshold)))

            if r.get("estimated_lower") is not None and not lower_is_outlier:
                trials[trial]["estimated_lower"].append(r["estimated_lower"])
                trials[trial]["lower_paths"].append({
                    "rerun": r["rerun"],
                    "value": r["estimated_lower"],
                    "path": r["path"],
                    "kl": r.get("kl_lower"),
                })
            elif r.get("estimated_lower") is not None and lower_is_outlier:
                trials[trial]["dropped_lower"] += 1
                dropped.append((trial, r["rerun"], "lower",
                                "gt_lower={:.4f} deviates from trial median {:.4f} by {:.4f} (> {:.3f})".format(
                                    r["gt_lower_bound"], med_lower,
                                    abs(r["gt_lower_bound"] - med_lower),
                                    outlier_threshold)))

    summarized = []
    for trial in sorted(trials):
        row = trials[trial]
        for side in ("upper", "lower"):
            vals = row["estimated_{}".format(side)]
            if vals:
                mean = sum(vals) / len(vals)
                var = sum((v - mean) ** 2 for v in vals) / len(vals)
                row["estimated_{}_mean".format(side)] = mean
                row["estimated_{}_std".format(side)] = math.sqrt(var)
                if side == "upper":
                    row["estimated_upper_max"] = max(vals)
                else:
                    row["estimated_lower_min"] = min(vals)
            else:
                row["estimated_{}_mean".format(side)] = None
                row["estimated_{}_std".format(side)] = None
        summarized.append(row)
    return summarized, dropped


def build_svg(trials, exp_name, result_type, table_type, method, show_kl=False):
    width = 980
    height = 640
    margin_top = 50
    margin_right = 30
    margin_bottom = 56
    margin_left = 76
    inner_w = width - margin_left - margin_right
    inner_h = height - margin_top - margin_bottom
    band = inner_w / max(len(trials), 1)
    slot_width = min(92.0, band * 0.62)
    upper_offset = -slot_width / 2.0
    lower_offset = slot_width / 2.0
    title = "{} ({}, {}, {})".format(exp_name, result_type, table_type, method)

    def yp(value):
        return margin_top + (1.0 - value) * inner_h

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" viewBox="0 0 {} {}">'.format(
            width, height, width, height
        ),
        '<rect width="{}" height="{}" fill="#ffffff"/>'.format(width, height),
        '<text x="{}" y="20" text-anchor="middle" fill="#666666" font-family="IBM Plex Mono, monospace" font-size="13" font-weight="600">{}</text>'.format(
            width / 2.0, title
        ),
    ]

    for i in range(11):
        value = i / 10.0
        py = yp(value)
        parts.append(
            '<line x1="{}" x2="{}" y1="{:.2f}" y2="{:.2f}" stroke="rgba(0,0,0,0.10)" stroke-width="1"/>'.format(
                margin_left, width - margin_right, py, py
            )
        )
        parts.append(
            '<text x="{}" y="{:.2f}" text-anchor="end" fill="#666666" font-family="IBM Plex Mono, monospace" font-size="11">{:.1f}</text>'.format(
                margin_left - 12, py + 4, value
            )
        )

    parts.append(
        '<text x="32" y="{:.2f}" text-anchor="middle" transform="rotate(-90 32 {:.2f})" fill="#666666" font-family="IBM Plex Mono, monospace" font-size="11">query probability</text>'.format(
            margin_top + inner_h / 2.0, margin_top + inner_h / 2.0
        )
    )

    for idx, trial in enumerate(trials):
        cx = margin_left + band * idx + band / 2.0
        upper_x = cx + upper_offset
        lower_x = cx + lower_offset

        if idx < len(trials) - 1:
            divider_x = cx + band / 2.0
            parts.append(
                '<line x1="{:.2f}" x2="{:.2f}" y1="{}" y2="{}" stroke="rgba(0,0,0,0.05)" stroke-width="1"/>'.format(
                    divider_x, divider_x, margin_top - 6, margin_top + inner_h + 10
                )
            )

        trial_label = "trial {}".format(trial["trial"])
        dropped_total = trial.get("dropped_upper", 0) + trial.get("dropped_lower", 0)
        if dropped_total > 0:
            trial_label = "{} (-{})".format(trial_label, dropped_total)
        parts.append(
            '<text x="{:.2f}" y="{}" text-anchor="middle" fill="#111111" font-family="IBM Plex Mono, monospace" font-size="12">{}</text>'.format(
                cx, height - 8, trial_label
            )
        )
        parts.append(
            '<text x="{:.2f}" y="{}" text-anchor="middle" fill="#666666" font-family="IBM Plex Mono, monospace" font-size="10">upper</text>'.format(
                upper_x, height - 24
            )
        )
        parts.append(
            '<text x="{:.2f}" y="{}" text-anchor="middle" fill="#666666" font-family="IBM Plex Mono, monospace" font-size="10">lower</text>'.format(
                lower_x, height - 24
            )
        )

        gt_upper = trial.get("gt_upper_bound")
        gt_lower = trial.get("gt_lower_bound")
        if gt_upper is not None:
            py = yp(gt_upper)
            parts.append(
                '<line x1="{:.2f}" x2="{:.2f}" y1="{:.2f}" y2="{:.2f}" stroke="#ff5d73" stroke-width="4" stroke-linecap="round"/>'.format(
                    upper_x - slot_width / 2, upper_x + slot_width / 2, py, py
                )
            )
            parts.append(
                '<text x="{:.2f}" y="{:.2f}" text-anchor="middle" fill="#ff5d73" font-family="IBM Plex Mono, monospace" font-size="9">{:.4f}</text>'.format(
                    upper_x, py - 8, gt_upper
                )
            )
        if gt_lower is not None:
            py = yp(gt_lower)
            parts.append(
                '<line x1="{:.2f}" x2="{:.2f}" y1="{:.2f}" y2="{:.2f}" stroke="#5da9ff" stroke-width="4" stroke-linecap="round"/>'.format(
                    lower_x - slot_width / 2, lower_x + slot_width / 2, py, py
                )
            )
            parts.append(
                '<text x="{:.2f}" y="{:.2f}" text-anchor="middle" fill="#5da9ff" font-family="IBM Plex Mono, monospace" font-size="9">{:.4f}</text>'.format(
                    lower_x, py - 8, gt_lower
                )
            )

        for row in trial.get("upper_paths", []):
            n_paths = len(trial.get("upper_paths", []))
            jitter = (row["rerun"] - (n_paths - 1) / 2.0) * 10.0
            dot_cx = upper_x + jitter
            dot_cy = yp(row["value"])
            parts.append(
                '<circle cx="{:.2f}" cy="{:.2f}" r="3.8" fill="rgba(124,124,124,0.72)"/>'.format(
                    dot_cx, dot_cy
                )
            )
            if show_kl and row.get("kl") is not None:
                kl_val = row["kl"]
                kl_str = "{:.4f}".format(kl_val) if kl_val < 1 else "{:.2f}".format(kl_val)
                parts.append(
                    '<text x="{:.2f}" y="{:.2f}" text-anchor="middle" fill="rgba(100,100,100,0.85)" '
                    'font-family="IBM Plex Mono, monospace" font-size="7">{}</text>'.format(
                        dot_cx, dot_cy + 10, kl_str
                    )
                )
        for row in trial.get("lower_paths", []):
            n_paths = len(trial.get("lower_paths", []))
            jitter = (row["rerun"] - (n_paths - 1) / 2.0) * 10.0
            dot_cx = lower_x + jitter
            dot_cy = yp(row["value"])
            parts.append(
                '<circle cx="{:.2f}" cy="{:.2f}" r="3.8" fill="rgba(124,124,124,0.72)"/>'.format(
                    dot_cx, dot_cy
                )
            )
            if show_kl and row.get("kl") is not None:
                kl_val = row["kl"]
                kl_str = "{:.4f}".format(kl_val) if kl_val < 1 else "{:.2f}".format(kl_val)
                parts.append(
                    '<text x="{:.2f}" y="{:.2f}" text-anchor="middle" fill="rgba(100,100,100,0.85)" '
                    'font-family="IBM Plex Mono, monospace" font-size="7">{}</text>'.format(
                        dot_cx, dot_cy + 10, kl_str
                    )
                )

    parts.append("</svg>")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Plot PAG query bounds across trials.")
    parser.add_argument(
        "--exp",
        required=True,
        nargs="+",
        help=(
            "experiment folder(s). Pass one for the standard single-dir plot. "
            "Pass multiple to merge records (e.g. a minimize-only run + a "
            "maximize-only run rendered as one combined upper/lower plot)."
        ),
    )
    parser.add_argument(
        "--result",
        choices=["best", "final"],
        default="final",
        help="which result file to read: 'best' (best_result.json) or 'final' (finalvalidation_result.json)",
    )
    parser.add_argument(
        "--table",
        choices=["sampled", "exact"],
        default="exact",
        help="which probability table estimate to use: 'sampled' or 'exact'",
    )
    parser.add_argument(
        "--method",
        choices=["direct", "formula"],
        default="direct",
        help=(
            "'direct': use the directly computed interventional probability. "
            "'formula': use the formula-based bound from the probability table."
        ),
    )
    parser.add_argument(
        "--query-do",
        nargs="+",
        default=["X=1"],
        help="intervention specification, e.g. X=1 (only needed for --method formula)",
    )
    parser.add_argument(
        "--query-target",
        nargs="+",
        default=["Y=1"],
        help="query target specification, e.g. Y=1 (only needed for --method formula)",
    )
    parser.add_argument(
        "--show-kl",
        action="store_true",
        default=False,
        help="annotate each model estimation dot with its KL divergence",
    )
    parser.add_argument(
        "--outlier-threshold",
        type=float,
        default=0.03,
        help=(
            "drop reruns whose empirical GT query bound deviates from the"
            " per-trial median by more than this absolute amount. Catches"
            " reruns that trained on a different synthetic DGP due to the"
            " upstream CTM RNG-seeding bug. Set to 0 to disable filtering."
        ),
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]

    base_dirs = []
    for exp in args.exp:
        bd = Path(exp)
        if not bd.is_absolute():
            bd = repo_root / bd
        base_dirs.append(bd)

    exp_name = "+".join(bd.name for bd in base_dirs)
    do_vars = _parse_var_val_pairs(args.query_do)
    query_vars = _parse_var_val_pairs(args.query_target)

    records = []
    per_dir_counts = []
    for bd in base_dirs:
        recs = load_results(bd, args.result, args.table, args.method, do_vars, query_vars)
        per_dir_counts.append((bd, len(recs)))
        records.extend(recs)

    if not records:
        searched = ", ".join(str(bd) for bd in base_dirs)
        raise SystemExit(
            "No result files found under {}. "
            "Looking for: **/trial=*/*/{}.".format(
                searched,
                "best_result.json" if args.result == "best" else "finalvalidation_result.json",
            )
        )

    if len(base_dirs) > 1:
        for bd, count in per_dir_counts:
            print("loaded {} record(s) from {}".format(count, bd))

    threshold = args.outlier_threshold if args.outlier_threshold > 0 else None
    trials, dropped = summarize_trials(records, outlier_threshold=threshold)

    if dropped:
        print("dropped {} outlier rerun(s) (threshold={}):".format(len(dropped), args.outlier_threshold))
        for trial, rerun, side, reason in dropped:
            print("  trial={} rerun={} {}: {}".format(trial, rerun, side, reason))

    stem = "{}_{}_{}_{}_bounds".format(exp_name, args.result, args.table, args.method)
    svg_path = base_dirs[0] / "{}.svg".format(stem)
    svg_path.write_text(build_svg(trials, exp_name, args.result, args.table, args.method, show_kl=args.show_kl))
    print("wrote", svg_path)


if __name__ == "__main__":
    main()
