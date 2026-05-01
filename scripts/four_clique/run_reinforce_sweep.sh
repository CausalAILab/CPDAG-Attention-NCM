#!/usr/bin/env bash

# Reinforce sweep for the 'four_clique' graph (4 vars: X, Y, Z, W).
#
# Loads precomputed paper-bound datasets under
# dat/paper_bound_datasets/graph=four_clique-n_samples=10000-dim=1-trial_index={0..4}
# and trains BOTH a maximize and a minimize model per (trial, rerun) into
# trial=N/R/, producing one finalvalidation_result.json with max_/min_-prefixed
# keys (consumed by scripts/plot_pag_bounds.py).
#
# Structural prior (encoded in src/pag/graphs.py 'four_clique'):
#   * NO forbidden directed edges. All 12 directed edges between
#     {X, Y, Z, W} are allowed; the model has to learn the structure
#     from data with no hard mask help.
#   * NO required edges and NO required colliders. lambda_collider is
#     therefore set to 0 (no required collider to enforce, and there is
#     no forbidden collider either).
#
# GT bound candidates for four_clique
# (multi_backdoor_adjustment + include_marginal_in_bounds):
#   {P(Y=1), P(Y=1|X=do), sum_z P(Y=1|X=do,Z=z) P(Z=z),
#    sum_w P(Y=1|X=do,W=w) P(W=w),
#    sum_{z,w} P(Y=1|X=do,Z=z,W=w) P(Z=z, W=w)}.
# Lower / upper = min / max over these five.
#
# Freeze gates use the v2 config (matches chain/backdoor/square sweeps):
#   * --freeze-dag-min-epochs       250
#   * --freeze-dag-edge-confidence  0.5  (trivially passing; see square sweep)
#   * --freeze-dag-order-confidence 0.0
#   * --freeze-dag-nll-slack        0.06
#
# Uses --skip-existing so it can be resumed on failure.
# Override EXP_NAME / GPU / TRIAL_SPEC / QUERY_DIRECTION via env vars.

set -euxo pipefail

EXP_NAME="${EXP_NAME:-pag_reinforce_four_clique_sweep_v3}"
TRIAL_SPEC="${TRIAL_SPEC:-5}"
QUERY_DIRECTION="${QUERY_DIRECTION:-both}"

# --- Auto-extract canonical query and verify data files exist (load,
# don't regenerate). Helper exits non-zero if anything is missing /
# inconsistent across trials.
SCRIPT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QUERY_INFO=$(python "${SCRIPT_ROOT}/_query_from_metadata.py" four_clique 5 10000 1)
eval "${QUERY_INFO}"
echo "[four_clique sweep] auto-detected query: do=${DO} target=${TARGET}"

args=(
  --load-paper-bound-dataset
  --synthetic-rows 10000 --graph four_clique
  --trial "${TRIAL_SPEC}" --rerun 3
  --paper-bound-dataset-dim 1
  --batch-size 256 --lr 1e-3
  --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5
  --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-7
  --patience 250 --dagma-s 1.0 --lambda-dag 0.3 --lambda-l1 0.0
  # No required / forbidden colliders for four_clique => lambda_collider=0.
  --lambda-collider 0.0
  --gate-floor 0
  --adjacency-normalization none
  --struct-grad reinforce
  --reinforce-baseline-alpha 0.9
  --reinforce-nll-dual-init 6.0 --reinforce-nll-dual-lr 0.5 --reinforce-nll-dual-cap 50.0
  --reinforce-nll-dual-floor 0.1
  # The hardcoded REINFORCE collider-flag in pipeline.py uses chain-shaped
  # indices and is not meaningful for four_clique. Keep this off.
  --reinforce-collider-weight 0
  # --- freeze gate config (v2) ---
  --freeze-dag-when-stable --freeze-dag-min-epochs 250
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.5 --freeze-dag-order-confidence 0.0
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 600
  --freeze-dag-nll-slack 0.06
  --on-error continue
  --query-for-freeze
  --post-freeze-max-epochs 50
  --validation-exact-mc-samples 10000
  --query-do "${DO}" --query-target "${TARGET}" --query-direction "${QUERY_DIRECTION}"

  # --- order-entropy bonus on order_logits (REINFORCE pre-freeze only) ---
  # 4! = 24 topological orders. Use the same 5.0 magnitude as the square
  # sweep with anneal=250 to match raised --freeze-dag-min-epochs.
  --order-entropy-bonus 5 --order-entropy-anneal-epochs 250

  # --- pre-freeze: dual; post-freeze: schedule ---
  --pre-freeze-lam-mode dual --post-freeze-lam-mode schedule
  --query-lam-init 10.0 --query-lam-lr 0.5 --query-lam-cap 20.0 --query-lam-floor 0.01
  --query-lam-grow-rate 0.10
  --query-dual-update-freq epoch --query-dual-nll-ema-alpha 0.9
  --post-freeze-query-lam-init 0.1 --post-freeze-query-lam-min 0.01
  --post-freeze-query-lam-decay-epochs 100

  --nll-constraint-target auto
  --pre-freeze-nll-constraint-slack 0.10 --post-freeze-nll-constraint-slack 0.02
  --nll-constraint-warmup-epochs 10
  --max-epochs 600
  --dag-constraint dagma --gpu "${GPU:-0}"
  --skip-existing
)

mkdir -p logs
LOG_FILE="logs/${EXP_NAME}.log"

PYBIN="${PYBIN:-python}"
"${PYBIN}" -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "${LOG_FILE}"
