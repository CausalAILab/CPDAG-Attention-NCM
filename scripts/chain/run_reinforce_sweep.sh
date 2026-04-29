#!/usr/bin/env bash

# Sweep version of scripts/run_reinforce.sh.
# Runs trials 0-4 x 5 reruns (25 trial/rerun combos) for the chain graph,
# loading the precomputed paper-bound datasets under
# dat/paper_bound_datasets/graph=chain-n_samples=10000-dim=1-trial_index={0..4}
# (the regenerated chain datasets that match the bound-gap criteria).
# Each combo trains BOTH a maximize and a minimize model into trial=N/R/,
# producing one finalvalidation_result.json per (trial, rerun) with max_ /
# min_ prefixed keys (consumed natively by scripts/plot_pag_bounds.py).
# Uses --skip-existing so it can be resumed on failure.
# Override EXP_NAME to write to a different output dir, GPU to pick a device.

set -euxo pipefail

EXP_NAME="${EXP_NAME:-pag_reinforce_chain_sweep_v3}"
# TRIAL_SPEC is forwarded as the value of --trial. Defaults to 5 (i.e. trials
# 0,1,2,3,4). Override with e.g. TRIAL_SPEC='[2]' to run only trial 2 for
# smoke tests.
TRIAL_SPEC="${TRIAL_SPEC:-5}"
# QUERY_DIRECTION is forwarded as the value of --query-direction. Defaults
# to 'both' so each (trial, rerun) emits both max_/min_-prefixed keys in a
# single finalvalidation_result.json. Override with 'minimize' or 'maximize'
# to limit the run to a single direction.
QUERY_DIRECTION="${QUERY_DIRECTION:-both}"

# --- Auto-extract the canonical query from the precomputed GT JSON, and
# verify that data files exist for every trial so we LOAD data rather than
# silently re-generate it via CTM (which would desynchronise from the GT
# bounds). The helper exits non-zero with a descriptive error if anything
# is wrong.
SCRIPT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QUERY_INFO=$(python "${SCRIPT_ROOT}/_query_from_metadata.py" chain 5 10000 1)
eval "${QUERY_INFO}"
echo "[chain sweep] auto-detected query: do=${DO} target=${TARGET}"

# --- lambda_query strategy ---
# Original schedule-mode block (kept here for easy revert). To switch back:
# move the "dual+schedule" block below into args=() and use these instead.
#   --pre-freeze-lam-mode schedule --post-freeze-lam-mode schedule
#   --pre-freeze-query-lam-init 5.0 --pre-freeze-query-lam-min 5.0
#   --pre-freeze-query-lam-decay-epochs 200
#   --post-freeze-query-lam-init 1.0 --post-freeze-query-lam-min 1.0
#   --post-freeze-query-lam-decay-epochs 50

args=(
  --load-paper-bound-dataset
  --synthetic-rows 10000 --graph chain
  --trial "${TRIAL_SPEC}" --rerun 5
  --paper-bound-dataset-dim 1
  --batch-size 256 --lr 1e-3
  --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5
  --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-7
  --patience 250 --dagma-s 1.0 --lambda-dag 0.3 --lambda-l1 0.0
  --lambda-collider 0.0
  --gate-floor 0
  --adjacency-normalization none
  --struct-grad reinforce
  --reinforce-baseline-alpha 0.9
  --reinforce-nll-dual-init 6.0 --reinforce-nll-dual-lr 0.5 --reinforce-nll-dual-cap 50.0
  --reinforce-nll-dual-floor 0.1
  --reinforce-collider-weight 1
  # --- freeze gate config (v2) ---
  # min_epochs raised 150 -> 250: gives structural learning time to settle
  # before any freeze can fire (matches the backdoor sweep config).
  # edge/order-confidence dropped from 0.8 -> 0.5 / 0.0 (trivially passing).
  # In REINFORCE mode the override-adjacency context makes
  # _structure_confidence short-circuit to (1.0, 1.0) during validation, so
  # the 0.8 gates were already not enforcing anything. Setting them to
  # 0.5 / 0.0 makes the disabling explicit. The remaining gates
  # (min_epochs + map_dag_stable + NLL slack) carry the load.
  # nll-slack raised 0.04 -> 0.06: with query lambda continually pulling
  # away from MLE, NLL settles slightly above target; tighter slack made
  # freeze never fire.
  --freeze-dag-when-stable --freeze-dag-min-epochs 250
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.5 --freeze-dag-order-confidence 0.0
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 600
  --freeze-dag-nll-slack 0.06
  --on-error continue
  --query-for-freeze
  --post-freeze-max-epochs 50
  --validation-exact-mc-samples 10000
  # Query auto-extracted from chain_ground_truth_bounds.json above (DO/TARGET
  # env vars). load_paper_bound_ground_truth currently keys lookups only on
  # the do-value, NOT the target variable, so any sweep that picks a target
  # other than the one shipped in the GT JSON silently gets wrong GT bounds
  # (this is exactly what the old --query-do X=1 --query-target Z=1 setting
  # did for chain). Reading the canonical query from the metadata avoids
  # that whole class of mistake.
  --query-do "${DO}" --query-target "${TARGET}" --query-direction "${QUERY_DIRECTION}"

  # --- pre-freeze: dual (A2 dual ascent); post-freeze: schedule (log-linear decay) ---
  --pre-freeze-lam-mode dual --post-freeze-lam-mode schedule
  --query-lam-init 10.0 --query-lam-lr 0.5 --query-lam-cap 15.0 --query-lam-floor 0.01
  --query-lam-grow-rate 0.05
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
