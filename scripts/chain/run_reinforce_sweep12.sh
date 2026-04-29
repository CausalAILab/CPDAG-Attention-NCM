#!/usr/bin/env bash

# Sweep version of scripts/run_reinforce.sh.
# Runs trials 0-11 x 1 rerun (12 trial/rerun combos) with --query-direction
# both, so each combo trains one maximize model and one minimize model into
# maximize/ and minimize/ subdirs under trial=N/R/. 24 training runs total.
# Uses --skip-existing so it can be resumed on failure.
# Override EXP_NAME to write to a different output dir.

set -euxo pipefail

EXP_NAME="${EXP_NAME:-pag_reinforce_sweep12}"

# --- lambda_query strategy ---
# Original schedule-mode block (kept here for easy revert). To switch back:
# move the "dual+schedule" block below into args=() and use these instead.
#   --pre-freeze-lam-mode schedule --post-freeze-lam-mode schedule
#   --pre-freeze-query-lam-init 5.0 --pre-freeze-query-lam-min 5.0
#   --pre-freeze-query-lam-decay-epochs 200
#   --post-freeze-query-lam-init 1.0 --post-freeze-query-lam-min 1.0
#   --post-freeze-query-lam-decay-epochs 50

args=(
  --synthetic-rows 10000 --graph chain
  --trial 12 --rerun 1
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
  --freeze-dag-when-stable --freeze-dag-min-epochs 150
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.8 --freeze-dag-order-confidence 0.8
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 600
  --freeze-dag-nll-slack 0.04
  --on-error continue
  --query-for-freeze
  --post-freeze-max-epochs 50
  --validation-exact-mc-samples 10000
  --query-do X=1 --query-target Z=1 --query-direction both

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
  --dag-constraint dagma --gpu "${GPU:-5}"
  --skip-existing
)

mkdir -p logs
LOG_FILE="logs/${EXP_NAME}.log"

PYBIN="${PYBIN:-/home/yushupan/miniconda3/envs/ctfed/bin/python}"
"${PYBIN}" -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "${LOG_FILE}"
