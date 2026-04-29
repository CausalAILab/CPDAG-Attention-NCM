#!/usr/bin/env bash

# Sweep variant of scripts/run_reinforce_sweep.sh.
# Keeps dual mode before freeze, but uses a more aggressive query lambda update.
# Uses --skip-existing so it can be resumed on failure.
# Override EXP_NAME to write to a different output dir.

set -euxo pipefail

EXP_NAME="${EXP_NAME:-pag_reinforce_sweep_dual_lr1_grow0p1}"

args=(
  --synthetic-rows 10000 --graph chain
  --trial [6, 7, 8, 9, 10, 11] --rerun 5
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
  --query-lam-init 10.0 --query-lam-lr 1 --query-lam-cap 15.0 --query-lam-floor 0.01
  --query-lam-grow-rate 0.1
  --query-dual-update-freq epoch --query-dual-nll-ema-alpha 0.9
  --post-freeze-query-lam-init 0.1 --post-freeze-query-lam-min 0.01
  --post-freeze-query-lam-decay-epochs 100

  --nll-constraint-target auto
  --pre-freeze-nll-constraint-slack 0.10 --post-freeze-nll-constraint-slack 0.02
  --nll-constraint-warmup-epochs 10
  --max-epochs 600
  --dag-constraint dagma --gpu "${GPU:-7}"
  --skip-existing
)

mkdir -p logs
LOG_FILE="logs/${EXP_NAME}.log"

PYBIN="${PYBIN:-/home/yushupan/miniconda3/envs/ctfed/bin/python}"
if [ ! -x "${PYBIN}" ]; then
  PYBIN="$(command -v python3 || command -v python)"
fi
"${PYBIN}" -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "${LOG_FILE}"
