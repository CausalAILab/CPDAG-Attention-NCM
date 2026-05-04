#!/usr/bin/env bash

# Capacity-bumped version of run_obs_nll_chain_dim8.sh (steps 1+2 from
# the obs-NLL fit-gap diagnosis):
#
# Original run plateaued at val_nll ~ 2.74 with floor H_emp + margin = 2.35
# (gap ~ 0.4 nats). Underfitting, not overfitting (train_nll ~ val_nll).
# Before falling back to AR-over-coords (the structural fix), try simply
# giving the existing per-coord-Bernoulli architecture more capacity:
#
#   1. Bigger U  : latent-dim 24 -> 48
#                  latent-mlp-hidden-dim 256 -> 512
#                  latent-mlp-layers 3 -> 4
#   2. Bigger T  : num-layers 1 -> 2
#                  num-heads 4 -> 8
#                  head-hidden-dim 64 -> 128
#                  mc-sample-size 64 -> 128
#
# Embed dim stays at 64 (token width). If the val_nll gap shrinks
# materially (closer to 2.4-2.5), capacity was the bottleneck. If it
# stays around 2.7+, the bottleneck is the per-coord-Bernoulli
# parametrization itself and we should move to AR-over-Z.
#
# Override EXP_NAME, GPU, TRIAL via env vars.

set -euxo pipefail

EXP_NAME="${EXP_NAME:-obs_nll_chain_dim8_big}"
TRIAL="${TRIAL:-[0]}"
GPU="${GPU:-0}"

DATA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/dat/high-dim/chain-hd"

args=(
  --load-paper-bound-dataset
  --paper-bound-dataset-root "${DATA_ROOT}"
  --synthetic-rows 100000 --graph chain
  --dim 8
  --trial "${TRIAL}" --rerun 1

  # --- (1) bigger U ---
  --latent-dim 48
  --latent-mlp-hidden-dim 512
  --latent-mlp-layers 4

  # --- (2) bigger T ---
  --embed-dim 64
  --num-layers 2
  --num-heads 8
  --head-hidden-dim 128
  --mc-sample-size 128

  # --- training ---
  --batch-size 256 --lr 1e-3
  --max-epochs 300
  --patience 300

  --mask-structure fixed
  --struct-grad reinforce

  # --- kill every non-NLL signal ---
  --lambda-dag 0 --lambda-l1 0 --lambda-collider 0
  --reinforce-nll-dual-init 0 --reinforce-nll-dual-lr 0 --reinforce-nll-dual-cap 0
  --reinforce-nll-dual-floor 0
  --reinforce-collider-weight 0
  --query-lam-init 0 --query-lam-lr 0 --query-lam-cap 0 --query-lam-floor 0
  --query-lam-grow-rate 0
  --pre-freeze-query-lam-init 0 --pre-freeze-query-lam-min 0
  --post-freeze-query-lam-init 0 --post-freeze-query-lam-min 0
  --order-entropy-bonus 0

  --nll-constraint-target auto
  --nll-constraint-target-margin 0.05
  --nll-constraint-slack 0.01

  --validation-sample-count 10000
  --validation-exact-mc-samples 0

  --dag-constraint dagma --gpu "${GPU}"
  --on-error raise
)

mkdir -p logs
LOG_FILE="logs/${EXP_NAME}.log"
PYBIN="${PYBIN:-python}"
"${PYBIN}" -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "${LOG_FILE}"

# What to look for:
#   * val_nll trajectory: if it gets close to H_emp ~ 2.30 (e.g. < 2.5),
#     capacity was the bottleneck and we can stop at this scale.
#   * val_sample_kl: the bigger run should drive this down toward 0
#     correspondingly (was plateauing ~ 0.35-0.45 before).
#   * If the trajectory still plateaus around 2.7, the per-coord-Bernoulli
#     parametrization is the real bottleneck -- move to the AR-over-Z head.
