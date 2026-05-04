#!/usr/bin/env bash

# Post-freeze-only continuation of the existing barley REINFORCE run.
#
# Loads the best.ckpt produced by run_reinforce_barley.sh (which trained
# 460+ pre-freeze epochs and converged on Pa(SORT)~argmax=SORTTKV,
# Pa(SAATID)~argmax=DG25, an MEC-valid pick that matches the upper-bound
# adjusted estimate ~0.643), force-freezes the DAG on the first
# validation tick, and runs ONLY the post-freeze phase (200 epochs at
# lower LR, query lambda decayed schedule, NLL constraint tight).
#
# Why force-freeze: the original run got stuck at NLL ~ 23.5 (~12 nats
# above empirical entropy 11.4) because the small CPD head couldn't
# capture joint dependencies and freeze-dag-nll-slack=0.06 was too tight
# to ever fire. Force-freezing commits the current MAP DAG and lets the
# post-freeze schedule do its work without further structural sampling.
#
# Why a NEW EXP_NAME: the existing v1 output dir holds the long
# pre-freeze training. We don't want to clobber it.
#
# Usage:
#   GPU=1 bash scripts/barley/run_post_freeze_max.sh
#
# Inputs (must already exist):
#   out/pag_reinforce_barley_v1/barley/trial=1/0/checkpoints/best.ckpt

set -euxo pipefail

GPU="${GPU:-1}"
EXP_NAME="${EXP_NAME:-pag_reinforce_barley_v1_postfreeze_max}"

CKPT="out/pag_reinforce_barley_v1/barley/trial=1/0/checkpoints/best.ckpt"
if [ ! -f "${CKPT}" ]; then
  echo "missing checkpoint: ${CKPT}" >&2
  exit 1
fi

args=(
  --load-paper-bound-dataset
  --synthetic-rows 1000000 --train-subsample 100000
  --graph barley --trial "[1]"
  --rerun 1
  --parent-adj
  --load-checkpoint "${CKPT}"

  # Same model architecture as the source run -- must match for
  # state_dict compatibility.
  --batch-size 512 --lr 1e-3
  --mc-sample-size 32
  --num-workers 8

  # Post-freeze schedule (LR drop, plateau scheduler, etc).
  --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5
  --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-7

  --patience 250
  --dagma-s 1.0 --lambda-dag 0.0 --lambda-l1 0.0 --lambda-collider 0.0
  --gate-floor 0
  --adjacency-normalization none
  --struct-grad reinforce
  --reinforce-baseline-alpha 0.9
  --reinforce-nll-dual-init 6.0 --reinforce-nll-dual-lr 0.5 --reinforce-nll-dual-cap 50.0
  --reinforce-nll-dual-floor 0.1
  --reinforce-collider-weight 0

  # Force-freeze on the very first validation tick:
  #   - min_epochs 0     : eligibility starts immediately
  #   - max_epochs 1     : freeze fired by deadline (epoch_idx + 1 >= 1)
  #   - nll_slack 1e6    : disable NLL feasibility gate (the gate that
  #                        blocked our v1 run for 120 epochs)
  #   - edge/order conf 0: skip confidence gates
  --freeze-dag-when-stable
  --freeze-dag-min-epochs 0
  --freeze-dag-max-epochs 1
  --freeze-dag-window 1
  --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.0 --freeze-dag-order-confidence 0.0
  --freeze-dag-penalty-threshold 1e-4
  --freeze-dag-nll-slack 1000000

  --query-for-freeze
  --post-freeze-max-epochs 200

  # Trainer must run long enough to FIT (1 deadline-freeze epoch) +
  # post-freeze epochs. Set generously; post_freeze_max_epochs caps it.
  --max-epochs 250

  # Validate every epoch so freeze fires at the first tick.
  --check-val-every-n-epoch 1
  --log-every-n-steps 50

  --validation-exact-mc-samples 0
  --validation-sample-count 10000

  # Same query estimator as v1 (sampled, n=4000).
  --query-loss-mode sampled --query-sampled-n 4000
  --query-do "sort=0,saatid=0" --query-target protein=1 --query-direction maximize

  # Post-freeze schedule mode for lambda_query.
  --pre-freeze-lam-mode dual --post-freeze-lam-mode schedule
  --query-lam-init 10.0 --query-lam-lr 0.5 --query-lam-cap 15.0 --query-lam-floor 0.01
  --query-lam-grow-rate 0.05
  --query-dual-update-freq epoch --query-dual-nll-ema-alpha 0.9
  --post-freeze-query-lam-init 0.1 --post-freeze-query-lam-min 0.01
  --post-freeze-query-lam-decay-epochs 100

  --nll-constraint-target auto
  --pre-freeze-nll-constraint-slack 0.10 --post-freeze-nll-constraint-slack 0.02
  --nll-constraint-warmup-epochs 0

  --dag-constraint dagma --gpu "${GPU}"
)

mkdir -p logs
LOG="logs/${EXP_NAME}.log"
echo "[barley post-freeze] EXP=${EXP_NAME} GPU=${GPU} ckpt=${CKPT} log=${LOG}"
python -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "${LOG}"
