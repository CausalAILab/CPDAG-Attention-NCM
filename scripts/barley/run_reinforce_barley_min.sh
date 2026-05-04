#!/usr/bin/env bash

# Min-direction barley REINFORCE run.
#
# Same as run_reinforce_barley.sh but with --query-direction minimize.
# Targets the LOWER bound P(protein=1 | do(sort=0, saatid=0)) = 0.1616.
# The min direction needs Pa(sort) = {srtprot} and Pa(saatid) = {frspdag}
# to recover the adjusted estimate 0.1616 (matches GT
# `true_adjusted_srtprot_frspdag`). All other Pa choices give estimates
# in [0.40, 0.65] which is much further from the lower bound.
#
# Usage:
#   GPU=N bash scripts/barley/run_reinforce_barley_min.sh

set -euxo pipefail

GPU="${GPU:-1}"
EXP_NAME="${EXP_NAME:-pag_reinforce_barley_v1_min}"

args=(
  --load-paper-bound-dataset
  --synthetic-rows 1000000 --train-subsample 100000
  --graph barley --trial "[1]"
  --rerun 1
  --parent-adj
  --batch-size 512 --lr 1e-3
  --mc-sample-size 32
  --num-workers 8
  --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5
  --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-7
  --patience 250 --dagma-s 1.0 --lambda-dag 0.0 --lambda-l1 0.0
  --lambda-collider 0.0
  --gate-floor 0
  --adjacency-normalization none
  --struct-grad reinforce
  --reinforce-baseline-alpha 0.9
  --reinforce-nll-dual-init 6.0 --reinforce-nll-dual-lr 0.5 --reinforce-nll-dual-cap 50.0
  --reinforce-nll-dual-floor 0.1
  --reinforce-collider-weight 0

  --order-entropy-bonus 0.05 --order-entropy-anneal-epochs 500

  --max-epochs 1000
  --freeze-dag-when-stable --freeze-dag-min-epochs 300
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.5 --freeze-dag-order-confidence 0.0
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 1000
  # NLL slack relaxed: 0.06 was chain-dim-1 territory; for 48 binary vars
  # the small CPD head won't fit to within 0.06 of empirical entropy.
  # 1.5 is a realistic gate -- still meaningfully tighter than the
  # marginal-only floor (which sits ~12 nats above target).
  --freeze-dag-nll-slack 1.5
  --query-for-freeze
  --post-freeze-max-epochs 200

  --validation-exact-mc-samples 0
  --validation-sample-count 10000
  --check-val-every-n-epoch 5
  --log-every-n-steps 50

  --query-loss-mode sampled --query-sampled-n 4000

  # ----- minimize direction -----
  --query-do "sort=0,saatid=0" --query-target protein=1 --query-direction minimize

  --pre-freeze-lam-mode dual --post-freeze-lam-mode schedule
  --query-lam-init 10.0 --query-lam-lr 0.5 --query-lam-cap 15.0 --query-lam-floor 0.01
  --query-lam-grow-rate 0.05
  --query-dual-update-freq epoch --query-dual-nll-ema-alpha 0.9
  --post-freeze-query-lam-init 0.1 --post-freeze-query-lam-min 0.01
  --post-freeze-query-lam-decay-epochs 100

  --nll-constraint-target auto
  --pre-freeze-nll-constraint-slack 0.10 --post-freeze-nll-constraint-slack 0.02
  --nll-constraint-warmup-epochs 10
  --dag-constraint dagma --gpu "${GPU}"
)

mkdir -p logs
LOG="logs/${EXP_NAME}.log"
echo "[barley min] EXP=${EXP_NAME} GPU=${GPU} log=${LOG}"
python -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "${LOG}"
