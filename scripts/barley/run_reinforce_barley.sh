#!/usr/bin/env bash

# Single-trial REINFORCE run for the barley graph using --parent-adj.
#
# Data:
#   dat/barley-multi -> /local/eb/yushupan/pag-ncm-markovian-dat/barley-multi
#   Auto-selected by pag_main when --graph barley is set (no need to pass
#   --paper-bound-dataset-root).
#
#   Joint do = {sort=0, saatid=0}, outcome = protein=1.
#   Trial 1 ground-truth bounds (from ground_truth_bounds.json):
#     lower = 0.1616, upper = 0.6452, gap = 0.4836
#
# Sampler:
#   --parent-adj enables the cached Pa(x) -> Meek closure -> Dor-Tarsi
#   sampler. Two intervention components:
#     * sort   ({sort, sorttkv, srtprot, srtsize}) -> 4 candidates
#     * saatid ({saatid, dg25, frspdag, jordinf})  -> 3 candidates
#   The other 6 chain components are pre-extended via Dor-Tarsi (lowest-
#   index sink tie-break). 75 directed equivalence edges and 3 non-
#   intervention DAG edges are always present, plus 6 directed edges
#   sampled from the 12 (4 x 3) total scenarios per call.
#
# Validation:
#   - 48 binary vars -> 2^48 joint table is infeasible. Pipeline computes
#     per-variable Bernoulli marginal KL each val epoch as a diagnostic
#     log only (val_per_var_kl_mean, val_per_var_kl_max).
#   - Model selection (ModelCheckpoint) uses val_nll, NOT KL.
#
# Usage:
#   bash scripts/barley/run_reinforce_barley.sh
#   GPU=2 bash scripts/barley/run_reinforce_barley.sh
#   EXP_NAME=barley_dbg bash scripts/barley/run_reinforce_barley.sh

set -euxo pipefail

GPU="${GPU:-0}"
EXP_NAME="${EXP_NAME:-pag_reinforce_barley_v1}"

args=(
  --load-paper-bound-dataset
  # barley-multi only ships the n_samples=1000000 variant on disk; we
  # truncate to 100k rows after loading via --train-subsample. Empirical
  # CPDs at barley scale are saturated by ~50-100k samples, so this is
  # ~no-op for the NLL signal but ~10x fewer steps per epoch.
  --synthetic-rows 1000000 --train-subsample 100000
  --graph barley --trial "[1]"
  --rerun 1
  --parent-adj
  # batch=512 fits comfortably on H100 80GB with mc_sample_size=32.
  # Drop to 256 if you see OOM, raise to 1024+ if you have headroom.
  --batch-size 512 --lr 1e-3
  # mc_sample_size=32 is plenty for the NLL gradient on barley (default
  # 128 is overkill and 4x slower per step). Bump back to 64-128 if the
  # NLL noise is too high.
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

  # Order-entropy bonus: linear decay over 500 epochs (matches the long
  # pre-freeze horizon below).
  --order-entropy-bonus 0.05 --order-entropy-anneal-epochs 500

  # Pre-freeze: 1000 epochs max. Freeze cannot fire before epoch 300.
  # Post-freeze: 200 epochs max.
  --max-epochs 1000
  --freeze-dag-when-stable --freeze-dag-min-epochs 300
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.5 --freeze-dag-order-confidence 0.0
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 1000
  --freeze-dag-nll-slack 0.06
  --query-for-freeze
  --post-freeze-max-epochs 200

  --validation-exact-mc-samples 0
  --validation-sample-count 10000
  # Validate (and run all val-hook side effects: per-var-KL diagnostic,
  # ModelCheckpoint, EarlyStopping, freeze-when-stable check, dual-lambda
  # update) every 5 epochs instead of every epoch. Cuts val overhead 5x.
  # Step-level metric writes batched to every 50 steps (less tensorboard
  # I/O; doesn't affect training).
  --check-val-every-n-epoch 5
  --log-every-n-steps 50

  # ----------------------------------------------------------------
  # QUERY ESTIMATION  (NOTE: barley has 48 binary vars -> 2^45 free
  # coords once we condition on protein and do {sort, saatid}, so
  # exact enumeration is infeasible. We force the SAMPLED estimator
  # (ancestral rollouts -> empirical query frequency, log of mean,
  # non-differentiable; gradient flows only through the dual lambda).
  #
  # PERFORMANCE NOTE: this estimator runs (num_vars - num_do) = 46
  # ancestral forwards EVERY train step. Profiled cost on H100:
  #   sampled_n=1024: 434 ms/call;  sampled_n=4000: 510 ms/call.
  # The 46 small forwards are kernel-launch-bound, not compute-bound,
  # so 4000 is essentially free vs 1024. Use 4000 for a tighter bound.
  # ----------------------------------------------------------------
  --query-loss-mode sampled --query-sampled-n 4000
  --query-do "sort=0,saatid=0" --query-target protein=1 --query-direction maximize

  # Dual lambda_query for pre-freeze, schedule for post-freeze.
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
echo "[barley] EXP_NAME=${EXP_NAME} GPU=${GPU} log=${LOG}"
python -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "${LOG}"
