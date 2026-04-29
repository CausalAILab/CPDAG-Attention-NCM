#!/usr/bin/env bash

set -euxo pipefail


args=(
  # Load the precomputed backdoor dataset shipped under
  # dat/paper_bound_datasets/graph=backdoor-n_samples=10000-dim=1-trial_index=*
  # The pipeline will also pick up that directory's
  # backdoor_ground_truth_bounds.json so validation logging compares against
  # the true population-level P(Y=1 | do(X=0)) bounds rather than a
  # finite-sample estimate.
  --load-paper-bound-dataset
  --synthetic-rows 10000 --graph backdoor --trial "[1]"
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
  --reinforce-collider-weight 0
  --freeze-dag-when-stable --freeze-dag-min-epochs 150
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.8 --freeze-dag-order-confidence 0.8
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 600
  --freeze-dag-nll-slack 0.04
  --query-for-freeze
  --post-freeze-max-epochs 50
  --validation-exact-mc-samples 10000
  --query-do X=0 --query-target Y=1 --query-direction minimize

  # --- pre-freeze: dual (A2 dual ascent); post-freeze: schedule (log-linear decay) ---
  --pre-freeze-lam-mode dual --post-freeze-lam-mode schedule
  --query-lam-init 30.0 --query-lam-lr 0.5 --query-lam-cap 35.0 --query-lam-floor 0.01
  --query-lam-grow-rate 0.05
  --query-dual-update-freq epoch --query-dual-nll-ema-alpha 0.9
  --post-freeze-query-lam-init 0.1 --post-freeze-query-lam-min 0.01
  --post-freeze-query-lam-decay-epochs 100

  --nll-constraint-target auto
  --pre-freeze-nll-constraint-slack 0.10 --post-freeze-nll-constraint-slack 0.02
  --nll-constraint-warmup-epochs 10
  --max-epochs 600
  --dag-constraint dagma --gpu 0
)

python -m src.pag_main pag_reinforce_backdoor "${args[@]}" 2>&1 | tee REINFORCE_backdoor.log
