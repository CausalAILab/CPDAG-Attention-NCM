#!/usr/bin/env bash
# Alternating optimization (Proposal 1) on the A1+A2 baseline.
#
# This branch (claude/alternating-optimization) forked from the A1+A2 checkpoint
# ab37c29 -- it does NOT have the straight-through estimator, so
# --adjacency-estimator / --adjacency-hard-threshold are absent. Soft-sigmoid
# adjacency is what's used.
#
# The new knobs are:
#   --alternate-w-every-n-steps N : every Nth step is W-only; others are
#                                   theta-only. 0 disables (plain joint update).
#   --w-only-lr LR                : optional separate LR for edge_logits; if
#                                   omitted edge_logits uses --lr.
#
# The theory: the ST/all-routes experiments showed W's gradient being swamped
# by theta in the joint optimizer -- all four edge gradients moved in the same
# direction regardless of --query-direction. Alternating decouples them: W's
# gradient is the only one applied on W-only steps, and theta stops racing
# ahead on those steps.
set -euxo pipefail

python -m src.pag_main pag_alt_dag5 \
  --synthetic-rows 10000 --graph chain --trial [1] \
  --batch-size 256 --lr 1e-3 \
  --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5 \
  --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-7 \
  --patience 250 --dagma-s 1.0 --lambda-dag 5 --lambda-l1 0.0 \
  --lambda-collider 0.0 \
  --gate-floor 0 \
  --adjacency-normalization none \
  --alternate-w-every-n-steps 20 \
  --w-only-lr 5e-3 \
  --freeze-dag-when-stable --freeze-dag-min-epochs 30 \
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3 \
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 400 \
  --validation-exact-mc-samples 10000 \
  --query-do X=1 --query-target Y=1 --query-direction minimize \
  --query-grad-route all \
  --pre-freeze-lam-mode dual --post-freeze-lam-mode dual \
  --query-dual-update-freq batch --query-dual-nll-ema-alpha 0.9 \
  --query-lam-init 5.0 --query-lam-lr 0.05 --query-lam-cap 10 \
  --post-freeze-dual-init 0.1 --post-freeze-dual-lr 0.0005 --post-freeze-dual-cap 0.1 \
  --nll-constraint-target auto \
  --pre-freeze-nll-constraint-slack 0.10 --post-freeze-nll-constraint-slack 0.02 \
  --nll-constraint-warmup-epochs 10 \
  --dag-constraint notears --gpu 3 \
  2>&1 | tee ALT_min.log
