#!/usr/bin/env bash
# Tune sweep for REINFORCE DAG search.
#
# Baseline: scripts/run_reinforce.sh with
#     --reinforce-collider-weight 2.0
#     --reinforce-nll-dual-init   2.0
#     --lambda-collider 1.0  --query-target Z=1  --query-direction minimize
#
# Why these two knobs:
#   * --reinforce-collider-weight is the HARD collider penalty inside the
#     reward; it shapes which DAGs survive the REINFORCE update at all.
#     --lambda-collider only touches sigmoid(edge_logits), not the actual
#     sampled DAG, so it has far less leverage under struct_grad=reinforce.
#   * --reinforce-nll-dual-init sets how quickly the NLL constraint bites.
#     Too low -> query dominates, NLL explodes, sampler drifts; too high ->
#     NLL penalty swamps query signal, sampler never explores.
#
# Layout:
#   GPU 5: 1D sweep over --reinforce-collider-weight in {0.5, 1.0, 4.0, 8.0}
#          with --reinforce-nll-dual-init fixed at 2.0
#   GPU 6: 1D sweep over --reinforce-nll-dual-init   in {0.5, 1.0, 5.0, 10.0}
#          with --reinforce-collider-weight fixed at 2.0
#   Both sweeps run in parallel (one GPU each, 4 trials each, sequential
#   within a GPU).
#
# Experiment names: pag_reinforce_tune_colw{VAL}_nll{VAL}, so checkpoints and
# out/ logs land in distinct directories.
#
# To add a third knob (e.g. --lr or --lambda-collider), copy one of the GPU
# subshells and extend. Don't stack two runs on the same GPU; each trial
# wants the whole card for marginal_log_prob MC sampling.
set -euo pipefail

mkdir -p logs

run_one() {
  local gpu=$1 name=$2 col_w=$3 nll_init=$4
  python -m src.pag_main "$name" \
    --synthetic-rows 10000 --graph chain --trial '[1]' \
    --batch-size 256 --lr 1e-3 \
    --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5 \
    --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-7 \
    --patience 250 --dagma-s 1.0 --lambda-dag 5 --lambda-l1 0.0 \
    --lambda-collider 1.0 \
    --gate-floor 0 \
    --adjacency-normalization none \
    --struct-grad reinforce \
    --reinforce-baseline-alpha 0.9 \
    --reinforce-nll-dual-init "$nll_init" --reinforce-nll-dual-lr 0.05 --reinforce-nll-dual-cap 10.0 \
    --reinforce-collider-weight "$col_w" \
    --freeze-dag-when-stable --freeze-dag-min-epochs 30 \
    --freeze-dag-window 5 \
    --freeze-dag-edge-confidence 0.9 --freeze-dag-order-confidence 0.8 \
    --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 400 \
    --validation-exact-mc-samples 10000 \
    --query-do X=1 --query-target Z=1 --query-direction minimize \
    --pre-freeze-lam-mode dual --post-freeze-lam-mode dual \
    --query-dual-update-freq batch --query-dual-nll-ema-alpha 0.9 \
    --query-lam-init 0.0 --query-lam-lr 0.0 --query-lam-cap 0.0 \
    --post-freeze-dual-init 0.0 --post-freeze-dual-lr 0.0 --post-freeze-dual-cap 0.0 \
    --nll-constraint-target auto \
    --pre-freeze-nll-constraint-slack 0.10 --post-freeze-nll-constraint-slack 0.02 \
    --nll-constraint-warmup-epochs 10 \
    --dag-constraint notears --gpu "$gpu" \
    2>&1 | tee "logs/${name}.log"
}

# ---- GPU 5: --reinforce-collider-weight sweep (NLL dual init fixed = 2.0) ----
(
  run_one 5 pag_reinforce_tune_colw0.5_nll2.0  0.5 2.0
  run_one 5 pag_reinforce_tune_colw1.0_nll2.0  1.0 2.0
  run_one 5 pag_reinforce_tune_colw4.0_nll2.0  4.0 2.0
  run_one 5 pag_reinforce_tune_colw8.0_nll2.0  8.0 2.0
) &
PID_GPU5=$!

# ---- GPU 6: --reinforce-nll-dual-init sweep (collider weight fixed = 2.0) ----
(
  run_one 6 pag_reinforce_tune_colw2.0_nll0.5   2.0 0.5
  run_one 6 pag_reinforce_tune_colw2.0_nll1.0   2.0 1.0
  run_one 6 pag_reinforce_tune_colw2.0_nll5.0   2.0 5.0
  run_one 6 pag_reinforce_tune_colw2.0_nll10.0  2.0 10.0
) &
PID_GPU6=$!

wait "$PID_GPU5"
wait "$PID_GPU6"
echo "All tuning runs completed."
