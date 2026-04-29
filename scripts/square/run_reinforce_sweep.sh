#!/usr/bin/env bash

# Reinforce sweep for the 'square' graph (4 vars: X, Y, Z, W).
#
# Loads the precomputed paper-bound datasets under
# dat/paper_bound_datasets/graph=square-n_samples=10000-dim=1-trial_index={0..4}
# and trains BOTH a maximize and a minimize model per (trial, rerun) into
# trial=N/R/, producing one finalvalidation_result.json with max_/min_-prefixed
# keys (consumed by scripts/plot_pag_bounds.py).
#
# Structural prior (encoded in src/pag/graphs.py 'square'):
#   * Forbidden directed edges: X<->Y, Y->W, Z->W, W->Z (none of these may
#     appear in any sampled DAG).
#   * Required directed edges: Z->Y, W->Y. Enforced as a "required collider"
#     pattern (Z, Y, W): the collider penalty adds (1 - adj[Z,Y]*adj[W,Y])
#     per sample, so missing either edge incurs lambda_collider * 1.0
#     loss. The hardcoded REINFORCE collider-flag in pipeline.py uses chain
#     indices and is not meaningful for square, so we keep
#     --reinforce-collider-weight 0 (the soft path via --lambda-collider
#     is what enforces the required collider).
#   * Other allowed edges (model decides): X<->Z, X<->W, Y->Z. Note Y->Z
#     can technically appear in the edge prior, but Z->Y is required, which
#     forces Z before Y in any topological order, so Y->Z is order-forbidden
#     in practice (acyclicity).
#
# GT bound candidates for square (multi_backdoor_adjustment, no marginal):
#   {P(Y=1|X=0), sum_z P(Y=1|X=0,Z=z) P(Z=z), sum_w P(Y=1|X=0,W=w) P(W=w)}.
#
# Freeze gates use the v2 config (matches chain/backdoor sweeps):
#   * --freeze-dag-min-epochs       250   (past entropy-anneal horizon 200)
#   * --freeze-dag-edge-confidence  0.5   (trivially passing; gate is silently
#                                          bypassed by override-adjacency in
#                                          REINFORCE validation, set to make
#                                          the disabling explicit)
#   * --freeze-dag-order-confidence 0.0   (same; trivially passing)
#   * --freeze-dag-nll-slack        0.06  (NLL settles ~0.06 above target with
#                                          active query lambda; tighter slack
#                                          ran out the clock on prior sweeps)
#
# Uses --skip-existing so it can be resumed on failure.
# Override EXP_NAME to write to a different output dir, GPU to pick a device.

set -euxo pipefail

EXP_NAME="${EXP_NAME:-pag_reinforce_square_sweep_v3}"
# TRIAL_SPEC is forwarded as the value of --trial. Defaults to 5 (i.e. trials
# 0,1,2,3,4). Override with e.g. TRIAL_SPEC='[2]' to run only trial 2 for
# smoke tests.
TRIAL_SPEC="${TRIAL_SPEC:-5}"
# QUERY_DIRECTION is forwarded as the value of --query-direction. Defaults
# to 'both' so each (trial, rerun) emits both max_/min_-prefixed keys in a
# single finalvalidation_result.json.
QUERY_DIRECTION="${QUERY_DIRECTION:-both}"

# --- Auto-extract the canonical query from the precomputed GT JSON, and
# verify that data files exist for every trial so we LOAD data rather than
# silently re-generate it via CTM (which would desynchronise from the GT
# bounds). The helper exits non-zero with a descriptive error if anything
# is wrong.
SCRIPT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QUERY_INFO=$(python "${SCRIPT_ROOT}/_query_from_metadata.py" square 5 10000 1)
eval "${QUERY_INFO}"
echo "[square sweep] auto-detected query: do=${DO} target=${TARGET}"

args=(
  --load-paper-bound-dataset
  --synthetic-rows 10000 --graph square
  --trial "${TRIAL_SPEC}" --rerun 3
  --paper-bound-dataset-dim 1
  --batch-size 256 --lr 1e-3
  --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5
  --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-7
  --patience 250 --dagma-s 1.0 --lambda-dag 0.3 --lambda-l1 0.0
  # --- required-collider penalty ---
  # The 'square' graph declares required_collider_patterns=[('Z','Y','W')].
  # collider_penalty() therefore adds (1 - adj[Z,Y]*adj[W,Y]) per sample;
  # multiplied by --lambda-collider this is the loss term that enforces
  # "Z->Y AND W->Y must both exist". Tuned to a moderate strength so it
  # competes with NLL but doesn't dominate it.
  --lambda-collider 0.3
  --gate-floor 0
  --adjacency-normalization none
  --struct-grad reinforce
  --reinforce-baseline-alpha 0.9
  --reinforce-nll-dual-init 6.0 --reinforce-nll-dual-lr 0.5 --reinforce-nll-dual-cap 50.0
  --reinforce-nll-dual-floor 0.1
  # The hardcoded REINFORCE collider-flag in pipeline.py uses chain-shaped
  # indices (adj[0,1]*adj[2,1] = X->Y * Z->Y) and is not meaningful for
  # square. Keep this off; the soft --lambda-collider path above is the
  # one that targets the (Z, Y, W) required collider.
  --reinforce-collider-weight 0
  # --- freeze gate config (v2) ---
  --freeze-dag-when-stable --freeze-dag-min-epochs 250
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.5 --freeze-dag-order-confidence 0.0
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 600
  --freeze-dag-nll-slack 0.06
  --on-error continue
  --query-for-freeze
  --post-freeze-max-epochs 50
  --validation-exact-mc-samples 10000
  # Query auto-extracted from square_ground_truth_bounds.json above.
  --query-do "${DO}" --query-target "${TARGET}" --query-direction "${QUERY_DIRECTION}"

  # --- order-entropy bonus on order_logits (REINFORCE pre-freeze only) ---
  # 4! = 24 topological orders (vs 3! = 6 for backdoor), so the sampler has
  # more wrong corners to fall into; we keep the same 5.0 magnitude as the
  # backdoor sweep but extend the linear anneal to 250 epochs to match the
  # raised --freeze-dag-min-epochs (entropy is fully decayed before any
  # freeze attempt).
  --order-entropy-bonus 5 --order-entropy-anneal-epochs 250

  # --- pre-freeze: dual (A2 dual ascent); post-freeze: schedule (log-linear decay) ---
  --pre-freeze-lam-mode dual --post-freeze-lam-mode schedule
  --query-lam-init 10.0 --query-lam-lr 0.5 --query-lam-cap 20.0 --query-lam-floor 0.01
  --query-lam-grow-rate 0.10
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
