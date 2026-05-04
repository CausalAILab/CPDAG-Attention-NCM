#!/usr/bin/env bash

# REINFORCE structure learning at square dim=8.
#
# Mirrors scripts/chain/run_reinforce_chain_dim8.sh (settings tuned on the
# chain dim=8 run) plus square-specific structural prior pieces:
#   * Required collider Z->Y<-W enforced via --lambda-collider 0.3
#     (the soft path; --reinforce-collider-weight is chain-hard-coded
#     so we keep it 0 here).
#   * 4! = 24 topological orders -> longer order-entropy anneal (250 epochs)
#     and larger pre-freeze-min-epochs so the sampler has time to find the
#     right order before freeze gates open.
#
# Defaults to a 5 trial x 3 rerun x both directions sweep (30 runs).
# No /local/eb/bin/cap wrapper -- we expect this to run on a different
# server where that helper isn't present.
#
# Override:
#   EXP_NAME, GPU, TRIAL, RERUN, QUERY_DIRECTION, AR_HEAD via env vars.
#
# Note on data layout: load_paper_bound_dataset expects folders named
# `graph=square-n_samples=N-dim=D-trial_index=I`. If your shipped square
# dim=8 data uses an extended name (e.g. `...-vW8_X1_Y1_Z8-trial_index=...`)
# you'll need to either symlink/rename the folders or adapt the loader
# pattern in src/pag/data.py before running.

set -euxo pipefail

EXP_NAME="${EXP_NAME:-reinforce_square_dim8_sweep}"
TRIAL="${TRIAL:-5}"               # 5 trials (0..4) by default
RERUN="${RERUN:-3}"               # 3 reruns per trial
QUERY_DIRECTION="${QUERY_DIRECTION:-both}"  # 'maximize', 'minimize', or 'both'
AR_HEAD="${AR_HEAD:-1}"           # AR head on by default (closes KL gap on chain dim=8 by ~10x)
GPU="${GPU:-0}"

# High-dim square dataset path.
DATA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/dat/high-dim/square-hd"

args=(
  # --- data ---
  --load-paper-bound-dataset
  --paper-bound-dataset-root "${DATA_ROOT}"
  --synthetic-rows 100000 --graph square
  --dim 8
  --trial "${TRIAL}" --rerun "${RERUN}"

  # --- model architecture (matches chain dim=8) ---
  --latent-dim 24 --latent-mlp-hidden-dim 256 --latent-mlp-layers 3
  --embed-dim 64 --num-heads 4 --num-layers 1 --head-hidden-dim 64
  --mc-sample-size 64

  # --- training ---
  --batch-size 1024 --lr 1e-3
  --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5
  --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-7
  --patience 250
  --max-epochs 600

  # --- DAG / structural priors ---
  --dagma-s 1.0 --lambda-dag 0.3 --lambda-l1 0.0
  # Square has required_collider_patterns=[('Z','Y','W')]. The soft path
  # (1 - adj[Z,Y]*adj[W,Y]) is what enforces "Z->Y AND W->Y must exist";
  # keep it on at 0.3 (matches dim=1 square sweep). The hard-DAG REINFORCE
  # collider flag is chain-shaped (adj[0,1]*adj[2,1] = X->Y * Z->Y) so it
  # is meaningless for square -- keep --reinforce-collider-weight 0.
  --lambda-collider 0.3
  --gate-floor 0
  --adjacency-normalization none

  # --- REINFORCE structure sampler ---
  --struct-grad reinforce
  --reinforce-baseline-alpha 0.9
  --reinforce-nll-dual-init 6.0 --reinforce-nll-dual-lr 0.5 --reinforce-nll-dual-cap 50.0
  --reinforce-nll-dual-floor 0.1
  --reinforce-collider-weight 0

  # --- query loss: do(X=0), query Y=1, aligned with the dataset metadata.
  --query-do X=0 --query-target Y=1 --query-direction "${QUERY_DIRECTION}"

  # --- query log-prob estimator ---
  # Square dim=8 has free coords = Z(8) + W(8) = 16, so 2^16 = 65536 enum
  # rows would dominate cost. The default --query-loss-mode auto picks
  # 'sampled' (1024 ancestral rollouts) which is bias-free in expectation
  # and ~10x cheaper than enum here. Pass --query-loss-mode enum to force
  # exact enumeration if you want the deterministic estimator instead.
  --query-loss-mode auto
  --query-sampled-n 1024
  --query-enum-cap 512
  --query-is-samples 64

  # --- query lambda: pre-freeze dual ascent, post-freeze schedule decay.
  # Matches the dim=1 square sweep: cap 20 (vs chain's 15) and grow-rate
  # 0.10 (vs chain's 0.05) because square has a tighter MEC -- the sampler
  # needs more push to commit to the right orientation.
  --pre-freeze-lam-mode dual --post-freeze-lam-mode schedule
  --query-lam-init 10.0 --query-lam-lr 0.5 --query-lam-cap 20.0 --query-lam-floor 0.01
  --query-lam-grow-rate 0.10
  --query-dual-update-freq epoch --query-dual-nll-ema-alpha 0.9
  --post-freeze-query-lam-init 0.1 --post-freeze-query-lam-min 0.01
  --post-freeze-query-lam-decay-epochs 100

  # --- NLL constraint target ---
  --nll-constraint-target auto
  --pre-freeze-nll-constraint-slack 0.10 --post-freeze-nll-constraint-slack 0.02
  --nll-constraint-warmup-epochs 10

  # --- order-entropy bonus on order_logits (REINFORCE pre-freeze only) ---
  # 4! = 24 topological orders. Anneal over 250 epochs so the bonus is
  # gone by the time freeze gates may open at --freeze-dag-min-epochs 250.
  --order-entropy-bonus 5 --order-entropy-anneal-epochs 250

  # --- freeze gates ---
  # min-epochs raised to 250 (vs chain's 150) to match the longer entropy
  # anneal. nll-slack 0.15 is a starting guess (chain dim=8 uses 0.11
  # with a measured 0.10 nat gap to floor); square's gap is unknown so
  # we err on the loose side -- tighten if too many runs freeze early
  # on a wrong DAG.
  --freeze-dag-when-stable --freeze-dag-min-epochs 250
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.5 --freeze-dag-order-confidence 0.0
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 600
  --freeze-dag-nll-slack 0.15
  --query-for-freeze
  --post-freeze-max-epochs 50

  # --- validation: sampled KL works at high-dim. Exact-table validation
  # is gated off (would enumerate 2^total_feature_dim = 2^18 states). ---
  --validation-sample-count 10000
  --validation-exact-mc-samples 0

  # --- sweep ergonomics ---
  --on-error continue
  --skip-existing

  --dag-constraint dagma --gpu "${GPU}"
)

# AR head on by default for high-dim variables (closes the val NLL/KL gap
# in chain dim=8 by ~10x; expected to behave similarly here).
if [[ "${AR_HEAD}" == "1" ]]; then
  args+=( --ar-head )
fi

mkdir -p logs
LOG_FILE="logs/${EXP_NAME}.log"
PYBIN="${PYBIN:-python}"

"${PYBIN}" -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "${LOG_FILE}"
