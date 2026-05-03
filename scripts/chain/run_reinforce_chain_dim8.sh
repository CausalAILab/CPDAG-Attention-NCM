#!/usr/bin/env bash

# REINFORCE structure learning at chain dim=8.
#
# Mirrors scripts/chain/run_reinforce.sh (dim=1 settings) one-for-one
# wherever possible; differences below are explicitly required by the
# corrected chain skeleton (X--Z--Y, Z is mediator) and the high-dim
# layout (--dim 8 -> v_sizes = {X:1, Y:1, Z:8}).
#
# Runs on GPU 3 by default. Wrapped in /local/eb/bin/cap to keep the
# server safe: 200 GB RAM cap (≈10% of 2015 GB physical) and 30 CPU
# cores (pinned 0-29 via taskset, full util on those cores). Override
# via CAP_MEM, CAP_CORES, GPU env vars.

set -euxo pipefail

EXP_NAME="${EXP_NAME:-reinforce_chain_dim8}"
TRIAL="${TRIAL:-5}"               # default to a 5-trial sweep (0..4)
RERUN="${RERUN:-3}"               # 3 reruns per trial
QUERY_DIRECTION="${QUERY_DIRECTION:-both}"  # 'maximize', 'minimize', or 'both'
AR_HEAD="${AR_HEAD:-0}"           # set to 1 to enable MADE-style AR head on Z
GPU="${GPU:-3}"
CAP_MEM="${CAP_MEM:-10}"          # 10% of 2015 GB ≈ 200 GB
CAP_CORES="${CAP_CORES:-0-29}"    # 30 CPU cores (5 cores per dataloader worker + main + REINFORCE overhead)

# High-dim chain dataset path (resolves through dat/high-dim symlink).
DATA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/dat/high-dim/chain-hd"

args=(
  # --- data: load shipped chain-hd trial 0, n_samples=100000, dim=8.
  --load-paper-bound-dataset
  --paper-bound-dataset-root "${DATA_ROOT}"
  --synthetic-rows 100000 --graph chain
  --dim 8
  --trial "${TRIAL}" --rerun "${RERUN}"

  # --- model architecture (matches the obs-NLL fit we already verified) ---
  --latent-dim 24 --latent-mlp-hidden-dim 256 --latent-mlp-layers 3
  --embed-dim 64 --num-heads 4 --num-layers 1 --head-hidden-dim 64
  --mc-sample-size 64

  # --- training: BIG batch (4x dim=1's 256) to amortise per-step Python
  # overhead and push GPU utilization above 80%. Dataloader has
  # num_workers=4 + pin_memory=True (set in pipeline.py).
  --batch-size 1024 --lr 1e-3
  --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5
  --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-7
  --patience 250
  --max-epochs 600

  # --- DAG / structural priors (same as dim=1) ---
  --dagma-s 1.0 --lambda-dag 0.3 --lambda-l1 0.0 --lambda-collider 0.0
  --gate-floor 0
  --adjacency-normalization none

  # --- REINFORCE structure sampler (same hyperparams as dim=1) ---
  --struct-grad reinforce
  --reinforce-baseline-alpha 0.9
  --reinforce-nll-dual-init 6.0 --reinforce-nll-dual-lr 0.5 --reinforce-nll-dual-cap 50.0
  --reinforce-nll-dual-floor 0.1
  --reinforce-collider-weight 1

  # --- query loss: drives the actual structure-learning signal.
  # do(X=0), query Y=1 -- aligned with the chain dataset metadata
  # (bound-treatment=X, bound-outcome=Y). At dim=1 the script used
  # `Z=1` because Z was (incorrectly) the outcome variable in the old
  # GraphConfig; with the corrected X--Z--Y skeleton (Z mediator),
  # the outcome is Y.
  --query-do X=0 --query-target Y=1 --query-direction "${QUERY_DIRECTION}"

  # --- query lambda: pre-freeze dual ascent (A2), post-freeze schedule decay.
  --pre-freeze-lam-mode dual --post-freeze-lam-mode schedule
  --query-lam-init 10.0 --query-lam-lr 0.5 --query-lam-cap 15.0 --query-lam-floor 0.01
  --query-lam-grow-rate 0.05
  --query-dual-update-freq epoch --query-dual-nll-ema-alpha 0.9
  --post-freeze-query-lam-init 0.1 --post-freeze-query-lam-min 0.01
  --post-freeze-query-lam-decay-epochs 100

  # --- NLL constraint target (works at high-dim now -- bincount-based
  # empirical_entropy). H_emp ≈ 2.30 for chain-hd trial 0.
  --nll-constraint-target auto
  --pre-freeze-nll-constraint-slack 0.10 --post-freeze-nll-constraint-slack 0.02
  --nll-constraint-warmup-epochs 10

  # --- freeze gates (same as dim=1) ---
  --freeze-dag-when-stable --freeze-dag-min-epochs 150
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.8 --freeze-dag-order-confidence 0.8
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 600
  --freeze-dag-nll-slack 0.06
  --query-for-freeze
  --post-freeze-max-epochs 50

  # --- validation: sampled KL works at high-dim (your fix). Exact-table
  # validation is gated off (would enumerate 2^total_feature_dim). ---
  --validation-sample-count 10000
  --validation-exact-mc-samples 0

  # --- sweep ergonomics: don't abort the whole job on one failed run; skip
  # combinations that already produced an output dir (resumable).
  --on-error continue
  --skip-existing

  --dag-constraint dagma --gpu "${GPU}"
)

# Optionally enable the MADE-style AR head on high-dim variables.
if [[ "${AR_HEAD}" == "1" ]]; then
  args+=( --ar-head )
fi

mkdir -p logs
LOG_FILE="logs/${EXP_NAME}.log"
PYBIN="${PYBIN:-python}"

# /local/eb/bin/cap wraps the run in a systemd-style transient unit:
#   - MemoryMax = CAP_MEM% of physical RAM     (server: 2015 GB)
#   - cores pinned to CAP_CORES via taskset    (server: 224 cores total)
#   - CPUQuota = 100% of those pinned cores
/local/eb/bin/cap -m "${CAP_MEM}" -C "${CAP_CORES}" -c 100 -- \
  "${PYBIN}" -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "${LOG_FILE}"
