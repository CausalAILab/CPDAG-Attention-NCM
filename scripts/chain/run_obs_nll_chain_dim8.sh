#!/usr/bin/env bash

# Single-run obs-NLL fit check at chain dim=8.
#
# Goal: confirm the model's CPDs can fit the joint observational distribution
# of (X, Y, Z) on chain at d=8 BEFORE asking it to also do structure learning
# or query bound estimation. If train_nll plateaus well above the empirical
# entropy of the data, the per-coord-Bernoulli + U_Z parametrization is too
# narrow for d=8 and we need to bump latent-dim / MLP hidden / MLP layers,
# or fall back to AR-over-coords for Z.
#
# What this script does:
#   * Loads chain-hd trial 0 from dat/high-dim/chain-hd/.
#   * Installs the TRUE DAG via --mask-structure fixed -> no structure learning.
#     REINFORCE's sampler short-circuits to log_prob_W=0 in this mode, so the
#     score-function term contributes nothing. Theta trains via NLL only.
#   * Disables every non-NLL reward component (query lam = 0, NLL dual lr = 0,
#     collider weight = 0, all soft-adj penalties = 0). Reward = 0 identically.
#   * Logs train_nll and the auto target (= empirical entropy + margin).
#
# Override EXP_NAME, GPU, TRIAL via env vars.

set -euxo pipefail

EXP_NAME="${EXP_NAME:-obs_nll_chain_dim8}"
TRIAL="${TRIAL:-[0]}"
GPU="${GPU:-0}"

# High-dim chain data lives outside dat/paper_bound_datasets/, so point the
# loader at dat/high-dim/chain-hd/ explicitly.
DATA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/dat/high-dim/chain-hd"

args=(
  --load-paper-bound-dataset
  --paper-bound-dataset-root "${DATA_ROOT}"
  --synthetic-rows 100000 --graph chain
  --dim 8
  --trial "${TRIAL}" --rerun 1

  # --- model architecture (bumped vs the d=1 default) ---
  # latent-dim is the lever for fitting CTM's intra-Z correlations under
  # per-coord Bernoulli; 24 gives ~3x headroom over the d=1 default.
  --latent-dim 24
  --latent-mlp-hidden-dim 256
  --latent-mlp-layers 3
  --embed-dim 64 --num-heads 4 --num-layers 1
  --head-hidden-dim 64
  --mc-sample-size 64

  # --- training ---
  --batch-size 256 --lr 1e-3
  --max-epochs 300
  --patience 300

  # --- mask: install the TRUE DAG, no structure learning. ---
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

  # --- target: auto = empirical_entropy(train) + margin. Used only as a
  #     LOGGED reference value here (the dual lr is 0 so it doesn't push). ---
  --nll-constraint-target auto
  --nll-constraint-target-margin 0.05
  --nll-constraint-slack 0.01

  # --- no freeze, no query, no exact-table validation. ---
  # Sampled KL is enabled (validation_sample_count > 0); exact KL is left
  # off because it would enumerate 2^total_feature_dim states.
  --validation-sample-count 10000
  --validation-exact-mc-samples 0

  --dag-constraint dagma --gpu "${GPU}"
  --on-error raise
)

mkdir -p logs
LOG_FILE="logs/${EXP_NAME}.log"
PYBIN="${PYBIN:-python}"
"${PYBIN}" -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "${LOG_FILE}"

# What to look for in the log:
#   * "nll_constraint_target=auto: empirical_entropy=H_emp + margin -> target=..."
#     prints once at construction. H_emp is the floor.
#   * "train_nll" logged per epoch. Healthy run: starts near log(2)*10 ~ 6.93,
#     decays toward H_emp. If it plateaus at e.g. H_emp + 0.5, the
#     parametrization is underfitting and you'll want to bump --latent-dim
#     and/or switch to the AR-over-coords head.
