#!/usr/bin/env bash

# REINFORCE parent-set learning on the synthetic 'genes' graph (dim=8).
#
#   I_1 -> {X, Y, Z} -> I_2 -> R,   X -- Y -- Z unoriented   (dat/cg/genes_equiv.cg)
#   v_sizes = {I_1: 8, X: 1, Y: 1, Z: 1, I_2: 8, R: 1}
#
# Question: which gene, when switched on, makes R good most often?
# For each gene g in GENES this trains a maximize and a minimize model
# for P(R=1 | do(g=1)), giving one interval per gene. A gene is the
# answer if its interval lies above the other two.
#
# Sampler: --parent-adj on graph genes_do{x,y,z} draws Pa(g) from the
# four subsets of the other two genes; the rest of the triangle is
# completed by Meek + Dor-Tarsi. The mask also allows X/Y/Z -> R, so
# "genes act only through I_2" has to be learned from the data.
#
# Data: generate once with
#   python scripts/genes/make_dataset.py
# which writes dat/genes/{identifiable,ambiguous}/ with exact ground-truth
# bounds (parent adjustment) in genes_ground_truth_bounds.json.
#
# Model flags mirror scripts/backdoor/run_reinforce_backdoor_dim8.sh;
# sampler / freeze / query-estimator flags mirror
# scripts/barley/run_reinforce_barley.sh. 18 free coords -> the query is
# estimated by ancestral sampling, not enumeration.
#
# Usage:
#   bash scripts/genes/run_reinforce_genes.sh
#   REGIME=ambiguous GENES="X" GPU=5 bash scripts/genes/run_reinforce_genes.sh
# Summarise with: python scripts/genes/summarize.py out/<EXP_NAME>

set -euxo pipefail

REGIME="${REGIME:-identifiable}"  # 'identifiable' or 'ambiguous'
GENES="${GENES:-X Y Z}"           # gene sets to force on, one run each: X Y Z XY XZ YZ XYZ
EXP_NAME="${EXP_NAME:-reinforce_genes_${REGIME}}"
TRIAL="${TRIAL:-3}"               # trial count or list, e.g. '[0]'
RERUN="${RERUN:-1}"
QUERY_DIRECTION="${QUERY_DIRECTION:-both}"  # 'maximize', 'minimize', or 'both'
AR_HEAD="${AR_HEAD:-0}"           # set to 1 to enable MADE-style AR head on I_1 / I_2
MAX_EPOCHS="${MAX_EPOCHS:-600}"
FREEZE_MIN_EPOCHS="${FREEZE_MIN_EPOCHS:-150}"
POST_FREEZE_EPOCHS="${POST_FREEZE_EPOCHS:-50}"
DIM="${DIM:-8}"                   # width of I_1 / I_2: 8, 16 or 32 (generate with make_dataset.py --dim)
GPU="${GPU:-0}"
CAP_MEM="${CAP_MEM:-10}"          # % of physical RAM
CAP_CORES="${CAP_CORES:-0-29}"

DATA_ROOT="${DATA_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)/dat/genes/${REGIME}}"
PYBIN="${PYBIN:-python}"

# NLL constraint target. Default 'auto' = empirical entropy of the training
# rows + 0.05. That estimate runs low once the rows no longer cover the
# state space (dim=32: about 0.1 nats low), which makes the constraint
# unreachable, so for DIM > 8 use the generator's exact entropy + 0.05.
if [[ -z "${NLL_TARGET:-}" ]]; then
  if [[ "${DIM}" -gt 8 ]]; then
    NLL_TARGET="$("${PYBIN}" -c "import json,sys; print(json.load(open(sys.argv[1]))['exact_entropy_nats'] + 0.05)" \
      "${DATA_ROOT}/graph=genes-n_samples=100000-dim=${DIM}-trial_index=0/genes_ground_truth_bounds.json")"
  else
    NLL_TARGET="auto"
  fi
fi

mkdir -p logs

for GENE in ${GENES}; do
  gene_lc="$(echo "${GENE}" | tr '[:upper:]' '[:lower:]')"
  do_spec="$(echo "${GENE}" | sed -E 's/(.)/\1=1,/g; s/,$//')"   # XZ -> X=1,Z=1

  args=(
    # --- data: genes dataset, n_samples=100000, I_1 / I_2 are DIM-dim.
    --load-paper-bound-dataset
    --paper-bound-dataset-root "${DATA_ROOT}"
    --synthetic-rows 100000 --graph "genes_do${gene_lc}"
    --dim "${DIM}"
    --trial "${TRIAL}" --rerun "${RERUN}"

    # --- model architecture (same as backdoor / chain dim=8) ---
    --latent-dim 24 --latent-mlp-hidden-dim 256 --latent-mlp-layers 3
    --embed-dim 64 --num-heads 4 --num-layers 1 --head-hidden-dim 64
    --mc-sample-size 64

    --batch-size 1024 --lr 1e-3
    --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5
    --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-7
    --patience 250
    --max-epochs "${MAX_EPOCHS}"

    # --- structure: parent-set sampler; soft DAG / L1 / collider terms
    # are short-circuited in this mode.
    --parent-adj
    --dagma-s 1.0 --lambda-dag 0.0 --lambda-l1 0.0 --lambda-collider 0.0
    --gate-floor 0
    --adjacency-normalization none
    --struct-grad reinforce
    --reinforce-baseline-alpha 0.9
    --reinforce-nll-dual-init 6.0 --reinforce-nll-dual-lr 0.5 --reinforce-nll-dual-cap 50.0
    --reinforce-nll-dual-floor 0.1
    --reinforce-collider-weight 0

    # --- query: P(R=1 | do(gene=1)), sampled estimator.
    --query-loss-mode sampled --query-sampled-n 4000
    --query-do "${do_spec}" --query-target R=1 --query-direction "${QUERY_DIRECTION}"

    --pre-freeze-lam-mode dual --post-freeze-lam-mode schedule
    --query-lam-init 10.0 --query-lam-lr 0.5 --query-lam-cap 15.0 --query-lam-floor 0.01
    --query-lam-grow-rate 0.05
    --query-dual-update-freq epoch --query-dual-nll-ema-alpha 0.9
    --post-freeze-query-lam-init 0.1 --post-freeze-query-lam-min 0.01
    --post-freeze-query-lam-decay-epochs 100

    --nll-constraint-target "${NLL_TARGET}"
    --pre-freeze-nll-constraint-slack 0.10 --post-freeze-nll-constraint-slack 0.02
    --nll-constraint-warmup-epochs 10

    # --- freeze gates (barley parent-adj settings) ---
    --freeze-dag-when-stable --freeze-dag-min-epochs "${FREEZE_MIN_EPOCHS}"
    --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
    --freeze-dag-edge-confidence 0.5 --freeze-dag-order-confidence 0.0
    --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs "${MAX_EPOCHS}"
    --freeze-dag-nll-slack 0.06
    --query-for-freeze
    --post-freeze-max-epochs "${POST_FREEZE_EPOCHS}"

    # --- validation: 2^20 joint states, so no exact table. The sample
    # count also sets the precision of the reported query estimate
    # (50k rollouts -> standard error about 0.002).
    --validation-sample-count 50000
    --validation-exact-mc-samples 0

    --on-error continue
    --skip-existing

    --dag-constraint dagma --gpu "${GPU}"
  )

  if [[ "${AR_HEAD}" == "1" ]]; then
    args+=( --ar-head )
  fi

  LOG_FILE="logs/${EXP_NAME}_do${gene_lc}.log"
  /local/eb/bin/cap -m "${CAP_MEM}" -C "${CAP_CORES}" -c 100 -- \
    "${PYBIN}" -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "${LOG_FILE}"
done
