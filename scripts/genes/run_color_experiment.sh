#!/usr/bin/env bash

# Colour-MNIST genes experiment, end to end, on one regime:
#   1. encode I_1 / I_2 images into BITS-bit codes (scripts/genes/encode_images.py)
#   2. train a maximize + minimize model for every intervention set,
#      spread over GPUS (one queue per GPU, runs within a queue in sequence)
#
# Expects the image dataset from
#   python scripts/genes/make_color_dataset.py --regime <REGIME>
#
# Usage:
#   REGIME=story GPUS="0 1 2 3" bash scripts/genes/run_color_experiment.sh
# Then:
#   python scripts/genes/summarize.py out/color_<REGIME>_code<BITS>
#   python scripts/genes/plot_policies.py <image dataset dir> fig.png --estimates out/color_<REGIME>_code<BITS>

set -euo pipefail

REGIME="${REGIME:-story}"
BITS="${BITS:-16}"
GPUS="${GPUS:-0 1 2 3}"            # one training queue per entry; repeat an id for two queues on a GPU
CORE_BASE="${CORE_BASE:-0}"
SETS="${SETS:-X Y Z XY XZ YZ XYZ}"
PYBIN="${PYBIN:-python}"
MAX_EPOCHS="${MAX_EPOCHS:-120}"
FREEZE_MIN_EPOCHS="${FREEZE_MIN_EPOCHS:-60}"
POST_FREEZE_EPOCHS="${POST_FREEZE_EPOCHS:-30}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="${ROOT}/dat/genes_color/${REGIME}/graph=genes_color-n_samples=100000-trial_index=0"
CODES="${ROOT}/dat/genes_color_code${BITS}"
EXP_NAME="${EXP_NAME:-color_${REGIME}_code${BITS}}"
cd "${ROOT}"
mkdir -p logs

read -r -a gpu_list <<< "${GPUS}"
read -r -a set_list <<< "${SETS}"

if [[ ! -f "${CODES}/${REGIME}/graph=genes-n_samples=100000-dim=${BITS}-trial_index=0/genes_dat.th" ]]; then
  echo "[encode] ${SRC} -> ${CODES}"
  "${PYBIN}" scripts/genes/encode_images.py "${SRC}" "${CODES}" --bits "${BITS}" --aux-weight 1.0 \
    --epochs 20 --gpu "${gpu_list[0]}" 2>&1 | tee "logs/${EXP_NAME}_encode.log"
fi

# Round-robin the intervention sets over SLOTS; GPUS may repeat an id
# (e.g. "6 6 7 7") to run two queues on one GPU. Each slot gets its own
# 16 cores starting at CORE_BASE.
declare -A queue
for i in "${!set_list[@]}"; do
  slot=$((i % ${#gpu_list[@]}))
  queue[$slot]="${queue[$slot]:-} ${set_list[$i]}"
done

for slot in "${!gpu_list[@]}"; do
  [[ -z "${queue[$slot]:-}" ]] && continue
  g="${gpu_list[$slot]}"
  cores="$((CORE_BASE + slot * 16))-$((CORE_BASE + slot * 16 + 15))"
  echo "[train] slot ${slot}: GPU ${g} (cores ${cores}): ${queue[$slot]}"
  GENES="${queue[$slot]}" DIM="${BITS}" AR_HEAD=1 NLL_TARGET=none TRIAL="[0]" \
    MAX_EPOCHS="${MAX_EPOCHS}" FREEZE_MIN_EPOCHS="${FREEZE_MIN_EPOCHS}" POST_FREEZE_EPOCHS="${POST_FREEZE_EPOCHS}" \
    DATA_ROOT="${CODES}/${REGIME}" GPU="${g}" CAP_CORES="${cores}" EXP_NAME="${EXP_NAME}" PYBIN="${PYBIN}" \
    bash scripts/genes/run_reinforce_genes.sh > "logs/${EXP_NAME}_slot${slot}.log" 2>&1 &
done
wait
echo "[done] ${EXP_NAME}"
