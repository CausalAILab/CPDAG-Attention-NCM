#!/usr/bin/env bash

# Colour-MNIST genes experiment (Sec. 5.3), training stage, for one regime:
#   1. encode I_1 / I_2 into BITS-bit codes with encode_images.py (skipped
#      if the codes already exist)
#   2. train a maximising and a minimising model for every gene set in SETS
#      with run_reinforce_genes.sh, one queue per entry of GPUS (the runs
#      in a queue go one after another)
#
# Needs the image dataset from make_color_dataset.py --regime <REGIME>.
#
# Seeds: the paper uses one training seed (rerun 0). RERUN=3 adds seeds 1
# and 2 to the same out/<EXP_NAME> (existing runs are skipped).
#
# Usage (paper):
#   REGIME=story GPUS="6 6 7 7" PYBIN=~/NCM-Disco/.ncm/bin/python bash scripts/genes/run_color_experiment.sh
# Then:
#   python scripts/genes/evaluate.py dat/genes_color/story/graph=genes_color-n_samples=100000-trial_index=0 out/color_story_code16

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
MECHANISM="${MECHANISM:-attention}"   # 'mlp' = attention-ablation runs
MECH_SUFFIX=""; if [[ "${MECHANISM}" != "attention" ]]; then MECH_SUFFIX="_${MECHANISM}"; fi
EXP_NAME="${EXP_NAME:-color_${REGIME}_code${BITS}${MECH_SUFFIX}}"
cd "${ROOT}"
mkdir -p logs

LOG_TAG=""; if [[ "${RERUN:-1}" != "1" ]]; then LOG_TAG="_rerun${RERUN}"; fi   # keep rerun-0 logs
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
  GENES="${queue[$slot]}" MECHANISM="${MECHANISM}" DIM="${BITS}" AR_HEAD=1 NLL_TARGET=none TRIAL="[0]" \
    MAX_EPOCHS="${MAX_EPOCHS}" FREEZE_MIN_EPOCHS="${FREEZE_MIN_EPOCHS}" POST_FREEZE_EPOCHS="${POST_FREEZE_EPOCHS}" \
    DATA_ROOT="${CODES}/${REGIME}" GPU="${g}" CAP_CORES="${cores}" EXP_NAME="${EXP_NAME}" PYBIN="${PYBIN}" \
    bash scripts/genes/run_reinforce_genes.sh > "logs/${EXP_NAME}_slot${slot}${LOG_TAG}.log" 2>&1 &
done
wait
echo "[done] ${EXP_NAME}"
