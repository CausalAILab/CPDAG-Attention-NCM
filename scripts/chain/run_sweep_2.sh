#!/bin/bash
set -e

GPUS=(3 4)
LQMAX_VALUES=(0.5)
LQMIN_VALUES=(0.1)
DAG_CONSTRAINT_VALUES=(dagma notears)
ADJ_NORM_VALUES=(none sum)

COMMON_ARGS="--synthetic-rows 10000 --graph chain --trial 5 --rerun 3 --skip-existing \
  --batch-size 256 --lr 1e-3 \
  --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5 \
  --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-6 \
  --patience 200 --dagma-s 1.0 --lambda-dag 100 --lambda-l1 0.0 \
  --lambda-collider 10.0 \
  --gate-floor 0 \
  --freeze-dag-when-stable --freeze-dag-min-epochs 30 \
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3 \
  --freeze-dag-penalty-threshold 1e-4 \
  --freeze-dag-max-epochs 400 \
  --validation-exact-mc-samples 10000 \
  --lambda-query-decay-epochs 300 \
  --query-do X=1 --query-target Y=1 --query-direction both"

CONFIGS=()
for LQMAX in "${LQMAX_VALUES[@]}"; do
  for LQMIN in "${LQMIN_VALUES[@]}"; do
    for DC in "${DAG_CONSTRAINT_VALUES[@]}"; do
      for AN in "${ADJ_NORM_VALUES[@]}"; do
        CONFIGS+=("${LQMAX}|${LQMIN}|${DC}|${AN}")
      done
    done
  done
done

echo "Total configs: ${#CONFIGS[@]}"
echo "GPUs: ${GPUS[*]}"
echo ""

NUM_GPUS=${#GPUS[@]}
for gpu_idx in "${!GPUS[@]}"; do
  GPU=${GPUS[$gpu_idx]}
  (
    for ((i=gpu_idx; i<${#CONFIGS[@]}; i+=NUM_GPUS)); do
      IFS='|' read -r LQMAX LQMIN DC AN <<< "${CONFIGS[$i]}"
      EXP_NAME="pag_lqmax${LQMAX}_lqmin${LQMIN}_${DC}_adj${AN}"
      LOG_DIR="out/${EXP_NAME}"
      mkdir -p "${LOG_DIR}"
      LOG_FILE="${LOG_DIR}/train.log"
      echo "[GPU ${GPU}] Starting ${EXP_NAME} (config ${i}) -> ${LOG_FILE}"
      conda run -n ctfed python -m src.pag_main "${EXP_NAME}" \
        ${COMMON_ARGS} --gpu "${GPU}" \
        --lambda-query-max "${LQMAX}" \
        --lambda-query-min "${LQMIN}" \
        --dag-constraint "${DC}" \
        --adjacency-normalization "${AN}" \
        > "${LOG_FILE}" 2>&1
      echo "[GPU ${GPU}] Finished ${EXP_NAME}"
    done
    echo "[GPU ${GPU}] All configs done."
  ) &
done
wait
echo "All sweeps complete."
