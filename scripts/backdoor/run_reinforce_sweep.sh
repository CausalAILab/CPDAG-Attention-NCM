#!/usr/bin/env bash

# Sweep version of scripts/backdoor/run_reinforce.sh.
# Runs trials 0-4 x 3 reruns (15 trial/rerun combos) for the backdoor graph,
# loading the precomputed paper-bound datasets under
# dat/paper_bound_datasets/graph=backdoor-n_samples=10000-dim=1-trial_index={0..4}
# (the regenerated datasets with |cond - adj| >= 0.10 confounding bias).
# Each combo trains BOTH a maximize and a minimize model into trial=N/R/,
# producing one finalvalidation_result.json per (trial, rerun) with max_ /
# min_ prefixed keys (consumed natively by scripts/plot_pag_bounds.py).
# Uses --skip-existing so it can be resumed on failure.
# Override EXP_NAME to write to a different output dir, GPU to pick a device.

set -euxo pipefail

EXP_NAME="${EXP_NAME:-pag_reinforce_backdoor_sweep_v3}"
# TRIAL_SPEC is forwarded as the value of --trial. Defaults to 5 (i.e. trials
# 0,1,2,3,4). Override with e.g. TRIAL_SPEC='[2]' to run only trial 2 for
# smoke tests.
TRIAL_SPEC="${TRIAL_SPEC:-5}"
# RERUN_COUNT is forwarded as the value of --rerun. Defaults to 3 (i.e.
# reruns 0,1,2). Override with e.g. RERUN_COUNT=2 to run only reruns 0,1
# for targeted corrections.
RERUN_COUNT="${RERUN_COUNT:-3}"
# QUERY_DIRECTION is forwarded as the value of --query-direction. Defaults
# to 'both' so each (trial, rerun) emits both max_/min_-prefixed keys in a
# single finalvalidation_result.json. Override with 'minimize' or 'maximize'
# to limit the run to a single direction (e.g. for re-running only the
# direction that misbehaved on a particular trial).
QUERY_DIRECTION="${QUERY_DIRECTION:-both}"

# --- Auto-extract the canonical query from the precomputed GT JSON, and
# verify that data files exist for every trial so we LOAD data rather than
# silently re-generate it via CTM (which would desynchronise from the GT
# bounds). The helper exits non-zero with a descriptive error if anything
# is wrong.
SCRIPT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QUERY_INFO=$(python "${SCRIPT_ROOT}/_query_from_metadata.py" backdoor 5 10000 1)
eval "${QUERY_INFO}"
echo "[backdoor sweep] auto-detected query: do=${DO} target=${TARGET}"

args=(
  # Load the precomputed backdoor datasets shipped under
  # dat/paper_bound_datasets/graph=backdoor-n_samples=10000-dim=1-trial_index=*
  # The pipeline will also pick up each directory's
  # backdoor_ground_truth_bounds.json so validation logging compares against
  # the true population-level P(Y=1 | do(X=0)) bounds rather than a
  # finite-sample estimate.
  --load-paper-bound-dataset
  --synthetic-rows 10000 --graph backdoor
  --trial "${TRIAL_SPEC}" --rerun "${RERUN_COUNT}"
  --paper-bound-dataset-dim 1
  --batch-size 256 --lr 1e-3
  --post-freeze-lr 1e-4 --post-freeze-plateau-factor 0.5
  --post-freeze-plateau-patience 10 --post-freeze-min-lr 1e-7
  --patience 250 --dagma-s 1.0 --lambda-dag 0.3 --lambda-l1 0.0
  --lambda-collider 0.0
  --gate-floor 0
  --adjacency-normalization none
  --struct-grad reinforce
  --reinforce-baseline-alpha 0.9
  --reinforce-nll-dual-init 6.0 --reinforce-nll-dual-lr 0.5 --reinforce-nll-dual-cap 50.0
  --reinforce-nll-dual-floor 0.1
  --reinforce-collider-weight 0
  # --- freeze gate config (v2) ---
  # min_epochs raised 150 -> 250: the entropy bonus anneals over 200 epochs,
  # so freeze can only become eligible 50+ epochs AFTER the bonus has fully
  # decayed and the order/edge distributions have had a chance to actually
  # concentrate. Was causing rerun=0 to freeze at epoch 163 onto a wrong DAG.
  # edge/order-confidence dropped from 0.8 -> 0.5 / 0.0 (trivially passing).
  # In REINFORCE mode these gates are silently bypassed during validation
  # (the override-adjacency context makes _structure_confidence short-circuit
  # to (1.0, 1.0)), so they were already not enforcing anything. Setting them
  # to 0.5 / 0.0 makes the disabling explicit and the diagnostic message
  # honest. The remaining gates (min_epochs + map_dag_stable + NLL slack)
  # carry the load.
  # nll-slack raised 0.04 -> 0.06: with --query-lam-cap 20 + --query-direction
  # constantly pulling away from MLE, the NLL settles ~0.06 above target;
  # tighter slack meant freeze never fired and runs ran out the clock.
  --freeze-dag-when-stable --freeze-dag-min-epochs 250
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.5 --freeze-dag-order-confidence 0.0
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 600
  --freeze-dag-nll-slack 0.06
  --on-error continue
  --query-for-freeze
  --post-freeze-max-epochs 50
  --validation-exact-mc-samples 10000
  # Query auto-extracted from backdoor_ground_truth_bounds.json above.
  --query-do "${DO}" --query-target "${TARGET}" --query-direction "${QUERY_DIRECTION}"

  # --- order-entropy bonus on order_logits (REINFORCE pre-freeze only) ---
  # Linearly anneals from 0.5 -> 0 over the first 150 epochs so it is gone
  # by the time freeze gates may start firing (--freeze-dag-min-epochs 150).
  # Diagnosed need: trial=2 minimize collapsed onto map_order=Y,Z,X (Y first),
  # which structurally precludes the backdoor adjustment X<-Z->Y / X->Y. The
  # entropy bonus keeps the order distribution from peaking on a wrong
  # permutation while NLL is still loose.
  --order-entropy-bonus 5 --order-entropy-anneal-epochs 200

  # --- pre-freeze: dual (A2 dual ascent); post-freeze: schedule (log-linear decay) ---
  # cap raised 35 -> 100 and grow-rate 0.05 -> 0.10: the previous cap was
  # being held the entire pre-freeze (lambda_q = 30 throughout in trial=2),
  # leaving no headroom to outpunish the marginal-collapse mode once the
  # entropy bonus has decayed.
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
