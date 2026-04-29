#!/usr/bin/env bash

# Self-generated-data version of scripts/backdoor/run_reinforce.sh.
# Single trial / single rerun (not a sweep). Drops --load-paper-bound-dataset
# and instead generates the synthetic backdoor DGP on the fly with these
# per-pair filters on the three GT bound candidates
#   { P(Y=1),  P(Y=1 | X=0),  sum_z P(Y=1 | X=0, Z=z) P(Z=z) }:
#   * full support: every joint state has P(V=v) > 0.02
#   * |P(Y=1|X=0) - p_adjusted| >= 0.10  (confounding bias, structurally hard
#     pair so it gets the larger budget)
#   * |P(Y=1) - P(Y=1|X=0)| >= 0.05 and |P(Y=1) - p_adjusted| >= 0.05
#     (marginal separated from each other candidate)
#   * c2_scale = 2 (richer CTM realisations, matching the paper-bound dim=1
#     dataset hyperparams for backdoor).
#   * up to 50 resample attempts per trial seed; raises if none satisfy.
#
# Override EXP_NAME to write to a different output dir, GPU to pick a device,
# and TRIAL to pick a different starting seed (changes get_data_seed).

set -euxo pipefail

EXP_NAME="${EXP_NAME:-pag_reinforce_backdoor_synth}"
TRIAL="${TRIAL:-0}"

args=(
  --synthetic-rows 10000 --graph backdoor --trial "[${TRIAL}]"
  --synthetic-c2-scale 2.0
  --synthetic-min-state-prob 0.02
  --synthetic-min-cond-adjusted-gap 0.10
  --synthetic-min-marginal-separation 0.05
  --synthetic-min-pairwise-candidate-gap 0.0
  --synthetic-min-query-bound-gap 0.0
  --synthetic-max-resample-attempts 50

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
  --freeze-dag-when-stable --freeze-dag-min-epochs 150
  --freeze-dag-window 5 --freeze-dag-adj-tol 1e-3
  --freeze-dag-edge-confidence 0.8 --freeze-dag-order-confidence 0.8
  --freeze-dag-penalty-threshold 1e-4 --freeze-dag-max-epochs 600
  --freeze-dag-nll-slack 0.04
  --query-for-freeze
  --post-freeze-max-epochs 50
  --validation-exact-mc-samples 10000
  --query-do X=0 --query-target Y=1 --query-direction minimize

  # --- pre-freeze: dual (A2 dual ascent); post-freeze: schedule (log-linear decay) ---
  --pre-freeze-lam-mode dual --post-freeze-lam-mode schedule
  --query-lam-init 30.0 --query-lam-lr 0.5 --query-lam-cap 35.0 --query-lam-floor 0.01
  --query-lam-grow-rate 0.05
  --query-dual-update-freq epoch --query-dual-nll-ema-alpha 0.9
  --post-freeze-query-lam-init 0.1 --post-freeze-query-lam-min 0.01
  --post-freeze-query-lam-decay-epochs 100

  --nll-constraint-target auto
  --pre-freeze-nll-constraint-slack 0.10 --post-freeze-nll-constraint-slack 0.02
  --nll-constraint-warmup-epochs 10
  --max-epochs 600
  --dag-constraint dagma --gpu "${GPU:-0}"
)

PYBIN="${PYBIN:-python}"
"${PYBIN}" -m src.pag_main "${EXP_NAME}" "${args[@]}" 2>&1 | tee "REINFORCE_${EXP_NAME}.log"
