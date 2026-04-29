#!/usr/bin/env bash

# Smoke-test wrapper: runs ONLY trial=2, minimize direction (3 reruns) using
# the regenerated backdoor dataset under
# dat/paper_bound_datasets/graph=backdoor-n_samples=10000-dim=1-trial_index=2.
# Writes to a separate output dir so it does not collide with the full sweep
# under out/pag_reinforce_backdoor_sweep/.
#
# Purpose:
#   The original full-sweep run for this trial's minimize direction collapsed
#   onto map_order=Y,Z,X (Y first), which structurally precludes the backdoor
#   adjustment X<-Z->Y / X->Y. The new pre-freeze entropy bonus on
#   order_logits (--order-entropy-bonus 0.5, linearly annealed over 150
#   epochs) plus a higher dual cap (--query-lam-cap 100, grow 0.10) is
#   designed to keep the order distribution from peaking on a wrong
#   permutation while NLL is still loose, then let the dual exploit it once
#   the bonus has decayed.
#
# Usage:
#   bash scripts/backdoor/run_reinforce_t2_min.sh
#   # or pick a different GPU:
#   GPU=1 bash scripts/backdoor/run_reinforce_t2_min.sh
#
# Output:
#   out/pag_reinforce_backdoor_t2_min/backdoor/trial=2/{0,1,2}/finalvalidation_result.json
#   logs/pag_reinforce_backdoor_t2_min.log
#
# Inspect with:
#   python -c "import json; d=json.load(open('out/pag_reinforce_backdoor_t2_min/backdoor/trial=2/0/finalvalidation_result.json')); print({k:v for k,v in d.items() if k.startswith(('min_val_exact_query_prob','min_val_gt_query','min_val_exact_table_query'))})"

EXP_NAME="${EXP_NAME:-pag_reinforce_backdoor_t2_min}" \
TRIAL_SPEC='[2]' \
QUERY_DIRECTION=minimize \
GPU="${GPU:-0}" \
exec bash "$(dirname "$0")/run_reinforce_sweep.sh"
