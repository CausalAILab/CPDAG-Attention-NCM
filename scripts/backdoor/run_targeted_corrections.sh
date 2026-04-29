#!/usr/bin/env bash

# Targeted single-direction reruns for the original
# out/pag_reinforce_backdoor_sweep/ results.
#
# Why we need this: certain (trial, rerun, direction) combos in the original
# sweep didn't push hard enough toward the GT extreme (e.g. trial=3 max
# stuck around 0.61 while GT upper is 0.70; trial=2 min stuck around 0.60
# while GT lower is 0.49). We want to retry just those combos with the v2
# freeze-gate config and the metadata-driven canonical query, then merge
# the new (better-converged) results back into the original combined files
# WITHOUT touching the directions / reruns the user is happy with.
#
# Pipeline:
#   1) Run the patch list into out/pag_reinforce_backdoor_fix/ -- one
#      single-direction sweep per (trial-set, direction) tuple. Each run
#      uses TRIAL_SPEC='[N]' RERUN_COUNT=K QUERY_DIRECTION=<dir> to scope
#      to exactly the combos we want.
#   2) Call merge_targeted_corrections.py to splice the new <dir>_* keys
#      from each fix file back into the matching original combined file
#      (preserving the keys for the OTHER direction). Originals are backed
#      up in-place to *.bak before merging.
#
# Patch list (matches the user's request):
#   trial=3, reruns 0..1, MAXIMIZE   (--trial '[3]' --rerun 2 max)
#   trial=2, rerun  0,    MINIMIZE   (--trial '[2]' --rerun 1 min)
#
# Output:
#   out/pag_reinforce_backdoor_fix/backdoor/trial={2,3}/.../finalvalidation_result.json
#   out/pag_reinforce_backdoor_sweep/backdoor/trial={2,3}/.../finalvalidation_result.json (merged)
#   logs/pag_reinforce_backdoor_fix.log
#
# Usage:
#   bash scripts/backdoor/run_targeted_corrections.sh
#   # or pick a different GPU:
#   GPU=1 bash scripts/backdoor/run_targeted_corrections.sh
#   # to skip the actual training and only run the merge step (e.g. if you
#   # already produced fix results in a previous invocation):
#   SKIP_RUN=1 bash scripts/backdoor/run_targeted_corrections.sh

set -euo pipefail

GPU="${GPU:-0}"
SCRIPT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SKIP_RUN="${SKIP_RUN:-0}"

ORIGINAL_EXP="${ORIGINAL_EXP:-pag_reinforce_backdoor_sweep}"
FIX_EXP="${FIX_EXP:-pag_reinforce_backdoor_fix}"

# (trial-spec, rerun-count, direction) tuples, encoded as colon-separated
# fields. The runner invokes the backdoor sweep script once per tuple.
patches=(
  "[3]:2:maximize"   # trial=3, reruns 0..1, max
  "[2]:1:minimize"   # trial=2, rerun  0,    min
)

if [[ "${SKIP_RUN}" == "0" ]]; then
  for spec in "${patches[@]}"; do
    IFS=':' read -r trial_spec rerun_count direction <<< "${spec}"
    echo "============================================================"
    echo "[fix] trial=${trial_spec} reruns=0..$((rerun_count-1)) direction=${direction}"
    echo "      -> out/${FIX_EXP}/backdoor/"
    echo "============================================================"
    EXP_NAME="${FIX_EXP}" \
    GPU="${GPU}" \
    TRIAL_SPEC="${trial_spec}" \
    RERUN_COUNT="${rerun_count}" \
    QUERY_DIRECTION="${direction}" \
      bash "${SCRIPT_ROOT}/backdoor/run_reinforce_sweep.sh"
  done
else
  echo "[fix] SKIP_RUN=1, skipping fresh training; will merge existing fix dir."
fi

echo
echo "============================================================"
echo "[merge] splicing fix results into out/${ORIGINAL_EXP}/"
echo "============================================================"
python "${SCRIPT_ROOT}/backdoor/merge_targeted_corrections.py" \
  --original "out/${ORIGINAL_EXP}" \
  --fix "out/${FIX_EXP}" \
  --graph backdoor \
  --patch '3,0,maximize' \
  --patch '3,1,maximize' \
  --patch '2,0,minimize'

echo
echo "============================================================"
echo "Done. Merged results in:  out/${ORIGINAL_EXP}/"
echo "Backups (one per merged file): *.bak.<timestamp>"
echo "============================================================"
