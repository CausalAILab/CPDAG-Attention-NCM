#!/usr/bin/env bash

# Combined chain + backdoor reinforce sweep using the v2 freeze-gate config
# AND auto-detected canonical query per graph (read from the precomputed
# <graph>_ground_truth_bounds.json via scripts/_query_from_metadata.py).
#
# The v2 freeze-gate config (vs v1):
#   * --freeze-dag-min-epochs       150 -> 250  (past entropy-anneal horizon)
#   * --freeze-dag-edge-confidence  0.8 -> 0.5  (trivially passing; 0.8 gate
#                                                was silently bypassed by the
#                                                override-adjacency context)
#   * --freeze-dag-order-confidence 0.8 -> 0.0  (same; trivially passing)
#   * --freeze-dag-nll-slack        0.04 -> 0.06 (NLL settles ~0.06 above
#                                                  target with active query
#                                                  lambda; 0.04 never freed)
#
# Why v3 EXP_NAMEs (new from v2):
#   The v2 chain run was launched with --query-do X=1 --query-target Z=1,
#   but chain_ground_truth_bounds.json only ships GT bounds for the (X, Y)
#   query. load_paper_bound_ground_truth keys lookups on the do-value alone
#   (not the target variable), so it silently returned P(Y=1|do(X=1))
#   bounds while the model trained for P(Z=1|do(X=1)). Plots showed wrong
#   GT lines; chain results were not actually broken, just misaligned.
#   The per-graph sweep scripts now call scripts/_query_from_metadata.py to
#   read the canonical query from the GT JSON, so this whole class of
#   target-variable mismatch is fixed at the source.
#
# Outputs written under NEW EXP_NAMEs (v3) to avoid overwriting v2 results
# (which had the wrong chain query):
#   out/pag_reinforce_chain_sweep_v3/...
#   out/pag_reinforce_backdoor_sweep_v3/...
#   logs/pag_reinforce_chain_sweep_v3.log
#   logs/pag_reinforce_backdoor_sweep_v3.log
#
# Each per-graph sweep uses --skip-existing internally so partial progress
# is resumable. The two sweeps run sequentially (chain first, backdoor
# second). The per-graph helper ALSO verifies the precomputed data files
# exist for every trial -- if a file is missing, the sweep fails fast
# with a clear error rather than silently regenerating data via CTM (which
# would desynchronise from the shipped GT bounds).
#
# Usage:
#   bash scripts/run_reinforce_chain_backdoor.sh
#   # or pick a different GPU:
#   GPU=1 bash scripts/run_reinforce_chain_backdoor.sh

set -euo pipefail

GPU="${GPU:-0}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

CHAIN_EXP="${CHAIN_EXP:-pag_reinforce_chain_sweep_v3}"
BACKDOOR_EXP="${BACKDOOR_EXP:-pag_reinforce_backdoor_sweep_v3}"

echo "============================================================"
echo "[1/2] Chain sweep -> out/${CHAIN_EXP}/"
echo "============================================================"
EXP_NAME="${CHAIN_EXP}" GPU="${GPU}" \
  bash "${SCRIPT_DIR}/chain/run_reinforce_sweep.sh"

echo
echo "============================================================"
echo "[2/2] Backdoor sweep -> out/${BACKDOOR_EXP}/"
echo "============================================================"
EXP_NAME="${BACKDOOR_EXP}" GPU="${GPU}" \
  bash "${SCRIPT_DIR}/backdoor/run_reinforce_sweep.sh"

echo
echo "============================================================"
echo "Done. Results:"
echo "  out/${CHAIN_EXP}/"
echo "  out/${BACKDOOR_EXP}/"
echo "Logs:"
echo "  logs/${CHAIN_EXP}.log"
echo "  logs/${BACKDOOR_EXP}.log"
echo "============================================================"
