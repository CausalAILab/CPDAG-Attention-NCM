#!/usr/bin/env bash

# Top-level wrapper to run the four_clique reinforce sweep with the v2
# freeze-gate config and auto-detected canonical query (read from
# four_clique_ground_truth_bounds.json via scripts/_query_from_metadata.py).
#
# Output dir: out/pag_reinforce_four_clique_sweep_v3/
# Log:        logs/pag_reinforce_four_clique_sweep_v3.log
#
# Usage:
#   bash scripts/run_reinforce_four_clique.sh
#   GPU=1 bash scripts/run_reinforce_four_clique.sh

set -euo pipefail

GPU="${GPU:-0}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

EXP_NAME="${EXP_NAME:-pag_reinforce_four_clique_sweep_v3}"

echo "============================================================"
echo "four_clique sweep -> out/${EXP_NAME}/"
echo "============================================================"
EXP_NAME="${EXP_NAME}" GPU="${GPU}" \
  bash "${SCRIPT_DIR}/four_clique/run_reinforce_sweep.sh"

echo
echo "============================================================"
echo "Done. Results: out/${EXP_NAME}/"
echo "Log:           logs/${EXP_NAME}.log"
echo "============================================================"
