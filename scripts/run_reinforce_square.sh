#!/usr/bin/env bash

# Run the 'square' reinforce sweep with the v2 freeze-gate configuration.
#
# Output:
#   out/pag_reinforce_square_sweep_v2/...
#   logs/pag_reinforce_square_sweep_v2.log
#
# Uses --skip-existing internally so partial progress is resumable.
#
# Usage:
#   bash scripts/run_reinforce_square.sh
#   # or pick a different GPU:
#   GPU=1 bash scripts/run_reinforce_square.sh
#   # or override the experiment name:
#   EXP_NAME=my_square_run bash scripts/run_reinforce_square.sh

set -euo pipefail

GPU="${GPU:-0}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

SQUARE_EXP="${EXP_NAME:-pag_reinforce_square_sweep_v3}"

echo "============================================================"
echo "Square sweep -> out/${SQUARE_EXP}/"
echo "============================================================"
EXP_NAME="${SQUARE_EXP}" GPU="${GPU}" \
  bash "${SCRIPT_DIR}/square/run_reinforce_sweep.sh"

echo
echo "============================================================"
echo "Done. Results:"
echo "  out/${SQUARE_EXP}/"
echo "Log:"
echo "  logs/${SQUARE_EXP}.log"
echo "============================================================"
