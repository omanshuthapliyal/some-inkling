#!/usr/bin/env bash
# Run every core experiment in order. Start it inside tmux so it survives a closed SSH session:
#   tmux new -s sie 'bash scripts/run_all.sh 2>&1 | tee -a results/run_all.log'
# Every step is resumable: if anything stops, run the same command again.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
step() { echo; echo "=== $(date '+%F %T') $*"; uv run python "$@"; }
step scripts/e1.py collect
step scripts/e1.py force
step scripts/e1.py nocot
step scripts/e1.py reader
step scripts/e1.py analyze
step scripts/e2.py collect
step scripts/e2.py analyze
step scripts/e3.py collect
step scripts/e3.py monitor
step scripts/e3.py analyze
echo "=== $(date '+%F %T') all done"
