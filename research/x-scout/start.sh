#!/usr/bin/env bash
set -euo pipefail
LANE="/Users/alexcarney/workspace/rlvr-autorsi-bench/research/x-scout"
rm -f "$LANE/state/STOP"
tmux -L default kill-session -t ratchet-x-research 2>/dev/null || true
tmux -L default new-session -d -s ratchet-x-research "/opt/homebrew/bin/python3 -I -u $LANE/rx_agent.py $LANE"
