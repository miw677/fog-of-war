#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec python3 -u bot.py --set pimc_belief_seconds=1.35 --set prior_weight=0.2 --set opp_model=3 "$@"
