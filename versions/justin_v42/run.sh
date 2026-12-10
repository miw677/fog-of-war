#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec python3 -u bot.py --set pimc_belief_seconds=1.9 --set prior_weight=0.2 --set opp_model=3 --set opp_net=1 --set opp_clone_mix=0.75 --set opp_clone_eps=0.01 --set engine_w=2 --set time_reserve=40 --set time_moves_left=50 --set engine_order=1 --set trap_veto=1 "$@"
