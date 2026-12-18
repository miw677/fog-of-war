#!/bin/bash
# cc_v1 (champion clone): start the bot. The cd lets tools/run_matches.py start it from another folder.
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec python3 -u bot.py "$@"
