#!/bin/bash
# cc_v1 (champion clone): the arena runs this once before the games. Nothing to compile and no
# downloads, no torch. It checks that the code imports and that policy.onnx loads, gives 4096 move
# scores and picks legal first moves (bot.self_check), so a ZIP without a working model fails
# here instead of playing the fallback in rated games.
set -eu
cd "$(dirname "$0")"
python3 -c 'import cc_core'
python3 -c 'import sys, bot; sys.exit(bot.self_check())'
