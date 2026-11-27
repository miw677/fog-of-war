#!/bin/bash
# safe_v24 (task 4.34): build the C++ world search (the arena runs this before the games).
set -euo pipefail
cd "$(dirname "$0")"
CXX=g++
command -v g++ >/dev/null 2>&1 || CXX=g++-12  # a machine with only the g++-12 package
"$CXX" -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -shared -fPIC -o libfowcore.so fowcore.cpp
