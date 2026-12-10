#!/bin/bash
# safe_v24 (task 4.34): build the C++ world search (the arena runs this before the games).
# safe_v41 (task 4.60): also build Stockfish 19 (GPL v3, source in stockfish/src, see stockfish/SOURCES.txt) with g++
# only (no make): stockfish/stockfish-avx2.bin and stockfish/stockfish-sse41.bin (the flags of the official Makefile's
# x86-64-avx2 and x86-64-sse41-popcnt targets, without LTO and with the network loaded from a file: NNUE_EMBEDDING_OFF).
# Two compiler jobs at a time. A failed Stockfish build is not fatal: the bot then plays with the engine off.
set -euo pipefail
cd "$(dirname "$0")"
CXX=g++
command -v g++ >/dev/null 2>&1 || CXX=g++-12  # a machine with only the g++-12 package
"$CXX" -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -shared -fPIC -o libfowcore.so fowcore.cpp

SF_SRCS="attacks.cpp benchmark.cpp bitboard.cpp evaluate.cpp main.cpp misc.cpp movegen.cpp movepick.cpp position.cpp
search.cpp thread.cpp timeman.cpp tt.cpp uci.cpp ucioption.cpp tune.cpp syzygy/tbprobe.cpp nnue/nnue_accumulator.cpp
nnue/nnue_misc.cpp nnue/network.cpp nnue/features/half_ka_v2_hm.cpp nnue/features/full_threats.cpp
nnue/features/pp_3wide.cpp engine.cpp score.cpp memory.cpp"
SF_BASE="-Wall -Wcast-qual -fno-exceptions -std=c++17 -m64 -DNDEBUG -O3 -funroll-loops -DIS_64BIT -fno-ipa-cp-clone
-fconstexpr-ops-limit=500000000 -DNNUE_EMBEDDING_OFF -msse -msse3 -mpopcnt -DUSE_POPCNT -DUSE_SSE41 -msse4.1
-DUSE_SSSE3 -mssse3 -DUSE_SSE2 -msse2"

build_stockfish() {  # $1 = avx2 | sse41
    local arch=$1 flags objects out
    case $arch in
        avx2) flags="$SF_BASE -DUSE_AVX2 -mavx2 -mbmi -DARCH=x86-64-avx2" ;;
        sse41) flags="$SF_BASE -DARCH=x86-64-sse41-popcnt" ;;
    esac
    objects="stockfish/obj-$arch"
    out="stockfish/stockfish-$arch.bin"
    rm -rf "$objects" "$out"
    mkdir -p "$objects"
    export CXX flags objects
    # shellcheck disable=SC2016
    printf '%s\n' $SF_SRCS | xargs -P 2 -I{} sh -c \
        '$CXX $flags -c -o "$objects/$(echo {} | tr / _).o" "stockfish/src/{}" 2>/dev/null' || return 1
    "$CXX" $flags -o "$out.tmp" "$objects"/*.o -m64 -Wl,--no-as-needed -lpthread -lrt || return 1
    mv "$out.tmp" "$out" || return 1
    rm -rf "$objects"
}

for arch in avx2 sse41; do
    started=$(date +%s)
    if build_stockfish "$arch"; then
        echo "build.sh: stockfish-$arch.bin built in $(( $(date +%s) - started )) s" >&2
    else
        rm -rf "stockfish/obj-$arch" "stockfish/stockfish-$arch.bin.tmp"
        echo "build.sh: stockfish-$arch.bin FAILED (the bot plays without it)" >&2
    fi
done
