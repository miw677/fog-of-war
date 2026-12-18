#!/usr/bin/env python3
"""Test bot: plays capture-first random moves and reports on stderr what its sandbox allows.

Every report is one stderr line: "[probe] " + a JSON object. probe_config.json (next to this file) may set:
  outside      a file to try to write (outside the workspace)
  think        seconds of busy work per move
  ponder       true: a thread that computes all the time, also on the opponent's turn
  spawn        how many child processes to try to start
  oom_at_move  at this move, allocate (and touch) oom_mb MB
  stderr_kb    write this many KiB of filler to stderr before "ready"
"""
import errno
import json
import os
import random
import resource
import socket
import subprocess
import sys
import threading
import time

import chess

ENV_KEYS = ('PATH', 'HOME', 'TMPDIR', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTHON_CPU_COUNT',
            'LD_LIBRARY_PATH', 'CPLUS_INCLUDE_PATH', 'CARGO_HOME', 'VIRTUAL_ENV', 'PYTHONPATH')
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}


def report(**items):
    print('[probe] ' + json.dumps(items), file=sys.stderr, flush=True)


def attempt(fn):
    try:
        fn()
        return 'ok'
    except OSError as exc:
        return errno.errorcode.get(exc.errno, str(exc.errno))


def append(path):
    with open(path, 'a') as f:
        f.write('x')


def probes(cfg):
    report(cwd=os.getcwd(), uid=os.getuid(), affinity=sorted(os.sched_getaffinity(0)), cpu_count=os.cpu_count(),
           env={key: os.environ.get(key) for key in ENV_KEYS},
           interfaces=[name for _, name in socket.if_nameindex()])
    report(tcp=attempt(lambda: socket.create_connection(('127.0.0.1', 9), timeout=1).close()))
    if cfg.get('outside'):
        report(write_outside=attempt(lambda: append(cfg['outside'])))
    tmpdir = os.environ.get('TMPDIR', '/tmp')
    report(write_workspace=attempt(lambda: append('probe_written.txt')),
           write_tmpdir=attempt(lambda: append(os.path.join(tmpdir, 'probe_written.txt'))))
    counter = 'games_seen.txt'
    seen = int(open(counter).read()) if os.path.exists(counter) else 0
    with open(counter, 'w') as f:
        f.write(str(seen + 1))
    report(games_seen=seen)
    children = []
    error = None
    try:
        for _ in range(cfg.get('spawn', 0)):
            children.append(subprocess.Popen(['sleep', '5']))
    except OSError as exc:
        error = errno.errorcode.get(exc.errno, str(exc.errno))
    report(spawned=len(children), spawn_error=error)
    for child in children:
        child.kill()
        child.wait()


def spin():
    while True:
        pass


def candidates(observation, side):
    """Moves that are surely legal: own pieces, visible targets, no hidden squares on the way, no castling."""
    board = chess.Board(None)
    board.turn = side
    for square, char in enumerate(observation):
        if char not in '?-':
            board.set_piece_at(square, chess.Piece.from_symbol(char))
    board.castling_rights = chess.BB_EMPTY
    moves = []
    for move in board.generate_pseudo_legal_moves():
        if observation[move.to_square] == '?':
            continue
        if board.piece_at(move.from_square).piece_type != chess.KNIGHT and any(
                observation[sq] == '?' for sq in chess.SquareSet(chess.between(move.from_square, move.to_square))):
            continue
        moves.append(move)
    return board, moves


def main():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe_config.json')) as f:
        cfg = json.load(f)
    rng = random.Random(cfg.get('seed', 1))
    if sys.stdin.readline().strip() != 'fow':
        return
    side = sys.stdin.readline().split()[0] == 'w'
    probes(cfg)
    for _ in range(cfg.get('stderr_kb', 0)):
        print('.' * 1023, file=sys.stderr)
    sys.stderr.flush()
    print('ready', flush=True)
    observation, moves_made, sent = None, 0, None
    off_cpu = off_wall = 0.0
    hog = None
    for raw in sys.stdin:
        line = raw.strip()
        if len(line) == 64:
            observation = line
            continue
        float(line)                                       # the clock prompt: our turn has started
        if sent is not None:
            usage = resource.getrusage(resource.RUSAGE_SELF)
            off_cpu += usage.ru_utime + usage.ru_stime - sent[0]
            off_wall += time.monotonic() - sent[1]
        moves_made += 1
        if moves_made == cfg.get('oom_at_move'):
            report(allocating_mb=cfg['oom_mb'])
            hog = b'x' * (cfg['oom_mb'] * 1024 * 1024)
            report(allocated=len(hog))
        end = time.monotonic() + cfg.get('think', 0)
        while time.monotonic() < end:
            pass
        board, moves = candidates(observation, side)
        if not moves:
            return
        move = max(moves, key=lambda m: (VALUES[board.piece_at(m.to_square).piece_type] * 10
                                         if board.piece_at(m.to_square) else 0) + rng.random())
        if cfg.get('ponder') and moves_made == 1:
            threading.Thread(target=spin, daemon=True).start()
        print('move ' + move.uci(), flush=True)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        sent = (usage.ru_utime + usage.ru_stime, time.monotonic())
        if moves_made % 5 == 0:
            report(moves=moves_made, off_turn_cpu=round(off_cpu, 3), off_turn_wall=round(off_wall, 3))


if __name__ == '__main__':
    main()
