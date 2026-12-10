"""safe_v42 (task 4.62): Pool.order (bot.engine_term sets it from WEIGHTS engine_order; False = safe_v41 exactly):
values() scores the distinct valid worlds heaviest first (a stable sort by summed belief weight), so a deadline drops
the lightest worlds instead of a random share. values() also stores Pool.mass = the share of the valid worlds' weight
that was scored (0.0 when no world is valid).

safe_v41 (task 4.60): Stockfish as an evaluator of our candidate moves in the sampled worlds.

Stockfish 19 (GPL v3, https://stockfishchess.org, github.com/official-stockfish/Stockfish; source, licence and
authors in stockfish/) is built from source by build.sh into stockfish/stockfish-avx2.bin and
stockfish/stockfish-sse41.bin. It loads the default network stockfish/nn-1a298aa575a0.nnue (EvalFile option).

How it is used (bot.choose_move, only when WEIGHTS['engine_w'] is not 0):
  - Pool.start(): before 'ready', after the worker pool has forked, start `count` engine processes (UCI, Threads 1,
    Hash 16). The binary is chosen with a self-test (uci, EvalFile, isready, a depth-2 search of the start position
    with the right best move format): AVX2 first, then SSE4.1/POPCNT; if neither passes, the engine is off for the
    game. The engine's stdout is a pipe read only by this module, its stderr goes to /dev/null, its stdin is a pipe:
    nothing it prints can reach the protocol stdout.
  - Pool.values(worlds, moves, side, deadline, limit): the candidate moves are scored in each distinct sampled
    world (a full chess position: the belief particle) with one 'go <limit> searchmoves ...' and MultiPV = the
    number of candidates that are legal chess moves there. Each move's score (centipawns from our side; mate = +-1)
    maps to tanh(cp / CP_SCALE). A candidate that is pseudo-legal but leaves our king attacked gets -1 (the
    opponent can capture the king). Worlds that are not valid chess input (a king missing, the opponent's king
    attacked = we can capture it, impossible checks, wrong side to move) are skipped: fowcore's king-capture search
    and the risk filter handle them. The values are averaged with the belief weights over the worlds finished by
    the deadline (a world still running at the deadline is stopped and dropped). A move without any value gets the
    mean of the other moves' values (no effect on its rank).
  - Any failure (no answer by deadline + GRACE, a closed pipe, a parse error) closes the pool for the rest of the
    game (Pool.alive False); the decision continues without the engine term.
"""
import math
import os
import select
import subprocess
import time

import chess

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, 'stockfish')
NET = os.path.join(FOLDER, 'nn-1a298aa575a0.nnue')
BINARIES = ('stockfish-avx2.bin', 'stockfish-sse41.bin')
CP_SCALE = 600.0
GRACE = 0.3        # seconds after the deadline for an engine to answer 'stop'
START_SECONDS = 5.0  # per engine start + self-test
START_TOTAL = 8.0    # all engine starts together (the arena allows 15 s before "ready"; the rest of main() takes ~1-3 s)


class EngineFailed(Exception):
    pass


class Engine:
    """One UCI process. Lines are read with select + os.read on a private buffer (never blocks past a deadline)."""

    def __init__(self, path, net=NET, deadline=None):
        self.path = path
        self.buffer = b''
        self.pending = []  # complete lines read but not consumed yet
        self.process = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, close_fds=True, cwd=FOLDER)
        deadline = time.monotonic() + START_SECONDS if deadline is None else deadline
        try:
            self.send('uci')
            self.read_until('uciok', deadline)
            self.send(f'setoption name EvalFile value {net}')
            self.send('setoption name Threads value 1')
            self.send('setoption name Hash value 16')
            self.send('isready')
            self.read_until('readyok', deadline)
            # self-test: a real search (the network is used) with the expected answer format
            self.send('position startpos')
            self.send('go depth 2')
            lines = self.read_until('bestmove', deadline)
            best = lines[-1].split()
            if len(best) < 2 or chess.Move.from_uci(best[1]) not in chess.Board().legal_moves:
                raise EngineFailed(f'self-test answer {lines[-1]!r}')
            if not any(' score cp ' in line for line in lines):
                raise EngineFailed('self-test: no score line')
        except BaseException:
            self.close()
            raise

    def send(self, line):
        try:
            self.process.stdin.write((line + '\n').encode())
            self.process.stdin.flush()
        except (OSError, ValueError) as error:
            raise EngineFailed(f'write failed: {error!r}')

    def fileno(self):
        return self.process.stdout.fileno()

    def fill(self, timeout):
        """Read what the engine has written within timeout seconds into self.pending (complete lines only)."""
        ready, _, _ = select.select([self.fileno()], [], [], max(0.0, timeout))
        if ready:
            chunk = os.read(self.fileno(), 65536)
            if not chunk:
                raise EngineFailed('engine closed its output')
            self.buffer += chunk
            *lines, self.buffer = self.buffer.split(b'\n')
            self.pending += [line.decode('ascii', 'replace').strip() for line in lines]

    def take_until(self, token, lines):
        """Move pending lines to `lines` up to and including the first line starting with token. True if found."""
        while self.pending:
            line = self.pending.pop(0)
            lines.append(line)
            if line.startswith(token):
                return True
        return False

    def read_until(self, token, deadline):
        lines = []
        while not self.take_until(token, lines):
            now = time.monotonic()
            if now > deadline:
                raise EngineFailed(f'no {token!r} by the deadline')
            self.fill(deadline - now)
        return lines

    def close(self):
        try:
            if self.process.poll() is None:
                try:
                    self.process.stdin.write(b'quit\n')
                    self.process.stdin.flush()
                except Exception:
                    pass
                try:
                    self.process.wait(0.2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(1.0)
        except Exception:
            pass
        for stream in (self.process.stdin, self.process.stdout):
            try:
                stream.close()
            except Exception:
                pass


def chess_board(board, side):
    """The world as a plain chess.Board (standard castling rules; the particles are referee.FowBoard, whose castling
    ignores attacked squares) with cleaned castling rights, if it is a valid chess position with `side` to move
    (Stockfish input); else None (a king missing, the opponent's king attacked = we can capture it, an impossible
    check, the wrong side to move, ...)."""
    if board.turn != side:
        return None
    if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
        return None
    if board.is_attacked_by(side, board.king(not side)):
        return None
    test = chess.Board(board.fen(en_passant='legal'))
    test.castling_rights = test.clean_castling_rights()
    if test.status() != chess.STATUS_VALID:
        return None
    return test


def chess_input(board, side):
    """True if the world is valid Stockfish input with `side` to move."""
    return chess_board(board, side) is not None


def world_command(test, moves):
    """(fen, moves sent to the engine, fixed values) for one world (test: a chess_board()). fixed: {move: -1.0} for
    candidates that are pseudo-legal but leave our king attacked (the opponent can capture it). Other candidates
    that are not legal chess moves (e.g. castling through an attacked square, legal in Fog of War) get no value in
    this world."""
    legal, fixed = [], {}
    for move in moves:
        if test.is_legal(move):
            legal.append(move)
        elif test.is_pseudo_legal(move) and test.is_into_check(move):
            fixed[move] = -1.0
    return test.fen(en_passant='legal'), legal, fixed


def parse_scores(lines, legal):
    """{move: value} from the last 'info ... multipv k ... score ... pv m' line of each move."""
    by_uci = {move.uci(): move for move in legal}
    values = {}
    for line in lines:
        if not line.startswith('info ') or ' pv ' not in line or ' score ' not in line:
            continue
        parts = line.split()
        if 'upperbound' in parts or 'lowerbound' in parts:
            continue
        index = parts.index('score')
        kind, number = parts[index + 1], int(parts[index + 2])
        move = by_uci.get(parts[parts.index('pv') + 1])
        if move is None:
            continue
        if kind == 'cp':
            values[move] = math.tanh(number / CP_SCALE)
        elif kind == 'mate':
            values[move] = 1.0 if number > 0 else -1.0
    return values


class Pool:
    def __init__(self):
        self.engines, self.alive, self.binary, self.error = [], False, None, None
        # safe_v42 (task 4.62): order = heaviest worlds first in values(); mass = the scored share of the last call
        self.order, self.mass = False, 0.0

    def start(self, count=2, folder=FOLDER, net=NET, log=None):
        """Start `count` engines of the first binary that passes the self-test (all within START_TOTAL seconds).
        True if they run."""
        overall = time.monotonic() + START_TOTAL
        for name in BINARIES:
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                self.error = f'{name} missing'
                continue
            engines = []
            try:
                for _ in range(max(1, int(count))):
                    engines.append(Engine(path, net, min(time.monotonic() + START_SECONDS, overall)))
            except Exception as error:
                for engine in engines:
                    engine.close()
                self.error = f'{name}: {error!r}'
                if log is not None:
                    log(f'engine {name} failed its start/self-test ({error!r})')
                continue
            self.engines, self.alive, self.binary = engines, True, name
            return True
        return False

    def close(self):
        for engine in self.engines:
            engine.close()
        self.engines, self.alive = [], False

    def fail(self, reason):
        self.error = reason
        self.close()

    def values(self, worlds, moves, side, deadline, limit='depth 2'):
        """({move: weighted mean value}, worlds done, valid worlds) or None if the engine failed. worlds: [(board,
        weight)], repeated board objects are scored once (their weights add up)."""
        if not self.alive:
            return None
        merged = {}
        for board, weight in worlds:
            entry = merged.get(id(board))
            if entry is None:
                merged[id(board)] = [board, weight]
            else:
                entry[1] += weight
        jobs = [(test, weight) for test, weight in ((chess_board(board, side), weight)
                                                    for board, weight in merged.values()) if test is not None]
        if self.order:  # safe_v42 (task 4.62): heaviest first; a stable sort keeps the draw order among equal weights
            jobs.sort(key=lambda job: job[1], reverse=True)
        total = sum(weight for _, weight in jobs)  # safe_v42: the valid worlds' weight (for self.mass)
        scored = 0.0                               # safe_v42: the weight of the worlds done
        totals = {move: 0.0 for move in moves}
        masses = {move: 0.0 for move in moves}
        done = 0
        queue = list(jobs)
        running = {}  # engine -> (lines, legal, fixed, weight)
        try:
            while queue or running:
                now = time.monotonic()
                if now >= deadline:
                    break
                for engine in self.engines:
                    if engine in running or not queue:
                        continue
                    board, weight = queue.pop(0)
                    fen, legal, fixed = world_command(board, moves)
                    if not legal:
                        if fixed:
                            for move, value in fixed.items():
                                totals[move] += weight * value
                                masses[move] += weight
                            done += 1
                            scored += weight  # safe_v42
                        continue
                    engine.send(f'position fen {fen}')
                    engine.send(f'setoption name MultiPV value {len(legal)}')
                    engine.send(f'go {limit} searchmoves ' + ' '.join(move.uci() for move in legal))
                    running[engine] = ([], legal, fixed, weight)
                if not running:
                    continue
                ready, _, _ = select.select([engine.fileno() for engine in running], [], [],
                                            max(0.0, deadline - time.monotonic()))
                for engine in list(running):
                    if engine.fileno() in ready:
                        engine.fill(0.0)
                    lines, legal, fixed, weight = running[engine]
                    if engine.take_until('bestmove', lines):
                        del running[engine]
                        values = parse_scores(lines, legal)
                        values.update(fixed)
                        for move, value in values.items():
                            totals[move] += weight * value
                            masses[move] += weight
                        done += 1
                        scored += weight  # safe_v42
            # the deadline: stop the engines still searching and drop their worlds
            limit_time = time.monotonic() + GRACE
            for engine in list(running):
                engine.send('stop')
            for engine in list(running):
                lines = running.pop(engine)[0]
                while not engine.take_until('bestmove', lines):
                    if time.monotonic() > limit_time:
                        raise EngineFailed('no bestmove after stop')
                    engine.fill(limit_time - time.monotonic())
        except EngineFailed as error:
            self.fail(f'engine failed: {error}')
            return None
        except Exception as error:  # a bug here must not cost the move
            self.fail(f'engine error: {error!r}')
            return None
        self.mass = scored / total if total > 0 else 0.0  # safe_v42 (task 4.62)
        means = {move: totals[move] / masses[move] for move in moves if masses[move] > 0}
        if means:
            neutral = sum(means.values()) / len(means)
            for move in moves:
                means.setdefault(move, neutral)
        return means, done, len(jobs)
