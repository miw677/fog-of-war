"""safe_v41 tests (task 4.60, plan logs/task460_plan.md): safe_v41 = safe_v35 + Stockfish 19 as an evaluator of the
candidate moves (engine.py; engine_w 0 by default = safe_v35). Run build.sh first (the engine tests skip without the
binaries).
1. FilesTests: every non-test file of safe_v35 except bot.py, build.sh and README.md is byte-identical here; bot.py
   differs from safe_v35's only by inserted lines plus the five version / wiring lines; build.sh starts with safe_v35's
   commands; the new files are engine.py, this file and stockfish/ (the official sf_19 source tree, the licence, the
   authors and the network with the pinned sha256s); the older test files change only the log prefix
   [safe_v35] -> [safe_v42], the weights-line tails (+ ' engine_w=0') and skip test_v35's FilesTests / WeightsTests
   and test_v34's WeightsTests.
2. WeightsTests: WEIGHTS equal safe_v35's plus the five engine entries, engine_w 0.
3. SameMovesTests (engine off = safe_v35 move for move): safe_v35 and safe_v41 (default engine_w 0) play the same
   games (deterministic mode, the @V35 match settings, the same seeds, a seeded random opponent, both colours) and
   print the same lines; no engine process is started.
4. EngineTests: the self-test start, the score parsing, values on hand positions (a queen win is best, a move into
   check gets -1, invalid worlds are skipped, repeated boards count once), the deadline, and the failure path (a dead
   engine -> None and the pool closed; a fake binary fails its self-test).
5. ProtocolTests: with engine_w 2 the bot starts 2 engines before 'ready', stdout holds only ready/move lines, the
   moves carry sf= notes; with the binaries missing (a copy of the folder without them) it logs 'engine NOT started',
   plays with engine_w 0 and stdout is still clean.
"""
import difflib
import hashlib
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import chess

import bot
import engine
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v35'
CHANGED_FILES = {'bot.py', 'build.sh', 'README.md'}
NEW_FILES = {'engine.py', 'test_v41.py'}
NET_SHA = '1a298aa575a085434d29027978dc36867fe9c5bcea9376654b7a8eba1e52dfc2'
ENGINE_WEIGHTS = {'engine_w': 0.0, 'engine_share': 0.3, 'engine_depth': 3, 'engine_nodes': 0, 'engine_count': 2}
V35 = ('--set pimc_belief_seconds=0.88 --set pimc_expand_seconds=0.52 --set prior_weight=0.2 --set opp_model=3 '
       '--set opp_net=1 --set opp_clone_mix=0.75 --set opp_clone_eps=0.01').split()
BINARY = next((HERE / 'stockfish' / name for name in engine.BINARIES if (HERE / 'stockfish' / name).is_file()), None)
needs_engine = unittest.skipIf(BINARY is None, 'run build.sh first (no Stockfish binary)')


def load_base_weights():
    namespace = {}
    source = (BASE / 'bot.py').read_text()
    start = source.index('WEIGHTS = {')
    end = source.index('\n}\n', start) + 3
    exec(source[start:end], namespace)
    return namespace['WEIGHTS']


@unittest.skip('safe_v42: covered by test_v42.FilesTests (safe_v41 + insertions) and safe_v41\'s own suite')
class FilesTests(unittest.TestCase):
    def test_other_files_identical(self):
        def names(folder):
            return {p.name for p in folder.iterdir() if p.is_file() and p.suffix != '.so'}
        ours, theirs = names(HERE), names(BASE)
        self.assertEqual(ours - theirs, NEW_FILES)
        self.assertEqual(theirs - ours, set())
        for name in sorted(theirs - CHANGED_FILES):
            if name.startswith('test_'):
                continue
            self.assertEqual((HERE / name).read_bytes(), (BASE / name).read_bytes(), name)

    def test_bot_py_only_insertions(self):
        old = (BASE / 'bot.py').read_text().splitlines()
        new = (HERE / 'bot.py').read_text().splitlines()
        replaced = []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
            if tag == 'equal' or tag == 'insert':
                continue
            self.assertEqual(tag, 'replace', (old[i1:i2], new[j1:j2]))
            replaced += old[i1:i2]
        self.assertEqual(sorted(replaced), sorted([
            '"""safe_v35: safe_v34 + version 2 of the opponent network (task 4.49 amendment 2, plan logs/task449_plan.md).',
            "    print(f'[safe_v35] {message}', file=sys.stderr, flush=True)",
            "        description='Fog of War PIMC bot (safe_v35: safe_v34 + the pop_v2 opponent network)')",
            "        'opp_clone_mix', 'opp_clone_eps', 'opp_net')))",
            '    global POOL, ADVISOR']))
        text = (HERE / 'bot.py').read_text()
        self.assertIn('safe_v35: safe_v34 + version 2 of the opponent network (task 4.49 amendment 2, plan logs/task449_plan.md).', text)

    def test_build_sh_keeps_safe_v35s_commands(self):
        old = [line for line in (BASE / 'build.sh').read_text().splitlines() if not line.startswith('#')]
        new = [line for line in (HERE / 'build.sh').read_text().splitlines() if not line.startswith('#')]
        self.assertEqual(new[:len(old)], old)
        self.assertNotIn(b'\r\n', (HERE / 'build.sh').read_bytes())

    def test_stockfish_folder(self):
        folder = HERE / 'stockfish'
        for name in ('Copying.txt', 'AUTHORS', 'SOURCES.txt', 'src/evaluate.h', 'src/main.cpp'):
            self.assertTrue((folder / name).is_file(), name)
        self.assertIn('GNU GENERAL PUBLIC LICENSE', (folder / 'Copying.txt').read_text())
        self.assertIn('#define EvalFileDefaultName "nn-1a298aa575a0.nnue"', (folder / 'src/evaluate.h').read_text())
        digest = hashlib.sha256((folder / 'nn-1a298aa575a0.nnue').read_bytes()).hexdigest()
        self.assertEqual(digest, NET_SHA)
        self.assertIn(NET_SHA, (folder / 'SOURCES.txt').read_text())
        self.assertIn('Stockfish', (HERE / 'README.md').read_text().split('\n# safe_v35')[0])

    def test_older_tests_only_prefix_and_tails(self):
        for path in sorted(BASE.glob('test_*.py')):
            ours = (HERE / path.name).read_text()
            theirs = path.read_text()
            ours = ours.replace('[safe_v42]', '[safe_v35]').replace(' engine_w=0\\n', '\\n')
            ours = '\n'.join(line for line in ours.split('\n') if not line.startswith("@unittest.skip('safe_v41:"))
            self.assertEqual(ours, theirs, path.name)


@unittest.skip('safe_v42: covered by test_v42.WeightsTests (safe_v41\'s + engine_order, trap_veto) and safe_v41\'s own suite')
class WeightsTests(unittest.TestCase):
    def test_weights(self):
        expected = dict(load_base_weights(), **ENGINE_WEIGHTS)
        self.assertEqual(bot.WEIGHTS, expected)
        self.assertEqual(list(bot.WEIGHTS)[-5:], list(ENGINE_WEIGHTS))


def play_game(folder, color, seed, moves, extra=()):
    """Our bot (folder) plays `color` against a seeded random opponent; returns (stdout lines, stderr)."""
    process = subprocess.Popen([sys.executable, '-u', str(folder / 'bot.py'), '--seed', str(seed), *extra],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               cwd=folder)
    watchdog = threading.Timer(600, process.kill)
    watchdog.start()
    rng = random.Random(seed)
    board = FowBoard()
    out = []
    try:
        process.stdin.write(f"fow\n{'w' if color == chess.WHITE else 'b'} 180 2\n")
        if color == chess.BLACK:
            board.push(rng.choice(sorted(board.generate_pseudo_legal_moves(), key=lambda m: m.uci())))
        process.stdin.write(observation(board, color) + '\n')
        process.stdin.flush()
        out.append(process.stdout.readline().strip())
        clock = 180.0
        for _ in range(moves):
            process.stdin.write(f'{clock}\n')
            process.stdin.flush()
            out.append(process.stdout.readline().strip())
            if not out[-1].startswith('move '):
                break
            board.push(chess.Move.from_uci(out[-1].split()[1]))
            if board.king(not color) is None:
                break
            process.stdin.write(observation(board, color) + '\n')
            replies = sorted(board.generate_pseudo_legal_moves(), key=lambda m: m.uci())
            if not replies:
                break
            board.push(rng.choice(replies))
            if board.king(color) is None:
                break
            process.stdin.write(observation(board, color) + '\n')
            clock -= 1.0
        process.stdin.close()
        process.stdin = None
        rest, err = process.communicate(timeout=120)
    except Exception:
        process.kill()
        raise
    finally:
        watchdog.cancel()
    out += [line for line in rest.splitlines() if line.strip()]
    return out, err


def play_replay(folder, path, color, moves, extra=()):
    """Our bot (folder) gets the recorded observations of `color` in an arena replay and answers at each of that
    side's turns (its own moves are not played on the recorded board: both bots get the same input)."""
    import json
    frames = json.loads(Path(path).read_text())['frames'][:-1]
    key = 'white' if color == chess.WHITE else 'black'
    process = subprocess.Popen([sys.executable, '-u', str(folder / 'bot.py'), '--seed', '3', *extra],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               cwd=folder)
    watchdog = threading.Timer(600, process.kill)
    watchdog.start()
    out = []
    try:
        process.stdin.write(f"fow\n{'w' if color == chess.WHITE else 'b'} 180 2\n")
        for ply, frame in enumerate(frames):
            process.stdin.write(frame[key] + '\n')
            if ply == 0:
                process.stdin.flush()
                out.append(process.stdout.readline().strip())  # ready
            if (ply % 2 == 0) == (color == chess.WHITE):
                process.stdin.write(f'{frame["clocks"][0 if color == chess.WHITE else 1]:.1f}\n')
                process.stdin.flush()
                out.append(process.stdout.readline().strip())
                if len(out) > moves:
                    break
        process.stdin.close()
        process.stdin = None
        rest, err = process.communicate(timeout=120)
    except Exception:
        process.kill()
        raise
    finally:
        watchdog.cancel()
    out += [line for line in rest.splitlines() if line.strip()]
    return out, err


@unittest.skip('safe_v42: covered by test_v42.SameMovesTests (defaults = safe_v41 move for move) and safe_v41\'s own suite')
class SameMovesTests(unittest.TestCase):
    def test_engine_off_same_moves_on_recorded_arena_games(self):
        games = sorted((HERE.parent.parent / 'data' / 'arena' / 'live').glob('game_*.json'))
        if not games:
            raise unittest.SkipTest('no arena replays in data/arena/live')
        extra = (*V35, '--set', 'deterministic=1')
        total = 0
        for path, color in ((games[0], chess.WHITE), (games[1], chess.BLACK), (games[2], chess.WHITE)):
            theirs, _ = play_replay(BASE, path, color, 25, extra)
            ours, err = play_replay(HERE, path, color, 25, extra)
            self.assertEqual(ours, theirs, path.name)
            self.assertNotIn('engine', err.replace('engine_w=0', ''))
            total += len(ours) - 1
        print(f'\n  SameMovesTests (arena replays): {total} decisions identical', file=sys.stderr)

    def test_engine_off_plays_safe_v35s_moves(self):
        extra = (*V35, '--set', 'deterministic=1')
        total = 0
        for seed, color in ((11, chess.WHITE), (12, chess.BLACK), (13, chess.WHITE)):
            theirs, _ = play_game(BASE, color, seed, 30, extra)
            ours, err = play_game(HERE, color, seed, 30, extra)
            self.assertEqual(ours, theirs, f'seed {seed}')
            self.assertGreater(len(ours), 10)
            self.assertNotIn('engine', err.replace('engine_w=0', ''))
            self.assertNotIn('Traceback', err)
            total += len(ours) - 1
        print(f'\n  SameMovesTests: {total} moves identical', file=sys.stderr)


@needs_engine
class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = engine.Pool()
        assert cls.pool.start(2), cls.pool.error

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def test_parse_scores(self):
        legal = [chess.Move.from_uci('e2e4'), chess.Move.from_uci('d2d4')]
        lines = ['info depth 1 multipv 1 score cp 30 nodes 20 pv e2e4 e7e5',
                 'info depth 2 multipv 1 score cp 600 nodes 40 pv e2e4 e7e5',
                 'info depth 2 multipv 2 score mate -3 nodes 40 pv d2d4 e7e5',
                 'info depth 3 multipv 2 score cp 10 upperbound nodes 40 pv d2d4 e7e5',
                 'bestmove e2e4']
        values = engine.parse_scores(lines, legal)
        self.assertAlmostEqual(values[legal[0]], 0.7615941559557649)
        self.assertEqual(values[legal[1]], -1.0)

    def test_queen_win_is_best(self):
        # White to move: Rxd5 wins the black queen; Kf1, h3 and Re1 do not
        board = chess.Board('6k1/5ppp/8/3q4/8/8/5PPP/3R2K1 w - - 0 1')
        moves = [chess.Move.from_uci(m) for m in ('d1d5', 'g1f1', 'h2h3', 'd1e1')]
        self.assertTrue(all(board.is_legal(m) for m in moves))
        values, done, valid = self.pool.values([(board, 1.0)], moves, chess.WHITE, time.monotonic() + 5)
        self.assertEqual((done, valid), (1, 1))
        self.assertEqual(max(values, key=values.get).uci(), 'd1d5')
        self.assertGreater(values[chess.Move.from_uci('d1d5')], 0.8)

    def test_into_check_is_minus_one_and_invalid_worlds_skipped(self):
        # the white king on e1, a black rook on e8 behind a white bishop on e2: Bd3 exposes the king
        board = chess.Board('4r1k1/8/8/8/8/8/4B3/4K3 w - - 0 1')
        exposed, quiet = chess.Move.from_uci('e2d3'), chess.Move.from_uci('e1d1')
        values, done, valid = self.pool.values([(board, 1.0)], [exposed, quiet], chess.WHITE, time.monotonic() + 5)
        self.assertEqual(values[exposed], -1.0)
        self.assertGreater(values[quiet], -0.9)
        no_king = chess.Board('6k1/8/8/8/8/8/8/R7 w - - 0 1')
        capturable = chess.Board('4k3/8/8/8/8/8/8/R3K2R w - - 0 1')
        capturable.set_piece_at(chess.E2, chess.Piece(chess.ROOK, chess.WHITE))  # Re2 attacks the black king
        wrong_turn = chess.Board('4k3/8/8/8/8/8/8/4K3 b - - 0 1')
        for world in (no_king, capturable, wrong_turn):
            self.assertFalse(engine.chess_input(world, chess.WHITE), world.fen())
        result = self.pool.values([(no_king, 0.5), (capturable, 0.5)], [quiet], chess.WHITE, time.monotonic() + 5)
        self.assertEqual(result, ({}, 0, 0))

    def test_repeated_boards_once_and_weights(self):
        a = chess.Board('6k1/5ppp/8/3q4/8/8/5PPP/3R2K1 w - - 0 1')
        b = chess.Board('6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1')
        move = chess.Move.from_uci('h2h3')
        values, done, valid = self.pool.values([(a, 0.25), (b, 0.25), (a, 0.5)], [move], chess.WHITE,
                                               time.monotonic() + 5)
        self.assertEqual((done, valid), (2, 2))
        only_a, _, _ = self.pool.values([(a, 1.0)], [move], chess.WHITE, time.monotonic() + 5)
        only_b, _, _ = self.pool.values([(b, 1.0)], [move], chess.WHITE, time.monotonic() + 5)
        self.assertAlmostEqual(values[move], 0.75 * only_a[move] + 0.25 * only_b[move], delta=0.02)

    def test_deadline(self):
        board = chess.Board()
        worlds = [(board.copy(), 1 / 64) for _ in range(64)]
        started = time.monotonic()
        result = self.pool.values(worlds, list(board.legal_moves), chess.WHITE, started + 0.05, 'depth 12')
        self.assertLess(time.monotonic() - started, 0.05 + engine.GRACE + 0.05)
        self.assertIsNotNone(result)
        self.assertLess(result[1], 64)
        self.assertTrue(self.pool.alive)


@needs_engine
class FailureTests(unittest.TestCase):
    def test_dead_engine_closes_the_pool(self):
        pool = engine.Pool()
        self.assertTrue(pool.start(2))
        for item in pool.engines:
            item.process.kill()
            item.process.wait()
        board = chess.Board()
        result = pool.values([(board, 1.0)], [chess.Move.from_uci('e2e4')], chess.WHITE, time.monotonic() + 2)
        self.assertIsNone(result)
        self.assertFalse(pool.alive)
        self.assertIsNone(pool.values([(board, 1.0)], [chess.Move.from_uci('e2e4')], chess.WHITE,
                                      time.monotonic() + 2))

    def test_fake_binary_fails_the_self_test(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in engine.BINARIES:
                path = Path(folder) / name
                path.write_text('#!/bin/sh\necho "id name fake"\necho uciok\necho readyok\necho "bestmove zz99"\n'
                                'sleep 30\n')
                path.chmod(0o755)
            pool = engine.Pool()
            started = time.monotonic()
            self.assertFalse(pool.start(1, folder=folder))
            self.assertLess(time.monotonic() - started, 2 * engine.START_SECONDS + 1)
            self.assertFalse(pool.alive)
            self.assertIn('stockfish-sse41.bin', pool.error)


class ProtocolTests(unittest.TestCase):
    def check_clean(self, out):
        self.assertEqual(out[0], 'ready')
        for line in out[1:]:
            self.assertRegex(line, r'^move [a-h][1-8][a-h][1-8][qrbn]?$')

    @needs_engine
    def test_engine_on(self):
        out, err = play_game(HERE, chess.WHITE, 5, 6, (*V35, '--set', 'engine_w=2'))
        self.check_clean(out)
        self.assertEqual(len(out), 7, err[-3000:])
        self.assertIn(' engine_w=2 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.52 engine_share=0.3 engine_order=0 trap_veto=0\n', err)
        self.assertRegex(err, r'\[safe_v42\] engine: 2 x stockfish-(avx2|sse41)\.bin pids')
        self.assertLess(err.index('engine: 2 x'), err.index('move 1:'))
        self.assertRegex(err, r' sf=\d+/\d+ sf_ms=\d+ sf_v=')
        self.assertNotIn('Traceback', err)
        self.assertNotIn('engine off', err)

    def test_missing_binaries_engine_off(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'bot'
            shutil.copytree(HERE, folder, ignore=shutil.ignore_patterns('stockfish', '__pycache__', 'test_*'))
            out, err = play_game(folder, chess.WHITE, 5, 3, ('--set', 'engine_w=2'))
        self.check_clean(out)
        self.assertEqual(len(out), 4, err[-3000:])
        self.assertIn('engine NOT started', err)
        self.assertNotIn(' sf=', err)


if __name__ == '__main__':
    unittest.main()
