"""safe_v8 tests: grab_rook / grab_minor and fog_miss_us_capture (task 4.12).

1. GrabTests: exact score changes for rook and minor-piece captures of cheaper pieces, and the
   cases that must not change (equal or dearer targets, king captures, pawns, the no-belief path).
2. FogCaptureTests: fog_world_value with a separate miss rate for capturing hidden checks equals
   a brute-force reference on random positions; a hand-made capturing hidden check.
3. SafeV7ParityTests: with the new weights at their defaults (0, 0, -1), score_move equals safe_v7
   on random positions, and self-play equals safe_v7 (moves, notes, RNG).
4. ProtocolTests: stdout is only ready/move; the startup weights line goes to stderr.
"""
import importlib.util
import random
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
from pimc import Search, hidden_check
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
SAFE_V7 = HERE.parent / 'safe_v7'
MODULES = ('referee', 'uniform_random', 'belief', 'pimc', 'anytime', 'leaf', 'repetition',
           'time_manager', 'opponent_model', 'opponent_weights', 'opponent_weights_v4')
OFF = dict(grab_rook=0, grab_minor=0, fog_miss_us_capture=-1)


def load_safe_v7():
    """bots/safe_v7 as a separate set of modules; ours are restored afterwards."""
    saved = {name: sys.modules.get(name) for name in MODULES}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modules = {}
        for name in (*MODULES, 'bot'):
            alias = '_task412_safe_v7_bot' if name == 'bot' else name
            spec = importlib.util.spec_from_file_location(alias, SAFE_V7 / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[alias] = module
            spec.loader.exec_module(module)
            modules[name] = module
        return types.SimpleNamespace(**modules)
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.modules.pop('_task412_safe_v7_bot', None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


V7 = load_safe_v7()


def delta(fen, uci, worlds=None, **on):
    """score_move with `on` minus score_move with the v8 grab weights off (same view, sample)."""
    board = FowBoard(fen)
    side = board.turn
    view = observation(board, side)
    sample = [FowBoard(fen)] if worlds is None else [FowBoard(f) for f in worlds]
    move = chess.Move.from_uci(uci)
    if not board.is_pseudo_legal(move):
        raise AssertionError(f'{uci} is not pseudo-legal in {fen}')
    with patch.dict(bot.WEIGHTS, OFF):
        base = bot.score_move(board, move, side, view, sample)
    with patch.dict(bot.WEIGHTS, {**OFF, **on}):  # only the weights in `on` are switched on
        new = bot.score_move(board, move, side, view, sample)
    return new - base


class GrabTests(unittest.TestCase):
    # Rook takes a pawn on d5; in world 1 a pawn on e6 defends d5, in world 2 nothing does.
    ROOK = '7k/8/8/3p4/8/8/8/3RK3 w - - 0 1'
    ROOK_WORLDS = ['7k/8/4p3/3p4/8/8/8/3RK3 w - - 0 1', ROOK]

    def test_defaults(self):
        # decision bench, 11/19: rook 2, knight/bishop 1 (queen_grab stays 2)
        self.assertEqual(bot.WEIGHTS['grab_rook'], 2.0)
        self.assertEqual(bot.WEIGHTS['grab_minor'], 1.0)
        self.assertEqual(bot.WEIGHTS['queen_grab'], 2.0)
        self.assertEqual(bot.WEIGHTS['fog_miss_us_capture'], -1.0)
        board = FowBoard(self.ROOK)
        side = board.turn
        view = observation(board, side)
        sample = [FowBoard(f) for f in self.ROOK_WORLDS]
        move = chess.Move.from_uci('d1d5')
        with patch.dict(bot.WEIGHTS, OFF):
            base = bot.score_move(board, move, side, view, sample)
        self.assertAlmostEqual(bot.score_move(board, move, side, view, sample) - base,
                               -2.0 * 0.5 * 4, places=12)

    def test_rook_takes_pawn(self):
        # 1 of 2 surviving worlds hung, gap 5 - 1 = 4
        self.assertAlmostEqual(delta(self.ROOK, 'd1d5', self.ROOK_WORLDS, grab_rook=2.0),
                               -2.0 * 0.5 * 4, places=12)
        self.assertEqual(delta(self.ROOK, 'd1d5', self.ROOK_WORLDS, grab_minor=2.0), 0.0)

    def test_minor_takes_pawn(self):
        fen = '7k/8/8/3p4/8/4N3/8/4K3 w - - 0 1'          # Ne3xd5
        worlds = ['7k/8/4p3/3p4/8/4N3/8/4K3 w - - 0 1', fen, fen]
        self.assertAlmostEqual(delta(fen, 'e3d5', worlds, grab_minor=1.5), -1.5 / 3 * 2, places=12)
        self.assertEqual(delta(fen, 'e3d5', worlds, grab_rook=1.5), 0.0)
        fen_b = '7k/8/8/3p4/8/8/6B1/4K3 w - - 0 1'          # Bg2xd5
        worlds_b = ['7k/8/4p3/3p4/8/8/6B1/4K3 w - - 0 1']
        self.assertAlmostEqual(delta(fen_b, 'g2d5', worlds_b, grab_minor=1.0), -2.0, places=12)

    def test_no_change(self):
        cases = [
            ('7k/8/8/3n4/8/4N3/8/4K3 w - - 0 1', 'e3d5', ['7k/8/4p3/3n4/8/4N3/8/4K3 w - - 0 1']),  # N x N
            ('7k/8/8/3b4/8/4N3/8/4K3 w - - 0 1', 'e3d5', ['7k/8/4p3/3b4/8/4N3/8/4K3 w - - 0 1']),  # N x B
            ('7k/8/8/3q4/8/8/8/3RK3 w - - 0 1', 'd1d5', ['7k/8/4p3/3q4/8/8/8/3RK3 w - - 0 1']),    # R x Q
            ('7k/8/8/3r4/8/8/8/3RK3 w - - 0 1', 'd1d5', ['7k/8/4p3/3r4/8/8/8/3RK3 w - - 0 1']),    # R x R
            ('7k/8/8/3p4/4P3/8/8/4K3 w - - 0 1', 'e4d5', ['7k/8/4p3/3p4/4P3/8/8/4K3 w - - 0 1']),  # pawn
        ]
        for fen, uci, worlds in cases:
            with self.subTest(fen=fen):
                self.assertEqual(delta(fen, uci, worlds, grab_rook=2.0, grab_minor=2.0), 0.0)
        # no-belief path
        self.assertEqual(delta(self.ROOK, 'd1d5', [], grab_rook=2.0), 0.0)

    def test_queen_term_is_unchanged(self):
        vis = '7k/3r4/8/8/8/8/8/3QK3 w - - 0 1'
        worlds = ['7k/3r4/5n2/8/8/8/8/3QK3 w - - 0 1', '7k/3r4/1n6/8/8/8/8/3QK3 w - - 0 1', vis]
        self.assertEqual(delta(vis, 'd1d7', worlds, grab_rook=2.0, grab_minor=2.0), 0.0)


def random_positions(count, seed, max_plies=60):
    rng = random.Random(seed)
    found = []
    while len(found) < count:
        board = FowBoard()
        for _ in range(rng.randrange(2, max_plies)):
            moves = list(board.generate_pseudo_legal_moves())
            if not moves or board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
            captures = [m for m in moves if board.is_capture(m)]
            board.push(rng.choice(captures) if captures and rng.random() < 0.3 else rng.choice(moves))
        if board.king(chess.WHITE) is not None and board.king(chess.BLACK) is not None:
            found.append(board)
    return found


def brute_world_value(search, board, move, miss_us, miss_capture, miss_them):
    """Reference: every reply searched with the full window; capturing replies use miss_capture."""
    miss_us = min(0.99, max(0.0, float(miss_us)))
    miss_capture = miss_us if miss_capture < 0 else min(0.99, float(miss_capture))
    miss_them = min(0.99, max(0.0, float(miss_them)))
    side = board.turn
    board = board.copy(stack=False)
    if not board.is_pseudo_legal(move):
        return -1.0
    search.root = (side, search.balance(board))
    board.push(move)
    terminal = search.terminal(board)
    if terminal is not None:
        return -terminal
    replies = list(board.generate_pseudo_legal_moves())
    if not replies:
        return 1.0
    depth = max(0, int(search.weights['pimc_depth']))
    values = []
    for reply in replies:
        miss = miss_capture if board.is_capture(reply) else miss_us
        board.push(reply)
        value = search.quiescence(board, depth, -1.0, 1.0)
        if miss and search.terminal(board) is None and hidden_check(board, not side):
            value = (1.0 - miss) * value - miss
        board.pop()
        values.append(value)
    best = min(values)
    if miss_them and hidden_check(board, side):
        return (1.0 - miss_them) * best + miss_them
    return best


class FogCaptureTests(unittest.TestCase):
    def search(self, **flags):
        weights = dict(bot.WEIGHTS)
        weights.update(flags)
        return Search(float('inf'), weights, bot.VALUES)

    def test_matches_brute_force_on_random_positions(self):
        rng = random.Random(5)
        compared = differ = 0
        for board in random_positions(110, seed=6):
            moves = list(board.generate_pseudo_legal_moves())
            for move in rng.sample(moves, min(4, len(moves))):
                for miss_us, miss_capture, miss_them in ((0.4, 0.03, 0.2), (0.25, 0.6, 0.0), (0.0, 0.5, 0.3)):
                    flags = dict(fog_checks=1, fog_miss_us=miss_us, fog_miss_us_capture=miss_capture,
                                 fog_miss_them=miss_them, pimc_depth=2)
                    fast = self.search(**flags).world_value(board.copy(stack=False), move)
                    slow = brute_world_value(self.search(**flags), board, move, miss_us, miss_capture,
                                             miss_them)
                    self.assertAlmostEqual(fast, slow, places=12, msg=f'{board.fen()} {move}')
                    same = self.search(**dict(flags, fog_miss_us_capture=-1)).world_value(
                        board.copy(stack=False), move)
                    compared += 1
                    differ += abs(fast - same) > 1e-12
        self.assertGreater(compared, 900)
        self.assertGreater(differ, 5)  # the split really changed some values

    def test_capturing_hidden_check(self):
        # After our Rh1-h3, Black's Nb4xc2+ takes our c2 pawn and checks e1 from c2, a square we
        # cannot see: a capturing hidden check. Nd3+ is a quiet hidden check.
        board = FowBoard('4k3/8/8/8/1n6/8/2P5/4K2R w - - 0 1')
        move = chess.Move.from_uci('h1h3')
        after = board.copy(stack=False)
        after.push(move)
        capture = chess.Move.from_uci('b4c2')
        self.assertTrue(after.is_capture(capture))
        after.push(capture)
        self.assertTrue(hidden_check(after, chess.BLACK))
        for miss_capture in (0.0, 0.03, 0.5, -1):
            flags = dict(fog_checks=1, fog_miss_us=0.25, fog_miss_us_capture=miss_capture,
                         fog_miss_them=0.2)
            fast = self.search(**flags).world_value(board.copy(stack=False), move)
            slow = brute_world_value(self.search(**flags), board, move, 0.25, miss_capture, 0.2)
            self.assertAlmostEqual(fast, slow, places=12, msg=str(miss_capture))
        # -1 is exactly safe_v7's search
        flags = dict(fog_checks=1, fog_miss_us=0.25, fog_miss_them=0.2)
        ours = self.search(**dict(flags, fog_miss_us_capture=-1)).world_value(board.copy(stack=False), move)
        weights = dict(V7.bot.WEIGHTS)
        weights.update(flags)
        theirs = V7.pimc.Search(float('inf'), weights, V7.bot.VALUES).world_value(
            board.copy(stack=False), move)
        self.assertEqual(ours, theirs)


class SafeV7ParityTests(unittest.TestCase):
    LIMITS = dict(pimc_max_worlds=6, pimc_max_candidates=10, pimc_depth=2)

    def test_score_move_matches_safe_v7(self):
        with patch.dict(bot.WEIGHTS, OFF):  # the v8 weights off = safe_v7
            self.score_move_parity()

    def score_move_parity(self):
        rng = random.Random(412)
        cases = 0
        for board in random_positions(250, seed=412, max_plies=90):
            side = board.turn
            view = observation(board, side)
            enemies = [s for s, p in board.piece_map().items() if p.color != side and p.piece_type != chess.KING]
            sample = []
            for _ in range(rng.choice((0, 1, 6))):
                world = board.copy(stack=False)
                for square in rng.sample(enemies, min(len(enemies), rng.randrange(3))):
                    world.remove_piece_at(square)
                sample.append(world)
            for move in list(board.generate_pseudo_legal_moves())[:12]:
                self.assertEqual(bot.score_move(board, move, side, view, sample),
                                 V7.bot.score_move(board, move, side, view, sample),
                                 f'{board.fen()} {move.uci()}')
                cases += 1
        self.assertGreater(cases, 2000)

    def self_play(self, module, side, seed, plies=60):
        board = FowBoard()
        tracker = module.ObservationTracker(side)
        belief = module.BeliefTracker(side, max_particles=40, rng=random.Random(seed))
        rng = random.Random(seed + 1000)
        other = random.Random(seed + 2000)
        played, failures, my_moves = [], 0, 0
        for _ in range(plies):
            if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
            view = observation(board, side)
            tracker.observe(view)
            _, failures = module.update_belief(belief, view, 180.0, failures)
            if board.turn == side:
                move, note = module.choose_move(tracker, belief, rng, my_moves, 180.0)
                if move is None:
                    break
                played.append((move.uci(), note))
                tracker.record_move(move)
                belief.record_our_move(move)
                my_moves += 1
            else:
                moves = list(board.generate_pseudo_legal_moves())
                if not moves:
                    break
                move = other.choice(moves)
            board.push(move)
            enemy_king = board.king(not board.turn)
            if enemy_king is not None and board.is_attacked_by(board.turn, enemy_king):
                break
        return played, rng.getstate(), belief.rng.getstate()

    def test_self_play_matches_safe_v7(self):
        with patch.dict(bot.WEIGHTS, **OFF, **self.LIMITS), \
                patch.dict(V7.bot.WEIGHTS, self.LIMITS), \
                patch('time.monotonic', return_value=100.0):
            decisions = 0
            for side, seed in ((chess.WHITE, 41), (chess.BLACK, 42), (chess.WHITE, 43), (chess.BLACK, 44)):
                ours = self.self_play(bot, side, seed)
                theirs = self.self_play(V7.bot, side, seed)
                self.assertEqual(ours, theirs, f'side {side} seed {seed}')
                decisions += len(ours[0])
            self.assertGreater(decisions, 40)


class ProtocolTests(unittest.TestCase):
    def test_stdout_only_ready_and_move_and_weights_on_stderr(self):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--set', 'pimc_belief_seconds=0.9', '--seed', '1'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[1], r'^move [a-h][1-8][a-h][1-8][qrbn]?$')
        self.assertIn('[safe_v22] weights: queen_grab=2 grab_rook=', result.stderr)
        self.assertIn('pimc_belief_seconds=0.9', result.stderr)


# safe_v9: these inherited tests check the behaviour before v9; the v9 rules stay at their off
# values for the whole module (test_v9.py tests them). Protocol tests run bot.py with its defaults.
from unittest.mock import patch as _v9_patch  # noqa: E402
V9_OFF = _v9_patch.dict(bot.WEIGHTS, check_world_weight=1.0, nosafe_wide=-1.0, nosafe_soft=0.0,
                        nosafe_kingpen=0.0, repeat_ev=0.0, repeat_reply=0.0,
                        fog_miss_us_capture=-1.0, fog_miss_them=0.2, fog_miss_them_capture=-1.0)


# safe_v20: the positional rule term off for these inherited tests (test_v20.py tests it).
from unittest.mock import patch as _v20_patch  # noqa: E402
V20_OFF = _v20_patch.dict(bot.WEIGHTS, pos_pst=0.0, pos_rights=0.0, pos_queen=0.0, pos_rook=0.0,
                          pos_loose=0.0)  # safe_v21: pos_loose off too


def setUpModule():
    V9_OFF.start()
    V20_OFF.start()


def tearDownModule():
    V20_OFF.stop()
    V9_OFF.stop()


# safe_v22 (task 4.32): the passed-pawn terms (pp_leaf, pp_qpromo, pos_passed) are off for these
# inherited tests; test_v22.py tests them. Wraps any setUpModule / tearDownModule defined above.
from unittest.mock import patch as _v22_patch  # noqa: E402
import bot as _v22_bot  # noqa: E402
_V22_OFF = _v22_patch.dict(_v22_bot.WEIGHTS, pp_leaf=0, pp_qpromo=0, pos_passed=0.0)
_v22_setup = globals().get('setUpModule')
_v22_teardown = globals().get('tearDownModule')


def setUpModule():  # noqa: F811
    if _v22_setup is not None:
        _v22_setup()
    _V22_OFF.start()


def tearDownModule():  # noqa: F811
    _V22_OFF.stop()
    if _v22_teardown is not None:
        _v22_teardown()


if __name__ == '__main__':
    unittest.main()
