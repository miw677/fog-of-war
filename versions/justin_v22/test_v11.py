"""safe_v11 tests: separate miss rates for hidden checks that capture (task 4.15).

1. DefaultTests: fog_miss_us 0.25 (unchanged), fog_miss_us_capture 0.06, fog_miss_them 0.25,
   fog_miss_them_capture 0.06.
2. SearchTests: fog_world_value equals a brute-force reference (every reply searched with the full
   window; our capturing hidden check uses fog_miss_them_capture, a capturing reply that checks us
   from hidden squares uses fog_miss_us_capture) on random positions; with both capture rates at -1
   it equals safe_v10's search exactly; a hand-made capturing hidden check and a quiet one.
   Special moves (Codex 415v): an en-passant capture and a promotion capture that give hidden
   checks use the capture rate; castling that gives a hidden check uses the quiet rate.
3. SafeV10ParityTests: with the v11 weights at safe_v10's values (fog_miss_us_capture -1,
   fog_miss_them 0.2, fog_miss_them_capture -1), Search.evaluate equals safe_v10's (values, node
   counts, completed worlds, world cache, with repeated worlds and reuse), and self-play equals
   safe_v10 (moves, notes, RNG).
4. ProtocolTests: stdout only ready/move, exit code 0; the weights line (stderr) shows the new
   values.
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
from test_v8 import random_positions

HERE = Path(__file__).resolve().parent
SAFE_V10 = HERE.parent / 'safe_v10'
MODULES = ('referee', 'uniform_random', 'belief', 'pimc', 'anytime', 'leaf', 'repetition',
           'time_manager', 'opponent_model', 'opponent_weights', 'opponent_weights_v4')
V10_VALUES = dict(fog_miss_us_capture=-1.0, fog_miss_them=0.2, fog_miss_them_capture=-1.0,
                  repeat_ev=1.0)  # safe_v13 ships repeat_ev 0; safe_v10 had 1


def load_safe_v10():
    """bots/safe_v10 as a separate set of modules; ours are restored afterwards."""
    saved = {name: sys.modules.get(name) for name in MODULES}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modules = {}
        for name in (*MODULES, 'bot'):
            alias = '_task415_safe_v10_bot' if name == 'bot' else name
            spec = importlib.util.spec_from_file_location(alias, SAFE_V10 / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[alias] = module
            spec.loader.exec_module(module)
            modules[name] = module
        return types.SimpleNamespace(**modules)
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.modules.pop('_task415_safe_v10_bot', None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


V10 = load_safe_v10()


def rate(value, quiet):
    return quiet if value < 0 else min(0.99, float(value))


def brute_world_value(search, board, move, miss_us, miss_us_capture, miss_them, miss_them_capture):
    """Reference: every reply searched with the full window."""
    miss_us = min(0.99, max(0.0, float(miss_us)))
    miss_them = min(0.99, max(0.0, float(miss_them)))
    miss_us_capture = rate(miss_us_capture, miss_us)
    miss_them_capture = rate(miss_them_capture, miss_them)
    side = board.turn
    board = board.copy(stack=False)
    if not board.is_pseudo_legal(move):
        return -1.0
    search.root = (side, search.balance(board))
    ours = miss_them_capture if board.is_capture(move) else miss_them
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
        miss = miss_us_capture if board.is_capture(reply) else miss_us
        board.push(reply)
        value = search.quiescence(board, depth, -1.0, 1.0)
        if miss and search.terminal(board) is None and hidden_check(board, not side):
            value = (1.0 - miss) * value - miss
        board.pop()
        values.append(value)
    best = min(values)
    if ours and hidden_check(board, side):
        return (1.0 - ours) * best + ours
    return best


class DefaultTests(unittest.TestCase):
    def test_defaults(self):
        # The shipped defaults are checked here; change this test together with them.
        self.assertEqual(bot.WEIGHTS['fog_checks'], 1)
        self.assertEqual(bot.WEIGHTS['fog_miss_us'], 0.25)
        self.assertEqual(bot.WEIGHTS['fog_miss_us_capture'], 0.06)
        self.assertEqual(bot.WEIGHTS['fog_miss_them'], 0.25)
        self.assertEqual(bot.WEIGHTS['fog_miss_them_capture'], 0.06)
        self.assertEqual(bot.WEIGHTS['repeat_ev'], 0.0)  # safe_v13: safe_v9's rule (task 4.16)


class SearchTests(unittest.TestCase):
    def search(self, module=None, **flags):
        module = module or types.SimpleNamespace(bot=bot, pimc=sys.modules['pimc'])
        weights = dict(module.bot.WEIGHTS)
        weights.update(flags)
        return module.pimc.Search(float('inf'), weights, module.bot.VALUES)

    def test_matches_brute_force_on_random_positions(self):
        rng = random.Random(15)
        compared = differ = 0
        combos = ((0.25, 0.06, 0.25, 0.06), (0.4, -1, 0.2, 0.5), (0.0, 0.3, 0.3, -1), (0.25, 0.06, 0.0, 0.4))
        for board in random_positions(90, seed=16):
            moves = list(board.generate_pseudo_legal_moves())
            captures = [m for m in moves if board.is_capture(m)]
            chosen = rng.sample(moves, min(3, len(moves))) + rng.sample(captures, min(2, len(captures)))
            for move in chosen:
                for miss_us, us_cap, miss_them, them_cap in combos:
                    flags = dict(fog_checks=1, fog_miss_us=miss_us, fog_miss_us_capture=us_cap,
                                 fog_miss_them=miss_them, fog_miss_them_capture=them_cap, pimc_depth=2)
                    fast = self.search(**flags).world_value(board.copy(stack=False), move)
                    slow = brute_world_value(self.search(**flags), board, move, miss_us, us_cap,
                                             miss_them, them_cap)
                    self.assertAlmostEqual(fast, slow, places=12, msg=f'{board.fen()} {move} {flags}')
                    same = self.search(**dict(flags, fog_miss_them_capture=-1)).world_value(
                        board.copy(stack=False), move)
                    compared += 1
                    differ += abs(fast - same) > 1e-12
        self.assertGreater(compared, 1000)
        self.assertGreater(differ, 3)  # the split really changed some values

    def test_minus_one_is_safe_v10(self):
        compared = 0
        for board in random_positions(60, seed=17):
            for move in list(board.generate_pseudo_legal_moves())[:6]:
                for miss_them in (0.2, 0.35):
                    flags = dict(fog_checks=1, fog_miss_us=0.25, fog_miss_us_capture=-1,
                                 fog_miss_them=miss_them, pimc_depth=2)
                    ours = self.search(**dict(flags, fog_miss_them_capture=-1)).world_value(
                        board.copy(stack=False), move)
                    theirs = self.search(V10, **flags).world_value(board.copy(stack=False), move)
                    self.assertEqual(ours, theirs, f'{board.fen()} {move}')
                    compared += 1
        self.assertGreater(compared, 300)

    def test_capturing_and_quiet_hidden_checks(self):
        # Black: king e8 and a pawn on b5. Bd3xb5 takes the pawn and checks e8 along b5-c6-d7;
        # Black's only piece left, the king, sees just its neighbours, so b5 is hidden: a
        # capturing hidden check. Without the pawn, Bd3-b5 is a quiet hidden check.
        board = FowBoard('4k3/8/8/1p6/8/3B4/8/4K3 w - - 0 1')
        take = chess.Move.from_uci('d3b5')
        self.assertTrue(board.is_capture(take))
        after = board.copy(stack=False)
        after.push(take)
        self.assertTrue(hidden_check(after, chess.WHITE))
        base = dict(fog_checks=1, fog_miss_us=0.25, fog_miss_us_capture=0.06, pimc_depth=2)
        values = {}
        for them, them_cap in ((0.25, 0.06), (0.25, -1), (0.25, 0.5)):
            flags = dict(base, fog_miss_them=them, fog_miss_them_capture=them_cap)
            values[them_cap] = self.search(**flags).world_value(board.copy(stack=False), take)
            slow = brute_world_value(self.search(**flags), board, take, 0.25, 0.06, them, them_cap)
            self.assertAlmostEqual(values[them_cap], slow, places=12)
        # the capture's surprise share is the capture rate, not the quiet one
        self.assertLess(values[0.06], values[-1])
        self.assertLess(values[-1], values[0.5])
        # a quiet hidden check is unchanged by fog_miss_them_capture
        board2 = FowBoard('4k3/8/8/8/8/3B4/8/4K3 w - - 0 1')
        quiet = chess.Move.from_uci('d3b5')
        self.assertFalse(board2.is_capture(quiet))
        after2 = board2.copy(stack=False)
        after2.push(quiet)
        self.assertTrue(hidden_check(after2, chess.WHITE))
        a = self.search(**dict(base, fog_miss_them=0.25, fog_miss_them_capture=0.06)).world_value(
            board2.copy(stack=False), quiet)
        b = self.search(**dict(base, fog_miss_them=0.25, fog_miss_them_capture=0.9)).world_value(
            board2.copy(stack=False), quiet)
        self.assertEqual(a, b)


    def special(self, fen, uci, capture):
        board = FowBoard(fen)
        move = chess.Move.from_uci(uci)
        self.assertTrue(board.is_pseudo_legal(move), uci)
        self.assertEqual(board.is_capture(move), capture, uci)
        after = board.copy(stack=False)
        after.push(move)
        self.assertTrue(hidden_check(after, board.turn), uci)
        values = {}
        for them_cap in (0.06, 0.5):
            flags = dict(fog_checks=1, fog_miss_us=0.25, fog_miss_us_capture=0.06, fog_miss_them=0.25,
                         fog_miss_them_capture=them_cap, pimc_depth=2)
            values[them_cap] = self.search(**flags).world_value(board.copy(stack=False), move)
            slow = brute_world_value(self.search(**flags), board, move, 0.25, 0.06, 0.25, them_cap)
            self.assertAlmostEqual(values[them_cap], slow, places=12, msg=uci)
        return values

    def test_en_passant_capture_with_discovered_hidden_check(self):
        # exd6 e.p. removes the d5 pawn and opens Qb3-g8: a capturing hidden check
        values = self.special('6k1/8/8/3pP3/8/1Q6/8/4K3 w - d6 0 1', 'e5d6', capture=True)
        self.assertNotEqual(values[0.06], values[0.5])

    def test_promotion_capture_with_hidden_check(self):
        # gxh8=Q checks a8 along the eighth rank from a square the black king cannot see
        values = self.special('k6r/6P1/8/8/8/8/8/4K3 w - - 0 1', 'g7h8q', capture=True)
        self.assertNotEqual(values[0.06], values[0.5])

    def test_castling_with_hidden_check_uses_the_quiet_rate(self):
        # O-O-O puts the rook on d1, checking d8 down the open d-file: quiet
        values = self.special('3k4/8/8/8/8/8/8/R3K3 w Q - 0 1', 'e1c1', capture=False)
        self.assertEqual(values[0.06], values[0.5])


class SafeV10ParityTests(unittest.TestCase):
    LIMITS = dict(pimc_max_worlds=6, pimc_max_candidates=10, pimc_depth=2)

    def test_evaluate_nodes_and_cache_match_safe_v10(self):
        # Search.evaluate with repeated worlds (reuse) and the v11 weights at v10's values
        rng = random.Random(18)
        positions = random_positions(30, seed=19)
        compared = 0
        for board in positions:
            moves = list(board.generate_pseudo_legal_moves())
            if len(moves) < 3:
                continue
            chosen = rng.sample(moves, min(5, len(moves)))
            worlds = [board.copy(stack=False), board.copy(stack=False)]
            worlds = [worlds[0], worlds[0], worlds[1]]  # the same object twice, and a copy
            pairs = [(w, wt) for w, wt in zip(worlds, (0.5, 0.25, 0.25))]
            risks = {m: 0.0 for m in chosen}
            out = []
            for module in (types.SimpleNamespace(bot=bot, pimc=sys.modules['pimc']), V10):
                weights = dict(module.bot.WEIGHTS)
                weights.update(V10_VALUES if module is not V10 else {})
                weights.update(pimc_depth=2, fog_checks=1)
                search = module.pimc.Search(float('inf'), weights, module.bot.VALUES, reuse=True)
                result = search.evaluate(chosen, pairs, risks, len(pairs))
                out.append((result.values, result.nodes, result.worlds, dict(search.world_cache)))
            ours, theirs = out
            self.assertEqual(ours[0], theirs[0], board.fen())
            self.assertEqual(ours[1:3], theirs[1:3], board.fen())
            self.assertEqual(ours[3], theirs[3], board.fen())
            compared += 1
        self.assertGreater(compared, 20)

    def self_play(self, module, side, seed, on, plies=120):
        board = FowBoard()
        tracker = module.ObservationTracker(side)
        belief = module.BeliefTracker(side, max_particles=40, rng=random.Random(seed))
        rng = random.Random(seed + 1000)
        other = random.Random(seed + 2000)
        played, failures, my_moves = [], 0, 0
        with patch.dict(module.WEIGHTS, {**self.LIMITS, **on}), patch('time.monotonic', return_value=100.0):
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
                    pushy = [m for m in moves if board.is_capture(m) or board.gives_check(m)]
                    move = other.choice(pushy if pushy and other.random() < 0.6 else moves)
                board.push(move)
                enemy_king = board.king(not board.turn)
                if enemy_king is not None and board.is_attacked_by(board.turn, enemy_king):
                    break
        return played, rng.getstate(), belief.rng.getstate()

    def test_self_play_matches_safe_v10(self):
        decisions = 0
        for side, seed in ((chess.WHITE, 81), (chess.BLACK, 82), (chess.WHITE, 83), (chess.BLACK, 84)):
            ours = self.self_play(bot, side, seed, V10_VALUES)
            theirs = self.self_play(V10.bot, side, seed, {})
            self.assertEqual(ours, theirs, f'side {side} seed {seed}')
            decisions += len(ours[0])
        self.assertGreater(decisions, 40)

    def test_defaults_differ_somewhere(self):
        # the shipped values do change some decisions in the same games (else the test above
        # would not show that V10_VALUES matter)
        changed = 0
        for side, seed in ((chess.WHITE, 81), (chess.BLACK, 82), (chess.WHITE, 83), (chess.BLACK, 84)):
            ours = self.self_play(bot, side, seed, {})[0]
            theirs = self.self_play(V10.bot, side, seed, {})[0]
            changed += ours != theirs
        self.assertGreater(changed, 0)


class ProtocolTests(unittest.TestCase):
    def test_stdout_only_ready_and_move_and_weights_on_stderr(self):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--set', 'pimc_belief_seconds=0.9', '--seed', '1'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[1], r'^move [a-h][1-8][a-h][1-8][qrbn]?$')
        self.assertIn('[safe_v22] weights: queen_grab=2', result.stderr)
        self.assertIn('fog_miss_us=0.25 fog_miss_us_capture=0.06 fog_miss_them=0.25 ', result.stderr)
        self.assertIn('repeat_ev=0 repeat_reply=0.25 fog_miss_them_capture=0.06', result.stderr)


# safe_v20: these inherited tests check the behaviour before v20; the positional rule term stays
# off for the whole module (test_v20.py tests it). Protocol tests run bot.py with its defaults.
from unittest.mock import patch as _v20_patch  # noqa: E402
V20_OFF = _v20_patch.dict(bot.WEIGHTS, pos_pst=0.0, pos_rights=0.0, pos_queen=0.0, pos_rook=0.0,
                          pos_loose=0.0)  # safe_v21: pos_loose off too


def setUpModule():
    V20_OFF.start()


def tearDownModule():
    V20_OFF.stop()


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
