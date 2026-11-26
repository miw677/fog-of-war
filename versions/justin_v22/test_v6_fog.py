"""safe_v6 tests: hidden checks in the PIMC search (fog_checks, fog_miss_us, fog_miss_them).

1. sees_piece / hidden_check agree with the arena observation (referee.observation) on
   random positions, en passant included.
2. fog_world_value equals a brute-force reference (no pruning) on random positions, and
   hand-made positions give the expected blended values.
3. fog_checks=0 plays exactly like safe_v5 (same moves, notes and RNG use).
"""
import importlib.util
import random
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
from pimc import Search, hidden_check, sees_piece
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
SAFE_V5 = HERE.parent / 'safe_v5'
V5_MODULES = ('referee', 'uniform_random', 'belief', 'pimc', 'anytime', 'leaf', 'repetition',
              'time_manager', 'opponent_model', 'opponent_weights', 'opponent_weights_v4')


def load_safe_v5():
    """bots/safe_v5 as a separate set of modules; ours are restored afterwards."""
    saved = {name: sys.modules.get(name) for name in V5_MODULES}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modules = {}
        for name in (*V5_MODULES, 'bot'):
            alias = '_task410_safe_v5_bot' if name == 'bot' else name
            spec = importlib.util.spec_from_file_location(alias, SAFE_V5 / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[alias] = module
            spec.loader.exec_module(module)
            modules[name] = module
        return types.SimpleNamespace(**modules)
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.modules.pop('_task410_safe_v5_bot', None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


V5 = load_safe_v5()


def random_positions(count, seed, max_plies=80):
    """Positions from random pseudo-legal games (FoW rules: kings may be left attacked)."""
    rng = random.Random(seed)
    found = []
    while len(found) < count:
        board = FowBoard()
        for _ in range(rng.randrange(1, max_plies)):
            if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
            moves = list(board.generate_pseudo_legal_moves())
            if not moves:
                break
            # Prefer double pawn pushes now and then, so en passant cases show up.
            doubles = [m for m in moves if board.piece_type_at(m.from_square) == chess.PAWN
                       and abs(m.to_square - m.from_square) == 16]
            board.push(rng.choice(doubles) if doubles and rng.random() < 0.3 else rng.choice(moves))
        if board.king(chess.WHITE) is not None and board.king(chess.BLACK) is not None:
            found.append(board)
    return found


class VisibilityTests(unittest.TestCase):
    def test_sees_piece_matches_the_arena_observation(self):
        checked = ep_checked = 0
        for board in random_positions(400, seed=1):
            for viewer in chess.COLORS:
                view = observation(board, viewer)
                for square in chess.scan_forward(board.occupied_co[not viewer]):
                    self.assertEqual(sees_piece(board, viewer, square), view[square] != '?',
                                     f'{board.fen()} viewer {viewer} square {chess.square_name(square)}')
                    checked += 1
                    ep_checked += board.ep_square is not None
        self.assertGreater(checked, 4000)
        self.assertGreater(ep_checked, 100)

    def test_en_passant_shows_the_passed_pawn_only_to_the_side_to_move(self):
        # Black just played d7d5; the white pawn on e5 can take it en passant.
        board = FowBoard('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2')
        d5 = chess.D5
        self.assertTrue(sees_piece(board, chess.WHITE, d5))
        self.assertNotEqual(observation(board, chess.WHITE)[d5], '?')
        board.turn = chess.BLACK  # the referee drops the en-passant square for the other side
        self.assertEqual(observation(board, chess.WHITE)[d5], '?')
        self.assertFalse(sees_piece(board, chess.WHITE, d5))

    def test_hidden_check_matches_the_observation_on_random_positions(self):
        cases = hidden = 0
        for board in random_positions(600, seed=2):
            for checker in chess.COLORS:
                king = board.king(not checker)
                attackers = list(board.attackers(checker, king))
                view = observation(board, not checker)
                expected = bool(attackers) and all(view[sq] == '?' for sq in attackers)
                self.assertEqual(hidden_check(board, checker), expected, board.fen())
                cases += bool(attackers)
                hidden += expected
        self.assertGreater(cases, 50)
        self.assertGreater(hidden, 10)

    def test_hand_made_checks(self):
        # Black rook a1 checks the white king h1 along the first rank; nothing white sees a1.
        board = FowBoard('4k3/8/8/8/8/8/7P/r6K w - - 0 1')
        self.assertTrue(hidden_check(board, chess.BLACK))
        # A white knight on b3 attacks a1: the rook is visible, the check is not hidden.
        board = FowBoard('4k3/8/8/8/8/1N6/7P/r6K w - - 0 1')
        self.assertFalse(hidden_check(board, chess.BLACK))
        # Adjacent attackers are always visible (the king could take them).
        board = FowBoard('4k3/8/8/8/8/8/6q1/7K w - - 0 1')
        self.assertFalse(hidden_check(board, chess.BLACK))
        # No check, or no king: False.
        self.assertFalse(hidden_check(FowBoard(), chess.WHITE))
        board = FowBoard('4k3/8/8/8/8/8/8/r7 w - - 0 1')
        self.assertFalse(hidden_check(board, chess.BLACK))


def brute_world_value(search, board, move, miss_us, miss_them):
    """Reference for fog_world_value: every reply searched with the full window, no pruning.
    The miss rates are clipped to [0, 0.99] like the bot does (Codex review, round 1)."""
    miss_us = min(0.99, max(0.0, float(miss_us)))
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
        board.push(reply)
        value = search.quiescence(board, depth, -1.0, 1.0)
        if miss_us and search.terminal(board) is None and hidden_check(board, not side):
            value = (1.0 - miss_us) * value - miss_us
        board.pop()
        values.append(value)
    best = min(values)
    if miss_them and hidden_check(board, side):
        return (1.0 - miss_them) * best + miss_them
    return best


class FogValueTests(unittest.TestCase):
    def search(self, **flags):
        weights = dict(bot.WEIGHTS)
        weights.update(flags)
        return Search(float('inf'), weights, bot.VALUES)

    def test_matches_brute_force_on_random_positions(self):
        rng = random.Random(3)
        compared = blended = 0
        for board in random_positions(120, seed=4, max_plies=60):
            moves = list(board.generate_pseudo_legal_moves())
            for move in rng.sample(moves, min(4, len(moves))):
                for miss_us, miss_them in ((0.25, 0.2), (0.5, 0.0), (0.0, 0.6)):
                    flags = dict(fog_checks=1, fog_miss_us=miss_us, fog_miss_them=miss_them,
                                 pimc_depth=2)
                    fast = self.search(**flags).world_value(board.copy(stack=False), move)
                    slow = brute_world_value(self.search(**flags), board, move, miss_us, miss_them)
                    self.assertAlmostEqual(fast, slow, places=12, msg=f'{board.fen()} {move}')
                    plain = self.search(fog_checks=0, pimc_depth=2).world_value(
                        board.copy(stack=False), move)
                    compared += 1
                    blended += abs(fast - plain) > 1e-12
        self.assertGreater(compared, 900)
        self.assertGreater(blended, 20)  # the blend really changed some values

    def test_miss_rates_are_clipped(self):
        # Rates outside [0, 0.99] are clipped (q = 1 would make the bound (best + q) / (1 - q)
        # divide by zero). The hidden-reply fixture: plain value 0, so the blend is -q.
        board = FowBoard('r3k3/8/8/8/8/2N5/6P1/7K w - - 0 1')
        move = chess.Move.from_uci('c3d5')
        for given, used in ((1.0, 0.99), (2.0, 0.99), (0.99, 0.99), (-0.5, 0.0)):
            flags = dict(fog_checks=1, fog_miss_us=given, fog_miss_them=0.0)
            fast = self.search(**flags).world_value(board.copy(stack=False), move)
            self.assertAlmostEqual(fast, -used, places=12, msg=str(given))
            slow = brute_world_value(self.search(**flags), board, move, given, 0.0)
            self.assertAlmostEqual(fast, slow, places=12, msg=str(given))
        # The offence rate is clipped the same way: Qa4+ is hidden from Black.
        board = FowBoard('4k3/8/8/8/8/8/8/3QK3 w - - 0 1')
        move = chess.Move.from_uci('d1a4')
        plain = self.search(fog_checks=0).world_value(board.copy(stack=False), move)
        for given, used in ((1.0, 0.99), (-1.0, 0.0)):
            flags = dict(fog_checks=1, fog_miss_us=0.0, fog_miss_them=given)
            fast = self.search(**flags).world_value(board.copy(stack=False), move)
            self.assertAlmostEqual(fast, (1 - used) * plain + used, places=12, msg=str(given))
            slow = brute_world_value(self.search(**flags), board, move, 0.0, given)
            self.assertAlmostEqual(fast, slow, places=12, msg=str(given))

    def test_flag_off_and_zero_misses_give_the_old_values(self):
        for board in random_positions(60, seed=5, max_plies=60):
            for move in list(board.generate_pseudo_legal_moves())[:5]:
                old = self.search(fog_checks=0).world_value(board.copy(stack=False), move)
                zero = self.search(fog_checks=1, fog_miss_us=0.0, fog_miss_them=0.0).world_value(
                    board.copy(stack=False), move)
                self.assertEqual(old, zero, f'{board.fen()} {move}')

    def test_a_hidden_check_reply_lowers_our_value(self):
        # White Kh1, pawn g2, knight c3; black Ke8, rook a8. After Nc3-d5 nothing white sees a1,
        # so ...Ra8-a1 checks from a hidden square; Kh2 escapes. Plain search: 0 (even);
        # with fog_miss_us = 0.25 that reply is worth 0.75 x 0 - 0.25.
        board = FowBoard('r3k3/8/8/8/8/2N5/6P1/7K w - - 0 1')
        move = chess.Move.from_uci('c3d5')
        after = board.copy(stack=False)
        after.push(move)
        after.push(chess.Move.from_uci('a8a1'))
        self.assertTrue(hidden_check(after, chess.BLACK))
        plain = self.search(fog_checks=0).world_value(board.copy(stack=False), move)
        fog = self.search(fog_checks=1, fog_miss_us=0.25, fog_miss_them=0.0).world_value(
            board.copy(stack=False), move)
        self.assertEqual(plain, 0.0)
        self.assertAlmostEqual(fog, -0.25, places=12)

    def test_our_hidden_check_raises_our_value(self):
        # White Qd1 to d8 would be visible (the king sees d8); Qa4 checks e8 along a4-e8 from
        # a square Black cannot see (no black piece attacks a4).
        board = FowBoard('4k3/8/8/8/8/8/8/3QK3 w - - 0 1')
        move = chess.Move.from_uci('d1a4')
        after = board.copy(stack=False)
        after.push(move)
        self.assertTrue(hidden_check(after, chess.WHITE))
        plain = self.search(fog_checks=0).world_value(board.copy(stack=False), move)
        fog = self.search(fog_checks=1, fog_miss_us=0.0, fog_miss_them=0.2).world_value(
            board.copy(stack=False), move)
        self.assertAlmostEqual(fog, 0.8 * plain + 0.2, places=12)

    def test_taking_the_king_is_never_blended(self):
        # White Kh3, Ra7, pawn d2; black Kh8, pawns g7 h7, rook d1. Ra7-a8 checks and Black
        # cannot parry. The reply ...Rd1-h1 checks our king from a square we cannot see, but it
        # is our move and we take the black king: +1, not (1 - q) - q.
        board = FowBoard('7k/R5pp/8/8/8/7K/3P4/3r4 w - - 0 1')
        move = chess.Move.from_uci('a7a8')
        after = board.copy(stack=False)
        after.push(move)
        after.push(chess.Move.from_uci('d1h1'))
        self.assertTrue(hidden_check(after, chess.BLACK))
        for flags in (dict(fog_checks=0), dict(fog_checks=1, fog_miss_us=0.5, fog_miss_them=0.3)):
            self.assertEqual(self.search(**flags).world_value(board.copy(stack=False), move), 1.0)
        # Walking into a visible rook stays a plain loss (terminal before any reply).
        board = FowBoard('4k3/8/8/8/8/8/r7/4K3 w - - 0 1')
        self.assertEqual(self.search(fog_checks=1).world_value(
            board.copy(stack=False), chess.Move.from_uci('e1e2')), -1.0)


class SafeV5ParityTests(unittest.TestCase):
    """fog_checks=0: the same moves, notes and RNG use as bots/safe_v5 (model on)."""
    LIMITS = dict(pimc_max_worlds=6, pimc_max_candidates=10, pimc_depth=2)

    def self_play(self, module, side, seed, plies=70):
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

    def test_self_play_matches_safe_v5(self):
        with patch.dict(bot.WEIGHTS, fog_checks=0, back_rank=0, rim_knight=0, queen_grab=0, grab_rook=0, grab_minor=0, **self.LIMITS), \
                patch.dict(V5.bot.WEIGHTS, self.LIMITS), \
                patch('time.monotonic', return_value=100.0):
            decisions = 0
            for side, seed in ((chess.WHITE, 31), (chess.BLACK, 32), (chess.WHITE, 33)):
                ours = self.self_play(bot, side, seed)
                theirs = self.self_play(V5.bot, side, seed)
                self.assertEqual(ours, theirs, f'side {side} seed {seed}')
                self.assertTrue(any('PIMC=' in note for _, note in ours[0]))
                decisions += len(ours[0])
            self.assertGreater(decisions, 40)

    def test_fog_checks_change_some_decisions(self):
        with patch.dict(bot.WEIGHTS, fog_checks=1, back_rank=0, rim_knight=0, queen_grab=0, grab_rook=0, grab_minor=0, **self.LIMITS), \
                patch.dict(V5.bot.WEIGHTS, self.LIMITS), \
                patch('time.monotonic', return_value=100.0):
            ours = self.self_play(bot, chess.WHITE, 31)
            theirs = self.self_play(V5.bot, chess.WHITE, 31)
            self.assertNotEqual(ours, theirs)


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
