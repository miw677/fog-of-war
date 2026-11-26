"""Regression tests for the Codex review of Task 4.9 (2026-11-18).

Run in bots/safe_v5:  python3 -m unittest test_v5_review -v

1. The PIMC risk filter must use exact particle weights when it can: k weighted draws round each
   weight to a multiple of 1/k, so a 2.01% risk passed the 2% filter in most seeds, and the 4 draws
   of the critical clock lost a 10% danger in about half of the seeds.
2. A move model that leaves out a move, adds one or gives one twice must switch the model off instead
   of silently inflating a parent's likelihood.
3. Round 2: the exact risk pass may only replace the draw risks when it finished; a cut pass in random
   particle order can miss a heavy dangerous board.
"""
import contextlib
import io
import random
import unittest

import chess

import bot
from belief import BeliefTracker
from pimc import Search, SearchExpired
from referee import FowBoard, observation

MOVE = chess.Move.from_uci('e1e2')
RISKY = '7k/8/8/8/8/8/r7/4K3 w - - 0 1'   # after Ke2 the rook on a2 takes the king
SAFE = '7k/r7/8/8/8/8/8/4K3 w - - 0 1'    # after Ke2 the king is safe


def two_world_tracker(seed, risky_weight):
    tracker = BeliefTracker(chess.WHITE, rng=random.Random(seed))
    tracker.particles = [FowBoard(RISKY), FowBoard(SAFE)]
    tracker.weights = [risky_weight, 1.0 - risky_weight]
    return tracker


def risk_of(pairs):
    return Search(float('inf'), bot.WEIGHTS, bot.VALUES).risks([MOVE], pairs, chess.WHITE)[0][MOVE]


class RiskPairsTests(unittest.TestCase):
    def test_a_risk_just_above_the_limit_is_never_rounded_down(self):
        limit = bot.WEIGHTS['pimc_risk']
        for seed in range(30):
            tracker = two_world_tracker(seed, 0.0201)
            worlds = tracker.sample_weighted(256)
            pairs = bot.risk_pairs(tracker, worlds, 256, remaining=100.0)
            self.assertAlmostEqual(risk_of(pairs), 0.0201)
            search = Search(float('inf'), bot.WEIGHTS, bot.VALUES, reuse=True)
            risks, done, exact = bot.risk_check(search, tracker, worlds, [MOVE], chess.WHITE,
                                                256, remaining=100.0)
            self.assertTrue(exact)
            self.assertEqual(done, len(worlds))
            self.assertAlmostEqual(risks[MOVE], 0.0201)
            self.assertGreater(risks[MOVE], limit)

    def test_critical_clock_keeps_a_rare_danger(self):
        count = int(bot.WEIGHTS['pimc_critical_worlds'])
        remaining = bot.WEIGHTS['pimc_critical_clock'] / 2
        for seed in range(30):
            tracker = two_world_tracker(seed, 0.1)
            worlds = tracker.sample_weighted(count)
            pairs = bot.risk_pairs(tracker, worlds, count, remaining)
            self.assertAlmostEqual(risk_of(pairs), 0.1)
            search = Search(float('inf'), bot.WEIGHTS, bot.VALUES, reuse=True)
            risks, _, exact = bot.risk_check(search, tracker, worlds, [MOVE], chess.WHITE,
                                             count, remaining)
            self.assertTrue(exact)
            self.assertAlmostEqual(risks[MOVE], 0.1)

    def test_low_clock_with_many_particles_keeps_the_cheap_draws(self):
        tracker = BeliefTracker(chess.WHITE, rng=random.Random(3))
        tracker.particles = [FowBoard(SAFE) for _ in range(10)]
        tracker.weights = [0.3] + [0.7 / 9] * 9
        worlds = tracker.sample_weighted(4)
        low = bot.WEIGHTS['pimc_low_clock'] / 2
        self.assertIs(bot.risk_pairs(tracker, worlds, 4, low), worlds)
        # With time to spare, all ten particles are checked, with their exact weights.
        pairs = bot.risk_pairs(tracker, worlds, 4, 100.0)
        self.assertEqual(len(pairs), 10)
        self.assertAlmostEqual(sum(weight for _, weight in pairs), 1.0)

    def test_equal_weights_keep_safe_v4_worlds_and_rng(self):
        tracker = BeliefTracker(chess.WHITE, rng=random.Random(5))
        tracker.particles = [FowBoard(SAFE), FowBoard(RISKY), FowBoard(SAFE)]
        tracker.weights = [1 / 3] * 3
        worlds = tracker.sample_weighted(256)
        state = tracker.rng.getstate()
        self.assertIs(bot.risk_pairs(tracker, worlds, 256, 100.0), worlds)
        self.assertEqual(tracker.rng.getstate(), state)

    def test_weighted_particles(self):
        tracker = BeliefTracker(chess.WHITE, rng=random.Random(7))
        boards = [FowBoard(SAFE) for _ in range(20)]
        tracker.particles = list(boards)
        tracker.weights = [(i + 1) / 210 for i in range(20)]
        pairs = tracker.weighted_particles()
        self.assertEqual({id(board) for board, _ in pairs}, {id(board) for board in boards})
        self.assertAlmostEqual(sum(weight for _, weight in pairs), 1.0)
        self.assertNotEqual([id(board) for board, _ in pairs], [id(board) for board in boards])
        own = {id(board): weight for board, weight in zip(boards, tracker.weights)}
        for board, weight in pairs:  # every board keeps its own weight (boards are equal positions)
            self.assertEqual(weight, own[id(board)])
        tracker.weights = [1 / 20] * 20  # equal weights: list order, no RNG use
        state = tracker.rng.getstate()
        self.assertEqual([board for board, _ in tracker.weighted_particles()], boards)
        self.assertEqual(tracker.rng.getstate(), state)


def many_safe_boards(count):
    """Distinct positions where Ke2 is safe: the black rook and king move around, away from e2."""
    boards = []
    for rook in [r + str(n) for r in 'abcdfgh' for n in (5, 6, 7, 8)]:
        for king in [k + str(n) for k in 'abcdefgh' for n in (4, 5, 6, 7, 8)]:
            if king == rook:
                continue
            board = FowBoard('8/8/8/8/8/8/8/4K3 w - - 0 1')
            board.set_piece_at(chess.parse_square(rook), chess.Piece(chess.ROOK, chess.BLACK))
            board.set_piece_at(chess.parse_square(king), chess.Piece(chess.KING, chess.BLACK))
            boards.append(board)
            if len(boards) == count:
                return boards
    raise AssertionError('not enough positions')


class CutSearch(Search):
    """A Search whose second risk pass hits the deadline after `cut_after` new risk rows."""
    def __init__(self, cut_after):
        super().__init__(float('inf'), bot.WEIGHTS, bot.VALUES, reuse=True)
        self.cut_after, self.passes, self.rows_left = cut_after, 0, None

    def risks(self, moves, worlds, side):
        self.passes += 1
        if self.passes == 2:
            self.rows_left = self.cut_after
        return super().risks(moves, worlds, side)

    def risk_row(self, world, moves, side):
        if self.rows_left is not None:
            if self.rows_left == 0:
                raise SearchExpired
            self.rows_left -= 1
        return super().risk_row(world, moves, side)


class CutExactPassTests(unittest.TestCase):
    def tracker(self, seed):
        tracker = BeliefTracker(chess.WHITE, rng=random.Random(seed))
        tracker.particles = [FowBoard(RISKY)] + many_safe_boards(299)
        tracker.weights = [0.9] + [0.1 / 299] * 299
        return tracker

    def test_a_cut_exact_pass_keeps_the_draw_risks(self):
        # Codex review round 2: 300 particles, one dangerous board holds 90% of the belief. An
        # exact pass in random particle order that stops after 20 new rows usually misses it.
        for seed in range(20):
            tracker = self.tracker(seed)
            worlds = tracker.sample_weighted(256)
            risks, done, exact = bot.risk_check(CutSearch(20), tracker, worlds, [MOVE],
                                                chess.WHITE, 256, remaining=100.0)
            self.assertFalse(exact)
            self.assertEqual(done, len(worlds))
            self.assertAlmostEqual(risks[MOVE], 0.9, delta=0.01)  # the draws' estimate

    def test_a_finished_exact_pass_gives_the_exact_risk(self):
        tracker = self.tracker(1)
        worlds = tracker.sample_weighted(256)
        search = CutSearch(10 ** 6)
        risks, done, exact = bot.risk_check(search, tracker, worlds, [MOVE], chess.WHITE,
                                            256, remaining=100.0)
        self.assertTrue(exact)
        self.assertAlmostEqual(risks[MOVE], 0.9)
        # The passes share their rows: the exact pass only checked boards the draws missed.
        self.assertEqual(len(search.risk_cache), 300)

    def test_equal_weights_make_one_safe_v4_pass(self):
        tracker = BeliefTracker(chess.WHITE, rng=random.Random(2))
        tracker.particles = many_safe_boards(5)
        tracker.weights = [0.2] * 5
        worlds = tracker.sample_weighted(256)
        search = CutSearch(0)  # a second pass would hit the deadline at once
        risks, done, exact = bot.risk_check(search, tracker, worlds, [MOVE], chess.WHITE,
                                            256, remaining=100.0)
        self.assertEqual((search.passes, done, exact), (1, 5, False))
        self.assertEqual(risks[MOVE], 0.0)


def drop_last(board):
    moves = list(board.generate_pseudo_legal_moves())
    return [(move, 1.0 / len(moves)) for move in moves[:-1]]


def first_twice(board):
    moves = list(board.generate_pseudo_legal_moves())
    return [(moves[0], 0.5)] + [(move, 0.5 / len(moves)) for move in moves]


class ModelOutputTests(unittest.TestCase):
    def check_switched_off(self, tracker, probabilities, stderr):
        self.assertIsNone(tracker.move_model)
        self.assertEqual(tracker.model_failures, 1)
        self.assertEqual(len(probabilities), 20)  # uniform over all moves of the start position
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)
        self.assertIn('opponent model failed', stderr.getvalue())

    def test_a_missing_move_switches_the_model_off(self):
        tracker = BeliefTracker(chess.WHITE, move_model=drop_last)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            probabilities = tracker._move_probabilities(FowBoard())
        self.check_switched_off(tracker, probabilities, stderr)

    def test_a_missing_move_is_found_with_a_given_move_list(self):
        tracker = BeliefTracker(chess.WHITE, move_model=drop_last)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            probabilities = tracker._move_probabilities(
                FowBoard(), expected=set(FowBoard().generate_pseudo_legal_moves()))
        self.check_switched_off(tracker, probabilities, stderr)

    def test_a_swapped_move_switches_the_model_off(self):
        # Codex review round 2: one move left out and an impossible one added keeps the count.
        def swapped(board):
            moves = list(board.generate_pseudo_legal_moves())[:-1] + [chess.Move.from_uci('a1h8')]
            return [(move, 1.0 / len(moves)) for move in moves]
        tracker = BeliefTracker(chess.WHITE, move_model=swapped)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            probabilities = tracker._move_probabilities(FowBoard())
        self.check_switched_off(tracker, probabilities, stderr)

    def test_a_repeated_move_switches_the_model_off(self):
        tracker = BeliefTracker(chess.WHITE, move_model=first_twice)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            probabilities = tracker._move_probabilities(FowBoard())
        self.check_switched_off(tracker, probabilities, stderr)

    def test_the_update_checks_the_move_count(self):
        # White tracks Black's first reply. drop_last leaves out Black's last generated move, and
        # Black plays a move that White sees differently, so the missing move is NOT consistent
        # with the view: before the fix the update renormalized silently and kept the model on.
        board = FowBoard()
        board.push(chess.Move.from_uci('e2e4'))
        missing = list(board.generate_pseudo_legal_moves())[-1]

        def view_after(move):
            after = board.copy(stack=False)
            after.push(move)
            return observation(after, chess.WHITE)

        played = next(move for move in board.generate_pseudo_legal_moves()
                      if view_after(move) != view_after(missing))
        tracker = BeliefTracker(chess.WHITE, move_model=drop_last, rng=random.Random(1))
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            tracker.observe(observation(FowBoard(), chess.WHITE))
            tracker.record_our_move(chess.Move.from_uci('e2e4'))
            tracker.observe(observation(board, chess.WHITE))
            tracker.observe(view_after(played))
        self.assertIsNone(tracker.move_model)
        self.assertGreaterEqual(tracker.model_failures, 1)
        self.assertTrue(tracker.particles)
        self.assertAlmostEqual(sum(tracker.weights), 1.0)

    def test_a_complete_model_stays_on(self):
        def uniform(board):
            moves = list(board.generate_pseudo_legal_moves())
            return [(move, 1.0 / len(moves)) for move in moves]
        tracker = BeliefTracker(chess.BLACK, move_model=uniform, rng=random.Random(1))
        board = FowBoard()
        tracker.observe(observation(board, chess.BLACK))
        board.push(chess.Move.from_uci('e2e4'))
        tracker.observe(observation(board, chess.BLACK))
        self.assertIsNotNone(tracker.move_model)
        self.assertEqual(tracker.model_failures, 0)


# safe_v9: these inherited tests check the behaviour before v9; the v9 rules stay at their off
# values for the whole module (test_v9.py tests them). Protocol tests run bot.py with its defaults.
from unittest.mock import patch as _v9_patch  # noqa: E402
V9_OFF = _v9_patch.dict(bot.WEIGHTS, check_world_weight=1.0, nosafe_wide=-1.0, nosafe_soft=0.0,
                        nosafe_kingpen=0.0, repeat_ev=0.0, repeat_reply=0.0,
                        fog_miss_us_capture=-1.0, fog_miss_them=0.2, fog_miss_them_capture=-1.0)


def setUpModule():
    V9_OFF.start()


def tearDownModule():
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
