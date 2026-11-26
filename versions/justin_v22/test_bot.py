"""Tests for safe_v2: the key positions of v1 + positions that only the belief can get right.

Run on the workstation (in the ~/FogOfWar/bots/safe_v2 folder; on the laptop it is /mnt/d/FogOfWar/bots/safe_v2 in WSL):
    ~/.venvs/fow/bin/python -m unittest test_bot -v
"""
import random
import subprocess
import sys
import unittest
from pathlib import Path

import chess

import bot
from belief import BeliefTracker
from referee import FowBoard, observation
from uniform_random import ObservationTracker, candidates

HERE = Path(__file__).resolve().parent


def decide(fen, seed=0, my_moves=5, know_truth=True):
    """Give the position to the bot. With know_truth=True the belief holds only the true board (as if the belief were fully accurate)."""
    board = FowBoard(fen)
    tracker = ObservationTracker(board.turn, int(board.clean_castling_rights()))
    tracker.observe(observation(board, board.turn))
    belief = BeliefTracker(board.turn, rng=random.Random(seed))
    belief.particles = [board.copy(stack=False)] if know_truth else []
    move, _ = bot.choose_move(tracker, belief, random.Random(seed), my_moves)
    return move.uci()


def play_line(moves, side):
    """Play a line of moves in the real order, feed the views to both trackers and return them (to test belief reasoning)."""
    board = FowBoard()
    tracker = ObservationTracker(side)
    belief = BeliefTracker(side, max_particles=10 ** 6, rng=random.Random(0))
    for ply in range(len(moves) + 1):
        if ply > 0:
            move = chess.Move.from_uci(moves[ply - 1])
            if board.turn == side:
                tracker.record_move(move)
                belief.record_our_move(move)
            board.push(move)
        view = observation(board, side)
        tracker.observe(view)
        belief.observe(view)
    return tracker, belief


class SafeV2Tests(unittest.TestCase):
    def test_takes_the_free_rook(self):
        self.assertEqual(decide('r3k1n1/ppp2pb1/3p2p1/8/n3bp2/3r4/4PK2/8 w - - 0 1'), 'e2d3')

    def test_answers_a_visible_attack_on_the_king(self):
        self.assertEqual(decide('k7/8/8/4r2R/8/8/8/4K3 w - - 0 1'), 'h5e5')

    def test_promotes_to_a_queen(self):
        self.assertEqual(decide('7k/1P6/8/8/8/8/8/K7 w - - 0 1'), 'b7b8q')

    def test_knows_the_hidden_defender(self):
        # The black pawn on d5 is protected by the black pawn on e6 in the fog. The belief knows there is a pawn on e6, so the queen does not capture.
        for seed in range(5):
            self.assertNotEqual(decide('4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1', seed), 'd2d5')

    def test_escapes_a_hidden_check(self):
        # The black bishop on a5 attacks the white king on e1 along the diagonal; White cannot see it (a5 and b4 are both in the fog).
        # The belief knows this, so we must move the king off this diagonal, or block it.
        fen = '4k3/8/8/b7/8/8/8/4K2R w - - 0 1'
        board = FowBoard(fen)
        self.assertEqual(observation(board, chess.WHITE)[chess.A5], '?')
        for seed in range(5):
            move = chess.Move.from_uci(decide(fen, seed))
            after = board.copy(stack=False)
            after.push(move)
            self.assertFalse(after.is_attacked_by(chess.BLACK, after.king(chess.WHITE)))

    def test_does_not_castle_into_the_queen_it_inferred(self):
        # That local game: after the white queen was captured on c7 by the black queen in the fog, v1 castled long, and the king went to c1 and was captured by the black queen.
        # From "our queen vanished on c7", v2 infers that there is a black queen on c7, so it must not castle long.
        moves = 'd2d4 f7f6 b1d2 b8a6 g1f3 f6f5 b2b4 a6b4 c1b2 b4c2 d1c2 f5f4 c2c7 d8c7'.split()
        tracker, belief = play_line(moves, chess.WHITE)
        for seed in range(5):
            move, _ = bot.choose_move(tracker, belief, random.Random(seed), my_moves=7)
            self.assertNotEqual(move.uci(), 'e1c1')

    def test_without_belief_it_still_avoids_the_hidden_pawn(self):
        # With no particles at all, it must fall back fully to v1 (including v1's fog rule weights).
        # Before, the fallback used v2's small weights, so it took the d5 pawn with the queen and was recaptured by the e6 pawn in the fog.
        for seed in range(10):
            self.assertNotEqual(decide('4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1', seed,
                                       know_truth=False), 'd2d5')

    def test_a_belief_error_is_survivable(self):
        class Broken(BeliefTracker):
            def observe(self, view, deadline=None):
                raise RuntimeError('simulated bug')

        belief = Broken(chess.WHITE)
        belief.particles = [FowBoard()]
        view = observation(FowBoard(), chess.WHITE)
        belief, failures = bot.update_belief(belief, view, 180.0, 0)
        self.assertIsNotNone(belief)  # one error: do not give up, only clear the particles (the next view rebuilds them)
        self.assertEqual((failures, belief.particles), (1, []))
        for _ in range(bot.MAX_BELIEF_FAILURES - 1):
            belief, failures = bot.update_belief(belief, view, 180.0, failures)
        self.assertIsNone(belief)  # too many errors: no more belief for this game

    def test_belief_errors_add_up_even_between_successes(self):
        # When only one kind of update fails, successes and errors alternate. Before, every success reset the count to 0, so it never gave up,
        # rebuilt once every turn for nothing, and wrote a long error report to the log.
        class Flaky(BeliefTracker):
            calls = 0

            def observe(self, view, deadline=None):
                self.calls += 1
                if self.calls % 2 == 0:
                    raise RuntimeError('simulated bug')

        belief, failures = Flaky(chess.WHITE), 0
        view = observation(FowBoard(), chess.WHITE)
        for _ in range(2 * bot.MAX_BELIEF_FAILURES):
            self.assertIsNotNone(belief)
            belief, failures = bot.update_belief(belief, view, 180.0, failures)
        self.assertIsNone(belief)
        self.assertEqual(failures, bot.MAX_BELIEF_FAILURES)

    def test_moved_risk_looks_at_the_castled_rook(self):
        # After castling short the king on g1 is very safe, but the rook lands on f1, watched by the black bishop on a6 in the fog.
        # moved_risk used to look only at the square where the king lands, so the risk of castling was always counted as 0.
        truth = FowBoard('4k3/8/b7/8/8/8/8/4K2R w K - 0 1')
        tracker = ObservationTracker(chess.WHITE, int(truth.clean_castling_rights()))
        tracker.observe(observation(truth, chess.WHITE))
        self.assertEqual(tracker.current[chess.A6], '?')
        board, moves = candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)
        castle = chess.Move.from_uci('e1g1')
        self.assertIn(castle, moves)
        saved, scores = bot.WEIGHTS['moved_risk'], []
        try:
            for weight in (0.0, 1.0):
                bot.WEIGHTS['moved_risk'] = weight
                scores.append(bot.score_move(board, castle, chess.WHITE, tracker.current, [truth]))
        finally:
            bot.WEIGHTS['moved_risk'] = saved
        self.assertLess(scores[1], scores[0])

    def test_queen_guard_finds_open_fog_line(self):
        board = FowBoard('4k3/8/8/8/8/8/P7/4K3 w - - 0 1')
        view = ['.'] * 64
        view[chess.E3] = '?'
        move = chess.Move.from_uci('a2a3')
        saved = bot.WEIGHTS['queen_guard']
        try:
            bot.WEIGHTS['queen_guard'] = 0
            before = bot.score_move(board, move, chess.WHITE, view, [])
            bot.WEIGHTS['queen_guard'] = 3
            after = bot.score_move(board, move, chess.WHITE, view, [])
        finally:
            bot.WEIGHTS['queen_guard'] = saved
        self.assertAlmostEqual(before - after, 1)

    def test_queen_guard_ignores_blocked_line(self):
        board = FowBoard('4k3/8/8/8/8/8/P3P3/4K3 w - - 0 1')
        view = ['.'] * 64
        view[chess.E3] = '?'
        self.assertEqual(bot.queen_fog_squares(board, view, chess.WHITE), 0)

    def test_queen_guard_uses_capture_and_promotion_ledger(self):
        belief = BeliefTracker(chess.WHITE)
        self.assertTrue(bot.enemy_queen_possible(belief))
        belief.captured[chess.QUEEN] = 1
        self.assertFalse(bot.enemy_queen_possible(belief))
        board = FowBoard('4k3/8/8/8/8/8/P7/4K3 w - - 0 1')
        view = ['.'] * 64
        view[chess.E3] = '?'
        move = chess.Move.from_uci('a2a3')
        saved = bot.WEIGHTS['queen_guard']
        try:
            bot.WEIGHTS['queen_guard'] = 3
            captured_score = bot.score_move(board, move, chess.WHITE, view, [],
                                            bot.enemy_queen_possible(belief))
            possible_score = bot.score_move(board, move, chess.WHITE, view, [], True)
        finally:
            bot.WEIGHTS['queen_guard'] = saved
        self.assertAlmostEqual(captured_score - possible_score, 1)
        belief.promoted[chess.QUEEN] = 1
        self.assertTrue(bot.enemy_queen_possible(belief))

    def test_first_move_comes_from_the_opening_book(self):
        self.assertIn(decide(chess.STARTING_FEN, my_moves=0), {'d2d4', 'c2c4'})

    def test_protocol_prints_only_ready_and_moves(self):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[1], r'^move [a-h][1-8][a-h][1-8][qrbn]?$')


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
