"""PIMC regressions. Run: python3 -m unittest test_belief test_bot test_pimc."""
import importlib.util
import random
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
from belief import BeliefTracker
from pimc import Search, SearchExpired
from referee import FowBoard, observation
from uniform_random import ObservationTracker, candidates


def position(fen, worlds=None, seed=0):
    board = FowBoard(fen)
    tracker = ObservationTracker(board.turn, int(board.clean_castling_rights()))
    tracker.observe(observation(board, board.turn))
    belief = BeliefTracker(board.turn, rng=random.Random(seed))
    belief.particles = worlds if worlds is not None else [board.copy(stack=False)]
    return tracker, belief


class PIMCTests(unittest.TestCase):
    def search(self, seconds=5):
        return Search(time.monotonic() + seconds, bot.WEIGHTS, bot.VALUES)

    def test_disabled_is_exact_safe_v2_including_rng_state(self):
        # Read the frozen reference without importing its main or writing to v2.
        reference = Path(__file__).resolve().parents[1] / 'safe_v2' / 'bot.py'
        spec = importlib.util.spec_from_file_location('safe_v2_reference', reference)
        v2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(v2)
        fens = [chess.STARTING_FEN,
                '4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1',
                '4k3/8/8/b7/8/8/8/4K2R w - - 0 1']
        with patch.dict(bot.WEIGHTS, pimc=0):
            for seed in range(10):
                for fen in fens:
                    for remaining in (180, 15):
                        for populated in (True, False):
                            a, belief_a = position(fen, seed=seed)
                            b, belief_b = position(fen, seed=seed)
                            if not populated:
                                belief_a.particles = belief_b.particles = []
                            else:
                                # Exercise sample()'s RNG, rather than a singleton.
                                belief_a.particles *= 60
                                belief_b.particles *= 60
                            ra, rb = random.Random(seed), random.Random(seed)
                            my_moves = 0 if fen == chess.STARTING_FEN else 5
                            self.assertEqual(bot.choose_move(a, belief_a, ra, my_moves, remaining),
                                             v2.choose_move(b, belief_b, rb, my_moves, remaining))
                            self.assertEqual(ra.getstate(), rb.getstate())
                            self.assertEqual(belief_a.rng.getstate(), belief_b.rng.getstate())

    def test_hidden_king_risk_veto_overrides_rule_and_top_m(self):
        fen = '4k3/8/8/b7/8/8/8/4K2R w - - 0 1'
        truth = FowBoard(fen)
        tracker, belief = position(fen, [truth.copy(stack=False) for _ in range(24)])
        hanging = chess.Move.from_uci('h1h8')
        self.assertEqual(tracker.current[chess.A5], '?')
        with patch.dict(bot.WEIGHTS, pimc_candidates=1, noise=0), \
                patch.object(bot, 'score_move', side_effect=lambda b, m, *a, **k: 100 if m == hanging else 0):
            move, note = bot.choose_move(tracker, belief, random.Random(0), 5)
        truth.push(move)
        self.assertNotEqual(move, hanging)
        self.assertFalse(truth.is_attacked_by(chess.BLACK, truth.king(chess.WHITE)))
        self.assertIn('risk=0.000/24', note)

    def test_all_risky_minimizes_risk_before_rule_score(self):
        first = FowBoard('3rrr1k/8/8/8/8/8/8/4K3 w - - 0 1')
        second = FowBoard('4r2k/8/8/8/8/8/8/4K3 w - - 0 1')
        tracker, belief = position(first.fen(), [first, second])
        self.assertEqual(observation(first, chess.WHITE), observation(second, chess.WHITE))
        hanging = chess.Move.from_uci('e1e2')
        with patch.dict(bot.WEIGHTS, pimc_candidates=1, noise=0), \
                patch.object(bot, 'score_move', side_effect=lambda b, m, *a, **k: 100 if m == hanging else 0):
            move, note = bot.choose_move(tracker, belief, random.Random(0), 5)
        self.assertNotEqual(chess.square_file(move.to_square), 4)
        self.assertIn('risk=0.500/2', note)

    def test_search_prefers_free_queen_with_rule_scores_removed(self):
        tracker, belief = position('7k/8/8/3q4/8/8/8/K2R4 w - - 0 1')
        with patch.dict(bot.WEIGHTS, pimc_candidates=64, noise=0), \
                patch.object(bot, 'score_move', return_value=0):
            move, note = bot.choose_move(tracker, belief, random.Random(0), 5)
        self.assertEqual(move.uci(), 'd1d5')
        self.assertIn('PIMC=1/1', note)

    def test_possible_king_capture_survives_candidate_cutoff(self):
        # Synthetic root: the arena normally ends before requesting this move.
        tracker, belief = position('3k4/8/8/8/8/8/8/K2R4 w - - 0 1')
        capture = chess.Move.from_uci('d1d8')
        quiet = chess.Move.from_uci('d1d2')
        with patch.dict(bot.WEIGHTS, pimc_candidates=1, noise=0), \
                patch.object(bot, 'score_move', side_effect=lambda b, m, *a, **k: 0.1 if m == quiet else 0):
            move, note = bot.choose_move(tracker, belief, random.Random(0), 5)
        self.assertEqual(move, capture)
        self.assertIn('candidates=2', note)

    def test_opponent_reply_and_recapture_see_a_poisoned_queen(self):
        # White rook can take a queen, but the black rook then takes it back.
        # Compare with the same capture with no defending rook.
        defended = FowBoard('3r3k/8/8/3q4/8/8/8/K2R4 w - - 0 1')
        free = FowBoard('7k/8/8/3q4/8/8/8/K2R4 w - - 0 1')
        move = chess.Move.from_uci('d1d5')
        before = (defended.fen(), list(defended.move_stack))
        search = self.search()
        self.assertLess(search.world_value(defended, move), search.world_value(free, move))
        self.assertEqual(before, (defended.fen(), list(defended.move_stack)))

    def test_quiescence_recaptures_beyond_the_full_reply(self):
        # Black's queen just took a pawn on d5. White can recapture with its rook.
        board = FowBoard('7k/8/8/3q4/8/8/8/K2R4 w - - 0 1')
        search = self.search()
        self.assertLess(search.quiescence(board, 0), 0)
        self.assertGreater(search.quiescence(board, 4), 0)

    def test_king_capture_at_depth_cap_beats_material_and_draw_clock(self):
        board = FowBoard('3k4/8/8/8/8/8/8/K2R4 w - - 100 1')
        self.assertEqual(self.search().quiescence(board, 0), 1)

    def test_quiescence_ep_and_fow_castling(self):
        board = FowBoard('7k/8/8/3pP3/8/8/8/K7 w - d6 0 1')
        search = self.search()
        self.assertIn(chess.Move.from_uci('e5d6'), search.moves(board, captures=True))
        self.assertGreater(search.quiescence(board, 1), search.quiescence(board, 0))
        # FOW permits castling through an attacked square.
        castle = FowBoard('4kr2/8/8/8/8/8/8/4K2R w K - 0 1')
        self.assertIn(chess.Move.from_uci('e1g1'), search.moves(castle))

    def test_deadline_inside_search_restores_board(self):
        board = FowBoard('7k/8/8/3q4/8/8/8/K2R4 w - - 0 1')
        before = (board.fen(), list(board.move_stack))
        search = self.search()
        calls = 0

        def expire_in_reply():
            nonlocal calls
            calls += 1
            if calls == 5:
                raise SearchExpired

        with patch.object(search, 'check_time', side_effect=expire_in_reply):
            with self.assertRaises(SearchExpired):
                search.world_value(board, chess.Move.from_uci('d1d2'))
        self.assertEqual(before, (board.fen(), list(board.move_stack)))

    def test_only_complete_world_rounds_enter_the_value(self):
        search = self.search()
        moves = [chess.Move.from_uci('d2d4'), chess.Move.from_uci('e2e4')]
        with patch.object(search, 'world_value', side_effect=[0.5, -0.5, 1, SearchExpired()]):
            result = search.evaluate(moves, [FowBoard(), FowBoard()], {}, 2)
        self.assertEqual(result.worlds, 1)
        self.assertEqual(result.values, {moves[0]: 0.5, moves[1]: -0.5})
        self.assertTrue(result.expired)

    def test_short_move_budget_returns_legal_without_mutating_belief(self):
        tracker, belief = position(chess.STARTING_FEN)
        belief.particles *= 100
        before = [b.fen() for b in belief.particles]
        started = time.monotonic()
        move, note = bot.choose_move(tracker, belief, random.Random(1), 5, budget=0.005)
        elapsed = time.monotonic() - started
        self.assertIn(move, candidates(tracker.current, tracker.side, tracker.rights)[1])
        # Tolerance covers OS scheduling on the shared machine, not a 0.2s budget.
        self.assertLess(elapsed, 0.2)
        self.assertIn('deadline', note)
        self.assertEqual(before, [b.fen() for b in belief.particles])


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
