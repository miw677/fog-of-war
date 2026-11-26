"""Tests for the two search fixes from the safe_v3 review (q_evasions, rel_eval)."""
import math
import unittest
from unittest.mock import patch

import chess

import bot
from pimc import Search
from referee import FowBoard

# White (us): Kg1, pawns f2 g2 h2, knight h4. Black: Kc6, rook a8.
# After a quiet move, ...Ra1 attacks our king and every escape square is
# covered or blocked (a back-rank "mate": the rook captures the king next).
# After h2-h3 the king can escape to h2.
BACK_RANK = 'r7/8/2k5/8/7N/8/5PPP/6K1 w - - 0 1'


class EvasionTests(unittest.TestCase):
    def value(self, move, **flags):
        with patch.dict(bot.WEIGHTS, flags):
            search = Search(float('inf'), bot.WEIGHTS, bot.VALUES)
            return search.world_value(FowBoard(BACK_RANK), chess.Move.from_uci(move))

    def test_back_rank_mate_is_seen_with_evasions(self):
        self.assertEqual(self.value('h4f5', q_evasions=2, rel_eval=1), -1.0)
        self.assertGreater(self.value('h2h3', q_evasions=2, rel_eval=1), -0.5)

    def test_v3_stand_pat_misses_it(self):
        # The old search stands pat after ...Ra1 and scores the quiet move as even.
        self.assertGreater(self.value('h4f5', q_evasions=0, rel_eval=0), -0.5)
        self.assertGreater(self.value('h4f5', q_evasions=0, rel_eval=1), -0.5)

    def test_evasion_budget_zero_means_old_behaviour(self):
        with patch.dict(bot.WEIGHTS, q_evasions=0, rel_eval=0):
            search = Search(float('inf'), bot.WEIGHTS, bot.VALUES)
            board = FowBoard(BACK_RANK)
            board.push(chess.Move.from_uci('h4f5'))
            board.push(chess.Move.from_uci('a8a1'))
            self.assertEqual(search.quiescence(board, 4), search.material(board))


class RelativeEvalTests(unittest.TestCase):
    def test_change_since_root_keeps_resolution_when_far_ahead(self):
        ahead9 = FowBoard('4k3/8/8/8/8/8/8/Q3K3 w - - 0 1')    # +9 for White
        ahead6 = FowBoard('4k3/8/8/8/8/8/P7/R3K3 w - - 0 1')   # +6 for White
        with patch.dict(bot.WEIGHTS, rel_eval=1, eval_v2=0):
            search = Search(float('inf'), bot.WEIGHTS, bot.VALUES)
            absolute_gap = search.material(ahead9) - search.material(ahead6)  # no root yet
            search.root = (chess.WHITE, search.balance(ahead9))
            relative_gap = search.material(ahead9) - search.material(ahead6)
        self.assertLess(absolute_gap, 0.1)
        self.assertGreater(relative_gap, 0.4)
        self.assertAlmostEqual(relative_gap, 0.9 * math.tanh(3 / bot.WEIGHTS['pimc_scale']))

    def test_sign_follows_side_to_move(self):
        board = FowBoard('4k3/8/8/8/8/8/P7/R3K3 b - - 0 1')       # Black to move
        with patch.dict(bot.WEIGHTS, rel_eval=1, eval_v2=0):
            search = Search(float('inf'), bot.WEIGHTS, bot.VALUES)
            search.root = (chess.WHITE, 9.0)
            # White went from +9 to +6: good for Black, the side to move.
            self.assertAlmostEqual(search.material(board),
                                   0.9 * math.tanh(3 / bot.WEIGHTS['pimc_scale']))

    def test_king_loss_stays_below_any_material_value(self):
        with patch.dict(bot.WEIGHTS, q_evasions=2, rel_eval=1):
            search = Search(float('inf'), bot.WEIGHTS, bot.VALUES)
            search.root = (chess.WHITE, 30.0)
            worst_material = search.material(FowBoard('4k3/8/8/8/8/8/8/4K3 w - - 0 1'))
        self.assertGreater(worst_material, -1.0)


class RankingTests(unittest.TestCase):
    """A tiny budget must still give a FULLY ranked rule move unless the clock is nearly gone."""

    def setUp(self):
        import random
        from test_pimc import position
        self.random = random
        self.tracker, self.belief = position(chess.STARTING_FEN)
        self.belief.particles *= 50

    def test_full_ranking_with_normal_clock(self):
        move, note = bot.choose_move(self.tracker, self.belief, self.random.Random(1), 5,
                                     remaining=180.0, budget=0.0)
        legal = int(note.split('legal=')[1].split()[0])
        ranked = int(note.split('ranked=')[1].split()[0])
        self.assertEqual(ranked, legal)

    def test_ranking_may_stop_early_on_a_critical_clock(self):
        move, note = bot.choose_move(self.tracker, self.belief, self.random.Random(1), 5,
                                     remaining=bot.WEIGHTS['rank_min_clock'] - 1, budget=0.0)
        ranked = int(note.split('ranked=')[1].split()[0])
        self.assertGreaterEqual(ranked, 1)
        self.assertLess(ranked, int(note.split('legal=')[1].split()[0]))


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
