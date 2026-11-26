"""Task 4.6: clock safety, complete rounds, repetition and optional hypotheses."""
import importlib.util
import math
import random
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import anytime
import bot
from belief import BeliefTracker, START_MATERIAL
from leaf import balance, king_exposure
from pimc import Search, SearchExpired
from referee import FowBoard, observation
from repetition import Repetitions, adjustment, ledger_lead, view_key, world_key
from time_manager import deterministic, move_budget

V3_FLAGS = dict(clock_manage=0, pimc_anytime=0, avoid_repeat=0,
                belief_stratify=0, belief_more_particles=0, eval_v2=0,
                q_evasions=0, rel_eval=0, deterministic=0,
                opp_model=0, fog_checks=0,  # safe_v5/v6 switches: not part of v3
                back_rank=0, rim_knight=0, queen_grab=0, grab_rook=0, grab_minor=0)  # safe_v7 switches


def reference_v3():
    """Isolate every v3 dependency; do not write caches in the reference folder."""
    folder = Path(__file__).resolve().parents[1] / 'safe_v3'
    names = ('referee', 'uniform_random', 'belief', 'pimc')
    saved = {name: sys.modules.get(name) for name in names}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        for name in (*names, '_task46_reference'):
            filename = 'bot' if name == '_task46_reference' else name
            spec = importlib.util.spec_from_file_location(name, folder / (filename + '.py'))
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.modules.pop('_task46_reference', None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class ClockTests(unittest.TestCase):
    def test_never_above_max_or_clock(self):
        for remaining in (0, 0.01, 1, 10, 29, 30, 180, 1000, 1e6):
            for increment in (0, 2, 10):
                value = move_budget(remaining, increment, bot.WEIGHTS)
                self.assertGreaterEqual(value, 0)
                self.assertLessEqual(value, bot.WEIGHTS['time_max_move'])
                self.assertLessEqual(value, remaining / 2)

    def test_fast_mode_and_increment(self):
        self.assertEqual(move_budget(29, 2, bot.WEIGHTS), 0.4)
        self.assertEqual(move_budget(15, 2, bot.WEIGHTS), 0.4)
        self.assertAlmostEqual(move_budget(180, 2, bot.WEIGHTS), 3.05)
        self.assertAlmostEqual(move_budget(180, 0, bot.WEIGHTS), 1.55)

    def test_150_move_arena_clock_even_with_extra_overhead(self):
        remaining = 180.0
        for _ in range(150):
            budget = move_budget(remaining, 2.0, bot.WEIGHTS)
            remaining -= budget + 0.05  # Uncharged dispatch/rounding allowance.
            self.assertGreater(remaining, bot.WEIGHTS['time_reserve'])
            remaining += 2.0
        self.assertGreater(remaining, 90)

    def test_benchmark_caps_disable_new_clock_and_widening(self):
        with patch.dict(bot.WEIGHTS, {name: 1e12 for name in
                ('pimc_seconds', 'pimc_turn_seconds', 'pimc_clock_fraction', 'pimc_belief_seconds')}):
            self.assertTrue(deterministic(bot.WEIGHTS))
            board = FowBoard('7k/8/8/8/8/8/8/K2R4 w - - 0 1')
            tracker = bot.ObservationTracker(chess.WHITE, 0)
            tracker.observe(observation(board, chess.WHITE))
            belief = bot.BeliefTracker(chess.WHITE)
            belief.particles = [board.copy(stack=False) for _ in range(40)]
            with patch.object(Search, 'evaluate', wraps=Search(float('inf'), bot.WEIGHTS,
                                                               bot.VALUES).evaluate) as fixed, \
                    patch.object(anytime, 'evaluate', side_effect=AssertionError('widening in bench')):
                move, note = bot.choose_move(tracker, belief, random.Random(0), 5, budget=1e12)
            self.assertIsNotNone(move)
            self.assertEqual(len(fixed.call_args.args[1]), 24)
            self.assertLessEqual(len(fixed.call_args.args[0]), 8)
            self.assertNotIn('expired=1', note)

    def test_belief_rescue_cannot_extend_whole_turn_deadline(self):
        tracker = BeliefTracker(chess.WHITE, rng=random.Random(0))
        tracker.ply = 19
        deadline = time.monotonic() - 1
        tracker.observe(observation(FowBoard(), chess.WHITE), deadline=deadline,
                        hard_deadline=deadline)
        self.assertEqual(tracker._rescue(deadline), deadline)
        self.assertEqual(tracker.particles, [])
        self.assertEqual(tracker.ply, 20)


class AnytimeTests(unittest.TestCase):
    def search(self):
        weights = dict(bot.WEIGHTS, pimc_expand_rounds=1, pimc_expand_seconds=0)
        return Search(float('inf'), weights, bot.VALUES)

    def test_expansion_catches_up_and_uses_identical_worlds(self):
        search = self.search()
        a, b = chess.Move.from_uci('d2d4'), chess.Move.from_uci('e2e4')
        worlds = [FowBoard(), FowBoard()]
        with patch.object(search, 'world_value', side_effect=[0.5, -0.5, 1.0, 0.0]):
            result, moves = anytime.evaluate(search, [a], [b], worlds, {}, 2)
        self.assertEqual(moves, [a, b])
        self.assertEqual(result.worlds, 2)
        self.assertAlmostEqual(result.values[a], 0.9 * 0.75 + 0.1 * 0.5)
        self.assertAlmostEqual(result.values[b], 0.9 * -0.25 + 0.1 * -0.5)

    def test_incomplete_expansion_keeps_old_complete_rounds(self):
        search = self.search()
        a, b, c = [chess.Move.from_uci(uci) for uci in ('d2d4', 'e2e4', 'g1f3')]
        with patch.object(search, 'world_value', side_effect=[0.5, 1.0, SearchExpired()]):
            result, moves = anytime.evaluate(search, [a], [b, c], [FowBoard()] * 2, {}, 2)
        self.assertEqual(moves, [a])
        self.assertEqual(result.values, {a: 0.5})
        self.assertEqual(result.worlds, 1)
        self.assertTrue(result.expired)

    def test_partial_wider_round_is_discarded(self):
        search = self.search()
        a, b = chess.Move.from_uci('d2d4'), chess.Move.from_uci('e2e4')
        with patch.object(search, 'world_value', side_effect=[0.5, -0.5, 1.0, SearchExpired()]):
            result, moves = anytime.evaluate(search, [a], [b], [FowBoard()] * 2, {}, 2)
        self.assertEqual(moves, [a, b])
        self.assertEqual(result.worlds, 1)
        self.assertEqual(result.values, {a: 0.5, b: -0.5})
        self.assertTrue(result.expired)


class RepetitionTests(unittest.TestCase):
    def test_sign_only_when_clearly_ahead_or_behind(self):
        for lead in (-1.99, 0, 1.99):
            self.assertEqual(adjustment(1, lead, None, bot.WEIGHTS), 0)
        self.assertLess(adjustment(1, 2, None, bot.WEIGHTS), 0)
        self.assertGreater(adjustment(1, -2, None, bot.WEIGHTS), 0)
        self.assertLess(adjustment(1, 0, math.tanh(2 / 4), bot.WEIGHTS), 0)
        self.assertGreater(adjustment(1, 0, -math.tanh(2 / 4), bot.WEIGHTS), 0)
        below = bot.WEIGHTS['repeat_probability'] - 0.01
        self.assertEqual(adjustment(below, 5, None, bot.WEIGHTS), 0)
        with patch.dict(bot.WEIGHTS, avoid_repeat=0):
            self.assertEqual(adjustment(1, 5, 1, bot.WEIGHTS), 0)

    def test_detects_third_occurrence_after_our_move(self):
        board = FowBoard('6nk/8/8/8/8/8/8/KN6 w - - 0 1')
        history = Repetitions(chess.WHITE)
        loop = 'b1c3 g8f6 c3b1 f6g8'.split()
        # The first two Nc3 positions occur after plies 1 and 5.
        history.observe(observation(board, chess.WHITE), board.turn, 0)
        for uci in loop:
            board.push_uci(uci)
            history.observe(observation(board, chess.WHITE), board.turn, 0)
        move = chess.Move.from_uci('b1c3')
        self.assertEqual(history.probability(move, [board]), 0)
        for uci in loop:
            board.push_uci(uci)
            history.observe(observation(board, chess.WHITE), board.turn, 0)
        self.assertEqual(history.probability(move, [board]), 1)
        after = board.copy(stack=False)
        after.push(move)
        self.assertEqual(world_key(after, chess.WHITE),
                         view_key(observation(after, chess.WHITE), chess.WHITE, after.turn, 0))
        self.assertEqual(history.probability(move, [board], deadline=0), 0)

    def test_turn_rights_and_visible_enemy_are_part_of_key(self):
        board = FowBoard()
        view = observation(board, chess.WHITE)
        key = view_key(view, chess.WHITE, chess.WHITE, chess.BB_A1 | chess.BB_H1)
        self.assertNotEqual(key, view_key(view, chess.WHITE, chess.BLACK, chess.BB_A1 | chess.BB_H1))
        self.assertNotEqual(key, view_key(view, chess.WHITE, chess.WHITE, 0))
        changed = list(view)
        changed[chess.E4] = 'q'
        self.assertNotEqual(key, view_key(changed, chess.WHITE, chess.WHITE, chess.BB_A1 | chess.BB_H1))

    def test_exported_tracker_records_every_ply_for_bench(self):
        tracker = bot.ObservationTracker(chess.WHITE)
        board = FowBoard()
        tracker.observe(observation(board, chess.WHITE))
        move = chess.Move.from_uci('g1f3')
        tracker.record_move(move)
        board.push(move)
        tracker.observe(observation(board, chess.WHITE))
        self.assertEqual(sum(tracker.repetitions.counts.values()), 2)
        self.assertEqual(tracker.repetitions.counts[world_key(board, chess.WHITE)], 1)

    def test_ledger_uses_captures_promotions_and_our_visible_material(self):
        board = FowBoard()
        belief = BeliefTracker(chess.WHITE)
        self.assertEqual(ledger_lead(board, belief, bot.VALUES), 0)
        belief.captured[chess.QUEEN] = 1
        self.assertEqual(ledger_lead(board, belief, bot.VALUES), 9)
        belief.promoted[chess.QUEEN] = 1
        self.assertEqual(ledger_lead(board, belief, bot.VALUES), 1)


class DiversityAndEvalTests(unittest.TestCase):
    def worlds(self):
        common = FowBoard('3q3k/8/8/8/8/8/8/K7 w - - 0 1')
        rare = FowBoard('7k/8/2q5/8/8/8/8/K7 w - - 0 1')
        return [common.copy(stack=False) for _ in range(100)] + [rare]

    def test_rare_queen_survives_capping_and_sampling(self):
        belief = BeliefTracker(chess.WHITE, max_particles=10, rng=random.Random(0), stratify=True)
        belief._keep(self.worlds())
        self.assertEqual(len(belief.particles), 10)
        self.assertEqual(len(belief.reserve), 91)
        self.assertTrue(any(b.piece_type_at(chess.C6) == chess.QUEEN for b in belief.particles))
        for _ in range(10):
            sample = belief.sample(2)
            self.assertEqual({int(b.queens) for b in sample}, {chess.BB_D8, chess.BB_C6})

    def test_rare_rook_square_survives_with_same_queen(self):
        worlds = self.worlds()[:100]
        for board in worlds:
            board.set_piece_at(chess.A8, chess.Piece(chess.ROOK, chess.BLACK))
        rare = worlds[0].copy(stack=False)
        rare.remove_piece_at(chess.A8)
        rare.set_piece_at(chess.H6, chess.Piece(chess.ROOK, chess.BLACK))
        belief = BeliefTracker(chess.WHITE, max_particles=2, rng=random.Random(0), stratify=True)
        belief._keep(worlds + [rare])
        self.assertEqual({int(b.rooks) for b in belief.particles}, {chess.BB_A8, chess.BB_H6})

    def test_eval_material_and_color_signs(self):
        board = FowBoard('7k/8/8/8/8/8/4P3/K7 w - - 0 1')
        white = balance(board, bot.VALUES, bot.WEIGHTS)
        self.assertGreater(white, 0)
        board.turn = chess.BLACK
        self.assertAlmostEqual(balance(board, bot.VALUES, bot.WEIGHTS), -white)
        self.assertAlmostEqual(balance(board.mirror(), bot.VALUES, bot.WEIGHTS), -white)

    def test_advancement_central_knight_and_king_shelter(self):
        weights = dict(bot.WEIGHTS, eval_king_exposure=0)
        early = FowBoard('7k/8/8/8/8/8/4P3/K7 w - - 0 1')
        advanced = FowBoard('7k/8/8/4P3/8/8/8/K7 w - - 0 1')
        self.assertGreater(balance(advanced, bot.VALUES, weights), balance(early, bot.VALUES, weights))
        rim = FowBoard('7k/8/8/8/8/8/8/KN6 w - - 0 1')
        center = FowBoard('7k/8/8/8/3N4/8/8/K7 w - - 0 1')
        self.assertGreater(balance(center, bot.VALUES, weights), balance(rim, bot.VALUES, weights))
        bare = FowBoard('7k/8/8/8/8/8/8/6K1 w - - 0 1')
        shield = FowBoard('7k/8/8/8/8/8/5PPP/6K1 w - - 0 1')
        self.assertLess(king_exposure(shield, chess.WHITE), king_exposure(bare, chess.WHITE))

    def test_eval_hook_is_off_by_default_and_bounded(self):
        board = FowBoard('7k/8/8/8/3N4/8/8/K7 w - - 0 1')
        search = Search(float('inf'), bot.WEIGHTS, bot.VALUES)
        self.assertEqual(search.material(board), math.tanh(3 / 4))
        with patch.dict(bot.WEIGHTS, eval_v2=1):
            self.assertAlmostEqual(search.material(board),
                                   math.tanh(balance(board, bot.VALUES, bot.WEIGHTS) / 4))
            self.assertLess(abs(search.material(board)), 1)


class CompatibilityTests(unittest.TestCase):
    def test_flags_off_is_exact_v3_including_rng_and_belief(self):
        reference = reference_v3()
        fens = (chess.STARTING_FEN, '4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1',
                '4k3/8/8/b7/8/8/8/4K2R w - - 0 1')
        # Freeze the shared clock so both implementations complete all worlds.
        with patch.dict(bot.WEIGHTS, V3_FLAGS), patch('time.monotonic', return_value=100.0):
            for seed in range(3):
                for fen in fens:
                    for remaining in (180.0, 15.0):
                        for populated in (True, False):
                            board = FowBoard(fen)
                            view = observation(board, board.turn)
                            a = bot.ObservationTracker(board.turn, int(board.clean_castling_rights()))
                            b = reference.ObservationTracker(board.turn, int(board.clean_castling_rights()))
                            a.observe(view)
                            b.observe(view)
                            ba = bot.BeliefTracker(board.turn, rng=random.Random(seed))
                            bb = reference.BeliefTracker(board.turn, rng=random.Random(seed))
                            ba.particles = [board.copy(stack=False) for _ in range(60)] if populated else []
                            bb.particles = [board.copy(stack=False) for _ in range(60)] if populated else []
                            ra, rb = random.Random(seed), random.Random(seed)
                            my_moves = 0 if fen == chess.STARTING_FEN else 5
                            self.assertEqual(bot.choose_move(a, ba, ra, my_moves, remaining),
                                             reference.choose_move(b, bb, rb, my_moves, remaining))
                            self.assertEqual(ra.getstate(), rb.getstate())
                            self.assertEqual(ba.rng.getstate(), bb.rng.getstate())
            # Replay both colors to test the unchanged off-path belief and ledger.
            for side in chess.COLORS:
                ba = bot.BeliefTracker(side, max_particles=7, rng=random.Random(2))
                bb = reference.BeliefTracker(side, max_particles=7, rng=random.Random(2))
                board = FowBoard()
                for uci in (None, 'g1f3', 'g8f6', 'f3g1', 'f6g8'):
                    if uci is not None:
                        move = chess.Move.from_uci(uci)
                        if board.turn == side:
                            ba.record_our_move(move)
                            bb.record_our_move(move)
                        board.push(move)
                    view = observation(board, side)
                    ba, fa = bot.update_belief(ba, view, 180.0, 0)
                    bb, fb = reference.update_belief(bb, view, 180.0, 0)
                    self.assertEqual(fa, fb)
                    self.assertEqual([b.fen() for b in ba.particles], [b.fen() for b in bb.particles])
                    self.assertEqual([b.fen() for b in ba.reserve], [b.fen() for b in bb.reserve])
                    self.assertEqual(ba.captured, bb.captured)
                    self.assertEqual(ba.rng.getstate(), bb.rng.getstate())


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
