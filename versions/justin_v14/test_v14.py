"""safe_v14 tests: the repetition rule takes the expected result from the material ledger.

1. DefaultTests: repeat_ev 0.5, repeat_outcome 1, repeat_reply 0.25.
2. OutcomeAdjustmentTests: -repeat_ev x pimc_weight x P x tanh(lead / pimc_scale) when the ledger lead
   >= repeat_lead (Codex 418v: a high relative search value alone does not count as ahead); never a
   bonus; P 0 or repeat_ev 0 -> 0; the move's PIMC value does not scale the penalty.
3. DispatchTests: repeat_outcome 1 -> outcome_adjustment, 0 -> safe_v10's ev_adjustment, repeat_ev 0
   -> safe_v9's threshold rule.
4. ChoiceTests (the A414 bug; also the rule-only path and a search with no completed world): CYCLE_OWN at ply 8 (Qd1-d2 itself makes the third repetition, P 1),
   the ledger at a bare king (lead +9) and REALISTIC search values (about 0: with rel_eval=1 a quiet
   move changes no material). safe_v10's rule charges nothing and repeats; safe_v9's 0.6 avoids a
   0.5 gap only; safe_v14 charges 0.5 x 4 x tanh(9/4) = 1.96 and avoids gaps up to that.
5. SafeV13ParityTests: with repeat_ev 0, deterministic self-play equals safe_v13.
6. ProtocolTests: the weights line shows repeat_ev=0.5 and repeat_outcome=1; log prefix [safe_v14].
"""
import importlib.util
import math
import random
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
import repetition
import test_v10
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
SAFE_V13 = HERE.parent / 'safe_v13'
MODULES = ('referee', 'uniform_random', 'belief', 'pimc', 'anytime', 'leaf', 'repetition',
           'time_manager', 'opponent_model', 'opponent_weights', 'opponent_weights_v4', 'workers')


def load_safe_v13():
    saved = {name: sys.modules.get(name) for name in MODULES}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modules = {}
        for name in (*MODULES, 'bot'):
            alias = '_task417_safe_v13_bot' if name == 'bot' else name
            spec = importlib.util.spec_from_file_location(alias, SAFE_V13 / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[alias] = module
            spec.loader.exec_module(module)
            modules[name] = module
        return types.SimpleNamespace(**modules)
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.modules.pop('_task417_safe_v13_bot', None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


V13 = load_safe_v13()
W = dict(bot.WEIGHTS, repeat_ev=0.5, pimc_weight=4.0, pimc_scale=4.0, repeat_lead=2.0)


class DefaultTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(bot.WEIGHTS['repeat_ev'], 0.5)
        self.assertEqual(bot.WEIGHTS['repeat_outcome'], 1)
        self.assertEqual(bot.WEIGHTS['repeat_reply'], 0.25)
        self.assertEqual(bot.WEIGHTS['workers'], 2)


class OutcomeAdjustmentTests(unittest.TestCase):
    def test_formula(self):
        for probability, lead in ((1.0, 9), (0.79, 11), (0.3, 2), (0.5, 5.5)):
            expected = -0.5 * 4.0 * probability * math.tanh(lead / 4.0)
            for value in (None, 0.0, 0.01, -0.2, 0.9):  # the PIMC value does not scale it
                self.assertAlmostEqual(repetition.outcome_adjustment(probability, lead, value, W),
                                       expected)

    def test_game_8_size(self):
        # A414 game 8: 11 ahead, P 0.79, search value 0.008: safe_v10 charged 0.026, v9 0.6
        self.assertLess(repetition.outcome_adjustment(0.79, 11, 0.008, W), -1.5)

    def test_gate(self):
        self.assertEqual(repetition.outcome_adjustment(1.0, 1.9, 0.3, W), 0.0)
        self.assertEqual(repetition.outcome_adjustment(1.0, 1.9, None, W), 0.0)
        self.assertLess(repetition.outcome_adjustment(1.0, 2.0, None, W), 0.0)
        # Codex 418v: a high (relative) search value alone does not open the gate
        for lead, value in ((-10, 0.5), (1.9, 0.9), (0, 0.99)):
            self.assertEqual(repetition.outcome_adjustment(1.0, lead, value, W), 0.0)
        for lead in (-30, -3, 0, 1):  # behind or even: never a bonus
            self.assertEqual(repetition.outcome_adjustment(1.0, lead, -0.8, W), 0.0)

    def test_off(self):
        self.assertEqual(repetition.outcome_adjustment(0.0, 9, 0.0, W), 0.0)
        self.assertEqual(repetition.outcome_adjustment(1.0, 9, 0.0, dict(W, repeat_ev=0.0)), 0.0)


class DispatchTests(unittest.TestCase):
    def test_dispatch(self):
        args = (0.8, 6, 0.01)
        with patch.dict(bot.WEIGHTS, repeat_ev=0.5, repeat_outcome=1):
            self.assertAlmostEqual(bot.repeat_adjustment(*args),
                                   repetition.outcome_adjustment(*args, bot.WEIGHTS))
        with patch.dict(bot.WEIGHTS, repeat_ev=1.0, repeat_outcome=0):
            self.assertAlmostEqual(bot.repeat_adjustment(*args),
                                   repetition.ev_adjustment(*args, bot.WEIGHTS))
        with patch.dict(bot.WEIGHTS, repeat_ev=0.0, repeat_outcome=1):
            self.assertEqual(bot.repeat_adjustment(*args),
                             repetition.adjustment(*args, bot.WEIGHTS))


class ChoiceTests(unittest.TestCase):
    run_choice = staticmethod(lambda *a, **k: test_v10.ChoiceTests.run_choice(test_v10.ChoiceTests, *a, **k))
    V14 = dict(repeat_ev=0.5, repeat_outcome=1)
    V10_RULE = dict(repeat_ev=1.0, repeat_outcome=0)
    V9_RULE = dict(repeat_ev=0.0)

    def test_realistic_values_far_ahead(self):
        values = {'d1d2': 0.0, 'd1d3': 0.0}
        for gap, v9_move in ((0.5, 'd1d3'), (1.0, 'd1d2'), (1.9, 'd1d2')):
            rules = {'d1d2': 0.5 + gap, 'd1d3': 0.5}
            run = lambda on: self.run_choice(bot, 8, rules, values, own=True, bare=True, **on)[0]  # noqa
            self.assertEqual(run(self.V10_RULE), 'd1d2', f'gap {gap}')  # the A414 bug
            self.assertEqual(run(self.V9_RULE), v9_move, f'gap {gap}')
            self.assertEqual(run(self.V14), 'd1d3', f'gap {gap}')
        # a gap above 0.5 x 4 x tanh(9/4) = 1.96: the repetition is played
        rules = {'d1d2': 0.5 + 2.1, 'd1d3': 0.5}
        self.assertEqual(self.run_choice(bot, 8, rules, values, own=True, bare=True, **self.V14)[0], 'd1d2')

    def test_no_penalty_when_not_ahead(self):
        values = {'d1d2': 0.0, 'd1d3': 0.0}
        rules = {'d1d2': 0.6, 'd1d3': 0.5}  # ledger: full enemy army (lead -30)
        self.assertEqual(self.run_choice(bot, 8, rules, values, own=True, **self.V14)[0], 'd1d2')

    def test_no_completed_world(self):
        # Codex 418v: the search ran but finished no world (no values): the ledger lead decides,
        # and the penalty is applied once
        rules = {'d1d2': 1.5, 'd1d3': 0.5}
        for anytime_path in (False, True):
            move, note = self.run_choice(bot, 8, rules, {}, anytime_path, own=True, bare=True,
                                         worlds_done=0, **self.V14)
            self.assertEqual(move, 'd1d3', f'anytime={anytime_path}')
            self.assertIn('PIMC=0/', note)
            # d1d3 keeps its rule score 0.5; d1d2 would be 1.5 - 0.5 x 4 x 1 x tanh(9/4) = -0.46
            self.assertAlmostEqual(float(note.split('score=')[1].split()[0]), 0.5)
            self.assertEqual(self.run_choice(bot, 8, rules, {}, anytime_path, own=True, worlds_done=0,
                                             **self.V14)[0], 'd1d2', f'anytime={anytime_path}')

    def test_rule_only_path(self):
        rules = {'d1d2': 1.5, 'd1d3': 0.5}
        self.assertEqual(self.run_choice(bot, 8, rules, {}, own=True, bare=True, rule_only=True,
                                         **self.V14)[0], 'd1d3')


class SafeV13ParityTests(unittest.TestCase):
    def self_play(self, module, side, seed, on, plies=80):
        board = FowBoard()
        tracker = module.ObservationTracker(side)
        belief = module.BeliefTracker(side, max_particles=40, rng=random.Random(seed))
        rng = random.Random(seed + 1000)
        other = random.Random(seed + 2000)
        played, failures, my_moves = [], 0, 0
        limits = dict(pimc_worlds=10, pimc_depth=3, deterministic=1, **on)
        with patch.dict(module.WEIGHTS, limits), patch('time.monotonic', return_value=100.0):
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
                king = board.king(not board.turn)
                if king is not None and board.is_attacked_by(board.turn, king):
                    break
        return played, rng.getstate(), belief.rng.getstate()

    def test_repeat_ev_zero_equals_safe_v13(self):
        for side, seed in ((chess.WHITE, 91), (chess.BLACK, 92)):
            ours = self.self_play(bot, side, seed, {'repeat_ev': 0.0})
            theirs = self.self_play(V13.bot, side, seed, {})
            self.assertEqual(ours, theirs, f'side {side} seed {seed}')


class ProtocolTests(unittest.TestCase):
    def test_weights_line(self):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], 'ready')
        self.assertEqual(len(result.stdout.splitlines()), 2)
        self.assertIn('[safe_v14] weights: queen_grab=2', result.stderr)
        self.assertIn('repeat_ev=0.5 repeat_reply=0.25', result.stderr)
        self.assertIn('workers=2 repeat_outcome=1', result.stderr)


if __name__ == '__main__':
    unittest.main()
