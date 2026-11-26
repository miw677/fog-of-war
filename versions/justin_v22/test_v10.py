"""safe_v10 tests: repetition draws as an expected value (task 4.14).

1. DefaultTests: repeat_ev = 1 and repeat_reply = 0.25 by default.
2. SuccessorTests: Repetitions remembers which position followed which.
3. DrawProbabilityTests: a scripted 4-ply cycle (our queen d1-d2-d1, the hidden black king e8-f8-e8):
   our move into a position seen twice counts 1 per world; a move after which the opponent can
   repeat its earlier reply into a position (us to move) seen twice counts `reply` per world;
   worlds that would see a different position count 0; weights, the deadline and reply 0 follow
   probability()'s conventions.
4. EvAdjustmentTests: -repeat_ev x pimc_weight x P x value, only when clearly ahead (material
   lead >= repeat_lead or value >= tanh(repeat_lead / pimc_scale)) and the value is positive;
   never a bonus when worse (view repetitions are almost never real then: Codex 414v, A411/A412);
   tanh(lead / pimc_scale) stands in for a missing value; repeat_ev 0 keeps safe_v9's rule.
5. ChoiceTests: with controlled rule scores and search values, v10 leaves the repeating move when
   the expected-value penalty beats the rule gap, in the fixed and the anytime path; safe_v9 keeps
   it (its rule needs P >= 0.5 and then costs only 0.6). When worse, v10 gives no bonus (safe_v9
   gives 0.2).
6. SafeV9ParityTests: with repeat_ev 0, every decision of the scripted cycle and of self-play
   equals safe_v9 (move, note, RNG states); with the defaults, decisions equal safe_v9 while no
   position has been seen twice.
7. ProtocolTests: stdout only ready/move; the weights line (stderr) shows repeat_ev, repeat_reply.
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
from collections import Counter

from pimc import Result
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
SAFE_V9 = HERE.parent / 'safe_v9'
MODULES = ('referee', 'uniform_random', 'belief', 'pimc', 'anytime', 'leaf', 'repetition',
           'time_manager', 'opponent_model', 'opponent_weights', 'opponent_weights_v4')
OFF = dict(repeat_ev=0.0, repeat_reply=0.0, fog_miss_us_capture=-1.0, fog_miss_them=0.2,
           fog_miss_them_capture=-1.0)
# safe_v11: the v11 fog values back at safe_v9/v10's, the v10 rule on (the "defaults" parity tests)
FOG_V10 = dict(fog_miss_us_capture=-1.0, fog_miss_them=0.2, fog_miss_them_capture=-1.0)
FIXED = dict(deterministic=1)


def load_safe_v9():
    """bots/safe_v9 as a separate set of modules; ours are restored afterwards."""
    saved = {name: sys.modules.get(name) for name in MODULES}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modules = {}
        for name in (*MODULES, 'bot'):
            alias = '_task414_safe_v9_bot' if name == 'bot' else name
            spec = importlib.util.spec_from_file_location(alias, SAFE_V9 / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[alias] = module
            spec.loader.exec_module(module)
            modules[name] = module
        return types.SimpleNamespace(**modules)
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.modules.pop('_task414_safe_v9_bot', None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


V9 = load_safe_v9()

# White Ke1 + queen against a lone black king on e8 that the queen never sees. Our view keys:
# S0 (Qd1, we move), A (Qd2, they move), S1 (Qd2, we move), B (Qd1, they move).
# CYCLE starts in S0, so the opponent's move makes the first threefold (S0 at ply 8): at ply 6,
# Qd2-d1 lets it repeat Kf8-e8 into S0 (seen twice). CYCLE_OWN starts with the queen on d3, so our
# own move makes the first threefold: at ply 8, Qd1-d2 makes A for the third time.
START = '4k3/8/8/8/8/8/8/3QK3 w - - 0 1'
CYCLE = ['d1d2', 'e8f8', 'd2d1', 'f8e8'] * 3
START_OWN = '4k3/8/8/8/8/3Q4/8/4K3 w - - 0 1'
CYCLE_OWN = ['d3d2'] + ['e8f8', 'd2d1', 'f8e8', 'd1d2'] * 3


def cycle_state(plies, module=bot, start=START, script=CYCLE):
    """Tracker and true board after the first `plies` moves of the script (the tracker saw every
    observation, as in a game)."""
    board = FowBoard(start)
    tracker = module.ObservationTracker(chess.WHITE, int(board.clean_castling_rights()))
    tracker.observe(observation(board, chess.WHITE))
    for uci in script[:plies]:
        move = chess.Move.from_uci(uci)
        if board.turn == chess.WHITE:
            tracker.record_move(move)
        board.push(move)
        tracker.observe(observation(board, chess.WHITE))
    return tracker, board


def world_with_king(board, square):
    world = board.copy(stack=False)
    world.remove_piece_at(world.king(chess.BLACK))
    world.set_piece_at(chess.parse_square(square), chess.Piece(chess.KING, chess.BLACK))
    return world


class DefaultTests(unittest.TestCase):
    def test_defaults(self):
        # The shipped defaults are checked here; change this test together with them.
        self.assertEqual(bot.WEIGHTS['repeat_ev'], 0.0)  # safe_v13: back to safe_v9's rule
        self.assertEqual(bot.WEIGHTS['repeat_reply'], 0.25)
        self.assertEqual(bot.WEIGHTS['avoid_repeat'], 1)
        self.assertEqual(bot.WEIGHTS['nosafe_soft'], 40.0)  # safe_v9's rule stays on


class SuccessorTests(unittest.TestCase):
    def test_successors_follow_the_observations(self):
        tracker, _ = cycle_state(4)
        history = tracker.repetitions
        keys = []
        board = FowBoard(START)
        keys.append(repetition.view_key(observation(board, chess.WHITE), chess.WHITE, True, tracker.rights))
        for uci in CYCLE[:4]:
            board.push(chess.Move.from_uci(uci))
            keys.append(repetition.view_key(observation(board, chess.WHITE), chess.WHITE,
                                            board.turn == chess.WHITE, tracker.rights))
        s0, a, s1, b, s0_again = keys
        self.assertEqual(s0, s0_again)
        self.assertEqual(history.counts[s0], 2)
        self.assertEqual(dict(history.successors[s0]), {a: 1})
        self.assertEqual(dict(history.successors[a]), {s1: 1})
        self.assertEqual(dict(history.successors[b]), {s0: 1})
        self.assertEqual(history.last_key, s0)


class DrawProbabilityTests(unittest.TestCase):
    def test_no_twice_seen_position_means_zero(self):
        tracker, board = cycle_state(2)  # S0, A, S1 seen once each
        move = chess.Move.from_uci('d2d1')
        self.assertEqual(tracker.repetitions.draw_probability(move, [board], reply=0.5), 0.0)

    def test_opponent_reply_into_a_twice_seen_position(self):
        # After 6 plies (we are in S1 for the second time): Qd2-d1 makes B (seen once); last time
        # the opponent answered B with Kf8-e8 into S0, which is already seen twice.
        tracker, board = cycle_state(6)
        history = tracker.repetitions
        back, other = chess.Move.from_uci('d2d1'), chess.Move.from_uci('d2d3')
        self.assertEqual(history.probability(back, [board]), 0.0)          # safe_v9 sees nothing
        self.assertEqual(history.draw_probability(back, [board], reply=0.5), 0.5)
        self.assertEqual(history.draw_probability(back, [board], reply=0.8), 0.8)
        self.assertEqual(history.draw_probability(back, [board], reply=0.0), 0.0)
        self.assertEqual(history.draw_probability(other, [board], reply=0.5), 0.0)

    def test_our_move_into_a_twice_seen_position(self):
        # CYCLE_OWN after 8 plies (S0 for the second time): Qd1-d2 makes A for the third time.
        tracker, board = cycle_state(8, start=START_OWN, script=CYCLE_OWN)
        self.assertEqual(max(tracker.repetitions.counts.values()), 2)  # no threefold yet
        history = tracker.repetitions
        move = chess.Move.from_uci('d1d2')
        self.assertEqual(history.probability(move, [board]), 1.0)
        for reply in (0.0, 0.5):
            self.assertEqual(history.draw_probability(move, [board], reply=reply), 1.0)

    def test_worlds_that_see_another_position_count_zero(self):
        # A world with the black king on h5: hidden from d2, seen from d1 after Qd2-d1 (the
        # d1-h5 diagonal), so that world's key differs and it cannot repeat.
        tracker, board = cycle_state(6)
        history = tracker.repetitions
        back = chess.Move.from_uci('d2d1')
        h5 = world_with_king(board, 'h5')
        self.assertEqual(observation(h5, chess.WHITE), observation(board, chess.WHITE))
        self.assertEqual(history.draw_probability(back, [board, h5], reply=0.5), 0.25)
        self.assertAlmostEqual(history.draw_probability(back, [board, h5], weights=[0.75, 0.25],
                                                        reply=0.5), 0.375)
        self.assertEqual(history.draw_probability(back, [h5], reply=0.5), 0.0)

    def test_deadline_gives_no_evidence(self):
        tracker, board = cycle_state(8, start=START_OWN, script=CYCLE_OWN)
        move = chess.Move.from_uci('d1d2')
        self.assertEqual(tracker.repetitions.draw_probability(move, [board], deadline=-1.0, reply=0.5), 0.0)

    def test_reply_zero_equals_probability_on_random_worlds(self):
        rng = random.Random(4140)
        for plies in range(0, 12):
            tracker, board = cycle_state(plies, start=START_OWN, script=CYCLE_OWN)
            if board.turn != chess.WHITE:
                continue
            history = tracker.repetitions
            worlds = [board] + [world_with_king(board, sq) for sq in ('h5', 'a8', 'g8', 'b8', 'h8')
                                if observation(world_with_king(board, sq), chess.WHITE)
                                == observation(board, chess.WHITE)]
            weights = [rng.random() + 0.1 for _ in worlds]
            for move in board.generate_pseudo_legal_moves():
                for w in (None, weights):
                    self.assertAlmostEqual(history.draw_probability(move, worlds, weights=w, reply=0.0),
                                           history.probability(move, worlds, weights=w))


class EvAdjustmentTests(unittest.TestCase):
    def test_formula(self):
        w = dict(bot.WEIGHTS, repeat_ev=1.0, pimc_weight=4.0, pimc_scale=4.0, repeat_lead=2.0)
        self.assertAlmostEqual(repetition.ev_adjustment(1 / 3, 14, 0.9, w), -4.0 * (1 / 3) * 0.9)
        self.assertAlmostEqual(repetition.ev_adjustment(0.5, 2, None, w), -4.0 * 0.5 * math.tanh(0.5))
        self.assertEqual(repetition.ev_adjustment(0.0, 9, 0.9, w), 0.0)
        self.assertAlmostEqual(repetition.ev_adjustment(0.5, 9, 0.9, dict(w, repeat_ev=0.5)), -0.9)
        self.assertEqual(repetition.ev_adjustment(0.5, 9, 0.9, dict(w, repeat_ev=0.0)), 0.0)

    def test_only_when_clearly_ahead(self):
        w = dict(bot.WEIGHTS, repeat_ev=1.0, pimc_weight=4.0, pimc_scale=4.0, repeat_lead=2.0)
        gate = math.tanh(0.5)
        self.assertEqual(repetition.ev_adjustment(0.5, -3, -0.4, w), 0.0)       # worse: no bonus
        self.assertEqual(repetition.ev_adjustment(0.5, -3, None, w), 0.0)
        self.assertEqual(repetition.ev_adjustment(1.0, 0, 0.3, w), 0.0)         # even
        self.assertEqual(repetition.ev_adjustment(1.0, 1, None, w), 0.0)
        self.assertEqual(repetition.ev_adjustment(1.0, 3, -0.2, w), 0.0)        # material up, value down
        self.assertAlmostEqual(repetition.ev_adjustment(1.0, 0, gate, w), -4.0 * gate)  # value gate
        self.assertAlmostEqual(repetition.ev_adjustment(1.0, 2, 0.1, w), -0.4)  # lead gate, value 0.1

    def test_dispatch(self):
        with patch.dict(bot.WEIGHTS, repeat_ev=0.0):
            for p, lead, value in ((0.33, 14, 0.99), (0.6, 14, 0.99), (0.6, -5, -0.8), (0.6, 0, None)):
                self.assertEqual(bot.repeat_adjustment(p, lead, value),
                                 repetition.adjustment(p, lead, value, bot.WEIGHTS))
        with patch.dict(bot.WEIGHTS, repeat_ev=1.0):
            self.assertAlmostEqual(bot.repeat_adjustment(0.33, 14, 0.99), -4.0 * 0.33 * 0.99)


class ChoiceTests(unittest.TestCase):
    """CYCLE at ply 6 (S1, second time): Qd2-d1 lets the opponent repeat into S0 (seen twice),
    P(draw) = 0.5 with one world. CYCLE_OWN at ply 8: Qd1-d2 itself repeats A, P = 1."""
    QUIET = dict(noise=0.0, pimc_margin=0.0, pimc_choices=1)

    def run_choice(self, module, plies, rules, values, anytime_path=False, own=False, bare=False,
                   worlds_done=1, rule_only=False, **on):
        tracker, board = (cycle_state(plies, module, START_OWN, CYCLE_OWN) if own
                          else cycle_state(plies, module))
        belief = module.BeliefTracker(chess.WHITE, rng=random.Random(0))
        belief.particles = [board.copy(stack=False)]
        belief.weights = [1.0]
        if bare:  # the belief's ledger: every black piece but the king was captured (lead +9)
            belief.captured = Counter({chess.PAWN: 8, chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 2,
                                       chess.QUEEN: 1})
        rule = lambda b, move, *args, **kwargs: rules.get(move.uci(), -3.0)  # noqa: E731

        def fake_evaluate(search, moves, worlds, risks, risk_worlds):
            got = {m: values.get(m.uci(), 0.5) for m in moves} if worlds_done else {}
            return Result(got, risks, worlds=worlds_done, risk_worlds=risk_worlds)

        def fake_anytime(search, moves, extra, worlds, risks, risk_worlds):
            return fake_evaluate(search, list(moves) + list(extra), worlds, risks, risk_worlds), \
                list(moves) + list(extra)

        # safe_v13 ships repeat_ev 0 (safe_v9's rule); these tests are about the EV rule (1)
        settings = {**FIXED, 'repeat_ev': 1.0, **self.QUIET, **on}
        if anytime_path:
            settings['deterministic'] = 0
        with patch.dict(module.WEIGHTS, settings), patch.object(module, 'score_move', rule), \
                patch.object(module.Search, 'evaluate', lambda search, *a: fake_evaluate(search, *a)), \
                patch.object(module.anytime, 'evaluate', fake_anytime), patch('time.monotonic', return_value=100.0):
            if rule_only:
                move, note = module.choose_rule_move(tracker, belief, random.Random(0), 5, 150.0)
            else:
                move, note = module.choose_move(tracker, belief, random.Random(0), 5, 150.0)
        return move.uci(), note

    def test_reply_draw_is_avoided_by_v10_only(self):
        rules = {'d2d1': 1.0, 'd2d3': 0.5}
        values = {'d2d1': 0.9, 'd2d3': 0.9}
        for anytime_path in (False, True):
            ours = self.run_choice(bot, 6, rules, values, anytime_path)
            theirs = self.run_choice(V9.bot, 6, rules, values, anytime_path)
            self.assertEqual(theirs[0], 'd2d1', f'anytime={anytime_path}')
            self.assertEqual(ours[0], 'd2d3', f'anytime={anytime_path}')
            # d2d3: 0.5 + 4 x 0.9 (no repetition); d2d1 would be 1.0 + 3.6 - 4 x 0.25 x 0.9 = 3.7
            self.assertAlmostEqual(float(ours[1].split('score=')[1].split()[0]), round(0.5 + 3.6, 2))
        # without the reply term v10 sees no draw after Qd2-d1 either
        self.assertEqual(self.run_choice(bot, 6, rules, values, repeat_reply=0.0)[0], 'd2d1')

    def test_own_third_repetition(self):
        values = {'d1d2': 0.9, 'd1d3': 0.9}
        # gap 0.5: safe_v9's 0.6 is enough; gap 1.0: only the expected value (4 x 1 x 0.9) is
        for gap, v9_move in ((0.5, 'd1d3'), (1.0, 'd1d2')):
            rules = {'d1d2': 0.5 + gap, 'd1d3': 0.5}
            self.assertEqual(self.run_choice(V9.bot, 8, rules, values, own=True)[0], v9_move, f'gap {gap}')
            self.assertEqual(self.run_choice(bot, 8, rules, values, own=True)[0], 'd1d3', f'gap {gap}')

    def test_no_bonus_when_worse(self):
        # value -0.6 (and the belief's material ledger far behind): safe_v9 adds its 0.2 bonus to
        # the repeating d1d2 (P = 1 >= 0.5) and plays it; v10 adds nothing and plays d1d3
        rules = {'d1d2': 1.4, 'd1d3': 1.5}
        values = {'d1d2': -0.6, 'd1d3': -0.6}
        self.assertEqual(self.run_choice(V9.bot, 8, rules, values, own=True)[0], 'd1d2')
        self.assertEqual(self.run_choice(bot, 8, rules, values, own=True)[0], 'd1d3')
        self.assertEqual(self.run_choice(bot, 8, rules, values, own=True, repeat_ev=0.0)[0], 'd1d2')


    def test_rule_only_path_uses_the_material_lead(self):
        # No search value: the ledger lead stands in. With the belief's ledger at a bare king
        # (lead +9 >= 2) the repeating d1d2 costs 4 x 1 x tanh(9/4) = 3.9 > the rule gap 1.0;
        # safe_v9 charges 0.6 and keeps it. With the full enemy army in the ledger (lead -30)
        # v10 does nothing.
        rules = {'d1d2': 1.5, 'd1d3': 0.5}
        self.assertEqual(self.run_choice(bot, 8, rules, {}, own=True, bare=True, rule_only=True)[0], 'd1d3')
        self.assertEqual(self.run_choice(V9.bot, 8, rules, {}, own=True, bare=True, rule_only=True)[0], 'd1d2')
        self.assertEqual(self.run_choice(bot, 8, rules, {}, own=True, rule_only=True)[0], 'd1d2')

    def test_no_completed_world_uses_the_material_lead(self):
        # The search finished no world: no values, so the ledger lead decides the gate.
        rules = {'d1d2': 1.5, 'd1d3': 0.5}
        for anytime_path in (False, True):
            ours = self.run_choice(bot, 8, rules, {}, anytime_path, own=True, bare=True, worlds_done=0)
            self.assertEqual(ours[0], 'd1d3', f'anytime={anytime_path}')
            self.assertIn('PIMC=0/', ours[1])
            self.assertEqual(self.run_choice(bot, 8, rules, {}, anytime_path, own=True, worlds_done=0)[0],
                             'd1d2', f'anytime={anytime_path}')


class SafeV9ParityTests(unittest.TestCase):
    LIMITS = dict(pimc_max_worlds=6, pimc_max_candidates=10, pimc_depth=2)

    def scripted_cycle_decisions(self, module, on):
        """Every white decision along CYCLE_OWN (the script, not the bot, moves), time frozen."""
        out = []
        board = FowBoard(START_OWN)
        with patch.dict(module.WEIGHTS, {**self.LIMITS, **on}), patch('time.monotonic', return_value=100.0):
            tracker = module.ObservationTracker(chess.WHITE, int(board.clean_castling_rights()))
            belief = module.BeliefTracker(chess.WHITE, max_particles=40, rng=random.Random(5))
            rng = random.Random(6)
            failures = 0
            view = observation(board, chess.WHITE)
            tracker.observe(view)
            _, failures = module.update_belief(belief, view, 180.0, failures)
            for uci in CYCLE_OWN:
                move = chess.Move.from_uci(uci)
                if board.turn == chess.WHITE:
                    twice = any(c >= 2 for c in tracker.repetitions.counts.values())
                    chosen, note = module.choose_move(tracker, belief, rng, len(out), 180.0)
                    out.append((chosen.uci(), note, twice))
                    tracker.record_move(move)
                    belief.record_our_move(move)
                board.push(move)
                view = observation(board, chess.WHITE)
                tracker.observe(view)
                _, failures = module.update_belief(belief, view, 180.0, failures)
        return out, rng.getstate(), belief.rng.getstate()

    def test_scripted_cycle_off_equals_safe_v9(self):
        ours = self.scripted_cycle_decisions(bot, OFF)
        theirs = self.scripted_cycle_decisions(V9.bot, {})
        self.assertEqual(ours, theirs)
        self.assertTrue(any(twice for _, _, twice in ours[0]))  # the repetition code did run

    def test_scripted_cycle_defaults_equal_safe_v9_until_a_repeat(self):
        ours, _, _ = self.scripted_cycle_decisions(bot, FOG_V10)
        theirs, _, _ = self.scripted_cycle_decisions(V9.bot, {})
        for mine, other in zip(ours, theirs):
            if mine[2]:
                break
            self.assertEqual(mine, other)

    def self_play(self, module, side, seed, on, plies=120):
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
                twice = any(c >= 2 for c in tracker.repetitions.counts.values())
                with patch.dict(module.WEIGHTS, on):
                    move, note = module.choose_move(tracker, belief, rng, my_moves, 180.0)
                if move is None:
                    break
                played.append((move.uci(), note, twice))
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

    def test_self_play_off_equals_safe_v9(self):
        with patch.dict(bot.WEIGHTS, self.LIMITS), patch.dict(V9.bot.WEIGHTS, self.LIMITS), \
                patch('time.monotonic', return_value=100.0):
            decisions = 0
            for side, seed in ((chess.WHITE, 61), (chess.BLACK, 62), (chess.WHITE, 63), (chess.BLACK, 64)):
                ours = self.self_play(bot, side, seed, OFF)
                theirs = self.self_play(V9.bot, side, seed, {})
                self.assertEqual(ours, theirs, f'side {side} seed {seed}')
                decisions += len(ours[0])
            self.assertGreater(decisions, 40)

    def test_self_play_defaults_equal_safe_v9_until_a_repeat(self):
        with patch.dict(bot.WEIGHTS, self.LIMITS), patch.dict(V9.bot.WEIGHTS, self.LIMITS), \
                patch('time.monotonic', return_value=100.0):
            compared = 0
            for side, seed in ((chess.WHITE, 71), (chess.BLACK, 72), (chess.WHITE, 73), (chess.BLACK, 74)):
                ours = self.self_play(bot, side, seed, FOG_V10)[0]
                theirs = self.self_play(V9.bot, side, seed, {})[0]
                for mine, other in zip(ours, theirs):
                    if mine[2]:
                        break
                    self.assertEqual(mine, other)
                    compared += 1
            self.assertGreater(compared, 20)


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
        self.assertIn('nosafe_soft=40 nosafe_kingpen=0 repeat_ev=0 repeat_reply=0.25', result.stderr)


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
