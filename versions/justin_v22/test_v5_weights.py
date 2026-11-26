"""Task 4.9 part B: the weighted belief and its plumbing (safe_v5).

Run in bots/safe_v5:  python3 -m unittest test_v5_weights -v

The tests use stub move models defined here, so they do not need opponent_model.py.
The safe_v4 comparisons import bots/safe_v4 read-only (no bytecode written there).
"""
import contextlib
import importlib.util
import io
import json
import math
import random
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import anytime
import bot
from belief import BeliefTracker, ViewMasks, board_key
from pimc import Search, SearchExpired, repeated as pimc_repeated
from referee import FowBoard, observation
from repetition import Repetitions

HERE = Path(__file__).resolve().parent
SAFE_V4 = HERE.parent / 'safe_v4'
REPLAYS = HERE.parents[1] / 'matches' / 'safe_v4_vs_safe_v2_task48f_final_cap04'
V4_MODULES = ('referee', 'uniform_random', 'belief', 'pimc', 'anytime', 'leaf', 'repetition',
              'time_manager')


def load_safe_v4():
    """bots/safe_v4 as a separate set of modules; ours are restored afterwards."""
    saved = {name: sys.modules.get(name) for name in V4_MODULES}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modules = {}
        for name in (*V4_MODULES, 'bot'):
            alias = '_task49_safe_v4_bot' if name == 'bot' else name
            spec = importlib.util.spec_from_file_location(alias, SAFE_V4 / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[alias] = module
            spec.loader.exec_module(module)
            modules[name] = module
        return types.SimpleNamespace(**modules)
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.modules.pop('_task49_safe_v4_bot', None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


V4 = load_safe_v4()


# ---------- stub move models: model(board) -> [(move, probability)] over all pseudo-legal moves ----------

def softmax_stub(score, calls=None):
    def model(board):
        if calls is not None:
            calls.append(board.fen())
        moves = list(board.generate_pseudo_legal_moves())
        raw = [math.exp(score(board, move)) for move in moves]
        total = sum(raw)
        return [(move, value / total) for move, value in zip(moves, raw)]
    return model


def capture_score(board, move):
    return 2.0 if board.is_capture(move) else 0.0


def attack_score(board, move):
    """The mover's pieces attack the other king after the move (a check, possibly hidden)."""
    king = board.king(not board.turn)
    child = board.copy(stack=False)
    child.push(move)
    return 3.0 if king is not None and child.is_attacked_by(board.turn, king) else 0.0


UNIFORM = softmax_stub(lambda board, move: 0.0)
CAPTURES = softmax_stub(capture_score)
ATTACKS = softmax_stub(attack_score)


# ---------- helpers ----------

def replay(name):
    path = REPLAYS / name
    if not path.exists():
        raise unittest.SkipTest(f'{path} is missing')
    return json.loads(path.read_text())


def feed(tracker, game, side, last_ply=None):
    """Yield (ply, frame) after feeding each observation like the bot gets it."""
    key = 'white' if side == chess.WHITE else 'black'
    for ply, frame in enumerate(game['frames'][:-1]):  # the arena never sends the final frame
        if last_ply is not None and ply > last_ply:
            return
        if ply > 0 and (chess.WHITE if (ply - 1) % 2 == 0 else chess.BLACK) == side:
            tracker.record_our_move(chess.Move.from_uci(frame['move']))
        tracker.observe(frame[key])
        yield ply, frame


def state(board):
    return board.fen(en_passant='fen'), board.castling_rights


def weighted_tracker(model, side=chess.WHITE, **kwargs):
    kwargs.setdefault('rng', random.Random(0))
    return BeliefTracker(side, move_model=model, **kwargs)


def assert_normalized(test, tracker):
    test.assertEqual(len(tracker.weights), len(tracker.particles))
    test.assertEqual(len(tracker.reserve_weights), len(tracker.reserve))
    if tracker.particles:
        test.assertAlmostEqual(sum(tracker.weights), 1.0, delta=1e-9)
        test.assertTrue(all(weight > 0 for weight in tracker.weights))
    test.assertTrue(all(weight >= 0 for weight in tracker.reserve_weights))


def reference_update(tracker, parents, weights, view, model):
    """Brute force: every parent, every pseudo-legal move, no shortcuts, no deadline.
    A child that reaches the fifty-move limit would have ended the game: no weight."""
    masks = ViewMasks(view)
    mass = {}
    for parent, weight in zip(parents, weights):
        probabilities = dict(model(parent))
        total = sum(probabilities.values())
        for move in parent.generate_pseudo_legal_moves():
            child = parent.copy(stack=False)
            child.push(move)
            if child.halfmove_clock >= 100 or not tracker._consistent(child, masks, check_clock=False):
                continue
            key = board_key(child)
            mass[key] = mass.get(key, 0.0) + weight * probabilities[move] / total
    total = sum(mass.values())
    return {key: value / total for key, value in mass.items()}


def queen_check_position():
    """We are white (Ka1, nothing else). Black (Kh8, Qd8) moves somewhere inside our fog."""
    parent = FowBoard('3q3k/8/8/8/8/8/8/K7 b - - 0 1')
    truth = parent.copy(stack=False)
    truth.push(chess.Move.from_uci('d8d4'))  # the queen attacks a1 along the long diagonal
    return parent, truth


def one_step(model, parents, weights, view, side=chess.WHITE, **kwargs):
    """Put parents in a tracker as if the opponent is to move, then observe view."""
    tracker = weighted_tracker(model, side, **kwargs)
    tracker.ply = 1 if side == chess.WHITE else 0  # the next view follows the opponent's move
    tracker.particles, tracker.weights = list(parents), list(weights)
    tracker.observe(view)
    return tracker


def attacked_share(tracker):
    king_side = tracker.side
    return sum(weight for board, weight in zip(tracker.particles, tracker.weights)
               if board.is_attacked_by(not king_side, board.king(king_side)))


# ---------- (1) no model = safe_v4, particle by particle ----------

class SafeV4ParityTests(unittest.TestCase):
    def track_both(self, name, side, cap, keep_reserve=False, seed=3):
        game = replay(name)
        ours = BeliefTracker(side, max_particles=cap, rng=random.Random(seed), keep_reserve=keep_reserve)
        theirs = V4.belief.BeliefTracker(side, max_particles=cap, rng=random.Random(seed),
                                         keep_reserve=keep_reserve)
        key = 'white' if side == chess.WHITE else 'black'
        for ply, frame in enumerate(game['frames'][:-1]):
            if ply > 0 and (chess.WHITE if (ply - 1) % 2 == 0 else chess.BLACK) == side:
                move = chess.Move.from_uci(frame['move'])
                ours.record_our_move(move)
                theirs.record_our_move(move)
            ours.observe(frame[key])
            theirs.observe(frame[key])
            where = f'{name} {key} ply {ply}'
            self.assertEqual([state(b) for b in ours.particles], [state(b) for b in theirs.particles], where)
            self.assertEqual([state(b) for b in ours.reserve], [state(b) for b in theirs.reserve], where)
            self.assertEqual(ours.rng.getstate(), theirs.rng.getstate(), where)
            self.assertEqual((ours.consistent_count, ours.depletions, ours.repairs, ours.regenerations,
                              ours.captured, ours.promoted, ours.our_rights),
                             (theirs.consistent_count, theirs.depletions, theirs.repairs,
                              theirs.regenerations, theirs.captured, theirs.promoted, theirs.our_rights),
                             where)
            if ours.particles:
                self.assertEqual(set(ours.weights), {1.0 / len(ours.particles)}, where)
                self.assertEqual(ours.square_probabilities(), theirs.square_probabilities(), where)
            # The bot's samplers must use the RNG exactly like safe_v4's sample().
            self.assertEqual([state(b) for b in ours.sample(16)], [state(b) for b in theirs.sample(16)])
            pairs = ours.sample_weighted(24)
            self.assertEqual([state(b) for b, _ in pairs], [state(b) for b in theirs.sample(24)])
            self.assertEqual(ours.rng.getstate(), theirs.rng.getstate(), where)
        return ours

    def test_identical_particles_on_replays_with_small_cap(self):
        rescued = 0
        for name in ('game_0000.json', 'game_0001.json', 'game_0002.json'):
            for side in chess.COLORS:
                rescued += self.track_both(name, side, cap=24).depletions
        self.assertGreater(rescued, 0)  # the repair / rebuild paths were exercised too

    def test_identical_particles_with_the_bot_cap_and_keep_reserve(self):
        self.track_both('game_0002.json', chess.BLACK, cap=300)
        self.track_both('game_0001.json', chess.WHITE, cap=24, keep_reserve=True)

    def test_bot_tracker_without_model_is_v4(self):
        with patch.dict(bot.WEIGHTS, opp_model=0):
            self.assertIsNone(bot.BeliefTracker(chess.WHITE).move_model)
        stub = bot.BeliefTracker(chess.WHITE, move_model=UNIFORM)
        self.assertIs(stub.move_model, UNIFORM)


# ---------- (2) weights stay a distribution; the update matches a brute-force reference ----------

class WeightedUpdateTests(unittest.TestCase):
    def test_weights_sum_to_one_after_every_observe(self):
        for name, side, keep_reserve in (('game_0000.json', chess.WHITE, False),
                                         ('game_0001.json', chess.BLACK, False),
                                         ('game_0002.json', chess.BLACK, True)):
            tracker = weighted_tracker(CAPTURES, side, max_particles=40, keep_reserve=keep_reserve)
            for ply, _ in feed(tracker, replay(name), side):
                assert_normalized(self, tracker)
                self.assertIsNotNone(tracker.move_model, f'{name} ply {ply}')
                occupied, kings = tracker.square_probabilities()
                self.assertAlmostEqual(sum(kings), 1.0, delta=1e-9)
                for k in (4, 256):
                    pairs = tracker.sample_weighted(k)
                    self.assertAlmostEqual(sum(w for _, w in pairs), 1.0, delta=1e-9)

    def test_update_equals_brute_force_reference(self):
        game = replay('game_0000.json')
        for side in chess.COLORS:
            tracker = weighted_tracker(ATTACKS, side, max_particles=30)
            key = 'white' if side == chess.WHITE else 'black'
            checked = 0
            frames = game['frames'][:-1]
            for ply, frame in enumerate(frames):
                if ply > 0 and (chess.WHITE if (ply - 1) % 2 == 0 else chess.BLACK) == side:
                    tracker.record_our_move(chess.Move.from_uci(frame['move']))
                opponent_moved = ply > 0 and (chess.WHITE if (ply - 1) % 2 == 0 else chess.BLACK) != side
                if opponent_moved and tracker.particles and ply % 6 < 2:
                    parents, weights = list(tracker.particles), list(tracker.weights)
                    expected = reference_update(tracker, parents, weights, frame[key], ATTACKS)
                    found, mass = tracker._after_opponent_move_weighted(
                        parents, weights, ViewMasks(frame[key]), None)
                    total = sum(mass)
                    got = {board_key(board): value / total for board, value in zip(found, mass)}
                    self.assertEqual(set(got), set(expected), f'ply {ply}')
                    for board_id, value in expected.items():
                        self.assertAlmostEqual(got[board_id], value, delta=1e-12)
                    checked += 1
                tracker.observe(frame[key])
            self.assertGreater(checked, 3)

    def test_children_keep_the_parent_weight_after_our_move(self):
        board = FowBoard('3q3k/8/8/8/8/8/8/K7 w - - 0 1')
        other = FowBoard('7k/8/8/8/8/8/8/K2q4 w - - 0 1')  # the queen attacks our first rank
        tracker = weighted_tracker(UNIFORM)
        tracker.ply = 0  # the next view follows our move (ply 1)
        tracker.particles, tracker.weights = [board, other], [0.7, 0.3]
        move = chess.Move.from_uci('a1a2')
        tracker.view = observation(board, chess.WHITE)
        tracker.record_our_move(move)
        truth = board.copy(stack=False)
        truth.push(move)
        tracker.observe(observation(truth, chess.WHITE))
        weights = {state(b)[0].split()[0]: w for b, w in zip(tracker.particles, tracker.weights)}
        self.assertAlmostEqual(weights['3q3k/8/8/8/8/8/K7/8'], 0.7)
        self.assertAlmostEqual(weights['7k/8/8/8/8/8/K7/3q4'], 0.3)

    def test_same_board_from_two_parents_adds_weights(self):
        # Our e4 pawn was taken. Parent A had the knight on f6, parent B on d6: the same child.
        view_board = FowBoard('7k/8/8/8/4n3/8/8/K7 w - - 0 2')
        a = FowBoard('7k/8/5n2/8/4P3/8/8/K7 b - - 0 1')
        b = FowBoard('7k/8/3n4/8/4P3/8/8/K7 b - - 0 1')
        view = observation(view_board, chess.WHITE)
        tracker = one_step(CAPTURES, [a, b], [0.75, 0.25], view)
        expected = reference_update(tracker, [a, b], [0.75, 0.25], view, CAPTURES)
        self.assertEqual(len(tracker.particles), 1)
        self.assertEqual(set(expected), {board_key(tracker.particles[0])})
        self.assertAlmostEqual(tracker.weights[0], 1.0)

    def test_fifty_move_paths_keep_the_board_but_add_no_weight(self):
        # X: g6-g5 (count back to 0). Y: Nd1-e3 gives the SAME board with count 100, which would
        # have ended the game. The board stays (lowest count, as in safe_v4) with X's weight only.
        x = FowBoard('7k/8/6p1/8/8/4n3/8/K7 b - - 99 120')
        y = FowBoard('7k/8/8/6p1/8/8/8/K2n4 b - - 99 120')
        truth = x.copy(stack=False)
        truth.push(chess.Move.from_uci('g6g5'))
        tracker = one_step(UNIFORM, [x, y], [0.25, 0.75], observation(truth, chess.WHITE))
        weight = {board_key(p): w for p, w in zip(tracker.particles, tracker.weights)}
        other = y.copy(stack=False)
        other.push(chess.Move.from_uci('g5g4'))
        self.assertEqual(set(weight), {board_key(truth), board_key(other)})
        self.assertTrue(all(p.halfmove_clock == 0 for p in tracker.particles))
        x_share, y_share = 0.25 / 12, 0.75 / 8  # each parent: uniform over its 12 or 8 moves
        self.assertAlmostEqual(weight[board_key(truth)], x_share / (x_share + y_share))
        assert_normalized(self, tracker)


# ---------- (3) a model that favors attacks on our king moves weight to those worlds ----------

class ModelEffectTests(unittest.TestCase):
    def test_hidden_check_gets_more_weight_than_a_quiet_move(self):
        # Captures of OUR pieces are always visible, so a capture child and a quiet child can
        # never explain the same view. The case that matters is a hidden attack on our king.
        parent, truth = queen_check_position()
        view = observation(truth, chess.WHITE)
        attacks = one_step(ATTACKS, [parent], [1.0], view)
        uniform = one_step(UNIFORM, [parent], [1.0], view)
        safe_v4 = one_step(None, [parent], [1.0], view)
        weight = {state(b)[0].split()[0]: w for b, w in zip(attacks.particles, attacks.weights)}
        self.assertGreater(weight['7k/8/8/8/3q4/8/8/K7'], 10 * weight['7k/3q4/8/8/8/8/8/K7'])
        self.assertEqual(len(attacks.particles), len(safe_v4.particles))
        share = attacked_share(attacks)
        self.assertGreater(share, 0.7)
        self.assertAlmostEqual(attacked_share(uniform), attacked_share(safe_v4))
        self.assertLess(attacked_share(uniform), 0.3)
        # PIMC: the risk of a king step is the weight of the worlds where it walks into the queen.
        steps = [chess.Move.from_uci('a1a2'), chess.Move.from_uci('a1b1')]
        for tracker in (attacks, uniform):
            worlds = tracker.sample_weighted(256)
            risks, completed = Search(float('inf'), bot.WEIGHTS, bot.VALUES).risks(
                steps, worlds, chess.WHITE)
            self.assertEqual(completed, len(worlds))
            for step in steps:
                expected = 0.0
                for board, weight in worlds:
                    after = board.copy(stack=False)
                    after.push(step)
                    expected += weight * after.is_attacked_by(chess.BLACK, after.king(chess.WHITE))
                self.assertAlmostEqual(risks[step], expected)
            if tracker is attacks:
                heavy = risks
        self.assertGreater(heavy[steps[0]], risks[steps[0]] + 0.1)

    def test_zero_probability_children_are_dropped(self):
        parent, truth = queen_check_position()
        never_checks = softmax_stub(lambda board, move: -math.inf if attack_score(board, move) else 0.0)
        tracker = one_step(never_checks, [parent], [1.0], observation(truth, chess.WHITE))
        self.assertTrue(tracker.particles)
        self.assertEqual(attacked_share(tracker), 0.0)
        self.assertTrue(all(weight > 0 for weight in tracker.weights))
        assert_normalized(self, tracker)

    def test_capture_favoring_model_weights_follow_pi(self):
        # Parent A can take our pawn with a knight or a queen, parent B only with the knight.
        a = FowBoard('4q2k/8/5n2/8/4P3/8/8/K7 b - - 0 1')
        b = FowBoard('7k/8/5n2/8/4P3/8/8/K7 b - - 0 1')
        after = a.copy(stack=False)
        after.push(chess.Move.from_uci('f6e4'))
        view = observation(after, chess.WHITE)
        tracker = one_step(CAPTURES, [a, b], [0.5, 0.5], view)
        expected = reference_update(tracker, [a, b], [0.5, 0.5], view, CAPTURES)
        got = {board_key(p): w for p, w in zip(tracker.particles, tracker.weights)}
        self.assertEqual(set(got), set(expected))
        for key, value in expected.items():
            self.assertAlmostEqual(got[key], value, delta=1e-12)


# ---------- (4) samplers and _keep ----------

def knight_boards(count):
    """count different boards (we are white): a black knight on a different square in each."""
    boards = []
    for square in range(count):
        board = FowBoard('7k/8/8/8/8/8/8/K7 w - - 0 1')
        board.set_piece_at(16 + square, chess.Piece(chess.KNIGHT, chess.BLACK))
        boards.append(board)
    return boards


class SamplingTests(unittest.TestCase):
    def boards(self, count):
        return knight_boards(count)

    def tracker(self, weights, seed=0):
        tracker = weighted_tracker(UNIFORM, rng=random.Random(seed))
        tracker.particles = self.boards(len(weights))
        total = sum(weights)
        tracker.weights = [w / total for w in weights]
        return tracker

    def assert_systematic_counts(self, tracker, boards, k, where=''):
        """k draws; every particle appears floor or ceil of k x its weight times."""
        self.assertEqual(len(boards), k, where)
        index = {id(b): i for i, b in enumerate(tracker.particles)}
        counts = [0] * len(tracker.particles)
        for board in boards:
            counts[index[id(board)]] += 1
        for count, weight in zip(counts, tracker.weights):
            self.assertIn(count, (math.floor(k * weight + 1e-9), math.ceil(k * weight - 1e-9)), where)

    def test_weighted_draws_also_when_there_are_at_most_k_particles(self):
        weights = [1, 5, 2, 5, 3]
        for seed in range(20):
            tracker = self.tracker(weights, seed)
            pairs = tracker.sample_weighted(8)
            self.assertEqual({w for _, w in pairs}, {1 / 8})  # one draw each, repeats allowed
            self.assert_systematic_counts(tracker, [b for b, _ in pairs], 8, f'seed {seed}')

    def test_draws_are_shuffled_so_every_prefix_is_fair(self):
        # Review finding: heaviest-first worlds made a search cut drop the light tail.
        weights = [0.4] + [0.6 / 39] * 39
        first_heavy = 0
        prefix = [0.0, 0.0]  # draws of the heavy board / all draws in the first 3
        for seed in range(400):
            tracker = self.tracker(weights, seed)
            pairs = tracker.sample_weighted(10)
            self.assertAlmostEqual(sum(w for _, w in pairs), 1.0)
            self.assert_systematic_counts(tracker, [b for b, _ in pairs], 10, f'seed {seed}')
            first_heavy += pairs[0][0] is tracker.particles[0]
            prefix[0] += sum(b is tracker.particles[0] for b, _ in pairs[:3])
            prefix[1] += 3
        self.assertAlmostEqual(first_heavy / 400, 0.4, delta=0.08)  # not always first
        self.assertAlmostEqual(prefix[0] / prefix[1], 0.4, delta=0.05)

    def test_systematic_resampling_is_unbiased(self):
        weights = [0.31, 0.02, 0.17, 0.005, 0.25, 0.095, 0.1, 0.05]
        totals = [0.0] * len(weights)
        rounds = 4000
        tracker = self.tracker(weights, seed=7)
        index = {id(b): i for i, b in enumerate(tracker.particles)}
        for _ in range(rounds):
            for board, weight in tracker.sample_weighted(5):
                totals[index[id(board)]] += weight / rounds
        for got, want in zip(totals, weights):
            self.assertAlmostEqual(got, want, delta=0.01)

    def test_rule_sample_draws_proportional_to_weight(self):
        tracker = self.tracker([0.9, 0.05, 0.05], seed=1)
        draws = tracker.sample(2000)
        self.assertEqual(len(draws), 2000)
        share = sum(b is tracker.particles[0] for b in draws) / len(draws)
        self.assertAlmostEqual(share, 0.9, delta=0.03)

    def test_rule_sample_is_systematic_with_few_particles(self):
        # Review finding: multinomial draws (rng.choices) added noise to the rule scores even
        # with fewer particles than draws; systematic draws give every particle floor or ceil.
        for seed in range(30):
            tracker = self.tracker([0.5, 0.3, 0.15, 0.05], seed)
            self.assert_systematic_counts(tracker, tracker.sample(48), 48, f'seed {seed}')
            tracker = self.tracker([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9], seed)
            self.assert_systematic_counts(tracker, tracker.sample(16), 16, f'seed {seed}')
        self.assertEqual(self.tracker([0.5, 0.3, 0.2]).sample(0), [])

    def test_sampler_errors_fall_back_to_the_safe_v4_sampler(self):
        # Review finding: an error in the weighted sampling escaped choose_move.
        for method in ('sample', 'sample_weighted'):
            tracker = self.tracker([0.5, 0.3, 0.15, 0.05], seed=3)
            tracker.reserve, tracker.reserve_weights = self.boards(2), [0.1, 0.1]
            stderr = io.StringIO()
            with patch.object(tracker, '_systematic', side_effect=RuntimeError('injected')), \
                    contextlib.redirect_stderr(stderr):
                first = getattr(tracker, method)(3)
                again = getattr(tracker, method)(3)
            boards = [b for b, _ in first] if method == 'sample_weighted' else first
            self.assertEqual(len(boards), 3, method)
            self.assertEqual(len({id(b) for b in boards}), 3, method)  # safe_v4: distinct boards
            self.assertEqual(len(again), 3, method)
            self.assertIsNone(tracker.move_model, method)
            self.assertEqual(tracker.model_failures, 1, method)
            self.assertEqual(tracker.weights, [0.25] * 4, method)
            self.assertEqual(len(tracker.reserve_weights), 2, method)
            self.assertEqual(len(stderr.getvalue().splitlines()), 1, stderr.getvalue())
            self.assertIn('weighted sampling failed', stderr.getvalue())

    def test_keep_reserve_merge_counts_every_board_once(self):
        # Review finding: after resampling, the particles' weights (count / slots) already stand
        # for the whole posterior; the merge must use the exact shares, or the reserve counts twice.
        rng = random.Random(1)
        raw = [rng.random() ** 6 for _ in range(200)]  # skewed: a few heavy boards, many light
        truth = [x / sum(raw) for x in raw]
        for seed in range(30):
            tracker = weighted_tracker(UNIFORM, rng=random.Random(seed), max_particles=60,
                                       keep_reserve=True)
            boards = list(range(200))  # stand-ins: only identity matters for the merge
            tracker._keep(boards, list(raw))
            self.assertLess(len(tracker.particles), 200)
            self.assertTrue(tracker.reserve)
            tracker.ply = 1  # the next view follows our (white) move
            with patch.object(tracker, '_after_our_move_weighted',
                              side_effect=lambda parents, weights, masks, move: (parents, weights)):
                parents, weights = tracker._weighted_step(None, None, None, None, None)
            self.assertEqual(sorted(parents), boards)  # particles and reserve: disjoint, complete
            total = sum(weights)
            self.assertAlmostEqual(total, 1.0, delta=1e-9)
            for board, weight in zip(parents, weights):
                self.assertAlmostEqual(weight / total, truth[board], delta=1e-12, msg=f'seed {seed}')

    def test_equal_weights_use_the_safe_v4_sampler(self):
        boards = self.boards(30)
        ours = weighted_tracker(UNIFORM, rng=random.Random(5))
        theirs = V4.belief.BeliefTracker(chess.WHITE, rng=random.Random(5))
        ours.particles, theirs.particles = list(boards), list(boards)
        ours.weights = [1 / 30] * 30
        pairs = ours.sample_weighted(10)
        self.assertEqual([b for b, _ in pairs], theirs.sample(10))
        self.assertEqual({w for _, w in pairs}, {0.1})
        self.assertEqual(ours.rng.getstate(), theirs.rng.getstate())
        self.assertEqual(ours.sample(12), theirs.sample(12))

    def test_keep_resamples_and_reserve_holds_the_heaviest_leftovers(self):
        tracker = weighted_tracker(UNIFORM, rng=random.Random(2), max_particles=10)
        boards = self.boards(40)
        mass = [8.0, 4.0] + [1.0] * 38  # total 50
        tracker._keep(boards, mass)
        self.assertEqual(tracker.consistent_count, 40)
        self.assertLessEqual(len(tracker.particles), 10)
        assert_normalized(self, tracker)
        counts = dict(zip(map(id, tracker.particles), (round(w * 10) for w in tracker.weights)))
        self.assertIn(counts[id(boards[0])], (1, 2))  # 8/50 x 10 = 1.6
        self.assertIn(counts.get(id(boards[1]), 0), (0, 1))  # 4/50 x 10 = 0.8
        self.assertTrue(all(abs(w * 10 - round(w * 10)) < 1e-9 for w in tracker.weights))
        kept = {id(b) for b in tracker.particles}
        self.assertFalse(kept & {id(b) for b in tracker.reserve})
        self.assertEqual(len(tracker.particles) + len(tracker.reserve), 40)
        self.assertEqual(tracker.reserve_weights, sorted(tracker.reserve_weights, reverse=True))
        for board, weight in zip(tracker.reserve, tracker.reserve_weights):
            self.assertAlmostEqual(weight, mass[boards.index(board)] / 50)
        self.assertIs(tracker.templates, tracker.particles)

    def test_out_of_step_weights_fall_back_to_equal(self):
        tracker = weighted_tracker(UNIFORM)
        tracker.particles = self.boards(4)
        self.assertEqual(tracker._weights(), [0.25] * 4)
        tracker.particles = []
        tracker.weights = [1.0]
        self.assertEqual(tracker._weights(), [])
        self.assertEqual(tracker.sample_weighted(5), [])
        self.assertEqual(tracker.sample(5), [])


# ---------- (5) weighted PIMC ----------

class WeightedSearchTests(unittest.TestCase):
    KING_STEP, KING_SIDE = chess.Move.from_uci('e1e2'), chess.Move.from_uci('e1d1')

    def worlds(self):
        risky = FowBoard('7k/8/8/8/8/8/r7/4K3 w - - 0 1')  # Ke2 walks into the a2 rook
        safe = FowBoard('7k/r7/8/8/8/8/8/4K3 w - - 0 1')
        return risky, safe

    def search(self):
        return Search(float('inf'), bot.WEIGHTS, bot.VALUES)

    def test_weighted_risk_on_two_worlds(self):
        risky, safe = self.worlds()
        moves = [self.KING_STEP, self.KING_SIDE]
        risks, done = self.search().risks(moves, [(risky, 0.9), (safe, 0.1)], chess.WHITE)
        self.assertEqual(done, 2)
        self.assertAlmostEqual(risks[self.KING_STEP], 0.9)
        self.assertEqual(risks[self.KING_SIDE], 0.0)
        risks, _ = self.search().risks(moves, [(risky, 0.1), (safe, 0.9)], chess.WHITE)
        self.assertAlmostEqual(risks[self.KING_STEP], 0.1)
        risks, _ = self.search().risks(moves, [risky, safe], chess.WHITE)
        self.assertEqual(risks[self.KING_STEP], 0.5)

    def test_risk_uses_only_completed_worlds(self):
        risky, safe = self.worlds()
        search = self.search()
        calls = []

        def tick():
            calls.append(1)
            if len(calls) > 3:  # world 1 (1 + 2 moves) completes, world 2 does not
                raise SearchExpired

        with patch.object(search, 'check_time', side_effect=tick):
            risks, done = search.risks([self.KING_STEP, self.KING_SIDE],
                                       [(safe, 0.9), (risky, 0.1)], chess.WHITE)
        self.assertEqual(done, 1)
        self.assertEqual(risks[self.KING_STEP], 0.0)

    def test_weighted_mean_and_plain_minimum(self):
        risky, safe = self.worlds()
        a, b = self.KING_SIDE, chess.Move.from_uci('e1f1')
        values = [0.5, -0.5, -1.0, 1.0]  # world 1: a, b; world 2: a, b
        search = self.search()
        with patch.object(search, 'world_value', side_effect=values):
            result = search.evaluate([a, b], [(risky, 0.9), (safe, 0.1)], {}, 2)
        mean = bot.WEIGHTS['pimc_mean']
        self.assertAlmostEqual(result.values[a], mean * (0.45 - 0.1) + (1 - mean) * -1.0)
        self.assertAlmostEqual(result.values[b], mean * (-0.45 + 0.1) + (1 - mean) * -0.5)
        self.assertAlmostEqual(result.mass, 1.0)
        weights = dict(bot.WEIGHTS, pimc_expand_rounds=1, pimc_expand_seconds=0)
        wide = Search(float('inf'), weights, bot.VALUES)
        with patch.object(wide, 'world_value', side_effect=[0.5, -0.5, -1.0, 1.0]):
            result, moves = anytime.evaluate(wide, [a], [b], [(risky, 0.9), (safe, 0.1)], {}, 2)
        self.assertEqual(moves, [a, b])
        self.assertAlmostEqual(result.values[a], mean * (0.45 - 0.1) + (1 - mean) * -1.0)
        self.assertAlmostEqual(result.values[b], mean * (-0.45 + 0.1) + (1 - mean) * -0.5)

    def test_partial_round_mass(self):
        risky, safe = self.worlds()
        a = self.KING_SIDE
        search = self.search()
        with patch.object(search, 'world_value', side_effect=[0.25, SearchExpired()]):
            result = search.evaluate([a], [(risky, 0.75), (safe, 0.25)], {}, 2)
        self.assertEqual(result.worlds, 1)
        self.assertAlmostEqual(result.mass, 0.75)
        mean = bot.WEIGHTS['pimc_mean']
        self.assertAlmostEqual(result.values[a], mean * 0.25 + (1 - mean) * 0.25)

    def test_reuse_searches_a_repeated_world_once(self):
        risky, safe = self.worlds()
        moves = [self.KING_STEP, self.KING_SIDE, chess.Move.from_uci('e1f1')]
        draws = [(risky, 0.25), (safe, 0.25), (risky, 0.25), (risky, 0.25)]
        self.assertTrue(pimc_repeated(draws))
        self.assertFalse(pimc_repeated([(risky, 0.5), (safe, 0.5)]))
        plain, reused = self.search(), Search(float('inf'), bot.WEIGHTS, bot.VALUES, reuse=True)
        for search in (plain, reused):
            search.calls = []
            original = search.world_value

            def counted(board, move, original=original, calls=search.calls):
                calls.append((board.fen(), move))
                return original(board, move)
            search.world_value = counted
        risks_a, risks_b = plain.risks(moves, draws, chess.WHITE), reused.risks(moves, draws, chess.WHITE)
        self.assertEqual(risks_a, risks_b)
        self.assertEqual(risks_b[0][self.KING_STEP], 0.75)  # counted once per draw
        a = plain.evaluate(moves, draws, {}, 4)
        b = reused.evaluate(moves, draws, {}, 4)
        self.assertEqual((a.values, a.worlds), (b.values, b.worlds))
        self.assertEqual(len(plain.calls), 4 * len(moves))
        self.assertEqual(len(reused.calls), 2 * len(moves))  # two different boards
        wide = Search(float('inf'), dict(bot.WEIGHTS, pimc_expand_rounds=1, pimc_expand_seconds=0),
                      bot.VALUES, reuse=True)
        result, wider = anytime.evaluate(wide, moves[:1], moves[1:], draws, {}, 4)
        self.assertEqual(wider, moves)
        self.assertEqual(result.values, b.values)

    def test_a_cut_search_on_weighted_draws_estimates_the_belief_mean(self):
        # Review finding: with heaviest-first worlds, a search cut after two worlds saw only the
        # two heaviest boards (value +1 each here), never the light tail (value -1).
        weights, values = [0.4, 0.3, 0.15, 0.1, 0.05], [1.0, 1.0, -1.0, -1.0, -1.0]
        belief_mean = sum(w * v for w, v in zip(weights, values))  # 0.4
        boards = knight_boards(len(weights))
        value_of = {board.fen(): value for board, value in zip(boards, values)}
        move = chess.Move.from_uci('a1a2')
        estimates = []
        for seed in range(400):
            tracker = weighted_tracker(UNIFORM, rng=random.Random(seed))
            tracker.particles, tracker.weights = list(boards), list(weights)
            worlds = tracker.sample_weighted(20)
            search = Search(float('inf'), dict(bot.WEIGHTS, pimc_mean=1.0), bot.VALUES,
                            reuse=pimc_repeated(worlds))
            calls = []

            def tick(calls=calls):
                calls.append(1)
                if len(calls) > 2:  # evaluate checks once per world: two complete, then time is up
                    raise SearchExpired

            search.check_time = tick
            search.world_value = lambda board, _move: value_of[board.fen()]
            result = search.evaluate([move], worlds, {}, len(worlds))
            self.assertEqual(result.worlds, 2)
            estimates.append(result.values[move])
        self.assertAlmostEqual(sum(estimates) / len(estimates), belief_mean, delta=0.1)

    def test_equal_weights_give_safe_v4_numbers_bit_for_bit(self):
        fens = ['4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1', '7k/8/8/8/8/8/r7/4K3 w - - 0 1',
                'r3k2r/ppp2ppp/2n5/3qp3/8/2N5/PPP2PPP/R2QK2R w KQkq - 0 1']
        worlds = [FowBoard(fen) for fen in fens] * 3
        for count in (1, 3, 7, 9):
            sample = worlds[:count]
            moves = sorted(set(sample[0].generate_pseudo_legal_moves()), key=lambda m: m.uci())
            ours, theirs = self.search(), V4.pimc.Search(float('inf'), bot.WEIGHTS, bot.VALUES)
            pairs = [(board, 1.0 / count) for board in sample]
            self.assertEqual(ours.risks(moves, pairs, chess.WHITE),
                             theirs.risks(moves, sample, chess.WHITE))
            shortlist = moves[:4]
            a = ours.evaluate(shortlist, pairs, {}, count)
            b = theirs.evaluate(shortlist, sample, {}, count)
            self.assertEqual((a.values, a.worlds, a.nodes), (b.values, b.worlds, b.nodes))
            a, moves_a = anytime.evaluate(self.search(), shortlist[:2], shortlist[2:], pairs, {}, count)
            b, moves_b = V4.anytime.evaluate(V4.pimc.Search(float('inf'), bot.WEIGHTS, bot.VALUES),
                                             shortlist[:2], shortlist[2:], sample, {}, count)
            self.assertEqual((a.values, moves_a), (b.values, moves_b))


# ---------- (6) opp_model=0 plays exactly like safe_v4 ----------

class SafeV4MoveTests(unittest.TestCase):
    # Frozen time lets every search finish, so keep them small (the same for both bots).
    LIMITS = dict(pimc_max_worlds=6, pimc_max_candidates=10, pimc_depth=2)

    def test_same_moves_and_rng_as_safe_v4(self):
        game = replay('game_0001.json')
        frames = game['frames'][:-1]
        with patch.dict(bot.WEIGHTS, opp_model=0, fog_checks=0, back_rank=0, rim_knight=0, queen_grab=0, grab_rook=0, grab_minor=0, **self.LIMITS), \
                patch.dict(V4.bot.WEIGHTS, self.LIMITS), \
                patch('time.monotonic', return_value=100.0):
            compared = 0
            for side in chess.COLORS:
                key = 'white' if side == chess.WHITE else 'black'
                ours = (bot.ObservationTracker(side),
                        bot.BeliefTracker(side, max_particles=40, rng=random.Random(11)))
                theirs = (V4.bot.ObservationTracker(side),
                          V4.bot.BeliefTracker(side, max_particles=40, rng=random.Random(11)))
                failures = [0, 0]
                my_moves = decisions = 0
                for ply, frame in enumerate(frames):
                    if ply > 0 and (chess.WHITE if (ply - 1) % 2 == 0 else chess.BLACK) == side:
                        move = chess.Move.from_uci(frame['move'])
                        for tracker, belief in (ours, theirs):
                            tracker.record_move(move)
                            belief.record_our_move(move)
                        my_moves += 1
                    for index, (tracker, belief) in enumerate((ours, theirs)):
                        tracker.observe(frame[key])
                        module = bot if index == 0 else V4.bot
                        _, failures[index] = module.update_belief(belief, frame[key], 180.0, failures[index])
                    if (ply % 2 == 0) != (side == chess.WHITE):
                        continue
                    decisions += 1
                    if decisions % 3 != 1:
                        continue
                    remaining = 180.0 if decisions % 2 else 20.0  # also the low-clock branch
                    ra, rb = random.Random(ply), random.Random(ply)
                    a = bot.choose_move(*ours, ra, my_moves, remaining, budget=3.0)
                    b = V4.bot.choose_move(*theirs, rb, my_moves, remaining, budget=3.0)
                    self.assertEqual(a, b, f'{key} ply {ply}')
                    self.assertEqual(ra.getstate(), rb.getstate())
                    self.assertEqual(ours[1].rng.getstate(), theirs[1].rng.getstate())
                    compared += 1
            self.assertGreater(compared, 20)

    @staticmethod
    def self_play(module, side, seed, plies=70):
        """One game of `module`'s bot (its own moves) against a seeded capture-loving random
        mover that avoids leaving its king capturable, through the bot's update_belief and
        choose_move like main(). Returns our moves with their notes, the end reason and both
        RNG states."""
        from collections import Counter
        from referee import outcome, position_key
        board = FowBoard()
        tracker = module.ObservationTracker(side)
        belief = module.BeliefTracker(side, max_particles=40, rng=random.Random(seed))
        rng, opponent = random.Random(seed + 1), random.Random(seed + 2)
        repetitions = Counter([position_key(board)])
        failures = my_moves = 0
        played, reason = [], None
        for _ in range(plies):
            view = observation(board, side)
            tracker.observe(view)
            belief, failures = module.update_belief(belief, view, 180.0, failures)
            if board.turn == side:
                remaining = 25.0 if my_moves % 4 == 3 else 180.0  # also the low-clock branch
                move, note = module.choose_move(tracker, belief, rng, my_moves, remaining, budget=3.0)
                if move is None:
                    break
                tracker.record_move(move)
                if belief is not None:
                    belief.record_our_move(move)
                my_moves += 1
                played.append((move.uci(), note))
            else:  # random, but never leaves its own king capturable if it can help it
                moves = list(board.generate_pseudo_legal_moves())
                safe = []
                for move in moves:
                    board.push(move)
                    king = board.king(not board.turn)
                    if king is not None and not board.is_attacked_by(board.turn, king):
                        safe.append(move)
                    board.pop()
                moves = safe or moves
                captures = [move for move in moves if board.is_capture(move)]
                move = opponent.choice(captures if captures and opponent.random() < 0.7 else moves)
            board.push(move)
            repetitions[position_key(board)] += 1
            ended = outcome(board, repetitions)
            if ended:
                reason = ended[1]
                break
        return played, reason, rng.getstate(), belief.rng.getstate() if belief else None

    def test_self_play_games_are_identical(self):
        """Whole games in which the bot's own moves drive the position (not a replay's)."""
        with patch.dict(bot.WEIGHTS, opp_model=0, fog_checks=0, back_rank=0, rim_knight=0, queen_grab=0, grab_rook=0, grab_minor=0, **self.LIMITS), \
                patch.dict(V4.bot.WEIGHTS, self.LIMITS), \
                patch('time.monotonic', return_value=100.0):
            decisions = 0
            for side, seed in ((chess.WHITE, 21), (chess.BLACK, 22), (chess.WHITE, 23)):
                ours = self.self_play(bot, side, seed)
                theirs = self.self_play(V4.bot, side, seed)
                self.assertEqual(ours, theirs, f'side {side} seed {seed}')
                self.assertTrue(any(note.startswith('score=') and 'PIMC=' in note
                                    for _, note in ours[0]))  # PIMC decided some moves
                decisions += len(ours[0])
            self.assertGreater(decisions, 60)

    def test_fixed_positions(self):
        fens = (chess.STARTING_FEN, '4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1',
                '4k3/8/8/b7/8/8/8/4K2R w - - 0 1', '7k/8/8/8/8/8/r7/4K3 w - - 0 1')
        with patch.dict(bot.WEIGHTS, opp_model=0, fog_checks=0, back_rank=0, rim_knight=0, queen_grab=0, grab_rook=0, grab_minor=0, **self.LIMITS), \
                patch.dict(V4.bot.WEIGHTS, self.LIMITS), \
                patch('time.monotonic', return_value=100.0):
            for seed in range(3):
                for fen in fens:
                    for remaining in (180.0, 15.0):
                        board = FowBoard(fen)
                        view = observation(board, board.turn)
                        a = bot.ObservationTracker(board.turn, int(board.clean_castling_rights()))
                        b = V4.bot.ObservationTracker(board.turn, int(board.clean_castling_rights()))
                        a.observe(view)
                        b.observe(view)
                        ba = bot.BeliefTracker(board.turn, rng=random.Random(seed))
                        bb = V4.bot.BeliefTracker(board.turn, rng=random.Random(seed))
                        ba.particles = [board.copy(stack=False) for _ in range(30)]
                        bb.particles = [board.copy(stack=False) for _ in range(30)]
                        ra, rb = random.Random(seed), random.Random(seed)
                        my_moves = 0 if fen == chess.STARTING_FEN else 5
                        self.assertEqual(bot.choose_move(a, ba, ra, my_moves, remaining),
                                         V4.bot.choose_move(b, bb, rb, my_moves, remaining))
                        self.assertEqual(ra.getstate(), rb.getstate())
                        self.assertEqual(ba.rng.getstate(), bb.rng.getstate())


# ---------- plumbing: building the model, failures, deadlines, repetition ----------

def fake_modules(weights=None, eps=0.05, probabilities=None):
    model = types.ModuleType('opponent_model')
    model.calls = []

    def move_probabilities(board, weights=None, eps=None):
        model.calls.append((weights, eps))
        if probabilities is not None:
            return probabilities(board)
        return UNIFORM(board)

    model.move_probabilities = move_probabilities
    source = types.ModuleType('opponent_weights')
    source.WEIGHTS, source.EPS = dict(weights or {'cap_Q': 1.0}), eps
    return model, source


class BuildModelTests(unittest.TestCase):
    def setUp(self):
        bot._model_warned = False

    def build(self, modules, **flags):
        stderr = io.StringIO()
        with patch.dict(sys.modules, modules), patch.dict(bot.WEIGHTS, flags), \
                contextlib.redirect_stderr(stderr):
            tracker = bot.BeliefTracker(chess.WHITE, rng=random.Random(0))
        return tracker, stderr.getvalue()

    def test_working_model_uses_the_weights_file_and_eps(self):
        model, source = fake_modules(eps=0.07)
        tracker, err = self.build({'opponent_model': model, 'opponent_weights': source}, opp_model=1)
        self.assertEqual(err, '')
        self.assertIsNotNone(tracker.move_model)
        pairs = tracker.move_model(FowBoard())
        self.assertAlmostEqual(sum(p for _, p in pairs), 1.0)
        self.assertEqual(model.calls[-1], (source.WEIGHTS, 0.07))
        tracker, _ = self.build({'opponent_model': model, 'opponent_weights': source},
                                opp_model=1, opp_eps=0.2)
        tracker.move_model(FowBoard())
        self.assertEqual(model.calls[-1][1], 0.2)

    def test_mechanism_weights_file(self):
        model, source = fake_modules(eps=0.0)
        v4_source = types.ModuleType('opponent_weights_v4')
        v4_source.WEIGHTS, v4_source.EPS = {'pc_Q': 2.0}, 0.1
        tracker, err = self.build({'opponent_model': model, 'opponent_weights': source,
                                   'opponent_weights_v4': v4_source}, opp_model=2)
        self.assertEqual(err, '')
        tracker.move_model(FowBoard())
        self.assertEqual(model.calls[-1], ({'pc_Q': 2.0}, 0.1))

    def test_failures_give_none_and_one_stderr_line(self):
        model, source = fake_modules()
        broken = fake_modules(probabilities=lambda board: [(m, 0.5) for m in
                                                           board.generate_pseudo_legal_moves()])
        cases = [
            {'opponent_model': None},                                    # import error
            {'opponent_model': model, 'opponent_weights': None},         # weights file missing
            {'opponent_model': broken[0], 'opponent_weights': broken[1]},  # does not sum to 1
        ]
        for modules in cases:
            bot._model_warned = False
            tracker, err = self.build(modules, opp_model=1)
            self.assertIsNone(tracker.move_model)
            self.assertEqual(len(err.splitlines()), 1, err)
            self.assertIn('opponent model off', err)
        bot._model_warned = False
        lines = []
        for flags in ({'opp_model': 1, 'opp_eps': 1.5}, {'opp_model': 3}):
            tracker, err = self.build({'opponent_model': model, 'opponent_weights': source}, **flags)
            self.assertIsNone(tracker.move_model)
            lines.append(len(err.splitlines()))
        self.assertEqual(lines, [1, 0])  # warned once per process, not once per tracker

    def test_off_means_no_import_at_all(self):
        tracker, err = self.build({'opponent_model': None}, opp_model=0)
        self.assertIsNone(tracker.move_model)
        self.assertEqual(err, '')

    def test_default_build_uses_the_real_model_files(self):
        """Integration: the shipped opponent_model.py + weights files, as main() builds them.
        A broken weights file would silently give the safe_v4 belief (one stderr line)."""
        import opponent_model
        import opponent_weights
        import opponent_weights_v4
        boards, rng = [], random.Random(7)
        for _ in range(12):
            board = FowBoard()
            for _ in range(rng.randrange(0, 40)):
                moves = list(board.generate_pseudo_legal_moves())
                if not moves or len(board.piece_map()) < 4:
                    break
                board.push(rng.choice(moves))
            boards.append(board)
        cases = ((dict(opp_model=1, opp_eps=-1), opponent_weights.WEIGHTS, opponent_weights.EPS),
                 (dict(opp_model=1.0, opp_eps=0.1), opponent_weights.WEIGHTS, 0.1),  # --set gives floats
                 (dict(opp_model=2.0, opp_eps=-1), opponent_weights_v4.WEIGHTS, opponent_weights_v4.EPS))
        self.assertEqual((bot.WEIGHTS['opp_model'], bot.WEIGHTS['opp_eps']), (1, -1))  # the defaults
        for flags, weights, eps in cases:
            tracker, err = self.build({}, **flags)
            self.assertEqual(err, '', flags)
            self.assertIsNotNone(tracker.move_model, flags)
            reference = opponent_model.make_move_model(weights, eps)
            for board in boards:
                fen = board.fen()
                self.assertEqual(tracker.move_model(board), reference(board), (flags, fen))
                self.assertEqual(board.fen(), fen)
        tracker, _ = self.build({})  # the bot's defaults: a real, non-uniform model
        pairs = tracker.move_model(FowBoard('4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1'))
        self.assertEqual(max(pairs, key=lambda pair: pair[1])[0], chess.Move.from_uci('d2d5'))


class RuntimeFailureTests(unittest.TestCase):
    def run_game(self, model):
        tracker = weighted_tracker(model, chess.BLACK, max_particles=30)
        stderr = io.StringIO()
        switched = None
        with contextlib.redirect_stderr(stderr):
            for ply, _ in feed(tracker, replay('game_0000.json'), chess.BLACK):
                assert_normalized(self, tracker)
                if tracker.move_model is None and switched is None:
                    switched = ply
                elif switched is not None and ply > switched and tracker.particles:
                    self.assertEqual(len(set(tracker.weights)), 1)  # back to equal weights
        return tracker, stderr.getvalue(), switched

    def test_model_errors_switch_to_safe_v4(self):
        calls = []

        def flaky(board):
            calls.append(1)
            if len(calls) == 40:
                raise RuntimeError('simulated model bug')
            return CAPTURES(board)

        def nan(board):
            return [(move, float('nan')) for move, _ in UNIFORM(board)]

        def missing(board):
            return UNIFORM(board)[:1]  # most moves have no probability

        for model in (flaky, nan, missing):
            tracker, err, switched = self.run_game(model)
            self.assertIsNone(tracker.move_model)
            self.assertGreaterEqual(tracker.model_failures, 1)
            self.assertIsNotNone(switched)
            self.assertEqual(len(err.splitlines()), 1, err)
            self.assertIn('opponent model failed', err)

    def test_update_belief_failure_resets_weights_and_model(self):
        class Broken(BeliefTracker):
            def observe(self, view, deadline=None, hard_deadline=None):
                raise RuntimeError('simulated bug')

        belief = Broken(chess.WHITE, move_model=UNIFORM)
        belief.particles, belief.weights = [FowBoard()], [1.0]
        belief.reserve, belief.reserve_weights = [FowBoard()], [0.5]
        with contextlib.redirect_stderr(io.StringIO()):
            belief, failures = bot.update_belief(belief, observation(FowBoard(), chess.WHITE), 180.0, 0)
        self.assertEqual(failures, 1)
        self.assertEqual((belief.particles, belief.weights, belief.reserve, belief.reserve_weights),
                         ([], [], [], []))
        self.assertIsNone(belief.move_model)


class DeadlineOrderTests(unittest.TestCase):
    def test_heaviest_parents_expand_first(self):
        parents, truth = [], None
        for square in (chess.C6, chess.D6, chess.E6, chess.F6, chess.C5, chess.D5, chess.E5,
                       chess.F5, chess.C4, chess.D4, chess.E4, chess.F4, chess.G6, chess.G5,
                       chess.G4, chess.B6):
            board = FowBoard('7k/8/8/8/8/8/8/K7 b - - 0 1')
            board.set_piece_at(square, chess.Piece(chess.KNIGHT, chess.BLACK))
            parents.append(board)
        truth = parents[0].copy(stack=False)
        truth.push(chess.Move.from_uci('h8g8'))
        weights = [float(i + 1) for i in range(len(parents))]
        random.Random(4).shuffle(weights)
        calls = []
        tracker = weighted_tracker(softmax_stub(lambda b, m: 0.0, calls))
        now = time.monotonic()
        found, mass = tracker._after_opponent_move_weighted(
            parents, weights, ViewMasks(observation(truth, chess.WHITE)), now - 1, now + 60)
        heaviest = sorted(range(len(parents)), key=lambda i: -weights[i])[:8]
        self.assertEqual(calls, [parents[i].fen() for i in heaviest])
        self.assertEqual(tracker.timeouts, 1)
        self.assertTrue(found)


class RepetitionWeightTests(unittest.TestCase):
    def test_weighted_repetition_share(self):
        board = FowBoard('6nk/8/8/8/8/8/8/KN6 w - - 0 1')
        history = Repetitions(chess.WHITE)
        history.observe(observation(board, chess.WHITE), board.turn, 0)
        for uci in 'b1c3 g8f6 c3b1 f6g8 b1c3 g8f6 c3b1 f6g8'.split():
            board.push_uci(uci)
            history.observe(observation(board, chess.WHITE), board.turn, 0)
        other = FowBoard('6nk/8/8/8/8/8/P7/KN6 w - - 0 1')  # a different world: no repeat
        move = chess.Move.from_uci('b1c3')
        self.assertEqual(history.probability(move, [board, other]), 0.5)
        self.assertAlmostEqual(history.probability(move, [board, other], weights=[0.9, 0.1]), 0.9)
        tracker = types.SimpleNamespace(repetitions=history)
        self.assertAlmostEqual(bot.repeat_probability(tracker, move, [(board, 0.2), (other, 0.8)]), 0.2)
        self.assertEqual(bot.repeat_probability(tracker, move, [(board, 0.5), (other, 0.5)]), 0.5)


class BotWithModelTests(unittest.TestCase):
    @staticmethod
    def decisions(name='game_0002.json', side=chess.BLACK, model=ATTACKS, every=10):
        """Feed a replay to the bot's trackers (weighted belief); yield (tracker, belief,
        my_moves, ply) at some of our decision points."""
        game = replay(name)
        key = 'white' if side == chess.WHITE else 'black'
        tracker = bot.ObservationTracker(side)
        belief = weighted_tracker(model, side, max_particles=60)
        my_moves = 0
        for ply, frame in enumerate(game['frames'][:-1]):
            if ply > 0 and (chess.WHITE if (ply - 1) % 2 == 0 else chess.BLACK) == side:
                move = chess.Move.from_uci(frame['move'])
                tracker.record_move(move)
                belief.record_our_move(move)
                my_moves += 1
            tracker.observe(frame[key])
            belief, _ = bot.update_belief(belief, frame[key], 180.0, 0)
            if (ply % 2 == 0) == (side == chess.WHITE) and ply > 1 and ply % every == 1:
                yield tracker, belief, my_moves, ply

    def test_choose_move_with_a_weighted_belief(self):
        decisions = weighted = 0
        for tracker, belief, my_moves, ply in self.decisions():
            move, note = bot.choose_move(tracker, belief, random.Random(ply), my_moves, 180.0,
                                         budget=0.5)
            self.assertIsNotNone(move)
            if 'PIMC=' in note and not belief._equal(belief.weights):
                self.assertIn('distinct=', note)  # weighted draws, a repeated board searched once
                weighted += 1
            decisions += 1
            last = belief
        self.assertIsNotNone(last.move_model)
        self.assertGreater(decisions, 3)
        self.assertGreater(weighted, 0)

    def test_sampling_errors_never_escape_choose_move(self):
        # Review finding: an exception in the weighted sampling escaped choose_move, and main()
        # then played a random legal move (fallback_move).
        checked = 0
        for tracker, belief, my_moves, ply in self.decisions(every=6):
            if belief._equal(belief._weights()) or len(belief.particles) < 2:
                continue
            stderr = io.StringIO()
            with patch.object(belief, '_systematic', side_effect=RuntimeError('injected')), \
                    contextlib.redirect_stderr(stderr):
                move, note = bot.choose_move(tracker, belief, random.Random(ply), my_moves, 180.0,
                                             budget=0.5)
            self.assertIsNotNone(move)
            self.assertNotIn('error', note)  # the sampler fell back to safe_v4's; PIMC ran
            self.assertIsNone(belief.move_model)
            self.assertTrue(belief._equal(belief.weights))
            self.assertIn('weighted sampling failed', stderr.getvalue())
            checked += 1
            break
        self.assertEqual(checked, 1)
        for tracker, belief, my_moves, ply in self.decisions(every=6):
            if len(belief.particles) < 2:
                continue
            stderr = io.StringIO()
            with patch.object(belief, 'sample_weighted', side_effect=RuntimeError('injected')), \
                    contextlib.redirect_stderr(stderr):
                move, note = bot.choose_move(tracker, belief, random.Random(ply), my_moves, 180.0,
                                             budget=0.5)
            self.assertIsNotNone(move)
            self.assertEqual(note, 'PIMC error; rule fallback')  # the rule move, not a random one
            self.assertIn('injected', stderr.getvalue())
            break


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
