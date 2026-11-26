"""safe_v9 tests: the rules for positions where no move is safe (task 4.12).

1. DefaultTests: the four new weights exist; only nosafe_soft is on (40) by default.
2. ReweightTests: reweight_checks, and risk_check with check_world_weight = c equal a brute-force
   re-weighted risk (the decision bench's boosted_risk formula).
3. NoSafeTests: a hand-made belief where every move is risky (three hidden-rook worlds): with every
   rule off the bot takes a minimum-risk king move like safe_v8; kingpen, check_world_weight, wide
   and soft change the choice or the candidate set exactly as defined. Positions with a safe move
   are never touched.
4. RandomNoSafeParityTests: 40 random positions where no move is safe (hidden sliders in weighted
   worlds): with every new weight off, choose_move equals safe_v8 (move, note, both RNG states).
   SafeV8ParityTests: with every new weight off, self-play equals safe_v8 (moves, notes, RNG).
5. ProtocolTests: stdout is only ready/move; the startup weights line goes to stderr.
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
from belief import BeliefTracker
from pimc import Result, Search
from referee import FowBoard, observation
from uniform_random import ObservationTracker

HERE = Path(__file__).resolve().parent
SAFE_V8 = HERE.parent / 'safe_v8'
MODULES = ('referee', 'uniform_random', 'belief', 'pimc', 'anytime', 'leaf', 'repetition',
           'time_manager', 'opponent_model', 'opponent_weights', 'opponent_weights_v4')
OFF = dict(check_world_weight=1.0, nosafe_wide=-1.0, nosafe_soft=0.0, nosafe_kingpen=0.0, repeat_ev=0.0, repeat_reply=0.0,
                        fog_miss_us_capture=-1.0, fog_miss_them=0.2, fog_miss_them_capture=-1.0)


def load_safe_v8():
    """bots/safe_v8 as a separate set of modules; ours are restored afterwards."""
    saved = {name: sys.modules.get(name) for name in MODULES}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modules = {}
        for name in (*MODULES, 'bot'):
            alias = '_task412_safe_v8_bot' if name == 'bot' else name
            spec = importlib.util.spec_from_file_location(alias, SAFE_V8 / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[alias] = module
            spec.loader.exec_module(module)
            modules[name] = module
        return types.SimpleNamespace(**modules)
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.modules.pop('_task412_safe_v8_bot', None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


V8 = load_safe_v8()

# White: Ke1, pawn h2. A hidden black rook on e8 (checks e1 and e2), d8 (d1, d2) or f8 (f1, f2).
TRUE_FEN = 'k2r4/8/8/8/8/8/7P/4K3 w - - 0 1'          # the d8 world
WORLDS = {'e8': 'k3r3/8/8/8/8/8/7P/4K3 w - - 0 1',
          'd8': 'k2r4/8/8/8/8/8/7P/4K3 w - - 0 1',
          'f8': 'k4r2/8/8/8/8/8/7P/4K3 w - - 0 1'}
FIXED = dict(deterministic=1)  # fixed worlds and candidates, no deadline


def position(weights, module=bot, seed=0):
    board = FowBoard(TRUE_FEN)
    tracker = module.ObservationTracker(chess.WHITE, int(board.clean_castling_rights()))
    tracker.observe(observation(board, chess.WHITE))
    belief = module.BeliefTracker(chess.WHITE, rng=random.Random(seed))
    belief.particles = [FowBoard(WORLDS[key]) for key in ('e8', 'd8', 'f8')]
    belief.weights = list(weights)
    return tracker, belief


def decide(module=bot, weights=(0.4, 0.3, 0.3), seed=0, **on):
    tracker, belief = position(weights, module, seed)
    settings = {**FIXED, **(OFF if module is bot else {}), **on}
    with patch.dict(module.WEIGHTS, settings):
        move, note = module.choose_move(tracker, belief, random.Random(seed), 5, 150.0)
    return move.uci(), note


def candidates_in(note):
    return int(note.split('candidates=')[1].split()[0])


class DefaultTests(unittest.TestCase):
    def test_defaults(self):
        for name, value in OFF.items():
            self.assertIn(name, bot.WEIGHTS)
        # The shipped defaults are checked here; change this test together with them.
        self.assertEqual(bot.WEIGHTS['check_world_weight'], 1.0)
        self.assertEqual(bot.WEIGHTS['nosafe_wide'], -1.0)
        self.assertEqual(bot.WEIGHTS['nosafe_soft'], 40.0)  # the A412 candidate (task412_plan.md)
        self.assertEqual(bot.WEIGHTS['nosafe_kingpen'], 0.0)


class ReweightTests(unittest.TestCase):
    def test_reweight_checks(self):
        boards = [FowBoard(WORLDS[key]) for key in ('e8', 'd8', 'f8')]
        pairs = list(zip(boards, (0.5, 0.25, 0.25)))
        out = bot.reweight_checks(pairs, chess.WHITE, 3.0)
        self.assertEqual([w for _, w in out], [1.5, 0.25, 0.25])  # only e8 checks e1 now
        self.assertTrue(all(a is b for (a, _), (b, _) in zip(out, pairs)))
        self.assertEqual([w for _, w in bot.reweight_checks(boards, chess.WHITE, 2.0)], [2.0, 1.0, 1.0])

    def test_risk_check_matches_the_bench_formula(self):
        rng = random.Random(4120)
        moves = [chess.Move.from_uci(u) for u in ('e1d1', 'e1d2', 'e1e2', 'e1f1', 'e1f2', 'h2h3', 'h2h4')]
        for _ in range(40):
            raw = [rng.random() + 0.01 for _ in range(3)]
            weights = [x / sum(raw) for x in raw]
            c = rng.choice((0.25, 0.5, 2.0, 5.0))
            tracker, belief = position(weights)
            worlds = belief.sample_weighted(24)
            with patch.dict(bot.WEIGHTS, check_world_weight=c):
                search = Search(float('inf'), bot.WEIGHTS, bot.VALUES, reuse=True)
                risks, _, exact = bot.risk_check(search, belief, worlds, moves, chess.WHITE, 24, 150.0)
            self.assertTrue(exact)
            # brute force: bench formula (c w r_c + (1 - w) r_n) / (c w + 1 - w), w = mass of e8
            w = weights[0]
            fatal = {'e1d1': (0, 1, 0), 'e1d2': (0, 1, 0), 'e1e2': (1, 0, 0), 'e1f1': (0, 0, 1),
                     'e1f2': (0, 0, 1), 'h2h3': (1, 0, 0), 'h2h4': (1, 0, 0)}
            for move in moves:
                f = fatal[move.uci()]
                r_c = f[0]
                r_n = (weights[1] * f[1] + weights[2] * f[2]) / (1 - w)
                expected = (c * w * r_c + (1 - w) * r_n) / (c * w + 1 - w)
                self.assertAlmostEqual(risks[move], expected, places=9, msg=move.uci())

    def test_weight_one_is_safe_v8(self):
        tracker, belief = position((0.4, 0.3, 0.3))
        worlds = belief.sample_weighted(24)
        moves = [chess.Move.from_uci(u) for u in ('e1d1', 'e1e2', 'h2h3')]
        search = Search(float('inf'), bot.WEIGHTS, bot.VALUES, reuse=True)
        with patch.dict(bot.WEIGHTS, check_world_weight=1.0):
            ours = bot.risk_check(search, belief, worlds, moves, chess.WHITE, 24, 150.0)
        tracker8, belief8 = position((0.4, 0.3, 0.3), V8.bot)
        worlds8 = belief8.sample_weighted(24)
        search8 = V8.pimc.Search(float('inf'), V8.bot.WEIGHTS, V8.bot.VALUES, reuse=True)
        theirs = V8.bot.risk_check(search8, belief8, worlds8, moves, chess.WHITE, 24, 150.0)
        self.assertEqual(ours, theirs)


class NoSafeTests(unittest.TestCase):
    def test_all_off_takes_a_min_risk_king_move_like_safe_v8(self):
        for seed in range(6):
            ours = decide(seed=seed)
            theirs = decide(V8.bot, seed=seed)
            self.assertEqual(ours[0], theirs[0])
            self.assertIn(ours[0], ('e1d1', 'e1d2', 'e1f1', 'e1f2'))  # risk 0.3 < 0.4
            self.assertIn(' nosafe', ours[1])
            self.assertNotIn('nosafe', theirs[1])
            self.assertEqual(ours[1].replace(' nosafe', ''), theirs[1])

    def test_kingpen_prefers_staying(self):
        # quiet king moves 0.3 + 0.2 = 0.5 and Ke2 0.6 > the pawn moves' 0.4
        for seed in range(6):
            move, note = decide(seed=seed, nosafe_kingpen=0.2)
            self.assertIn(move, ('h2h3', 'h2h4'))
        # a small penalty does not change the order (0.3 + 0.05 < 0.4)
        self.assertIn(decide(nosafe_kingpen=0.05)[0], ('e1d1', 'e1d2', 'e1f1', 'e1f2'))

    def test_check_world_weight(self):
        # c = 0.5: e8 (the check world) 0.4 -> 0.25, pawn moves and Ke2 0.25 < king moves 0.375
        for seed in range(6):
            move, _ = decide(seed=seed, check_world_weight=0.5)
            self.assertIn(move, ('h2h3', 'h2h4', 'e1e2'))
        # c = 2 makes the check worlds heavier: still a d- or f-file king move
        self.assertIn(decide(check_world_weight=2.0)[0], ('e1d1', 'e1d2', 'e1f1', 'e1f2'))

    def test_wide_and_soft_widen_the_candidates(self):
        base = candidates_in(decide()[1])
        self.assertEqual(base, 4)  # the four 0.3 king moves
        self.assertEqual(candidates_in(decide(nosafe_wide=0.05)[1]), 4)   # 0.4 > 0.3 + 0.05
        self.assertEqual(candidates_in(decide(nosafe_wide=0.15)[1]), 7)   # every move
        self.assertEqual(candidates_in(decide(nosafe_soft=10.0)[1]), 7)
        # a huge soft penalty is the min-risk rule again
        self.assertIn(decide(nosafe_soft=1000.0)[0], ('e1d1', 'e1d2', 'e1f1', 'e1f2'))

    def test_wide_counts_from_the_kingpen_minimum(self):
        # like the bench: kingpen first (king moves 0.5 / 0.6, pawns 0.4), then wide from that minimum
        move, note = decide(nosafe_kingpen=0.2, nosafe_wide=0.05)
        self.assertEqual(candidates_in(note), 2)
        self.assertIn(move, ('h2h3', 'h2h4'))
        self.assertEqual(candidates_in(decide(nosafe_kingpen=0.2, nosafe_wide=0.15)[1]), 6)  # not Ke2 (0.6)

    def test_soft_score_is_combined_minus_lambda_risk(self):
        # With soft on, the chosen move maximises the logged score; the logged score of the
        # chosen move is combined - soft x risk (risk 0.3 or 0.4 here).
        move, note = decide(nosafe_soft=3.0)
        score = float(note.split('score=')[1].split()[0])
        risk = float(note.split('risk=')[1].split('/')[0])
        self.assertIn(risk, (0.3, 0.4))
        move0, note0 = decide(nosafe_soft=1e-9)
        self.assertLessEqual(score, float(note0.split('score=')[1].split()[0]) + 1e-6)

    def test_anytime_mode(self):
        # The arena path (no fixed mode: anytime widening with extras): the same rules apply, and
        # with every rule off the choice equals safe_v8.
        def anytime(module, seed, **on):
            tracker, belief = position((0.4, 0.3, 0.3), module, seed)
            settings = {**(OFF if module is bot else {}), **on, 'deterministic': 0}
            with patch.dict(module.WEIGHTS, settings), patch('time.monotonic', return_value=100.0):
                move, note = module.choose_move(tracker, belief, random.Random(seed), 5, 150.0)
            return move.uci(), note
        for seed in range(4):
            ours, theirs = anytime(bot, seed), anytime(V8.bot, seed)
            self.assertEqual((ours[0], ours[1].replace(' nosafe', '')), theirs)
            self.assertIn(ours[0], ('e1d1', 'e1d2', 'e1f1', 'e1f2'))
            self.assertIn(anytime(bot, seed, nosafe_kingpen=0.2)[0], ('h2h3', 'h2h4'))
            self.assertIn(anytime(bot, seed, check_world_weight=0.5)[0], ('h2h3', 'h2h4', 'e1e2'))
            self.assertEqual(candidates_in(anytime(bot, seed, nosafe_soft=10.0)[1]), 7)

    def test_safe_positions_are_untouched(self):
        # one world only, no rook on a checking file: every king move and pawn move is safe
        board = FowBoard('k7/8/8/8/8/8/7P/4K3 w - - 0 1')
        results = []
        for module, on in ((bot, dict(nosafe_kingpen=0.3, nosafe_wide=0.5, nosafe_soft=50.0,
                                      check_world_weight=4.0)), (V8.bot, {})):
            tracker = module.ObservationTracker(chess.WHITE, int(board.clean_castling_rights()))
            tracker.observe(observation(board, chess.WHITE))
            belief = module.BeliefTracker(chess.WHITE, rng=random.Random(3))
            belief.particles = [board.copy(stack=False) for _ in range(5)]
            with patch.dict(module.WEIGHTS, {**FIXED, **on}):
                results.append(module.choose_move(tracker, belief, random.Random(3), 5, 150.0))
        self.assertEqual(results[0][0], results[1][0])
        self.assertEqual(results[0][1], results[1][1])


def random_no_safe_case(rng):
    """Our king and two pawns, the enemy king, and 3-6 weighted worlds that each add one or two
    hidden enemy sliders on squares we do not see (not on our pawns' capture squares, so every
    world gives the same view). Returns (tracker factory input) or None."""
    board = chess.Board(None)
    squares = rng.sample(range(8, 56), 4)
    board.set_piece_at(squares[0], chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(squares[1], chess.Piece(chess.PAWN, chess.WHITE))
    board.set_piece_at(squares[2], chess.Piece(chess.PAWN, chess.WHITE))
    board.set_piece_at(squares[3], chess.Piece(chess.KING, chess.BLACK))
    board.turn = chess.WHITE
    true = FowBoard(board.fen())
    view = observation(true, chess.WHITE)
    pawn_eyes = set()
    for sq in squares[1:3]:
        pawn_eyes |= set(chess.SquareSet(chess.BB_PAWN_ATTACKS[chess.WHITE][sq]))
    hidden = [sq for sq in range(64) if view[sq] == '?' and true.piece_at(sq) is None
              and sq not in pawn_eyes]
    worlds = []
    for _ in range(rng.randrange(3, 7)):
        world = true.copy(stack=False)
        for sq in rng.sample(hidden, rng.randrange(1, 3)):
            world.set_piece_at(sq, chess.Piece(rng.choice((chess.ROOK, chess.QUEEN, chess.BISHOP)), chess.BLACK))
        if observation(world, chess.WHITE) != view:
            return None
        worlds.append(world)
    raw = [rng.random() + 0.05 for _ in worlds]
    return true, view, worlds, [x / sum(raw) for x in raw]


class SoftFormulaTests(unittest.TestCase):
    """The shipped soft40 rule with controlled rule scores and search values (Codex 412v): the
    chosen move and its logged score are max(rule + 4 x value - 40 x risk) over EVERY move, in the
    fixed and the anytime path; with no completed world the bot keeps safe_v8's choice."""
    RULE = {'e1d1': 0.0, 'e1d2': -0.2, 'e1e2': 0.1, 'e1f1': -0.1, 'e1f2': 0.05, 'h2h3': 0.3, 'h2h4': 1.5}
    VALUE = {'e1d1': -0.30, 'e1d2': -0.35, 'e1e2': -0.40, 'e1f1': -0.30, 'e1f2': -0.32, 'h2h3': -0.38,
             'h2h4': -0.36}
    RISK = {'e1d1': 0.3, 'e1d2': 0.3, 'e1e2': 0.4, 'e1f1': 0.3, 'e1f2': 0.3, 'h2h3': 0.4, 'h2h4': 0.4}
    QUIET = dict(noise=0.0, pimc_margin=0.0, pimc_choices=1, avoid_repeat=0)

    def run_choice(self, module, anytime_path, worlds_done, rules=None, **on):
        tracker, belief = position((0.4, 0.3, 0.3), module, 0)
        rules = rules or self.RULE
        rule = lambda board, move, *args, **kwargs: rules[move.uci()]  # noqa: E731
        values = {chess.Move.from_uci(u): v for u, v in self.VALUE.items()}

        def fake_evaluate(search, moves, worlds, risks, risk_worlds):
            got = {m: values[m] for m in moves} if worlds_done else {}
            return Result(got, risks, worlds=worlds_done, risk_worlds=risk_worlds)  # read by attribute only

        def fake_anytime(search, moves, extra, worlds, risks, risk_worlds):
            result = fake_evaluate(search, list(moves) + list(extra), worlds, risks, risk_worlds)
            return result, list(moves) + (list(extra) if worlds_done else [])

        settings = {**FIXED, **(OFF if module is bot else {}), **self.QUIET, **on}
        if anytime_path:
            settings['deterministic'] = 0
        with patch.dict(module.WEIGHTS, settings), patch.object(module, 'score_move', rule), \
                patch.object(module.Search, 'evaluate', lambda search, *a: fake_evaluate(search, *a)), \
                patch.object(module.anytime, 'evaluate', fake_anytime), patch('time.monotonic', return_value=100.0):
            move, note = module.choose_move(tracker, belief, random.Random(0), 5, 150.0)
        return move.uci(), note

    def expected_soft(self, lam=40.0):
        combined = {u: self.RULE[u] + 4.0 * self.VALUE[u] - lam * self.RISK[u] for u in self.RULE}
        best = max(combined, key=combined.get)
        return best, combined[best]

    def test_soft40_formula_both_paths(self):
        best, score = self.expected_soft()
        for anytime_path in (False, True):
            move, note = self.run_choice(bot, anytime_path, 3, nosafe_soft=40.0)
            self.assertEqual(move, best, f'anytime={anytime_path}')
            self.assertAlmostEqual(float(note.split('score=')[1].split()[0]), round(score, 2), places=6)
            self.assertEqual(candidates_in(note), 7)
            self.assertIn(' nosafe', note)

    def test_soft_can_take_a_riskier_move_for_value(self):
        # lam 5: h2h4 (rule 1.5, risk 0.4) beats every 0.3 king move; lam 40 does not
        self.assertEqual(self.run_choice(bot, False, 3, nosafe_soft=5.0)[0], 'h2h4')
        self.assertEqual(self.expected_soft(5.0)[0], 'h2h4')
        self.assertNotEqual(self.expected_soft(40.0)[0], 'h2h4')

    def test_no_completed_world_keeps_safe_v8(self):
        # h2h4's rule score 5 beats its extra 40 x 0.1 risk penalty: without values the soft rule
        # alone would play it; the fallback keeps safe_v8's choice (best rule score at risk 0.3)
        rules = dict(self.RULE, h2h4=5.0)
        soft_only = max(rules, key=lambda u: rules[u] - 40.0 * self.RISK[u])
        self.assertEqual(soft_only, 'h2h4')
        for anytime_path in (False, True):
            ours = self.run_choice(bot, anytime_path, 0, rules, nosafe_soft=40.0)
            theirs = self.run_choice(V8.bot, anytime_path, 0, rules)
            self.assertEqual(ours[0], theirs[0], f'anytime={anytime_path}')
            self.assertEqual(ours[1].replace(' nosafe', ''), theirs[1])
            self.assertEqual(ours[0], 'e1f2')
            self.assertEqual(candidates_in(ours[1]), 4)
        # with values the soft rule does play h2h4 here
        self.assertEqual(self.run_choice(bot, False, 3, rules, nosafe_soft=40.0)[0], 'h2h4')

    def test_with_values_v8_differs_only_by_the_soft_rule(self):
        # v8 takes the best min-risk move; the soft rule may leave the 0.3 set (here it does not)
        theirs = self.run_choice(V8.bot, False, 3)
        self.assertEqual(theirs[0], max(('e1d1', 'e1d2', 'e1f1', 'e1f2'),
                                        key=lambda u: self.RULE[u] + 4.0 * self.VALUE[u]))


class ReweightEdgeTests(unittest.TestCase):
    MOVES = [chess.Move.from_uci(u) for u in ('e1d1', 'e1d2', 'e1e2', 'e1f1', 'e1f2', 'h2h3', 'h2h4')]

    def risks(self, weights, worlds_fens=None, **on):
        tracker, belief = position(weights)
        if worlds_fens:
            belief.particles = [FowBoard(f) for f in worlds_fens]
        worlds = belief.sample_weighted(24)
        with patch.dict(bot.WEIGHTS, on):
            search = Search(float('inf'), bot.WEIGHTS, bot.VALUES, reuse=True)
            return bot.risk_check(search, belief, worlds, self.MOVES, chess.WHITE, 24, 150.0)

    def test_zero_weight_is_floored_not_divided_by_zero(self):
        risks, _, exact = self.risks((0.4, 0.3, 0.3), check_world_weight=0.0)
        self.assertTrue(exact)
        self.assertLess(risks[chess.Move.from_uci('h2h3')], 1e-5)   # the check world nearly vanishes
        self.assertAlmostEqual(risks[chess.Move.from_uci('e1d1')], 0.5, places=5)

    def test_all_worlds_in_check_leave_risks_unchanged(self):
        fens = ['k3r3/8/8/8/8/8/7P/4K3 w - - 0 1', '1k2r3/8/8/8/8/8/7P/4K3 w - - 0 1',
                'k3r3/8/8/8/8/8/6PP/4K3 w - - 0 1']
        fens[2] = 'k3r3/8/8/8/8/8/7P/4K3 w - - 0 1'
        one = self.risks((0.5, 0.3, 0.2), fens, check_world_weight=1.0)[0]
        three = self.risks((0.5, 0.3, 0.2), fens, check_world_weight=3.0)[0]
        for move in self.MOVES:
            self.assertAlmostEqual(one[move], three[move], places=12)

    def test_cut_exact_pass_keeps_the_reweighted_draw_risks(self):
        calls = []
        real = Search.risks

        def cut_second(search, moves, worlds, side):
            calls.append(len(worlds))
            risks, done = real(search, moves, worlds, side)
            return (risks, done) if len(calls) == 1 else (risks, max(0, done - 1))

        tracker, belief = position((0.4, 0.3, 0.3))
        worlds = belief.sample_weighted(24)
        with patch.dict(bot.WEIGHTS, check_world_weight=2.0), patch.object(Search, 'risks', cut_second):
            search = Search(float('inf'), bot.WEIGHTS, bot.VALUES, reuse=True)
            risks, done, exact = bot.risk_check(search, belief, worlds, self.MOVES, chess.WHITE, 24, 150.0)
        self.assertFalse(exact)
        self.assertEqual(len(calls), 2)
        expected, _ = real(Search(float('inf'), bot.WEIGHTS, bot.VALUES), self.MOVES,
                           bot.reweight_checks(worlds, chess.WHITE, 2.0), chess.WHITE)
        self.assertEqual(risks, expected)


class RandomNoSafeParityTests(unittest.TestCase):
    def test_random_no_safe_positions_match_safe_v8(self):
        rng = random.Random(9412)
        found = tries = 0
        while found < 40 and tries < 3000:
            tries += 1
            case = random_no_safe_case(rng)
            if case is None:
                continue
            true, view, worlds, weights = case
            results = []
            for module in (bot, V8.bot):
                tracker = module.ObservationTracker(chess.WHITE, int(true.clean_castling_rights()))
                tracker.observe(view)
                belief = module.BeliefTracker(chess.WHITE, rng=random.Random(tries))
                belief.particles = [w.copy(stack=False) for w in worlds]
                belief.weights = list(weights)
                settings = {**FIXED, **(OFF if module is bot else {})}
                with patch.dict(module.WEIGHTS, settings):
                    rng_move = random.Random(tries)
                    move, note = module.choose_move(tracker, belief, rng_move, 5, 150.0)
                results.append((move.uci() if move else None, note, rng_move.getstate(), belief.rng.getstate()))
            ours, theirs = results
            if ' nosafe' not in ours[1]:
                self.assertEqual(ours, theirs)
                continue
            found += 1
            self.assertEqual((ours[0], ours[1].replace(' nosafe', ''), ours[2], ours[3]), theirs)
        self.assertGreaterEqual(found, 40, f'only {found} no-safe positions in {tries} tries')


class SafeV8ParityTests(unittest.TestCase):
    LIMITS = dict(pimc_max_worlds=6, pimc_max_candidates=10, pimc_depth=2)

    def self_play(self, module, side, seed, plies=120):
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
                # an aggressive random opponent: checks and captures first, so hidden checks happen
                pushy = [m for m in moves if board.is_capture(m) or board.gives_check(m)]
                move = other.choice(pushy if pushy and other.random() < 0.6 else moves)
            board.push(move)
            enemy_king = board.king(not board.turn)
            if enemy_king is not None and board.is_attacked_by(board.turn, enemy_king):
                break
        return played, rng.getstate(), belief.rng.getstate()

    def test_self_play_matches_safe_v8(self):
        with patch.dict(bot.WEIGHTS, **OFF, **self.LIMITS), \
                patch.dict(V8.bot.WEIGHTS, self.LIMITS), \
                patch('time.monotonic', return_value=100.0):
            decisions = nosafe = 0
            for side, seed in ((chess.WHITE, 51), (chess.BLACK, 52), (chess.WHITE, 53), (chess.BLACK, 54),
                               (chess.WHITE, 55), (chess.BLACK, 56)):
                ours = self.self_play(bot, side, seed)
                theirs = self.self_play(V8.bot, side, seed)
                nosafe += sum(' nosafe' in note for _, note in ours[0])
                stripped = ([(move, note.replace(' nosafe', '')) for move, note in ours[0]], ours[1], ours[2])
                self.assertEqual(stripped, theirs, f'side {side} seed {seed}')
                decisions += len(ours[0])
            self.assertGreater(decisions, 60)
            # (the no-safe branch is covered by RandomNoSafeParityTests and NoSafeTests)


class ProtocolTests(unittest.TestCase):
    def test_stdout_only_ready_and_move_and_weights_on_stderr(self):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--set', 'pimc_belief_seconds=0.9', '--seed', '1'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[1], r'^move [a-h][1-8][a-h][1-8][qrbn]?$')
        self.assertIn('[safe_v22] weights: queen_grab=2 grab_rook=2 grab_minor=1', result.stderr)
        self.assertIn('pimc_belief_seconds=0.9', result.stderr)
        self.assertIn('check_world_weight=', result.stderr)
        self.assertIn('nosafe_kingpen=', result.stderr)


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
