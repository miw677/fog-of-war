"""safe_v31 tests (task 4.43): safe_v31 = safe_v30 + the champion clone's move prior (clone_prior.py;
WEIGHTS prior_weight 0 and prior_floor -7 by default). Plan: logs/task443_plan.md. Run build.sh first.
1. FilesTests: every file of safe_v30 except bot.py and README.md is byte-identical here; bot.py rebuilds
   safe_v30's exactly from the documented changes; README.md = a new section + safe_v30's README; the
   new files are cc_core.py, policy.onnx, policy.json (= bots/cc_v1's), clone_prior.py and this file.
   The inherited FilesTests / WeightsTests are skipped (the chain is this exact rebuild plus safe_v30's
   own suite).
2. WeightsTests: WEIGHTS equal safe_v30's plus prior_weight 0 and prior_floor -7.
3. SoftmaxTests: the log-softmax over our candidates (numpy reference, promotions share one index,
   Black mirrored, a non-finite score raises).
4. AdvisorTests: no model / no observation / no moves -> None; the network sees cc_core's encoding
   rounded to 1/255 (as the training data); an error turns the advisor off, logged once.
5. ChooseTests (fake network): prior_weight 0 ignores the advisor (same move and note, the network is
   not called); a strong prior plays the clone's favourite and logs it; a weak prior does not beat a
   free queen; a strong prior cannot override the risk filter; a broken network = no prior.
6. ProtocolTests: stdout only ready/move; the weights line; with the model the prior is logged; a
   missing or broken model still plays.
"""
import json
import math
import os
import random
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
import numpy as np

import bot
import cc_core
import clone_prior
import fastsearch
from belief import BeliefTracker
from referee import FowBoard, observation
from uniform_random import ObservationTracker, candidates

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v30'
CLONE = HERE.parent / 'cc_v1'
CHANGED_FILES = {'bot.py', 'README.md'}
NEW_FILES = {'cc_core.py', 'clone_prior.py', 'policy.onnx', 'policy.json', 'test_v31.py'}
# (safe_v31 text, safe_v30 text) per changed file, each new text occurs once
CHANGES = {
    'bot.py': [
('#!/usr/bin/env python3\n"""safe_v31: safe_v30 + "advice from the champion network" (task 4.43, plan logs/task443_plan.md).\nThe champion network (the policy network of bots/cc_v1: trained by imitation on the public replays of Greek Gift, number one in the arena) reads what we have seen so far\n(cc_core.Memory) and scores each move; clone_prior.Advisor turns the scores into log probabilities over our own candidate moves.\nIn choose_move, after the rule score (and the P_TH term), each candidate gets prior_weight x max(log p, prior_floor) added, so moves the champion\nlikes get into the shortlist of the PIMC search; the king risk filter and the search are unchanged. prior_weight defaults to 0 (exactly the same as safe_v30,\nthe model is not even loaded). After any network error, it is not used again in that game (logged once to stderr), and the bot plays as safe_v30.\n\nsafe_v30: safe_v29 + the "king aimed at by hidden pieces" term kd_qr / kd_minor at the search leaves (task 4.40).\nWhen the search on each possible board reaches a leaf, it also subtracts: kd_qr x (the number of enemy queens and rooks that attack the 9 squares around our king and that we\n', '#!/usr/bin/env python3\n"""safe_v30: safe_v29 + the "king aimed at by hidden pieces" term kd_qr / kd_minor at the search leaves (task 4.40).\nWhen the search on each possible board reaches a leaf, it also subtracts: kd_qr x (the number of enemy queens and rooks that attack the 9 squares around our king and that we\n'),
('import pst\nimport clone_prior\n\n', 'import pst\n\n'),
("    'kd_minor': 0.0,\n    # safe_v31 (task 4.43): rule score += prior_weight x max(log p, prior_floor), p = the champion\n    # clone's probability of the move among our candidates (clone_prior.py). 0 = safe_v30 exactly\n    # (the model is not even loaded). A443 uses 0.2 (one rule point is about one pawn).\n    'prior_weight': 0.0,\n    'prior_floor': -7.0,\n}\n", "    'kd_minor': 0.0,\n}\n"),
("def log(message):\n    print(f'[safe_v31] {message}', file=sys.stderr, flush=True)\n\n", "def log(message):\n    print(f'[safe_v30] {message}', file=sys.stderr, flush=True)\n\n"),
('POOL = None  # safe_v12: workers.Pool, made in main() (None: search on one core, as safe_v11)\nADVISOR = None  # safe_v31: clone_prior.Advisor for this game, made in main() (None: no prior)\n\n', 'POOL = None  # safe_v12: workers.Pool, made in main() (None: search on one core, as safe_v11)\n\n'),
("        return fallback, f'PIMC ranking deadline legal={len(moves)} ranked={len(scores)}'\n    # safe_v31 (task 4.43): the champion clone's prior (clone_prior.py), after a complete rule ranking\n    # and before the shortlist. Every rule fallback below stays safe_v30's move (Codex 443a: a fallback\n    # skips the risk filter, so the prior must not choose it). The advisor does not raise: any error\n    # turns it off for the game (safe_v30's play).\n    prior = None\n    if WEIGHTS['prior_weight'] and ADVISOR is not None:\n        prior = ADVISOR.log_priors(moves)\n        if prior is not None:\n            floor = WEIGHTS['prior_floor']\n            for move in scores:\n                scores[move] += WEIGHTS['prior_weight'] * max(prior[move], floor)\n            ranked = sorted(scores, key=scores.get, reverse=True)\n\n", "        return fallback, f'PIMC ranking deadline legal={len(moves)} ranked={len(scores)}'\n\n"),
("            extra += f' pth={pth.get(chosen, 0.0):.3f} pth_min={min(pth.values()):.3f}'\n        if prior is not None:  # safe_v31: the clone's favourite; the chosen move's probability and rank\n            top = max(prior, key=prior.get)\n            rank = 1 + len({(move.from_square, move.to_square) for move, value in prior.items()\n                            if value > prior[chosen]})  # promotions share one from-to pair\n            extra += f' prior_top={top.uci()} prior_p={math.exp(prior[chosen]):.3f} prior_rank={rank}'\n        return chosen, (f'score={combined[chosen]:.2f} PIMC={result.worlds}/{len(value_worlds)} '\n", "            extra += f' pth={pth.get(chosen, 0.0):.3f} pth_min={min(pth.values()):.3f}'\n        return chosen, (f'score={combined[chosen]:.2f} PIMC={result.worlds}/{len(value_worlds)} '\n"),
("    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v31: safe_v30 + the champion clone move prior)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n", "    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v30: safe_v29 + hidden-attacker king exposure term)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n"),
("        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor', 'prior_weight', 'prior_floor')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n", "        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n"),
("\n    global POOL, ADVISOR\n    if int(WEIGHTS['workers']) > 0 and WEIGHTS['pimc']:\n", "\n    global POOL\n    if int(WEIGHTS['workers']) > 0 and WEIGHTS['pimc']:\n"),
("            POOL = None\n\n    # safe_v31: the clone's ONNX session, after the worker pool has forked (the workers never use it)\n    # and before 'ready' (15 s of setup time; loading takes well under 1 s).\n    policy = clone_prior.load_policy() if WEIGHTS['prior_weight'] else None\n    if policy is not None:\n        log(f'clone prior: onnxruntime {policy.version}, model {clone_prior.model_path()}')\n\n", '            POOL = None\n\n'),
("    tracker = ObservationTracker(side)\n    ADVISOR = clone_prior.Advisor(side == chess.WHITE, policy) if policy is not None else None\n    belief = BeliefTracker(side, max_particles=int(WEIGHTS['particles']),\n", "    tracker = ObservationTracker(side)\n    belief = BeliefTracker(side, max_particles=int(WEIGHTS['particles']),\n"),
('            tracker.observe(line)\n            if ADVISOR is not None:\n                ADVISOR.observe(line)\n            hard_deadline = None\n', '            tracker.observe(line)\n            hard_deadline = None\n'),
],
}


def rebuild(text, changes):
    for new, old in changes:
        if text.count(new) != 1:
            raise AssertionError(f'documented change not found exactly once: {new[:80]!r}')
        text = text.replace(new, old)
    return text


def require_library():
    if not fastsearch.available():
        raise AssertionError(f'libfowcore.so not loaded (run build.sh): {fastsearch.error()}')


def position(fen, worlds=None, seed=0):
    """Tracker and belief for a position (the belief holds the true board unless worlds are given)."""
    board = FowBoard(fen)
    tracker = ObservationTracker(board.turn, int(board.clean_castling_rights()))
    tracker.observe(observation(board, board.turn))
    belief = BeliefTracker(board.turn, rng=random.Random(seed))
    belief.particles = worlds if worlds is not None else [board.copy(stack=False)]
    return board, tracker, belief


class FakePolicy:
    """Stands in for the ONNX network: fixed logits (index -> value, others 0) or an error."""

    def __init__(self, scores=None, fail=False):
        self.scores = scores or {}
        self.fail = fail
        self.inputs = []

    def logits(self, planes):
        self.inputs.append(np.array(planes))
        if self.fail:
            raise RuntimeError('broken network (test)')
        out = np.zeros(clone_prior.N_MOVES, dtype=np.float32)
        for index, value in self.scores.items():
            out[index] = value
        return out


def advisor_for(board, policy):
    """An advisor that has seen the current observation of the side to move."""
    advisor = clone_prior.Advisor(board.turn == chess.WHITE, policy)
    advisor.observe(observation(board, board.turn))
    return advisor


@unittest.skip('safe_v33: covered by test_v33.FilesTests / WeightsTests (exact rebuild of safe_v32) and safe_v32\'s own suite')
class FilesTests(unittest.TestCase):
    def test_other_files_identical(self):
        ours = {p.name for p in HERE.iterdir() if p.is_file() and p.suffix != '.so'}
        theirs = {p.name for p in BASE.iterdir() if p.is_file() and p.suffix != '.so'}
        self.assertLessEqual(ours - theirs, NEW_FILES)
        self.assertLessEqual({'cc_core.py', 'clone_prior.py', 'test_v31.py'}, ours - theirs)
        self.assertEqual(theirs - ours, set())
        for name in sorted(theirs):
            if name in CHANGED_FILES or name.startswith('test_'):
                continue
            self.assertEqual((HERE / name).read_bytes(), (BASE / name).read_bytes(), name)

    def test_bot_rebuilds_base(self):
        for name, pairs in CHANGES.items():
            self.assertEqual(rebuild((HERE / name).read_text(encoding='utf-8'), pairs),
                             (BASE / name).read_text(encoding='utf-8'), name)

    def test_readme_keeps_base(self):
        ours = (HERE / 'README.md').read_text(encoding='utf-8')
        theirs = (BASE / 'README.md').read_text(encoding='utf-8')
        self.assertTrue(ours.startswith('# safe_v31: '))
        self.assertTrue(ours.endswith('\n\n' + theirs))

    def test_clone_files_are_cc_v1s(self):
        self.assertEqual((HERE / 'cc_core.py').read_bytes(), (CLONE / 'cc_core.py').read_bytes())
        for name in ('policy.onnx', 'policy.json'):
            if (HERE / name).exists() or (CLONE / name).exists():
                self.assertEqual((HERE / name).read_bytes(), (CLONE / name).read_bytes(), name)


@unittest.skip('safe_v33: covered by test_v33.FilesTests / WeightsTests (exact rebuild of safe_v32) and safe_v32\'s own suite')
class WeightsTests(unittest.TestCase):
    def test_weights(self):
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); import bot; '
                'print(json.dumps(bot.WEIGHTS))')
        ours = json.loads(subprocess.run([sys.executable, '-c', code, str(HERE)], capture_output=True,
                                         text=True, check=True, cwd=HERE).stdout)
        theirs = json.loads(subprocess.run([sys.executable, '-c', code, str(BASE)], capture_output=True,
                                           text=True, check=True, cwd=BASE).stdout)
        self.assertEqual(ours.pop('prior_weight'), 0.0)
        self.assertEqual(ours.pop('prior_floor'), -7.0)
        self.assertEqual(ours, theirs)


class SoftmaxTests(unittest.TestCase):
    def test_normalised_and_equal_to_numpy(self):
        board = FowBoard()
        _, moves = candidates(observation(board, chess.WHITE), chess.WHITE, int(board.clean_castling_rights()))
        logits = np.random.default_rng(3).normal(size=clone_prior.N_MOVES).astype(np.float32)
        result = clone_prior.log_softmax_over(moves, logits, True)
        self.assertEqual(set(result), set(moves))
        scores = np.array([logits[cc_core.move_index(m, True)] for m in moves], dtype=np.float64)
        expected = scores - scores.max() - np.log(np.exp(scores - scores.max()).sum())
        for move, value in zip(moves, expected):
            self.assertAlmostEqual(result[move], value, places=9)
        self.assertAlmostEqual(sum(math.exp(v) for v in result.values()), 1.0, places=9)

    def test_promotions_share_one_index(self):
        board = FowBoard('8/P6k/8/8/8/8/8/K7 w - - 0 1')
        _, moves = candidates(observation(board, chess.WHITE), chess.WHITE, 0)
        promotions = [m for m in moves if m.promotion]
        self.assertEqual(len(promotions), 4)
        index = cc_core.move_index(promotions[0], True)
        result = clone_prior.log_softmax_over(moves, FakePolicy({index: 3.0}).logits(None), True)
        self.assertEqual(len({result[m] for m in promotions}), 1)
        distinct = {cc_core.move_index(m, True): result[m] for m in moves}
        self.assertAlmostEqual(sum(math.exp(v) for v in distinct.values()), 1.0, places=9)

    def test_black_is_mirrored(self):
        board = FowBoard()
        board.push(chess.Move.from_uci('e2e4'))
        _, moves = candidates(observation(board, chess.BLACK), chess.BLACK, int(board.clean_castling_rights()))
        e7e5 = chess.Move.from_uci('e7e5')
        self.assertIn(e7e5, moves)
        index = chess.E2 * 64 + chess.E4  # e7e5 seen from Black's side
        result = clone_prior.log_softmax_over(moves, FakePolicy({index: 20.0}).logits(None), False)
        self.assertEqual(max(result, key=result.get), e7e5)
        self.assertGreater(math.exp(result[e7e5]), 0.99)

    def test_not_finite_raises(self):
        board = FowBoard()
        _, moves = candidates(observation(board, chess.WHITE), chess.WHITE, 0)
        logits = np.zeros(clone_prior.N_MOVES, dtype=np.float32)
        logits[cc_core.move_index(moves[0], True)] = np.nan
        with self.assertRaises(ValueError):
            clone_prior.log_softmax_over(moves, logits, True)


class AdvisorTests(unittest.TestCase):
    def test_no_policy_is_off(self):
        advisor = clone_prior.Advisor(True, None)
        self.assertTrue(advisor.off)
        advisor.observe(observation(FowBoard(), chess.WHITE))
        self.assertIsNone(advisor.log_priors([chess.Move.from_uci('e2e4')]))

    def test_none_before_first_observation_or_without_moves(self):
        advisor = clone_prior.Advisor(True, FakePolicy())
        self.assertIsNone(advisor.log_priors([chess.Move.from_uci('e2e4')]))
        advisor.observe(observation(FowBoard(), chess.WHITE))
        self.assertIsNone(advisor.log_priors([]))
        self.assertFalse(advisor.off)

    def test_network_input_is_the_rounded_encoding(self):
        board = FowBoard()
        policy = FakePolicy()
        advisor = clone_prior.Advisor(True, policy)
        line = [observation(board, chess.WHITE)]
        board.push(chess.Move.from_uci('e2e4'))
        line.append(observation(board, chess.WHITE))
        board.push(chess.Move.from_uci('d7d5'))
        line.append(observation(board, chess.WHITE))
        memory = cc_core.Memory(True)
        for view in line:
            advisor.observe(view)
            memory.update(view)
        _, moves = candidates(line[-1], chess.WHITE, int(board.clean_castling_rights()))
        self.assertIsNotNone(advisor.log_priors(moves))
        expected = (np.rint(cc_core.encode(memory).astype(np.float64) * 255.0) / 255.0).astype(np.float32)
        self.assertTrue(np.array_equal(policy.inputs[-1], expected))
        self.assertEqual(advisor.memory.ply, 2)

    def test_network_error_turns_it_off_once(self):
        advisor = advisor_for(FowBoard(), FakePolicy(fail=True))
        moves = [chess.Move.from_uci('e2e4'), chess.Move.from_uci('d2d4')]
        with patch.object(clone_prior, 'log') as logged:
            self.assertIsNone(advisor.log_priors(moves))
            self.assertIsNone(advisor.log_priors(moves))
        self.assertTrue(advisor.off)
        self.assertEqual(logged.call_count, 1)
        self.assertIn('inference failed', logged.call_args[0][0])

    def test_bad_observation_turns_it_off(self):
        advisor = clone_prior.Advisor(True, FakePolicy())
        with patch.object(clone_prior, 'log') as logged:
            advisor.observe('?' * 10)
        self.assertTrue(advisor.off)
        self.assertEqual(logged.call_count, 1)
        advisor.observe(observation(FowBoard(), chess.WHITE))
        self.assertIsNone(advisor.log_priors([chess.Move.from_uci('e2e4')]))

    def test_rounding_is_the_datasets(self):
        # tools/cc_dataset.quantize: rint(planes.astype(float64) * 255). A memory value of 0.9 gives
        # 229 (a float32 product would give 230).
        view = list(observation(FowBoard(), chess.WHITE))
        view[chess.E5] = 'p'
        advisor = clone_prior.Advisor(True, FakePolicy())
        advisor.observe(''.join(view))
        view[chess.E5] = '?'
        advisor.observe(''.join(view))
        planes = cc_core.encode(advisor.memory)
        self.assertAlmostEqual(float(planes[14, 4, 4]), 0.9, places=6)
        self.assertEqual(clone_prior.network_input(advisor.memory)[14, 4, 4], np.float32(229) / np.float32(255))
        self.assertEqual(int(np.rint(planes.astype(np.float64) * 255.0)[14, 4, 4]), 229)

    def test_missing_or_broken_model_gives_none(self):
        with patch.object(clone_prior, 'log'):
            self.assertIsNone(clone_prior.load_policy(HERE / 'no_such_model.onnx'))
            self.assertIsNone(clone_prior.load_policy(HERE / 'README.md'))


class ChooseTests(unittest.TestCase):
    """choose_move with the prior: bot.ADVISOR set by hand (main() normally makes it)."""

    def setUp(self):
        require_library()
        self.saved = bot.ADVISOR

    def tearDown(self):
        bot.ADVISOR = self.saved

    def decide(self, fen, policy, worlds=None, seed=0, **weights):
        board, tracker, belief = position(fen, worlds)
        bot.ADVISOR = advisor_for(board, policy) if policy is not None else None
        with patch.dict(bot.WEIGHTS, **weights):
            return bot.choose_move(tracker, belief, random.Random(seed), 5)

    def test_weight_zero_ignores_the_advisor(self):
        fen = 'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3'
        favourite = chess.Move.from_uci('a2a3')
        policy = FakePolicy({cc_core.move_index(favourite, True): 30.0})
        with_advisor = self.decide(fen, policy, workers=0, pimc_anytime=0, deterministic=1)
        without = self.decide(fen, None, workers=0, pimc_anytime=0, deterministic=1)
        self.assertEqual(with_advisor, without)
        self.assertEqual(policy.inputs, [])
        self.assertNotIn('prior_', with_advisor[1])

    def test_strong_prior_plays_the_clone_favourite(self):
        fen = 'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3'
        favourite = chess.Move.from_uci('h2h3')
        policy = FakePolicy({cc_core.move_index(favourite, True): 30.0})
        move, note = self.decide(fen, policy, workers=0, pimc_anytime=0, deterministic=1, prior_weight=5.0)
        self.assertEqual(move, favourite)
        self.assertIn('prior_top=h2h3 prior_p=1.000 prior_rank=1', note)
        self.assertEqual(len(policy.inputs), 1)

    def test_small_prior_does_not_override_material(self):
        # A free queen: the search value (about 9 pawns) beats a weak prior for a quiet move.
        fen = '7k/8/8/3q4/8/8/8/K2R4 w - - 0 1'
        quiet = chess.Move.from_uci('a1b1')
        policy = FakePolicy({cc_core.move_index(quiet, True): 3.0})
        move, note = self.decide(fen, policy, workers=0, pimc_anytime=0, deterministic=1, prior_weight=0.2)
        self.assertEqual(move.uci(), 'd1d5')
        self.assertIn('prior_top=a1b1', note)
        self.assertIn('prior_rank=2', note)  # only a1b1 is above it

    def test_ranking_deadline_fallback_is_safe_v30s_move(self):
        # Codex 443a P1: no time left after the rule ranking -> the rule fallback, never the prior's.
        fen = 'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3'
        favourite = chess.Move.from_uci('h2h3')
        policy = FakePolicy({cc_core.move_index(favourite, True): 30.0})
        board, tracker, belief = position(fen)
        bot.ADVISOR = advisor_for(board, policy)
        with patch.dict(bot.WEIGHTS, prior_weight=5.0, noise=0):
            move, note = bot.choose_move(tracker, belief, random.Random(0), 5, budget=0.0)
        bot.ADVISOR = None
        with patch.dict(bot.WEIGHTS, prior_weight=5.0, noise=0):
            plain, plain_note = bot.choose_move(tracker, belief, random.Random(0), 5, budget=0.0)
        self.assertIn('PIMC ranking deadline', note)
        self.assertEqual(move, plain)
        self.assertNotEqual(move, favourite)
        self.assertEqual(policy.inputs, [])

    def test_later_fallbacks_are_safe_v30s_move(self):
        # The prior was applied, then the risk check gives nothing: the fallback is the rule move.
        fen = 'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3'
        favourite = chess.Move.from_uci('h2h3')
        for patched in ({'return_value': ({}, 0, False)}, {'side_effect': RuntimeError('test')}):
            policy = FakePolicy({cc_core.move_index(favourite, True): 30.0})
            board, tracker, belief = position(fen)
            results = []
            for advisor in (advisor_for(board, policy), None):
                bot.ADVISOR = advisor
                with patch.dict(bot.WEIGHTS, prior_weight=5.0, noise=0, workers=0), \
                        patch.object(bot, 'risk_check', **patched), patch.object(bot, 'log'):
                    results.append(bot.choose_move(tracker, belief, random.Random(0), 5))
            (move, note), (plain, _) = results
            self.assertIn('rule fallback', note)
            self.assertEqual(move, plain)
            self.assertNotEqual(move, favourite)
            self.assertEqual(len(policy.inputs), 1)  # the prior was computed, but not used

    def test_prior_cannot_override_the_risk_filter(self):
        # As test_pimc's veto test: the hidden bishop a5 attacks e1; h1h8 leaves the king capturable.
        fen = '4k3/8/8/b7/8/8/8/4K2R w - - 0 1'
        truth = FowBoard(fen)
        hanging = chess.Move.from_uci('h1h8')
        policy = FakePolicy({cc_core.move_index(hanging, True): 30.0})
        move, note = self.decide(fen, policy, worlds=[truth.copy(stack=False) for _ in range(24)],
                                 prior_weight=5.0, pimc_candidates=1, noise=0)
        truth.push(move)
        self.assertNotEqual(move, hanging)
        self.assertFalse(truth.is_attacked_by(chess.BLACK, truth.king(chess.WHITE)))
        self.assertIn('risk=0.000/24', note)

    def test_broken_network_plays_like_no_prior(self):
        fen = 'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3'
        with patch.object(clone_prior, 'log'):
            broken = self.decide(fen, FakePolicy(fail=True), workers=0, pimc_anytime=0, deterministic=1,
                                 prior_weight=0.2)
        plain = self.decide(fen, None, workers=0, pimc_anytime=0, deterministic=1, prior_weight=0.2)
        self.assertEqual(broken, plain)


class ProtocolTests(unittest.TestCase):
    def start(self, *extra, policy=None):
        env = dict(os.environ)
        if policy is not None:
            env['CC_POLICY'] = str(policy)
        return subprocess.Popen([sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1', *extra],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, cwd=HERE, env=env)

    def play_two_moves(self, *extra, policy=None):
        """White's first two moves (Black answers with its first legal move); stdout lines, stderr."""
        process = self.start(*extra, policy=policy)
        watchdog = threading.Timer(90, process.kill)  # Codex 443a: a hung bot fails the test, not the run
        watchdog.start()
        board = FowBoard()
        out = []
        try:
            process.stdin.write(f'fow\nw 180 2\n{observation(board, chess.WHITE)}\n180.0\n')
            process.stdin.flush()
            out.append(process.stdout.readline().strip())
            out.append(process.stdout.readline().strip())
            board.push(chess.Move.from_uci(out[-1].split()[1]))
            process.stdin.write(observation(board, chess.WHITE) + '\n')
            board.push(next(iter(board.legal_moves)))
            process.stdin.write(observation(board, chess.WHITE) + '\n179.0\n')
            process.stdin.flush()
            out.append(process.stdout.readline().strip())
            process.stdin.close()
            process.stdin = None  # communicate() must not touch the closed pipe (Codex 443a)
            rest, err = process.communicate(timeout=60)
        except Exception:
            process.kill()
            raise
        finally:
            watchdog.cancel()
        out += [line for line in rest.splitlines() if line.strip()]
        return out, err

    def check_stdout(self, out):
        self.assertEqual(out[0], 'ready')
        self.assertEqual(len(out), 3, out)
        for line in out[1:]:
            self.assertRegex(line, r'^move [a-h][1-8][a-h][1-8][qrbn]?$')

    def test_default_weights_line_and_no_model(self):
        require_library()
        out, err = self.play_two_moves()
        self.check_stdout(out)
        self.assertIn(f'[{HERE.name}] weights: queen_grab=2', err)  # safe_v33: the running bot's prefix
        self.assertIn(' kd_qr=0 kd_minor=0 prior_weight=0 prior_floor=-7', err)  # safe_v33: more weights follow
        self.assertNotIn('clone prior', err)
        self.assertNotIn('prior_top=', err)

    def test_prior_with_the_model(self):
        require_library()
        if not (HERE / 'policy.onnx').exists():
            self.skipTest('no policy.onnx yet (copied from bots/cc_v1 after training)')
        out, err = self.play_two_moves('--set', 'prior_weight=0.2')
        self.check_stdout(out)
        self.assertIn(' prior_weight=0.2 prior_floor=-7', err)  # safe_v33: more weights follow
        self.assertIn(f'[{HERE.name}] clone prior: onnxruntime', err)  # safe_v33: the running bot's prefix
        self.assertIn('prior_top=', err)
        self.assertNotIn('Traceback', err)

    def test_missing_model_still_plays(self):
        require_library()
        out, err = self.play_two_moves('--set', 'prior_weight=0.2', policy=HERE / 'no_such_model.onnx')
        self.check_stdout(out)
        self.assertIn('no model at', err)
        self.assertNotIn('prior_top=', err)

    def test_broken_model_still_plays(self):
        require_library()
        out, err = self.play_two_moves('--set', 'prior_weight=0.2', policy=HERE / 'README.md')
        self.check_stdout(out)
        self.assertIn('cannot use the model', err)
        self.assertNotIn('prior_top=', err)


if __name__ == '__main__':
    unittest.main()
