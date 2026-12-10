"""safe_v33 tests (task 4.48): safe_v33 = safe_v32 + the champion clone in the belief's opponent model
(opp_clone.py; WEIGHTS opp_model 3, opp_clone_mix 0.5, opp_clone_eps 0.01). Plan: logs/task448_plan.md.
Run build.sh first. Some tests need the arena replays in ~/FogOfWar/data/arena/live (skipped without).
1. FilesTests: every non-test file of safe_v32 except bot.py, clone_prior.py and README.md is
   byte-identical here; those rebuild safe_v32's exactly from the documented changes; the new files are
   opp_clone.py and this file. (test_v31's FilesTests / WeightsTests are skipped: this is the chain. The
   older test files only change the log prefix [safe_v31] -> [safe_v33].)
2. WeightsTests: WEIGHTS equal safe_v32's plus opp_clone_mix 0.5 and opp_clone_eps 0.01 (opp_model stays
   1: the default plays exactly as safe_v32; A448 and the ZIP's run.sh set opp_model=3).
3. FormulaTests: the planes equal an independent encoding; the mixture equals an independent
   implementation of task 4.47's formula (stored arena boards and special positions: promotions,
   castling, en passant, Black); probabilities cover the pseudo-legal moves and sum to 1; the 2-thread
   session agrees with a 1-thread one.
4. ViewTests: referee.observation(board, mover) equals the arena's frames at every decision.
5. TrackerTests: the ply given to the model is the number of plies played before the opponent's move;
   with opp_model=1 the tracker equals the base tracker with the linear model (particles and weights).
6. FallbackTests: a failing or non-finite network -> the linear model, one log line, no exception, the
   belief keeps its model; bad settings or no network -> the linear model; opp_model=3 -> a MixModel.
7. ProtocolTests: stdout only ready/move; by default no clone opponent model (safe_v32); with
   opp_model=3 the weights line, the opponent model line and oppnet= counts; a missing model still plays
   (linear model, no oppnet=).
"""
import contextlib
import glob
import io
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
import numpy as np

import bot
import cc_core
import clone_prior
import opp_clone
import opponent_model
import opponent_weights
from belief import BeliefTracker as BaseBeliefTracker, board_key
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v32'
ARENA = Path(os.path.expanduser('~/FogOfWar/data/arena/live'))
OUR_TEAM = '8b0249be172f48dfadbb0f7b697fc1b7'
CHANGED_FILES = {'bot.py', 'clone_prior.py', 'README.md'}
NEW_FILES = {'opp_clone.py', 'test_v33.py'}
# (safe_v33 text, safe_v32 text) per changed file, each new text occurs once
CHANGES = {
    'bot.py': [
('#!/usr/bin/env python3\n"""safe_v33: safe_v32 + "the champion network guesses the opponent moves" in the belief (task 4.48, plan logs/task448_plan.md).\nWhen the opponent makes a move we cannot see, the belief gives each possible move a probability. Before, it used only the linear model (opponent_weights.py,\nopp_model=1, still the default); opp_model=3 (set in matches and in the upload ZIP) mixes it half and half with the champion network: the network reads "what the opponent can see on this possible\nboard" (opp_clone.py). Offline, on our arena games, it guesses opponent moves 0.237 nats/move better than the linear model (task 4.47).\nOn a network error it falls back to the linear model for that game (logged once to stderr). safe_v32 = safe_v31 with only the champion network switched to version 2 (policy.onnx).\n\nsafe_v31: safe_v30 + "advice from the champion network" (task 4.43, plan logs/task443_plan.md).\nThe champion network (the policy network of bots/cc_v1: trained by imitation on the public replays of Greek Gift, number one in the arena) reads what we have seen so far\n', '#!/usr/bin/env python3\n"""safe_v31: safe_v30 + "advice from the champion network" (task 4.43, plan logs/task443_plan.md).\nThe champion network (the policy network of bots/cc_v1: trained by imitation on the public replays of Greek Gift, number one in the arena) reads what we have seen so far\n'),
('import clone_prior\nimport opp_clone\nfrom referee import FowBoard\n\n', 'import clone_prior\n\n'),
("    # (a model of safe_v4's own moves, only for a mechanism test).\n    # safe_v33 (task 4.48): 3 = opponent_weights.py mixed with the champion clone (opp_clone.py):\n    # p = opp_clone_mix x [(1 - opp_clone_eps) x p_clone + opp_clone_eps / N] + (1 - opp_clone_mix) x p_linear.\n    # The default stays 1 (safe_v32 exactly); A448 and the ZIP's run.sh set opp_model=3.\n    'opp_model': 1,\n", "    # (a model of safe_v4's own moves, only for a mechanism test).\n    'opp_model': 1,\n"),
("    'opp_eps': -1,           # mixture with the uniform model; < 0: the EPS of the weights file\n    'opp_clone_mix': 0.5,    # safe_v33: the clone's share in opp_model=3 (task 4.47: 0.5)\n    'opp_clone_eps': 0.01,   # safe_v33: the clone's own uniform mixture in opp_model=3 (task 4.47: 0.01)\n    # safe_v6: the PIMC search knows that checks from hidden squares are often missed\n", "    'opp_eps': -1,           # mixture with the uniform model; < 0: the EPS of the weights file\n    # safe_v6: the PIMC search knows that checks from hidden squares are often missed\n"),
('\n    def observe(self, view, deadline=None, hard_deadline=None):\n        # safe_v33: the clone part of the opponent model needs the plies played before the move that\n        # this view follows. observe() first adds 1 to self.ply, so that number is self.ply now.\n        if isinstance(self.move_model, opp_clone.MixModel):\n            self.move_model.ply = self.ply\n        return super().observe(view, deadline, hard_deadline)\n\n', '\n\n'),
("\n\nMODEL_SOURCES = {1: 'opponent_weights', 2: 'opponent_weights_v4', 3: 'opponent_weights'}\n_model_warned = False\n", "\nMODEL_SOURCES = {1: 'opponent_weights', 2: 'opponent_weights_v4'}\n_model_warned = False\n"),
("        if mode not in MODEL_SOURCES:\n            raise ValueError(f'opp_model={mode} (use 0, 1, 2 or 3)')\n        model = importlib.import_module('opponent_model')\n", "        if mode not in MODEL_SOURCES:\n            raise ValueError(f'opp_model={mode} (use 0, 1 or 2)')\n        model = importlib.import_module('opponent_model')\n"),
("            raise ValueError(f'bad probabilities on the start position (sum {total!r})')\n        if mode == 3:\n            return clone_mix_model(move_model)\n        return move_model\n", "            raise ValueError(f'bad probabilities on the start position (sum {total!r})')\n        return move_model\n"),
('        return None\n\n\n_clone_announced = False\n_clone_warned = False\n\n\ndef clone_mix_model(linear):\n    """safe_v33, opp_model=3: the linear move model mixed with the champion clone (opp_clone.MixModel),\n    tried once on the start position like the linear model. If the network or the settings can\'t be\n    used, the linear model alone (opp_model=1 behaviour) and one stderr line per process."""\n    global _clone_announced, _clone_warned\n    try:\n        mix, eps = float(WEIGHTS[\'opp_clone_mix\']), float(WEIGHTS[\'opp_clone_eps\'])\n        if not (0.0 <= mix <= 1.0 and 0.0 <= eps <= 1.0):\n            raise ValueError(f\'opp_clone_mix={mix}, opp_clone_eps={eps} (both must be in [0, 1])\')\n        policy = opp_clone.shared_policy()\n        if policy is None:\n            raise ValueError(\'no opponent network\')\n        mixed = opp_clone.MixModel(linear, policy, mix, eps)\n        board = FowBoard()\n        pairs = mixed(board)\n        moves = set(board.generate_pseudo_legal_moves())\n        total = sum(probability for _, probability in pairs)\n        if (mixed.off or mixed.calls != 1 or len(pairs) != len(moves)\n                or {move for move, _ in pairs} != moves\n                or not all(0.0 <= probability < math.inf for _, probability in pairs)\n                or not abs(total - 1.0) < 1e-6):\n            raise ValueError(f\'bad mixed probabilities on the start position (sum {total!r})\')\n        mixed.calls = 0\n        if not _clone_announced:\n            _clone_announced = True\n            log(f\'opponent model: linear + clone (mix {mix:g}, eps {eps:g}, {opp_clone.THREADS} threads, \'\n                f\'model {clone_prior.model_path()})\')\n        return mixed\n    except Exception as error:\n        if not _clone_warned:\n            _clone_warned = True\n            log(f\'opponent network off ({error!r}); linear opponent model (opp_model=1)\')\n        return linear\n\n', '        return None\n\n'),
("def log(message):\n    print(f'[safe_v33] {message}', file=sys.stderr, flush=True)\n\n", "def log(message):\n    print(f'[safe_v31] {message}', file=sys.stderr, flush=True)\n\n"),
("    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v33: safe_v32 + the clone in the belief opponent model)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n", "    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v31: safe_v30 + the champion clone move prior)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n"),
("        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor', 'prior_weight', 'prior_floor',\n        'opp_clone_mix', 'opp_clone_eps')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n", "        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor', 'prior_weight', 'prior_floor')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n"),
("                 if belief is not None else '')\n        if belief is not None and isinstance(belief.move_model, opp_clone.MixModel):\n            # safe_v33: clone calls so far this game; 'off' once the clone part has switched off\n            stats += f' oppnet={belief.move_model.calls}' + ('off' if belief.move_model.off else '')\n        log(f'move {my_moves}: {move.uci()} {note} clock={clock:.1f}s '\n", "                 if belief is not None else '')\n        log(f'move {my_moves}: {move.uci()} {note} clock={clock:.1f}s '\n"),
],
    'clone_prior.py': [
('\n    One intra-op thread by default: the inference runs in the main process before the world search\n    starts (about 5-10 ms), and the search\'s two worker processes need the cores. safe_v33: the\n    belief\'s opponent model (opp_clone.py) uses its own session with 2 threads (the workers are idle\n    during the belief update); no spinning, so the threads sleep between runs."""\n\n', '\n    One intra-op thread: the inference runs in the main process before the world search starts\n    (about 5-10 ms), and the search\'s two worker processes need the cores."""\n\n'),
('\n    def __init__(self, path, threads=1):\n        import onnxruntime as ort\n', '\n    def __init__(self, path):\n        import onnxruntime as ort\n'),
('        options = ort.SessionOptions()\n        options.intra_op_num_threads = int(threads)\n        options.inter_op_num_threads = 1\n', '        options = ort.SessionOptions()\n        options.intra_op_num_threads = 1\n        options.inter_op_num_threads = 1\n'),
('\ndef load_policy(path=None, threads=1):\n    """A Policy, or None (logged) when the model is missing or cannot be used."""\n', '\ndef load_policy(path=None):\n    """A Policy, or None (logged) when the model is missing or cannot be used."""\n'),
('    try:\n        return Policy(path, threads)\n    except Exception:\n', '    try:\n        return Policy(path)\n    except Exception:\n'),
],
}


def rebuild(text, changes):
    for new, old in changes:
        if text.count(new) != 1:
            raise AssertionError(f'documented change not found exactly once: {new[:80]!r}')
        text = text.replace(new, old)
    return text


def arena_games(count, min_frames=30):
    """The first `count` usable replays of our arena games (sorted by file name)."""
    files = sorted(glob.glob(str(ARENA / 'game_*.json')))
    if not files:
        raise unittest.SkipTest('no arena replays in data/arena/live')
    games = []
    for path in files:
        with open(path) as handle:
            game = json.load(handle)
        if OUR_TEAM in (game.get('whitePlayerId'), game.get('blackPlayerId')) and len(game['frames']) >= min_frames:
            games.append(game)
        if len(games) == count:
            break
    return games


def decisions(game):
    """(board before the move, plies played before it, move, mover colour name) for every move."""
    board = FowBoard()
    for j in range(1, len(game['frames'])):
        move = board.parse_uci(game['frames'][j]['move'])
        yield board.copy(stack=False), j - 1, move, 'white' if board.turn else 'black'
        board.push(move)


def independent_planes(view, white, board, ply):
    """The documented cc_core layout, built here from scratch (no memory planes). float32 planes, then
    float64 before rounding to 1/255 steps, as the dataset (ply 60: float32 0.3 x 255 -> 77, not 76)."""
    planes = np.zeros((cc_core.N_PLANES, 64), dtype=np.float32)
    own, enemy = ('PNBRQK', 'pnbrqk') if white else ('pnbrqk', 'PNBRQK')
    for square, char in enumerate(view):
        s = square if white else square ^ 56
        if char == '?':
            planes[12, s] = 1.0
        elif char == '-':
            planes[13, s] = 1.0
        elif char in own:
            planes[own.index(char), s] = 1.0
        else:
            planes[6 + enemy.index(char), s] = 1.0
    planes[20] = float(board.has_kingside_castling_rights(white))
    planes[21] = float(board.has_queenside_castling_rights(white))
    planes[22] = min(ply, 200) / 200.0
    steps = np.rint(planes.astype(np.float64) * 255.0).astype(np.float32)
    return (steps / np.float32(255.0)).reshape(cc_core.N_PLANES, 8, 8)


def independent_mix(board, ply, policy, mix=0.5, eps=0.01):
    """Task 4.47's MIX formula from scratch: {move: p}."""
    white = board.turn
    linear = dict(opponent_model.move_probabilities(board, opponent_weights.WEIGHTS, opponent_weights.EPS))
    moves = list(board.generate_pseudo_legal_moves())
    logits = policy.logits(independent_planes(observation(board, white), white, board, ply)).astype(np.float64)

    def index(move):
        f, t = (move.from_square, move.to_square) if white else (move.from_square ^ 56, move.to_square ^ 56)
        return f * 64 + t
    values = np.array([logits[index(m)] - (7.0 if m.promotion not in (None, chess.QUEEN) else 0.0) for m in moves])
    exp = np.exp(values - values.max())
    clone = exp / exp.sum()
    n = len(moves)
    return {m: mix * ((1 - eps) * clone[i] + eps / n) + (1 - mix) * linear[m] for i, m in enumerate(moves)}


SPECIAL = [
    '1n2k3/P7/8/8/8/8/8/4K3 w - - 0 40',                                  # promotions, capture-promotions
    '4k3/8/8/8/8/8/p7/1N2K3 b - - 0 40',                                  # Black promotions
    'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 20',                              # castling both ways
    'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 20',                              # Black castling
    'rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3',       # en passant
    'rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3',       # Black en passant
]


def mix_model(policy, mix=0.5, eps=0.01):
    linear_eps = opponent_weights.EPS
    weights = dict(opponent_weights.WEIGHTS)
    return opp_clone.MixModel(lambda board: opponent_model.move_probabilities(board, weights, linear_eps),
                              policy, mix, eps)


class FakePolicy:
    def __init__(self, fail=False, value=0.0):
        self.fail = fail
        self.value = value
        self.calls = 0

    def logits(self, planes):
        self.calls += 1
        if self.fail:
            raise RuntimeError('broken network (test)')
        return np.full(clone_prior.N_MOVES, self.value, dtype=np.float32)


@unittest.skip('safe_v34: covered by test_v34.FilesTests / WeightsTests (exact rebuild of safe_v33) and safe_v33\'s own suite')
class FilesTests(unittest.TestCase):
    def test_other_files_identical(self):
        ours = {p.name for p in HERE.iterdir() if p.is_file() and p.suffix != '.so'}
        theirs = {p.name for p in BASE.iterdir() if p.is_file() and p.suffix != '.so'}
        self.assertEqual(ours - theirs, NEW_FILES)
        self.assertEqual(theirs - ours, set())
        for name in sorted(theirs):
            if name in CHANGED_FILES or name.startswith('test_'):
                continue
            self.assertEqual((HERE / name).read_bytes(), (BASE / name).read_bytes(), name)

    def test_changed_files_rebuild_base(self):
        for name, pairs in CHANGES.items():
            self.assertEqual(rebuild((HERE / name).read_text(encoding='utf-8'), pairs),
                             (BASE / name).read_text(encoding='utf-8'), name)

    def test_readme_keeps_base(self):
        ours = (HERE / 'README.md').read_text(encoding='utf-8')
        theirs = (BASE / 'README.md').read_text(encoding='utf-8')
        self.assertTrue(ours.startswith('# safe_v33: '))
        self.assertTrue(ours.endswith('\n\n' + theirs))


@unittest.skip('safe_v34: covered by test_v34.FilesTests / WeightsTests (exact rebuild of safe_v33) and safe_v33\'s own suite')
class WeightsTests(unittest.TestCase):
    def test_weights(self):
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); import bot; '
                'print(json.dumps(bot.WEIGHTS))')
        ours = json.loads(subprocess.run([sys.executable, '-c', code, str(HERE)], capture_output=True,
                                         text=True, check=True, cwd=HERE).stdout)
        theirs = json.loads(subprocess.run([sys.executable, '-c', code, str(BASE)], capture_output=True,
                                           text=True, check=True, cwd=BASE).stdout)
        self.assertEqual(theirs['opp_model'], 1)
        self.assertEqual(ours.pop('opp_clone_mix'), 0.5)
        self.assertEqual(ours.pop('opp_clone_eps'), 0.01)
        self.assertEqual(ours, theirs)


class FormulaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = opp_clone.shared_policy()
        if cls.policy is None:
            raise unittest.SkipTest('no policy.onnx')
        cls.boards = [(b, ply) for game in arena_games(3) for b, ply, _, _ in decisions(game)][::3]
        cls.boards += [(FowBoard(fen), 2 * (int(fen.split()[-1]) - 1) + (fen.split()[1] == 'b'))
                       for fen in SPECIAL]

    def test_planes_are_the_independent_encoding(self):
        for board, ply in self.boards:
            ours = opp_clone.planes(board, ply)
            self.assertEqual(ours.dtype, np.float32)
            self.assertTrue(np.array_equal(ours, independent_planes(observation(board, board.turn),
                                                                   board.turn, board, ply)), board.fen())

    def test_mixture_equals_the_formula(self):
        model = mix_model(self.policy)
        worst = 0.0
        for board, ply in self.boards:
            model.ply = ply
            ours = dict(model(board))
            expected = independent_mix(board, ply, self.policy)
            self.assertEqual(set(ours), set(expected))
            self.assertEqual(set(ours), set(board.generate_pseudo_legal_moves()))
            self.assertAlmostEqual(sum(ours.values()), 1.0, delta=1e-9)
            worst = max(worst, max(abs(ours[m] - expected[m]) for m in ours))
        self.assertLess(worst, 1e-9)
        self.assertFalse(model.off)
        self.assertEqual(model.calls, len(self.boards))

    def test_underpromotions_get_little(self):
        board = FowBoard(SPECIAL[0])
        model = mix_model(self.policy, mix=1.0, eps=0.0)
        model.ply = 78
        p = dict(model(board))
        queen = p[chess.Move.from_uci('a7a8q')]
        for piece in 'rbn':
            self.assertLess(p[chess.Move.from_uci('a7a8' + piece)], queen * math.exp(-6.9))

    def test_two_threads_agree_with_one(self):
        single = clone_prior.load_policy(threads=1)
        worst = 0.0
        for board, ply in self.boards[:30]:
            planes = opp_clone.planes(board, ply)
            worst = max(worst, float(np.abs(single.logits(planes) - self.policy.logits(planes)).max()))
        self.assertLess(worst, 1e-4)

    def test_model_does_not_change_the_board(self):
        model = mix_model(self.policy)
        for board, ply in self.boards[:20]:
            before = (board.fen(), board.castling_rights, board.ep_square)
            model.ply = ply
            model(board)
            self.assertEqual((board.fen(), board.castling_rights, board.ep_square), before)


class ViewTests(unittest.TestCase):
    def test_observation_is_the_arena_frame(self):
        checked = 0
        for game in arena_games(5):
            for board, ply, _, colour in decisions(game):
                self.assertEqual(observation(board, board.turn), game['frames'][ply][colour], (game['id'], ply))
                checked += 1
        self.assertGreater(checked, 150)


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.saved = dict(bot.WEIGHTS)

    def tearDown(self):
        bot.WEIGHTS.clear()
        bot.WEIGHTS.update(self.saved)

    @staticmethod
    def play_side(tracker, game, side, on_frame=None, deadline=None, max_frames=40):
        """Feed our side's observations of an arena game (the first max_frames frames), with our moves
        recorded as the bot does."""
        colour = 'white' if side == chess.WHITE else 'black'
        frames = game['frames']
        board = FowBoard()
        for j in range(min(len(frames), max_frames)):
            if j > 0:
                move = board.parse_uci(frames[j]['move'])
                if board.turn == side:
                    tracker.record_our_move(move)
                board.push(move)
            if on_frame is not None:
                on_frame(j)
            tracker.observe(frames[j][colour], deadline=None if deadline is None else time.monotonic() + deadline)

    def test_ply_given_to_the_model(self):
        policy = opp_clone.shared_policy()
        if policy is None:
            self.skipTest('no policy.onnx')
        game = arena_games(1)[0]
        side = chess.WHITE if game['whitePlayerId'] == OUR_TEAM else chess.BLACK
        current = [None]
        calls = []

        class Recording(opp_clone.MixModel):
            def __call__(self, board):
                calls.append((current[0], self.ply, board.turn))
                return super().__call__(board)

        bot.WEIGHTS['opp_model'] = 3
        tracker = bot.BeliefTracker(side, rng=random.Random(3))
        self.assertIsInstance(tracker.move_model, opp_clone.MixModel)
        tracker.move_model = Recording(tracker.move_model.linear, policy, 0.5, 0.01)
        self.play_side(tracker, game, side, on_frame=lambda j: current.__setitem__(0, j))
        self.assertGreater(len(calls), 50)
        for frame, ply, turn in calls:
            self.assertEqual(ply, frame - 1)
            self.assertEqual(turn, not side)
        self.assertEqual(tracker.move_model.calls, len(calls))

    def test_opp_model_1_is_the_base_tracker(self):
        bot.WEIGHTS['opp_model'] = 1
        game = arena_games(2)[1]
        side = chess.WHITE if game['whitePlayerId'] == OUR_TEAM else chess.BLACK
        ours = bot.BeliefTracker(side, rng=random.Random(11))
        self.assertNotIsInstance(ours.move_model, opp_clone.MixModel)
        base = BaseBeliefTracker(side, rng=random.Random(11), move_model=ours.move_model,
                                 max_particles=ours.max_particles, stratify=ours.stratify)
        frames = game['frames']
        board = FowBoard()
        colour = 'white' if side == chess.WHITE else 'black'
        for j in range(min(len(frames), 40)):
            if j > 0:
                move = board.parse_uci(frames[j]['move'])
                if board.turn == side:
                    ours.record_our_move(move)
                    base.record_our_move(move)
                board.push(move)
            ours.observe(frames[j][colour])
            base.observe(frames[j][colour])
            self.assertEqual([board_key(b) for b in ours.particles], [board_key(b) for b in base.particles])
            self.assertEqual(ours.weights, base.weights)


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.saved = dict(bot.WEIGHTS)
        bot._clone_warned = False
        bot._clone_announced = False

    def tearDown(self):
        bot.WEIGHTS.clear()
        bot.WEIGHTS.update(self.saved)

    def test_failing_network_gives_the_linear_model(self):
        for policy in (FakePolicy(fail=True), FakePolicy(value=float('nan'))):
            model = mix_model(policy)
            board = FowBoard()
            linear = opponent_model.move_probabilities(board, opponent_weights.WEIGHTS, opponent_weights.EPS)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                first = model(board)
                second = model(board)
            self.assertEqual(first, linear)
            self.assertEqual(second, linear)
            self.assertTrue(model.off)
            self.assertEqual(policy.calls, 1)
            self.assertEqual(err.getvalue().count('[safe_v33 oppnet] clone part failed'), 1)

    def test_belief_keeps_the_model_after_a_network_error(self):
        game = arena_games(1)[0]
        side = chess.WHITE if game['whitePlayerId'] == OUR_TEAM else chess.BLACK
        tracker = bot.BeliefTracker(side, rng=random.Random(2))
        tracker.move_model = mix_model(FakePolicy(fail=True))
        with contextlib.redirect_stderr(io.StringIO()):
            TrackerTests.play_side(tracker, game, side)
        self.assertIsInstance(tracker.move_model, opp_clone.MixModel)
        self.assertTrue(tracker.move_model.off)
        self.assertEqual(tracker.model_failures, 0)
        self.assertTrue(tracker.particles)

    def test_opp_model_3_builds_the_mix(self):
        if opp_clone.shared_policy() is None:
            self.skipTest('no policy.onnx')
        bot.WEIGHTS['opp_model'] = 3
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            model = bot.opponent_move_model()
        self.assertIsInstance(model, opp_clone.MixModel)
        self.assertEqual((model.mix, model.eps, model.calls, model.off), (0.5, 0.01, 0, False))
        self.assertIn('[safe_v42] opponent model: linear + clone (mix 0.5, eps 0.01, 2 threads, model ', err.getvalue())

    def test_bad_settings_or_no_network_give_the_linear_model(self):
        cases = [({'opp_clone_mix': 1.5}, None), ({'opp_clone_eps': -0.1}, None), ({}, 'no network')]
        for settings, missing in cases:
            bot.WEIGHTS.update(self.saved)
            bot.WEIGHTS.update(settings)
            bot.WEIGHTS['opp_model'] = 3
            bot._clone_warned = False
            err = io.StringIO()
            with contextlib.redirect_stderr(err), \
                    patch.object(opp_clone, 'shared_policy', (lambda: None) if missing else opp_clone.shared_policy):
                model = bot.opponent_move_model()
            self.assertTrue(callable(model))
            self.assertNotIsInstance(model, opp_clone.MixModel)
            self.assertIn('opponent network off', err.getvalue())
            board = FowBoard()
            self.assertEqual(model(board), opponent_model.move_probabilities(board, opponent_weights.WEIGHTS,
                                                                             opponent_weights.EPS))


class ProtocolTests(unittest.TestCase):
    def play(self, *extra, policy=None, moves=3):
        """White's first `moves` moves (Black answers with its first legal move); stdout lines, stderr."""
        env = dict(os.environ)
        if policy is not None:
            env['CC_POLICY'] = str(policy)
        process = subprocess.Popen([sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1', *extra],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, cwd=HERE, env=env)
        watchdog = threading.Timer(120, process.kill)
        watchdog.start()
        board = FowBoard()
        out = []
        try:
            process.stdin.write(f'fow\nw 180 2\n{observation(board, chess.WHITE)}\n')
            process.stdin.flush()
            out.append(process.stdout.readline().strip())
            clock = 180.0
            for _ in range(moves):
                process.stdin.write(f'{clock}\n')
                process.stdin.flush()
                out.append(process.stdout.readline().strip())
                board.push(chess.Move.from_uci(out[-1].split()[1]))
                process.stdin.write(observation(board, chess.WHITE) + '\n')
                board.push(next(iter(board.generate_pseudo_legal_moves())))
                process.stdin.write(observation(board, chess.WHITE) + '\n')
                clock -= 1.0
            process.stdin.close()
            process.stdin = None
            rest, err = process.communicate(timeout=60)
        except Exception:
            process.kill()
            raise
        finally:
            watchdog.cancel()
        out += [line for line in rest.splitlines() if line.strip()]
        return out, err

    def check_stdout(self, out, moves=3):
        self.assertEqual(out[0], 'ready')
        self.assertEqual(len(out), moves + 1, out)
        for line in out[1:]:
            self.assertRegex(line, r'^move [a-h][1-8][a-h][1-8][qrbn]?$')

    def test_default_is_safe_v32(self):
        out, err = self.play('--set', 'prior_weight=0.2')
        self.check_stdout(out)
        self.assertIn(' opp_model=1 ', err)
        self.assertNotIn('opponent model: linear + clone', err)
        self.assertNotIn(' oppnet=', err)
        self.assertNotIn('Traceback', err)

    def test_opponent_model_on(self):
        out, err = self.play('--set', 'prior_weight=0.2', '--set', 'opp_model=3')
        self.check_stdout(out)
        self.assertIn('[safe_v42] weights: queen_grab=2', err)
        self.assertIn(' opp_model=3 ', err)
        self.assertIn(' prior_weight=0.2 prior_floor=-7 opp_clone_mix=0.5 opp_clone_eps=0.01 opp_net=0 engine_w=0 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.8 engine_share=0.3 engine_order=0 trap_veto=0\n', err)  # safe_v34: opp_net follows
        self.assertIn('[safe_v42] opponent model: linear + clone (mix 0.5, eps 0.01, 2 threads, model ', err)
        counts = [int(x) for x in __import__('re').findall(r' oppnet=(\d+)', err)]
        self.assertEqual(len(counts), 3, err[-2000:])
        self.assertEqual(counts[0], 0)        # the first move: no opponent move yet
        self.assertGreater(counts[-1], 0)
        self.assertEqual(counts, sorted(counts))
        self.assertNotRegex(err, r' oppnet=\d+off')  # the clone part stayed on
        self.assertNotIn('Traceback', err)
        self.assertNotIn('opponent network off', err)

    def test_missing_model_still_plays(self):
        out, err = self.play('--set', 'prior_weight=0.2', '--set', 'opp_model=3', policy=HERE / 'no_such_model.onnx')
        self.check_stdout(out)
        self.assertIn('no model at', err)
        self.assertIn('opponent network off', err)
        self.assertNotIn(' oppnet=', err)
        self.assertNotIn('Traceback', err)


if __name__ == '__main__':
    unittest.main()
