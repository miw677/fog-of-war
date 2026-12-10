"""safe_v34 tests (task 4.49): safe_v34 = safe_v33 + WEIGHTS opp_net (0 = policy.onnx, exactly safe_v33;
1 = opp_policy.onnx, the v2 clone fine-tuned on arena teams' moves). Plan: logs/task449_plan.md.
Run build.sh first. Some tests need the training data (data/opp/...) or the arena replays (skipped without).
1. FilesTests: every non-test file of safe_v33 except bot.py and README.md is byte-identical here (so
   opp_clone.py, clone_prior.py, cc_core.py and referee.py: the encoder of the training data); bot.py
   rebuilds safe_v33's exactly from the documented changes; new files: opp_policy.onnx, opp_policy.json
   and this file. The older test files only change the log prefix [safe_v33] -> [safe_v42]; test_v33.py
   also skips its FilesTests / WeightsTests (this is the chain) and expects ' opp_net=0' at the end of the
   weights line, and so do the weights-line checks of test_v23 (1), test_v28 (1), test_v29 (2) and
   test_v30 (2) (TAIL_FILES; the first A449 chain run found these six, 11:39).
2. WeightsTests: WEIGHTS equal safe_v33's plus opp_net 0.
3. DataTests (review 449): the encoder files have the sha256 values recorded in the training data's
   meta.json (carried in opp_policy.json); opp_clone.planes on replayed boards equals the stored X / 255
   bit for bit (first val games of the training data).
4. NetTests: opp_net=1 -> a MixModel on opp_policy.onnx whose probabilities equal task 4.47's formula with
   an independent 1-thread session of opp_policy.onnx (special positions included); opp_net=0 -> the
   shared policy.onnx session (safe_v33); the two networks differ.
5. FallbackTests: opp_net=1 with the file missing, or opp_net=2 -> the linear model and one log line.
6. ProtocolTests: stdout only ready/move; with opp_net=1 the weights line ends with opp_net=1, the opponent
   model line names opp_policy.onnx and the oppnet= counts rise; by default the line names policy.onnx.
7. PinTests (Codex 449b): opp_policy.onnx has the sha256 of the model the offline gate measured
   (data/opp/pop_v1/policy.onnx, 715783e8...), and opp_policy.json describes that export.
"""
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
import numpy as np

import bot
import clone_prior
import opp_clone
import opponent_model
import opponent_weights
import test_v33
from referee import FowBoard
from test_v33 import SPECIAL, independent_mix, rebuild

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v33'
ROOT = Path(os.path.expanduser('~/FogOfWar'))
NET = HERE / 'opp_policy.onnx'
CHANGED_FILES = {'bot.py', 'README.md'}
NEW_FILES = {'opp_policy.onnx', 'opp_policy.json', 'test_v34.py'}
SKIP = ("@unittest.skip('safe_v34: covered by test_v34.FilesTests / WeightsTests (exact rebuild of safe_v33) "
        "and safe_v33\\'s own suite')")
WEIGHTS_OLD = "' prior_weight=0.2 prior_floor=-7 opp_clone_mix=0.5 opp_clone_eps=0.01\\n', err)"
WEIGHTS_NEW = ("' prior_weight=0.2 prior_floor=-7 opp_clone_mix=0.5 opp_clone_eps=0.01 opp_net=0\\n', err)"
               "  # safe_v34: opp_net follows")
TAIL_OLD = "opp_clone_eps=0.01\\n'"
TAIL_NEW = "opp_clone_eps=0.01 opp_net=0\\n'"
TAIL_FILES = {'test_v23.py': 1, 'test_v28.py': 1, 'test_v29.py': 2, 'test_v30.py': 2}  # weights-line checks
PIN = '715783e8841b0bf210e2272925ce4ef81cd2d3e76b04890949e449d4930f585e'  # the gate's model (task 4.49 step 3)
# (safe_v34 text, safe_v33 text), each new text occurs once
CHANGES = {
    'bot.py': [
('#!/usr/bin/env python3\n"""safe_v34: safe_v33 + an opponent network made for guessing the moves of arena players (task 4.49, plan logs/task449_plan.md).\nWith opp_net=1 (set in matches and in the upload ZIP), the opponent model of the belief uses opp_policy.onnx: version 2 of the champion network, fine-tuned on the moves of the opponents of Greek Gift (the arena\nteams); the input is exactly the same as in safe_v33 (opp_clone.planes); with opp_net=0 (default) it uses policy.onnx, the same as safe_v33\nin every way. The mix ratio and eps are still set by opp_clone_mix / opp_clone_eps. Not one character of opp_clone.py or clone_prior.py was changed.\n\nsafe_v33: safe_v32 + "the champion network guesses the opponent moves" in the belief (task 4.48, plan logs/task448_plan.md).\nWhen the opponent makes a move we cannot see, the belief gives each possible move a probability. Before, it used only the linear model (opponent_weights.py,\n', '#!/usr/bin/env python3\n"""safe_v33: safe_v32 + "the champion network guesses the opponent moves" in the belief (task 4.48, plan logs/task448_plan.md).\nWhen the opponent makes a move we cannot see, the belief gives each possible move a probability. Before, it used only the linear model (opponent_weights.py,\n'),
("    'opp_clone_eps': 0.01,   # safe_v33: the clone's own uniform mixture in opp_model=3 (task 4.47: 0.01)\n    # safe_v34 (task 4.49): the network of opp_model=3: 0 = policy.onnx (the v2 clone, exactly safe_v33),\n    # 1 = opp_policy.onnx (the clone fine-tuned on arena teams' moves). Matches and the ZIP set it.\n    'opp_net': 0,\n    # safe_v6: the PIMC search knows that checks from hidden squares are often missed\n", "    'opp_clone_eps': 0.01,   # safe_v33: the clone's own uniform mixture in opp_model=3 (task 4.47: 0.01)\n    # safe_v6: the PIMC search knows that checks from hidden squares are often missed\n"),
('_clone_warned = False\nOPP_NET_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), \'opp_policy.onnx\')\n_opp_net = None\n_opp_net_loaded = False\n\n\ndef opponent_network():\n    """safe_v34: (ONNX policy or None, model file) for opp_model=3. opp_net=0: opp_clone.shared_policy()\n    (policy.onnx, as safe_v33); opp_net=1: opp_policy.onnx in its own session (opp_clone.THREADS threads),\n    made once per process after the worker pool has forked. Another opp_net value raises ValueError."""\n    global _opp_net, _opp_net_loaded\n    net = WEIGHTS[\'opp_net\']\n    if net == 0:\n        return opp_clone.shared_policy(), str(clone_prior.model_path())\n    if net != 1:\n        raise ValueError(f\'opp_net={net!r} (use 0 or 1)\')\n    if not _opp_net_loaded:\n        _opp_net_loaded = True\n        _opp_net = clone_prior.load_policy(OPP_NET_FILE, threads=opp_clone.THREADS)\n    return _opp_net, OPP_NET_FILE\n\n', '_clone_warned = False\n\n'),
("            raise ValueError(f'opp_clone_mix={mix}, opp_clone_eps={eps} (both must be in [0, 1])')\n        policy, model_file = opponent_network()\n        if policy is None:\n", "            raise ValueError(f'opp_clone_mix={mix}, opp_clone_eps={eps} (both must be in [0, 1])')\n        policy = opp_clone.shared_policy()\n        if policy is None:\n"),
("        if policy is None:\n            raise ValueError(f'no opponent network ({model_file})')\n        mixed = opp_clone.MixModel(linear, policy, mix, eps)\n", "        if policy is None:\n            raise ValueError('no opponent network')\n        mixed = opp_clone.MixModel(linear, policy, mix, eps)\n"),
("            log(f'opponent model: linear + clone (mix {mix:g}, eps {eps:g}, {opp_clone.THREADS} threads, '\n                f'model {model_file})')\n        return mixed\n", "            log(f'opponent model: linear + clone (mix {mix:g}, eps {eps:g}, {opp_clone.THREADS} threads, '\n                f'model {clone_prior.model_path()})')\n        return mixed\n"),
("def log(message):\n    print(f'[safe_v42] {message}', file=sys.stderr, flush=True)\n\n", "def log(message):\n    print(f'[safe_v33] {message}', file=sys.stderr, flush=True)\n\n"),
("    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v34: safe_v33 + an opponent network for arena teams)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n", "    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v33: safe_v32 + the clone in the belief opponent model)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n"),
("        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor', 'prior_weight', 'prior_floor',\n        'opp_clone_mix', 'opp_clone_eps', 'opp_net')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n", "        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor', 'prior_weight', 'prior_floor',\n        'opp_clone_mix', 'opp_clone_eps')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n"),
],
}


def linear_pairs(board):
    return opponent_model.move_probabilities(board, opponent_weights.WEIGHTS, opponent_weights.EPS)


@unittest.skip('safe_v35: replaced by test_v35 (exact rebuild of safe_v34; pin of the pop_v2 network) and safe_v34\'s own suite')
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

    def test_bot_rebuilds_base(self):
        for name, pairs in CHANGES.items():
            self.assertEqual(rebuild((HERE / name).read_text(encoding='utf-8'), pairs),
                             (BASE / name).read_text(encoding='utf-8'), name)

    def test_readme_keeps_base(self):
        ours = (HERE / 'README.md').read_text(encoding='utf-8')
        theirs = (BASE / 'README.md').read_text(encoding='utf-8')
        self.assertTrue(ours.startswith('# safe_v34: '))
        self.assertTrue(ours.endswith('\n\n' + theirs))

    def test_older_tests_change_only_the_prefix(self):
        for path in sorted(BASE.glob('test_*.py')):
            theirs = path.read_text(encoding='utf-8')
            if path.name == 'test_v33.py':
                self.assertEqual(theirs.count(WEIGHTS_OLD), 1)
                theirs = theirs.replace(WEIGHTS_OLD, WEIGHTS_NEW)
                for cls in ('class FilesTests(unittest.TestCase):', 'class WeightsTests(unittest.TestCase):'):
                    self.assertEqual(theirs.count(cls), 1)
                    theirs = theirs.replace(cls, SKIP + '\n' + cls)
            if path.name in TAIL_FILES:
                self.assertEqual(theirs.count(TAIL_OLD), TAIL_FILES[path.name], path.name)
                theirs = theirs.replace(TAIL_OLD, TAIL_NEW)
            ours = (HERE / path.name).read_text(encoding='utf-8')
            self.assertEqual(ours.replace('[safe_v42]', '[safe_v33]'), theirs, path.name)


@unittest.skip('safe_v35: replaced by test_v35 (exact rebuild of safe_v34; pin of the pop_v2 network) and safe_v34\'s own suite')
class PinTests(unittest.TestCase):
    """Codex 449b: the network file is the one the offline gate measured."""

    def test_network_is_the_gate_model(self):
        self.assertEqual(hashlib.sha256(NET.read_bytes()).hexdigest(), PIN)

    def test_json_describes_that_export(self):
        meta = json.loads((HERE / 'opp_policy.json').read_text())
        self.assertEqual(meta['config']['data'], 'data/opp/pop_v1')
        self.assertEqual(meta['config']['init']['path'], 'data/cc/gg_v2/run1/model.pt')
        self.assertEqual((meta['epoch'], meta['val']['n'], meta['test']['n']), (2, 41174, 44188))


@unittest.skip('safe_v41: covered by test_v41.FilesTests / WeightsTests (exact rebuild of safe_v35) and safe_v35\'s own suite')
class WeightsTests(unittest.TestCase):
    def test_weights(self):
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); import bot; '
                'print(json.dumps(bot.WEIGHTS))')
        ours = json.loads(subprocess.run([sys.executable, '-c', code, str(HERE)], capture_output=True,
                                         text=True, check=True, cwd=HERE).stdout)
        theirs = json.loads(subprocess.run([sys.executable, '-c', code, str(BASE)], capture_output=True,
                                           text=True, check=True, cwd=BASE).stdout)
        self.assertEqual(ours.pop('opp_net'), 0)
        self.assertEqual(ours, theirs)


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads((HERE / 'opp_policy.json').read_text())['data_meta']  # cc_train.py export key
        cls.built_with = data.get('cc_core') or {}
        out = (data.get('settings') or {}).get('out')
        cls.folder = ROOT / out if out else None

    def test_encoder_is_the_training_encoder(self):
        def sha(name):
            return hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        self.assertEqual(sha('cc_core.py'), self.built_with['sha256'])
        self.assertEqual(sha('referee.py'), self.built_with['referee_sha256'])
        self.assertEqual(sha('opp_clone.py'), self.built_with['opp_clone_sha256'])
        self.assertEqual(sha('clone_prior.py'), self.built_with['clone_prior_sha256'])

    def test_planes_equal_the_stored_samples(self):
        if self.folder is None or not (self.folder / 'val.npz').exists():
            self.skipTest('no training data on this machine')
        meta = json.loads((self.folder / 'meta.json').read_text())
        with np.load(self.folder / 'val.npz') as f:
            X, ply, game = f['X'], f['ply'], f['game']
        checked = 0
        for index in sorted(set(game.tolist()))[:12]:
            row = meta['games'][index]
            replay = json.loads((ROOT / row['file']).read_text())
            wanted = {int(ply[r]): r for r in np.flatnonzero(game == index)}
            board = FowBoard()
            for j, frame in enumerate(replay['frames'][1:]):
                if j in wanted:
                    stored = X[wanted[j]].astype(np.float32) / np.float32(255.0)
                    self.assertTrue(np.array_equal(opp_clone.planes(board, j), stored), (row['id'], j))
                    checked += 1
                board.push(chess.Move.from_uci(frame['move']))
        self.assertGreater(checked, 200)


class NetBase(unittest.TestCase):
    """setUp / tearDown / build for NetTests and FallbackTests (no tests of its own)."""

    def setUp(self):
        self.saved = dict(bot.WEIGHTS)
        bot._clone_warned = bot._clone_announced = False

    def tearDown(self):
        bot.WEIGHTS.clear()
        bot.WEIGHTS.update(self.saved)

    def build(self, net):
        bot.WEIGHTS['opp_model'] = 3
        bot.WEIGHTS['opp_net'] = net
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            model = bot.opponent_move_model()
        return model, err.getvalue()


class NetTests(NetBase):
    def test_opp_net_1_uses_the_new_network(self):
        model, err = self.build(1)
        self.assertIsInstance(model, opp_clone.MixModel)
        self.assertEqual((model.mix, model.eps, model.calls, model.off), (0.5, 0.01, 0, False))
        self.assertIn(f'[safe_v42] opponent model: linear + clone (mix 0.5, eps 0.01, 2 threads, model {NET})', err)
        reference = clone_prior.Policy(NET)
        boards = [(FowBoard(), 0)] + [(FowBoard(fen), 30 + i) for i, fen in enumerate(SPECIAL)]
        worst = 0.0
        for board, ply in boards:
            model.ply = ply
            ours = dict(model(board))
            expected = independent_mix(board, ply, reference)
            self.assertEqual(set(ours), set(expected))
            self.assertAlmostEqual(sum(ours.values()), 1.0, delta=1e-9)
            worst = max(worst, max(abs(ours[m] - expected[m]) for m in ours))
        self.assertLess(worst, 1e-5)
        self.assertFalse(model.off)

    def test_opp_net_0_is_safe_v33(self):
        model, err = self.build(0)
        self.assertIsInstance(model, opp_clone.MixModel)
        self.assertIs(model.policy, opp_clone.shared_policy())
        self.assertIn(f'2 threads, model {clone_prior.model_path()})', err)

    def test_the_networks_differ(self):
        planes = opp_clone.planes(FowBoard(), 0)
        new = clone_prior.Policy(NET).logits(planes)
        old = clone_prior.Policy(clone_prior.model_path()).logits(planes)
        self.assertGreater(float(np.abs(new - old).max()), 1e-3)


class FallbackTests(NetBase):
    def check_linear(self, model, err, text):
        self.assertTrue(callable(model))
        self.assertNotIsInstance(model, opp_clone.MixModel)
        self.assertEqual(err.count('opponent network off'), 1, err)
        self.assertIn(text, err)
        board = FowBoard()
        self.assertEqual(model(board), linear_pairs(board))

    def test_missing_file_gives_the_linear_model(self):
        saved = (bot._opp_net, bot._opp_net_loaded)
        try:
            bot._opp_net, bot._opp_net_loaded = None, False
            with patch.object(bot, 'OPP_NET_FILE', str(HERE / 'no_such_net.onnx')):
                model, err = self.build(1)
            self.check_linear(model, err, 'no_such_net.onnx')
        finally:
            bot._opp_net, bot._opp_net_loaded = saved

    def test_bad_opp_net_gives_the_linear_model(self):
        model, err = self.build(2)
        self.check_linear(model, err, 'opp_net=2')


class ProtocolTests(unittest.TestCase):
    play = test_v33.ProtocolTests.play
    check_stdout = test_v33.ProtocolTests.check_stdout

    def test_opp_net_1(self):
        out, err = self.play('--set', 'prior_weight=0.2', '--set', 'opp_model=3', '--set', 'opp_net=1')
        self.check_stdout(out)
        self.assertIn('[safe_v42] weights: queen_grab=2', err)
        self.assertIn(' opp_model=3 ', err)
        self.assertIn(' prior_weight=0.2 prior_floor=-7 opp_clone_mix=0.5 opp_clone_eps=0.01 opp_net=1 engine_w=0 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.8 engine_share=0.3 engine_order=0 trap_veto=0\n', err)
        self.assertIn(f'[safe_v42] opponent model: linear + clone (mix 0.5, eps 0.01, 2 threads, model {NET})', err)
        counts = [int(x) for x in re.findall(r' oppnet=(\d+)', err)]
        self.assertEqual(len(counts), 3, err[-2000:])
        self.assertGreater(counts[-1], 0)
        self.assertEqual(counts, sorted(counts))
        self.assertNotRegex(err, r' oppnet=\d+off')
        self.assertNotIn('Traceback', err)
        self.assertNotIn('opponent network off', err)

    def test_default_names_policy_onnx(self):
        out, err = self.play('--set', 'prior_weight=0.2', '--set', 'opp_model=3')
        self.check_stdout(out)
        self.assertIn(' opp_clone_eps=0.01 opp_net=0 engine_w=0 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.8 engine_share=0.3 engine_order=0 trap_veto=0\n', err)
        self.assertIn(f"2 threads, model {HERE / 'policy.onnx'})", err)
        self.assertNotIn('opp_policy.onnx', err)
        self.assertNotIn('Traceback', err)


if __name__ == '__main__':
    unittest.main()
