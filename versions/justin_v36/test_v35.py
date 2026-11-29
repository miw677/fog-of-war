"""safe_v35 tests (task 4.49 Amendment 2 (a)): safe_v35 = safe_v34 with opp_policy.onnx / opp_policy.json
replaced by pop_v2's export (the v2 clone fine-tuned on pop_v1's samples plus 30 arena teams' games, every
side except Greek Gift's). The bot code is safe_v34's apart from the version text. Plan: logs/task449_plan.md.
Run build.sh first.
1. FilesTests: every non-test file of safe_v34 except bot.py, README.md, opp_policy.onnx and opp_policy.json
   is byte-identical here; bot.py rebuilds safe_v34's from the version-text changes; the README keeps
   safe_v34's below a safe_v35 section; the older test files only change the log prefix [safe_v34] ->
   [safe_v36], and test_v34.py also skips its FilesTests and PinTests (replaced by this file).
2. WeightsTests: WEIGHTS equal safe_v34's.
3. PinTests: opp_policy.onnx has the sha256 of the model the pop_v2 gate measured (data/opp/pop_v2/
   policy.onnx, 925e3a85...), opp_policy.json describes that export, and the network is not safe_v34's.
test_v34's DataTests (encoder = training encoder; planes = stored samples, here of pop_v2), NetTests,
FallbackTests and ProtocolTests run on this folder (they use their own folder's files).
"""
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

import clone_prior
import opp_clone
from referee import FowBoard
from test_v33 import rebuild

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v34'
NET = HERE / 'opp_policy.onnx'
CHANGED_FILES = {'bot.py', 'README.md', 'opp_policy.onnx', 'opp_policy.json'}
NEW_FILES = {'test_v35.py'}
SKIP = ("@unittest.skip('safe_v35: replaced by test_v35 (exact rebuild of safe_v34; pin of the pop_v2 network) "
        "and safe_v34\\'s own suite')")
SKIPPED_CLASSES = ('class FilesTests(unittest.TestCase):', 'class PinTests(unittest.TestCase):')
PIN = '925e3a85a9766880ebb25b7d16a429f698df0bfd0f20401e9f20f490e2665bd2'  # the pop_v2 gate's model
OLD_PIN = '715783e8841b0bf210e2272925ce4ef81cd2d3e76b04890949e449d4930f585e'  # safe_v34's (pop_v1)
# (safe_v35 text, safe_v34 text), each new text occurs once
CHANGES = {
    'bot.py': [
('#!/usr/bin/env python3\n"""safe_v35: safe_v34 + version 2 of the opponent network (task 4.49 amendment 2, plan logs/task449_plan.md).\n'
 'opp_policy.onnx is replaced by the export of pop_v2: still version 2 of the champion network, fine-tuned on the pop_v1 data plus the arena games of 30 teams (the moves of each\n'
 'side, except those of Greek Gift). The code is exactly the same as safe_v34; only the version text was changed.\n\nsafe_v34:',
 '#!/usr/bin/env python3\n"""safe_v34:'),
("    print(f'[safe_v36] {message}', file=sys.stderr, flush=True)\n",
 "    print(f'[safe_v34] {message}', file=sys.stderr, flush=True)\n"),
("        description='Fog of War PIMC bot (safe_v35: safe_v34 + the pop_v2 opponent network)')\n",
 "        description='Fog of War PIMC bot (safe_v34: safe_v33 + an opponent network for arena teams)')\n"),
],
}


@unittest.skip('safe_v36: covered by test_v36.FilesTests / WeightsTests (exact rebuild of safe_v35) and safe_v35\'s own suite')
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
        self.assertTrue(ours.startswith('# safe_v35: '))
        self.assertTrue(ours.endswith('\n\n' + theirs))

    def test_older_tests_change_only_the_prefix(self):
        for path in sorted(BASE.glob('test_*.py')):
            theirs = path.read_text(encoding='utf-8')
            self.assertNotIn('[safe_v36]', theirs, path.name)
            if path.name == 'test_v34.py':
                for cls in SKIPPED_CLASSES:  # line start only (test_v34 names FilesTests in a string too)
                    self.assertEqual(theirs.count('\n' + cls + '\n'), 1)
                    theirs = theirs.replace('\n' + cls + '\n', '\n' + SKIP + '\n' + cls + '\n')
            ours = (HERE / path.name).read_text(encoding='utf-8')
            self.assertEqual(ours.replace('[safe_v36]', '[safe_v34]'), theirs, path.name)


@unittest.skip('safe_v36: covered by test_v36.FilesTests / WeightsTests (exact rebuild of safe_v35) and safe_v35\'s own suite')
class WeightsTests(unittest.TestCase):
    def test_weights(self):
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); import bot; '
                'print(json.dumps(bot.WEIGHTS))')
        ours = json.loads(subprocess.run([sys.executable, '-c', code, str(HERE)], capture_output=True,
                                         text=True, check=True, cwd=HERE).stdout)
        theirs = json.loads(subprocess.run([sys.executable, '-c', code, str(BASE)], capture_output=True,
                                           text=True, check=True, cwd=BASE).stdout)
        self.assertEqual(ours, theirs)


class PinTests(unittest.TestCase):
    def test_network_is_the_gate_model(self):
        self.assertEqual(hashlib.sha256(NET.read_bytes()).hexdigest(), PIN)

    def test_json_describes_that_export(self):
        meta = json.loads((HERE / 'opp_policy.json').read_text())
        self.assertEqual(meta['config']['data'], 'data/opp/pop_v2')
        self.assertEqual(meta['config']['init']['path'], 'data/cc/gg_v2/run1/model.pt')
        self.assertEqual((meta['epoch'], meta['val']['n'], meta['test']['n']), (3, 53157, 57700))
        self.assertEqual(meta['data_meta']['cc_core'],
                         json.loads((BASE / 'opp_policy.json').read_text())['data_meta']['cc_core'])

    def test_not_safe_v34s_network(self):
        self.assertEqual(hashlib.sha256((BASE / 'opp_policy.onnx').read_bytes()).hexdigest(), OLD_PIN)
        planes = opp_clone.planes(FowBoard(), 0)
        new = clone_prior.Policy(NET).logits(planes)
        old = clone_prior.Policy(BASE / 'opp_policy.onnx').logits(planes)
        self.assertGreater(float(np.abs(new - old).max()), 1e-3)


if __name__ == '__main__':
    unittest.main()
