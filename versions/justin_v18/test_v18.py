"""safe_v18 tests (task 4.27): safe_v18 = safe_v13 with 1000 belief particles (safe_v13: 300).

1. FilesTests: every file except bot.py and the test files is byte-identical to safe_v13's; bot.py
   differs from safe_v13's only in the documented lines (docstring paragraph, particles, log
   prefix, argparse description, 'particles' at the end of the weights line).
2. WeightsTests: WEIGHTS equal safe_v13's except particles (300 -> 1000); read in two separate
   processes, because both folders use the same module names.
3. ProtocolTests: stdout only ready/move; the weights line says [safe_v18] and particles=1000, and
   particles=300 with --set particles=300.
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import chess

from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
V13 = HERE.parent / 'safe_v13'

V18_DOC = ('"""safe_v18: safe_v13 + the belief keeps at most 1000 possible boards (was 300, task 4.27). Only this one number changed.\n'
           'On the 238 held-out arena games (at most 0.4 s per update, about equal to 0.9 s in the arena): true board among the particles 44% -> 59%,\n'
           'unseen enemy king guessed right 45% -> 50%; unseen checks were not found any earlier (all within noise). Belief updates are about 1.8 times slower.\n'
           '\n')
# (safe_v18 text, safe_v13 text): the only other changes in bot.py
BOT_CHANGES = [
    ("    'particles': 1000,       # maximum number of possible boards kept in the belief (safe_v18; safe_v13 has 300)\n",
     "    'particles': 300,        # maximum number of possible boards kept in the belief\n"),
    ("print(f'[safe_v18] {message}'", "print(f'[safe_v13] {message}'"),
    ("description='Fog of War PIMC bot (safe_v18: v13 with 1000 belief particles)')",
     "description='Fog of War PIMC bot (safe_v13: v12 + exact speed-ups of the search and the belief)')"),
    ("        'repeat_reply', 'fog_miss_them_capture', 'workers', 'particles')))",
     "        'repeat_reply', 'fog_miss_them_capture', 'workers')))"),
]


class FilesTests(unittest.TestCase):
    def test_other_files_identical_to_safe_v13(self):
        names = sorted(p.name for p in V13.iterdir()
                       if p.is_file() and p.name != 'bot.py' and not p.name.startswith('test_')
                       and p.suffix in ('.py', '.sh'))
        self.assertIn('belief.py', names)
        self.assertIn('pimc.py', names)
        self.assertIn('run.sh', names)
        for name in names:
            self.assertEqual((HERE / name).read_bytes(), (V13 / name).read_bytes(), name)
        ours = sorted(p.name for p in HERE.iterdir()
                      if p.is_file() and p.name != 'bot.py' and not p.name.startswith('test_')
                      and p.suffix in ('.py', '.sh'))
        self.assertEqual(ours, names)

    def test_bot_py_differs_only_in_documented_lines(self):
        text = (HERE / 'bot.py').read_text(encoding='utf-8')
        head = '#!/usr/bin/env python3\n'
        self.assertTrue(text.startswith(head + V18_DOC), 'docstring paragraph')
        text = head + '"""' + text[len(head + V18_DOC):]
        for new, old in BOT_CHANGES:
            self.assertEqual(text.count(new), 1, new)
            text = text.replace(new, old)
        self.assertEqual(text, (V13 / 'bot.py').read_text(encoding='utf-8'))


def weights(folder):
    result = subprocess.run(
        [sys.executable, '-c', 'import json, bot; print(json.dumps(bot.WEIGHTS, sort_keys=True))'],
        cwd=folder, capture_output=True, text=True, timeout=60, check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


class WeightsTests(unittest.TestCase):
    def test_weights_equal_safe_v13_except_particles(self):
        ours, theirs = weights(HERE), weights(V13)
        self.assertEqual((ours['particles'], theirs['particles']), (1000, 300))
        ours.pop('particles')
        theirs.pop('particles')
        self.assertEqual(ours, theirs)


class ProtocolTests(unittest.TestCase):
    def run_bot(self, *extra):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1', *extra],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[1], r'^move [a-h][1-8][a-h][1-8][qrbn]?$')
        return result.stderr

    def test_weights_line_shows_particles(self):
        err = self.run_bot()
        self.assertIn('[safe_v18] weights: queen_grab=2', err)
        self.assertIn('fog_miss_them_capture=0.06 workers=2 particles=1000', err)
        self.assertIn('[safe_v18] worker pool: 2 processes', err)
        self.assertIn('workers=2 particles=300', self.run_bot('--set', 'particles=300'))


if __name__ == '__main__':
    unittest.main()
