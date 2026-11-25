"""safe_v19 tests (task 4.29): safe_v19 = safe_v13 + grab_calib (calibrated capture risk).

1. FilesTests: every file except bot.py and the test files is byte-identical to safe_v13's; bot.py
   differs from safe_v13's only in the documented lines (docstring paragraph, the grab_calib weight,
   grab_calibrated(), the calib flag and term in score_move, log prefix, argparse description,
   'grab_calib' at the end of the weights line).
2. WeightsTests: WEIGHTS equal safe_v13's plus grab_calib = 2 (read in two separate processes,
   because both folders use the same module names).
3. CalibTests: the calibration table at its boundaries; exact score changes for N/B/R/Q captures of
   cheaper pieces (= the decision bench's GC variant: -k x (c(s) - s) x gap, s = hung / alive); no
   change for equal or dearer targets, pawn captures, king captures, quiet moves, the no-belief path,
   or when every board is dead (early return); grab_calib = 0 equals the bot without the term on
   random positions.
4. ProtocolTests: stdout only ready/move; the weights line says [safe_v19] and grab_calib=2, and
   grab_calib=0 with --set grab_calib=0.
"""
import json
import random
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
V13 = HERE.parent / 'safe_v13'

V19_DOC = ('"""safe_v19: safe_v13 + capture risk calibrated to real arena results (grab_calib, task 4.29). Only this one rule was added.\n'
           'When we capture a cheaper piece with a more valuable one, the bot subtracts points by s, "the share of possible boards where this piece is won after the capture" (grab rule). On arena positions\n'
           's is too small: for such captures chosen by the bot, the piece was really captured back 7% of the time when s = 0, 38% when 0 < s < 0.25, and 83% when 0.25–0.75 (decision bench training set).\n'
           'The new rule subtracts a further grab_calib × (calibrated share − s) × value difference; the calibration table is just the 0.07 / 0.38 / 0.83 / 1 above.\n'
           'With grab_calib = 0, it is exactly the same as safe_v13.\n'
           '\n')
CALIB_FN = '''def grab_calibrated(share):
    """safe_v19 (task 4.29): the true hang rate of safe_v13's chosen N/B/R/Q captures of a cheaper
    piece on arena positions (decision bench TRAIN eps_r0, 785 captures), by the share of rule-sample
    boards where the capturing piece can then be won at once."""
    if share == 0:
        return 0.07
    if share < 0.25:
        return 0.38
    if share < 0.75:
        return 0.83
    return 1.0


'''
# (safe_v19 text, safe_v13 text): the only other changes in bot.py
BOT_CHANGES = [
    ("    'grab_minor': 1.0,\n"
     "    # safe_v19 (task 4.29; 0 = safe_v13): a N/B/R/Q capture of a cheaper piece also costs\n"
     "    # grab_calib x (calibrated(s) - s) x gap, s = the hung share above; calibrated = the true hang\n"
     "    # rate of such chosen captures on arena positions (0.07 / 0.38 / 0.83 / 1.0, grab_calibrated).\n"
     "    'grab_calib': 2.0,\n",
     "    'grab_minor': 1.0,\n"),
    (CALIB_FN + 'def score_move(', 'def score_move('),
    ("    grab = 0.0\n"
     "    calib = False  # safe_v19 grab_calib: a N/B/R/Q capture of a cheaper piece (never the king)\n",
     "    grab = 0.0\n"),
    ("                grab = WEIGHTS['grab_minor']\n"
     "            calib = bool(WEIGHTS['grab_calib']) and moving.piece_type in (\n"
     "                chess.QUEEN, chess.ROOK, chess.KNIGHT, chess.BISHOP)\n",
     "                grab = WEIGHTS['grab_minor']\n"),
    ("        if (grab or calib) and loss_on_square(child, move.to_square, side) > 0:\n",
     "        if grab and loss_on_square(child, move.to_square, side) > 0:\n"),
    ("    if calib:\n"
     "        share = hung / (n - dead)\n"
     "        score -= WEIGHTS['grab_calib'] * (grab_calibrated(share) - share) * gap\n"
     "    if moved:\n",
     "    if moved:\n"),
    ("print(f'[safe_v19] {message}'", "print(f'[safe_v13] {message}'"),
    ("description='Fog of War PIMC bot (safe_v19: v13 + calibrated capture risk, grab_calib)')",
     "description='Fog of War PIMC bot (safe_v13: v12 + exact speed-ups of the search and the belief)')"),
    ("        'repeat_reply', 'fog_miss_them_capture', 'workers', 'grab_calib')))",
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
        self.assertTrue(text.startswith(head + V19_DOC), 'docstring paragraph')
        text = head + '"""' + text[len(head + V19_DOC):]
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
    def test_weights_equal_safe_v13_plus_grab_calib(self):
        ours, theirs = weights(HERE), weights(V13)
        self.assertEqual(ours.pop('grab_calib'), 2.0)
        self.assertNotIn('grab_calib', theirs)
        self.assertEqual(ours, theirs)


def delta(fen, uci, worlds, k=2.0):
    """score_move with grab_calib = k minus score_move with grab_calib = 0 (same view, sample)."""
    board = FowBoard(fen)
    side = board.turn
    view = observation(board, side)
    sample = [FowBoard(f) for f in worlds]
    move = chess.Move.from_uci(uci)
    if not board.is_pseudo_legal(move):
        raise AssertionError(f'{uci} is not pseudo-legal in {fen}')
    with patch.dict(bot.WEIGHTS, {'grab_calib': 0.0}):
        base = bot.score_move(board, move, side, view, sample)
    with patch.dict(bot.WEIGHTS, {'grab_calib': k}):
        new = bot.score_move(board, move, side, view, sample)
    return new - base


def expected(share, gap, k=2.0):
    return -k * (bot.grab_calibrated(share) - share) * gap


class CalibTests(unittest.TestCase):
    # Knight e3 takes the pawn on d5; a pawn on e6 defends d5 in some worlds.
    KNIGHT = '7k/8/8/3p4/8/4N3/8/4K3 w - - 0 1'
    KNIGHT_DEF = '7k/8/4p3/3p4/8/4N3/8/4K3 w - - 0 1'

    def test_default_and_table(self):
        self.assertEqual(bot.WEIGHTS['grab_calib'], 2.0)
        for share, value in ((0, 0.07), (0.0, 0.07), (1e-9, 0.38), (0.1, 0.38), (0.2499, 0.38),
                             (0.25, 0.83), (0.5, 0.83), (0.7499, 0.83), (0.75, 1.0), (1.0, 1.0)):
            self.assertEqual(bot.grab_calibrated(share), value, share)

    def test_knight_takes_pawn(self):
        gap = 3 - 1
        for hung_worlds, total in ((0, 4), (1, 5), (1, 3), (2, 3), (3, 3)):
            worlds = [self.KNIGHT_DEF] * hung_worlds + [self.KNIGHT] * (total - hung_worlds)
            with self.subTest(hung=hung_worlds, total=total):
                self.assertAlmostEqual(delta(self.KNIGHT, 'e3d5', worlds), expected(hung_worlds / total, gap),
                                       places=12)
        # the weight scales the term
        worlds = [self.KNIGHT_DEF] + [self.KNIGHT] * 9
        self.assertAlmostEqual(delta(self.KNIGHT, 'e3d5', worlds, k=0.5), expected(0.1, gap, k=0.5), places=12)

    def test_rook_bishop_queen(self):
        rook = '7k/8/8/3p4/8/8/8/3RK3 w - - 0 1'
        rook_def = '7k/8/4p3/3p4/8/8/8/3RK3 w - - 0 1'
        self.assertAlmostEqual(delta(rook, 'd1d5', [rook_def, rook, rook, rook]), expected(0.25, 4), places=12)
        bishop = '7k/8/8/3p4/8/8/6B1/4K3 w - - 0 1'
        bishop_def = '7k/8/4p3/3p4/8/8/6B1/4K3 w - - 0 1'
        self.assertAlmostEqual(delta(bishop, 'g2d5', [bishop_def, bishop]), expected(0.5, 2), places=12)
        queen = '7k/3r4/8/8/8/8/8/3QK3 w - - 0 1'          # Qd1xd7 (rook), gap 4
        queen_def = '7k/3r4/5n2/8/8/8/8/3QK3 w - - 0 1'    # a knight on f6 retakes on d7
        self.assertAlmostEqual(delta(queen, 'd1d7', [queen_def, queen, queen]), expected(1 / 3, 4), places=12)
        self.assertAlmostEqual(delta(queen, 'd1d7', [queen]), expected(0.0, 4), places=12)

    def test_dead_worlds_are_not_counted(self):
        # The black rook on e8 takes our king on e1 in world 1 once the knight has left e3 (the
        # knight blocks the e-file); that world is dead and not in the share's denominator.
        fen = '7k/8/8/3p4/8/4N3/8/4K3 w - - 0 1'
        dead = '4r2k/8/8/3p4/8/4N3/8/4K3 w - - 0 1'
        hung = '7k/8/4p3/3p4/8/4N3/8/4K3 w - - 0 1'
        self.assertAlmostEqual(delta(fen, 'e3d5', [dead, hung, fen]), expected(0.5, 2), places=12)
        # every world dead: score_move returns unsafe_king before any term
        self.assertEqual(delta(fen, 'e3d5', [dead, dead]), 0.0)

    def test_no_change(self):
        cases = [
            ('7k/8/8/3n4/8/4N3/8/4K3 w - - 0 1', 'e3d5', ['7k/8/4p3/3n4/8/4N3/8/4K3 w - - 0 1']),  # N x N
            ('7k/8/8/3b4/8/4N3/8/4K3 w - - 0 1', 'e3d5', ['7k/8/4p3/3b4/8/4N3/8/4K3 w - - 0 1']),  # N x B
            ('7k/8/8/3q4/8/8/8/3RK3 w - - 0 1', 'd1d5', ['7k/8/4p3/3q4/8/8/8/3RK3 w - - 0 1']),    # R x Q
            ('7k/8/8/3r4/8/8/8/3RK3 w - - 0 1', 'd1d5', ['7k/8/4p3/3r4/8/8/8/3RK3 w - - 0 1']),    # R x R
            ('7k/8/8/3p4/4P3/8/8/4K3 w - - 0 1', 'e4d5', ['7k/8/4p3/3p4/4P3/8/8/4K3 w - - 0 1']),  # pawn
            ('3k4/8/8/8/8/8/8/3RK3 w - - 0 1', 'd1d8', ['3k4/8/8/8/8/8/8/3RK3 w - - 0 1']),        # king
            ('7k/8/8/3p4/8/4N3/8/4K3 w - - 0 1', 'e3c4', ['7k/8/4p3/3p4/8/4N3/8/4K3 w - - 0 1']),  # quiet
        ]
        for fen, uci, worlds in cases:
            with self.subTest(fen=fen, uci=uci):
                self.assertEqual(delta(fen, uci, worlds), 0.0)
        self.assertEqual(delta(self.KNIGHT, 'e3d5', []), 0.0)  # no-belief path

    def test_zero_equals_no_term_on_random_positions(self):
        """grab_calib = 0 gives the same score as the bot with the term removed (safe_v13's code,
        rebuilt from bot.py by undoing the documented changes and run in its own namespace)."""
        source = (HERE / 'bot.py').read_text(encoding='utf-8')
        for new, old in BOT_CHANGES[2:6]:
            source = source.replace(new, old)
        namespace = {'__name__': '_safe_v13_score_move'}
        exec(compile(source, 'bot_v13_rebuilt', 'exec'), namespace)
        rng = random.Random(29)
        compared = 0
        for board in random_positions(60, seed=30):
            side = board.turn
            view = observation(board, side)
            sample = [board.copy(stack=False)]
            moves = list(board.generate_pseudo_legal_moves())
            for move in rng.sample(moves, min(6, len(moves))):
                with patch.dict(bot.WEIGHTS, {'grab_calib': 0.0}):
                    ours = bot.score_move(board, move, side, view, sample)
                theirs = namespace['score_move'](board, move, side, view, sample)
                self.assertEqual(ours, theirs, f'{board.fen()} {move}')
                compared += 1
        self.assertGreater(compared, 200)


def random_positions(count, seed, max_plies=60):
    rng = random.Random(seed)
    found = []
    while len(found) < count:
        board = FowBoard()
        for _ in range(rng.randrange(2, max_plies)):
            moves = list(board.generate_pseudo_legal_moves())
            if not moves or board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
            captures = [m for m in moves if board.is_capture(m)]
            board.push(rng.choice(captures) if captures and rng.random() < 0.3 else rng.choice(moves))
        if board.king(chess.WHITE) is not None and board.king(chess.BLACK) is not None:
            found.append(board)
    return found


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

    def test_weights_line_shows_grab_calib(self):
        err = self.run_bot()
        self.assertIn('[safe_v19] weights: queen_grab=2', err)
        self.assertIn('fog_miss_them_capture=0.06 workers=2 grab_calib=2', err)
        self.assertIn('[safe_v19] worker pool: 2 processes', err)
        self.assertIn('workers=2 grab_calib=0', self.run_bot('--set', 'grab_calib=0'))


if __name__ == '__main__':
    unittest.main()
