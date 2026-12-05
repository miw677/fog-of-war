"""safe_v20 tests (task 4.30): safe_v20 = safe_v13 + a positional rule term for quiet moves.

1. FilesTests: every file except bot.py, pst.py and the test files is byte-identical to safe_v13's;
   bot.py differs from safe_v13's only in the documented lines.
2. WeightsTests: WEIGHTS equal safe_v13's plus the five pos_* entries (separate processes).
3. PstTests: table values on known squares, the black mirror, castling deltas.
4. PositionTermTests: the expected signs and sizes (development, centre pawns, castling rights,
   early queen / rook moves, captures and promotions), all-zero weights give 0.
5. ScoreMoveTests: score_move = safe_v13's score_move + position_term at the normal returns, the
   unsafe_king returns unchanged, and all pos_* = 0 equals safe_v13 exactly on random positions.
6. ProtocolTests: stdout only ready/move; the weights line shows the pos_* values.
safe_v23 (task 4.33): this module runs with pos_shield = 0 (module patch, test_v23.py tests it);
FilesTests first undo the documented safe_v23 changes (test_v23.safe_v20_text); WeightsTests
leave out pos_shield, shield_prospect_k and shield_prospect_q.
safe_v25 (task 4.34, = safe_v23 + the safe_v24 change): FilesTests also undo the documented
pimc.py changes (test_v25.PIMC_CHANGES) and skip the new fastsearch.py and build.sh
(test_v23.safe_v20_text undoes the safe_v25 bot.py changes first); WeightsTests drop cpp_search
and cpp_extra.
"""
import importlib.util
import json
import random
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
import pst
from referee import FowBoard, observation
from test_v23 import safe_v20_text
from test_v25 import PIMC_CHANGES, rebuild

HERE = Path(__file__).resolve().parent
V13 = HERE.parent / 'safe_v13'
OFF = {'pos_pst': 0.0, 'pos_rights': 0.0, 'pos_queen': 0.0, 'pos_rook': 0.0}
V20_DOC = '"""safe_v20: safe_v13 + a "position score" for quiet moves (task 4.30). Only one rule was added, to the rule score (score_move); the search is unchanged.\nBefore, with no capture, the search counted only material and all quiet moves scored almost the same, so the bot often moved its rooks and queen back and forth, did not push the center pawns, and gave up castling for nothing\n(of the quiet opening moves of local safe_v13, rook 19% and queen 14%; strong teams 7% and 9%). New rules:\n  - pos_pst: quiet moves (castling included) gain or lose points by the change in the piece-square table (the Simplified Evaluation Function by Michniewski);\n  - pos_rights: a normal king or rook move loses this much for each side of castling rights it gives up;\n  - pos_queen / pos_rook: before we have made pos_early moves, a quiet queen / rook move loses this much, respectively.\nWhen all these weights are 0, it is exactly the same as safe_v13.\n\n'
# (safe_v20 text, safe_v13 text): the only other changes in bot.py (Codex 430c: the whole file
# must reconstruct safe_v13 exactly, so no unlisted change can pass)
BOT_CHANGES = [
    ('from time_manager import deterministic, move_budget\nimport pst\n',
     'from time_manager import deterministic, move_budget\n'),
    ("    'grab_minor': 1.0,\n    # safe_v20 (task 4.30; all 0 = safe_v13): quiet moves get pos_pst x the piece-square-table\n    # change (pst.py); a non-castling king or rook move loses pos_rights per castling side it\n    # gives up; quiet queen / rook moves lose pos_queen / pos_rook before own move pos_early.\n    'pos_pst': 0.5,\n    'pos_rights': 0.3,\n    'pos_queen': 0.15,\n    'pos_rook': 0.1,\n    'pos_early': 15,\n",
     "    'grab_minor': 1.0,\n"),
    ('def position_term(board, move, side, own_moves=None):\n    """safe_v20 (task 4.30): the positional rule term of a move of `side` on the visible board\n    `board` (before the move; its castling rights are ours). own_moves = our moves so far (None:\n    no early-move terms). 0.0 when every pos_* weight is 0."""\n    if not (WEIGHTS[\'pos_pst\'] or WEIGHTS[\'pos_rights\'] or WEIGHTS[\'pos_queen\'] or WEIGHTS[\'pos_rook\']):\n        return 0.0  # Codex 430c: no extra work when the term is off\n    piece = board.piece_at(move.from_square)\n    if piece is None:\n        return 0.0\n    castling = board.is_castling(move)\n    quiet = (not move.promotion and not board.is_en_passant(move)\n             and (castling or board.piece_at(move.to_square) is None))\n    term = 0.0\n    if quiet and WEIGHTS[\'pos_pst\']:\n        term += WEIGHTS[\'pos_pst\'] * pst.quiet_delta(board, move, side)\n    if (WEIGHTS[\'pos_rights\'] and not castling\n            and piece.piece_type in (chess.KING, chess.ROOK)):\n        ours = board.castling_rights & (chess.BB_RANK_1 if side == chess.WHITE else chess.BB_RANK_8)\n        if ours:\n            after = board.copy(stack=False)\n            after.push(move)\n            term -= WEIGHTS[\'pos_rights\'] * chess.popcount(ours & ~after.castling_rights)\n    if (quiet and not castling and own_moves is not None\n            and own_moves < WEIGHTS[\'pos_early\']):\n        if piece.piece_type == chess.QUEEN:\n            term -= WEIGHTS[\'pos_queen\']\n        elif piece.piece_type == chess.ROOK:\n            term -= WEIGHTS[\'pos_rook\']\n    return term\n\n\ndef score_move(board, move, side, view, sample, queen_possible=True, own_moves=None):\n',
     'def score_move(board, move, side, view, sample, queen_possible=True):\n'),
    ("            score += WEIGHTS['check']\n        return score + position_term(board, move, side, own_moves)\n",
     "            score += WEIGHTS['check']\n        return score\n"),
    ("        score -= WEIGHTS['moved_risk'] * sum(tail) / len(tail)\n    return score + position_term(board, move, side, own_moves)\n",
     "        score -= WEIGHTS['moved_risk'] * sum(tail) / len(tail)\n    return score\n"),
    ('                           queen_possible, own_moves=my_moves) \\\n',
     '                           queen_possible) \\\n'),
    ("                                   sample, queen_possible, own_moves=my_moves)\n                        + rng.uniform(0, WEIGHTS['noise']))\n",
     "                                   sample, queen_possible) + rng.uniform(0, WEIGHTS['noise']))\n"),
    ("print(f'[safe_v20] {message}'",
     "print(f'[safe_v13] {message}'"),
    ("description='Fog of War PIMC bot (safe_v20: v13 + positional terms for quiet moves)')",
     "description='Fog of War PIMC bot (safe_v13: v12 + exact speed-ups of the search and the belief)')"),
    ("        'repeat_reply', 'fog_miss_them_capture', 'workers', 'pos_pst', 'pos_rights', 'pos_queen',\n        'pos_rook', 'pos_early')))",
     "        'repeat_reply', 'fog_miss_them_capture', 'workers')))"),
]


def load_safe_v13_bot():
    """bots/safe_v13/bot.py as a separate module; its imports resolve to our byte-identical
    modules (FilesTests)."""
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location('_task430_safe_v13_bot', V13 / 'bot.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = old


V13BOT = load_safe_v13_bot()


@unittest.skip('safe_v28: covered by test_v28.FilesTests / WeightsTests (exact rebuild of safe_v25) and safe_v25\'s own suite')
@unittest.skip('safe_v29: covered by test_v29.FilesTests / WeightsTests (exact rebuild of safe_v28) and safe_v28\'s own suite')
@unittest.skip('safe_v30: covered by test_v30.FilesTests / WeightsTests (exact rebuild of safe_v29) and safe_v29\'s own suite')
@unittest.skip('safe_v31: covered by test_v31.FilesTests / WeightsTests (exact rebuild of safe_v30) and safe_v30\'s own suite')
class FilesTests(unittest.TestCase):
    def test_other_files_identical_to_safe_v13(self):
        names = sorted(p.name for p in V13.iterdir()
                       if p.is_file() and p.name != 'bot.py' and not p.name.startswith('test_')
                       and p.suffix in ('.py', '.sh'))
        for name in names:
            if name == 'pimc.py':  # safe_v25 changed pimc.py (test_v25.PIMC_CHANGES)
                self.assertEqual(rebuild((HERE / name).read_text(encoding='utf-8'), PIMC_CHANGES),
                                 (V13 / name).read_text(encoding='utf-8'))
                continue
            self.assertEqual((HERE / name).read_bytes(), (V13 / name).read_bytes(), name)
        ours = sorted(p.name for p in HERE.iterdir()
                      if p.is_file() and p.name not in ('bot.py', 'pst.py', 'fastsearch.py', 'build.sh')
                      and not p.name.startswith('test_') and p.suffix in ('.py', '.sh'))
        self.assertEqual(ours, names)

    def test_bot_py_differs_only_in_documented_lines(self):
        text = safe_v20_text((HERE / 'bot.py').read_text(encoding='utf-8'))
        head = '#!/usr/bin/env python3\n'
        self.assertTrue(text.startswith(head + V20_DOC), 'docstring paragraph')
        text = head + '"""' + text[len(head + V20_DOC):]
        for new, old in BOT_CHANGES:
            self.assertEqual(text.count(new), 1, new[:80])
            text = text.replace(new, old)
        self.assertEqual(text, (V13 / 'bot.py').read_text(encoding='utf-8'))


def weights(folder):
    result = subprocess.run(
        [sys.executable, '-c', 'import json, bot; print(json.dumps(bot.WEIGHTS, sort_keys=True))'],
        cwd=folder, capture_output=True, text=True, timeout=60, check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


@unittest.skip('safe_v28: covered by test_v28.FilesTests / WeightsTests (exact rebuild of safe_v25) and safe_v25\'s own suite')
@unittest.skip('safe_v29: covered by test_v29.FilesTests / WeightsTests (exact rebuild of safe_v28) and safe_v28\'s own suite')
@unittest.skip('safe_v30: covered by test_v30.FilesTests / WeightsTests (exact rebuild of safe_v29) and safe_v29\'s own suite')
@unittest.skip('safe_v31: covered by test_v31.FilesTests / WeightsTests (exact rebuild of safe_v30) and safe_v30\'s own suite')
class WeightsTests(unittest.TestCase):
    def test_weights_equal_safe_v13_plus_pos(self):
        ours, theirs = weights(HERE), weights(V13)
        for name in ('pos_shield', 'shield_prospect_k', 'shield_prospect_q'):  # safe_v23 (test_v23.py)
            ours.pop(name)
        for name in ('cpp_search', 'cpp_extra'):  # safe_v25 (test_v25.py)
            ours.pop(name)
        new = {name: ours.pop(name) for name in ('pos_pst', 'pos_rights', 'pos_queen', 'pos_rook', 'pos_early')}
        self.assertEqual(new, {'pos_pst': 0.5, 'pos_rights': 0.3, 'pos_queen': 0.15, 'pos_rook': 0.1,
                               'pos_early': 15})
        self.assertEqual(ours, theirs)


class PstTests(unittest.TestCase):
    def test_known_squares(self):
        W, B = chess.WHITE, chess.BLACK
        self.assertEqual(pst.value(chess.KNIGHT, W, chess.B1), -0.40)
        self.assertEqual(pst.value(chess.KNIGHT, W, chess.C3), 0.10)
        self.assertEqual(pst.value(chess.KNIGHT, W, chess.A3), -0.30)
        self.assertEqual(pst.value(chess.KNIGHT, B, chess.B8), -0.40)
        self.assertEqual(pst.value(chess.KNIGHT, B, chess.C6), 0.10)
        self.assertEqual(pst.value(chess.PAWN, W, chess.E2), -0.20)
        self.assertEqual(pst.value(chess.PAWN, W, chess.E4), 0.20)
        self.assertEqual(pst.value(chess.PAWN, B, chess.E7), -0.20)
        self.assertEqual(pst.value(chess.PAWN, B, chess.E5), 0.20)
        self.assertEqual(pst.value(chess.PAWN, W, chess.A7), 0.50)
        self.assertEqual(pst.value(chess.KING, W, chess.G1), 0.30)
        self.assertEqual(pst.value(chess.KING, B, chess.G8), 0.30)
        self.assertEqual(pst.value(chess.ROOK, W, chess.D1), 0.05)
        self.assertEqual(pst.value(chess.ROOK, W, chess.A7), 0.05)
        self.assertEqual(pst.value(chess.QUEEN, W, chess.D1), -0.05)

    def test_mirror_symmetry(self):
        for pt in pst.TABLES:
            for square in chess.SQUARES:
                self.assertEqual(pst.value(pt, chess.WHITE, square),
                                 pst.value(pt, chess.BLACK, chess.square_mirror(square)))

    def test_castling_deltas(self):
        board = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        self.assertAlmostEqual(pst.quiet_delta(board, chess.Move.from_uci('e1g1'), chess.WHITE), 0.30)
        self.assertAlmostEqual(pst.quiet_delta(board, chess.Move.from_uci('e1c1'), chess.WHITE), 0.15)
        board.turn = chess.BLACK
        self.assertAlmostEqual(pst.quiet_delta(board, chess.Move.from_uci('e8g8'), chess.BLACK), 0.30)
        self.assertAlmostEqual(pst.quiet_delta(board, chess.Move.from_uci('e8c8'), chess.BLACK), 0.15)


def term(fen, uci, own_moves=None, **weights):
    board = FowBoard(fen)
    move = chess.Move.from_uci(uci)
    if not board.is_pseudo_legal(move):
        raise AssertionError(f'{uci} is not pseudo-legal in {fen}')
    with patch.dict(bot.WEIGHTS, weights):
        return bot.position_term(board, move, board.turn, own_moves)


START = chess.STARTING_FEN


class PositionTermTests(unittest.TestCase):
    def test_development_and_centre(self):
        self.assertGreater(term(START, 'b1c3', 0), term(START, 'b1a3', 0))
        self.assertGreater(term(START, 'e2e4', 0), term(START, 'h2h4', 0))
        self.assertAlmostEqual(term(START, 'b1c3', 0), 0.5 * 0.50)
        self.assertAlmostEqual(term(START, 'e2e4', 0), 0.5 * 0.40)
        black = START.replace(' w ', ' b ')
        self.assertAlmostEqual(term(black, 'b8c6', 0), term(START, 'b1c3', 0))
        self.assertAlmostEqual(term(black, 'e7e5', 0), term(START, 'e2e4', 0))

    def test_castling_rights(self):
        fen = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1'
        # Rh1-g1: rook table h1 0 -> g1 0; gives up the king side; early rook move
        self.assertAlmostEqual(term(fen, 'h1g1', 3), -0.3 - 0.1)
        self.assertAlmostEqual(term(fen, 'h1g1', 15), -0.3)          # no early term from move 15
        self.assertAlmostEqual(term(fen, 'h1g1', None), -0.3)
        no_k = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w Qkq - 0 1'
        self.assertAlmostEqual(term(no_k, 'h1g1', 20), 0.0)          # right already gone
        # Ke1-f1: king table e1 0 -> f1 10; gives up both sides
        self.assertAlmostEqual(term(fen, 'e1f1', 20), 0.5 * 0.10 - 2 * 0.3)
        # castling: table delta only, no rights penalty, no early term
        self.assertAlmostEqual(term(fen, 'e1g1', 3), 0.5 * 0.30)
        self.assertAlmostEqual(term(fen, 'e1c1', 3), 0.5 * 0.15)

    def test_early_queen(self):
        fen = 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2'
        # Qd1-h5: queen table d1 -5 -> h5 -5
        self.assertAlmostEqual(term(fen, 'd1h5', 1), -0.15)
        self.assertAlmostEqual(term(fen, 'd1h5', 15), 0.0)

    def test_captures_and_promotions(self):
        # knight takes on d5: no table term; rook takes from h1: only the lost castling right
        fen = '4k3/8/8/3p4/8/2N5/8/4K2R w K - 0 1'
        self.assertEqual(term(fen, 'c3d5', 0), 0.0)
        fen2 = '4k2n/8/8/8/8/8/8/4K2R w K - 0 1'
        self.assertAlmostEqual(term(fen2, 'h1h8', 0), -0.3)
        promo = '4k3/P7/8/8/8/8/8/4K3 w - - 0 1'
        self.assertEqual(term(promo, 'a7a8q', 0), 0.0)

    def test_all_zero(self):
        rng = random.Random(4)
        for board in random_positions(40, seed=5):
            moves = list(board.generate_pseudo_legal_moves())
            for move in rng.sample(moves, min(5, len(moves))):
                with patch.dict(bot.WEIGHTS, OFF):
                    self.assertEqual(bot.position_term(board, move, board.turn, rng.randrange(30)), 0.0)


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


class ScoreMoveTests(unittest.TestCase):
    def cases(self):
        rng = random.Random(30)
        for board in random_positions(70, seed=31):
            side = board.turn
            view = observation(board, side)
            sample = [board.copy(stack=False)]
            moves = list(board.generate_pseudo_legal_moves())
            for move in rng.sample(moves, min(6, len(moves))):
                yield board, move, side, view, sample, rng.randrange(30)

    def test_equals_safe_v13_plus_term(self):
        compared = 0
        for board, move, side, view, sample, own in self.cases():
            base = V13BOT.score_move(board, move, side, view, sample)
            ours = bot.score_move(board, move, side, view, sample, own_moves=own)
            if base == bot.WEIGHTS['unsafe_king']:
                self.assertEqual(ours, base)
            else:
                self.assertEqual(ours, base + bot.position_term(board, move, side, own))
            with patch.dict(bot.WEIGHTS, OFF):
                self.assertEqual(bot.score_move(board, move, side, view, sample, own_moves=own), base)
            # the no-belief path too
            base0 = V13BOT.score_move(board, move, side, view, [])
            with patch.dict(bot.WEIGHTS, OFF):
                self.assertEqual(bot.score_move(board, move, side, view, [], own_moves=own), base0)
            compared += 1
        self.assertGreater(compared, 300)


    def test_hidden_danger_return_unchanged(self):
        """Every sampled board has a hidden rook on our king's file: score_move returns
        unsafe_king at the hidden-danger return, with no positional term (Codex 430c)."""
        visible = FowBoard('4k3/8/8/8/8/8/8/1N2K3 w - - 0 1')
        world = FowBoard('4k3/8/8/4r3/8/8/8/1N2K3 w - - 0 1')
        view = observation(world, chess.WHITE)
        self.assertEqual(view[chess.E5], '?')
        move = chess.Move.from_uci('b1c3')
        self.assertNotEqual(bot.position_term(visible, move, chess.WHITE, 0), 0.0)
        base = V13BOT.score_move(visible, move, chess.WHITE, view, [world, world])
        self.assertEqual(base, bot.WEIGHTS['unsafe_king'])
        self.assertEqual(bot.score_move(visible, move, chess.WHITE, view, [world, world], own_moves=0), base)

    def test_no_belief_path_adds_the_term(self):
        compared = 0
        for board, move, side, view, sample, own in self.cases():
            base0 = V13BOT.score_move(board, move, side, view, [])
            ours = bot.score_move(board, move, side, view, [], own_moves=own)
            if base0 == bot.WEIGHTS['unsafe_king']:
                self.assertEqual(ours, base0)
            else:
                self.assertEqual(ours, base0 + bot.position_term(board, move, side, own))
            compared += 1
        self.assertGreater(compared, 300)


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

    def test_weights_line_shows_pos(self):
        err = self.run_bot()
        self.assertIn('[safe_v41] weights: queen_grab=2', err)
        self.assertIn('workers=2 pos_pst=0.5 pos_rights=0.3 pos_queen=0.15 pos_rook=0.1 pos_early=15', err)
        self.assertIn('[safe_v41] worker pool: 2 processes', err)
        self.assertIn('pos_pst=0 ', self.run_bot('--set', 'pos_pst=0'))


V23_OFF = patch.dict(bot.WEIGHTS, pos_shield=0.0)


def setUpModule():
    V23_OFF.start()


def tearDownModule():
    V23_OFF.stop()


if __name__ == '__main__':
    unittest.main()
