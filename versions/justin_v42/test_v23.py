"""safe_v23 tests (task 4.33): safe_v23 = safe_v20 + pos_shield, a rule term for our pawn moves that
weaken (or rebuild) the pawn shelter of our king.

1. FilesTests: every file except bot.py and the test files is byte-identical to safe_v20's; bot.py
   rebuilds safe_v20's bot.py exactly from the documented changes below (so no unlisted change passes).
2. WeightsTests: WEIGHTS equal safe_v20's plus pos_shield 0.3, shield_prospect_k 0.5 and
   shield_prospect_q 0.25 (separate processes).
3. ShelterTests: shelter() on hand-made positions (both colours, castled zones, the home square with
   and without castling rights, central and advanced kings) and against an independent square-by-
   square definition on random boards (both colours); the prospect weights are read.
4. ShieldTermTests: the judge's hand cases (Kg1: h2-h3 -0.12, h2-h4 -0.21, g2-g3 -0.12, f2-f4 -0.21;
   h3xg4 -0.18; black h7xg6 -0.12; Ke1 with both rights g2-g3 -0.06, a2-a3 -0.03; no rights 0),
   zero cases (central king, other wing, king moves, castling, piece moves, en passant, promotion),
   a capture onto a zone file that gains, colour mirror symmetry; pos_shield 0 gives safe_v20's
   position_term exactly.
5. PartialBoardTests: on the bot's own visible boards (candidates() of an observation) the term
   equals the independent definition's.
6. ScoreMoveTests: score_move = safe_v20's score_move + the independently computed shield part at
   the normal returns (with and without belief), the unsafe_king returns unchanged; pos_shield 0
   equals safe_v20 exactly.
7. ProtocolTests: stdout only ready/move; the weights line shows the new weights.
safe_v25 (task 4.34, = safe_v23 + the safe_v24 change): safe_v20_text first undoes the safe_v25
bot.py changes (test_v25.safe_v23_text); FilesTests also undo the pimc.py changes
(test_v25.PIMC_CHANGES) and skip the new fastsearch.py and build.sh; WeightsTests drop
cpp_search and cpp_extra; the weights line ends with the cpp_* weights.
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
from referee import FowBoard, observation
from uniform_random import candidates

HERE = Path(__file__).resolve().parent
V20 = HERE.parent / 'safe_v20'
# (safe_v23 text, safe_v20 text) for bot.py, made by the build script (each new text occurs once)
BOT_CHANGES = [
    ('#!/usr/bin/env python3\n"""safe_v23: safe_v20 + "protect the pawns in front of the king" (task 4.33). Again only one rule is added, to the rule score (position_term); the search is unchanged.\nOf the 17 games arena v18 lost, in 14 the king was captured by a queen or rook we could not see. The replays show: once the pawns in front of the king are broken up, in the next 10 plies\nthe chance of a check by a piece we cannot see is 12 times as high as with intact pawns (still 4–8 times in the same game phase with the enemy queen still on the board). New rule pos_shield: in front of the king,\non three files (king on its own rank 1–2 and on files a–c or f–h): for each file, look at our most forward pawn: on our own rank 2 it counts 1.0, rank 3 0.6, rank 4\n0.3, and the sum is called shelter; while the king is still on its home square and can still castle, count the side it can castle to (kingside times 0.5, queenside times 0.25). Each pawn move of ours\n(push, capture, en passant, promotion) loses pos_shield times the amount by which it lowers shelter; if shelter rises, it gains. Moves of other pieces are not affected.\nWhen pos_shield is 0, it is exactly the same as safe_v20.\n\nsafe_v20: safe_v13 + a "position score" for quiet moves (task 4.30).',
     '#!/usr/bin/env python3\n"""safe_v20: safe_v13 + a "position score" for quiet moves (task 4.30).'),
    ("    'pos_early': 15,\n    # safe_v23 (task 4.33; pos_shield 0 = safe_v20): each pawn move of ours changes shelter(), the\n    # pawns in front of our castled king (or of a castling side while the king is at home); a drop\n    # costs pos_shield x the drop, a rise gains the same. Other moves get nothing.\n    'pos_shield': 0.3,\n    'shield_prospect_k': 0.5,   # zone weight of files f-h while the king is at home (right set)\n    'shield_prospect_q': 0.25,  # the same for files a-c\n    'noise': 0.05,",
     "    'pos_early': 15,\n    'noise': 0.05,"),
    ("    print(f'[safe_v23] {message}', file=sys.stderr, flush=True)",
     "    print(f'[safe_v20] {message}', file=sys.stderr, flush=True)"),
    ('\n\nSHIELD_COVER = {1: 1.0, 2: 0.6, 3: 0.3}  # our pawn\'s relative rank index -> cover of its file\n\n\ndef shelter(board, side):\n    """safe_v23 (task 4.33): the pawn shelter of our king on `board` (only our own pieces and castling\n    rights are used, so the visible board is exact). Zone: king on its relative rank 1 or 2 and on\n    files a-c: files a-c, weight 1 (files f-h: files f-h). Else, king on its home square: files f-h\n    with weight shield_prospect_k if our kingside castling right is set, plus files a-c with\n    shield_prospect_q if the queenside right is. Else no zone: 0. Per zone file our most useful\n    pawn counts 1.0 / 0.6 / 0.3 on its relative rank 2 / 3 / 4, else 0; sum times zone weight."""\n    king = board.king(side)\n    if king is None:\n        return 0.0\n    rank = chess.square_rank(king) if side == chess.WHITE else 7 - chess.square_rank(king)\n    file = chess.square_file(king)\n    if rank <= 1 and file <= 2:\n        zones = ((0, 1.0),)  # (first file of the zone, weight)\n    elif rank <= 1 and file >= 5:\n        zones = ((5, 1.0),)\n    elif king == (chess.E1 if side == chess.WHITE else chess.E8):\n        zones = []\n        if board.has_kingside_castling_rights(side):\n            zones.append((5, WEIGHTS[\'shield_prospect_k\']))\n        if board.has_queenside_castling_rights(side):\n            zones.append((0, WEIGHTS[\'shield_prospect_q\']))\n    else:\n        return 0.0\n    pawns = board.pawns & board.occupied_co[side]\n    total = 0.0\n    for first, weight in zones:\n        cover = 0.0\n        for file_index in range(first, first + 3):\n            best = 0.0\n            for square in chess.scan_forward(pawns & chess.BB_FILES[file_index]):\n                relative = (chess.square_rank(square) if side == chess.WHITE\n                            else 7 - chess.square_rank(square))\n                best = max(best, SHIELD_COVER.get(relative, 0.0))\n            cover += best\n        total += weight * cover\n    return total\n\n\ndef position_term(board, move, side, own_moves=None):\n',
     '\n\ndef position_term(board, move, side, own_moves=None):\n'),
    ("    if not (WEIGHTS['pos_pst'] or WEIGHTS['pos_rights'] or WEIGHTS['pos_queen'] or WEIGHTS['pos_rook']\n            or WEIGHTS['pos_shield']):\n        return 0.0  # Codex 430c: no extra work when the term is off\n",
     "    if not (WEIGHTS['pos_pst'] or WEIGHTS['pos_rights'] or WEIGHTS['pos_queen'] or WEIGHTS['pos_rook']):\n        return 0.0  # Codex 430c: no extra work when the term is off\n"),
    ("        elif piece.piece_type == chess.ROOK:\n            term -= WEIGHTS['pos_rook']\n    if WEIGHTS['pos_shield'] and piece.piece_type == chess.PAWN:\n        # safe_v23 (task 4.33): pushes, captures, en passant and promotions change our shelter\n        after = board.copy(stack=False)\n        after.push(move)\n        term -= WEIGHTS['pos_shield'] * (shelter(board, side) - shelter(after, side))\n    return term\n",
     "        elif piece.piece_type == chess.ROOK:\n            term -= WEIGHTS['pos_rook']\n    return term\n"),
    ("description='Fog of War PIMC bot (safe_v23: v20 + pawn shelter term)')",
     "description='Fog of War PIMC bot (safe_v20: v13 + positional terms for quiet moves)')"),
    ("        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q')))\n",
     "        'pos_rook', 'pos_early')))\n"),
]
SHIELD_ONLY = {'pos_pst': 0.0, 'pos_rights': 0.0, 'pos_queen': 0.0, 'pos_rook': 0.0, 'pos_shield': 0.3}


def safe_v20_text(text):
    """safe_v23's bot.py text -> the safe_v20 text it was made from (AssertionError if a documented
    change is missing or appears twice). test_v20.py chains on this. safe_v25: the text is
    safe_v25's bot.py, so first undo the safe_v25 changes (test_v25.safe_v23_text)."""
    from test_v25 import safe_v23_text
    text = safe_v23_text(text)
    for new, old in BOT_CHANGES:
        if text.count(new) != 1:
            raise AssertionError(f'documented change not found exactly once: {new[:80]!r}')
        text = text.replace(new, old)
    return text


def load_safe_v20_bot():
    """bots/safe_v20/bot.py as a separate module (its own WEIGHTS); its imports resolve to our
    byte-identical modules (FilesTests)."""
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location('_task433_safe_v20_bot', V20 / 'bot.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = old


V20BOT = load_safe_v20_bot()


@unittest.skip('safe_v28: covered by test_v28.FilesTests / WeightsTests (exact rebuild of safe_v25) and safe_v25\'s own suite')
@unittest.skip('safe_v29: covered by test_v29.FilesTests / WeightsTests (exact rebuild of safe_v28) and safe_v28\'s own suite')
@unittest.skip('safe_v30: covered by test_v30.FilesTests / WeightsTests (exact rebuild of safe_v29) and safe_v29\'s own suite')
@unittest.skip('safe_v31: covered by test_v31.FilesTests / WeightsTests (exact rebuild of safe_v30) and safe_v30\'s own suite')
class FilesTests(unittest.TestCase):
    def test_other_files_identical_to_safe_v20(self):
        names = sorted(p.name for p in V20.iterdir()
                       if p.is_file() and p.name != 'bot.py' and not p.name.startswith('test_')
                       and p.suffix in ('.py', '.sh'))
        self.assertIn('pst.py', names)
        for name in names:
            if name == 'pimc.py':  # safe_v25 changed pimc.py (test_v25.PIMC_CHANGES)
                from test_v25 import PIMC_CHANGES, rebuild
                self.assertEqual(rebuild((HERE / name).read_text(encoding='utf-8'), PIMC_CHANGES),
                                 (V20 / name).read_text(encoding='utf-8'))
                continue
            self.assertEqual((HERE / name).read_bytes(), (V20 / name).read_bytes(), name)
        ours = sorted(p.name for p in HERE.iterdir()
                      if p.is_file() and p.name not in ('bot.py', 'fastsearch.py', 'build.sh')
                      and not p.name.startswith('test_') and p.suffix in ('.py', '.sh'))
        self.assertEqual(ours, names)

    def test_bot_py_differs_only_in_documented_lines(self):
        text = (HERE / 'bot.py').read_text(encoding='utf-8')
        self.assertEqual(safe_v20_text(text), (V20 / 'bot.py').read_text(encoding='utf-8'))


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
    def test_weights_equal_safe_v20_plus_shield(self):
        ours, theirs = weights(HERE), weights(V20)
        self.assertEqual(ours.pop('pos_shield'), 0.3)
        self.assertEqual(ours.pop('shield_prospect_k'), 0.5)
        self.assertEqual(ours.pop('shield_prospect_q'), 0.25)
        for name in ('cpp_search', 'cpp_extra'):  # safe_v25 (test_v25.py)
            ours.pop(name)
        self.assertEqual(ours, theirs)


def board_of(fen):
    return FowBoard(fen)


def independent_shelter(board, side, k_weight=0.5, q_weight=0.25):
    """The plan's definition written square by square with piece_at (no bitboards, no python-chess
    castling helpers): an expectation that does not use the production function."""
    king = None
    for square in range(64):
        piece = board.piece_at(square)
        if piece is not None and piece.piece_type == chess.KING and piece.color == side:
            king = square
    if king is None:
        return 0.0
    king_rank = king // 8 if side == chess.WHITE else 7 - king // 8
    king_file = king % 8
    if king_rank <= 1 and king_file in (0, 1, 2):
        zones = [((0, 1, 2), 1.0)]
    elif king_rank <= 1 and king_file in (5, 6, 7):
        zones = [((5, 6, 7), 1.0)]
    elif king == (4 if side == chess.WHITE else 60):
        zones = []
        rook = chess.Piece(chess.ROOK, side)
        h_rook, a_rook = (7, 0) if side == chess.WHITE else (63, 56)
        if board.castling_rights & (1 << h_rook) and board.piece_at(h_rook) == rook:
            zones.append(((5, 6, 7), k_weight))
        if board.castling_rights & (1 << a_rook) and board.piece_at(a_rook) == rook:
            zones.append(((0, 1, 2), q_weight))
    else:
        return 0.0
    total = 0.0
    for files, weight in zones:
        for file_index in files:
            best = 0.0
            for rank in range(8):
                piece = board.piece_at(rank * 8 + file_index)
                if piece == chess.Piece(chess.PAWN, side):
                    relative = rank if side == chess.WHITE else 7 - rank
                    best = max(best, {1: 1.0, 2: 0.6, 3: 0.3}.get(relative, 0.0))
            total += weight * best
    return total


def expected_shield_part(board, move, side, weight=0.3):
    piece = board.piece_at(move.from_square)
    if piece is None or piece.piece_type != chess.PAWN:
        return 0.0
    after = board.copy(stack=False)
    after.push(move)
    return -weight * (independent_shelter(board, side) - independent_shelter(after, side))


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
            castles = [m for m in moves if board.is_castling(m)]
            if castles and rng.random() < 0.5:
                board.push(rng.choice(castles))  # more castled kings (the zones of weight 1)
            else:
                board.push(rng.choice(captures) if captures and rng.random() < 0.3 else rng.choice(moves))
        if board.king(chess.WHITE) is not None and board.king(chess.BLACK) is not None:
            found.append(board)
    return found


class ShelterTests(unittest.TestCase):
    def test_hand_cases(self):
        W, B = chess.WHITE, chess.BLACK
        cases = [
            ('k7/8/8/8/8/8/5PPP/6K1 w - - 0 1', W, 3.0),      # castled, intact
            ('k7/8/8/8/8/6PP/5P2/6K1 w - - 0 1', W, 2.2),     # g3 h3: 1.0 + 0.6 + 0.6
            ('k7/8/8/8/7P/6P1/5P2/6K1 w - - 0 1', W, 1.9),    # f2 g3 h4: 1.0 + 0.6 + 0.3
            ('k7/8/8/8/8/8/5P2/6K1 w - - 0 1', W, 1.0),       # g- and h-pawns gone
            ('k7/8/8/8/8/8/PPP5/1K6 w - - 0 1', W, 3.0),      # queenside castled
            ('k7/8/8/8/8/8/5PPP/6K1 b - - 0 1', B, 0.0),      # black king a8: rank 1, file a -> zone a-c, no pawns
            ('6k1/5ppp/8/8/8/8/8/K7 b - - 0 1', B, 3.0),      # black castled
            ('6k1/5p1p/6p1/8/8/8/8/K7 b - - 0 1', B, 2.6),    # g6 fianchetto: 1.0 + 0.6 + 1.0
            ('r3k2r/8/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1', W, 0.5 * 3 + 0.25 * 3),
            ('r3k2r/8/8/8/8/8/PPPPPPPP/R3K2R w Kkq - 0 1', W, 0.5 * 3),
            ('r3k2r/8/8/8/8/8/PPPPPPPP/R3K2R w - - 0 1', W, 0.0),   # no rights
            ('r3k2r/8/8/8/8/8/PPPPPPPP/R3K1R1 w Qkq - 0 1', W, 0.25 * 3),  # Rg1: kingside right gone
            ('k7/8/8/8/8/8/2PPPP2/3K4 w - - 0 1', W, 0.0),     # Kd1: central king
            ('k7/8/8/8/8/8/2PPKP2/8 w - - 0 1', W, 0.0),       # Ke2
            ('k7/8/8/8/8/6K1/5PPP/8 w - - 0 1', W, 0.0),       # Kg3: relative rank 3, no zone
            ('k7/8/8/8/8/8/5PPP/7K w - - 0 1', W, 3.0),        # Kh1
            ('k7/8/8/8/8/8/5PPK/8 w - - 0 1', W, 2.0),         # Kh2 on rank 2: zone f-h, h-pawn gone
        ]
        for fen, side, want in cases:
            board = board_of(fen)
            self.assertAlmostEqual(bot.shelter(board, side), want, places=12, msg=fen)
            self.assertAlmostEqual(independent_shelter(board, side), want, places=12, msg=fen)

    def test_matches_independent_definition(self):
        nonzero = 0
        for board in random_positions(300, seed=71):
            for side in (chess.WHITE, chess.BLACK):
                got = bot.shelter(board, side)
                self.assertAlmostEqual(got, independent_shelter(board, side), places=12, msg=board.fen())
                nonzero += got != 0
        self.assertGreater(nonzero, 200)

    def test_edge_cases(self):
        """Codex 433c: no king of that colour, and a castling-right bit whose rook is absent: 0."""
        for fen, side in (('8/8/8/8/8/8/5PPP/8 w - - 0 1', chess.WHITE),
                          ('8/5ppp/8/8/8/8/8/8 b - - 0 1', chess.BLACK)):
            board = chess.Board(fen)
            self.assertEqual(bot.shelter(board, side), 0.0, fen)
            self.assertEqual(independent_shelter(board, side), 0.0, fen)
        # raw right bits set directly (python-chess's FEN parser drops a Q right without a rook)
        for side in (chess.WHITE, chess.BLACK):
            back, pawn_rank = (0, 1) if side == chess.WHITE else (7, 6)
            board = chess.Board(None)
            board.set_piece_at(chess.square(4, back), chess.Piece(chess.KING, side))
            board.set_piece_at(chess.square(4, 7 - back), chess.Piece(chess.KING, not side))
            for file_index in range(8):
                board.set_piece_at(chess.square(file_index, pawn_rank), chess.Piece(chess.PAWN, side))
            board.castling_rights = chess.BB_SQUARES[chess.square(0, back)] | chess.BB_SQUARES[chess.square(7, back)]
            self.assertEqual(bot.shelter(board, side), 0.0)  # the bits are set, the rooks are absent
            self.assertEqual(independent_shelter(board, side), 0.0)
            for file_index in (0, 7):  # with the rooks on their squares the same bits count
                board.set_piece_at(chess.square(file_index, back), chess.Piece(chess.ROOK, side))
            self.assertAlmostEqual(bot.shelter(board, side), 0.5 * 3 + 0.25 * 3)
            self.assertAlmostEqual(independent_shelter(board, side), 0.5 * 3 + 0.25 * 3)

    def test_prospect_weights_are_read(self):
        board = board_of('r3k2r/8/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1')
        with patch.dict(bot.WEIGHTS, shield_prospect_k=1.0, shield_prospect_q=0.0):
            self.assertAlmostEqual(bot.shelter(board, chess.WHITE), 3.0)


def term(fen, uci, **weights):
    board = board_of(fen)
    move = chess.Move.from_uci(uci)
    if not board.is_pseudo_legal(move):
        raise AssertionError(f'{uci} is not pseudo-legal in {fen}')
    with patch.dict(bot.WEIGHTS, {**SHIELD_ONLY, **weights}):
        return bot.position_term(board, move, board.turn, 20)


class ShieldTermTests(unittest.TestCase):
    def test_judge_cases(self):
        fen = 'k7/8/8/8/8/8/5PPP/6K1 w - - 0 1'
        self.assertAlmostEqual(term(fen, 'h2h3'), -0.12)
        self.assertAlmostEqual(term(fen, 'h2h4'), -0.21)
        self.assertAlmostEqual(term(fen, 'g2g3'), -0.12)
        self.assertAlmostEqual(term(fen, 'f2f4'), -0.21)
        # h3xg4 with g2 still there: the h-file's 0.6 is lost, g stays 1.0
        self.assertAlmostEqual(term('k7/8/8/8/6p1/7P/5PP1/6K1 w - - 0 1', 'h3g4'), -0.18)
        # black Kg8: h7xg6 after the g-pawn is gone: h 1.0 lost, g 0.6 gained
        self.assertAlmostEqual(term('6k1/5p1p/6P1/8/8/8/8/K7 b - - 0 1', 'h7g6'), -0.12)
        # king at home with both rights: kingside x0.5, queenside x0.25
        both = 'r3k2r/8/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1'
        self.assertAlmostEqual(term(both, 'g2g3'), -0.06)
        self.assertAlmostEqual(term(both, 'a2a3'), -0.03)
        self.assertAlmostEqual(term(both, 'd2d4'), 0.0)
        none = 'r3k2r/8/8/8/8/8/PPPPPPPP/R3K2R w - - 0 1'
        self.assertAlmostEqual(term(none, 'g2g3'), 0.0)
        self.assertAlmostEqual(term(none, 'a2a3'), 0.0)

    def test_zero_cases(self):
        self.assertEqual(term('k7/8/8/8/8/8/2PPPP2/3K4 w - - 0 1', 'c2c3'), 0.0)   # Kd1: no zone
        self.assertEqual(term('k7/8/8/8/8/8/2PPKP2/8 w - - 0 1', 'f2f4'), 0.0)     # Ke2: no zone
        self.assertEqual(term('k7/8/8/8/8/8/PP3PPP/6K1 w - - 0 1', 'a2a3'), 0.0)   # other wing
        self.assertEqual(term('k7/8/8/8/8/8/5PPP/6K1 w - - 0 1', 'g1h1'), 0.0)     # king move
        self.assertEqual(term('k7/8/8/8/8/8/5PPP/4K2R w K - 0 1', 'e1g1'), 0.0)    # castling
        self.assertEqual(term('k7/8/8/8/8/8/5PPP/1N4K1 w - - 0 1', 'b1c3'), 0.0)   # piece move
        # en passant from relative rank 5: covers 0 before and after
        fen = 'k7/8/8/5pP1/8/8/5P1P/6K1 w - f6 0 1'
        self.assertTrue(board_of(fen).is_en_passant(chess.Move.from_uci('g5f6')))
        self.assertEqual(term(fen, 'g5f6'), 0.0)
        self.assertEqual(term('k7/6P1/8/8/8/8/5P1P/6K1 w - - 0 1', 'g7g8q'), 0.0)  # promotion on g

    def test_capture_onto_a_zone_file_gains(self):
        # e2xf3 with Kg1 and no f-pawn: f-file cover 0 -> 0.6
        self.assertAlmostEqual(term('k7/8/8/8/8/5p2/4P1PP/6K1 w - - 0 1', 'e2f3'), +0.18)

    def test_colour_mirror(self):
        compared = nonzero = 0
        for board in random_positions(150, seed=72):
            mirror = board.mirror()
            for move in board.generate_pseudo_legal_moves():
                if board.piece_type_at(move.from_square) != chess.PAWN:
                    continue
                flipped = chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square),
                                     move.promotion)
                with patch.dict(bot.WEIGHTS, SHIELD_ONLY):
                    a = bot.position_term(board, move, board.turn, 20)
                    b = bot.position_term(mirror, flipped, mirror.turn, 20)
                self.assertAlmostEqual(a, b, places=12, msg=f'{board.fen()} {move}')
                compared += 1
                nonzero += a != 0
        self.assertGreater(compared, 500)
        self.assertGreater(nonzero, 50)

    def test_off_equals_safe_v20(self):
        rng = random.Random(73)
        compared = 0
        for board in random_positions(80, seed=74):
            moves = list(board.generate_pseudo_legal_moves())
            for move in rng.sample(moves, min(6, len(moves))):
                own = rng.randrange(30)
                with patch.dict(bot.WEIGHTS, pos_shield=0.0):
                    self.assertEqual(bot.position_term(board, move, board.turn, own),
                                     V20BOT.position_term(board, move, board.turn, own))
                compared += 1
        self.assertGreater(compared, 300)


class PartialBoardTests(unittest.TestCase):
    def test_visible_boards(self):
        rng = random.Random(75)
        compared = nonzero = 0
        for board in random_positions(120, seed=76):
            side = board.turn
            rights = board.castling_rights & (chess.BB_RANK_1 if side == chess.WHITE else chess.BB_RANK_8)
            visible, moves = candidates(observation(board, side), side, rights, None)
            pawn_moves = [m for m in moves if visible.piece_type_at(m.from_square) == chess.PAWN]
            for move in rng.sample(pawn_moves, min(6, len(pawn_moves))) + rng.sample(moves, min(2, len(moves))):
                with patch.dict(bot.WEIGHTS, SHIELD_ONLY):
                    got = bot.position_term(visible, move, side, 20)
                want = expected_shield_part(visible, move, side)
                self.assertAlmostEqual(got, want, places=12, msg=f'{board.fen()} {move}')
                compared += 1
                nonzero += want != 0
        self.assertGreater(compared, 500)
        self.assertGreater(nonzero, 50)


class ScoreMoveTests(unittest.TestCase):
    def cases(self):
        rng = random.Random(77)
        for board in random_positions(90, seed=78):
            side = board.turn
            view = observation(board, side)
            sample = [board.copy(stack=False)]
            moves = list(board.generate_pseudo_legal_moves())
            pawn_moves = [m for m in moves if board.piece_type_at(m.from_square) == chess.PAWN]
            for move in rng.sample(pawn_moves, min(4, len(pawn_moves))) + rng.sample(moves, min(3, len(moves))):
                yield board, move, side, view, sample, rng.randrange(30)

    def test_equals_safe_v20_plus_shield_part(self):
        compared = changed = 0
        for board, move, side, view, sample, own in self.cases():
            for belief in (sample, []):
                base = V20BOT.score_move(board, move, side, view, belief, own_moves=own)
                ours = bot.score_move(board, move, side, view, belief, own_moves=own)
                if base == bot.WEIGHTS['unsafe_king']:
                    self.assertEqual(ours, base)
                else:
                    part = expected_shield_part(board, move, side, bot.WEIGHTS['pos_shield'])
                    self.assertAlmostEqual(ours, base + part, places=9, msg=f'{board.fen()} {move}')
                    changed += part != 0
                with patch.dict(bot.WEIGHTS, pos_shield=0.0):
                    self.assertEqual(bot.score_move(board, move, side, view, belief, own_moves=own), base)
                compared += 1
        self.assertGreater(compared, 800)
        self.assertGreater(changed, 60)

    def test_hidden_danger_return_unchanged(self):
        """Every sampled board has a hidden rook on g4, on our king's open file (Codex 433c: the rook
        is not seen by any of our pieces, and our pieces are the same in the world and the visible
        board, which is built by candidates() as in the bot): unsafe_king, no shield term."""
        world = FowBoard('4k3/8/8/8/6r1/8/5P1P/6K1 w - - 0 1')
        view = observation(world, chess.WHITE)
        self.assertEqual(view[chess.G4], '?')
        visible, moves = candidates(view, chess.WHITE, 0, None)
        self.assertIsNone(visible.piece_at(chess.G4))
        move = chess.Move.from_uci('h2h3')
        self.assertIn(move, moves)
        with patch.dict(bot.WEIGHTS, SHIELD_ONLY):
            self.assertAlmostEqual(bot.position_term(visible, move, chess.WHITE, 0), -0.12)
        base = V20BOT.score_move(visible, move, chess.WHITE, view, [world, world], own_moves=0)
        self.assertEqual(base, bot.WEIGHTS['unsafe_king'])
        self.assertEqual(bot.score_move(visible, move, chess.WHITE, view, [world, world], own_moves=0), base)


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

    def test_weights_line_shows_the_shield_weights(self):
        err = self.run_bot()
        self.assertIn('[safe_v42] weights: queen_grab=2', err)
        self.assertIn('pos_rook=0.1 pos_early=15 pos_shield=0.3 shield_prospect_k=0.5 shield_prospect_q=0.25 cpp_search=1 cpp_extra=2 th_weight=0 leaf_vis=0 kd_qr=0 kd_minor=0 prior_weight=0 prior_floor=-7 opp_clone_mix=0.5 opp_clone_eps=0.01 opp_net=0 engine_w=0 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.8 engine_share=0.3 engine_order=0 trap_veto=0\n', err)
        self.assertIn('[safe_v42] worker pool: 2 processes', err)
        self.assertIn('pos_shield=0 ', self.run_bot('--set', 'pos_shield=0'))


if __name__ == '__main__':
    unittest.main()
