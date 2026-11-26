"""safe_v21 tests (task 4.31): safe_v21 = safe_v20 + pos_loose (a penalty for undefended pieces).

1. FilesTests: every file except bot.py and the test files is byte-identical to safe_v20's; bot.py
   rebuilds safe_v20's bot.py exactly from the documented changes (so no unlisted change passes).
2. WeightsTests: WEIGHTS equal safe_v20's plus pos_loose 0.15 (separate processes).
3. LooseCountTests: loose_count on hand-made positions (the king defends; pawns and kings are not
   counted; a blocked line does not defend; both colours) and against an independent count
   (independent_loose: can one of our pseudo-legal captures reach the square?).
4. LooseTermTests: the term on hand-made moves (a defender walks away, a piece goes to a defended or
   an undefended square, captures incl. one that opens a defending line, en passant, castling on
   both sides for both colours, promotions and underpromotions, no term for king moves other than
   castling); pos_loose 0 gives safe_v20's position_term exactly.
5. PartialBoardTests: on the bot's own visible boards (candidates() of an observation) the term
   equals the independent count's.
6. ScoreMoveTests: score_move = safe_v20's score_move + the independently computed loose part at the
   normal returns (with and without belief), the unsafe_king returns unchanged; pos_loose 0 equals
   safe_v20 exactly.
7. ProtocolTests: stdout only ready/move; the weights line shows pos_loose=0.15.
safe_v22 (task 4.32): FilesTests first undo the documented safe_v22 changes of bot.py and pimc.py
(test_v22.safe_v21_text / safe_v21_pimc_text); WeightsTests leave out the five new weights; the
new flags are off for this module (V22_OFF at the end; test_v22.py tests them). safe_v22 ships
pos_loose = 0 (task 4.31 -> (d)): WeightsTests and ProtocolTests expect 0; V22_OFF sets 0.15 for the
in-process tests of this module, so the pos_loose code is still tested at safe_v21's value.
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
from test_v22 import safe_v21_pimc_text, safe_v21_text

HERE = Path(__file__).resolve().parent
V20 = HERE.parent / 'safe_v20'
V21_DOC = ('"""safe_v21: safe_v20 + "do not leave pieces unprotected" (task 4.31). Again only one rule is added, to the rule score (position_term); the search is unchanged.\n'
           'Pieces are mostly lost when nobody protects them (often captured by pieces we cannot see). New rule pos_loose: after this move, among our knights, bishops, rooks and queens,\n'
           'count those that no piece of ours protects: each one more costs pos_loose, each one fewer gains pos_loose (only our own pieces are used, so the information is exact).\n'
           'When pos_loose is 0, it is exactly the same as safe_v20.\n\n')
# (safe_v21 text, safe_v20 text): the only other changes in bot.py
BOT_CHANGES = [
    ("    'pos_early': 15,\n"
     "    # safe_v21 (task 4.31; 0 = safe_v20): each extra knight, bishop, rook or queen of ours that no\n"
     "    # piece of ours defends after the move (visible board) costs pos_loose; each one fewer gains it.\n"
     "    # Not for king moves other than castling (Codex 431c: no king walks to defend pieces).\n"
     "    'pos_loose': 0.15,\n",
     "    'pos_early': 15,\n"),
    ("print(f'[safe_v21] {message}'",
     "print(f'[safe_v20] {message}'"),
    ('def loose_count(board, side):\n'
     '    """safe_v21 (task 4.31): our knights, bishops, rooks and queens on `board` that no piece of ours\n'
     '    attacks (the king counts as a defender)."""\n'
     '    pieces = board.occupied_co[side] & (board.knights | board.bishops | board.rooks | board.queens)\n'
     '    return sum(1 for square in chess.scan_forward(pieces) if not board.attackers_mask(side, square))\n'
     '\n\n'
     'def position_term(board, move, side, own_moves=None):\n',
     'def position_term(board, move, side, own_moves=None):\n'),
    ('    no early-move terms). 0.0 when every pos_* weight is 0.\n'
     '    safe_v21 (task 4.31): - pos_loose x (change in loose_count from the move), except for king moves\n'
     '    other than castling. The visible board can miss a hidden enemy piece on a line that the move\n'
     '    opens, so a new defender may be wrong (Codex 431c); the current position\'s lines are seen."""\n'
     "    if not (WEIGHTS['pos_pst'] or WEIGHTS['pos_rights'] or WEIGHTS['pos_queen'] or WEIGHTS['pos_rook']\n"
     "            or WEIGHTS['pos_loose']):\n",
     '    no early-move terms). 0.0 when every pos_* weight is 0."""\n'
     "    if not (WEIGHTS['pos_pst'] or WEIGHTS['pos_rights'] or WEIGHTS['pos_queen'] or WEIGHTS['pos_rook']):\n"),
    ("            term -= WEIGHTS['pos_rook']\n"
     "    if WEIGHTS['pos_loose'] and (castling or piece.piece_type != chess.KING):\n"
     "        after = board.copy(stack=False)\n"
     "        after.push(move)\n"
     "        term -= WEIGHTS['pos_loose'] * (loose_count(after, side) - loose_count(board, side))\n"
     "    return term\n",
     "            term -= WEIGHTS['pos_rook']\n"
     "    return term\n"),
    ("description='Fog of War PIMC bot (safe_v21: v20 + penalty for undefended pieces)')",
     "description='Fog of War PIMC bot (safe_v20: v13 + positional terms for quiet moves)')"),
    ("        'pos_rook', 'pos_early', 'pos_loose')))",
     "        'pos_rook', 'pos_early')))"),
]
LOOSE_ONLY = {'pos_pst': 0.0, 'pos_rights': 0.0, 'pos_queen': 0.0, 'pos_rook': 0.0, 'pos_loose': 0.15}


def safe_v20_text(text):
    """safe_v21's bot.py text -> the safe_v20 text it was made from (AssertionError if a documented
    change is missing or appears twice). test_v20.py chains on this."""
    head = '#!/usr/bin/env python3\n'
    if not text.startswith(head + V21_DOC):
        raise AssertionError('safe_v21 docstring paragraph')
    text = head + '"""' + text[len(head + V21_DOC):]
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
        spec = importlib.util.spec_from_file_location('_task431_safe_v20_bot', V20 / 'bot.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = old


V20BOT = load_safe_v20_bot()


class FilesTests(unittest.TestCase):
    def test_other_files_identical_to_safe_v20(self):
        names = sorted(p.name for p in V20.iterdir()
                       if p.is_file() and p.name != 'bot.py' and not p.name.startswith('test_')
                       and p.suffix in ('.py', '.sh'))
        self.assertIn('pst.py', names)
        for name in names:
            if name == 'pimc.py':  # safe_v22 changed it (documented in test_v22.py)
                self.assertEqual(safe_v21_pimc_text((HERE / name).read_text(encoding='utf-8')),
                                 (V20 / name).read_text(encoding='utf-8'))
                continue
            self.assertEqual((HERE / name).read_bytes(), (V20 / name).read_bytes(), name)
        ours = sorted(p.name for p in HERE.iterdir()
                      if p.is_file() and p.name != 'bot.py' and not p.name.startswith('test_')
                      and p.suffix in ('.py', '.sh'))
        self.assertEqual(ours, names)

    def test_bot_py_differs_only_in_documented_lines(self):
        text = safe_v21_text((HERE / 'bot.py').read_text(encoding='utf-8'))  # safe_v22 -> safe_v21
        self.assertEqual(safe_v20_text(text), (V20 / 'bot.py').read_text(encoding='utf-8'))


def weights(folder):
    result = subprocess.run(
        [sys.executable, '-c', 'import json, bot; print(json.dumps(bot.WEIGHTS, sort_keys=True))'],
        cwd=folder, capture_output=True, text=True, timeout=60, check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


class WeightsTests(unittest.TestCase):
    def test_weights_equal_safe_v20_plus_pos_loose(self):
        ours, theirs = weights(HERE), weights(V20)
        self.assertEqual(ours.pop('pos_loose'), 0.0)  # safe_v22: off by default (task 4.31 -> (d))
        for name in ('pp_leaf', 'pp6', 'pp7', 'pp_qpromo', 'pos_passed'):  # safe_v22 (test_v22.py)
            ours.pop(name)
        self.assertEqual(ours, theirs)


def board_of(fen):
    return FowBoard(fen)


def independent_loose(board, side):
    """Count our N/B/R/Q that no piece of ours could capture on if an enemy pawn stood there:
    move generation instead of attackers_mask (Codex 431c: an expectation that does not use the
    production function)."""
    count = 0
    for square, piece in board.piece_map().items():
        if piece.color != side or piece.piece_type not in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            continue
        probe = board.copy(stack=False)
        probe.turn = side
        probe.ep_square = None
        probe.set_piece_at(square, chess.Piece(chess.PAWN, not side))
        if not any(m.to_square == square for m in probe.generate_pseudo_legal_captures()):
            count += 1
    return count


def expected_loose_part(board, move, side, weight=0.15):
    piece = board.piece_at(move.from_square)
    if piece.piece_type == chess.KING and not board.is_castling(move):
        return 0.0
    after = board.copy(stack=False)
    after.push(move)
    return -weight * (independent_loose(after, side) - independent_loose(board, side))


class LooseCountTests(unittest.TestCase):
    def test_counts(self):
        W, B = chess.WHITE, chess.BLACK
        self.assertEqual(bot.loose_count(board_of('4k3/8/8/8/8/2N5/8/4K3 w - - 0 1'), W), 1)
        self.assertEqual(bot.loose_count(board_of('4k3/8/8/8/8/2N5/8/4K3 w - - 0 1'), B), 0)
        # the king defends an adjacent piece; a pawn defends
        self.assertEqual(bot.loose_count(board_of('4k3/8/8/8/8/8/3N4/4K3 w - - 0 1'), W), 0)
        self.assertEqual(bot.loose_count(board_of('4k3/8/8/8/8/2N5/1P6/4K3 w - - 0 1'), W), 0)
        # pawns and kings are never counted
        self.assertEqual(bot.loose_count(board_of('4k3/p7/8/8/8/8/P7/4K3 w - - 0 1'), W), 0)
        # own pawn on a3 blocks Ra1 from defending Na5: both are loose
        self.assertEqual(bot.loose_count(board_of('4k3/8/8/N7/8/P7/8/R3K3 w - - 0 1'), W), 2)
        # two rooks defend each other
        self.assertEqual(bot.loose_count(board_of('4k3/8/8/8/8/8/8/RR2K3 w - - 0 1'), W), 0)
        # black: queen d8 next to the king, bishop c5 alone
        self.assertEqual(bot.loose_count(board_of('3qk3/8/8/2b5/8/8/8/4K3 b - - 0 1'), B), 1)

    def test_matches_independent_count(self):
        for board in random_positions(80, seed=43):
            for side in (chess.WHITE, chess.BLACK):
                self.assertEqual(bot.loose_count(board, side), independent_loose(board, side), board.fen())


def term(fen, uci, **weights):
    board = board_of(fen)
    move = chess.Move.from_uci(uci)
    if not board.is_pseudo_legal(move):
        raise AssertionError(f'{uci} is not pseudo-legal in {fen}')
    with patch.dict(bot.WEIGHTS, {**LOOSE_ONLY, **weights}):
        return bot.position_term(board, move, board.turn, 20)


class LooseTermTests(unittest.TestCase):
    def test_defender_leaves(self):
        fen = 'k7/8/8/8/8/2N5/1P6/7K w - - 0 1'  # b2 defends Nc3
        self.assertAlmostEqual(term(fen, 'b2b4'), -0.15)
        self.assertAlmostEqual(term(fen, 'c3d5'), -0.15)   # the knight goes where nothing defends it
        self.assertAlmostEqual(term(fen, 'h1g2'), 0.0)

    def test_to_defended_square(self):
        fen = 'k7/8/8/8/8/8/3P4/1N5K w - - 0 1'  # Nb1 loose; d2 defends c3
        self.assertAlmostEqual(term(fen, 'b1c3'), +0.15)
        self.assertAlmostEqual(term(fen, 'b1a3'), 0.0)

    def test_capture_castling_promotion(self):
        # Nc3xd5: the knight lands where nothing defends it; the captured pawn is gone
        self.assertAlmostEqual(term('k7/8/8/3p4/8/2N5/1P6/7K w - - 0 1', 'c3d5'), -0.15)
        # O-O: before, both rooks are loose (the king blocks rank 1); after, Rf1 and Ra1 defend each other
        self.assertAlmostEqual(term('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'e1g1'), +0.30)
        # a new queen on a8 that nothing defends
        self.assertAlmostEqual(term('4k3/P7/8/8/8/8/8/4K3 w - - 0 1', 'a7a8q'), -0.15)
        # black too: Nc6 defended by b7; b7-b5 leaves it loose
        self.assertAlmostEqual(term('7k/1p6/2n5/8/8/8/8/K7 b - - 0 1', 'b7b5'), -0.15)

    def test_capture_opens_a_defending_line(self):
        # Ba2xb3 (b3 defended by c2) opens the a-file: Ra1 now defends Na6; Ra1 stays loose
        self.assertAlmostEqual(term('k7/8/N7/8/8/1p6/B1P5/R3K3 w - - 0 1', 'a2b3'), +0.15)

    def test_en_passant(self):
        # e5 alone defends Nf6; e5xd6 en passant leaves it loose (Codex 431c)
        fen = 'k7/8/5N2/3pP3/8/8/8/4K3 w - d6 0 1'
        board = board_of(fen)
        self.assertTrue(board.is_en_passant(chess.Move.from_uci('e5d6')))
        self.assertAlmostEqual(term(fen, 'e5d6'), -0.15)

    def test_promotions(self):
        # b7-b8: Rb1 defends b8 along the file; a new queen or rook also defends Rb1
        fen = '7k/1P6/8/8/8/8/8/1R2K3 w - - 0 1'
        self.assertAlmostEqual(term(fen, 'b7b8q'), +0.15)
        self.assertAlmostEqual(term(fen, 'b7b8r'), +0.15)
        self.assertAlmostEqual(term(fen, 'b7b8n'), 0.0)
        self.assertAlmostEqual(term(fen, 'b7b8b'), 0.0)

    def test_castling_both_colours(self):
        fen = 'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1'
        self.assertAlmostEqual(term(fen, 'e1c1'), +0.30)
        black = fen.replace(' w ', ' b ')
        self.assertAlmostEqual(term(black, 'e8g8'), +0.30)
        self.assertAlmostEqual(term(black, 'e8c8'), +0.30)

    def test_no_term_for_king_moves(self):
        # Kd1-d2 would defend the loose Nc3, but king moves (other than castling) get no loose term
        fen = 'k7/8/8/8/8/2N5/8/3K4 w - - 0 1'
        self.assertEqual(bot.loose_count(board_of(fen), chess.WHITE), 1)
        self.assertEqual(term(fen, 'd1d2'), 0.0)
        # and a king step away from a piece it defends costs nothing either
        self.assertEqual(term('k7/8/8/8/8/8/3N4/4K3 w - - 0 1', 'e1f1'), 0.0)

    def test_off_equals_safe_v20(self):
        rng = random.Random(41)
        compared = 0
        for board in random_positions(60, seed=42):
            moves = list(board.generate_pseudo_legal_moves())
            for move in rng.sample(moves, min(5, len(moves))):
                own = rng.randrange(30)
                with patch.dict(bot.WEIGHTS, pos_loose=0.0):
                    self.assertEqual(bot.position_term(board, move, board.turn, own),
                                     V20BOT.position_term(board, move, board.turn, own))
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


class PartialBoardTests(unittest.TestCase):
    def test_visible_boards(self):
        rng = random.Random(60)
        compared = nonzero = 0
        for board in random_positions(80, seed=61):
            side = board.turn
            rights = board.castling_rights & (chess.BB_RANK_1 if side == chess.WHITE else chess.BB_RANK_8)
            visible, moves = candidates(observation(board, side), side, rights, None)
            for move in rng.sample(moves, min(6, len(moves))):
                with patch.dict(bot.WEIGHTS, LOOSE_ONLY):
                    got = bot.position_term(visible, move, side, 20)
                want = expected_loose_part(visible, move, side)
                self.assertAlmostEqual(got, want, places=12, msg=f'{board.fen()} {move}')
                compared += 1
                nonzero += want != 0
        self.assertGreater(compared, 300)
        self.assertGreater(nonzero, 30)


class ScoreMoveTests(unittest.TestCase):
    def cases(self):
        rng = random.Random(50)
        for board in random_positions(70, seed=51):
            side = board.turn
            view = observation(board, side)
            sample = [board.copy(stack=False)]
            moves = list(board.generate_pseudo_legal_moves())
            for move in rng.sample(moves, min(6, len(moves))):
                yield board, move, side, view, sample, rng.randrange(30)

    def test_equals_safe_v20_plus_loose_part(self):
        compared = changed = 0
        for board, move, side, view, sample, own in self.cases():
            for belief in (sample, []):
                base = V20BOT.score_move(board, move, side, view, belief, own_moves=own)
                ours = bot.score_move(board, move, side, view, belief, own_moves=own)
                if base == bot.WEIGHTS['unsafe_king']:
                    self.assertEqual(ours, base)
                else:
                    part = expected_loose_part(board, move, side, bot.WEIGHTS['pos_loose'])
                    self.assertAlmostEqual(ours, base + part, places=9)
                    changed += part != 0
                with patch.dict(bot.WEIGHTS, pos_loose=0.0):
                    self.assertEqual(bot.score_move(board, move, side, view, belief, own_moves=own), base)
                compared += 1
        self.assertGreater(compared, 600)
        self.assertGreater(changed, 30)

    def test_hidden_danger_return_unchanged(self):
        """Every sampled board has a hidden rook on our king's file: unsafe_king, no loose term."""
        visible = FowBoard('4k3/8/8/8/8/8/8/1N2K3 w - - 0 1')
        world = FowBoard('4k3/8/8/4r3/8/8/8/1N2K3 w - - 0 1')
        view = observation(world, chess.WHITE)
        self.assertEqual(view[chess.E5], '?')
        move = chess.Move.from_uci('b1a3')
        with patch.dict(bot.WEIGHTS, LOOSE_ONLY):
            self.assertEqual(bot.position_term(visible, move, chess.WHITE, 0), 0.0)
        move = chess.Move.from_uci('b1d2')  # next to the king: one loose piece fewer
        with patch.dict(bot.WEIGHTS, LOOSE_ONLY):
            self.assertAlmostEqual(bot.position_term(visible, move, chess.WHITE, 0), 0.15)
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

    def test_weights_line_shows_pos_loose(self):
        err = self.run_bot()
        self.assertIn('[safe_v22] weights: queen_grab=2', err)
        self.assertIn('pos_rook=0.1 pos_early=15 pos_loose=0 ', err)  # safe_v22: off by default
        self.assertIn('[safe_v22] worker pool: 2 processes', err)
        self.assertIn('pos_loose=0.15 ', self.run_bot('--set', 'pos_loose=0.15'))  # safe_v22


# safe_v22 (task 4.32): the passed-pawn terms (pp_leaf, pp_qpromo, pos_passed) are off for these
# inherited tests; test_v22.py tests them. Wraps any setUpModule / tearDownModule defined above.
# safe_v22 ships pos_loose = 0 (task 4.31 -> (d)); this module still tests the pos_loose code at
# safe_v21's 0.15 (ScoreMoveTests reads the module default).
from unittest.mock import patch as _v22_patch  # noqa: E402
import bot as _v22_bot  # noqa: E402
_V22_OFF = _v22_patch.dict(_v22_bot.WEIGHTS, pp_leaf=0, pp_qpromo=0, pos_passed=0.0, pos_loose=0.15)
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
