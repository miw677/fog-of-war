"""safe_v22 tests (task 4.32): safe_v22 = safe_v21 + passed pawns in the search leaf (pp_leaf),
quiet queen promotions in the quiescence search (pp_qpromo) and a rule bonus for pushing a pawn that
is passed in the belief boards (pos_passed). Task 4.31 ended in rule (d), so safe_v22 ships
pos_loose = 0: the selected base is safe_v20 (safe_v21's code with pos_loose 0 = safe_v20 exactly,
test_v21.py). Score-level comparisons use bots/safe_v20/bot.py, loaded by path.

1. FilesTests: every file except bot.py, pimc.py and the tests is byte-identical to safe_v21's;
   bot.py and pimc.py rebuild safe_v21's files exactly from the documented changes below (so no
   unlisted change passes). test_v21.py and test_v20.py chain on safe_v21_text / safe_v21_pimc_text.
2. WeightsTests: WEIGHTS = safe_v21's with pos_loose 0 + pp_leaf 1, pp6 0.5, pp7 1.5, pp_qpromo 1,
   pos_passed 1.0 (and = safe_v20's + pos_loose 0 + the new weights).
3. PasserTests: PASSED_FRONT and passer_bonus against brute-force definitions (random boards, both
   colours) and hand cases.
4. QuietPromotionTests: with pp_qpromo the quiescence list is python-chess's captures plus exactly the
   quiet queen promotions of the side to move, in capture_order; off: python-chess's captures.
5. SearchTests: hand positions for both colours: a passed pawn on e6 is worth pushing (not rook
   checks); a black passed pawn on h3 makes a rook shuffle bad; the quiescence search finds a quiet
   promotion and does not promote onto an attacked square for nothing; the root's material() is 0.
6. PushTermTests: score_move = safe_v20's score_move + an independently computed push part (visible
   board without belief, share of surviving belief boards with); pos_passed 0 = safe_v20 exactly;
   no term for promotions, non-pawn moves, pushes below rank 5 or at the unsafe_king returns.
7. FlagsOffTests: with all three flags 0, world values and node counts, and the risks and
   Search.evaluate results over reused, unequally weighted worlds, equal safe_v21's pimc.Search on
   random positions (pimc.py loaded from bots/safe_v21 by path).
8. WorkerTests: a 2-process pool gives the serial search's values with the flags on; one
   persistent pool switched OFF -> ON -> OFF gives the serial values each time.
9. BenchJudgeTests: tools/decision_bench.py's judge forces pp_leaf and pp_qpromo to 0.
10. ProtocolTests: stdout only ready/move; the weights line shows the new weights.
"""
import importlib.util
import json
import math
import random
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
import pimc
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
V21 = HERE.parent / 'safe_v21'
V20 = HERE.parent / 'safe_v20'
BENCH = HERE.parent.parent / 'tools' / 'decision_bench.py'
NEW_WEIGHTS = {'pp_leaf': 1, 'pp6': 0.5, 'pp7': 1.5, 'pp_qpromo': 1, 'pos_passed': 1.0}
OFF = {'pp_leaf': 0, 'pp_qpromo': 0, 'pos_passed': 0.0}
INF = math.inf

# (safe_v22 text, safe_v21 text) for bot.py and pimc.py, each with one line of context; applied to
# safe_v22's files they give safe_v21's files exactly (FilesTests).
BOT_CHANGES = [
    ('#!/usr/bin/env python3\n"""safe_v22: safe_v21 + understands "passed pawns" (task 4.32).\nOf the 15 games arena v17 lost to opponents rated 1400–1599, in 4 the opponent pushed a passed pawn all the way to become a queen while our pieces moved back and forth,\nand the new queen then captured our king; in one more game we were 13 points of material ahead but only kept checking back and forth with a rook, did not push the pawns up, and drew by repetition. The cause: the search\nleaves count only material, and the capture search has no "direct queen promotion" either, so the search cannot see at all a pawn that is still two or three moves from promotion. Three changes:\n  - pp_leaf (pimc.py): the leaf material also gets a passed-pawn score: a passed pawn on rank 6 (counted from its own side) is pp6 = 0.5 pawns,\n    on rank 7 pp7 = 1.5 pawns (passed pawn: no enemy pawn in front of it on its own file or the two neighbouring files);\n  - pp_qpromo (pimc.py): the capture search also plays "direct queen promotion" moves;\n  - pos_passed (rule score): pushing our pawn up to rank 5 / 6 / 7 gains points by the difference in 0.2 / 0.5 / 1.0, times "after the push,\n    the share of possible boards where it is a passed pawn".\nWhen all three are 0, it is exactly the same as safe_v21. The default of pos_loose was changed to 0 (task 4.31: against safe_v20, safe_v21 scored only\n47.5%, not stronger), so the default safe_v22 = safe_v20 + the three changes above.\n\nsafe_v21: safe_v20 + "do not leave pieces unprotected" (task 4.31). Again only one rule is added, to the rule score (position_term); the search is unchanged.\nPieces are mostly lost when nobody protects them (often captured by pieces we cannot see). New rule pos_loose: after this move, among our knights, bishops, rooks and queens,\n',
     '#!/usr/bin/env python3\n"""safe_v21: safe_v20 + "do not leave pieces unprotected" (task 4.31). Again only one rule is added, to the rule score (position_term); the search is unchanged.\nPieces are mostly lost when nobody protects them (often captured by pieces we cannot see). New rule pos_loose: after this move, among our knights, bishops, rooks and queens,\n'),
    ('from belief import BeliefTracker as BaseBeliefTracker, visible_mask\nfrom pimc import PASSED_FRONT, Search, SearchExpired, equal_weights, repeated, world_pairs\nfrom uniform_random import OBSERVATION_CHARACTERS, ObservationTracker as BaseObservationTracker, candidates\n',
     'from belief import BeliefTracker as BaseBeliefTracker, visible_mask\nfrom pimc import Search, SearchExpired, equal_weights, repeated, world_pairs\nfrom uniform_random import OBSERVATION_CHARACTERS, ObservationTracker as BaseObservationTracker, candidates\n'),
    ("    'pos_loose': 0.0,  # safe_v22: off (task 4.31: safe_v21 scored 47.5% vs safe_v20)\n    # safe_v22 (task 4.32; pp_leaf 0, pp_qpromo 0 and pos_passed 0 = safe_v21): passed pawns in the\n    # search leaf (pp6 / pp7 pawns on the relative ranks 6 / 7), quiet queen promotions in the\n    # quiescence search, and a rule bonus for pushing a pawn that is passed in the belief boards.\n    'pp_leaf': 1,\n    'pp6': 0.5,\n    'pp7': 1.5,\n    'pp_qpromo': 1,\n    'pos_passed': 1.0,\n    'noise': 0.05,           # random noise, used to pick at random between moves that are about equal\n",
     "    'pos_loose': 0.15,\n    'noise': 0.05,           # random noise, used to pick at random between moves that are about equal\n"),
    ("def log(message):\n    print(f'[safe_v22] {message}', file=sys.stderr, flush=True)\n\n",
     "def log(message):\n    print(f'[safe_v21] {message}', file=sys.stderr, flush=True)\n\n"),
    ('\nPUSH_WEIGHT = {4: 0.2, 5: 0.5, 6: 1.0}  # safe_v22: relative rank index (0 = own back rank) -> PW\n\n\ndef passed_push_gain(move, side, moving):\n    """safe_v22 (task 4.32): PW(to) - PW(from) for a non-promoting pawn move of `side`, PW = 0.2 /\n    0.5 / 1.0 on the relative ranks 5 / 6 / 7 and 0 below; 0 for every other move."""\n    if moving.piece_type != chess.PAWN or move.promotion:\n        return 0.0\n    if side == chess.WHITE:\n        to_rank, from_rank = chess.square_rank(move.to_square), chess.square_rank(move.from_square)\n    else:\n        to_rank, from_rank = 7 - chess.square_rank(move.to_square), 7 - chess.square_rank(move.from_square)\n    return PUSH_WEIGHT.get(to_rank, 0.0) - PUSH_WEIGHT.get(from_rank, 0.0)\n\n\ndef is_passed(board, square, side):\n    """safe_v22: no enemy pawn on `board` ahead of a `side` pawn on `square` (own and adjacent files)."""\n    return not PASSED_FRONT[side][square] & board.pawns & board.occupied_co[not side]\n\n\ndef position_term(board, move, side, own_moves=None):\n',
     '\ndef position_term(board, move, side, own_moves=None):\n'),
    ("\n    # safe_v22 (task 4.32): pushing a pawn to the relative ranks 5-7; paid only where it is passed\n    push_gain = passed_push_gain(move, side, moving) if WEIGHTS['pos_passed'] else 0.0\n\n    if not sample:\n",
     '\n    if not sample:\n'),
    ("            score += WEIGHTS['check']\n        if push_gain > 0 and is_passed(after, move.to_square, side):\n            score += WEIGHTS['pos_passed'] * push_gain  # visible pawns only\n        return score + position_term(board, move, side, own_moves)\n",
     "            score += WEIGHTS['check']\n        return score + position_term(board, move, side, own_moves)\n"),
    ('    # Play this move on each possible board and see what happens\n    dead = checks = hung = passed = 0\n    loss = 0.0\n',
     '    # Play this move on each possible board and see what happens\n    dead = checks = hung = 0\n    loss = 0.0\n'),
    ('        loss += worst_loss(child, side)\n        if push_gain > 0 and is_passed(child, move.to_square, side):\n            passed += 1  # safe_v22: in this world the pushed pawn is passed\n        if grab and loss_on_square(child, move.to_square, side) > 0:\n',
     '        loss += worst_loss(child, side)\n        if grab and loss_on_square(child, move.to_square, side) > 0:\n'),
    ("        score -= WEIGHTS['moved_risk'] * sum(tail) / len(tail)\n    if push_gain > 0:\n        score += WEIGHTS['pos_passed'] * push_gain * passed / (n - dead)\n    return score + position_term(board, move, side, own_moves)\n",
     "        score -= WEIGHTS['moved_risk'] * sum(tail) / len(tail)\n    return score + position_term(board, move, side, own_moves)\n"),
    ("    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v22: v21 + passed pawns and quiet promotions)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n",
     "    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v21: v20 + penalty for undefended pieces)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n"),
    ("        'repeat_reply', 'fog_miss_them_capture', 'workers', 'pos_pst', 'pos_rights', 'pos_queen',\n        'pos_rook', 'pos_early', 'pos_loose', 'pp_leaf', 'pp6', 'pp7', 'pp_qpromo', 'pos_passed')))\n\n",
     "        'repeat_reply', 'fog_miss_them_capture', 'workers', 'pos_pst', 'pos_rights', 'pos_queen',\n        'pos_rook', 'pos_early', 'pos_loose')))\n\n"),
]
PIMC_CHANGES = [
    ('"""Bounded perfect-information search over belief worlds (FOW, not check chess).\n\nsafe_v22 (task 4.32): passed pawns on the relative ranks 6 and 7 count in the leaf (pp_leaf) and\nquiet queen promotions are searched in the quiescence search (pp_qpromo); both off = safe_v21."""\nimport math\n',
     '"""Bounded perfect-information search over belief worlds (FOW, not check chess)."""\nimport math\n'),
    ('\ndef _passed_front(color, square):\n    """safe_v22: the squares strictly ahead of a `color` pawn on `square`, on its own file and the\n    adjacent files (an enemy pawn on any of them stops the pawn from being passed)."""\n    file, rank = chess.square_file(square), chess.square_rank(square)\n    ranks = range(rank + 1, 8) if color == chess.WHITE else range(0, rank)\n    mask = 0\n    for f in range(max(0, file - 1), min(7, file + 1) + 1):\n        for r in ranks:\n            mask |= chess.BB_SQUARES[chess.square(f, r)]\n    return mask\n\n\nPASSED_FRONT = {color: [_passed_front(color, square) for square in chess.SQUARES]\n                for color in chess.COLORS}\nREL_RANK6 = {chess.WHITE: chess.BB_RANK_6, chess.BLACK: chess.BB_RANK_3}\nREL_RANK7 = {chess.WHITE: chess.BB_RANK_7, chess.BLACK: chess.BB_RANK_2}\n\n\ndef passer_bonus(board, color, pp6, pp7):\n    """safe_v22 (task 4.32): pp6 for each passed pawn of `color` on its relative rank 6, pp7 for each\n    one on its relative rank 7 (passed: no enemy pawn ahead on its file or an adjacent file)."""\n    pawns = board.pawns & board.occupied_co[color] & (REL_RANK6[color] | REL_RANK7[color])\n    if not pawns:\n        return 0.0\n    enemy = board.pawns & board.occupied_co[not color]\n    bonus = 0.0\n    for square in chess.scan_forward(pawns):\n        if not PASSED_FRONT[color][square] & enemy:\n            bonus += pp7 if chess.BB_SQUARES[square] & REL_RANK7[color] else pp6\n    return bonus\n\n\nclass Search:\n',
     '\nclass Search:\n'),
    ("        self.root = None  # (side, balance) of the current world's root, for rel_eval\n        # safe_v22 (task 4.32): pp_leaf adds the passed-pawn bonus to the material balance (pp6 /\n        # pp7 pawns per passed pawn on its relative rank 6 / 7); pp_qpromo adds quiet queen\n        # promotions to the quiescence move list. Both off (0) = safe_v21 exactly.\n        self.pp = ((float(weights.get('pp6', 0.5)), float(weights.get('pp7', 1.5)))\n                   if weights.get('pp_leaf', 0) else None)\n        self.qpromo = bool(weights.get('pp_qpromo', 0))\n\n",
     "        self.root = None  # (side, balance) of the current world's root, for rel_eval\n\n"),
    ('                    index -= 1\n            if self.qpromo:\n                # safe_v22 (task 4.32, pp_qpromo): quiet queen promotions join the list, ordered by\n                # their gain (queen - pawn) like a capture-promotion of nothing.\n                ahead = 8 if turn == chess.WHITE else -8\n                for from_square in chess.scan_reversed(pawns & REL_RANK7[turn]):\n                    to_square = from_square + ahead\n                    if not chess.BB_SQUARES[to_square] & board.occupied:\n                        decorated.append(((values[chess.QUEEN] - pawn_value, -pawn_value), index,\n                                          chess.Move(from_square, to_square, chess.QUEEN)))\n                        index -= 1\n        decorated.sort(reverse=True)\n',
     '                    index -= 1\n        decorated.sort(reverse=True)\n'),
    ('    def balance(self, board):\n        """Material (pawns) from the side to move\'s view, plus eval_v2 terms if on.\n        safe_v22 (pp_leaf): plus the side to move\'s passed-pawn bonus minus the other side\'s\n        (material path only; the world root uses this function too, so rel_eval scores changes)."""\n        if self.weights.get(\'eval_v2\', 0):\n',
     '    def balance(self, board):\n        """Material (pawns) from the side to move\'s view, plus eval_v2 terms if on."""\n        if self.weights.get(\'eval_v2\', 0):\n'),
    ('            return balance(board, self.values, self.weights)\n        value = sum(value * (chess.popcount(board.pieces_mask(pt, board.turn))\n                             - chess.popcount(board.pieces_mask(pt, not board.turn)))\n                    for pt, value in self.values.items() if value)\n        if self.pp:\n            value += (passer_bonus(board, board.turn, *self.pp)\n                      - passer_bonus(board, not board.turn, *self.pp))\n        return value\n\n',
     '            return balance(board, self.values, self.weights)\n        return sum(value * (chess.popcount(board.pieces_mask(pt, board.turn))\n                            - chess.popcount(board.pieces_mask(pt, not board.turn)))\n                   for pt, value in self.values.items() if value)\n\n'),
]


def _undo(text, changes, label):
    for new, old in changes:
        if text.count(new) != 1:
            raise AssertionError(f'{label}: documented change not found exactly once: {new[:80]!r}')
        text = text.replace(new, old)
    return text


def safe_v21_text(text):
    """safe_v22's bot.py text -> the safe_v21 text it was made from (test_v21/test_v20 chain on it)."""
    return _undo(text, BOT_CHANGES, 'bot.py')


def safe_v21_pimc_text(text):
    """safe_v22's pimc.py text -> safe_v21's (which equals safe_v20's and safe_v13's)."""
    return _undo(text, PIMC_CHANGES, 'pimc.py')


def load(path, name):
    """A file of another bot folder as a separate module (its own globals)."""
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = old


V21PIMC = load(V21 / 'pimc.py', '_task432_safe_v21_pimc')
# safe_v21's bot.py: its score_move is safe_v21's code; its imports resolve to our modules (pimc only
# gains names; the other modules are byte-identical, FilesTests).
V21BOT = load(V21 / 'bot.py', '_task432_safe_v21_bot')
# safe_v20's bot.py, the selected base (task 4.31 -> (d)); its imports resolve to our modules too.
V20BOT = load(V20 / 'bot.py', '_task432_safe_v20_bot')


def weights(folder):
    result = subprocess.run(
        [sys.executable, '-c', 'import json, bot; print(json.dumps(bot.WEIGHTS, sort_keys=True))'],
        cwd=folder, capture_output=True, text=True, timeout=60, check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


def search(extra=None, reuse=False):
    return pimc.Search(INF, dict(bot.WEIGHTS, **(extra or {})), bot.VALUES, reuse=reuse)


def brute_passed(board, square, color):
    """No enemy pawn ahead of `square` on its file or an adjacent file (definition, no masks)."""
    file, rank = chess.square_file(square), chess.square_rank(square)
    for other, piece in board.piece_map().items():
        if piece.piece_type != chess.PAWN or piece.color == color:
            continue
        if abs(chess.square_file(other) - file) > 1:
            continue
        ahead = chess.square_rank(other) > rank if color == chess.WHITE else chess.square_rank(other) < rank
        if ahead:
            return False
    return True


def relative_rank(square, color):
    return chess.square_rank(square) if color == chess.WHITE else 7 - chess.square_rank(square)


def brute_bonus(board, color, pp6=0.5, pp7=1.5):
    total = 0.0
    for square, piece in board.piece_map().items():
        if piece.piece_type == chess.PAWN and piece.color == color and brute_passed(board, square, color):
            total += {5: pp6, 6: pp7}.get(relative_rank(square, color), 0.0)
    return total


def distinct_world(board):
    """A copy of `board` without the side not to move's first piece other than the king (a second,
    different world for the tests that mix worlds; Codex 432d). None if there is no such piece."""
    for square in chess.scan_forward(board.occupied_co[not board.turn] & ~board.kings):
        other = board.copy(stack=False)
        other.remove_piece_at(square)
        return other
    return None


def common_moves(board, other, count):
    """Up to `count` of board's pseudo-legal moves that are pseudo-legal in `other` too."""
    return [m for m in board.generate_pseudo_legal_moves() if other.is_pseudo_legal(m)][:count]


def random_positions(count, seed, max_plies=60):
    """Positions from random play (as test_v21)."""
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


def endgame_boards(count, seed, promote=False):
    """Random sparse boards: two kings, 2-8 pawns on the ranks 2-7 (promote: at least one pawn of each
    colour on its relative rank 7), up to 3 other pieces; random side to move; no castling rights."""
    rng = random.Random(seed)
    found = []
    while len(found) < count:
        board = FowBoard(None)
        squares = rng.sample(range(8, 56), rng.randrange(2, 9))
        for square in squares:
            board.set_piece_at(square, chess.Piece(chess.PAWN, rng.random() < 0.5))
        if promote:
            for color, rank in ((chess.WHITE, 6), (chess.BLACK, 1)):
                square = chess.square(rng.randrange(8), rank)
                board.set_piece_at(square, chess.Piece(chess.PAWN, color))
        free = [s for s in chess.SQUARES if board.piece_at(s) is None]
        rng.shuffle(free)
        board.set_piece_at(free.pop(), chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(free.pop(), chess.Piece(chess.KING, chess.BLACK))
        for _ in range(rng.randrange(0, 4)):
            square = free.pop()
            piece_type = rng.choice((chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
            board.set_piece_at(square, chess.Piece(piece_type, rng.random() < 0.5))
        board.turn = rng.random() < 0.5
        board.castling_rights = 0
        found.append(board)
    return found


class FilesTests(unittest.TestCase):
    def test_other_files_identical_to_safe_v21(self):
        def names(folder):
            return sorted(p.name for p in folder.iterdir()
                          if p.is_file() and p.name not in ('bot.py', 'pimc.py')
                          and not p.name.startswith('test_') and p.suffix in ('.py', '.sh'))
        theirs = names(V21)
        self.assertIn('pst.py', theirs)
        self.assertEqual(names(HERE), theirs)
        for name in theirs:
            self.assertEqual((HERE / name).read_bytes(), (V21 / name).read_bytes(), name)

    def test_bot_and_pimc_differ_only_in_documented_lines(self):
        self.assertEqual(safe_v21_text((HERE / 'bot.py').read_text(encoding='utf-8')),
                         (V21 / 'bot.py').read_text(encoding='utf-8'))
        self.assertEqual(safe_v21_pimc_text((HERE / 'pimc.py').read_text(encoding='utf-8')),
                         (V21 / 'pimc.py').read_text(encoding='utf-8'))


class WeightsTests(unittest.TestCase):
    def test_weights_equal_safe_v21_plus_new(self):
        ours, theirs, base = weights(HERE), weights(V21), weights(V20)
        for name, value in NEW_WEIGHTS.items():
            self.assertEqual(ours.pop(name), value, name)
        self.assertEqual(ours.pop('pos_loose'), 0.0)  # task 4.31 -> (d): base safe_v20
        self.assertEqual(theirs.pop('pos_loose'), 0.15)
        self.assertEqual(ours, theirs)
        self.assertEqual(ours, base)


class PasserTests(unittest.TestCase):
    def test_front_masks(self):
        for color in chess.COLORS:
            for square in chess.SQUARES:
                expected = 0
                for other in chess.SQUARES:
                    near = abs(chess.square_file(other) - chess.square_file(square)) <= 1
                    ahead = (chess.square_rank(other) > chess.square_rank(square) if color == chess.WHITE
                             else chess.square_rank(other) < chess.square_rank(square))
                    if near and ahead:
                        expected |= chess.BB_SQUARES[other]
                self.assertEqual(pimc.PASSED_FRONT[color][square], expected, (color, square))

    def test_bonus_matches_brute_force(self):
        nonzero = 0
        for board in endgame_boards(3000, seed=432):
            for color in chess.COLORS:
                got = pimc.passer_bonus(board, color, 0.5, 1.5)
                self.assertAlmostEqual(got, brute_bonus(board, color), places=12, msg=board.fen())
                nonzero += got > 0
                self.assertAlmostEqual(pimc.passer_bonus(board, color, 0.2, 0.9),
                                       brute_bonus(board, color, 0.2, 0.9), places=12)
        self.assertGreater(nonzero, 500)

    def test_hand_cases(self):
        def bonus(fen, color):
            return pimc.passer_bonus(chess.Board(fen), color, 0.5, 1.5)
        W, B = chess.WHITE, chess.BLACK
        self.assertEqual(bonus('4k3/8/4P3/8/8/8/8/4K3 w - - 0 1', W), 0.5)     # e6 passed
        self.assertEqual(bonus('4k3/3p4/4P3/8/8/8/8/4K3 w - - 0 1', W), 0.0)   # d7 stops it
        self.assertEqual(bonus('4k3/8/4P3/3p4/8/8/8/4K3 w - - 0 1', W), 0.5)   # a pawn behind does not
        self.assertEqual(bonus('4k3/8/4P3/8/8/8/8/4K3 w - - 0 1', B), 0.0)
        self.assertEqual(bonus('4k3/P7/8/8/8/8/7p/4K3 w - - 0 1', W), 1.5)     # a7, edge file
        self.assertEqual(bonus('4k3/P7/8/8/8/8/7p/4K3 w - - 0 1', B), 1.5)     # h2 = black's rank 7
        self.assertEqual(bonus('4k3/8/8/4P3/8/8/8/4K3 w - - 0 1', W), 0.0)     # rank 5: nothing
        self.assertEqual(bonus('4k3/8/8/8/8/2p5/8/4K3 w - - 0 1', B), 0.5)     # c3 = black's rank 6
        self.assertEqual(bonus('4k3/8/8/8/8/2p5/1P6/4K3 w - - 0 1', B), 0.0)   # b2 stops c3


class QuietPromotionTests(unittest.TestCase):
    def test_capture_list_off_and_on(self):
        promotions = 0
        for board in endgame_boards(500, seed=7, promote=True):
            off, on = search(OFF), search({'pp_qpromo': 1})
            reference = tuple(sorted(board.generate_pseudo_legal_captures(),
                                     key=lambda m: off.capture_order(board, m), reverse=True))
            self.assertEqual(off.sorted_captures(board), reference, board.fen())
            quiet = [m for m in board.generate_pseudo_legal_moves()
                     if m.promotion == chess.QUEEN and not board.is_capture(m)]
            expected = tuple(sorted(list(board.generate_pseudo_legal_captures()) + quiet,
                                    key=lambda m: on.capture_order(board, m), reverse=True))
            self.assertEqual(on.sorted_captures(board), expected, board.fen())
            promotions += len(quiet)
        self.assertGreater(promotions, 150)

    def test_blocked_promotion_square(self):
        board = FowBoard('4n2k/4P3/8/8/8/8/8/K7 w - - 0 1')  # e8 is occupied: no quiet promotion
        self.assertEqual([m for m in search({'pp_qpromo': 1}).sorted_captures(board) if m.promotion], [])


class SearchTests(unittest.TestCase):
    ON = {'pp_leaf': 1, 'pp_qpromo': 1}

    def world_value(self, fen, uci, extra):
        board = FowBoard(fen)
        return search(extra).world_value(board, chess.Move.from_uci(uci))

    def test_push_beats_rook_checks(self):
        for fen, push, check in (('8/8/4P3/7k/4R3/8/8/K7 w - - 0 1', 'e6e7', 'e4e5'),
                                 ('k7/8/8/4r3/K7/4p3/8/8 b - - 0 1', 'e3e2', 'e5e4')):
            on_push, on_check = self.world_value(fen, push, self.ON), self.world_value(fen, check, self.ON)
            self.assertGreater(on_push, on_check + 0.5, fen)
            self.assertGreater(on_push, 0.8, fen)  # the search sees the new queen
            self.assertEqual(self.world_value(fen, push, OFF), 0.0, fen)  # material only: nothing

    def test_enemy_passer_makes_a_shuffle_bad(self):
        for fen, shuffle, stop in (('k7/8/8/8/8/7p/4RK2/8 w - - 0 1', 'e2d2', 'f2g3'),
                                   ('8/4rk2/7P/8/8/8/8/K7 b - - 0 1', 'e7d7', 'f7g6')):
            on_shuffle = self.world_value(fen, shuffle, self.ON)
            self.assertLess(on_shuffle, self.world_value(fen, shuffle, OFF) - 0.15, fen)
            self.assertGreater(self.world_value(fen, stop, self.ON), on_shuffle + 0.4, fen)

    def quiescence(self, fen, extra):
        board = FowBoard(fen)
        s = search(extra)
        s.root = (board.turn, s.balance(board))
        return s, board, s.quiescence(board, 4)

    def test_quiescence_finds_a_quiet_promotion(self):
        for fen in ('k7/4P3/8/8/8/8/8/K7 w - - 0 1', 'k7/8/8/8/8/8/4p3/7K b - - 0 1'):
            self.assertGreater(self.quiescence(fen, self.ON)[2], 0.8, fen)
            self.assertEqual(self.quiescence(fen, OFF)[2], 0.0, fen)

    def test_no_promotion_onto_an_attacked_square(self):
        fen = 'r6k/4P3/8/8/8/8/8/7K w - - 0 1'  # the rook on a8 takes a queen on e8
        s, board, value = self.quiescence(fen, self.ON)
        self.assertEqual(value, 0.0)  # stand pat: the promotion would only lose the pawn
        board.push(chess.Move.from_uci('e7e8q'))
        self.assertGreater(s.quiescence(board, 3), 0.3)  # black's view: Rxe8 wins

    def test_root_material_is_zero(self):
        for board in endgame_boards(200, seed=9):
            s = search(self.ON)
            s.root = (board.turn, s.balance(board))
            if s.weights.get('rel_eval', 0):
                self.assertEqual(s.material(board), 0.0, board.fen())

    def test_leaf_bonus_in_balance(self):
        for board in endgame_boards(300, seed=10):
            on, off = search(self.ON), search(OFF)
            expected = off.balance(board) + brute_bonus(board, board.turn) - brute_bonus(board, not board.turn)
            self.assertAlmostEqual(on.balance(board), expected, places=12, msg=board.fen())


def expected_push_part(board, move, side, sample, weight=1.0):
    """The pos_passed part from the definitions (no bot helpers)."""
    piece = board.piece_at(move.from_square)
    if piece is None or piece.piece_type != chess.PAWN or move.promotion:
        return 0.0
    table = {4: 0.2, 5: 0.5, 6: 1.0}
    gain = table.get(relative_rank(move.to_square, side), 0.0) - table.get(relative_rank(move.from_square, side), 0.0)
    if gain <= 0:
        return 0.0
    if not sample:
        after = board.copy(stack=False)
        after.push(move)
        return weight * gain if brute_passed(after, move.to_square, side) else 0.0
    alive = passed = 0
    for world in sample:
        child = world.copy(stack=False)
        child.push(move)
        king = child.king(side)
        if king is None or child.is_attacked_by(not side, king):
            continue
        alive += 1
        passed += brute_passed(child, move.to_square, side)
    return weight * gain * passed / alive if alive else 0.0


class PushTermTests(unittest.TestCase):
    def score(self, board, move, side, view, sample, **weights):
        with patch.dict(bot.WEIGHTS, weights):
            return bot.score_move(board, move, side, view, sample, own_moves=20)

    def test_hand_cases(self):
        W, B = chess.WHITE, chess.BLACK
        cases = [  # (visible fen, move, side, sample fens (None: no belief), expected part)
            ('4k3/8/8/4P3/8/8/8/4K3 w - - 0 1', 'e5e6', W, None, 0.3),
            ('4k3/8/4P3/8/8/8/8/4K3 w - - 0 1', 'e6e7', W, None, 0.5),
            ('4k3/8/8/8/4p3/8/8/4K3 b - - 0 1', 'e4e3', B, None, 0.3),
            ('4k3/8/8/8/8/8/4P3/4K3 w - - 0 1', 'e2e4', W, None, 0.0),        # below rank 5
            ('4k3/8/8/3p4/8/8/8/4K3 w - - 0 1', 'e1e2', W, None, 0.0),        # not a pawn
            ('8/4P2k/8/8/8/8/8/4K3 w - - 0 1', 'e7e8q', W, None, 0.0),        # promotion
            ('4k3/3p4/8/4P3/8/8/8/4K3 w - - 0 1', 'e5e6', W, None, 0.0),      # d7 stops it
            ('4k3/8/8/4P3/8/8/8/4K3 w - - 0 1', 'e5e6', W,                    # 2 of 4 boards
             ['4k3/3p4/8/4P3/8/8/8/4K3 w - - 0 1'] * 2 + ['4k3/8/8/4P3/8/8/8/4K3 w - - 0 1'] * 2, 0.15),
            ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', 'e5d6', W, None, 0.3),      # en passant to rank 6
            ('4k3/8/8/4P3/8/8/8/4K3 w - - 0 1', 'e5e6', W,                    # mixed survival (Codex 432c):
             ['4k3/8/8/4P3/8/8/8/4K3 w - - 0 1'] * 2                           # 2 passed,
             + ['4k3/3p4/8/4P3/8/8/8/4K3 w - - 0 1']                           # 1 blocked,
             + ['4k3/8/8/4P3/8/8/8/r3K3 w - - 0 1'], 0.2),                     # 1 dead: 0.3 x 2/3
        ]
        for fen, uci, side, sample_fens, part in cases:
            board, move = FowBoard(fen), chess.Move.from_uci(uci)
            view = observation(board, side)
            sample = [FowBoard(f) for f in sample_fens] if sample_fens else []
            on = self.score(board, move, side, view, sample, pos_passed=1.0)
            off = self.score(board, move, side, view, sample, pos_passed=0.0)
            self.assertAlmostEqual(on - off, part, places=12, msg=f'{fen} {uci}')
            self.assertAlmostEqual(part, expected_push_part(board, move, side, sample), places=12)

    def test_equals_safe_v20_plus_push_part(self):
        rng = random.Random(77)
        compared = changed = 0
        for board in endgame_boards(400, seed=78):
            side = board.turn
            if board.king(side) is None:
                continue
            view = observation(board, side)
            moves = [m for m in board.generate_pseudo_legal_moves()
                     if board.piece_type_at(m.from_square) == chess.PAWN] or list(board.generate_pseudo_legal_moves())
            for move in rng.sample(moves, min(4, len(moves))):
                for sample in ([board.copy(stack=False)], []):
                    base = V20BOT.score_move(board, move, side, view, sample, own_moves=20)
                    ours = bot.score_move(board, move, side, view, sample, own_moves=20)
                    if base == bot.WEIGHTS['unsafe_king']:
                        self.assertEqual(ours, base)
                    else:
                        part = expected_push_part(board, move, side, sample, bot.WEIGHTS['pos_passed'])
                        self.assertAlmostEqual(ours, base + part, places=9, msg=f'{board.fen()} {move}')
                        changed += part != 0
                    with patch.dict(bot.WEIGHTS, OFF):
                        self.assertEqual(bot.score_move(board, move, side, view, sample, own_moves=20), base)
                    compared += 1
        self.assertGreater(compared, 1000)
        self.assertGreater(changed, 100)

    def test_unsafe_king_return_unchanged(self):
        """Every sampled board has a hidden rook on our king's file: unsafe_king, no push term."""
        visible = FowBoard('6k1/8/8/3P4/8/8/8/4K3 w - - 0 1')
        world = FowBoard('6k1/4r3/8/3P4/8/8/8/4K3 w - - 0 1')
        view = observation(world, chess.WHITE)
        move = chess.Move.from_uci('d5d6')
        base = V20BOT.score_move(visible, move, chess.WHITE, view, [world, world], own_moves=20)
        self.assertEqual(base, bot.WEIGHTS['unsafe_king'])
        self.assertEqual(bot.score_move(visible, move, chess.WHITE, view, [world, world], own_moves=20), base)


class FlagsOffTests(unittest.TestCase):
    def test_world_values_and_nodes_equal_safe_v21(self):
        weights = dict(bot.WEIGHTS, **OFF)
        compared = 0
        boards = random_positions(20, seed=4321) + endgame_boards(20, seed=4322, promote=True)
        for board in boards:
            for move in list(board.generate_pseudo_legal_moves())[:10]:
                ours = pimc.Search(INF, weights, bot.VALUES)
                theirs = V21PIMC.Search(INF, weights, bot.VALUES)
                self.assertEqual(ours.world_value(board.copy(), move),
                                 theirs.world_value(board.copy(), move), f'{board.fen()} {move}')
                self.assertEqual(ours.nodes, theirs.nodes)
                compared += 1
        self.assertGreater(compared, 250)

    def test_evaluate_equals_safe_v21_with_reused_worlds(self):
        """Codex 432c/432d: risks and Search.evaluate (reuse=True, a repeated world plus a different
        world, unequal weights) equal safe_v21's with the flags off; the weights matter (changing them
        changes some results). (Flags-off final choices: test_v13's deterministic self-play
        comparison with safe_v12 runs with these flags off.)"""
        weights = dict(bot.WEIGHTS, **OFF)
        compared = weighted = 0
        for board in endgame_boards(10, seed=4325, promote=True) + random_positions(10, seed=4326):
            other = distinct_world(board)
            moves = common_moves(board, other, 6) if other is not None else []
            if not moves:
                continue
            worlds = [(board, 1.0), (other, 3.0), (board, 1.0), (board.copy(stack=False), 2.0)]
            results = []
            for module in (pimc, V21PIMC):
                s = module.Search(INF, weights, bot.VALUES, reuse=True)
                risks, done = s.risks(moves, worlds, board.turn)
                result = s.evaluate(moves, worlds, risks, done)
                results.append((risks, done, result.values, result.worlds, result.nodes, result.mass))
            self.assertEqual(results[0], results[1], board.fen())
            s = pimc.Search(INF, weights, bot.VALUES, reuse=True)
            flat = [(board, 1.0), (other, 1.0), (board, 1.0), (board.copy(stack=False), 1.0)]
            risks, done = s.risks(moves, flat, board.turn)
            weighted += s.evaluate(moves, flat, risks, done).values != results[0][2]
            compared += 1
        self.assertGreaterEqual(compared, 15)
        self.assertGreater(weighted, 0)

    def test_flags_on_change_some_values(self):
        changed = 0
        for board in endgame_boards(20, seed=4323, promote=True):
            for move in list(board.generate_pseudo_legal_moves())[:6]:
                on = search({'pp_leaf': 1, 'pp_qpromo': 1}).world_value(board.copy(), move)
                off = search(OFF).world_value(board.copy(), move)
                changed += on != off
        self.assertGreater(changed, 20)


class WorkerTests(unittest.TestCase):
    def test_pool_rows_equal_serial_with_flags_on(self):
        import workers
        pool = workers.Pool(2)
        try:
            weights = dict(bot.WEIGHTS, **NEW_WEIGHTS)
            changed = 0
            for board in endgame_boards(12, seed=5, promote=True):
                moves = list(board.generate_pseudo_legal_moves())[:8]
                rows, _ = pool.rows([board], moves, INF, weights, bot.VALUES)
                serial = search(NEW_WEIGHTS, reuse=True).world_row(board.copy(stack=False), moves)
                self.assertEqual(rows[0], [serial[m] for m in moves], board.fen())
                off = search(OFF, reuse=True).world_row(board.copy(stack=False), moves)
                changed += [serial[m] for m in moves] != [off[m] for m in moves]
            self.assertGreater(changed, 0)
        finally:
            pool.close()


    def test_one_pool_off_on_off(self):
        """Codex 432c/432d: one persistent pool, weights OFF -> ON -> OFF on identical inputs. Each call
        sends 4 boards (two different worlds, twice), so both workers get boards in every phase (the
        pool hands the first two boards to the two idle workers at once)."""
        import workers
        off_w, on_w = dict(bot.WEIGHTS, **OFF), dict(bot.WEIGHTS, **NEW_WEIGHTS)

        def serial(extra, world, moves):
            row = search(extra, reuse=True).world_row(world.copy(stack=False), moves)
            return [row[m] for m in moves]

        for board in endgame_boards(60, seed=8, promote=True):
            other = distinct_world(board)
            moves = common_moves(board, other, 8) if other is not None else []
            if moves and serial(OFF, board, moves) != serial(NEW_WEIGHTS, board, moves):
                break
        else:
            self.fail('no board where the flags change a value')
        boards = [board, other, board, other]
        want_off = [serial(OFF, b, moves) for b in boards]
        want_on = [serial(NEW_WEIGHTS, b, moves) for b in boards]
        self.assertNotEqual(want_off, want_on)
        pool = workers.Pool(2)
        try:
            first, _ = pool.rows(boards, moves, INF, off_w, bot.VALUES)
            middle, _ = pool.rows(boards, moves, INF, on_w, bot.VALUES)
            last, _ = pool.rows(boards, moves, INF, off_w, bot.VALUES)
        finally:
            pool.close()
        self.assertEqual(first, want_off)
        self.assertEqual(middle, want_on)
        self.assertEqual(last, first)


class BenchJudgeTests(unittest.TestCase):
    def test_judge_forces_the_new_search_flags_off(self):
        text = BENCH.read_text(encoding='utf-8')
        self.assertIn("judge_weights = dict(W, fog_checks=0, rel_eval=1, pimc_scale=4.0, pimc_lead=0,\n"
                      "                         pp_leaf=0, pp_qpromo=0)", text)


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

    def test_weights_line_shows_the_new_weights(self):
        err = self.run_bot()
        self.assertIn('[safe_v22] weights: queen_grab=2', err)
        self.assertIn('pos_loose=0 pp_leaf=1 pp6=0.5 pp7=1.5 pp_qpromo=1 pos_passed=1\n', err)
        self.assertIn('[safe_v22] worker pool: 2 processes', err)
        self.assertIn('pp_leaf=0 ', self.run_bot('--set', 'pp_leaf=0'))


if __name__ == '__main__':
    unittest.main()
