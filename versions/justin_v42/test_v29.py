"""safe_v29 tests (task 4.39): safe_v29 = safe_v28 + the leaf vision term leaf_vis (fowcore view_count
in the leaf balance of the world search; an 18th search parameter; leaf_vis 0 by default).
Plan: logs/task439_plan.md. Run build.sh first (it makes libfowcore.so).
1. FilesTests: every file except bot.py, fastsearch.py, fowcore.cpp, pimc.py, README.md and the test
   files is byte-identical to safe_v28's; those four rebuild safe_v28's exactly from the documented
   changes.
   The inherited FilesTests / WeightsTests are skipped here: the chain is this exact rebuild plus
   safe_v28's own suite (which checks its own base, and so on).
2. WeightsTests: WEIGHTS equal safe_v28's plus leaf_vis 0.
3. VisionTests: fastsearch.vision (fowcore view_count) = a Python reference (python-chess attacks of
   the pieces other than the king, pawn captures onto enemy pieces and pushes, own squares left out)
   on random-game positions (castling, en passant, promotions) and arena positions, both sides; the
   reference plus the king's squares = belief.visible_mask without en passant (the referee's view);
   a bad side is rejected; a king-only side sees 0.
4. RowTests: leaf_vis 0 = safe_v28's library (values and node counts; cpp_extra 0-2, fog checks on);
   leaf_vis > 0 with cpp_extra 0, pimc_depth 0, q_evasions 0, fog_checks 0 = a Python reference
   (min over the replies of 0.9 tanh((material + vis x view difference, change since the root) /
   scale)); a hand position where the vision-gaining knight move gains value; the parameter vector
   has 18 entries; supported() rejects nan / |leaf_vis| > 1 and fowcore rejects |vis| > 1.
5. PythonParityTests (Codex 439a): pimc.Search has the same term; pimc.view_count = fowcore's; the C++
   search = the Python search with leaf_vis on (test_v25's value variants: fog checks off, rel_eval
   0, no evasions, capture depth 2, capture miss rates; extra plies 1 and 2 against its Reference).
6. ProtocolTests: stdout only ready/move; the weights line ends with leaf_vis=0; with
   --set leaf_vis=0.05 the bot answers and logs leaf_vis=0.05.
"""
import ctypes
import json
import math
import random
import subprocess
import sys
import unittest
from pathlib import Path

import chess

import bot
import fastsearch
import pimc
import test_v25 as T25  # helpers of the inherited C++ = Python value tests (its classes are not collected here)
from belief import visible_mask
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v28'
LIVE = HERE.parent.parent / 'data' / 'arena' / 'live'
CHANGED_FILES = {'bot.py', 'fastsearch.py', 'fowcore.cpp', 'pimc.py', 'README.md'}
# (safe_v29 text, safe_v28 text) per changed file, each new text occurs once
CHANGES = {
    'bot.py': [
    ('#!/usr/bin/env python3\n"""safe_v29: safe_v28 + the "view" term leaf_vis at the search leaves (task 4.39).\nWhen the search on each possible board reaches its end (a leaf), it used to look only at the material change; now it also adds leaf_vis x the change in (squares the side to move can see\n- squares the other side can see). Seen squares are counted by view_count in fowcore.cpp: same rules as the view of the referee,\nbut squares seen by the king do not count (else the search would like to send the king to open squares), en passant does not count, and squares where its own pieces stand do not count.\nBoth the C++ search and the Python search (pimc.view_count) have it, and the values are exactly the same.\nleaf_vis defaults to 0 (exactly the same as safe_v28); A439 uses --set leaf_vis=0.05 (0.05 pawns per square).\nWhy: leaves look only at material, so the search does not reward activity and information; in the arena, at equal material, the side that sees more wins more (a correlation, not necessarily cause and effect).\n\nsafe_v28: safe_v25 + the "hidden check exposure" term P_TH (task 4.37).\nFor each legal move, look at every possible board of the belief (by weight): after the move, does the opponent have a "non-capturing" move that, from a square we cannot see,\n',
     '#!/usr/bin/env python3\n"""safe_v28: safe_v25 + the "hidden check exposure" term P_TH (task 4.37).\nFor each legal move, look at every possible board of the belief (by weight): after the move, does the opponent have a "non-capturing" move that, from a square we cannot see,\n'),
    ("    'th_weight': 0.0,\n    # safe_v29 (task 4.39): leaf value += leaf_vis x (squares seen by the side to move's pieces other\n    # than the king - the same for the other side), pawns per square, in the world search.\n    # 0 = the base version (safe_v28).\n    'leaf_vis': 0.0,\n}\n",
     "    'th_weight': 0.0,\n}\n"),
    ("def log(message):\n    print(f'[safe_v29] {message}', file=sys.stderr, flush=True)\n\n",
     "def log(message):\n    print(f'[safe_v28] {message}', file=sys.stderr, flush=True)\n\n"),
    ("    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v29: safe_v28 + leaf vision term)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n",
     "    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v28: safe_v25 + P_TH term)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n"),
    ("        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'th_weight', 'leaf_vis')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n",
     "        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'th_weight')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n"),
],
    'fastsearch.py': [
    ("LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libfowcore.so')\nVERSION = 3  # safe_v29: leaf_vis and fow_vision (task 4.39); 2: safe_v28 fow_th (task 4.37)\n\n",
     "LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libfowcore.so')\nVERSION = 2  # safe_v28: fow_th (task 4.37)\n\n"),
    ('        lib.fow_th.restype = ctypes.c_int\n        lib.fow_vision.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,\n                                   ctypes.c_int, ctypes.c_int]\n        lib.fow_vision.restype = ctypes.c_int\n        _lib = lib\n',
     '        lib.fow_th.restype = ctypes.c_int\n        _lib = lib\n'),
    ('def params(weights, values):\n    """fowcore\'s parameter vector, read exactly as pimc.Search reads the weights. safe_v29 (task 4.39):\n    an 18th entry, leaf_vis (pimc.Search has the same term: pimc.view_count)."""\n    return (ctypes.c_double * 18)(\n        float(weights[\'pimc_scale\']),\n',
     'def params(weights, values):\n    """fowcore\'s parameter vector, read exactly as pimc.Search reads the weights."""\n    return (ctypes.c_double * 17)(\n        float(weights[\'pimc_scale\']),\n'),
    ("        float(max(0, int(weights.get('cpp_extra', 0)))),\n        0.0, *(float(values.get(piece, 0)) for piece in range(1, 7)),\n        float(weights.get('leaf_vis', 0.0)))\n\n",
     "        float(max(0, int(weights.get('cpp_extra', 0)))),\n        0.0, *(float(values.get(piece, 0)) for piece in range(1, 7)))\n\n"),
    ("                   float(weights.get('fog_miss_them_capture', -1.0))]\n        vis = float(weights.get('leaf_vis', 0.0))  # safe_v29 (task 4.39): fowcore takes |vis| <= 1\n    except (TypeError, ValueError, OverflowError, KeyError):\n",
     "                   float(weights.get('fog_miss_them_capture', -1.0))]\n    except (TypeError, ValueError, OverflowError, KeyError):\n"),
    ('    return (0 <= max(0, depth) <= 32 and -64 <= evasions <= 64 and 0 <= max(0, extra) <= 8\n            and all(math.isfinite(x) for x in numbers) and math.isfinite(vis) and abs(vis) <= 1.0)\n\n',
     '    return (0 <= max(0, depth) <= 32 and -64 <= evasions <= 64 and 0 <= max(0, extra) <= 8\n            and all(math.isfinite(x) for x in numbers))\n\n'),
    ('    status = _lib.fow_row(words(board), int(board.turn), ep_of(board), board.halfmove_clock,\n                          codes, len(legal), params(weights, values), 18, float(deadline),\n                          results, ctypes.byref(nodes))\n',
     '    status = _lib.fow_row(words(board), int(board.turn), ep_of(board), board.halfmove_clock,\n                          codes, len(legal), params(weights, values), 17, float(deadline),\n                          results, ctypes.byref(nodes))\n'),
    ('\ndef vision(board, side):\n    """safe_v29 (task 4.39) test hook: fowcore\'s view_count, the number of squares that the pieces of\n    `side` other than the king see on `board`, own squares left out (belief.visible_mask without en\n    passant and without the king\'s squares)."""\n    count = _lib.fow_vision(words(board), int(board.turn), ep_of(board), board.halfmove_clock, int(side))\n    if count < 0:\n        raise Unsupported(count)\n    return count\n\n\ndef moves(board, captures_only=False):\n',
     '\ndef moves(board, captures_only=False):\n'),
],
    'fowcore.cpp': [
    ('// safe_v28 (task 4.37): fow_th, the hidden-check exposure flags of our moves (fow_version 2).\n// safe_v29 (task 4.39): leaf_vis, a vision term in the leaf value (an 18th parameter; 0 = material\n// only, the same values and nodes as safe_v28), and the test hook fow_vision (fow_version 3).\n//\n',
     '// safe_v28 (task 4.37): fow_th, the hidden-check exposure flags of our moves (fow_version 2).\n//\n'),
    ("\n// safe_v29 (task 4.39): the number of squares the pieces of `side` other than the king see, own squares\n// left out, by the referee's view rule without en passant (belief.visible_mask without the king's\n// squares): the attacks of knights, bishops, rooks and queens, pawn captures onto enemy pieces, single\n// and double pawn pushes. The king is left out (plan Amendment 2): a king-vision bonus would favour\n// open king squares, in the middlegame and when escaping a check. It does not depend on whose turn it\n// is. Used by the leaf term leaf_vis (Params.vis).\nconst U64 FILE_A_MASK = 0x0101010101010101ULL, FILE_H_MASK = FILE_A_MASK << 7;\nconst U64 RANK_3_MASK = 0xFFULL << 16, RANK_4_MASK = 0xFFULL << 24;\nconst U64 RANK_5_MASK = 0xFFULL << 32, RANK_6_MASK = 0xFFULL << 40;\n\nint view_count(const Board& b, int side) {\n    U64 own = b.occ[side], enemy = b.occ[!side], occ = own | enemy, mask = 0;\n    for (U64 x = own & b.pcs[KNIGHT]; x; x &= x - 1) mask |= KNIGHT_ATT[lsb(x)];\n    for (U64 x = own & (b.pcs[BISHOP] | b.pcs[QUEEN]); x; x &= x - 1) mask |= bishop_att(lsb(x), occ);\n    for (U64 x = own & (b.pcs[ROOK] | b.pcs[QUEEN]); x; x &= x - 1) mask |= rook_att(lsb(x), occ);\n    U64 pawns = own & b.pcs[PAWN];\n    if (pawns) {\n        if (side == WHITE) {\n            mask |= (((pawns & ~FILE_A_MASK) << 7) | ((pawns & ~FILE_H_MASK) << 9)) & enemy;\n            U64 single = (pawns << 8) & ~occ;\n            mask |= single | ((single << 8) & ~occ & (RANK_3_MASK | RANK_4_MASK));\n        } else {\n            mask |= (((pawns & ~FILE_A_MASK) >> 9) | ((pawns & ~FILE_H_MASK) >> 7)) & enemy;\n            U64 single = (pawns >> 8) & ~occ;\n            mask |= single | ((single >> 8) & ~occ & (RANK_6_MASK | RANK_5_MASK));\n        }\n    }\n    return popcount(mask & ~own);\n}\n\nstruct Params {\n",
     '\nstruct Params {\n'),
    ('    double value[7];\n    double vis;  // safe_v29 (task 4.39): leaf_vis, pawns per seen square (0: material only)\n};\n',
     '    double value[7];\n};\n'),
    ('\n    // safe_v29 (task 4.39): the leaf balance for the side to move: material + vis x (squares it sees -\n    // squares the other side sees). vis = 0: material only (safe_v28). Antisymmetric in the side.\n    double leaf_balance(const Board& b) const {\n        double sum = balance(b);\n        if (P.vis != 0.0) sum += P.vis * (double)(view_count(b, b.turn) - view_count(b, !b.turn));\n        return sum;\n    }\n\n    double material(const Board& b) const {\n        double scale = std::max(0.001, P.scale), bal = leaf_balance(b);\n        if (P.rel_eval && have_root) {\n',
     '\n    double material(const Board& b) const {\n        double scale = std::max(0.001, P.scale), bal = balance(b);\n        if (P.rel_eval && have_root) {\n'),
    ('            root_side = root.turn;\n            root_balance = leaf_balance(root);\n            have_root = true;\n',
     '            root_side = root.turn;\n            root_balance = balance(root);\n            have_root = true;\n'),
    ('    for (int t = 0; t < 7; ++t) p.value[t] = x[10 + t];\n    p.vis = 0.0;  // safe_v29 (task 4.39): an optional 18th parameter, leaf_vis\n    if (n >= 18) {\n        if (!std::isfinite(x[17]) || std::fabs(x[17]) > 1.0) return false;\n        p.vis = x[17];\n    }\n    return true;\n',
     '    for (int t = 0; t < 7; ++t) p.value[t] = x[10 + t];\n    return true;\n'),
    ('\nint fow_version() { return 3; }  // safe_v29: leaf_vis, fow_vision (2: safe_v28 fow_th)\n\n',
     '\nint fow_version() { return 2; }  // safe_v28: fow_th\n\n'),
    ('// fog_miss_us_capture, fog_miss_them, fog_miss_them_capture, extra plies, then the values of\n// piece types 0..6, then (optional, safe_v29) leaf_vis. deadline: CLOCK_MONOTONIC seconds (Python time.monotonic()), <= 0: none.\n// Returns 0 when every value is final, 1 when the deadline passed (no value counts), -1 on\n',
     '// fog_miss_us_capture, fog_miss_them, fog_miss_them_capture, extra plies, then the values of\n// piece types 0..6. deadline: CLOCK_MONOTONIC seconds (Python time.monotonic()), <= 0: none.\n// Returns 0 when every value is final, 1 when the deadline passed (no value counts), -1 on\n'),
    ('\n// safe_v29 (task 4.39) test hook: view_count(board, side) (side: white 1, black 0); -1 on bad input.\nint fow_vision(const uint64_t* words, int turn, int ep, int halfmove, int side) {\n    Board b;\n    if (!load_board(b, words, turn, ep, halfmove) || (side != WHITE && side != BLACK)) return -1;\n    return view_count(b, side);\n}\n\n// Test hooks. fow_moves: the pseudo-legal moves (captures_only: the quiescence captures).\n',
     '\n// Test hooks. fow_moves: the pseudo-legal moves (captures_only: the quiescence captures).\n'),
],
    'pimc.py': [
    ('"""Bounded perfect-information search over belief worlds (FOW, not check chess).\nsafe_v29 (task 4.39): leaf_vis, the vision term of the leaf balance (view_count), as in fowcore."""\nimport math\n',
     '"""Bounded perfect-information search over belief worlds (FOW, not check chess)."""\nimport math\n'),
    ('    return not any(sees_piece(board, defender, square) for square in chess.scan_forward(attackers))\n\n\ndef view_count(board, side):\n    """safe_v29 (task 4.39): fowcore\'s view_count: the number of squares seen by the pieces of `side`\n    other than the king, own squares left out (belief.visible_mask without en passant and without the\n    king\'s squares). It does not depend on whose turn it is."""\n    own = board.occupied_co[side]\n    occupied = board.occupied\n    mask = 0\n    for square in chess.scan_forward(own & board.knights):\n        mask |= chess.BB_KNIGHT_ATTACKS[square]\n    for square in chess.scan_forward(own & (board.bishops | board.queens)):\n        mask |= chess.BB_DIAG_ATTACKS[square][chess.BB_DIAG_MASKS[square] & occupied]\n    for square in chess.scan_forward(own & (board.rooks | board.queens)):\n        mask |= (chess.BB_RANK_ATTACKS[square][chess.BB_RANK_MASKS[square] & occupied]\n                 | chess.BB_FILE_ATTACKS[square][chess.BB_FILE_MASKS[square] & occupied])\n    pawns = own & board.pawns\n    if pawns:\n        enemy = board.occupied_co[not side]\n        if side == chess.WHITE:\n            mask |= (((pawns & ~chess.BB_FILE_A) << 7) | ((pawns & ~chess.BB_FILE_H) << 9)) & enemy\n            single = (pawns << 8) & ~occupied & chess.BB_ALL\n            mask |= single | ((single << 8) & ~occupied & (chess.BB_RANK_3 | chess.BB_RANK_4))\n        else:\n            mask |= (((pawns & ~chess.BB_FILE_A) >> 9) | ((pawns & ~chess.BB_FILE_H) >> 7)) & enemy\n            single = (pawns >> 8) & ~occupied\n            mask |= single | ((single >> 8) & ~occupied & (chess.BB_RANK_6 | chess.BB_RANK_5))\n    return chess.popcount(mask & ~own & chess.BB_ALL)\n\n',
     '    return not any(sees_piece(board, defender, square) for square in chess.scan_forward(attackers))\n\n'),
    ("            return balance(board, self.values, self.weights)\n        total = sum(value * (chess.popcount(board.pieces_mask(pt, board.turn))\n                             - chess.popcount(board.pieces_mask(pt, not board.turn)))\n                    for pt, value in self.values.items() if value)\n        # safe_v29 (task 4.39): + leaf_vis x (squares seen by the side to move - by the other side),\n        # in the same order of operations as fowcore's leaf_balance (equal values)\n        vis = self.weights.get('leaf_vis', 0.0)\n        if vis:\n            total = total + vis * float(view_count(board, board.turn) - view_count(board, not board.turn))\n        return total\n\n",
     '            return balance(board, self.values, self.weights)\n        return sum(value * (chess.popcount(board.pieces_mask(pt, board.turn))\n                            - chess.popcount(board.pieces_mask(pt, not board.turn)))\n                   for pt, value in self.values.items() if value)\n\n'),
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


def vision_mask(board, side, king):
    """The squares seen by the pieces of `side` (the king's only if `king`), written independently of
    fowcore with python-chess: attacks_mask for knights, bishops, rooks and queens (and the king),
    pawn captures onto enemy pieces, single pushes, double pushes as belief.visible_mask allows them
    (the second square on the relative 3rd or 4th rank); no en passant."""
    own, enemy, occupied = board.occupied_co[side], board.occupied_co[not side], board.occupied
    mask = 0
    pieces = own & ~board.pawns & (board.occupied if king else ~board.kings)
    for square in chess.scan_forward(pieces):
        mask |= board.attacks_mask(square)
    step = 8 if side == chess.WHITE else -8
    double_ranks = chess.BB_RANK_3 | chess.BB_RANK_4 if side == chess.WHITE else chess.BB_RANK_6 | chess.BB_RANK_5
    for square in chess.scan_forward(own & board.pawns):
        mask |= chess.BB_PAWN_ATTACKS[side][square] & enemy
        one = square + step
        if 0 <= one < 64 and not occupied & chess.BB_SQUARES[one]:
            mask |= chess.BB_SQUARES[one]
            two = one + step
            if 0 <= two < 64 and chess.BB_SQUARES[two] & double_ranks & ~occupied:
                mask |= chess.BB_SQUARES[two]
    return mask


def vision_reference(board, side):
    """fowcore view_count's definition: the squares seen by the pieces other than the king, own
    squares left out (plan Amendment 2)."""
    return chess.popcount(vision_mask(board, side, king=False) & ~board.occupied_co[side])


def random_positions(seed, games=25, plies=120, every=3):
    rng = random.Random(seed)
    out = []
    for _ in range(games):
        board = FowBoard()
        for ply in range(plies):
            if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
            moves = list(board.generate_pseudo_legal_moves())
            if not moves:
                break
            if ply % every == 0:
                out.append(board.copy(stack=False))
            pawns = [m for m in moves if board.piece_type_at(m.from_square) == chess.PAWN]
            castles = [m for m in moves if board.is_castling(m)]
            if castles and rng.random() < 0.5:
                move = rng.choice(castles)
            elif pawns and rng.random() < 0.4:
                move = rng.choice(pawns)
            else:
                move = rng.choice(moves)
            board.push(move)
    return out


def arena_positions(limit=8):
    if not (LIVE / 'summary_v19.json').exists():
        return []
    out = []
    for path in sorted(LIVE.glob('game_*.json'))[:limit]:
        frames = json.loads(path.read_text())['frames']
        board = FowBoard()
        for frame in frames[1:]:
            if board.ply() % 7 == 3:
                out.append(board.copy(stack=False))
            board.push(chess.Move.from_uci(frame['move']))
    return out


@unittest.skip('safe_v30: covered by test_v30.FilesTests / WeightsTests (exact rebuild of safe_v29) and safe_v29\'s own suite')
@unittest.skip('safe_v31: covered by test_v31.FilesTests / WeightsTests (exact rebuild of safe_v30) and safe_v30\'s own suite')
class FilesTests(unittest.TestCase):
    def test_other_files_identical(self):
        ours = {p.name for p in HERE.iterdir() if p.is_file() and p.suffix != '.so'}
        theirs = {p.name for p in BASE.iterdir() if p.is_file() and p.suffix != '.so'}
        self.assertEqual(ours - theirs, {'test_v29.py'})
        self.assertEqual(theirs - ours, set())
        for name in sorted(theirs):
            if name in CHANGED_FILES or name.startswith('test_'):
                continue
            self.assertEqual((HERE / name).read_bytes(), (BASE / name).read_bytes(), name)

    def test_changed_files_rebuild_base(self):
        for name, pairs in CHANGES.items():
            self.assertEqual(rebuild((HERE / name).read_text(encoding='utf-8'), pairs),
                             (BASE / name).read_text(encoding='utf-8'), name)


@unittest.skip('safe_v30: covered by test_v30.FilesTests / WeightsTests (exact rebuild of safe_v29) and safe_v29\'s own suite')
@unittest.skip('safe_v31: covered by test_v31.FilesTests / WeightsTests (exact rebuild of safe_v30) and safe_v30\'s own suite')
class WeightsTests(unittest.TestCase):
    def test_weights(self):
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); import bot; '
                'print(json.dumps(bot.WEIGHTS))')
        ours = json.loads(subprocess.run([sys.executable, '-c', code, str(HERE)], capture_output=True,
                                         text=True, check=True, cwd=HERE).stdout)
        theirs = json.loads(subprocess.run([sys.executable, '-c', code, str(BASE)], capture_output=True,
                                           text=True, check=True, cwd=BASE).stdout)
        self.assertEqual(ours.pop('leaf_vis'), 0.0)
        self.assertEqual(ours, theirs)


class VisionTests(unittest.TestCase):
    def check(self, positions):
        require_library()
        special = {'ep': 0, 'castle': 0, 'promoted': 0}
        for board in positions:
            no_ep = board.copy(stack=False)
            no_ep.ep_square = None
            for side in (chess.WHITE, chess.BLACK):
                own = board.occupied_co[side]
                # the reference with the king's squares added = the referee's view (belief.visible_mask)
                self.assertEqual(vision_mask(board, side, king=True) & ~own, visible_mask(no_ep, side) & ~own,
                                 (board.fen(), side))
                self.assertEqual(fastsearch.vision(board, side), vision_reference(board, side),
                                 (board.fen(), side))
            special['ep'] += board.ep_square is not None
            special['castle'] += bool(board.castling_rights)
            special['promoted'] += bool(board.promoted)
        return special

    def test_random_positions(self):
        special = self.check(random_positions(4391))
        self.assertTrue(all(v > 0 for v in special.values()), special)

    def test_arena_positions(self):
        positions = arena_positions()
        if not positions:
            self.skipTest('no cached arena replays')
        self.check(positions)

    def test_start_and_bad_side(self):
        require_library()
        board = FowBoard()
        self.assertEqual(fastsearch.vision(board, chess.WHITE), 16)  # ranks 3 and 4
        self.assertEqual(fastsearch.vision(board, chess.BLACK), 16)
        with self.assertRaises(fastsearch.Unsupported):
            fastsearch.vision(board, 2)
        # the king's own squares do not count (plan Amendment 2)
        lone = FowBoard('4k3/8/8/8/8/8/8/1N2K3 w - - 0 1')
        self.assertEqual(fastsearch.vision(lone, chess.BLACK), 0)
        self.assertEqual(fastsearch.vision(lone, chess.WHITE), 3)  # Nb1: a3, c3, d2


def base_library():
    lib = ctypes.CDLL(str(BASE / 'libfowcore.so'))
    lib.fow_version.restype = ctypes.c_int
    lib.fow_row.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
                            ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double),
                            ctypes.POINTER(ctypes.c_longlong)]
    lib.fow_row.restype = ctypes.c_int
    return lib


def raw_row(lib, board, moves, params, count):
    codes = (ctypes.c_int * len(moves))(*(fastsearch.encode(m) for m in moves))
    out = (ctypes.c_double * len(moves))()
    nodes = ctypes.c_longlong(0)
    status = lib.fow_row(fastsearch.words(board), int(board.turn), fastsearch.ep_of(board), board.halfmove_clock,
                         codes, len(moves), params, count, 0.0, out, ctypes.byref(nodes))
    return status, list(out), nodes.value


def terminal(board):
    """pimc.Search.terminal / fowcore Searcher::terminal; None if not terminal."""
    if board.king(board.turn) is None:
        return -1.0
    enemy = board.king(not board.turn)
    if enemy is None or board.is_attacked_by(board.turn, enemy):
        return 1.0
    if board.halfmove_clock >= 100:
        return 0.0
    return None


def leaf_balance(board, values, vis):
    side = board.turn
    total = 0.0
    for piece in range(chess.PAWN, chess.KING + 1):
        if values[piece] != 0:
            total += values[piece] * (len(board.pieces(piece, side)) - len(board.pieces(piece, not side)))
    if vis != 0.0:
        total += vis * float(vision_reference(board, side) - vision_reference(board, not side))
    return total


def flat_value(root, move, values, vis, scale):
    """world_value with fog_checks 0, rel_eval 1, cpp_extra 0, pimc_depth 0, q_evasions 0."""
    reference = leaf_balance(root, values, vis)
    b = root.copy(stack=False)
    b.push(move)
    t = terminal(b)
    if t is not None:
        return -t
    replies = list(b.generate_pseudo_legal_moves())
    if not replies:
        return 1.0
    best = 1.0
    for reply in replies:
        child = b.copy(stack=False)
        child.push(reply)
        t = terminal(child)
        if t is not None:
            v = t
        elif not any(True for _ in child.generate_pseudo_legal_moves()):
            v = -1.0
        else:  # child: the root side to move again, so the reference is the root's own balance
            v = 0.9 * math.tanh((leaf_balance(child, values, vis) - reference) / scale)
        best = min(best, v)
    return best


class RowTests(unittest.TestCase):
    def test_vis_zero_equals_safe_v28(self):
        require_library()
        lib = base_library()
        self.assertEqual(lib.fow_version(), 2)
        rows = 0
        for board in random_positions(4392, games=10)[:120]:
            moves = list(board.generate_pseudo_legal_moves())[:10]
            if not moves:
                continue
            for extra in (0, 1, 2):
                weights = dict(bot.WEIGHTS, cpp_extra=extra, leaf_vis=0.0)
                params = fastsearch.params(weights, bot.VALUES)
                self.assertEqual(len(params), 20)  # safe_v30: + kd_qr, kd_minor
                ours = raw_row(fastsearch._lib, board, moves, params, 18)
                theirs = raw_row(lib, board, moves, (ctypes.c_double * 17)(*list(params)[:17]), 17)
                self.assertEqual(ours, theirs, (board.fen(), extra))
                self.assertEqual(ours[0], 0)
                # 17 parameters: material only, as before
                self.assertEqual(raw_row(fastsearch._lib, board, moves, (ctypes.c_double * 17)(*list(params)[:17]), 17),
                                 theirs)
                rows += 1
        self.assertGreater(rows, 200)

    def test_flat_reference(self):
        require_library()
        compared = differ = 0
        for board in random_positions(4393, games=8)[:60]:
            if terminal(board) is not None:
                continue
            moves = list(board.generate_pseudo_legal_moves())
            for vis in (0.0, 0.05, 0.3):
                weights = dict(bot.WEIGHTS, cpp_extra=0, pimc_depth=0, q_evasions=0, fog_checks=0,
                               rel_eval=1, leaf_vis=vis)
                values, _ = fastsearch.row(board, moves, weights, bot.VALUES, 0.0)
                for move, value in zip(moves, values):
                    expected = flat_value(board, move, bot.VALUES, vis, float(weights['pimc_scale']))
                    self.assertAlmostEqual(value, expected, delta=1e-12, msg=(board.fen(), move.uci(), vis))
                    compared += 1
                if vis:
                    plain, _ = fastsearch.row(board, moves, dict(weights, leaf_vis=0.0), bot.VALUES, 0.0)
                    differ += sum(abs(a - b) > 1e-9 for a, b in zip(values, plain))
        self.assertGreater(compared, 1000)
        self.assertGreater(differ, 100)

    def test_knight_gains_vision(self):
        require_library()
        board = FowBoard('4k3/8/8/8/8/8/8/1N2K3 w - - 0 1')
        nc3, na3 = chess.Move.from_uci('b1c3'), chess.Move.from_uci('b1a3')
        flat = dict(bot.WEIGHTS, cpp_extra=0, pimc_depth=0, q_evasions=0, fog_checks=0, rel_eval=1)
        plain, _ = fastsearch.row(board, [nc3, na3], dict(flat, leaf_vis=0.0), bot.VALUES, 0.0)
        self.assertEqual(plain, [0.0, 0.0])
        seen, _ = fastsearch.row(board, [nc3, na3], dict(flat, leaf_vis=0.05), bot.VALUES, 0.0)
        self.assertGreater(seen[0], seen[1])
        self.assertGreater(seen[0], 0.0)
        # the default search (cpp_extra 2, fog checks) uses the term too; there both knights can reach
        # an 8-square post within the horizon (c3-d5 or a3-c4), so they may tie: only check it is on
        deep0, _ = fastsearch.row(board, [nc3, na3], dict(bot.WEIGHTS, leaf_vis=0.0), bot.VALUES, 0.0)
        deep5, _ = fastsearch.row(board, [nc3, na3], dict(bot.WEIGHTS, leaf_vis=0.05), bot.VALUES, 0.0)
        self.assertEqual(deep0, [0.0, 0.0])
        self.assertGreater(min(deep5), 0.0)
        self.assertGreaterEqual(deep5[0], deep5[1])

    def test_supported_and_bounds(self):
        require_library()
        self.assertTrue(fastsearch.supported(dict(bot.WEIGHTS, leaf_vis=0.05), bot.VALUES))
        self.assertTrue(fastsearch.supported(dict(bot.WEIGHTS, leaf_vis=-1.0), bot.VALUES))
        self.assertFalse(fastsearch.supported(dict(bot.WEIGHTS, leaf_vis=float('nan')), bot.VALUES))
        self.assertFalse(fastsearch.supported(dict(bot.WEIGHTS, leaf_vis=1.5), bot.VALUES))
        board = FowBoard()
        moves = list(board.generate_pseudo_legal_moves())[:3]
        params = fastsearch.params(dict(bot.WEIGHTS, leaf_vis=1.5), bot.VALUES)
        self.assertEqual(raw_row(fastsearch._lib, board, moves, params, 18)[0], -1)
        params = fastsearch.params(dict(bot.WEIGHTS, leaf_vis=float('inf')), bot.VALUES)
        self.assertEqual(raw_row(fastsearch._lib, board, moves, params, 18)[0], -1)


class PythonParityTests(unittest.TestCase):
    """Codex 439a: pimc.Search has the same term (pimc.view_count in Search.balance). fowcore = the
    Python search with leaf_vis on, on test_v25's C++ = Python value tests: captures, check evasions,
    fog-miss blending, rel_eval 0, other depths, and 1-2 extra plies against test_v25's Reference."""

    def test_view_count_python_equals_cpp(self):
        require_library()
        boards = random_positions(4394, games=10) + T25.special_positions()
        for board in boards:
            for side in (chess.WHITE, chess.BLACK):
                self.assertEqual(pimc.view_count(board, side), fastsearch.vision(board, side), (board.fen(), side))
                self.assertEqual(pimc.view_count(board, side), vision_reference(board, side), (board.fen(), side))
        self.assertGreater(len(boards), 200)

    def test_cpp_extra_0_equals_python_with_vis(self):
        require_library()
        rng = random.Random(4395)
        compared = 0
        roots = T25.live_roots()
        variants = T25.ValueTests.VARIANTS
        for vis in (0.05, 0.3):
            for i, variant in enumerate(variants):
                w = T25.weights(cpp_extra=0, leaf_vis=vis, **variant)
                for board in roots[i::len(variants) * 5]:
                    moves = T25.sample_moves(board, rng, 3)
                    self.assertEqual(T25.cpp_row(board, moves, w), T25.py_row(board, moves, w),
                                     (vis, variant, board.fen()))
                    compared += len(moves)
        self.assertGreater(compared, 500)

    def test_vis_changes_values(self):
        require_library()
        rng = random.Random(4396)
        differ = total = 0
        for board in T25.live_roots(step=20):
            moves = T25.sample_moves(board, rng, 3)
            plain = T25.cpp_row(board, moves, T25.weights(cpp_extra=0, leaf_vis=0.0))
            seen = T25.cpp_row(board, moves, T25.weights(cpp_extra=0, leaf_vis=0.05))
            differ += sum(abs(plain[m] - seen[m]) > 1e-9 for m in moves)
            total += len(moves)
        self.assertGreater(differ, total // 4)

    def test_extra_plies_equal_reference_with_vis(self):
        require_library()
        roots = T25.live_roots(step=150)
        self.assertGreater(T25.DeepTests.check(self, 1, roots, 2, 4397, leaf_vis=0.05), 30)
        T25.DeepTests.check(self, 1, roots[::3], 1, 4398, fog_checks=0, leaf_vis=0.3)
        small = [b for b in T25.live_roots(step=3) if chess.popcount(b.occupied) <= 10][:8]
        small += [FowBoard('6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 0 1'),
                  FowBoard('r5k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1')]
        self.assertGreater(T25.DeepTests.check(self, 2, small, 2, 4399, leaf_vis=0.05), 15)


class ProtocolTests(unittest.TestCase):
    def run_bot(self, *extra):
        start = observation(FowBoard(), chess.WHITE)
        return subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1', *extra],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)

    def test_weights_line(self):
        require_library()
        result = self.run_bot()
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[1].startswith('move '), lines)
        self.assertIn('[safe_v42] weights: queen_grab=2', result.stderr)
        self.assertIn(' th_weight=0 leaf_vis=0 kd_qr=0 kd_minor=0 prior_weight=0 prior_floor=-7 opp_clone_mix=0.5 opp_clone_eps=0.01 opp_net=0 engine_w=0 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.8 engine_share=0.3 engine_order=0 trap_veto=0\n', result.stderr)
        self.assertIn('[safe_v42] fowcore loaded', result.stderr)

    def test_leaf_vis_on(self):
        require_library()
        result = self.run_bot('--set', 'leaf_vis=0.05')
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[1].startswith('move '), lines)
        self.assertIn(' th_weight=0 leaf_vis=0.05 kd_qr=0 kd_minor=0 prior_weight=0 prior_floor=-7 opp_clone_mix=0.5 opp_clone_eps=0.01 opp_net=0 engine_w=0 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.8 engine_share=0.3 engine_order=0 trap_veto=0\n', result.stderr)
        self.assertNotIn('Traceback', result.stderr)


if __name__ == '__main__':
    unittest.main()
