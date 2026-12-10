"""safe_v30 tests (task 4.40): safe_v30 = safe_v29 + the hidden-attacker king-exposure leaf term (kd_qr per
enemy queen or rook, kd_minor per enemy bishop or knight that attacks the root side's king zone from a
square the root side does not attack; 19th and 20th search parameters; 0 by default).
Plan: logs/task440_plan.md. Run build.sh first (it makes libfowcore.so).
1. FilesTests: every file except bot.py, fastsearch.py, fowcore.cpp, pimc.py, README.md and the test
   files is byte-identical to safe_v29's; those four rebuild safe_v29's exactly from the documented
   changes. The inherited FilesTests / WeightsTests are skipped here (the chain is this exact rebuild
   plus safe_v29's own suite).
2. WeightsTests: WEIGHTS equal safe_v29's plus kd_qr 0 and kd_minor 0.
3. KdTests: fastsearch.kd (fowcore kd_exposure) = pimc.kd_exposure = a reference written from the
   referee's view (belief.visible_mask: hidden = an enemy piece square not in our view) and python-chess
   attacks, counted per piece class, on random-game and arena positions, both sides; hand positions (a
   hidden queen aimed at the king zone counts; a pawn move that attacks it removes it; a visible rook
   does not count; a bishop counts as minor); bad input is rejected.
4. RowTests: kd 0 = safe_v29's library (values and node counts; cpp_extra 0-2, fog checks on, leaf_vis
   0 and 0.05); kd > 0 with cpp_extra 0, pimc_depth 0, q_evasions 0, fog_checks 0 = a flat Python
   reference (min over replies of 0.9 tanh((material - kd, change since the root) / scale)); a hand
   position where stepping the king out of a hidden queen's aim gains value; parameter bounds.
5. PythonParityTests: the C++ search = the Python search with kd on (test_v25's value variants, extra
   plies 1-2 against test_v25's Reference), also stacked with leaf_vis 0.05.
6. ProtocolTests: stdout only ready/move; the weights line ends with kd_qr=0 kd_minor=0; with
   --set kd_qr=0.3 --set kd_minor=0.15 the bot answers and logs them.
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
BASE = HERE.parent / 'safe_v29'
LIVE = HERE.parent.parent / 'data' / 'arena' / 'live'
CHANGED_FILES = {'bot.py', 'fastsearch.py', 'fowcore.cpp', 'pimc.py', 'README.md'}
# (safe_v30 text, safe_v29 text) per changed file, each new text occurs once
CHANGES = {
    'bot.py': [
    ('#!/usr/bin/env python3\n"""safe_v30: safe_v29 + the "king aimed at by hidden pieces" term kd_qr / kd_minor at the search leaves (task 4.40).\nWhen the search on each possible board reaches a leaf, it also subtracts: kd_qr x (the number of enemy queens and rooks that attack the 9 squares around our king and that we\ncannot see) + kd_minor x (the number of enemy bishops and knights under the same conditions). "Cannot see" = no piece of ours attacks the square it stands on (the view\nrules of the referee). Only our own king counts (the side at the search root), as the change since the root. Both C++ (fowcore.kd_exposure) and Python\n(pimc.kd_exposure) have it, and the values are exactly the same. Default 0 (exactly the same as safe_v29).\nWhy: in the arena, a king capture is almost always preceded by "hidden pieces aiming at the king"; once aimed at, we lose the king 2-6 times as often as the strong teams.\n\nsafe_v29: safe_v28 + the "view" term leaf_vis at the search leaves (task 4.39).\nWhen the search on each possible board reaches its end (a leaf), it used to look only at the material change; now it also adds leaf_vis x the change in (squares the side to move can see\n',
     '#!/usr/bin/env python3\n"""safe_v29: safe_v28 + the "view" term leaf_vis at the search leaves (task 4.39).\nWhen the search on each possible board reaches its end (a leaf), it used to look only at the material change; now it also adds leaf_vis x the change in (squares the side to move can see\n'),
    ("    'leaf_vis': 0.0,\n    # safe_v30 (task 4.40): leaf value -= kd_qr x (enemy queens and rooks that attack our king zone\n    # from squares we do not attack) + kd_minor x (the same for bishops and knights), pawns, our\n    # king only, change since the root. 0 = the base version (safe_v29).\n    'kd_qr': 0.0,\n    'kd_minor': 0.0,\n}\n",
     "    'leaf_vis': 0.0,\n}\n"),
    ("def log(message):\n    print(f'[safe_v30] {message}', file=sys.stderr, flush=True)\n\n",
     "def log(message):\n    print(f'[safe_v29] {message}', file=sys.stderr, flush=True)\n\n"),
    ("    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v30: safe_v29 + hidden-attacker king exposure term)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n",
     "    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v29: safe_v28 + leaf vision term)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n"),
    ("        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n",
     "        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'th_weight', 'leaf_vis')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n"),
],
    'fastsearch.py': [
    ("LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libfowcore.so')\nVERSION = 4  # safe_v30: kd_qr / kd_minor and fow_kd (task 4.40); 3: safe_v29 leaf_vis (task 4.39)\n\n",
     "LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libfowcore.so')\nVERSION = 3  # safe_v29: leaf_vis and fow_vision (task 4.39); 2: safe_v28 fow_th (task 4.37)\n\n"),
    ('        lib.fow_vision.restype = ctypes.c_int\n        lib.fow_kd.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,\n                               ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]\n        lib.fow_kd.restype = ctypes.c_double\n        _lib = lib\n',
     '        lib.fow_vision.restype = ctypes.c_int\n        _lib = lib\n'),
    ('    """fowcore\'s parameter vector, read exactly as pimc.Search reads the weights. safe_v29 (task 4.39):\n    an 18th entry, leaf_vis (pimc.Search has the same term: pimc.view_count). safe_v30 (task 4.40):\n    19th and 20th entries, kd_qr and kd_minor (pimc.Search has the same term: pimc.kd_exposure)."""\n    return (ctypes.c_double * 20)(\n        float(weights[\'pimc_scale\']),\n',
     '    """fowcore\'s parameter vector, read exactly as pimc.Search reads the weights. safe_v29 (task 4.39):\n    an 18th entry, leaf_vis (pimc.Search has the same term: pimc.view_count)."""\n    return (ctypes.c_double * 18)(\n        float(weights[\'pimc_scale\']),\n'),
    ("        0.0, *(float(values.get(piece, 0)) for piece in range(1, 7)),\n        float(weights.get('leaf_vis', 0.0)),\n        float(weights.get('kd_qr', 0.0)), float(weights.get('kd_minor', 0.0)))\n\n",
     "        0.0, *(float(values.get(piece, 0)) for piece in range(1, 7)),\n        float(weights.get('leaf_vis', 0.0)))\n\n"),
    ("        vis = float(weights.get('leaf_vis', 0.0))  # safe_v29 (task 4.39): fowcore takes |vis| <= 1\n        # safe_v30 (task 4.40): fowcore takes kd_qr and kd_minor in [0, 2]\n        kd = [float(weights.get('kd_qr', 0.0)), float(weights.get('kd_minor', 0.0))]\n    except (TypeError, ValueError, OverflowError, KeyError):\n",
     "        vis = float(weights.get('leaf_vis', 0.0))  # safe_v29 (task 4.39): fowcore takes |vis| <= 1\n    except (TypeError, ValueError, OverflowError, KeyError):\n"),
    ('    return (0 <= max(0, depth) <= 32 and -64 <= evasions <= 64 and 0 <= max(0, extra) <= 8\n            and all(math.isfinite(x) for x in numbers) and math.isfinite(vis) and abs(vis) <= 1.0\n            and all(math.isfinite(x) and 0.0 <= x <= 2.0 for x in kd))\n\n',
     '    return (0 <= max(0, depth) <= 32 and -64 <= evasions <= 64 and 0 <= max(0, extra) <= 8\n            and all(math.isfinite(x) for x in numbers) and math.isfinite(vis) and abs(vis) <= 1.0)\n\n'),
    ('    status = _lib.fow_row(words(board), int(board.turn), ep_of(board), board.halfmove_clock,\n                          codes, len(legal), params(weights, values), 20, float(deadline),\n                          results, ctypes.byref(nodes))\n',
     '    status = _lib.fow_row(words(board), int(board.turn), ep_of(board), board.halfmove_clock,\n                          codes, len(legal), params(weights, values), 18, float(deadline),\n                          results, ctypes.byref(nodes))\n'),
    ('\ndef kd(board, side, wqr, wmin):\n    """safe_v30 (task 4.40) test hook: fowcore\'s kd_exposure, wqr per enemy queen or rook and wmin per\n    enemy bishop or knight that attacks the king zone of `side` from a square `side` does not attack."""\n    value = _lib.fow_kd(words(board), int(board.turn), ep_of(board), board.halfmove_clock, int(side),\n                        float(wqr), float(wmin))\n    if value < 0:\n        raise Unsupported(value)\n    return value\n\n\ndef moves(board, captures_only=False):\n',
     '\ndef moves(board, captures_only=False):\n'),
],
    'fowcore.cpp': [
    ("// only, the same values and nodes as safe_v28), and the test hook fow_vision (fow_version 3).\n// safe_v30 (task 4.40): kd_qr / kd_minor, the root side's king exposure to hidden attackers in the\n// leaf value (19th and 20th parameters; 0 = the same values and nodes as safe_v29), and the test\n// hook fow_kd (fow_version 4).\n//\n",
     '// only, the same values and nodes as safe_v28), and the test hook fow_vision (fow_version 3).\n//\n'),
    ("\n// safe_v30 (task 4.40): the king's exposure to hidden attackers (research workflow 11/26, proposal 3).\n// For the king of `side`: wqr per enemy queen or rook and wmin per enemy bishop or knight that\n// (i) attacks a square of the king zone (the king square and its neighbours, current occupancy;\n// python-chess attacks_mask) and (ii) stands on a square no piece of `side` attacks, so it shows '?'\n// in side's view (the referee's rule for an occupied square; en passant only concerns pawns).\n// 0 without a king. Used by the leaf terms kd_qr / kd_minor (Params) for the ROOT side only.\ndouble kd_exposure(const Board& b, int side, double wqr, double wmin) {\n    int king = king_square(b, side);\n    if (king < 0) return 0.0;\n    U64 zone = KING_ATT[king] | BB(king);\n    int nqr = 0, nmin = 0;\n    for (U64 x = b.occ[!side] & (b.pcs[QUEEN] | b.pcs[ROOK] | b.pcs[BISHOP] | b.pcs[KNIGHT]); x; x &= x - 1) {\n        int sq = lsb(x);\n        if (!(attacks_mask(b, sq) & zone) || attacked_by(b, side, sq)) continue;\n        if (b.pt[sq] == QUEEN || b.pt[sq] == ROOK) ++nqr;\n        else ++nmin;\n    }\n    return wqr * (double)nqr + wmin * (double)nmin;\n}\n\nstruct Params {\n",
     '\nstruct Params {\n'),
    ('    double vis;  // safe_v29 (task 4.39): leaf_vis, pawns per seen square (0: material only)\n    double kd_qr, kd_minor;  // safe_v30 (task 4.40): pawns per hidden attacker of the root king zone\n};\n',
     '    double vis;  // safe_v29 (task 4.39): leaf_vis, pawns per seen square (0: material only)\n};\n'),
    ("        if (P.vis != 0.0) sum += P.vis * (double)(view_count(b, b.turn) - view_count(b, !b.turn));\n        // safe_v30 (task 4.40): minus the ROOT side's king exposure to hidden attackers (kd_exposure),\n        // seen from the side to move (plus when the other side is to move). Not antisymmetric: only\n        // our king counts. kd_qr = kd_minor = 0: safe_v29.\n        if (P.kd_qr != 0.0 || P.kd_minor != 0.0) {\n            double kd = kd_exposure(b, root_side, P.kd_qr, P.kd_minor);\n            sum = b.turn == root_side ? sum - kd : sum + kd;\n        }\n        return sum;\n",
     '        if (P.vis != 0.0) sum += P.vis * (double)(view_count(b, b.turn) - view_count(b, !b.turn));\n        return sum;\n'),
    ('        if (check_now()) return 0.0;\n        root_side = root.turn;  // safe_v30: the kd term needs the root side, also without rel_eval\n        if (P.rel_eval) {\n            root_balance = leaf_balance(root);\n',
     '        if (check_now()) return 0.0;\n        if (P.rel_eval) {\n            root_side = root.turn;\n            root_balance = leaf_balance(root);\n'),
    ('    }\n    p.kd_qr = p.kd_minor = 0.0;  // safe_v30 (task 4.40): optional 19th and 20th parameters\n    if (n >= 20) {\n        if (!std::isfinite(x[18]) || !std::isfinite(x[19]) || x[18] < 0 || x[18] > 2 || x[19] < 0 ||\n            x[19] > 2)\n            return false;\n        p.kd_qr = x[18];\n        p.kd_minor = x[19];\n    }\n    return true;\n',
     '    }\n    return true;\n'),
    ('\nint fow_version() { return 4; }  // safe_v30: kd_qr / kd_minor, fow_kd (3: safe_v29 leaf_vis)\n\n',
     '\nint fow_version() { return 3; }  // safe_v29: leaf_vis, fow_vision (2: safe_v28 fow_th)\n\n'),
    ('// fog_miss_us_capture, fog_miss_them, fog_miss_them_capture, extra plies, then the values of\n// piece types 0..6, then (optional, safe_v29) leaf_vis, then (optional, safe_v30) kd_qr, kd_minor. deadline: CLOCK_MONOTONIC seconds (Python time.monotonic()), <= 0: none.\n// Returns 0 when every value is final, 1 when the deadline passed (no value counts), -1 on\n',
     '// fog_miss_us_capture, fog_miss_them, fog_miss_them_capture, extra plies, then the values of\n// piece types 0..6, then (optional, safe_v29) leaf_vis. deadline: CLOCK_MONOTONIC seconds (Python time.monotonic()), <= 0: none.\n// Returns 0 when every value is final, 1 when the deadline passed (no value counts), -1 on\n'),
    ('\n// safe_v30 (task 4.40) test hook: kd_exposure(board, side, wqr, wmin) (side: white 1, black 0);\n// -1 on bad input (the weights must be finite and in [0, 2], so a valid result is never negative).\ndouble fow_kd(const uint64_t* words, int turn, int ep, int halfmove, int side, double wqr, double wmin) {\n    Board b;\n    if (!load_board(b, words, turn, ep, halfmove) || (side != WHITE && side != BLACK)) return -1.0;\n    if (!std::isfinite(wqr) || !std::isfinite(wmin) || wqr < 0 || wqr > 2 || wmin < 0 || wmin > 2) return -1.0;\n    return kd_exposure(b, side, wqr, wmin);\n}\n\n// Test hooks. fow_moves: the pseudo-legal moves (captures_only: the quiescence captures).\n',
     '\n// Test hooks. fow_moves: the pseudo-legal moves (captures_only: the quiescence captures).\n'),
],
    'pimc.py': [
    ('"""Bounded perfect-information search over belief worlds (FOW, not check chess).\nsafe_v29 (task 4.39): leaf_vis, the vision term of the leaf balance (view_count), as in fowcore.\nsafe_v30 (task 4.40): kd_qr / kd_minor, the root side\'s king exposure to hidden attackers\n(kd_exposure) in the leaf balance, as in fowcore."""\nimport math\n',
     '"""Bounded perfect-information search over belief worlds (FOW, not check chess).\nsafe_v29 (task 4.39): leaf_vis, the vision term of the leaf balance (view_count), as in fowcore."""\nimport math\n'),
    ('\ndef kd_exposure(board, side, wqr, wmin):\n    """safe_v30 (task 4.40): fowcore\'s kd_exposure: wqr per enemy queen or rook and wmin per enemy\n    bishop or knight that attacks a square of the king zone of `side` (the king square and its\n    neighbours) and stands on a square no piece of `side` attacks (\'?\' in side\'s view). 0 without a\n    king."""\n    king = board.king(side)\n    if king is None:\n        return 0.0\n    zone = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]\n    nqr = nmin = 0\n    enemy = board.occupied_co[not side]\n    for square in chess.scan_forward(enemy & (board.queens | board.rooks | board.bishops | board.knights)):\n        if not board.attacks_mask(square) & zone or board.is_attacked_by(side, square):\n            continue\n        if board.piece_type_at(square) in (chess.QUEEN, chess.ROOK):\n            nqr += 1\n        else:\n            nmin += 1\n    return wqr * float(nqr) + wmin * float(nmin)\n\n\nclass Search:\n',
     '\nclass Search:\n'),
    ("        self.root = None  # (side, balance) of the current world's root, for rel_eval\n        self.kd_side = None  # safe_v30 (task 4.40): the current world's root side, for kd_qr / kd_minor\n        # safe_v24 (task 4.34): world rows from the C++ search (fowcore via fastsearch). Off, or\n",
     "        self.root = None  # (side, balance) of the current world's root, for rel_eval\n        # safe_v24 (task 4.34): world rows from the C++ search (fowcore via fastsearch). Off, or\n"),
    ("            total = total + vis * float(view_count(board, board.turn) - view_count(board, not board.turn))\n        # safe_v30 (task 4.40): minus the root side's king exposure to hidden attackers, from the side to\n        # move's view (plus when the other side is to move), as fowcore's leaf_balance\n        kd_qr, kd_minor = self.weights.get('kd_qr', 0.0), self.weights.get('kd_minor', 0.0)\n        if (kd_qr or kd_minor) and self.kd_side is not None:\n            kd = kd_exposure(board, self.kd_side, kd_qr, kd_minor)\n            total = total - kd if board.turn == self.kd_side else total + kd\n        return total\n",
     '            total = total + vis * float(view_count(board, board.turn) - view_count(board, not board.turn))\n        return total\n'),
    ("            return -1.0  # An inconsistent particle must never be pushed illegally.\n        self.kd_side = board.turn  # safe_v30 (task 4.40): before the root balance (fowcore: root_side)\n        if self.weights.get('rel_eval', 0):\n",
     "            return -1.0  # An inconsistent particle must never be pushed illegally.\n        if self.weights.get('rel_eval', 0):\n"),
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


def kd_counts(board, side):
    """(queens + rooks, bishops + knights) of the enemy that attack a square of side's king zone and
    stand on a square side does not see, written from the referee's view: belief.visible_mask (for an
    occupied enemy square, seen = attacked by side; en passant shows only pawns)."""
    king = board.king(side)
    if king is None:
        return 0, 0
    zone = chess.SquareSet(chess.BB_KING_ATTACKS[king]) | chess.SquareSet(chess.BB_SQUARES[king])
    seen = visible_mask(board, side)
    qr = minor = 0
    for square in chess.SquareSet(board.occupied_co[not side]):
        piece = board.piece_type_at(square)
        if piece not in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
            continue
        if not (board.attacks(square) & zone) or seen & chess.BB_SQUARES[square]:
            continue
        if piece in (chess.QUEEN, chess.ROOK):
            qr += 1
        else:
            minor += 1
    return qr, minor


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


@unittest.skip('safe_v31: covered by test_v31.FilesTests / WeightsTests (exact rebuild of safe_v30) and safe_v30\'s own suite')
class FilesTests(unittest.TestCase):
    def test_other_files_identical(self):
        ours = {p.name for p in HERE.iterdir() if p.is_file() and p.suffix != '.so'}
        theirs = {p.name for p in BASE.iterdir() if p.is_file() and p.suffix != '.so'}
        self.assertEqual(ours - theirs, {'test_v30.py'})
        self.assertEqual(theirs - ours, set())
        for name in sorted(theirs):
            if name in CHANGED_FILES or name.startswith('test_'):
                continue
            self.assertEqual((HERE / name).read_bytes(), (BASE / name).read_bytes(), name)

    def test_changed_files_rebuild_base(self):
        for name, pairs in CHANGES.items():
            self.assertEqual(rebuild((HERE / name).read_text(encoding='utf-8'), pairs),
                             (BASE / name).read_text(encoding='utf-8'), name)


@unittest.skip('safe_v31: covered by test_v31.FilesTests / WeightsTests (exact rebuild of safe_v30) and safe_v30\'s own suite')
class WeightsTests(unittest.TestCase):
    def test_weights(self):
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); import bot; '
                'print(json.dumps(bot.WEIGHTS))')
        ours = json.loads(subprocess.run([sys.executable, '-c', code, str(HERE)], capture_output=True,
                                         text=True, check=True, cwd=HERE).stdout)
        theirs = json.loads(subprocess.run([sys.executable, '-c', code, str(BASE)], capture_output=True,
                                           text=True, check=True, cwd=BASE).stdout)
        self.assertEqual(ours.pop('kd_qr'), 0.0)
        self.assertEqual(ours.pop('kd_minor'), 0.0)
        self.assertEqual(ours, theirs)


class KdTests(unittest.TestCase):
    def check(self, positions):
        require_library()
        hits = {'qr': 0, 'minor': 0}
        for board in positions:
            for side in (chess.WHITE, chess.BLACK):
                qr, minor = kd_counts(board, side)
                self.assertEqual(fastsearch.kd(board, side, 1.0, 0.0), float(qr), (board.fen(), side))
                self.assertEqual(fastsearch.kd(board, side, 0.0, 1.0), float(minor), (board.fen(), side))
                self.assertEqual(fastsearch.kd(board, side, 0.3, 0.15), 0.3 * qr + 0.15 * minor, (board.fen(), side))
                self.assertEqual(pimc.kd_exposure(board, side, 0.3, 0.15), 0.3 * qr + 0.15 * minor,
                                 (board.fen(), side))
                hits['qr'] += qr > 0
                hits['minor'] += minor > 0
        return hits

    def test_random_positions(self):
        hits = self.check(random_positions(4401))
        self.assertTrue(all(v > 20 for v in hits.values()), hits)

    def test_arena_positions(self):
        positions = arena_positions()
        if not positions:
            self.skipTest('no cached arena replays')
        self.check(positions)

    def test_hand_positions(self):
        require_library()
        # black queen h4 aims at f2 (white king zone e1: d1 d2 e2 f1 f2 + e1); nothing white attacks h4
        board = FowBoard('4k3/8/8/8/7q/8/8/4K3 w - - 0 1')
        self.assertEqual(fastsearch.kd(board, chess.WHITE, 0.3, 0.15), 0.3)
        self.assertEqual(kd_counts(board, chess.WHITE), (1, 0))
        # a white bishop on f6 attacks h4: the queen is seen (still aimed at f2), so it no longer counts
        seen = FowBoard('4k3/8/5B2/8/7q/8/8/4K3 w - - 0 1')
        self.assertEqual(fastsearch.kd(seen, chess.WHITE, 0.3, 0.15), 0.0)
        # a black bishop on b4 aims at e1 through c3-d2: minor
        bishop = FowBoard('4k3/8/8/8/1b6/8/8/4K3 w - - 0 1')
        self.assertEqual(fastsearch.kd(bishop, chess.WHITE, 0.3, 0.15), 0.15)
        # a black rook on e8 next to its king, aimed down the e-file at e1: white's rook a8 sees it
        visible = FowBoard('R3r1k1/8/8/8/8/8/8/4K3 w - - 0 1')
        self.assertEqual(kd_counts(visible, chess.WHITE), (0, 0))
        self.assertEqual(fastsearch.kd(visible, chess.WHITE, 0.3, 0.15), 0.0)
        hidden = FowBoard('4r1k1/8/8/8/8/8/8/R3K3 w - - 0 1')
        self.assertEqual(fastsearch.kd(hidden, chess.WHITE, 0.3, 0.15), 0.3)
        # no king: 0; bad side and bad weights: rejected
        self.assertEqual(fastsearch.kd(FowBoard('4k3/8/8/8/7q/8/8/8 w - - 0 1'), chess.WHITE, 0.3, 0.15), 0.0)
        for args in ((2, 0.3, 0.15), (chess.WHITE, -0.1, 0.0), (chess.WHITE, 0.0, 2.5),
                     (chess.WHITE, float('nan'), 0.0)):
            with self.assertRaises(fastsearch.Unsupported):
                fastsearch.kd(board, *args)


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


def leaf_balance(board, values, root_side, kd_qr, kd_minor):
    side = board.turn
    total = 0.0
    for piece in range(chess.PAWN, chess.KING + 1):
        if values[piece] != 0:
            total += values[piece] * (len(board.pieces(piece, side)) - len(board.pieces(piece, not side)))
    qr, minor = kd_counts(board, root_side)
    kd = kd_qr * float(qr) + kd_minor * float(minor)
    return total - kd if side == root_side else total + kd


def flat_value(root, move, values, kd_qr, kd_minor, scale):
    """world_value with fog_checks 0, rel_eval 1, cpp_extra 0, pimc_depth 0, q_evasions 0."""
    side = root.turn
    reference = leaf_balance(root, values, side, kd_qr, kd_minor)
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
            v = 0.9 * math.tanh((leaf_balance(child, values, side, kd_qr, kd_minor) - reference) / scale)
        best = min(best, v)
    return best


class RowTests(unittest.TestCase):
    def test_kd_zero_equals_safe_v29(self):
        require_library()
        lib = base_library()
        self.assertEqual(lib.fow_version(), 3)
        rows = 0
        for board in random_positions(4402, games=10)[:120]:
            moves = list(board.generate_pseudo_legal_moves())[:10]
            if not moves:
                continue
            for extra in (0, 1, 2):
                for vis in (0.0, 0.05):
                    weights = dict(bot.WEIGHTS, cpp_extra=extra, leaf_vis=vis, kd_qr=0.0, kd_minor=0.0)
                    params = fastsearch.params(weights, bot.VALUES)
                    self.assertEqual(len(params), 20)
                    ours = raw_row(fastsearch._lib, board, moves, params, 20)
                    theirs = raw_row(lib, board, moves, (ctypes.c_double * 18)(*list(params)[:18]), 18)
                    self.assertEqual(ours, theirs, (board.fen(), extra, vis))
                    self.assertEqual(ours[0], 0)
                    # 18 parameters: no kd, as safe_v29
                    self.assertEqual(raw_row(fastsearch._lib, board, moves,
                                             (ctypes.c_double * 18)(*list(params)[:18]), 18), theirs)
                    rows += 1
        self.assertGreater(rows, 400)

    def test_flat_reference(self):
        require_library()
        compared = differ = 0
        for board in random_positions(4403, games=8)[:60]:
            if terminal(board) is not None:
                continue
            moves = list(board.generate_pseudo_legal_moves())
            for kd_qr, kd_minor in ((0.0, 0.0), (0.3, 0.15), (1.0, 0.7)):
                weights = dict(bot.WEIGHTS, cpp_extra=0, pimc_depth=0, q_evasions=0, fog_checks=0,
                               rel_eval=1, kd_qr=kd_qr, kd_minor=kd_minor)
                values, _ = fastsearch.row(board, moves, weights, bot.VALUES, 0.0)
                for move, value in zip(moves, values):
                    expected = flat_value(board, move, bot.VALUES, kd_qr, kd_minor, float(weights['pimc_scale']))
                    self.assertAlmostEqual(value, expected, delta=1e-12, msg=(board.fen(), move.uci(), kd_qr))
                    compared += 1
                if kd_qr:
                    plain, _ = fastsearch.row(board, moves, dict(weights, kd_qr=0.0, kd_minor=0.0), bot.VALUES, 0.0)
                    differ += sum(abs(a - b) > 1e-9 for a, b in zip(values, plain))
        self.assertGreater(compared, 1000)
        self.assertGreater(differ, 50)

    def test_hand_position_matches_reference(self):
        """White Kf1 with a hidden black queen on h3 aimed at its zone (h3-g2-f1): the values of an idle
        pawn move and of every king move equal the flat reference with and without the term. (They tie
        here: a lone queen can always aim again after any white move, so the leaf keeps the root's
        exposure; test_flat_reference shows the term changing values on random positions.)"""
        require_library()
        board = FowBoard('4k3/8/8/8/8/7q/P7/5K2 w - - 0 1')
        self.assertGreater(fastsearch.kd(board, chess.WHITE, 0.3, 0.15), 0.0)
        idle = chess.Move.from_uci('a2a3')
        steps = [m for m in board.generate_pseudo_legal_moves() if board.piece_type_at(m.from_square) == chess.KING]
        flat = dict(bot.WEIGHTS, cpp_extra=0, pimc_depth=0, q_evasions=0, fog_checks=0, rel_eval=1)
        plain, _ = fastsearch.row(board, [idle] + steps, dict(flat, kd_qr=0.0, kd_minor=0.0), bot.VALUES, 0.0)
        aimed, _ = fastsearch.row(board, [idle] + steps, dict(flat, kd_qr=0.3, kd_minor=0.15), bot.VALUES, 0.0)
        for move, a, b in zip([idle] + steps, aimed, plain):
            self.assertAlmostEqual(a, flat_value(board, move, bot.VALUES, 0.3, 0.15, float(flat['pimc_scale'])),
                                   delta=1e-12)
            self.assertAlmostEqual(b, flat_value(board, move, bot.VALUES, 0.0, 0.0, float(flat['pimc_scale'])),
                                   delta=1e-12)

    def test_supported_and_bounds(self):
        require_library()
        self.assertTrue(fastsearch.supported(dict(bot.WEIGHTS, kd_qr=0.3, kd_minor=0.15), bot.VALUES))
        self.assertTrue(fastsearch.supported(dict(bot.WEIGHTS, kd_qr=2.0, kd_minor=0.0), bot.VALUES))
        for bad in ({'kd_qr': -0.1}, {'kd_minor': 2.5}, {'kd_qr': float('nan')}, {'kd_minor': float('inf')}):
            self.assertFalse(fastsearch.supported(dict(bot.WEIGHTS, **bad), bot.VALUES), bad)
        board = FowBoard()
        moves = list(board.generate_pseudo_legal_moves())[:3]
        for bad in ({'kd_qr': 2.5}, {'kd_minor': -1.0}, {'kd_qr': float('nan')}):
            params = fastsearch.params(dict(bot.WEIGHTS, **bad), bot.VALUES)
            self.assertEqual(raw_row(fastsearch._lib, board, moves, params, 20)[0], -1, bad)


class PythonParityTests(unittest.TestCase):
    """pimc.Search has the same term (pimc.kd_exposure in Search.balance, root side from world_value).
    fowcore = the Python search with kd on, on test_v25's C++ = Python value tests (captures, check
    evasions, fog-miss blending, rel_eval 0, other depths), and 1-2 extra plies against test_v25's
    Reference; also stacked with leaf_vis."""

    def test_cpp_extra_0_equals_python_with_kd(self):
        require_library()
        rng = random.Random(4404)
        compared = 0
        roots = T25.live_roots()
        variants = T25.ValueTests.VARIANTS
        for kd in ({'kd_qr': 0.3, 'kd_minor': 0.15}, {'kd_qr': 1.0, 'kd_minor': 0.5, 'leaf_vis': 0.05}):
            for i, variant in enumerate(variants):
                w = T25.weights(cpp_extra=0, **kd, **variant)
                for board in roots[i::len(variants) * 5]:
                    moves = T25.sample_moves(board, rng, 3)
                    self.assertEqual(T25.cpp_row(board, moves, w), T25.py_row(board, moves, w),
                                     (kd, variant, board.fen()))
                    compared += len(moves)
        self.assertGreater(compared, 500)

    def test_kd_changes_values(self):
        require_library()
        rng = random.Random(4405)
        differ = total = 0
        for board in T25.live_roots(step=20):
            moves = T25.sample_moves(board, rng, 3)
            plain = T25.cpp_row(board, moves, T25.weights(cpp_extra=0))
            aimed = T25.cpp_row(board, moves, T25.weights(cpp_extra=0, kd_qr=0.3, kd_minor=0.15))
            differ += sum(abs(plain[m] - aimed[m]) > 1e-9 for m in moves)
            total += len(moves)
        self.assertGreater(differ, total // 10)

    def test_extra_plies_equal_reference_with_kd(self):
        require_library()
        roots = T25.live_roots(step=150)
        self.assertGreater(T25.DeepTests.check(self, 1, roots, 2, 4406, kd_qr=0.3, kd_minor=0.15), 30)
        T25.DeepTests.check(self, 1, roots[::3], 1, 4407, fog_checks=0, kd_qr=1.0, kd_minor=0.5, leaf_vis=0.05)
        small = [b for b in T25.live_roots(step=3) if chess.popcount(b.occupied) <= 10][:8]
        small += [FowBoard('6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 0 1'),
                  FowBoard('r5k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1')]
        self.assertGreater(T25.DeepTests.check(self, 2, small, 2, 4408, kd_qr=0.3, kd_minor=0.15), 15)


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

    def test_kd_on(self):
        require_library()
        result = self.run_bot('--set', 'kd_qr=0.3', '--set', 'kd_minor=0.15')
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[1].startswith('move '), lines)
        self.assertIn(' leaf_vis=0 kd_qr=0.3 kd_minor=0.15 prior_weight=0 prior_floor=-7 opp_clone_mix=0.5 opp_clone_eps=0.01 opp_net=0 engine_w=0 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.8 engine_share=0.3 engine_order=0 trap_veto=0\n', result.stderr)
        self.assertNotIn('Traceback', result.stderr)


if __name__ == '__main__':
    unittest.main()
