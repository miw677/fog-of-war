"""safe_v40 tests (task 4.59, plan logs/task459_plan.md): safe_v40 = safe_v35 + leaf_pst (fowcore parameter index 24:
the C++ leaf balance of the side to move adds clamp(leaf_pst x (PST(side to move) - PST(other side)) / 100, -3, 3)
pawns, pst.py's tables; 0 by default). Run build.sh first.
1. FilesTests: every non-test file of safe_v35 except bot.py, fastsearch.py, fowcore.cpp and README.md is
   byte-identical here; bot.py and fastsearch.py rebuild safe_v35's exactly from the documented changes; fowcore.cpp
   changes only inside the marked leaf_pst blocks; the README keeps safe_v35's below a safe_v40 section; the older
   test files change only the log prefix [safe_v35] -> [safe_v40], the weights-line checks (+ ' leaf_pst=0'), and
   skip test_v35's FilesTests / WeightsTests and test_v34's WeightsTests.
2. WeightsTests: WEIGHTS equal safe_v35's plus leaf_pst 0.
3. PSTTermTests (gate T1): fowcore's PST sums (fow_pst) equal a Python reference built on pst.value within 1e-9 on
   >= 2,000 boards; a colour swap flips the sign of PST(white) - PST(black) (and keeps the side to move's term);
   flipping only the side to move flips the term; the clamp at 3 pawns; the multiplier.
4. FlagsOffTests (gate T1): with leaf_pst 0, values and node counts equal safe_v35's library on 450 rows of arena
   positions (the bot's search settings) with the 25-entry vector and with 20 and 24 entries; other settings too.
5. PSTSearchTests: with leaf_pst 1 the C++ world values equal a Python reference search (pimc.Search whose balance
   adds the C++-order term; the root reference includes it) exactly at cpp_extra 0 (bot variants), and test_v25's
   Reference of the extra plies to 1e-12 at cpp_extra 1 and 2; mirrored positions give the same values; a hand
   position (only changes count); terminal values stay exact; the worker pool passes the flag; bad parameters.
6. SpeedTests (gate T2): row cost with leaf_pst 1 over safe_v35's library <= 1.5x on the 450 rows (minimum of 3
   interleaved timings per row).
7. ProtocolTests: stdout only ready/move; the weights line ends with leaf_pst=0, or leaf_pst=1 with --set leaf_pst=1.
"""
import ctypes
import json
import math
import random
import subprocess
import sys
import time
import unittest
from pathlib import Path

import chess

import bot
import fastsearch
import pimc
import pst
import test_v25 as T25  # helpers of the inherited C++ = Python value tests (its classes are not collected here)
import workers
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v35'
CHANGED_FILES = {'bot.py', 'fastsearch.py', 'fowcore.cpp', 'README.md'}
NEW_FILES = {'test_v40.py'}
SKIP = ("@unittest.skip('safe_v40: covered by test_v40.FilesTests / WeightsTests (exact rebuild of safe_v35) "
        "and safe_v35\\'s own suite')")
SKIPPED = {'test_v35.py': ('class FilesTests(unittest.TestCase):', 'class WeightsTests(unittest.TestCase):'),
           'test_v34.py': ('class WeightsTests(unittest.TestCase):',)}
TAILS = [("opp_net=0\\n'", "opp_net=0 leaf_pst=0\\n'"),
         ("opp_net=1\\n'", "opp_net=1 leaf_pst=0\\n'")]
TAIL_COUNTS = {'test_v23.py': (1, 0), 'test_v28.py': (1, 0), 'test_v29.py': (2, 0), 'test_v30.py': (2, 0),
               'test_v33.py': (1, 0), 'test_v34.py': (1, 1)}
# (safe_v40 text, safe_v35 text) per changed Python file; each new text occurs once (a line diff with one line of
# context)
CHANGES = {
    'bot.py': [
        ('#!/usr/bin/env python3\n"""safe_v40: safe_v35 + a positional leaf in the C++ world search (task 4.59, plan logs/task459_plan.md). With\nleaf_pst = 1 the C++ leaf balance of the side to move adds (PST(side to move) - PST(other side)) / 100 pawns, at most\n3 pawns either way (pst.py\'s tables, the root rule term pos_pst\'s tables; only changes from the decision root count).\n0 (the default) plays exactly like safe_v35.\n\nsafe_v35: safe_v34 + version 2 of the opponent network (task 4.49 amendment 2, plan logs/task449_plan.md).\nopp_policy.onnx is replaced by the export of pop_v2: still version 2 of the champion network, fine-tuned on the pop_v1 data plus the arena games of 30 teams (the moves of each\n',
         '#!/usr/bin/env python3\n"""safe_v35: safe_v34 + version 2 of the opponent network (task 4.49 amendment 2, plan logs/task449_plan.md).\nopp_policy.onnx is replaced by the export of pop_v2: still version 2 of the champion network, fine-tuned on the pop_v1 data plus the arena games of 30 teams (the moves of each\n'),
        ("    'prior_floor': -7.0,\n    # safe_v40 (task 4.59): the multiplier of the piece-square leaf term in the C++ search (fowcore parameter\n    # index 24; in [0, 2]; pst.py's tables). 0 = safe_v35 exactly. The Python search (pimc.py, used only\n    # without the library) has no such term.\n    'leaf_pst': 0.0,\n}\n",
         "    'prior_floor': -7.0,\n}\n"),
        ("def log(message):\n    print(f'[safe_v40] {message}', file=sys.stderr, flush=True)\n\n",
         "def log(message):\n    print(f'[safe_v35] {message}', file=sys.stderr, flush=True)\n\n"),
        ("    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v40: safe_v35 + piece-square tables at the search leaves)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n",
         "    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v35: safe_v34 + the pop_v2 opponent network)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n"),
        ("        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor', 'prior_weight', 'prior_floor',\n        'opp_clone_mix', 'opp_clone_eps', 'opp_net', 'leaf_pst')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n",
         "        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor', 'prior_weight', 'prior_floor',\n        'opp_clone_mix', 'opp_clone_eps', 'opp_net')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n"),
    ],
    'fastsearch.py': [
        ("LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libfowcore.so')\nVERSION = 7  # safe_v40: leaf_pst and fow_pst (task 4.59); 4: safe_v30 kd_qr / kd_minor and fow_kd (task 4.40)\n\n",
         "LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libfowcore.so')\nVERSION = 4  # safe_v30: kd_qr / kd_minor and fow_kd (task 4.40); 3: safe_v29 leaf_vis (task 4.39)\n\n"),
        ("        lib.fow_kd.restype = ctypes.c_double\n        # safe_v40 (task 4.59): the piece-square leaf term's test hook\n        lib.fow_pst.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int, ctypes.c_int,\n                                ctypes.c_double, ctypes.POINTER(ctypes.c_double)]\n        lib.fow_pst.restype = ctypes.c_int\n        _lib = lib\n",
         '        lib.fow_kd.restype = ctypes.c_double\n        _lib = lib\n'),
        ('\ndef params_v7(weights, values):\n    """safe_v40 (task 4.59): params() plus indices 20-23 (other experiments\', sent as 0) and 24, leaf_pst (the\n    multiplier of the piece-square leaf term, pst.py\'s tables). pimc.Search has no such term, so with it the C++\n    and Python searches differ. leaf_pst = 0 gives the same values and nodes as params() (safe_v35)."""\n    return (ctypes.c_double * 25)(*params(weights, values), 0.0, 0.0, 0.0, 0.0, float(weights.get(\'leaf_pst\', 0.0)))\n\n\nclass Expired(Exception):\n',
         '\nclass Expired(Exception):\n'),
        ("        kd = [float(weights.get('kd_qr', 0.0)), float(weights.get('kd_minor', 0.0))]\n        leaf_pst = float(weights.get('leaf_pst', 0.0))  # safe_v40 (task 4.59): fowcore takes [0, 2]\n    except (TypeError, ValueError, OverflowError, KeyError):\n",
         "        kd = [float(weights.get('kd_qr', 0.0)), float(weights.get('kd_minor', 0.0))]\n    except (TypeError, ValueError, OverflowError, KeyError):\n"),
        ('            and all(math.isfinite(x) for x in numbers) and math.isfinite(vis) and abs(vis) <= 1.0\n            and all(math.isfinite(x) and 0.0 <= x <= 2.0 for x in kd) and math.isfinite(leaf_pst)\n            and 0.0 <= leaf_pst <= 2.0)\n\n',
         '            and all(math.isfinite(x) for x in numbers) and math.isfinite(vis) and abs(vis) <= 1.0\n            and all(math.isfinite(x) and 0.0 <= x <= 2.0 for x in kd))\n\n'),
        ('    status = _lib.fow_row(words(board), int(board.turn), ep_of(board), board.halfmove_clock,\n                          codes, len(legal), params_v7(weights, values), 25, float(deadline),\n                          results, ctypes.byref(nodes))\n',
         '    status = _lib.fow_row(words(board), int(board.turn), ep_of(board), board.halfmove_clock,\n                          codes, len(legal), params(weights, values), 20, float(deadline),\n                          results, ctypes.byref(nodes))\n'),
        ('\ndef pst(board, multiplier=1.0):\n    """safe_v40 (task 4.59) test hook: fowcore\'s (PST(white), PST(black) in centipawns, leaf term of the side to\n    move = clamp(multiplier x (PST(side to move) - PST(other side)) / 100, -3, 3))."""\n    out = (ctypes.c_double * 3)()\n    if _lib.fow_pst(words(board), int(board.turn), ep_of(board), board.halfmove_clock, float(multiplier), out) != 0:\n        raise Unsupported(\'fow_pst\')\n    return out[0], out[1], out[2]\n\n\ndef moves(board, captures_only=False):\n',
         '\ndef moves(board, captures_only=False):\n'),
    ],
}
FAR = 1e9


def rebuild(text, changes):
    for new, old in changes:
        if text.count(new) != 1:
            raise AssertionError(f'documented change not found exactly once: {new[:80]!r}')
        text = text.replace(new, old)
    return text


def require_library():
    if not fastsearch.available():
        raise AssertionError(f'libfowcore.so not loaded (run build.sh): {fastsearch.error()}')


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


def vector(weights, count):
    """fastsearch.params_v7 cut to `count` entries."""
    full = list(fastsearch.params_v7(weights, bot.VALUES))
    return (ctypes.c_double * count)(*full[:count])


ROWS = None


def arena_rows():
    """450 rows: (stack-free board, up to 16 of its pseudo-legal moves, shuffled) from the true boards of cached
    arena games (data/arena/live, every 2nd ply, a 1-in-4 sample), where neither king is missing or capturable
    (test_v38's sample, the same seed)."""
    global ROWS
    if ROWS is None:
        rng = random.Random(4551)
        rows = []
        for board in T25.replay_positions(limit_games=200, every=2):
            if pimc.Search.terminal(board) is not None:
                continue
            moves = list(board.generate_pseudo_legal_moves())
            if not moves:
                continue
            rng.shuffle(moves)
            if rng.random() < 0.25:
                rows.append((board, moves[:16]))
            if len(rows) >= 450:
                break
        ROWS = rows
    return ROWS


# ------------------------------------------------------------------------------------------------------------
# Python references

def pst_reference(board):
    """(PST(white), PST(black)) in pawns from pst.value (pst.py's own square mapping)."""
    sums = {chess.WHITE: 0.0, chess.BLACK: 0.0}
    for square, piece in board.piece_map().items():
        sums[piece.color] += pst.value(piece.piece_type, piece.color, square)
    return sums[chess.WHITE], sums[chess.BLACK]


def pst_centipawns(board, colour):
    total = 0
    for square, piece in board.piece_map().items():
        if piece.color == colour:
            total += round(pst.value(piece.piece_type, colour, square) * 100)
    return total


def pst_term_cpp_order(board, multiplier=1.0):
    """fowcore's pst_term in its order of operations: clamp(m x float(integer difference) / 100, -3, 3)."""
    diff = pst_centipawns(board, board.turn) - pst_centipawns(board, not board.turn)
    return max(-3.0, min(3.0, multiplier * float(diff) / 100.0))


class PSTMixin:
    """pimc.Search whose balance adds fowcore's piece-square term (C++ order) when leaf_pst is not 0; world_value's
    root balance uses the same function, as fowcore's root_balance = leaf_balance(root)."""

    def balance(self, board):
        total = super().balance(board)
        multiplier = float(self.weights.get('leaf_pst', 0.0))
        if multiplier:
            total = total + pst_term_cpp_order(board, multiplier)
        return total


class PSTSearch(PSTMixin, pimc.Search):
    pass


class PSTReference(PSTMixin, T25.Reference):
    pass


def py_pst_row(world, moves, w):
    return PSTSearch(time.monotonic() + FAR, dict(w, cpp_search=0), bot.VALUES).world_row(world, moves)


def mirrored_moves(moves):
    return [chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square), m.promotion)
            for m in moves]


def term_boards():
    """>= 2,000 boards: test_v25's positions (hand-made, random games, arena replays) plus more arena replays."""
    return T25.positions() + T25.replay_positions(limit_games=80, every=2)


# ------------------------------------------------------------------------------------------------------------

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

    def test_changed_files_rebuild_base(self):
        for name, pairs in CHANGES.items():
            self.assertEqual(rebuild((HERE / name).read_text(encoding='utf-8'), pairs),
                             (BASE / name).read_text(encoding='utf-8'), name)

    def test_cpp_changes_are_marked(self):
        """Every fowcore.cpp change lies inside a '// --- leaf_pst begin/end ---' block."""
        text = (HERE / 'fowcore.cpp').read_text(encoding='utf-8')
        begin, end = '// --- leaf_pst begin', '// --- leaf_pst end ---'
        self.assertEqual(text.count(begin), text.count(end))
        stripped, rest = [], text
        while begin in rest:
            head, tail = rest.split(begin, 1)
            stripped.append(head)
            rest = tail.split(end, 1)[1]
        stripped.append(rest)
        lines = [l for l in ''.join(stripped).splitlines() if l.strip()]
        base = [l for l in (BASE / 'fowcore.cpp').read_text(encoding='utf-8').splitlines() if l.strip()]
        base.remove('int fow_version() { return 4; }  // safe_v30: kd_qr / kd_minor, fow_kd (3: safe_v29 leaf_vis)')
        self.assertEqual(lines, base)

    def test_cpp_tables_are_pst_py(self):
        """The C++ tables are pst.py's, entry by entry, in pst.py's order (index 0 = a8)."""
        text = (HERE / 'fowcore.cpp').read_text(encoding='utf-8')
        body = text.split('const int PST_TABLE[7][64] = {', 1)[1].split('};', 1)[0]
        rows = [r for r in body.replace('\n', ' ').split('}') if '{' in r]
        tables = [[int(x) for x in r.split('{', 1)[1].split(',') if x.strip()] for r in rows]
        self.assertEqual(tables[0], [0])
        for piece_type in range(1, 7):
            self.assertEqual(tables[piece_type], pst.TABLES[piece_type], chess.piece_name(piece_type))

    def test_readme_keeps_base(self):
        ours = (HERE / 'README.md').read_text(encoding='utf-8')
        theirs = (BASE / 'README.md').read_text(encoding='utf-8')
        self.assertTrue(ours.startswith('# safe_v40: safe_v35 + piece-square tables at the search leaves (task 4.59)'))
        self.assertTrue(ours.endswith('\n\n' + theirs))

    def test_build_sh_unchanged_lf(self):
        self.assertNotIn(b'\r\n', (HERE / 'build.sh').read_bytes())
        self.assertNotIn(b'\r\n', (HERE / 'run.sh').read_bytes())

    def test_older_tests_change_only_the_documented_lines(self):
        for path in sorted(BASE.glob('test_*.py')):
            theirs = path.read_text(encoding='utf-8')
            self.assertNotIn('[safe_v40]', theirs, path.name)
            for (old, new), count in zip(TAILS, TAIL_COUNTS.get(path.name, (0, 0))):
                self.assertEqual(theirs.count(old), count, (path.name, old))
                theirs = theirs.replace(old, new)
            for cls in SKIPPED.get(path.name, ()):  # line start only (a class name can occur inside a string)
                self.assertEqual(theirs.count('\n' + cls + '\n'), 1)
                theirs = theirs.replace('\n' + cls + '\n', '\n' + SKIP + '\n' + cls + '\n')
            ours = (HERE / path.name).read_text(encoding='utf-8')
            self.assertEqual(ours.replace('[safe_v40]', '[safe_v35]'), theirs, path.name)


class WeightsTests(unittest.TestCase):
    def test_weights(self):
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); import bot; '
                'print(json.dumps(bot.WEIGHTS))')
        ours = json.loads(subprocess.run([sys.executable, '-c', code, str(HERE)], capture_output=True,
                                         text=True, check=True, cwd=HERE).stdout)
        theirs = json.loads(subprocess.run([sys.executable, '-c', code, str(BASE)], capture_output=True,
                                           text=True, check=True, cwd=BASE).stdout)
        self.assertEqual(ours.pop('leaf_pst'), 0.0)
        self.assertEqual(ours, theirs)


class PSTTermTests(unittest.TestCase):
    """Gate T1 (exactness of the term): fowcore's PST sums against pst.py."""

    def test_reference_2000_boards(self):
        require_library()
        boards = term_boards()
        self.assertGreaterEqual(len(boards), 2000)
        worst = 0.0
        nonzero = 0
        for board in boards:
            white, black, term = fastsearch.pst(board)
            ref_white, ref_black = pst_reference(board)
            worst = max(worst, abs(white / 100.0 - ref_white), abs(black / 100.0 - ref_black))
            self.assertLessEqual(abs(white / 100.0 - ref_white), 1e-9, board.fen())
            self.assertLessEqual(abs(black / 100.0 - ref_black), 1e-9, board.fen())
            diff = ref_white - ref_black if board.turn == chess.WHITE else ref_black - ref_white
            self.assertLessEqual(abs(term - max(-3.0, min(3.0, diff))), 1e-9, board.fen())
            self.assertEqual(term, pst_term_cpp_order(board), board.fen())
            nonzero += term != 0.0
        print(f'\n[test_v40] fow_pst = pst.py on {len(boards)} boards (max |d| {worst:.2e}; term nonzero on '
              f'{nonzero})', file=sys.stderr)
        self.assertGreater(nonzero, len(boards) // 2)

    def test_hand_values(self):
        """The start position is symmetric (term 0); single pieces read pst.py's printed tables."""
        require_library()
        white, black, term = fastsearch.pst(FowBoard())
        self.assertEqual((white, term), (black, 0.0))
        # White knight a1 (-50), white king h1 (20); black king h8 (20, mirrored h1); black knight d5 (mirrored d4: 20)
        board = FowBoard('7k/8/8/3n4/8/8/8/N6K w - - 0 1')
        self.assertEqual(fastsearch.pst(board), (-30.0, 40.0, -0.7))
        board.turn = chess.BLACK
        self.assertEqual(fastsearch.pst(board), (-30.0, 40.0, 0.7))
        # a white pawn on e7 (50) and a black pawn on e2 (mirrored e7: 50); white pawn d2 (-20)
        board = FowBoard('4k3/4P3/8/8/8/8/3Pp3/4K3 w - - 0 1')
        self.assertEqual(fastsearch.pst(board)[:2], (50.0 - 20.0 + 0.0, 50.0 + 0.0))

    def test_colour_swap_flips_the_sign(self):
        require_library()
        compared = 0
        for board in term_boards()[::3]:
            white, black, term = fastsearch.pst(board)
            m_white, m_black, m_term = fastsearch.pst(board.mirror())
            self.assertEqual((m_white, m_black), (black, white), board.fen())
            self.assertEqual(m_white - m_black, -(white - black))
            self.assertEqual(m_term, term)  # the side to move is swapped too
            other = board.copy(stack=False)
            other.turn = not other.turn
            self.assertEqual(fastsearch.pst(other)[2], -term, board.fen())
            compared += 1
        self.assertGreater(compared, 600)

    def test_clamp_and_multiplier(self):
        require_library()
        # White: knights on d4, e4, d5, e5 (20 each), pawns on a7-c7 (50 each); Black: knights in the corners (-50)
        board = FowBoard('n3k2n/PPP5/8/3NN3/3NN3/8/8/n3K2n w - - 0 1')
        self.assertEqual(fastsearch.pst(board)[:2], (230.0, -200.0))
        white, black, term = fastsearch.pst(board)
        self.assertGreater((white - black) / 100.0, 3.0)
        self.assertEqual(term, 3.0)
        board.turn = chess.BLACK
        self.assertEqual(fastsearch.pst(board)[2], -3.0)
        board = FowBoard('7k/8/8/3n4/8/8/8/N6K w - - 0 1')
        self.assertAlmostEqual(fastsearch.pst(board, 2.0)[2], -1.4, places=12)
        self.assertAlmostEqual(fastsearch.pst(board, 0.5)[2], -0.35, places=12)
        self.assertEqual(fastsearch.pst(board, 0.0)[2], 0.0)


class FlagsOffTests(unittest.TestCase):
    def test_versions(self):
        require_library()
        self.assertEqual(fastsearch.VERSION, 7)
        self.assertEqual(fastsearch._lib.fow_version(), 7)
        self.assertEqual(base_library().fow_version(), 4)

    def test_vector(self):
        w = dict(bot.WEIGHTS, leaf_pst=0.5)
        self.assertEqual(list(fastsearch.params_v7(w, bot.VALUES)),
                         list(fastsearch.params(w, bot.VALUES)) + [0.0, 0.0, 0.0, 0.0, 0.5])
        self.assertEqual(len(fastsearch.params(w, bot.VALUES)), 20)

    def test_450_rows_equal_safe_v35(self):
        require_library()
        lib = base_library()
        rows = arena_rows()
        self.assertEqual(len(rows), 450)
        w = dict(bot.WEIGHTS)  # cpp_extra 2, fog checks, q_evasions 2: the bot's search
        theirs_params = fastsearch.params(w, bot.VALUES)
        nodes = 0
        for board, moves in rows:
            theirs = raw_row(lib, board, moves, theirs_params, 20)
            self.assertEqual(theirs[0], 0)
            for count in (25, 24, 20):
                self.assertEqual(raw_row(fastsearch._lib, board, moves, vector(w, count), count), theirs,
                                 (board.fen(), count))
            self.assertEqual(fastsearch.row(board, moves, w, bot.VALUES, 0.0), (theirs[1], theirs[2]))
            nodes += theirs[2]
        self.assertGreater(nodes, 450 * 100)

    def test_other_settings_equal_safe_v35(self):
        require_library()
        lib = base_library()
        rows = arena_rows()
        for extra, fog, evasions in ((0, 1, 2), (1, 0, 0), (2, 1, 0)):
            w = dict(bot.WEIGHTS, cpp_extra=extra, fog_checks=fog, q_evasions=evasions)
            for board, moves in rows[::15]:
                self.assertEqual(raw_row(fastsearch._lib, board, moves, vector(w, 25), 25),
                                 raw_row(lib, board, moves, fastsearch.params(w, bot.VALUES), 20),
                                 (board.fen(), extra, fog, evasions))


class PSTSearchTests(unittest.TestCase):
    """leaf_pst inside the world search."""

    def test_cpp_extra_0_equals_python_reference(self):
        require_library()
        rng = random.Random(4591)
        compared = differ = 0
        roots = T25.live_roots(step=1)
        self.assertGreater(len(roots), 1000)
        for i, variant in enumerate(T25.ValueTests.VARIANTS):
            w = T25.weights(cpp_extra=0, leaf_pst=1.0, **variant)
            for board in roots[i::len(T25.ValueTests.VARIANTS) * 3]:
                moves = T25.sample_moves(board, rng, 4)
                got = T25.cpp_row(board, moves, w)
                self.assertEqual(got, py_pst_row(board, moves, w), (variant, board.fen()))
                plain = T25.cpp_row(board, moves, dict(w, leaf_pst=0.0))
                self.assertEqual(plain, T25.py_row(board, moves, w), (variant, board.fen()))
                differ += sum(got[m] != plain[m] for m in moves)
                compared += len(moves)
        print(f'\n[test_v40] leaf_pst changed {differ} of {compared} values at cpp_extra 0', file=sys.stderr)
        self.assertGreater(compared, 1000)
        self.assertGreater(differ, compared // 3)

    def test_extra_plies_equal_reference(self):
        require_library()
        roots = T25.live_roots(step=3)
        rng = random.Random(4592)
        compared = 0
        small = [b for b in roots if chess.popcount(b.occupied) <= 12]
        for extra, chosen, each in ((1, roots[::8][:40], 2), (2, small[::3][:12], 2)):
            for board in chosen:
                w = T25.weights(cpp_extra=extra, leaf_pst=1.0)
                moves = T25.sample_moves(board, rng, each)
                reference_search = PSTReference(extra, time.monotonic() + FAR, dict(w, cpp_search=0), bot.VALUES)
                expected = {m: reference_search.world_value(board.copy(stack=False), m) for m in moves}
                got = T25.cpp_row(board, moves, w)
                for move in moves:
                    self.assertAlmostEqual(got[move], expected[move], places=12, msg=(extra, board.fen(), move.uci()))
                compared += len(moves)
        self.assertGreater(compared, 100)

    def test_mirrored_positions(self):
        require_library()
        rng = random.Random(4593)
        compared = 0
        for extra in (0, 1):
            w = T25.weights(cpp_extra=extra, leaf_pst=1.0)
            for board in T25.live_roots(step=5)[:80 if extra == 0 else 25]:
                moves = [m for m in T25.sample_moves(board, rng, 3) if board.is_pseudo_legal(m)]
                flipped = mirrored_moves(moves)
                ours = T25.cpp_row(board, moves, w)
                theirs = T25.cpp_row(board.mirror(), flipped, w)
                for m, f in zip(moves, flipped):
                    self.assertAlmostEqual(ours[m], theirs[f], places=12, msg=(extra, board.fen(), m.uci()))
                compared += len(moves)
        self.assertGreater(compared, 200)

    def test_only_changes_count(self):
        """White knight a1 (-50), kings h1 / h8, cpp_extra 0, no fog checks. Root: PST(white) - PST(black) =
        (-50 + 20) - 20 = -50 centipawns. After Nb3 (+5) Black's best reply is Kg8 (+10 for Black), so the leaf is
        (5 + 20) - 30 = -5: a change of +45 -> 0.9 tanh(0.45 / scale). Without rel_eval the leaf is absolute: a
        knight up, minus 0.05. Without the term the move is worth 0. The same for the mirrored Black position."""
        require_library()
        scale = bot.WEIGHTS['pimc_scale']
        knight = bot.VALUES[chess.KNIGHT]
        for fen, uci in (('7k/8/8/8/8/8/8/N6K w - - 0 1', 'a1b3'), ('n6k/8/8/8/8/8/8/7K b - - 0 1', 'a8b6')):
            board = FowBoard(fen)
            move = chess.Move.from_uci(uci)
            w = T25.weights(cpp_extra=0, fog_checks=0, leaf_pst=1.0)
            got = T25.cpp_row(board, [move], w)[move]
            self.assertAlmostEqual(got, 0.9 * math.tanh(0.45 / scale), places=12)
            self.assertEqual(got, py_pst_row(board, [move], w)[move])
            self.assertEqual(T25.cpp_row(board, [move], dict(w, leaf_pst=0.0))[move], 0.0)
            absolute = T25.cpp_row(board, [move], dict(w, rel_eval=0))[move]
            self.assertAlmostEqual(absolute, math.tanh((knight - 0.05) / scale), places=12)

    def test_terminals_stay_exact(self):
        """A king capture is worth 1 and a move that lets our king be taken -1, whatever the tables say."""
        require_library()
        w = T25.weights(cpp_extra=2, leaf_pst=2.0)
        board = FowBoard('3k4/P7/8/8/8/8/1p6/K2Q4 w - - 0 1')
        take = chess.Move.from_uci('d1d8')
        self.assertEqual(T25.cpp_row(board, [take], w)[take], 1.0)
        board = FowBoard('k6q/P7/8/8/8/8/6p1/1K6 w - - 0 1')
        hang = chess.Move.from_uci('b1b2')  # onto the queen's diagonal
        self.assertEqual(T25.cpp_row(board, [hang], w)[hang], -1.0)

    def test_pool_passes_the_flag(self):
        require_library()
        board = FowBoard('r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3')
        moves = list(board.generate_pseudo_legal_moves())
        w = dict(bot.WEIGHTS, leaf_pst=1.0)
        pool = workers.Pool(1)
        try:
            rows, _ = pool.rows([board], moves, time.monotonic() + 60, w, bot.VALUES)
            plain, _ = pool.rows([board], moves, time.monotonic() + 60, dict(w, leaf_pst=0.0), bot.VALUES)
        finally:
            pool.close()
        self.assertEqual(rows[0], fastsearch.row(board, moves, w, bot.VALUES, 0.0)[0])
        self.assertEqual(plain[0], fastsearch.row(board, moves, dict(w, leaf_pst=0.0), bot.VALUES, 0.0)[0])
        self.assertNotEqual(rows[0], plain[0])

    def test_bad_parameters(self):
        require_library()
        board = FowBoard()
        moves = list(board.generate_pseudo_legal_moves())[:3]
        w = dict(bot.WEIGHTS)
        params = vector(w, 25)
        for value, status in ((float('nan'), -1), (-0.5, -1), (2.5, -1), (float('inf'), -1), (1.0, 0), (2.0, 0),
                              (0.0, 0)):
            params[24] = value
            self.assertEqual(raw_row(fastsearch._lib, board, moves, params, 25)[0], status, value)
        ignored = vector(w, 25)
        ignored[20], ignored[21], ignored[22], ignored[23] = 1.0, -7.5, float('nan'), 9.0  # other experiments'
        self.assertEqual(raw_row(fastsearch._lib, board, moves, ignored, 25),
                         raw_row(fastsearch._lib, board, moves, vector(w, 25), 25))
        self.assertTrue(fastsearch.supported(dict(w, leaf_pst=1.0), bot.VALUES))
        self.assertFalse(fastsearch.supported(dict(w, leaf_pst=3.0), bot.VALUES))
        self.assertFalse(fastsearch.supported(dict(w, leaf_pst=-1.0), bot.VALUES))
        self.assertFalse(fastsearch.supported(dict(w, leaf_pst=float('nan')), bot.VALUES))


class SpeedTests(unittest.TestCase):
    """Gate T2 (row cost) over safe_v35's library, minimum of 3 interleaved timings per row. Run on an idle machine
    (the task runs it under the heavy-job lock)."""

    def test_row_cost(self):
        require_library()
        lib = base_library()
        rows = arena_rows()
        w = dict(bot.WEIGHTS, leaf_pst=1.0)
        ours_params, theirs_params = vector(w, 25), fastsearch.params(w, bot.VALUES)
        ours_total = theirs_total = 0.0
        ours_nodes = theirs_nodes = 0
        for board, moves in rows:
            best = [math.inf, math.inf]
            for repeat in range(3):
                for k, (library, params, count) in enumerate(((fastsearch._lib, ours_params, 25),
                                                               (lib, theirs_params, 20))):
                    start = time.perf_counter()
                    status, _, nodes = raw_row(library, board, moves, params, count)
                    best[k] = min(best[k], time.perf_counter() - start)
                    self.assertEqual(status, 0)
                    if repeat == 0:
                        if k == 0:
                            ours_nodes += nodes
                        else:
                            theirs_nodes += nodes
            ours_total += best[0]
            theirs_total += best[1]
        ratio = ours_total / theirs_total
        print(f'\n[test_v40] row cost leaf_pst=1 / safe_v35: {len(rows)} rows {ratio:.3f}x (nodes '
              f'{ours_nodes / theirs_nodes:.3f}x; {ours_total:.2f} s / {theirs_total:.2f} s)', file=sys.stderr)
        self.assertLessEqual(ratio, 1.5)


class ProtocolTests(unittest.TestCase):
    def run_bot(self, *extra):
        start = observation(FowBoard(), chess.WHITE)
        return subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1', *extra],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=60)

    def check_protocol(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[1].startswith('move '), lines)
        self.assertNotIn('Traceback', result.stderr)

    def test_default(self):
        require_library()
        result = self.run_bot()
        self.check_protocol(result)
        self.assertIn('[safe_v40] weights: queen_grab=2', result.stderr)
        self.assertIn(' opp_clone_eps=0.01 opp_net=0 leaf_pst=0\n', result.stderr)
        self.assertIn('[safe_v40] fowcore loaded', result.stderr)

    def test_leaf_pst_on(self):
        require_library()
        result = self.run_bot('--set', 'leaf_pst=1', '--set', 'prior_weight=0.2', '--set', 'opp_model=3',
                              '--set', 'opp_net=1', '--set', 'opp_clone_mix=0.75')
        self.check_protocol(result)
        self.assertIn(' opp_clone_mix=0.75 opp_clone_eps=0.01 opp_net=1 leaf_pst=1\n', result.stderr)
        self.assertIn('[safe_v40] fowcore loaded', result.stderr)


if __name__ == '__main__':
    unittest.main()
