"""safe_v38 tests (task 4.55, WP3 E-lite, plan logs/task455_plan.md with Amendment 1): safe_v38 = safe_v35 + pp_qpromo
(fowcore parameter index 22: the quiescence search also tries the quiet pawn pushes that promote, as queen promotions,
for both sides; 0 by default) + pp_eval (index 23: the learned passed-pawn leaf term, clamp(pp_eval x (PP(side to move)
- PP(other side)), -4, 4) pawns, 0 by default; weights from pp_weights.json, the fit of the second look at gate O1,
Amendment 1 item 2) + the data hook fow_qmaterial (tools/pp_dataset.py). Run build.sh first.
1. FilesTests: every non-test file of safe_v35 except bot.py, fastsearch.py, fowcore.cpp and README.md is
   byte-identical here; those three rebuild safe_v35's exactly from the documented changes (fowcore.cpp: only the
   marked WP3 blocks); the new files are pp_weights.json, pp_weights_stage1.json and this file; the README keeps
   safe_v35's below a safe_v38 section; the older test files change only the log prefix [safe_v35] -> [safe_v38], the
   weights-line checks (+ ' pp_qpromo=0 pp_eval=0' at the end), and skip test_v35's FilesTests / WeightsTests and
   test_v34's WeightsTests.
2. WeightsTests: WEIGHTS equal safe_v35's plus pp_qpromo 0 and pp_eval 0.
3. FlagsOffTests (gate O2, flags off): with pp_qpromo 0 and pp_eval 0, values and node counts equal safe_v35's
   library on 450 rows of arena positions (the bot's search settings: cpp_extra 2, fog checks, q_evasions 2), with the
   bot's 24-entry parameter vector (PP weights set, and cleared) and with 20, 22 and 23 entries.
4. QpromoTests: with pp_qpromo 1, the C++ values equal a Python reference (pimc.Search whose quiescence captures
   also hold the quiet queen promotions of the side to move, in capture_order) exactly at cpp_extra 0 (bot
   variants), and test_v25's Reference of the extra plies at cpp_extra 1 and 2; mirrored positions (colours
   swapped) give the same values; hand positions for White and Black runners; the worker pool passes the flag;
   bad parameters are rejected (NaN at index 22; WP2's indices 20-21 ignored).
5. PPTermTests (gate O2, exactness): fowcore's term (fow_pp: PP(white), PP(black), the clamped term of the side to
   move) equals tools/pp_dataset.py's Python reference within 1e-9 on 2,000 boards with a counted passed pawn
   (arena true boards and synthetic boards) and is 0 on boards without one; a Python mirror of the C++ order of
   operations equals it exactly; swapping colours (python-chess mirror) flips the sign of PP(white) - PP(black) and
   keeps the side to move's term; on boards built as the dataset builds them the term is clamp(w . (X(side to move)
   - X(other side))), the fit's design (labels from the side to move's view); the clamp at 4 pawns; the multiplier;
   fow_set_pp rejects bad weights.
6. PPSearchTests: with pp_eval 1 the C++ world values equal a Python reference search (pimc.Search whose balance adds
   the C++-order term; the root reference includes it) exactly at cpp_extra 0 (bot variants, pp_qpromo 0 and 1), and
   test_v25's Reference of the extra plies to 1e-12 at cpp_extra 1 and 2; mirrored positions give the same values;
   hand positions (only changes count; terminal values stay exact); the worker pool forked after set_pp gives the
   in-process values; bad parameters are rejected (index 23 outside [0, 2] or nonzero without weights).
7. SpeedTests (gate O2, speed): row cost with pp_eval 1 + pp_qpromo 1 (and pp_qpromo 1 alone) over safe_v35's library
   <= 1.3x on the 450 rows and <= 1.6x on endgame rows (root phase N + B + 2R + 4Q <= 8); minimum of 3 interleaved
   timings per row.
8. QMaterialTests: fow_qmaterial (the dataset's M_q) = pimc.Search's Python quiescence on the material leaf
   (rel_eval 0, scale 64, depth 8, no evasions): v equal, M_q = 64 atanh(v) an integer, terminal flagged.
9. PinTests: pp_weights.json has the sha256 of the second-look fit (O1 passed; the hidden x middlegame weights are
   exactly 0) and bot.py pins it; pp_weights_stage1.json keeps the stage-1 fit (O1 failed); only bot.py reads it.
10. ProtocolTests: stdout only ready/move; the weights line ends with pp_qpromo=0 pp_eval=0; with --set pp_qpromo=1 the
   bot logs pp_qpromo=1; with --set pp_eval=1 it loads the weights before the worker pool forks and logs pp_eval=1;
   a wrong weights file gives a 'NOT loaded' line and pp_eval 0, and the bot still plays.
"""
import ctypes
import hashlib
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
import test_v25 as T25  # helpers of the inherited C++ = Python value tests (its classes are not collected here)
import workers
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v35'
TOOLS = HERE.parent.parent / 'tools'
LIVE = HERE.parent.parent / 'data' / 'arena' / 'live'
CHANGED_FILES = {'bot.py', 'fastsearch.py', 'fowcore.cpp', 'README.md'}
NEW_FILES = {'pp_weights.json', 'pp_weights_stage1.json', 'test_v38.py'}
SKIP = ("@unittest.skip('safe_v38: covered by test_v38.FilesTests / WeightsTests (exact rebuild of safe_v35) "
        "and safe_v35\\'s own suite')")
SKIPPED = {'test_v35.py': ('class FilesTests(unittest.TestCase):', 'class WeightsTests(unittest.TestCase):'),
           'test_v34.py': ('class WeightsTests(unittest.TestCase):',)}
TAILS = [("opp_net=0\\n'", "opp_net=0 pp_qpromo=0 pp_eval=0\\n'"),
         ("opp_net=1\\n'", "opp_net=1 pp_qpromo=0 pp_eval=0\\n'")]
TAIL_COUNTS = {'test_v23.py': (1, 0), 'test_v28.py': (1, 0), 'test_v29.py': (2, 0), 'test_v30.py': (2, 0),
               'test_v33.py': (1, 0), 'test_v34.py': (1, 1)}
PP_WEIGHTS_SHA = 'e1399e5729948a162c321b932b887127bcc2d617c2df35ef543653f4da20b1cc'
PP_STAGE1_SHA = '1a4e9ba9cb29bf9feca3fcf1227981d749644591f45bce353057a55213f30e5f'
HIDDEN_MG = ['r4_hidden_mg', 'r5_hidden_mg', 'r6_hidden_mg', 'r7_hidden_mg']
# (safe_v38 text, safe_v35 text) per changed file; each new text occurs once (a line diff with one line of
# context, made by the build script and checked here)
CHANGES = {
    'bot.py': [
        ('#!/usr/bin/env python3\n"""safe_v38: safe_v35 + E-lite pawn-race terms in the world search (task 4.55, WP3 E-lite, plan\nlogs/task455_plan.md). With pp_qpromo = 1 the C++ quiescence search (fowcore.cpp) also tries the quiet pawn pushes\nthat promote, as queen promotions, for both sides. With pp_eval = 1 the C++ leaf balance adds the learned\npassed-pawn term, PP(side to move) - PP(other side), at most 4 pawns (tools/pp_dataset.py features; weights from\npp_weights.json, the fit of the second look at gate O1, plan Amendment 1 item 2, read only when pp_eval is not 0).\nBoth 0 (the default) play exactly like safe_v35.\n\nsafe_v35: safe_v34 + version 2 of the opponent network (task 4.49 amendment 2, plan logs/task449_plan.md).\nopp_policy.onnx is replaced by the export of pop_v2: still version 2 of the champion network, fine-tuned on the pop_v1 data plus the arena games of 30 teams (the moves of each\n',
         '#!/usr/bin/env python3\n"""safe_v35: safe_v34 + version 2 of the opponent network (task 4.49 amendment 2, plan logs/task449_plan.md).\nopp_policy.onnx is replaced by the export of pop_v2: still version 2 of the champion network, fine-tuned on the pop_v1 data plus the arena games of 30 teams (the moves of each\n'),
        ("    'prior_floor': -7.0,\n    # safe_v38 (task 4.55, WP3 E-lite): 1 = the C++ quiescence search also tries quiet pawn pushes that promote\n    # (as queens), for both sides (fowcore parameter index 22). 0 = safe_v35 exactly. The Python search\n    # (pimc.py, used only without the library) has no such moves.\n    'pp_qpromo': 0.0,\n    # safe_v38 (task 4.55, Amendment 1 item 2): the multiplier of the learned passed-pawn leaf term in the C++\n    # search (fowcore parameter index 23; 1 = the fitted term, in [0, 2]). 0 = safe_v35 exactly (pp_weights.json\n    # is not read). The Python search (pimc.py, used only without the library) has no such term.\n    'pp_eval': 0.0,\n}\n",
         "    'prior_floor': -7.0,\n}\n"),
        ("def log(message):\n    print(f'[safe_v38] {message}', file=sys.stderr, flush=True)\n\n",
         "def log(message):\n    print(f'[safe_v35] {message}', file=sys.stderr, flush=True)\n\n"),
        ('\n# safe_v38 (task 4.55): the learned passed-pawn weights of pp_eval (pp_weights.json, written by tools/pp_fit.py\n# --drop hidden_mg: the second look at gate O1). Read only when pp_eval is not 0; its sha256 is pinned here.\nPP_WEIGHTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), \'pp_weights.json\')\nPP_WEIGHTS_SHA256 = \'e1399e5729948a162c321b932b887127bcc2d617c2df35ef543653f4da20b1cc\'\n\n\ndef setup_pp(path=PP_WEIGHTS_FILE):\n    """safe_v38: hand the file\'s 21 weights to fowcore (fastsearch.set_pp), in the main process before the worker\n    pool forks. Returns None on success, else the reason (the caller then plays with pp_eval 0)."""\n    import hashlib\n    import json\n    try:\n        with open(path, \'rb\') as stream:\n            data = stream.read()\n        digest = hashlib.sha256(data).hexdigest()\n        if digest != PP_WEIGHTS_SHA256:\n            return f\'{os.path.basename(path)} sha256 {digest[:12]} is not the pinned {PP_WEIGHTS_SHA256[:12]}\'\n        weights = [float(w) for w in json.loads(data)[\'weights\']]\n        if not fastsearch.available():\n            return f\'fowcore not available ({fastsearch.error()})\'\n        if not fastsearch.set_pp(weights):\n            return \'fowcore rejected the weights\'\n    except Exception as failure:\n        return repr(failure)\n    return None\n\n\ndef main():\n',
         '\ndef main():\n'),
        ("    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v38: safe_v35 + passed-pawn terms in the search)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n",
         "    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v35: safe_v34 + the pop_v2 opponent network)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n"),
        ("        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor', 'prior_weight', 'prior_floor',\n        'opp_clone_mix', 'opp_clone_eps', 'opp_net', 'pp_qpromo', 'pp_eval')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n",
         "        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor', 'prior_weight', 'prior_floor',\n        'opp_clone_mix', 'opp_clone_eps', 'opp_net')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n"),
        ("            log(f'fowcore NOT loaded, Python search ({fastsearch.error()})')\n    # safe_v38 (task 4.55): the passed-pawn weights, before the workers fork (they inherit fowcore's copy). Any\n    # problem: one 'NOT loaded' line (the ZIP check counts it as an error) and pp_eval 0 for this game.\n    if WEIGHTS['pp_eval']:\n        problem = setup_pp() if WEIGHTS['cpp_search'] else 'cpp_search is 0'\n        if problem is None:\n            log(f'pp_eval weights loaded (pp_weights.json sha256 {PP_WEIGHTS_SHA256[:12]})')\n        else:\n            WEIGHTS['pp_eval'] = 0.0\n            log(f'pp_eval weights NOT loaded ({problem}); pp_eval=0 for this game')\n\n",
         "            log(f'fowcore NOT loaded, Python search ({fastsearch.error()})')\n\n"),
    ],
    'fastsearch.py': [
        ("LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libfowcore.so')\nVERSION = 6  # safe_v38: pp_qpromo, pp_eval (task 4.55); 4: safe_v30 kd_qr / kd_minor and fow_kd (task 4.40)\n\n",
         "LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libfowcore.so')\nVERSION = 4  # safe_v30: kd_qr / kd_minor and fow_kd (task 4.40); 3: safe_v29 leaf_vis (task 4.39)\n\n"),
        ('_tried = False\n_pp_ready = False  # safe_v38 (task 4.55): set_pp has handed fowcore the PP weights\n\n',
         '_tried = False\n\n'),
        ('        lib.fow_kd.restype = ctypes.c_double\n        # safe_v38 (task 4.55): the passed-pawn weights (pp_eval) and their test hook\n        lib.fow_set_pp.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]\n        lib.fow_set_pp.restype = ctypes.c_int\n        lib.fow_pp.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int, ctypes.c_int,\n                               ctypes.c_double, ctypes.POINTER(ctypes.c_double)]\n        lib.fow_pp.restype = ctypes.c_int\n        _lib = lib\n',
         '        lib.fow_kd.restype = ctypes.c_double\n        _lib = lib\n'),
        ('\ndef params_v6(weights, values):\n    """safe_v38 (task 4.55): params() plus indices 20-21 (WP2\'s, sent as 0), 22, pp_qpromo (quiet queen\n    promotions in fowcore\'s quiescence search), and 23, pp_eval (the multiplier of the learned passed-pawn leaf\n    term; fowcore needs the weights from set_pp first). pimc.Search has neither term, so with them the C++ and\n    Python searches differ. pp_qpromo = pp_eval = 0 gives the same values and nodes as params() (safe_v35)."""\n    return (ctypes.c_double * 24)(*params(weights, values), 0.0, 0.0, float(weights.get(\'pp_qpromo\', 0.0)),\n                                  float(weights.get(\'pp_eval\', 0.0)))\n\n\ndef set_pp(weights):\n    """safe_v38 (task 4.55): hand the 21 fitted passed-pawn weights (tools/pp_dataset.py order; bot.setup_pp reads\n    them) to fowcore (fow_set_pp). Call it once in the main process before the worker pool forks: the workers inherit\n    them. An empty list clears them. True on success."""\n    global _pp_ready\n    if not load():\n        return False\n    weights = [float(w) for w in weights]\n    array = (ctypes.c_double * max(1, len(weights)))(*(weights or [0.0]))\n    if _lib.fow_set_pp(array, len(weights)) != 0:\n        return False\n    _pp_ready = bool(weights)\n    return True\n\n\ndef pp_ready():\n    """safe_v38: True after a successful set_pp with weights (a nonzero pp_eval needs it)."""\n    return _pp_ready\n\n\nclass Expired(Exception):\n',
         '\nclass Expired(Exception):\n'),
        ("        kd = [float(weights.get('kd_qr', 0.0)), float(weights.get('kd_minor', 0.0))]\n        qpromo = float(weights.get('pp_qpromo', 0.0))  # safe_v38 (task 4.55): fowcore takes any finite value\n        pp_eval = float(weights.get('pp_eval', 0.0))  # safe_v38: [0, 2]; nonzero only after set_pp\n    except (TypeError, ValueError, OverflowError, KeyError):\n",
         "        kd = [float(weights.get('kd_qr', 0.0)), float(weights.get('kd_minor', 0.0))]\n    except (TypeError, ValueError, OverflowError, KeyError):\n"),
        ('            and all(math.isfinite(x) for x in numbers) and math.isfinite(vis) and abs(vis) <= 1.0\n            and all(math.isfinite(x) and 0.0 <= x <= 2.0 for x in kd) and math.isfinite(qpromo)\n            and math.isfinite(pp_eval) and 0.0 <= pp_eval <= 2.0 and (pp_eval == 0.0 or _pp_ready))\n\n',
         '            and all(math.isfinite(x) for x in numbers) and math.isfinite(vis) and abs(vis) <= 1.0\n            and all(math.isfinite(x) and 0.0 <= x <= 2.0 for x in kd))\n\n'),
        ('    status = _lib.fow_row(words(board), int(board.turn), ep_of(board), board.halfmove_clock,\n                          codes, len(legal), params_v6(weights, values), 24, float(deadline),\n                          results, ctypes.byref(nodes))\n',
         '    status = _lib.fow_row(words(board), int(board.turn), ep_of(board), board.halfmove_clock,\n                          codes, len(legal), params(weights, values), 20, float(deadline),\n                          results, ctypes.byref(nodes))\n'),
        ('\ndef pp(board, multiplier=1.0):\n    """safe_v38 (task 4.55) test hook: fowcore\'s (PP(white), PP(black), leaf term of the side to move =\n    clamp(multiplier x (PP(side to move) - PP(other side)), -4, 4)), with the weights from set_pp."""\n    out = (ctypes.c_double * 3)()\n    if _lib.fow_pp(words(board), int(board.turn), ep_of(board), board.halfmove_clock, float(multiplier), out) != 0:\n        raise Unsupported(\'fow_pp\')\n    return out[0], out[1], out[2]\n\n\ndef moves(board, captures_only=False):\n',
         '\ndef moves(board, captures_only=False):\n'),
    ],
    'fowcore.cpp': [
        ('// hook fow_kd (fow_version 4).\n// --- WP3 E-lite begin (header) ---\n// safe_v38 (task 4.55, WP3 E-lite): pp_qpromo, parameter index 22 (indices 20-21 belong to WP2 and are\n// accepted and ignored here): the quiescence search also tries the quiet pawn pushes that promote, as queen\n// promotions, for both sides. 0 (or a parameter array of 22 entries or fewer) = the same values and nodes\n// as safe_v35. Data hook fow_qmaterial for tools/pp_dataset.py. fow_version 6.\n// pp_eval, parameter index 23 (built after the second look at gate O1, plan Amendment 1 item 2): the leaf\n// balance of the side to move adds clamp(pp_eval x (PP(side to move) - PP(other side)), -4, 4) pawns, PP(c) =\n// the fitted weights (fow_set_pp, from pp_weights.json, once before the workers fork) . the 21 passed-pawn\n// features of tools/pp_dataset.py (its Python reference). The root reference includes the term, so only\n// changes count; terminal values stay exact. 0 (or 23 entries or fewer) = the same values and nodes as\n// safe_v35. Test hook fow_pp.\n// --- WP3 E-lite end ---\n//\n',
         '// hook fow_kd (fow_version 4).\n//\n'),
        ("\n// --- WP3 E-lite begin (quiet queen promotions) ---\n// pp_qpromo: the quiet pawn pushes of the side to move that promote, as queen promotions only, highest\n// destination square first (gen_moves' order for pawn pushes). Promotions that capture are already among\n// the quiescence captures.\nvoid add_quiet_queen_promotions(const Board& b, MoveList& out) {\n    int us = b.turn;\n    U64 pawns = b.pcs[PAWN] & b.occ[us], empty = ~occupied(b);\n    U64 targets = us == WHITE ? ((pawns & (0xFFULL << 48)) << 8) & empty : ((pawns & (0xFFULL << 8)) >> 8) & empty;\n    for (U64 t = targets; t;) {\n        int to = msb(t);\n        t ^= BB(to);\n        out.add(make_move(to + (us == BLACK ? 8 : -8), to, QUEEN));\n    }\n}\n// --- WP3 E-lite end ---\n\nbool has_move(const Board& b) {  // any pseudo-legal move (stops at the first one found)\n",
         '\nbool has_move(const Board& b) {  // any pseudo-legal move (stops at the first one found)\n'),
        ("\n// --- WP3 E-lite begin (pp_eval: the learned passed-pawn term) ---\n// safe_v38 (task 4.55): PP(c) = w . X(c), X(c) = the sum over c's counted pawns (passed: no enemy pawn on the\n// same or an adjacent file strictly ahead; relative rank 4-7) of the 21 features of tools/pp_dataset.py\n// pawn_vector (same definitions; written per pawn here, so sums differ from the reference only by rounding):\n// slot 2 x (2 x (rank - 4) + seen) gets phi and the next slot 1 - phi (seen = the opponent attacks the pawn's\n// square; phi = min(24, N + B + 2R + 4Q) / 24, both colours); 16/17 free path (no piece on the file ahead) on\n// rank 4-5 / 6-7; 18 unstoppable (free path, no opponent N/B/R/Q, d(opponent king, promotion square) -\n// [opponent to move] > 8 - rank, d = 8 without that king); 19 (1 - phi) x clamp(d(their king, promotion\n// square) - d(our king, promotion square), -4, 4), 0 when a king is missing; 20 protected by an own pawn.\n// Kings as python-chess Board.king (promoted kings do not count).\nconst int PP_FEATURES = 21;\ndouble PP_W[PP_FEATURES];\nbool pp_weights_set = false;  // fow_set_pp; a nonzero pp_eval needs it (load_params)\nbool pp_masks_ready = false;\nU64 PP_FRONT[2][64];  // the file of a pawn of colour c on the square, ranks strictly ahead\nU64 PP_ROOK_LINES[64], PP_BISHOP_LINES[64];  // empty-board rook / bishop lines through the square\ndouble PP_PHI[25];  // k / 24.0 for k = 0..24 (the same doubles as the division)\nconst U64 PP_ZONE[2] = {0x000000FFFFFFFF00ULL, 0x00FFFFFFFF000000ULL};  // relative ranks 4-7: black, white\nconst U64 PP_FILE_A = 0x0101010101010101ULL, PP_FILE_H = PP_FILE_A << 7;\n\nvoid pp_init_masks() {  // after init_tables (RAY)\n    for (int sq = 0; sq < 64; ++sq) {\n        int f = sq & 7, r = sq >> 3;\n        for (int c = BLACK; c <= WHITE; ++c) {\n            U64 front = 0;\n            int step = c == WHITE ? 1 : -1;\n            for (int rr = r + step; rr >= 0 && rr < 8; rr += step) front |= BB(rr * 8 + f);\n            PP_FRONT[c][sq] = front;\n        }\n        PP_ROOK_LINES[sq] = RAY[0][sq] | RAY[2][sq] | RAY[4][sq] | RAY[6][sq];\n        PP_BISHOP_LINES[sq] = RAY[1][sq] | RAY[3][sq] | RAY[5][sq] | RAY[7][sq];\n    }\n    for (int k = 0; k <= 24; ++k) PP_PHI[k] = k / 24.0;\n    pp_masks_ready = true;\n}\n\ninline int pp_popcount(U64 x) {  // branchless (SWAR) popcount, without a library call\n    x = x - ((x >> 1) & 0x5555555555555555ULL);\n    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);\n    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;\n    return (int)((x * 0x0101010101010101ULL) >> 56);\n}\n\ninline int pp_distance(int a, int b) {  // Chebyshev distance (python-chess square_distance)\n    int df = (a & 7) - (b & 7), dr = (a >> 3) - (b >> 3);\n    if (df < 0) df = -df;\n    if (dr < 0) dr = -dr;\n    return df > dr ? df : dr;\n}\n\n// attacked_by(b, colour, sq) (python-chess is_attacked_by), the cheap attacker kinds first; sliders are only\n// traced when one stands on a line through the square.\ninline bool pp_attacked(const Board& b, int colour, int sq, U64 occ) {\n    U64 them = b.occ[colour];\n    if ((PAWN_ATT[!colour][sq] & b.pcs[PAWN] & them) || (KNIGHT_ATT[sq] & b.pcs[KNIGHT] & them) ||\n        (KING_ATT[sq] & b.pcs[KING] & them))\n        return true;\n    U64 straight = (b.pcs[ROOK] | b.pcs[QUEEN]) & them & PP_ROOK_LINES[sq];\n    if (straight && (rook_att(sq, occ) & straight)) return true;\n    U64 diagonal = (b.pcs[BISHOP] | b.pcs[QUEEN]) & them & PP_BISHOP_LINES[sq];\n    return diagonal && (bishop_att(sq, occ) & diagonal);\n}\n\n// PP(c) over `counted` (c's counted pawns), ascending squares. Kings: -1 when missing; their_pieces: the other side\n// has a knight, bishop, rook or queen.\ninline double pp_side(const Board& b, int c, U64 counted, double phi, U64 occ, int our_king, int their_king,\n                      bool their_pieces) {\n    double total = 0.0;\n    if (!counted) return total;\n    U64 own_pawns = b.pcs[PAWN] & b.occ[c];\n    int tempo = b.turn != c ? 1 : 0;\n    for (U64 x = counted; x; x &= x - 1) {\n        int sq = lsb(x), r = sq >> 3, rank = c == WHITE ? r + 1 : 8 - r;\n        int seen = pp_attacked(b, !c, sq, occ) ? 1 : 0;\n        int slot = 2 * (2 * (rank - 4) + seen);\n        double s = PP_W[slot] * phi + PP_W[slot + 1] * (1.0 - phi);\n        bool free = (PP_FRONT[c][sq] & occ) == 0;\n        if (free) s += PP_W[rank <= 5 ? 16 : 17];\n        int promotion = (sq & 7) + (c == WHITE ? 56 : 0);\n        if (free && !their_pieces) {\n            int distance = their_king < 0 ? 8 : pp_distance(their_king, promotion);\n            if (distance - tempo > 8 - rank) s += PP_W[18];\n        }\n        if (their_king >= 0 && our_king >= 0) {\n            int d = pp_distance(their_king, promotion) - pp_distance(our_king, promotion);\n            d = d < -4 ? -4 : (d > 4 ? 4 : d);\n            s += PP_W[19] * ((1.0 - phi) * (double)d);\n        }\n        if (PAWN_ATT[!c][sq] & own_pawns) s += PP_W[20];\n        total += s;\n    }\n    return total;\n}\n\n// The pawns that count (passed, relative rank 4-7) of both colours, by front-span fills: a white pawn is not\n// passed when it stands strictly below a black pawn of its own or an adjacent file (and the mirror for black):\n// tools/pp_dataset.py is_passed, pawn by pawn (test_v38 compares the results).\ninline void pp_counted(const Board& b, U64* white, U64* black) {\n    U64 wp = b.pcs[PAWN] & b.occ[WHITE], bp = b.pcs[PAWN] & b.occ[BLACK];\n    U64 below = bp | ((bp & ~PP_FILE_A) >> 1) | ((bp & ~PP_FILE_H) << 1);\n    below >>= 8;\n    below |= below >> 8;\n    below |= below >> 16;\n    below |= below >> 32;\n    U64 above = wp | ((wp & ~PP_FILE_A) >> 1) | ((wp & ~PP_FILE_H) << 1);\n    above <<= 8;\n    above |= above << 8;\n    above |= above << 16;\n    above |= above << 32;\n    *white = wp & PP_ZONE[WHITE] & ~below;\n    *black = bp & PP_ZONE[BLACK] & ~above;\n}\n\n// (PP(white), PP(black)); both 0 when no pawn counts.\ninline void pp_both(const Board& b, double* white, double* black) {\n    *white = *black = 0.0;\n    U64 counted_white, counted_black;\n    pp_counted(b, &counted_white, &counted_black);\n    if (!(counted_white | counted_black)) return;\n    // N + B + 2R + 4Q = |N, B, R, Q| + |R, Q| + 2 |Q| (a square holds one piece type)\n    U64 pieces = b.pcs[KNIGHT] | b.pcs[BISHOP] | b.pcs[ROOK] | b.pcs[QUEEN];\n    int count = pp_popcount(pieces) + pp_popcount(b.pcs[ROOK] | b.pcs[QUEEN]) + 2 * pp_popcount(b.pcs[QUEEN]);\n    double phi = PP_PHI[std::min(24, count)];\n    U64 occ = occupied(b);\n    int king_white = king_square(b, WHITE), king_black = king_square(b, BLACK);\n    *white = pp_side(b, WHITE, counted_white, phi, occ, king_white, king_black, (pieces & b.occ[BLACK]) != 0);\n    *black = pp_side(b, BLACK, counted_black, phi, occ, king_black, king_white, (pieces & b.occ[WHITE]) != 0);\n}\n\n// The leaf term for the side to move: clamp(multiplier x (PP(side to move) - PP(other side)), -4, 4) pawns.\n// The fit's labels are material changes from the side to move's view, regressed on X(side to move) -\n// X(other side) (tools/pp_fit.py), so this is the fitted expected material gain of the side to move.\ndouble pp_term(const Board& b, double multiplier) {\n    if (!((b.pcs[PAWN] & b.occ[WHITE] & PP_ZONE[WHITE]) | (b.pcs[PAWN] & b.occ[BLACK] & PP_ZONE[BLACK])))\n        return 0.0;  // no pawn on its relative rank 4-7: every feature is 0\n    double white, black;\n    pp_both(b, &white, &black);\n    double value = multiplier * (b.turn == WHITE ? white - black : black - white);\n    return std::max(-4.0, std::min(4.0, value));\n}\n// --- WP3 E-lite end ---\n\nstruct Params {\n",
         '\nstruct Params {\n'),
        ('    double kd_qr, kd_minor;  // safe_v30 (task 4.40): pawns per hidden attacker of the root king zone\n    // --- WP3 E-lite begin (Params) ---\n    bool pp_qpromo;  // safe_v38 (task 4.55): quiet queen promotions in the quiescence search (index 22)\n    double pp_eval;  // safe_v38 (task 4.55): multiplier of the passed-pawn leaf term (index 23; 0 = off)\n    // --- WP3 E-lite end ---\n};\n',
         '    double kd_qr, kd_minor;  // safe_v30 (task 4.40): pawns per hidden attacker of the root king zone\n};\n'),
        ("        }\n        // --- WP3 E-lite begin (pp_eval in the leaf balance) ---\n        // safe_v38 (task 4.55): + the passed-pawn term of the side to move (antisymmetric in the side, apart\n        // from the tempo of feature 18). world_value's root_balance is this function, so only changes count.\n        if (P.pp_eval != 0.0) sum += pp_term(b, P.pp_eval);\n        // --- WP3 E-lite end ---\n        return sum;\n",
         '        }\n        return sum;\n'),
        ('            gen_moves(b, captures, true);\n            // --- WP3 E-lite begin (pp_qpromo in quiescence) ---\n            if (P.pp_qpromo) add_quiet_queen_promotions(b, captures);\n            // --- WP3 E-lite end ---\n            sort_moves(b, captures);\n',
         '            gen_moves(b, captures, true);\n            sort_moves(b, captures);\n'),
        ("    }\n    // --- WP3 E-lite begin (load_params) ---\n    // Indices 20-21 are WP2's (isx_ref_mode, isx_ref_balance): accepted and ignored here. Index 22:\n    // pp_qpromo (0 off, any other finite value on). Index 23: pp_eval, the multiplier of the passed-pawn\n    // term in [0, 2] (0 off); a nonzero value needs the weights from fow_set_pp.\n    p.pp_qpromo = false;\n    if (n >= 23) {\n        if (!std::isfinite(x[22])) return false;\n        p.pp_qpromo = x[22] != 0.0;\n    }\n    p.pp_eval = 0.0;\n    if (n >= 24) {\n        if (!std::isfinite(x[23]) || x[23] < 0.0 || x[23] > 2.0) return false;\n        if (x[23] != 0.0 && !pp_weights_set) return false;\n        p.pp_eval = x[23];\n    }\n    // --- WP3 E-lite end ---\n    return true;\n",
         '    }\n    return true;\n'),
        ('\n// --- WP3 E-lite begin (fow_version) ---\nint fow_version() { return 6; }  // safe_v38: pp_qpromo (index 22), pp_eval (index 23, fow_set_pp, fow_pp),\n                                 // fow_qmaterial (4: safe_v30 kd_qr / kd_minor)\n// --- WP3 E-lite end ---\n\n',
         '\nint fow_version() { return 4; }  // safe_v30: kd_qr / kd_minor, fow_kd (3: safe_v29 leaf_vis)\n\n'),
        ("// piece types 0..6, then (optional, safe_v29) leaf_vis, then (optional, safe_v30) kd_qr, kd_minor. deadline: CLOCK_MONOTONIC seconds (Python time.monotonic()), <= 0: none.\n// --- WP3 E-lite begin (fow_row parameters) ---\n// safe_v38 (task 4.55): then (optional) indices 20-21 (WP2's, ignored here), 22 pp_qpromo, 23 pp_eval (in [0, 2];\n// nonzero only after fow_set_pp).\n// --- WP3 E-lite end ---\n// Returns 0 when every value is final, 1 when the deadline passed (no value counts), -1 on\n",
         '// piece types 0..6, then (optional, safe_v29) leaf_vis, then (optional, safe_v30) kd_qr, kd_minor. deadline: CLOCK_MONOTONIC seconds (Python time.monotonic()), <= 0: none.\n// Returns 0 when every value is final, 1 when the deadline passed (no value counts), -1 on\n'),
        ('\n// --- WP3 E-lite begin (fow_qmaterial: data hook for tools/pp_dataset.py) ---\n// M_q, the material balance after pending captures are resolved, from the side to move\'s view in pawns\n// (P 1, N 3, B 3, R 5, Q 9, K 0). It runs this file\'s own quiescence search (stand pat, captures only in\n// MVV-LVA order, at most `depth` capture plies, no check evasions: q_evasions 0) on the material-only leaf\n// with rel_eval 0 and scale 64. The value is then v = tanh(M_q / 64), and M_q = 64 atanh(v). Material stays\n// below 100 pawns, so tanh stays far from 1 and atanh gives M_q back to about 1e-13 (callers round it).\n// out[0] = M_q, out[1] = the static material balance, out[2] = v; *nodes = nodes searched.\n// Returns 0; 1 when v is a terminal value (|v| = 1: a king can be taken, or a side has no move, on the\n// way; out[0] is then the static balance); 2 when the deadline passed first (CLOCK_MONOTONIC seconds,\n// <= 0: none); -1 on bad input. Callers pass halfmove 0, so the 50-move rule never gives the value 0.\nint fow_qmaterial(const uint64_t* words, int turn, int ep, int halfmove, int depth, double deadline,\n                  double* out, long long* nodes) {\n    Board b;\n    if (!load_board(b, words, turn, ep, halfmove) || depth < 0 || depth > 32) return -1;\n    Params p{};\n    p.scale = 64.0;\n    p.qdepth = depth;\n    p.miss_us_capture = p.miss_them_capture = -1.0;\n    const double material_values[7] = {0.0, 1.0, 3.0, 3.0, 5.0, 9.0, 0.0};\n    for (int t = 0; t < 7; ++t) p.value[t] = material_values[t];\n    Searcher s(p, deadline);\n    double balance = s.balance(b);\n    double v = s.quiescence(b, depth, -1.0, 1.0, 0);\n    *nodes = s.nodes;\n    out[0] = balance;\n    out[1] = balance;\n    out[2] = v;\n    if (s.expired) return 2;\n    if (std::fabs(v) >= 1.0) return 1;\n    out[0] = 64.0 * std::atanh(v);\n    return 0;\n}\n// --- WP3 E-lite end ---\n\n// --- WP3 E-lite begin (fow_set_pp, fow_pp) ---\n// fow_set_pp: the 21 PP weights (pawns per unit feature, tools/pp_dataset.py FEATURE_NAMES order; bot.py\n// reads them from pp_weights.json). Call it once in the main process before the worker pool forks: the\n// workers inherit them. n = 0 clears them (then a nonzero pp_eval is rejected again). Returns 0, or -1 on bad\n// input (n not 0 or 21, a weight not finite or above 16 in size; nothing changes then).\nint fow_set_pp(const double* w, int n) {\n    if (n == 0) {\n        pp_weights_set = false;\n        return 0;\n    }\n    if (n != PP_FEATURES || w == nullptr) return -1;\n    for (int i = 0; i < PP_FEATURES; ++i)\n        if (!std::isfinite(w[i]) || std::fabs(w[i]) > 16.0) return -1;\n    if (!tables_ready) init_tables();\n    if (!pp_masks_ready) pp_init_masks();\n    for (int i = 0; i < PP_FEATURES; ++i) PP_W[i] = w[i];\n    pp_weights_set = true;\n    return 0;\n}\n\n// fow_pp (test hook): out[0] = PP(white), out[1] = PP(black), out[2] = the leaf term of the side to move,\n// clamp(multiplier x (PP(side to move) - PP(other side)), -4, 4). Returns 0; -1 on bad input or without\n// weights.\nint fow_pp(const uint64_t* words, int turn, int ep, int halfmove, double multiplier, double* out) {\n    Board b;\n    if (!pp_weights_set || !std::isfinite(multiplier) || !load_board(b, words, turn, ep, halfmove)) return -1;\n    pp_both(b, &out[0], &out[1]);\n    out[2] = pp_term(b, multiplier);\n    return 0;\n}\n// --- WP3 E-lite end ---\n\n}  // extern "C"\n',
         '\n}  // extern "C"\n'),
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
    """fastsearch.params_v6 cut or padded to `count` entries."""
    full = list(fastsearch.params_v6(weights, bot.VALUES)) + [0.0] * 4
    return (ctypes.c_double * count)(*full[:count])


def phase_count(board):
    return (chess.popcount(board.knights) + chess.popcount(board.bishops) + 2 * chess.popcount(board.rooks)
            + 4 * chess.popcount(board.queens))


ROWS = None


def arena_rows():
    """(450 rows, endgame rows): (stack-free board, up to 16 of its pseudo-legal moves, shuffled) from the true
    boards of cached arena games (data/arena/live, every 2nd ply), where neither king is missing or capturable.
    The 450 rows: a 1-in-4 sample of all such positions; the endgame rows: every position with phase
    N + B + 2R + 4Q <= 8 at the root, at most 150."""
    global ROWS
    if ROWS is None:
        rng = random.Random(4551)
        rows, endgame = [], []
        for board in T25.replay_positions(limit_games=200, every=2):
            if pimc.Search.terminal(board) is not None:
                continue
            moves = list(board.generate_pseudo_legal_moves())
            if not moves:
                continue
            rng.shuffle(moves)
            row = (board, moves[:16])
            if phase_count(board) <= 8 and len(endgame) < 150:
                endgame.append(row)
            if len(rows) < 450 and rng.random() < 0.25:
                rows.append(row)
            if len(rows) >= 450 and len(endgame) >= 150:
                break
        ROWS = (rows, endgame)
    return ROWS


# ------------------------------------------------------------------------------------------------------------
# Python reference of pp_qpromo

def quiet_queen_promotions(board):
    """The quiet pawn pushes of the side to move that promote, as queen promotions, highest destination first."""
    pawns = board.pawns & board.occupied_co[board.turn]
    if board.turn == chess.WHITE:
        targets = ((pawns & chess.BB_RANK_7) << 8) & ~board.occupied & chess.BB_ALL
        return [chess.Move(to - 8, to, chess.QUEEN) for to in chess.scan_reversed(targets)]
    targets = ((pawns & chess.BB_RANK_2) >> 8) & ~board.occupied
    return [chess.Move(to + 8, to, chess.QUEEN) for to in chess.scan_reversed(targets)]


class QpromoMixin:
    """The quiescence 'captures' also hold the quiet queen promotions, appended after the captures and sorted
    by capture_order (Python's sort is stable, as fowcore's insertion sort)."""

    def sorted_captures(self, board):
        moves = list(super().sorted_captures(board)) + quiet_queen_promotions(board)
        return tuple(sorted(moves, key=lambda move: self.capture_order(board, move), reverse=True))


class QpromoSearch(QpromoMixin, pimc.Search):
    pass


class QpromoReference(QpromoMixin, T25.Reference):
    pass


def py_qpromo_row(world, moves, w):
    return QpromoSearch(time.monotonic() + FAR, dict(w, cpp_search=0), bot.VALUES).world_row(world, moves)


def runner_sides(board):
    """(the side to move has a pawn on its 6th or 7th rank, the other side has one)."""
    white = bool(board.pawns & board.occupied_co[chess.WHITE] & (chess.BB_RANK_6 | chess.BB_RANK_7))
    black = bool(board.pawns & board.occupied_co[chess.BLACK] & (chess.BB_RANK_3 | chess.BB_RANK_2))
    return (white, black) if board.turn == chess.WHITE else (black, white)


def runner_roots(step=1):
    """Searched roots (no king missing or capturable) where some pawn stands on its 6th or 7th rank."""
    return [board for board in T25.live_roots(step=step) if any(runner_sides(board))]


# ------------------------------------------------------------------------------------------------------------
# pp_eval: the Python reference (tools/pp_dataset.py), a mirror of fowcore's order of operations, boards

_REFERENCE = None


def reference():
    """tools/pp_dataset.py, the Python reference of the PP features (imported once)."""
    global _REFERENCE
    if _REFERENCE is None:
        sys.path.insert(0, str(TOOLS))
        try:
            import pp_dataset
        finally:
            sys.path.remove(str(TOOLS))
        _REFERENCE = pp_dataset
    return _REFERENCE


_PP_WEIGHTS = None


def pp_weights():
    """pp_weights.json's 21 weights (read once)."""
    global _PP_WEIGHTS
    if _PP_WEIGHTS is None:
        _PP_WEIGHTS = json.loads((HERE / 'pp_weights.json').read_text())['weights']
    return list(_PP_WEIGHTS)


def ensure_pp():
    """The PP weights in fowcore (bot.setup_pp, as the bot's main() does before the pool forks)."""
    require_library()
    if not fastsearch.pp_ready():
        problem = bot.setup_pp()
        if problem is not None:
            raise AssertionError(f'setup_pp: {problem}')
    return pp_weights()


def pp_side_cpp_order(board, colour, w, phi):
    """fowcore's pp_side, operation by operation (the same doubles as the C++ code)."""
    R = reference()
    total = 0.0
    own = board.pieces_mask(chess.PAWN, colour)
    their_king, our_king = board.king(not colour), board.king(colour)
    their_pieces = bool(board.occupied_co[not colour] & (board.knights | board.bishops | board.rooks | board.queens))
    tempo = 1 if board.turn != colour else 0
    for square in chess.scan_forward(own):
        rank = R.relative_rank(square, colour)
        if rank < 4 or not R.is_passed(board, square, colour):
            continue
        seen = 1 if board.is_attacked_by(not colour, square) else 0
        slot = 2 * (2 * (rank - 4) + seen)
        s = w[slot] * phi + w[slot + 1] * (1.0 - phi)
        free = R.free_path(board, square, colour)
        if free:
            s += w[16 if rank <= 5 else 17]
        promotion = chess.square(chess.square_file(square), 7 if colour == chess.WHITE else 0)
        if free and not their_pieces:
            distance = 8 if their_king is None else chess.square_distance(their_king, promotion)
            if distance - tempo > 8 - rank:
                s += w[18]
        if their_king is not None and our_king is not None:
            d = chess.square_distance(their_king, promotion) - chess.square_distance(our_king, promotion)
            s += w[19] * ((1.0 - phi) * float(max(-4, min(4, d))))
        if chess.BB_PAWN_ATTACKS[not colour][square] & own:
            s += w[20]
        total += s
    return total


def pp_term_cpp_order(board, w, multiplier=1.0):
    """fowcore's pp_term (C++ order of operations): clamp(multiplier x (PP(side to move) - PP(other)), -4, 4)."""
    phi = reference().phase(board)
    white = pp_side_cpp_order(board, chess.WHITE, w, phi)
    black = pp_side_cpp_order(board, chess.BLACK, w, phi)
    value = multiplier * (white - black if board.turn == chess.WHITE else black - white)
    return max(-4.0, min(4.0, value))


def counted(board):
    """Number of pawns of both colours that count (passed, relative rank 4-7), by the reference."""
    R = reference()
    return sum(R.side_features(board, colour)[1] for colour in (chess.WHITE, chess.BLACK))


def synthetic_boards(seed, count):
    """Random positions with pawns on ranks 2-7 (both colours), 0-6 other pieces a side, either side to move;
    a king is missing in about 5% (per colour) and a piece is flagged as promoted in about 3%."""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        board = chess.Board(None)
        board.turn = rng.random() < 0.5
        free = list(range(64))
        rng.shuffle(free)

        def take(allowed):
            for i, square in enumerate(free):
                if allowed(square):
                    return free.pop(i)
            return None

        for colour in (chess.WHITE, chess.BLACK):
            if rng.random() < 0.95:
                board.set_piece_at(take(lambda s: True), chess.Piece(chess.KING, colour))
            for _ in range(rng.randint(0, 6)):
                board.set_piece_at(take(lambda s: 8 <= s < 56), chess.Piece(chess.PAWN, colour))
            for _ in range(rng.choice((0, 0, 1, 1, 2, 3, 4, 6))):
                piece = rng.choice((chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
                board.set_piece_at(take(lambda s: True), chess.Piece(piece, colour))
        if rng.random() < 0.03 and board.occupied:
            board.promoted |= chess.BB_SQUARES[rng.choice(list(chess.scan_forward(board.occupied)))]
        out.append(board)
    return out


PP_BOARDS = None


def pp_boards():
    """(boards with a counted pawn, boards without one): arena true boards (data/arena/live, every 3rd ply of up to
    400 games, at most 1,400 with a counted pawn) and synthetic boards, at least 2,000 with a counted pawn."""
    global PP_BOARDS
    if PP_BOARDS is None:
        with_pawn, without = [], []
        for board in T25.replay_positions(limit_games=400, every=3):
            if counted(board):
                if len(with_pawn) < 1400:
                    with_pawn.append(board)
            elif len(without) < 300:
                without.append(board)
        for board in synthetic_boards(4556, 1500):
            (with_pawn if counted(board) else without).append(board)
        PP_BOARDS = (with_pawn, without)
    return PP_BOARDS


def dataset_boards(games=120):
    """Boards as tools/pp_dataset.py builds its rows (replay board strings, side to move by ply parity, en passant
    from the frame's double push, no castling rights), every 2nd ply from ply 30, with a counted pawn."""
    R = reference()
    out = []
    for path in sorted(LIVE.glob('game_*.json'))[:games]:
        try:
            frames = json.loads(path.read_text())['frames']
        except (OSError, ValueError, KeyError):
            continue
        for t in range(30, len(frames) - 1, 2):
            text = frames[t].get('board')
            if not isinstance(text, str) or len(text) != 64 or not R.has_candidate(text):
                continue
            types, white, black = R.bitboards(text)
            board = R.make_board(types, white, black, t % 2 == 0, R.ep_square(frames, t, text))
            if counted(board):
                out.append(board)
    return out


class PPMixin:
    """pimc.Search whose balance adds fowcore's passed-pawn term (C++ order) when pp_eval is not 0; world_value's
    root balance uses the same function, as fowcore's root_balance = leaf_balance(root)."""

    def balance(self, board):
        total = super().balance(board)
        multiplier = float(self.weights.get('pp_eval', 0.0))
        if multiplier:
            total = total + pp_term_cpp_order(board, pp_weights(), multiplier)
        return total


class PPSearch(PPMixin, pimc.Search):
    pass


class PPQpromoSearch(PPMixin, QpromoMixin, pimc.Search):
    pass


class PPReference(PPMixin, T25.Reference):
    pass


class PPQpromoReference(PPMixin, QpromoMixin, T25.Reference):
    pass


def py_pp_row(world, moves, w):
    cls = PPQpromoSearch if w.get('pp_qpromo') else PPSearch
    return cls(time.monotonic() + FAR, dict(w, cpp_search=0), bot.VALUES).world_row(world, moves)


def pp_roots(step=1):
    """Searched roots (no king missing or capturable) where some pawn counts."""
    return [board for board in T25.live_roots(step=step) if counted(board)]


def mirrored_moves(moves):
    return [chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square), m.promotion)
            for m in moves]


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
        """Every fowcore.cpp change lies inside a '// --- WP3 E-lite begin/end ---' block (for the merge)."""
        text = (HERE / 'fowcore.cpp').read_text(encoding='utf-8')
        begin, end = '// --- WP3 E-lite begin', '// --- WP3 E-lite end ---'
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

    def test_readme_keeps_base(self):
        ours = (HERE / 'README.md').read_text(encoding='utf-8')
        theirs = (BASE / 'README.md').read_text(encoding='utf-8')
        self.assertTrue(ours.startswith('# safe_v38: safe_v35 + E-lite pawn-race terms (task 4.55), flags '
                                        'pp_eval=0 pp_qpromo=0 by default\n'))
        self.assertTrue(ours.endswith('\n\n' + theirs))

    def test_build_sh_unchanged_lf(self):
        self.assertNotIn(b'\r\n', (HERE / 'build.sh').read_bytes())
        self.assertNotIn(b'\r\n', (HERE / 'run.sh').read_bytes())

    def test_older_tests_change_only_the_documented_lines(self):
        for path in sorted(BASE.glob('test_*.py')):
            theirs = path.read_text(encoding='utf-8')
            self.assertNotIn('[safe_v38]', theirs, path.name)
            for (old, new), count in zip(TAILS, TAIL_COUNTS.get(path.name, (0, 0))):
                self.assertEqual(theirs.count(old), count, (path.name, old))
                theirs = theirs.replace(old, new)
            for cls in SKIPPED.get(path.name, ()):  # line start only (a class name can occur inside a string)
                self.assertEqual(theirs.count('\n' + cls + '\n'), 1)
                theirs = theirs.replace('\n' + cls + '\n', '\n' + SKIP + '\n' + cls + '\n')
            ours = (HERE / path.name).read_text(encoding='utf-8')
            self.assertEqual(ours.replace('[safe_v38]', '[safe_v35]'), theirs, path.name)


class WeightsTests(unittest.TestCase):
    def test_weights(self):
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); import bot; '
                'print(json.dumps(bot.WEIGHTS))')
        ours = json.loads(subprocess.run([sys.executable, '-c', code, str(HERE)], capture_output=True,
                                         text=True, check=True, cwd=HERE).stdout)
        theirs = json.loads(subprocess.run([sys.executable, '-c', code, str(BASE)], capture_output=True,
                                           text=True, check=True, cwd=BASE).stdout)
        self.assertEqual(ours.pop('pp_qpromo'), 0.0)
        self.assertEqual(ours.pop('pp_eval'), 0.0)
        self.assertEqual(ours, theirs)


class FlagsOffTests(unittest.TestCase):
    def test_versions(self):
        require_library()
        self.assertEqual(fastsearch.VERSION, 6)
        self.assertEqual(fastsearch._lib.fow_version(), 6)
        self.assertEqual(base_library().fow_version(), 4)

    def test_vector(self):
        w = dict(bot.WEIGHTS, pp_qpromo=1.0, pp_eval=0.5)
        self.assertEqual(list(fastsearch.params_v6(w, bot.VALUES)),
                         list(fastsearch.params(w, bot.VALUES)) + [0.0, 0.0, 1.0, 0.5])
        self.assertEqual(len(fastsearch.params(w, bot.VALUES)), 20)

    def test_450_rows_equal_safe_v35(self):
        ensure_pp()  # the weights are set: with pp_eval 0 they must not matter
        lib = base_library()
        rows, _ = arena_rows()
        self.assertEqual(len(rows), 450)
        w = dict(bot.WEIGHTS)  # cpp_extra 2, fog_checks 1, q_evasions 2, pimc_depth 4, rel_eval 1
        theirs_params = fastsearch.params(w, bot.VALUES)
        nodes = 0
        for board, moves in rows:
            theirs = raw_row(lib, board, moves, theirs_params, 20)
            self.assertEqual(theirs[0], 0)
            for count in (24, 23, 20, 22):
                self.assertEqual(raw_row(fastsearch._lib, board, moves, vector(w, count), count), theirs,
                                 (board.fen(), count))
            self.assertEqual(fastsearch.row(board, moves, w, bot.VALUES, 0.0), (theirs[1], theirs[2]))
            nodes += theirs[2]
        self.assertGreater(nodes, 450 * 100)

    def test_weights_cleared_equal_safe_v35(self):
        ensure_pp()
        lib = base_library()
        rows, _ = arena_rows()
        w = dict(bot.WEIGHTS)
        try:
            self.assertTrue(fastsearch.set_pp([]))
            self.assertFalse(fastsearch.pp_ready())
            for board, moves in rows[::5]:
                self.assertEqual(raw_row(fastsearch._lib, board, moves, vector(w, 24), 24),
                                 raw_row(lib, board, moves, fastsearch.params(w, bot.VALUES), 20), board.fen())
        finally:
            ensure_pp()

    def test_other_settings_equal_safe_v35(self):
        ensure_pp()
        lib = base_library()
        rows, _ = arena_rows()
        for extra, fog, evasions in ((0, 1, 2), (1, 0, 0), (2, 1, 0)):
            w = dict(bot.WEIGHTS, cpp_extra=extra, fog_checks=fog, q_evasions=evasions)
            for board, moves in rows[::15]:
                self.assertEqual(raw_row(fastsearch._lib, board, moves, vector(w, 24), 24),
                                 raw_row(lib, board, moves, fastsearch.params(w, bot.VALUES), 20),
                                 (board.fen(), extra, fog, evasions))


class QpromoTests(unittest.TestCase):
    def test_cpp_extra_0_equals_python_reference(self):
        require_library()
        rng = random.Random(4552)
        compared = differ = 0
        changed = {'root side': 0, 'other side': 0}  # values changed where only that side has a runner
        roots = runner_roots()
        self.assertGreater(len(roots), 150)
        for i, variant in enumerate(T25.ValueTests.VARIANTS):
            w = T25.weights(cpp_extra=0, pp_qpromo=1.0, **variant)
            for board in roots[i::len(T25.ValueTests.VARIANTS)]:
                moves = T25.sample_moves(board, rng, 4)
                got = T25.cpp_row(board, moves, w)
                self.assertEqual(got, py_qpromo_row(board, moves, w), (variant, board.fen()))
                plain = T25.cpp_row(board, moves, dict(w, pp_qpromo=0.0))
                self.assertEqual(plain, T25.py_row(board, moves, w), (variant, board.fen()))
                n = sum(got[m] != plain[m] for m in moves)
                differ += n
                compared += len(moves)
                ours, theirs = runner_sides(board)
                if ours != theirs:
                    changed['root side' if ours else 'other side'] += n
        print(f'\n[test_v38] pp_qpromo changed {differ} of {compared} values (only the root side has a runner: '
              f'{changed["root side"]}; only the other side: {changed["other side"]})', file=sys.stderr)
        self.assertGreater(compared, 700)
        self.assertGreater(differ, 50)
        self.assertGreater(changed['root side'], 5)
        self.assertGreater(changed['other side'], 0)

    def test_extra_plies_equal_reference(self):
        require_library()
        roots = runner_roots(step=3)
        rng = random.Random(4553)
        compared = differ = 0
        for extra, chosen, each in ((1, roots[::4][:40], 2), (2, [b for b in roots if chess.popcount(b.occupied) <= 12][:12], 2)):
            w = T25.weights(cpp_extra=extra, pp_qpromo=1.0)
            for board in chosen:
                moves = T25.sample_moves(board, rng, each)
                reference = QpromoReference(extra, time.monotonic() + FAR, dict(w, cpp_search=0), bot.VALUES)
                expected = {m: reference.world_value(board.copy(stack=False), m) for m in moves}
                got = T25.cpp_row(board, moves, w)
                plain = T25.cpp_row(board, moves, dict(w, pp_qpromo=0.0))
                for move in moves:
                    self.assertAlmostEqual(got[move], expected[move], places=12, msg=(extra, board.fen(), move.uci()))
                differ += sum(abs(got[m] - plain[m]) > 1e-12 for m in moves)
                compared += len(moves)
        self.assertGreater(compared, 80)
        self.assertGreater(differ, 3)

    def test_mirrored_positions(self):
        """Colours swapped (python-chess mirror: board flipped, colours, turn and castling rights swapped):
        the same values, so White's and Black's runners are treated alike."""
        require_library()
        rng = random.Random(4554)
        compared = 0
        for extra in (0, 1):
            w = T25.weights(cpp_extra=extra, pp_qpromo=1.0)
            for board in runner_roots(step=2)[:60 if extra == 0 else 25]:
                moves = [m for m in T25.sample_moves(board, rng, 3) if board.is_pseudo_legal(m)]
                mirror = board.mirror()
                flipped = mirrored_moves(moves)
                ours = T25.cpp_row(board, moves, w)
                theirs = T25.cpp_row(mirror, flipped, w)
                for m, f in zip(moves, flipped):
                    self.assertAlmostEqual(ours[m], theirs[f], places=12, msg=(extra, board.fen(), m.uci()))
                compared += len(moves)
        self.assertGreater(compared, 150)

    def test_hand_positions(self):
        """White pawn a7, kings far away, cpp_extra 0: after an idle king move and any reply, the capture search
        finds a8=Q (+8 pawns: 0.9 tanh(8/4)) only with pp_qpromo; the same for the mirrored Black runner on a2."""
        require_library()
        for fen, idle in (('7k/P7/8/8/8/8/8/K7 w - - 0 1', 'a1b1'), ('k7/8/8/8/8/8/p7/7K b - - 0 1', 'a8b8')):
            board = FowBoard(fen)
            move = chess.Move.from_uci(idle)
            for fog in (0, 1):
                w = T25.weights(cpp_extra=0, fog_checks=fog)
                on = T25.cpp_row(board, [move], dict(w, pp_qpromo=1.0))[move]
                off = T25.cpp_row(board, [move], dict(w, pp_qpromo=0.0))[move]
                self.assertEqual(off, 0.0)
                self.assertAlmostEqual(on, 0.9 * math.tanh(8 / 4), places=12)
                self.assertEqual(on, py_qpromo_row(board, [move], w)[move])

    def test_pool_passes_the_flag(self):
        require_library()
        board = FowBoard('7k/P7/8/8/8/8/8/K7 w - - 0 1')
        moves = list(board.generate_pseudo_legal_moves())
        w = dict(bot.WEIGHTS, cpp_extra=0, fog_checks=0, pp_qpromo=1.0)
        pool = workers.Pool(1)
        try:
            rows, _ = pool.rows([board], moves, time.monotonic() + 30, w, bot.VALUES)
            plain, _ = pool.rows([board], moves, time.monotonic() + 30, dict(w, pp_qpromo=0.0), bot.VALUES)
        finally:
            pool.close()
        self.assertEqual(rows[0], fastsearch.row(board, moves, w, bot.VALUES, 0.0)[0])
        self.assertEqual(plain[0], fastsearch.row(board, moves, dict(w, pp_qpromo=0.0), bot.VALUES, 0.0)[0])
        self.assertNotEqual(rows[0], plain[0])

    def test_bad_parameters(self):
        require_library()
        board = FowBoard()
        moves = list(board.generate_pseudo_legal_moves())[:3]
        w = dict(bot.WEIGHTS)
        bad_qpromo = vector(w, 23)
        bad_qpromo[22] = float('nan')
        self.assertEqual(raw_row(fastsearch._lib, board, moves, bad_qpromo, 23)[0], -1)
        ignored = vector(w, 23)
        ignored[20], ignored[21] = 1.0, -7.5  # WP2's indices: ignored here
        self.assertEqual(raw_row(fastsearch._lib, board, moves, ignored, 23),
                         raw_row(fastsearch._lib, board, moves, vector(w, 23), 23))
        self.assertFalse(fastsearch.supported(dict(w, pp_qpromo=float('nan')), bot.VALUES))
        self.assertTrue(fastsearch.supported(dict(w, pp_qpromo=1.0), bot.VALUES))


class PPTermTests(unittest.TestCase):
    """Gate O2 (exactness) of pp_eval: fowcore's term against tools/pp_dataset.py's Python reference."""

    def test_reference_2000_boards(self):
        w = ensure_pp()
        R = reference()
        with_pawn, without = pp_boards()
        self.assertGreaterEqual(len(with_pawn), 2000)
        self.assertGreater(len(without), 200)
        worst = 0.0
        nonzero = clamped = 0
        for board in with_pawn:
            white, black, term = fastsearch.pp(board)
            expected = (R.pp_side(board, chess.WHITE, w), R.pp_side(board, chess.BLACK, w), R.pp_term(board, w))
            for got, want in zip((white, black, term), expected):
                worst = max(worst, abs(got - want))
                self.assertLessEqual(abs(got - want), 1e-9, board.fen())
            self.assertEqual(term, pp_term_cpp_order(board, w), board.fen())  # the C++ order: the same doubles
            nonzero += term != 0.0
            clamped += abs(term) == 4.0
        for board in without:
            self.assertEqual(fastsearch.pp(board), (0.0, 0.0, 0.0), board.fen())
            self.assertEqual(R.pp_term(board, w), 0.0)
        print(f'\n[test_v38] fow_pp = the Python reference on {len(with_pawn)} boards with a counted pawn (max |d| '
              f'{worst:.2e}; term nonzero on {nonzero}, clamped on {clamped}) and 0 on {len(without)} without',
              file=sys.stderr)
        self.assertGreater(nonzero, 1800)
        self.assertGreater(clamped, 10)

    def test_multiplier(self):
        w = ensure_pp()
        R = reference()
        with_pawn, _ = pp_boards()
        for board in with_pawn[::10]:
            for multiplier in (0.5, 2.0):
                term = fastsearch.pp(board, multiplier)[2]
                self.assertLessEqual(abs(term - R.pp_term(board, w, multiplier)), 1e-9, (board.fen(), multiplier))
                self.assertEqual(term, pp_term_cpp_order(board, w, multiplier))

    def test_colour_swap_flips_the_sign(self):
        """python-chess mirror (board flipped vertically, colours and the side to move swapped): PP(white) and
        PP(black) trade places, so PP(white) - PP(black) flips its sign, and the side to move's term is unchanged."""
        ensure_pp()
        with_pawn, _ = pp_boards()
        flipped = 0
        for board in with_pawn:
            white, black, term = fastsearch.pp(board)
            m_white, m_black, m_term = fastsearch.pp(board.mirror())
            self.assertLessEqual(abs(m_white - black), 1e-9, board.fen())
            self.assertLessEqual(abs(m_black - white), 1e-9, board.fen())
            self.assertLessEqual(abs((m_white - m_black) + (white - black)), 1e-9, board.fen())
            self.assertLessEqual(abs(m_term - term), 1e-9, board.fen())
            flipped += abs(white - black) > 1e-6
        self.assertGreater(flipped, 1800)

    def test_fit_design_convention(self):
        """tools/pp_fit.py regresses the side to move's material change on F = X(side to move) - X(other side), so
        the fitted gain of the side to move is w . F: fowcore's term on boards built as the dataset builds them is
        clamp(w . F, -4, 4). A hidden White runner on a7 (kings far away): + for White to move, - for Black to move."""
        w = ensure_pp()
        R = reference()
        boards = dataset_boards()
        self.assertGreater(len(boards), 500)
        for board in boards:
            xs, _ = R.side_features(board, board.turn)
            xo, _ = R.side_features(board, not board.turn)
            fitted = sum(wj * (a - b) for wj, a, b in zip(w, xs, xo))
            self.assertLessEqual(abs(fastsearch.pp(board)[2] - max(-4.0, min(4.0, fitted))), 1e-9, board.fen())
        white_to_move = fastsearch.pp(chess.Board('7k/P7/8/8/8/8/8/K7 w - - 0 1'))[2]
        black_to_move = fastsearch.pp(chess.Board('7k/P7/8/8/8/8/8/K7 b - - 0 1'))[2]
        self.assertGreater(white_to_move, 2.0)
        self.assertLess(black_to_move, -2.0)
        for name in ('r7_hidden_eg', 'free_r67', 'unstoppable', 'kdist_eg'):  # a runner is worth something to its owner
            self.assertGreater(w[R.FEATURE_NAMES.index(name)], 0.0, name)

    def test_clamp(self):
        ensure_pp()
        for fen, value in (('7k/PPP5/8/8/8/8/8/K7 w - - 0 1', 4.0), ('7k/PPP5/8/8/8/8/8/K7 b - - 0 1', -4.0),
                           ('k7/8/8/8/8/8/5ppp/K7 b - - 0 1', 4.0), ('k7/8/8/8/8/8/5ppp/K7 w - - 0 1', -4.0)):
            board = chess.Board(fen)
            for multiplier in (0.5, 1.0, 2.0):
                self.assertEqual(fastsearch.pp(board, multiplier)[2], value, (fen, multiplier))
            self.assertGreater(max(fastsearch.pp(board)[:2]), 8.0)

    def test_dropped_weights(self):
        """The second look dropped the hidden x middlegame group: a hidden passer in a full middlegame (phi = 1)
        gets nothing from its rank slot."""
        w = ensure_pp()
        R = reference()
        for name in HIDDEN_MG:
            self.assertEqual(w[R.FEATURE_NAMES.index(name)], 0.0)
        self.assertEqual(sum(1 for x in w if x == 0.0), 4)

    def test_set_pp_validation(self):
        w = ensure_pp()
        lib = fastsearch._lib
        try:
            for bad in (w[:20], w + [0.0], [float('nan')] + w[1:], [17.0] + w[1:], [-16.5] + w[1:]):
                array = (ctypes.c_double * len(bad))(*bad)
                self.assertEqual(lib.fow_set_pp(array, len(bad)), -1)
            self.assertEqual(fastsearch.pp(chess.Board('7k/P7/8/8/8/8/8/K7 w - - 0 1'))[2], 4.0)  # unchanged
            self.assertTrue(fastsearch.set_pp([]))
            self.assertFalse(fastsearch.pp_ready())
            with self.assertRaises(fastsearch.Unsupported):
                fastsearch.pp(chess.Board('7k/P7/8/8/8/8/8/K7 w - - 0 1'))
            with self.assertRaises(fastsearch.Unsupported):  # NaN multiplier
                ensure_pp()
                fastsearch.pp(chess.Board(), float('nan'))
        finally:
            ensure_pp()
        self.assertTrue(fastsearch.pp_ready())


class PPSearchTests(unittest.TestCase):
    """pp_eval inside the world search."""

    def test_cpp_extra_0_equals_python_reference(self):
        ensure_pp()
        rng = random.Random(4557)
        compared = differ = 0
        roots = pp_roots()
        self.assertGreater(len(roots), 300)
        for i, variant in enumerate(T25.ValueTests.VARIANTS):
            for k, board in enumerate(roots[i::len(T25.ValueTests.VARIANTS)]):
                w = T25.weights(cpp_extra=0, pp_eval=1.0, pp_qpromo=float(k % 2), **variant)
                moves = T25.sample_moves(board, rng, 4)
                got = T25.cpp_row(board, moves, w)
                self.assertEqual(got, py_pp_row(board, moves, w), (variant, board.fen()))
                plain = T25.cpp_row(board, moves, dict(w, pp_eval=0.0))
                differ += sum(got[m] != plain[m] for m in moves)
                compared += len(moves)
        print(f'\n[test_v38] pp_eval changed {differ} of {compared} values at cpp_extra 0 (roots with a counted pawn)',
              file=sys.stderr)
        self.assertGreater(compared, 1500)
        self.assertGreater(differ, compared // 4)

    def test_extra_plies_equal_reference(self):
        ensure_pp()
        roots = pp_roots(step=3)
        rng = random.Random(4558)
        compared = 0
        small = [b for b in roots if chess.popcount(b.occupied) <= 12]
        for extra, chosen, each in ((1, roots[::6][:40], 2), (2, small[::3][:12], 2)):
            for k, board in enumerate(chosen):
                w = T25.weights(cpp_extra=extra, pp_eval=1.0, pp_qpromo=float(k % 2))
                cls = PPQpromoReference if k % 2 else PPReference
                moves = T25.sample_moves(board, rng, each)
                reference_search = cls(extra, time.monotonic() + FAR, dict(w, cpp_search=0), bot.VALUES)
                expected = {m: reference_search.world_value(board.copy(stack=False), m) for m in moves}
                got = T25.cpp_row(board, moves, w)
                for move in moves:
                    self.assertAlmostEqual(got[move], expected[move], places=12, msg=(extra, board.fen(), move.uci()))
                compared += len(moves)
        self.assertGreater(compared, 100)

    def test_mirrored_positions(self):
        ensure_pp()
        rng = random.Random(4559)
        compared = 0
        for extra in (0, 1):
            w = T25.weights(cpp_extra=extra, pp_eval=1.0, pp_qpromo=1.0)
            for board in pp_roots(step=2)[:80 if extra == 0 else 25]:
                moves = [m for m in T25.sample_moves(board, rng, 3) if board.is_pseudo_legal(m)]
                flipped = mirrored_moves(moves)
                ours = T25.cpp_row(board, moves, w)
                theirs = T25.cpp_row(board.mirror(), flipped, w)
                for m, f in zip(moves, flipped):
                    self.assertAlmostEqual(ours[m], theirs[f], places=12, msg=(extra, board.fen(), m.uci()))
                compared += len(moves)
        self.assertGreater(compared, 200)

    def test_only_changes_count(self):
        """White pawn a7, kings far away, cpp_extra 0, rel_eval 1. The term is 4 (clamped) at the root and at every
        leaf after an idle king move and any reply: the value is 0 (the root reference includes the term). With
        pp_qpromo the capture search finds a8=Q: +8 pawns, minus the runner's 4 that the root already counted ->
        0.9 tanh((8 - 4) / 4). Without rel_eval the leaf is absolute: tanh((1 + 4) / 4) (a pawn up, plus the term).
        The same for the mirrored Black runner on a2."""
        ensure_pp()
        for fen, idle in (('7k/P7/8/8/8/8/8/K7 w - - 0 1', 'a1b1'), ('k7/8/8/8/8/8/p7/7K b - - 0 1', 'a8b8')):
            board = FowBoard(fen)
            move = chess.Move.from_uci(idle)
            self.assertEqual(abs(fastsearch.pp(board)[2]), 4.0)
            for fog in (0, 1):
                w = T25.weights(cpp_extra=0, fog_checks=fog, pp_eval=1.0)
                self.assertEqual(T25.cpp_row(board, [move], dict(w, pp_qpromo=0.0))[move], 0.0)
                both = T25.cpp_row(board, [move], dict(w, pp_qpromo=1.0))[move]
                self.assertAlmostEqual(both, 0.9 * math.tanh(1.0), places=12)
                self.assertEqual(both, py_pp_row(board, [move], dict(w, pp_qpromo=1.0))[move])
                absolute = T25.cpp_row(board, [move], dict(w, pp_qpromo=0.0, rel_eval=0))[move]  # a pawn up, + 4
                self.assertAlmostEqual(absolute, math.tanh(5.0 / bot.WEIGHTS['pimc_scale']), places=12)

    def test_terminals_stay_exact(self):
        """A king capture is worth 1 and a move that lets our king be taken -1, whatever the passed pawns."""
        ensure_pp()
        w = T25.weights(cpp_extra=2, pp_eval=1.0, pp_qpromo=1.0)
        board = FowBoard('3k4/P7/8/8/8/8/1p6/K2Q4 w - - 0 1')
        self.assertNotEqual(fastsearch.pp(board)[2], 0.0)
        take = chess.Move.from_uci('d1d8')
        self.assertEqual(T25.cpp_row(board, [take], w)[take], 1.0)
        board = FowBoard('k6q/P7/8/8/8/8/6p1/1K6 w - - 0 1')
        self.assertNotEqual(fastsearch.pp(board)[2], 0.0)
        hang = chess.Move.from_uci('b1b2')  # onto the queen's diagonal
        self.assertEqual(T25.cpp_row(board, [hang], w)[hang], -1.0)

    def test_pool_passes_pp(self):
        """The workers fork after set_pp (as in bot.main) and search with the weights."""
        ensure_pp()
        board = FowBoard('6k1/8/1P6/8/8/2p5/8/5K2 w - - 0 1')
        moves = list(board.generate_pseudo_legal_moves())
        w = dict(bot.WEIGHTS, pp_eval=1.0, pp_qpromo=1.0)
        pool = workers.Pool(1)
        try:
            rows, _ = pool.rows([board], moves, time.monotonic() + 60, w, bot.VALUES)
            plain, _ = pool.rows([board], moves, time.monotonic() + 60, dict(w, pp_eval=0.0), bot.VALUES)
        finally:
            pool.close()
        self.assertEqual(rows[0], fastsearch.row(board, moves, w, bot.VALUES, 0.0)[0])
        self.assertEqual(plain[0], fastsearch.row(board, moves, dict(w, pp_eval=0.0), bot.VALUES, 0.0)[0])
        self.assertNotEqual(rows[0], plain[0])

    def test_bad_parameters(self):
        ensure_pp()
        board = FowBoard('6k1/8/1P6/8/8/2p5/8/5K2 w - - 0 1')
        moves = list(board.generate_pseudo_legal_moves())[:3]
        w = dict(bot.WEIGHTS)
        params = vector(w, 24)
        for value, status in ((float('nan'), -1), (-0.5, -1), (2.5, -1), (float('inf'), -1), (1.0, 0), (2.0, 0),
                              (0.0, 0)):
            params[23] = value
            self.assertEqual(raw_row(fastsearch._lib, board, moves, params, 24)[0], status, value)
        self.assertTrue(fastsearch.supported(dict(w, pp_eval=1.0), bot.VALUES))
        self.assertFalse(fastsearch.supported(dict(w, pp_eval=3.0), bot.VALUES))
        self.assertFalse(fastsearch.supported(dict(w, pp_eval=float('nan')), bot.VALUES))
        try:
            self.assertTrue(fastsearch.set_pp([]))
            params[23] = 1.0
            self.assertEqual(raw_row(fastsearch._lib, board, moves, params, 24)[0], -1)  # no weights
            self.assertFalse(fastsearch.supported(dict(w, pp_eval=1.0), bot.VALUES))
            self.assertTrue(fastsearch.supported(dict(w, pp_eval=0.0), bot.VALUES))
        finally:
            ensure_pp()


class SpeedTests(unittest.TestCase):
    """Gate O2 (speed): row cost over safe_v35's library, minimum of 3 interleaved timings per row. Run on an idle
    machine (the task runs it under the heavy-job lock)."""

    def ratio(self, rows, w):
        lib = base_library()
        ours_params, theirs_params = vector(w, 24), fastsearch.params(w, bot.VALUES)
        ours_total = theirs_total = 0.0
        ours_nodes = theirs_nodes = 0
        for board, moves in rows:
            best = [math.inf, math.inf]
            for repeat in range(3):
                for k, (library, params, count) in enumerate(((fastsearch._lib, ours_params, 24),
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
        return ours_total / theirs_total, ours_nodes / theirs_nodes, ours_total, theirs_total

    def test_row_cost(self):
        ensure_pp()
        rows, endgame = arena_rows()
        self.assertGreaterEqual(len(endgame), 60)
        results = {}
        for name, w in (('pp_qpromo=1', dict(bot.WEIGHTS, pp_qpromo=1.0)),
                        ('pp_eval=1 pp_qpromo=1', dict(bot.WEIGHTS, pp_eval=1.0, pp_qpromo=1.0))):
            ratio, nodes, ours, theirs = self.ratio(rows, w)
            ratio_end, nodes_end, ours_end, theirs_end = self.ratio(endgame, w)
            results[name] = (ratio, ratio_end)
            print(f'\n[test_v38] row cost {name} / safe_v35: all {len(rows)} rows {ratio:.3f}x (nodes {nodes:.3f}x; '
                  f'{ours:.2f} s / {theirs:.2f} s); endgame {len(endgame)} rows {ratio_end:.3f}x (nodes '
                  f'{nodes_end:.3f}x; {ours_end:.2f} s / {theirs_end:.2f} s)', file=sys.stderr)
        for name, (ratio, ratio_end) in results.items():
            self.assertLessEqual(ratio, 1.3, name)
            self.assertLessEqual(ratio_end, 1.6, name)


class QMaterialTests(unittest.TestCase):
    def binding(self):
        require_library()
        lib = fastsearch._lib
        lib.fow_qmaterial.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double),
                                      ctypes.POINTER(ctypes.c_longlong)]
        lib.fow_qmaterial.restype = ctypes.c_int
        return lib

    def test_equals_python_quiescence(self):
        lib = self.binding()
        w = dict(bot.WEIGHTS, rel_eval=0, pimc_scale=64.0, q_evasions=0, pimc_depth=8, cpp_search=0)
        out, nodes = (ctypes.c_double * 3)(), ctypes.c_longlong(0)
        counts = {'resolved': 0, 'changed': 0, 'terminal': 0}
        for board in T25.positions()[::3]:
            status = lib.fow_qmaterial(fastsearch.words(board), int(board.turn), fastsearch.ep_of(board),
                                       board.halfmove_clock, 8, 0.0, out, ctypes.byref(nodes))
            search = pimc.Search(time.monotonic() + FAR, w, bot.VALUES)
            v = search.quiescence(board.copy(stack=False), 8, -1.0, 1.0, 0)
            self.assertEqual(out[2], v, board.fen())
            static = search.balance(board)
            self.assertEqual(out[1], static)
            if abs(v) >= 1.0:
                self.assertEqual((status, out[0]), (1, static), board.fen())
                counts['terminal'] += 1
                continue
            self.assertEqual(status, 0, board.fen())
            self.assertAlmostEqual(out[0], round(out[0]), places=6)
            self.assertAlmostEqual(out[0], 64.0 * math.atanh(v), places=9)
            self.assertGreaterEqual(round(out[0]), static)  # the side to move may always stand pat
            counts['resolved'] += 1
            counts['changed'] += round(out[0]) != static
        self.assertGreater(counts['resolved'], 300)
        self.assertGreater(counts['changed'], 30)
        self.assertGreater(counts['terminal'], 3)

    def test_hand_positions(self):
        lib = self.binding()
        out, nodes = (ctypes.c_double * 3)(), ctypes.c_longlong(0)
        for fen, status, value in (('4k3/8/8/3r4/8/8/3Q4/4K3 w - - 0 1', 0, 9.0),   # Qxd5
                                   ('4k3/8/4p3/3r4/8/8/3Q4/4K3 w - - 0 1', 0, 3.0),  # defended rook: stand pat
                                   ('4k3/8/8/3r4/8/8/3Q4/4K3 b - - 0 1', 0, 0.0),    # Rxd2 Kxd2
                                   ('4k3/8/8/8/8/8/8/4K2r b - - 0 1', 1, 5.0)):      # Black can take the king
            board = chess.Board(fen)
            got = lib.fow_qmaterial(fastsearch.words(board), int(board.turn), fastsearch.ep_of(board), 0, 8, 0.0,
                                    out, ctypes.byref(nodes))
            self.assertEqual((got, round(out[0], 9)), (status, value), fen)


class PinTests(unittest.TestCase):
    def test_weights_file(self):
        path = HERE / 'pp_weights.json'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), PP_WEIGHTS_SHA)
        doc = json.loads(path.read_text())
        R = reference()
        self.assertEqual(doc['names'], R.FEATURE_NAMES)
        self.assertEqual(len(doc['weights']), 21)
        self.assertTrue(doc['o1']['pass'])
        self.assertTrue(doc['o1']['a_gain_pass'])
        self.assertTrue(doc['o1']['b_sign_pass'])
        self.assertEqual(doc['o1']['flips_main_fit_ci'], [])
        self.assertEqual(doc['second_look']['dropped'], HIDDEN_MG)
        for name, weight in zip(doc['names'], doc['weights']):
            self.assertEqual(weight == 0.0, name in HIDDEN_MG, name)

    def test_stage1_file(self):
        path = HERE / 'pp_weights_stage1.json'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), PP_STAGE1_SHA)
        doc = json.loads(path.read_text())
        self.assertFalse(doc['o1']['pass'])
        self.assertEqual(doc['o1']['flips_main_fit_ci'], ['r4_hidden_mg', 'r6_hidden_mg'])
        self.assertNotIn('second_look', doc)

    def test_only_bot_reads_it(self):
        self.assertEqual(bot.PP_WEIGHTS_SHA256, PP_WEIGHTS_SHA)
        self.assertEqual(Path(bot.PP_WEIGHTS_FILE), HERE / 'pp_weights.json')
        for name in ('fastsearch.py', 'workers.py', 'pimc.py'):
            self.assertNotIn('pp_weights', (HERE / name).read_text(encoding='utf-8'), name)
        self.assertNotIn('pp_weights_stage1', (HERE / 'bot.py').read_text(encoding='utf-8'))

    def test_setup_pp_refuses_other_files(self):
        require_library()
        self.assertIsNone(bot.setup_pp())
        self.assertIn('sha256', bot.setup_pp(HERE / 'pp_weights_stage1.json'))
        self.assertIn('FileNotFoundError', bot.setup_pp(HERE / 'no_such_file.json'))
        self.assertTrue(fastsearch.pp_ready())  # a refused file leaves the loaded weights alone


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
        self.assertIn('[safe_v38] weights: queen_grab=2', result.stderr)
        self.assertIn(' opp_clone_eps=0.01 opp_net=0 pp_qpromo=0 pp_eval=0\n', result.stderr)
        self.assertIn('[safe_v38] fowcore loaded', result.stderr)
        self.assertNotIn('pp_eval weights', result.stderr)

    def test_qpromo_on(self):
        require_library()
        result = self.run_bot('--set', 'pp_qpromo=1', '--set', 'prior_weight=0.2', '--set', 'opp_model=3',
                              '--set', 'opp_net=1', '--set', 'opp_clone_mix=0.75')
        self.check_protocol(result)
        self.assertIn(' opp_clone_mix=0.75 opp_clone_eps=0.01 opp_net=1 pp_qpromo=1 pp_eval=0\n', result.stderr)

    def test_pp_eval_on(self):
        require_library()
        result = self.run_bot('--set', 'pp_eval=1', '--set', 'pp_qpromo=1', '--set', 'prior_weight=0.2',
                              '--set', 'opp_model=3', '--set', 'opp_net=1', '--set', 'opp_clone_mix=0.75')
        self.check_protocol(result)
        self.assertIn(' opp_net=1 pp_qpromo=1 pp_eval=1\n', result.stderr)
        loaded = result.stderr.find(f'[safe_v38] pp_eval weights loaded (pp_weights.json sha256 {PP_WEIGHTS_SHA[:12]})')
        pool = result.stderr.find('[safe_v38] worker pool:')
        self.assertGreater(loaded, 0, result.stderr)
        self.assertGreater(pool, loaded)  # the weights reach fowcore before the workers fork
        self.assertNotIn('NOT loaded', result.stderr)

    def test_wrong_weights_file(self):
        """A weights file that does not match the pinned sha256: one 'NOT loaded' line (the ZIP check counts it as
        an error), pp_eval 0 for the game, and the bot plays on."""
        require_library()
        start = observation(FowBoard(), chess.WHITE)
        code = ("import sys; sys.argv = ['bot.py', '--seed', '1', '--set', 'pp_eval=1']; import bot; "
                "bot.PP_WEIGHTS_SHA256 = '0' * 64; bot.main(); print('pp_eval after main', bot.WEIGHTS['pp_eval'], "
                "file=sys.stderr)")
        result = subprocess.run([sys.executable, '-u', '-c', code], input=f'fow\nw 180 2\n{start}\n180.000000000\n',
                                capture_output=True, text=True, cwd=HERE, timeout=60)
        self.check_protocol(result)
        self.assertIn('[safe_v38] pp_eval weights NOT loaded (pp_weights.json sha256 ', result.stderr)
        self.assertIn('pp_eval=0 for this game', result.stderr)
        self.assertIn('pp_eval after main 0.0', result.stderr)


if __name__ == '__main__':
    unittest.main()
