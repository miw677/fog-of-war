"""safe_v36 tests (task 4.52, plan logs/task452_plan.md): safe_v36 = safe_v35 + WEIGHTS v_weight (default 0 =
safe_v35 exactly): V0's learned judgment beyond B1 (logit V - logit B1) as a root term for the quiet moves of
opening decisions (vterm.py, vnet.npz). Run build.sh first.
1. FilesTests: every other file of safe_v35 is byte-identical here; bot.py rebuilds safe_v35's from the listed
   blocks; the README keeps safe_v35's below a safe_v36 section; the older test files change only the log
   prefix [safe_v35] -> [safe_v36] and the skip lines of test_v35 (FilesTests, WeightsTests) and test_v34
   (WeightsTests), which this file replaces.
2. WeightsTests: WEIGHTS = safe_v35's + v_weight 0.0.
3. NetTests: vnet.npz is pinned and gives V0's own V and B1 logits on 40 stored V0 test boards.
4. EncodingTests: V0's encoding from the mover's view (a board and its colour mirror give the same input).
5. TermTests: the term's rules on a hand position and its time.
6. ProtocolTests: v_weight 0 never loads the network; v_weight 0.5 loads it before 'ready' and logs vterm.
"""
import hashlib
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path

import chess
import numpy as np

import pst
import test_v33
import vterm
from test_v33 import rebuild

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v35'
CHANGED_FILES = {'bot.py', 'README.md'}
NEW_FILES = {'vterm.py', 'vnet.npz', 'test_v36.py'}
VNET_PIN = '513c0952d15bdcc834dfbd2789b464044454821930664a499f8937a3ab08fafe'  # bots/safe_v36/vnet.npz = V0's v_model.pt (sha256 185c12e4...) exported unchanged
SKIP = ("@unittest.skip('safe_v36: covered by test_v36.FilesTests / WeightsTests (exact rebuild of safe_v35) "
        "and safe_v35\\'s own suite')")
SKIPPED = {'test_v35.py': ('class FilesTests(unittest.TestCase):', 'class WeightsTests(unittest.TestCase):'),
           'test_v34.py': ('class WeightsTests(unittest.TestCase):',)}
# (safe_v35 text, safe_v36 text) pairs of bot.py, copied from the build script's bot_changes.py
CHANGES = [
('#!/usr/bin/env python3\n"""safe_v35:',
 '#!/usr/bin/env python3\n"""safe_v36: safe_v35 + an opening term from "learned position judgment" (task 4.52, plan logs/task452_plan.md).\n'
 'With WEIGHTS v_weight > 0, after the PIMC search, quiet candidates in the opening (ply 7-38 before the move) get a term for the part\n'
 'of the V0 network judgment that goes beyond B1 (material + pst tables) (vterm.py, vnet.npz). v_weight defaults to 0: exactly the same as safe_v35 (the network is not even loaded).\n\nsafe_v35:'),
("    print(f'[safe_v35] {message}', file=sys.stderr, flush=True)\n",
 "    print(f'[safe_v36] {message}', file=sys.stderr, flush=True)\n"),
("        description='Fog of War PIMC bot (safe_v35: safe_v34 + the pop_v2 opponent network)')\n",
 "        description='Fog of War PIMC bot (safe_v36: safe_v35 + an opening root term from V0)')\n"),
("import opp_clone\nfrom referee import FowBoard\n",
 "import opp_clone\nimport vterm  # safe_v36 (task 4.52)\nfrom referee import FowBoard\n"),
("    'prior_floor': -7.0,\n}\n",
 "    'prior_floor': -7.0,\n"
 "    # safe_v36 (task 4.52): V0's learned judgment beyond B1 (logit V - logit B1) as a root term for the\n"
 "    # quiet eligible moves of opening decisions (vterm.py), x v_weight in rule points. 0 = safe_v35\n"
 "    # exactly (the network is not even loaded). The task 4.52 test uses 0.5.\n"
 "    'v_weight': 0.0,\n}\n"),
("ADVISOR = None  # safe_v31: clone_prior.Advisor for this game, made in main() (None: no prior)\n",
 "ADVISOR = None  # safe_v31: clone_prior.Advisor for this game, made in main() (None: no prior)\n"
 "VNET = None  # safe_v36: vterm.VNet, loaded in main() only when v_weight > 0\n"
 "VTERM_FAILED = False  # safe_v36: the first failure of the term in a game is logged\n"
 "# safe_v36: this game's decisions in the term's window with >= 2 quiet eligible moves / with a term / where\n"
 "# the term changed the top move (every move line ends with vstat=a/b/c, so the referee's 16 KiB tail\n"
 "# keeps the totals)\n"
 "VSTAT = [0, 0, 0]\n"),
("    global POOL, ADVISOR\n",
 "    global POOL, ADVISOR, VNET\n"),
("        log(f'clone prior: onnxruntime {policy.version}, model {clone_prior.model_path()}')\n\n    def send(line):\n",
 "        log(f'clone prior: onnxruntime {policy.version}, model {clone_prior.model_path()}')\n"
 "    # safe_v36 (task 4.52): V0's network for the opening root term, before 'ready', only when used\n"
 "    if WEIGHTS['v_weight']:\n"
 "        try:\n"
 "            VNET = vterm.VNet()\n"
 "            log(f\"vterm: network loaded ({vterm.NET_FILE.name}), v_weight={WEIGHTS['v_weight']:g}\")\n"
 "        except Exception:\n"
 "            VNET = None\n"
 "            log('vterm: could not load the network; no term:\\n' + traceback.format_exc())\n"
 "\n    def send(line):\n"),
("                    for move in eligible}\n        ordered = sorted(eligible, key=combined.get, reverse=True)\n",
 "                    for move in eligible}\n"
 "        # safe_v36 (task 4.52): V0's judgment beyond B1 for the quiet moves of opening decisions\n"
 "        # (vterm.py), after the search and its risk filter; never raises (no term on any error).\n"
 "        global VTERM_FAILED\n"
 "        vterms, vchg = None, 0\n"
 "        if WEIGHTS['v_weight'] and VNET is not None:\n"
 "            try:\n"
 "                ply = 2 * my_moves + (0 if tracker.side == chess.WHITE else 1)\n"
 "                if (vterm.PLY_MIN <= ply <= vterm.PLY_MAX\n"
 "                        and sum(vterm.quiet(board, move) for move in eligible) >= 2):\n"
 "                    VSTAT[0] += 1\n"
 "                vterms = vterm.root_term(VNET, board, ply, eligible, value_worlds[:result.worlds],\n"
 "                                         WEIGHTS['v_weight'])\n"
 "            except Exception:\n"
 "                vterms = None\n"
 "                if not VTERM_FAILED:\n"
 "                    VTERM_FAILED = True\n"
 "                    log('vterm failed; no term this decision:\\n' + traceback.format_exc())\n"
 "            if vterms:\n"
 "                vtop = max(eligible, key=combined.get)\n"
 "                for move, value in vterms.items():\n"
 "                    combined[move] += value\n"
 "                vchg = int(max(eligible, key=combined.get) != vtop)\n"
 "                VSTAT[1] += 1\n"
 "                VSTAT[2] += vchg\n"
 "        ordered = sorted(eligible, key=combined.get, reverse=True)\n"),
("            extra += f' prior_top={top.uci()} prior_p={math.exp(prior[chosen]):.3f} prior_rank={rank}'\n"
 "        return chosen, (f'score=",
 "            extra += f' prior_top={top.uci()} prior_p={math.exp(prior[chosen]):.3f} prior_rank={rank}'\n"
 "        if vterms:  # safe_v36: the chosen move's term; vchg 1 = the term changed the top move\n"
 "            extra += f' vterm={vterms.get(chosen, 0.0):+.2f} vchg={vchg}'\n"
 "        return chosen, (f'score="),
("            stats += f' oppnet={belief.move_model.calls}' + ('off' if belief.move_model.off else '')\n"
 "        log(f'move {my_moves}: ",
 "            stats += f' oppnet={belief.move_model.calls}' + ('off' if belief.move_model.off else '')\n"
 "        if VNET is not None:  # safe_v36: the game's term counts so far (see VSTAT)\n"
 "            stats += f\" vstat={VSTAT[0]}/{VSTAT[1]}/{VSTAT[2]} vw={WEIGHTS['v_weight']:g}\"\n"
 "        log(f'move {my_moves}: "),
]
# 40 V0 test boards (64 characters, a1 first, White to move) with V0's own logits of V and B1
# (wf453/partC/test_records.npz rows k * n // 40)
FIXTURE = [
[
"R--QKBNRPPP--PPP--N-P------P-B--p--p---------n---ppbpppprn-qkb-r",
1.1382410526275635,
0.24678021511040188
],
[
"-------R-P---KP-P---PP-----N-----------------n-p-p---pp----rr--k",
-2.328592300415039,
-1.8835685587601303
],
[
"r-----------rP-----K-pP-PP-----P-R-P---p---k-----p----p---------",
-0.7351571917533875,
-1.3796044781592451
],
[
"-----K-------PP--------P-B-N----------p------p---------p------k-",
3.337165594100952,
3.113801204078458
],
[
"--KR-BNR-PP--PPP--N--Q--P---P--B--b-p-----np-n--pp---pppr-bq-rk-",
0.4334252178668976,
-0.06993282030245171
],
[
"-R-QR-K-PP---PP-----PN-P--nP-B-----p--------p-n-pp-q-pppr-r---k-",
0.38777434825897217,
0.2383897219723891
],
[
"---------------K-------p--------P---------N---k-----------n-----",
-0.201833114027977,
0.3674328073066515
],
[
"R-BQK--R-PP--PPP--NBPN--P--P-------p------p--np-pp--ppbprnbq-rk-",
-1.338261365890503,
0.4257411236752727
],
[
"RN-QKBNRPP--PPPP-----------P-B-----p------n-----pp--ppppr-bqkbnr",
0.7671322226524353,
-0.05293945376640111
],
[
"----------K---RP-P-P--P-P-P-P-p-p-p-p--p--p----k--------r-----r-",
-1.8923516273498535,
-1.758667620593472
],
[
"R-----K----Q-P------P-P---PP-NpPp----p----np-p--------kq-r-n----",
-0.46619075536727905,
-0.5091157227935342
],
[
"--R---Q------PPK----P-P----P-NpN-n-p-p-p--p---------nq-k-r------",
1.5168097019195557,
0.10456735563816887
],
[
"-------------K------P---P----PP-p-NpP-P--n--p-k------p----------",
2.155330181121826,
1.1967186227528148
],
[
"---RK--R-P-------PN--P----P----P--------pp--p--p------pk--------",
5.4476118087768555,
6.2218146209287815
],
[
"--------P---K-P--------P-P----------n----p--pp---------p---r-k--",
-4.11503791809082,
-3.701558808740044
],
[
"--------------K-----P--P---P---p-----p----p-k-------------------",
0.7295417189598083,
0.3653086315122851
],
[
"-------K-------P-----P-----n--------b-pp----pk--Q---------------",
-0.17393620312213898,
1.0393180034703458
],
[
"--------------PKPP-R-QNP---PPN--p---------p--p-p-p--q-pb---rr--k",
-1.2095732688903809,
-0.5004066599301825
],
[
"------N---P--------B---K-p---------pP-Pp----p--P-----p------b-rk",
-1.2977536916732788,
-1.424849192367185
],
[
"R-BQ-RK-PPPP-PPP--N-PN-----------p-p------n-pn--pp---pppr-bqkb-r",
-3.5404181480407715,
-1.217849333229599
],
[
"----R-K--P---PP---B----PP--P--------Q---p-p-pn-p-p--qkp----r----",
0.28525036573410034,
0.443053032129922
],
[
"-K---------------------------b--------kP------Bp----------------",
-1.2241272926330566,
0.3071065112085267
],
[
"R-BQ-K-RPPP--bPP--NB-N--------------p----qn-p---pp---pppr-b-k-nr",
0.4820817708969116,
-0.6513285951166925
],
[
"R----RK-PP----PP--P--P-----P----------q---pbp---p----bppr---r-k-",
-5.9692583084106445,
-5.999722504838553
],
[
"----------------P-------pB-----------------------k----K------N--",
3.610481023788452,
2.596354609541903
],
[
"r------------PKP--P-P-P------------pp--p------p-PR---pk---------",
0.86080002784729,
0.7207935372122712
],
[
"---Q--K-P----PP--P-----P----------p--q-----R---pp----pp---r---k-",
-0.7212965488433838,
0.11540059043428015
],
[
"-----K-----rB---P-P-p---p-P-------p--k--------------------------",
-1.750187635421753,
-0.8798887385514088
],
[
"R--QK--RPP---PPP--N-PBB----------p------pqnNpn-----bbppp---r-rk-",
1.3010096549987793,
0.1693543764948903
],
[
"-------------P-K----B-PP----------P---------bbppR----p-k--------",
0.7579696774482727,
1.6102994599242975
],
[
"-K-----R--P---PPPBP---------P-----P----pp---p-p--p---p----r--rk-",
-0.547774076461792,
-0.14290379746460144
],
[
"---R--K-P----PPQ-------------------B------n-----pp-----pk--rr---",
1.6069862842559814,
2.0777278769785448
],
[
"R-BQKBNRPPP--PPP--N---------P----ppP---------n--pb-ppppprn-qkb-r",
0.9568723440170288,
0.41915623323529294
],
[
"------------q----------K-P-k-----p-----P-----P-p-----p----------",
-5.974480628967285,
-4.018171490360165
],
[
"--------PP---P-P----------PNK---p--------p---p----------------k-",
3.4875056743621826,
2.473890578785131
],
[
"--B-------N---PK-Pp-QP-P----P---qnpP-------p-pp----np--p----k---",
0.21470822393894196,
-0.10636811479983846
],
[
"-----R-KP-Q---PP--P--R-----PN--qp---P-pn-r-----p-pp--p---r----k-",
0.8542521595954895,
0.43657434611107104
],
[
"-R--K---------PP-P-----------P---p----------bbp-r----pkp--------",
-4.645740032196045,
-2.8529430675223537
],
[
"-----------N-K--------P-P-P-P-----p-n-pPp----p---k-----p---b----",
-1.4055734872817993,
-1.3149236538421758
],
[
"R-BQK--RPP---PPP--NB-N------P-----pP-------p-np-pp---pbprnbq-rk-",
-0.8969300389289856,
0.4818190693083295
]
]


def board_from(text, turn=chess.WHITE):
    board = chess.Board(None)
    for square, char in enumerate(text):
        if char != '-':
            board.set_piece_at(square, chess.Piece.from_symbol(char))
    board.turn = turn
    return board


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

    def test_bot_rebuilds_base(self):
        ours = (HERE / 'bot.py').read_text(encoding='utf-8')
        self.assertEqual(rebuild(ours, [(new, old) for old, new in CHANGES]),
                         (BASE / 'bot.py').read_text(encoding='utf-8'))

    def test_readme_keeps_base(self):
        ours = (HERE / 'README.md').read_text(encoding='utf-8')
        theirs = (BASE / 'README.md').read_text(encoding='utf-8')
        self.assertTrue(ours.startswith('# safe_v36: '))
        self.assertTrue(ours.endswith('\n\n' + theirs))

    def test_older_tests_change_only_prefix_and_skips(self):
        for path in sorted(BASE.glob('test_*.py')):
            theirs = path.read_text(encoding='utf-8')
            self.assertNotIn('[safe_v36]', theirs, path.name)
            expected = theirs.replace('[safe_v35]', '[safe_v36]')
            for cls in SKIPPED.get(path.name, ()):
                self.assertEqual(expected.count('\n' + cls + '\n'), 1, (path.name, cls))
                expected = expected.replace('\n' + cls + '\n', '\n' + SKIP + '\n' + cls + '\n')
            self.assertEqual((HERE / path.name).read_text(encoding='utf-8'), expected, path.name)


class WeightsTests(unittest.TestCase):
    def test_weights(self):
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); import bot; '
                'print(json.dumps(bot.WEIGHTS))')
        ours = json_weights(code, HERE)
        theirs = json_weights(code, BASE)
        self.assertEqual(ours.pop('v_weight'), 0.0)
        self.assertEqual(ours, theirs)


def json_weights(code, folder):
    import json
    return json.loads(subprocess.run([sys.executable, '-c', code, str(folder)], capture_output=True,
                                     text=True, check=True, cwd=folder).stdout)


class NetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = vterm.VNet()

    def test_pin(self):
        self.assertEqual(hashlib.sha256((HERE / 'vnet.npz').read_bytes()).hexdigest(), VNET_PIN)

    def test_shapes(self):
        data = np.load(HERE / 'vnet.npz')
        self.assertEqual({key: data[key].shape for key in data.files},
                         {'W1': (64, 769), 'b1': (64,), 'W2': (1, 64), 'b2': (1,)})

    def test_v0_logits(self):
        self.assertEqual(len(FIXTURE), 40)
        boards = [board_from(text) for text, _, _ in FIXTURE]
        encoded = [vterm.features(board) for board in boards]
        logits = self.net.logits([rows for rows, _ in encoded])
        for (text, v, b1), z, (_, zb1) in zip(FIXTURE, logits, encoded):
            self.assertLess(abs(z - v), 1e-4, text)
            self.assertLess(abs(zb1 - b1), 1e-5, text)
        self.assertGreater(float(np.std(logits)), 0.1)  # not a constant network

    def test_residuals(self):
        boards = [board_from(text) for text, _, _ in FIXTURE[:5]]
        expected = [v - b1 for _, v, b1 in FIXTURE[:5]]
        np.testing.assert_allclose(vterm.residuals(self.net, boards), expected, atol=1e-4)


class EncodingTests(unittest.TestCase):
    def test_mirror_gives_the_same_input(self):
        for text, _, _ in FIXTURE[:20]:
            board = board_from(text)
            rows, b1 = vterm.features(board)
            mirrored_rows, mirrored_b1 = vterm.features(board.mirror())  # colours swapped, Black to move
            self.assertEqual(sorted(rows), sorted(mirrored_rows), text)
            self.assertAlmostEqual(b1, mirrored_b1, places=9)

    def test_rows_by_hand(self):
        board = chess.Board()
        rows, b1 = vterm.features(board)
        self.assertEqual(len(rows), 32)
        self.assertIn((1 - 1) * 64 + chess.E2, rows)    # own pawn e2: code 1
        self.assertIn((12 - 1) * 64 + chess.E8, rows)   # the other king e8: code 12
        # equal material; the tables are colour-symmetric, so both sides have the same (non-zero) pst sum
        sums = {color: sum(pst.value(piece.piece_type, color, square)
                           for square, piece in board.piece_map().items() if piece.color == color)
                for color in (chess.WHITE, chess.BLACK)}
        self.assertAlmostEqual(sums[chess.WHITE], sums[chess.BLACK], places=9)
        self.assertAlmostEqual(b1, vterm.B1[0] + vterm.B1[2] * sums[chess.WHITE] + vterm.B1[3] * sums[chess.BLACK],
                               places=12)
        board.push_uci('e2e4')                            # Black moves: squares mirrored (sq ^ 56)
        rows, _ = vterm.features(board)
        self.assertIn((6 - 1) * 64 + (chess.E8 ^ 56), rows)  # own (black) king e8 seen as e1
        self.assertIn((7 - 1) * 64 + (chess.E4 ^ 56), rows)  # the other (white) pawn e4 seen as e5


class TermTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = vterm.VNet()
        board = chess.Board()
        for uci in ('d2d4', 'd7d5', 'c2c4', 'e7e6', 'b1c3', 'g8f6', 'c1g5', 'f8e7', 'e2e3', 'e8g8'):
            board.push_uci(uci)
        cls.board = board  # White to move at ply 10
        other = board.copy(stack=False)
        other.remove_piece_at(chess.H7)
        other.set_piece_at(chess.H6, chess.Piece(chess.PAWN, chess.BLACK))
        third = board.copy(stack=False)
        third.remove_piece_at(chess.B8)
        third.set_piece_at(chess.D7, chess.Piece(chess.KNIGHT, chess.BLACK))
        cls.worlds = [(board, 0.5), (other, 0.25), (third, 0.25)]
        cls.moves = list(board.legal_moves)

    def term(self, weight=0.5, ply=10, moves=None, worlds=None):
        return vterm.root_term(self.net, self.board, ply, self.moves if moves is None else moves,
                               self.worlds if worlds is None else worlds, weight)

    def test_off_cases(self):
        self.assertIsNone(self.term(weight=0.0))
        self.assertIsNone(self.term(ply=6))
        self.assertIsNone(self.term(ply=40))
        self.assertIsNone(self.term(ply=39))  # Amendment 2: PLY_MAX 38
        self.assertIsNotNone(self.term(ply=7))
        self.assertIsNotNone(self.term(ply=38))
        self.assertIsNone(self.term(worlds=[]))
        quiet = [move for move in self.moves if vterm.quiet(self.board, move)]
        self.assertIsNone(self.term(moves=quiet[:1]))

    def test_quiet_moves_only_and_centred(self):
        terms = self.term()
        captures = [move for move in self.moves if self.board.is_capture(move)]
        self.assertTrue(captures)
        for move in captures:
            self.assertNotIn(move, terms)
        self.assertEqual(set(terms), {move for move in self.moves if vterm.quiet(self.board, move)})
        self.assertAlmostEqual(sum(terms.values()), 0.0, places=9)
        self.assertGreater(max(terms.values()) - min(terms.values()), 0.0)

    def test_formula(self):
        quiet = [move for move in self.moves if vterm.quiet(self.board, move)]
        ours = []
        for move in quiet:
            values = []
            for world, _ in self.worlds:
                child = world.copy(stack=False)
                child.push(move)
                values.append(-vterm.residuals(self.net, [child])[0])
            ours.append(0.5 * values[0] + 0.25 * values[1] + 0.25 * values[2])
        mean = sum(ours) / len(ours)
        terms = self.term(weight=0.5)
        for move, value in zip(quiet, ours):
            self.assertAlmostEqual(terms[move], 0.5 * (value - mean) / vterm.LOGIT_PER_PAWN, places=9)

    def test_linear_in_weight(self):
        half, full = self.term(weight=0.5), self.term(weight=1.0)
        for move in half:
            self.assertAlmostEqual(full[move], 2 * half[move], places=12)

    def test_repeated_draws_are_summed(self):
        board, other, third = (world for world, _ in self.worlds)
        draws = [(board, 0.25), (other, 0.25), (board, 0.25), (third, 0.25)]
        a, b = self.term(worlds=draws), self.term()
        for move in a:
            self.assertAlmostEqual(a[move], b[move], places=12)
        plain = self.term(worlds=[board, other, third])  # plain boards: equal shares
        equal = self.term(worlds=[(board, 1 / 3), (other, 1 / 3), (third, 1 / 3)])
        for move in plain:
            self.assertAlmostEqual(plain[move], equal[move], places=12)

    def test_at_most_32_distinct_worlds(self):
        board, other, _ = (world for world, _ in self.worlds)
        firsts = [(board.copy(stack=False), 1.0) for _ in range(32)]
        lasts = [(other.copy(stack=False), 1.0) for _ in range(8)]
        a, b = self.term(worlds=firsts + lasts), self.term(worlds=[(board, 1.0)])
        for move in a:
            self.assertAlmostEqual(a[move], b[move], places=9)

    def test_time(self):
        quiet = [move for move in self.moves if vterm.quiet(self.board, move)][:16]
        self.assertEqual(len(quiet), 16)
        worlds = [(world.copy(stack=False), 1 / 32) for world, _ in self.worlds for _ in range(11)][:32]
        best = float('inf')
        for _ in range(3):
            started = time.perf_counter()
            vterm.root_term(self.net, self.board, 10, quiet, worlds, 0.5)
            best = min(best, time.perf_counter() - started)
        self.assertLess(best, 0.15)


class ProtocolTests(unittest.TestCase):
    play = test_v33.ProtocolTests.play
    check_stdout = test_v33.ProtocolTests.check_stdout

    def test_off_by_default(self):
        out, err = self.play()
        self.check_stdout(out)
        self.assertNotIn('vterm', err)
        self.assertNotIn('vstat', err)
        self.assertNotIn('Traceback', err)

    def test_on(self):
        out, err = self.play('--set', 'v_weight=0.5', '--set', 'prior_weight=0.2', '--set', 'opp_model=3',
                             '--set', 'opp_net=1', moves=10)
        self.check_stdout(out, moves=10)
        self.assertIn('[safe_v36] vterm: network loaded (vnet.npz), v_weight=0.5\n', err)
        self.assertLess(err.index('vterm: network loaded'), err.index('move 1:'))
        found = re.findall(r' vterm=([-+]\d+\.\d\d) vchg=([01])', err)
        self.assertTrue(found, err[-3000:])
        totals = [tuple(map(int, t)) for t in re.findall(r' vstat=(\d+)/(\d+)/(\d+) vw=0\.5\n', err)]
        self.assertEqual(len(totals), 10)  # every move line
        self.assertEqual(totals, sorted(totals))
        window, computed, changed = totals[-1]
        self.assertEqual(computed, len(found))
        self.assertEqual(changed, sum(int(flag) for _, flag in found))
        self.assertLessEqual(computed, window)
        self.assertNotIn('vterm failed', err)
        self.assertNotIn('Traceback', err)


if __name__ == '__main__':
    unittest.main()
