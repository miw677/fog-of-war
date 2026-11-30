"""safe_v37 stage-2 tests (task 4.54, plan logs/task454_plan.md, WP2 ISX3-min): isx.py, the workers' 'init_isx' /
'isx' messages and the bot.py hook. Run build.sh first. Stage 1's tests (fow_view, the fixed reference, the
calibration file, FilesTests) are in test_v37.py.
1. CopyTests: isx.py's classification and staleness functions are a verbatim copy of tools/calib_reply_model.py's
   reference block (the ZIP cannot import tools/).
2. ClassifyTests (verifier P3-2): hand cases for stale_bin, certainly_seen, Staleness, reply_cells (walk_big,
   walk_pawn, king_hidden, th_quiet, the exchange loss of P3-1, a seen attacker), in_hidden_check and escapes; a
   small replay check: certainly_seen never marks a square the enemy's stored view shows as '?', and the play
   recipe (views up to the decision, B1's ply, the moved piece reset: isx.stale_maps) gives training's plies for
   every hidden attacker candidate.
3. T2IdentityTests (plan T2, through isx.py): pi := the clairvoyant argmin reply, key := (w, a, r), fog_checks 0,
   a2 over all pseudo-legal moves (isx.evaluate_world policy 'clairvoyant' + isx.aggregate key 'world') equals
   fow_row(extra 2, fog_checks 0) on >= 600 (world, move) pairs, |delta| <= 1e-12.
   BoundsTests: fowcore's move-code bounds check (P3-3) rejects bad promotion fields and negative codes in fow_row
   and fow_push, and passes every pseudo-legal code.
4. AggregateTests: the information-set arithmetic on hand-made outcomes (pooling, perfect recall, a missing code,
   terminal entries, the prefix weights); top_replies; calibrated (factors, escape_hidden, king capture).
5. HookTests: bot.isx_decision with a stand-in pool: the conditions, the counters, A0, the mixed score, the
   near-tie rule inside A0, the random state left as it was, too few worlds, a worker exception, a broken pool.
6. WorkerTests: a real workers.Pool, forked in a fresh process before any ONNX session exists (as bot.main):
   'init_isx' in both workers, 'isx' results equal the serial computation, no job after the deadline, a job
   without init, a bad init.
7. ProtocolTests: the bot process with V35 + isx=1 (stdout only 'ready' / 'move', 'isx init ok' from both
   workers, isx= notes, the cumulative isx_n counters on every move line; tools/isx_gate.py reads the same
   counters from a 16 KiB tail) and with isx=0 (none of it).
8. T4Tests (plan T4): isx=0 picks safe_v35's moves (and writes safe_v35's notes) on >= 500 recorded decisions of
   safe_v35's arena games, both bots replayed in deterministic mode with the V35 settings; isx.py is not imported.
9. T5Tests (plan T5): hand-built cases with the real calibrated reply model: an ambush gets dV > +0.05, a pooled
   hidden check gets dV < 0, a scouting move goes up (PIMC values it the same). `python3 test_v37b.py pictures`
   writes the SVG pictures ~/FogOfWar/pictures/task454_t5_*.svg.
"""
import ctypes
import glob
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import xml.etree.ElementTree as ElementTree
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import chess

import bot
import fastsearch
import isx
import workers
from referee import FowBoard, observation
from test_v37 import ROOT, VALUES, require_library, search_boards, weights

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v35'
TOOL = ROOT / 'tools' / 'calib_reply_model.py'
LIVE = ROOT / 'data' / 'arena' / 'live'
PICTURES = ROOT / 'pictures'
TEAM = '8b0249be172f48dfadbb0f7b697fc1b7'  # our arena team id (Fogbreakers)
V35 = {'pimc_belief_seconds': 0.88, 'pimc_expand_seconds': 0.52, 'prior_weight': 0.2, 'opp_model': 3, 'opp_net': 1,
       'opp_clone_mix': 0.75, 'opp_clone_eps': 0.01}
BLOCK_BEGIN = '# --- reference functions shared with play'
BLOCK_END = '# --- end of the reference functions ---'
INF = float('inf')

_ENGINE = None


def engine():
    """One in-process isx.Engine (the workers' reply model) for the tests."""
    global _ENGINE
    require_library()
    if _ENGINE is None:
        _ENGINE = isx.Engine({'threads': 1})
    return _ENGINE


def search_settings(**changes):
    out = {name: bot.WEIGHTS[name] for name in bot.ISX_SEARCH_KEYS}
    out.update(changes)
    return out


SETTINGS = {'isx_mass': 0.9, 'isx_replies': 8}


def reference_block(text):
    start, stop = text.index(BLOCK_BEGIN), text.index(BLOCK_END) + len(BLOCK_END)
    return text[start:stop]


def view_with(view, changes):
    """`view` with some squares replaced: changes = {square: character}."""
    chars = list(view)
    for square, char in changes.items():
        chars[square] = char
    return ''.join(chars)


class CopyTests(unittest.TestCase):
    def test_reference_functions_verbatim(self):
        if not TOOL.is_file():
            self.skipTest(f'{TOOL} not here (a packed ZIP)')
        ours = reference_block((HERE / 'isx.py').read_text(encoding='utf-8'))
        theirs = reference_block(TOOL.read_text(encoding='utf-8'))
        self.assertEqual(ours, theirs)
        for name in ('def stale_bin(', 'def certainly_seen(', 'class Staleness:', 'def reply_cells(',
                     'def in_hidden_check(', 'def escapes(', "CELLS = ('walk_big/0-2'"):
            self.assertIn(name, ours)


class ClassifyTests(unittest.TestCase):
    def test_stale_bin(self):
        self.assertEqual([isx.stale_bin(p) for p in (0, 1, 2, 3, 6, 7, 30, isx.NEVER)], [0, 0, 0, 1, 1, 2, 2, 2])

    def test_certainly_seen(self):
        # our rook a1 sees the black rook a8 up the empty a-file, so the black rook certainly sees a1
        board = FowBoard('r3k3/8/8/8/8/8/8/R3K3 w - - 0 1')
        view = observation(board, chess.WHITE)
        self.assertEqual((view[chess.A8], view[chess.A4], view[chess.E8]), ('r', '-', '?'))
        self.assertEqual(isx.certainly_seen(view, chess.WHITE), chess.BB_A1)
        # an unseen square on the line blocks it; an enemy piece that is not shown cannot see anything
        self.assertEqual(isx.certainly_seen(view_with(view, {chess.A4: '?'}), chess.WHITE), 0)
        self.assertEqual(isx.certainly_seen(view_with(view, {chess.A8: '?'}), chess.WHITE), 0)
        # pawns attack forward-diagonally only (a black pawn b3 attacks a2 and c2, never a1)
        board = FowBoard('4k3/8/8/8/8/1p6/P1P5/R3K3 w - - 0 1')
        seen = isx.certainly_seen(observation(board, chess.WHITE), chess.WHITE)
        self.assertEqual(seen & (chess.BB_A2 | chess.BB_C2 | chess.BB_A1), chess.BB_A2 | chess.BB_C2)

    def test_staleness_tracker(self):
        tracker = isx.Staleness(chess.WHITE)
        seen_view = observation(FowBoard('r3k3/8/8/8/8/8/8/R3K3 w - - 0 1'), chess.WHITE)
        hidden_view = view_with(seen_view, {chess.A8: '?'})
        tracker.observe(4, seen_view)
        self.assertEqual(tracker.plies(chess.A1, 6), 2)
        tracker.observe(5, hidden_view)  # not seen again: the old ply stays
        self.assertEqual(tracker.plies(chess.A1, 9), 5)
        self.assertEqual(tracker.plies(chess.E1, 9), isx.NEVER)
        tracker.moved(FowBoard('r3k3/8/8/8/8/8/8/R3K3 w - - 0 1'), chess.Move.from_uci('a1a2'))
        self.assertEqual(tracker.plies(chess.A1, 9), isx.NEVER)
        # castling resets the king and the rook; a piece that left its square is dropped at the next view
        tracker = isx.Staleness(chess.WHITE)
        board = FowBoard('4k3/8/8/8/8/8/8/4K2R w K - 0 1')
        tracker.last = {chess.E1: 3, chess.H1: 3, chess.A1: 1}
        tracker.moved(board, chess.Move.from_uci('e1g1'))
        self.assertEqual(tracker.last, {chess.A1: 1})
        tracker.observe(8, observation(board, chess.WHITE))  # no piece on a1 in this view
        self.assertNotIn(chess.A1, tracker.last)

    def classify(self, fen, uci, stale=isx.NEVER):
        board = FowBoard(fen)
        view = fastsearch.view(board, board.turn)
        cells, after = isx.reply_cells(board, chess.Move.from_uci(uci), view, lambda sq: stale, fastsearch.probe)
        return sorted(cells), board, after, view

    def test_reply_cells(self):
        require_library()
        # Black (the mover) cannot see our bishop b2 on the long diagonal
        fen = '4k3/7n/4p3/8/8/8/1B6/4K3 b - - 0 1'
        self.assertEqual(self.classify(fen, 'h7f6')[0], [2])         # knight walks in, never seen: walk_big 7+
        self.assertEqual(self.classify(fen, 'h7f6', stale=1)[0], [0])  # seen 1 ply ago: walk_big 0-2
        self.assertEqual(self.classify(fen, 'h7f6', stale=4)[0], [1])  # 3-6
        self.assertEqual(self.classify(fen, 'e6e5')[0], [5])         # a pawn: walk_pawn 7+
        self.assertEqual(self.classify(fen, 'e6e5', stale=2)[0], [3])
        self.assertEqual(self.classify(fen, 'h7g5')[0], [])          # not attacked
        # defended by the mover (pawn e7): the exchange loss is 3 - 3 = 0 -> no class
        self.assertEqual(self.classify('4k3/4p2n/8/8/8/8/1B6/4K3 b - - 0 1', 'h7f6')[0], [])
        # king steps into the hidden attack
        self.assertEqual(self.classify('8/8/4k3/8/8/8/1B6/4K3 b - - 0 1', 'e6e5')[0], [6])
        # th_quiet: a quiet black queen move checks our king g1 from b6, a square we cannot see
        cells, _, after, _ = self.classify('1q2k3/8/8/8/8/8/6PP/6K1 b - - 0 1', 'b8b6')
        self.assertEqual(cells, [8])
        self.assertTrue(fastsearch.probe(after)[2])
        # the same check by a capture is not th_quiet
        self.assertEqual(self.classify('1q2k3/8/1N6/8/8/8/6PP/6K1 b - - 0 1', 'b8b6')[0], [])

    def test_reply_cells_exchange_loss(self):
        """The walk classes use calib_walkin2's exchange loss (verifier P3-1): the moved piece's value if
        undefended, else its value minus the cheapest hidden attacker's; >= 3 walk_big, 1 to < 3 walk_pawn."""
        require_library()
        # a rook walks into the hidden bishop b2: undefended -> loss 5 (walk_big 7+); defended by the pawn e7
        # -> loss 5 - 3 = 2 (walk_pawn 7+)
        self.assertEqual(self.classify('4k3/8/7r/8/8/8/1B6/4K3 b - - 0 1', 'h6f6')[0], [2])
        self.assertEqual(self.classify('4k3/4p3/7r/8/8/8/1B6/4K3 b - - 0 1', 'h6f6')[0], [5])
        # one of the attackers is seen (the pawn g5, which the knight h7 could take): no walk class
        cells, _, _, view = self.classify('4k3/7n/8/6P1/8/8/1B6/4K3 b - - 0 1', 'h7f6')
        self.assertEqual((cells, view[chess.G5], view[chess.B2]), ([], 'P', '?'))

    def test_hidden_check_and_escape(self):
        require_library()
        board = FowBoard('8/8/8/4k3/8/8/1B6/4K3 b - - 0 1')  # our bishop b2 checks e5 unseen
        view = fastsearch.view(board, chess.BLACK)
        self.assertTrue(isx.in_hidden_check(board, view))
        self.assertFalse(isx.in_hidden_check(board, view_with(view, {chess.B2: 'B'})))
        for uci, escaped in (('e5e6', True), ('e5d4', False)):
            after = board.copy(stack=False)
            after.push(chess.Move.from_uci(uci))
            self.assertEqual(isx.escapes(after, chess.BLACK), escaped, uci)

    def test_replays_soundness_and_play_recipe(self):
        """certainly_seen never claims a square the enemy's stored view hides; the play recipe (stale_maps from the
        views up to the decision, at B1's ply, the moved piece reset) equals training's plies (the tracker also fed
        the view after our move) for every our-piece square the mover's view hides (the walk-in attackers)."""
        require_library()
        paths = sorted(glob.glob(str(LIVE / 'game_*.json')))[:12]
        if not paths:
            self.skipTest('no cached replays')
        marked = compared = 0
        for path in paths:
            frames = json.loads(Path(path).read_text())['frames']
            board = FowBoard()
            trackers = {side: isx.Staleness(side) for side in (chess.WHITE, chess.BLACK)}
            for j in range(len(frames) - 1):
                if j:
                    move = chess.Move.from_uci(frames[j]['move'])
                    trackers[board.turn].moved(board, move)
                    board.push(move)
                for side, key, other in ((chess.WHITE, 'white', 'black'), (chess.BLACK, 'black', 'white')):
                    trackers[side].observe(j, frames[j][key])
                    for square in chess.SquareSet(isx.certainly_seen(frames[j][key], side)):
                        self.assertNotEqual(frames[j][other][square], '?', (path, j, square))
                        marked += 1
                # our decision at frame j (us = side to move), a = the real move; training state after it
                us = board.turn
                move = chess.Move.from_uci(frames[j + 1]['move'])
                if not board.is_pseudo_legal(move):
                    break
                play = isx.stale_maps(trackers[us], board, [move], j)[0]
                train = isx.Staleness(us)
                train.last = dict(trackers[us].last)
                train.moved(board, move)
                b1 = board.copy(stack=False)
                b1.push(move)
                train.observe(j + 1, frames[j + 1]['white' if us == chess.WHITE else 'black'])
                mover_view = frames[j + 1]['black' if us == chess.WHITE else 'white']
                for square in chess.SquareSet(b1.occupied_co[us]):
                    if mover_view[square] == '?':
                        self.assertEqual(play.get(square, isx.NEVER), train.plies(square, j + 1), (path, j, square))
                        compared += 1
        self.assertGreater(marked, 500)
        self.assertGreater(compared, 2000)


class T2IdentityTests(unittest.TestCase):
    def test_clairvoyant_identity_through_isx(self):
        """T2: min_r max_a2 through isx.evaluate_world (policy 'clairvoyant') and isx.aggregate (key 'world') =
        fow_row(extra 2, fog_checks 0) on >= 600 (world, move) pairs, |delta| <= 1e-12."""
        require_library()
        rng = random.Random(5420)
        worlds = search_boards(5420, randoms=40, replays=40)
        rng.shuffle(worlds)
        settings = [(weights(fog_checks=0, cpp_extra=0), 520),
                    (weights(fog_checks=0, cpp_extra=0, leaf_vis=0.05, kd_qr=0.3, kd_minor=0.15), 100)]
        worst, pairs, start = 0.0, 0, 0
        for w0, wanted in settings:
            w2 = dict(w0, cpp_extra=2)
            done = 0
            for world in worlds[start:]:
                start += 1
                legal = list(world.generate_pseudo_legal_moves())
                moves = rng.sample(legal, min(3, len(legal)))
                outcomes, _ = isx.evaluate_world(world, moves, 0, [{} for _ in moves], None, None, w0, VALUES, {},
                                                 INF, policy='clairvoyant')
                found = isx.aggregate([outcomes], [1.0], moves, key='world')
                for j, move in enumerate(moves):
                    expected = fastsearch.row(world, [move], w2, VALUES, 0.0)[0][0]
                    got = found['q'][0][j]
                    worst = max(worst, abs(got - expected))
                    self.assertLessEqual(abs(got - expected), 1e-12, (world.fen(), move.uci()))
                    done += 1
                if done >= wanted:
                    break
            self.assertGreaterEqual(done, wanted)
            pairs += done
        print(f'\nT2 through isx.py: {pairs} (world, move) pairs, max |delta| {worst:.3g}')


class BoundsTests(unittest.TestCase):
    """fowcore's move-code bounds check (stage 2, verifier P3-3, the "move bounds" / "push bounds" blocks):
    fow_row and fow_push reject a code below 0 or with a promotion field above a queen (-1) before any search
    or push; every pseudo-legal code (move_codes(), fastsearch.encode) passes. That values and node counts did
    not change is shown by test_v37.RefTests (17-, 18- and 20-entry rows = safe_v35's library) and T2."""

    def test_bad_codes_rejected_good_codes_pass(self):
        require_library()
        board = FowBoard('4k3/1P6/8/8/8/8/8/4K3 w - - 0 1')  # b7-b8 with all four promotions
        codes = list(fastsearch.move_codes(board))
        self.assertEqual(sorted(code >> 12 for code in codes if code >> 12), [2, 3, 4, 5])
        self.assertEqual(sorted(codes), sorted(fastsearch.encode(m) for m in board.generate_pseudo_legal_moves()))
        params = fastsearch.params(search_settings(cpp_extra=0), VALUES)
        values, _ = fastsearch.row_codes(board, codes, params, INF)
        self.assertEqual(len(values), len(codes))
        promotion = next(code for code in codes if code >> 12) & 0xFFF
        for bad in (promotion | (6 << 12), promotion | (7 << 12), promotion | (15 << 12), -1, -(1 << 20)):
            with self.assertRaises(fastsearch.Unsupported):
                fastsearch.row_codes(board, codes[:1] + [bad], params, INF)
            out_words, scalars = (ctypes.c_uint64 * 10)(), (ctypes.c_int * 3)()
            self.assertEqual(fastsearch._lib.fow_push(fastsearch.words(board), 1, -1, 0, bad, out_words, scalars),
                             -1, bad)
        for code in codes:
            out_words, scalars = (ctypes.c_uint64 * 10)(), (ctypes.c_int * 3)()
            self.assertEqual(fastsearch._lib.fow_push(fastsearch.words(board), 1, -1, 0, code, out_words, scalars),
                             0, code)


class AggregateTests(unittest.TestCase):
    A = chess.Move.from_uci('e2e4')

    def outcomes(self, view_a1='a' * 64, missing=False):
        x = 'x' * 64
        w0 = ('replies', 'a' * 64, [(0.6, None, x, (1, 2), (0.5, -0.2)), (0.4, 1.0, None, (), ())])
        w1 = ('replies', view_a1, [(1.0, None, x, (1,) if missing else (1, 2),
                                    (-0.9,) if missing else (-0.9, 0.3))])
        return [[w0], [w1]]

    def test_pooling_and_formulas(self):
        found = isx.aggregate(self.outcomes(), [0.75, 0.25], [self.A])
        # I2 = (a, O_a, O_r) holds (w0, r0) and (w1, r0): sums b pi L = 0.45 x (0.5, -0.2) + 0.25 x (-0.9, 0.3)
        # = (0.0, -0.015): a2* = code 1 for both
        self.assertAlmostEqual(found['q'][0][0], 0.6 * 0.5 + 0.4 * 1.0, delta=1e-12)
        self.assertEqual(found['q'][1][0], 1.0 * -0.9)
        expected = 0.9 * (0.75 * 0.7 + 0.25 * -0.9) + 0.1 * -0.9
        self.assertAlmostEqual(found['values'][self.A], expected, delta=1e-12)
        self.assertEqual(found['groups'], 1)
        self.assertEqual(found['pooled'], 1.0)
        # per world and reply (no pooling): w1 takes code 2 (0.3)
        clear = isx.aggregate(self.outcomes(), [0.75, 0.25], [self.A], key='world')
        self.assertEqual(clear['q'][1][0], 0.3)
        self.assertAlmostEqual(found['fusion'][self.A], clear['values'][self.A] - found['values'][self.A],
                               delta=1e-12)
        # weights are renormalized: 3 : 1 gives the same as 0.75 : 0.25
        self.assertAlmostEqual(isx.aggregate(self.outcomes(), [3.0, 1.0], [self.A])['values'][self.A], expected,
                               delta=1e-12)

    def test_perfect_recall_and_missing_codes(self):
        # another observation after our own move: two information sets, no pooling
        found = isx.aggregate(self.outcomes(view_a1='b' * 64), [0.75, 0.25], [self.A])
        self.assertEqual((found['groups'], found['pooled']), (2, 0.0))
        self.assertEqual(found['q'][1][0], 0.3)
        # a code missing in a member counts -1 there: code 2 sums 0.45 x -0.2 + 0.25 x -1 < code 1's 0.0
        found = isx.aggregate(self.outcomes(missing=True), [0.75, 0.25], [self.A])
        self.assertEqual(found['q'][1][0], -0.9)
        # 'value' outcomes need no decision
        found = isx.aggregate([[('value', -1.0)], [('value', 0.5)]], [0.5, 0.5], [self.A])
        self.assertEqual([row[0] for row in found['q']], [-1.0, 0.5])
        self.assertAlmostEqual(found['values'][self.A], 0.9 * -0.25 + 0.1 * -1.0, delta=1e-12)

    def test_top_replies(self):
        m = [chess.Move.from_uci(u) for u in ('a2a3', 'b2b3', 'c2c3', 'd2d3', 'e2e3')]
        dist = [(m[0], 0.1), (m[1], 0.5), (m[2], 0.3), (m[3], 0.05), (m[4], 0.05)]
        kept = isx.top_replies(dist, 0.9, 8)
        self.assertEqual([x for x, _ in kept], [m[1], m[2], m[0]])  # 0.5 + 0.3 + 0.1 reaches 0.9
        self.assertAlmostEqual(sum(p for _, p in kept), 1.0, delta=1e-12)
        self.assertEqual([x for x, _ in isx.top_replies(dist, 0.9, 2)], [m[1], m[2]])
        # equal probabilities keep the model's order
        self.assertEqual([x for x, _ in isx.top_replies([(m[3], 0.25), (m[4], 0.25), (m[0], 0.5)], 0.6, 8)],
                         [m[0], m[3]])

    def test_calibrated(self):
        require_library()
        board = FowBoard('4k3/7n/4p3/8/8/8/1B6/4K3 b - - 0 1')
        view = fastsearch.view(board, chess.BLACK)
        moves = list(board.generate_pseudo_legal_moves())
        pairs = [(move, 1.0 / len(moves)) for move in moves]
        factors = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.3, 4.0, 1.5]
        dist = dict(isx.calibrated(board, pairs, view, lambda sq: isx.NEVER, factors))
        self.assertAlmostEqual(sum(dist.values()), 1.0, delta=1e-12)
        self.assertAlmostEqual(dist[chess.Move.from_uci('h7f6')] / dist[chess.Move.from_uci('h7g5')], 0.7, delta=1e-12)
        self.assertAlmostEqual(dist[chess.Move.from_uci('e6e5')] / dist[chess.Move.from_uci('h7g5')], 0.9,
                               delta=1e-12)
        # escape_hidden (as in training): in a check by the unseen bishop b2, every king move that ends the
        # check gets f[escape_hidden]; the two steps along the diagonal walk into it again (king_hidden)
        board = FowBoard('8/8/8/4k3/8/8/1B6/4K3 b - - 0 1')
        moves = list(board.generate_pseudo_legal_moves())
        pairs = [(move, 1.0 / len(moves)) for move in moves]
        dist = dict(isx.calibrated(board, pairs, fastsearch.view(board, chess.BLACK), lambda sq: isx.NEVER, factors))
        self.assertEqual(len(dist), 8)
        for uci in ('e5e6', 'e5d6', 'e5f5', 'e5d5', 'e5f4', 'e5e4'):
            self.assertAlmostEqual(dist[chess.Move.from_uci(uci)] / dist[chess.Move.from_uci('e5d4')], 4.0 / 0.3,
                                   delta=1e-9)
        self.assertAlmostEqual(dist[chess.Move.from_uci('e5f6')], dist[chess.Move.from_uci('e5d4')], delta=1e-15)
        # a reply that captures our king gets probability 1
        board = FowBoard('4k3/8/8/8/8/8/3q4/4K3 b - - 0 1')
        pairs = [(move, 0.1) for move in board.generate_pseudo_legal_moves()]
        dist = isx.calibrated(board, pairs, fastsearch.view(board, chess.BLACK), lambda sq: isx.NEVER, factors)
        self.assertEqual(dist, [(chess.Move.from_uci('d2e1'), 1.0)])


# ---------------------------------------------------------------- the hook (bot.isx_decision)

POOLED_A = '7k/6pp/8/8/7R/2n5/P3PPPP/6KR w - - 0 11'
POOLED_B = '7k/6pp/b7/8/7R/8/P3PPPP/6KR w - - 0 11'


class Result:
    def __init__(self, values):
        self.values = values


class Belief:
    def __init__(self, boards, weights):
        self.particles = boards
        self.weights = weights
        self.side = chess.WHITE  # bot.ledger_lead reads the side and the capture ledger
        self.captured, self.promoted = Counter(), Counter()

    def _weights(self):
        return self.weights


class Tracker:
    def __init__(self, ply):
        self.ply = ply


class SerialPool:
    """A stand-in for workers.Pool: isx_rows computes each world in this process with the test engine."""

    def __init__(self, fail=None, keep=None):
        self.fail, self.keep, self.closed, self.jobs = fail, keep, False, []

    def isx_rows(self, jobs, deadline):
        self.jobs = list(jobs)
        if self.fail is not None:
            raise self.fail
        out = []
        for i, job in enumerate(jobs):
            if self.keep is not None and i >= self.keep:
                out.append(None)
                continue
            out.append(engine().world(job, deadline)[0])
        return out, 0

    def close(self):
        self.closed = True


class HookTests(unittest.TestCase):
    def setUp(self):
        engine()
        self.saved = (bot.ISX, bot.POOL, dict(bot.WEIGHTS))
        bot.WEIGHTS.update(V35, isx=1)
        self.worlds = [FowBoard(POOLED_A), FowBoard(POOLED_B)]
        bot.ISX = isx.Game(chess.WHITE)
        self.board = FowBoard(POOLED_A)
        self.moves = [chess.Move.from_uci(u) for u in ('h4h5', 'a2a3', 'h4h3', 'h4h6', 'a2a4', 'h4g4', 'h4f4')]

    def tearDown(self):
        bot.ISX, bot.POOL = self.saved[0], self.saved[1]
        bot.WEIGHTS.clear()
        bot.WEIGHTS.update(self.saved[2])

    def call(self, pool, worlds=None, remaining=120.0, eligible=None, seconds=5.0, scores=None, rng=None):
        bot.POOL = pool
        worlds = worlds or self.worlds
        eligible = eligible or self.moves
        scores = scores or {m: 0.01 * (len(eligible) - i) for i, m in enumerate(eligible)}
        values = {m: -0.25 for m in eligible}
        combined = {m: scores[m] + 4.0 * values[m] for m in eligible}
        ordered = sorted(eligible, key=combined.get, reverse=True)
        rng = rng or random.Random(11)
        belief = Belief(worlds * 8, [1.0 / (8 * len(worlds))] * (8 * len(worlds)))
        out = bot.isx_decision(belief, Tracker(20), self.board, eligible, ordered, combined, scores,
                               dict.fromkeys(eligible, 0.0), {}, Result(values), remaining,
                               time.monotonic() + seconds, rng)
        return out, ordered, combined

    def test_conditions(self):
        pool = SerialPool()
        for kwargs in ({'remaining': 60.0}, {'eligible': self.moves[:1]}, {'seconds': 0.3}):
            (ordered, combined, info), before, _ = self.call(pool, **kwargs)
            self.assertIsNone(info, kwargs)
            self.assertEqual(ordered, before)
        self.assertEqual((bot.ISX.eligible, bot.ISX.counted), (0, 0))
        self.assertEqual(pool.jobs, [])

    def test_counted_decision(self):
        bot.WEIGHTS['isx_min_worlds'] = 2  # two distinct worlds here (the bot's default is 8)
        rng = random.Random(11)
        state = rng.getstate()
        (ordered, combined, info), before, before_combined = self.call(SerialPool(), rng=rng)
        self.assertEqual(rng.getstate(), state)  # the hook leaves the random state as it was
        self.assertTrue(info['counted'])
        self.assertEqual((bot.ISX.eligible, bot.ISX.counted), (1, 1))
        a0 = before[:6]
        self.assertEqual(info['a0'], a0)
        self.assertEqual(sorted(ordered, key=a0.index), a0)  # the choice stays inside A0
        self.assertEqual(ordered, sorted(a0, key=combined.get, reverse=True))
        for move in a0:
            v = 0.5 * info['v_isx'][move] + 0.5 * info['v_pimc'][move]
            self.assertAlmostEqual(combined[move], info['scores'][move] + 4.0 * v, delta=1e-12)
        self.assertEqual(info['pimc_choice'], random.Random(11).choice(
            isx.near_tie(before, before_combined, bot.WEIGHTS['pimc_margin'], bot.WEIGHTS['pimc_choices'])))
        self.assertEqual(info['k'], 2)  # duplicates are merged: 2 distinct worlds of 16 particles
        self.assertGreater(info['v_isx'][chess.Move.from_uci('h4h3')], info['v_isx'][chess.Move.from_uci('h4h5')])
        note = bot.isx_note(info, ordered[0])
        self.assertRegex(note, r'^ isx=2/6 I2=\d+ pooled=[01]\.\d\d dV=[+-]\d\.\d{3} chg=[01] isx_ms=\d+$')
        self.assertEqual(bot.ISX.counters(), ' isx_n=1/1 isx_few=0')  # 2 worlds >= isx_min_worlds 2

    def test_too_few_worlds_keeps_pimc(self):
        (ordered, combined, info), before, before_combined = self.call(SerialPool())  # 2 < isx_min_worlds 8
        self.assertFalse(info['counted'])
        self.assertEqual((ordered, combined), (before, before_combined))
        self.assertEqual(bot.ISX.counters(), ' isx_n=0/1 isx_few=1')  # 2 distinct worlds < 8
        self.assertEqual(info['note'], f" isx=2/6 isx_w=2 isx_ms={1000 * info['seconds']:.0f}")
        self.assertEqual(info['note'][:9], ' isx=2/6 ')
        bot.WEIGHTS['isx_min_worlds'] = 2
        (_, _, info), _, _ = self.call(SerialPool(keep=1))  # only the first world complete
        self.assertEqual((info['k'], info['counted']), (1, False))

    def test_worker_exception_turns_isx_off(self):
        (ordered, combined, info), before, before_combined = self.call(SerialPool(fail=workers.WorkerError('boom')))
        self.assertEqual((ordered, combined), (before, before_combined))
        self.assertEqual(bot.ISX.off, 'exception')
        self.assertEqual(bot.ISX.counters(), ' isx_n=0/1 isx_few=1 isx_off')
        (_, _, info), _, _ = self.call(SerialPool())  # stays off: still eligible, never counted
        self.assertEqual(info['note'], ' isx=off')
        self.assertEqual(bot.ISX.counters(), ' isx_n=0/2 isx_few=1 isx_off')  # off: worlds not looked at

    def test_broken_pool_is_closed(self):
        pool = SerialPool(fail=workers.PoolBroken('gone'))
        (ordered, _, info), before, _ = self.call(pool)
        self.assertEqual(ordered, before)
        self.assertTrue(pool.closed)
        self.assertIsNone(bot.POOL)
        self.assertIsNotNone(bot.ISX.off)


WORKER_CHECK = r'''
import json, sys, time
sys.dont_write_bytecode = True
import chess
import bot, fastsearch, isx, workers
from referee import FowBoard
if not fastsearch.load():
    raise SystemExit(f'fowcore not loaded: {fastsearch.error()}')
fens, values, inf = json.loads(sys.argv[1]), {int(k): v for k, v in json.loads(sys.argv[2]).items()}, float('inf')
pool = workers.Pool(2)  # as bot.main(): the workers fork before any ONNX session exists in this process
report = {}
try:
    moves = [chess.Move.from_uci(u) for u in ('h4h5', 'h4h3', 'a2a3')]
    search = {name: bot.WEIGHTS[name] for name in bot.ISX_SEARCH_KEYS}
    settings = {'isx_mass': 0.9, 'isx_replies': 8}
    jobs = [(FowBoard(fen), moves, 20, [{}, {}, {}], search, dict(values), settings) for fen in fens]
    try:  # an 'isx' job before 'init_isx'
        pool.isx_rows(jobs[:1], inf)
        report['before_init'] = 'answered'
    except workers.WorkerError:
        report['before_init'] = 'WorkerError'
    pool.isx_init_send({'calib': str(isx.CALIB_FILE), 'threads': 1})
    report['init'] = pool.isx_init_wait(30.0)
    results, report['nodes'] = pool.isx_rows(jobs, inf)
    engine = isx.Engine({'threads': 1})  # the serial reference, made after the fork (as in the workers)
    report['equal'] = [result == engine.world(job, inf)[0] for result, job in zip(results, jobs)]
    rows, _ = pool.rows([FowBoard(fens[0])], moves[:1], inf, dict(bot.WEIGHTS), values)  # the PIMC kind still works
    report['pimc_row'] = len(rows[0])
    report['late'] = pool.isx_rows(jobs, time.monotonic() - 1.0)  # nothing is sent after the deadline
    pool.isx_init_send({'calib': str(isx.CALIB_FILE), 'net': 'policy.onnx', 'threads': 1})
    report['bad_init'] = pool.isx_init_wait(30.0)
finally:
    pool.close()
print(json.dumps(report))
'''


class WorkerTests(unittest.TestCase):
    """A real workers.Pool, in a fresh process that forks its workers before any ONNX session exists (as
    bot.main does; this test process already holds the engine's session from other tests)."""

    def test_isx_messages(self):
        require_library()
        done = subprocess.run([sys.executable, '-B', '-c', WORKER_CHECK, json.dumps([POOLED_A, POOLED_B, POOLED_A]),
                               json.dumps({str(k): v for k, v in VALUES.items()})], cwd=HERE, capture_output=True,
                              text=True, timeout=300, env=dict(os.environ, OMP_NUM_THREADS='1'))
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        self.assertNotIn('multi-threaded', done.stderr)
        report = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(report['before_init'], 'WorkerError')  # a job without a working 'init_isx'
        self.assertEqual(len(report['init']), 2)
        self.assertTrue(all(ok for ok, _ in report['init']), report['init'])
        self.assertTrue(all('opp_policy.onnx' in text for _, text in report['init']))
        self.assertGreater(report['nodes'], 0)
        self.assertEqual(report['equal'], [True, True, True])  # the workers' results = the serial computation
        self.assertEqual(report['pimc_row'], 1)
        self.assertEqual(report['late'], [[None, None, None], 0])
        self.assertFalse(any(ok for ok, _ in report['bad_init']))  # a reply model other than the calibrated one
        self.assertIn('not the calibrated reply model', report['bad_init'][0][1])


# ---------------------------------------------------------------- the bot process

def sets(values):
    out = []
    for name, value in values.items():
        out += ['--set', f'{name}={value}']
    return out


def play_game(extra, moves=10, seed=3):
    """The bot (White) against a seeded random opponent, through the referee's observations: (stdout lines,
    stderr). The opponent avoids leaving its king en prise when it can."""
    process = subprocess.Popen([sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1', *extra],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               cwd=HERE)
    watchdog = threading.Timer(240, process.kill)
    watchdog.start()
    rng = random.Random(seed)
    board = FowBoard()
    out, clock = [], 180.0
    try:
        process.stdin.write('fow\nw 180 2\n')
        process.stdin.flush()
        out.append(process.stdout.readline().strip())
        for _ in range(moves):
            process.stdin.write(observation(board, chess.WHITE) + f'\n{clock:.1f}\n')
            process.stdin.flush()
            started = time.monotonic()
            line = process.stdout.readline().strip()
            clock = clock - (time.monotonic() - started) + 2.0
            out.append(line)
            board.push(chess.Move.from_uci(line.split()[1]))
            process.stdin.write(observation(board, chess.WHITE) + '\n')
            if board.king(chess.BLACK) is None or board.is_attacked_by(chess.WHITE, board.king(chess.BLACK)):
                break
            replies = list(board.generate_pseudo_legal_moves())
            safe = []
            for reply in replies:
                board.push(reply)
                king = board.king(chess.BLACK)
                if king is not None and not board.is_attacked_by(chess.WHITE, king):
                    safe.append(reply)
                board.pop()
            board.push(rng.choice(safe or replies))
            if board.king(chess.WHITE) is None or board.is_attacked_by(chess.BLACK, board.king(chess.WHITE)):
                break
        process.stdin.close()
        process.stdin = None
        rest, err = process.communicate(timeout=60)
    except Exception:
        process.kill()
        raise
    finally:
        watchdog.cancel()
    return out + [line for line in rest.splitlines() if line.strip()], err


class ProtocolTests(unittest.TestCase):
    def check_stdout(self, out):
        self.assertEqual(out[0], 'ready')
        self.assertGreaterEqual(len(out), 4)
        for line in out[1:]:
            self.assertRegex(line, r'^move [a-h][1-8][a-h][1-8][qrbn]?$')

    def test_isx_on(self):
        require_library()
        out, err = play_game(sets(dict(V35, isx=1)))
        self.check_stdout(out)
        self.assertNotIn('Traceback', err)
        self.assertEqual(err.count('[safe_v37] isx init ok: pid '), 2, err[-3000:])
        # with ISX3 on, the isx weights follow at the end of the weights line (the ZIP check reads that line)
        self.assertIn(' opp_net=1 isx=1 isx_moves=6 isx_worlds=32 isx_min_worlds=8 isx_replies=8 isx_mass=0.9 '
                      'isx_lambda=0.5 isx_min_clock=60\n', err)
        lines = [line for line in err.splitlines() if '] move ' in line]
        self.assertEqual(len(lines), len(out) - 1)
        counters = [tuple(map(int, line.split(' isx_n=')[1].split()[0].split('/'))) for line in lines]
        self.assertEqual([c for c, _ in counters], sorted(c for c, _ in counters))  # cumulative
        self.assertGreater(counters[-1][1], 0)
        self.assertGreater(sum(' isx=' in line and ' dV=' in line for line in lines), 0)
        self.assertNotIn('isx_off', err)
        # the M-ISX health gate (tools/isx_gate.py) reads these counters from the referee's 16 KiB stderr tail
        gate = ROOT / 'tools' / 'isx_gate.py'
        if gate.is_file():
            tail = err.encode('utf-8')[-16384:].decode('utf-8', 'replace')
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'game_0000.json'
                path.write_text(json.dumps({'white': 'safe_v37', 'black': 'random', 'result': '*', 'frames': [],
                                            'privateDiagnostics': {'white': tail, 'black': 'x\n'}}))
                done = subprocess.run([sys.executable, '-B', str(gate), str(path)], capture_output=True, text=True,
                                      timeout=60)
            self.assertIn(f'isx_n={counters[-1][0]}/{counters[-1][1]}', done.stdout, done.stdout + done.stderr)
            # plan Amendment 1: the gate's rule is counted / (eligible - isx_few) >= 0.9
            counted, eligible = counters[-1]
            judged = eligible - int(lines[-1].split(' isx_few=')[1].split()[0])
            self.assertEqual(done.returncode, 0 if judged > 0 and counted >= 0.9 * judged else 1, done.stdout)

    def test_isx_off(self):
        require_library()
        out, err = play_game(sets(V35), moves=4)
        self.check_stdout(out)
        # isx=0: safe_v35's weights line exactly (it ends with opp_net) and no ISX3 output at all
        self.assertIn('[safe_v37] weights: queen_grab=2 ', err)
        self.assertIn(' opp_clone_mix=0.75 opp_clone_eps=0.01 opp_net=1\n', err)
        for text in ('isx', ' isx=', 'isx_n=', 'isx init', 'isx off'):
            self.assertNotIn(text, err)


# ---------------------------------------------------------------- T4: isx=0 = safe_v35 on recorded decisions

REPLAY = r'''
import hashlib, json, random, sys
from pathlib import Path
folder, games_file, out_path = sys.argv[1:4]
sys.dont_write_bytecode = True
sys.path.insert(0, folder)
import chess, bot, clone_prior
sets, games = json.loads(Path(games_file).read_text())
for name, value in sets.items():
    bot.WEIGHTS[name] = float(value)
policy = clone_prior.load_policy() if bot.WEIGHTS['prior_weight'] else None
def seed(*parts):
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:16], 16)
out = []
for path, seat, limit in games:
    replay = json.loads(Path(path).read_text())
    side = seat == 'white'
    tracker = bot.ObservationTracker(side)
    bot.ADVISOR = clone_prior.Advisor(side, policy) if policy is not None else None
    belief = bot.BeliefTracker(side, max_particles=int(bot.WEIGHTS['particles']), rng=random.Random(seed(path, seat)),
                               keep_reserve=bool(bot.WEIGHTS['keep_reserve']))
    my_moves = count = 0
    for ply, frame in enumerate(replay['frames'][:-1]):
        if ply > 0 and ((ply - 1) % 2 == 0) == side:
            move = chess.Move.from_uci(frame['move'])
            tracker.record_move(move)
            belief.record_our_move(move)
            my_moves += 1
        view = frame[seat]
        tracker.observe(view)
        if bot.ADVISOR is not None:
            bot.ADVISOR.observe(view)
        belief.rng.seed(seed(path, seat, ply, 'belief'))
        belief.observe(view, deadline=None)
        if (ply % 2 == 0) != side:
            continue
        saved = belief.rng.getstate()
        belief.rng.seed(seed(path, seat, ply, 'decision'))
        move, note = bot.choose_move(tracker, belief, random.Random(seed(path, seat, ply)), my_moves, 180.0,
                                     budget=None, increment=2.0)
        belief.rng.setstate(saved)
        out.append([Path(path).name, seat, ply, move.uci() if move else None, note])
        count += 1
        if count >= limit:
            break
Path(out_path).write_text(json.dumps({'decisions': out, 'isx_imported': 'isx' in sys.modules}))
'''


def our_games(version=25, per_game=25, decisions=520):
    """[(replay path, our seat, decision limit)] of our cached arena games of one version (v25 = safe_v35)."""
    chosen, total = [], 0
    for path in sorted(glob.glob(str(LIVE / 'game_*.json'))):
        game = json.loads(Path(path).read_text())
        seat = 'white' if game['whitePlayerId'] == TEAM else 'black'
        if game.get(seat + 'Version') != version or len(game['frames']) < 30:
            continue
        chosen.append((path, seat, per_game))
        total += min(per_game, (len(game['frames']) - 1) // 2)
        if total >= decisions:
            break
    return chosen


class T4Tests(unittest.TestCase):
    def test_isx_off_equals_safe_v35(self):
        """T4: >= 500 recorded decisions, deterministic mode, V35 settings: the same moves and notes."""
        require_library()
        if not (BASE / 'libfowcore.so').is_file():
            self.skipTest('bots/safe_v35/libfowcore.so missing')
        games = our_games()
        if not games:
            self.skipTest('no cached safe_v35 arena games')
        settings = dict(V35, deterministic=1)
        with tempfile.TemporaryDirectory() as tmp:
            spec = Path(tmp) / 'games.json'
            spec.write_text(json.dumps([settings, games]))
            procs = {}
            for name, folder in (('v35', BASE), ('v37', HERE)):
                procs[name] = subprocess.Popen([sys.executable, '-B', '-c', REPLAY, str(folder), str(spec),
                                                str(Path(tmp) / f'{name}.json')], cwd=folder,
                                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                               env=dict(os.environ, OMP_NUM_THREADS='1'))
            for name, proc in procs.items():
                _, err = proc.communicate(timeout=3600)
                self.assertEqual(proc.returncode, 0, err[-3000:])
            v35 = json.loads((Path(tmp) / 'v35.json').read_text())
            v37 = json.loads((Path(tmp) / 'v37.json').read_text())
        self.assertGreaterEqual(len(v35['decisions']), 500)
        self.assertEqual(v37['decisions'], v35['decisions'])
        self.assertFalse(v37['isx_imported'])
        pimc = sum(' PIMC=' in d[4] for d in v35['decisions'])
        print(f'\nT4: {len(v35["decisions"])} decisions ({pimc} PIMC) of {len(games)} safe_v35 arena games: '
              f'safe_v37 isx=0 = safe_v35 (moves and notes)')


# ---------------------------------------------------------------- T5: hand-built cases

AMBUSH = '3r2k1/5ppp/8/q7/8/8/1B3PPP/2R2R1K w - - 0 20'  # root ply 38
CASES = {
    'ambush': {'fens': [AMBUSH], 'weights': [1.0], 'ply': 38, 'moves': ['c1c3', 'g2g3']},
    'pooled': {'fens': [POOLED_A, POOLED_B], 'weights': [0.5, 0.5], 'ply': 20, 'moves': ['h4h5', 'a2a3', 'h4h3']},
}


def pimc_values(worlds, move):
    """V_PIMC of one move as bot.choose_move computes it: 0.9 weighted mean + 0.1 min of the world rows."""
    rows = [fastsearch.row(world, [move], bot.WEIGHTS, bot.VALUES, 0.0)[0][0] for world, _ in worlds]
    total = sum(b for _, b in worlds)
    return 0.9 * sum(b * v for (_, b), v in zip(worlds, rows)) / total + 0.1 * min(rows)


def evaluate_case(case):
    """{move uci: (V_isx, V_PIMC, dV, fusion)} and the details of one T5 case (V35's search settings)."""
    eng = engine()
    worlds = [(FowBoard(fen), b) for fen, b in zip(case['fens'], case['weights'])]
    moves = [chess.Move.from_uci(u) for u in case['moves']]
    outcomes = [isx.evaluate_world(w, moves, case['ply'], [{} for _ in moves], eng.model, eng.factors,
                                   search_settings(), VALUES, SETTINGS, INF)[0] for w, _ in worlds]
    found = isx.aggregate(outcomes, [b for _, b in worlds], moves)
    out = {}
    for move in moves:
        vp = pimc_values(worlds, move)
        vi = found['values'][move]
        out[move.uci()] = (vi, vp, vi - vp, found['fusion'][move])
    return out, outcomes, worlds


def top_reply(case, fen_index, uci):
    """The most likely reply (calibrated) after our move `uci` in world fen_index: (move, probability)."""
    eng = engine()
    board = FowBoard(case['fens'][fen_index])
    board.push(chess.Move.from_uci(uci))
    eng.model.ply = case['ply'] + 1
    dist = isx.calibrated(board, eng.model(board), fastsearch.view(board, board.turn), lambda sq: isx.NEVER,
                          eng.factors)
    return max(dist, key=lambda item: item[1])


class T5Tests(unittest.TestCase):
    def test_ambush(self):
        values, _, _ = evaluate_case(CASES['ambush'])
        vi, vp, dv, _ = values['c1c3']
        self.assertGreater(dv, 0.05, values)
        self.assertEqual(vp, 0.0)  # PIMC: the clairvoyant queen never takes the guarded rook
        move, p = top_reply(CASES['ambush'], 0, 'c1c3')
        self.assertEqual(move.uci(), 'a5c3')  # Qxc3 is his most likely reply (Bxc3 wins the queen)
        print(f'\nT5 ambush c1c3: V_isx {vi:+.3f} V_PIMC {vp:+.3f} dV {dv:+.3f} (Qxc3 {p:.2f})')

    def test_pooled_hidden_check_and_scouting(self):
        values, _, _ = evaluate_case(CASES['pooled'])
        blind, scout = values['h4h5'], values['h4h3']
        self.assertLess(blind[2], 0.0, values)        # a pooled hidden check: dV < 0
        self.assertGreater(blind[3], 0.1, values)     # because a2 is pooled (fusion)
        self.assertLess(values['a2a3'][2], 0.0, values)
        self.assertEqual(scout[1], blind[1])          # PIMC values the scouting move the same
        self.assertGreater(scout[0], blind[0] + 0.1, values)  # ISX3: it goes up
        self.assertGreater(scout[2], 0.0, values)     # ... also against its own PIMC value
        self.assertLess(abs(scout[3]), 1e-12)         # no pooling cost after scouting
        self.assertGreater(scout[2], blind[2])
        for index, captor in ((0, 'c3e2'), (1, 'a6e2')):
            self.assertEqual(top_reply(CASES['pooled'], index, 'h4h5')[0].uci(), captor)
        print(f'\nT5 pooled hidden check h4h5: dV {blind[2]:+.3f} (pooling cost {blind[3]:.3f}); scouting h4h3: '
              f'V_isx {scout[0]:+.3f} vs {blind[0]:+.3f}, V_PIMC {scout[1]:+.3f} both')

    def test_pictures_render(self):
        for name, svg in pictures().items():
            ElementTree.fromstring(svg)  # well-formed
            self.assertIn('<svg', svg)


# ---------------------------------------------------------------- T5 pictures (SVG)

SQ, TOP = 34, 70
LIGHT, DARK, FOG, INK = '#F1EFE8', '#B4B2A9', '#5F5E5A', '#2C2C2A'
GLYPH = {'k': '♚', 'q': '♛', 'r': '♜', 'b': '♝', 'n': '♞', 'p': '♟',
         'K': '♔', 'Q': '♕', 'R': '♖', 'B': '♗', 'N': '♘', 'P': '♙'}


def square_xy(x0, square):
    return x0 + chess.square_file(square) * SQ, TOP + (7 - chess.square_rank(square)) * SQ


def draw_board(x0, title, board, view=None, arrows=()):
    """One board: the fog of `view` (grey), the pieces of `board` (pieces in that fog drawn faint), arrows
    [(from, to, colour)]."""
    out = [f'<text class="h" x="{x0 + 4 * SQ}" y="{TOP - 14}" text-anchor="middle">{escape(title)}</text>']
    for square in chess.SQUARES:
        x, y = square_xy(x0, square)
        colour = DARK if (chess.square_file(square) + chess.square_rank(square)) % 2 == 0 else LIGHT
        out.append(f'<rect x="{x}" y="{y}" width="{SQ}" height="{SQ}" fill="{colour}"/>')
        if view is not None and view[square] == '?':
            out.append(f'<rect x="{x}" y="{y}" width="{SQ}" height="{SQ}" fill="{FOG}" opacity="0.55"/>')
        piece = board.piece_at(square)
        if piece is not None:
            faint = view is not None and view[square] == '?'
            out.append(f'<text class="p" x="{x + SQ // 2}" y="{y + SQ // 2 + 1}" text-anchor="middle" '
                       f'dominant-baseline="central" opacity="{0.55 if faint else 1.0}">{GLYPH[piece.symbol()]}'
                       f'&#xFE0E;</text>')
    for i in range(8):
        out.append(f'<text class="s" x="{x0 - 9}" y="{TOP + i * SQ + SQ // 2}" text-anchor="middle" '
                   f'dominant-baseline="central">{8 - i}</text>')
        out.append(f'<text class="s" x="{x0 + i * SQ + SQ // 2}" y="{TOP + 8 * SQ + 12}" '
                   f'text-anchor="middle">{"abcdefgh"[i]}</text>')
    for start, end, colour in arrows:
        (x1, y1), (x2, y2) = square_xy(x0, start), square_xy(x0, end)
        out.append(f'<line x1="{x1 + SQ / 2}" y1="{y1 + SQ / 2}" x2="{x2 + SQ / 2}" y2="{y2 + SQ / 2}" '
                   f'stroke="{colour}" stroke-width="4" stroke-linecap="round" opacity="0.8" '
                   f'marker-end="url(#head-{colour[1:]})"/>')
    return out


def svg_page(title, boards, lines, width=880):
    """boards: [(title, board, view, arrows)]; lines: text lines under the boards."""
    height = TOP + 8 * SQ + 40 + 20 * len(lines)
    colours = sorted({colour for _, _, _, arrows in boards for _, _, colour in arrows})
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 {width} {height}" role="img">',
             f'<title>{escape(title)}</title>',
             '<style>.h{font:600 14px sans-serif;fill:#2C2C2A}.s{font:11px sans-serif;fill:#5F5E5A}'
             '.t{font:13px sans-serif;fill:#2C2C2A}.p{font-size:26px;fill:#2C2C2A}</style>',
             f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>', '<defs>']
    for colour in colours:
        parts.append(f'<marker id="head-{colour[1:]}" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="4" '
                     f'markerHeight="4" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{colour}"/></marker>')
    parts.append('</defs>')
    for i, (name, board, view, arrows) in enumerate(boards):
        parts += draw_board(30 + i * (8 * SQ + 70), name, board, view, arrows=arrows)
    for i, line in enumerate(lines):
        parts.append(f'<text class="t" x="24" y="{TOP + 8 * SQ + 40 + 20 * i}">{escape(line)}</text>')
    parts.append('</svg>')
    return '\n'.join(parts)


BLUE, RED = '#2F6FB0', '#C2410C'


def pictures():
    """The three T5 pictures: {file name: SVG text}."""
    sq = chess.parse_square
    out = {}
    values, _, _ = evaluate_case(CASES['ambush'])
    vi, vp, dv, _ = values['c1c3']
    board = FowBoard(AMBUSH)
    after = board.copy(stack=False)
    after.push(chess.Move.from_uci('c1c3'))
    move, p = top_reply(CASES['ambush'], 0, 'c1c3')
    out['task454_t5_ambush.svg'] = svg_page('T5 ambush', [
        ('Our view (we are White): Rc1-c3', board, observation(board, chess.WHITE), [(sq('c1'), sq('c3'), BLUE)]),
        ("Black's view after Rc3: b2 is fog to him", after, observation(after, chess.BLACK),
         [(sq('a5'), sq('c3'), RED), (sq('b2'), sq('c3'), BLUE)])], [
        'Our rook steps to c3. The black queen can take it, and Black cannot see our bishop b2 that guards c3.',
        f'Reply model: Qxc3 is his most likely reply (p = {p:.2f}); after Bxc3 we win the queen for the rook.',
        f'PIMC (clairvoyant opponent): V = {vp:+.3f}.  ISX3: V = {vi:+.3f}.  dV = {dv:+.3f} (test: dV > +0.05).'])
    values, _, _ = evaluate_case(CASES['pooled'])
    blind, scout = values['h4h5'], values['h4h3']
    a, b = FowBoard(POOLED_A), FowBoard(POOLED_B)
    view = observation(a, chess.WHITE)
    out['task454_t5_pooled_check.svg'] = svg_page('T5 pooled hidden check', [
        ('World A (50%): knight c3 can take e2 with check', a, view,
         [(sq('h4'), sq('h5'), BLUE), (sq('c3'), sq('e2'), RED)]),
        ('World B (50%): bishop a6 can take e2, covers f1', b, view,
         [(sq('h4'), sq('h5'), BLUE), (sq('a6'), sq('e2'), RED)])], [
        'We play Rh4-h5. In both worlds Black most likely takes our pawn e2 from the fog, and after it we see the',
        'same board in both worlds. In A we must play Kf1 (check by the knight); in B Kf1 walks into the bishop.',
        f'One second move must serve both worlds: pooling cost {blind[3]:.3f}.  PIMC (picks per world) '
        f'V = {blind[1]:+.3f}; ISX3 V = {blind[0]:+.3f}; dV = {blind[2]:+.3f} (test: dV < 0).'])
    out['task454_t5_scouting.svg'] = svg_page('T5 scouting move', [
        ('Scouting: Rh4-h3 looks along the 3rd rank', a, view, [(sq('h4'), sq('h3'), BLUE)]),
        ('After Rh3 we see c3 in world A (knight) or empty in B', b, view, [(sq('h4'), sq('h3'), BLUE)])], [
        'Rh4-h3 shows us whether the knight is on c3, before Black replies. After ...xe2 we then know which world',
        'we are in, and choose Kf1 only in world A. PIMC gives both rook moves the same value '
        f'({scout[1]:+.3f}): it always knows the world.',
        f'ISX3: Rh3 {scout[0]:+.3f} against Rh5 {blind[0]:+.3f} (pooling cost {scout[3]:.3f} vs {blind[3]:.3f}): '
        'the scouting move goes up.'])
    return out


def write_pictures():
    PICTURES.mkdir(exist_ok=True)
    for name, svg in pictures().items():
        (PICTURES / name).write_text(svg + '\n', encoding='utf-8')
        print(PICTURES / name)


if __name__ == '__main__':
    if sys.argv[1:] == ['pictures']:
        write_pictures()
    else:
        unittest.main()
