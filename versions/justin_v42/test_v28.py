"""safe_v28 tests (task 4.37): safe_v28 = safe_v25 + the P_TH term (fowcore fow_th, fastsearch.th_flags,
bot.th_shares and the choose_move hook; th_weight 0 by default). Plan: logs/task437_plan.md.

Run build.sh first (it makes libfowcore.so).
1. FilesTests: every file except bot.py, fastsearch.py, fowcore.cpp, README.md and the test files is
   byte-identical to safe_v25's; those three rebuild safe_v25's exactly from the documented changes.
   The inherited FilesTests / WeightsTests are skipped here: the chain is this exact rebuild plus
   safe_v25's own suite (which checks its own base, and so on).
2. WeightsTests: WEIGHTS equal safe_v25's plus th_weight 0.
3. ThFlagTests: fow_th equals a Python reference (pimc.hidden_check, python-chess moves) for every
   pseudo-legal move of random-game positions (castling, en passant, promotions) and of arena
   replay positions, plus non-pseudo-legal moves (-1).
4. SharesTests: th_shares over a weighted belief (flags 0/1 only; -1/-2 boards left out), a board
   fowcore rejects is skipped, the deadline / a missing library give None, the belief RNG is untouched.
5. HookTests: bot.choose_move (fixed mode) with th_weight 0 never calls th_shares and logs no pth;
   with th_weight > 0 the rule scores lose th_weight x P_TH (a heavy P_TH on the base choice moves
   the choice) and the note logs pth= / pth_min=. Codex 437a: P_TH gets at most TH_TIME_SHARE of the
   time left and an exception in it never escapes; the decision still passes the risk filter.
6. ProtocolTests: stdout only ready/move; the weights line ends with th_weight=0.
"""
import io
import json
import random
import subprocess
import sys
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import chess

import bot
import fastsearch
import pimc
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v25'
LIVE = HERE.parent.parent / 'data' / 'arena' / 'live'
CHANGED_FILES = {'bot.py', 'fastsearch.py', 'fowcore.cpp', 'README.md'}
# (safe_v28 text, safe_v25 text) per changed file, each new text occurs once
CHANGES = {
    'bot.py': [
    ('#!/usr/bin/env python3\n"""safe_v28: safe_v25 + the "hidden check exposure" term P_TH (task 4.37).\nFor each legal move, look at every possible board of the belief (by weight): after the move, does the opponent have a "non-capturing" move that, from a square we cannot see,\ngives check (fow_th in fowcore.cpp, same rules as the view of the referee)? The weight share of the boards where it does is called P_TH; the rule score subtracts\nth_weight x P_TH, so the few moves that avoid this exposure (blocking, staying on guard, lighting up the checking square, moving the king to a safe square) can get into the shortlist.\nBoards where the king can be captured right after the move are not counted (that is the job of the risk filter). th_weight defaults to 0 (the same as safe_v25);\nfirst it is checked on arena positions (decision bench), then A437 is played with --set th_weight=... as planned.\nWhy: in arena v17-20, after 7.4% of our moves the opponent had such a "quiet hidden check"; after it, the risk of losing the king is 30 times as high,\nand 71% of king losses went through it. The log line now also shows pth=<P_TH of the chosen move> pth_min=<smallest value> (when th_weight > 0).\n\nsafe_v25: safe_v23 + a search written in C++ (task 4.34), with exactly the same changes as safe_v24 (safe_v20 + C++ search).\nThe search on each possible board (our move -> best reply of the opponent -> capture extension) is now done in fowcore.cpp (fastsearch.py calls it via\n',
     '#!/usr/bin/env python3\n"""safe_v25: safe_v23 + a search written in C++ (task 4.34), with exactly the same changes as safe_v24 (safe_v20 + C++ search).\nThe search on each possible board (our move -> best reply of the opponent -> capture extension) is now done in fowcore.cpp (fastsearch.py calls it via\n'),
    ("    'cpp_extra': 2,\n    # safe_v28 (task 4.37): rule score -= th_weight x P_TH (th_shares). 0 = the base version.\n    'th_weight': 0.0,\n}\n",
     "    'cpp_extra': 2,\n}\n"),
    ("def log(message):\n    print(f'[safe_v28] {message}', file=sys.stderr, flush=True)\n\n",
     "def log(message):\n    print(f'[safe_v25] {message}', file=sys.stderr, flush=True)\n\n"),
    ('    return search.evaluate(eligible, value_worlds, risks, risk_worlds), eligible\n\n\n# safe_v28 (task 4.37, Codex 437a): P_TH may use at most this share of a decision\'s time left\nTH_TIME_SHARE = 0.2\n\n\ndef th_shares(belief, moves, deadline):\n    """safe_v28 (task 4.37): P_TH of each move, the belief weight of the boards where the opponent\n    then has a quiet hidden check (fastsearch.th_flags == 1) over the weight of the boards where\n    the flag is 0 or 1 (boards where the move is not pseudo-legal or hangs our king at once are left\n    out: the risk filter handles those). Every particle with its weight (belief.weighted_particles,\n    as the exact risk pass). Returns None when the C++ search is not loaded or the deadline passes\n    (the term is then skipped for this decision); a board fowcore rejects is skipped."""\n    if not fastsearch.available():\n        return None\n    moves = list(moves)\n    hit, total = [0.0] * len(moves), [0.0] * len(moves)\n    # weighted_particles() shuffles with the belief RNG when the weights differ; keep that RNG\n    # untouched, so the rest of the decision (its world draws) is the same with or without the term\n    rng = getattr(belief, \'rng\', None)\n    state = rng.getstate() if rng is not None else None\n    try:\n        pairs = belief.weighted_particles()\n    finally:\n        if state is not None:\n            rng.setstate(state)\n    try:\n        for world, weight in pairs:\n            board = world if not world.move_stack else world.copy(stack=False)\n            try:\n                flags = fastsearch.th_flags(board, moves, deadline)\n            except fastsearch.Unsupported:\n                continue\n            for i, flag in enumerate(flags):\n                if flag in (0, 1):\n                    total[i] += weight\n                    if flag == 1:\n                        hit[i] += weight\n    except fastsearch.Expired:\n        return None\n    return {move: hit[i] / total[i] if total[i] > 0 else 0.0 for i, move in enumerate(moves)}\n\n',
     '    return search.evaluate(eligible, value_worlds, risks, risk_worlds), eligible\n\n'),
    ("                        + rng.uniform(0, WEIGHTS['noise']))\n    # safe_v28 (task 4.37): minus th_weight x P_TH (the belief weight of boards where the opponent then\n    # has a quiet hidden check). th_weight 0: the base version. Skipped on its own deadline (at most\n    # TH_TIME_SHARE of the time left: the risk filter and the search need the rest), without C++ or on\n    # any error (Codex 437a: never an exception out of choose_move, never a rule move past the risk filter).\n    pth = None\n    if WEIGHTS['th_weight'] and scores and len(scores) == len(moves):\n        now = time.monotonic()\n        th_deadline = now + TH_TIME_SHARE * (deadline - now) if math.isfinite(deadline) else deadline\n        try:\n            pth = th_shares(belief, moves, th_deadline)\n        except Exception:\n            log('P_TH failed; no term this move:\\n' + traceback.format_exc())\n            pth = None\n        if pth is not None:\n            for move in scores:\n                scores[move] -= WEIGHTS['th_weight'] * pth[move]\n    ranked = sorted(scores, key=scores.get, reverse=True)\n",
     "                        + rng.uniform(0, WEIGHTS['noise']))\n    ranked = sorted(scores, key=scores.get, reverse=True)\n"),
    ("            extra += ' nosafe'\n        if pth is not None:  # safe_v28: P_TH of the chosen move and the smallest P_TH of the decision\n            extra += f' pth={pth.get(chosen, 0.0):.3f} pth_min={min(pth.values()):.3f}'\n        return chosen, (f'score={combined[chosen]:.2f} PIMC={result.worlds}/{len(value_worlds)} '\n",
     "            extra += ' nosafe'\n        return chosen, (f'score={combined[chosen]:.2f} PIMC={result.worlds}/{len(value_worlds)} '\n"),
    ("    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v28: safe_v25 + P_TH term)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n",
     "    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v25: v23 + C++ world search)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n"),
    ("        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'th_weight')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n",
     "        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n"),
],
    'fastsearch.py': [
    ("LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libfowcore.so')\nVERSION = 2  # safe_v28: fow_th (task 4.37)\n\n",
     "LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libfowcore.so')\nVERSION = 1\n\n"),
    ('        lib.fow_probe.restype = ctypes.c_int\n        lib.fow_th.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,\n                               ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,\n                               ctypes.c_double, ctypes.POINTER(ctypes.c_int)]\n        lib.fow_th.restype = ctypes.c_int\n        _lib = lib\n',
     '        lib.fow_probe.restype = ctypes.c_int\n        _lib = lib\n'),
    ('\ndef th_flags(board, moves, deadline):\n    """safe_v28 (task 4.37): fowcore\'s hidden-check exposure flag of each move (fow_th): -1 not\n    pseudo-legal, -2 our king can then be taken at once, 1 the opponent then has a non-capturing\n    reply that checks our king from a square we cannot see, else 0. `board` must be stack-free\n    (castling rights are cleaned as on a board without a move stack). Raises Expired when the\n    deadline passes first, Unsupported when fowcore rejects the board."""\n    moves = list(moves)\n    if not moves:\n        return []\n    codes = (ctypes.c_int * len(moves))(*(encode(move) for move in moves))\n    out = (ctypes.c_int * len(moves))()\n    status = _lib.fow_th(words(board), int(board.turn), ep_of(board), board.halfmove_clock,\n                         codes, len(moves), float(deadline), out)\n    if status == 1:\n        raise Expired\n    if status != 0:\n        raise Unsupported(status)\n    return list(out)\n\n\ndef moves(board, captures_only=False):\n',
     '\ndef moves(board, captures_only=False):\n'),
],
    'fowcore.cpp': [
    ('// capture search (no stand pat on those plies: the side to move must move).\n// safe_v28 (task 4.37): fow_th, the hidden-check exposure flags of our moves (fow_version 2).\n//\n',
     '// capture search (no stand pat on those plies: the side to move must move).\n//\n'),
    ('\nint fow_version() { return 2; }  // safe_v28: fow_th\n\n',
     '\nint fow_version() { return 1; }\n\n'),
    ('    *nodes = s.nodes;\n    return 0;\n}\n\n// safe_v28 (task 4.37): hidden-check exposure flags of our candidate moves (P_TH in bot.py).\n// For each move m of the side to move ("we"), out[i] is:\n//   -1  m is not pseudo-legal here;\n//   -2  after m our king can be taken at once (the risk filter\'s case, left out of P_TH);\n//    0  after m we can take their king (or it is gone), or no opponent reply below gives a check;\n//    1  some opponent non-capturing pseudo-legal reply attacks our king and we see none of the\n//       attackers (hidden_check(child, opponent), the referee\'s view rule): a quiet hidden check.\n// Returns 0 when every flag is final, 1 when the deadline passed first (no flag counts), -1 on bad\n// input. deadline: CLOCK_MONOTONIC seconds, <= 0: none.\nint fow_th(const uint64_t* words, int turn, int ep, int halfmove, const int* moves, int count,\n           double deadline, int* out) {\n    Board b;\n    if (!load_board(b, words, turn, ep, halfmove) || count < 0) return -1;\n    MoveList legal;\n    gen_moves(b, legal, false);\n    int side = b.turn;\n    for (int i = 0; i < count; ++i) {\n        if (deadline > 0.0 && monotonic_now() >= deadline) return 1;\n        Move m = moves[i];\n        bool pseudo_legal = false;\n        for (int j = 0; j < legal.n; ++j)\n            if (legal.m[j] == m) {\n                pseudo_legal = true;\n                break;\n            }\n        if (!pseudo_legal) {\n            out[i] = -1;\n            continue;\n        }\n        Board after = b;\n        push(after, m);  // the opponent to move\n        int their_king = king_square(after, !side);\n        if (their_king < 0 || attacked_by(after, side, their_king)) {\n            out[i] = 0;\n            continue;\n        }\n        int our_king = king_square(after, side);\n        if (our_king < 0 || attacked_by(after, !side, our_king)) {\n            out[i] = -2;\n            continue;\n        }\n        MoveList replies;\n        gen_moves(after, replies, false);\n        int flag = 0;\n        for (int j = 0; j < replies.n && !flag; ++j) {\n            if (is_capture(after, replies.m[j])) continue;\n            Board child = after;\n            push(child, replies.m[j]);\n            if (hidden_check(child, !side)) flag = 1;\n        }\n        if (deadline > 0.0 && monotonic_now() >= deadline) return 1;  // Codex 437a: a late flag never counts\n        out[i] = flag;\n    }\n    return 0;\n',
     '    *nodes = s.nodes;\n    return 0;\n'),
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


def th_reference(board, move, side):
    """The Python definition of fow_th's flag."""
    if not board.is_pseudo_legal(move):
        return -1
    after = board.copy(stack=False)
    after.push(move)
    theirs = after.king(not side)
    if theirs is None or after.is_attacked_by(side, theirs):
        return 0
    ours = after.king(side)
    if ours is None or after.is_attacked_by(not side, ours):
        return -2
    for reply in after.generate_pseudo_legal_moves():
        if after.is_capture(reply):
            continue
        child = after.copy(stack=False)
        child.push(reply)
        if pimc.hidden_check(child, not side):
            return 1
    return 0


@unittest.skip('safe_v29: covered by test_v29.FilesTests / WeightsTests (exact rebuild of safe_v28) and safe_v28\'s own suite')
@unittest.skip('safe_v30: covered by test_v30.FilesTests / WeightsTests (exact rebuild of safe_v29) and safe_v29\'s own suite')
@unittest.skip('safe_v31: covered by test_v31.FilesTests / WeightsTests (exact rebuild of safe_v30) and safe_v30\'s own suite')
class FilesTests(unittest.TestCase):
    def test_other_files_identical(self):
        ours = {p.name for p in HERE.iterdir() if p.is_file() and p.suffix != '.so'}
        theirs = {p.name for p in BASE.iterdir() if p.is_file() and p.suffix != '.so'}
        self.assertEqual(ours - theirs, {'test_v28.py'})
        self.assertEqual(theirs - ours, set())
        for name in sorted(theirs):
            if name in CHANGED_FILES or name.startswith('test_'):
                continue
            self.assertEqual((HERE / name).read_bytes(), (BASE / name).read_bytes(), name)

    def test_changed_files_rebuild_base(self):
        for name, pairs in CHANGES.items():
            self.assertEqual(rebuild((HERE / name).read_text(encoding='utf-8'), pairs),
                             (BASE / name).read_text(encoding='utf-8'), name)


@unittest.skip('safe_v29: covered by test_v29.FilesTests / WeightsTests (exact rebuild of safe_v28) and safe_v28\'s own suite')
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
        self.assertEqual(ours.pop('th_weight'), 0.0)
        self.assertEqual(ours, theirs)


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


class ThFlagTests(unittest.TestCase):
    def check(self, positions):
        require_library()
        counts = {-1: 0, -2: 0, 0: 0, 1: 0}
        special = {'castle': 0, 'ep': 0, 'promo': 0}
        for board in positions:
            moves = list(board.generate_pseudo_legal_moves())
            # plus two moves that are not pseudo-legal here
            moves += [chess.Move(chess.A1, chess.H8), chess.Move(chess.E2, chess.E5)]
            moves = [m for i, m in enumerate(moves) if m not in moves[:i]]
            flags = fastsearch.th_flags(board, moves, 0.0)
            for move, flag in zip(moves, flags):
                self.assertEqual(flag, th_reference(board, move, board.turn), (board.fen(), move.uci()))
                counts[flag] += 1
                if board.is_pseudo_legal(move):
                    special['castle'] += board.is_castling(move)
                    special['ep'] += board.is_en_passant(move)
                    special['promo'] += bool(move.promotion)
        return counts, special

    def test_random_positions(self):
        counts, special = self.check(random_positions(4371))
        self.assertTrue(all(counts[k] > 0 for k in counts), counts)
        self.assertTrue(all(special[k] > 0 for k in special), special)

    def test_arena_positions(self):
        positions = arena_positions()
        if not positions:
            self.skipTest('no cached arena replays')
        counts, _ = self.check(positions)
        self.assertGreater(counts[0] + counts[1], 100)

    def test_deadline_and_empty(self):
        require_library()
        board = FowBoard()
        moves = list(board.generate_pseudo_legal_moves())
        self.assertEqual(fastsearch.th_flags(board, [], 0.0), [])
        with self.assertRaises(fastsearch.Expired):
            fastsearch.th_flags(board, moves, time.monotonic() - 1.0)


class FakeBelief:
    def __init__(self, pairs):
        self.pairs = pairs
        self.rng = random.Random(5)

    def weighted_particles(self):
        pairs = list(self.pairs)
        self.rng.shuffle(pairs)  # like belief.py with unequal weights
        return pairs


class SharesTests(unittest.TestCase):
    def setUp(self):
        require_library()
        # our (white) king e1; black queen on a8 (b1: Qa1+ after any move), on h5 behind a closed
        # position (b2: only some moves open a hidden check line), or no queen (b3)
        self.b1 = FowBoard('q3k3/8/8/8/8/8/3PPP2/4K3 w - - 0 30')
        self.b2 = FowBoard('4k3/8/8/7q/8/8/3PPPPP/4KB2 w - - 0 30')
        self.b3 = FowBoard('4k3/8/8/8/8/8/3PPP2/4K3 w - - 0 30')
        self.moves = [chess.Move.from_uci(u) for u in ('e2e4', 'e1d1', 'f2f3', 'd2d4')]

    def test_shares_match_the_flags(self):
        pairs = [(self.b1, 0.5), (self.b2, 0.3), (self.b3, 0.2)]
        got = bot.th_shares(FakeBelief(pairs), self.moves, float('inf'))
        for move in self.moves:
            hit = total = 0.0
            for board, weight in pairs:
                flag = th_reference(board, move, chess.WHITE)
                if flag in (0, 1):
                    total += weight
                    hit += weight * (flag == 1)
            self.assertAlmostEqual(got[move], hit / total if total else 0.0, places=12)
        self.assertGreater(len({round(v, 9) for v in got.values()}), 1, got)  # the moves differ

    def test_rng_untouched_unsupported_skipped_deadline_and_library(self):
        belief = FakeBelief([(self.b1, 0.5), (self.b2, 0.5)])
        state = belief.rng.getstate()
        bot.th_shares(belief, self.moves, float('inf'))
        self.assertEqual(belief.rng.getstate(), state)
        real = fastsearch.th_flags

        def flaky(board, moves, deadline):
            if board is self.b1:
                raise fastsearch.Unsupported(-1)
            return real(board, moves, deadline)
        with patch.object(fastsearch, 'th_flags', flaky):
            only_b2 = bot.th_shares(belief, self.moves, float('inf'))
        expected = bot.th_shares(FakeBelief([(self.b2, 1.0)]), self.moves, float('inf'))
        self.assertEqual(only_b2, expected)
        self.assertIsNone(bot.th_shares(belief, self.moves, time.monotonic() - 1.0))
        with patch.object(fastsearch, 'available', lambda: False):
            self.assertIsNone(bot.th_shares(belief, self.moves, float('inf')))


class HookTests(unittest.TestCase):
    LIMITS = dict(pimc_worlds=10, pimc_depth=2, deterministic=1)

    def first_search_decision(self, seed=23):
        """A position from self-play where choose_move searches (not the opening book)."""
        side = chess.WHITE
        board = FowBoard()
        tracker = bot.ObservationTracker(side)
        belief = bot.BeliefTracker(side, max_particles=40, rng=random.Random(seed))
        other = random.Random(seed + 2000)
        failures, my_moves = 0, 0
        with patch.dict(bot.WEIGHTS, self.LIMITS), patch.object(bot, 'POOL', None):
            for _ in range(40):
                if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                    break
                view = observation(board, side)
                tracker.observe(view)
                _, failures = bot.update_belief(belief, view, 180.0, failures)
                if board.turn == side:
                    state = belief.rng.getstate()
                    move, note = bot.choose_move(tracker, belief, random.Random(0), my_moves, 180.0)
                    belief.rng.setstate(state)
                    if move is None:
                        break
                    if 'PIMC=' in note and my_moves >= 6:
                        return tracker, belief, my_moves, move
                    tracker.record_move(move)
                    belief.record_our_move(move)
                    my_moves += 1
                else:
                    move = other.choice(list(board.generate_pseudo_legal_moves()))
                board.push(move)
        self.fail('no search decision found')

    def decide(self, tracker, belief, my_moves, **weights):
        state = belief.rng.getstate()
        with patch.dict(bot.WEIGHTS, dict(self.LIMITS, **weights)), patch.object(bot, 'POOL', None):
            out = bot.choose_move(tracker, belief, random.Random(0), my_moves, 180.0)
        belief.rng.setstate(state)
        return out

    def test_off_and_on(self):
        tracker, belief, my_moves, base_move = self.first_search_decision()

        def boom(*args):
            raise AssertionError('th_shares called with th_weight 0')
        with patch.object(bot, 'th_shares', boom):
            move, note = self.decide(tracker, belief, my_moves, th_weight=0.0)
        self.assertEqual(move, base_move)
        self.assertNotIn('pth=', note)
        # a heavy P_TH on the base choice only: with th_weight > 0 the choice moves away
        with patch.object(bot, 'th_shares', lambda b, moves, d: {m: float(m == base_move) for m in moves}):
            move, note = self.decide(tracker, belief, my_moves, th_weight=50.0)
        self.assertNotEqual(move, base_move)
        self.assertIn(' pth=0.000 pth_min=0.000', note)
        # the real P_TH (fixed mode: no deadline) runs and is logged
        move, note = self.decide(tracker, belief, my_moves, th_weight=1.0)
        self.assertRegex(note, r' pth=\d\.\d{3} pth_min=\d\.\d{3}')


    def test_th_timeout_and_errors_keep_the_risk_filter(self):
        # Codex 437a: P_TH gets at most TH_TIME_SHARE of the time left, and an error in it never
        # escapes choose_move: the decision still goes through the risk filter and the search
        tracker, belief, my_moves, _ = self.first_search_decision()
        seen = []

        def slow(b, moves, deadline):
            seen.append((time.monotonic(), deadline))
            time.sleep(max(0.0, deadline - time.monotonic()) + 0.001)
            return None

        def broken(b, moves, deadline):
            raise RuntimeError('simulated P_TH bug')
        for fake in (slow, broken):
            state = belief.rng.getstate()
            err = io.StringIO()
            with patch.dict(bot.WEIGHTS, pimc_worlds=10, pimc_depth=2, deterministic=0, th_weight=1.0), \
                    patch.object(bot, 'POOL', None), patch.object(bot, 'th_shares', fake), redirect_stderr(err):
                move, note = bot.choose_move(tracker, belief, random.Random(0), my_moves, 150.0,
                                             budget=0.6, increment=2.0)
            belief.rng.setstate(state)
            self.assertIn('PIMC=', note)  # not 'PIMC ranking deadline': the risk filter ran
            self.assertNotIn('pth=', note)
            if fake is broken:
                self.assertIn('P_TH failed', err.getvalue())
        started, th_deadline = seen[0]
        self.assertLess(th_deadline - started, bot.TH_TIME_SHARE * 0.6 + 0.01)


class ProtocolTests(unittest.TestCase):
    def test_weights_line(self):
        require_library()
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertIn('[safe_v42] weights: queen_grab=2', result.stderr)
        self.assertIn(' th_weight=0 leaf_vis=0 kd_qr=0 kd_minor=0 prior_weight=0 prior_floor=-7 opp_clone_mix=0.5 opp_clone_eps=0.01 opp_net=0 engine_w=0 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.8 engine_share=0.3 engine_order=0 trap_veto=0\n', result.stderr)
        self.assertIn('[safe_v42] fowcore loaded', result.stderr)


if __name__ == '__main__':
    unittest.main()
