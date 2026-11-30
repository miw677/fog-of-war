"""safe_v25 tests (task 4.34): safe_v25 = safe_v23 + the PIMC world search in C++ (fowcore.cpp),
exactly the safe_v24 change (logs/task434_plan.md Amendment 2).

Run build.sh first (it makes libfowcore.so); every C++ test fails if the library is missing.
1. FilesTests: every file except bot.py, pimc.py, README.md, the new fowcore.cpp / fastsearch.py /
   build.sh and the test files is byte-identical to safe_v23's; bot.py and pimc.py rebuild
   safe_v23's exactly from the documented changes; build.sh uses LF line endings.
2. WeightsTests: WEIGHTS equal safe_v23's plus cpp_search 1 and cpp_extra 2.
3. MoveTests: fowcore's pseudo-legal moves and quiescence captures equal python-chess's (FowBoard)
   on random-game and arena-replay positions (castling, en passant and promotions included).
4. PushTests: fowcore's position after every pseudo-legal move equals python-chess push (pieces,
   colours, castling rights, promoted mask, turn, en passant square, halfmove clock).
5. ProbeTests: terminal values and hidden_check agree with pimc.
6. ValueTests: with cpp_extra 0 every world value equals the Python search exactly (safe_v25
   weights and fog_checks / rel_eval / q_evasions / pimc_depth / fog rate variants), with reuse.
7. DeepTests: cpp_extra 1 and 2 equal a direct Python reference of the extra plies.
8. ExpiryTests: a passed deadline raises SearchExpired / fastsearch.Expired; cpp_search 0 or a
   missing library uses the Python search.
9. CodexTests (434a): extreme halfmove clock, expiry without nodes, non-canonical promoted mask,
   unsupported settings and boards fall back to the Python search.
10. ProtocolTests: stdout only ready/move; stderr says fowcore loaded and shows the cpp_* weights.
"""
import json
import random
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
import fastsearch
import pimc
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v23'  # its pimc.py is safe_v20's
LIVE = HERE.parent.parent / 'data' / 'arena' / 'live'
NEW_FILES = {'fowcore.cpp', 'fastsearch.py', 'build.sh'}
CHANGED_FILES = {'bot.py', 'pimc.py', 'README.md'}
# (safe_v25 text, safe_v23 text), made by the build scripts (each new text occurs once)
BOT_CHANGES = [
    ('#!/usr/bin/env python3\n"""safe_v25: safe_v23 + a search written in C++ (task 4.34), with exactly the same changes as safe_v24 (safe_v20 + C++ search).\nThe search on each possible board (our move -> best reply of the opponent -> capture extension) is now done in fowcore.cpp (fastsearch.py calls it via\nctypes; build.sh compiles it into libfowcore.so). With cpp_extra = 0, every value is exactly the same as in the Python search, just\ntens of times faster; with cpp_extra = k, it searches k more plies of "all moves" after the opponent reply and only then does the capture extension. With cpp_search = 0, or when\nthe library did not build or fails to load, it uses the old Python search, exactly the same as safe_v23.\n\nsafe_v23: safe_v20 + "protect the pawns in front of the king" (task 4.33).',
     '#!/usr/bin/env python3\n"""safe_v23: safe_v20 + "protect the pawns in front of the king" (task 4.33).'),
    ("    'repeat_reply': 0.25,\n    # safe_v25 (task 4.34, as safe_v24): the PIMC world search runs in C++ (fowcore.cpp via\n    # fastsearch.py). 0 = the Python search (exactly safe_v23; also used if the library is missing).\n    'cpp_search': 1,\n    # Full-width plies after the opponent's reply, before the capture search. 0 = the same values\n    # as the Python search.\n    'cpp_extra': 2,\n}\n",
     "    'repeat_reply': 0.25,\n}\n"),
    ("    print(f'[safe_v25] {message}', file=sys.stderr, flush=True)",
     "    print(f'[safe_v23] {message}', file=sys.stderr, flush=True)"),
    ("description='Fog of War PIMC bot (safe_v25: v23 + C++ world search)')",
     "description='Fog of War PIMC bot (safe_v23: v20 + pawn shelter term)')"),
    ("        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n    if WEIGHTS['cpp_search']:\n        if fastsearch.load():\n            log(f'fowcore loaded ({fastsearch.LIBRARY})')\n        else:\n            log(f'fowcore NOT loaded, Python search ({fastsearch.error()})')\n",
     "        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q')))\n"),
    ('\nimport fastsearch\nimport workers\n',
     '\nimport workers\n'),
]
PIMC_CHANGES = [
    ('import chess\n\nimport fastsearch\n\n',
     'import chess\n\n'),
    ("        self.root = None  # (side, balance) of the current world's root, for rel_eval\n        # safe_v24 (task 4.34): world rows from the C++ search (fowcore via fastsearch). Off, or\n        # library missing, or eval_v2 (not in C++): the Python code below, exactly as safe_v20.\n        self.cpp = (bool(weights.get('cpp_search', 0)) and not weights.get('eval_v2', 0)\n                    and fastsearch.available() and fastsearch.supported(weights, values))\n\n",
     "        self.root = None  # (side, balance) of the current world's root, for rel_eval\n\n"),
    ('\n    def cpp_values(self, world, moves):\n        """safe_v24: [world_value(world, move) for move in moves] from fowcore (cpp_extra = 0: the\n        same numbers; > 0: that many more full-width plies). A world with a move stack is copied\n        without it first, as world_row does (castling rights are cleaned on stack-free boards)."""\n        self.check_time()\n        board = world if not world.move_stack else world.copy(stack=False)\n        try:\n            values, nodes = fastsearch.row(board, moves, self.weights, self.values, self.deadline)\n        except fastsearch.Expired:\n            raise SearchExpired from None\n        except fastsearch.Unsupported:  # e.g. > 16 pieces of a colour: this world in Python\n            board = world.copy(stack=False)\n            return [self.world_value(board, move) for move in moves]\n        self.nodes += nodes\n        return values\n\n    def world_row(self, world, moves):\n',
     '\n    def world_row(self, world, moves):\n'),
    ('        finished earlier in this decision for the same position are taken from world_cache\n        (world_value depends only on the position and the move).\n        safe_v24: with self.cpp the values come from fowcore (one call per world)."""\n        if self.cpp:\n            moves = list(moves)\n            if not self.reuse:\n                return dict(zip(moves, self.cpp_values(world, moves)))\n            key, row = self.key(world), {}\n            missing = [move for move in moves if (key, move) not in self.world_cache]\n            if missing:\n                for move, value in zip(missing, self.cpp_values(world, missing)):\n                    self.world_cache[(key, move)] = value\n            return {move: self.world_cache[(key, move)] for move in moves}\n        if not self.reuse:\n',
     '        finished earlier in this decision for the same position are taken from world_cache\n        (world_value depends only on the position and the move)."""\n        if not self.reuse:\n'),
]
FAR = 1e9  # a deadline that never comes


def rebuild(text, changes):
    """safe_v25 text -> the safe_v23 text it was made from (AssertionError if a documented change
    is missing or appears twice)."""
    for new, old in changes:
        if text.count(new) != 1:
            raise AssertionError(f'documented change not found exactly once: {new[:80]!r}')
        text = text.replace(new, old)
    return text


def safe_v23_text(text):
    """safe_v25's bot.py -> safe_v23's bot.py (test_v23.py chains on this)."""
    return rebuild(text, BOT_CHANGES)


def require_library():
    if not fastsearch.available():
        raise AssertionError(f'libfowcore.so not loaded (run build.sh): {fastsearch.error()}')


def random_positions(seed, games=40, max_plies=140, every=2):
    """Positions from random FowBoard games, biased to pawn moves so that double pushes (en
    passant), promotions and castling occur. Each position is a stack-free copy."""
    rng = random.Random(seed)
    out = []
    for _ in range(games):
        board = FowBoard()
        for ply in range(max_plies):
            if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
            moves = list(board.generate_pseudo_legal_moves())
            if not moves:
                break
            if ply % every == 0:
                out.append(board.copy(stack=False))
            pawn_moves = [m for m in moves if board.piece_type_at(m.from_square) == chess.PAWN]
            castles = [m for m in moves if board.is_castling(m)]
            if castles and rng.random() < 0.5:
                move = rng.choice(castles)
            elif pawn_moves and rng.random() < 0.45:
                move = rng.choice(pawn_moves)
            else:
                move = rng.choice(moves)
            board.push(move)
    return out


def replay_positions(limit_games=24, every=3):
    """True boards of cached arena games (data/arena/live), replayed from the start."""
    out = []
    for path in sorted(LIVE.glob('game_*.json'))[:limit_games]:
        try:
            frames = json.loads(path.read_text())['frames']
        except (OSError, ValueError, KeyError):
            continue
        board = FowBoard()
        for frame in frames[1:]:
            uci = frame.get('move')
            if not uci:
                break
            move = chess.Move.from_uci(uci)
            if move not in board.generate_pseudo_legal_moves():
                break
            if frame['ply'] % every == 0:
                out.append(board.copy(stack=False))
            board.push(move)
    return out


def special_positions():
    """Hand-made positions: castling both ways for both sides (with rights lost / rooks gone /
    path blocked / king on e1 with attacked path), en passant both colours, promotions with and
    without capture, a promoted piece, a missing king, the 50-move counter."""
    fens = [
        'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
        'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',
        'r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1',
        'r3k2r/8/8/8/8/8/8/RN2K1NR w KQkq - 0 1',
        'r3k2r/8/8/8/8/8/5q2/R3K2R w KQkq - 0 1',       # path attacked: FowBoard still castles
        '4k3/8/8/8/8/8/8/4K2R w KQ - 0 1',              # a-rook missing: clean rights drop Q
        'r3k2r/8/8/2pP4/8/8/8/R3K2R w KQkq c6 0 2',
        'r3k2r/8/8/8/3pP3/8/8/R3K2R b KQkq e3 0 2',
        '4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 2',
        '1n2k3/P7/8/8/8/8/7p/4K1N1 w - - 0 1',
        '1n2k3/P7/8/8/8/8/7p/4K1N1 b - - 0 1',
        '4k3/8/8/8/8/8/8/4K3 w - - 99 80',
        '4k3/8/8/8/8/8/8/4K3 w - - 100 80',
        '8/8/8/8/8/8/8/4K3 w - - 0 1',
        '4k3/8/8/8/8/8/8/8 w - - 0 1',
        '4k3/4q3/8/8/8/8/8/4K3 w - - 0 1',              # white to move, own king attacked
        '4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1',              # white can take the king
        'r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4',
        'rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3',
    ]
    out = [FowBoard(fen) for fen in fens]
    promoted = FowBoard('4k3/8/8/8/8/8/8/R3K3 w Q - 0 1')
    promoted.promoted |= chess.BB_A1  # a promoted rook on a1 may not castle
    out.append(promoted)
    return out


POSITIONS = None


def positions():
    global POSITIONS
    if POSITIONS is None:
        POSITIONS = special_positions() + random_positions(424) + replay_positions()
    return POSITIONS


def py_words(board):
    return (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
            board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK], board.castling_rights,
            board.promoted)


def weights(**overrides):
    w = dict(bot.WEIGHTS)
    w.update(overrides)
    return w


def py_row(world, moves, w, reuse=False):
    return pimc.Search(time.monotonic() + FAR, dict(w, cpp_search=0), bot.VALUES,
                       reuse=reuse).world_row(world, moves)


def cpp_row(world, moves, w, reuse=False):
    search = pimc.Search(time.monotonic() + FAR, dict(w, cpp_search=1), bot.VALUES, reuse=reuse)
    assert search.cpp
    return search.world_row(world, moves)


@unittest.skip('safe_v28: covered by test_v28.FilesTests / WeightsTests (exact rebuild of safe_v25) and safe_v25\'s own suite')
@unittest.skip('safe_v29: covered by test_v29.FilesTests / WeightsTests (exact rebuild of safe_v28) and safe_v28\'s own suite')
@unittest.skip('safe_v30: covered by test_v30.FilesTests / WeightsTests (exact rebuild of safe_v29) and safe_v29\'s own suite')
@unittest.skip('safe_v31: covered by test_v31.FilesTests / WeightsTests (exact rebuild of safe_v30) and safe_v30\'s own suite')
class FilesTests(unittest.TestCase):
    def test_other_files_identical(self):
        ours = {p.name for p in HERE.iterdir() if p.is_file() and p.suffix != '.so'}
        theirs = {p.name for p in BASE.iterdir() if p.is_file()}
        self.assertEqual(ours - theirs - {'test_v25.py'}, NEW_FILES)
        self.assertEqual(theirs - ours, set())
        for name in sorted(theirs):
            if name in CHANGED_FILES or name.startswith('test_'):
                continue
            self.assertEqual((HERE / name).read_bytes(), (BASE / name).read_bytes(), name)

    def test_bot_rebuilds_safe_v23(self):
        text = (HERE / 'bot.py').read_text(encoding='utf-8')
        self.assertEqual(safe_v23_text(text), (BASE / 'bot.py').read_text(encoding='utf-8'))

    def test_pimc_rebuilds_safe_v23(self):
        text = (HERE / 'pimc.py').read_text(encoding='utf-8')
        self.assertEqual(rebuild(text, PIMC_CHANGES), (BASE / 'pimc.py').read_text(encoding='utf-8'))

    def test_build_script(self):
        data = (HERE / 'build.sh').read_bytes()
        self.assertNotIn(b'\r\n', data)
        self.assertIn(b'CXX=g++\n', data)
        self.assertIn(b'"$CXX" -O2 -std=c++17 -ffp-contract=off', data)
        self.assertTrue((HERE / 'build.sh').stat().st_mode & 0o111)


@unittest.skip('safe_v28: covered by test_v28.FilesTests / WeightsTests (exact rebuild of safe_v25) and safe_v25\'s own suite')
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
        self.assertEqual(ours.pop('cpp_search'), 1)
        self.assertEqual(ours.pop('cpp_extra'), 2)
        self.assertEqual(ours, theirs)


class MoveTests(unittest.TestCase):
    def test_pseudo_legal_moves(self):
        require_library()
        counts = {'castling': 0, 'ep': 0, 'promotion': 0, 'positions': 0}
        for board in positions():
            expected = list(board.generate_pseudo_legal_moves())
            got = fastsearch.moves(board)
            self.assertEqual(sorted(got, key=str), sorted(expected, key=str), board.fen())
            self.assertEqual(len(got), len(set(got)), board.fen())
            counts['castling'] += any(board.is_castling(m) for m in expected)
            counts['ep'] += any(board.is_en_passant(m) for m in expected)
            counts['promotion'] += any(m.promotion for m in expected)
            counts['positions'] += 1
        self.assertGreater(counts['positions'], 1500)
        for name in ('castling', 'ep', 'promotion'):
            self.assertGreater(counts[name], 10, name)

    def test_quiescence_captures(self):
        require_library()
        for board in positions():
            expected = list(board.generate_pseudo_legal_captures())
            self.assertEqual(sorted(fastsearch.moves(board, captures_only=True), key=str),
                             sorted(expected, key=str),
                             board.fen())


class PushTests(unittest.TestCase):
    def test_push_matches_python_chess(self):
        require_library()
        pushed = 0
        for board in positions()[::2]:
            for move in board.generate_pseudo_legal_moves():
                after = board.copy(stack=False)
                after.push(move)
                words, turn, ep, halfmove = fastsearch.pushed(board, move)
                self.assertEqual(words, py_words(after), (board.fen(), move.uci()))
                self.assertEqual(turn, int(after.turn))
                self.assertEqual(ep, -1 if after.ep_square is None else after.ep_square)
                self.assertEqual(halfmove, after.halfmove_clock)
                pushed += 1
        self.assertGreater(pushed, 20000)

    def test_two_pushes(self):
        """Castling rights after a second push (python-chess no longer cleans them then)."""
        require_library()
        rng = random.Random(7)
        for board in positions()[::5]:
            moves = list(board.generate_pseudo_legal_moves())
            if not moves:
                continue
            first = rng.choice(moves)
            after = board.copy(stack=False)
            after.push(first)
            replies = list(after.generate_pseudo_legal_moves())
            if not replies:
                continue
            second = rng.choice(replies)
            mid = after.copy(stack=False)  # = fowcore's position after `first` (test above)
            self.assertEqual(fastsearch.pushed(board, first)[0], py_words(mid))
            after.push(second)  # python-chess: rights NOT cleaned again (stack not empty)
            words2, _, _, _ = fastsearch.pushed(mid, second)
            self.assertEqual(words2, py_words(after), (board.fen(), first.uci(), second.uci()))


class ProbeTests(unittest.TestCase):
    def test_terminal_and_hidden_check(self):
        require_library()
        hidden = 0
        for board in positions():
            terminal, mine, theirs = fastsearch.probe(board)
            expected = pimc.Search.terminal(board)
            self.assertEqual(terminal, 2.0 if expected is None else expected, board.fen())
            self.assertEqual(mine, pimc.hidden_check(board, board.turn), board.fen())
            self.assertEqual(theirs, pimc.hidden_check(board, not board.turn), board.fen())
            hidden += mine or theirs
        self.assertGreater(hidden, 20)


def sample_moves(board, rng, count):
    moves = list(board.generate_pseudo_legal_moves())
    rng.shuffle(moves)
    chosen = moves[:count]
    chosen.append(chess.Move(chess.A1, chess.A2))  # usually not pseudo-legal: -1 in both searches
    return chosen


def live_roots(step=4):
    """Positions where neither side's king is missing or capturable (the searched worlds)."""
    return [b for b in positions()[::step] if pimc.Search.terminal(b) is None]


class ValueTests(unittest.TestCase):
    VARIANTS = [
        {},
        {'fog_checks': 0},
        {'rel_eval': 0},
        {'q_evasions': 0},
        {'pimc_depth': 2},
        {'fog_miss_us_capture': -1, 'fog_miss_them_capture': -1},
        {'fog_miss_us': 0.4, 'fog_miss_them': 0.1, 'pimc_scale': 3.0},
    ]

    def test_cpp_extra_0_equals_python(self):
        require_library()
        rng = random.Random(11)
        compared = 0
        roots = live_roots()
        for i, variant in enumerate(self.VARIANTS):
            w = weights(cpp_extra=0, **variant)
            for board in roots[i::len(self.VARIANTS) * 5]:
                moves = sample_moves(board, rng, 3)
                self.assertEqual(cpp_row(board, moves, w), py_row(board, moves, w),
                                 (variant, board.fen()))
                compared += len(moves)
        self.assertGreater(compared, 250)

    def test_reuse_and_terminal_roots(self):
        require_library()
        rng = random.Random(12)
        w = weights(cpp_extra=0)
        for board in positions()[::40]:  # also roots that are already decided
            moves = sample_moves(board, rng, 3)
            self.assertEqual(cpp_row(board, moves, w, reuse=True), py_row(board, moves, w, reuse=True),
                             board.fen())
        search = pimc.Search(time.monotonic() + FAR, w, bot.VALUES, reuse=True)
        board = special_positions()[17]
        moves = list(board.generate_pseudo_legal_moves())[:6]
        first = search.world_row(board, moves[:4])
        second = search.world_row(board, moves)  # four cached, two new
        self.assertEqual({m: second[m] for m in moves[:4]}, first)
        self.assertEqual(second, py_row(board, moves, w))


class Reference(pimc.Search):
    """pimc.Search with `extra` full-width plies before every capture search that world_value /
    fog_world_value start (a direct Python statement of what fowcore's deep() does)."""

    def __init__(self, extra, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.extra = extra
        self.inside = False

    def deep(self, board, extra, alpha, beta):
        if extra <= 0:
            return super().quiescence(board, max(0, int(self.weights['pimc_depth'])), alpha, beta)
        terminal = self.terminal(board)
        if terminal is not None:
            return terminal
        moves = self.moves(board)
        if not moves:
            return -1.0
        best = -1.0
        for move in moves:
            board.push(move)
            try:
                value = -self.deep(board, extra - 1, -beta, -max(alpha, best))
            finally:
                board.pop()
            best = max(best, value)
            if best >= beta:
                break
        return best

    def quiescence(self, board, depth, alpha=-1.0, beta=1.0, evasions=None):
        if self.inside:
            return super().quiescence(board, depth, alpha, beta, evasions)
        self.inside = True
        try:
            return self.deep(board, self.extra, alpha, beta)
        finally:
            self.inside = False


class DeepTests(unittest.TestCase):
    def check(self, extra, roots, moves_each, seed, **variant):
        rng = random.Random(seed)
        w = weights(cpp_extra=extra, **variant)
        compared = 0
        for board in roots:
            moves = sample_moves(board, rng, moves_each)
            reference = Reference(extra, time.monotonic() + FAR, dict(w, cpp_search=0), bot.VALUES)
            expected = {m: reference.world_value(board.copy(stack=False), m) for m in moves}
            got = cpp_row(board, moves, w)
            for move in moves:
                self.assertAlmostEqual(got[move], expected[move], places=12,
                                       msg=(extra, variant, board.fen(), move.uci()))
            compared += len(moves)
        return compared

    def test_extra_1(self):
        require_library()
        roots = live_roots(step=150)
        self.assertGreater(self.check(1, roots, 2, 21), 30)
        self.check(1, roots[::3], 1, 22, fog_checks=0)

    def test_extra_2_small_boards(self):
        require_library()
        small = [b for b in live_roots(step=3) if chess.popcount(b.occupied) <= 10][:8]
        small += [FowBoard('6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 0 1'),
                  FowBoard('r5k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1')]
        self.assertGreater(self.check(2, small, 2, 23), 15)

    def test_back_rank_luft(self):
        """Back-rank pattern: black threatens Rb1 (a hidden check our king cannot escape behind
        f2 g2 h2). h2h3 makes room, a2a3 does not: both extras rate h2h3 higher, a2a3 loses."""
        require_library()
        board = FowBoard('1r4k1/5ppp/8/8/8/8/P4PPP/6K1 w - - 0 1')
        luft, idle = chess.Move.from_uci('h2h3'), chess.Move.from_uci('a2a3')
        for extra in (0, 2):
            w = weights(cpp_extra=extra)
            got = cpp_row(board, [luft, idle], w)
            reference = Reference(extra, time.monotonic() + FAR, dict(w, cpp_search=0), bot.VALUES)
            for move in (luft, idle):
                self.assertAlmostEqual(got[move], reference.world_value(board.copy(stack=False), move),
                                       places=12)
            self.assertEqual(got[idle], -1.0)
            self.assertGreater(got[luft], got[idle])


class ExpiryTests(unittest.TestCase):
    def test_passed_deadline(self):
        require_library()
        board = special_positions()[17]
        moves = list(board.generate_pseudo_legal_moves())
        search = pimc.Search(time.monotonic() - 1.0, weights(cpp_extra=2), bot.VALUES)
        self.assertTrue(search.cpp)
        with self.assertRaises(pimc.SearchExpired):
            search.world_row(board, moves)
        with self.assertRaises(fastsearch.Expired):  # fowcore's own check at its first node
            fastsearch.row(board, moves, weights(cpp_extra=2), bot.VALUES, time.monotonic() - 1.0)

    def test_python_fallback(self):
        board = special_positions()[17]
        moves = list(board.generate_pseudo_legal_moves())[:4]
        w = weights(cpp_extra=0)
        self.assertFalse(pimc.Search(time.monotonic() + FAR, dict(w, cpp_search=0), bot.VALUES).cpp)
        with patch.object(fastsearch, 'available', return_value=False):
            search = pimc.Search(time.monotonic() + FAR, w, bot.VALUES)
            self.assertFalse(search.cpp)
            self.assertEqual(search.world_row(board, moves), py_row(board, moves, w))
        self.assertFalse(pimc.Search(time.monotonic() + FAR, dict(w, eval_v2=1), bot.VALUES).cpp)


class CodexTests(unittest.TestCase):
    """Codex 434a findings (all fixed): no overflow / UB on extreme inputs, an expired deadline is
    reported even when no search node runs, the promoted mask toggles like python-chess, settings
    fowcore cannot reproduce exactly use the Python search."""

    def test_huge_halfmove_clock(self):
        require_library()
        board = FowBoard('7k/8/8/8/8/8/8/KR6 w - - 2147483647 1')
        move = chess.Move.from_uci('b1b2')
        w = weights(cpp_extra=0)
        self.assertEqual(cpp_row(board, [move], w), py_row(board, [move], w))
        after = board.copy(stack=False)
        after.push(move)
        # clamped to 1 << 20 on load, then +1 for this quiet move: still >= 100 (a draw by the 50-move rule)
        self.assertEqual(fastsearch.pushed(board, move)[3], (1 << 20) + 1)
        self.assertGreaterEqual(after.halfmove_clock, 100)

    def test_expired_without_nodes(self):
        require_library()
        board = FowBoard('7k/8/8/8/8/8/8/KR6 w - - 99 1')  # b1b2 reaches the 50-move draw at once
        with self.assertRaises(fastsearch.Expired):
            fastsearch.row(board, [chess.Move.from_uci('b1b2')], weights(cpp_extra=0), bot.VALUES,
                           time.monotonic() - 1.0)

    def test_noncanonical_promoted_mask(self):
        require_library()
        board = FowBoard('b6k/8/8/8/8/8/P7/KN6 w - - 0 1')
        board.promoted = chess.BB_A2 | chess.BB_A3
        move = chess.Move.from_uci('a2a3')
        after = board.copy(stack=False)
        after.push(move)
        self.assertEqual(fastsearch.pushed(board, move)[0], py_words(after))

    def test_unsupported_settings_use_python(self):
        require_library()
        odd_values = {chess.PAWN: 1e16, chess.BISHOP: 1e16, chess.KNIGHT: 1, chess.ROOK: 0,
                      chess.QUEEN: 0, chess.KING: 0}
        self.assertFalse(fastsearch.supported(weights(), odd_values))
        self.assertFalse(fastsearch.supported(weights(pimc_depth=2 ** 31), bot.VALUES))
        self.assertFalse(fastsearch.supported(weights(cpp_extra=9), bot.VALUES))
        self.assertFalse(fastsearch.supported(weights(pimc_scale=float('nan')), bot.VALUES))
        self.assertTrue(fastsearch.supported(weights(), bot.VALUES))
        search = pimc.Search(time.monotonic() + FAR, weights(), odd_values)
        self.assertFalse(search.cpp)
        board = special_positions()[17]
        with self.assertRaises(fastsearch.Unsupported):  # fowcore's own range check
            fastsearch.row(board, list(board.generate_pseudo_legal_moves())[:2],
                           weights(cpp_extra=9), bot.VALUES, time.monotonic() + FAR)

    def test_too_many_pieces_fall_back(self):
        require_library()
        board = FowBoard('4k3/8/8/8/8/QQQQQQQQ/PPPPPPPP/4K3 w - - 0 1')  # 17 white pieces
        moves = list(board.generate_pseudo_legal_moves())[:5]
        w = weights(cpp_extra=0)
        with self.assertRaises(fastsearch.Unsupported):
            fastsearch.row(board, moves, w, bot.VALUES, time.monotonic() + FAR)
        self.assertEqual(cpp_row(board, moves, w), py_row(board, moves, w))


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

    def test_log_lines(self):
        require_library()
        err = self.run_bot()
        self.assertIn('[safe_v37] weights: queen_grab=2', err)
        self.assertIn('shield_prospect_q=0.25 cpp_search=1 cpp_extra=2', err)
        self.assertIn('[safe_v37] fowcore loaded', err)
        self.assertIn('[safe_v37] worker pool: 2 processes', err)
        off = self.run_bot('--set', 'cpp_search=0')
        self.assertIn('cpp_search=0 cpp_extra=2', off)
        self.assertNotIn('fowcore', off)


if __name__ == '__main__':
    unittest.main()
