"""safe_v37 tests (task 4.54, plan logs/task454_plan.md, WP2 ISX3-min, stage 1: the C++ part and the
calibration; stage 2's tests are in test_v37b.py). safe_v37 = safe_v35 + fowcore's fow_view / fow_balance and a
fixed decision-root reference (parameters 20 isx_ref_mode and 21 isx_ref_balance; fow_version 5), their
fastsearch wrappers, and the reply-model calibration isx_calib.json (tools/calib_reply_model.py); stage 2 adds
isx.py, the workers' 'init_isx' / 'isx' messages, the bot.py hook (all inside "WP2 ISX3" blocks) and
fowcore's move-code bounds check. Run build.sh first.
1. FilesTests: every other file of safe_v35 is byte-identical here; fowcore.cpp, fastsearch.py and workers.py
   give safe_v35's back when their "WP2 ISX3" blocks are taken out (the blocks in REPLACED replace safe_v35's
   lines, the others only add lines); bot.py rebuilds safe_v35's from the same stripping plus BOT_CHANGES (the
   version text); the README keeps safe_v35's below a safe_v37 section; the older test files change only the
   log prefix [safe_v35] -> [safe_v37] and the skip lines in SKIPPED (test_v35's FilesTests compares the folder
   with safe_v34; this file and safe_v35's own suite replace it; test_v34's and test_v35's WeightsTests compare
   the whole WEIGHTS dict with safe_v35's: WeightsTests below replaces them).
   WeightsTests: bot.WEIGHTS = safe_v35's plus exactly the isx weights with the plan's defaults.
2. ViewTests (T1): fastsearch.view = referee.observation on >= 30,000 positions (cached arena replays and
   random playouts that favour en passant, castling and promotions), both sides, 100% equal; the
   replays' stored views too; hand cases; bad input.
3. RefTests (T2 as far as the C++ alone goes): (a) 17-, 18- and 20-entry parameter arrays give safe_v35's
   library's values and node counts; (b) isx_ref_mode 1 with the board's own balance gives today's row
   (values and nodes, several settings); (c) an arbitrary reference = a flat Python reference;
   (d) the clairvoyant identity: min over ALL replies r of max over ALL our next moves a2 of
   row_ref(push(push(w, a), r), a2; extra 0, fog_checks 0, ref = balance(w)) = row(w, a; extra 2,
   fog_checks 0) on >= 500 (world, move) pairs, |delta| <= 1e-12; (e) fow_balance; (f) parameter bounds.
4. TimingTests (T3): ISX3's work per (world, move) without the network (push, O_a, 8 replies: push,
   terminal, O_r, our moves, a row at extra 0 against the fixed reference with the V35 search settings)
   has a median <= 6 ms on 200 arena boards (held-out pop_v2 games, plies 20-100, as time_rows.py).
5. CalibTests: isx_calib.json has the pre-registered classes, bins, model and lambda, finite factors,
   and its recorded S0' verdict is consistent with its numbers.
"""
import ctypes
import glob
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
import unittest
from pathlib import Path

import chess

import fastsearch
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v35'
ROOT = HERE.parent.parent
LIVE = ROOT / 'data' / 'arena' / 'live'
POP_META = ROOT / 'data' / 'opp' / 'pop_v2' / 'meta.json'
CALIB = HERE / 'isx_calib.json'
CHANGED_FILES = {'bot.py', 'fowcore.cpp', 'fastsearch.py', 'workers.py', 'README.md'}
NEW_FILES = {'test_v37.py', 'test_v37b.py', 'test_v37c.py', 'isx_calib.json', 'isx.py'}
SKIP = ("@unittest.skip('safe_v37: covered by test_v37.FilesTests / WeightsTests (exact rebuild of safe_v35) "
        "and safe_v35\\'s own suite')")
SKIPPED = {'test_v35.py': ('class FilesTests(unittest.TestCase):', 'class WeightsTests(unittest.TestCase):'),
           'test_v34.py': ('class WeightsTests(unittest.TestCase):',)}
# stage 2: the WEIGHTS bot.py adds to safe_v35's (plan "Files in bots/safe_v37"), with their defaults
ISX_WEIGHTS = {'isx': 0, 'isx_moves': 6, 'isx_worlds': 32, 'isx_min_worlds': 8, 'isx_replies': 8, 'isx_mass': 0.9,
               'isx_lambda': 0.5, 'isx_min_clock': 60.0}
# (safe_v35 text, safe_v37 text) pairs of bot.py: the version text only
BOT_CHANGES = [
('#!/usr/bin/env python3\n"""safe_v35:',
 '#!/usr/bin/env python3\n"""safe_v37: safe_v35 + ISX3-min (task 4.54, plan logs/task454_plan.md). isx=1: right after the PIMC search, the\n'
 'top isx_moves eligible moves are valued again with what each side can see at plies 2-3 (isx.py: the calibrated\n'
 'reply model at ply 2, our second move per information set (a, O_a, O_r) at ply 3; the workers do the per-world\n'
 'work, messages \'init_isx\' / \'isx\'), and V = isx_lambda V_isx + (1 - isx_lambda) V_PIMC on those moves. isx=0\n'
 '(the default) plays exactly as safe_v35 and loads nothing new. fowcore.cpp: fow_view, fow_balance and the fixed\n'
 'decision-root reference (parameters 20-21).\n\nsafe_v35:'),
("    print(f'[safe_v35] {message}', file=sys.stderr, flush=True)\n",
 "    print(f'[safe_v37] {message}', file=sys.stderr, flush=True)\n"),
("        description='Fog of War PIMC bot (safe_v35: safe_v34 + the pop_v2 opponent network)')\n",
 "        description='Fog of War PIMC bot (safe_v37: safe_v35 + ISX3-min, task 4.54)')\n"),
]
# The WP2 blocks that replace lines of safe_v35 (every other block only adds lines).
WEIGHTS_LINE = """    log('weights: ' + ' '.join(f'{name}={WEIGHTS[name]:g}' for name in (
        'queen_grab', 'grab_rook', 'grab_minor', 'back_rank', 'rim_knight', 'fog_miss_us',
        'fog_miss_us_capture', 'fog_miss_them', 'pimc_belief_seconds', 'fog_checks', 'opp_model',
        'check_world_weight', 'nosafe_wide', 'nosafe_soft', 'nosafe_kingpen', 'repeat_ev',
        'repeat_reply', 'fog_miss_them_capture', 'workers', 'pos_pst', 'pos_rights', 'pos_queen',
        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',
        'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor', 'prior_weight', 'prior_floor',
        'opp_clone_mix', 'opp_clone_eps', 'opp_net')))
"""
REPLACED = {
    ('bot.py', 'weights line'): WEIGHTS_LINE,
    ('fowcore.cpp', 'fixed reference'): '            root_balance = leaf_balance(root);\n',
    ('fowcore.cpp', 'version'):
        'int fow_version() { return 4; }  // safe_v30: kd_qr / kd_minor, fow_kd (3: safe_v29 leaf_vis)\n',
    ('fastsearch.py', 'version'):
        'VERSION = 4  # safe_v30: kd_qr / kd_minor and fow_kd (task 4.40); 3: safe_v29 leaf_vis (task 4.39)\n',
}
BLOCKS = {
    'fowcore.cpp': ['header', 'view', 'params', 'fixed reference', 'load params', 'version', 'move bounds',
                    'push bounds', 'exports'],
    'fastsearch.py': ['version', 'load', 'wrappers'],
    'workers.py': ['isx kinds', 'worker state', 'worker kinds', 'pool kinds'],
}
BOT_BLOCKS = ['weights', 'globals', 'functions', 'hook', 'note', 'weights line', 'init send', 'init wait', 'observe',
              'moved', 'counters']
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
# bot.WEIGHTS' search settings (V35 sets none of them)
SEARCH = dict(pimc_scale=4.0, rel_eval=1, pimc_depth=4, q_evasions=2, fog_checks=1, fog_miss_us=0.25,
              fog_miss_us_capture=0.06, fog_miss_them=0.25, fog_miss_them_capture=0.06, cpp_extra=2,
              leaf_vis=0.0, kd_qr=0.0, kd_minor=0.0)
T1_POSITIONS = 30000


def require_library():
    if not fastsearch.available():
        raise AssertionError(f'libfowcore.so missing or stale (run build.sh): {fastsearch.error()}')


def strip_blocks(name):
    """`name` with every WP2 ISX3 block taken out (REPLACED lines put back) and the block labels in order."""
    out, labels, label = [], [], None
    for line in (HERE / name).read_text(encoding='utf-8').splitlines(keepends=True):
        begin = re.search(r'--- WP2 ISX3 begin: (.+) ---', line)
        if begin:
            if label is not None:
                raise AssertionError(f'{name}: nested block {begin.group(1)}')
            label = begin.group(1)
            labels.append(label)
            continue
        if '--- WP2 ISX3 end ---' in line:
            if label is None:
                raise AssertionError(f'{name}: end without begin')
            out.append(REPLACED.get((name, label), ''))
            label = None
            continue
        if label is None:
            out.append(line)
    if label is not None:
        raise AssertionError(f'{name}: block {label} not closed')
    return ''.join(out), labels


def terminal(board):
    """pimc.Search.terminal / fowcore Searcher::terminal for the side to move; None if not terminal."""
    if board.king(board.turn) is None:
        return -1.0
    enemy = board.king(not board.turn)
    if enemy is None or board.is_attacked_by(board.turn, enemy):
        return 1.0
    if board.halfmove_clock >= 100:
        return 0.0
    return None


def random_positions(seed, games, max_plies=200):
    """Positions of random FOW games (stack-free copies), half of the time playing an en passant capture,
    a castling move or a promotion when one is available; a game stops when a king can be taken (30% of
    the time after taking it, so some positions have no king)."""
    rng = random.Random(seed)
    out = []
    for _ in range(games):
        board = FowBoard()
        for _ in range(max_plies):
            out.append(board.copy(stack=False))
            if terminal(board) is not None:
                king = board.king(not board.turn)
                if king is not None and terminal(board) == 1.0 and rng.random() < 0.3:
                    # take the king once: the position after it has no king of the side to move
                    board.push(next(m for m in board.generate_pseudo_legal_moves() if m.to_square == king))
                    out.append(board.copy(stack=False))
                break
            moves = list(board.generate_pseudo_legal_moves())
            if not moves:
                break
            special = [m for m in moves if board.is_en_passant(m) or board.is_castling(m) or m.promotion]
            if special and rng.random() < 0.5:
                move = rng.choice(special)
            else:  # mostly keep the own king safe, so the games last longer
                safe = []
                for m in rng.sample(moves, min(len(moves), 12)):
                    board.push(m)
                    king = board.king(not board.turn)
                    if king is not None and not board.is_attacked_by(board.turn, king):
                        safe.append(m)
                    board.pop()
                move = rng.choice(safe) if safe and rng.random() < 0.9 else rng.choice(moves)
            board.push(move)
    return out


def replay_positions(count, step=1):
    """(board, stored white view, stored black view) of every `step`-th frame of the first `count` cached
    replays of our arena games (data/arena/live, sorted by file name)."""
    out = []
    for path in sorted(glob.glob(str(LIVE / 'game_*.json')))[:count]:
        try:
            frames = json.loads(Path(path).read_text())['frames']
        except (OSError, ValueError, KeyError):
            continue
        board = FowBoard()
        for j, frame in enumerate(frames):
            if j:
                move = chess.Move.from_uci(frame['move'])
                if not board.is_pseudo_legal(move):
                    break
                board.push(move)
            if j % step == 0:
                out.append((board.copy(stack=False), frame.get('white'), frame.get('black')))
    return out


def pop_test_boards(count=200, seed=7, games=120):
    """time_rows.py's boards: held-out pop_v2 games (split 'test'), plies 20-100 with probability 0.04,
    both kings on the board."""
    meta = json.loads(POP_META.read_text())
    chosen = [g for g in meta['games'] if g['split'] == 'test']
    rng = random.Random(seed)
    rng.shuffle(chosen)
    out = []
    for g in chosen[:games]:
        frames = json.loads((ROOT / g['file']).read_text())['frames']
        board = FowBoard()
        for t in range(1, len(frames)):
            move = frames[t].get('move')
            if not move:
                break
            if 20 <= t <= 100 and rng.random() < 0.04:
                out.append(board.copy(stack=False))
            board.push(chess.Move.from_uci(move))
    return [b for b in out if b.king(True) is not None and b.king(False) is not None][:count]


def base_library():
    path = BASE / 'libfowcore.so'
    if not path.is_file():
        raise unittest.SkipTest(f'{path} missing (run bots/safe_v35/build.sh)')
    lib = ctypes.CDLL(str(path))
    lib.fow_version.restype = ctypes.c_int
    lib.fow_row.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
                            ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double),
                            ctypes.POINTER(ctypes.c_longlong)]
    lib.fow_row.restype = ctypes.c_int
    return lib


def raw_row(lib, board, moves, params, count):
    """(status, values, nodes) of fow_row with the first `count` entries of `params`."""
    codes = (ctypes.c_int * len(moves))(*(fastsearch.encode(m) for m in moves))
    out = (ctypes.c_double * len(moves))()
    nodes = ctypes.c_longlong(0)
    array = (ctypes.c_double * count)(*list(params)[:count])
    status = lib.fow_row(fastsearch.words(board), int(board.turn), fastsearch.ep_of(board), board.halfmove_clock,
                         codes, len(moves), array, count, 0.0, out, ctypes.byref(nodes))
    return status, list(out), nodes.value


def weights(**changes):
    return dict(SEARCH, **changes)


def search_boards(seed=5401, randoms=60, replays=40):
    """Boards with both kings, not terminal, with at least one move: random games and arena replays."""
    boards = [b for b in random_positions(seed, randoms) if b.ply() % 3 == 1]
    boards += [b for b, _, _ in replay_positions(replays, step=7)]
    return [b for b in boards if b.king(True) is not None and b.king(False) is not None
            and terminal(b) is None and any(True for _ in b.generate_pseudo_legal_moves())]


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

    def test_changed_code_rebuilds_base(self):
        for name, labels in BLOCKS.items():
            text, found = strip_blocks(name)
            self.assertEqual(found, labels, name)
            self.assertEqual(text, (BASE / name).read_text(encoding='utf-8'), name)

    def test_bot_rebuilds_base(self):
        text, found = strip_blocks('bot.py')
        self.assertEqual(found, BOT_BLOCKS)
        for old, new in BOT_CHANGES:
            self.assertEqual(text.count(new), 1, new[:60])
            text = text.replace(new, old)
        self.assertEqual(text, (BASE / 'bot.py').read_text(encoding='utf-8'))

    def test_readme_keeps_base(self):
        ours = (HERE / 'README.md').read_text(encoding='utf-8')
        theirs = (BASE / 'README.md').read_text(encoding='utf-8')
        self.assertTrue(ours.startswith('# safe_v37: safe_v35 + ISX3-min (task 4.54), flag isx=0 by default\n'))
        self.assertTrue(ours.endswith('\n\n' + theirs))

    def test_older_tests_change_only_prefix_and_skips(self):
        for path in sorted(BASE.glob('test_*.py')):
            theirs = path.read_text(encoding='utf-8')
            self.assertNotIn('[safe_v37]', theirs, path.name)
            expected = theirs.replace('[safe_v35]', '[safe_v37]')
            for cls in SKIPPED.get(path.name, ()):
                self.assertEqual(expected.count('\n' + cls + '\n'), 1, (path.name, cls))
                expected = expected.replace('\n' + cls + '\n', '\n' + SKIP + '\n' + cls + '\n')
            self.assertEqual((HERE / path.name).read_text(encoding='utf-8'), expected, path.name)

    def test_versions(self):
        require_library()
        self.assertEqual(fastsearch.VERSION, 5)
        self.assertEqual(fastsearch._lib.fow_version(), 5)


class WeightsTests(unittest.TestCase):
    """bot.WEIGHTS = safe_v35's WEIGHTS plus exactly the isx weights of the plan with their defaults (it replaces
    test_v34's and test_v35's WeightsTests, which compare the whole dict with safe_v35's)."""

    def test_weights(self):
        code = 'import json, sys; sys.path.insert(0, sys.argv[1]); import bot; print(json.dumps(bot.WEIGHTS))'
        ours = json.loads(subprocess.run([sys.executable, '-B', '-c', code, str(HERE)], capture_output=True,
                                         text=True, check=True, cwd=HERE).stdout)
        theirs = json.loads(subprocess.run([sys.executable, '-B', '-c', code, str(BASE)], capture_output=True,
                                           text=True, check=True, cwd=BASE).stdout)
        self.assertEqual({name: ours.pop(name) for name in ISX_WEIGHTS}, ISX_WEIGHTS)
        self.assertEqual(ours, theirs)


class ViewTests(unittest.TestCase):
    def test_t1_replays_and_random_games(self):
        """T1: >= 30,000 positions, both sides, 100% equal to referee.observation."""
        require_library()
        replays = replay_positions(150)
        stored = 0
        for board, white, black in replays:
            for side, seen in ((chess.WHITE, white), (chess.BLACK, black)):
                view = fastsearch.view(board, side)
                self.assertEqual(view, observation(board, side), (board.fen(), side))
                if seen is not None:
                    self.assertEqual(view, seen, (board.fen(), side, 'stored view'))
                    stored += 1
        boards = [b for b, _, _ in replays]
        seed = 5400
        while len(boards) < T1_POSITIONS + 2000:
            boards += random_positions(seed, 50)
            seed += 1
        counts = {'ep': 0, 'castle': 0, 'promoted': 0, 'no_king': 0}
        for board in boards[len(replays):]:
            for side in (chess.WHITE, chess.BLACK):
                self.assertEqual(fastsearch.view(board, side), observation(board, side), (board.fen(), side))
            counts['ep'] += any(board.generate_pseudo_legal_ep())
            counts['castle'] += any(board.is_castling(m) for m in board.generate_castling_moves())
            counts['promoted'] += bool(board.promoted)
            counts['no_king'] += board.king(True) is None or board.king(False) is None
        print(f'\nT1: {len(boards)} positions ({len(replays)} from {LIVE.name} replays, {stored} stored views '
              f'checked), {2 * len(boards)} views, 100% equal; random-game cases {counts}')
        self.assertGreaterEqual(len(boards), T1_POSITIONS)
        if LIVE.is_dir():
            self.assertGreater(len(replays), 10000)
        self.assertTrue(all(v > 50 for v in counts.values()), counts)

    def test_hand_cases(self):
        require_library()
        fens = [
            # en passant: black just played d7d5 next to the white pawn e5 (d6 and d5 seen by White)
            'rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3',
            # castling both ways available for White (g1, c1 seen), Black not to move but can castle too
            'r3k2r/pppqbppp/2np1n2/4p3/4P3/2NP1N2/PPPQBPPP/R3K2R w KQkq - 0 1',
            'r3k2r/pppqbppp/2np1n2/4p3/4P3/2NP1N2/PPPQBPPP/R3K2R b KQkq - 0 1',
            # castling rights without the rooks: cleaned away, no castling square
            '4k3/8/8/8/8/8/8/4K3 w Kk - 0 1',
            # an en passant square for the side to move that no pawn can use, and one set while the other side
            # is to move (both must be ignored or used exactly as python-chess does)
            '4k3/8/8/3pP3/8/8/8/4K3 b - d6 0 1',
            '4k3/8/8/8/3Pp3/8/8/4K3 w - d3 0 1',
            # no white king; no black king
            '4k3/8/8/8/8/8/8/R7 w - - 0 1',
            '8/8/8/8/8/8/8/R3K3 b - - 0 1',
            # a promotion square and a pawn blocked by an enemy pawn (the blocker stays hidden)
            '4k3/1P6/8/8/3p4/3P4/8/4K3 w - - 0 1',
        ]
        for fen in fens:
            board = FowBoard(fen)
            for side in (chess.WHITE, chess.BLACK):
                self.assertEqual(fastsearch.view(board, side), observation(board, side), (fen, side))
        board = FowBoard(fens[0])
        view = fastsearch.view(board, chess.WHITE)
        self.assertEqual(view[chess.D6], '-')
        self.assertEqual(view[chess.D5], 'p')
        self.assertEqual(fastsearch.view(FowBoard(fens[1]), chess.WHITE)[chess.G1], '-')
        self.assertEqual(fastsearch.view(FowBoard(fens[1]), chess.BLACK)[chess.C8], '-')
        self.assertEqual(fastsearch.view(FowBoard(fens[3]), chess.WHITE)[chess.G1], '?')
        blocked = fastsearch.view(FowBoard(fens[8]), chess.WHITE)
        self.assertEqual(blocked[chess.D4], '?')
        self.assertEqual(blocked[chess.B8], '-')
        # a promoted piece (python-chess's promoted mask) is shown as the piece it became
        board = FowBoard('4k3/8/8/8/8/8/8/Q3K3 w - - 0 1')
        board.promoted |= chess.BB_A1
        for side in (chess.WHITE, chess.BLACK):
            self.assertEqual(fastsearch.view(board, side), observation(board, side))

    def test_bad_input(self):
        require_library()
        board = FowBoard()
        out = ctypes.create_string_buffer(64)
        args = (fastsearch.words(board), int(board.turn), fastsearch.ep_of(board), board.halfmove_clock)
        self.assertEqual(fastsearch._lib.fow_view(*args, 2, out), -1)
        self.assertEqual(fastsearch._lib.fow_view(*args, -1, out), -1)
        broken = fastsearch.words(board)
        broken[0] |= chess.BB_E4  # a pawn bit with no colour
        self.assertEqual(fastsearch._lib.fow_view(broken, 1, -1, 0, 1, out), -1)
        self.assertEqual(fastsearch._lib.fow_view(*args, 1, out), 0)
        self.assertEqual(out.raw.decode(), 'RNBQKBNRPPPPPPPP' + '-' * 16 + '?' * 32)


class RefTests(unittest.TestCase):
    def test_short_params_equal_safe_v35(self):
        """(a) 17, 18 and 20 parameters: safe_v35's values and node counts."""
        require_library()
        lib = base_library()
        self.assertEqual(lib.fow_version(), 4)
        rows = 0
        for board in search_boards(5402, randoms=20, replays=15)[:90]:
            moves = list(board.generate_pseudo_legal_moves())[:10]
            for extra in (0, 1, 2):
                for fog in (0, 1):
                    for vis, kd in ((0.0, (0.0, 0.0)), (0.05, (0.0, 0.0)), (0.0, (0.3, 0.15))):
                        w = weights(cpp_extra=extra, fog_checks=fog, leaf_vis=vis, kd_qr=kd[0], kd_minor=kd[1])
                        params = fastsearch.params(w, VALUES)
                        counts = [20] + ([18] if kd == (0.0, 0.0) else []) + ([17] if vis == 0 and kd == (0, 0) else [])
                        for count in counts:
                            ours = raw_row(fastsearch._lib, board, moves, params, count)
                            theirs = raw_row(lib, board, moves, params, count)
                            self.assertEqual(ours, theirs, (board.fen(), extra, fog, vis, kd, count))
                            self.assertEqual(ours[0], 0)
                            rows += 1
        self.assertGreater(rows, 1500)

    def test_own_balance_reference_is_today(self):
        """(b) isx_ref_mode 1 with ref = the board's own balance: today's values and nodes."""
        require_library()
        rows = 0
        for board in search_boards(5403, randoms=20, replays=15)[:80]:
            moves = list(board.generate_pseudo_legal_moves())[:12]
            for extra in (0, 2):
                for fog in (0, 1):
                    for vis, kd in ((0.0, (0.0, 0.0)), (0.05, (0.3, 0.15))):
                        w = weights(cpp_extra=extra, fog_checks=fog, leaf_vis=vis, kd_qr=kd[0], kd_minor=kd[1])
                        ref = fastsearch.balance(board, w, VALUES)
                        today = raw_row(fastsearch._lib, board, moves, fastsearch.params(w, VALUES), 20)
                        fixed = raw_row(fastsearch._lib, board, moves, fastsearch.params_ref(w, VALUES, ref), 22)
                        self.assertEqual(today, fixed, (board.fen(), extra, fog, vis, kd))
                        self.assertEqual(fastsearch.row_ref(board, moves, w, VALUES, 0.0, ref),
                                         fastsearch.row(board, moves, w, VALUES, 0.0))
                        # mode 0 ignores the reference
                        off = (ctypes.c_double * 22)(*fastsearch.params(w, VALUES), 0.0, ref + 7.0)
                        self.assertEqual(raw_row(fastsearch._lib, board, moves, off, 22), today)
                        rows += 1
        # without rel_eval the reference does not matter
        board = search_boards(5404, randoms=3, replays=0)[0]
        moves = list(board.generate_pseudo_legal_moves())
        w = weights(rel_eval=0, cpp_extra=1)
        self.assertEqual(fastsearch.row_ref(board, moves, w, VALUES, 0.0, 5.0),
                         fastsearch.row(board, moves, w, VALUES, 0.0))
        self.assertGreater(rows, 500)

    def test_arbitrary_reference_flat_python(self):
        """(c) with pimc_depth 0, q_evasions 0, fog_checks 0, extra 0 a move's value is the min over the
        replies of 0.9 tanh((material after the reply - ref) / scale) (or the terminal value)."""
        require_library()
        w = weights(pimc_depth=0, q_evasions=0, fog_checks=0, cpp_extra=0)
        checked = 0
        for board in search_boards(5405, randoms=20, replays=10)[:70]:
            moves = list(board.generate_pseudo_legal_moves())[:8]
            own = fastsearch.balance(board, w, VALUES)
            for shift in (-3.0, -1.0, 0.0, 2.5):
                ref = own + shift
                values, _ = fastsearch.row_ref(board, moves, w, VALUES, 0.0, ref)
                for move, value in zip(moves, values):
                    self.assertAlmostEqual(value, flat_value(board, move, ref, 4.0), delta=1e-12,
                                           msg=(board.fen(), move.uci(), shift))
                    checked += 1
        self.assertGreater(checked, 1500)

    def test_clairvoyant_identity(self):
        """(d) T2: min_r max_a2 row_ref(extra 0, fog_checks 0, ref = balance(w)) = row(extra 2, fog_checks 0)
        on >= 500 (world, move) pairs, |delta| <= 1e-12 (also with leaf_vis and kd on)."""
        require_library()
        rng = random.Random(5406)
        worlds = search_boards(5406, randoms=40, replays=40)
        rng.shuffle(worlds)
        settings = [(weights(fog_checks=0, cpp_extra=0), 520),
                    (weights(fog_checks=0, cpp_extra=0, leaf_vis=0.05, kd_qr=0.3, kd_minor=0.15), 100)]
        worst, pairs, start = 0.0, 0, 0
        for w0, wanted in settings:
            w2 = dict(w0, cpp_extra=2)
            done = 0
            for world in worlds[start:]:
                start += 1
                moves = list(world.generate_pseudo_legal_moves())
                for move in rng.sample(moves, min(2, len(moves))):
                    expected = fastsearch.row(world, [move], w2, VALUES, 0.0)[0][0]
                    got = clairvoyant_value(world, move, w0, fastsearch.balance(world, w0, VALUES))
                    worst = max(worst, abs(got - expected))
                    self.assertLessEqual(abs(got - expected), 1e-12, (world.fen(), move.uci()))
                    done += 1
                if done >= wanted:
                    break
            self.assertGreaterEqual(done, wanted)
            pairs += done
        print(f'\nT2 identity: {pairs} (world, move) pairs, max |delta| {worst:.3g}')

    def test_balance(self):
        """(e) fow_balance = material + leaf_vis x (vision difference) - our own kd exposure."""
        require_library()
        for board in search_boards(5407, randoms=15, replays=10)[:200]:
            side = board.turn
            material = sum(VALUES[p] * (len(board.pieces(p, side)) - len(board.pieces(p, not side)))
                           for p in range(1, 7))
            self.assertEqual(fastsearch.balance(board, SEARCH, VALUES), float(material))
            w = weights(leaf_vis=0.05, kd_qr=0.3, kd_minor=0.15)
            expected = (float(material) + 0.05 * (fastsearch.vision(board, side) - fastsearch.vision(board, not side))
                        - fastsearch.kd(board, side, 0.3, 0.15))
            self.assertAlmostEqual(fastsearch.balance(board, w, VALUES), expected, delta=1e-12)

    def test_parameter_bounds(self):
        """(f) 21 entries, a mode other than 0 / 1 and a bad reference are rejected (-1)."""
        require_library()
        board = FowBoard('r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3')
        moves = list(board.generate_pseudo_legal_moves())[:5]
        base = list(fastsearch.params(SEARCH, VALUES))
        self.assertEqual(raw_row(fastsearch._lib, board, moves, base + [1.0], 21)[0], -1)
        for mode, ref in ((2.0, 0.0), (0.5, 0.0), (-1.0, 0.0), (float('nan'), 0.0), (1.0, float('nan')),
                          (1.0, float('inf')), (1.0, 2e6), (0.0, float('nan'))):
            self.assertEqual(raw_row(fastsearch._lib, board, moves, base + [mode, ref], 22)[0], -1, (mode, ref))
        self.assertEqual(raw_row(fastsearch._lib, board, moves, base + [1.0, -1e6], 22)[0], 0)
        # entries after the 22nd are ignored
        self.assertEqual(raw_row(fastsearch._lib, board, moves, base + [1.0, 0.5, 9.0, 9.0], 24),
                         raw_row(fastsearch._lib, board, moves, base + [1.0, 0.5], 22))
        status = fastsearch._lib.fow_balance(fastsearch.words(board), 0, -1, 0,
                                             (ctypes.c_double * 21)(*base, 1.0), 21, ctypes.byref(ctypes.c_double()))
        self.assertEqual(status, -1)
        with self.assertRaises(fastsearch.Expired):
            fastsearch.row_codes(board, [fastsearch.encode(m) for m in moves],
                                 fastsearch.params_ref(weights(cpp_extra=3), VALUES, 0.0), 1e-9)


def flat_value(root, move, ref, scale):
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
        else:  # the root side is to move again
            side = child.turn
            material = sum(VALUES[p] * (len(child.pieces(p, side)) - len(child.pieces(p, not side)))
                           for p in range(1, 7))
            v = 0.9 * math.tanh((material - ref) / scale)
        best = min(best, v)
    return best


def clairvoyant_value(world, move, w0, ref):
    """ISX3 with a clairvoyant opponent (the argmin reply over all replies), the key (w, a, r) and our next
    move over all pseudo-legal moves: min_r max_a2 of rows at extra 0 against the fixed reference."""
    b1 = world.copy(stack=False)
    b1.push(move)
    t = terminal(b1)
    if t is not None:
        return -t
    replies = list(b1.generate_pseudo_legal_moves())
    if not replies:
        return 1.0
    params = fastsearch.params_ref(w0, VALUES, ref)
    best = 1.0
    for reply in replies:
        b2 = b1.copy(stack=False)
        b2.push(reply)
        t = terminal(b2)
        if t is not None:
            v = t
        else:
            codes = fastsearch.move_codes(b2)
            v = max(fastsearch.row_codes(b2, codes, params, 0.0)[0]) if codes else -1.0
        best = min(best, v)
    return best


def isx_pair_seconds(boards, replies=8, moves=6):
    """Seconds per (world, move) of ISX3's work without the network: push, terminal, O_a, then for the first
    `replies` replies push, terminal, O_r, our moves and a row at extra 0 against the fixed reference (V35's
    search settings, fog_checks on)."""
    w0 = weights(cpp_extra=0)
    out = []
    for world in boards:
        us = world.turn
        params = fastsearch.params_ref(w0, VALUES, fastsearch.balance(world, w0, VALUES))
        for move in list(world.generate_pseudo_legal_moves())[:moves]:
            start = time.perf_counter()
            b1 = world.copy(stack=False)
            b1.push(move)
            if fastsearch.probe(b1)[0] != 2.0:
                continue
            fastsearch.view(b1, us)
            for reply in list(b1.generate_pseudo_legal_moves())[:replies]:
                b2 = b1.copy(stack=False)
                b2.push(reply)
                if fastsearch.probe(b2)[0] != 2.0:
                    continue
                fastsearch.view(b2, us)
                codes = fastsearch.move_codes(b2)
                if codes:
                    fastsearch.row_codes(b2, codes, params, 0.0)
            out.append(time.perf_counter() - start)
    return out


class TimingTests(unittest.TestCase):
    def test_t3_median_per_world_move(self):
        """T3: median <= 6 ms per (world, move) without the network, on 200 arena boards."""
        require_library()
        if not POP_META.is_file():
            self.skipTest('no data/opp/pop_v2/meta.json')
        boards = pop_test_boards()
        self.assertEqual(len(boards), 200)
        isx_pair_seconds(boards[:5])  # warm-up
        seconds = isx_pair_seconds(boards)
        median = statistics.median(seconds)
        p90 = sorted(seconds)[int(0.9 * (len(seconds) - 1))]
        print(f'\nT3: {len(seconds)} (world, move) pairs on {len(boards)} boards: median {1e3 * median:.2f} ms, '
              f'mean {1e3 * statistics.mean(seconds):.2f} ms, p90 {1e3 * p90:.2f} ms')
        self.assertLessEqual(median, 0.006)


class CalibTests(unittest.TestCase):
    def test_calibration_file(self):
        data = json.loads(CALIB.read_text())
        self.assertEqual(data['classes'], ['walk_big', 'walk_pawn', 'king_hidden', 'escape_hidden', 'th_quiet'])
        self.assertEqual(data['stale_bins'], ['0-2', '3-6', '7+/never'])
        self.assertIn(data['model'], ('binned', 'fallback'))
        factors = data['factors']
        self.assertEqual(set(factors), set(data['classes']))
        for name in ('walk_big', 'walk_pawn'):
            self.assertEqual(len(factors[name]), 3)
        flat = factors['walk_big'] + factors['walk_pawn'] + [factors[c] for c in ('king_hidden', 'escape_hidden',
                                                                                 'th_quiet')]
        self.assertTrue(all(isinstance(f, float) and math.isfinite(f) and f >= 0.0 for f in flat), flat)
        check = data['check_B']
        rules = check['rules']
        cells_ok = all(abs(c['pred'] - c['real']) <= rules['cell_tolerance'] * c['real']
                       for c in check['cells'] if c['real'] >= rules['cell_min_events'])
        pooled_ok = all(abs(c['pred'] - c['real']) <= rules['pooled_tolerance'] * c['real'] for c in check['pooled'])
        logloss_ok = check['logloss']['corrected'] <= check['logloss']['uncorrected'] + rules['logloss_margin']
        self.assertEqual(check['pass'], cells_ok and pooled_ok and logloss_ok)
        if data['model'] == 'binned':
            self.assertTrue(check['pass'])
            self.assertEqual(data['isx_lambda'], 0.5)
            self.assertTrue(all(f > 0.0 for f in flat))
        else:
            self.assertFalse(check['pass'])
            self.assertEqual(data['isx_lambda'], 0.25)
            for name in ('walk_big', 'walk_pawn'):
                self.assertEqual(factors[name][:2], [0.0, 0.0])
                self.assertGreater(factors[name][2], 0.0)


if __name__ == '__main__':
    unittest.main()
