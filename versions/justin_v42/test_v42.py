"""safe_v42 tests (task 4.62, plan logs/task462_plan.md section 3, T1). safe_v42 = safe_v41 + the WEIGHTS engine_order
and trap_veto (both 0 by default = safe_v41 exactly) + seven more names in the weights line; the time and belief
values of the ZIP are existing WEIGHTS. Run build.sh first (the engine tests skip without the binaries).
1. FilesTests: every file of safe_v41 except bot.py, engine.py, README.md and the tests is byte-identical here
   (stockfish/ included; built binaries, *.so and caches aside); bot.py and engine.py differ from safe_v41's only by
   inserted lines plus the listed version / wiring lines; README.md keeps safe_v41's below a safe_v42 section; the
   older test files change only the log prefix [safe_v41 -> [safe_v42, the weights-line tails, and test_v41.py
   skips its FilesTests, WeightsTests and SameMovesTests (replaced by this file).
2. WeightsTests: WEIGHTS = safe_v41's + engine_order 0 + trap_veto 0, in that order at the end.
3. SameMovesTests (safe_v42 with the defaults = safe_v41 move for move on recorded arena decisions: test_v41's
   play_replay, deterministic mode, the @V35 settings with the belief cap at its 2 s maximum, see SAME): engine off;
   engine on (engine_w 2, engine_count 1: one engine keeps the search order fixed); trap_veto=1 changes none of
   those moves.
4. TrapTests: trap_veto() on hand positions (it fires only in the exact position); in the 4 arena games of the trap
   (data/arena/live) safe_v42 with trap_veto=1 never plays e4d5 at our 6th move and logs ' trap_veto' there only.
5. OrderTests: with a deadline that allows k worlds (one engine), the k heaviest worlds are scored (their values and
   Pool.mass = their share): a fake engine whose scores depend only on the position and the move, and Stockfish
   (mass). Without a deadline engine_order 1 gives engine_order 0's values within 1e-9 (fake engine). Stockfish keeps
   search state from world to world, so its values depend on the order (information line); the same order in a
   fresh engine gives the same values.
6. BudgetTests: move_budget at increment 2 with the ZIP's time_reserve 40 / time_moves_left 50 / time_max_move 5 gives
   4.40 / 3.10 / 1.90 / 0.40 s at clock 185 / 120 / 60 / 25, and the plan's table for v41 and v42.
7. ProtocolTests: the ZIP's 11 settings: stdout only ready/move lines, the weights line shows each value, the moves
   carry ' sf=d/v sf_ms=t sf_mass=m'; the default weights line ends with the seven new names.
"""
import difflib
import filecmp
import hashlib
import itertools
import json
import math
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path

import chess

import bot
import engine
import time_manager
from referee import FowBoard, observation
from test_v41 import V35, play_game, play_replay
from uniform_random import candidates

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v41'
ARENA = HERE.parent.parent / 'data' / 'arena' / 'live'
CHANGED_FILES = {'bot.py', 'engine.py', 'README.md'}
NEW_FILES = {'test_v42.py'}
NEW_WEIGHTS = {'engine_order': 0, 'trap_veto': 0}
# the weights-line tails of the older tests (the default time settings; test_v41's engine test runs @V35)
TAIL0 = (' engine_w=0 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.8 engine_share=0.3 '
         'engine_order=0 trap_veto=0\\n')
TAIL2 = (' engine_w=2 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.52 engine_share=0.3 '
         'engine_order=0 trap_veto=0\\n')
ZIP_SETS = ('pimc_belief_seconds=1.9 prior_weight=0.2 opp_model=3 opp_net=1 opp_clone_mix=0.75 opp_clone_eps=0.01 '
            'engine_w=2 time_reserve=40 time_moves_left=50 engine_order=1 trap_veto=1').split()
TRAP_GAMES = ('jlqblsjb', 'dyvpidsq', '3jxuwa1l', 'fzywnsid')
TRAP_LINE = 'd2d4 c7c6 b1c3 d7d6 e2e4 d8d7 g1f3 d7e6 f1d3 d6d5'.split()
BOTH_RIGHTS = chess.BB_A1 | chess.BB_H1
E4D5 = chess.Move.from_uci('e4d5')
MOVES = [chess.Move.from_uci(m) for m in ('e2e4', 'd2d4', 'g1f3', 'b1c3', 'c2c4', 'a2a3')]


def binary(folder):
    return next((folder / 'stockfish' / name for name in engine.BINARIES if (folder / 'stockfish' / name).is_file()),
                None)


needs_engine = unittest.skipIf(binary(HERE) is None, 'run build.sh first (no Stockfish binary)')
needs_both_engines = unittest.skipIf(binary(HERE) is None or binary(BASE) is None,
                                     'run build.sh here and in safe_v41 first (no Stockfish binary)')


def load_base_weights():
    namespace = {}
    source = (BASE / 'bot.py').read_text(encoding='utf-8')
    start = source.index('WEIGHTS = {')
    end = source.index('\n}\n', start) + 3
    exec(source[start:end], namespace)
    return namespace['WEIGHTS']


def shipped_files(folder):
    """Relative paths of the folder's files, without build products (*.so, *.bin, obj-*) and caches."""
    out = set()
    for path in folder.rglob('*'):
        parts = path.relative_to(folder).parts
        if any(part == '__pycache__' or part.startswith('obj-') for part in parts):
            continue
        if path.is_file() and path.suffix not in ('.so', '.bin', '.pyc', '.tmp'):
            out.add('/'.join(parts))
    return out


def replaced_lines(name):
    """The lines of safe_v41's `name` that safe_v42 replaces (every other difference must be an insertion)."""
    old = (BASE / name).read_text(encoding='utf-8').splitlines()
    new = (HERE / name).read_text(encoding='utf-8').splitlines()
    replaced = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag in ('equal', 'insert'):
            continue
        if tag != 'replace':
            raise AssertionError(f'{name}: {tag} of {old[i1:i2]}')
        replaced += old[i1:i2]
    return replaced


class FilesTests(unittest.TestCase):
    def test_other_files_identical(self):
        ours, theirs = shipped_files(HERE), shipped_files(BASE)
        self.assertEqual(ours - theirs, NEW_FILES)
        self.assertEqual(theirs - ours, set())
        self.assertIn('stockfish/nn-1a298aa575a0.nnue', theirs)
        self.assertIn('stockfish/src/search.cpp', theirs)
        for name in sorted(theirs - CHANGED_FILES):
            if name.startswith('test_'):
                continue
            self.assertTrue(filecmp.cmp(HERE / name, BASE / name, shallow=False), name)

    def test_bot_py_only_insertions(self):
        self.assertEqual(sorted(replaced_lines('bot.py')), sorted([
            '"""safe_v41: safe_v35 + Stockfish as an evaluator of the candidate moves (task 4.60, plan '
            'logs/task460_plan.md).',
            "    print(f'[safe_v41] {message}', file=sys.stderr, flush=True)",
            "        description='Fog of War PIMC bot (safe_v41: safe_v35 + Stockfish as a move evaluator)')",
            "        'opp_clone_mix', 'opp_clone_eps', 'opp_net', 'engine_w')))"]))
        text = (HERE / 'bot.py').read_text(encoding='utf-8')
        self.assertIn('\nsafe_v41: safe_v35 + Stockfish as an evaluator of the candidate moves (task 4.60, plan '
                      'logs/task460_plan.md).\n', text)
        self.assertIn("    print(f'[safe_v42] {message}', file=sys.stderr, flush=True)\n", text)
        self.assertIn("        'opp_clone_mix', 'opp_clone_eps', 'opp_net', 'engine_w', 'time_reserve', "
                      "'time_moves_left',\n        'time_max_move', 'pimc_expand_seconds', 'engine_share', "
                      "'engine_order', 'trap_veto')))\n", text)

    def test_engine_py_only_insertions(self):
        self.assertEqual(replaced_lines('engine.py'), [
            '"""safe_v41 (task 4.60): Stockfish as an evaluator of our candidate moves in the sampled worlds.'])
        self.assertIn('\nsafe_v41 (task 4.60): Stockfish as an evaluator of our candidate moves in the sampled '
                      'worlds.\n', (HERE / 'engine.py').read_text(encoding='utf-8'))

    def test_readme_keeps_base(self):
        ours = (HERE / 'README.md').read_text(encoding='utf-8')
        theirs = (BASE / 'README.md').read_text(encoding='utf-8')
        self.assertTrue(ours.startswith('# safe_v42: '))
        self.assertTrue(ours.endswith('\n\n' + theirs))

    def test_older_tests_only_prefix_tails_and_skips(self):
        for path in sorted(BASE.glob('test_*.py')):
            theirs = path.read_text(encoding='utf-8')
            self.assertNotIn('[safe_v42', theirs, path.name)
            lines = (HERE / path.name).read_text(encoding='utf-8').split('\n')
            skips = {i for i, line in enumerate(lines) if line.startswith("@unittest.skip('safe_v42:")}
            expected = (['class FilesTests(unittest.TestCase):', 'class SameMovesTests(unittest.TestCase):',
                         'class WeightsTests(unittest.TestCase):'] if path.name == 'test_v41.py' else [])
            self.assertEqual(sorted(lines[i + 1] for i in skips), expected, path.name)
            ours = '\n'.join(line for i, line in enumerate(lines) if i not in skips)
            ours = ours.replace('[safe_v42', '[safe_v41').replace(TAIL0, ' engine_w=0\\n')
            self.assertEqual(ours.replace(TAIL2, ' engine_w=2\\n'), theirs, path.name)


class WeightsTests(unittest.TestCase):
    def test_weights(self):
        base = load_base_weights()
        self.assertEqual(bot.WEIGHTS, dict(base, **NEW_WEIGHTS))
        self.assertEqual(list(bot.WEIGHTS), list(base) + list(NEW_WEIGHTS))


# Deterministic mode with @V35, but the belief's wall-clock cap at its maximum (update_belief never gives more than
# 2 s): in deterministic mode the belief update is the only step that still has a time limit. At V35's 0.88 s the
# first recorded game (game_00435ejh) needs 0.72-0.80 s per update around its moves 15-22, so a busy machine makes
# it time out, and then safe_v41 differs even from itself (task 4.62 T1, logs/task462/suite.txt).
SAME = (*V35, '--set', 'deterministic=1', '--set', 'pimc_belief_seconds=2')
_BASE_RUNS = {}  # safe_v41's (stdout lines, stderr), shared by the tests


def base_replay(path, color, moves, extra):
    key = (path.name, color, moves, tuple(extra))
    if key not in _BASE_RUNS:
        _BASE_RUNS[key] = play_replay(BASE, path, color, moves, extra)
    return _BASE_RUNS[key]


def belief_timeouts(err):
    """The game's belief timeouts (the last timeouts= of the move lines; the counter only grows)."""
    return max((int(x) for x in re.findall(r' timeouts=(\d+)', err)), default=0)


def recorded_games():
    games = sorted(ARENA.glob('game_*.json'))
    if len(games) < 3:
        raise unittest.SkipTest('no arena replays in data/arena/live')
    return ((games[0], chess.WHITE), (games[1], chess.BLACK), (games[2], chess.WHITE))


class SameMovesTests(unittest.TestCase):
    def compare(self, base_extra, extra, label, moves=25):
        total, errors, timeouts = 0, [], 0
        for path, color in recorded_games():
            theirs, base_err = base_replay(path, color, moves, base_extra)
            ours, err = play_replay(HERE, path, color, moves, extra)
            note = (f'{label}: {path.name}; belief timeouts safe_v41 {belief_timeouts(base_err)}, '
                    f'safe_v42 {belief_timeouts(err)} (a timeout makes the moves depend on the machine load)')
            self.assertEqual(ours, theirs, note)
            self.assertEqual(ours[0], 'ready')
            self.assertNotIn('Traceback', err)
            total += len(ours) - 1
            timeouts += belief_timeouts(base_err) + belief_timeouts(err)
            errors.append(err)
        print(f'\n  SameMovesTests {label}: {total} recorded arena decisions identical to safe_v41 '
              f'(belief timeouts in these runs: {timeouts})', file=sys.stderr)
        return errors

    def test_defaults_engine_off(self):
        for err in self.compare(SAME, SAME, 'engine off'):
            self.assertIn(' engine_w=0 time_reserve=25 time_moves_left=100 time_max_move=5 pimc_expand_seconds=0.52 '
                          'engine_share=0.3 engine_order=0 trap_veto=0\n', err)
            self.assertNotIn('engine:', err)  # no engine process
            self.assertNotIn(' sf=', err)
            self.assertNotIn(' trap_veto clock=', err)

    @needs_both_engines
    def test_defaults_engine_on_one_engine(self):
        extra = (*SAME, '--set', 'engine_w=2', '--set', 'engine_count=1')
        for err in self.compare(extra, extra, 'engine on (engine_w 2, 1 engine)'):
            self.assertRegex(err, r'\[safe_v42\] engine: 1 x stockfish-(avx2|sse41)\.bin pids')
            self.assertRegex(err, r' sf=\d+/\d+ sf_ms=\d+')
            self.assertNotIn(' sf_mass=', err)
            self.assertNotIn('engine off', err)

    def test_trap_veto_changes_none_of_them(self):
        for err in self.compare(SAME, (*SAME, '--set', 'trap_veto=1'), 'trap_veto=1 (engine off)'):
            self.assertIn(' engine_order=0 trap_veto=1\n', err)
            self.assertNotIn(' trap_veto clock=', err)


def trap_view(line=TRAP_LINE):
    """Our (White's) observation after `line`, White to move."""
    board = FowBoard()
    for uci in line:
        board.push(chess.Move.from_uci(uci))
    return observation(board, chess.WHITE)


def edit(view, **squares):
    """The observation with squares replaced, e.g. edit(view, d3='-', e2='B')."""
    cells = list(view)
    for name, char in squares.items():
        cells[chess.parse_square(name)] = char
    return ''.join(cells)


class TrapTests(unittest.TestCase):
    def veto(self, view, side=chess.WHITE, rights=BOTH_RIGHTS, on=1, moves=None):
        """trap_veto() on White's candidates() of `view` (or on `moves`), as `side`: (moves, kept, vetoed)."""
        board, found = candidates(view, chess.WHITE, rights, None)
        moves = found if moves is None else moves
        saved = bot.WEIGHTS['trap_veto']
        bot.WEIGHTS['trap_veto'] = on
        bot.TRAP_STATE['vetoed'] = False
        try:
            kept = bot.trap_veto(board, moves, side)
            return moves, kept, bot.TRAP_STATE['vetoed']
        finally:
            bot.WEIGHTS['trap_veto'] = saved
            bot.TRAP_STATE['vetoed'] = False

    def test_the_trap_position(self):
        moves, kept, vetoed = self.veto(trap_view())
        self.assertIn(E4D5, moves)
        self.assertTrue(vetoed)
        self.assertEqual(kept, [move for move in moves if move != E4D5])
        self.assertEqual(len(kept), len(moves) - 1)
        moves, kept, vetoed = self.veto(trap_view(), on=0)  # the default: unchanged
        self.assertIs(kept, moves)
        self.assertFalse(vetoed)

    def test_only_the_exact_position(self):
        view = trap_view()
        cases = {
            'we are Black': dict(view=view, side=chess.BLACK),
            'queenside right gone': dict(view=view, rights=chess.BB_H1),
            'kingside right gone': dict(view=view, rights=chess.BB_A1),
            'bishop on e2, not d3': dict(view=edit(view, d3='-', e2='B')),
            'h-pawn on h3': dict(view=edit(view, h2='-', h3='P')),
            'a pawn missing': dict(view=edit(view, a2='-')),
            'an extra knight on b1': dict(view=edit(view, b1='N')),
            'e4d5 is the only candidate': dict(view=view, moves=[E4D5]),
            'nothing to take on d5': dict(view=trap_view(TRAP_LINE[:-1] + ['a7a6'])),
            # Codex 462a P2: a queen (not a pawn) on d5 - e4xd5 wins it and must never be vetoed
            'the black queen on d5': dict(view=trap_view('d2d4 e7e6 b1c3 f8b4 e2e4 d8h4 g1f3 h4h5 f1d3 h5d5'.split())),
            'a black knight on d5': dict(view=edit(trap_view(), d5='n')),
        }
        for label, case in cases.items():
            moves, kept, vetoed = self.veto(**case)
            self.assertFalse(vetoed, label)
            self.assertIs(kept, moves, label)
        self.assertNotIn(E4D5, candidates(trap_view(TRAP_LINE[:-1] + ['a7a6']), chess.WHITE, BOTH_RIGHTS, None)[1])

    def trap_games(self):
        paths = [ARENA / f'game_{name}.json' for name in TRAP_GAMES]
        if not all(path.is_file() for path in paths):
            self.skipTest('the trap games are not in data/arena/live')
        return paths

    def test_recorded_trap_positions(self):
        for path in self.trap_games():
            frames = json.loads(path.read_text())['frames']
            self.assertEqual([frame['move'] for frame in frames[1:12]], TRAP_LINE + ['e4d5'], path.name)
            self.assertEqual(frames[10]['white'], trap_view(), path.name)
            _, moves = candidates(frames[10]['white'], chess.WHITE, BOTH_RIGHTS, frames[9]['white'])
            self.assertIn(E4D5, moves)
            _, kept, vetoed = self.veto(frames[10]['white'], moves=moves)
            self.assertTrue(vetoed, path.name)
            self.assertEqual(kept, [move for move in moves if move != E4D5])

    def test_trap_games_never_e4d5_at_move_6(self):
        extra = (*V35, '--set', 'deterministic=1')
        sixth, without = [], []
        for path in self.trap_games():
            out, err = play_replay(HERE, path, chess.WHITE, 6, (*extra, '--set', 'trap_veto=1'))
            self.assertEqual(out[0], 'ready')
            self.assertEqual(len(out), 7, err[-3000:])
            self.assertNotEqual(out[6], 'move e4d5', path.name)
            self.assertRegex(err, r'\] move 6: [a-h][1-8][a-h][1-8]\S* .* trap_veto clock=')
            self.assertEqual(err.count(' trap_veto clock='), 1, path.name)  # only at move 6
            self.assertNotIn('Traceback', err)
            sixth.append(out[6].split()[1])
            out, _ = play_replay(HERE, path, chess.WHITE, 6, extra)  # information: trap_veto 0
            without.append(out[6].split()[1] if len(out) == 7 else '?')
        print(f'\n  TrapTests: move 6 with trap_veto=1: {sixth}; with the default trap_veto=0: {without}',
              file=sys.stderr)


FAKE_CP = '''
def cp(fen, move):
    return int(hashlib.sha256((fen + ' ' + move).encode()).hexdigest()[:8], 16) % 1201 - 600
'''
FAKE_ENGINE = '''#!PYTHON
"""test_v42's fake UCI engine: the score of a move depends only on the position and the move."""
import hashlib
import sys
import time
''' + FAKE_CP + '''

fen = None
while True:
    line = sys.stdin.readline()
    if not line:  # end of input
        break
    parts = line.split()
    if not parts:
        continue
    if parts[0] == 'uci':
        print('id name fake', flush=True)
        print('uciok', flush=True)
    elif parts[0] == 'isready':
        print('readyok', flush=True)
    elif parts[0] == 'position':
        fen = ' '.join(parts[2:8]) if parts[1] == 'fen' else 'startpos'
    elif parts[0] == 'go':
        if 'searchmoves' not in parts:  # engine.Engine's self-test
            print('info depth 2 multipv 1 score cp 20 nodes 10 pv e2e4', flush=True)
            print('bestmove e2e4', flush=True)
            continue
        time.sleep(DELAY)
        moves = parts[parts.index('searchmoves') + 1:]
        for k, move in enumerate(moves, 1):
            print(f'info depth 3 multipv {k} score cp {cp(fen, move)} nodes 10 pv {move}', flush=True)
        print('bestmove ' + moves[0], flush=True)
    elif parts[0] == 'quit':
        break
'''
_namespace = {'hashlib': hashlib}
exec(FAKE_CP, _namespace)
fake_cp = _namespace['cp']


def pawn_worlds(weights):
    """Distinct valid worlds, White to move (the start position with some black pawns on rank 6), one per weight
    (the draw order); MOVES are legal in each."""
    worlds = []
    for combo, weight in zip(itertools.islice(itertools.product((0, 1), repeat=8), 3, None, 7), weights):
        board = chess.Board()
        for file, up in enumerate(combo):
            if up:
                board.remove_piece_at(chess.square(file, 6))
                board.set_piece_at(chess.square(file, 5), chess.Piece(chess.PAWN, chess.BLACK))
        worlds.append((board, weight))
    assert len({board.fen() for board, _ in worlds}) == len(weights)
    return worlds


def ascending(count):
    """Weights 1..count (sum 1): the draw order runs from the lightest to the heaviest world."""
    return [(i + 1) / (count * (count + 1) / 2) for i in range(count)]


def heaviest_first(worlds):
    return sorted(range(len(worlds)), key=lambda i: worlds[i][1], reverse=True)


class OrderTests(unittest.TestCase):
    def fake_pool(self, folder, delay):
        path = Path(folder) / engine.BINARIES[0]
        path.write_text(FAKE_ENGINE.replace('PYTHON', sys.executable).replace('DELAY', repr(delay)))
        path.chmod(0o755)
        pool = engine.Pool()
        self.assertTrue(pool.start(1, folder=folder), pool.error)
        return pool

    def fake_values(self, worlds, scored):
        """The belief-weighted mean of the fake engine's values over the worlds `scored` (indices)."""
        totals, mass = {move: 0.0 for move in MOVES}, 0.0
        for i in scored:
            board, weight = worlds[i]
            fen = engine.world_command(engine.chess_board(board, chess.WHITE), MOVES)[0]
            for move in MOVES:
                totals[move] += weight * math.tanh(fake_cp(fen, move.uci()) / engine.CP_SCALE)
            mass += weight
        return {move: totals[move] / mass for move in MOVES}

    def check_prefix(self, pool, worlds, order, sequence, delays=(0.2, 0.4, 0.8)):
        """Run values() with a deadline until it scores some but not all worlds; the scored worlds must be the
        first `done` of `sequence` (values and mass)."""
        pool.order = order
        for seconds in delays:
            values, done, valid = pool.values(worlds, MOVES, chess.WHITE, time.monotonic() + seconds, 'depth 3')
            if 0 < done < len(worlds):
                break
        self.assertEqual(valid, len(worlds))
        self.assertTrue(0 < done < len(worlds), (order, done))
        self.assertTrue(pool.alive)
        scored = sequence[:done]
        self.assertAlmostEqual(pool.mass, sum(worlds[i][1] for i in scored), delta=1e-9)
        return values, scored

    def test_fake_engine_deadline_scores_the_heaviest_worlds(self):
        worlds = pawn_worlds(ascending(10))
        with tempfile.TemporaryDirectory() as folder:
            pool = self.fake_pool(folder, 0.04)
            try:
                for order, sequence in ((True, heaviest_first(worlds)), (False, list(range(len(worlds))))):
                    values, scored = self.check_prefix(pool, worlds, order, sequence)
                    want = self.fake_values(worlds, scored)
                    for move in MOVES:
                        self.assertAlmostEqual(values[move], want[move], delta=1e-9)
                    if order:
                        self.assertEqual(sorted(scored), list(range(10 - len(scored), 10)))  # the heaviest
                # a stable sort: equal weights keep the draw order
                equal = pawn_worlds([0.1] * 10)
                values, scored = self.check_prefix(pool, equal, True, list(range(10)))
                want = self.fake_values(equal, scored)
                for move in MOVES:
                    self.assertAlmostEqual(values[move], want[move], delta=1e-9)
            finally:
                pool.close()

    def test_fake_engine_no_deadline_same_values(self):
        worlds = pawn_worlds(ascending(10))
        worlds.append(worlds[3])  # a repeated draw: scored once, weights add up
        with tempfile.TemporaryDirectory() as folder:
            pool = self.fake_pool(folder, 0.0)
            try:
                results = {}
                for order in (False, True):
                    pool.order = order
                    values, done, valid = pool.values(worlds, MOVES, chess.WHITE, time.monotonic() + 60, 'depth 3')
                    self.assertEqual((done, valid), (10, 10))
                    self.assertAlmostEqual(pool.mass, 1.0, delta=1e-9)
                    results[order] = values
            finally:
                pool.close()
        merged = [(board, weight) for board, weight in worlds[:10]]
        merged[3] = (merged[3][0], 2 * merged[3][1])
        want = self.fake_values(merged, range(10))
        for move in MOVES:
            self.assertAlmostEqual(results[True][move], results[False][move], delta=1e-9)
            self.assertAlmostEqual(results[True][move], want[move], delta=1e-9)

    @needs_engine
    def test_stockfish_deadline_scores_the_heaviest_worlds(self):
        worlds = pawn_worlds(ascending(24))
        pool = engine.Pool()
        self.assertTrue(pool.start(1), pool.error)
        try:
            for order, sequence in ((True, heaviest_first(worlds)), (False, list(range(len(worlds))))):
                self.check_prefix(pool, worlds, order, sequence, delays=(0.005, 0.01, 0.02, 0.04, 0.08, 0.16))
        finally:
            pool.close()

    @needs_engine
    def test_stockfish_no_deadline(self):
        worlds = pawn_worlds(ascending(24))
        runs = []
        for order in (False, True, False, True):
            pool = engine.Pool()  # a fresh engine each time
            self.assertTrue(pool.start(1), pool.error)
            try:
                pool.order = order
                values, done, valid = pool.values(worlds, MOVES, chess.WHITE, time.monotonic() + 60, 'depth 3')
                self.assertEqual((done, valid), (24, 24))
                self.assertAlmostEqual(pool.mass, 1.0, delta=1e-9)
                runs.append(values)
            finally:
                pool.close()
        self.assertEqual(runs[0], runs[2])  # the same order: the same values
        self.assertEqual(runs[1], runs[3])
        gap = max(abs(runs[1][move] - runs[0][move]) for move in MOVES)
        print(f'\n  OrderTests (information): Stockfish, heaviest first vs draw order, no deadline: largest value '
              f'difference {gap:.4f} (Stockfish keeps search state from world to world)', file=sys.stderr)


class BudgetTests(unittest.TestCase):
    def weights(self, **changes):
        return dict(load_base_weights(), **NEW_WEIGHTS, **changes)

    def test_zip_targets(self):
        weights = self.weights(time_reserve=40.0, time_moves_left=50.0, time_max_move=5.0)
        for clock, target in ((185, 4.40), (120, 3.10), (60, 1.90), (25, 0.40)):
            self.assertAlmostEqual(time_manager.move_budget(clock, 2.0, weights), target, delta=1e-9, msg=clock)

    def test_plan_table(self):
        v41, v42 = self.weights(), self.weights(time_reserve=40.0, time_moves_left=50.0)
        table = {210: (3.35, 4.90), 185: (3.10, 4.40), 150: (2.75, 3.70), 120: (2.45, 3.10), 80: (2.05, 2.30),
                 60: (1.85, 1.90)}
        for clock, (old, new) in table.items():
            self.assertAlmostEqual(time_manager.move_budget(clock, 2.0, v41), old, delta=1e-9, msg=clock)
            self.assertAlmostEqual(time_manager.move_budget(clock, 2.0, v42), new, delta=1e-9, msg=clock)
        self.assertIs(bot.move_budget, time_manager.move_budget)


class ProtocolTests(unittest.TestCase):
    def weights_line(self, err):
        match = re.search(r'\[safe_v42\] weights: (.*)\n', err)
        self.assertIsNotNone(match, err[-2000:])
        return dict(item.split('=', 1) for item in match.group(1).split())

    def check_clean(self, out, moves):
        self.assertEqual(out[0], 'ready')
        self.assertEqual(len(out), moves + 1, out)
        for line in out[1:]:
            self.assertRegex(line, r'^move [a-h][1-8][a-h][1-8][qrbn]?$')

    @needs_engine
    def test_zip_settings(self):
        out, err = play_game(HERE, chess.WHITE, 5, 4, tuple(x for item in ZIP_SETS for x in ('--set', item)))
        self.check_clean(out, 4)
        shown = self.weights_line(err)
        for item in ZIP_SETS:
            name, value = item.split('=')
            self.assertEqual(shown[name], value, name)
        self.assertEqual((shown['time_max_move'], shown['pimc_expand_seconds'], shown['engine_share']),
                         ('5', '0.8', '0.3'))
        self.assertRegex(err, r'\[safe_v42\] engine: 2 x stockfish-(avx2|sse41)\.bin pids')
        self.assertRegex(err, r' sf=\d+/\d+ sf_ms=\d+ sf_mass=[01]\.\d\d')
        self.assertNotIn('Traceback', err)
        self.assertNotIn('engine off', err)

    def test_default_weights_line(self):
        out, err = play_game(HERE, chess.WHITE, 5, 1)
        self.check_clean(out, 1)
        self.assertIn(TAIL0.replace('\\n', '\n'), err)
        self.assertEqual(list(self.weights_line(err))[-8:], ['engine_w', 'time_reserve', 'time_moves_left',
                                                             'time_max_move', 'pimc_expand_seconds', 'engine_share',
                                                             'engine_order', 'trap_veto'])


if __name__ == '__main__':
    unittest.main()
