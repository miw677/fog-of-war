"""safe_v12 tests: the PIMC world search in worker processes (task 4.16).

1. DefaultTests: workers=2; the safe_v11 weights are unchanged.
2. RowsTests (and InheritedFdTests: a worker closes the fds it is given): Pool.rows gives the same rows as the serial Search.world_row (one Search per board and
   one Search for all boards) on worlds of real belief states and on random positions; a deadline in
   the past gives no rows and the pool still works afterwards; a tight deadline answers soon after
   it; weights travel with each decision (changing them changes the rows).
3. EvaluateTests: workers.evaluate equals Search.evaluate when every world finishes (values, completed
   worlds, expired, mass), with equal and unequal weights and repeated draws; prefix rule (a missing
   row stops the count, later complete rows do not count); widening decided at the start.
4. FailureTests: a killed worker -> PoolBroken, and search_values closes the pool and finishes on one
   core with the same values; an exception inside a worker -> WorkerError (every worker has answered,
   the pool still works); a hung worker -> PoolBroken soon after deadline + GRACE.
5. GraceTests / ParentDeathTests (Codex 416v): two late workers do not get GRACE each; the workers
   exit when the main process is killed (no worker holds the main end of its own pipe).
   ChooseMoveFallbackTests: a worker exception -> choose_move returns the rule fallback (a legal
   move), the pool stays and the next decision searches on it.
   ChooseMoveTests: self-play with the pool makes the same moves (and the same notes apart from the
   node count) as without it, with deterministic (unlimited) search.
6. ProtocolTests: one real game of safe_v12 against itself through the local referee (stdout is
   checked by the referee); the weights line shows workers=2 and both pools start; a bot that exits
   normally leaves no worker behind; workers=0 starts no pool.
"""
import os
import random
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
import pimc
import workers
from pimc import Search
from referee import FowBoard, observation, run_match
from test_v8 import random_positions

HERE = Path(__file__).resolve().parent
INF = float('inf')


def decision_cases(side, seed, plies=40, every=4, count=48, limit=8):
    """(worlds, moves) at our decisions of a random self-play game: weighted draws of the real belief
    (repeats share one board object, as belief.sample_weighted gives them) and our candidate moves."""
    board = FowBoard()
    tracker = bot.ObservationTracker(side)
    belief = bot.BeliefTracker(side, max_particles=120, rng=random.Random(seed))
    rng = random.Random(seed + 7)
    failures, cases, decisions = 0, [], 0
    for ply in range(plies):
        if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
            break
        view = observation(board, side)
        tracker.observe(view)
        _, failures = bot.update_belief(belief, view, 180.0, failures)
        moves = list(board.generate_pseudo_legal_moves())
        if not moves:
            break
        if board.turn == side:
            _, ours = bot.candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)
            decisions += 1
            if decisions % every == 2 and belief.particles and len(ours) >= 3:
                draws = belief.sample_weighted(count)
                copies = {}
                worlds = [(copies.setdefault(id(b), b.copy(stack=False)), w) for b, w in draws]
                cases.append((worlds, ours[:limit]))
            move = rng.choice(ours) if ours else rng.choice(moves)
            tracker.record_move(move)
            belief.record_our_move(move)
        else:
            pushy = [m for m in moves if board.is_capture(m) or board.gives_check(m)]
            move = rng.choice(pushy if pushy and rng.random() < 0.6 else moves)
        board.push(move)
        enemy_king = board.king(not board.turn)
        if enemy_king is not None and board.is_attacked_by(board.turn, enemy_king):
            break
    return cases


def decision_state(side, seed, nth, plies=60):
    """(tracker, belief, my_moves) at our nth decision (before our move) of a random self-play game."""
    board = FowBoard()
    tracker = bot.ObservationTracker(side)
    belief = bot.BeliefTracker(side, max_particles=120, rng=random.Random(seed))
    rng = random.Random(seed + 7)
    failures = my_moves = 0
    for _ in range(plies):
        view = observation(board, side)
        tracker.observe(view)
        _, failures = bot.update_belief(belief, view, 180.0, failures)
        moves = list(board.generate_pseudo_legal_moves())
        if board.turn == side:
            if my_moves == nth:
                return tracker, belief, my_moves
            _, ours = bot.candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)
            move = rng.choice(ours)
            tracker.record_move(move)
            belief.record_our_move(move)
            my_moves += 1
        else:
            move = rng.choice(moves)
        board.push(move)
    raise AssertionError('game too short')


def serial_rows(boards, moves, weights=None, fresh=False):
    weights = dict(weights or bot.WEIGHTS)
    search = Search(INF, weights, bot.VALUES, reuse=True)
    out = []
    for board in boards:
        if fresh:
            search = Search(INF, weights, bot.VALUES, reuse=True)
        row = search.world_row(board, moves)
        out.append([row[move] for move in moves])
    return out


class DefaultTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(bot.WEIGHTS['workers'], 2)
        # safe_v11's values stay
        self.assertEqual(bot.WEIGHTS['fog_miss_them_capture'], 0.06)
        self.assertEqual(bot.WEIGHTS['fog_miss_them'], 0.25)
        self.assertEqual(bot.WEIGHTS['repeat_ev'], 0.0)  # safe_v13: safe_v9's rule


class PoolTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = workers.Pool(2)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()


class RowsTests(PoolTestCase):
    def test_rows_equal_serial_on_belief_worlds(self):
        compared = 0
        for side, seed in ((chess.WHITE, 3), (chess.BLACK, 4), (chess.WHITE, 5)):
            for worlds, moves in decision_cases(side, seed):
                boards, _ = workers.distinct(worlds)
                rows, nodes = self.pool.rows(boards, moves, INF, bot.WEIGHTS, bot.VALUES)
                self.assertEqual(rows, serial_rows(boards, moves, fresh=True))
                shared = serial_rows(boards, moves)
                for row, reference in zip(rows, shared):
                    for value, expected in zip(row, reference):
                        self.assertAlmostEqual(value, expected, places=12)
                self.assertGreater(nodes, 0)
                compared += len(boards)
        self.assertGreater(compared, 150)

    def test_rows_equal_serial_on_random_positions(self):
        for board in random_positions(30, seed=11):
            moves = list(board.generate_pseudo_legal_moves())[:6]
            rows, _ = self.pool.rows([board, board.copy(stack=False)], moves, INF,
                                     bot.WEIGHTS, bot.VALUES)
            reference = serial_rows([board], moves, fresh=True)[0]
            self.assertEqual(rows, [reference, reference], board.fen())

    def test_past_deadline_then_normal(self):
        board = random_positions(1, seed=12)[0]
        moves = list(board.generate_pseudo_legal_moves())[:4]
        rows, nodes = self.pool.rows([board] * 3, moves, time.monotonic() - 1.0,
                                     bot.WEIGHTS, bot.VALUES)
        self.assertEqual((rows, nodes), ([None, None, None], 0))
        rows, _ = self.pool.rows([board], moves, INF, bot.WEIGHTS, bot.VALUES)
        self.assertEqual(rows, serial_rows([board], moves, fresh=True))

    def test_tight_deadline_answers_in_time(self):
        cases = decision_cases(chess.WHITE, 21, plies=30, count=200)
        worlds, moves = cases[-1]
        boards, _ = workers.distinct(worlds)
        heavy = dict(bot.WEIGHTS, pimc_depth=8, q_evasions=4)
        started = time.monotonic()
        rows, _ = self.pool.rows(boards * 200, moves, started + 0.05, heavy, bot.VALUES)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.05 + 0.05)  # nothing is handed out after the deadline
        self.assertIn(None, rows)
        # the pool is fine afterwards
        rows, _ = self.pool.rows(boards[:2], moves, INF, bot.WEIGHTS, bot.VALUES)
        self.assertEqual(rows, serial_rows(boards[:2], moves, fresh=True))

    def test_weights_travel_with_each_decision(self):
        changed = 0
        for worlds, moves in decision_cases(chess.BLACK, 6)[:6]:
            boards, _ = workers.distinct(worlds)
            other = dict(bot.WEIGHTS, fog_miss_us=0.0, fog_miss_them=0.0, pimc_depth=1)
            rows, _ = self.pool.rows(boards, moves, INF, other, bot.VALUES)
            self.assertEqual(rows, serial_rows(boards, moves, other, fresh=True))
            changed += rows != serial_rows(boards, moves, fresh=True)
        self.assertGreater(changed, 0)


class InheritedFdTests(unittest.TestCase):
    def test_worker_closes_the_given_fds(self):
        # The bot passes the protocol (stdout) fd: once the parent closes its copy, the reader must
        # see EOF, i.e. no worker still holds the write end.
        import select
        read_end, write_end = os.pipe()
        pool = workers.Pool(2, close_fds=(write_end,))
        try:
            os.close(write_end)
            ready, _, _ = select.select([read_end], [], [], 2.0)
            self.assertEqual(ready, [read_end])
            self.assertEqual(os.read(read_end, 1), b'')
        finally:
            os.close(read_end)
            pool.close()


class FakePool:
    """rows() from the serial search, with some boards left unfinished."""

    def __init__(self, missing=()):
        self.missing = set(missing)

    def rows(self, boards, moves, deadline, weights, values):
        rows = serial_rows(boards, moves, weights, fresh=True)
        return [None if index in self.missing else row for index, row in enumerate(rows)], 7


class EvaluateTests(PoolTestCase):
    def check_same(self, worlds, moves):
        risks = dict.fromkeys(moves, 0.0)
        serial = Search(INF, bot.WEIGHTS, bot.VALUES, reuse=True).evaluate(
            moves, worlds, risks, len(worlds))
        search = Search(INF, bot.WEIGHTS, bot.VALUES, reuse=True)
        parallel, used = workers.evaluate(self.pool, search, moves, [], worlds, risks, len(worlds))
        self.assertEqual(used, moves)
        self.assertEqual((parallel.worlds, parallel.expired), (serial.worlds, serial.expired))
        self.assertEqual(parallel.mass, serial.mass)
        self.assertEqual(set(parallel.values), set(serial.values))
        for move in moves:
            self.assertAlmostEqual(parallel.values[move], serial.values[move], places=12)
        self.assertEqual(parallel.nodes, search.nodes)
        self.assertGreater(parallel.nodes, 0)

    def test_same_values_as_serial_weighted_draws(self):
        cases = decision_cases(chess.WHITE, 8) + decision_cases(chess.BLACK, 9)
        repeated = 0
        for worlds, moves in cases:
            self.check_same(worlds, moves)
            repeated += pimc.repeated(worlds)
        self.assertGreaterEqual(len(cases), 6)
        self.assertGreater(repeated, 0)

    def test_same_values_as_serial_equal_weights(self):
        for worlds, moves in decision_cases(chess.BLACK, 10)[:5]:
            boards, _ = workers.distinct(worlds)
            self.check_same(boards, moves)  # plain boards weigh 1

    def test_same_values_as_serial_unequal_weights(self):
        # The bot's draws all weigh the same (systematic resampling), but evaluate() also takes
        # unequal weights (weighted mean over the completed draws, mass): pin that path too.
        rng = random.Random(16)
        for worlds, moves in decision_cases(chess.WHITE, 17)[:4]:
            boards, _ = workers.distinct(worlds)
            pairs = [(rng.choice(boards), rng.choice((0.1, 0.25, 0.5, 1.0, 2.0)))
                     for _ in range(len(worlds))]
            self.assertFalse(pimc.equal_weights(pairs))
            self.check_same(pairs, moves)

    def test_prefix_rule(self):
        worlds, moves = decision_cases(chess.WHITE, 13)[2]
        boards, order = workers.distinct(worlds)
        self.assertGreater(len(boards), 3)
        first_missing = order[2]  # the board of the third draw is unfinished
        pairs = worlds
        expected = next(i for i, slot in enumerate(order) if slot == first_missing)
        search = Search(INF, bot.WEIGHTS, bot.VALUES)
        risks = dict.fromkeys(moves, 0.0)
        result, _ = workers.evaluate(FakePool({first_missing}), search, moves, [], pairs, risks,
                                     len(pairs))
        self.assertEqual(result.worlds, expected)
        self.assertTrue(result.expired)
        self.assertEqual(result.nodes, 7)
        # the same numbers as a serial evaluate over the complete prefix only
        prefix = Search(INF, bot.WEIGHTS, bot.VALUES, reuse=True).evaluate(
            moves, pairs[:expected], risks, len(pairs))
        for move in moves:
            self.assertAlmostEqual(result.values[move], prefix.values[move], places=12)
        self.assertEqual(result.mass, pimc.completed_share(pairs, expected))

    def test_nothing_finished(self):
        worlds, moves = decision_cases(chess.WHITE, 13)[1]
        boards, _ = workers.distinct(worlds)
        search = Search(INF, bot.WEIGHTS, bot.VALUES)
        result, _ = workers.evaluate(FakePool(range(len(boards))), search, moves, [], worlds,
                                     dict.fromkeys(moves, 0.0), len(worlds))
        self.assertEqual((result.worlds, result.expired, result.values), (0, True, {}))

    def test_widening_decided_at_the_start(self):
        worlds, moves = decision_cases(chess.BLACK, 14)[1]
        eligible, extras = moves[:3], moves[3:6]
        self.assertTrue(extras)
        risks = dict.fromkeys(moves, 0.0)
        with patch('time.monotonic', return_value=100.0):
            search = Search(100.0 + bot.WEIGHTS['pimc_expand_seconds'] + 0.01, bot.WEIGHTS,
                            bot.VALUES)
            _, used = workers.evaluate(FakePool(), search, eligible, extras, worlds, risks, 4)
            self.assertEqual(used, eligible + extras)
            search = Search(100.0 + bot.WEIGHTS['pimc_expand_seconds'] - 0.01, bot.WEIGHTS,
                            bot.VALUES)
            _, used = workers.evaluate(FakePool(), search, eligible, extras, worlds, risks, 4)
            self.assertEqual(used, eligible)


def raise_on_marker(self, world, moves):
    if world.halfmove_clock == 77:
        raise RuntimeError('simulated search bug')
    return ORIGINAL_ROW(self, world, moves)


def sleep_on_marker(self, world, moves):
    if world.halfmove_clock == 78:
        time.sleep(1.5)
    return ORIGINAL_ROW(self, world, moves)


ORIGINAL_ROW = Search.world_row


class FailureTests(unittest.TestCase):
    def setUp(self):
        self.worlds, self.moves = decision_cases(chess.WHITE, 15)[0]
        self.boards, _ = workers.distinct(self.worlds)

    def marked(self, halfmove):
        board = self.boards[0].copy(stack=False)
        board.halfmove_clock = halfmove
        return board

    def test_killed_worker_breaks_the_pool(self):
        pool = workers.Pool(2)
        try:
            pool.processes[0].kill()
            pool.processes[0].join(timeout=2)
            with self.assertRaises(workers.PoolBroken):
                pool.rows(self.boards, self.moves, time.monotonic() + 5, bot.WEIGHTS, bot.VALUES)
        finally:
            pool.close()

    def test_search_values_falls_back_to_one_core(self):
        pool = workers.Pool(2)
        pool.processes[1].kill()
        pool.processes[1].join(timeout=2)
        risks = dict.fromkeys(self.moves, 0.0)
        search = Search(INF, bot.WEIGHTS, bot.VALUES, reuse=True)
        with patch.object(bot, 'POOL', pool), patch.object(bot, 'log') as log:
            result, used = bot.search_values(search, self.moves, [], False, self.worlds, risks,
                                             len(self.worlds))
            self.assertIsNone(bot.POOL)
        self.assertEqual(pool.processes, [])  # closed
        self.assertIn('worker pool failed', log.call_args[0][0])
        serial = Search(INF, bot.WEIGHTS, bot.VALUES, reuse=True).evaluate(
            self.moves, self.worlds, risks, len(self.worlds))
        self.assertEqual(used, self.moves)
        self.assertEqual(result.values, serial.values)
        self.assertEqual(result.worlds, serial.worlds)

    def test_exception_in_a_worker(self):
        with patch.object(Search, 'world_row', raise_on_marker):
            pool = workers.Pool(2)  # the workers inherit the patched method
        try:
            boards = self.boards[:3] + [self.marked(77)] + self.boards[3:6]
            with self.assertRaises(workers.WorkerError) as caught:
                pool.rows(boards, self.moves, INF, bot.WEIGHTS, bot.VALUES)
            self.assertIn('simulated search bug', str(caught.exception))
            # every worker answered: the pool still works
            rows, _ = pool.rows(self.boards[:4], self.moves, INF, bot.WEIGHTS, bot.VALUES)
            self.assertEqual(rows, serial_rows(self.boards[:4], self.moves, fresh=True))
        finally:
            pool.close()

    def test_choose_move_rule_fallback_on_worker_exception(self):
        risks = dict.fromkeys(self.moves, 0.0)
        with patch.object(Search, 'world_row', raise_on_marker):
            pool = workers.Pool(1)
        try:
            worlds = [(self.marked(77), 1.0)]
            search = Search(INF, bot.WEIGHTS, bot.VALUES, reuse=True)
            with patch.object(bot, 'POOL', pool):
                with self.assertRaises(workers.WorkerError):
                    bot.search_values(search, self.moves, [], False, worlds, risks, 1)
                self.assertIs(bot.POOL, pool)  # a search bug does not close the pool
        finally:
            pool.close()

    def test_hung_worker(self):
        with patch.object(Search, 'world_row', sleep_on_marker):
            pool = workers.Pool(2)
        try:
            boards = [self.marked(78)] + self.boards[:3]
            started = time.monotonic()
            with self.assertRaises(workers.PoolBroken):
                pool.rows(boards, self.moves, started + 0.05, bot.WEIGHTS, bot.VALUES)
            elapsed = time.monotonic() - started
            self.assertGreater(elapsed, 0.05 + workers.GRACE - 0.02)
            self.assertLess(elapsed, 0.05 + workers.GRACE + 0.3)
        finally:
            pool.close()


def sleep_two_markers(self, world, moves):
    if world.halfmove_clock == 79:
        time.sleep(0.2)
    elif world.halfmove_clock == 80:
        time.sleep(0.45)
    return ORIGINAL_ROW(self, world, moves)


class GraceTests(unittest.TestCase):
    def test_grace_is_counted_once_from_the_deadline(self):
        # Codex 416v: two late workers must not get GRACE each. One answers at about +0.2 s,
        # the other would answer at +0.45 s: the pool is broken at deadline + GRACE.
        worlds, moves = decision_cases(chess.WHITE, 15)[0]
        boards, _ = workers.distinct(worlds)
        late = []
        for halfmove in (79, 80):
            board = boards[0].copy(stack=False)
            board.halfmove_clock = halfmove
            late.append(board)
        with patch.object(Search, 'world_row', sleep_two_markers):
            pool = workers.Pool(2)
        try:
            started = time.monotonic()
            with self.assertRaises(workers.PoolBroken):
                pool.rows(late, moves, started + 0.02, bot.WEIGHTS, bot.VALUES)
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 0.02 + workers.GRACE + 0.1)
        finally:
            pool.close()


PARENT_SCRIPT = '''
import sys, time
sys.path.insert(0, {here!r})
import workers
pool = workers.Pool(2)
print(' '.join(map(str, pool.pids())), flush=True)
time.sleep(60)
'''


class ParentDeathTests(unittest.TestCase):
    def test_workers_exit_when_the_main_process_is_killed(self):
        # Codex 416v: a worker must not hold the main process's end of its own pipe, or it never
        # sees EOF when the main process dies without cleaning up (SIGKILL).
        process = subprocess.Popen([sys.executable, '-c', PARENT_SCRIPT.format(here=str(HERE))],
                                   stdout=subprocess.PIPE, text=True, cwd=HERE)
        try:
            pids = [int(pid) for pid in process.stdout.readline().split()]
            self.assertEqual(len(pids), 2)
            process.kill()
            process.wait(timeout=5)
            deadline = time.monotonic() + 5
            while any(alive(pid) for pid in pids) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(any(alive(pid) for pid in pids))
        finally:
            if process.poll() is None:
                process.kill()
            process.stdout.close()


CALLS = [0]


def raise_first_call(self, world, moves):
    CALLS[0] += 1  # per process: each forked worker counts its own calls
    if CALLS[0] == 1:
        raise RuntimeError('simulated search bug (first call)')
    return ORIGINAL_ROW(self, world, moves)


class ChooseMoveFallbackTests(unittest.TestCase):
    def test_worker_exception_gives_the_rule_fallback_and_the_pool_survives(self):
        # Codex 416v: the real move selection, not only search_values.
        tracker, belief, my_moves = decision_state(chess.WHITE, 15, 6)
        self.assertGreater(len(belief.particles), 1)
        _, legal = bot.candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)
        with patch.object(Search, 'world_row', raise_first_call):
            pool = workers.Pool(1)  # its first board raises, later ones work
        try:
            with patch.object(bot, 'POOL', pool), patch.object(bot, 'log') as log:
                move, note = bot.choose_move(tracker, belief, random.Random(1), my_moves, 180.0,
                                             budget=0.5)
                self.assertEqual(note, 'PIMC error; rule fallback')
                self.assertIn(move, legal)
                self.assertTrue(any('simulated search bug' in call.args[0]
                                    for call in log.call_args_list))
                move, note = bot.choose_move(tracker, belief, random.Random(1), my_moves, 180.0,
                                             budget=0.5)
                self.assertIn('PIMC=', note)
                self.assertIn(move, legal)
                self.assertIs(bot.POOL, pool)
        finally:
            pool.close()


class ChooseMoveTests(unittest.TestCase):
    LIMITS = dict(pimc_worlds=10, pimc_depth=2, deterministic=1)

    def self_play(self, side, seed, pool, plies=90):
        board = FowBoard()
        tracker = bot.ObservationTracker(side)
        belief = bot.BeliefTracker(side, max_particles=40, rng=random.Random(seed))
        rng = random.Random(seed + 1000)
        other = random.Random(seed + 2000)
        played, failures, my_moves = [], 0, 0
        with patch.dict(bot.WEIGHTS, self.LIMITS), patch.object(bot, 'POOL', pool):
            for _ in range(plies):
                if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                    break
                view = observation(board, side)
                tracker.observe(view)
                _, failures = bot.update_belief(belief, view, 180.0, failures)
                if board.turn == side:
                    move, note = bot.choose_move(tracker, belief, rng, my_moves, 180.0)
                    if move is None:
                        break
                    played.append((move.uci(), re.sub(r'nodes=\d+ ', '', note)))
                    tracker.record_move(move)
                    belief.record_our_move(move)
                    my_moves += 1
                else:
                    moves = list(board.generate_pseudo_legal_moves())
                    if not moves:
                        break
                    pushy = [m for m in moves if board.is_capture(m) or board.gives_check(m)]
                    move = other.choice(pushy if pushy and other.random() < 0.6 else moves)
                board.push(move)
                enemy_king = board.king(not board.turn)
                if enemy_king is not None and board.is_attacked_by(board.turn, enemy_king):
                    break
        return played, rng.getstate()

    def test_same_moves_with_and_without_pool(self):
        pool = workers.Pool(2)
        try:
            searched = 0
            for side, seed in ((chess.WHITE, 31), (chess.BLACK, 32), (chess.WHITE, 33)):
                with_pool = self.self_play(side, seed, pool)
                without = self.self_play(side, seed, None)
                self.assertEqual(with_pool, without, f'side {side} seed {seed}')
                searched += sum('PIMC=' in note for _, note in with_pool[0])
            self.assertGreater(searched, 30)
            self.assertEqual(len(pool.processes), 2)  # never broken
        finally:
            pool.close()


def alive(pid):
    """Running (a zombie that its new parent has not reaped yet counts as gone)."""
    try:
        with open(f'/proc/{pid}/status') as status:
            for line in status:
                if line.startswith('State:'):
                    return line.split()[1] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False
    return True


class ProtocolTests(unittest.TestCase):
    def test_game_through_the_local_referee(self):
        argv = [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '5']
        replay = run_match(argv, argv[:-1] + ['6'], base=25, increment=0.3, max_plies=60)
        self.assertNotIn('failedSide', replay, replay.get('reason'))
        self.assertGreater(len(replay['frames']), 20)
        for side in ('white', 'black'):
            text = replay['privateDiagnostics'][side]
            self.assertIn('workers=2', text)
            self.assertNotIn('worker pool failed', text)
            self.assertNotIn('Traceback', text)

    def test_exit_leaves_no_worker_and_stdout_is_clean(self):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], 'ready')
        self.assertEqual(len(result.stdout.splitlines()), 2)
        self.assertIn('[safe_v22] weights: queen_grab=2', result.stderr)
        self.assertIn('fog_miss_them_capture=0.06 workers=2', result.stderr)
        found = re.search(r'worker pool: 2 processes \[(\d+), (\d+)\]', result.stderr)
        self.assertIsNotNone(found, result.stderr)
        deadline = time.monotonic() + 3
        pids = [int(found.group(1)), int(found.group(2))]
        while any(alive(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(any(alive(pid) for pid in pids))

    def test_workers_do_not_hold_stdout(self):
        # /proc: while the bot runs, no worker has the protocol pipe (the bot's stdout) open.
        process = subprocess.Popen([sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1'],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, cwd=HERE)
        try:
            process.stdin.write('fow\nw 180 2\n')
            process.stdin.flush()
            self.assertEqual(process.stdout.readline().strip(), 'ready')
            pids = None
            while pids is None:
                line = process.stderr.readline()
                self.assertTrue(line, 'no worker pool line')
                found = re.search(r'worker pool: 2 processes \[(\d+), (\d+)\]', line)
                if found:
                    pids = [int(found.group(1)), int(found.group(2))]
            stdout_pipe = f'pipe:[{os.fstat(process.stdout.fileno()).st_ino}]'
            main_links = [os.readlink(f'/proc/{process.pid}/fd/{fd}')
                          for fd in os.listdir(f'/proc/{process.pid}/fd')]
            self.assertIn(stdout_pipe, main_links)  # the main process does hold it
            for pid in pids:
                links = []
                for fd in os.listdir(f'/proc/{pid}/fd'):
                    try:
                        links.append(os.readlink(f'/proc/{pid}/fd/{fd}'))
                    except OSError:
                        pass
                self.assertNotIn(stdout_pipe, links, f'worker {pid}')
        finally:
            process.stdin.close()
            process.wait(timeout=10)
            process.stdout.close()
            process.stderr.close()

    def test_workers_zero_starts_no_pool(self):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1', '--set', 'workers=0'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('workers=0', result.stderr)
        self.assertNotIn('worker pool', result.stderr)


# safe_v22 (task 4.32): the passed-pawn terms (pp_leaf, pp_qpromo, pos_passed) are off for these
# inherited tests; test_v22.py tests them. Wraps any setUpModule / tearDownModule defined above.
from unittest.mock import patch as _v22_patch  # noqa: E402
import bot as _v22_bot  # noqa: E402
_V22_OFF = _v22_patch.dict(_v22_bot.WEIGHTS, pp_leaf=0, pp_qpromo=0, pos_passed=0.0)
_v22_setup = globals().get('setUpModule')
_v22_teardown = globals().get('tearDownModule')


def setUpModule():  # noqa: F811
    if _v22_setup is not None:
        _v22_setup()
    _V22_OFF.start()


def tearDownModule():  # noqa: F811
    _V22_OFF.stop()
    if _v22_teardown is not None:
        _v22_teardown()


if __name__ == '__main__':
    unittest.main()
