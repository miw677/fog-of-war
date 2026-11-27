"""safe_v12: the PIMC world search runs in worker processes (task 4.16).

Why: the arena runs each game on 2 physical cores and pauses the opponent on our turn
(starter_kit/README.md, resource table), but safe_v11 searches on one core. A413: half the compute
cost about 50 Elo. The world search (about 60% of a decision) is a loop over independent worlds,
so the workers share out the worlds.

How:
  - Pool(count) forks `count` workers at startup, before 'ready' (the 'fork' context: Python 3.14
    defaults to forkserver). Each worker closes the protocol fd (and the main process's ends of the
    earlier workers' pipes), never reads stdin, and waits on its pipe.
  - Pool.rows(boards, moves, deadline, weights, values): dynamic assignment, at most one board
    outstanding per worker. The first message of a decision to a worker carries the weights and
    piece values; the worker then makes a new Search (so its caches live for one decision, as in
    safe_v11) and searches each board it gets with Search.world_row (the safe_v11 code). It answers
    with the values in `moves` order and its node count. At the deadline its Search raises
    SearchExpired and it answers 'expired'. rows() returns only after every worker it used has
    answered, so no worker computes on the opponent's time.
  - evaluate(): Search.evaluate / anytime.evaluate on top of rows(): only the PREFIX of the draws
    whose rows are complete counts (a slow world is never dropped in favour of fast ones), and the
    values use the same weighted mean / minimum formula.
Bound: rows() waits for answers until deadline + GRACE at most. A reply is a few hundred bytes
written with one system call, so a ready pipe holds the whole reply (recv() does not block); a
hard bound would need non-blocking framing (Codex 416v), not worth it for messages this small.
Failures: PoolBroken (a worker died, did not answer by deadline + GRACE, or anything unexpected) ->
the caller closes the pool and searches on one core for the rest of the game. WorkerError (an
exception inside a worker's search; every worker has answered) is raised like an exception of the
serial search.
"""
import math
import multiprocessing
import os
import sys
import time
import traceback
from multiprocessing.connection import wait

from pimc import Result, Search, SearchExpired, completed_share, equal_weights, world_pairs

GRACE = 0.25  # seconds after the deadline before a silent worker counts as broken


class PoolBroken(Exception):
    """A worker died, hung or answered out of order. The pool must not be used again.
    safe_v26: `completed` is (result, moves) when it broke in a deeper pass after a complete one
    (Codex 435a): the caller still closes the pool, but keeps that result."""
    completed = None


class WorkerError(Exception):
    """An exception inside a worker's search (its traceback is the message)."""


def _worker(connection, close_fds):
    for fd in close_fds:  # e.g. the protocol (stdout) fd: only the main process may write moves
        try:
            os.close(fd)
        except OSError:
            pass
    search, current = None, None
    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            break
        if message is None:
            break
        job, index, board, moves, deadline, setup = message
        try:
            if setup is not None:
                weights, values = setup
                search, current = Search(deadline, weights, values, reuse=True), job
            if job != current:
                raise RuntimeError(f'job {job} without its setup (current {current})')
            before = search.nodes
            try:
                row = search.world_row(board, moves)
                reply = ('row', job, index, [row[move] for move in moves], search.nodes - before)
            except SearchExpired:
                reply = ('expired', job, index, None, search.nodes - before)
        except Exception:
            reply = ('error', job, index, traceback.format_exc(), 0)
        try:
            connection.send(reply)
        except (OSError, ValueError):
            break


class Pool:
    def __init__(self, count, close_fds=()):
        context = multiprocessing.get_context('fork')
        self.processes, self.connections = [], []
        self.job = 0
        try:
            for _ in range(max(0, int(count))):
                parent, child = context.Pipe(duplex=True)
                # The new worker also closes the main process's end of its own pipe and of the
                # earlier workers' pipes, so every worker sees EOF as soon as the main process is
                # gone, even if it dies without cleaning up (Codex 416v).
                inherited = (tuple(close_fds) + tuple(c.fileno() for c in self.connections)
                             + (parent.fileno(),))
                process = context.Process(target=_worker, args=(child, inherited), daemon=True)
                process.start()
                child.close()
                self.processes.append(process)
                self.connections.append(parent)
        except Exception:
            self.close()
            raise
        if not self.connections:
            raise ValueError('a pool needs at least one worker')

    def pids(self):
        return [process.pid for process in self.processes]

    def rows(self, boards, moves, deadline, weights, values):
        """([row or None for each board], nodes). A row lists the values in `moves` order.
        Any failure other than WorkerError leaves the workers in an unknown state: PoolBroken."""
        try:
            return self._rows(boards, list(moves), deadline, dict(weights), dict(values))
        except (PoolBroken, WorkerError):
            raise
        except Exception as failure:
            raise PoolBroken(f'unexpected failure: {failure!r}') from None

    def _rows(self, boards, moves, deadline, weights, values):
        self.job += 1
        job = self.job
        rows = [None] * len(boards)
        nodes = 0
        idle = list(reversed(self.connections))  # pop() hands out the first worker first
        busy = {}
        configured = set()
        following = 0
        error = None
        # One hard limit for the whole decision (Codex 416v: a fresh GRACE per wait could add up).
        limit = None if math.isinf(deadline) else deadline + GRACE
        while True:
            while (idle and following < len(boards) and error is None
                   and time.monotonic() < deadline):
                connection = idle.pop()
                setup = None if connection in configured else (weights, values)
                try:
                    connection.send((job, following, boards[following], moves, deadline, setup))
                except (OSError, ValueError) as failure:
                    raise PoolBroken(f'send failed: {failure!r}') from None
                configured.add(connection)
                busy[connection] = following
                following += 1
            if not busy:
                break
            timeout = None if limit is None else max(0.0, limit - time.monotonic())
            ready = wait(list(busy), timeout=timeout)
            if not ready:
                raise PoolBroken('a worker did not answer in time')
            for connection in ready:
                try:
                    kind, answer_job, index, payload, count = connection.recv()
                except (EOFError, OSError, ValueError) as failure:
                    raise PoolBroken(f'receive failed: {failure!r}') from None
                if answer_job != job or busy.get(connection) != index:
                    raise PoolBroken('out-of-order answer')
                del busy[connection]
                idle.append(connection)
                nodes += count
                if kind == 'row':
                    rows[index] = payload
                elif kind == 'error' and error is None:
                    error = payload
        if error is not None:
            raise WorkerError(error)
        return rows, nodes

    def close(self):
        """Stop the workers (waits at most a few tenths of a second)."""
        for connection in self.connections:
            try:
                connection.send(None)
            except Exception:
                pass
        for process in self.processes:
            try:
                process.join(timeout=0.1)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=0.1)
            except Exception:
                pass
        for connection in self.connections:
            try:
                connection.close()
            except Exception:
                pass
        self.processes, self.connections = [], []


def distinct(pairs):
    """(boards, slot of each draw): repeated draws (and equal positions) are searched once,
    boards in first-appearance order."""
    slots, order, boards = {}, [], []
    for board, _ in pairs:
        key = Search.key(board)
        slot = slots.get(key)
        if slot is None:
            slot = slots[key] = len(boards)
            boards.append(board)
        order.append(slot)
    return boards, order


# safe_v26 (task 4.35): expected time of the next deeper pass / time of the last one, by the parity
# of the new extra-ply count (benchmark on A434 rows: about 9-10x to an odd count, 2.3-4.6x to an
# even one).
DEEPEN_FACTOR = {1: 10.0, 0: 5.0}


def deepen(pool, search, boards, moves, rows, seconds):
    """safe_v26 (task 4.35): iterative deepening on the pool. `rows` came from the normal pass
    (search.weights['cpp_extra'] extra plies), which took `seconds`. While every row of the last
    pass is complete, the extra plies are below deepen_max and the time left is at least
    DEEPEN_FACTOR x the last pass's time, search the same boards and moves again with one more ply.
    A pass with every row replaces the rows; an incomplete pass (deadline) or a WorkerError drops
    that pass and ends the deepening (the last complete rows stay). PoolBroken propagates with
    `rows` = (rows, extra, nodes, cut) of the last complete pass (evaluate turns it into `completed`).
    One pass only (safe_v25) when deepen = 0, with an infinite deadline (fixed mode) or without the
    C++ search. Returns (rows, extra plies of rows (None: the Python search, no extra plies), nodes,
    cut: the extra plies of a pass that was started and dropped, else None).
    Codex 435a: the C++ test comes first (fastsearch.supported vetted cpp_extra then), and a
    deepen_max that is not a number turns deepening off."""
    weights = search.weights
    if not getattr(search, 'cpp', False):
        return rows, None, 0, None
    extra = max(0, int(weights.get('cpp_extra', 0)))
    nodes = 0
    if (not weights.get('deepen', 0) or not rows or math.isinf(search.deadline)
            or any(row is None for row in rows)):
        return rows, extra, nodes, None
    try:
        limit = min(8, int(weights.get('deepen_max', 0)))  # fastsearch.supported: extra <= 8
    except (TypeError, ValueError, OverflowError):
        limit = extra
    while extra < limit:
        started = time.monotonic()
        if search.deadline - started < DEEPEN_FACTOR[(extra + 1) % 2] * seconds:
            break
        deeper_weights = dict(weights, cpp_extra=extra + 1)
        try:
            deeper, more = pool.rows(boards, moves, search.deadline, deeper_weights, search.values)
        except WorkerError as error:  # every worker has answered: the pool is still usable
            sys.stderr.write(f'deepen: worker error at extra {extra + 1}, rows of extra {extra} kept:\n'
                             f'{error}\n')
            return rows, extra, nodes, extra + 1
        except PoolBroken as failure:
            failure.rows = (rows, extra, nodes, extra + 1)
            raise
        nodes += more
        if any(row is None for row in deeper):
            return rows, extra, nodes, extra + 1
        rows, extra, seconds = deeper, extra + 1, time.monotonic() - started
    return rows, extra, nodes, None


class FocusState:
    """safe_v27 (task 4.36): one decision's pool search, kept for focus(). boards: the distinct
    boards; order: the board slot of each draw; pairs: the (board, weight) draws; uniform: equal
    draw weights; rows: the rows of the deepest complete pass (values in `moves` order, None for an
    unfinished board); depth: their extra plies (None: the Python search); first: the normal
    pass's wall time."""

    def __init__(self, boards, order, pairs, uniform, rows, depth, first, moves):
        self.boards, self.order, self.pairs, self.uniform = boards, order, pairs, uniform
        self.rows, self.depth, self.first, self.moves = rows, depth, first, list(moves)


def focus(pool, search, state, chosen):
    """safe_v27 (task 4.36): focused anytime deepening of the moves `chosen` (each in state.moves)
    after evaluate() and deepen(). Stages extra = state.depth + 1 .. focus_max: each is one Pool.rows
    call with cpp_extra = extra on `chosen` only, boards heaviest first (sum of their draw weights).
    Boards that finish keep the deeper row; the others keep their row (every move of `chosen` has
    the same depth on a board). A stage starts only if the time left is at least 2 x the estimated
    time of one board (the last complete pass's time x workers / boards x len(chosen) / its moves,
    x DEEPEN_FACTOR); a stage that does not finish every board ends the focus (the deadline came).
    Returns (rows, extras, reached, nodes, stages): rows[slot] = the values of `chosen` on that
    board, extras[slot] = their extra plies, reached = the deepest extra of a stage that finished at
    least one board (state.depth if none), stages = the stages started. Nothing happens unless the
    C++ search is on, the deadline is finite, every row of the decision is complete and
    len(chosen) >= 2. A WorkerError ends the focus (rows so far stay); PoolBroken propagates with
    .focus = (rows, extras, reached, nodes, stages)."""
    index = [state.moves.index(move) for move in chosen]
    rows = [None if row is None else [row[i] for i in index] for row in state.rows]
    extras = [None if row is None else state.depth for row in rows]  # None: an unfinished board
    reached, nodes, stages = state.depth, 0, 0
    weights = search.weights
    if (len(chosen) < 2 or not getattr(search, 'cpp', False) or state.depth is None
            or math.isinf(search.deadline) or not rows or any(row is None for row in rows)):
        return rows, extras, reached, nodes, stages
    try:
        top = min(8, int(weights.get('focus_max', 0)))  # fastsearch.supported: extra <= 8
    except (TypeError, ValueError, OverflowError):
        return rows, extras, reached, nodes, stages
    mass = [0.0] * len(state.boards)
    for (_, weight), slot in zip(state.pairs, state.order):
        mass[slot] += weight
    heavy = sorted(range(len(state.boards)), key=lambda slot: -mass[slot])  # stable: ties in order
    size = max(1, len(getattr(pool, 'connections', ())))
    board_time = (state.first * size / len(state.boards)
                  * len(chosen) / max(1, len(state.moves)))
    # the normal pass ran at cpp_extra; deepen() may have gone deeper: scale to state.depth
    base = max(0, int(weights.get('cpp_extra', 0)))
    for extra in range(base + 1, state.depth + 1):
        board_time *= DEEPEN_FACTOR[extra % 2]
    extra = state.depth
    while extra < top:
        board_time *= DEEPEN_FACTOR[(extra + 1) % 2]
        started = time.monotonic()
        if search.deadline - started < 2 * board_time:
            break
        deeper_weights = dict(weights, cpp_extra=extra + 1)
        stages += 1
        try:
            got, more = pool.rows([state.boards[slot] for slot in heavy], list(chosen), search.deadline,
                                  deeper_weights, search.values)
        except WorkerError as error:  # every worker has answered: the pool is still usable
            sys.stderr.write(f'focus: worker error at extra {extra + 1}, rows kept:\n{error}\n')
            break
        except PoolBroken as failure:
            failure.focus = (rows, extras, reached, nodes, stages)
            raise
        nodes += more
        extra += 1
        done = 0
        for slot, row in zip(heavy, got):
            if row is not None:
                rows[slot], extras[slot] = row, extra
                done += 1
        if done:
            reached = extra
        if done < len(heavy):
            break
        board_time = (time.monotonic() - started) * size / len(state.boards)
    return rows, extras, reached, nodes, stages


def focus_values(search, state, chosen, rows):
    """safe_v27: {move: value} for `chosen` from focus() rows, with evaluate's formula (weighted mean
    over the completed prefix of the draws, (1 - pimc_mean) x the minimum)."""
    totals, minima = [0.0] * len(chosen), [1.0] * len(chosen)
    mass, worlds = 0.0, 0
    for (_, weight), slot in zip(state.pairs, state.order):
        row = rows[slot]
        if row is None:
            break
        for i, value in enumerate(row):
            totals[i] += value if state.uniform else weight * value
            minima[i] = min(minima[i], value)
        mass += weight
        worlds += 1
    if not worlds:
        return {}
    mean_weight = search.weights['pimc_mean']
    denominator = worlds if state.uniform or not mass > 0 else mass
    return {move: mean_weight * totals[i] / denominator + (1 - mean_weight) * minima[i]
            for i, move in enumerate(chosen)}


def deep_share(state, extras, minimum=3):
    """safe_v27 (log): the share of the decision's draw weight whose board was searched with at
    least `minimum` extra plies (extras: per board, as returned by focus())."""
    total = deep = 0.0
    for (_, weight), slot in zip(state.pairs, state.order):
        total += weight
        if extras[slot] is not None and extras[slot] >= minimum:
            deep += weight
    return deep / total if total > 0 else 0.0


def evaluate(pool, search, moves, extra_moves, worlds, risks, risk_worlds):
    """Search.evaluate / anytime.evaluate with the rows from the pool. Returns (result, moves).

    Widening is decided once, at the start: the extra moves join if at least pimc_expand_seconds
    are left (anytime.evaluate decides after pimc_expand_rounds worlds; at arena speed it almost
    never has 0.8 s left by then). Only the prefix of the draws whose rows are all complete counts.
    safe_v26: then deepen() (result.depth = the extra plies of the rows used; result.cut = the
    extra plies of a deeper pass that was started and dropped, else None).
    safe_v27: result.state = FocusState (for focus())."""
    moves = list(moves)
    if extra_moves and search.deadline - time.monotonic() >= search.weights['pimc_expand_seconds']:
        moves += [move for move in extra_moves if move not in moves]
    pairs = world_pairs(worlds)
    uniform = equal_weights(pairs)
    boards, order = distinct(pairs)
    started = time.monotonic()
    rows, nodes = pool.rows(boards, moves, search.deadline, search.weights, search.values)
    first = time.monotonic() - started
    broken = None
    try:
        rows, depth, more, cut = deepen(pool, search, boards, moves, rows, first)
    except PoolBroken as failure:  # in a deeper pass: the complete pass still counts (Codex 435a)
        if getattr(failure, 'rows', None) is None:
            raise
        broken = failure
        rows, depth, more, cut = failure.rows
    nodes += more
    result = Result({}, risks, risk_worlds=risk_worlds)
    result.depth = depth
    result.cut = cut  # the extra plies of a deeper pass that was dropped (logged as cut=k)
    # safe_v27 (task 4.36): what focus() needs; `first` is the normal pass's wall time
    result.state = FocusState(boards, order, pairs, uniform, rows, depth, first, moves)
    totals, minima = dict.fromkeys(moves, 0.0), dict.fromkeys(moves, 1.0)
    mass = 0.0
    for (_, weight), slot in zip(pairs, order):
        row = rows[slot]
        if row is None:
            result.expired = True
            break
        for move, value in zip(moves, row):
            totals[move] += value if uniform else weight * value
            minima[move] = min(minima[move], value)
        mass += weight
        result.worlds += 1
    if result.worlds:
        mean_weight = search.weights['pimc_mean']
        denominator = result.worlds if uniform or not mass > 0 else mass
        result.values = {move: mean_weight * totals[move] / denominator
                         + (1 - mean_weight) * minima[move] for move in moves}
    result.mass = completed_share(pairs, result.worlds)
    search.nodes += nodes
    result.nodes = search.nodes
    if broken is not None:
        broken.completed = (result, moves)
        raise broken
    return result, moves
