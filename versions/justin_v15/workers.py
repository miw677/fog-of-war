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
import time
import traceback
from multiprocessing.connection import wait

from pimc import Result, Search, SearchExpired, completed_share, equal_weights, world_pairs

GRACE = 0.25  # seconds after the deadline before a silent worker counts as broken


class PoolBroken(Exception):
    """A worker died, hung or answered out of order. The pool must not be used again."""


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


def evaluate(pool, search, moves, extra_moves, worlds, risks, risk_worlds):
    """Search.evaluate / anytime.evaluate with the rows from the pool. Returns (result, moves).

    Widening is decided once, at the start: the extra moves join if at least pimc_expand_seconds
    are left (anytime.evaluate decides after pimc_expand_rounds worlds; at arena speed it almost
    never has 0.8 s left by then). Only the prefix of the draws whose rows are all complete counts."""
    moves = list(moves)
    if extra_moves and search.deadline - time.monotonic() >= search.weights['pimc_expand_seconds']:
        moves += [move for move in extra_moves if move not in moves]
    pairs = world_pairs(worlds)
    uniform = equal_weights(pairs)
    boards, order = distinct(pairs)
    rows, nodes = pool.rows(boards, moves, search.deadline, search.weights, search.values)
    result = Result({}, risks, risk_worlds=risk_worlds)
    totals, minima = dict.fromkeys(moves, 0.0), dict.fromkeys(moves, float("inf"))  # safe_v15: values may exceed 1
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
    return result, moves
