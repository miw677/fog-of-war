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
# --- WP2 ISX3 begin: isx kinds ---
# safe_v37 (task 4.54, WP2 ISX3-min): two more message kinds, tuples whose first item is the kind (the old
# messages start with the job number, so they keep their format):
#   ('init_isx', config) -> ('init_isx', ok, text): the worker builds its own isx.Engine (the calibrated reply
#       model with its own 1-thread ONNX session); sent before 'ready' (bot.isx_start / bot.isx_ready);
#   ('isx', job, index, payload, deadline) -> ('isx' | 'expired' | 'error', job, index, outcomes, nodes): ISX3's
#       work for one world (isx.Engine.world); Pool.isx_rows hands them out as _rows does.
ISX_KINDS = ('init_isx', 'isx')


def _isx_answer(message, state):
    """safe_v37: a worker's answer to an 'init_isx' or 'isx' message (state: the worker's isx.Engine)."""
    if message[0] == 'init_isx':
        state.pop('engine', None)
        try:
            import isx  # only workers of an isx=1 game ever import it
            state['engine'] = isx.Engine(message[1])
            return ('init_isx', True, f'pid {os.getpid()}: {state["engine"].text}')
        except Exception:
            return ('init_isx', False, f'pid {os.getpid()}: ' + traceback.format_exc(limit=4)[-1500:])
    _, job, index, payload, deadline = message
    try:
        engine = state.get('engine')
        if engine is None:
            raise RuntimeError("an 'isx' job without a working 'init_isx'")
        import fastsearch
        try:
            outcomes, nodes = engine.world(payload, deadline)
        except fastsearch.Expired:
            return ('expired', job, index, None, 0)
        return ('isx', job, index, outcomes, nodes)
    except Exception:
        return ('error', job, index, traceback.format_exc(), 0)
# --- WP2 ISX3 end ---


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
    # --- WP2 ISX3 begin: worker state ---
    isx_state = {}  # safe_v37: this worker's isx.Engine after a successful 'init_isx'
    # --- WP2 ISX3 end ---
    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            break
        if message is None:
            break
        # --- WP2 ISX3 begin: worker kinds ---
        if type(message) is tuple and message and message[0] in ISX_KINDS:
            reply = _isx_answer(message, isx_state)
            try:
                connection.send(reply)
            except (OSError, ValueError):
                break
            continue
        # --- WP2 ISX3 end ---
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
    # --- WP2 ISX3 begin: pool kinds ---

    def isx_init_send(self, config):
        """safe_v37 (task 4.54): send ('init_isx', config) to every worker; each builds its own isx.Engine while
        the main process goes on. PoolBroken if a send fails."""
        for connection in self.connections:
            try:
                connection.send(('init_isx', config))
            except (OSError, ValueError) as failure:
                raise PoolBroken(f'send failed: {failure!r}') from None

    def isx_init_wait(self, timeout):
        """safe_v37: the (ok, text) answer of every worker to isx_init_send, in pool order. PoolBroken if one
        does not answer within `timeout` seconds or answers something else."""
        limit = time.monotonic() + timeout
        answers, pending = {}, list(self.connections)
        while pending:
            ready = wait(pending, timeout=max(0.0, limit - time.monotonic()))
            if not ready:
                raise PoolBroken('a worker did not answer init_isx in time')
            for connection in ready:
                try:
                    kind, ok, text = connection.recv()
                except (EOFError, OSError, ValueError) as failure:
                    raise PoolBroken(f'receive failed: {failure!r}') from None
                if kind != 'init_isx':
                    raise PoolBroken('out-of-order answer')
                answers[connection] = (bool(ok), str(text))
                pending.remove(connection)
        return [answers[connection] for connection in self.connections]

    def isx_rows(self, jobs, deadline):
        """safe_v37 (task 4.54): ISX3's work, one job per world in world order (isx.Engine.world), with the logic
        of _rows: dynamic assignment, at most one job outstanding per worker, no new job after the deadline, one
        hard limit deadline + GRACE for the whole call. Returns ([outcomes or None for each job], nodes): None =
        expired, or never sent. WorkerError: an exception inside a worker (every worker has answered);
        PoolBroken: any other failure (the workers are in an unknown state)."""
        try:
            return self._isx_rows(list(jobs), deadline)
        except (PoolBroken, WorkerError):
            raise
        except Exception as failure:
            raise PoolBroken(f'unexpected failure: {failure!r}') from None

    def _isx_rows(self, jobs, deadline):
        self.job += 1
        job = self.job
        results = [None] * len(jobs)
        nodes = 0
        idle = list(reversed(self.connections))  # pop() hands out the first worker first
        busy = {}
        following = 0
        error = None
        limit = None if math.isinf(deadline) else deadline + GRACE
        while True:
            while (idle and following < len(jobs) and error is None
                   and time.monotonic() < deadline):
                connection = idle.pop()
                try:
                    connection.send(('isx', job, following, jobs[following], deadline))
                except (OSError, ValueError) as failure:
                    raise PoolBroken(f'send failed: {failure!r}') from None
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
                if kind == 'isx':
                    results[index] = payload
                elif kind == 'error' and error is None:
                    error = payload
        if error is not None:
            raise WorkerError(error)
        return results, nodes
    # --- WP2 ISX3 end ---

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
    return result, moves
