"""safe_v26 tests (task 4.35): safe_v26 = safe_v25 + move ordering in fowcore.cpp (every value
unchanged) + iterative deepening (workers.deepen). Plan: logs/task435_plan.md.

Run build.sh first (it makes libfowcore.so).
1. FilesTests: every file except bot.py, workers.py, fowcore.cpp, README.md and the test files is
   byte-identical to safe_v25's; those three rebuild safe_v25's exactly from the documented changes
   (test_v25 / test_v23 / test_v20 chain on safe_v25_text and v25_bytes).
2. WeightsTests: WEIGHTS equal safe_v25's plus deepen 1 and deepen_max 4.
3. OrderTests: the safe_v26 library returns the row values of the safe_v25 library (compiled here
   from bots/safe_v25/fowcore.cpp) on rows from random games, extra 0-3 (four weight variants) and
   extra 4 (a few rows), within 1e-12 (Codex 435a: a cut bound in the fog branch can differ in the
   last bits; the tested rows are in fact identical); at extra 3 it searches fewer nodes in total.
4. DeepenTests: workers.deepen with a fake pool and a fake clock (when it deepens, the time estimate,
   complete / incomplete passes, deepen_max, WorkerError, PoolBroken with the last complete rows,
   bad weights, depth None for the Python search).
5. EvaluateTests (Codex 435a): PoolBroken in a deeper pass -> evaluate raises it with `completed` =
   the result of the complete pass, and bot.search_values closes the pool and returns that result.
6. PoolTests: a real 2-worker pool: evaluate() deepens a small position to deepen_max and the values
   equal fastsearch.row at that extra (result.depth 4); deepen 0 keeps cpp_extra (depth 2); a real
   deadline during deepening drops the unfinished pass (values = the deepest complete pass).
7. ProtocolTests: stdout only ready/move; the weights line ends with deepen=1 deepen_max=4. (A turn that
   reaches PIMC is checked in the Step 2 speed screen: depth= / cut= on the decision lines.)
Adapted inherited tests: test_v25 / test_v23 / test_v20 (file identity through v25_bytes and
safe_v25_text, weights), test_v12 ChooseMoveTests (the pool path's notes end with depth=2), the
[safe_v26] log prefix. safe_v27: FilesTests and safe_v25_text first undo the safe_v27 changes
(test_v27.v26_text / safe_v26_text); WeightsTests drop the focus weights; the prefix is [safe_v27].
deepen() returns (rows, depth, nodes, cut): cut = the extra plies of a deeper
pass that was started and dropped (logged as cut=k).
"""
import importlib.util
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chess

import bot
import fastsearch
import pimc
import workers
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'safe_v25'
CHANGED_FILES = {'bot.py', 'workers.py', 'fowcore.cpp', 'README.md'}
# (safe_v26 text, safe_v25 text) per changed file, each new text occurs once
CHANGES = {
    'bot.py': [
    ('#!/usr/bin/env python3\n"""safe_v26: safe_v25 + "search a few more plies when there is time" (task 4.35).\n  - fowcore.cpp only changes the order in which the search tries moves: each ply remembers the two latest quiet moves that caused a "cutoff" (killer moves) and tries them first;\n    on the same board, the strongest reply to the previous candidate move is searched first. Every value is the same as in safe_v25 (alpha starts at the lowest value -1),\n    only with fewer nodes (about 11% fewer with 3 extra plies).\n  - workers.deepen: after the normal pass (cpp_extra = 2) has finished all boards, if enough time is left (expected time of the next pass:\n    10 times the last pass for an odd number of extra plies, 5 times for an even number), it searches the same boards and moves one ply deeper, up to deepen_max (4) plies.\n    A finished pass replaces the values of the last pass; an unfinished pass is dropped and deepening stops. With deepen = 0, it is the same as safe_v25.\nWhy: on average safe_v25 used only about half of its time per move; with few possible boards (<= 32 in 30% of decisions), there is plenty of time for one or two more plies.\nThe decision log line now also shows depth=k (which pass the values came from).\n\nsafe_v25: safe_v23 + a search written in C++ (task 4.34), with exactly the same changes as safe_v24 (safe_v20 + C++ search).\nThe search on each possible board (our move -> best reply of the opponent -> capture extension) is now done in fowcore.cpp (fastsearch.py calls it via\n',
     '#!/usr/bin/env python3\n"""safe_v25: safe_v23 + a search written in C++ (task 4.34), with exactly the same changes as safe_v24 (safe_v20 + C++ search).\nThe search on each possible board (our move -> best reply of the opponent -> capture extension) is now done in fowcore.cpp (fastsearch.py calls it via\n'),
    ("    'cpp_extra': 2,\n    # safe_v26 (task 4.35): iterative deepening (workers.deepen). After the cpp_extra pass has every\n    # row, search the same boards again with one more ply while the time left allows it, up to\n    # deepen_max extra plies. 0 = one pass, as safe_v25.\n    'deepen': 1,\n    'deepen_max': 4,\n}\n",
     "    'cpp_extra': 2,\n}\n"),
    ("def log(message):\n    print(f'[safe_v26] {message}', file=sys.stderr, flush=True)\n\n",
     "def log(message):\n    print(f'[safe_v25] {message}', file=sys.stderr, flush=True)\n\n"),
    ('            POOL = None\n            if failure.completed is not None:  # safe_v26: a deeper pass broke after a complete one\n                return failure.completed\n    if widening:\n',
     '            POOL = None\n    if widening:\n'),
    ("            extra += ' nosafe'\n        if getattr(result, 'depth', None) is not None:  # safe_v26: extra plies of the values used\n            extra += f' depth={result.depth}'\n        if getattr(result, 'cut', None) is not None:  # safe_v26: a deeper pass dropped at the deadline\n            extra += f' cut={result.cut}'\n        return chosen, (f'score={combined[chosen]:.2f} PIMC={result.worlds}/{len(value_worlds)} '\n",
     "            extra += ' nosafe'\n        return chosen, (f'score={combined[chosen]:.2f} PIMC={result.worlds}/{len(value_worlds)} '\n"),
    ("    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v26: v25 + iterative deepening)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n",
     "    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v25: v23 + C++ world search)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n"),
    ("        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'deepen', 'deepen_max')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n",
     "        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n"),
],
    'workers.py': [
    ('import os\nimport sys\nimport time\n',
     'import os\nimport time\n'),
    ('class PoolBroken(Exception):\n    """A worker died, hung or answered out of order. The pool must not be used again.\n    safe_v26: `completed` is (result, moves) when it broke in a deeper pass after a complete one\n    (Codex 435a): the caller still closes the pool, but keeps that result."""\n    completed = None\n\n',
     'class PoolBroken(Exception):\n    """A worker died, hung or answered out of order. The pool must not be used again."""\n\n'),
    ('\n# safe_v26 (task 4.35): expected time of the next deeper pass / time of the last one, by the parity\n# of the new extra-ply count (benchmark on A434 rows: about 9-10x to an odd count, 2.3-4.6x to an\n# even one).\nDEEPEN_FACTOR = {1: 10.0, 0: 5.0}\n\n\ndef deepen(pool, search, boards, moves, rows, seconds):\n    """safe_v26 (task 4.35): iterative deepening on the pool. `rows` came from the normal pass\n    (search.weights[\'cpp_extra\'] extra plies), which took `seconds`. While every row of the last\n    pass is complete, the extra plies are below deepen_max and the time left is at least\n    DEEPEN_FACTOR x the last pass\'s time, search the same boards and moves again with one more ply.\n    A pass with every row replaces the rows; an incomplete pass (deadline) or a WorkerError drops\n    that pass and ends the deepening (the last complete rows stay). PoolBroken propagates with\n    `rows` = (rows, extra, nodes, cut) of the last complete pass (evaluate turns it into `completed`).\n    One pass only (safe_v25) when deepen = 0, with an infinite deadline (fixed mode) or without the\n    C++ search. Returns (rows, extra plies of rows (None: the Python search, no extra plies), nodes,\n    cut: the extra plies of a pass that was started and dropped, else None).\n    Codex 435a: the C++ test comes first (fastsearch.supported vetted cpp_extra then), and a\n    deepen_max that is not a number turns deepening off."""\n    weights = search.weights\n    if not getattr(search, \'cpp\', False):\n        return rows, None, 0, None\n    extra = max(0, int(weights.get(\'cpp_extra\', 0)))\n    nodes = 0\n    if (not weights.get(\'deepen\', 0) or not rows or math.isinf(search.deadline)\n            or any(row is None for row in rows)):\n        return rows, extra, nodes, None\n    try:\n        limit = min(8, int(weights.get(\'deepen_max\', 0)))  # fastsearch.supported: extra <= 8\n    except (TypeError, ValueError, OverflowError):\n        limit = extra\n    while extra < limit:\n        started = time.monotonic()\n        if search.deadline - started < DEEPEN_FACTOR[(extra + 1) % 2] * seconds:\n            break\n        deeper_weights = dict(weights, cpp_extra=extra + 1)\n        try:\n            deeper, more = pool.rows(boards, moves, search.deadline, deeper_weights, search.values)\n        except WorkerError as error:  # every worker has answered: the pool is still usable\n            sys.stderr.write(f\'deepen: worker error at extra {extra + 1}, rows of extra {extra} kept:\\n\'\n                             f\'{error}\\n\')\n            return rows, extra, nodes, extra + 1\n        except PoolBroken as failure:\n            failure.rows = (rows, extra, nodes, extra + 1)\n            raise\n        nodes += more\n        if any(row is None for row in deeper):\n            return rows, extra, nodes, extra + 1\n        rows, extra, seconds = deeper, extra + 1, time.monotonic() - started\n    return rows, extra, nodes, None\n\n\ndef evaluate(pool, search, moves, extra_moves, worlds, risks, risk_worlds):\n',
     '\ndef evaluate(pool, search, moves, extra_moves, worlds, risks, risk_worlds):\n'),
    ('    are left (anytime.evaluate decides after pimc_expand_rounds worlds; at arena speed it almost\n    never has 0.8 s left by then). Only the prefix of the draws whose rows are all complete counts.\n    safe_v26: then deepen() (result.depth = the extra plies of the rows used; result.cut = the\n    extra plies of a deeper pass that was started and dropped, else None)."""\n    moves = list(moves)\n',
     '    are left (anytime.evaluate decides after pimc_expand_rounds worlds; at arena speed it almost\n    never has 0.8 s left by then). Only the prefix of the draws whose rows are all complete counts."""\n    moves = list(moves)\n'),
    ("    boards, order = distinct(pairs)\n    started = time.monotonic()\n    rows, nodes = pool.rows(boards, moves, search.deadline, search.weights, search.values)\n    broken = None\n    try:\n        rows, depth, more, cut = deepen(pool, search, boards, moves, rows, time.monotonic() - started)\n    except PoolBroken as failure:  # in a deeper pass: the complete pass still counts (Codex 435a)\n        if getattr(failure, 'rows', None) is None:\n            raise\n        broken = failure\n        rows, depth, more, cut = failure.rows\n    nodes += more\n    result = Result({}, risks, risk_worlds=risk_worlds)\n    result.depth = depth\n    result.cut = cut  # the extra plies of a deeper pass that was dropped (logged as cut=k)\n    totals, minima = dict.fromkeys(moves, 0.0), dict.fromkeys(moves, 1.0)\n",
     '    boards, order = distinct(pairs)\n    rows, nodes = pool.rows(boards, moves, search.deadline, search.weights, search.values)\n    result = Result({}, risks, risk_worlds=risk_worlds)\n    totals, minima = dict.fromkeys(moves, 0.0), dict.fromkeys(moves, 1.0)\n'),
    ('    result.nodes = search.nodes\n    if broken is not None:\n        broken.completed = (result, moves)\n        raise broken\n    return result, moves\n',
     '    result.nodes = search.nodes\n    return result, moves\n'),
],
    'fowcore.cpp': [
    ("// capture search (no stand pat on those plies: the side to move must move).\n// safe_v26 (task 4.35): move ordering only (killer moves in deep(), the previous candidate's\n// refutation first at the world root); every value is the same as safe_v25's.\n//\n",
     '// capture search (no stand pat on those plies: the side to move must move).\n//\n'),
    ("    double root_balance = 0.0;\n    // Move ordering only (task 4.35). No world value depends on the order: each reply's search\n    // starts with the window (-1, best) and -1 is the lowest value, so (alpha-beta) a result below\n    // best is exact whatever the order, and a result >= best is never used.\n    // killer[k]: the last two quiet moves that cut at a node with k extra plies left, this row.\n    // refute: the reply that gave the lowest value for the previous candidate of this row.\n    Move killer[9][2] = {};\n    Move refute = 0;\n\n",
     '    double root_balance = 0.0;\n\n'),
    ("\n    // Move `m` (when the list has it) to index `pos`, keeping the order of the others.\n    static int raise(MoveList& list, Move m, int pos) {\n        if (!m) return pos;\n        for (int i = pos; i < list.n; ++i) {\n            if (list.m[i] != m) continue;\n            for (int j = i; j > pos; --j) list.m[j] = list.m[j - 1];\n            list.m[pos] = m;\n            return pos + 1;\n        }\n        return pos;\n    }\n\n    // After sort_moves: this level's killers right after the captures and promotions (key > 0).\n    void raise_killers(const Board& b, MoveList& list, int level) const {\n        int pos = 0;\n        while (pos < list.n && order_key(b, list.m[pos]) > 0) ++pos;\n        pos = raise(list, killer[level][0], pos);\n        raise(list, killer[level][1], pos);\n    }\n\n    void add_killer(const Board& b, Move m, int level) {\n        if (order_key(b, m) > 0 || killer[level][0] == m) return;  // captures are ordered already\n        killer[level][1] = killer[level][0];\n        killer[level][0] = m;\n    }\n\n    double quiescence(const Board& b, int depth, double alpha, double beta, int evasions) {\n",
     '\n    double quiescence(const Board& b, int depth, double alpha, double beta, int evasions) {\n'),
    ('        sort_moves(b, all);\n        int level = std::min(extra, 8);\n        raise_killers(b, all, level);\n        double best = -1.0;\n',
     '        sort_moves(b, all);\n        double best = -1.0;\n'),
    ('            best = std::max(best, v);\n            if (best >= beta) {\n                add_killer(b, all.m[i], level);\n                break;\n            }\n        }\n',
     '            best = std::max(best, v);\n            if (best >= beta) break;\n        }\n'),
    ('        sort_moves(b, replies);\n        raise(replies, refute, 0);\n        double best = 1.0;\n        Move best_reply = 0;\n        for (int i = 0; i < replies.n; ++i) {\n',
     '        sort_moves(b, replies);\n        double best = 1.0;\n        for (int i = 0; i < replies.n; ++i) {\n'),
    ('            if (expired) return 0.0;\n            if (v < best) {\n                best = v;\n                best_reply = replies.m[i];\n            }\n            if (best <= -1.0) break;\n        }\n        if (best_reply) refute = best_reply;\n        return best;\n',
     '            if (expired) return 0.0;\n            best = std::min(best, v);\n            if (best <= -1.0) break;\n        }\n        return best;\n'),
    ('        sort_moves(b, replies);\n        raise(replies, refute, 0);\n        double surprise = (miss_them != 0.0 && hidden_check(b, side)) ? miss_them : 0.0;\n        double best = 1.0;\n        Move best_reply = 0;\n        for (int i = 0; i < replies.n; ++i) {\n',
     '        sort_moves(b, replies);\n        double surprise = (miss_them != 0.0 && hidden_check(b, side)) ? miss_them : 0.0;\n        double best = 1.0;\n        for (int i = 0; i < replies.n; ++i) {\n'),
    ('            if (expired) return 0.0;\n            if (v < best) {\n                best = v;\n                best_reply = reply;\n            }\n            if (best <= -1.0) break;\n        }\n        if (best_reply) refute = best_reply;\n        if (surprise != 0.0) return (1.0 - surprise) * best + surprise;\n',
     '            if (expired) return 0.0;\n            best = std::min(best, v);\n            if (best <= -1.0) break;\n        }\n        if (surprise != 0.0) return (1.0 - surprise) * best + surprise;\n'),
],
}


def rebuild(text, changes):
    """safe_v26 text -> the safe_v25 text it was made from (AssertionError if a documented change
    is missing or appears twice)."""
    for new, old in changes:
        if text.count(new) != 1:
            raise AssertionError(f'documented change not found exactly once: {new[:80]!r}')
        text = text.replace(new, old)
    return text


def safe_v25_text(text):
    """safe_v26's bot.py -> safe_v25's bot.py (test_v25.py chains on this). safe_v27: the text is
    safe_v27's bot.py, so first undo the safe_v27 changes (test_v27.safe_v26_text)."""
    from test_v27 import safe_v26_text  # lazy: test_v27 is imported by the inherited tests
    return rebuild(safe_v26_text(text), CHANGES['bot.py'])


def v25_bytes(name):
    """The safe_v25 version of one of our files (inherited FilesTests compare these)."""
    from test_v27 import v26_text  # safe_v27: undo the safe_v27 changes first
    if name in CHANGES:
        return rebuild(v26_text(name), CHANGES[name]).encode('utf-8')
    return (HERE / name).read_bytes()


def require_library():
    if not fastsearch.available():
        raise AssertionError(f'libfowcore.so not loaded (run build.sh): {fastsearch.error()}')


class FilesTests(unittest.TestCase):
    def test_other_files_identical(self):
        ours = {p.name for p in HERE.iterdir() if p.is_file() and p.suffix != '.so'}
        theirs = {p.name for p in BASE.iterdir() if p.is_file() and p.suffix != '.so'}
        self.assertEqual(ours - theirs, {'test_v26.py', 'test_v27.py'})
        self.assertEqual(theirs - ours, set())
        for name in sorted(theirs):
            if name in CHANGED_FILES or name.startswith('test_'):
                continue
            self.assertEqual((HERE / name).read_bytes(), (BASE / name).read_bytes(), name)

    def test_changed_files_rebuild_safe_v25(self):
        for name in CHANGES:
            self.assertEqual(v25_bytes(name), (BASE / name).read_bytes(), name)


class WeightsTests(unittest.TestCase):
    def test_weights(self):
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); import bot; '
                'print(json.dumps(bot.WEIGHTS))')
        ours = json.loads(subprocess.run([sys.executable, '-c', code, str(HERE)], capture_output=True,
                                         text=True, check=True, cwd=HERE).stdout)
        theirs = json.loads(subprocess.run([sys.executable, '-c', code, str(BASE)], capture_output=True,
                                           text=True, check=True, cwd=BASE).stdout)
        self.assertEqual(ours.pop('deepen'), 1)
        self.assertEqual(ours.pop('deepen_max'), 4)
        for name in ('focus', 'focus_k', 'focus_margin', 'focus_max'):  # safe_v27 (test_v27.py)
            ours.pop(name)
        self.assertEqual(ours, theirs)


def load_copy(name, library):
    """A second fastsearch module bound to another library file."""
    spec = importlib.util.spec_from_file_location(name, HERE / 'fastsearch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not module.load(library):
        raise AssertionError(f'{library}: {module.error()}')
    return module


class OrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which('g++') or shutil.which('g++-12')
        if compiler is None:
            raise unittest.SkipTest('no C++ compiler for the safe_v25 library')
        cls.tmp = tempfile.TemporaryDirectory()
        library = Path(cls.tmp.name) / 'libfowcore_v25.so'
        subprocess.run([compiler, '-O2', '-std=c++17', '-ffp-contract=off', '-shared', '-fPIC', '-o',
                        str(library), str(BASE / 'fowcore.cpp')], check=True, timeout=240)
        cls.old = load_copy('fastsearch_v25', str(library))
        cls.new = load_copy('fastsearch_v26', str(HERE / 'libfowcore.so'))
        from test_v25 import random_positions  # lazy: test_v25 imports this module
        cls.positions = [board for board in random_positions(4351, games=12, every=7)
                         if board.king(chess.WHITE) is not None and board.king(chess.BLACK) is not None][:80]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def rows(self, weights, extra, limit):
        w = dict(weights, cpp_extra=extra)
        totals = [0, 0]
        for board in self.positions[:limit]:
            moves = list(board.generate_pseudo_legal_moves())[:12]
            if not moves:
                continue
            old, n_old = self.old.row(board, moves, w, bot.VALUES, 0.0)
            new, n_new = self.new.row(board, moves, w, bot.VALUES, 0.0)
            self.assertEqual(len(new), len(old))
            for a, b in zip(new, old):
                self.assertLessEqual(abs(a - b), 1e-12, (board.fen(), extra, new, old))
            totals[0] += n_old
            totals[1] += n_new
        return totals

    def test_same_values(self):
        self.assertGreaterEqual(len(self.positions), 40)
        variants = [dict(bot.WEIGHTS), dict(bot.WEIGHTS, fog_checks=0), dict(bot.WEIGHTS, q_evasions=0),
                    dict(bot.WEIGHTS, rel_eval=0, pimc_depth=2)]
        for weights in variants:
            for extra in (0, 1, 2):
                self.rows(weights, extra, len(self.positions))

    def test_extra_3_same_values_fewer_nodes(self):
        old, new = self.rows(dict(bot.WEIGHTS), 3, 40)
        self.assertLess(new, old)

    def test_extra_4_same_values(self):
        self.rows(dict(bot.WEIGHTS), 4, 6)


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


class FakePool:
    """rows() returns outcomes[extra] (a list of rows, None for an unfinished board, or an
    exception to raise) and advances the clock by costs[extra]."""

    def __init__(self, clock, outcomes, costs):
        self.clock, self.outcomes, self.costs, self.calls = clock, outcomes, costs, []

    def rows(self, boards, moves, deadline, weights, values):
        extra = weights['cpp_extra']
        self.calls.append((extra, deadline, len(boards), tuple(moves)))
        self.clock.now += self.costs.get(extra, 0.0)
        outcome = self.outcomes[extra]
        if isinstance(outcome, Exception):
            raise outcome
        return [None if row is None else list(row) for row in outcome], 100 * extra


def search_stub(deadline, **changes):
    return SimpleNamespace(weights=dict(bot.WEIGHTS, **changes), values=bot.VALUES, deadline=deadline,
                           cpp=True)


# world values lie in [-1, 1] (evaluate's minimum starts at 1.0)
ROWS = {extra: [[extra / 10 + 0.01, extra / 10 + 0.02], [extra / 10 + 0.03, extra / 10 + 0.04]]
        for extra in range(2, 9)}


class DeepenTests(unittest.TestCase):
    def run_deepen(self, search, outcomes, costs, rows=None, seconds=0.01, clock=None):
        clock = clock or FakeClock()
        pool = FakePool(clock, outcomes, costs)
        with patch.object(workers.time, 'monotonic', clock):
            out = workers.deepen(pool, search, ['b1', 'b2'], ['m1', 'm2'],
                                 ROWS[2] if rows is None else rows, seconds)
        return out, pool.calls

    def test_off_cases_make_no_call(self):
        for search in (search_stub(110.0, deepen=0), search_stub(math.inf)):
            out, calls = self.run_deepen(search, ROWS, {})
            self.assertEqual((out, calls), ((ROWS[2], 2, 0, None), []))
        python = search_stub(110.0)
        python.cpp = False  # the Python search: no extra plies, so no depth
        out, calls = self.run_deepen(python, ROWS, {})
        self.assertEqual((out, calls), ((ROWS[2], None, 0, None), []))
        out, calls = self.run_deepen(search_stub(110.0), ROWS, {}, rows=[[0.5, 0.5], None])
        self.assertEqual((out, calls), (([[0.5, 0.5], None], 2, 0, None), []))
        out, calls = self.run_deepen(search_stub(110.0), ROWS, {}, rows=[])
        self.assertEqual((out, calls), (([], 2, 0, None), []))
        out, calls = self.run_deepen(search_stub(110.0, deepen_max=2), ROWS, {})
        self.assertEqual((out, calls), ((ROWS[2], 2, 0, None), []))

    def test_deepens_to_deepen_max(self):
        out, calls = self.run_deepen(search_stub(110.0), ROWS, {3: 0.1, 4: 0.2})
        self.assertEqual(out, (ROWS[4], 4, 300 + 400, None))
        self.assertEqual([c[0] for c in calls], [3, 4])
        self.assertTrue(all(c[1] == 110.0 and c[2] == 2 and c[3] == ('m1', 'm2') for c in calls))
        (rows, extra, _, cut), calls = self.run_deepen(search_stub(1000.0, deepen_max=99), ROWS, {})
        self.assertEqual((rows, extra, cut, [c[0] for c in calls]), (ROWS[8], 8, None, [3, 4, 5, 6, 7, 8]))

    def test_time_estimate(self):
        # to an odd extra: 10 x the last pass (0.01 s -> 0.1 s needed)
        (_, extra, _, cut), calls = self.run_deepen(search_stub(100.0999), ROWS, {})
        self.assertEqual((extra, cut, calls), (2, None, []))
        (_, extra, _, cut), calls = self.run_deepen(search_stub(100.1001), ROWS, {3: 0.05})
        # extra 3 took 0.05 s; to an even extra: 5 x 0.05 = 0.25 s needed, 0.0501 left
        self.assertEqual((extra, cut, [c[0] for c in calls]), (3, None, [3]))
        (_, extra, _, cut), calls = self.run_deepen(search_stub(100.4), ROWS, {3: 0.05, 4: 0.01})
        self.assertEqual((extra, cut, [c[0] for c in calls]), (4, None, [3, 4]))

    def test_incomplete_pass_is_dropped(self):
        outcomes = {**ROWS, 4: [ROWS[4][0], None]}
        out, calls = self.run_deepen(search_stub(110.0), outcomes, {})
        self.assertEqual((out, [c[0] for c in calls]), ((ROWS[3], 3, 700, 4), [3, 4]))

    def test_worker_error_keeps_rows(self):
        outcomes = {**ROWS, 3: workers.WorkerError('Traceback: boom')}
        err = io.StringIO()
        with redirect_stderr(err):
            out, calls = self.run_deepen(search_stub(110.0), outcomes, {})
        self.assertEqual(out, (ROWS[2], 2, 0, 3))
        self.assertIn('deepen: worker error at extra 3', err.getvalue())
        self.assertIn('boom', err.getvalue())

    def test_pool_broken_carries_the_last_complete_rows(self):
        with self.assertRaises(workers.PoolBroken) as caught:
            self.run_deepen(search_stub(110.0), {**ROWS, 3: workers.PoolBroken('dead')}, {})
        self.assertEqual(caught.exception.rows, (ROWS[2], 2, 0, 3))
        with self.assertRaises(workers.PoolBroken) as caught:
            self.run_deepen(search_stub(110.0), {**ROWS, 4: workers.PoolBroken('dead')}, {})
        self.assertEqual(caught.exception.rows, (ROWS[3], 3, 300, 4))

    def test_bad_weights(self):
        # Codex 435a: cpp_extra=nan makes fastsearch.supported() pick the Python search; deepen must
        # not convert it (no exception, no depth)
        python = search_stub(110.0, cpp_extra=math.nan, deepen=0)
        python.cpp = False
        out, calls = self.run_deepen(python, ROWS, {})
        self.assertEqual((out, calls), ((ROWS[2], None, 0, None), []))
        for bad in (math.nan, 'x', None):
            out, calls = self.run_deepen(search_stub(110.0, deepen_max=bad), ROWS, {})
            self.assertEqual((out, calls), ((ROWS[2], 2, 0, None), []))


class EvaluateTests(unittest.TestCase):
    """Codex 435a: a pool that breaks in a deeper pass must not cost the complete pass. Review
    workflow 11/26: evaluate feeds the normal pass's real duration into the deepen estimate."""

    def broken_pool(self):
        clock = FakeClock()
        return FakePool(clock, {2: ROWS[2], 3: workers.PoolBroken('a worker did not answer in time')},
                        {}), clock

    def search(self, deadline=110.0):
        search = search_stub(deadline)
        search.nodes = 0
        return search

    def evaluate(self, pool, clock, search):
        with patch.object(workers.time, 'monotonic', clock),                 patch.object(workers, 'distinct', lambda pairs: (['b1', 'b2'], [0, 1])):
            return workers.evaluate(pool, search, ['m1', 'm2'], [], [('b1', 0.5), ('b2', 0.5)], {}, 2)

    def test_evaluate_keeps_the_complete_pass(self):
        pool, clock = self.broken_pool()
        with self.assertRaises(workers.PoolBroken) as caught:
            self.evaluate(pool, clock, self.search())
        result, moves = caught.exception.completed
        self.assertEqual((moves, result.depth, result.cut, result.worlds, result.nodes),
                         (['m1', 'm2'], 2, 3, 2, 200))
        mean = bot.WEIGHTS['pimc_mean']
        for i, move in enumerate(moves):
            column = [ROWS[2][0][i], ROWS[2][1][i]]
            self.assertAlmostEqual(result.values[move],
                                   mean * (0.5 * column[0] + 0.5 * column[1]) + (1 - mean) * min(column))

    def test_search_values_returns_it_and_closes_the_pool(self):
        pool, clock = self.broken_pool()
        pool.closed = 0

        def close():
            pool.closed += 1
        pool.close = close
        err = io.StringIO()
        with patch.object(bot, 'POOL', pool), patch.object(workers.time, 'monotonic', clock),                 patch.object(workers, 'distinct', lambda pairs: (['b1', 'b2'], [0, 1])), redirect_stderr(err):
            result, moves = bot.search_values(self.search(), ['m1', 'm2'], [], True,
                                              [('b1', 0.5), ('b2', 0.5)], {}, 2)
            self.assertIsNone(bot.POOL)
        self.assertEqual((pool.closed, moves, result.depth, result.worlds), (1, ['m1', 'm2'], 2, 2))
        self.assertIn('worker pool failed', err.getvalue())

    def test_normal_pass_time_feeds_the_estimate(self):
        # the normal pass takes 0.1 s (fake clock 100.0 -> 100.1); an extra-3 pass needs 10 x 0.1 s
        for deadline, expected in ((101.09, [2]), (101.11, [2, 3, 4])):
            clock = FakeClock()
            pool = FakePool(clock, ROWS, {2: 0.1})
            result, _ = self.evaluate(pool, clock, self.search(deadline))
            self.assertEqual([c[0] for c in pool.calls], expected, deadline)
            self.assertEqual((result.depth, result.cut), (expected[-1], None))


class PoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_library()
        cls.pool = workers.Pool(2)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def evaluate(self, weights, worlds, moves):
        search = pimc.Search(time.monotonic() + 30.0, weights, bot.VALUES, reuse=True)
        self.assertTrue(search.cpp)
        risks = {move: 0.0 for move in moves}
        return workers.evaluate(self.pool, search, moves, [], worlds, risks, len(worlds))

    def test_small_position_reaches_deepen_max(self):
        worlds = [(FowBoard('4k3/8/3p4/8/8/2N5/R7/4K3 w - - 0 40'), 0.75),
                  (FowBoard('4k3/8/8/3p4/8/2N5/R7/4K3 w - - 0 40'), 0.25)]
        moves = list(worlds[0][0].generate_pseudo_legal_moves())
        for weights, depth in ((dict(bot.WEIGHTS), 4), (dict(bot.WEIGHTS, deepen=0), 2)):
            result, used = self.evaluate(weights, worlds, moves)
            self.assertEqual(used, moves)
            self.assertEqual(result.depth, depth)
            self.assertEqual(result.worlds, 2)
            rows = [fastsearch.row(board, moves, dict(weights, cpp_extra=depth), bot.VALUES, 0.0)[0]
                    for board, _ in worlds]
            for i, move in enumerate(moves):
                mean = (0.75 * rows[0][i] + 0.25 * rows[1][i]) / 1.0
                expected = weights['pimc_mean'] * mean + (1 - weights['pimc_mean']) * min(rows[0][i], rows[1][i])
                self.assertAlmostEqual(result.values[move], expected, places=12)


    def test_deadline_drops_the_unfinished_pass(self):
        board = FowBoard('r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5')
        # the same white (our) pieces, a black bishop on b4 instead of c5
        other = FowBoard('r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5')
        worlds = [(board, 0.5), (other, 0.5)]
        moves = list(board.generate_pseudo_legal_moves())
        self.assertTrue(all(other.is_pseudo_legal(move) for move in moves[:20]))
        moves = moves[:20]
        search = pimc.Search(time.monotonic() + 0.15, dict(bot.WEIGHTS), bot.VALUES, reuse=True)
        started = time.monotonic()
        with patch.object(workers, 'DEEPEN_FACTOR', {1: 0.0, 0: 0.0}):  # always try the next pass
            result, _ = workers.evaluate(self.pool, search, moves, [], worlds,
                                         {move: 0.0 for move in moves}, 2)
        self.assertLess(time.monotonic() - started, 0.15 + workers.GRACE + 0.3)
        self.assertEqual(result.worlds, 2)
        self.assertIn(result.depth, (2, 3))  # an extra-4 pass of these rows takes far longer
        rows = [fastsearch.row(b, moves, dict(bot.WEIGHTS, cpp_extra=result.depth), bot.VALUES, 0.0)[0]
                for b, _ in worlds]
        mean = bot.WEIGHTS['pimc_mean']
        for i, move in enumerate(moves):
            expected = mean * (0.5 * rows[0][i] + 0.5 * rows[1][i]) + (1 - mean) * min(rows[0][i], rows[1][i])
            self.assertAlmostEqual(result.values[move], expected, places=12)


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
        self.assertRegex(lines[1], r'^move [a-h][1-8][a-h][1-8][qrbn]?$')
        self.assertIn('[safe_v27] weights: queen_grab=2', result.stderr)
        self.assertIn(' cpp_search=1 cpp_extra=2 deepen=1 deepen_max=4 focus=1', result.stderr)
        self.assertIn('[safe_v27] fowcore loaded', result.stderr)


if __name__ == '__main__':
    unittest.main()
