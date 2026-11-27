"""safe_v27 tests (task 4.36): safe_v27 = safe_v26 + focused anytime deepening (workers.focus,
focus_values, deep_share, FocusState; bot.focus_choice and the choose_move hook). Plan:
logs/task436_plan.md.

Run build.sh first (it makes libfowcore.so).
1. FilesTests: every file except bot.py, workers.py, README.md and the test files is byte-identical to
   safe_v26's; bot.py and workers.py rebuild safe_v26's exactly from the documented changes
   (test_v26 / test_v25 / test_v23 / test_v20 chain on safe_v26_text and v26_text).
2. WeightsTests: WEIGHTS equal safe_v26's plus focus 1, focus_k 3, focus_margin 0.75, focus_max 4.
3. FocusTests (fake pool and clock): no stage when fewer than 2 moves, no C++, an infinite deadline,
   an unfinished row or a bad focus_max; boards heaviest first; per-board anytime rows (one depth
   per board); a complete stage leads to the next up to focus_max; an incomplete stage ends the
   focus; the time estimate (first pass x workers / boards x moves share x DEEPEN_FACTOR, 2 x one
   board) blocks a stage; WorkerError keeps the rows; PoolBroken carries .focus.
4. ValuesTests: focus_values equals evaluate's formula on the same rows (weighted and uniform
   draws); deep_share.
5. ChoiceTests: focus_choice picks the top focus_k within focus_margin, returns None below 2 moves or
   without a pool; a broken pool is closed and the rows so far are used; focus 0 never calls
   workers.focus.
6. PoolTests: a real 2-worker pool: evaluate() + focus() on two boards; finished boards' rows equal
   fastsearch.row at the deeper extra for the focus moves.
7. ProtocolTests: stdout only ready/move; the weights line ends with the focus weights.
Adapted inherited tests: test_v26 (file identity through v26_text, weights, the weights line,
the [safe_v27] prefix), test_v25 / test_v23 / test_v20 (weights), test_v12 ChooseMoveTests (the
pool path's notes end with ' depth=2 m3=0.00' in fixed mode).
"""
import io
import json
import math
import random
import subprocess
import sys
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
BASE = HERE.parent / 'safe_v26'
CHANGED_FILES = {'bot.py', 'workers.py', 'README.md'}
# (safe_v27 text, safe_v26 text) per changed file, each new text occurs once
CHANGES = {
    'bot.py': [
    ('#!/usr/bin/env python3\n"""safe_v27: safe_v26 + "focused deepening" (task 4.36).\nAfter the full-pass deepening (safe_v26) stops, if there is still time, only the few moves with the highest combined score (focus_k = 3 moves, whose gap to the best is at most\nfocus_margin = 0.75) get one or two more plies (at most focus_max = 4 plies): the possible boards go by weight from high to low; finished boards use the deeper\nvalue, unfinished ones keep the old value (on one board, these moves have the same number of plies); then the move is picked only among these moves. Only Python changed.\nWhy: in the safe_v26 speed test, 56% of decisions stopped at 2 plies (median 219 possible boards; one more ply for the full pass takes 10 times as long), and each move\nused only half of the target time; in the end the move is picked only among the best few moves, so the time left goes to them. With focus = 0, it is the same as safe_v26.\nThe decision log line now also shows focus=<plies reached>/<boards deepened>/<number of boards>/<passes started> top=<whether the best move changed> and\nm3=<weight share at 3 or more plies>.\n\nsafe_v26: safe_v25 + "search a few more plies when there is time" (task 4.35).\n  - fowcore.cpp only changes the order in which the search tries moves: each ply remembers the two latest quiet moves that caused a "cutoff" (killer moves) and tries them first;\n',
     '#!/usr/bin/env python3\n"""safe_v26: safe_v25 + "search a few more plies when there is time" (task 4.35).\n  - fowcore.cpp only changes the order in which the search tries moves: each ply remembers the two latest quiet moves that caused a "cutoff" (killer moves) and tries them first;\n'),
    ("    'deepen_max': 4,\n    # safe_v27 (task 4.36): focused anytime deepening (workers.focus): after deepen(), the top\n    # focus_k moves within focus_margin of the best combined score get more plies (up to\n    # focus_max), boards heaviest first, while time is left; the move is chosen among them.\n    # 0 = safe_v26.\n    'focus': 1,\n    'focus_k': 3,\n    'focus_margin': 0.75,\n    'focus_max': 4,\n}\n",
     "    'deepen_max': 4,\n}\n"),
    ("def log(message):\n    print(f'[safe_v27] {message}', file=sys.stderr, flush=True)\n\n",
     "def log(message):\n    print(f'[safe_v26] {message}', file=sys.stderr, flush=True)\n\n"),
    ('    return search.evaluate(eligible, value_worlds, risks, risk_worlds), eligible\n\n\ndef focus_choice(search, result, eligible, combined):\n    """safe_v27 (task 4.36): the focus set F (the top focus_k eligible moves by combined score,\n    within focus_margin of the best) deepened by workers.focus on the pool. Returns (F, values,\n    extras, reached, stages), or None when there is no pool, no FocusState or no completed world,\n    or when focus_k / focus_margin are not numbers (Codex 436a: never lose the completed decision).\n    values is {} when no stage finished a board deeper (always when F has fewer than 2 moves).\n    A broken pool is closed (one core for the rest of the game) and the rows so far are used."""\n    global POOL\n    state = getattr(result, \'state\', None)\n    if POOL is None or state is None or not result.worlds:\n        return None\n    try:\n        count = max(1, int(WEIGHTS[\'focus_k\']))\n        margin = float(WEIGHTS[\'focus_margin\'])\n    except (TypeError, ValueError, OverflowError):\n        return None\n    ranked = sorted(eligible, key=combined.get, reverse=True)\n    best = combined[ranked[0]]\n    chosen = [move for move in ranked if combined[move] >= best - margin][:count]\n    if len(chosen) < 2:\n        return chosen, {}, [None if row is None else state.depth for row in state.rows], state.depth, 0\n    try:\n        rows, extras, reached, nodes, stages = workers.focus(POOL, search, state, chosen)\n    except workers.PoolBroken as failure:\n        log(f\'worker pool failed in focus ({failure}); one core for the rest of the game\')\n        POOL.close()\n        POOL = None\n        rows, extras, reached, nodes, stages = failure.focus\n    result.nodes += nodes\n    values = workers.focus_values(search, state, chosen, rows) if reached != state.depth else {}\n    return chosen, values, extras, reached, stages\n\n',
     '    return search.evaluate(eligible, value_worlds, risks, risk_worlds), eligible\n\n'),
    ("                    for move in eligible}\n        # safe_v27 (task 4.36): focused deepening of the top moves; the choice is made among them\n        searched = len(eligible)\n        focus_note = ''\n        state = getattr(result, 'state', None)\n        extras_used = None if state is None else [None if row is None else state.depth for row in state.rows]\n        focused = focus_choice(search, result, eligible, combined) if WEIGHTS['focus'] else None\n        if focused is not None:\n            focus_moves, focus_values, extras, reached, stages = focused\n            focus_note = f' fc={len(focus_moves)}'  # the focus candidates (a stage needs >= 2)\n            changed = 0\n            if focus_values:\n                top_before = max(focus_moves, key=combined.get)\n                eligible, extras_used = focus_moves, extras\n                combined = {move: scores[move] + WEIGHTS['pimc_weight'] * focus_values[move]\n                            + repeat_adjustment(probabilities[move],\n                                                ledger_lead(board, belief, VALUES, move),\n                                                focus_values[move])\n                            - penalty.get(move, 0.0)\n                            for move in focus_moves}\n                changed = int(max(eligible, key=combined.get) != top_before)\n            if stages:  # a focus stage started (none with an infinite deadline, e.g. fixed mode)\n                deepened = sum(1 for e in extras if e is not None and e != state.depth)\n                focus_note += f' focus={reached}/{deepened}/{len(state.boards)}/{stages} top={changed}'\n        if extras_used is not None and state.depth is not None:\n            focus_note += f' m3={workers.deep_share(state, extras_used, 3):.3f}'\n        ordered = sorted(eligible, key=combined.get, reverse=True)\n",
     '                    for move in eligible}\n        ordered = sorted(eligible, key=combined.get, reverse=True)\n'),
    ("            extra += f' cut={result.cut}'\n        extra += focus_note\n        return chosen, (f'score={combined[chosen]:.2f} PIMC={result.worlds}/{len(value_worlds)} '\n                        f'risk={risks[chosen]:.3f}/{risk_worlds} candidates={searched} '\n                        f'nodes={result.nodes} expired={int(result.expired)}' + extra)\n",
     "            extra += f' cut={result.cut}'\n        return chosen, (f'score={combined[chosen]:.2f} PIMC={result.worlds}/{len(value_worlds)} '\n                        f'risk={risks[chosen]:.3f}/{risk_worlds} candidates={len(eligible)} '\n                        f'nodes={result.nodes} expired={int(result.expired)}' + extra)\n"),
    ("    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v27: v26 + focused deepening)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n",
     "    parser = argparse.ArgumentParser(\n        description='Fog of War PIMC bot (safe_v26: v25 + iterative deepening)')\n    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')\n"),
    ("        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'deepen', 'deepen_max', 'focus', 'focus_k', 'focus_margin', 'focus_max')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n",
     "        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',\n        'cpp_extra', 'deepen', 'deepen_max')))\n    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.\n"),
],
    'workers.py': [
    ('\nclass FocusState:\n    """safe_v27 (task 4.36): one decision\'s pool search, kept for focus(). boards: the distinct\n    boards; order: the board slot of each draw; pairs: the (board, weight) draws; uniform: equal\n    draw weights; rows: the rows of the deepest complete pass (values in `moves` order, None for an\n    unfinished board); depth: their extra plies (None: the Python search); first: the normal\n    pass\'s wall time."""\n\n    def __init__(self, boards, order, pairs, uniform, rows, depth, first, moves):\n        self.boards, self.order, self.pairs, self.uniform = boards, order, pairs, uniform\n        self.rows, self.depth, self.first, self.moves = rows, depth, first, list(moves)\n\n\ndef focus(pool, search, state, chosen):\n    """safe_v27 (task 4.36): focused anytime deepening of the moves `chosen` (each in state.moves)\n    after evaluate() and deepen(). Stages extra = state.depth + 1 .. focus_max: each is one Pool.rows\n    call with cpp_extra = extra on `chosen` only, boards heaviest first (sum of their draw weights).\n    Boards that finish keep the deeper row; the others keep their row (every move of `chosen` has\n    the same depth on a board). A stage starts only if the time left is at least 2 x the estimated\n    time of one board (the last complete pass\'s time x workers / boards x len(chosen) / its moves,\n    x DEEPEN_FACTOR); a stage that does not finish every board ends the focus (the deadline came).\n    Returns (rows, extras, reached, nodes, stages): rows[slot] = the values of `chosen` on that\n    board, extras[slot] = their extra plies, reached = the deepest extra of a stage that finished at\n    least one board (state.depth if none), stages = the stages started. Nothing happens unless the\n    C++ search is on, the deadline is finite, every row of the decision is complete and\n    len(chosen) >= 2. A WorkerError ends the focus (rows so far stay); PoolBroken propagates with\n    .focus = (rows, extras, reached, nodes, stages)."""\n    index = [state.moves.index(move) for move in chosen]\n    rows = [None if row is None else [row[i] for i in index] for row in state.rows]\n    extras = [None if row is None else state.depth for row in rows]  # None: an unfinished board\n    reached, nodes, stages = state.depth, 0, 0\n    weights = search.weights\n    if (len(chosen) < 2 or not getattr(search, \'cpp\', False) or state.depth is None\n            or math.isinf(search.deadline) or not rows or any(row is None for row in rows)):\n        return rows, extras, reached, nodes, stages\n    try:\n        top = min(8, int(weights.get(\'focus_max\', 0)))  # fastsearch.supported: extra <= 8\n    except (TypeError, ValueError, OverflowError):\n        return rows, extras, reached, nodes, stages\n    mass = [0.0] * len(state.boards)\n    for (_, weight), slot in zip(state.pairs, state.order):\n        mass[slot] += weight\n    heavy = sorted(range(len(state.boards)), key=lambda slot: -mass[slot])  # stable: ties in order\n    size = max(1, len(getattr(pool, \'connections\', ())))\n    board_time = (state.first * size / len(state.boards)\n                  * len(chosen) / max(1, len(state.moves)))\n    # the normal pass ran at cpp_extra; deepen() may have gone deeper: scale to state.depth\n    base = max(0, int(weights.get(\'cpp_extra\', 0)))\n    for extra in range(base + 1, state.depth + 1):\n        board_time *= DEEPEN_FACTOR[extra % 2]\n    extra = state.depth\n    while extra < top:\n        board_time *= DEEPEN_FACTOR[(extra + 1) % 2]\n        started = time.monotonic()\n        if search.deadline - started < 2 * board_time:\n            break\n        deeper_weights = dict(weights, cpp_extra=extra + 1)\n        stages += 1\n        try:\n            got, more = pool.rows([state.boards[slot] for slot in heavy], list(chosen), search.deadline,\n                                  deeper_weights, search.values)\n        except WorkerError as error:  # every worker has answered: the pool is still usable\n            sys.stderr.write(f\'focus: worker error at extra {extra + 1}, rows kept:\\n{error}\\n\')\n            break\n        except PoolBroken as failure:\n            failure.focus = (rows, extras, reached, nodes, stages)\n            raise\n        nodes += more\n        extra += 1\n        done = 0\n        for slot, row in zip(heavy, got):\n            if row is not None:\n                rows[slot], extras[slot] = row, extra\n                done += 1\n        if done:\n            reached = extra\n        if done < len(heavy):\n            break\n        board_time = (time.monotonic() - started) * size / len(state.boards)\n    return rows, extras, reached, nodes, stages\n\n\ndef focus_values(search, state, chosen, rows):\n    """safe_v27: {move: value} for `chosen` from focus() rows, with evaluate\'s formula (weighted mean\n    over the completed prefix of the draws, (1 - pimc_mean) x the minimum)."""\n    totals, minima = [0.0] * len(chosen), [1.0] * len(chosen)\n    mass, worlds = 0.0, 0\n    for (_, weight), slot in zip(state.pairs, state.order):\n        row = rows[slot]\n        if row is None:\n            break\n        for i, value in enumerate(row):\n            totals[i] += value if state.uniform else weight * value\n            minima[i] = min(minima[i], value)\n        mass += weight\n        worlds += 1\n    if not worlds:\n        return {}\n    mean_weight = search.weights[\'pimc_mean\']\n    denominator = worlds if state.uniform or not mass > 0 else mass\n    return {move: mean_weight * totals[i] / denominator + (1 - mean_weight) * minima[i]\n            for i, move in enumerate(chosen)}\n\n\ndef deep_share(state, extras, minimum=3):\n    """safe_v27 (log): the share of the decision\'s draw weight whose board was searched with at\n    least `minimum` extra plies (extras: per board, as returned by focus())."""\n    total = deep = 0.0\n    for (_, weight), slot in zip(state.pairs, state.order):\n        total += weight\n        if extras[slot] is not None and extras[slot] >= minimum:\n            deep += weight\n    return deep / total if total > 0 else 0.0\n\n\ndef evaluate(pool, search, moves, extra_moves, worlds, risks, risk_worlds):\n',
     '\ndef evaluate(pool, search, moves, extra_moves, worlds, risks, risk_worlds):\n'),
    ('    safe_v26: then deepen() (result.depth = the extra plies of the rows used; result.cut = the\n    extra plies of a deeper pass that was started and dropped, else None).\n    safe_v27: result.state = FocusState (for focus())."""\n    moves = list(moves)\n',
     '    safe_v26: then deepen() (result.depth = the extra plies of the rows used; result.cut = the\n    extra plies of a deeper pass that was started and dropped, else None)."""\n    moves = list(moves)\n'),
    ('    rows, nodes = pool.rows(boards, moves, search.deadline, search.weights, search.values)\n    first = time.monotonic() - started\n    broken = None\n    try:\n        rows, depth, more, cut = deepen(pool, search, boards, moves, rows, first)\n    except PoolBroken as failure:  # in a deeper pass: the complete pass still counts (Codex 435a)\n',
     '    rows, nodes = pool.rows(boards, moves, search.deadline, search.weights, search.values)\n    broken = None\n    try:\n        rows, depth, more, cut = deepen(pool, search, boards, moves, rows, time.monotonic() - started)\n    except PoolBroken as failure:  # in a deeper pass: the complete pass still counts (Codex 435a)\n'),
    ("    result.cut = cut  # the extra plies of a deeper pass that was dropped (logged as cut=k)\n    # safe_v27 (task 4.36): what focus() needs; `first` is the normal pass's wall time\n    result.state = FocusState(boards, order, pairs, uniform, rows, depth, first, moves)\n    totals, minima = dict.fromkeys(moves, 0.0), dict.fromkeys(moves, 1.0)\n",
     '    result.cut = cut  # the extra plies of a deeper pass that was dropped (logged as cut=k)\n    totals, minima = dict.fromkeys(moves, 0.0), dict.fromkeys(moves, 1.0)\n'),
],
}


def rebuild(text, changes):
    """safe_v27 text -> the safe_v26 text it was made from (AssertionError if a documented change
    is missing or appears twice)."""
    for new, old in changes:
        if text.count(new) != 1:
            raise AssertionError(f'documented change not found exactly once: {new[:80]!r}')
        text = text.replace(new, old)
    return text


def safe_v26_text(text):
    """safe_v27's bot.py -> safe_v26's bot.py (test_v26.py chains on this)."""
    return rebuild(text, CHANGES['bot.py'])


def v26_text(name):
    """The safe_v26 version of one of our files, as text (test_v26.v25_bytes chains on this)."""
    text = (HERE / name).read_text(encoding='utf-8')
    return rebuild(text, CHANGES[name]) if name in CHANGES else text


def require_library():
    if not fastsearch.available():
        raise AssertionError(f'libfowcore.so not loaded (run build.sh): {fastsearch.error()}')


class FilesTests(unittest.TestCase):
    def test_other_files_identical(self):
        ours = {p.name for p in HERE.iterdir() if p.is_file() and p.suffix != '.so'}
        theirs = {p.name for p in BASE.iterdir() if p.is_file() and p.suffix != '.so'}
        self.assertEqual(ours - theirs, {'test_v27.py'})
        self.assertEqual(theirs - ours, set())
        for name in sorted(theirs):
            if name in CHANGED_FILES or name.startswith('test_'):
                continue
            self.assertEqual((HERE / name).read_bytes(), (BASE / name).read_bytes(), name)

    def test_changed_files_rebuild_safe_v26(self):
        for name in CHANGES:
            self.assertEqual(v26_text(name), (BASE / name).read_text(encoding='utf-8'), name)


class WeightsTests(unittest.TestCase):
    def test_weights(self):
        code = ('import json, sys; sys.path.insert(0, sys.argv[1]); import bot; '
                'print(json.dumps(bot.WEIGHTS))')
        ours = json.loads(subprocess.run([sys.executable, '-c', code, str(HERE)], capture_output=True,
                                         text=True, check=True, cwd=HERE).stdout)
        theirs = json.loads(subprocess.run([sys.executable, '-c', code, str(BASE)], capture_output=True,
                                           text=True, check=True, cwd=BASE).stdout)
        new = {name: ours.pop(name) for name in ('focus', 'focus_k', 'focus_margin', 'focus_max')}
        self.assertEqual(new, {'focus': 1, 'focus_k': 3, 'focus_margin': 0.75, 'focus_max': 4})
        self.assertEqual(ours, theirs)


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


class FakePool:
    """rows() for the focus moves: outcomes[extra] is a dict {board: row}, a callable
    (boards, moves) -> rows, or an exception; boards missing from the dict are unfinished (None).
    Advances the clock by costs[extra]. Records (extra, boards, moves, deadline)."""

    def __init__(self, clock, outcomes, costs=None, size=2):
        self.clock, self.outcomes, self.costs, self.calls = clock, outcomes, costs or {}, []
        self.connections = [None] * size

    def rows(self, boards, moves, deadline, weights, values):
        extra = weights['cpp_extra']
        self.calls.append((extra, list(boards), list(moves), deadline))
        self.clock.now += self.costs.get(extra, 0.0)
        outcome = self.outcomes[extra]
        if isinstance(outcome, Exception):
            raise outcome
        if callable(outcome):
            return outcome(boards, moves), 10 * extra
        return [None if outcome.get(b) is None else list(outcome[b]) for b in boards], 10 * extra


def make_state(depth=2, first=0.01, weights=(0.5, 0.3, 0.2), uniform=False):
    """Three boards b0..b2 (one draw each, the given weights), moves m0..m3; rows of depth 2 are
    [[k + 0.01 * i for i in range(4)] for board k]."""
    boards = ['b0', 'b1', 'b2']
    pairs = [(b, w) for b, w in zip(boards, weights)]
    rows = [[k / 10 + 0.01 * i for i in range(4)] for k in range(3)]
    return workers.FocusState(boards, [0, 1, 2], pairs, uniform, rows, depth, first,
                              ['m0', 'm1', 'm2', 'm3'])


def search_stub(deadline, **changes):
    return SimpleNamespace(weights=dict(bot.WEIGHTS, **changes), values=bot.VALUES, deadline=deadline,
                           cpp=True, nodes=0)


def deeper(extra):
    """Rows of a focus stage: board bk, focus move m -> extra + k / 10 + index(m) / 100 (in [-1, 1]
    for the extras used here once divided by 10)."""
    return lambda boards, moves: [[(extra + int(b[1]) / 10 + int(m[1]) / 100) / 10 for m in moves]
                                  for b in boards]


class FocusTests(unittest.TestCase):
    def run_focus(self, search, outcomes, costs=None, state=None, chosen=('m2', 'm0'), clock=None):
        clock = clock or FakeClock()
        pool = FakePool(clock, outcomes, costs)
        state = state or make_state()
        with patch.object(workers.time, 'monotonic', clock):
            out = workers.focus(pool, search, state, list(chosen))
        return out, pool.calls, state

    def test_off_cases(self):
        state = make_state()
        base_rows = [[row[2], row[0]] for row in state.rows]
        cases = [dict(search=search_stub(110.0), chosen=('m2',)),
                 dict(search=search_stub(math.inf)),
                 dict(search=search_stub(110.0, focus_max='x')),
                 dict(search=search_stub(110.0, focus_max=2))]
        python = search_stub(110.0)
        python.cpp = False
        cases.append(dict(search=python))
        for case in cases:
            (rows, extras, reached, nodes, stages), calls, _ = self.run_focus(
                case['search'], {}, chosen=case.get('chosen', ('m2', 'm0')))
            if len(case.get('chosen', ('m2', 'm0'))) == 2:
                self.assertEqual(rows, base_rows)
            self.assertEqual((extras, reached, nodes, stages, calls), ([2, 2, 2], 2, 0, 0, []))
        unfinished = make_state()
        unfinished.rows[1] = None
        (rows, extras, reached, nodes, stages), calls, _ = self.run_focus(
            search_stub(110.0), {}, state=unfinished)
        self.assertEqual((rows[1], reached, stages, calls), (None, 2, 0, []))

    def test_heaviest_first_and_stages_to_focus_max(self):
        state = make_state(weights=(0.2, 0.5, 0.3))
        (rows, extras, reached, nodes, stages), calls, _ = self.run_focus(
            search_stub(110.0), {3: deeper(3), 4: deeper(4)}, state=state)
        self.assertEqual([c[0] for c in calls], [3, 4])
        self.assertTrue(all(c[1] == ['b1', 'b2', 'b0'] and c[2] == ['m2', 'm0'] and c[3] == 110.0
                            for c in calls))
        self.assertEqual((extras, reached, nodes, stages), ([4, 4, 4], 4, 70, 2))
        for k in range(3):
            self.assertEqual(rows[k], [(4 + k / 10 + 0.02) / 10, (4 + k / 10) / 10])

    def test_partial_stage_keeps_rows_per_board_and_ends(self):
        state = make_state(weights=(0.2, 0.5, 0.3))
        stage = {'b1': [0.31, 0.32]}  # only the heaviest board finished at extra 3
        (rows, extras, reached, nodes, stages), calls, _ = self.run_focus(
            search_stub(110.0), {3: stage, 4: deeper(4)}, state=state)
        self.assertEqual([c[0] for c in calls], [3])
        self.assertEqual((extras, reached, stages), ([2, 3, 2], 3, 1))
        self.assertEqual(rows, [[state.rows[0][2], state.rows[0][0]], [0.31, 0.32],
                                [state.rows[2][2], state.rows[2][0]]])
        (rows, extras, reached, nodes, stages), calls, _ = self.run_focus(
            search_stub(110.0), {3: {}}, state=make_state())
        self.assertEqual((extras, reached, stages, [c[0] for c in calls]), ([2, 2, 2], 2, 1, [3]))

    def test_time_estimate(self):
        # one board at extra 2: first 0.01 s x 2 workers / 3 boards x 2/4 moves = 1/300 s; extra 3: x10
        # -> 1/30 s; a stage needs 2 x that = 0.0667 s
        (_, _, reached, _, stages), calls, _ = self.run_focus(search_stub(100.066), {3: deeper(3)})
        self.assertEqual((reached, stages, calls), (2, 0, []))
        (_, _, reached, _, stages), calls, _ = self.run_focus(
            search_stub(100.0675), {3: deeper(3), 4: deeper(4)}, costs={3: 0.03})
        # extra 3 took 0.03 s for 3 boards -> 0.02 s per board (x 2 workers); extra 4: x5 = 0.1 s;
        # 2 x 0.1 = 0.2 s needed, 0.0375 s left -> no extra-4 stage
        self.assertEqual((reached, stages, [c[0] for c in calls]), (3, 1, [3]))
        # deepen() reached extra 3 already: the estimate starts from the first pass x 10
        state = make_state(depth=3)
        (_, _, reached, _, stages), calls, _ = self.run_focus(
            search_stub(100.33), {4: deeper(4)}, state=state)  # needs 2 x 1/30 x 5 = 0.333 s
        self.assertEqual((reached, stages, calls), (3, 0, []))
        (_, _, reached, _, stages), calls, _ = self.run_focus(
            search_stub(100.34), {4: deeper(4)}, state=make_state(depth=3))
        self.assertEqual((reached, stages), (4, 1))

    def test_worker_error_and_pool_broken(self):
        err = io.StringIO()
        with redirect_stderr(err):
            (rows, extras, reached, nodes, stages), calls, state = self.run_focus(
                search_stub(110.0), {3: deeper(3), 4: workers.WorkerError('Traceback: boom')})
        self.assertEqual((extras, reached, stages), ([3, 3, 3], 3, 2))
        self.assertIn('focus: worker error at extra 4', err.getvalue())
        with self.assertRaises(workers.PoolBroken) as caught:
            self.run_focus(search_stub(110.0), {3: deeper(3), 4: workers.PoolBroken('dead')})
        rows, extras, reached, nodes, stages = caught.exception.focus
        self.assertEqual((extras, reached, nodes, stages), ([3, 3, 3], 3, 30, 2))


class ValuesTests(unittest.TestCase):
    def test_focus_values_equal_evaluate(self):
        for uniform, weights in ((False, (0.5, 0.3, 0.2)), (True, (1.0, 1.0, 1.0))):
            state = make_state(weights=weights, uniform=uniform)
            clock = FakeClock()
            pool = FakePool(clock, {2: lambda boards, moves: [state.rows[int(b[1])] for b in boards]})
            search = search_stub(math.inf)
            with patch.object(workers, 'distinct', lambda pairs: (state.boards, state.order)):
                result, moves = workers.evaluate(pool, search, state.moves, [], state.pairs, {}, 3)
            chosen = ['m3', 'm1']
            rows = [[row[3], row[1]] for row in state.rows]
            values = workers.focus_values(search, state, chosen, rows)
            for move in chosen:
                self.assertAlmostEqual(values[move], result.values[move], places=15)

    def test_repeated_draws(self):
        # two draws of board b0 (weights 0.25 + 0.25) and one of b1 (0.5): the masses tie, so the
        # heavy order keeps b0 first; focus_values equals evaluate's formula on the same draws
        boards = ['b0', 'b1']
        rows = [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]
        pairs = [('b0', 0.25), ('b0', 0.25), ('b1', 0.5)]
        state = workers.FocusState(boards, [0, 0, 1], pairs, False, rows, 2, 0.01, ['m0', 'm1', 'm2', 'm3'])
        clock = FakeClock()
        pool = FakePool(clock, {2: lambda bs, moves: [rows[int(b[1])] for b in bs], 3: deeper(3), 4: deeper(4)})
        search = search_stub(math.inf)
        with patch.object(workers, 'distinct', lambda p: (boards, [0, 0, 1])):
            result, _ = workers.evaluate(pool, search, state.moves, [], pairs, {}, 3)
        values = workers.focus_values(search, state, ['m2', 'm0'], [[r[2], r[0]] for r in rows])
        for move in ('m2', 'm0'):
            self.assertAlmostEqual(values[move], result.values[move], places=15)
        with patch.object(workers.time, 'monotonic', clock):
            out = workers.focus(pool, search_stub(110.0), state, ['m2', 'm0'])
        self.assertEqual((pool.calls[-1][1], out[1], out[2]), (['b0', 'b1'], [4, 4], 4))  # boards, extras, reached
        self.assertAlmostEqual(workers.deep_share(state, [3, 2]), 0.5)

    def test_unfinished_prefix_and_deep_share(self):
        state = make_state()
        values = workers.focus_values(search_stub(110.0), state, ['m0', 'm1'],
                                      [[0.1, 0.2], None, [0.3, 0.4]])
        mean = bot.WEIGHTS['pimc_mean']
        self.assertAlmostEqual(values['m0'], mean * 0.1 + (1 - mean) * 0.1)  # prefix: the first draw
        self.assertEqual(workers.focus_values(search_stub(110.0), state, ['m0'], [None, None, None]), {})
        self.assertAlmostEqual(workers.deep_share(state, [3, 2, 4]), 0.5 + 0.2)
        self.assertEqual(workers.deep_share(state, [2, 2, 2]), 0.0)


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.state = make_state()
        self.result = pimc.Result({}, {}, risk_worlds=3)
        self.result.worlds, self.result.state, self.result.nodes = 3, self.state, 5

    def test_selection(self):
        combined = {'m0': 1.3, 'm1': 2.0, 'm2': 1.7, 'm3': 0.9}
        seen = []

        def fake_focus(pool, search, state, chosen):
            seen.append(list(chosen))
            return [[0.1] * len(chosen)] * 3, [3, 3, 3], 3, 7, 1
        with patch.object(bot, 'POOL', object()), patch.object(workers, 'focus', fake_focus):
            out = bot.focus_choice(search_stub(110.0), self.result, ['m0', 'm1', 'm2', 'm3'], combined)
            self.assertEqual(seen[-1], ['m1', 'm2', 'm0'])  # top 3 within 0.75 of 2.0 (not m3 0.9)
            self.assertEqual((out[0], out[3], out[4], self.result.nodes), (['m1', 'm2', 'm0'], 3, 1, 12))
            with patch.dict(bot.WEIGHTS, focus_margin=0.4):
                self.assertEqual(bot.focus_choice(search_stub(110.0), self.result, ['m0', 'm1', 'm2'],
                                                  combined)[0], ['m1', 'm2'])
            with patch.dict(bot.WEIGHTS, focus_margin=0.1):  # one candidate: no stage, logged as fc=1
                out = bot.focus_choice(search_stub(110.0), self.result, ['m0', 'm1'], combined)
                self.assertEqual((out[0], out[1], out[2], out[3], out[4]), (['m1'], {}, [2, 2, 2], 2, 0))
        with patch.object(bot, 'POOL', None):
            self.assertIsNone(bot.focus_choice(search_stub(110.0), self.result, ['m0', 'm1'], combined))

    def test_bad_focus_weights_keep_the_decision(self):
        # Codex 436a P2: a focus_k that is not a number must not throw away the completed decision
        def boom(*args):
            raise AssertionError('focus must not run')
        combined = {'m0': 1.0, 'm1': 1.1}
        with patch.object(bot, 'POOL', object()), patch.object(workers, 'focus', boom):
            for bad in (math.nan, math.inf, 'x', None):
                with patch.dict(bot.WEIGHTS, focus_k=bad):
                    self.assertIsNone(bot.focus_choice(search_stub(110.0), self.result, ['m0', 'm1'], combined))
            with patch.dict(bot.WEIGHTS, focus_margin=math.nan):  # no move within a nan margin
                out = bot.focus_choice(search_stub(110.0), self.result, ['m0', 'm1'], combined)
                self.assertEqual((out[0], out[4]), ([], 0))

    def test_broken_pool_is_closed_and_rows_used(self):
        closed = []
        pool = SimpleNamespace(close=lambda: closed.append(1))

        def broken(pool, search, state, chosen):
            failure = workers.PoolBroken('a worker did not answer in time')
            failure.focus = ([[0.5] * len(chosen)] * 3, [3, 3, 3], 3, 9, 1)
            raise failure
        err = io.StringIO()
        with patch.object(bot, 'POOL', pool), patch.object(workers, 'focus', broken), redirect_stderr(err):
            out = bot.focus_choice(search_stub(110.0), self.result, ['m0', 'm1'], {'m0': 1.0, 'm1': 1.1})
            self.assertIsNone(bot.POOL)
        self.assertEqual((closed, out[0], out[3]), ([1], ['m1', 'm0'], 3))
        self.assertIn('worker pool failed in focus', err.getvalue())

    def test_focus_off_never_calls_focus(self):
        def boom(*args):
            raise AssertionError('focus called with focus = 0')
        source = (HERE / 'bot.py').read_text(encoding='utf-8')
        self.assertIn("focused = focus_choice(search, result, eligible, combined) if WEIGHTS['focus'] else None",
                      source)
        with patch.object(workers, 'focus', boom), patch.dict(bot.WEIGHTS, focus=0):
            self.assertFalse(bot.WEIGHTS['focus'])


class PoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_library()
        cls.pool = workers.Pool(2)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def test_focus_rows_equal_direct_search(self):
        worlds = [(FowBoard('4k3/8/3p4/8/8/2N5/R7/4K3 w - - 0 40'), 0.75),
                  (FowBoard('4k3/8/8/3p4/8/2N5/R7/4K3 w - - 0 40'), 0.25)]
        moves = list(worlds[0][0].generate_pseudo_legal_moves())
        weights = dict(bot.WEIGHTS, deepen=0)  # depth stays 2: focus does the deepening
        search = pimc.Search(time.monotonic() + 30.0, weights, bot.VALUES, reuse=True)
        result, used = workers.evaluate(self.pool, search, moves, [], worlds, {m: 0.0 for m in moves}, 2)
        self.assertEqual((result.depth, result.worlds), (2, 2))
        chosen = [moves[3], moves[0], moves[5]]
        rows, extras, reached, nodes, stages = workers.focus(self.pool, search, result.state, chosen)
        self.assertEqual((extras, reached, stages), ([4, 4], 4, 2))
        for slot, (board, _) in enumerate(worlds):
            direct = fastsearch.row(board, chosen, dict(weights, cpp_extra=4), bot.VALUES, 0.0)[0]
            self.assertEqual(rows[slot], direct)


    def test_deadline_during_focus(self):
        # a real deadline cuts a focus stage: every board's row equals the direct search at the
        # extra recorded for that board (deeper where the stage finished it, else the previous one)
        board = FowBoard('r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5')
        other = FowBoard('r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5')
        worlds = [(board, 0.6), (other, 0.4)]
        moves = list(board.generate_pseudo_legal_moves())[:12]
        weights = dict(bot.WEIGHTS, deepen=0, focus_max=6)
        search = pimc.Search(time.monotonic() + 0.4, weights, bot.VALUES, reuse=True)
        started = time.monotonic()
        result, _ = workers.evaluate(self.pool, search, moves, [], worlds, {m: 0.0 for m in moves}, 2)
        self.assertEqual(result.worlds, 2)
        chosen = moves[:3]
        with patch.object(workers, 'DEEPEN_FACTOR', {1: 0.0, 0: 0.0}):  # always start the next stage
            rows, extras, reached, nodes, stages = workers.focus(self.pool, search, result.state, chosen)
        self.assertLess(time.monotonic() - started, 0.4 + workers.GRACE + 0.3)
        self.assertGreaterEqual(stages, 1)
        self.assertLess(reached, 6)  # an extra-6 stage of these rows takes far longer than 0.4 s
        for slot, (b, _) in enumerate(worlds):
            direct = fastsearch.row(b, chosen, dict(weights, cpp_extra=extras[slot]), bot.VALUES, 0.0)[0]
            self.assertEqual(rows[slot], direct, (slot, extras[slot]))


class ChooseMoveTests(unittest.TestCase):
    def test_real_decisions_with_focus(self):
        # bot.choose_move end to end with a real pool and a finite budget: no PIMC error, the
        # move is legal, the notes carry fc= on pool decisions and focus= when a stage ran
        require_library()
        pool = workers.Pool(2)
        notes = []
        try:
            for side, seed in ((chess.WHITE, 41), (chess.BLACK, 42)):
                board = FowBoard()
                tracker = bot.ObservationTracker(side)
                belief = bot.BeliefTracker(side, max_particles=60, rng=random.Random(seed))
                rng, other = random.Random(seed + 1000), random.Random(seed + 2000)
                failures, my_moves = 0, 0
                with patch.object(bot, 'POOL', pool):
                    for _ in range(36):
                        if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                            break
                        view = observation(board, side)
                        tracker.observe(view)
                        _, failures = bot.update_belief(belief, view, 180.0, failures)
                        if board.turn == side:
                            move, note = bot.choose_move(tracker, belief, rng, my_moves, 150.0,
                                                         budget=0.6, increment=2.0)
                            if move is None:
                                break
                            self.assertIn(move, list(board.generate_pseudo_legal_moves()))
                            notes.append(note)
                            tracker.record_move(move)
                            belief.record_our_move(move)
                            my_moves += 1
                        else:
                            legal = list(board.generate_pseudo_legal_moves())
                            if not legal:
                                break
                            move = other.choice(legal)
                        board.push(move)
        finally:
            pool.close()
        pimc_notes = [n for n in notes if 'PIMC=' in n]
        self.assertGreater(len(pimc_notes), 5)
        self.assertFalse([n for n in notes if 'PIMC error' in n])
        self.assertTrue(all(' m3=' in n for n in pimc_notes))
        self.assertTrue(any(' fc=' in n for n in pimc_notes))
        for n in pimc_notes:
            if ' focus=' in n:
                self.assertRegex(n, r' fc=[23] focus=\d/\d+/\d+/\d top=[01] m3=')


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
        self.assertIn(' deepen=1 deepen_max=4 focus=1 focus_k=3 focus_margin=0.75 focus_max=4\n', result.stderr)
        self.assertIn('[safe_v27] fowcore loaded', result.stderr)


if __name__ == '__main__':
    unittest.main()
