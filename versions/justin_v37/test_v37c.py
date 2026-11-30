"""safe_v37 Amendment 1 tests (task 4.54, plan logs/task454_plan.md, "Amendment 1 (2026-11-30 12:02 EST)"; verifier
P2-1 and Codex 454z): the tie-break of isx.heaviest_worlds. Light: no ONNX session, no search, no C++ call.
1. TieSeedTests: isx.tie_seed is the documented SHA-256 of the decision position (the 10 fowcore words of the root
   board = fastsearch.words, our side, the plies played), the same for the same position, different when any of
   them changes, and it leaves the global random state alone.
2. TieBreakTests: distinct weights give exactly the stage-2 list and order (STAGE2 below is a verbatim copy of the
   stage-2 function, isx.py sha256 626e9a76...); the same seed gives the same choice; with ties every world heavier
   than the count-th one is kept and the kept weights are the stage-2 ones; over many positions every member of
   the tied block at the cut is kept about equally often (stage 2 always kept the lowest particle indices), the
   order inside every tied block is random (a prefix cut by the deadline has no index bias), and blocks stay in
   weight order; a missing seed is an error.
3. HookSeedTests: bot.isx_decision passes seed = isx.tie_seed(root board, our side, plies played) and sends the
   worlds to the pool in heaviest_worlds' order (a stand-in pool that finishes no world).
isx=0 never enters the hook: test_v37b.ProtocolTests.test_isx_off (and T4) check it.
"""
import hashlib
import math
import random
import time
import unittest

import chess

import bot
import fastsearch
import isx
from referee import FowBoard

V35 = {'pimc_belief_seconds': 0.88, 'pimc_expand_seconds': 0.52, 'prior_weight': 0.2, 'opp_model': 3, 'opp_net': 1,
       'opp_clone_mix': 0.75, 'opp_clone_eps': 0.01}
ROOT_FEN = 'r3k2r/1pqb1ppp/3p1b2/p3pP2/P1BpP3/3P4/1PP3PP/R1BQ1RK1 w kq a6 0 13'
POSITIONS = 3000  # tie_seed positions per frequency test


def STAGE2(particles, weights, count, key):
    """isx.heaviest_worlds of stage 2 (bots/safe_v37/isx.py sha256 626e9a76...), verbatim."""
    merged, order = {}, []
    for index, (board, weight) in enumerate(zip(particles, weights)):
        k = key(board)
        if k in merged:
            merged[k][1] += weight
        else:
            merged[k] = [board, float(weight), index]
            order.append(k)
    chosen = sorted((merged[k] for k in order), key=lambda item: (-item[1], item[2]))[:max(0, int(count))]
    total = sum(item[1] for item in chosen)
    if not (total > 0.0 and math.isfinite(total)):
        return [(item[0], 1.0 / len(chosen)) for item in chosen]
    return [(item[0], item[1] / total) for item in chosen]


def name_key(name):
    """Test worlds are strings 'name' or 'name#copy': copies are the same world (merged)."""
    return name.split('#')[0]


def seeds(count, board=None):
    """tie_seed of `count` decision positions (the same board at plies 0, 1, ...)."""
    board = board or FowBoard(ROOT_FEN)
    return [isx.tie_seed(board, chess.WHITE, ply) for ply in range(count)]


def raw_weights(particles, weights):
    """{world: summed weight}, summed in particle order as heaviest_worlds does."""
    out = {}
    for name, weight in zip(particles, weights):
        out[name_key(name)] = out.get(name_key(name), 0.0) + float(weight)
    return out


class TieSeedTests(unittest.TestCase):
    def test_documented_input(self):
        board = FowBoard(ROOT_FEN)
        words = tuple(fastsearch.words(board))
        self.assertEqual(len(words), 10)
        text = 'isx-ties v1 ' + ' '.join(str(word) for word in words) + ' side=1 ply=24'
        self.assertEqual(isx.tie_seed(board, chess.WHITE, 24), int(hashlib.sha256(text.encode('ascii')).hexdigest(), 16))
        text = 'isx-ties v1 ' + ' '.join(str(word) for word in words) + ' side=0 ply=7'
        self.assertEqual(isx.tie_seed(board, chess.BLACK, 7), int(hashlib.sha256(text.encode('ascii')).hexdigest(), 16))

    def test_same_position_same_seed_and_each_input_counts(self):
        board = FowBoard(ROOT_FEN)
        seed = isx.tie_seed(board, chess.WHITE, 24)
        self.assertEqual(isx.tie_seed(FowBoard(ROOT_FEN), True, 24), seed)
        self.assertEqual(isx.tie_seed(board.copy(stack=False), 1, 24.0), seed)
        changed = [isx.tie_seed(board, chess.BLACK, 24), isx.tie_seed(board, chess.WHITE, 25)]
        moved = board.copy(stack=False)
        moved.push(chess.Move.from_uci('g2g3'))
        moved.turn = chess.WHITE
        changed.append(isx.tie_seed(moved, chess.WHITE, 24))
        rights = board.copy(stack=False)
        rights.castling_rights = 0
        changed.append(isx.tie_seed(rights, chess.WHITE, 24))
        self.assertEqual(len(set(changed + [seed])), 5)

    def test_global_random_state_untouched(self):
        state = random.getstate()
        seed = isx.tie_seed(FowBoard(ROOT_FEN), chess.WHITE, 3)
        isx.heaviest_worlds([f'w{i}' for i in range(40)], [1.0] * 40, 32, name_key, seed=seed)
        self.assertEqual(random.getstate(), state)


class TieBreakTests(unittest.TestCase):
    def test_distinct_weights_give_the_stage2_list(self):
        rng = random.Random(4541)
        checked = 0
        for _ in range(400):
            n = rng.randint(1, 70)
            particles = [f'w{rng.randrange(n)}#{i}' for i in range(n)]  # some worlds have several particles
            weights = [rng.random() for _ in range(n)]
            merged = raw_weights(particles, weights)
            if len(set(merged.values())) != len(merged):
                continue
            count = rng.randint(0, len(merged) + 2)
            want = STAGE2(particles, weights, count, name_key)
            for seed in (0, 1, 2 ** 255 + 7, rng.getrandbits(256)):
                self.assertEqual(isx.heaviest_worlds(particles, weights, count, name_key, seed=seed), want)
            checked += 1
        self.assertGreater(checked, 350)

    def test_same_seed_same_choice(self):
        particles = [f'w{i}' for i in range(50)] + [f'w{i}#2' for i in range(0, 50, 7)]
        weights = [1.0 / 300] * len(particles)
        for seed in seeds(20):
            first = isx.heaviest_worlds(particles, weights, 32, name_key, seed=seed)
            again = isx.heaviest_worlds(list(particles), list(weights), 32, name_key, seed=seed)
            self.assertEqual(first, again)
        orders = {tuple(name for name, _ in isx.heaviest_worlds(particles, weights, 32, name_key, seed=seed))
                  for seed in seeds(20)}
        self.assertGreater(len(orders), 15)  # the position decides the choice

    def test_heavier_worlds_kept_and_stage2_weights(self):
        rng = random.Random(4542)
        cut_inside = 0
        for _ in range(500):
            n = rng.randint(1, 90)
            particles = [f'w{rng.randrange(n)}#{i}' for i in range(n)]
            weights = [rng.choice((1, 1, 1, 1, 2, 3)) / 300 for _ in range(n)]  # resampled weights: many ties
            count = rng.randint(0, n + 2)
            seed = rng.getrandbits(256)
            got = isx.heaviest_worlds(particles, weights, count, name_key, seed=seed)
            old = STAGE2(particles, weights, count, name_key)
            raw = raw_weights(particles, weights)
            names = [name_key(name) for name, _ in got]
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(len(got), min(count, len(raw)))
            self.assertEqual(sorted(raw[name] for name in names),
                             sorted(raw[name_key(name)] for name, _ in old))
            if got:
                kth = raw[names[-1]]
                self.assertTrue({name for name, weight in raw.items() if weight > kth} <= set(names))
                self.assertTrue(all(raw[name] >= kth for name in names))
                self.assertEqual([raw[name] for name in names], sorted((raw[name] for name in names), reverse=True))
                total = sum(raw[name] for name in names)
                self.assertAlmostEqual(sum(weight for _, weight in got), 1.0, delta=1e-12)
                for name, weight in got:
                    self.assertAlmostEqual(weight, raw[name_key(name)] / total, delta=1e-12)
                cut_inside += sum(weight == kth for weight in raw.values()) > sum(raw[name] == kth for name in names)
        self.assertGreater(cut_inside, 100)  # many cases where the cut falls inside a tied block

    def test_tied_block_at_the_cut_is_a_uniform_choice(self):
        # 4 heavier worlds (distinct weights), then 12 tied worlds of which 4 are kept (count 8)
        particles = ['h0', 'h1', 'h2', 'h3'] + [f't{i}' for i in range(12)]
        weights = [5 / 300, 4 / 300, 3 / 300, 2 / 300] + [1 / 300] * 12
        kept, first = {f't{i}': 0 for i in range(12)}, {f't{i}': 0 for i in range(12)}
        for seed in seeds(POSITIONS):
            names = [name for name, _ in isx.heaviest_worlds(particles, weights, 8, name_key, seed=seed)]
            self.assertEqual(names[:4], ['h0', 'h1', 'h2', 'h3'])
            for name in names[4:]:
                kept[name] += 1
            first[names[4]] += 1
        for name in kept:  # P = 4/12 each (sd 0.009); first of the kept: P = 1/12 (sd 0.005)
            self.assertAlmostEqual(kept[name] / POSITIONS, 1 / 3, delta=0.05, msg=name)
            self.assertAlmostEqual(first[name] / POSITIONS, 1 / 12, delta=0.03, msg=name)
        # stage 2 always kept the lowest particle indices
        self.assertEqual([name for name, _ in STAGE2(particles, weights, 8, name_key)][4:], ['t0', 't1', 't2', 't3'])

    def test_order_inside_every_tied_block_is_random(self):
        # block A (6 worlds) is kept whole, block B (6 worlds) is cut to 3 (count 9), block C is never kept;
        # the particle indices of A interleave with B's, as children of one parent do in the belief
        particles, weights = [], []
        for i in range(6):
            particles += [f'a{i}', f'b{i}']
            weights += [3 / 300, 2 / 300]
        particles += [f'c{i}' for i in range(10)]
        weights += [1 / 300] * 10
        lead = {f'a{i}': 0 for i in range(6)}
        prefix = {f'a{i}': 0 for i in range(6)}
        kept_b = {f'b{i}': 0 for i in range(6)}
        for seed in seeds(POSITIONS):
            names = [name for name, _ in isx.heaviest_worlds(particles, weights, 9, name_key, seed=seed)]
            self.assertEqual(sorted(names[:6]), [f'a{i}' for i in range(6)])  # the heavier block first, whole
            self.assertTrue(all(name.startswith('b') for name in names[6:]))
            lead[names[0]] += 1
            for name in names[:3]:  # a deadline that keeps only 3 complete worlds
                prefix[name] += 1
            for name in names[6:]:
                kept_b[name] += 1
        for name in lead:  # P = 1/6 (sd 0.007); in the first 3: P = 1/2 (sd 0.009)
            self.assertAlmostEqual(lead[name] / POSITIONS, 1 / 6, delta=0.04, msg=name)
            self.assertAlmostEqual(prefix[name] / POSITIONS, 1 / 2, delta=0.05, msg=name)
        for name in kept_b:  # 3 of 6: P = 1/2
            self.assertAlmostEqual(kept_b[name] / POSITIONS, 1 / 2, delta=0.05, msg=name)

    def test_edges_and_seed_required(self):
        particles, weights = [f'w{i}' for i in range(5)], [0.2] * 5
        seed = seeds(1)[0]
        self.assertEqual(isx.heaviest_worlds(particles, weights, 0, name_key, seed=seed), [])
        self.assertEqual(isx.heaviest_worlds([], [], 32, name_key, seed=seed), [])
        everything = isx.heaviest_worlds(particles, weights, 32, name_key, seed=seed)
        self.assertEqual(sorted(name for name, _ in everything), particles)
        self.assertTrue(all(abs(weight - 0.2) < 1e-15 for _, weight in everything))
        for bad in (None, 1.5, '7', True):
            with self.assertRaises(TypeError):
                isx.heaviest_worlds(particles, weights, 3, name_key, seed=bad)


class Belief:
    def __init__(self, boards, weights):
        self.particles, self.weights = boards, weights

    def _weights(self):
        return self.weights


class Tracker:
    def __init__(self, ply):
        self.ply = ply


class Result:
    def __init__(self, values):
        self.values = values


class NoWorldPool:
    """A stand-in for workers.Pool whose isx_rows finishes no world (so the hook stops after sending the jobs)."""

    def __init__(self):
        self.jobs = None

    def isx_rows(self, jobs, deadline):
        self.jobs = list(jobs)
        return [None] * len(jobs), 0


class HookSeedTests(unittest.TestCase):
    def setUp(self):
        self.saved = (bot.ISX, bot.POOL, dict(bot.WEIGHTS), isx.heaviest_worlds)
        bot.WEIGHTS.update(V35, isx=1)

    def tearDown(self):
        bot.ISX, bot.POOL = self.saved[0], self.saved[1]
        bot.WEIGHTS.clear()
        bot.WEIGHTS.update(self.saved[2])
        isx.heaviest_worlds = self.saved[3]

    def test_hook_seeds_with_the_decision_position(self):
        self.assertIs(bot.isx_module(), isx)
        # Black to move; 40 equally weighted worlds (a white knight on 40 squares): the cut at 32 is inside the tie
        root = FowBoard('6k1/5ppp/8/8/8/8/8/6K1 b - - 0 30')
        empty = [square for square in chess.SQUARES if root.piece_at(square) is None][:40]
        worlds = []
        for square in empty:
            world = root.copy(stack=False)
            world.set_piece_at(square, chess.Piece(chess.KNIGHT, chess.WHITE))
            worlds.append(world)
        calls = []
        real = self.saved[3]

        def spy(*args, **kwargs):
            calls.append(kwargs.get('seed'))
            return real(*args, **kwargs)

        isx.heaviest_worlds = spy
        moves = [chess.Move.from_uci(u) for u in ('g8h8', 'f7f6', 'g7g6', 'h7h6')]
        scores = {move: 0.01 * (4 - i) for i, move in enumerate(moves)}
        values = dict.fromkeys(moves, -0.2)
        combined = {move: scores[move] + 4.0 * values[move] for move in moves}
        ordered = sorted(moves, key=combined.get, reverse=True)
        for ply in (59, 61):
            bot.ISX = isx.Game(chess.BLACK)
            bot.POOL = pool = NoWorldPool()
            calls.clear()
            out = bot.isx_decision(Belief(worlds, [1 / 40] * 40), Tracker(ply), root, moves, ordered, combined,
                                   scores, dict.fromkeys(moves, 0.0), {}, Result(values), 120.0,
                                   time.monotonic() + 5.0, random.Random(1))
            self.assertEqual(calls, [isx.tie_seed(root, chess.BLACK, ply)])
            self.assertEqual(out[:2], (ordered, combined))  # no complete world: PIMC's choice stands
            self.assertEqual((out[2]['worlds'], out[2]['k'], out[2]['counted']), (32, 0, False))
            want = real(worlds, [1 / 40] * 40, 32, bot.Search.key, seed=isx.tie_seed(root, chess.BLACK, ply))
            self.assertEqual([bot.Search.key(job[0]) for job in pool.jobs], [bot.Search.key(w) for w, _ in want])
            self.assertEqual(bot.ISX.counters(), ' isx_n=0/1 isx_few=0')


if __name__ == '__main__':
    unittest.main()
