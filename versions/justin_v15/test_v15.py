"""safe_v15 tests: the lead-aware world values (pimc_lead, task 4.20).

1. OffParityTests: pimc_lead=0 gives exactly safe_v13's world values and Search.evaluate results
   (values, node counts, completed worlds) on random positions, with the bot's own weights.
2. LeadTests:
   - at an even material balance and pimc_scale 4, pimc_lead=1 equals safe_v13 (U = U' there);
   - for other balances and scales, every world value equals tools/decision_bench.rescale() applied
     to safe_v13's scale-4 value (the bench's offline re-scoring, which decomposes the fog-mixed
     values), except where another reply becomes the minimum under the new scale (counted, rare);
   - a 50-move draw is worth -t0 / (1 - t0^2) when ahead (safe_v13: 0, like a quiet move);
   - Search.evaluate takes the true minimum when every world value is above 1 (the minima used to
     start at 1.0), and the anytime and worker aggregations start at infinity too.
3. PlayTests: deterministic self-play with pimc_lead=1 (scale 9, weight 9) searches and plays legal
   moves without a fallback note; the process prints only ready/move and the weights line shows
   pimc_scale, pimc_weight and pimc_lead.
"""
import importlib.util
import math
import random
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
from pimc import Search
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
SAFE_V13 = HERE.parent / 'safe_v13'
sys.path.insert(0, str(HERE.parent.parent / 'tools'))
import decision_bench  # noqa: E402

STARTS = (None,
          'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1',
          'rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1',
          'r1b1k2r/1P3P2/8/3pP3/8/8/1p4p1/R3K2R w KQkq d6 0 1')


def load_v13_pimc():
    """bots/safe_v13/pimc.py as a separate module (it imports only the standard library and chess;
    leaf is imported lazily and only with eval_v2, which is off)."""
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location('_task420_safe_v13_pimc', SAFE_V13 / 'pimc.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = old


V13 = load_v13_pimc()


def random_boards(games, seed, max_plies=120):
    """Boards from random games (captures preferred 50% of the time, so material gets uneven)."""
    rng = random.Random(seed)
    for _ in range(games):
        fen = rng.choice(STARTS)
        board = FowBoard(fen) if fen else FowBoard()
        for _ in range(rng.randrange(1, max_plies)):
            if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
            yield board.copy(stack=False)
            moves = list(board.generate_pseudo_legal_moves())
            if not moves:
                break
            captures = [m for m in moves if board.is_capture(m)]
            board.push(rng.choice(captures) if captures and rng.random() < 0.5 else rng.choice(moves))


def weights(**changes):
    w = dict(bot.WEIGHTS)
    w.update(changes)
    return w


def values(module, board, w, moves):
    search = module.Search(float('inf'), w, bot.VALUES)
    return {move: search.world_value(board.copy(stack=False), move) for move in moves}, search.nodes


def balance(board):
    return sum(bot.VALUES[piece.piece_type] * (1 if piece.color == board.turn else -1)
               for piece in board.piece_map().values())


class OffParityTests(unittest.TestCase):
    def test_world_values_and_evaluate_equal_safe_v13(self):
        w = weights(pimc_lead=0)
        checked = 0
        for board in random_boards(40, seed=1):
            moves = list(board.generate_pseudo_legal_moves())[:12]
            if not moves:
                continue
            ours, our_nodes = values(sys.modules['pimc'], board, w, moves)
            theirs, their_nodes = values(V13, board, w, moves)
            self.assertEqual(ours, theirs, board.fen())
            self.assertEqual(our_nodes, their_nodes, board.fen())
            checked += 1
        self.assertGreater(checked, 500)

    def test_evaluate_equals_safe_v13(self):
        w = weights(pimc_lead=0)
        boards = [b for b in random_boards(10, seed=2)][:60]
        for i in range(0, len(boards) - 4, 5):
            worlds = boards[i:i + 4]
            moves = [m for m in worlds[0].generate_pseudo_legal_moves()][:6]
            if not moves:
                continue
            a = Search(float('inf'), w, bot.VALUES).evaluate(moves, worlds, {m: 0.0 for m in moves}, 4)
            b = V13.Search(float('inf'), w, bot.VALUES).evaluate(moves, worlds, {m: 0.0 for m in moves}, 4)
            self.assertEqual((a.values, a.worlds, a.nodes), (b.values, b.worlds, b.nodes))


class LeadTests(unittest.TestCase):
    def test_even_material_scale4_equals_safe_v13(self):
        on, off = weights(pimc_lead=1), weights(pimc_lead=0)
        checked = 0
        for board in random_boards(60, seed=3):
            if balance(board) != 0:
                continue
            moves = list(board.generate_pseudo_legal_moves())[:10]
            ours, _ = values(sys.modules['pimc'], board, on, moves)
            theirs, _ = values(V13, board, off, moves)
            for move in moves:
                self.assertAlmostEqual(ours[move], theirs[move], places=12, msg=(board.fen(), move))
            checked += 1
        self.assertGreater(checked, 50)

    def test_matches_the_bench_rescoring(self):
        """v15 at (S, lead-aware) == decision_bench.rescale(v13 scale-4 value, S, L)."""
        total = differ = mixed = 0
        for scale in (6.0, 9.0, 12.0):
            on, off = weights(pimc_lead=1, pimc_scale=scale), weights(pimc_lead=0)
            for board in random_boards(25, seed=int(scale)):
                if board.halfmove_clock >= 90:
                    continue  # the bench reads a 50-move draw (0) as "no change"; the bot as a draw
                moves = list(board.generate_pseudo_legal_moves())[:8]
                lead = balance(board)
                ours, _ = values(sys.modules['pimc'], board, on, moves)
                theirs, _ = values(V13, board, off, moves)
                for move in moves:
                    expected = decision_bench.rescale(round(theirs[move], 6), scale, lead)
                    parts = decision_bench.decompose(round(theirs[move], 6))
                    self.assertIsNotNone(parts, (board.fen(), move, theirs[move]))
                    mixed += parts[0] != 0 or parts[1] != 0
                    total += 1
                    if abs(ours[move] - expected) > 1e-4 * max(1.0, abs(expected)):
                        differ += 1
                        # another reply can become the minimum only through the fog mixing
                        self.assertTrue(parts[0] or parts[1] or ours[move] < expected,
                                        (board.fen(), move, ours[move], expected, parts))
        self.assertGreater(total, 3000)
        self.assertGreater(mixed, 20)
        self.assertLess(differ, 0.02 * total, (differ, total))

    def test_decision_lead_matches_the_bench(self):
        """With weights['pimc_root_lead'] (one ledger lead for the decision, e.g. a hidden enemy
        promotion makes it differ from the world's balance) the values equal the bench's rescale with
        that lead (review 420a), apart from the rare change of the minimum reply."""
        total = differ = 0
        scale = 9.0
        for offset in (8.0, -8.0):
            for board in random_boards(20, seed=40 + int(offset)):
                if board.halfmove_clock >= 90:
                    continue
                lead = balance(board) + offset
                on = weights(pimc_lead=1, pimc_scale=scale, pimc_root_lead=lead)
                moves = list(board.generate_pseudo_legal_moves())[:8]
                ours, _ = values(sys.modules['pimc'], board, on, moves)
                theirs, _ = values(V13, board, weights(pimc_lead=0), moves)
                for move in moves:
                    expected = decision_bench.rescale(round(theirs[move], 6), scale, lead)
                    total += 1
                    if abs(ours[move] - expected) > 1e-4 * max(1.0, abs(expected)):
                        differ += 1
                        self.assertLess(ours[move], expected, (board.fen(), move))
        self.assertGreater(total, 1500)
        self.assertLess(differ, 0.03 * total, (differ, total))

    def test_choose_move_passes_the_ledger_lead(self):
        """choose_move gives the search weights['pimc_root_lead'] = the ledger lead (pimc_lead=1 only)."""
        seen = []
        real = bot.Search

        def spy(deadline, w, values, **kwargs):
            seen.append(w.get('pimc_root_lead'))
            return real(deadline, w, values, **kwargs)
        side = chess.WHITE
        board = FowBoard()
        tracker = bot.ObservationTracker(side)
        belief = bot.BeliefTracker(side, max_particles=20, rng=random.Random(5))
        failures = 0
        for uci in ('e2e4', 'd7d5', 'e4d5', 'g8f6'):  # we win a pawn: ledger lead +1 before move 3
            view = observation(board, side)  # a view after every ply, as in a game
            tracker.observe(view)
            _, failures = bot.update_belief(belief, view, 180.0, failures)
            move = chess.Move.from_uci(uci)
            if board.turn == side:
                tracker.record_move(move)
                belief.record_our_move(move)
            board.push(move)
        view = observation(board, side)
        tracker.observe(view)
        _, failures = bot.update_belief(belief, view, 180.0, failures)
        limits = dict(pimc_worlds=6, pimc_depth=2, deterministic=1, pimc_lead=1, pimc_scale=9.0)
        with patch.dict(bot.WEIGHTS, limits), patch('time.monotonic', return_value=100.0), \
                patch.object(bot, 'Search', spy):
            move, note = bot.choose_move(tracker, belief, random.Random(1), 2, 180.0)
        self.assertEqual(seen, [1.0], note)
        seen.clear()
        with patch.dict(bot.WEIGHTS, dict(limits, pimc_lead=0)), patch('time.monotonic', return_value=100.0), \
                patch.object(bot, 'Search', spy):
            bot.choose_move(tracker, belief, random.Random(1), 2, 180.0)
        self.assertEqual(seen, [None])

    def test_fifty_move_draw_counts_as_a_loss_of_the_lead(self):
        # White is a rook up; a quiet king move makes the 50-move draw (halfmove 99 -> 100).
        board = FowBoard('4k3/8/8/8/8/8/8/R3K3 w - - 99 120')
        move = chess.Move.from_uci('e1d2')
        scale = 9.0
        ours, _ = values(sys.modules['pimc'], board, weights(pimc_lead=1, pimc_scale=scale), [move])
        theirs, _ = values(V13, board, weights(pimc_lead=0), [move])
        t0 = math.tanh(5 / scale)
        self.assertEqual(theirs[move], 0.0)
        self.assertAlmostEqual(ours[move], -t0 / (1 - t0 * t0), places=12)

    def test_minimum_above_one(self):
        # Black to move, a queen down, can take the white king: every world is a win worth
        # (1 - t0) / (1 - t0^2) = 1 / (1 + t0) > 1 (t0 < 0). safe_v13's minima started at 1.0.
        board = FowBoard('4k3/8/8/8/8/8/3r4/3KQ3 b - - 0 1')
        move = chess.Move.from_uci('d2d1')
        scale = 9.0
        w = weights(pimc_lead=1, pimc_scale=scale)
        result = Search(float('inf'), w, bot.VALUES).evaluate([move], [board, board.copy()], {move: 0.0}, 2)
        t0 = math.tanh((5 - 9) / scale)
        self.assertAlmostEqual(result.values[move], 1 / (1 + t0), places=12)
        self.assertGreater(result.values[move], 1.0)

    def test_aggregations_start_at_infinity(self):
        for name in ('pimc.py', 'anytime.py', 'workers.py'):
            text = (HERE / name).read_text()
            self.assertNotIn('dict.fromkeys(moves, 1.0)', text, name)
            self.assertNotIn('dict.fromkeys(extra_moves, 1.0)', text, name)

    def test_default_is_off(self):
        self.assertEqual(bot.WEIGHTS['pimc_lead'], 0)


class PlayTests(unittest.TestCase):
    def test_self_play_with_the_lead_leaf(self):
        searched = 0
        for side, seed in ((chess.WHITE, 81), (chess.BLACK, 82), (chess.WHITE, 83)):
            board = FowBoard()
            tracker = bot.ObservationTracker(side)
            belief = bot.BeliefTracker(side, max_particles=40, rng=random.Random(seed))
            rng, other = random.Random(seed + 1000), random.Random(seed + 2000)
            failures = my_moves = 0
            limits = dict(pimc_worlds=10, pimc_depth=3, deterministic=1, pimc_lead=1, pimc_scale=9.0,
                          pimc_weight=9.0)
            with patch.dict(bot.WEIGHTS, limits), patch('time.monotonic', return_value=100.0):
                for _ in range(90):
                    if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                        break
                    view = observation(board, side)
                    tracker.observe(view)
                    _, failures = bot.update_belief(belief, view, 180.0, failures)
                    if board.turn == side:
                        move, note = bot.choose_move(tracker, belief, rng, my_moves, 180.0)
                        if move is None:
                            break
                        self.assertNotIn('fallback', note)
                        self.assertIn(move, board.generate_pseudo_legal_moves())
                        searched += 'PIMC=' in note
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
                    king = board.king(not board.turn)
                    if king is not None and board.is_attacked_by(board.turn, king):
                        break
        self.assertGreater(searched, 15)

    def test_protocol_and_weights_line(self):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1', '--set', 'pimc_lead=1',
             '--set', 'pimc_scale=9', '--set', 'pimc_weight=9'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[1], r'^move [a-h][1-8][a-h][1-8][qrbn]?$')
        self.assertIn('workers=2 pimc_scale=9 pimc_weight=9 pimc_lead=1', result.stderr)
        self.assertIn('[safe_v15] worker pool: 2 processes', result.stderr)


if __name__ == '__main__':
    unittest.main()
