"""Tests for belief tracking.

Run on the workstation (in the ~/FogOfWar/bots/safe_v2 folder; on the laptop it is /mnt/d/FogOfWar/bots/safe_v2 in WSL):
    ~/.venvs/fow/bin/python -m unittest test_belief -v

The most important one: if the number of particles has no cap, the true board must "always" be among the particles.
(This shows that the filter rules never wrongly reject the true board.)
"""
import random
import time
import unittest
from collections import Counter

import chess

from belief import BeliefTracker, board_key, rescue_slice, visible_mask, ViewMasks
from referee import FowBoard, fow_moves, observation, outcome, position_key


def random_game(seed, max_plies=60):
    """Play one game with random moves; return (true board, move played) for each ply."""
    rng = random.Random(seed)
    board = FowBoard()
    repetitions = Counter({position_key(board): 1})
    history = [(board.copy(stack=False), None)]
    for _ in range(max_plies):
        if outcome(board, repetitions):
            break
        move = rng.choice(fow_moves(board))
        board.push(move)
        repetitions[position_key(board)] += 1
        history.append((board.copy(stack=False), move))
    # If the game is already over in the last position, the referee does not send its view
    if outcome(board, repetitions):
        history.pop()
    return history


def play(moves, side, wipe_before=None, expired_deadline_at=None, max_particles=300):
    """Play all the moves in order and feed the views to the tracker.

    wipe_before=k: clear the particles before the k-th view (to simulate an earlier accident).
    expired_deadline_at=k: the k-th view uses a time limit that has already expired.
    Return (tracker, true board, whether the true board is among the particles at each ply)."""
    board = FowBoard()
    tracker = BeliefTracker(side, max_particles=max_particles, rng=random.Random(0))
    inside = []
    for ply in range(len(moves) + 1):
        if ply > 0:
            move = chess.Move.from_uci(moves[ply - 1])
            if board.turn == side:
                tracker.record_our_move(move)
            board.push(move)
        if wipe_before == ply:
            tracker.particles, tracker.reserve = [], []
        deadline = time.monotonic() - 0.001 if expired_deadline_at == ply else None
        tracker.observe(observation(board, side), deadline=deadline)
        inside.append(any(board_key(p) == board_key(board) for p in tracker.particles))
    return tracker, board, inside


def track(history, side, max_particles):
    """Feed the views to the belief tracker in the referee's order; at each step, check whether the true board is among the particles."""
    tracker = BeliefTracker(side, max_particles=max_particles, rng=random.Random(0))
    results = []
    for ply, (board, move) in enumerate(history):
        if ply > 0:
            mover = chess.WHITE if (ply - 1) % 2 == 0 else chess.BLACK
            if mover == side:
                tracker.record_our_move(move)
        tracker.observe(observation(board, side))
        truth = board.board_fen()
        results.append(any(p.board_fen() == truth for p in tracker.particles))
    return tracker, results


class BeliefTests(unittest.TestCase):
    def test_visible_mask_matches_the_referee(self):
        for seed in range(30):
            for board, _ in random_game(seed):
                for side in chess.COLORS:
                    view = observation(board, side)
                    self.assertEqual(visible_mask(board.copy(stack=False), side), ViewMasks(view).visible)

    def test_start_position_is_known_exactly(self):
        tracker = BeliefTracker(chess.WHITE)
        tracker.observe(observation(FowBoard(), chess.WHITE))
        self.assertEqual(len(tracker.particles), 1)
        self.assertEqual(tracker.particles[0].board_fen(), chess.STARTING_BOARD_FEN)

    def test_true_board_is_never_lost_without_a_cap(self):
        # With no cap, the filter rules must not remove the true board (test both sides, several random games).
        # In random games the number of possible positions explodes, so test only the first 16 plies to keep the test fast enough.
        for seed in range(6):
            history = random_game(seed, max_plies=16)
            for side in chess.COLORS:
                tracker, inside = track(history, side, max_particles=10 ** 9)
                if not all(inside):
                    self.fail(f'seed {seed}, side {side}: true board lost at ply {inside.index(False)}')
                self.assertEqual(tracker.depletions, 0)

    def test_capped_tracker_never_runs_empty(self):
        for seed in range(12):
            history = random_game(100 + seed, max_plies=80)
            for side in chess.COLORS:
                tracker, _ = track(history, side, max_particles=50)
                self.assertTrue(tracker.particles, f'seed {seed}, side {side}: no particles left')

    def test_a_captured_queen_reveals_the_capturer(self):
        # That local game: the white queen takes a pawn on c7 and is taken back by the unseen black queen. Afterwards every particle must have a black piece on c7.
        moves = 'd2d4 f7f6 b1d2 b8a6 g1f3 f6f5 b2b4 a6b4 c1b2 b4c2 d1c2 f5f4 c2c7 d8c7'.split()
        board = FowBoard()
        history = [(board.copy(stack=False), None)]
        for uci in moves:
            move = chess.Move.from_uci(uci)
            board.push(move)
            history.append((board.copy(stack=False), move))
        tracker, inside = track(history, chess.WHITE, max_particles=10 ** 9)
        self.assertTrue(all(inside))
        for particle in tracker.particles:
            piece = particle.piece_at(chess.C7)
            self.assertIsNotNone(piece)
            self.assertEqual(piece.color, chess.BLACK)
        queen_on_c7 = sum(p.piece_at(chess.C7).piece_type == chess.QUEEN for p in tracker.particles)
        self.assertEqual(queen_on_c7, len(tracker.particles))  # only the black queen can capture on c7 from d8

    # ---------- Problems found by the reviewer (each one first reproduced, then fixed) ----------

    def test_same_position_keeps_the_lowest_fifty_move_count(self):
        # Two histories reach the same position: in X the pawn moved long ago (count 90); Y is the true one (count 10).
        # Before, removing duplicates kept the count seen first, so at 100 the true board was thrown away as "game over".
        x = FowBoard('5k2/8/7p/8/8/8/8/K7 b - - 90 80')
        y = FowBoard('6k1/7p/8/8/8/8/8/K7 b - - 10 80')
        self.assertEqual(observation(x, chess.WHITE), observation(y, chess.WHITE))
        tracker = BeliefTracker(chess.WHITE, max_particles=10 ** 9, reserve_size=0, rng=random.Random(0))
        tracker.ply = 101  # Black to move
        tracker.particles = [x, y.copy(stack=False)]  # the higher count comes first: the order that used to fail
        truth = y
        for uci in ('h7h6 a1b1 g8f8 b1a1 f8g8 a1b1 g8f8 b1a1 f8g8 a1b1 g8f8 b1a1 f8g8 a1b1').split():
            move = chess.Move.from_uci(uci)
            if truth.turn == chess.WHITE:
                tracker.record_our_move(move)
            truth.push(move)
            tracker.observe(observation(truth, chess.WHITE))
            self.assertTrue(any(board_key(p) == board_key(truth) for p in tracker.particles),
                            f'true board lost after {uci}')

    def test_an_expired_deadline_does_not_wipe_the_belief(self):
        moves = 'e2e4 d7d5 e4d5 g8f6 g1f3 f6d5 f1c4 e7e6'.split()
        tracker, _, inside = play(moves, chess.WHITE, expired_deadline_at=2)
        self.assertTrue(all(inside))
        self.assertEqual(tracker.depletions, 0)

    def test_rebuilt_boards_can_have_an_en_passant_square(self):
        # The black pawn d7-d5 lands right next to our e5 pawn. d6/d5 are visible in the view only because we can capture en passant.
        before = FowBoard('rnbqkbnr/ppppppp1/7p/4P3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 3')
        truth = before.copy(stack=False)
        truth.push(chess.Move.from_uci('d7d5'))
        # Our only particle is wrong (it thinks the black pawn was on d5 already), so all particles are wiped out and must be rebuilt
        wrong = FowBoard('rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 3')
        tracker = BeliefTracker(chess.WHITE, rng=random.Random(0))
        tracker.ply = 5
        tracker.particles = [wrong]
        tracker.observe(observation(truth, chess.WHITE))
        self.assertEqual(tracker.depletions, 1)
        self.assertTrue(tracker.particles)
        self.assertTrue(all(p.ep_square == chess.D6 for p in tracker.particles))

    def test_captures_are_counted_even_without_particles(self):
        # The particles were cleared before the capturing move. This capture used to go unrecorded, so rebuilt boards always gave Black an extra pawn.
        for moves, wipe in (('e2e4 d7d5 e4d5', 3), ('e2e4 a7a6 e4e5 d7d5 e5d6', 4)):
            tracker, truth, _ = play(moves.split(), chess.WHITE, wipe_before=wipe)
            self.assertEqual(tracker.captured, Counter({chess.PAWN: 1}), moves)
            self.assertTrue(tracker.particles, moves)
            for particle in tracker.particles:
                self.assertEqual(len(particle.pieces(chess.PAWN, chess.BLACK)), 7, moves)

    def test_castling_rights_survive_a_wipe(self):
        # After the particles were cleared, our castling rights used to be taken as 0, so as soon as we castled, all particles were removed.
        moves = 'e2e4 d7d5 e4d5 g8f6 g1f3 f6d5 f1c4 e7e6'.split()
        tracker, _, _ = play(moves, chess.WHITE, wipe_before=2)
        self.assertTrue(tracker.particles)
        self.assertTrue(all(p.castling_rights & chess.BB_H1 for p in tracker.particles))
        before = tracker.depletions
        board = FowBoard()
        for uci in moves + ['e1g1']:
            board.push(chess.Move.from_uci(uci))
        tracker.record_our_move(chess.Move.from_uci('e1g1'))
        tracker.observe(observation(board, chess.WHITE))
        self.assertEqual(tracker.depletions, before)
        self.assertEqual(tracker.our_rights, 0)

    def test_hidden_material_counts_promotions(self):
        tracker = BeliefTracker(chess.WHITE)
        view = ['?'] * 64
        view[chess.E1] = 'K'
        view[chess.D8] = view[chess.A1] = 'q'  # two black queens seen at once: a pawn must have promoted
        tracker._update_ledger(''.join(view))
        self.assertEqual(tracker.promoted[chess.QUEEN], 1)
        hidden_view = ['?'] * 64
        hidden_view[chess.E1] = 'K'  # both queens go back into the fog
        expected = Counter({chess.PAWN: 7, chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 2,
                            chess.QUEEN: 2, chess.KING: 1})
        self.assertEqual(tracker._hidden_material(''.join(hidden_view)), expected)
        tracker.captured[chess.QUEEN] += 1  # later we capture one of the queens (no matter which)
        expected[chess.QUEEN] = 1
        self.assertEqual(tracker._hidden_material(''.join(hidden_view)), expected)

    # ---------- Problems found in the second review round ----------

    def test_rebuild_after_our_double_push_keeps_the_en_passant_square(self):
        # Right when we play e2-e4, all particles are gone, so we can only rebuild from the old particles. The pawn moved two squares; the referee's board
        # always records the "en passant square" e3. Before, the rebuilt boards did not record it, so after the black pawn on d4 in the fog
        # captured en passant (d4xe3), no particle could explain "how our e4 pawn disappeared".
        before = FowBoard('4k3/7p/8/8/3p4/8/4P3/4K3 w - - 0 30')
        truth = before.copy(stack=False)
        truth.push(chess.Move.from_uci('e2e4'))
        tracker = BeliefTracker(chess.WHITE, rng=random.Random(0))
        tracker.ply = 58  # White to move
        tracker.view = observation(before, chess.WHITE)
        tracker.captured = Counter({chess.PAWN: 6, chess.KNIGHT: 2, chess.BISHOP: 2,
                                    chess.ROOK: 2, chess.QUEEN: 1})  # make the ledger match this position
        tracker.templates = [before]  # the particles were cleared; only "the previous batch of particles" is left to repair from
        tracker.record_our_move(chess.Move.from_uci('e2e4'))
        tracker.observe(observation(truth, chess.WHITE))
        self.assertEqual(tracker.depletions, 1)
        self.assertTrue(tracker.particles)
        self.assertTrue(all(p.ep_square == chess.E3 for p in tracker.particles))
        self.assertTrue(any(board_key(p) == board_key(truth) for p in tracker.particles))
        truth.push(chess.Move.from_uci('d4e3'))  # the black pawn in the fog captures en passant
        tracker.observe(observation(truth, chess.WHITE))
        self.assertEqual(tracker.depletions, 1)
        self.assertTrue(any(board_key(p) == board_key(truth) for p in tracker.particles))

    def test_rebuild_uses_a_proven_en_passant_square(self):
        # The black pawn d7-d5 lands next to our e5 pawn. The two white knights already see d6 and d5, so whether or not
        # "en passant is possible", this view is the same; but the views before and after prove the black pawn just moved two squares (infer_en_passant, which we use
        # when generating moves, reasons the same way, so e5xd6 appears among the candidate moves). Before, the rebuild
        # first tried "no en passant", so no particle allowed e5xd6, and as soon as we captured, all particles were wiped out.
        before = FowBoard('4k3/p2p3p/8/4P3/1NN5/8/8/4K3 b - - 0 30')
        truth = before.copy(stack=False)
        truth.push(chess.Move.from_uci('d7d5'))
        wrong = FowBoard('3k4/p6p/8/4P3/1NN5/8/8/4K3 b - - 0 30')  # thinks the black king is on d8 and there is no pawn on the d-file
        tracker = BeliefTracker(chess.WHITE, rng=random.Random(0))
        tracker.ply = 59  # Black to move
        tracker.view = observation(before, chess.WHITE)
        tracker.captured = Counter({chess.PAWN: 5, chess.KNIGHT: 2, chess.BISHOP: 2,
                                    chess.ROOK: 2, chess.QUEEN: 1})
        tracker.particles = [wrong]
        tracker.observe(observation(truth, chess.WHITE))
        self.assertEqual(tracker.depletions, 1)
        self.assertTrue(tracker.particles)
        self.assertTrue(all(p.ep_square == chess.D6 for p in tracker.particles))
        capture = chess.Move.from_uci('e5d6')
        tracker.record_our_move(capture)
        truth.push(capture)
        tracker.observe(observation(truth, chess.WHITE))
        self.assertEqual(tracker.depletions, 1)

    def test_an_unusable_en_passant_square_does_not_split_a_position(self):
        # After 1. e4, python-chess always records e3, even if Black has no pawn at all that can capture en passant. Before, the same position
        # therefore had two "IDs" and was counted twice among the particles.
        pushed = FowBoard()
        pushed.push(chess.Move.from_uci('e2e4'))
        self.assertEqual(pushed.ep_square, chess.E3)
        plain = pushed.copy(stack=False)
        plain.ep_square = None
        self.assertEqual(board_key(pushed), board_key(plain))
        # When en passant is really possible (a black pawn on d4), the two are different positions
        usable = FowBoard('4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1')
        usable.push(chess.Move.from_uci('e2e4'))
        plain = usable.copy(stack=False)
        plain.ep_square = None
        self.assertNotEqual(board_key(usable), board_key(plain))

    def test_repair_moves_a_piece_in_front_of_our_blocked_pawn(self):
        # The black knight c6-e5 blocks our e4 pawn (e5 becomes '?': a black piece must be there). The particles are cleared just then,
        # so we can only repair from the old particles. Their hidden black pieces are all still in the fog, so no "extra" piece is left to put on e5;
        # before, the repair gave up here and switched to a fully random rebuild, throwing away all the old particles knew about the fog.
        # Now it moves a piece that can reach e5 in one move (here the knight on c6) over there.
        moves = 'e2e4 b8c6 a2a3 c6e5'.split()
        tracker, _, inside = play(moves, chess.WHITE, wipe_before=len(moves))
        self.assertEqual((tracker.depletions, tracker.repairs, tracker.regenerations), (1, 1, 0))
        self.assertTrue(inside[-1])

    # ---------- Problems found in the third review round ----------

    def test_a_board_that_will_be_thrown_away_does_not_count_as_found(self):
        # The 50-move count is already 99: any quiet move by the opponent makes it 100, and such boards are thrown away in the end.
        # Before, they also counted as "found": it stopped as soon as time was up, and the true board (the pawn moved, counter reset to 0) had not been expanded yet.
        def make(knight, pawn):
            board = FowBoard(None)
            board.set_piece_at(chess.A1, chess.Piece(chess.KING, chess.WHITE))
            board.set_piece_at(chess.H8, chess.Piece(chess.KING, chess.BLACK))
            board.set_piece_at(pawn, chess.Piece(chess.PAWN, chess.BLACK))
            board.set_piece_at(knight, chess.Piece(chess.KNIGHT, chess.BLACK))
            board.turn, board.halfmove_clock, board.fullmove_number = chess.BLACK, 99, 120
            return board

        # 8 "decoys": the b3 pawn cannot move (on b2 the white king would see it), so only quiet moves that make the counter 100 are left
        decoys = [make(square, chess.B3) for square in (chess.D4, chess.D5, chess.E4, chess.E5, chess.F4,
                                                        chess.F5, chess.C5, chess.C6)]
        parent = make(chess.E3, chess.G6)
        truth = parent.copy(stack=False)
        truth.push(chess.Move.from_uci('g6g5'))
        tracker = BeliefTracker(chess.WHITE, rng=random.Random(0))
        now = time.monotonic()
        found = tracker._after_opponent_move(decoys + [parent], ViewMasks(observation(truth, chess.WHITE)),
                                             deadline=now - 0.001, hard_deadline=now + 10)
        self.assertTrue(any(board_key(b) == board_key(truth) for b in found))

    def test_repair_keeps_the_piece_already_blocking_our_pawn(self):
        # In the old particle, the black knight on e5 already blocks our e4 pawn; the black knight on g4 just jumped to f5 (now visible).
        # Before, the repair chose at random which knight to keep: if it kept the g4 one, e5 became empty, so it had to move some piece there (often a pawn).
        template = FowBoard('7k/pp6/8/4n3/4P1n1/8/8/6K1 b - - 0 40')
        truth = FowBoard('7k/pp6/8/4nn2/4P3/8/8/6K1 w - - 0 41')
        black_knight = chess.Piece(chess.KNIGHT, chess.BLACK)
        for seed in range(20):
            tracker = BeliefTracker(chess.WHITE, rng=random.Random(seed))
            tracker.ply = 81  # Black to move
            tracker.view = observation(template, chess.WHITE)
            tracker.captured = Counter({chess.PAWN: 6, chess.BISHOP: 2, chess.ROOK: 2, chess.QUEEN: 1})
            tracker.templates = [template]  # the particles were cleared, so we can only repair from this one
            tracker.observe(observation(truth, chess.WHITE))
            self.assertEqual(tracker.repairs, 1)
            self.assertTrue(all(p.piece_at(chess.E5) == black_knight for p in tracker.particles), seed)
            self.assertTrue(any(board_key(p) == board_key(truth) for p in tracker.particles), seed)

    def test_rescue_steps_shrink_when_the_clock_is_low(self):
        # With only a few seconds left on the clock, one update has a budget of only 0.1 s, so the rescue steps cannot still use 0.25 s each.
        self.assertEqual(rescue_slice(None), 0.25)
        self.assertEqual(rescue_slice(2.0), 0.25)
        self.assertEqual(rescue_slice(0.1), 0.1)
        self.assertEqual(rescue_slice(0.0), 0.03)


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
