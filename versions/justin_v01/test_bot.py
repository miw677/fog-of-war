"""Tests for safe_v1: in a few key positions, the bot must make the "obviously right" choice.

Run on the workstation (in the ~/FogOfWar/bots/safe_v1 folder; on the laptop it is /mnt/d/FogOfWar/bots/safe_v1 inside WSL):
    ~/.venvs/fow/bin/python -m unittest test_bot -v

Positions are written in FEN (a standard text format for describing a board); the tests use the referee's observation()
to work out automatically what the bot can see at that moment, so the bot only gets the information it "can see".
"""
import random
import subprocess
import sys
import unittest
from pathlib import Path

import chess

import bot
from referee import FowBoard, observation
from uniform_random import ObservationTracker, candidates

HERE = Path(__file__).resolve().parent


def decide(fen, seed=0, my_moves=5):
    """Give the position to the bot and return the move it picks (it gets only the view its side can see)."""
    board = FowBoard(fen)
    tracker = ObservationTracker(board.turn, int(board.clean_castling_rights()))
    tracker.observe(observation(board, board.turn))
    move, _ = bot.choose_move(tracker, random.Random(seed), my_moves)
    return move.uci()


class SafeBotTests(unittest.TestCase):
    def test_takes_the_free_rook_instead_of_walking_into_it(self):
        # Ply 44 of that local game of ours: White can see only the black rook on d3.
        # Back then the random bot moved its king to f3 and walked into death; the safe bot should take the rook with a pawn.
        fen = 'r3k1n1/ppp2pb1/3p2p1/8/n3bp2/3r4/4PK2/8 w - - 0 1'
        for seed in range(10):
            self.assertEqual(decide(fen, seed), 'e2d3')

    def test_answers_a_visible_attack_on_the_king(self):
        # The black rook on e5 is attacking the white king on e1 along the e-file; the white rook on h5 can see it and can also capture it.
        self.assertEqual(decide('k7/8/8/4r2R/8/8/8/4K3 w - - 0 1'), 'h5e5')

    def test_never_leaves_the_king_on_a_visible_attack_line(self):
        # In the same position, whatever the random seed, the king must never be left on the e-file waiting to die.
        for seed in range(20):
            move = decide('k7/8/8/4r2R/8/8/8/4K3 w - - 0 1', seed)
            self.assertTrue(move == 'h5e5' or move.startswith('e1') and move[2] != 'e')

    def test_promotes_to_a_queen(self):
        self.assertEqual(decide('7k/1P6/8/8/8/8/8/K7 w - - 0 1'), 'b7b8q')

    def test_rescues_an_attacked_queen(self):
        # The white queen on d4 is attacked by the visible black pawn on e5; the queen must leave d4 (taking the pawn or retreating are both fine).
        for seed in range(10):
            self.assertTrue(decide('4k3/8/8/4p3/3Q4/8/8/4K3 w - - 0 1', seed).startswith('d4'))

    def test_does_not_grab_a_pawn_that_the_fog_may_protect(self):
        # The black pawn on d5 is in fact protected by the black pawn on e6, but e6 is in White's fog, so White cannot see it.
        # If the queen takes the pawn, a hidden pawn may take it back (a loss of 8 points), so the "maybe a pawn in the fog" rule does not let it capture.
        for seed in range(10):
            self.assertNotEqual(decide('4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1', seed), 'd2d5')

    def test_pawn_still_takes_when_it_risks_nothing(self):
        # Same position, but now the white pawn on c4 takes on d5: a pawn is worth only 1 point, so even if it is taken back we lose nothing; it should capture.
        self.assertEqual(decide('4k3/8/4p3/3p4/2P5/8/8/4K3 w - - 0 1'), 'c4d5')

    def test_fog_exposure_counts_lines_into_the_fog(self):
        # At the start, the white king is blocked in on all sides by its own pieces: not exposed.
        board = FowBoard()
        view = observation(board, chess.WHITE)
        visible = candidates(view, chess.WHITE, int(board.clean_castling_rights()))[0]
        self.assertEqual(bot.fog_exposure(visible, view, chess.WHITE), (0, 0))
        # After 1.d4 e5, the king's diagonal e1-d2-c3 is empty all the way to the unseen b4: 1 exposed line.
        board.push_uci('d2d4')
        board.push_uci('e7e5')
        view = observation(board, chess.WHITE)
        visible = candidates(view, chess.WHITE, int(board.clean_castling_rights()))[0]
        self.assertEqual(bot.fog_exposure(visible, view, chess.WHITE), (1, 0))

    def test_first_move_comes_from_the_opening_book(self):
        white = decide(chess.STARTING_FEN, my_moves=0)
        self.assertIn(white, {'d2d4', 'c2c4'})
        board = FowBoard()
        board.push_uci('e2e4')
        black = decide(board.fen(), my_moves=0)
        self.assertIn(black, {'b8c6', 'c7c6', 'e7e6', 'g8f6'})

    def test_protocol_prints_only_ready_and_moves(self):
        # Really start bot.py, feed it protocol input, and check that stdout contains only ready and move.
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[1], r'^move [a-h][1-8][a-h][1-8][qrbn]?$')


if __name__ == '__main__':
    unittest.main()
