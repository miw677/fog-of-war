"""safe_v17 tests: the hidden-check bonus term (hc_bonus, task 4.24).

1. ShareTests: tools/decision_bench.hidden_share on hand positions: a quiet rook move that checks
   from a square no enemy piece attacks counts; the same check seen by an enemy knight, a capture
   that checks, and a world where our king can then be taken do not; no sample or an early return
   gives 0.
   FixtureTests (Codex 424a): the same through bot.score_move from a real observation, each also
   replayed with the bench (score_move_early, hidden_share with collect's capture test): an en
   passant capture that discovers a hidden check gets nothing; castling and a quiet promotion that
   give a hidden check get the bonus (an under-promotion that does not check gets nothing); a move
   that shows our king attacked on the visible board, and a move after which our king can be taken
   in every sampled world, return the constant; mixed survival gets exactly W x 1/2.
2. ScoreTests: hc_bonus=0 gives exactly safe_v16's score_move (also with hc_threat on); hc_bonus=w
   adds w x (share of the sampled worlds where the quiet move gives a hidden check, our king
   surviving) as the very last term, bit-identical to the decision bench's replay (stored rule + W x
   hcs, select's HCB variants), nothing to captures and to the early 'unsafe_king' returns; with
   hc_threat on too, the bonus is added after the threat term (rule with threat + W x hcs).
3. PlayTests: with hc_bonus=4 it plays pseudo-legal moves without a fallback note; the process
   prints only ready/move and the weights line ends with hc_threat and hc_bonus; every file other
   than bot.py and the tests is byte-identical to safe_v16's.
"""
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
from pimc import hidden_check
from referee import FowBoard, observation
from test_v16 import belief_positions, self_play

HERE = Path(__file__).resolve().parent
SAFE_V16 = HERE.parent / 'safe_v16'
sys.path.insert(0, str(HERE.parent.parent / 'tools'))
import decision_bench  # noqa: E402


def load_v16_bot():
    """bots/safe_v16/bot.py as a separate module (its other modules are byte-identical to ours)."""
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location('_task424_safe_v16_bot', SAFE_V16 / 'bot.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = old


V16 = load_v16_bot()


def share(move, side, sample, quiet=True):
    return decision_bench.hidden_share(hidden_check, move, side, sample, False, quiet)


class ShareTests(unittest.TestCase):
    def test_quiet_hidden_check_counts(self):
        # Black king g8 behind its pawns: Ra1-a8 checks along the 8th rank and no black piece
        # attacks a8.
        board = FowBoard('6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1')
        move = chess.Move.from_uci('a1a8')
        self.assertEqual(share(move, chess.WHITE, [board.copy(), board.copy()]), 1.0)

    def test_seen_check_does_not_count(self):
        # A black knight on b6 attacks a8: Black sees the checking rook.
        board = FowBoard('6k1/5ppp/1n6/8/8/8/8/R5K1 w - - 0 1')
        move = chess.Move.from_uci('a1a8')
        self.assertEqual(share(move, chess.WHITE, [board]), 0.0)

    def test_capture_does_not_count(self):
        # Rxa8+ takes a bishop: a capture is never rewarded (the opponent sees its piece vanish).
        board = FowBoard('b5k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1')
        move = chess.Move.from_uci('a1a8')
        self.assertTrue(board.is_capture(move))
        self.assertEqual(share(move, chess.WHITE, [board], quiet=False), 0.0)

    def test_world_where_our_king_dies_does_not_count(self):
        # Same check; in the second world a black rook on e1 already attacks our king on g1, so
        # after Ra1-a8 our king can be taken: that world is dead, not a hidden check (share 1/2).
        good = FowBoard('6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1')
        bad = FowBoard('6k1/5ppp/8/8/8/8/8/R3r1K1 w - - 0 1')
        move = chess.Move.from_uci('a1a8')
        child = bad.copy(stack=False)
        child.push(move)
        self.assertTrue(child.is_attacked_by(chess.BLACK, child.king(chess.WHITE)))
        self.assertEqual(share(move, chess.WHITE, [good, bad]), 0.5)

    def test_no_sample_or_early_return(self):
        board = FowBoard('6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1')
        move = chess.Move.from_uci('a1a8')
        self.assertEqual(decision_bench.hidden_share(hidden_check, move, chess.WHITE, [], False, True), 0.0)
        self.assertEqual(decision_bench.hidden_share(hidden_check, move, chess.WHITE, [board], True, True), 0.0)


def fixture(fen, before=None, side=chess.WHITE):
    """(true board, tracker, visible board, candidate moves) from a real observation; `before` =
    (fen, uci): observe that position first, then play the move (en passant needs the history)."""
    tracker = bot.ObservationTracker(side)
    if before is not None:
        board = FowBoard(before[0])
        tracker.observe(observation(board, side))
        board.push(chess.Move.from_uci(before[1]))
    else:
        board = FowBoard(fen)
    tracker.observe(observation(board, side))
    visible, moves = bot.candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)
    return board, tracker, visible, moves


class FixtureTests(unittest.TestCase):
    """Codex 424a: special moves and early returns through bot.score_move and the bench replay."""

    def check(self, fen, uci, expected_share, before=None, worlds=None, constant=False):
        board, tracker, visible, moves = fixture(fen, before)
        move = chess.Move.from_uci(uci)
        self.assertIn(move, moves)
        sample = worlds if worlds is not None else [board.copy(stack=False) for _ in range(4)]
        with patch.dict(bot.WEIGHTS, {'hc_bonus': 0.0}):
            off = bot.score_move(visible, move, chess.WHITE, tracker.current, sample, True)
        with patch.dict(bot.WEIGHTS, {'hc_bonus': 2.5}):
            on = bot.score_move(visible, move, chess.WHITE, tracker.current, sample, True)
        with patch.dict(bot.WEIGHTS, {'hc_bonus': 2.0}):
            on2 = bot.score_move(visible, move, chess.WHITE, tracker.current, sample, True)
        early = decision_bench.score_move_early(visible, move, chess.WHITE, sample)
        self.assertEqual(early, constant)
        if constant:
            self.assertEqual(off, bot.WEIGHTS['unsafe_king'])
        target = visible.piece_at(move.to_square)  # collect's capture test
        if visible.is_en_passant(move):
            target = chess.Piece(chess.PAWN, chess.BLACK)
        hcs = decision_bench.hidden_share(hidden_check, move, chess.WHITE, sample, early, target is None)
        self.assertEqual(hcs, expected_share)
        self.assertEqual(on, off + 2.5 * expected_share if expected_share else off)
        # the bench replay of the stored rule (hc_bonus 0) with select's hcb_2 variant
        self.assertEqual(on2, off + decision_bench.VARIANTS['hcb_2']({}, {'hcs': hcs}) if hcs else off)
        return board, visible, move

    def test_en_passant_discovered_hidden_check_gets_nothing(self):
        # Black just played d7-d5; e5xd6 e.p. opens the e-file: Re1 checks e8 unseen, but it captures.
        board, visible, move = self.check(None, 'e5d6', 0.0, before=('4k3/3p4/8/4P3/8/8/8/4R1K1 b - - 0 1', 'd7d5'))
        self.assertTrue(visible.is_en_passant(move))
        after = board.copy(stack=False)
        after.push(move)
        self.assertTrue(hidden_check(after, chess.WHITE))  # it IS a hidden check, and still no bonus

    def test_castling_hidden_check(self):
        # O-O puts the rook on f1, checking the king on f8 along the empty f-file, unseen.
        self.check('5k2/8/8/8/8/8/8/4K2R w K - 0 1', 'e1g1', 1.0)

    def test_quiet_promotion_hidden_check(self):
        self.check('7k/1P6/8/8/8/8/8/K7 w - - 0 1', 'b7b8q', 1.0)
        self.check('7k/1P6/8/8/8/8/8/K7 w - - 0 1', 'b7b8n', 0.0)  # no check

    def test_visible_danger_returns_the_constant(self):
        # Ne2-c3 checks b5 unseen, but uncovers our king to the rook on e4 (seen through Bf3).
        self.check('8/8/8/1k6/4r3/5B2/4N3/4K3 w - - 0 1', 'e2c3', 0.0, constant=True)

    def test_dead_in_every_world_returns_the_constant(self):
        # Ra1-a8 checks unseen, but a black bishop on c5 (not visible) attacks our king on g1.
        bad = FowBoard('6k1/5ppp/8/2b5/8/8/8/R5K1 w - - 0 1')
        self.check('6k1/5ppp/8/2b5/8/8/8/R5K1 w - - 0 1', 'a1a8', 0.0,
                   worlds=[bad.copy(stack=False) for _ in range(4)], constant=True)

    def test_mixed_survival_gets_half(self):
        good = FowBoard('6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1')
        bad = FowBoard('6k1/5ppp/8/2b5/8/8/8/R5K1 w - - 0 1')
        self.assertEqual(observation(good, chess.WHITE), observation(bad, chess.WHITE))
        worlds = [good.copy(stack=False), good.copy(stack=False), bad.copy(stack=False), bad.copy(stack=False)]
        self.check('6k1/5ppp/8/2b5/8/8/8/R5K1 w - - 0 1', 'a1a8', 0.5, worlds=worlds)


class ScoreTests(unittest.TestCase):
    def test_default_is_off(self):
        self.assertEqual(bot.WEIGHTS['hc_bonus'], 0.0)
        self.assertEqual(bot.WEIGHTS['hc_threat'], 0.0)

    def test_off_equals_safe_v16(self):
        checked = 0
        for seed in (1, 2, 3):
            for visible, moves, view, sample, side in belief_positions(seed):
                for move in moves:
                    for threat in (0.0, 0.7):
                        with patch.dict(bot.WEIGHTS, {'hc_threat': threat}), \
                                patch.dict(V16.WEIGHTS, {'hc_threat': threat}):
                            ours = bot.score_move(visible, move, side, view, sample, True)
                            theirs = V16.score_move(visible, move, side, view, sample, True)
                        self.assertEqual(ours, theirs)
                        checked += 1
        self.assertGreater(checked, 300)

    def test_term_is_weight_times_share(self):
        """on == off + 2.5 x (hidden / n) exactly, counted only in worlds where our king survives and
        only for quiet moves; covers early returns, captures and mixed survival."""
        changed = early = mixed = captures = 0
        for seed in (5, 6, 7, 8, 9, 10, 11, 12):
            for visible, moves, view, sample, side in belief_positions(seed, plies=60):
                for move in moves:
                    off = bot.score_move(visible, move, side, view, sample, True)
                    with patch.dict(bot.WEIGHTS, {'hc_bonus': 2.5}):
                        on = bot.score_move(visible, move, side, view, sample, True)
                    if off == bot.WEIGHTS['unsafe_king']:
                        self.assertEqual(on, off)
                        early += 1
                        continue
                    quiet = visible.piece_at(move.to_square) is None and not visible.is_en_passant(move)
                    hits = dead = 0
                    for particle in sample:
                        child = particle.copy(stack=False)
                        child.push(move)
                        king = child.king(side)
                        if king is None or child.is_attacked_by(not side, king):
                            dead += 1
                            continue
                        hits += hidden_check(child, side)
                    if not quiet:
                        self.assertEqual(on, off)
                        captures += hits > 0  # a capture that checks unseen: still no bonus
                        continue
                    self.assertEqual(on, off + 2.5 * (hits / len(sample)) if hits else off)
                    changed += on != off
                    mixed += 0 < dead < len(sample) and hits > 0
        self.assertGreater(changed, 0)
        self.assertGreater(early, 0)
        self.assertGreater(mixed, 0)  # 24 with these seeds (Codex 424a: required, not just printed)
        self.assertGreater(captures, 0)  # 61: captures that check unseen, all without the bonus

    def test_bench_replay_is_bot_exact(self):
        """tools/decision_bench: the stored rule (hc_bonus 0) + W x hidden_share equals score_move
        with hc_bonus W exactly, which is what select's HCB variants replay; with hc_threat on, the
        stored rule includes the threat term and the bonus still adds on top exactly."""
        checked = shares = 0
        for seed in (21, 22, 23, 24, 25, 26):
            for visible, moves, view, sample, side in belief_positions(seed, plies=60):
                for move in moves:
                    target = visible.piece_at(move.to_square)
                    if visible.is_en_passant(move):
                        target = chess.Piece(chess.PAWN, not side)
                    early = decision_bench.score_move_early(visible, move, side, sample)
                    hcs = decision_bench.hidden_share(hidden_check, move, side, sample, early, target is None)
                    for threat in (0.0, 0.5):
                        with patch.dict(bot.WEIGHTS, {'hc_threat': threat}):
                            off = bot.score_move(visible, move, side, view, sample, True)
                            with patch.dict(bot.WEIGHTS, {'hc_bonus': 2.0}):
                                on = bot.score_move(visible, move, side, view, sample, True)
                        replay = off + decision_bench.VARIANTS['hcb_2']({}, {'hcs': hcs})
                        self.assertEqual(on, replay if hcs else off)
                        checked += 1
                    shares += hcs > 0
        self.assertGreater(checked, 600)
        self.assertGreater(shares, 0)

    def test_select_refuses_points_without_share(self):
        """HCB variants need 'hcs' on every move and a collecting bot with hc_bonus 0."""
        import argparse
        import json
        import tempfile
        point = {'game': 'g', 'side': 'white', 'ply': 1, 'kinds': ['control'], 'seed0': 'e2e4',
                 'fen': chess.STARTING_FEN, 'terms': {}, 'weights': dict(decision_bench.DEFAULT_SELECTION),
                 'moves': [{'uci': 'e2e4', 'rule': 0.0, 'risk': 0.0, 'kcs': False, 'mean': 0.0, 'min': 0.0,
                            'repeat_p': 0.0, 'lead': 0, 'piece': 'p', 'target': None}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'p.jsonl'
            path.write_text(json.dumps(point) + '\n')
            args = argparse.Namespace(files=[str(path)], kinds='', variants='hcb_2', seeds=2,
                                      allow_mismatch=True, control_weight=10.0, show_points=False,
                                      miss='0.25')
            with self.assertRaises(SystemExit) as caught:
                decision_bench.select(args)
            self.assertIn('HCB variants need', str(caught.exception))


class PlayTests(unittest.TestCase):
    LIMITS = dict(pimc_worlds=8, pimc_depth=2, deterministic=1, workers=0)

    def test_on_plays_legal_moves(self):
        """hc_bonus=4: pseudo-legal moves (self_play checks them on the true board), no fallback,
        and the flag is live: at least one game differs from hc_bonus 0. (Seed 61 was dropped: that
        game ends after 9 moves with or without the bonus.)"""
        searched = differ = 0
        for side, seed in ((chess.WHITE, 63), (chess.BLACK, 64)):
            moves, notes = self_play(bot, seed, side, dict(self.LIMITS, hc_bonus=4.0))
            plain, _ = self_play(bot, seed, side, dict(self.LIMITS, hc_bonus=0.0))
            self.assertGreater(len(moves), 10)
            for note in notes:
                self.assertNotIn('fallback', note)
            searched += sum('PIMC=' in note for note in notes)
            differ += moves != plain
        self.assertGreater(searched, 10)
        self.assertGreater(differ, 0)

    def test_protocol_and_weights_line(self):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1', '--set', 'hc_bonus=2'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[1], r'^move [a-h][1-8][a-h][1-8][qrbn]?$')
        self.assertIn('fog_miss_them_capture=0.06 workers=2 hc_threat=0 hc_bonus=2', result.stderr)
        self.assertIn('[safe_v17] worker pool: 2 processes', result.stderr)

    def test_files_other_than_bot_are_identical_to_safe_v16(self):
        for path in sorted(HERE.glob('*.py')) + [HERE / 'run.sh']:
            if path.name == 'bot.py' or path.name.startswith('test_'):
                continue
            self.assertEqual(path.read_bytes(), (SAFE_V16 / path.name).read_bytes(), path.name)


if __name__ == '__main__':
    unittest.main()
