"""safe_v16 tests: the hidden-check threat term (hc_threat, task 4.21).

1. ThreatFunctionTests: hidden_threat against a brute-force reference (null move, every quiet
   pseudo-legal move, pimc.hidden_check) on random positions: never True without a real hidden
   check; every miss is a documented one (the king already in check, a discovered check by
   another piece, castling or a promotion); the board is unchanged afterwards. Hand positions: a rook that can reach a hidden
   checking square, and the same square seen by an enemy knight; a capture is not a threat; a
   check that already exists (visible or hidden) is not a threat (review 421); a pawn check is
   never hidden; a knight check square seen by a bishop; the enemy pawn masks on the a-file.
2. ScoreTests: hc_threat=0 gives exactly safe_v13's score_move on positions from real beliefs;
   hc_threat=w adds w x (share of the sampled worlds with a threat) as the last term, bit-identical
   to the decision bench's replay, counted only in worlds where our king survives, and nothing to
   the early 'unsafe_king' returns (both cases and mixed survival must occur in the test data);
   tools/decision_bench's score_move_early and threat_share reproduce it exactly (HCT replay).
3. PlayTests: with hc_threat=0, deterministic self-play chooses exactly safe_v13's moves; with
   hc_threat=1 it plays pseudo-legal moves (checked on the true board) without a fallback note; the process prints only ready/move
   and the weights line ends with hc_threat.
"""
import importlib.util
import random
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
from pimc import hidden_check
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
SAFE_V13 = HERE.parent / 'safe_v13'
sys.path.insert(0, str(HERE.parent.parent / 'tools'))
import decision_bench  # noqa: E402
STARTS = (None,
          'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1',
          'rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1',
          'r1b1k2r/1P3P2/8/3pP3/8/8/1p4p1/R3K2R w KQkq d6 0 1')


def load_v13_bot():
    """bots/safe_v13/bot.py as a separate module. Every other module of safe_v16 is byte-identical
    to safe_v13's (test_files_other_than_bot_are_identical), so the shared imports are the same."""
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location('_task421_safe_v13_bot', SAFE_V13 / 'bot.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = old


V13 = load_v13_bot()


def reference(board, side):
    """Every quiet move of `side` (after skipping the enemy's turn) that gives a hidden check."""
    hits = []
    board.push(chess.Move.null())
    try:
        for move in list(board.generate_pseudo_legal_moves()):
            if board.is_capture(move):
                continue
            board.push(move)
            try:
                if hidden_check(board, side):
                    hits.append(move)
            finally:
                board.pop()
    finally:
        board.pop()
    return hits


def documented_miss(board, move, side):
    """A reference hit that hidden_threat skips on purpose: the king is already in check (that check
    is scored elsewhere), castling, a promotion, or a discovered check by another piece."""
    king = board.king(not side)
    if king is not None and board.attackers_mask(side, king):
        return True
    if board.is_castling(move) or move.promotion:
        return True
    after = board.copy(stack=False)
    after.push(chess.Move.null())
    after.push(move)
    king = after.king(not side)
    return not after.attackers_mask(side, king) & chess.BB_SQUARES[move.to_square]  # discovered


def random_boards(games, seed, max_plies=100):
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
            checks = [m for m in moves if board.gives_check(m)]
            board.push(rng.choice(checks) if checks and rng.random() < 0.3 else rng.choice(moves))


class ThreatFunctionTests(unittest.TestCase):
    def test_against_brute_force(self):
        found = missed = existing = 0
        for board in random_boards(60, 11):
            side = not board.turn  # the side that just moved
            if board.move_stack == [] and random.Random(len(board.fen())).random() < 0.5:
                board.push(chess.Move.null())  # some boards with a history, as score_move's children
                board.push(chess.Move.null())
            before = (board.fen(), list(board.move_stack), board.ep_square, board.castling_rights,
                      board.halfmove_clock)
            fast = bot.hidden_threat(board, side)
            self.assertEqual((board.fen(), list(board.move_stack), board.ep_square, board.castling_rights,
                              board.halfmove_clock), before)
            hits = reference(board, side)
            if fast:
                self.assertTrue(hits, board.fen())
                found += 1
            elif hits:
                self.assertTrue(all(documented_miss(board, m, side) for m in hits), board.fen())
                king = board.king(not side)
                if king is not None and board.attackers_mask(side, king):
                    existing += 1  # already in check: excluded by design
                else:
                    missed += 1  # discovered checks, castling, promotions
        self.assertGreater(found, 100)
        self.assertGreater(existing, 0)
        self.assertLess(missed, found / 3)

    def test_rook_reaches_a_hidden_checking_square(self):
        # Black king g8 behind its pawns; Ra1-a8 checks along the empty 8th rank and no black
        # piece attacks a8.
        board = FowBoard('6k1/5ppp/8/8/8/8/8/R5K1 b - - 0 1')
        self.assertTrue(bot.hidden_threat(board, chess.WHITE))
        # A black knight on b6 attacks a8: that check would be seen (and the rook taken).
        board = FowBoard('6k1/5ppp/1n6/8/8/8/8/R5K1 b - - 0 1')
        self.assertEqual(reference(board, chess.WHITE), [])
        self.assertFalse(bot.hidden_threat(board, chess.WHITE))

    def test_capture_is_not_a_threat(self):
        # The only checking square a8 holds a black bishop: Rxa8+ is a capture.
        board = FowBoard('b5k1/5ppp/8/8/8/8/8/R5K1 b - - 0 1')
        self.assertEqual(reference(board, chess.WHITE), [])
        self.assertFalse(bot.hidden_threat(board, chess.WHITE))

    def test_existing_check_is_not_a_threat(self):
        # Review 421: the rook on e7 already checks (the king sees it, so Black will answer); its
        # steps back along the e-file would give hidden checks, but they are not a threat.
        board = FowBoard('4k3/4R3/3P4/8/8/8/8/4K3 b - - 0 1')
        self.assertEqual({m.uci() for m in reference(board, chess.WHITE)},
                         {'e7e6', 'e7e5', 'e7e4', 'e7e3', 'e7e2'})
        self.assertFalse(bot.hidden_threat(board, chess.WHITE))
        # A hidden knight check that already exists (scored by the 'check' term and the search).
        board = FowBoard('7k/5N2/8/8/8/8/8/6K1 b - - 0 1')
        self.assertTrue(reference(board, chess.WHITE))
        self.assertFalse(bot.hidden_threat(board, chess.WHITE))
        # A rook that does not check yet: Ra7-a8 would check along the 8th rank from a8, which no
        # black piece attacks (Ra7-e7 would be seen by the king): a real threat.
        board = FowBoard('4k3/R7/8/8/8/8/8/4K3 b - - 0 1')
        self.assertIn('a7a8', {m.uci() for m in reference(board, chess.WHITE)})
        self.assertTrue(bot.hidden_threat(board, chess.WHITE))

    def test_pawn_check_is_never_hidden(self):
        # b6-b7 checks the king on c8, but from a square next to it: the king sees the pawn.
        board = FowBoard('2k5/8/1P6/4P3/8/8/8/6K1 b - - 0 1')
        self.assertEqual(reference(board, chess.WHITE), [])
        self.assertFalse(bot.hidden_threat(board, chess.WHITE))

    def test_knight_check_square_seen_by_a_bishop(self):
        # Ng5-f7 checks the king on h8 from a square the king does not touch: hidden. With a black
        # bishop on g8 (it attacks f7) the same check is seen.
        board = FowBoard('7k/8/8/6N1/8/8/8/6K1 b - - 0 1')
        self.assertEqual({m.uci() for m in reference(board, chess.WHITE)}, {'g5f7'})
        self.assertTrue(bot.hidden_threat(board, chess.WHITE))
        board = FowBoard('6bk/8/8/6N1/8/8/8/6K1 b - - 0 1')
        self.assertEqual(reference(board, chess.WHITE), [])
        self.assertFalse(bot.hidden_threat(board, chess.WHITE))

    def test_pawn_attack_masks_on_the_edge_files(self):
        # Review 421: the only hidden check is Nf1-h2+; an enemy a-pawn must not be taken to cover
        # h2 (a wrong file mask in the 'seen' filter would wrap a2/a4 around to h2), one per colour.
        for fen, side in (('k7/8/8/8/6K1/8/P2P4/5n2 w - - 0 1', chess.BLACK),
                          ('4K3/8/8/8/p2p2k1/8/8/5N2 b - - 0 1', chess.WHITE)):
            board = FowBoard(fen)
            self.assertEqual([m.uci() for m in reference(board, side)], ['f1h2'], fen)
            self.assertTrue(bot.hidden_threat(board, side), fen)

    def test_no_enemy_king(self):
        board = FowBoard('8/8/8/8/8/8/8/R5K1 b - - 0 1')
        self.assertFalse(bot.hidden_threat(board, chess.WHITE))


def belief_positions(seed, plies=40):
    """(board, view, sample, side) from a short game with a real belief (random opponent)."""
    rng = random.Random(seed)
    side = chess.WHITE if seed % 2 else chess.BLACK
    board = FowBoard()
    tracker = bot.ObservationTracker(side)
    belief = bot.BeliefTracker(side, max_particles=40, rng=random.Random(seed))
    failures = 0
    out = []
    for _ in range(plies):
        if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
            break
        view = observation(board, side)
        tracker.observe(view)
        _, failures = bot.update_belief(belief, view, 180.0, failures)
        moves = list(board.generate_pseudo_legal_moves())
        if not moves:
            break
        if board.turn == side and belief.particles:
            visible, ours = bot.candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)
            out.append((visible, ours, tracker.current, belief.sample(16), side))
        move = rng.choice(moves)
        if board.turn == side:
            if move not in bot.candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)[1]:
                break
            tracker.record_move(move)
            belief.record_our_move(move)
        board.push(move)
    return out


class ScoreTests(unittest.TestCase):
    def test_off_equals_safe_v13(self):
        checked = 0
        for seed in (1, 2, 3, 4):
            for visible, moves, view, sample, side in belief_positions(seed):
                for move in moves:
                    ours = bot.score_move(visible, move, side, view, sample, True)
                    theirs = V13.score_move(visible, move, side, view, sample, True)
                    self.assertEqual(ours, theirs)
                    checked += 1
        self.assertGreater(checked, 300)

    def test_term_is_weight_times_share(self):
        """on == off + 0.7 x (threats / n) exactly (the decision bench's replay formula), threats
        counted only in worlds where our king survives; covers early returns and mixed survival."""
        changed = early = mixed = 0
        for seed in (5, 6, 7, 8, 9, 10):
            for visible, moves, view, sample, side in belief_positions(seed):
                for move in moves:
                    off = bot.score_move(visible, move, side, view, sample, True)
                    with patch.dict(bot.WEIGHTS, {'hc_threat': 0.7}):
                        on = bot.score_move(visible, move, side, view, sample, True)
                    if off == bot.WEIGHTS['unsafe_king']:
                        self.assertEqual(on, off)
                        early += 1
                        continue
                    hits = dead = 0
                    for particle in sample:
                        child = particle.copy(stack=False)
                        child.push(move)
                        king = child.king(side)
                        if king is None or child.is_attacked_by(not side, king):
                            dead += 1
                            continue
                        hits += bot.hidden_threat(child, side)
                    self.assertEqual(on, off + 0.7 * (hits / len(sample)) if hits else off)
                    changed += on != off
                    mixed += 0 < dead < len(sample) and hits > 0
        self.assertGreater(changed, 0)
        self.assertGreater(early, 0)
        self.assertGreater(mixed, 0)

    def test_bench_replay_is_bot_exact(self):
        """tools/decision_bench: score_move_early is score_move's constant return, and the stored
        rule (hc_threat 0) + W x threat_share equals score_move with hc_threat W exactly, which is
        what select's HCT variants replay (review 421)."""
        checked = shares = 0
        for seed in (21, 22, 23, 24):
            for visible, moves, view, sample, side in belief_positions(seed):
                for move in moves:
                    off = bot.score_move(visible, move, side, view, sample, True)
                    with patch.dict(bot.WEIGHTS, {'hc_threat': 0.5}):
                        on = bot.score_move(visible, move, side, view, sample, True)
                    early = decision_bench.score_move_early(visible, move, side, sample)
                    self.assertEqual(early, off == bot.WEIGHTS['unsafe_king'])
                    share = decision_bench.threat_share(bot.hidden_threat, move, side, sample, early)
                    replay = off + decision_bench.VARIANTS['hct_0.5']({}, {'hct': share})
                    self.assertEqual(on, replay if share else off)
                    checked += 1
                    shares += share > 0
        self.assertGreater(checked, 300)
        self.assertGreater(shares, 0)

    def test_files_other_than_bot_are_identical(self):
        for path in sorted(HERE.glob('*.py')) + [HERE / 'run.sh']:
            if path.name == 'bot.py' or path.name.startswith('test_'):
                continue
            self.assertEqual(path.read_bytes(), (SAFE_V13 / path.name).read_bytes(), path.name)

    def test_default_is_off(self):
        self.assertEqual(bot.WEIGHTS['hc_threat'], 0.0)


def self_play(module, seed, side, limits, plies=70):
    board = FowBoard()
    tracker = module.ObservationTracker(side)
    belief = module.BeliefTracker(side, max_particles=40, rng=random.Random(seed))
    rng, other = random.Random(seed + 1000), random.Random(seed + 2000)
    failures = my_moves = 0
    chosen, notes = [], []
    with patch.dict(module.WEIGHTS, limits), patch('time.monotonic', return_value=100.0):
        for _ in range(plies):
            if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
            view = observation(board, side)
            tracker.observe(view)
            _, failures = module.update_belief(belief, view, 180.0, failures)
            if board.turn == side:
                move, note = module.choose_move(tracker, belief, rng, my_moves, 180.0)
                if move is None:
                    break
                assert move in board.generate_pseudo_legal_moves(), (move, board.fen())
                chosen.append(move)
                notes.append(note)
                tracker.record_move(move)
                belief.record_our_move(move)
                my_moves += 1
            else:
                moves = list(board.generate_pseudo_legal_moves())
                if not moves:
                    break
                move = other.choice(moves)
            board.push(move)
    return chosen, notes


class PlayTests(unittest.TestCase):
    LIMITS = dict(pimc_worlds=8, pimc_depth=2, deterministic=1, workers=0)

    def test_off_plays_like_safe_v13(self):
        for side, seed in ((chess.WHITE, 41), (chess.BLACK, 42)):
            ours, _ = self_play(bot, seed, side, self.LIMITS)
            theirs, _ = self_play(V13, seed, side, self.LIMITS)
            self.assertEqual(ours, theirs)
            self.assertGreater(len(ours), 10)

    def test_on_plays_legal_moves(self):
        searched = 0
        for side, seed in ((chess.WHITE, 51), (chess.BLACK, 52)):
            moves, notes = self_play(bot, seed, side, dict(self.LIMITS, hc_threat=1.0))
            self.assertGreater(len(moves), 10)
            for note in notes:
                self.assertNotIn('fallback', note)
            searched += sum('PIMC=' in note for note in notes)
        self.assertGreater(searched, 10)

    def test_protocol_and_weights_line(self):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--seed', '1', '--set', 'hc_threat=0.5'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[1], r'^move [a-h][1-8][a-h][1-8][qrbn]?$')
        self.assertIn('fog_miss_them_capture=0.06 workers=2 hc_threat=0.5', result.stderr)
        self.assertIn('[safe_v17] worker pool: 2 processes', result.stderr)


if __name__ == '__main__':
    unittest.main()
