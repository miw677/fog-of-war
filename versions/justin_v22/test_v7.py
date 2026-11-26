"""safe_v7 tests: queen_grab, back_rank and rim_knight (task 4.11).

1. ShuffleTermTests: exact score changes for quiet knight/bishop moves back to the home rank and
   quiet knight moves to the a/h file, with and without belief boards; captures are exempt.
2. QueenGrabTests: the exact penalty formula, the cases that must stay unchanged, worlds where our
   king dies leave the denominator, the no-belief path, an arena position.
3. RandomScoreParityTests: on random positions and samples, v7 with the three flags at 0 equals
   safe_v6's score_move exactly; with the flags on it equals safe_v6 plus the terms computed here.
4. SafeV6ParityTests: with the three flags at 0, self-play equals safe_v6 (moves, notes, RNG).
5. ProtocolTests: stdout is still only ready/move; the startup weights line goes to stderr.
"""
import importlib.util
import random
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

import bot
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
SAFE_V6 = HERE.parent / 'safe_v6'
V6_MODULES = ('referee', 'uniform_random', 'belief', 'pimc', 'anytime', 'leaf', 'repetition',
              'time_manager', 'opponent_model', 'opponent_weights', 'opponent_weights_v4')
OFF = dict(back_rank=0, rim_knight=0, queen_grab=0, grab_rook=0, grab_minor=0)
# These are the safe_v7 tests: the safe_v8 terms (grab_rook, grab_minor) stay off in this module
# (setUpModule); test_v8.py tests them. The protocol test runs bot.py with its real defaults.
V8_TERMS_OFF = patch.dict(bot.WEIGHTS, grab_rook=0, grab_minor=0)


V9_OFF = patch.dict(bot.WEIGHTS, check_world_weight=1.0, nosafe_wide=-1.0, nosafe_soft=0.0, nosafe_kingpen=0.0, repeat_ev=0.0, repeat_reply=0.0,
                        fog_miss_us_capture=-1.0, fog_miss_them=0.2, fog_miss_them_capture=-1.0)


# safe_v20: the positional rule term off for these inherited tests (test_v20.py tests it).
from unittest.mock import patch as _v20_patch  # noqa: E402
V20_OFF = _v20_patch.dict(bot.WEIGHTS, pos_pst=0.0, pos_rights=0.0, pos_queen=0.0, pos_rook=0.0,
                          pos_loose=0.0)  # safe_v21: pos_loose off too


def setUpModule():
    V8_TERMS_OFF.start()
    V9_OFF.start()  # safe_v9: the v9 rules off as well (test_v9.py tests them)
    V20_OFF.start()  # safe_v20: the positional rule term off as well (test_v20.py)


def tearDownModule():
    V20_OFF.stop()
    V9_OFF.stop()
    V8_TERMS_OFF.stop()


def load_safe_v6():
    """bots/safe_v6 as a separate set of modules; ours are restored afterwards."""
    saved = {name: sys.modules.get(name) for name in V6_MODULES}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modules = {}
        for name in (*V6_MODULES, 'bot'):
            alias = '_task411_safe_v6_bot' if name == 'bot' else name
            spec = importlib.util.spec_from_file_location(alias, SAFE_V6 / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[alias] = module
            spec.loader.exec_module(module)
            modules[name] = module
        return types.SimpleNamespace(**modules)
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.modules.pop('_task411_safe_v6_bot', None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


V6 = load_safe_v6()


def delta(fen, uci, worlds=None, **on):
    """score_move with the v7 terms (defaults, or `on`) minus score_move with them off.

    The visible board is `fen`; worlds=None means 'the visible board is the only world';
    worlds=[] is the no-belief path."""
    board = FowBoard(fen)
    side = board.turn
    view = observation(board, side)
    sample = [FowBoard(fen)] if worlds is None else [FowBoard(f) for f in worlds]
    move = chess.Move.from_uci(uci)
    if not board.is_pseudo_legal(move):
        raise AssertionError(f'{uci} is not pseudo-legal in {fen}')
    with patch.dict(bot.WEIGHTS, OFF):
        base = bot.score_move(board, move, side, view, sample)
    with patch.dict(bot.WEIGHTS, on):
        new = bot.score_move(board, move, side, view, sample)
    return new - base


class ShuffleTermTests(unittest.TestCase):
    CASES = [
        # (fen, move, expected change with back_rank 0.25 and rim_knight 0.15)
        ('rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1', 'f3g1', -0.25),
        ('rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1', 'f3h4', -0.15),
        (chess.STARTING_FEN, 'b1a3', -0.15),   # develop +0.1 still paid
        (chess.STARTING_FEN, 'g1f3', 0.0),
        (chess.STARTING_FEN, 'g1h3', -0.15),
        ('rnbqkbnr/pppppppp/8/8/8/3B4/PPPP1PPP/RNBQK1NR w KQkq - 0 1', 'd3f1', -0.25),
        ('rnbqkb1r/pppppppp/5n2/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1', 'f6g8', -0.25),
        ('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1', 'b8a6', -0.15),
        ('4k3/8/8/8/8/8/2N5/4K3 w - - 0 1', 'c2a1', -0.40),               # both terms
        ('rnbqkbnr/pppppppp/8/8/7p/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1', 'f3h4', 0.0),  # capture
        ('4k3/8/8/8/8/8/1r6/N3K3 w - - 0 1', 'a1b3', 0.0),               # off the rim
        ('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQK2R w KQkq - 0 1', 'h1g1', 0.0),  # rook
        ('4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1', 'd2d1', 0.0),                # queen to home rank
        ('8/P6k/8/8/8/8/8/K7 w - - 0 1', 'a7a8n', 0.0),                  # promotion
    ]

    def test_exact_changes_with_and_without_belief(self):
        for fen, uci, expected in self.CASES:
            for worlds in (None, []):
                with self.subTest(fen=fen, move=uci, belief=worlds is None):
                    self.assertAlmostEqual(delta(fen, uci, worlds), expected, places=12)

    def test_weights_scale_the_terms(self):
        fen = 'rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1'
        self.assertAlmostEqual(delta(fen, 'f3g1', back_rank=0.4), -0.4, places=12)
        self.assertAlmostEqual(delta(fen, 'f3h4', rim_knight=0.3), -0.3, places=12)


class QueenGrabTests(unittest.TestCase):
    VIS = '7k/3r4/8/8/8/8/8/3QK3 w - - 0 1'
    WORLDS = ['7k/3r4/5n2/8/8/8/8/3QK3 w - - 0 1',   # Nf6 hits d7: queen hung
              '7k/3r4/1n6/8/8/8/8/3QK3 w - - 0 1',   # Nb6 hits d7: queen hung
              VIS]                                    # undefended rook

    def test_default_weight_is_two(self):
        self.assertEqual(bot.WEIGHTS['queen_grab'], 2.0)

    def test_formula(self):
        # 2 of 3 worlds hung, rook = 5: queen_grab x 2/3 x (9 - 5)
        self.assertAlmostEqual(delta(self.VIS, 'd1d7', self.WORLDS, queen_grab=1), -8 / 3, places=12)
        self.assertAlmostEqual(delta(self.VIS, 'd1d7', self.WORLDS), -16 / 3, places=12)
        self.assertAlmostEqual(delta(self.VIS, 'd1d7', self.WORLDS, queen_grab=0.5), -4 / 3, places=12)

    def test_no_change(self):
        cases = [
            # queen takes queen
            ('7k/3q4/8/8/8/8/8/3QK3 w - - 0 1', 'd1d7',
             ['7k/3q4/5n2/8/8/8/8/3QK3 w - - 0 1', '7k/3q4/1n6/8/8/8/8/3QK3 w - - 0 1']),
            # rook takes rook
            ('7k/3r4/8/8/8/8/8/3RK3 w - - 0 1', 'd1d7',
             ['7k/3r4/5n2/8/8/8/8/3RK3 w - - 0 1', '7k/3r4/1n6/8/8/8/8/3RK3 w - - 0 1']),
            # quiet queen move onto an attacked square
            (self.VIS, 'd1d5', self.WORLDS),
            # only their king attacks d7, and our Rd2 guards it
            ('4k3/3r4/8/8/Q7/8/3R4/4K3 w - - 0 1', 'a4d7', None),
            # the queen takes a pawn that nothing defends
            ('7k/8/8/3p4/8/8/8/3QK3 w - - 0 1', 'd1d5', None),
        ]
        for fen, uci, worlds in cases:
            with self.subTest(fen=fen, move=uci):
                self.assertEqual(delta(fen, uci, worlds), 0.0)

    def test_no_belief_path_is_unchanged(self):
        self.assertEqual(delta(self.VIS, 'd1d7', []), 0.0)

    def test_worlds_where_our_king_dies_leave_the_denominator(self):
        worlds = ['7k/3r4/5n2/8/8/8/8/3QK3 w - - 0 1',   # hung
                  '7k/3r4/8/8/8/8/8/3QK3 w - - 0 1',     # safe
                  '4r2k/3r4/5n2/8/8/8/8/3QK3 w - - 0 1']  # Re8 takes our king: dead
        self.assertAlmostEqual(delta(self.VIS, 'd1d7', worlds, queen_grab=1), -2.0, places=12)
        self.assertAlmostEqual(delta(self.VIS, 'd1d7', worlds), -4.0, places=12)

    def test_cheaper_pieces_cost_more(self):
        # pawn (9 - 1 = 8) vs rook (9 - 5 = 4), same 1 of 2 worlds hung
        pawn = delta('7k/8/8/3p4/8/8/8/3QK3 w - - 0 1', 'd1d5',
                     ['7k/8/4p3/3p4/8/8/8/3QK3 w - - 0 1', '7k/8/8/3p4/8/8/8/3QK3 w - - 0 1'])
        self.assertAlmostEqual(pawn, -2.0 * 0.5 * 8, places=12)

    def test_arena_position_v6_grabs(self):
        """Arena v10 game 8vr6sstu, ply 30: Qxc4 (bishop) with a hidden Rc8 in some worlds."""
        truth = '2rq1rk1/pp3pbp/5np1/8/2bn4/2Q4P/PP1PPPP1/R1B1KB1R w KQ - 0 16'
        without_rook = '3q1rk1/pp3pbp/5np1/8/2bn4/2Q4P/PP1PPPP1/R1B1KB1R w KQ - 0 16'
        worlds = [truth] * 13 + [without_rook] * 35
        self.assertAlmostEqual(delta(truth, 'c3c4', worlds), -2.0 * 13 / 48 * 6, places=12)
        self.assertAlmostEqual(delta(truth, 'c3c4', [without_rook] * 4), 0.0, places=12)



class EdgeCaseTests(unittest.TestCase):
    """Cases named in the Codex review (task 4.11 round 1)."""

    def test_all_worlds_dead_stays_unsafe_king(self):
        vis = QueenGrabTests.VIS
        worlds = ['4r2k/3r4/5n2/8/8/8/8/3QK3 w - - 0 1']   # Re8 takes our king after Qxd7
        self.assertEqual(delta(vis, 'd1d7', worlds), 0.0)
        board = FowBoard(vis)
        score = bot.score_move(board, chess.Move.from_uci('d1d7'), chess.WHITE,
                               observation(board, chess.WHITE), [FowBoard(f) for f in worlds])
        self.assertEqual(score, bot.WEIGHTS['unsafe_king'])

    def test_a_repeated_board_object_counts_every_time(self):
        # weighted beliefs give the same board object several times
        board = FowBoard(QueenGrabTests.VIS)
        view = observation(board, chess.WHITE)
        hung = FowBoard('7k/3r4/5n2/8/8/8/8/3QK3 w - - 0 1')
        safe = FowBoard(QueenGrabTests.VIS)
        move = chess.Move.from_uci('d1d7')
        with patch.dict(bot.WEIGHTS, OFF):
            base = bot.score_move(board, move, chess.WHITE, view, [hung, hung, safe])
        ours = bot.score_move(board, move, chess.WHITE, view, [hung, hung, safe])
        self.assertAlmostEqual(ours - base, -2.0 * 2 / 3 * 4, places=12)
        self.assertEqual(hung.fen(), '7k/3r4/5n2/8/8/8/8/3QK3 w - - 0 1')   # not modified

    def test_en_passant_and_castling_are_unchanged(self):
        self.assertEqual(delta('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', 'e5d6'), 0.0)
        self.assertEqual(delta('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'e1g1'), 0.0)
        self.assertEqual(delta('r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1', 'e8c8'), 0.0)

    def test_capture_promotion_to_knight_on_the_rim_is_unchanged(self):
        self.assertEqual(delta('1r5k/P7/8/8/8/8/8/K7 w - - 0 1', 'a7b8n'), 0.0)
        self.assertEqual(delta('r6k/1P6/8/8/8/8/8/K7 w - - 0 1', 'b7a8n'), 0.0)

def random_cases(count, seed):
    """(board, move, sample) triples from random FoW games, with queen captures and minor moves
    over-represented; samples are the board plus copies with enemy pieces removed."""
    rng = random.Random(seed)
    cases = []
    while len(cases) < count:
        board = FowBoard()
        for _ in range(rng.randrange(4, 90)):
            moves = list(board.generate_pseudo_legal_moves())
            if not moves or board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
            captures = [m for m in moves if board.is_capture(m)]
            board.push(rng.choice(captures) if captures and rng.random() < 0.4 else rng.choice(moves))
        if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
            continue
        side = board.turn
        size = rng.choice((0, 1, 6, 16))
        sample = []
        enemies = [s for s, p in board.piece_map().items()
                   if p.color != side and p.piece_type != chess.KING]
        for _ in range(size):
            world = board.copy(stack=False)
            for square in rng.sample(enemies, min(len(enemies), rng.randrange(3))):
                world.remove_piece_at(square)
            sample.append(world)
        moves = list(board.generate_pseudo_legal_moves())
        rng.shuffle(moves)
        queen = [m for m in moves if board.piece_type_at(m.from_square) == chess.QUEEN]
        queen.sort(key=lambda m: not board.is_capture(m))  # queen captures first
        minor = [m for m in moves if board.piece_type_at(m.from_square) in (chess.KNIGHT, chess.BISHOP)]
        for move in (queen[:4] + minor[:4] + moves[:4]):
            cases.append((board, move, sample))
    return cases[:count]


def expected_terms(board, move, side, sample, v6_score):
    """The v7 terms computed independently of bot.score_move (safe_v6 helpers only)."""
    if v6_score == V6.bot.WEIGHTS['unsafe_king']:
        return 0.0
    moving = board.piece_at(move.from_square)
    captured = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        captured = chess.Piece(chess.PAWN, not side)
    extra = 0.0
    home = 0 if side == chess.WHITE else 7
    if captured is None and not move.promotion:
        if (moving.piece_type in (chess.KNIGHT, chess.BISHOP)
                and chess.square_rank(move.from_square) != home
                and chess.square_rank(move.to_square) == home):
            extra -= bot.WEIGHTS['back_rank']
        if moving.piece_type == chess.KNIGHT and chess.square_file(move.to_square) in (0, 7):
            extra -= bot.WEIGHTS['rim_knight']
    if (sample and moving.piece_type == chess.QUEEN and captured is not None
            and captured.piece_type not in (chess.QUEEN, chess.KING)):
        alive = hung = 0
        for world in sample:
            child = world.copy(stack=False)
            child.push(move)
            king = child.king(side)
            if king is None or child.is_attacked_by(not side, king):
                continue
            alive += 1
            hung += V6.bot.loss_on_square(child, move.to_square, side) > 0
        if alive:
            extra -= bot.WEIGHTS['queen_grab'] * hung / alive * (9 - bot.VALUES[captured.piece_type])
    return extra


class RandomScoreParityTests(unittest.TestCase):
    def test_flags_off_equal_safe_v6_and_flags_on_add_the_terms(self):
        cases = random_cases(2400, seed=411)
        changed = {'grab': 0, 'shuffle': 0}
        for board, move, sample in cases:
            side = board.turn
            view = observation(board, side)
            theirs = V6.bot.score_move(board, move, side, view, sample)
            with patch.dict(bot.WEIGHTS, OFF):
                self.assertEqual(bot.score_move(board, move, side, view, sample), theirs,
                                 f'{board.fen()} {move.uci()}')
            ours = bot.score_move(board, move, side, view, sample)
            extra = expected_terms(board, move, side, sample, theirs)
            self.assertAlmostEqual(ours, theirs + extra, places=9, msg=f'{board.fen()} {move.uci()}')
            if extra:
                kind = 'grab' if board.piece_type_at(move.from_square) == chess.QUEEN else 'shuffle'
                changed[kind] += 1
        self.assertEqual(len(cases), 2400)
        self.assertGreater(changed['grab'], 20)
        self.assertGreater(changed['shuffle'], 50)


class SafeV6ParityTests(unittest.TestCase):
    """back_rank = rim_knight = queen_grab = 0: the same moves, notes and RNG use as safe_v6."""
    LIMITS = dict(pimc_max_worlds=6, pimc_max_candidates=10, pimc_depth=2)

    def self_play(self, module, side, seed, plies=70):
        board = FowBoard()
        tracker = module.ObservationTracker(side)
        belief = module.BeliefTracker(side, max_particles=40, rng=random.Random(seed))
        rng = random.Random(seed + 1000)
        other = random.Random(seed + 2000)
        played, failures, my_moves = [], 0, 0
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
                played.append((move.uci(), note))
                tracker.record_move(move)
                belief.record_our_move(move)
                my_moves += 1
            else:
                moves = list(board.generate_pseudo_legal_moves())
                if not moves:
                    break
                move = other.choice(moves)
            board.push(move)
            enemy_king = board.king(not board.turn)
            if enemy_king is not None and board.is_attacked_by(board.turn, enemy_king):
                break
        return played, rng.getstate(), belief.rng.getstate()

    def test_self_play_matches_safe_v6(self):
        with patch.dict(bot.WEIGHTS, **OFF, **self.LIMITS), \
                patch.dict(V6.bot.WEIGHTS, self.LIMITS), \
                patch('time.monotonic', return_value=100.0):
            decisions = 0
            for side, seed in ((chess.WHITE, 31), (chess.BLACK, 32), (chess.WHITE, 33),
                               (chess.BLACK, 34), (chess.WHITE, 35), (chess.BLACK, 36)):
                ours = self.self_play(bot, side, seed)
                theirs = self.self_play(V6.bot, side, seed)
                self.assertEqual(ours, theirs, f'side {side} seed {seed}')
                self.assertTrue(any('PIMC=' in note for _, note in ours[0]))
                decisions += len(ours[0])
            self.assertGreater(decisions, 40)

    def test_v7_terms_change_some_decisions(self):
        with patch.dict(bot.WEIGHTS, self.LIMITS), \
                patch.dict(V6.bot.WEIGHTS, self.LIMITS), \
                patch('time.monotonic', return_value=100.0):
            differ = sum(self.self_play(bot, side, seed) != self.self_play(V6.bot, side, seed)
                         for side, seed in ((chess.WHITE, 31), (chess.BLACK, 32), (chess.WHITE, 33)))
            self.assertGreater(differ, 0)


class ProtocolTests(unittest.TestCase):
    def test_stdout_only_ready_and_move_and_weights_on_stderr(self):
        start = observation(FowBoard(), chess.WHITE)
        result = subprocess.run(
            [sys.executable, '-u', str(HERE / 'bot.py'), '--set', 'pimc_belief_seconds=0.9',
             '--seed', '1'],
            input=f'fow\nw 180 2\n{start}\n180.000000000\n',
            capture_output=True, text=True, cwd=HERE, timeout=30)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], 'ready')
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[1], r'^move [a-h][1-8][a-h][1-8][qrbn]?$')
        self.assertIn('[safe_v22] weights: queen_grab=2 grab_rook=2 grab_minor=1 back_rank=0.25 rim_knight=0.15 fog_miss_us=0.25 fog_miss_us_capture=0.06 fog_miss_them=0.25 '
                      'pimc_belief_seconds=0.9 fog_checks=1 opp_model=1', result.stderr)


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
