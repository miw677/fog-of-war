"""safe_v13 tests: exact speed-ups (task 4.16b). Every result must equal safe_v12's.

1. VisibleMaskTests: the bitboard visible_mask equals safe_v12's move-based one (visible_mask_moves)
   and the referee's observation on random positions (castling rights, en passant, promotions, both
   sides, boards with and without a move stack).
   FixtureTests (Codex 416b): the same checks, and the search against safe_v12, on crafted
   positions: missing kings, no move at all, promoted king / rook with castling rights, pawns on their
   own back rank, en passant edge cases.
2. CaptureTests: Search.sorted_captures equals sorted(generate_pseudo_legal_captures(),
   key=capture_order, reverse=True) on random positions (promotion captures, en passant, king
   captures).
3. HasMoveTests: Search.has_move equals bool(Search.moves(board)) on random positions, also when the
   full move list is already cached (empty and non-empty).
4. SafeV12ParityTests: Search.evaluate equals safe_v12's (values, node counts, completed worlds,
   world cache; NOT the move cache: has_move does not store a full move list, that is the speed-up,
   and every list read from the cache is the same) on belief worlds and random positions; the belief tracker gives the same particles,
   weights, reserve and RNG state over whole scripted games (no time cap); deterministic self-play
   gives the same moves and notes.
5. ProtocolTests: stdout only ready/move; the weights line says [safe_v22] and workers=2.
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
import test_v12
from belief import visible_mask, visible_mask_moves
from pimc import Search
from referee import FowBoard, observation

HERE = Path(__file__).resolve().parent
SAFE_V12 = HERE.parent / 'safe_v12'
MODULES = ('referee', 'uniform_random', 'belief', 'pimc', 'anytime', 'leaf', 'repetition',
           'time_manager', 'opponent_model', 'opponent_weights', 'opponent_weights_v4', 'workers')
STARTS = (None,
          'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1',
          'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',
          'rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1',
          'r1b1k2r/1P3P2/8/3pP3/8/8/1p4p1/R3K2R w KQkq d6 0 1',
          '4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1')


def load_safe_v12():
    """bots/safe_v12 as a separate set of modules; ours are restored afterwards. The opponent model
    is imported lazily by bot.py, so its module stays registered under the safe_v12 bot."""
    saved = {name: sys.modules.get(name) for name in MODULES}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modules = {}
        for name in (*MODULES, 'bot'):
            alias = '_task416b_safe_v12_bot' if name == 'bot' else name
            spec = importlib.util.spec_from_file_location(alias, SAFE_V12 / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[alias] = module
            spec.loader.exec_module(module)
            modules[name] = module
        return types.SimpleNamespace(**modules)
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.modules.pop('_task416b_safe_v12_bot', None)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


V12 = load_safe_v12()


def random_boards(games, seed, max_plies=150):
    """Boards from random games (captures preferred 40% of the time) from several starts."""
    rng = random.Random(seed)
    for _ in range(games):
        fen = rng.choice(STARTS)
        board = FowBoard(fen) if fen else FowBoard()
        for _ in range(rng.randrange(1, max_plies)):
            yield board
            moves = list(board.generate_pseudo_legal_moves())
            if not moves:
                break
            captures = [m for m in moves if board.is_capture(m)]
            board.push(rng.choice(captures) if captures and rng.random() < 0.4 else rng.choice(moves))
            if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break


class VisibleMaskTests(unittest.TestCase):
    def test_equals_the_move_based_mask_and_the_referee(self):
        checked = special = 0
        for board in random_boards(250, seed=1):
            for copy in (board, board.copy(stack=False)):  # clean_castling_rights uses the stack
                for side in (chess.WHITE, chess.BLACK):
                    fast = visible_mask(copy, side)
                    self.assertEqual(fast, visible_mask_moves(copy, side), (copy.fen(), side))
                    view = observation(copy, side)
                    self.assertEqual(fast, sum(1 << square for square in range(64)
                                               if view[square] != '?'), (copy.fen(), side))
                    checked += 1
                    special += copy.ep_square is not None or bool(copy.castling_rights)
        self.assertGreater(checked, 20000)
        self.assertGreater(special, 5000)

    def test_does_not_change_the_board(self):
        for board in random_boards(20, seed=2):
            before = (board.fen(), board.ep_square, board.turn)
            visible_mask(board, not board.turn)
            self.assertEqual(before, (board.fen(), board.ep_square, board.turn))


class CaptureTests(unittest.TestCase):
    def test_equals_the_sorted_python_chess_captures(self):
        search = Search(float('inf'), bot.WEIGHTS, bot.VALUES)
        checked = promotions = en_passant = kings = 0
        for board in random_boards(300, seed=3):
            reference = tuple(sorted(board.generate_pseudo_legal_captures(),
                                     key=lambda move: search.capture_order(board, move),
                                     reverse=True))
            self.assertEqual(search.sorted_captures(board), reference, board.fen())
            checked += 1
            promotions += any(move.promotion for move in reference)
            en_passant += any(board.is_en_passant(move) for move in reference)
            kings += any(board.piece_type_at(move.to_square) == chess.KING for move in reference)
        self.assertGreater(checked, 5000)
        self.assertGreater(promotions, 20)
        self.assertGreater(en_passant, 5)
        self.assertGreater(kings, 20)


class HasMoveTests(unittest.TestCase):
    def test_equals_the_full_list(self):
        for board in random_boards(100, seed=4):
            search = Search(float('inf'), bot.WEIGHTS, bot.VALUES)
            expected = bool(tuple(board.generate_pseudo_legal_moves()))
            self.assertEqual(search.has_move(board), expected)
            search.moves(board)  # now cached
            self.assertEqual(search.has_move(board), expected)

    def test_uses_the_cache(self):
        board = FowBoard()
        search = Search(float('inf'), bot.WEIGHTS, bot.VALUES)
        search.move_cache[(search.key(board), False)] = ()
        self.assertFalse(search.has_move(board))
        search.move_cache[(search.key(board), False)] = (chess.Move.from_uci('e2e4'),)
        self.assertTrue(search.has_move(board))


def fixtures():
    """Crafted positions (Codex 416b): missing kings, a side with no move at all, promoted king /
    rook with castling rights, pawns on their own back rank, en passant with the passed pawn's square
    empty or the target occupied, en passant for the side not to move. White pawns on rank 8 and
    black pawns on rank 1 are left out: they cannot occur (promotion is compulsory and the belief
    never places a pawn on rank 1 or 8, belief._regenerate), and python-chess itself fails on them."""
    boards = []
    for fen in ('r3k2r/8/8/8/8/8/8/R6R w KQkq - 0 1',          # white king missing (rights cleaned)
                'r3k2r/8/8/8/8/8/8/R6R b KQkq - 0 1',
                '8/8/8/8/8/8/8/R3K2R b KQ - 0 1',              # black has nothing: no move at all
                'k7/8/8/8/8/p7/P7/8 w - - 0 1',                # white: blocked pawn only, no move
                '8/8/8/8/8/8/8/8 w - - 0 1',                   # empty board
                'p3k3/8/8/8/8/8/8/P3K3 w - - 0 1',             # pawns on their own back rank
                'p3k3/8/8/8/8/8/8/P3K3 b - - 0 1',
                '4k3/8/8/3P4/8/8/8/4K3 w - e6 0 1',            # en passant, passed pawn absent
                '4k3/8/4n3/3P4/8/8/8/4K3 w - e6 0 1',          # en passant target occupied
                '4k3/8/8/3Pp3/8/8/8/4K3 b - e6 0 1',           # en passant for the side not to move
                'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1'):
        boards.append(FowBoard(fen))
    for promoted in (chess.BB_E1, chess.BB_H1, chess.BB_E8 | chess.BB_A8):
        for turn in (chess.WHITE, chess.BLACK):
            board = FowBoard('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
            board.promoted = promoted  # a promoted king cannot castle; a promoted rook can
            board.turn = turn
            boards.append(board)
    return boards


class FixtureTests(unittest.TestCase):
    def test_visible_mask_captures_and_has_move(self):
        for board in fixtures():
            search = Search(float('inf'), bot.WEIGHTS, bot.VALUES)
            for side in (chess.WHITE, chess.BLACK):
                fast = visible_mask(board, side)
                self.assertEqual(fast, visible_mask_moves(board, side), (board.fen(), side))
                view = observation(board, side)
                self.assertEqual(fast, sum(1 << square for square in range(64) if view[square] != '?'),
                                 (board.fen(), side))
            reference = tuple(sorted(board.generate_pseudo_legal_captures(),
                                     key=lambda move: search.capture_order(board, move), reverse=True))
            self.assertEqual(search.sorted_captures(board), reference, board.fen())
            self.assertEqual(search.has_move(board), bool(tuple(board.generate_pseudo_legal_moves())),
                             board.fen())
        no_move = [board for board in fixtures() if not any(board.generate_pseudo_legal_moves())]
        self.assertGreaterEqual(len(no_move), 3)

    def test_search_equals_safe_v12_on_fixtures(self):
        for board in fixtures():
            moves = list(board.generate_pseudo_legal_moves())[:8]
            if not moves:
                continue
            worlds = [(board, 1.0)]
            ours = SafeV12ParityTests.evaluate(None, sys.modules['pimc'], bot.VALUES, moves, worlds)
            theirs = SafeV12ParityTests.evaluate(None, V12.pimc, V12.bot.VALUES, moves, worlds)
            self.assertEqual(ours, theirs, board.fen())


class SafeV12ParityTests(unittest.TestCase):
    def evaluate(self, module, values, moves, worlds):
        search = module.Search(float('inf'), bot.WEIGHTS, values, reuse=True)
        result = search.evaluate(moves, worlds, dict.fromkeys(moves, 0.0), len(worlds))
        return result.values, result.nodes, result.worlds, dict(search.world_cache)

    def test_search_equals_safe_v12_on_belief_worlds(self):
        nodes = 0
        for side, seed in ((chess.WHITE, 51), (chess.BLACK, 52), (chess.WHITE, 53)):
            for worlds, moves in test_v12.decision_cases(side, seed, count=64):
                ours = self.evaluate(sys.modules['pimc'], bot.VALUES, moves, worlds)
                theirs = self.evaluate(V12.pimc, V12.bot.VALUES, moves, worlds)
                self.assertEqual(ours, theirs)
                nodes += ours[1]
        self.assertGreater(nodes, 20000)

    def test_search_equals_safe_v12_on_random_positions(self):
        rng = random.Random(54)
        compared = 0
        for board in test_v12.random_positions(40, seed=55):
            moves = list(board.generate_pseudo_legal_moves())
            if len(moves) < 3:
                continue
            chosen = rng.sample(moves, min(6, len(moves)))
            worlds = [(board, 0.5), (board.copy(stack=False), 0.5)]
            for flags in ({}, {'q_evasions': 0}, {'fog_checks': 0}, {'rel_eval': 0}):
                with patch.dict(bot.WEIGHTS, flags):
                    self.assertEqual(self.evaluate(sys.modules['pimc'], bot.VALUES, chosen, worlds),
                                     self.evaluate(V12.pimc, V12.bot.VALUES, chosen, worlds),
                                     (board.fen(), flags))
            compared += 1
        self.assertGreater(compared, 30)

    def belief_trace(self, module, side, seed, plies=60):
        board = module.referee.FowBoard()
        tracker = module.bot.ObservationTracker(side)
        belief = module.bot.BeliefTracker(side, max_particles=int(module.bot.WEIGHTS['particles']),
                                          rng=random.Random(seed),
                                          keep_reserve=bool(module.bot.WEIGHTS['keep_reserve']))
        rng = random.Random(seed + 7)
        failures, trace = 0, []
        with patch.dict(module.bot.WEIGHTS, {'pimc_belief_seconds': 1e9}):
            for _ in range(plies):
                if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                    break
                view = module.referee.observation(board, side)
                tracker.observe(view)
                _, failures = module.bot.update_belief(belief, view, 180.0, failures)
                trace.append(([b.fen() for b in belief.particles],
                              list(belief._weights()) if belief.particles else [],
                              [b.fen() for b in belief.reserve], belief.rng.getstate(), failures))
                moves = list(board.generate_pseudo_legal_moves())
                if not moves:
                    break
                if board.turn == side:
                    _, ours = module.bot.candidates(tracker.current, tracker.side, tracker.rights,
                                                    tracker.previous)
                    move = rng.choice(ours)
                    tracker.record_move(move)
                    belief.record_our_move(move)
                else:
                    pushy = [m for m in moves if board.is_capture(m) or board.gives_check(m)]
                    move = rng.choice(pushy if pushy and rng.random() < 0.3 else moves)
                board.push(move)
                king = board.king(not board.turn)
                if king is not None and board.is_attacked_by(board.turn, king):
                    break
        return trace

    def test_belief_equals_safe_v12(self):
        plies = 0
        for side, seed in ((chess.WHITE, 61), (chess.BLACK, 62), (chess.WHITE, 63)):
            ours = self.belief_trace(types.SimpleNamespace(bot=bot, referee=sys.modules['referee']),
                                     side, seed)
            theirs = self.belief_trace(V12, side, seed)
            self.assertEqual(ours, theirs, f'side {side} seed {seed}')
            plies += len(ours)
        self.assertGreater(plies, 80)

    def self_play(self, module, side, seed, plies=80):
        board = FowBoard()
        tracker = module.ObservationTracker(side)
        belief = module.BeliefTracker(side, max_particles=40, rng=random.Random(seed))
        rng = random.Random(seed + 1000)
        other = random.Random(seed + 2000)
        played, failures, my_moves = [], 0, 0
        limits = dict(pimc_worlds=10, pimc_depth=3, deterministic=1, repeat_ev=1.0)  # v12 ships 1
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
                    played.append((move.uci(), note))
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
        return played, rng.getstate(), belief.rng.getstate()

    def test_self_play_equals_safe_v12(self):
        searched = 0
        for side, seed in ((chess.WHITE, 71), (chess.BLACK, 72), (chess.WHITE, 73)):
            ours = self.self_play(bot, side, seed)
            theirs = self.self_play(V12.bot, side, seed)
            self.assertEqual(ours, theirs, f'side {side} seed {seed}')
            searched += sum('PIMC=' in note for _, note in ours[0])
        self.assertGreater(searched, 30)


class ProtocolTests(unittest.TestCase):
    def test_stdout_only_ready_and_move(self):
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
        self.assertIn('[safe_v22] weights: queen_grab=2', result.stderr)
        self.assertIn('fog_miss_them_capture=0.06 workers=2', result.stderr)
        self.assertIn('[safe_v22] worker pool: 2 processes', result.stderr)


# safe_v20: these inherited tests check the behaviour before v20; the positional rule term stays
# off for the whole module (test_v20.py tests it). Protocol tests run bot.py with its defaults.
from unittest.mock import patch as _v20_patch  # noqa: E402
V20_OFF = _v20_patch.dict(bot.WEIGHTS, pos_pst=0.0, pos_rights=0.0, pos_queen=0.0, pos_rook=0.0,
                          pos_loose=0.0)  # safe_v21: pos_loose off too


def setUpModule():
    V20_OFF.start()


def tearDownModule():
    V20_OFF.stop()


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
