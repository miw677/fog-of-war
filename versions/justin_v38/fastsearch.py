"""safe_v24 (task 4.34): bridge to the C++ world search (fowcore.cpp -> libfowcore.so).

fowcore.cpp mirrors pimc.Search.world_value / fog_world_value / quiescence. With cpp_extra = 0
it returns exactly the Python values (test_v24.py), about two orders of magnitude faster; with
cpp_extra = k > 0 it searches k more full-width plies after the opponent's reply.

The library is built by build.sh (the arena runs it before the games; locally run it once).
If it is missing or fails to load, available() is False and pimc.Search uses the Python code,
so the bot still plays (as safe_v20). The bot logs which search it uses on stderr.
"""
import ctypes
import math
import os

import chess

LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libfowcore.so')
VERSION = 6  # safe_v38: pp_qpromo, pp_eval (task 4.55); 4: safe_v30 kd_qr / kd_minor and fow_kd (task 4.40)

_lib = None
_error = None
_tried = False
_pp_ready = False  # safe_v38 (task 4.55): set_pp has handed fowcore the PP weights

U64x10 = ctypes.c_uint64 * 10


def load(path=LIBRARY):
    """Load the library once; True if it is usable."""
    global _lib, _error, _tried
    if _tried:
        return _lib is not None
    _tried = True
    try:
        lib = ctypes.CDLL(path)
        lib.fow_version.restype = ctypes.c_int
        if lib.fow_version() != VERSION:
            raise OSError(f'fowcore version {lib.fow_version()} != {VERSION}')
        lib.fow_row.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double,
                                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_longlong)]
        lib.fow_row.restype = ctypes.c_int
        lib.fow_moves.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                  ctypes.c_int]
        lib.fow_moves.restype = ctypes.c_int
        lib.fow_push.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
                                 ctypes.POINTER(ctypes.c_int)]
        lib.fow_push.restype = ctypes.c_int
        lib.fow_probe.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        lib.fow_probe.restype = ctypes.c_int
        lib.fow_th.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                               ctypes.c_double, ctypes.POINTER(ctypes.c_int)]
        lib.fow_th.restype = ctypes.c_int
        lib.fow_vision.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
        lib.fow_vision.restype = ctypes.c_int
        lib.fow_kd.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]
        lib.fow_kd.restype = ctypes.c_double
        # safe_v38 (task 4.55): the passed-pawn weights (pp_eval) and their test hook
        lib.fow_set_pp.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        lib.fow_set_pp.restype = ctypes.c_int
        lib.fow_pp.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.fow_pp.restype = ctypes.c_int
        _lib = lib
    except (OSError, AttributeError) as error:
        _lib, _error = None, str(error)
    return _lib is not None


def available():
    return load()


def error():
    return _error


def encode(move):
    return move.from_square | (move.to_square << 6) | ((move.promotion or 0) << 12)


def decode(code):
    return chess.Move(code & 63, (code >> 6) & 63, (code >> 12) or None)


def words(board):
    """The board as fowcore's 10 words. Castling rights go in raw: fowcore cleans them as
    python-chess does on a board without a move stack (Search searches stack-free copies)."""
    return U64x10(board.pawns, board.knights, board.bishops, board.rooks, board.queens,
                  board.kings, board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK],
                  board.castling_rights, board.promoted)


def ep_of(board):
    return -1 if board.ep_square is None else board.ep_square


def params(weights, values):
    """fowcore's parameter vector, read exactly as pimc.Search reads the weights. safe_v29 (task 4.39):
    an 18th entry, leaf_vis (pimc.Search has the same term: pimc.view_count). safe_v30 (task 4.40):
    19th and 20th entries, kd_qr and kd_minor (pimc.Search has the same term: pimc.kd_exposure)."""
    return (ctypes.c_double * 20)(
        float(weights['pimc_scale']),
        1.0 if weights.get('rel_eval', 0) else 0.0,
        float(max(0, int(weights['pimc_depth']))),
        float(int(weights.get('q_evasions', 0))),
        1.0 if weights.get('fog_checks', 0) else 0.0,
        float(weights.get('fog_miss_us', 0.0)),
        float(weights.get('fog_miss_us_capture', -1.0)),
        float(weights.get('fog_miss_them', 0.0)),
        float(weights.get('fog_miss_them_capture', -1.0)),
        float(max(0, int(weights.get('cpp_extra', 0)))),
        0.0, *(float(values.get(piece, 0)) for piece in range(1, 7)),
        float(weights.get('leaf_vis', 0.0)),
        float(weights.get('kd_qr', 0.0)), float(weights.get('kd_minor', 0.0)))


def params_v6(weights, values):
    """safe_v38 (task 4.55): params() plus indices 20-21 (WP2's, sent as 0), 22, pp_qpromo (quiet queen
    promotions in fowcore's quiescence search), and 23, pp_eval (the multiplier of the learned passed-pawn leaf
    term; fowcore needs the weights from set_pp first). pimc.Search has neither term, so with them the C++ and
    Python searches differ. pp_qpromo = pp_eval = 0 gives the same values and nodes as params() (safe_v35)."""
    return (ctypes.c_double * 24)(*params(weights, values), 0.0, 0.0, float(weights.get('pp_qpromo', 0.0)),
                                  float(weights.get('pp_eval', 0.0)))


def set_pp(weights):
    """safe_v38 (task 4.55): hand the 21 fitted passed-pawn weights (tools/pp_dataset.py order; bot.setup_pp reads
    them) to fowcore (fow_set_pp). Call it once in the main process before the worker pool forks: the workers inherit
    them. An empty list clears them. True on success."""
    global _pp_ready
    if not load():
        return False
    weights = [float(w) for w in weights]
    array = (ctypes.c_double * max(1, len(weights)))(*(weights or [0.0]))
    if _lib.fow_set_pp(array, len(weights)) != 0:
        return False
    _pp_ready = bool(weights)
    return True


def pp_ready():
    """safe_v38: True after a successful set_pp with weights (a nonzero pp_eval needs it)."""
    return _pp_ready


class Expired(Exception):
    pass


class Unsupported(Exception):
    """fowcore rejected the board (e.g. more than 16 pieces of one colour): the caller searches
    this world in Python."""


def supported(weights, values):
    """True if fowcore reproduces the Python search for these settings (Codex 434a): integer piece
    values of moderate size (then any summation order is exact in doubles), depths in fowcore's
    ranges, finite numbers. Otherwise pimc.Search uses the Python code."""
    try:
        if any(float(v) != int(v) or abs(v) > 1000 for v in values.values()):
            return False
        depth, evasions = int(weights['pimc_depth']), int(weights.get('q_evasions', 0))
        extra = int(weights.get('cpp_extra', 0))
        numbers = [float(weights['pimc_scale']), float(weights.get('fog_miss_us', 0.0)),
                   float(weights.get('fog_miss_us_capture', -1.0)), float(weights.get('fog_miss_them', 0.0)),
                   float(weights.get('fog_miss_them_capture', -1.0))]
        vis = float(weights.get('leaf_vis', 0.0))  # safe_v29 (task 4.39): fowcore takes |vis| <= 1
        # safe_v30 (task 4.40): fowcore takes kd_qr and kd_minor in [0, 2]
        kd = [float(weights.get('kd_qr', 0.0)), float(weights.get('kd_minor', 0.0))]
        qpromo = float(weights.get('pp_qpromo', 0.0))  # safe_v38 (task 4.55): fowcore takes any finite value
        pp_eval = float(weights.get('pp_eval', 0.0))  # safe_v38: [0, 2]; nonzero only after set_pp
    except (TypeError, ValueError, OverflowError, KeyError):
        return False
    return (0 <= max(0, depth) <= 32 and -64 <= evasions <= 64 and 0 <= max(0, extra) <= 8
            and all(math.isfinite(x) for x in numbers) and math.isfinite(vis) and abs(vis) <= 1.0
            and all(math.isfinite(x) and 0.0 <= x <= 2.0 for x in kd) and math.isfinite(qpromo)
            and math.isfinite(pp_eval) and 0.0 <= pp_eval <= 2.0 and (pp_eval == 0.0 or _pp_ready))


def row(board, moves, weights, values, deadline):
    """[world value of each move] like pimc.Search.world_value (a move that is not pseudo-legal
    in `board` is worth -1). Raises Expired when the deadline passes first. Returns
    (values, nodes)."""
    out = [-1.0] * len(moves)
    legal = [i for i, move in enumerate(moves) if board.is_pseudo_legal(move)]
    if not legal:
        return out, 0
    codes = (ctypes.c_int * len(legal))(*(encode(moves[i]) for i in legal))
    results = (ctypes.c_double * len(legal))()
    nodes = ctypes.c_longlong(0)
    status = _lib.fow_row(words(board), int(board.turn), ep_of(board), board.halfmove_clock,
                          codes, len(legal), params_v6(weights, values), 24, float(deadline),
                          results, ctypes.byref(nodes))
    if status == 1:
        raise Expired
    if status != 0:
        raise Unsupported(status)
    for slot, i in enumerate(legal):
        out[i] = results[slot]
    return out, nodes.value


def th_flags(board, moves, deadline):
    """safe_v28 (task 4.37): fowcore's hidden-check exposure flag of each move (fow_th): -1 not
    pseudo-legal, -2 our king can then be taken at once, 1 the opponent then has a non-capturing
    reply that checks our king from a square we cannot see, else 0. `board` must be stack-free
    (castling rights are cleaned as on a board without a move stack). Raises Expired when the
    deadline passes first, Unsupported when fowcore rejects the board."""
    moves = list(moves)
    if not moves:
        return []
    codes = (ctypes.c_int * len(moves))(*(encode(move) for move in moves))
    out = (ctypes.c_int * len(moves))()
    status = _lib.fow_th(words(board), int(board.turn), ep_of(board), board.halfmove_clock,
                         codes, len(moves), float(deadline), out)
    if status == 1:
        raise Expired
    if status != 0:
        raise Unsupported(status)
    return list(out)


def vision(board, side):
    """safe_v29 (task 4.39) test hook: fowcore's view_count, the number of squares that the pieces of
    `side` other than the king see on `board`, own squares left out (belief.visible_mask without en
    passant and without the king's squares)."""
    count = _lib.fow_vision(words(board), int(board.turn), ep_of(board), board.halfmove_clock, int(side))
    if count < 0:
        raise Unsupported(count)
    return count


def kd(board, side, wqr, wmin):
    """safe_v30 (task 4.40) test hook: fowcore's kd_exposure, wqr per enemy queen or rook and wmin per
    enemy bishop or knight that attacks the king zone of `side` from a square `side` does not attack."""
    value = _lib.fow_kd(words(board), int(board.turn), ep_of(board), board.halfmove_clock, int(side),
                        float(wqr), float(wmin))
    if value < 0:
        raise Unsupported(value)
    return value


def pp(board, multiplier=1.0):
    """safe_v38 (task 4.55) test hook: fowcore's (PP(white), PP(black), leaf term of the side to move =
    clamp(multiplier x (PP(side to move) - PP(other side)), -4, 4)), with the weights from set_pp."""
    out = (ctypes.c_double * 3)()
    if _lib.fow_pp(words(board), int(board.turn), ep_of(board), board.halfmove_clock, float(multiplier), out) != 0:
        raise Unsupported('fow_pp')
    return out[0], out[1], out[2]


def moves(board, captures_only=False):
    """fowcore's pseudo-legal moves (test hook)."""
    out = (ctypes.c_int * 512)()
    n = _lib.fow_moves(words(board), int(board.turn), ep_of(board), board.halfmove_clock,
                       int(captures_only), out, 512)
    if n < 0:
        raise ValueError('fowcore rejected the board')
    return [decode(out[i]) for i in range(n)]


def pushed(board, move):
    """fowcore's position after `move` as (10 words, turn, ep, halfmove) (test hook)."""
    out_words, scalars = U64x10(), (ctypes.c_int * 3)()
    if _lib.fow_push(words(board), int(board.turn), ep_of(board), board.halfmove_clock,
                     encode(move), out_words, scalars) != 0:
        raise ValueError('fowcore rejected the board')
    return tuple(out_words), scalars[0], scalars[1], scalars[2]


def probe(board):
    """(terminal value or 2.0, hidden_check(side to move), hidden_check(other)) (test hook)."""
    out = (ctypes.c_double * 3)()
    if _lib.fow_probe(words(board), int(board.turn), ep_of(board), board.halfmove_clock, out):
        raise ValueError('fowcore rejected the board')
    return out[0], bool(out[1]), bool(out[2])
