"""safe_v20 (task 4.30): piece-square tables for the root rule score (score_move).

The tables are the "Simplified Evaluation Function" of Tomasz Michniewski (chessprogramming wiki),
in centipawns, printed from White's side with rank 8 first (index 0 = a8, index 63 = h1). Black
uses the vertically mirrored square. Only quiet moves use them (bot.position_term); the search
leaf stays material-only, so the search costs nothing extra.
"""
import chess

PAWN = [
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
]
KNIGHT = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]
BISHOP = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]
ROOK = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
]
QUEEN = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
]
KING = [  # middle game table; the bot keeps its king back in the fog, so it is used throughout
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
]
TABLES = {chess.PAWN: PAWN, chess.KNIGHT: KNIGHT, chess.BISHOP: BISHOP, chess.ROOK: ROOK,
          chess.QUEEN: QUEEN, chess.KING: KING}
assert all(len(table) == 64 for table in TABLES.values())


def value(piece_type, color, square):
    """The table value in pawns of a piece of `color` on `square` (a1 = 0 ... h8 = 63)."""
    if color == chess.BLACK:
        square = chess.square_mirror(square)
    index = (7 - chess.square_rank(square)) * 8 + chess.square_file(square)
    return TABLES[piece_type][index] / 100.0


def quiet_delta(board, move, side):
    """Table change of a quiet move of `side` on `board` (before the move), in pawns.
    Castling counts the king and the rook (python-chess encodes castling as the king's move)."""
    piece = board.piece_at(move.from_square)
    if board.is_castling(move):
        # king e -> g and rook h -> f (king side), king e -> c and rook a -> d (queen side); the
        # king's square is fixed here, so e1h1-style encodings give the same value
        rank = chess.square_rank(move.from_square)
        if move.to_square > move.from_square:
            king_to, rook_from, rook_to = chess.square(6, rank), chess.square(7, rank), chess.square(5, rank)
        else:
            king_to, rook_from, rook_to = chess.square(2, rank), chess.square(0, rank), chess.square(3, rank)
        return (value(chess.KING, side, king_to) - value(chess.KING, side, move.from_square)
                + value(chess.ROOK, side, rook_to) - value(chess.ROOK, side, rook_from))
    return (value(piece.piece_type, side, move.to_square)
            - value(piece.piece_type, side, move.from_square))
