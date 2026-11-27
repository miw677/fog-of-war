"""Small symmetric positional terms in pawn units; optional at search leaves."""
import chess

RAYS = []
for square in chess.SQUARES:
    rays = []
    for df, dr in ((0, 1), (0, -1), (1, 0), (-1, 0),
                   (1, 1), (1, -1), (-1, 1), (-1, -1)):
        ray = []
        f, r = chess.square_file(square) + df, chess.square_rank(square) + dr
        while 0 <= f <= 7 and 0 <= r <= 7:
            ray.append(chess.square(f, r))
            f, r = f + df, r + dr
        rays.append(ray)
    RAYS.append(rays)


def king_exposure(board, side):
    king = board.king(side)
    if king is None:
        return 0
    own = board.occupied_co[side]
    vision = own
    # Cheap vision approximation: attacks, pawn captures and unblocked pushes.
    # Castling/EP do not materially change this small king-shelter heuristic.
    for square in chess.SquareSet(own):
        if board.piece_type_at(square) == chess.PAWN:
            vision |= board.attacks_mask(square) & board.occupied_co[not side]
            step = 8 if side else -8
            ahead = square + step
            if 0 <= ahead < 64 and not board.occupied & (1 << ahead):
                vision |= 1 << ahead
                if chess.square_rank(square) == (1 if side else 6):
                    ahead += step
                    if not board.occupied & (1 << ahead):
                        vision |= 1 << ahead
        else:
            vision |= board.attacks_mask(square)
    exposed = 0
    for ray in RAYS[king]:
        for square in ray:
            bit = 1 << square
            if not vision & bit:
                exposed += 1
                break
            if board.occupied & bit:
                break
    return exposed


def balance(board, values, weights):
    total = 0.0
    for side in chess.COLORS:
        score = 0.0
        for pt, value in values.items():
            for square in board.pieces(pt, side):
                file = chess.square_file(square)
                rank = chess.square_rank(square) if side else 7 - chess.square_rank(square)
                center = 3.5 - (abs(file - 3.5) + abs(rank - 3.5)) / 2
                if pt == chess.PAWN:
                    positional = weights['eval_pawn_advance'] * max(0, rank - 1) + 0.01 * center
                elif pt == chess.KNIGHT:
                    positional = 0.08 * center
                elif pt == chess.BISHOP:
                    positional = 0.04 * center
                elif pt == chess.ROOK:
                    positional = 0.01 * rank
                elif pt == chess.QUEEN:
                    positional = 0.02 * center
                else:
                    positional = 0.02 * (abs(file - 3.5) - rank)
                score += value + weights['eval_pst'] * positional
        score -= weights['eval_king_exposure'] * king_exposure(board, side)
        total += score if side == board.turn else -score
    return total
