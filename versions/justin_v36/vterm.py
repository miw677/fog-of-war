"""safe_v36 (task 4.52, plan logs/task452_plan.md): V0's learned position judgment as a small root term.

V0 (task 4.51 Part C) trained a tiny network V on true boards of arena games (768 piece-square inputs from
the mover's view + a constant input -> 64 ReLU -> 1 logit of the mover's result) and a logistic model B1
(material + the pst.py sums of both sides). Here only V's judgment BEYOND B1 is used, r = logit V - logit
B1, so the material (the search's job) and the tables (position_term's job) are not counted twice.

root_term(): for the quiet eligible moves of an opening decision, the mean over the PIMC's completed worlds
of -r(world after the move) (r is from the opponent's view: the opponent moves next), centred over those
moves and turned into rule points (one point is about one pawn; B1: 0.476 logit per pawn).
numpy + python-chess only. The weights are V0's network unchanged (vnet.npz).
"""
from pathlib import Path

import chess
import numpy as np

import pst

HERE = Path(__file__).resolve().parent
NET_FILE = HERE / 'vnet.npz'
# V0's fitted B1 (wf453/partC/results.json 'lr_models'): intercept, mat, pst_own, pst_opp (mover's view)
B1 = (0.09585829277481717, 0.47603129171838965, 0.4312054997307708, -0.3016314759959649)
LOGIT_PER_PAWN = B1[1]
MAT = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
PLY_MIN, PLY_MAX = 7, 38   # ply before our move; the child has ply 8..39 (V0-T's opening window ply < 40;
                           # plan Amendment 2)
MAX_WORLDS = 32            # distinct completed worlds per decision (first ones in draw order)
PSTV = {color: {piece: [pst.value(piece, color, square) for square in range(64)]
                for piece in MAT} for color in (chess.WHITE, chess.BLACK)}


class VNet:
    """V0's network in numpy: logit = W2 . relu(b1 + W1[:, 768] + sum of W1[:, rows]) + b2."""

    def __init__(self, path=NET_FILE):
        data = np.load(str(path))
        w1 = np.asarray(data['W1'], dtype=np.float64)          # (64, 769)
        self.rows = np.ascontiguousarray(w1[:, :768].T)          # (768, 64): row (code - 1) * 64 + square
        self.base = np.asarray(data['b1'], dtype=np.float64) + w1[:, 768]   # input 768 = 1 (V0's stm)
        self.w2 = np.asarray(data['W2'], dtype=np.float64).reshape(-1)       # (64,)
        self.b2 = float(np.asarray(data['b2'], dtype=np.float64).reshape(-1)[0])

    def logits(self, row_lists):
        """V's logits for boards given as lists of input rows (features())."""
        out = np.empty(len(row_lists))
        for i, rows in enumerate(row_lists):
            hidden = self.base + self.rows[rows].sum(axis=0)
            out[i] = self.w2 @ np.maximum(hidden, 0.0) + self.b2
        return out


def features(board):
    """V0's encoding of `board` from the view of the side to move (board.turn): the network's input rows
    and B1's logit. Own pieces have codes 1-6, the other side's 7-12 (P N B R Q K); the square is
    mirrored (sq ^ 56) when Black moves; B1 uses material (1/3/3/5/9) and pst.py on the true squares."""
    mover = board.turn
    rows = []
    material = 0
    pst_own = pst_opp = 0.0
    for square, piece in board.piece_map().items():
        own = piece.color == mover
        code = (1 if own else 7) + piece.piece_type - 1
        rows.append((code - 1) * 64 + (square if mover == chess.WHITE else square ^ 56))
        table = PSTV[piece.color][piece.piece_type][square]
        if own:
            material += MAT[piece.piece_type]
            pst_own += table
        else:
            material -= MAT[piece.piece_type]
            pst_opp += table
    b1 = B1[0] + B1[1] * material + B1[2] * pst_own + B1[3] * pst_opp
    return rows, b1


def residuals(net, boards):
    """logit V - logit B1 for each board, from its mover's view."""
    encoded = [features(board) for board in boards]
    return net.logits([rows for rows, _ in encoded]) - np.array([b1 for _, b1 in encoded])


def quiet(board, move):
    """position_term's quiet move on our visible board: no promotion, no en passant, and castling or an
    empty target square."""
    return (not move.promotion and not board.is_en_passant(move)
            and (board.is_castling(move) or board.piece_at(move.to_square) is None))


def root_term(net, board, ply, moves, worlds, weight):
    """{move: rule points} for the quiet moves among `moves` (the others get no entry), or None when the
    term does not apply: weight 0, ply outside PLY_MIN..PLY_MAX, fewer than 2 quiet moves, no world.
    board: our visible board before the move; worlds: the completed PIMC draws, boards or (board, weight)
    pairs (a repeated draw is the same object; the first MAX_WORLDS distinct boards are used)."""
    if not weight or not PLY_MIN <= ply <= PLY_MAX:
        return None
    quiet_moves = [move for move in moves if quiet(board, move)]
    if len(quiet_moves) < 2:
        return None
    mass = {}
    boards = {}
    for item in worlds:
        world, share = item if isinstance(item, tuple) else (item, 1.0)
        key = id(world)
        if key not in mass:
            if len(mass) >= MAX_WORLDS:
                continue
            mass[key] = 0.0
            boards[key] = world
        mass[key] += share
    if not mass:
        return None
    keys = list(mass)
    shares = np.array([mass[key] for key in keys])
    shares /= shares.sum()
    children = []
    for move in quiet_moves:
        for key in keys:
            child = boards[key].copy(stack=False)
            child.push(move)
            children.append(child)
    ours = -residuals(net, children).reshape(len(quiet_moves), len(keys)) @ shares
    ours -= ours.mean()
    return {move: weight * float(value) / LOGIT_PER_PAWN for move, value in zip(quiet_moves, ours)}
