"""Conservative repetition hints from observations, never from the true board."""
import math
import time
from collections import Counter

import chess

from belief import START_MATERIAL, visible_mask


def view_key(view, side, turn, rights):
    # Visible empty squares are deliberately absent from this knowledge key.
    masks = [0] * 12
    for square, char in enumerate(view):
        if char not in '?-':
            piece = chess.Piece.from_symbol(char)
            masks[(0 if piece.color == side else 6) + piece.piece_type - 1] |= 1 << square
    return tuple(masks), turn, rights


def world_key(board, side):
    visible = visible_mask(board, side)
    own, enemy = board.occupied_co[side], board.occupied_co[not side] & visible
    masks = tuple(board.pieces_mask(pt, side) & own for pt in chess.PIECE_TYPES)
    masks += tuple(board.pieces_mask(pt, not side) & enemy for pt in chess.PIECE_TYPES)
    home = chess.BB_RANK_1 if side else chess.BB_RANK_8
    return masks, board.turn, board.clean_castling_rights() & home


class Repetitions:
    def __init__(self, side):
        self.side = side
        self.counts = Counter()

    def observe(self, view, turn, rights):
        self.counts[view_key(view, self.side, turn, rights)] += 1

    def probability(self, move, worlds, deadline=float('inf'), weights=None):
        """weights (safe_v5): one per world, for a weighted share; None counts each world once."""
        if not worlds or not any(count >= 2 for count in self.counts.values()):
            return 0.0
        hits = 0
        for index, world in enumerate(worlds):
            if time.monotonic() >= deadline:
                return 0.0  # An incomplete sample supplies no repetition evidence.
            board = world.copy(stack=False)
            if not board.is_pseudo_legal(move):
                return 0.0
            board.push(move)
            if self.counts[world_key(board, self.side)] >= 2:
                hits += 1 if weights is None else weights[index]
        if weights is None:
            return hits / len(worlds)
        total = sum(weights)
        return hits / total if total > 0 else 0.0


def ledger_lead(board, belief, values, move=None):
    if belief is None:
        return 0.0
    own = sum(value * chess.popcount(board.pieces_mask(pt, belief.side))
              for pt, value in values.items())
    enemy = Counter(START_MATERIAL)
    enemy.update(belief.promoted)
    enemy.subtract(belief.captured)
    enemy[chess.PAWN] -= sum(belief.promoted.values())
    lead = own - sum(values[pt] * max(0, count) for pt, count in enemy.items())
    if move is not None:
        victim = board.piece_type_at(move.to_square)
        lead += values[victim] if victim else int(board.is_en_passant(move))
        if move.promotion:
            lead += values[move.promotion] - values[chess.PAWN]
    return lead


def adjustment(probability, lead, value, weights):
    if not weights['avoid_repeat'] or probability < weights['repeat_probability']:
        return 0.0
    threshold = weights['repeat_lead']
    search_threshold = math.tanh(threshold / max(0.001, weights['pimc_scale']))
    if lead >= threshold or (value is not None and value >= search_threshold):
        return -weights['repeat_penalty']
    if lead <= -threshold or (value is not None and value <= -search_threshold):
        return weights['repeat_bonus']
    return 0.0
