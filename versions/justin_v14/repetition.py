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
        # safe_v10: key -> Counter of the keys observed right after it (the replies seen so far)
        self.successors = {}
        self.last_key = None

    def observe(self, view, turn, rights):
        key = view_key(view, self.side, turn, rights)
        self.counts[key] += 1
        if self.last_key is not None:
            self.successors.setdefault(self.last_key, Counter())[key] += 1
        self.last_key = key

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

    def draw_probability(self, move, worlds, deadline=float('inf'), weights=None, reply=0.0):
        """safe_v10: the weighted share of worlds in which the game ends in a repetition draw
        because of this move: the position after the move was already seen twice (1 per world),
        or, if `reply` > 0, the opponent can answer with the reply it played from that position
        before, into a position (us to move) already seen twice (`reply` per world: the chance it
        plays that reply again). Same conventions as probability(): 0.0 when no position was
        seen twice, when the move is impossible in some world, or when the deadline passes."""
        if not worlds or not any(count >= 2 for count in self.counts.values()):
            return 0.0
        draws = 0.0
        for index, world in enumerate(worlds):
            if time.monotonic() >= deadline:
                return 0.0  # An incomplete sample supplies no repetition evidence.
            board = world.copy(stack=False)
            if not board.is_pseudo_legal(move):
                return 0.0
            board.push(move)
            key = world_key(board, self.side)
            if self.counts[key] >= 2:
                share = 1.0
            elif reply > 0 and any(self.counts[after] >= 2 for after in self.successors.get(key, ())):
                share = reply
            else:
                continue
            draws += share if weights is None else share * weights[index]
        if weights is None:
            return draws / len(worlds)
        total = sum(weights)
        return draws / total if total > 0 else 0.0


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


def outcome_adjustment(probability, lead, value, weights):
    """safe_v14: a repetition draw (value 0) replaces the expected result of playing on in the share
    `probability` of worlds. The expected result comes from the material LEDGER, tanh(lead /
    pimc_scale), not from the move's PIMC value: with rel_eval=1 that value is the material change
    since the root (about 0 for a quiet move), which made safe_v10's rule (ev_adjustment) almost
    never fire (A414 game 8: 11 ahead, P 0.79, penalty 0.026). Only when the LEDGER says we are
    clearly ahead (lead >= repeat_lead; Codex 418v: a high relative search value does not mean we are
    ahead, e.g. 10 behind with a good capture coming); `value` is not used. Never a bonus when worse
    (view keys: a repeated view is a real repetition in about half the cases when ahead, almost never
    when even or behind). Accepted trade-off (Codex 418v): a false repetition can make the bot pick a
    move the search likes a little less (e.g. lead 11, P 0.79: penalty 1.57 = a PIMC value 0.39 lower);
    with about half the views real, the expected cost of a real draw there is about 1.4."""
    if probability <= 0 or weights['repeat_ev'] <= 0:
        return 0.0
    threshold = weights['repeat_lead']
    if lead < threshold:
        return 0.0
    outcome = math.tanh(lead / max(0.001, weights['pimc_scale']))
    return -weights['repeat_ev'] * weights['pimc_weight'] * probability * outcome


def ev_adjustment(probability, lead, value, weights):
    """safe_v10: a repetition draw replaces the move's value by 0 in the share `probability` of
    worlds, so the combined score (rule + pimc_weight x value) drops by
    repeat_ev x pimc_weight x probability x value. Only when we are clearly better (the same gate
    as safe_v9's penalty: material lead >= repeat_lead, or search value >= tanh(repeat_lead /
    pimc_scale)), never a bonus when worse: the keys see only our pieces and the visible enemy
    pieces, and a view that repeats is a real (referee) repetition in about half the cases when
    we are >= 2 points ahead, but in 0-5% of the cases when even or behind (A411 + A412 replays,
    Codex 414v). Without a search value (None) the material lead stands in for it, on the
    search's own scale tanh(lead / pimc_scale). This is the move's aggregate value, not a
    per-world replacement (Codex 414v): the repeating worlds may be worth more or less."""
    if probability <= 0 or weights['repeat_ev'] <= 0:
        return 0.0
    scale = max(0.001, weights['pimc_scale'])
    threshold = weights['repeat_lead']
    if not (lead >= threshold or (value is not None and value >= math.tanh(threshold / scale))):
        return 0.0
    if value is None:
        value = math.tanh(lead / scale)
    if value <= 0:
        return 0.0
    return -weights['repeat_ev'] * weights['pimc_weight'] * probability * value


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
