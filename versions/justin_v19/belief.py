"""Belief tracking: keep in mind a set of "possible true boards", called particles.

Why we need it: safe_v1 only looks at what it sees right now; to it, unseen pieces simply "do not exist". But a lot of information can actually
be inferred. For example, if our queen was captured on c7, then an enemy piece must be standing on c7.

How it works (matching the "information sets" taught in L07):
  - At the start the true board is known (the standard starting position), so at first there is only 1 particle.
  - Every ply we receive one view. When a view arrives:
      the last move was ours            → play the same move on every particle;
      the last move was the opponent's  → expand each particle by all of the opponent's legal moves (one becomes many).
    Then keep only the particles for which "if this were the true board, the referee would send us exactly the same view".
  - "The game is still going on" is itself evidence: any particle that would end the game on the spot must be false.
  - When there are too many particles, keep max_particles of them at random and put the extra ones in "reserve". If all are ruled out
    (the true board was lost in an earlier random sample), first retry with the reserve particles; if that still fails, "repair"
    the previous batch of particles (keep their guesses about the pieces in the fog, and move only the pieces that clash with the new view);
    only as a last resort, rebuild fully at random from the known information.
  - The "ledger" needed for rebuilding (what we have captured, the minimum number of opponent promotions, whether we can still castle)
    is inferred only from the views, without reading the particles. So even if the particles are all gone for a while, the ledger will not go wrong.

For speed, views are compared using "bitboards" (one 64-bit integer stands for the 64 squares).

safe_v5 (opponent model, move_model != None): every particle has a weight (self.weights, parallel
to self.particles, sum 1 after every observe). After the opponent's move, child weight = parent
weight x pi(move | parent); after our move, children keep their parent's weight; children that are
the same board add their weights. Parents are expanded heaviest first, and _keep uses systematic
resampling instead of a uniform shuffle. move_model=None runs the safe_v4 code unchanged, with
equal weights. With unequal weights, sample() and sample_weighted() give systematic draws in random
order (repeats allowed), so every prefix of them is a fair sample of the belief.
"""
import math
import random
import sys
import time
from collections import Counter

import chess

from referee import FowBoard
from uniform_random import infer_en_passant

PIECE_TYPES = range(1, 7)  # PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING
OFFICERS = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
START_MATERIAL = Counter({chess.PAWN: 8, chess.KNIGHT: 2, chess.BISHOP: 2,
                          chess.ROOK: 2, chess.QUEEN: 1, chess.KING: 1})
RESCUE_SECONDS = 0.25      # after the main update has used up its time, each rescue step may still take this long...
MIN_RESCUE_SECONDS = 0.03  # ...it is shortened when only a few seconds are left on the clock, but never below this (see rescue_slice)
CHECK_KEEP = 0.4           # in a fully random rebuild, keep only 40% of the boards where "our king is being attacked by a piece in the fog" (see _phantom_check)


def rescue_slice(budget):
    """After the main update's time is used up, how much longer each rescue step may run (if the original limit is later, use the original limit).
    Normally it is RESCUE_SECONDS; when this update's budget is even smaller (only a few seconds left on the clock), the rescue steps are shortened too,
    so that the rescue steps together do not take several times longer than the budget itself."""
    if budget is None:
        return RESCUE_SECONDS
    return min(RESCUE_SECONDS, max(MIN_RESCUE_SECONDS, budget))


def board_key(board):
    """The position's "ID card", used to remove duplicates: identical positions are kept only once.

    Note that it does not include the 50-move counter (halfmove_clock): the same position can have several histories,
    with different counters. When removing duplicates, we take the smallest counter (see _add).

    The en passant square counts only when "a pawn really can capture" (the referee does the same when it checks threefold repetition). python-chess
    records this square every time a pawn moves two squares, even when no pawn next to it can capture; without this handling, the same position would,
    because of a different history (whether the last move was a two-square pawn move), get two ID cards and be counted twice among the particles."""
    ep = board.ep_square
    if ep is not None and not any(board.generate_pseudo_legal_ep()):
        ep = None
    return (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
            board.occupied_co[chess.WHITE], board.turn, board.castling_rights, ep)


class ViewMasks:
    """Turn the 64-character view into bitboards, for fast comparison."""

    def __init__(self, view):
        self.view = view
        self.visible = 0
        self.empty = 0
        self.pieces = {(color, pt): 0 for color in chess.COLORS for pt in PIECE_TYPES}
        for square, char in enumerate(view):
            if char == '?':
                continue
            bit = chess.BB_SQUARES[square]
            self.visible |= bit
            if char == '-':
                self.empty |= bit
            else:
                piece = chess.Piece.from_symbol(char)
                self.pieces[(piece.color, piece.piece_type)] |= bit

    def mismatch(self, board):
        """The visible squares where board and the view disagree (as a bitboard)."""
        bad = board.occupied & self.empty
        for (color, pt), mask in self.pieces.items():
            bad |= (board.pieces_mask(pt, color) ^ mask) & self.visible
        return bad


def visible_mask(board, side):
    """Which squares side can see on board. Exactly the same as the referee's observation(), only faster.

    safe_v13: straight from the bitboards, without making Move objects (in safe_v12 this was a third
    of the belief update's time). The result is exactly that of visible_mask_moves (the safe_v12
    code, kept below; test_v13 compares them on random positions with castling and en passant):
    own pieces; for every non-pawn piece its attacks, read from python-chess's attack tables as
    Board.attacks_mask does (the pseudo-legal targets are the attacks minus own pieces, which are
    visible anyway); pawn captures onto enemy pieces, single and double pushes;
    en passant only for the side to move (also shows the passed pawn); castling targets are always
    seen anyway (see the end)."""
    own = board.occupied_co[side]
    occupied = board.occupied
    mask = own
    for square in chess.scan_forward(own & board.knights):
        mask |= chess.BB_KNIGHT_ATTACKS[square]
    for square in chess.scan_forward(own & board.kings):
        mask |= chess.BB_KING_ATTACKS[square]
    for square in chess.scan_forward(own & (board.bishops | board.queens)):
        mask |= chess.BB_DIAG_ATTACKS[square][chess.BB_DIAG_MASKS[square] & occupied]
    for square in chess.scan_forward(own & (board.rooks | board.queens)):
        mask |= (chess.BB_RANK_ATTACKS[square][chess.BB_RANK_MASKS[square] & occupied]
                 | chess.BB_FILE_ATTACKS[square][chess.BB_FILE_MASKS[square] & occupied])
    pawns = own & board.pawns
    if pawns:
        enemy = board.occupied_co[not side]
        if side == chess.WHITE:
            mask |= (((pawns & ~chess.BB_FILE_A) << 7) | ((pawns & ~chess.BB_FILE_H) << 9)) & enemy
            single = (pawns << 8) & ~occupied & chess.BB_ALL
            mask |= single | ((single << 8) & ~occupied & (chess.BB_RANK_3 | chess.BB_RANK_4))
        else:
            mask |= (((pawns & ~chess.BB_FILE_A) >> 9) | ((pawns & ~chess.BB_FILE_H) >> 7)) & enemy
            single = (pawns >> 8) & ~occupied
            mask |= single | ((single >> 8) & ~occupied & (chess.BB_RANK_6 | chess.BB_RANK_5))
        ep = board.ep_square
        if (ep and side == board.turn and not chess.BB_SQUARES[ep] & occupied
                and pawns & chess.BB_PAWN_ATTACKS[not side][ep]
                & chess.BB_RANKS[4 if side == chess.WHITE else 3]):
            mask |= chess.BB_SQUARES[ep] | chess.BB_SQUARES[ep - 8 if side == chess.WHITE else ep + 8]
    # Castling adds nothing: FowBoard castles only with our rook on h1/a1 (h8/a8) and the squares up
    # to the king empty, so that rook already sees the target g1 (c1). The mutation check found the
    # castling code here could never change the result, so it was removed (test_v13 compares this
    # function with the move-based one and with the referee, castling positions included).
    return mask


def visible_mask_moves(board, side):
    """safe_v12's visible_mask (from the moves), kept as the reference for test_v13."""
    saved_turn, saved_ep = board.turn, board.ep_square
    if side != board.turn:
        board.ep_square = None  # en passant belongs only to the side to move
    board.turn = side
    try:
        mask = board.occupied_co[side]
        for move in board.generate_pseudo_legal_moves():
            mask |= chess.BB_SQUARES[move.to_square]
            if board.is_en_passant(move):
                mask |= chess.BB_SQUARES[move.to_square - 8 if side == chess.WHITE else move.to_square + 8]
    finally:
        board.turn, board.ep_square = saved_turn, saved_ep
    return mask


def game_over(board, check_clock=True):
    """A simplified version of the referee's outcome() (without threefold repetition): whether the game is already over in this position."""
    king = board.king(not board.turn)
    if king is None or board.is_attacked_by(board.turn, king):
        return True  # the side to move can already capture the enemy king
    if check_clock and board.halfmove_clock >= 100:
        return True  # 50-move rule
    return next(iter(board.generate_pseudo_legal_moves()), None) is None  # no move to play


def changed_squares(board, move):
    """Which squares a move changes (including the rook's squares in castling and the captured pawn in en passant)."""
    mask = chess.BB_SQUARES[move.from_square] | chess.BB_SQUARES[move.to_square]
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        files = (7, 5) if move.to_square > move.from_square else (0, 3)
        mask |= chess.BB_SQUARES[chess.square(files[0], rank)] | chess.BB_SQUARES[chess.square(files[1], rank)]
    elif board.is_en_passant(move):
        mask |= chess.BB_SQUARES[move.to_square + (-8 if board.turn == chess.WHITE else 8)]
    return mask


def enemy_counts(view, enemy):
    """Enemy pieces visible in the view: type → count."""
    counts = Counter()
    for char in view:
        if char not in '?-':
            piece = chess.Piece.from_symbol(char)
            if piece.color == enemy:
                counts[piece.piece_type] += 1
    return counts


class BeliefTracker:
    """Our side's (side) "belief" about the true board: a set of particles that agree with all the views."""

    def __init__(self, side, max_particles=300, reserve_size=1500, rng=None, repair=True,
                 keep_reserve=False, stratify=False, move_model=None):
        self.side = side
        # safe_v5: move_model(board) -> [(move, probability)] over ALL pseudo-legal moves of the
        # side to move (the opponent). None = safe_v4 (every consistent child counts once).
        self.move_model = move_model
        self.model_failures = 0    # model errors; the first one switches the model off (see _model_failed)
        self.max_particles = max_particles
        self.reserve_size = reserve_size
        self.rng = rng or random.Random()
        self.repair = repair              # when all particles are gone: first repair the old particles (True), or rebuild at random right away (False)
        self.keep_reserve = keep_reserve  # after we move, update the reserve particles too (False: throw the reserve particles away)
        self.stratify = stratify
        self.hard_deadline = None  # v4 whole-turn ceiling; None preserves v3.
        self.particles = []
        self.weights = []          # safe_v5: one weight per particle, sum 1 (equal without a model)
        self.shares = []           # exact share of the whole posterior per particle, before resampling
        self.reserve = []
        self.reserve_weights = []  # one per reserve board, as a share of the whole posterior
        self.templates = []        # the latest non-empty batch of particles: used to "repair" when the particles are all gone
        self.ply = -1
        self.view = None           # the latest view received
        self.our_move = None       # the move we just played, to use when the next view arrives
        self.rescue_seconds = RESCUE_SECONDS  # in this update, how much longer each rescue step may run (see rescue_slice)
        # Ledger: inferred only from the views, without reading the particles
        self.captured = Counter()  # enemy pieces we have captured: type → count (as each looked when we captured it)
        self.promoted = Counter()  # the minimum number of enemy pawns that promoted to this piece type (we see more of them than "original - captured")
        rank = 0 if side == chess.WHITE else 7
        self.our_rights = chess.BB_SQUARES[chess.square(0, rank)] | chess.BB_SQUARES[chess.square(7, rank)]
        # Statistics
        self.consistent_count = 0  # how many particles matched in total after the latest filtering, before sampling
        self.depletions = 0        # number of times all particles were wiped out
        self.repairs = 0           # number of times we recovered by repairing old particles
        self.regenerations = 0     # number of times we recovered only through a random rebuild
        self.timeouts = 0          # number of times we did not finish expanding all particles because time ran out

    # ---------- Public interface ----------

    def record_our_move(self, move):
        """We just played move. When the next view arrives, this move will be played on every particle."""
        self.our_move = move
        if self.view is not None and self.view[move.from_square] in 'Kk':
            self.our_rights = 0                                  # the king has moved: no more castling on either side
        self.our_rights &= ~chess.BB_SQUARES[move.from_square]  # a rook has moved: no more castling on this side

    def observe(self, view, deadline=None, hard_deadline=None):
        """Receive a view (one per ply) and update the particles. deadline is the time limit (time.monotonic()).

        deadline is a "soft" limit: if matching particles have already been found, stop when time is up; if none has been found yet, keep going for up to
        twice the budget more (the hard limit). After a total wipe-out, each rescue step still gets rescue_slice() seconds."""
        self.ply += 1
        started = time.monotonic()
        self.hard_deadline = hard_deadline
        our_move, self.our_move = self.our_move, None  # the move we just played is used only once, with this view
        previous, self.view = self.view, view
        masks = ViewMasks(view)
        budget = None if deadline is None else max(0.0, deadline - started)
        self.rescue_seconds = rescue_slice(budget)
        hard = None if deadline is None else deadline + max(self.rescue_seconds, 2 * budget)
        if hard_deadline is not None:
            hard = hard_deadline if hard is None else min(hard, hard_deadline)
        mass = None  # safe_v5: weights parallel to found (None = equal weights, the safe_v4 path)
        if self.move_model is not None:
            found, mass = self._weighted_step(previous, our_move, masks, deadline, hard)
        elif self.ply == 0:
            start = FowBoard()
            found = [start] if self._consistent(start, masks) else []
        elif self._last_mover() == self.side:
            self._count_capture(previous, our_move)
            parents = self.particles + self.reserve if self.keep_reserve else self.particles
            found = self._after_our_move(parents, masks, our_move)
            if not found and self.reserve and not self.keep_reserve:
                found = self._after_our_move(self.reserve, masks, our_move)
        else:
            found = self._after_opponent_move(self.particles, masks, deadline, hard)
            # When keep_reserve is off (the default), the reserve particles are thrown away after we move (see _keep),
            # so when we get here the reserve is almost always empty: this retry only helps when keep_reserve is on.
            if not found and self.reserve:
                rescue = self._rescue(deadline)
                found = self._after_opponent_move(self.reserve, masks, rescue, rescue)
        self._update_ledger(view)
        if not found:
            mass = None  # repaired or rebuilt particles get equal weights
            self.depletions += 1
            ep_options = self._rebuild_ep_options(previous, view, our_move)
            templates = self.particles or self.reserve or self.templates
            if self.repair and templates:
                found = self._regenerate(masks, self._rescue(deadline), ep_options, templates)
                if found:
                    self.repairs += 1
            if not found:
                found = self._regenerate(masks, self._rescue(deadline), ep_options)
                if found:
                    self.regenerations += 1
        self._keep(found, mass)

    def sample(self, k):
        """Take at most k particles at random, for use when making a decision.

        safe_v5: with unequal weights, k systematic draws in random order (repeats allowed):
        every particle appears floor or ceil of k x its weight times, also when there are at most
        k particles. With equal weights this is exactly the safe_v4 code (same boards, same RNG
        use). A sampling error never escapes: it switches the weights off (_sampler_failed)."""
        weights = self._weights()
        if not self._equal(weights):
            try:
                return [self.particles[index] for index in self._draws(weights, k)]
            except Exception as error:
                self._sampler_failed(error)
        if len(self.particles) <= k:
            return list(self.particles)
        if self.stratify:
            return self._stratified(self.particles, k)[0]
        return self.rng.sample(self.particles, k)

    def sample_weighted(self, k):
        """PIMC worlds: [(board, weight)], weights sum to 1.

        Equal weights (no model, or right after a rebuild): exactly sample(k), each board with
        weight 1/len, so safe_v4's worlds, their order and the RNG use stay the same.
        Otherwise: k systematic draws in random order, each with weight 1/k. A board appears
        floor or ceil of k x its weight times (the same object each time), so a search that stops
        early has a fair sample of the belief, not just its heaviest boards; Search(reuse=True)
        searches a repeated board once. A sampling error never escapes (see sample)."""
        weights = self._weights()
        if not self._equal(weights):
            try:
                draws = self._draws(weights, max(1, int(k)))
                return [(self.particles[index], 1.0 / len(draws)) for index in draws]
            except Exception as error:
                self._sampler_failed(error)
        boards = self.sample(k)
        return [(board, 1.0 / len(boards)) for board in boards]

    def weighted(self):
        """True when the particle weights differ (opponent model on). The draws of
        sample_weighted always have equal weights (1/k each), so ask the belief, not the worlds."""
        weights = self._weights()
        return bool(weights) and not self._equal(weights)

    def weighted_particles(self):
        """Every particle with its weight (sum 1); random order when the weights are unequal.

        safe_v5, for the cheap PIMC risk filter (Codex review): the k draws of sample_weighted
        round each weight to a multiple of 1/k, so a 2.01% risk could pass the 2% filter, and the
        4 draws at the critical clock can miss a 10% danger completely. The random order keeps a
        deadline-cut prefix a fair sample. self.rng is used only when the weights are unequal,
        so safe_v4's RNG use (opp_model=0) does not change."""
        weights = self._weights()
        pairs = list(zip(self.particles, weights))
        if not self._equal(weights):
            self.rng.shuffle(pairs)
        return pairs

    def square_probabilities(self):
        """The probability that each square "has an enemy piece", and the probability of the enemy king on each square (for pictures and analysis).
        safe_v5: weighted by the particle weights."""
        enemy = not self.side
        occupied, kings = [0.0] * 64, [0.0] * 64
        if not self.particles:
            return occupied, kings
        for board, share in zip(self.particles, self._weights()):
            for square in chess.SquareSet(board.occupied_co[enemy]):
                occupied[square] += share
            king = board.king(enemy)
            if king is not None:
                kings[king] += share
        return occupied, kings

    # ---------- Internal steps ----------

    def _last_mover(self):
        """Which side just played the last move (ply 1 is after White's move)."""
        return chess.WHITE if (self.ply - 1) % 2 == 0 else chess.BLACK

    def _rescue(self, deadline):
        """Time limit for a rescue step: the original limit, but at least rescue_seconds seconds from now."""
        rescue = None if deadline is None else max(deadline, time.monotonic() + self.rescue_seconds)
        if self.hard_deadline is not None:
            return self.hard_deadline if rescue is None else min(rescue, self.hard_deadline)
        return rescue

    def _consistent(self, board, masks, check_clock=True):
        """Does this particle match the view? (visible squares match + the visible area is the same + the game is not over)"""
        return (not masks.mismatch(board)
                and visible_mask(board, self.side) == masks.visible
                and not game_over(board, check_clock))

    def _count_capture(self, previous, move):
        """If our last move (move) captured a piece, record what it captured.

        The captured piece is always visible when we move (we only move onto squares we can see), so looking only at
        the view before our move, previous, is enough; no particles are needed."""
        if move is None or previous is None:
            return
        target = previous[move.to_square]
        if target not in '?-':
            piece = chess.Piece.from_symbol(target)
            if piece.color != self.side:
                self.captured[piece.piece_type] += 1
        elif (previous[move.from_square] in 'Pp'
              and chess.square_file(move.from_square) != chess.square_file(move.to_square)):
            self.captured[chess.PAWN] += 1  # pawn moved diagonally onto an empty square: en passant capture

    def _update_ledger(self, view):
        """Update the ledger from the new view: our castling rights, and the minimum number of promotions the opponent has made."""
        rank = 0 if self.side == chess.WHITE else 7
        king, rook = ('K', 'R') if self.side == chess.WHITE else ('k', 'r')
        if view[chess.square(4, rank)] != king:
            self.our_rights = 0
        for file in (0, 7):
            square = chess.square(file, rank)
            if view[square] != rook:
                self.our_rights &= ~chess.BB_SQUARES[square]  # rook is not on its start square (captured or moved away)
        visible = enemy_counts(view, not self.side)
        for pt in OFFICERS:
            # e.g. we see 2 black queens at once and have never captured a black queen: the extra one must come from a pawn promotion
            surplus = visible[pt] + self.captured[pt] - START_MATERIAL[pt]
            if surplus > self.promoted[pt]:
                self.promoted[pt] = surplus

    def _hidden_material(self, view):
        """Which enemy pieces should still be hiding in the fog: type → count."""
        visible = enemy_counts(view, not self.side)
        hidden = Counter()
        for pt in OFFICERS:
            alive = START_MATERIAL[pt] + self.promoted[pt] - self.captured[pt]
            hidden[pt] = max(0, alive - visible[pt])
        pawns = START_MATERIAL[chess.PAWN] - self.captured[chess.PAWN] - sum(self.promoted.values())
        hidden[chess.PAWN] = max(0, pawns - visible[chess.PAWN])
        hidden[chess.KING] = 0 if visible[chess.KING] else 1
        return +hidden  # drop the types whose count is 0

    def _add(self, best, child, masks, key=None):
        """Put child into best (position ID → consistent particle; inconsistent ones are stored as None, so they are not checked again).
        Return whether this call "newly found a particle that will be kept in the end" (consistent, and 50-move count < 100).
        After the time is up, we may stop early only if we have really found a particle that will be kept (see _after_opponent_move).

        When the same position has several histories, keep the smallest 50-move count: the count of the true history is never smaller,
        so this never wrongly rejects the true board. The 50-move rule is checked at the end (see _survivors).
        key: board_key(child) if the caller already has it (safe_v5 weighted path)."""
        if key is None:
            key = board_key(child)
        if key in best:
            old = best[key]
            if old is not None and child.halfmove_clock < old.halfmove_clock:
                revived = old.halfmove_clock >= 100 > child.halfmove_clock  # was going to be thrown away, now it can stay
                old.halfmove_clock = child.halfmove_clock
                return revived
            return False
        ok = self._consistent(child, masks, check_clock=False)
        best[key] = child if ok else None
        return ok and child.halfmove_clock < 100

    @staticmethod
    def _survivors(best):
        """Particles that are consistent and whose game has not ended by the 50-move rule."""
        return [board for board in best.values() if board is not None and board.halfmove_clock < 100]

    def _after_our_move(self, parents, masks, move):
        best = {}
        if move is None:
            return []
        for parent in parents:
            if self.hard_deadline is not None and time.monotonic() >= self.hard_deadline:
                self.timeouts += 1
                break
            if not parent.is_pseudo_legal(move):
                continue
            child = parent.copy(stack=False)
            child.push(move)
            self._add(best, child, masks)  # after the move, particles that were different may become the same position
        return self._survivors(best)

    def _after_opponent_move(self, parents, masks, deadline, hard_deadline=None):
        best = {}
        hits = 0
        for index, parent in enumerate(parents):
            if deadline is not None and index % 8 == 0:
                now = time.monotonic()
                if now > deadline and (hits or hard_deadline is None or now > hard_deadline):
                    self.timeouts += 1
                    break
            # The opponent made only one move, which changes at most 4 squares. If, on the visible squares, this particle's
            # differences from the view cannot all be "fixed" by a single move, the whole particle can be skipped.
            must_change = masks.mismatch(parent)
            if chess.popcount(must_change) > 4:
                continue
            for move in parent.generate_pseudo_legal_moves():
                if self.hard_deadline is not None and time.monotonic() >= self.hard_deadline:
                    self.timeouts += 1
                    return self._survivors(best)
                if must_change & ~changed_squares(parent, move):
                    continue
                child = parent.copy(stack=False)
                child.push(move)
                hits += self._add(best, child, masks)
        return self._survivors(best)

    def _keep(self, found, mass=None):
        """If there are too many particles, keep a random part of them and put the rest in reserve.

        safe_v5: mass = weights parallel to found (any positive scale) -> _keep_weighted.
        mass=None is the safe_v4 code; the particles then get equal weights."""
        if mass is not None:
            self._keep_weighted(found, mass)
            return
        self.consistent_count = len(found)
        if len(found) > self.max_particles:
            if self.stratify:
                self.particles, rest = self._stratified(found, self.max_particles)
                self.reserve = rest[:self.reserve_size]
            else:
                self.rng.shuffle(found)
                self.particles = found[:self.max_particles]
                self.reserve = found[self.max_particles:self.max_particles + self.reserve_size]
        else:
            self.particles, self.reserve = found, []
        if self.particles:
            self.templates = self.particles
        count = len(self.particles)
        self.weights = [1.0 / count] * count if count else []
        share = 1.0 / len(found) if found else 0.0  # every found board weighs the same
        self.shares = [share] * count
        self.reserve_weights = [share] * len(self.reserve)

    def _stratified(self, found, size):
        """Cover queen configurations first, then rook squares, then random fill.

        This deliberately trades uniform posterior sampling for coverage. It
        cannot recover a square absent from every surviving particle. OFF by
        default until measured. Index sets also handle duplicate board objects.
        """
        pool = list(found)
        self.rng.shuffle(pool)
        queen_groups, rook_groups, rooks = {}, {}, []
        for index, board in enumerate(pool):
            enemy = board.occupied_co[not self.side]
            queen_groups.setdefault(board.queens & enemy, []).append(index)
            squares = set(chess.SquareSet(board.rooks & enemy))
            rooks.append(squares)
            for square in squares:
                rook_groups.setdefault(square, []).append(index)
        selected, taken, covered = [], set(), set()

        def take(group):
            options = [index for index in group if index not in taken]
            if options and len(selected) < size:
                index = max(options, key=lambda i: len(rooks[i] - covered))
                selected.append(index)
                taken.add(index)
                covered.update(rooks[index])

        for group in sorted(queen_groups.values(), key=len):
            take(group)
        for square, group in sorted(rook_groups.items(), key=lambda item: len(item[1])):
            if square not in covered:
                take(group)
        for index in range(len(pool)):
            if len(selected) >= size:
                break
            if index not in taken:
                selected.append(index)
                taken.add(index)
        return [pool[i] for i in selected], [b for i, b in enumerate(pool) if i not in taken]

    def _ep_candidates(self, view):
        """When it is our turn: possible target squares in the view for "the enemy pawn just moved two squares and we can capture en passant"."""
        ours, theirs = ('P', 'p') if self.side == chess.WHITE else ('p', 'P')
        pawn_rank, middle_rank, start_rank = (4, 5, 6) if self.side == chess.WHITE else (3, 2, 1)
        squares = []
        for file in range(8):
            if (view[chess.square(file, pawn_rank)] == theirs
                    and view[chess.square(file, middle_rank)] == '-'
                    and view[chess.square(file, start_rank)] in '?-'
                    and any(0 <= f <= 7 and view[chess.square(f, pawn_rank)] == ours
                            for f in (file - 1, file + 1))):
                squares.append(chess.square(file, middle_rank))
        return squares

    def _rebuild_ep_options(self, previous, view, our_move):
        """Which "en passant squares" a rebuilt board should try (None means none), tried in order.

        If we moved last: if our pawn just moved two squares, the referee's board always records the square in between
        (python-chess always records it). Rebuilt boards must record it too, or no particle can explain an en passant capture by the opponent.
        If the opponent moved last: if the two views (before and after) prove that the enemy pawn just moved two squares (infer_en_passant,
        which we also use to generate our own moves), use only that square; if not proved, first try "none", then the squares that look possible."""
        if self._last_mover() == self.side:
            if (our_move is not None and view[our_move.to_square] in 'Pp'
                    and abs(our_move.to_square - our_move.from_square) == 16):
                return [(our_move.from_square + our_move.to_square) // 2]
            return [None]
        try:
            proven = infer_en_passant(previous, view, self.side)
        except ValueError:
            proven = None
        return [proven] if proven is not None else [None] + self._ep_candidates(view)

    def _phantom_check(self, board):
        """With fully random placement, "a piece in the fog attacks our king" happens 2-3 times more often than in real games (in real games
        this can only be caused by the opponent's last move). Such boards are kept only with probability CHECK_KEEP."""
        king = board.king(self.side)
        return (king is not None and board.is_attacked_by(not self.side, king)
                and self.rng.random() >= CHECK_KEEP)

    def _regenerate(self, masks, deadline, ep_options=(None,), templates=None, attempts=4000):
        """All particles are gone: using the view and the ledger, place the unseen enemy pieces into the fog to rebuild a batch of particles.

        templates is the previous batch of particles ("repair" mode): each new particle copies one old particle; the old particle's pieces
        that were hidden in the fog and are still '?' now stay in place if possible (especially the enemy king); only the extra pieces
        are removed, and the missing ones are added at random into the fog. When templates is empty, the placement is fully random.

        Constraints: if the square in front of our pawn is '?', an enemy piece must be blocking it; if a square diagonally ahead of our pawn is '?',
        there must be no enemy piece there (otherwise we could capture it and would see it). The rest is left to the _consistent check.
        ep_options are the "en passant squares" to try (see _rebuild_ep_options); for each placement, keep the first one that is consistent.
        """
        view, side, enemy = masks.view, self.side, not self.side
        base = FowBoard(None)
        for square, char in enumerate(view):
            if char not in '?-':
                base.set_piece_at(square, chess.Piece.from_symbol(char))
        hidden = self._hidden_material(view)
        pieces = [pt for pt, count in hidden.items() for _ in range(count)]
        unknown = [square for square, char in enumerate(view) if char == '?']

        required, forbidden = set(), set()
        forward = 8 if side == chess.WHITE else -8
        start_rank = 1 if side == chess.WHITE else 6
        for square in base.pieces(chess.PAWN, side):
            ahead = square + forward
            if not 0 <= ahead < 64:
                continue
            if view[ahead] == '?':
                required.add(ahead)  # pawn is blocked: there must be an enemy piece in front of it
            elif (view[ahead] == '-' and chess.square_rank(square) == start_rank
                  and view[ahead + forward] == '?'):
                required.add(ahead + forward)  # pawn cannot move two squares: there must be an enemy piece on the second square
            for file in (chess.square_file(square) - 1, chess.square_file(square) + 1):
                if 0 <= file <= 7:
                    diagonal = chess.square(file, chess.square_rank(ahead))
                    if view[diagonal] == '?':
                        forbidden.add(diagonal)  # pawn cannot capture there: there must be no enemy piece there
        required -= forbidden
        free = [square for square in unknown if square not in forbidden and square not in required]
        need = len(pieces) - len(required)
        if need < 0 or need > len(free):
            return []

        turn = chess.WHITE if self.ply % 2 == 0 else chess.BLACK
        templates = list(templates or [])
        self.rng.shuffle(templates)
        found, seen = [], set()
        for attempt in range(attempts if not templates else 3 * len(templates)):
            if self.hard_deadline is not None and time.monotonic() >= self.hard_deadline:
                break
            if deadline is not None and attempt % 50 == 0 and time.monotonic() > deadline:
                break
            if templates:
                placed = self._place_like(templates[attempt % len(templates)],
                                          view, enemy, hidden, required, forbidden)
            else:
                self.rng.shuffle(pieces)
                placed = list(zip(list(required) + self.rng.sample(free, need), pieces))
            if placed is None or any(pt == chess.PAWN and chess.square_rank(square) in (0, 7)
                                     for square, pt in placed):
                continue
            board = base.copy(stack=False)
            board.turn = turn
            for square, pt in placed:
                board.set_piece_at(square, chess.Piece(pt, enemy))
            board.castling_rights = self.our_rights | self._natural_rights(board, enemy)
            if not templates and turn == side and self._phantom_check(board):
                continue
            for ep in ep_options:
                board.ep_square = ep
                key = board_key(board)
                if key in seen:
                    continue
                seen.add(key)
                if self._consistent(board, masks):
                    found.append(board)
                    break
            if len(found) >= self.max_particles:
                break
        return found

    def _place_like(self, template, view, enemy, hidden, required, forbidden):
        """Place the enemy pieces in the fog by copying the old particle template. Return [(square, piece type)]; return None if it cannot be done."""
        budget = Counter(hidden)
        placed, taken = [], set()
        squares = list(chess.SquareSet(template.occupied_co[enemy]))
        self.rng.shuffle(squares)
        squares.sort(key=lambda square: square not in required)  # pieces already standing on "must have a piece" squares are kept first
        for square in squares:  # 1) pieces hidden in the fog in the old particle and still in the fog now: stay in place
            pt = template.piece_type_at(square)
            if view[square] == '?' and square not in forbidden and budget[pt] > 0:
                placed.append((square, pt))
                taken.add(square)
                budget[pt] -= 1
        leftovers = [pt for pt, count in budget.items() for _ in range(count)]
        self.rng.shuffle(leftovers)
        for square in required - taken:  # 2) a square that must have a piece is still empty: fill it with a piece
            if leftovers:
                placed.append((square, leftovers.pop()))
            else:
                # No extra pieces: most likely the opponent just moved a piece here (e.g. in front of our pawn, to block it).
                # Move one of the pieces that stayed in place over here, instead of giving up this old particle.
                index = self._mover(template, placed, square, required, enemy)
                if index is None:
                    return None
                old_square, pt = placed.pop(index)
                taken.discard(old_square)
                placed.append((square, pt))
            taken.add(square)
        free = [sq for sq, ch in enumerate(view)
                if ch == '?' and sq not in forbidden and sq not in taken]
        if len(leftovers) > len(free):
            return None
        return placed + list(zip(self.rng.sample(free, len(leftovers)), leftovers))  # 3) add the missing ones at random

    def _mover(self, template, placed, square, required, enemy):
        """Pick a piece in placed to move onto square; return its index in placed, or None if none can be picked.

        Prefer a piece that can reach square in one move in the old particle (the king included); if there is none, pick any piece, but not the king
        (the king's location is the most valuable information, so we do not let it "teleport"). A pawn cannot be moved to rank 1 or rank 8."""
        board = template.copy(stack=False)
        board.turn, board.ep_square = enemy, None
        reach = {move.from_square
                 for move in board.generate_pseudo_legal_moves(to_mask=chess.BB_SQUARES[square])}
        back_rank = chess.square_rank(square) in (0, 7)
        options = [i for i, (sq, pt) in enumerate(placed)
                   if sq not in required and not (back_rank and pt == chess.PAWN)]
        near = [i for i in options if placed[i][0] in reach]
        far = [i for i in options if placed[i][1] != chess.KING]
        choices = near or far
        return self.rng.choice(choices) if choices else None

    @staticmethod
    def _natural_rights(board, color):
        """Guess the opponent's castling rights when rebuilding: if the king and rook are still on their start squares, assume they can still castle."""
        rank = 0 if color == chess.WHITE else 7
        rights = 0
        if board.piece_at(chess.square(4, rank)) == chess.Piece(chess.KING, color):
            for file in (0, 7):
                if board.piece_at(chess.square(file, rank)) == chess.Piece(chess.ROOK, color):
                    rights |= chess.BB_SQUARES[chess.square(file, rank)]
        return rights

    # ---------- safe_v5: weighted belief (only used when move_model is not None) ----------

    def _weights(self):
        """Weights parallel to self.particles. Equal weights when they are missing or do not
        match (a caller such as bot.update_belief or a test set self.particles directly)."""
        count = len(self.particles)
        if len(self.weights) == count:
            return self.weights
        return [1.0 / count] * count if count else []

    def _reserve_weights(self):
        """Weights parallel to self.reserve, as a share of the whole posterior (see _keep_weighted).
        If they do not match, every reserve board weighs as much as an average particle."""
        if len(self.reserve_weights) == len(self.reserve):
            return self.reserve_weights
        if not self.reserve:
            return []
        share = 1.0 / (len(self.particles) + len(self.reserve))
        return [share] * len(self.reserve)

    def _shares(self):
        """Exact posterior shares parallel to self.particles, from before the resampling in
        _keep_weighted; the reserve holds the rest of the posterior (_reserve_weights). If they
        do not match, the particle weights scaled to the mass that the reserve does not hold."""
        if len(self.shares) == len(self.particles):
            return self.shares
        scale = max(0.0, 1.0 - sum(self._reserve_weights()))
        return [weight * scale for weight in self._weights()]

    @staticmethod
    def _equal(weights):
        return all(weight == weights[0] for weight in weights)

    @staticmethod
    def _heaviest_first(weights):
        """Indices by decreasing weight; equal weights keep their order (stable sort)."""
        return sorted(range(len(weights)), key=weights.__getitem__, reverse=True)

    def _weighted_step(self, previous, our_move, masks, deadline, hard):
        """The middle of observe() with weights: the same steps as the safe_v4 branches.
        Returns (boards, weights); the weights are not normalized yet."""
        if self.ply == 0:
            start = FowBoard()
            return ([start], [1.0]) if self._consistent(start, masks) else ([], [])
        if self._last_mover() == self.side:
            self._count_capture(previous, our_move)
            parents, weights = self.particles, self._weights()
            if self.keep_reserve and self.reserve:
                # Particles and reserve are disjoint parts of one posterior: use the exact shares.
                # The resampled weights (count / max_particles) already stand for the WHOLE
                # posterior, the unchosen boards included, so adding the reserve to them would
                # count the reserve's mass twice.
                parents = parents + self.reserve
                weights = list(self._shares()) + list(self._reserve_weights())
            found, mass = self._after_our_move_weighted(parents, weights, masks, our_move)
            if not found and self.reserve and not self.keep_reserve:
                found, mass = self._after_our_move_weighted(self.reserve, self._reserve_weights(),
                                                            masks, our_move)
            return found, mass
        found, mass = self._after_opponent_move_weighted(self.particles, self._weights(), masks,
                                                         deadline, hard)
        if not found and self.reserve:
            rescue = self._rescue(deadline)
            found, mass = self._after_opponent_move_weighted(self.reserve, self._reserve_weights(),
                                                             masks, rescue, rescue)
        return found, mass

    @staticmethod
    def _weighted_survivors(best, mass):
        """_survivors plus their weights (same order)."""
        found, weights = [], []
        for key, board in best.items():
            if board is not None and board.halfmove_clock < 100:
                found.append(board)
                weights.append(mass.get(key, 0.0))
        return found, weights

    def _after_our_move_weighted(self, parents, weights, masks, move):
        """_after_our_move with weights: a child keeps its parent's weight; the same board
        reached from several parents adds their weights. Heaviest parents go first.
        A child whose fifty-move count reached 100 would have ended the game: it adds no
        weight, even if the same board also comes with a lower count (see _add)."""
        best, mass = {}, {}
        if move is None:
            return [], []
        for index in self._heaviest_first(weights):
            if self.hard_deadline is not None and time.monotonic() >= self.hard_deadline:
                self.timeouts += 1
                break
            parent = parents[index]
            if not parent.is_pseudo_legal(move):
                continue
            child = parent.copy(stack=False)
            child.push(move)
            key = board_key(child)
            self._add(best, child, masks, key)
            if best[key] is not None and child.halfmove_clock < 100:
                mass[key] = mass.get(key, 0.0) + weights[index]
        return self._weighted_survivors(best, mass)

    def _after_opponent_move_weighted(self, parents, weights, masks, deadline, hard_deadline=None):
        """_after_opponent_move with weights: child weight = parent weight x pi(move | parent).

        The deadline rules are the same as in _after_opponent_move, but parents are expanded
        heaviest first, so a deadline drops the least likely ones. pi needs all moves of a
        parent, so it is computed only for parents with at least one consistent child (also
        for a parent cut short by the whole-turn ceiling). The same board reached in several
        ways adds the weights (the lowest fifty-move count stays, as in _add); a way that
        makes the count 100 would have ended the game and adds nothing."""
        best, mass = {}, {}
        hits = 0
        for rank, index in enumerate(self._heaviest_first(weights)):
            if deadline is not None and rank % 8 == 0:
                now = time.monotonic()
                if now > deadline and (hits or hard_deadline is None or now > hard_deadline):
                    self.timeouts += 1
                    break
            parent = parents[index]
            must_change = masks.mismatch(parent)
            if chess.popcount(must_change) > 4:
                continue
            consistent, expired, generated = [], False, set()
            for move in parent.generate_pseudo_legal_moves():
                if self.hard_deadline is not None and time.monotonic() >= self.hard_deadline:
                    self.timeouts += 1
                    expired = True
                    break
                generated.add(move)
                if must_change & ~changed_squares(parent, move):
                    continue
                child = parent.copy(stack=False)
                child.push(move)
                key = board_key(child)
                hits += self._add(best, child, masks, key)
                if best[key] is not None and child.halfmove_clock < 100:
                    consistent.append((move, key))
            if consistent:
                # A model that leaves out a move would inflate this parent's likelihood (Codex
                # review): check its moves against the full list (made again if the loop was cut).
                probabilities = self._move_probabilities(parent, None if expired else generated)
                if any(move not in probabilities for move, _ in consistent):
                    probabilities = self._model_failed(parent, 'a pseudo-legal move has no probability')
                for move, key in consistent:
                    mass[key] = mass.get(key, 0.0) + weights[index] * probabilities[move]
            if expired:
                break
        return self._weighted_survivors(best, mass)

    def _move_probabilities(self, board, expected=None):
        """{move: pi(move | board)} over all pseudo-legal moves of the side to move, sum 1.
        Uniform (1/N) once the model is off; a model error switches it off (_model_failed).
        expected: the set of pseudo-legal moves, if the caller has it (otherwise it is made here).
        A model that gives a move twice, leaves one out or adds one is an error too (Codex review)."""
        if self.move_model is not None:
            try:
                probabilities, total = {}, 0.0
                for move, probability in self.move_model(board):
                    if move in probabilities:
                        raise ValueError(f'two probabilities for {move}')
                    probability = float(probability)
                    if not 0.0 <= probability < math.inf:
                        raise ValueError(f'probability {probability!r} for {move}')
                    probabilities[move] = probability
                    total += probability
                if not 0.0 < total < math.inf:
                    raise ValueError(f'probabilities sum to {total!r}')
                if expected is None:
                    expected = set(board.generate_pseudo_legal_moves())
                if probabilities.keys() != expected:
                    raise ValueError(f'model moves differ from the {len(expected)} pseudo-legal moves')
                return {move: probability / total for move, probability in probabilities.items()}
            except Exception as error:
                return self._model_failed(board, repr(error))
        return self._uniform_probabilities(board)

    @staticmethod
    def _uniform_probabilities(board):
        moves = list(board.generate_pseudo_legal_moves())
        return dict.fromkeys(moves, 1.0 / len(moves)) if moves else {}

    def _model_failed(self, board, reason):
        """A model error must never stop the bot: switch the model off for the rest of the game
        (the next observe() runs the safe_v4 code), say so once on stderr, and use the uniform
        pi for the rest of this update."""
        self.model_failures += 1
        if self.move_model is not None:
            self.move_model = None
            print(f'[belief] opponent model failed ({reason}); safe_v4 belief from now on',
                  file=sys.stderr, flush=True)
        return self._uniform_probabilities(board)

    @staticmethod
    def _normalized(mass):
        total = sum(mass)
        if not 0.0 < total < math.inf:
            return [1.0 / len(mass)] * len(mass) if mass else []
        return [weight / total for weight in mass]

    def _systematic(self, weights, k):
        """Systematic resampling: k pointers spaced total/k apart after one random offset.
        Returns {index: count}. Every index gets floor or ceil of k * weight / total pointers
        (unbiased, low variance); a zero weight never gets one."""
        total = sum(weights)
        step = total / k
        offset = self.rng.random() * step
        last = max((i for i, weight in enumerate(weights) if weight > 0), default=len(weights) - 1)
        counts, cumulative, index = {}, 0.0, 0
        for pointer in range(k):
            position = offset + pointer * step
            while index < last and cumulative + weights[index] <= position:
                cumulative += weights[index]
                index += 1
            counts[index] = counts.get(index, 0) + 1
        return counts

    def _draws(self, weights, k):
        """k systematic draws (indices, repeats allowed) in random order. Every index appears
        floor or ceil of k * weight / total times, so the draws are a low-variance sample of the
        belief, and after the shuffle every prefix of them is a fair (smaller) sample too."""
        k = int(k)
        if k < 1:
            return []
        draws = [index for index, count in self._systematic(weights, k).items()
                 for _ in range(count)]
        self.rng.shuffle(draws)
        return draws

    def _sampler_failed(self, error):
        """A sampling error with weights must never cost a move: forget the weights (equal
        weights: safe_v4's sampler, and safe_v4's belief from the next observe on), switch the
        model off for the rest of the game and say so on stderr (once: equal weights never
        come back to the weighted code)."""
        self.model_failures += 1
        self.move_model = None
        count, rest = len(self.particles), len(self.reserve)
        self.weights = [1.0 / count] * count if count else []
        self.shares = [1.0 / (count + rest)] * count if count else []
        self.reserve_weights = [1.0 / (count + rest)] * rest if rest else []
        print(f'[belief] weighted sampling failed ({error!r}); safe_v4 belief from now on',
              file=sys.stderr, flush=True)

    def _keep_weighted(self, found, mass):
        """_keep with weights. Up to max_particles boards: keep them all, weights normalized.
        More: systematic resampling into max_particles slots; the chosen boards (found order)
        get weight count / max_particles. The reserve holds the boards that were not chosen,
        heaviest first, with their own weights as a share of the whole posterior; self.shares
        keeps the chosen boards' own (exact) shares, for the keep_reserve merge.
        Boards with weight 0 (the model gave their move probability 0) are dropped."""
        self.consistent_count = len(found)
        weights = self._normalized(mass)
        if 0.0 in weights:
            found = [board for board, weight in zip(found, weights) if weight > 0]
            weights = [weight for weight in weights if weight > 0]
        slots = max(1, int(self.max_particles))
        if len(found) > slots:
            counts = self._systematic(weights, slots)
            chosen = sorted(counts)
            self.particles = [found[index] for index in chosen]
            self.weights = [counts[index] / slots for index in chosen]
            self.shares = [weights[index] for index in chosen]
            leftovers = sorted((index for index in range(len(found)) if index not in counts),
                               key=weights.__getitem__, reverse=True)[:self.reserve_size]
            self.reserve = [found[index] for index in leftovers]
            self.reserve_weights = [weights[index] for index in leftovers]
        else:
            self.particles, self.weights = list(found), weights
            self.shares = list(weights)
            self.reserve, self.reserve_weights = [], []
        if self.particles:
            self.templates = self.particles
