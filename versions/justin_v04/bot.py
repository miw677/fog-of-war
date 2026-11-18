#!/usr/bin/env python3
"""safe_v4: safe_v3 + clock management, repetition avoidance, belief diversity and leaf evaluation (each can be turned off).

v1 only looks at what it sees now; for it, unseen pieces "do not exist". v2 keeps in mind a set of "possible true boards",
and on every move it takes a part of them to check:
  - King risk: after the move, in what fraction of the possible boards our king can be captured (pieces hidden in the fog count too).
    Captured in all possible boards → rejected at once; captured in some → points taken off by probability.
  - Losing material: on the possible boards, how much the opponent wins from us on average (hidden defenders and attackers in the fog both count).
  - Check: in what fraction of the possible boards we can attack the enemy king.
The other rules (captures, promotion, castling, development, opening book, and v1's "king exposed to the fog") are the same as in v1.
If belief tracking has a problem (an error, or not a single particle left), this move falls back fully to the v1 method
(including v1's fog rules and weights), so we never crash or give away pieces because of it; the next view rebuilds the belief.

The protocol allows only "ready" and "move xxxx" on stdout, so all other output goes to stderr.
"""
import argparse
import os
import random
import sys
import time
import traceback

import chess

from belief import BeliefTracker as BaseBeliefTracker, visible_mask
from pimc import Search, SearchExpired
from uniform_random import OBSERVATION_CHARACTERS, ObservationTracker as BaseObservationTracker, candidates
import anytime
from repetition import Repetitions, adjustment, ledger_lead
from time_manager import deterministic, move_budget

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
          chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

# Scoring weights and belief settings. To change the bot's "personality", edit here, or change them temporarily with --set name=value.
WEIGHTS = {
    'unsafe_king': -1000.0,  # the king will surely be captured (in all possible boards): same as giving away the king
    'king_risk': 50.0,       # probability that the king is captured × this number, subtracted from the score (10% risk costs 5 points)
    'check': 1.0,            # probability that we can attack the enemy king × this number
    'fog_ray': -0.2,         # v1's "king exposed to the fog" rule (with the belief, its weight is halved)
    'fog_knight': -0.1,
    'fog_pawn_risk': 0.0,    # v1's "there may be a pawn in the fog" rule: the belief already covers it, so it is off by default
    'king_fog': 0.0,
    'castle': 0.5,           # castling
    'king_walk': -0.3,       # ordinary king move
    'develop': 0.1,          # a knight or bishop leaves the back rank for the first time
    'noise': 0.05,           # random noise, used to pick at random between moves that are about equal
    'particles': 300,        # maximum number of possible boards kept in the belief
    'sample': 48,            # each time we decide, how many possible boards we use to check each move
    # The three below are switches for A/B tests, off (0) by default. Example: --set keep_reserve=1
    'keep_reserve': 0,       # 1: after our move, the reserve particles are updated too (a fuller belief, but it takes a bit more time)
    'hidden_check': 0,       # 1: reward only "checks the opponent cannot see" (a check they can see is almost always parried)
    'moved_risk': 0.0,       # average loss of the moved piece over the worst 20% of possible boards × this number
    'queen_guard': 0.0,      # a living enemy queen may attack the king along a straight line from the fog: count at most 3 squares
    'pimc': 1,              # 0: rule chooser; also disable v4 switches for exact v2
    'pimc_candidates': 8,
    'pimc_worlds': 24,
    'pimc_low_worlds': 8,
    'pimc_critical_worlds': 4,
    'pimc_low_clock': 30.0,
    'pimc_critical_clock': 10.0,
    'pimc_depth': 4,         # capture plies AFTER the opponent's full reply
    'pimc_scale': 4.0,       # tanh(material / scale)
    'pimc_mean': 0.9,        # remaining 0.1 goes to the worst world
    'pimc_risk': 0.02,
    'pimc_weight': 4.0,      # near equal material, one extra pawn ~= one rule point
    'pimc_margin': 0.1,
    'pimc_choices': 3,       # clamped to at most 3
    'pimc_seconds': 0.4,     # total choose_move budget, including rule ranking
    'pimc_clock_fraction': 0.025,
    'pimc_turn_seconds': 1.3,  # deduct observation/belief time before choosing
    # Soft limit (wall seconds) for one belief update; the tracker keeps its rescue logic.
    # 0.4, not 0.18: the arena CPU is ~2.2x slower, so 0.4 s there is about 0.18 s of local
    # work. Arena-speed matches (82 s + 0.9 s): local 0.18 -> 66.2%, local 0.08 -> 62.3%.
    'pimc_belief_seconds': 0.4,
    # v4 switches: set the six behaviour switches below to 0 for exact v3.
    'clock_manage': 1,
    'pimc_anytime': 1,
    'avoid_repeat': 1,
    'belief_stratify': 0,
    'belief_more_particles': 0,
    'eval_v2': 0,
    'q_evasions': 2,         # search replies to checks (no stand pat) up to 2x per line; 0 = v3
    'rel_eval': 1,           # leaf value = 0.9*tanh(material change since root / scale); 0 = v3
    'rank_min_clock': 5.0,   # below this clock the rule ranking may stop early (v3: always)
    'deterministic': 0,      # fixed v3 worlds/candidates, unlimited wall time
    'time_reserve': 25.0,
    'time_moves_left': 100,  # rolling horizon, NOT a countdown to move 100
    'time_increment_fraction': 0.75,
    'time_min_move': 0.15,
    'time_max_move': 5.0,
    'time_low_clock': 30.0,
    'time_fast_seconds': 0.4,
    'time_clock_fraction': 0.5,
    'pimc_max_worlds': 256,
    'pimc_max_candidates': 16,
    'pimc_expand_rounds': 2,
    'pimc_expand_seconds': 0.8,  # minimum spare time before trying expansion
    'belief_large_particles': 600,
    'belief_large_seconds': 2.0,
    # 11/18: 0.9 / 0.18 / 0.06 never fired in practice (29 of 55 draws vs safe_v2 came while
    # we were >= 2 pawns ahead, 20 of them completed by our own move). Sampled worlds rarely
    # agree 90% on the visible key, and 0.18 points is below normal score gaps.
    'repeat_probability': 0.5,
    'repeat_lead': 2.0,
    'repeat_penalty': 0.6,
    'repeat_bonus': 0.2,
    'eval_pst': 1.0,
    'eval_pawn_advance': 0.04,
    'eval_king_exposure': 0.04,
}


class BeliefTracker(BaseBeliefTracker):
    """The benchmark constructs this exported class after applying WEIGHTS."""
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('stratify', bool(WEIGHTS['belief_stratify']))
        if WEIGHTS['belief_more_particles'] and deterministic(WEIGHTS):
            kwargs['max_particles'] = max(int(kwargs.get('max_particles', WEIGHTS['particles'])),
                                          int(WEIGHTS['belief_large_particles']))
        super().__init__(*args, **kwargs)


class ObservationTracker(BaseObservationTracker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ply = -1
        self.repetitions = Repetitions(self.side) if WEIGHTS['avoid_repeat'] else None

    def observe(self, view):
        super().observe(view)
        self.ply += 1
        if self.repetitions is not None:
            self.repetitions.observe(view, self.ply % 2 == 0, self.rights)

# When no belief is available, the fog rules use v1's original weights (v1 relies on them to avoid pawns in the fog)
V1_FOG = {'fog_ray': -0.4, 'fog_knight': -0.2, 'fog_pawn_risk': 0.5, 'king_fog': -2.0}
MAX_BELIEF_FAILURES = 3      # once belief updates have failed this many times in a game (in total), the belief is not used for the rest of that game

OPENING_BOOK = {
    chess.WHITE: [('d2d4', 66), ('c2c4', 30)],
    chess.BLACK: [('b8c6', 33), ('c7c6', 25), ('e7e6', 21), ('g8f6', 16)],
}

LINES = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def log(message):
    print(f'[safe_v4] {message}', file=sys.stderr, flush=True)


def repeat_probability(tracker, move, worlds, deadline=float('inf')):
    history = getattr(tracker, 'repetitions', None)
    if not WEIGHTS['avoid_repeat'] or history is None:
        return 0.0
    return history.probability(move, worlds, deadline)


def loss_on_square(board, square, side):
    """If the opponent captures our piece on square, roughly how many points we lose."""
    attackers = board.attackers(not side, square)
    if not attackers:
        return 0
    value = VALUES[board.piece_at(square).piece_type]
    if not board.attackers(side, square):
        return value
    capturers = [VALUES[board.piece_at(s).piece_type] for s in attackers
                 if board.piece_at(s).piece_type != chess.KING]
    if not capturers:
        return 0
    return max(0, value - min(capturers))


def worst_loss(board, side):
    """The most the opponent can win from us on its next move (judged by our most endangered piece)."""
    worst = 0
    for square, piece in board.piece_map().items():
        if piece.color == side and piece.piece_type != chess.KING:
            worst = max(worst, loss_on_square(board, square, side))
    return worst


def hidden_pawn_threat(view, square, side):
    """Could an enemy pawn that can capture on square be hiding in the fog? (v1's rule)"""
    file, rank = chess.square_file(square), chess.square_rank(square)
    pawn_rank = rank + (1 if side == chess.WHITE else -1)
    if not 1 <= pawn_rank <= 6:
        return False
    return any(0 <= f <= 7 and view[chess.square(f, pawn_rank)] == '?'
               for f in (file - 1, file + 1))


def fog_exposure(board, view, side):
    """How exposed the king is to the fog: (how many lines lead into the fog, how many fog squares a knight could jump in from). (v1's rule)"""
    king = board.king(side)
    rays = 0
    for df, dr in LINES:
        f, r = chess.square_file(king) + df, chess.square_rank(king) + dr
        while 0 <= f <= 7 and 0 <= r <= 7:
            square = chess.square(f, r)
            if board.piece_at(square) is not None:
                break
            if view[square] == '?':
                rays += 1
                break
            f, r = f + df, r + dr
    knights = sum(1 for square in chess.SquareSet(chess.BB_KNIGHT_ATTACKS[king])
                  if view[square] == '?' and board.piece_at(square) is None)
    return rays, knights


def queen_fog_squares(board, view, side):
    """Count the fog squares that can attack our king along lines with no known piece in the way, at most three."""
    king = board.king(side)
    if king is None:
        return 0
    count = 0
    for df, dr in LINES:
        f, r = chess.square_file(king) + df, chess.square_rank(king) + dr
        while 0 <= f <= 7 and 0 <= r <= 7:
            square = chess.square(f, r)
            if board.piece_at(square) is not None:
                break
            if view[square] == '?':
                count += 1
                if count == 3:
                    return count
            f, r = f + df, r + dr
    return count


def enemy_queen_possible(belief):
    """Whether at least one of the queens in the ledger (the original queen and promoted queens) has not been captured."""
    return (belief is None or
            belief.captured[chess.QUEEN] < 1 + belief.promoted[chess.QUEEN])


def score_move(board, move, side, view, sample, queen_possible=True):
    """Score one move. board has only the visible pieces; sample is the possible boards taken from the belief."""
    moving = board.piece_at(move.from_square)
    captured = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        captured = chess.Piece(chess.PAWN, not side)
    castling = board.is_castling(move)

    after = board.copy(stack=False)
    after.push(move)
    king = after.king(side)
    if king is not None and after.is_attacked_by(not side, king):
        return WEIGHTS['unsafe_king']  # visible danger: rejected at once

    score = 0.0
    if captured is not None:
        score += VALUES[captured.piece_type]
    if move.promotion:
        score += VALUES[move.promotion] - VALUES[chess.PAWN]

    # v1's "fog" rules: with a belief, they are an extra (small weights); without a belief, use v1's original weights
    fog = WEIGHTS if sample else V1_FOG
    rays, knights = fog_exposure(after, view, side)
    score += fog['fog_ray'] * rays + fog['fog_knight'] * knights
    if WEIGHTS['queen_guard'] and queen_possible:
        score -= WEIGHTS['queen_guard'] * queen_fog_squares(after, view, side) / 3
    if hidden_pawn_threat(view, move.to_square, side):
        if moving.piece_type == chess.KING:
            score += fog['king_fog']
        else:
            value = VALUES[move.promotion or moving.piece_type]
            score -= fog['fog_pawn_risk'] * max(0, value - VALUES[chess.PAWN])

    if castling:
        score += WEIGHTS['castle']
    elif moving.piece_type == chess.KING:
        score += WEIGHTS['king_walk']
    home_rank = 0 if side == chess.WHITE else 7
    if (moving.piece_type in (chess.KNIGHT, chess.BISHOP)
            and chess.square_rank(move.from_square) == home_rank):
        score += WEIGHTS['develop']

    if not sample:
        # No belief available: fall back to the v1 method (visible pieces only)
        score -= worst_loss(after, side)
        enemy_king = after.king(not side)
        if enemy_king is not None and after.is_attacked_by(side, enemy_king):
            score += WEIGHTS['check']
        return score

    # Play this move on each possible board and see what happens
    dead = checks = 0
    loss = 0.0
    moved = []  # on each possible board, how much the opponent wins from the piece that just moved (used by moved_risk)
    moved_square = move.to_square
    if castling:
        # After castling the king's square is surely safe (unsafe possible boards are already in dead); what may be captured is the rook landing on the f/d file
        moved_square = chess.square(5 if move.to_square > move.from_square else 3,
                                    chess.square_rank(move.from_square))
    for particle in sample:
        child = particle.copy(stack=False)
        child.push(move)
        our_king = child.king(side)
        if our_king is None or child.is_attacked_by(not side, our_king):
            dead += 1  # on this possible board, our king can be captured
            continue
        loss += worst_loss(child, side)
        if WEIGHTS['moved_risk']:
            moved.append(loss_on_square(child, moved_square, side))
        enemy_king = child.king(not side)
        if enemy_king is not None and child.is_attacked_by(side, enemy_king):
            if not WEIGHTS['hidden_check'] or not (
                    child.attackers_mask(side, enemy_king) & visible_mask(child, not side)):
                checks += 1
    n = len(sample)
    if dead == n:
        return WEIGHTS['unsafe_king']
    score -= WEIGHTS['king_risk'] * dead / n
    score -= loss / (n - dead)
    score += WEIGHTS['check'] * checks / n
    if moved:
        moved.sort()
        tail = moved[int(0.8 * len(moved)):]  # the worst 20%
        score -= WEIGHTS['moved_risk'] * sum(tail) / len(tail)
    return score


def choose_rule_move(tracker, belief, rng, my_moves, remaining=180.0):
    """Choose a move. Returns (move, a one-line note for the log)."""
    board, moves = candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)
    if not moves:
        return None, 'no legal moves'
    if my_moves == 0:
        book = [(uci, weight) for uci, weight in OPENING_BOOK[tracker.side]
                if chess.Move.from_uci(uci) in moves]
        if book:
            uci = rng.choices([u for u, _ in book], weights=[w for _, w in book])[0]
            return chess.Move.from_uci(uci), 'opening book'

    size = int(WEIGHTS['sample']) if remaining > 30 else 16  # look at fewer boards when time is short
    sample = belief.sample(size) if belief is not None else []
    queen_possible = enemy_queen_possible(belief) if WEIGHTS['queen_guard'] else False
    best_move, best_score = None, None
    for move in moves:
        noisy = score_move(board, move, tracker.side, tracker.current, sample,
                           queen_possible) \
            + rng.uniform(0, WEIGHTS['noise'])
        if WEIGHTS['avoid_repeat']:
            noisy += adjustment(repeat_probability(tracker, move, sample),
                                ledger_lead(board, belief, VALUES, move), None, WEIGHTS)
        if best_move is None or noisy > best_score:
            best_move, best_score = move, noisy
    detail = (f'particles={len(belief.particles)} consistent={belief.consistent_count}'
              if belief is not None else 'no belief')
    return best_move, f'score={best_score:.2f} legal={len(moves)} {detail}'


def choose_move(tracker, belief, rng, my_moves, remaining=180.0, budget=None, increment=2.0):
    """Keep the old book/fallback, then add bounded search and a hard risk filter."""
    if not WEIGHTS['pimc'] or belief is None or not belief.particles or my_moves == 0:
        return choose_rule_move(tracker, belief, rng, my_moves, remaining)
    started = time.monotonic()
    fixed = deterministic(WEIGHTS)
    if fixed:
        seconds = float('inf')
    elif WEIGHTS['clock_manage']:
        seconds = move_budget(remaining, increment, WEIGHTS)
    else:
        seconds = min(WEIGHTS['pimc_seconds'], max(0.0, remaining * WEIGHTS['pimc_clock_fraction']))
    if budget is not None and not fixed:
        seconds = min(seconds, max(0.0, budget))
    deadline = started + seconds
    board, moves = candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)
    if not moves:
        return None, 'no legal moves'
    size = int(WEIGHTS['sample']) if remaining > 30 else 16
    sample = belief.sample(size)
    queen_possible = enemy_queen_possible(belief) if WEIGHTS['queen_guard'] else False
    scores = {}
    for move in moves:
        # Finish the rule ranking (about 50 ms) unless the clock is nearly gone: a partial
        # ranking could return an unchecked move, e.g. a king walk into an attack.
        if scores and time.monotonic() >= deadline and remaining < WEIGHTS['rank_min_clock']:
            break
        scores[move] = (score_move(board, move, tracker.side, tracker.current,
                                   sample, queen_possible) + rng.uniform(0, WEIGHTS['noise']))
    ranked = sorted(scores, key=scores.get, reverse=True)
    fallback = ranked[0]
    if len(scores) < len(moves) or time.monotonic() >= deadline:
        return fallback, f'PIMC ranking deadline legal={len(moves)} ranked={len(scores)}'

    widening = bool(WEIGHTS['pimc_anytime']) and not fixed
    count = max(1, int(WEIGHTS['pimc_max_worlds'] if widening else WEIGHTS['pimc_worlds']))
    if remaining <= WEIGHTS['pimc_low_clock'] and not fixed:
        count = min(count, max(1, int(WEIGHTS['pimc_low_worlds'])))
    if remaining <= WEIGHTS['pimc_critical_clock'] and not fixed:
        count = min(count, max(1, int(WEIGHTS['pimc_critical_worlds'])))
    worlds = belief.sample(count)
    if not worlds:
        return fallback, 'PIMC no worlds; rule fallback'
    search = Search(deadline, WEIGHTS, VALUES)
    try:
        # A rare possible king capture must survive the top-M cutoff, even if it
        # is absent from the K sampled worlds. Root move visibility is exact.
        king_squares = 0
        for world in belief.particles:
            search.check_time()
            king_squares |= world.kings & world.occupied_co[not tracker.side]
        shortlist = ranked[:max(1, int(WEIGHTS['pimc_candidates']))]
        shortlist += [move for move in ranked if move not in shortlist
                      and chess.BB_SQUARES[move.to_square] & king_squares]
        risks, risk_worlds = search.risks(moves, worlds, tracker.side)
        if not risks:
            return fallback, 'PIMC risk deadline; rule fallback'
        safe = [move for move in ranked if risks[move] <= WEIGHTS['pimc_risk']]
        if safe:
            eligible = [move for move in shortlist if move in safe]
            # Top-M may all be risky. Never overlook a safer legal move outside M.
            if not eligible:
                eligible = safe[:max(1, int(WEIGHTS['pimc_candidates']))]
        else:
            minimum = min(risks.values())
            eligible = [move for move in shortlist if risks[move] == minimum]
            if not eligible:
                eligible = [move for move in ranked if risks[move] == minimum][
                    :max(1, int(WEIGHTS['pimc_candidates']))]
        extras = []
        if widening and remaining > WEIGHTS['time_low_clock']:
            # Keep king-capture exceptions and widen only within the risk filter.
            limit = max(len(eligible), min(int(WEIGHTS['pimc_max_candidates']),
                                          2 * max(1, int(WEIGHTS['pimc_candidates']))))
            minimum = min(risks.values())
            pool = safe if safe else [move for move in ranked if risks[move] == minimum]
            extras = [move for move in pool if move not in eligible][:limit - len(eligible)]
        probabilities = {move: repeat_probability(tracker, move, worlds[:risk_worlds], deadline)
                         for move in eligible + extras}
        if widening:
            result, eligible = anytime.evaluate(search, eligible, extras, worlds[:risk_worlds],
                                                risks, risk_worlds)
        else:
            result = search.evaluate(eligible, worlds[:risk_worlds], risks, risk_worlds)
        combined = {move: scores[move] + WEIGHTS['pimc_weight'] * result.values.get(move, 0.0)
                    + adjustment(probabilities[move], ledger_lead(board, belief, VALUES, move),
                                 result.values.get(move), WEIGHTS)
                    for move in eligible}
        ordered = sorted(eligible, key=combined.get, reverse=True)
        best = combined[ordered[0]]
        close = [move for move in ordered if combined[move] >= best - WEIGHTS['pimc_margin']]
        close = close[:max(1, min(3, int(WEIGHTS['pimc_choices'])))]
        chosen = rng.choice(close)
        return chosen, (f'score={combined[chosen]:.2f} PIMC={result.worlds}/{len(worlds)} '
                        f'risk={risks[chosen]:.3f}/{risk_worlds} candidates={len(eligible)} '
                        f'nodes={result.nodes} expired={int(result.expired)}')
    except SearchExpired:
        return fallback, 'PIMC deadline; rule fallback'
    except Exception:
        # Search bugs cannot discard a valid rule decision or corrupt particles.
        log('PIMC failed; using rule score:\n' + traceback.format_exc())
        return fallback, 'PIMC error; rule fallback'


def update_belief(belief, view, clock, failures, hard_deadline=None):
    """Feed one view to the belief. Return (belief, total error count in this game).

    On an error we do not give up at once: clear the particles (this move falls back to v1 scoring), and the next view rebuilds them automatically;
    only after MAX_BELIEF_FAILURES errors in total in this game do we stop using the belief completely for the rest of the game.
    We count the "total", not "in a row": if only one kind of update always fails, successes and errors alternate, one after the other,
    so the "in a row" count never reaches the limit, and every turn we rebuild for nothing and write a long error message to the log."""
    if belief is None:
        return None, failures
    try:
        budget = min(2.0, max(0.1, clock / 40))  # the most time a belief update may take
        if WEIGHTS['pimc']:
            budget = min(budget, WEIGHTS['pimc_belief_seconds'])
        if hard_deadline is None:
            belief.observe(view, deadline=time.monotonic() + budget)
        else:
            belief.observe(view, deadline=min(time.monotonic() + budget, hard_deadline),
                           hard_deadline=hard_deadline)
        return belief, failures
    except Exception:
        failures += 1
        log(f'belief tracking failed ({failures} this game):\n' + traceback.format_exc())
        belief.particles, belief.reserve = [], []
        if failures >= MAX_BELIEF_FAILURES:
            log('giving up on belief tracking for this game; using v1 scoring')
            return None, failures
        return belief, failures


def fallback_move(tracker, rng):
    """Fallback when something goes wrong: without inferring en passant, pick any legal move; that is still better than crashing."""
    try:
        _, moves = candidates(tracker.current, tracker.side, tracker.rights, None)
    except Exception:
        return None
    return rng.choice(moves) if moves else None


def main():
    parser = argparse.ArgumentParser(description='Clock-managed Fog of War PIMC bot (v4)')
    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')
    parser.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                        help='override a weight, e.g. --set king_risk=0 (for A/B tests)')
    args = parser.parse_args()
    rng = random.Random(args.seed)
    for item in args.set:
        name, value = item.split('=', 1)
        if name not in WEIGHTS:
            raise SystemExit(f'unknown weight: {name}')
        WEIGHTS[name] = float(value)

    protocol = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(2, 1)

    def send(line):
        protocol.write(line + '\n')
        protocol.flush()

    if sys.stdin.readline().strip().lower() != 'fow':
        return
    header = sys.stdin.readline().split()
    side = chess.WHITE if header and header[0].lower() == 'w' else chess.BLACK
    clock = float(header[1]) if len(header) > 1 else 180.0
    increment = float(header[2]) if len(header) > 2 else 2.0
    tracker = ObservationTracker(side)
    belief = BeliefTracker(side, max_particles=int(WEIGHTS['particles']),
                           rng=random.Random(rng.random()),
                           keep_reserve=bool(WEIGHTS['keep_reserve']))
    send('ready')

    my_moves = failures = 0
    belief_seconds = 0.0  # time spent updating the belief this turn (in the arena it also counts on our clock)
    observation_started = None
    prior_observation_seconds = 0.0
    for raw in sys.stdin:
        line = raw.strip()
        if len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS:
            started = time.monotonic()
            observation_started = started
            prior_observation_seconds = belief_seconds
            tracker.observe(line)
            hard_deadline = None
            if WEIGHTS['clock_manage'] and not deterministic(WEIGHTS):
                target = move_budget(clock, increment, WEIGHTS)
                hard_deadline = started + max(0.0, target - belief_seconds)
                if belief is not None and WEIGHTS['belief_more_particles']:
                    belief.max_particles = int(WEIGHTS['belief_large_particles']
                        if target >= WEIGHTS['belief_large_seconds'] else WEIGHTS['particles'])
            belief, failures = update_belief(belief, line, clock, failures, hard_deadline)
            belief_seconds += time.monotonic() - started
            continue
        try:
            clock = float(line)
        except ValueError:
            continue
        started = time.monotonic()
        try:
            budget = max(0.0, WEIGHTS['pimc_turn_seconds'] - belief_seconds)
            if WEIGHTS['clock_manage'] and not deterministic(WEIGHTS):
                # Arena buffers up to two observations while we are frozen.
                # Include both updates and all work since the latest arrival;
                # exclude an opponent's idle thinking gap in the local runner.
                spent = prior_observation_seconds + (
                    started - observation_started if observation_started is not None else 0.0)
                budget = max(0.0, move_budget(clock, increment, WEIGHTS) - spent)
            move, note = choose_move(tracker, belief, rng, my_moves, clock, budget=budget,
                                     increment=increment)
        except Exception:
            log('error while choosing a move:\n' + traceback.format_exc())
            move, note = fallback_move(tracker, rng), 'fallback'
        if move is None:
            log('no move available')
            return
        tracker.record_move(move)
        if belief is not None:
            belief.record_our_move(move)
        my_moves += 1
        send('move ' + move.uci())
        think = time.monotonic() - started
        stats = (f' depletions={belief.depletions} repairs={belief.repairs} '
                 f'regenerations={belief.regenerations} timeouts={belief.timeouts}'
                 if belief is not None else '')
        log(f'move {my_moves}: {move.uci()} {note} clock={clock:.1f}s '
            f'think={1000 * think:.0f}ms belief={1000 * belief_seconds:.0f}ms{stats}')
        belief_seconds = 0.0
        observation_started = None
        prior_observation_seconds = 0.0


if __name__ == '__main__':
    main()
