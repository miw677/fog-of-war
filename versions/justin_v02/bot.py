#!/usr/bin/env python3
"""safe_v2: the safe_v1 scoring list + belief tracking (belief.py).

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

from belief import BeliefTracker, visible_mask
from uniform_random import OBSERVATION_CHARACTERS, ObservationTracker, candidates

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
}

# When no belief is available, the fog rules use v1's original weights (v1 relies on them to avoid pawns in the fog)
V1_FOG = {'fog_ray': -0.4, 'fog_knight': -0.2, 'fog_pawn_risk': 0.5, 'king_fog': -2.0}
MAX_BELIEF_FAILURES = 3      # once belief updates have failed this many times in a game (in total), the belief is not used for the rest of that game

OPENING_BOOK = {
    chess.WHITE: [('d2d4', 66), ('c2c4', 30)],
    chess.BLACK: [('b8c6', 33), ('c7c6', 25), ('e7e6', 21), ('g8f6', 16)],
}

LINES = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def log(message):
    print(f'[safe_v2] {message}', file=sys.stderr, flush=True)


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


def score_move(board, move, side, view, sample):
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


def choose_move(tracker, belief, rng, my_moves, remaining=180.0):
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
    best_move, best_score = None, None
    for move in moves:
        noisy = score_move(board, move, tracker.side, tracker.current, sample) \
            + rng.uniform(0, WEIGHTS['noise'])
        if best_move is None or noisy > best_score:
            best_move, best_score = move, noisy
    detail = (f'particles={len(belief.particles)} consistent={belief.consistent_count}'
              if belief is not None else 'no belief')
    return best_move, f'score={best_score:.2f} legal={len(moves)} {detail}'


def update_belief(belief, view, clock, failures):
    """Feed one view to the belief. Return (belief, total error count in this game).

    On an error we do not give up at once: clear the particles (this move falls back to v1 scoring), and the next view rebuilds them automatically;
    only after MAX_BELIEF_FAILURES errors in total in this game do we stop using the belief completely for the rest of the game.
    We count the "total", not "in a row": if only one kind of update always fails, successes and errors alternate, one after the other,
    so the "in a row" count never reaches the limit, and every turn we rebuild for nothing and write a long error message to the log."""
    if belief is None:
        return None, failures
    try:
        budget = min(2.0, max(0.1, clock / 40))  # the most time a belief update may take
        belief.observe(view, deadline=time.monotonic() + budget)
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
    parser = argparse.ArgumentParser(description='Safe-rules Fog of War bot with belief tracking (v2)')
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
    tracker = ObservationTracker(side)
    belief = BeliefTracker(side, max_particles=int(WEIGHTS['particles']),
                           rng=random.Random(rng.random()),
                           keep_reserve=bool(WEIGHTS['keep_reserve']))
    send('ready')

    my_moves = failures = 0
    belief_seconds = 0.0  # time spent updating the belief this turn (in the arena it also counts on our clock)
    for raw in sys.stdin:
        line = raw.strip()
        if len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS:
            tracker.observe(line)
            started = time.monotonic()
            belief, failures = update_belief(belief, line, clock, failures)
            belief_seconds += time.monotonic() - started
            continue
        try:
            clock = float(line)
        except ValueError:
            continue
        started = time.monotonic()
        try:
            move, note = choose_move(tracker, belief, rng, my_moves, clock)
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


if __name__ == '__main__':
    main()
