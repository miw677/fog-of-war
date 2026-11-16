#!/usr/bin/env python3
"""Safe-rules bot (safe_v1): looks only at what it sees right now, scores every move with a "score checklist", and never openly gives away its king.

Every time it is our turn to move:
  1. Use the starter kit's candidates() to compute all legal moves. Castling, en passant, promotion and similar
     tricky rules are all handled by it already.
  2. Use score_move() to score each move:
       - after the move, the king would be attacked by a "visible" enemy piece → ruled out at once
       - captures an enemy piece → add that piece's value
       - promotion → bonus (promoting to a queen is the best deal)
       - after the move, one of our pieces can be taken for free by a visible enemy piece → subtract the loss
       - the landing square may be attacked by a pawn hidden in the fog → count the loss with a 50% chance (heavy penalty for the king)
       - king exposed to the fog (a straight or diagonal line of empty squares leads to a '?', or a knight could jump in from a '?' square) → penalty
       - after the move, we attack the visible enemy king → bonus (the opponent may not see it; then we win on the next move)
       - castling: a small bonus; aimless king moves at other times: a small penalty; a knight's or bishop's first move: a small bonus
  3. Pick the highest-scoring move; when scores are close, pick one at random, so others cannot figure out our patterns.
For the first move, use a very small opening book (based on the statistics in the Obscuro paper).

The protocol allows only "ready" and "move xxxx" on stdout, so all other output goes to stderr.
"""
import argparse
import os
import random
import sys
import time
import traceback

import chess

from uniform_random import OBSERVATION_CHARACTERS, ObservationTracker, candidates

# Piece values: the usual estimates in chess. The king has no "value"; its safety is handled separately.
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
          chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

# Scoring weights. To change the bot's "personality", just change these.
WEIGHTS = {
    'unsafe_king': -1000.0,  # after the move the king is attacked by a visible enemy piece: the same as giving away the king
    'fog_pawn_risk': 0.5,    # if the landing square may be attacked by a pawn in the fog, assume we lose the piece with this probability
    'king_fog': -2.0,        # the king moves to a square that a pawn in the fog may attack
    'fog_ray': -0.4,         # the king has a straight/diagonal line that is empty all the way into the fog (minus this much per line)
    'fog_knight': -0.2,      # fog squares a "knight's move" away from the king (minus this much per square)
    'check': 1.0,            # after the move we attack the visible enemy king
    'castle': 0.5,           # castling: the king hides in the corner, which is safer
    'king_walk': -0.3,       # an ordinary king move: a king that wanders around is the most likely to run into unseen pieces
    'develop': 0.1,          # a knight or bishop leaves the back rank for the first time
    'noise': 0.05,           # size of the random noise, used to pick at random among moves that score about the same
}

# Opening book: (move, weight). White mostly plays 1.d4 / 1.c4; Black mostly plays ...Nc6 / ...c6 / ...e6 / ...Nf6.
OPENING_BOOK = {
    chess.WHITE: [('d2d4', 66), ('c2c4', 30)],
    chess.BLACK: [('b8c6', 33), ('c7c6', 25), ('e7e6', 21), ('g8f6', 16)],
}


def log(message):
    """Write debug messages to stderr only."""
    print(f'[safe_v1] {message}', file=sys.stderr, flush=True)


def loss_on_square(board, square, side):
    """Roughly how many points we lose if the opponent captures our piece on square (counting only visible pieces)."""
    attackers = board.attackers(not side, square)
    if not attackers:
        return 0
    value = VALUES[board.piece_at(square).piece_type]
    if not board.attackers(side, square):
        return value  # not protected by any of our pieces: a free gift
    # When it is protected, the enemy king will not capture (it would be captured itself), so look only at the other pieces.
    capturers = [VALUES[board.piece_at(s).piece_type] for s in attackers
                 if board.piece_at(s).piece_type != chess.KING]
    if not capturers:
        return 0
    # The opponent captures with its cheapest piece and we take back: the loss is "our piece - their piece".
    return max(0, value - min(capturers))


def worst_loss(board, side):
    """The most the opponent can win from us on its next move (judged by our most endangered piece)."""
    worst = 0
    for square, piece in board.piece_map().items():
        if piece.color == side and piece.piece_type != chess.KING:
            worst = max(worst, loss_on_square(board, square, side))
    return worst


def hidden_pawn_threat(view, square, side):
    """Could an enemy pawn that can capture on square be hiding in the fog?

    Pawns capture only diagonally forward. For an enemy pawn to capture on square, it must stand on the rank "in front of" square,
    on one of the two squares to the left and right (seen from our side). If either of these two squares is '?', a pawn may be hiding there.
    """
    file, rank = chess.square_file(square), chess.square_rank(square)
    pawn_rank = rank + (1 if side == chess.WHITE else -1)
    if not 1 <= pawn_rank <= 6:  # a pawn can never stand on rank 1 or rank 8
        return False
    return any(0 <= f <= 7 and view[chess.square(f, pawn_rank)] == '?'
               for f in (file - 1, file + 1))


LINES = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def fog_exposure(board, view, side):
    """How exposed the king is to the fog: returns (number of lines leading into the fog, number of fog squares from which a knight could jump in).

    Starting from the king, walk square by square in each of the 8 directions: stop at a piece (the line is blocked);
    if all squares are empty until a '?' is reached, a rook, bishop or queen that can attack along this line may be hiding in the fog.
    """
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


def score_move(board, move, side, view):
    """Score one move. board has only the pieces we can see, and unseen squares are treated as empty; view is the current view."""
    moving = board.piece_at(move.from_square)
    captured = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        captured = chess.Piece(chess.PAWN, not side)
    castling = board.is_castling(move)

    after = board.copy(stack=False)
    after.push(move)

    # Rule 1: never openly give away the king
    king = after.king(side)
    if king is not None and after.is_attacked_by(not side, king):
        return WEIGHTS['unsafe_king']

    score = 0.0
    # Rule 2: bonus for captures
    if captured is not None:
        score += VALUES[captured.piece_type]
    # Rule 3: bonus for promotion (queen +8, rook +4, ...)
    if move.promotion:
        score += VALUES[move.promotion] - VALUES[chess.PAWN]
    # Rule 4: do not give away pieces for free
    score -= worst_loss(after, side)
    # Rule 5: a pawn may be hiding in the fog (visible defenders were already counted in rule 4)
    if hidden_pawn_threat(view, move.to_square, side):
        if moving.piece_type == chess.KING:
            score += WEIGHTS['king_fog']
        else:
            value = VALUES[move.promotion or moving.piece_type]
            score -= WEIGHTS['fog_pawn_risk'] * max(0, value - VALUES[chess.PAWN])
    # Rule 6: do not leave the king exposed to the fog
    rays, knights = fog_exposure(after, view, side)
    score += WEIGHTS['fog_ray'] * rays + WEIGHTS['fog_knight'] * knights
    # Rule 7: attack the visible enemy king
    enemy_king = after.king(not side)
    if enemy_king is not None and after.is_attacked_by(side, enemy_king):
        score += WEIGHTS['check']
    # Rule 8: castling, fewer king moves, developing pieces
    if castling:
        score += WEIGHTS['castle']
    elif moving.piece_type == chess.KING:
        score += WEIGHTS['king_walk']
    home_rank = 0 if side == chess.WHITE else 7
    if (moving.piece_type in (chess.KNIGHT, chess.BISHOP)
            and chess.square_rank(move.from_square) == home_rank):
        score += WEIGHTS['develop']
    return score


def choose_move(tracker, rng, my_moves):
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

    best_move, best_score, unsafe = None, None, 0
    for move in moves:
        score = score_move(board, move, tracker.side, tracker.current)
        if score <= WEIGHTS['unsafe_king']:
            unsafe += 1
        noisy = score + rng.uniform(0, WEIGHTS['noise'])
        if best_move is None or noisy > best_score:
            best_move, best_score = move, noisy
    return best_move, f'score={best_score:.2f} legal={len(moves)} unsafe={unsafe}'


def fallback_move(tracker, rng):
    """Fallback when something goes wrong: without inferring en passant, pick any legal move; that is still better than crashing."""
    try:
        _, moves = candidates(tracker.current, tracker.side, tracker.rights, None)
    except Exception:
        return None
    return rng.choice(moves) if moves else None


def main():
    parser = argparse.ArgumentParser(description='Safe-rules Fog of War bot (v1)')
    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')
    parser.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                        help='override a weight, e.g. --set fog_ray=0 (for A/B tests)')
    args = parser.parse_args()
    rng = random.Random(args.seed)
    for item in args.set:
        name, value = item.split('=', 1)
        if name not in WEIGHTS:
            raise SystemExit(f'unknown weight: {name}')
        WEIGHTS[name] = float(value)

    # Write only the protocol to the real stdout; any other output after this (including library prints) goes to stderr.
    protocol = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(2, 1)

    def send(line):
        protocol.write(line + '\n')
        protocol.flush()

    if sys.stdin.readline().strip().lower() != 'fow':
        return
    header = sys.stdin.readline().split()
    side = chess.WHITE if header and header[0].lower() == 'w' else chess.BLACK
    tracker = ObservationTracker(side)
    send('ready')

    my_moves = 0
    for raw in sys.stdin:
        line = raw.strip()
        if len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS:
            tracker.observe(line)  # a view: store it and use it when it is our turn
            continue
        try:
            remaining = float(line)  # remaining time: this means it is our turn to move
        except ValueError:
            continue
        started = time.monotonic()
        try:
            move, note = choose_move(tracker, rng, my_moves)
        except Exception:
            log('error while choosing a move:\n' + traceback.format_exc())
            move, note = fallback_move(tracker, rng), 'fallback'
        if move is None:
            log('no move available')
            return
        tracker.record_move(move)  # record the change in castling rights
        my_moves += 1
        send('move ' + move.uci())
        log(f'move {my_moves}: {move.uci()} {note} clock={remaining:.1f}s '
            f'think={1000 * (time.monotonic() - started):.0f}ms')


if __name__ == '__main__':
    main()
