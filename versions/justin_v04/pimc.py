"""Bounded perfect-information search over belief worlds (FOW, not check chess)."""
import math
import time
from dataclasses import dataclass

import chess


class SearchExpired(Exception):
    pass


@dataclass
class Result:
    values: dict
    risks: dict
    worlds: int = 0
    risk_worlds: int = 0
    nodes: int = 0
    expired: bool = False


class Search:
    """Caches live for one decision; only private copies of belief boards are pushed."""

    def __init__(self, deadline, weights, values):
        self.deadline = deadline
        self.weights = weights
        self.values = values
        self.nodes = 0
        self.move_cache = {}
        self.value_cache = {}
        self.root = None  # (side, balance) of the current world's root, for rel_eval

    def check_time(self):
        if time.monotonic() >= self.deadline:
            raise SearchExpired

    @staticmethod
    def key(board):
        # Raw EP is safe for caching. Do not use orthodox legal-EP/check rules.
        return (board.pawns, board.knights, board.bishops, board.rooks,
                board.queens, board.kings, board.occupied_co[chess.WHITE],
                board.turn, board.castling_rights, board.ep_square,
                board.halfmove_clock, board.promoted)

    def capture_order(self, board, move):
        victim = board.piece_type_at(move.to_square)
        if victim == chess.KING:
            return (float('inf'), 0)
        # EP has an empty destination. Promotion also changes the material gain.
        gain = self.values[victim] if victim else int(board.is_en_passant(move))
        if move.promotion:
            gain += self.values[move.promotion] - self.values[chess.PAWN]
        return (gain, -self.values[board.piece_type_at(move.from_square)])

    def moves(self, board, captures=False):
        key = (self.key(board), captures)
        if key not in self.move_cache:
            generator = (board.generate_pseudo_legal_captures() if captures
                         else board.generate_pseudo_legal_moves())
            self.move_cache[key] = tuple(sorted(
                generator, key=lambda move: self.capture_order(board, move), reverse=True))
        return self.move_cache[key]

    @staticmethod
    def terminal(board):
        """Score from the side-to-move's view, with arena terminal priority."""
        if board.king(board.turn) is None:
            return -1.0
        enemy_king = board.king(not board.turn)
        if enemy_king is None or board.is_attacked_by(board.turn, enemy_king):
            return 1.0  # Arena ends as soon as the player to move can take the king.
        if board.halfmove_clock >= 100:
            return 0.0
        return None

    def balance(self, board):
        """Material (pawns) from the side to move's view, plus eval_v2 terms if on."""
        if self.weights.get('eval_v2', 0):
            from leaf import balance
            return balance(board, self.values, self.weights)
        return sum(value * (chess.popcount(board.pieces_mask(pt, board.turn))
                            - chess.popcount(board.pieces_mask(pt, not board.turn)))
                   for pt, value in self.values.items() if value)

    def material(self, board):
        scale = max(0.001, self.weights['pimc_scale'])
        balance = self.balance(board)
        if self.weights.get('rel_eval', 0) and self.root is not None:
            # Score the CHANGE since this world's root, so PIMC still tells moves
            # apart when material is already lopsided. King capture stays +/-1.
            side, root_balance = self.root
            reference = root_balance if board.turn == side else -root_balance
            return 0.9 * math.tanh((balance - reference) / scale)
        return math.tanh(balance / scale)

    def quiescence(self, board, depth, alpha=-1.0, beta=1.0, evasions=None):
        """Capture-only negamax, MVV-LVA, with stand pat and a hard depth cap.

        q_evasions > 0: if the side to move has its king attacked, standing pat
        would let the king be captured, so every move is searched instead (at
        most q_evasions times per line). This sees mates and forks after checks.
        """
        if evasions is None:
            evasions = int(self.weights.get('q_evasions', 0))
        self.check_time()
        self.nodes += 1
        terminal = self.terminal(board)
        if terminal is not None:
            return terminal
        root = self.root[1] if (self.weights.get('rel_eval', 0) and self.root) else None
        key = (self.key(board), depth, evasions, root)
        original_alpha, original_beta = alpha, beta
        cached = self.value_cache.get(key)
        if cached is not None:
            value, bound = cached
            if bound == 'exact':
                return value
            if bound == 'lower':
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                return value

        # No legal move is a loss in FOW. This also applies at the horizon.
        captures = self.moves(board, captures=True)
        if not captures and not self.moves(board):
            return -1.0
        king = board.king(board.turn)
        if evasions > 0 and king is not None and board.is_attacked_by(not board.turn, king):
            # Our king is attacked: no stand pat. A move that leaves it attacked
            # loses at the child (terminal), so "no escape" scores -1.
            best = -1.0
            alpha = max(alpha, best)
            for move in self.moves(board):
                self.check_time()
                board.push(move)
                try:
                    value = -self.quiescence(board, depth, -beta, -alpha, evasions - 1)
                finally:
                    board.pop()
                best = max(best, value)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            bound = ('upper' if best <= original_alpha else
                     'lower' if best >= original_beta else 'exact')
            self.value_cache[key] = (best, bound)
            return best
        best = self.material(board)
        if depth <= 0:
            return best
        if best < beta:
            alpha = max(alpha, best)
            for move in captures:
                self.check_time()
                board.push(move)
                try:
                    value = -self.quiescence(board, depth - 1, -beta, -alpha, evasions)
                finally:
                    board.pop()
                best = max(best, value)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
        bound = ('upper' if best <= original_alpha else
                 'lower' if best >= original_beta else 'exact')
        self.value_cache[key] = (best, bound)
        return best

    def world_value(self, board, move):
        """Our move -> opponent's best full-information reply -> capture search."""
        self.check_time()
        if not board.is_pseudo_legal(move):
            return -1.0  # An inconsistent particle must never be pushed illegally.
        if self.weights.get('rel_eval', 0):
            self.root = (board.turn, self.balance(board))
        board.push(move)
        try:
            terminal = self.terminal(board)
            if terminal is not None:
                return -terminal  # Now it is the opponent's turn.
            replies = self.moves(board)
            if not replies:
                return 1.0
            best = 1.0
            for reply in replies:
                self.check_time()
                board.push(reply)
                try:
                    value = self.quiescence(board, max(0, int(self.weights['pimc_depth'])),
                                            -1.0, best)
                finally:
                    board.pop()
                best = min(best, value)
                if best <= -1.0:
                    break
            return best
        finally:
            board.pop()

    def risks(self, moves, worlds, side):
        """Complete world rounds; all legal moves get the same risk sample."""
        counts = dict.fromkeys(moves, 0)
        completed = 0
        try:
            for world in worlds:
                self.check_time()
                board = world.copy(stack=False)
                row = {}
                for move in moves:
                    self.check_time()
                    if not board.is_pseudo_legal(move):
                        row[move] = 1
                        continue
                    board.push(move)
                    try:
                        king = board.king(side)
                        # Taking their king wins even if ours is exposed.
                        row[move] = int(board.king(not side) is not None and
                                        (king is None or board.is_attacked_by(not side, king)))
                    finally:
                        board.pop()
                for move, risk in row.items():
                    counts[move] += risk
                completed += 1
        except SearchExpired:
            pass
        return ({move: count / completed for move, count in counts.items()}
                if completed else {}), completed

    def evaluate(self, moves, worlds, risks, risk_worlds):
        """Only commit a world when every candidate's reply search has finished.

        Partial minimizations are optimistic; partial candidate rounds would give
        different moves different world samples. Neither enters the final score.
        """
        result = Result({}, risks, risk_worlds=risk_worlds)
        totals, minima = dict.fromkeys(moves, 0.0), dict.fromkeys(moves, 1.0)
        try:
            for world in worlds:
                self.check_time()
                board = world.copy(stack=False)
                row = {move: self.world_value(board, move) for move in moves}
                for move, value in row.items():
                    totals[move] += value
                    minima[move] = min(minima[move], value)
                result.worlds += 1
        except SearchExpired:
            result.expired = True
        if result.worlds:
            mean_weight = self.weights['pimc_mean']
            result.values = {move: mean_weight * totals[move] / result.worlds
                            + (1 - mean_weight) * minima[move] for move in moves}
        result.nodes = self.nodes
        return result
