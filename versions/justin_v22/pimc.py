"""Bounded perfect-information search over belief worlds (FOW, not check chess).

safe_v22 (task 4.32): passed pawns on the relative ranks 6 and 7 count in the leaf (pp_leaf) and
quiet queen promotions are searched in the quiescence search (pp_qpromo); both off = safe_v21."""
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
    mass: float = 0.0  # safe_v5: share of the sampled worlds' weight in the completed worlds


def world_pairs(worlds):
    """safe_v5: worlds as (board, weight) pairs (from belief.sample_weighted). A plain board
    (safe_v4 callers, old tests) weighs 1."""
    return [world if isinstance(world, tuple) else (world, 1.0) for world in worlds]


def equal_weights(pairs):
    """All weights equal: then risks and values use the safe_v4 arithmetic exactly
    (count / completed), so opp_model=0 gives bit-identical numbers."""
    return all(weight == pairs[0][1] for _, weight in pairs)


def completed_share(pairs, done):
    total = sum(weight for _, weight in pairs)
    return sum(weight for _, weight in pairs[:done]) / total if total > 0 else 0.0


def repeated(worlds):
    """safe_v5: True if a board object appears more than once (belief.sample_weighted's draws
    with unequal weights). safe_v4's samples never repeat a board."""
    boards = [board for board, _ in world_pairs(worlds)]
    return len({id(board) for board in boards}) < len(boards)


def sees_piece(board, viewer, square):
    """safe_v6: would `viewer` see the enemy piece on `square`? The arena's observation shows
    every square one of the viewer's pieces can move to (referee.observation). A square that
    holds an enemy piece is such a square iff a viewer piece attacks it (pseudo-legal capture;
    pawns only capture diagonally), or it holds the pawn that just moved two squares and a
    viewer pawn can take it en passant (the referee then also shows the passed pawn).
    The referee drops the en-passant square for the side NOT to move."""
    if board.is_attacked_by(viewer, square):
        return True
    ep = board.ep_square
    if ep is None or board.turn != viewer:
        return False
    passed = ep - 8 if viewer == chess.WHITE else ep + 8
    return (square == passed and board.piece_type_at(square) == chess.PAWN
            and bool(board.pawns & board.occupied_co[viewer]
                     & chess.BB_PAWN_ATTACKS[not viewer][ep]))


def hidden_check(board, checker):
    """safe_v6: `checker` attacks the other king, and the other side sees none of the
    attacking pieces (see sees_piece). False when that king is gone or not attacked."""
    defender = not checker
    king = board.king(defender)
    if king is None:
        return False
    attackers = board.attackers_mask(checker, king)
    if not attackers:
        return False
    return not any(sees_piece(board, defender, square) for square in chess.scan_forward(attackers))


def _passed_front(color, square):
    """safe_v22: the squares strictly ahead of a `color` pawn on `square`, on its own file and the
    adjacent files (an enemy pawn on any of them stops the pawn from being passed)."""
    file, rank = chess.square_file(square), chess.square_rank(square)
    ranks = range(rank + 1, 8) if color == chess.WHITE else range(0, rank)
    mask = 0
    for f in range(max(0, file - 1), min(7, file + 1) + 1):
        for r in ranks:
            mask |= chess.BB_SQUARES[chess.square(f, r)]
    return mask


PASSED_FRONT = {color: [_passed_front(color, square) for square in chess.SQUARES]
                for color in chess.COLORS}
REL_RANK6 = {chess.WHITE: chess.BB_RANK_6, chess.BLACK: chess.BB_RANK_3}
REL_RANK7 = {chess.WHITE: chess.BB_RANK_7, chess.BLACK: chess.BB_RANK_2}


def passer_bonus(board, color, pp6, pp7):
    """safe_v22 (task 4.32): pp6 for each passed pawn of `color` on its relative rank 6, pp7 for each
    one on its relative rank 7 (passed: no enemy pawn ahead on its file or an adjacent file)."""
    pawns = board.pawns & board.occupied_co[color] & (REL_RANK6[color] | REL_RANK7[color])
    if not pawns:
        return 0.0
    enemy = board.pawns & board.occupied_co[not color]
    bonus = 0.0
    for square in chess.scan_forward(pawns):
        if not PASSED_FRONT[color][square] & enemy:
            bonus += pp7 if chess.BB_SQUARES[square] & REL_RANK7[color] else pp6
    return bonus


class Search:
    """Caches live for one decision; only private copies of belief boards are pushed.

    reuse (safe_v5): worlds may repeat (weighted draws); a repeated world is risk-checked and
    searched only once per decision and its results are counted again. Off: the safe_v4 code."""

    def __init__(self, deadline, weights, values, reuse=False):
        self.deadline = deadline
        self.weights = weights
        self.values = values
        self.reuse = reuse
        self.nodes = 0
        self.move_cache = {}
        self.value_cache = {}
        self.world_cache = {}  # reuse: (world key, move) -> finished world_value
        self.risk_cache = {}   # reuse: (world key, moves) -> finished risk row, shared by risk passes
        self.root = None  # (side, balance) of the current world's root, for rel_eval
        # safe_v22 (task 4.32): pp_leaf adds the passed-pawn bonus to the material balance (pp6 /
        # pp7 pawns per passed pawn on its relative rank 6 / 7); pp_qpromo adds quiet queen
        # promotions to the quiescence move list. Both off (0) = safe_v21 exactly.
        self.pp = ((float(weights.get('pp6', 0.5)), float(weights.get('pp7', 1.5)))
                   if weights.get('pp_leaf', 0) else None)
        self.qpromo = bool(weights.get('pp_qpromo', 0))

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
            if captures:  # safe_v13: the same tuple, made faster (sorted_captures)
                self.move_cache[key] = self.sorted_captures(board)
            else:
                self.move_cache[key] = tuple(sorted(
                    board.generate_pseudo_legal_moves(),
                    key=lambda move: self.capture_order(board, move), reverse=True))
        return self.move_cache[key]

    def sorted_captures(self, board):
        """safe_v13: exactly tuple(sorted(board.generate_pseudo_legal_captures(),
        key=capture_order, reverse=True)) (test_v13 compares them), without the work python-chess
        does for captures that can never yield one (castling, pawn pushes) and without a key call per
        move. Generation order as python-chess: non-pawn pieces from the highest square down, each
        piece's targets from the highest down; then pawn captures (promotions Q, R, B, N); then en
        passant. Ties keep that order (the sort is stable: decorated with -index)."""
        turn = board.turn
        enemy = board.occupied_co[not turn]
        values = self.values
        pawn_value = values[chess.PAWN]
        king_key = (float('inf'), 0)
        decorated = []
        index = 0
        for from_square in chess.scan_reversed(board.occupied_co[turn] & ~board.pawns):
            targets = board.attacks_mask(from_square) & enemy
            if not targets:
                continue
            attacker = -values[board.piece_type_at(from_square)]
            for to_square in chess.scan_reversed(targets):
                victim = board.piece_type_at(to_square)
                order = king_key if victim == chess.KING else (values[victim], attacker)
                decorated.append((order, index, chess.Move(from_square, to_square)))
                index -= 1
        pawns = board.pawns & board.occupied_co[turn]
        if pawns:
            for from_square in chess.scan_reversed(pawns):
                for to_square in chess.scan_reversed(chess.BB_PAWN_ATTACKS[turn][from_square] & enemy):
                    victim = board.piece_type_at(to_square)
                    if chess.square_rank(to_square) in (0, 7):
                        for promotion in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
                            order = king_key if victim == chess.KING else (
                                values[victim] + values[promotion] - pawn_value, -pawn_value)
                            decorated.append((order, index,
                                              chess.Move(from_square, to_square, promotion)))
                            index -= 1
                    else:
                        order = king_key if victim == chess.KING else (values[victim], -pawn_value)
                        decorated.append((order, index, chess.Move(from_square, to_square)))
                        index -= 1
            ep = board.ep_square
            if ep and not chess.BB_SQUARES[ep] & board.occupied:
                capturers = (pawns & chess.BB_PAWN_ATTACKS[not turn][ep]
                             & chess.BB_RANKS[4 if turn else 3])
                for capturer in chess.scan_reversed(capturers):
                    decorated.append(((1, -pawn_value), index, chess.Move(capturer, ep)))
                    index -= 1
            if self.qpromo:
                # safe_v22 (task 4.32, pp_qpromo): quiet queen promotions join the list, ordered by
                # their gain (queen - pawn) like a capture-promotion of nothing.
                ahead = 8 if turn == chess.WHITE else -8
                for from_square in chess.scan_reversed(pawns & REL_RANK7[turn]):
                    to_square = from_square + ahead
                    if not chess.BB_SQUARES[to_square] & board.occupied:
                        decorated.append(((values[chess.QUEEN] - pawn_value, -pawn_value), index,
                                          chess.Move(from_square, to_square, chess.QUEEN)))
                        index -= 1
        decorated.sort(reverse=True)
        return tuple(move for _, _, move in decorated)

    def has_move(self, board):
        """safe_v13: does the side to move have any pseudo-legal move? The same answer as
        bool(self.moves(board)), without making and sorting the whole list (in safe_v12 the
        quiescence search did that at every node without captures). Unlike moves(), a miss does not
        store the full list (Codex 416b): the move cache then holds fewer entries, but every list
        read from it later is the same, so values and node counts do not change."""
        cached = self.move_cache.get((self.key(board), False))
        if cached is not None:
            return bool(cached)
        return next(iter(board.generate_pseudo_legal_moves()), None) is not None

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
        """Material (pawns) from the side to move's view, plus eval_v2 terms if on.
        safe_v22 (pp_leaf): plus the side to move's passed-pawn bonus minus the other side's
        (material path only; the world root uses this function too, so rel_eval scores changes)."""
        if self.weights.get('eval_v2', 0):
            from leaf import balance
            return balance(board, self.values, self.weights)
        value = sum(value * (chess.popcount(board.pieces_mask(pt, board.turn))
                             - chess.popcount(board.pieces_mask(pt, not board.turn)))
                    for pt, value in self.values.items() if value)
        if self.pp:
            value += (passer_bonus(board, board.turn, *self.pp)
                      - passer_bonus(board, not board.turn, *self.pp))
        return value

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
        if not captures and not self.has_move(board):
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
        """Our move -> opponent's best full-information reply -> capture search.

        safe_v6, fog_checks=1: the full-information search assumes a checked king always sees
        the check. In real games a check from a square the defender cannot see is often missed
        (cached arena games: we missed 29% of the hidden checks we could have escaped, our
        opponents 30% of ours, the top teams' opponents 23-30%; visible checks 0-8%). So:
          - a reply that checks our king from hidden squares is worth
            (1 - fog_miss_us) x (our best answer) + fog_miss_us x (loss);
          - our move that checks their king from squares hidden to them is worth
            (1 - fog_miss_them) x (their best reply) + fog_miss_them x (win).
        safe_v8 / safe_v11: a check that also captures uses fog_miss_us_capture /
        fog_miss_them_capture instead (< 0: the quiet rate).
        A position where the side to move can take the enemy king stays a plain win.
        fog_checks=0 runs exactly the safe_v5 code below."""
        self.check_time()
        if not board.is_pseudo_legal(move):
            return -1.0  # An inconsistent particle must never be pushed illegally.
        if self.weights.get('rel_eval', 0):
            self.root = (board.turn, self.balance(board))
        if self.weights.get('fog_checks', 0):
            return self.fog_world_value(board, move)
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

    def fog_world_value(self, board, move):
        """world_value with hidden-check misses (fog_checks=1); the root is already set."""
        side = board.turn
        miss_us = min(0.99, max(0.0, float(self.weights.get('fog_miss_us', 0.0))))
        # safe_v8: a checking reply that captures one of our pieces has its own miss rate
        # (< 0: the same as fog_miss_us, i.e. safe_v7).
        miss_capture = float(self.weights.get('fog_miss_us_capture', -1.0))
        miss_capture = miss_us if miss_capture < 0 else min(0.99, miss_capture)
        miss_them = min(0.99, max(0.0, float(self.weights.get('fog_miss_them', 0.0))))
        # safe_v11: our hidden check that also CAPTURES has its own miss rate (they see a piece
        # vanish). < 0: the same as fog_miss_them, i.e. safe_v10.
        miss_them_capture = float(self.weights.get('fog_miss_them_capture', -1.0))
        miss_them_capture = miss_them if miss_them_capture < 0 else min(0.99, miss_them_capture)
        if miss_them_capture != miss_them and board.is_capture(move):
            miss_them = miss_them_capture
        depth = max(0, int(self.weights['pimc_depth']))
        board.push(move)
        try:
            terminal = self.terminal(board)
            if terminal is not None:
                return -terminal  # Now it is the opponent's turn.
            replies = self.moves(board)
            if not replies:
                return 1.0
            surprise = miss_them if miss_them and hidden_check(board, side) else 0.0
            best = 1.0
            for reply in replies:
                self.check_time()
                miss = miss_capture if miss_capture != miss_us and board.is_capture(reply) else miss_us
                board.push(reply)
                try:
                    if (miss and self.terminal(board) is None
                            and hidden_check(board, not side)):
                        # (1 - q) v - q grows with v: search v below the matching bound.
                        limit = min(1.0, (best + miss) / (1.0 - miss))
                        value = self.quiescence(board, depth, -1.0, limit)
                        value = (1.0 - miss) * value - miss
                    else:
                        value = self.quiescence(board, depth, -1.0, best)
                finally:
                    board.pop()
                best = min(best, value)
                if best <= -1.0:
                    break
            if surprise:
                return (1.0 - surprise) * best + surprise
            return best
        finally:
            board.pop()

    def world_row(self, world, moves):
        """{move: world_value} for one world, searched on a private copy. With reuse, values
        finished earlier in this decision for the same position are taken from world_cache
        (world_value depends only on the position and the move)."""
        if not self.reuse:
            board = world.copy(stack=False)
            return {move: self.world_value(board, move) for move in moves}
        key, board, row = self.key(world), None, {}
        for move in moves:
            value = self.world_cache.get((key, move))
            if value is None:
                if board is None:
                    board = world.copy(stack=False)
                value = self.world_value(board, move)
                self.world_cache[(key, move)] = value
            row[move] = value
        return row

    def risk_row(self, world, moves, side):
        """{move: 1 if our king can be taken after it in this world, else 0}."""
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
        return row

    def risks(self, moves, worlds, side):
        """Complete world rounds; all legal moves get the same risk sample.

        safe_v5: worlds are (board, weight) pairs; risk = weighted share of the COMPLETED
        worlds in which our king can be taken (equal weights: count / completed, as in v4).
        With reuse, a repeated world is checked once and its row counted again; the rows are
        kept for the whole decision, so a second risk pass (bot.risk_check) only checks boards
        the first pass did not see."""
        pairs = world_pairs(worlds)
        uniform = equal_weights(pairs)
        counts = dict.fromkeys(moves, 0)
        weighted = dict.fromkeys(moves, 0.0)
        mass = 0.0
        completed = 0
        rows = self.risk_cache
        moves_key = tuple(moves) if self.reuse else None
        try:
            for world, weight in pairs:
                self.check_time()
                key = (self.key(world), moves_key) if self.reuse else None
                row = rows.get(key) if self.reuse else None
                if row is None:
                    row = self.risk_row(world, moves, side)
                    if self.reuse:
                        rows[key] = row
                for move, risk in row.items():
                    counts[move] += risk
                    if risk:
                        weighted[move] += weight
                mass += weight
                completed += 1
        except SearchExpired:
            pass
        if not completed:
            return {}, completed
        if uniform or not mass > 0:
            return {move: count / completed for move, count in counts.items()}, completed
        return {move: weighted[move] / mass for move in moves}, completed

    def evaluate(self, moves, worlds, risks, risk_worlds):
        """Only commit a world when every candidate's reply search has finished.

        Partial minimizations are optimistic; partial candidate rounds would give
        different moves different world samples. Neither enters the final score.

        safe_v5: (board, weight) worlds; the mean part is the weighted mean over the
        completed worlds, the min part stays the plain minimum over them. With reuse, a
        repeated world (weighted draws) is searched once and counted once per draw.
        """
        pairs = world_pairs(worlds)
        uniform = equal_weights(pairs)
        result = Result({}, risks, risk_worlds=risk_worlds)
        totals, minima = dict.fromkeys(moves, 0.0), dict.fromkeys(moves, 1.0)
        mass = 0.0
        try:
            for world, weight in pairs:
                self.check_time()
                row = self.world_row(world, moves)
                for move, value in row.items():
                    totals[move] += value if uniform else weight * value
                    minima[move] = min(minima[move], value)
                mass += weight
                result.worlds += 1
        except SearchExpired:
            result.expired = True
        if result.worlds:
            mean_weight = self.weights['pimc_mean']
            denominator = result.worlds if uniform or not mass > 0 else mass
            result.values = {move: mean_weight * totals[move] / denominator
                            + (1 - mean_weight) * minima[move] for move in moves}
        result.mass = completed_share(pairs, result.worlds)
        result.nodes = self.nodes
        return result
