"""Opponent move model for the belief (task 4.9).

pi(move | board) = (1 - eps) * softmax(w . f(board, move)) + eps / N over ALL N pseudo-legal moves
of the side to move (referee.FowBoard rules: no check rules, a king can be captured).

"Our" side = the side NOT to move (the belief owner); the side to move is the opponent ("mover").
The weights are fitted on real arena moves by tools/fit_opponent_model.py (opponent_weights.py).

Use in the belief: move_model = make_move_model() (default WEIGHTS and EPS from opponent_weights.py,
checked once; raises ValueError if unusable), then move_model(board) -> [(move, prob), ...] for all
pseudo-legal moves of the side to move, in generation order, summing to 1. The board is not changed.

Speed: one pass over the moves; everything that depends only on the board (attack maps, pins,
discovered-attack lines) is computed once per board, everything that depends only on the moving
piece once per piece. features() and move_logits() share this code path.
Only the standard library and python-chess (no numpy).
"""
import math

import chess

P, N, B, R, Q, K = chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING

FEATURES = [
    'cap_P', 'cap_N', 'cap_B', 'cap_R', 'cap_Q',     # captured piece type (en passant = pawn)
    'pc_N', 'pc_B', 'pc_R', 'pc_Q', 'pc_K',          # moving piece type (pawn = reference)
    'check_direct',   # after the move the moved piece attacks our king (post-move occupancy)
    'check_disc',     # after the move another piece of the mover attacks our king (discovered)
    'check_capture',  # check_direct or check_disc, and the move captures
    'check_R', 'check_Q',  # check_direct by a rook / a queen (type after the move; a castling
                           # check counts only as check_direct)
    'dist_king',      # Chebyshev distance from the destination to our king
    'approach',       # distance(origin, our king) - distance(destination, our king)
    'q_approach',     # approach, queen moves only
    'hang',           # value of the moving piece if we attack the destination and no other piece
                      # of the mover defends it
    'see_loss',       # rough exchange loss on the destination: the value if undefended, else
                      # value - value of our cheapest attacker (if positive)
    'escape',         # value of the moving piece if we attack the origin but not the destination
    'from_loss',      # rough exchange loss of the moving piece if it stayed on its origin
    'threat',         # value of our most valuable non-king piece attacked from the destination
    'king_zone',      # squares of our king zone (king + neighbours) attacked from the destination
    'push',           # pawn single push (not a promotion)
    'double_push',    # pawn double push
    'promo_Q',        # promotion to a queen
    'promo_under',    # promotion to a knight, bishop or rook
    'castle',         # castling
    'forward',        # rank progress toward our side (knight, bishop, rook, queen)
    'center_gain',    # centralization gain (knight, bishop, rook, queen)
    'pawn_center',    # centralization gain (pawn moves)
    'develop',        # knight or bishop leaving the mover's back rank
    'mobility_gain',  # change of the attacked squares not holding the mover's own pieces
                      # (knight, bishop, rook, queen; not promotions)
    'suicide',        # after the move our pieces attack the mover's king (it can be captured)
    'suicide_check',  # suicide while the mover's king was already attacked (did not escape)
]
INDEX = {name: i for i, name in enumerate(FEATURES)}
ATTACK_FEATURES = ('check_direct', 'check_disc')  # a move "attacks our king" if either is 1

VALUE = (0, 1, 3, 3, 5, 9, 0)  # by piece type; the king counts 0 in the value features

_BB = chess.BB_SQUARES
_ALL = chess.BB_ALL
_FILE_A, _FILE_H = chess.BB_FILE_A, chess.BB_FILE_H
_KNIGHT = chess.BB_KNIGHT_ATTACKS
_KING = chess.BB_KING_ATTACKS
_PAWN = chess.BB_PAWN_ATTACKS
_DIAG_A, _DIAG_M = chess.BB_DIAG_ATTACKS, chess.BB_DIAG_MASKS
_FILE_AT, _FILE_M = chess.BB_FILE_ATTACKS, chess.BB_FILE_MASKS
_RANK_AT, _RANK_M = chess.BB_RANK_ATTACKS, chess.BB_RANK_MASKS
_RAYS = chess.BB_RAYS
_BETWEEN = [[chess.between(a, b) for b in range(64)] for a in range(64)]
_DIST = [[chess.square_distance(a, b) for b in range(64)] for a in range(64)]
_ZERO = [0] * 64
# Ring around the centre: 0 for d4/e4/d5/e5 ... 3 for the edge.
_RING = [max(abs(2 * chess.square_file(s) - 7), abs(2 * chess.square_rank(s) - 7)) // 2 for s in range(64)]
_ORTHO = [_RANK_AT[s][0] | _FILE_AT[s][0] for s in range(64)]
_DIAGS = [_DIAG_A[s][0] for s in range(64)]

try:  # fitted defaults (generated file); without it the model is uniform
    from opponent_weights import WEIGHTS as DEFAULT_WEIGHTS, EPS as DEFAULT_EPS
except ImportError:  # pragma: no cover - only before the first fit
    DEFAULT_WEIGHTS, DEFAULT_EPS = {}, 0.0


def _bits(bb):
    while bb:
        low = bb & -bb
        yield low.bit_length() - 1
        bb ^= low


def _attacks(pt, sq, color, occ):
    """Squares attacked by a piece of type pt and colour color on sq, with occupancy occ."""
    if pt == P:
        return _PAWN[color][sq]
    if pt == N:
        return _KNIGHT[sq]
    if pt == K:
        return _KING[sq]
    if pt == B:
        return _DIAG_A[sq][_DIAG_M[sq] & occ]
    if pt == R:
        return _RANK_AT[sq][_RANK_M[sq] & occ] | _FILE_AT[sq][_FILE_M[sq] & occ]
    return (_DIAG_A[sq][_DIAG_M[sq] & occ] | _RANK_AT[sq][_RANK_M[sq] & occ]
            | _FILE_AT[sq][_FILE_M[sq] & occ])


def _lone_blockers(board, king, attacker_color, blocker_color):
    """Squares of blocker_color pieces that are the only piece between `king` and a slider of
    attacker_color (the slider would attack `king` if that piece left the line)."""
    occ = board.occupied
    sliders = ((_ORTHO[king] & (board.rooks | board.queens))
               | (_DIAGS[king] & (board.bishops | board.queens))) & board.occupied_co[attacker_color]
    found = 0
    for s in _bits(sliders):
        between = _BETWEEN[king][s] & occ
        if between and not between & (between - 1):
            found |= between
    return found & board.occupied_co[blocker_color]


def _scan(board, wvec=None):
    """All pseudo-legal moves of the side to move, in generation order, with their feature vectors
    (wvec None) or their logits (wvec = weights in FEATURES order). The single code path behind
    features() and move_logits()."""
    me = board.turn
    us = not me
    occ = board.occupied
    ours = board.occupied_co[us]
    mine = board.occupied_co[me]
    pawns, knights, bishops, rooks, queens, kings = (board.pawns, board.knights, board.bishops,
                                                     board.rooks, board.queens, board.kings)
    ptype = [0] * 64
    for pt, bb in ((P, pawns), (N, knights), (B, bishops), (R, rooks), (Q, queens), (K, kings)):
        while bb:
            low = bb & -bb
            ptype[low.bit_length() - 1] = pt
            bb ^= low
    ksq = board.king(us)           # our king (the belief owner's)
    kbb = _BB[ksq] if ksq is not None else 0
    kdist = _DIST[ksq] if ksq is not None else _ZERO
    zone = (kbb | _KING[ksq]) if ksq is not None else 0
    mk = board.king(me)            # the mover's king

    # Our attack map, by attacker class (to find our cheapest attacker of a square).
    our_p = pawns & ours
    if us == chess.WHITE:
        atk_p = (((our_p & ~_FILE_A) << 7) | ((our_p & ~_FILE_H) << 9)) & _ALL
    else:
        atk_p = ((our_p & ~_FILE_A) >> 9) | ((our_p & ~_FILE_H) >> 7)
    atk_minor = 0
    for s in _bits(knights & ours):
        atk_minor |= _KNIGHT[s]
    for s in _bits(bishops & ours):
        atk_minor |= _DIAG_A[s][_DIAG_M[s] & occ]
    atk_r = 0
    for s in _bits(rooks & ours):
        atk_r |= _RANK_AT[s][_RANK_M[s] & occ] | _FILE_AT[s][_FILE_M[s] & occ]
    atk_q = 0
    for s in _bits(queens & ours):
        atk_q |= _attacks(Q, s, us, occ)
    our_atk = atk_p | atk_minor | atk_r | atk_q | (_KING[ksq] if ksq is not None else 0)

    def exchange_loss(sq_bb, value, defenders):
        """Rough loss of a piece worth `value` standing on a square we attack."""
        if not sq_bb & defenders:
            return value
        if sq_bb & atk_p:
            cheapest = 1
        elif sq_bb & atk_minor:
            cheapest = 3
        elif sq_bb & atk_r:
            cheapest = 5
        elif sq_bb & atk_q:
            cheapest = 9
        else:
            return 0  # only our king attacks it, and it is defended
        return value - cheapest if value > cheapest else 0

    # The mover's own attack map: squares attacked at least once (def1) and twice (def2).
    my_p = pawns & mine
    if me == chess.WHITE:
        left, right = ((my_p & ~_FILE_A) << 7) & _ALL, ((my_p & ~_FILE_H) << 9) & _ALL
    else:
        left, right = (my_p & ~_FILE_A) >> 9, (my_p & ~_FILE_H) >> 7
    def2 = left & right
    def1 = left | right
    for s in _bits(mine & ~pawns):
        a = _attacks(ptype[s], s, me, occ)
        def2 |= def1 & a
        def1 |= a

    disc = _lone_blockers(board, ksq, me, me) if ksq is not None else 0
    if mk is not None:
        pinned = _lone_blockers(board, mk, us, me)
        in_check = bool(board.attackers_mask(us, mk))
    else:
        pinned, in_check = 0, False
    sign = 1 if me == chess.WHITE else -1
    back = 0 if me == chess.WHITE else 7
    ours_q, ours_r, ours_minor = ours & queens, ours & rooks, ours & (knights | bishops)
    if wvec is not None:  # logits: a sparse sum of the same values the vector below holds
        (w_cp, w_cn, w_cb, w_cr, w_cq, w_pn, w_pb, w_pr, w_pq, w_pk, w_check, w_disc, w_check_cap,
         w_check_r, w_check_q, w_dist, w_appr,
         w_qappr, w_hang, w_see, w_escape, w_from, w_threat, w_zone, w_push, w_double, w_promo_q,
         w_promo_u, w_castle, w_forward, w_center, w_pawn_center, w_develop, w_mobility, w_suicide,
         w_suicide_check) = wvec
        w_cap = (0.0, w_cp, w_cn, w_cb, w_cr, w_cq, 0.0)
        w_piece = (0.0, 0.0, w_pn, w_pb, w_pr, w_pq, w_pk)
        w_check_by = (0.0, 0.0, 0.0, 0.0, w_check_r, w_check_q, 0.0)
        w_suicide_all = w_suicide + (w_suicide_check if in_check else 0.0)

    out = []
    last = -1
    for move in board.generate_pseudo_legal_moves():
        f = move.from_square
        t = move.to_square
        if f != last:  # values that depend only on the moving piece
            last = f
            fb = _BB[f]
            p = ptype[f]
            value = VALUE[p]
            officer = N <= p <= Q
            from_attacked = fb & our_atk
            from_loss = exchange_loss(fb, value, def1) if value and from_attacked else 0
            d_from = kdist[f]
            mine_after = mine & ~fb
            if officer:
                mob_from = (_attacks(p, f, me, occ) & ~mine).bit_count()
                ring_from = _RING[f]
                develop = 1 if (p == N or p == B) and (f >> 3) == back else 0
            disc_from = fb & disc
            exposed = in_check or fb & pinned
            o2 = occ & ~fb
        tb = _BB[t]
        c = ptype[t]
        promo = move.promotion
        q = promo or p
        cap_bb = 0
        castle = False
        if p == K and (t - f == 2 or f - t == 2):
            castle = True
            rook_from, rook_to = (f + 3, f + 1) if t > f else (f - 4, f - 1)
            occ2 = (o2 & ~_BB[rook_from]) | tb | _BB[rook_to]
            atk = (_KING[t] | _RANK_AT[rook_to][_RANK_M[rook_to] & occ2]
                   | _FILE_AT[rook_to][_FILE_M[rook_to] & occ2])
        else:
            if p == P and not c and (f ^ t) & 7:  # a diagonal pawn move to an empty square: en passant
                c = P
                cap_bb = _BB[t - 8 * sign]
                occ2 = (o2 & ~cap_bb) | tb
            else:
                occ2 = o2 | tb
            if q == P:
                atk = _PAWN[me][t]
            elif q == N:
                atk = _KNIGHT[t]
            elif q == B:
                atk = _DIAG_A[t][_DIAG_M[t] & occ2]
            elif q == R:
                atk = _RANK_AT[t][_RANK_M[t] & occ2] | _FILE_AT[t][_FILE_M[t] & occ2]
            elif q == Q:
                atk = (_DIAG_A[t][_DIAG_M[t] & occ2] | _RANK_AT[t][_RANK_M[t] & occ2]
                       | _FILE_AT[t][_FILE_M[t] & occ2])
            else:
                atk = _KING[t]
        # Attack on our king.
        check_direct = 1 if atk & kbb else 0
        if castle or cap_bb:
            # Exact test for the two moves that move or remove a second piece: new attackers among
            # the mover's other pieces (not the king and rook, or the pawn, that moved).
            if ksq is not None:
                others = board.attackers_mask(me, ksq, occ2) & mine & ~fb
                if castle:
                    others &= ~_BB[rook_from]
                check_disc = 1 if others & ~board.attackers_mask(me, ksq) else 0
            else:
                check_disc = 0
        else:
            check_disc = 1 if disc_from and not _RAYS[ksq][f] & tb else 0
        d_to = kdist[t]
        # The mover's own king after the move.
        if mk is None:
            suicide = 0
        elif p == K:  # also castling: occ2 has the rook on its new square
            suicide = 1 if board.attackers_mask(us, t, occ2) else 0
        elif exposed or cap_bb:
            suicide = 1 if board.attackers_mask(us, mk, occ2) & ~tb & ~cap_bb else 0
        else:
            suicide = 0
        # Exchange values.
        if value and tb & our_atk:
            defenders = def1 if (p == P and not c) else def2  # the piece itself does not count
            see_loss = exchange_loss(tb, value, defenders)
            hang = 0 if tb & defenders else value
            escape = 0
        else:
            see_loss = hang = 0
            escape = value if from_attacked else 0
        hit = atk & ours
        if not hit:
            threat = 0
        elif hit & ours_q:
            threat = 9
        elif hit & ours_r:
            threat = 5
        elif hit & ours_minor:
            threat = 3
        else:
            threat = 1 if hit & our_p else 0
        if officer:
            forward = sign * ((t >> 3) - (f >> 3))
            center = ring_from - _RING[t]
            mobility = (atk & ~mine_after).bit_count() - mob_from
            dev = develop
            pawn_center = 0
        else:
            forward = center = mobility = dev = 0
            pawn_center = _RING[f] - _RING[t] if p == P else 0
        zone_hits = (atk & zone).bit_count()
        approach = d_from - d_to
        if wvec is None:
            vec = (
                c == P, c == N, c == B, c == R, c == Q,
                p == N, p == B, p == R, p == Q, p == K,
                check_direct, check_disc, (check_direct or check_disc) and c != 0,
                check_direct and q == R, check_direct and q == Q,
                d_to, approach, approach if p == Q else 0,
                hang, see_loss, escape, from_loss, threat, zone_hits,
                p == P and not c and not promo and (t - f == 8 or f - t == 8),
                p == P and (t - f == 16 or f - t == 16),
                promo == Q, promo is not None and promo != Q,
                castle, forward, center, pawn_center, dev, mobility,
                suicide, suicide and in_check,
            )
            out.append((move, [float(v) for v in vec]))
            continue
        z = w_cap[c] + w_piece[p] + w_dist * d_to + w_appr * approach
        if check_direct or check_disc:
            if check_direct:
                z += w_check + w_check_by[q]
            if check_disc:
                z += w_disc
            if c:
                z += w_check_cap
        if see_loss:
            z += w_see * see_loss + w_hang * hang
        if escape:
            z += w_escape * escape
        if from_loss:
            z += w_from * from_loss
        if threat:
            z += w_threat * threat
        if zone_hits:
            z += w_zone * zone_hits
        if suicide:
            z += w_suicide_all
        if officer:
            z += w_forward * forward + w_center * center + w_mobility * mobility
            if dev:
                z += w_develop
            if p == Q:
                z += w_qappr * approach
        elif p == P:
            z += w_pawn_center * pawn_center
            if promo:
                z += w_promo_q if promo == Q else w_promo_u
            elif not c:
                z += w_push if (t - f == 8 or f - t == 8) else w_double
        elif castle:
            z += w_castle
        out.append((move, z))
    return out


def weight_vector(weights):
    """The weights as a list in FEATURES order (missing features count 0). Raises ValueError for
    unknown feature names or non-finite values."""
    unknown = set(weights) - set(FEATURES)
    if unknown:
        raise ValueError(f'unknown opponent-model features: {sorted(unknown)}')
    vec = [float(weights.get(name, 0.0)) for name in FEATURES]
    if not all(math.isfinite(v) for v in vec):
        raise ValueError('opponent-model weights must be finite')
    return vec


_LAST = [None, None, None]  # the last weights dict seen, a snapshot of its items, its weight vector


def _cached_vector(weights):
    """weight_vector(weights), validated once per weights dict (re-done if the dict changed)."""
    items = tuple(weights.items())
    if _LAST[0] is weights and _LAST[1] == items:
        return _LAST[2]
    vec = weight_vector(weights)
    _LAST[:] = [weights, items, vec]
    return vec


def _check_eps(eps):
    eps = float(eps)
    if not 0.0 <= eps <= 1.0:
        raise ValueError(f'eps must be in [0, 1], got {eps}')
    return eps


def check_weights(weights, eps=0.0):
    """Raise ValueError if the weights or eps are not usable."""
    weight_vector(weights)
    _check_eps(eps)


def feature_rows(board):
    """[(move, feature list)] for all pseudo-legal moves of the side to move, in generation order."""
    return _scan(board)


def features(board, move):
    """Feature values (in FEATURES order) of one pseudo-legal move of the side to move."""
    for candidate, vec in _scan(board):
        if candidate == move:
            return vec
    raise ValueError(f'{move} is not a pseudo-legal move in {board.fen()}')


def move_logits(board, weights):
    """[(move, logit)] for ALL pseudo-legal moves of the side to move, in generation order."""
    return _scan(board, _cached_vector(weights))


def softmax_mix(logits, eps):
    """(1 - eps) * softmax(logits) + eps / n, computed stably (max logit subtracted)."""
    n = len(logits)
    if not n:
        return []
    top = max(logits)
    exps = [math.exp(z - top) for z in logits]
    scale = (1.0 - eps) / sum(exps)
    floor = eps / n
    return [e * scale + floor for e in exps]


def _probabilities(board, wvec, eps):
    pairs = _scan(board, wvec)
    probs = softmax_mix([z for _, z in pairs], eps)
    return [(move, prob) for (move, _), prob in zip(pairs, probs)]


def move_probabilities(board, weights=None, eps=None):
    """[(move, probability)] over ALL pseudo-legal moves of the side to move (generation order);
    the probabilities sum to 1. Defaults come from opponent_weights.py."""
    if weights is None:
        weights = DEFAULT_WEIGHTS
    eps = _check_eps(DEFAULT_EPS if eps is None else eps)
    return _probabilities(board, _cached_vector(weights), eps)


def make_move_model(weights=None, eps=None):
    """A `move_model(board) -> [(move, prob)]` callable for BeliefTracker. The weights and eps are
    checked once here (ValueError if unusable), so each call does only the per-board work."""
    weights = DEFAULT_WEIGHTS if weights is None else weights
    eps = DEFAULT_EPS if eps is None else float(eps)
    check_weights(weights, eps)
    wvec = weight_vector(weights)

    def move_model(board):
        return _probabilities(board, wvec, eps)

    return move_model
