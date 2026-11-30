"""safe_v37 (task 4.54, WP2 ISX3-min, plan logs/task454_plan.md): value what each side can see at plies 2-3.

PIMC (pimc.py, fowcore) values our move a in each world w with a clairvoyant opponent at ply 2 (our ambushes
are worth nothing) and a clairvoyant second move of ours at ply 3 (a hidden attack on us looks harmless).
ISX3 recomputes the value of the top moves A0 with:
  - his reply r ~ pi(r | B1), B1 = push(w, a): the belief's own reply model (opp_clone.MixModel: 0.75 x
    [0.99 x pop_v2 net + 0.01 / N] + 0.25 x linear) times the calibration factors f[class, bin] of
    isx_calib.json (tools/calib_reply_model.py, S0'), renormalized; a king capture gets probability 1; the
    top replies up to isx_mass (0.9) of the mass or isx_replies (8), renormalized;
  - our second move a2 chosen per information set I2 = (a, O_a, O_r) (perfect recall: our observation after a
    and after r), a2*(I2) = argmax over a2 of sum_{(w, r) in I2} b_w pi(r | w, a) L(w, a, r, a2);
  - leaves L = fowcore's world values of B2 = push(B1, r) at extra 0 against the fixed decision-root
    reference (isx_ref_mode 1, isx_ref_balance = fow_balance(w)), so the material changed by a and r counts;
  - Q_w(a) = sum_r pi(r | w, a) L(w, a, r, a2*(I2)); V_isx(a) = 0.9 sum_w b_w Q_w(a) + 0.1 min_w Q_w(a) over
    the prefix of worlds complete for every move of A0 (weights renormalized over that prefix).
bot.py mixes V = isx_lambda V_isx + (1 - isx_lambda) V_PIMC on A0 when at least isx_min_worlds worlds are
complete; otherwise PIMC's choice stands.

Who runs what:
  - the worker processes (workers.py, message kinds 'init_isx' and 'isx'): Engine, one per worker, built at
    init with its own 1-thread ONNX session; Engine.world() does the per-(w, a) work of one world;
  - the main process: Game (the staleness tracker fed with every observation, the counters, the state of
    the last decision), heaviest_worlds() (equal weights: a seeded random tie-break, tie_seed(); plan
    Amendment 1), stale_maps(), aggregate() and mixed().
The classification and staleness functions below are copied VERBATIM from tools/calib_reply_model.py (the
bot folder cannot import tools/); test_v37b checks that the two source texts are identical.
"""
import hashlib
import json
import math
import random
import time
from pathlib import Path

import chess

import fastsearch

HERE = Path(__file__).resolve().parent
CALIB_FILE = HERE / 'isx_calib.json'
MIN_SECONDS = 0.35  # the hook runs only with at least this much of the decision's time left (plan)
NOT_TERMINAL = 2.0  # fastsearch.probe()[0] when the position is not over

# --- reference functions shared with play (stage 2 must use exactly these: copy or import) ---
CLASSES = ('walk_big', 'walk_pawn', 'king_hidden', 'escape_hidden', 'th_quiet')
STALE_BINS = ('0-2', '3-6', '7+/never')
CELLS = ('walk_big/0-2', 'walk_big/3-6', 'walk_big/7+', 'walk_pawn/0-2', 'walk_pawn/3-6', 'walk_pawn/7+',
         'king_hidden', 'escape_hidden', 'th_quiet')
POOLED = {'walk_big': (0, 1, 2), 'walk_pawn': (3, 4, 5), 'king_hidden': (6,), 'escape_hidden': (7,),
          'th_quiet': (8,)}
NEVER = 1 << 20
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
SYMBOL_TYPE = {c: t for t, c in zip(range(1, 7), 'pnbrqk')}


def stale_bin(plies):
    """0: 0-2 plies, 1: 3-6 plies, 2: 7 or more plies, or never."""
    return 0 if plies <= 2 else (1 if plies <= 6 else 2)


def certainly_seen(view, side):
    """Squares of `side`'s pieces that the enemy certainly sees, judged from `side`'s own 64-character view:
    an enemy piece shown in the view attacks the square through squares shown empty ('-'). '?' squares
    and pieces block, so this is a subset of the squares the enemy really sees."""
    white = side == chess.WHITE
    occupied = 0
    own = 0
    enemy = []
    for sq, ch in enumerate(view):
        if ch == '-':
            continue
        occupied |= chess.BB_SQUARES[sq]
        if ch == '?':
            continue
        if ch.isupper() == white:
            own |= chess.BB_SQUARES[sq]
        else:
            enemy.append((sq, SYMBOL_TYPE[ch.lower()]))
    seen = 0
    for sq, piece in enemy:
        if piece == chess.PAWN:
            attacks = chess.BB_PAWN_ATTACKS[not side][sq]
        elif piece == chess.KNIGHT:
            attacks = chess.BB_KNIGHT_ATTACKS[sq]
        elif piece == chess.KING:
            attacks = chess.BB_KING_ATTACKS[sq]
        else:
            attacks = 0
            if piece in (chess.BISHOP, chess.QUEEN):
                attacks |= chess.BB_DIAG_ATTACKS[sq][chess.BB_DIAG_MASKS[sq] & occupied]
            if piece in (chess.ROOK, chess.QUEEN):
                attacks |= (chess.BB_RANK_ATTACKS[sq][chess.BB_RANK_MASKS[sq] & occupied]
                            | chess.BB_FILE_ATTACKS[sq][chess.BB_FILE_MASKS[sq] & occupied])
        seen |= attacks & own
    return seen


class Staleness:
    """Per piece of `side` (keyed by its square): the ply of the last observation in which it was certainly
    seen on that square. observe(ply, view) after every ply (both players' moves), moved(board, move)
    before our own move is pushed."""

    def __init__(self, side):
        self.side = side
        self.last = {}

    def observe(self, ply, view):
        white = self.side == chess.WHITE
        own = {sq for sq, ch in enumerate(view) if ch not in '-?' and ch.isupper() == white}
        self.last = {sq: p for sq, p in self.last.items() if sq in own}
        for sq in chess.SquareSet(certainly_seen(view, self.side)):
            self.last[sq] = ply

    def moved(self, board, move):
        """Our `move` on `board` (before it is pushed): the moved piece (and the castling rook) start unseen."""
        touched = {move.from_square, move.to_square}
        if board.is_castling(move):
            rank = chess.square_rank(move.from_square)
            if chess.square_file(move.to_square) > chess.square_file(move.from_square):
                touched |= {chess.square(7, rank), chess.square(5, rank)}
            else:
                touched |= {chess.square(0, rank), chess.square(3, rank)}
        for sq in touched:
            self.last.pop(sq, None)

    def plies(self, square, ply):
        """Plies at `ply` since the piece on `square` was last certainly seen there (NEVER if not)."""
        last = self.last.get(square)
        return NEVER if last is None else ply - last


def hidden_check_by(board, checker, defender_view_sees):
    """True if `checker` attacks the defender's king on `board` and the defender sees none of the attackers
    (defender_view_sees(square) -> bool)."""
    king = board.king(not checker)
    if king is None:
        return False
    attackers = board.attackers_mask(checker, king)
    return bool(attackers) and not any(defender_view_sees(sq) for sq in chess.SquareSet(attackers))


def reply_cells(board, move, mover_view, stale_plies, probe):
    """Cell indices (into CELLS) of the mover's `move` on `board` (the mover to move). mover_view: the
    mover's 64-character view of `board`; stale_plies(square) -> plies since our piece there was certainly
    seen; probe(board_after) -> (terminal, hidden_check(side to move), hidden_check(other side)) as
    fastsearch.probe. Also returns the board after the move."""
    mover = board.turn
    us = not mover
    after = board.copy(stack=False)
    after.push(move)
    cells = []
    to = move.to_square
    attackers = after.attackers_mask(us, to)
    if attackers:
        squares = list(chess.SquareSet(attackers))
        hidden = [sq for sq in squares if mover_view[sq] == '?']
        if len(hidden) == len(squares):
            if board.piece_type_at(move.from_square) == chess.KING:
                cells.append(6)  # king_hidden
            else:
                moved_value = VAL[after.piece_type_at(to)]
                defended = bool(after.attackers_mask(mover, to))
                cheapest = min(100 if after.piece_type_at(sq) == chess.KING else VAL[after.piece_type_at(sq)]
                               for sq in squares)
                loss = moved_value if not defended else max(0, moved_value - cheapest)
                if cheapest == 100 and defended:
                    loss = 0
                if loss >= 1:
                    b = stale_bin(min(stale_plies(sq) for sq in hidden))
                    cells.append((0 if loss >= 3 else 3) + b)
    if not board.is_capture(move) and probe(after)[2]:
        cells.append(8)  # th_quiet: after the move we (to move) cannot see who checks our king
    return cells, after


def in_hidden_check(board, mover_view):
    """The mover's king is attacked on `board` and every attacker is on a '?' square of the mover's view."""
    king = board.king(board.turn)
    if king is None:
        return False
    attackers = board.attackers_mask(not board.turn, king)
    return bool(attackers) and all(mover_view[sq] == '?' for sq in chess.SquareSet(attackers))


def escapes(after, mover):
    king = after.king(mover)
    return king is not None and not after.is_attacked_by(not mover, king)
# --- end of the reference functions ---


# ---------------------------------------------------------------- calibration and the reply distribution

MEAN = 0.9  # V_isx = MEAN x weighted mean of Q + (1 - MEAN) x min of Q (plan; = PIMC's pimc_mean)


def factor_vector(factors):
    """The 9 factors of isx_calib.json's 'factors' in CELLS order."""
    walk_big, walk_pawn = list(factors['walk_big']), list(factors['walk_pawn'])
    if len(walk_big) != len(STALE_BINS) or len(walk_pawn) != len(STALE_BINS):
        raise ValueError('the walk factors need one value per staleness bin')
    out = [float(x) for x in walk_big + walk_pawn] + [float(factors[name]) for name in
                                                      ('king_hidden', 'escape_hidden', 'th_quiet')]
    if len(out) != len(CELLS) or not all(math.isfinite(x) and x >= 0.0 for x in out):
        raise ValueError(f'bad calibration factors {out}')
    return out


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_calibration(path=CALIB_FILE, check_files=True):
    """(factor vector in CELLS order, the calibration's reply-model record) from isx_calib.json. ValueError when
    the file does not use this module's classes, bins and cells, or (check_files) when the network or the linear
    weights next to this file are not the ones the factors were fitted for (sha256)."""
    data = json.loads(Path(path).read_text())
    if (tuple(data['cells']) != CELLS or tuple(data['classes']) != CLASSES
            or tuple(data['stale_bins']) != STALE_BINS):
        raise ValueError('isx_calib.json does not use the cells of isx.py')
    record = dict(data['opponent_model'])
    if check_files:
        for key, name in (('net_sha256', record['net']), ('linear_sha256', record['linear'])):
            if sha256(HERE / name) != record[key]:
                raise ValueError(f'{name} is not the file the calibration was fitted for')
    return factor_vector(data['factors']), record


def calibrated(b1, pairs, mover_view, stale_plies, factors):
    """[(move, probability)] in `pairs` order: the reply model's probability times the factors of the move's
    cells (reply_cells on B1, plus escape_hidden when the mover escapes a hidden check, as in training; a move
    in several cells gets the product), renormalized. A reply that captures our king gets probability 1."""
    mover = b1.turn
    king = b1.king(not mover)
    if king is not None:
        for move, _ in pairs:
            if move.to_square == king:
                return [(move, 1.0)]
    check = in_hidden_check(b1, mover_view)
    out, total = [], 0.0
    for move, probability in pairs:
        cells, after = reply_cells(b1, move, mover_view, stale_plies, fastsearch.probe)
        if check and escapes(after, mover):
            cells.append(7)
        weight = float(probability)
        for cell in sorted(set(cells)):
            weight *= factors[cell]
        out.append((move, weight))
        total += weight
    if not (total > 0.0 and math.isfinite(total)):
        raise ValueError(f'the calibrated reply weights sum to {total!r}')
    return [(move, weight / total) for move, weight in out]


def top_replies(distribution, mass, count):
    """The most likely replies (equal probabilities keep the model's order) until their summed probability
    reaches `mass` or there are `count` of them, renormalized: [(move, probability)]."""
    order = sorted(range(len(distribution)), key=lambda i: -distribution[i][1])
    kept, total = [], 0.0
    for i in order:
        if len(kept) >= count or (kept and total >= mass):
            break
        kept.append(distribution[i])
        total += distribution[i][1]
    return [(move, probability / total) for move, probability in kept]


# ---------------------------------------------------------------- the per-world work (worker processes)

def evaluate_move(world, move, ply, stale, model, factors, params, settings, deadline, policy='model'):
    """ISX3's work for our `move` in `world` (we are to move; `ply` = plies played at the decision).
    Returns (outcome, nodes), outcome one of:
      ('value', v): no decision of ours follows. The move is not pseudo-legal here: -1 (as fastsearch.row);
        the game is over after it: today's value -terminal; he has no reply: +1.
      ('replies', O_a, [(pi, t, O_r, codes, values), ...]): his kept replies. t is the value of a position that
        is over after the reply (+1 / -1 / 0; -1 also when we then have no move), else None and `values` are
        fowcore's world values of our moves `codes` (move_codes order) at extra 0 against the fixed root
        reference (`params` = fastsearch.params_ref). O_a, O_r: our 64-character views after a and after r.
    policy 'model': pi = the calibrated reply model (model.ply = ply + 1: plies before his move), the top replies
    up to settings['isx_mass'] or settings['isx_replies']. policy 'clairvoyant' (test T2): every reply is
    searched and pi := 1 on the first reply of lowest value for us (the PIMC opponent)."""
    us = world.turn
    if not world.is_pseudo_legal(move):
        return ('value', -1.0), 0
    b1 = world.copy(stack=False)
    b1.push(move)
    terminal = fastsearch.probe(b1)[0]
    if terminal != NOT_TERMINAL:
        return ('value', -terminal), 0
    view_a = fastsearch.view(b1, us)
    if policy == 'clairvoyant':
        candidates = [(reply, 1.0) for reply in b1.generate_pseudo_legal_moves()]
    else:
        model.ply = ply + 1
        pairs = model(b1)
        if getattr(model, 'off', False):
            raise RuntimeError('the reply model switched itself off')
        if not pairs:
            return ('value', 1.0), 0
        mover_view = fastsearch.view(b1, not us)

        def stale_plies(square):
            return stale.get(square, NEVER)

        candidates = top_replies(calibrated(b1, pairs, mover_view, stale_plies, factors),
                                 float(settings['isx_mass']), max(1, int(settings['isx_replies'])))
    if not candidates:
        return ('value', 1.0), 0
    replies, nodes = [], 0
    for reply, pi in candidates:
        b2 = b1.copy(stack=False)
        b2.push(reply)
        terminal = fastsearch.probe(b2)[0]
        if terminal != NOT_TERMINAL:
            replies.append((pi, terminal, None, (), ()))
            continue
        view_r = fastsearch.view(b2, us)
        codes = fastsearch.move_codes(b2)  # P3-3: row_codes only ever gets move_codes() output
        if not codes:
            replies.append((pi, -1.0, view_r, (), ()))  # no move is a loss (fowcore, referee)
            continue
        values, count = fastsearch.row_codes(b2, codes, params, deadline)
        nodes += count
        replies.append((pi, None, view_r, tuple(codes), tuple(values)))
    if policy == 'clairvoyant':
        lowest, kept = None, None
        for entry in replies:
            value = entry[1] if entry[1] is not None else max(entry[4])
            if lowest is None or value < lowest:
                lowest, kept = value, entry
        replies = [(1.0,) + kept[1:]]
    return ('replies', view_a, replies), nodes


def evaluate_world(world, moves, ply, stale, model, factors, weights, values, settings, deadline, policy='model'):
    """evaluate_move for each of `moves` in `world` (stale: one {square: plies} map per move). The rows use the
    search settings `weights` at extra 0 with fog_checks as given, against the fixed reference fow_balance(world)
    (our leaf balance at the decision root). Returns (outcomes, nodes); raises fastsearch.Expired at the
    deadline."""
    base = dict(weights, cpp_extra=0)
    reference = fastsearch.balance(world, base, values)
    params = fastsearch.params_ref(base, values, reference)
    outcomes, nodes = [], 0
    for move, plies in zip(moves, stale):
        if time.monotonic() >= deadline:
            raise fastsearch.Expired
        outcome, count = evaluate_move(world, move, ply, plies, model, factors, params, settings, deadline, policy)
        outcomes.append(outcome)
        nodes += count
    return outcomes, nodes


class Engine:
    """One worker's ISX3 part, built by the 'init_isx' message (before 'ready'): the calibration factors and
    the reply model of the calibration record (opp_clone.MixModel of the linear model and the record's network
    in its own 1-thread ONNX session). Any problem raises: the main process then turns ISX3 off."""

    def __init__(self, config):
        import importlib
        import clone_prior
        import opp_clone
        if not fastsearch.available():
            raise RuntimeError(f'fowcore is not loaded ({fastsearch.error()})')
        self.factors, record = load_calibration(config.get('calib', CALIB_FILE))
        for key in ('net', 'mix', 'eps'):
            if config.get(key, record[key]) != record[key]:
                raise ValueError(f'{key}={config[key]!r} is not the calibrated reply model ({record[key]!r})')
        linear_model = importlib.import_module('opponent_model')
        source = importlib.import_module(Path(record['linear']).stem)
        linear_weights, linear_eps = dict(source.WEIGHTS), float(source.EPS)

        def linear(board):
            return linear_model.move_probabilities(board, linear_weights, linear_eps)

        policy = clone_prior.load_policy(HERE / record['net'], threads=int(config.get('threads', 1)))
        if policy is None:
            raise RuntimeError(f'cannot load {record["net"]}')
        self.model = opp_clone.MixModel(linear, policy, float(record['mix']), float(record['eps']))
        from referee import FowBoard
        pairs = self.model(FowBoard())  # the start-position check of bot.clone_mix_model
        total = sum(p for _, p in pairs)
        if self.model.off or len(pairs) != 20 or not abs(total - 1.0) < 1e-6:
            raise ValueError(f'bad reply probabilities on the start position (sum {total!r})')
        self.model.calls = 0
        self.text = (f'onnxruntime {policy.version}, {record["net"]}, mix {record["mix"]:g}, eps {record["eps"]:g}, '
                     f'linear {record["linear"]}')

    def world(self, job, deadline):
        """job = (world, moves, ply, stale maps, weights, values, settings): evaluate_world."""
        world, moves, ply, stale, weights, values, settings = job
        return evaluate_world(world, moves, ply, stale, self.model, self.factors, weights, values, settings,
                              deadline)


# ---------------------------------------------------------------- the main process

TIE_SEED_TAG = 'isx-ties v1'  # the first word of tie_seed's input text (plan Amendment 1)


def tie_seed(board, side, ply):
    """The seed of heaviest_worlds' tie-break (plan Amendment 1, verifier P2-1): the SHA-256 digest, read as one
    big-endian integer, of the ASCII text
        'isx-ties v1 W0 W1 ... W9 side=S ply=P'
    W0-W9: the 10 fowcore words of `board` in decimal (fastsearch.words: pawns, knights, bishops, rooks, queens,
    kings, white pieces, black pieces, castling rights, promoted); S: our side (1 White, 0 Black); P: plies played
    (tracker.ply). `board` is the decision's root board, bot.choose_move's candidates() board (our pieces and
    the enemy pieces we see, our castling rights). The same decision position always gives the same seed; no
    global random state is read or changed."""
    words = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
             board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK], board.castling_rights, board.promoted)
    text = f'{TIE_SEED_TAG} ' + ' '.join(str(int(word)) for word in words) + f' side={int(bool(side))} ply={int(ply)}'
    return int.from_bytes(hashlib.sha256(text.encode('ascii')).digest(), 'big')


def heaviest_worlds(particles, weights, count, key, seed):
    """The `count` heaviest distinct particles as [(board, weight)], heaviest first, weights renormalized to sum
    1. Particles with equal key(board) are one world with the summed weight.
    Equal weights (plan Amendment 1; resampled weights are multiples of 1/300, so ties are common): the worlds are
    sorted by weight, then each block of worlds with exactly equal weights (heaviest block first, up to and
    including the block at the cut) is put in a random order by random.shuffle of ONE local
    random.Random(seed), and the first `count` worlds are kept. So every world heavier than the count-th world
    is kept, the worlds kept from the tied block at the cut are a uniform random choice of it, and no prefix of
    the list (a deadline keeps only a prefix of complete worlds) favours low particle indices. Distinct weights
    give exactly the stage-2 list and order (no block has two worlds). seed: an int, tie_seed() of the decision
    position, so the choice is deterministic."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f'heaviest_worlds needs an integer seed (tie_seed), not {seed!r}')
    merged, order = {}, []
    for index, (board, weight) in enumerate(zip(particles, weights)):
        k = key(board)
        if k in merged:
            merged[k][1] += weight
        else:
            merged[k] = [board, float(weight), index]
            order.append(k)
    ranked = sorted((merged[k] for k in order), key=lambda item: (-item[1], item[2]))
    limit = max(0, int(count))
    rng = random.Random(seed)
    start = 0
    while start < min(limit, len(ranked)):
        end = start + 1
        while end < len(ranked) and ranked[end][1] == ranked[start][1]:
            end += 1
        if end - start > 1:
            block = ranked[start:end]
            rng.shuffle(block)
            ranked[start:end] = block
        start = end
    chosen = ranked[:limit]
    total = sum(item[1] for item in chosen)
    if not (total > 0.0 and math.isfinite(total)):
        return [(item[0], 1.0 / len(chosen)) for item in chosen]
    return [(item[0], item[1] / total) for item in chosen]


def stale_maps(stale, board, moves, ply):
    """For each of our moves: {square of our piece: plies since it was certainly seen there} at B1's ply
    (= ply + 1, ply = plies played at the decision), the piece(s) the move displaces reset to never
    (Staleness.moved on a copy; board = our visible board, for castling). Squares not in a map are never."""
    out = []
    for move in moves:
        copy = Staleness(stale.side)
        copy.last = dict(stale.last)
        copy.moved(board, move)
        out.append({square: copy.plies(square, ply + 1) for square in copy.last})
    return out


def aggregate(results, weights, moves, key='info'):
    """V_isx of each move over complete worlds. results[i][j] = the outcome of moves[j] in world i (evaluate_move),
    weights[i] = b_i (renormalized here). key 'info': information sets I2 = (a, O_a, O_r); 'world': (i, a, r),
    i.e. our second move chosen per world and reply (the clairvoyant a2 of PIMC). For each I2, a2* = argmax over
    the union of its codes of sum b_i pi L (a code missing in a member counts -1 there; the first maximum wins);
    Q_i(a) = sum_r pi L(a2*); V_isx(a) = MEAN sum_i b_i Q_i(a) + (1 - MEAN) min_i Q_i(a).
    Returns {'values': {move: V_isx}, 'q': [[Q_i(a)]], 'groups': number of I2 sets, 'pooled': share of the
    reply entries whose I2 holds >= 2 worlds, 'fusion': {move: V with a per-(w, r) best a2 minus V_isx}}."""
    total = sum(weights)
    b = [w / total for w in weights]
    n = len(results)
    q = [[0.0] * len(moves) for _ in range(n)]
    qmax = [[0.0] * len(moves) for _ in range(n)]
    groups_total = entries = pooled = 0
    for j in range(len(moves)):
        groups = {}
        for i in range(n):
            outcome = results[i][j]
            if outcome[0] == 'value':
                q[i][j] = qmax[i][j] = outcome[1]
                continue
            _, view_a, replies = outcome
            for r, (pi, terminal, view_r, codes, values) in enumerate(replies):
                if terminal is not None:
                    q[i][j] += pi * terminal
                    qmax[i][j] += pi * terminal
                    continue
                k = (j, view_a, view_r) if key == 'info' else (i, j, r)
                group = groups.get(k)
                if group is None:
                    group = groups[k] = {'worlds': set(), 'members': []}
                group['worlds'].add(i)
                group['members'].append((i, pi, codes, values))
                qmax[i][j] += pi * max(values)
        groups_total += len(groups)
        for group in groups.values():
            codes_all, seen = [], set()
            for _, _, codes, _ in group['members']:
                for code in codes:
                    if code not in seen:
                        seen.add(code)
                        codes_all.append(code)
            sums = [0.0] * len(codes_all)
            tables = []
            for i, pi, codes, values in group['members']:
                table = dict(zip(codes, values))
                tables.append(table)
                weight = b[i] * pi
                for slot, code in enumerate(codes_all):
                    sums[slot] += weight * table.get(code, -1.0)
            best = codes_all[max(range(len(sums)), key=sums.__getitem__)]
            for (i, pi, _, _), table in zip(group['members'], tables):
                q[i][j] += pi * table.get(best, -1.0)
            entries += len(group['members'])
            if len(group['worlds']) >= 2:
                pooled += len(group['members'])

    def value(rows, j):
        return MEAN * sum(b[i] * rows[i][j] for i in range(n)) + (1.0 - MEAN) * min(rows[i][j] for i in range(n))

    values = {move: value(q, j) for j, move in enumerate(moves)}
    fusion = {move: value(qmax, j) - values[move] for j, move in enumerate(moves)}
    return {'values': values, 'q': q, 'groups': groups_total, 'pooled': pooled / entries if entries else 0.0,
            'fusion': fusion}


def mixed(moves, scores, v_pimc, v_isx, lam, pimc_weight, adjust, penalty):
    """bot.choose_move's combined score with V = lam x V_isx + (1 - lam) x V_PIMC in place of the PIMC value:
    scores[a] + pimc_weight x V + adjust(a, V) - penalty[a] (the same terms in the same order)."""
    combined = {}
    for move in moves:
        v = lam * v_isx[move] + (1.0 - lam) * v_pimc[move]
        combined[move] = scores[move] + pimc_weight * v + adjust(move, v) - penalty.get(move, 0.0)
    return combined


def near_tie(ordered, combined, margin, choices):
    """bot.choose_move's near-tie set: the moves within `margin` of the best, at most min(3, choices)."""
    best = combined[ordered[0]]
    close = [move for move in ordered if combined[move] >= best - margin]
    return close[:max(1, min(3, int(choices)))]


class Game:
    """The main process's ISX3 state for one game: the staleness tracker of our pieces (observe() with every
    observation, both plies; moved() before our own move is sent), the counters of the move lines, and the
    details of the last decision (`last`, a dict; tools/isx_s3.py reads it)."""

    def __init__(self, side, off=None):
        self.side = side
        self.stale = Staleness(side)
        self.off = off  # None, or why ISX3 is off for the rest of the game
        self.eligible = 0  # decisions where the hook's conditions held
        self.counted = 0   # ... and at least isx_min_worlds worlds were complete (V was mixed)
        self.few = 0       # ... where the belief held fewer than isx_min_worlds distinct particles (a diagnostic:
        #                    ISX3 cannot count there with any amount of time)
        self.last = None

    def observe(self, ply, view):
        self.stale.observe(ply, view)

    def moved(self, board, move):
        self.stale.moved(board, move)

    def turn_off(self, why):
        """Off for the rest of the game; True the first time."""
        if self.off is None:
            self.off = why
            return True
        return False

    def counters(self):
        """The cumulative counters of every move line (the M-ISX health gate reads the last one): isx_n=counted/
        eligible, isx_few = eligible decisions with fewer than isx_min_worlds distinct particles."""
        return (f' isx_n={self.counted}/{self.eligible} isx_few={self.few}'
                + (' isx_off' if self.off is not None else ''))
