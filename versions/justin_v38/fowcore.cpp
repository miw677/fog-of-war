// fowcore.cpp: fast world search for the FOW bot (safe_v24, task 4.34).
//
// Mirrors pimc.Search (world_value, fog_world_value, quiescence, hidden_check, sees_piece)
// on python-chess 1.11.2 boards with referee.FowBoard rules: pseudo-legal moves, castling
// with no attack test on the king's path, the game ends when a king can be taken.
// With extra = 0 every value equals the Python search (test_v24.py compares them).
// extra > 0 adds that many full-width plies after the opponent's reply, before the
// capture search (no stand pat on those plies: the side to move must move).
// safe_v28 (task 4.37): fow_th, the hidden-check exposure flags of our moves (fow_version 2).
// safe_v29 (task 4.39): leaf_vis, a vision term in the leaf value (an 18th parameter; 0 = material
// only, the same values and nodes as safe_v28), and the test hook fow_vision (fow_version 3).
// safe_v30 (task 4.40): kd_qr / kd_minor, the root side's king exposure to hidden attackers in the
// leaf value (19th and 20th parameters; 0 = the same values and nodes as safe_v29), and the test
// hook fow_kd (fow_version 4).
// --- WP3 E-lite begin (header) ---
// safe_v38 (task 4.55, WP3 E-lite): pp_qpromo, parameter index 22 (indices 20-21 belong to WP2 and are
// accepted and ignored here): the quiescence search also tries the quiet pawn pushes that promote, as queen
// promotions, for both sides. 0 (or a parameter array of 22 entries or fewer) = the same values and nodes
// as safe_v35. Data hook fow_qmaterial for tools/pp_dataset.py. fow_version 6.
// pp_eval, parameter index 23 (built after the second look at gate O1, plan Amendment 1 item 2): the leaf
// balance of the side to move adds clamp(pp_eval x (PP(side to move) - PP(other side)), -4, 4) pawns, PP(c) =
// the fitted weights (fow_set_pp, from pp_weights.json, once before the workers fork) . the 21 passed-pawn
// features of tools/pp_dataset.py (its Python reference). The root reference includes the term, so only
// changes count; terminal values stay exact. 0 (or 23 entries or fewer) = the same values and nodes as
// safe_v35. Test hook fow_pp.
// --- WP3 E-lite end ---
//
// Build: g++ -O2 -std=c++17 -shared -fPIC -o libfowcore.so fowcore.cpp
// Squares: a1 = 0 ... h8 = 63. Moves: from | to << 6 | promotion << 12 (python-chess
// piece types: pawn 1 ... king 6). Colours: black 0, white 1 (python-chess False / True).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ctime>

namespace {

typedef uint64_t U64;
typedef int Move;

inline U64 BB(int sq) { return 1ULL << sq; }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int msb(U64 b) { return 63 - __builtin_clzll(b); }
inline int popcount(U64 b) { return __builtin_popcountll(b); }

enum { NONE = 0, PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6 };
enum { BLACK = 0, WHITE = 1 };
const int A1 = 0, C1 = 2, D1 = 3, E1 = 4, F1 = 5, G1 = 6, H1 = 7;
const int A8 = 56, C8 = 58, D8 = 59, E8 = 60, F8 = 61, G8 = 62, H8 = 63;
const U64 RANK_1 = 0xFFULL, RANK_8 = 0xFFULL << 56;
const double NOT_TERMINAL = 2.0;

U64 KNIGHT_ATT[64], KING_ATT[64], PAWN_ATT[2][64], RAY[8][64];
// Directions N, NE, E, SE, S, SW, W, NW. N, NE, E and NW increase the square index.
const int DF[8] = {0, 1, 1, 1, 0, -1, -1, -1};
const int DR[8] = {1, 1, 0, -1, -1, -1, 0, 1};
const bool POSITIVE[8] = {true, true, true, false, false, false, false, true};
bool tables_ready = false;

inline bool on_board(int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8; }

void init_tables() {
    static const int JUMP[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2},
                                   {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
    for (int sq = 0; sq < 64; ++sq) {
        int f = sq & 7, r = sq >> 3;
        U64 knight = 0, king = 0;
        for (const auto& j : JUMP)
            if (on_board(f + j[0], r + j[1])) knight |= BB((r + j[1]) * 8 + f + j[0]);
        for (int df = -1; df <= 1; ++df)
            for (int dr = -1; dr <= 1; ++dr)
                if ((df || dr) && on_board(f + df, r + dr)) king |= BB((r + dr) * 8 + f + df);
        KNIGHT_ATT[sq] = knight;
        KING_ATT[sq] = king;
        U64 white = 0, black = 0;
        if (r < 7) {
            if (f > 0) white |= BB(sq + 7);
            if (f < 7) white |= BB(sq + 9);
        }
        if (r > 0) {
            if (f > 0) black |= BB(sq - 9);
            if (f < 7) black |= BB(sq - 7);
        }
        PAWN_ATT[WHITE][sq] = white;
        PAWN_ATT[BLACK][sq] = black;
        for (int d = 0; d < 8; ++d) {
            U64 ray = 0;
            for (int ff = f + DF[d], rr = r + DR[d]; on_board(ff, rr); ff += DF[d], rr += DR[d])
                ray |= BB(rr * 8 + ff);
            RAY[d][sq] = ray;
        }
    }
    tables_ready = true;
}

inline U64 slide(int d, int sq, U64 occ) {
    U64 att = RAY[d][sq], blockers = att & occ;
    if (blockers) att ^= RAY[d][POSITIVE[d] ? lsb(blockers) : msb(blockers)];
    return att;
}
inline U64 rook_att(int sq, U64 occ) {
    return slide(0, sq, occ) | slide(2, sq, occ) | slide(4, sq, occ) | slide(6, sq, occ);
}
inline U64 bishop_att(int sq, U64 occ) {
    return slide(1, sq, occ) | slide(3, sq, occ) | slide(5, sq, occ) | slide(7, sq, occ);
}

struct Board {
    U64 pcs[7];      // by piece type, both colours ([0] unused)
    U64 occ[2];      // by colour
    U64 castling;    // castling rights (rook squares), cleaned at entry like python-chess
    U64 promoted;
    int turn, ep, halfmove;
    unsigned char pt[64];  // piece type on each square, 0 = empty
};

inline U64 occupied(const Board& b) { return b.occ[0] | b.occ[1]; }

U64 attacks_mask(const Board& b, int sq) {  // python-chess Board.attacks_mask
    U64 occ = occupied(b);
    switch (b.pt[sq]) {
        case PAWN: return PAWN_ATT[(b.occ[WHITE] & BB(sq)) ? WHITE : BLACK][sq];
        case KNIGHT: return KNIGHT_ATT[sq];
        case BISHOP: return bishop_att(sq, occ);
        case ROOK: return rook_att(sq, occ);
        case QUEEN: return rook_att(sq, occ) | bishop_att(sq, occ);
        case KING: return KING_ATT[sq];
    }
    return 0;
}

U64 attackers_mask(const Board& b, int colour, int sq) {  // python-chess attackers_mask
    U64 occ = occupied(b);
    U64 rooks = b.pcs[QUEEN] | b.pcs[ROOK], bishops = b.pcs[QUEEN] | b.pcs[BISHOP];
    U64 att = (KING_ATT[sq] & b.pcs[KING]) | (KNIGHT_ATT[sq] & b.pcs[KNIGHT]) |
              (rook_att(sq, occ) & rooks) | (bishop_att(sq, occ) & bishops) |
              (PAWN_ATT[!colour][sq] & b.pcs[PAWN]);
    return att & b.occ[colour];
}
inline bool attacked_by(const Board& b, int colour, int sq) {
    return attackers_mask(b, colour, sq) != 0;
}
inline int king_square(const Board& b, int colour) {  // python-chess Board.king
    U64 k = b.occ[colour] & b.pcs[KING] & ~b.promoted;
    return k ? msb(k) : -1;
}

inline Move make_move(int from, int to, int promotion = 0) { return from | (to << 6) | (promotion << 12); }
inline int from_sq(Move m) { return m & 63; }
inline int to_sq(Move m) { return (m >> 6) & 63; }
inline int promotion_of(Move m) { return m >> 12; }

struct MoveList {  // load_board allows <= 16 pieces per side: at most 16 x 27 = 432 moves
    Move m[512];
    int n = 0;
    void add(Move x) { if (n < 512) m[n++] = x; }
    void add_pawn(int from, int to) {
        int rank = to >> 3;
        if (rank == 0 || rank == 7) {
            add(make_move(from, to, QUEEN));
            add(make_move(from, to, ROOK));
            add(make_move(from, to, BISHOP));
            add(make_move(from, to, KNIGHT));
        } else {
            add(make_move(from, to));
        }
    }
};

void gen_castling(const Board& b, MoveList& out) {  // referee.FowBoard.generate_castling_moves
    int rank = b.turn == WHITE ? 0 : 7, king = 8 * rank + 4;
    if (!(b.pcs[KING] & b.occ[b.turn] & BB(king))) return;
    if (b.promoted & BB(king)) return;
    U64 occ = occupied(b), own_rooks = b.pcs[ROOK] & b.occ[b.turn];
    int rook = 8 * rank + 7;
    if ((b.castling & BB(rook)) && (own_rooks & BB(rook)) &&
        !(occ & (BB(8 * rank + 5) | BB(8 * rank + 6))))
        out.add(make_move(king, 8 * rank + 6));
    rook = 8 * rank;
    if ((b.castling & BB(rook)) && (own_rooks & BB(rook)) &&
        !(occ & (BB(8 * rank + 1) | BB(8 * rank + 2) | BB(8 * rank + 3))))
        out.add(make_move(king, 8 * rank + 2));
}

void gen_ep(const Board& b, MoveList& out) {  // python-chess generate_pseudo_legal_ep
    if (b.ep <= 0 || (occupied(b) & BB(b.ep))) return;
    U64 rank = 0xFFULL << (8 * (b.turn == WHITE ? 4 : 3));
    U64 capturers = b.pcs[PAWN] & b.occ[b.turn] & PAWN_ATT[!b.turn][b.ep] & rank;
    while (capturers) {
        int from = msb(capturers);
        capturers ^= BB(from);
        out.add(make_move(from, b.ep));
    }
}

// All pseudo-legal moves (python-chess generate_pseudo_legal_moves with FowBoard castling).
// captures_only: the moves of generate_pseudo_legal_captures (captures, capture-promotions,
// en passant), as in pimc.Search.sorted_captures.
void gen_moves(const Board& b, MoveList& out, bool captures_only) {
    int us = b.turn;
    U64 own = b.occ[us], enemy = b.occ[!us], occ = own | enemy;
    U64 targets_mask = captures_only ? enemy : ~own;
    for (U64 pieces = own & ~b.pcs[PAWN]; pieces;) {
        int from = msb(pieces);
        pieces ^= BB(from);
        for (U64 t = attacks_mask(b, from) & targets_mask; t;) {
            int to = msb(t);
            t ^= BB(to);
            out.add(make_move(from, to));
        }
    }
    if (!captures_only) gen_castling(b, out);
    U64 pawns = b.pcs[PAWN] & own;
    if (!pawns) return;
    for (U64 p = pawns; p;) {
        int from = msb(p);
        p ^= BB(from);
        for (U64 t = PAWN_ATT[us][from] & enemy; t;) {
            int to = msb(t);
            t ^= BB(to);
            out.add_pawn(from, to);
        }
    }
    if (!captures_only) {
        U64 single, twice;
        if (us == WHITE) {
            single = (pawns << 8) & ~occ;
            twice = (single << 8) & ~occ & ((0xFFULL << 16) | (0xFFULL << 24));
        } else {
            single = (pawns >> 8) & ~occ;
            twice = (single >> 8) & ~occ & ((0xFFULL << 40) | (0xFFULL << 32));
        }
        for (U64 s = single; s;) {
            int to = msb(s);
            s ^= BB(to);
            out.add_pawn(to + (us == BLACK ? 8 : -8), to);
        }
        for (U64 s = twice; s;) {
            int to = msb(s);
            s ^= BB(to);
            out.add(make_move(to + (us == BLACK ? 16 : -16), to));
        }
    }
    gen_ep(b, out);
}

// --- WP3 E-lite begin (quiet queen promotions) ---
// pp_qpromo: the quiet pawn pushes of the side to move that promote, as queen promotions only, highest
// destination square first (gen_moves' order for pawn pushes). Promotions that capture are already among
// the quiescence captures.
void add_quiet_queen_promotions(const Board& b, MoveList& out) {
    int us = b.turn;
    U64 pawns = b.pcs[PAWN] & b.occ[us], empty = ~occupied(b);
    U64 targets = us == WHITE ? ((pawns & (0xFFULL << 48)) << 8) & empty : ((pawns & (0xFFULL << 8)) >> 8) & empty;
    for (U64 t = targets; t;) {
        int to = msb(t);
        t ^= BB(to);
        out.add(make_move(to + (us == BLACK ? 8 : -8), to, QUEEN));
    }
}
// --- WP3 E-lite end ---

bool has_move(const Board& b) {  // any pseudo-legal move (stops at the first one found)
    int us = b.turn;
    U64 own = b.occ[us], enemy = b.occ[!us], occ = own | enemy;
    for (U64 pieces = own & ~b.pcs[PAWN]; pieces; pieces &= pieces - 1)
        if (attacks_mask(b, lsb(pieces)) & ~own) return true;
    MoveList list;
    gen_castling(b, list);
    if (list.n) return true;
    U64 pawns = b.pcs[PAWN] & own;
    for (U64 p = pawns; p; p &= p - 1)
        if (PAWN_ATT[us][lsb(p)] & enemy) return true;
    U64 single = us == WHITE ? (pawns << 8) & ~occ : (pawns >> 8) & ~occ;
    if (single) return true;
    gen_ep(b, list);
    return list.n > 0;
}

inline bool is_en_passant(const Board& b, Move m) {  // python-chess is_en_passant
    int from = from_sq(m), to = to_sq(m), d = to - from;
    return b.ep == to && (b.pcs[PAWN] & BB(from)) && (d == 7 || d == 9 || d == -7 || d == -9) &&
           !(occupied(b) & BB(to));
}
inline bool is_capture(const Board& b, Move m) {  // python-chess is_capture
    return ((BB(from_sq(m)) ^ BB(to_sq(m))) & b.occ[!b.turn]) || is_en_passant(b, m);
}

void remove_piece(Board& b, int sq) {  // python-chess _remove_piece_at
    int t = b.pt[sq];
    if (!t) return;
    U64 mask = BB(sq);
    b.pcs[t] &= ~mask;
    b.occ[0] &= ~mask;
    b.occ[1] &= ~mask;
    b.promoted &= ~mask;
    b.pt[sq] = 0;
}
void set_piece(Board& b, int sq, int type, int colour, bool promoted) {  // _set_piece_at
    remove_piece(b, sq);
    U64 mask = BB(sq);
    b.pcs[type] |= mask;
    b.occ[colour] |= mask;
    b.pt[sq] = (unsigned char)type;
    if (promoted) b.promoted ^= mask;  // python-chess toggles (Codex 434a)
}

// python-chess Board.push for a pseudo-legal move (castling rights are already clean).
void push(Board& b, Move m) {
    int from = from_sq(m), to = to_sq(m), promotion = promotion_of(m), us = b.turn;
    if (from == E1 && (b.pcs[KING] & BB(E1))) {  // _to_chess960
        if (to == G1 && !(b.pcs[ROOK] & BB(G1))) to = H1;
        else if (to == C1 && !(b.pcs[ROOK] & BB(C1))) to = A1;
    } else if (from == E8 && (b.pcs[KING] & BB(E8))) {
        if (to == G8 && !(b.pcs[ROOK] & BB(G8))) to = H8;
        else if (to == C8 && !(b.pcs[ROOK] & BB(C8))) to = A8;
    }
    int ep_before = b.ep;
    b.ep = -1;
    b.halfmove += 1;
    U64 from_bb = BB(from), to_bb = BB(to), touched = from_bb ^ to_bb;
    if ((touched & b.pcs[PAWN]) || (touched & b.occ[!us])) b.halfmove = 0;  // is_zeroing
    bool promoted = (b.promoted & from_bb) != 0;
    int piece = b.pt[from];
    remove_piece(b, from);
    int captured = b.pt[to];
    b.castling &= ~to_bb & ~from_bb;
    if (piece == KING && !promoted) {
        b.castling &= us == WHITE ? ~RANK_1 : ~RANK_8;
    } else if (captured == KING && !(b.promoted & to_bb)) {
        if (us == WHITE && (to >> 3) == 7) b.castling &= ~RANK_8;
        else if (us == BLACK && (to >> 3) == 0) b.castling &= ~RANK_1;
    }
    if (piece == PAWN) {
        int diff = to - from;
        if (diff == 16 && (from >> 3) == 1) {
            b.ep = from + 8;
        } else if (diff == -16 && (from >> 3) == 6) {
            b.ep = from - 8;
        } else if (to == ep_before && (diff == 7 || diff == 9 || diff == -7 || diff == -9) && !captured) {
            remove_piece(b, ep_before + (us == WHITE ? -8 : 8));
        }
    }
    if (promotion) {
        promoted = true;
        piece = promotion;
    }
    if (piece == KING && (b.occ[us] & to_bb)) {  // castling (king takes own rook)
        bool a_side = (to & 7) < (from & 7);
        remove_piece(b, from);
        remove_piece(b, to);
        if (a_side) {
            set_piece(b, us == WHITE ? C1 : C8, KING, us, false);
            set_piece(b, us == WHITE ? D1 : D8, ROOK, us, false);
        } else {
            set_piece(b, us == WHITE ? G1 : G8, KING, us, false);
            set_piece(b, us == WHITE ? F1 : F8, ROOK, us, false);
        }
    } else {
        set_piece(b, to, piece, us, promoted);
    }
    b.turn = !us;
}

// python-chess clean_castling_rights for a board without a move stack (standard chess).
U64 clean_castling(const Board& b) {
    U64 castling = b.castling & b.pcs[ROOK];
    U64 white = castling & RANK_1 & b.occ[WHITE] & (BB(A1) | BB(H1));
    U64 black = castling & RANK_8 & b.occ[BLACK] & (BB(A8) | BB(H8));
    if (!(b.occ[WHITE] & b.pcs[KING] & ~b.promoted & BB(E1))) white = 0;
    if (!(b.occ[BLACK] & b.pcs[KING] & ~b.promoted & BB(E8))) black = 0;
    return white | black;
}

bool sees_piece(const Board& b, int viewer, int sq) {  // pimc.sees_piece
    if (attacked_by(b, viewer, sq)) return true;
    if (b.ep < 0 || b.turn != viewer) return false;
    int passed = viewer == WHITE ? b.ep - 8 : b.ep + 8;
    return sq == passed && b.pt[sq] == PAWN &&
           (b.pcs[PAWN] & b.occ[viewer] & PAWN_ATT[!viewer][b.ep]) != 0;
}

bool hidden_check(const Board& b, int checker) {  // pimc.hidden_check
    int defender = !checker, king = king_square(b, defender);
    if (king < 0) return false;
    U64 attackers = attackers_mask(b, checker, king);
    if (!attackers) return false;
    for (; attackers; attackers &= attackers - 1)
        if (sees_piece(b, defender, lsb(attackers))) return false;
    return true;
}

double monotonic_now() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// safe_v29 (task 4.39): the number of squares the pieces of `side` other than the king see, own squares
// left out, by the referee's view rule without en passant (belief.visible_mask without the king's
// squares): the attacks of knights, bishops, rooks and queens, pawn captures onto enemy pieces, single
// and double pawn pushes. The king is left out (plan Amendment 2): a king-vision bonus would favour
// open king squares, in the middlegame and when escaping a check. It does not depend on whose turn it
// is. Used by the leaf term leaf_vis (Params.vis).
const U64 FILE_A_MASK = 0x0101010101010101ULL, FILE_H_MASK = FILE_A_MASK << 7;
const U64 RANK_3_MASK = 0xFFULL << 16, RANK_4_MASK = 0xFFULL << 24;
const U64 RANK_5_MASK = 0xFFULL << 32, RANK_6_MASK = 0xFFULL << 40;

int view_count(const Board& b, int side) {
    U64 own = b.occ[side], enemy = b.occ[!side], occ = own | enemy, mask = 0;
    for (U64 x = own & b.pcs[KNIGHT]; x; x &= x - 1) mask |= KNIGHT_ATT[lsb(x)];
    for (U64 x = own & (b.pcs[BISHOP] | b.pcs[QUEEN]); x; x &= x - 1) mask |= bishop_att(lsb(x), occ);
    for (U64 x = own & (b.pcs[ROOK] | b.pcs[QUEEN]); x; x &= x - 1) mask |= rook_att(lsb(x), occ);
    U64 pawns = own & b.pcs[PAWN];
    if (pawns) {
        if (side == WHITE) {
            mask |= (((pawns & ~FILE_A_MASK) << 7) | ((pawns & ~FILE_H_MASK) << 9)) & enemy;
            U64 single = (pawns << 8) & ~occ;
            mask |= single | ((single << 8) & ~occ & (RANK_3_MASK | RANK_4_MASK));
        } else {
            mask |= (((pawns & ~FILE_A_MASK) >> 9) | ((pawns & ~FILE_H_MASK) >> 7)) & enemy;
            U64 single = (pawns >> 8) & ~occ;
            mask |= single | ((single >> 8) & ~occ & (RANK_6_MASK | RANK_5_MASK));
        }
    }
    return popcount(mask & ~own);
}

// safe_v30 (task 4.40): the king's exposure to hidden attackers (research workflow 11/26, proposal 3).
// For the king of `side`: wqr per enemy queen or rook and wmin per enemy bishop or knight that
// (i) attacks a square of the king zone (the king square and its neighbours, current occupancy;
// python-chess attacks_mask) and (ii) stands on a square no piece of `side` attacks, so it shows '?'
// in side's view (the referee's rule for an occupied square; en passant only concerns pawns).
// 0 without a king. Used by the leaf terms kd_qr / kd_minor (Params) for the ROOT side only.
double kd_exposure(const Board& b, int side, double wqr, double wmin) {
    int king = king_square(b, side);
    if (king < 0) return 0.0;
    U64 zone = KING_ATT[king] | BB(king);
    int nqr = 0, nmin = 0;
    for (U64 x = b.occ[!side] & (b.pcs[QUEEN] | b.pcs[ROOK] | b.pcs[BISHOP] | b.pcs[KNIGHT]); x; x &= x - 1) {
        int sq = lsb(x);
        if (!(attacks_mask(b, sq) & zone) || attacked_by(b, side, sq)) continue;
        if (b.pt[sq] == QUEEN || b.pt[sq] == ROOK) ++nqr;
        else ++nmin;
    }
    return wqr * (double)nqr + wmin * (double)nmin;
}

// --- WP3 E-lite begin (pp_eval: the learned passed-pawn term) ---
// safe_v38 (task 4.55): PP(c) = w . X(c), X(c) = the sum over c's counted pawns (passed: no enemy pawn on the
// same or an adjacent file strictly ahead; relative rank 4-7) of the 21 features of tools/pp_dataset.py
// pawn_vector (same definitions; written per pawn here, so sums differ from the reference only by rounding):
// slot 2 x (2 x (rank - 4) + seen) gets phi and the next slot 1 - phi (seen = the opponent attacks the pawn's
// square; phi = min(24, N + B + 2R + 4Q) / 24, both colours); 16/17 free path (no piece on the file ahead) on
// rank 4-5 / 6-7; 18 unstoppable (free path, no opponent N/B/R/Q, d(opponent king, promotion square) -
// [opponent to move] > 8 - rank, d = 8 without that king); 19 (1 - phi) x clamp(d(their king, promotion
// square) - d(our king, promotion square), -4, 4), 0 when a king is missing; 20 protected by an own pawn.
// Kings as python-chess Board.king (promoted kings do not count).
const int PP_FEATURES = 21;
double PP_W[PP_FEATURES];
bool pp_weights_set = false;  // fow_set_pp; a nonzero pp_eval needs it (load_params)
bool pp_masks_ready = false;
U64 PP_FRONT[2][64];  // the file of a pawn of colour c on the square, ranks strictly ahead
U64 PP_ROOK_LINES[64], PP_BISHOP_LINES[64];  // empty-board rook / bishop lines through the square
double PP_PHI[25];  // k / 24.0 for k = 0..24 (the same doubles as the division)
const U64 PP_ZONE[2] = {0x000000FFFFFFFF00ULL, 0x00FFFFFFFF000000ULL};  // relative ranks 4-7: black, white
const U64 PP_FILE_A = 0x0101010101010101ULL, PP_FILE_H = PP_FILE_A << 7;

void pp_init_masks() {  // after init_tables (RAY)
    for (int sq = 0; sq < 64; ++sq) {
        int f = sq & 7, r = sq >> 3;
        for (int c = BLACK; c <= WHITE; ++c) {
            U64 front = 0;
            int step = c == WHITE ? 1 : -1;
            for (int rr = r + step; rr >= 0 && rr < 8; rr += step) front |= BB(rr * 8 + f);
            PP_FRONT[c][sq] = front;
        }
        PP_ROOK_LINES[sq] = RAY[0][sq] | RAY[2][sq] | RAY[4][sq] | RAY[6][sq];
        PP_BISHOP_LINES[sq] = RAY[1][sq] | RAY[3][sq] | RAY[5][sq] | RAY[7][sq];
    }
    for (int k = 0; k <= 24; ++k) PP_PHI[k] = k / 24.0;
    pp_masks_ready = true;
}

inline int pp_popcount(U64 x) {  // branchless (SWAR) popcount, without a library call
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int)((x * 0x0101010101010101ULL) >> 56);
}

inline int pp_distance(int a, int b) {  // Chebyshev distance (python-chess square_distance)
    int df = (a & 7) - (b & 7), dr = (a >> 3) - (b >> 3);
    if (df < 0) df = -df;
    if (dr < 0) dr = -dr;
    return df > dr ? df : dr;
}

// attacked_by(b, colour, sq) (python-chess is_attacked_by), the cheap attacker kinds first; sliders are only
// traced when one stands on a line through the square.
inline bool pp_attacked(const Board& b, int colour, int sq, U64 occ) {
    U64 them = b.occ[colour];
    if ((PAWN_ATT[!colour][sq] & b.pcs[PAWN] & them) || (KNIGHT_ATT[sq] & b.pcs[KNIGHT] & them) ||
        (KING_ATT[sq] & b.pcs[KING] & them))
        return true;
    U64 straight = (b.pcs[ROOK] | b.pcs[QUEEN]) & them & PP_ROOK_LINES[sq];
    if (straight && (rook_att(sq, occ) & straight)) return true;
    U64 diagonal = (b.pcs[BISHOP] | b.pcs[QUEEN]) & them & PP_BISHOP_LINES[sq];
    return diagonal && (bishop_att(sq, occ) & diagonal);
}

// PP(c) over `counted` (c's counted pawns), ascending squares. Kings: -1 when missing; their_pieces: the other side
// has a knight, bishop, rook or queen.
inline double pp_side(const Board& b, int c, U64 counted, double phi, U64 occ, int our_king, int their_king,
                      bool their_pieces) {
    double total = 0.0;
    if (!counted) return total;
    U64 own_pawns = b.pcs[PAWN] & b.occ[c];
    int tempo = b.turn != c ? 1 : 0;
    for (U64 x = counted; x; x &= x - 1) {
        int sq = lsb(x), r = sq >> 3, rank = c == WHITE ? r + 1 : 8 - r;
        int seen = pp_attacked(b, !c, sq, occ) ? 1 : 0;
        int slot = 2 * (2 * (rank - 4) + seen);
        double s = PP_W[slot] * phi + PP_W[slot + 1] * (1.0 - phi);
        bool free = (PP_FRONT[c][sq] & occ) == 0;
        if (free) s += PP_W[rank <= 5 ? 16 : 17];
        int promotion = (sq & 7) + (c == WHITE ? 56 : 0);
        if (free && !their_pieces) {
            int distance = their_king < 0 ? 8 : pp_distance(their_king, promotion);
            if (distance - tempo > 8 - rank) s += PP_W[18];
        }
        if (their_king >= 0 && our_king >= 0) {
            int d = pp_distance(their_king, promotion) - pp_distance(our_king, promotion);
            d = d < -4 ? -4 : (d > 4 ? 4 : d);
            s += PP_W[19] * ((1.0 - phi) * (double)d);
        }
        if (PAWN_ATT[!c][sq] & own_pawns) s += PP_W[20];
        total += s;
    }
    return total;
}

// The pawns that count (passed, relative rank 4-7) of both colours, by front-span fills: a white pawn is not
// passed when it stands strictly below a black pawn of its own or an adjacent file (and the mirror for black):
// tools/pp_dataset.py is_passed, pawn by pawn (test_v38 compares the results).
inline void pp_counted(const Board& b, U64* white, U64* black) {
    U64 wp = b.pcs[PAWN] & b.occ[WHITE], bp = b.pcs[PAWN] & b.occ[BLACK];
    U64 below = bp | ((bp & ~PP_FILE_A) >> 1) | ((bp & ~PP_FILE_H) << 1);
    below >>= 8;
    below |= below >> 8;
    below |= below >> 16;
    below |= below >> 32;
    U64 above = wp | ((wp & ~PP_FILE_A) >> 1) | ((wp & ~PP_FILE_H) << 1);
    above <<= 8;
    above |= above << 8;
    above |= above << 16;
    above |= above << 32;
    *white = wp & PP_ZONE[WHITE] & ~below;
    *black = bp & PP_ZONE[BLACK] & ~above;
}

// (PP(white), PP(black)); both 0 when no pawn counts.
inline void pp_both(const Board& b, double* white, double* black) {
    *white = *black = 0.0;
    U64 counted_white, counted_black;
    pp_counted(b, &counted_white, &counted_black);
    if (!(counted_white | counted_black)) return;
    // N + B + 2R + 4Q = |N, B, R, Q| + |R, Q| + 2 |Q| (a square holds one piece type)
    U64 pieces = b.pcs[KNIGHT] | b.pcs[BISHOP] | b.pcs[ROOK] | b.pcs[QUEEN];
    int count = pp_popcount(pieces) + pp_popcount(b.pcs[ROOK] | b.pcs[QUEEN]) + 2 * pp_popcount(b.pcs[QUEEN]);
    double phi = PP_PHI[std::min(24, count)];
    U64 occ = occupied(b);
    int king_white = king_square(b, WHITE), king_black = king_square(b, BLACK);
    *white = pp_side(b, WHITE, counted_white, phi, occ, king_white, king_black, (pieces & b.occ[BLACK]) != 0);
    *black = pp_side(b, BLACK, counted_black, phi, occ, king_black, king_white, (pieces & b.occ[WHITE]) != 0);
}

// The leaf term for the side to move: clamp(multiplier x (PP(side to move) - PP(other side)), -4, 4) pawns.
// The fit's labels are material changes from the side to move's view, regressed on X(side to move) -
// X(other side) (tools/pp_fit.py), so this is the fitted expected material gain of the side to move.
double pp_term(const Board& b, double multiplier) {
    if (!((b.pcs[PAWN] & b.occ[WHITE] & PP_ZONE[WHITE]) | (b.pcs[PAWN] & b.occ[BLACK] & PP_ZONE[BLACK])))
        return 0.0;  // no pawn on its relative rank 4-7: every feature is 0
    double white, black;
    pp_both(b, &white, &black);
    double value = multiplier * (b.turn == WHITE ? white - black : black - white);
    return std::max(-4.0, std::min(4.0, value));
}
// --- WP3 E-lite end ---

struct Params {
    double scale;
    int rel_eval, qdepth, q_evasions, fog_checks;
    double miss_us, miss_us_capture, miss_them, miss_them_capture;
    int extra;
    double value[7];
    double vis;  // safe_v29 (task 4.39): leaf_vis, pawns per seen square (0: material only)
    double kd_qr, kd_minor;  // safe_v30 (task 4.40): pawns per hidden attacker of the root king zone
    // --- WP3 E-lite begin (Params) ---
    bool pp_qpromo;  // safe_v38 (task 4.55): quiet queen promotions in the quiescence search (index 22)
    double pp_eval;  // safe_v38 (task 4.55): multiplier of the passed-pawn leaf term (index 23; 0 = off)
    // --- WP3 E-lite end ---
};

struct Searcher {
    Params P;
    double deadline;
    long long nodes = 0;
    bool expired = false;
    bool have_root = false;
    int root_side = WHITE;
    double root_balance = 0.0;

    Searcher(const Params& p, double d) : P(p), deadline(d) {}

    bool check_now() {  // unconditional, like pimc.Search.check_time (Codex 434a)
        if (!expired && deadline > 0.0 && monotonic_now() >= deadline) expired = true;
        return expired;
    }

    bool out_of_time() {
        if (!expired && deadline > 0.0 && (nodes & 1023) == 1 && monotonic_now() >= deadline)
            expired = true;
        return expired;
    }

    double balance(const Board& b) const {
        double sum = 0.0;
        for (int t = PAWN; t <= KING; ++t)
            if (P.value[t] != 0.0)
                sum += P.value[t] * (popcount(b.pcs[t] & b.occ[b.turn]) - popcount(b.pcs[t] & b.occ[!b.turn]));
        return sum;
    }

    // safe_v29 (task 4.39): the leaf balance for the side to move: material + vis x (squares it sees -
    // squares the other side sees). vis = 0: material only (safe_v28). Antisymmetric in the side.
    double leaf_balance(const Board& b) const {
        double sum = balance(b);
        if (P.vis != 0.0) sum += P.vis * (double)(view_count(b, b.turn) - view_count(b, !b.turn));
        // safe_v30 (task 4.40): minus the ROOT side's king exposure to hidden attackers (kd_exposure),
        // seen from the side to move (plus when the other side is to move). Not antisymmetric: only
        // our king counts. kd_qr = kd_minor = 0: safe_v29.
        if (P.kd_qr != 0.0 || P.kd_minor != 0.0) {
            double kd = kd_exposure(b, root_side, P.kd_qr, P.kd_minor);
            sum = b.turn == root_side ? sum - kd : sum + kd;
        }
        // --- WP3 E-lite begin (pp_eval in the leaf balance) ---
        // safe_v38 (task 4.55): + the passed-pawn term of the side to move (antisymmetric in the side, apart
        // from the tempo of feature 18). world_value's root_balance is this function, so only changes count.
        if (P.pp_eval != 0.0) sum += pp_term(b, P.pp_eval);
        // --- WP3 E-lite end ---
        return sum;
    }

    double material(const Board& b) const {
        double scale = std::max(0.001, P.scale), bal = leaf_balance(b);
        if (P.rel_eval && have_root) {
            double reference = b.turn == root_side ? root_balance : -root_balance;
            return 0.9 * std::tanh((bal - reference) / scale);
        }
        return std::tanh(bal / scale);
    }

    static double terminal(const Board& b) {  // pimc.Search.terminal; NOT_TERMINAL if none
        if (king_square(b, b.turn) < 0) return -1.0;
        int enemy_king = king_square(b, !b.turn);
        if (enemy_king < 0 || attacked_by(b, b.turn, enemy_king)) return 1.0;
        if (b.halfmove >= 100) return 0.0;
        return NOT_TERMINAL;
    }

    double order_key(const Board& b, Move m) const {  // pimc.Search.capture_order
        int victim = b.pt[to_sq(m)];
        if (victim == KING) return 1e12;
        double gain = victim ? P.value[victim] : (is_en_passant(b, m) ? 1.0 : 0.0);
        if (promotion_of(m)) gain += P.value[promotion_of(m)] - P.value[PAWN];
        return gain * 1e6 - P.value[b.pt[from_sq(m)]];
    }

    void sort_moves(const Board& b, MoveList& list) const {  // stable, best first
        double key[256];
        for (int i = 0; i < list.n; ++i) key[i] = order_key(b, list.m[i]);
        for (int i = 1; i < list.n; ++i) {
            Move m = list.m[i];
            double k = key[i];
            int j = i - 1;
            while (j >= 0 && key[j] < k) {
                list.m[j + 1] = list.m[j];
                key[j + 1] = key[j];
                --j;
            }
            list.m[j + 1] = m;
            key[j + 1] = k;
        }
    }

    double quiescence(const Board& b, int depth, double alpha, double beta, int evasions) {
        ++nodes;
        if (out_of_time()) return 0.0;
        double t = terminal(b);
        if (t != NOT_TERMINAL) return t;
        // Python: no capture and no move -> -1. Captures are moves, so has_move alone decides.
        if (!has_move(b)) return -1.0;  // no move is a loss in FOW
        int king = king_square(b, b.turn);
        if (evasions > 0 && king >= 0 && attacked_by(b, !b.turn, king)) {
            double best = -1.0;
            alpha = std::max(alpha, best);
            MoveList all;
            gen_moves(b, all, false);
            sort_moves(b, all);
            for (int i = 0; i < all.n; ++i) {
                Board child = b;
                push(child, all.m[i]);
                double v = -quiescence(child, depth, -beta, -alpha, evasions - 1);
                if (expired) return 0.0;
                best = std::max(best, v);
                alpha = std::max(alpha, best);
                if (alpha >= beta) break;
            }
            return best;
        }
        double best = material(b);
        if (depth <= 0) return best;
        if (best < beta) {
            alpha = std::max(alpha, best);
            MoveList captures;
            gen_moves(b, captures, true);
            // --- WP3 E-lite begin (pp_qpromo in quiescence) ---
            if (P.pp_qpromo) add_quiet_queen_promotions(b, captures);
            // --- WP3 E-lite end ---
            sort_moves(b, captures);
            for (int i = 0; i < captures.n; ++i) {
                Board child = b;
                push(child, captures.m[i]);
                double v = -quiescence(child, depth - 1, -beta, -alpha, evasions);
                if (expired) return 0.0;
                best = std::max(best, v);
                alpha = std::max(alpha, best);
                if (alpha >= beta) break;
            }
        }
        return best;
    }

    // `extra` full-width plies, then the capture search; value for the side to move.
    double deep(const Board& b, int extra, double alpha, double beta) {
        if (extra <= 0) return quiescence(b, P.qdepth, alpha, beta, P.q_evasions);
        ++nodes;
        if (out_of_time()) return 0.0;
        double t = terminal(b);
        if (t != NOT_TERMINAL) return t;
        MoveList all;
        gen_moves(b, all, false);
        if (!all.n) return -1.0;
        sort_moves(b, all);
        double best = -1.0;
        for (int i = 0; i < all.n; ++i) {
            Board child = b;
            push(child, all.m[i]);
            double v = -deep(child, extra - 1, -beta, -std::max(alpha, best));
            if (expired) return 0.0;
            best = std::max(best, v);
            if (best >= beta) break;
        }
        return best;
    }

    double world_value(const Board& root, Move m) {  // pimc.Search.world_value
        if (check_now()) return 0.0;
        root_side = root.turn;  // safe_v30: the kd term needs the root side, also without rel_eval
        if (P.rel_eval) {
            root_balance = leaf_balance(root);
            have_root = true;
        }
        if (P.fog_checks) return fog_world_value(root, m);
        Board b = root;
        push(b, m);
        double t = terminal(b);
        if (t != NOT_TERMINAL) return -t;
        MoveList replies;
        gen_moves(b, replies, false);
        if (!replies.n) return 1.0;
        sort_moves(b, replies);
        double best = 1.0;
        for (int i = 0; i < replies.n; ++i) {
            if (check_now()) return 0.0;
            Board child = b;
            push(child, replies.m[i]);
            double v = deep(child, P.extra, -1.0, best);
            if (expired) return 0.0;
            best = std::min(best, v);
            if (best <= -1.0) break;
        }
        return best;
    }

    double fog_world_value(const Board& root, Move m) {  // pimc.Search.fog_world_value
        int side = root.turn;
        double miss_us = std::min(0.99, std::max(0.0, P.miss_us));
        double miss_capture = P.miss_us_capture < 0 ? miss_us : std::min(0.99, P.miss_us_capture);
        double miss_them = std::min(0.99, std::max(0.0, P.miss_them));
        double miss_them_capture =
            P.miss_them_capture < 0 ? miss_them : std::min(0.99, P.miss_them_capture);
        if (miss_them_capture != miss_them && is_capture(root, m)) miss_them = miss_them_capture;
        Board b = root;
        push(b, m);
        double t = terminal(b);
        if (t != NOT_TERMINAL) return -t;
        MoveList replies;
        gen_moves(b, replies, false);
        if (!replies.n) return 1.0;
        sort_moves(b, replies);
        double surprise = (miss_them != 0.0 && hidden_check(b, side)) ? miss_them : 0.0;
        double best = 1.0;
        for (int i = 0; i < replies.n; ++i) {
            if (check_now()) return 0.0;
            Move reply = replies.m[i];
            double miss = (miss_capture != miss_us && is_capture(b, reply)) ? miss_capture : miss_us;
            Board child = b;
            push(child, reply);
            double v;
            if (miss != 0.0 && terminal(child) == NOT_TERMINAL && hidden_check(child, !side)) {
                double limit = std::min(1.0, (best + miss) / (1.0 - miss));
                v = deep(child, P.extra, -1.0, limit);
                v = (1.0 - miss) * v - miss;
            } else {
                v = deep(child, P.extra, -1.0, best);
            }
            if (expired) return 0.0;
            best = std::min(best, v);
            if (best <= -1.0) break;
        }
        if (surprise != 0.0) return (1.0 - surprise) * best + surprise;
        return best;
    }
};

// words: pawns, knights, bishops, rooks, queens, kings, occupied white, occupied black,
// castling rights (raw: cleaned here, as python-chess does on a board without a stack), promoted.
bool load_board(Board& b, const uint64_t* words, int turn, int ep, int halfmove) {
    if (!tables_ready) init_tables();
    b.pcs[0] = 0;
    for (int t = PAWN; t <= KING; ++t) b.pcs[t] = words[t - 1];
    b.occ[WHITE] = words[6];
    b.occ[BLACK] = words[7];
    b.castling = words[8];
    b.promoted = words[9];
    b.turn = turn ? WHITE : BLACK;
    b.ep = (ep >= 0 && ep < 64) ? ep : -1;
    // Only `halfmove >= 100` matters; the clamp keeps every comparison and avoids overflow.
    b.halfmove = std::min(std::max(halfmove, -(1 << 20)), 1 << 20);
    U64 all = 0;
    for (int sq = 0; sq < 64; ++sq) b.pt[sq] = 0;
    for (int t = PAWN; t <= KING; ++t) {
        if (b.pcs[t] & all) return false;  // two piece types on one square
        all |= b.pcs[t];
        for (U64 s = b.pcs[t]; s; s &= s - 1) b.pt[lsb(s)] = (unsigned char)t;
    }
    if ((b.occ[WHITE] & b.occ[BLACK]) || ((b.occ[WHITE] | b.occ[BLACK]) != all)) return false;
    if (popcount(b.occ[WHITE]) > 16 || popcount(b.occ[BLACK]) > 16) return false;  // MoveList bound
    b.castling = clean_castling(b);
    return true;
}

void store_board(const Board& b, uint64_t* words, int* scalars) {
    for (int t = PAWN; t <= KING; ++t) words[t - 1] = b.pcs[t];
    words[6] = b.occ[WHITE];
    words[7] = b.occ[BLACK];
    words[8] = b.castling;
    words[9] = b.promoted;
    scalars[0] = b.turn;
    scalars[1] = b.ep;
    scalars[2] = b.halfmove;
}

bool load_params(Params& p, const double* x, int n) {
    if (n < 17) return false;
    for (int i = 0; i < 17; ++i)
        if (!std::isfinite(x[i])) return false;
    if (x[2] < 0 || x[2] > 32 || x[3] < -64 || x[3] > 64 || x[9] < 0 || x[9] > 8) return false;
    p.scale = x[0];
    p.rel_eval = x[1] != 0.0;
    p.qdepth = std::max(0, (int)x[2]);
    p.q_evasions = (int)x[3];
    p.fog_checks = x[4] != 0.0;
    p.miss_us = x[5];
    p.miss_us_capture = x[6];
    p.miss_them = x[7];
    p.miss_them_capture = x[8];
    p.extra = std::max(0, (int)x[9]);
    for (int t = 0; t < 7; ++t) p.value[t] = x[10 + t];
    p.vis = 0.0;  // safe_v29 (task 4.39): an optional 18th parameter, leaf_vis
    if (n >= 18) {
        if (!std::isfinite(x[17]) || std::fabs(x[17]) > 1.0) return false;
        p.vis = x[17];
    }
    p.kd_qr = p.kd_minor = 0.0;  // safe_v30 (task 4.40): optional 19th and 20th parameters
    if (n >= 20) {
        if (!std::isfinite(x[18]) || !std::isfinite(x[19]) || x[18] < 0 || x[18] > 2 || x[19] < 0 ||
            x[19] > 2)
            return false;
        p.kd_qr = x[18];
        p.kd_minor = x[19];
    }
    // --- WP3 E-lite begin (load_params) ---
    // Indices 20-21 are WP2's (isx_ref_mode, isx_ref_balance): accepted and ignored here. Index 22:
    // pp_qpromo (0 off, any other finite value on). Index 23: pp_eval, the multiplier of the passed-pawn
    // term in [0, 2] (0 off); a nonzero value needs the weights from fow_set_pp.
    p.pp_qpromo = false;
    if (n >= 23) {
        if (!std::isfinite(x[22])) return false;
        p.pp_qpromo = x[22] != 0.0;
    }
    p.pp_eval = 0.0;
    if (n >= 24) {
        if (!std::isfinite(x[23]) || x[23] < 0.0 || x[23] > 2.0) return false;
        if (x[23] != 0.0 && !pp_weights_set) return false;
        p.pp_eval = x[23];
    }
    // --- WP3 E-lite end ---
    return true;
}

}  // namespace

extern "C" {

// --- WP3 E-lite begin (fow_version) ---
int fow_version() { return 6; }  // safe_v38: pp_qpromo (index 22), pp_eval (index 23, fow_set_pp, fow_pp),
                                 // fow_qmaterial (4: safe_v30 kd_qr / kd_minor)
// --- WP3 E-lite end ---

// Values of `moves` (each pseudo-legal in the position) like pimc.Search.world_value.
// params: pimc_scale, rel_eval, pimc_depth, q_evasions, fog_checks, fog_miss_us,
// fog_miss_us_capture, fog_miss_them, fog_miss_them_capture, extra plies, then the values of
// piece types 0..6, then (optional, safe_v29) leaf_vis, then (optional, safe_v30) kd_qr, kd_minor. deadline: CLOCK_MONOTONIC seconds (Python time.monotonic()), <= 0: none.
// --- WP3 E-lite begin (fow_row parameters) ---
// safe_v38 (task 4.55): then (optional) indices 20-21 (WP2's, ignored here), 22 pp_qpromo, 23 pp_eval (in [0, 2];
// nonzero only after fow_set_pp).
// --- WP3 E-lite end ---
// Returns 0 when every value is final, 1 when the deadline passed (no value counts), -1 on
// bad input.
int fow_row(const uint64_t* words, int turn, int ep, int halfmove, const int* moves, int count,
            const double* params, int nparams, double deadline, double* out, long long* nodes) {
    Board b;
    Params p;
    if (!load_board(b, words, turn, ep, halfmove) || !load_params(p, params, nparams)) return -1;
    Searcher s(p, deadline);
    for (int i = 0; i < count; ++i) {
        out[i] = s.world_value(b, moves[i]);
        if (s.expired) {
            *nodes = s.nodes;
            return 1;
        }
    }
    *nodes = s.nodes;
    return 0;
}

// safe_v28 (task 4.37): hidden-check exposure flags of our candidate moves (P_TH in bot.py).
// For each move m of the side to move ("we"), out[i] is:
//   -1  m is not pseudo-legal here;
//   -2  after m our king can be taken at once (the risk filter's case, left out of P_TH);
//    0  after m we can take their king (or it is gone), or no opponent reply below gives a check;
//    1  some opponent non-capturing pseudo-legal reply attacks our king and we see none of the
//       attackers (hidden_check(child, opponent), the referee's view rule): a quiet hidden check.
// Returns 0 when every flag is final, 1 when the deadline passed first (no flag counts), -1 on bad
// input. deadline: CLOCK_MONOTONIC seconds, <= 0: none.
int fow_th(const uint64_t* words, int turn, int ep, int halfmove, const int* moves, int count,
           double deadline, int* out) {
    Board b;
    if (!load_board(b, words, turn, ep, halfmove) || count < 0) return -1;
    MoveList legal;
    gen_moves(b, legal, false);
    int side = b.turn;
    for (int i = 0; i < count; ++i) {
        if (deadline > 0.0 && monotonic_now() >= deadline) return 1;
        Move m = moves[i];
        bool pseudo_legal = false;
        for (int j = 0; j < legal.n; ++j)
            if (legal.m[j] == m) {
                pseudo_legal = true;
                break;
            }
        if (!pseudo_legal) {
            out[i] = -1;
            continue;
        }
        Board after = b;
        push(after, m);  // the opponent to move
        int their_king = king_square(after, !side);
        if (their_king < 0 || attacked_by(after, side, their_king)) {
            out[i] = 0;
            continue;
        }
        int our_king = king_square(after, side);
        if (our_king < 0 || attacked_by(after, !side, our_king)) {
            out[i] = -2;
            continue;
        }
        MoveList replies;
        gen_moves(after, replies, false);
        int flag = 0;
        for (int j = 0; j < replies.n && !flag; ++j) {
            if (is_capture(after, replies.m[j])) continue;
            Board child = after;
            push(child, replies.m[j]);
            if (hidden_check(child, !side)) flag = 1;
        }
        if (deadline > 0.0 && monotonic_now() >= deadline) return 1;  // Codex 437a: a late flag never counts
        out[i] = flag;
    }
    return 0;
}

// safe_v29 (task 4.39) test hook: view_count(board, side) (side: white 1, black 0); -1 on bad input.
int fow_vision(const uint64_t* words, int turn, int ep, int halfmove, int side) {
    Board b;
    if (!load_board(b, words, turn, ep, halfmove) || (side != WHITE && side != BLACK)) return -1;
    return view_count(b, side);
}

// safe_v30 (task 4.40) test hook: kd_exposure(board, side, wqr, wmin) (side: white 1, black 0);
// -1 on bad input (the weights must be finite and in [0, 2], so a valid result is never negative).
double fow_kd(const uint64_t* words, int turn, int ep, int halfmove, int side, double wqr, double wmin) {
    Board b;
    if (!load_board(b, words, turn, ep, halfmove) || (side != WHITE && side != BLACK)) return -1.0;
    if (!std::isfinite(wqr) || !std::isfinite(wmin) || wqr < 0 || wqr > 2 || wmin < 0 || wmin > 2) return -1.0;
    return kd_exposure(b, side, wqr, wmin);
}

// Test hooks. fow_moves: the pseudo-legal moves (captures_only: the quiescence captures).
int fow_moves(const uint64_t* words, int turn, int ep, int halfmove, int captures_only, int* out,
              int max_out) {
    Board b;
    if (!load_board(b, words, turn, ep, halfmove)) return -1;
    MoveList list;
    gen_moves(b, list, captures_only != 0);
    int n = std::min(list.n, max_out);
    for (int i = 0; i < n; ++i) out[i] = list.m[i];
    return n;
}

// fow_push: the position after `move` (words_out: 10 words; scalars_out: turn, ep, halfmove).
int fow_push(const uint64_t* words, int turn, int ep, int halfmove, int move, uint64_t* words_out,
             int* scalars_out) {
    Board b;
    if (!load_board(b, words, turn, ep, halfmove)) return -1;
    push(b, move);
    store_board(b, words_out, scalars_out);
    return 0;
}

// fow_probe: terminal value (2 = none), hidden_check(board, side to move), hidden_check(board,
// other side), is_capture flags are not needed here.
int fow_probe(const uint64_t* words, int turn, int ep, int halfmove, double* out) {
    Board b;
    if (!load_board(b, words, turn, ep, halfmove)) return -1;
    out[0] = Searcher::terminal(b);
    out[1] = hidden_check(b, b.turn);
    out[2] = hidden_check(b, !b.turn);
    return 0;
}

// --- WP3 E-lite begin (fow_qmaterial: data hook for tools/pp_dataset.py) ---
// M_q, the material balance after pending captures are resolved, from the side to move's view in pawns
// (P 1, N 3, B 3, R 5, Q 9, K 0). It runs this file's own quiescence search (stand pat, captures only in
// MVV-LVA order, at most `depth` capture plies, no check evasions: q_evasions 0) on the material-only leaf
// with rel_eval 0 and scale 64. The value is then v = tanh(M_q / 64), and M_q = 64 atanh(v). Material stays
// below 100 pawns, so tanh stays far from 1 and atanh gives M_q back to about 1e-13 (callers round it).
// out[0] = M_q, out[1] = the static material balance, out[2] = v; *nodes = nodes searched.
// Returns 0; 1 when v is a terminal value (|v| = 1: a king can be taken, or a side has no move, on the
// way; out[0] is then the static balance); 2 when the deadline passed first (CLOCK_MONOTONIC seconds,
// <= 0: none); -1 on bad input. Callers pass halfmove 0, so the 50-move rule never gives the value 0.
int fow_qmaterial(const uint64_t* words, int turn, int ep, int halfmove, int depth, double deadline,
                  double* out, long long* nodes) {
    Board b;
    if (!load_board(b, words, turn, ep, halfmove) || depth < 0 || depth > 32) return -1;
    Params p{};
    p.scale = 64.0;
    p.qdepth = depth;
    p.miss_us_capture = p.miss_them_capture = -1.0;
    const double material_values[7] = {0.0, 1.0, 3.0, 3.0, 5.0, 9.0, 0.0};
    for (int t = 0; t < 7; ++t) p.value[t] = material_values[t];
    Searcher s(p, deadline);
    double balance = s.balance(b);
    double v = s.quiescence(b, depth, -1.0, 1.0, 0);
    *nodes = s.nodes;
    out[0] = balance;
    out[1] = balance;
    out[2] = v;
    if (s.expired) return 2;
    if (std::fabs(v) >= 1.0) return 1;
    out[0] = 64.0 * std::atanh(v);
    return 0;
}
// --- WP3 E-lite end ---

// --- WP3 E-lite begin (fow_set_pp, fow_pp) ---
// fow_set_pp: the 21 PP weights (pawns per unit feature, tools/pp_dataset.py FEATURE_NAMES order; bot.py
// reads them from pp_weights.json). Call it once in the main process before the worker pool forks: the
// workers inherit them. n = 0 clears them (then a nonzero pp_eval is rejected again). Returns 0, or -1 on bad
// input (n not 0 or 21, a weight not finite or above 16 in size; nothing changes then).
int fow_set_pp(const double* w, int n) {
    if (n == 0) {
        pp_weights_set = false;
        return 0;
    }
    if (n != PP_FEATURES || w == nullptr) return -1;
    for (int i = 0; i < PP_FEATURES; ++i)
        if (!std::isfinite(w[i]) || std::fabs(w[i]) > 16.0) return -1;
    if (!tables_ready) init_tables();
    if (!pp_masks_ready) pp_init_masks();
    for (int i = 0; i < PP_FEATURES; ++i) PP_W[i] = w[i];
    pp_weights_set = true;
    return 0;
}

// fow_pp (test hook): out[0] = PP(white), out[1] = PP(black), out[2] = the leaf term of the side to move,
// clamp(multiplier x (PP(side to move) - PP(other side)), -4, 4). Returns 0; -1 on bad input or without
// weights.
int fow_pp(const uint64_t* words, int turn, int ep, int halfmove, double multiplier, double* out) {
    Board b;
    if (!pp_weights_set || !std::isfinite(multiplier) || !load_board(b, words, turn, ep, halfmove)) return -1;
    pp_both(b, &out[0], &out[1]);
    out[2] = pp_term(b, multiplier);
    return 0;
}
// --- WP3 E-lite end ---

}  // extern "C"
