"""Champion-clone core: the ONE encoding shared by the dataset builder (tools/cc_dataset.py) and the
bot (bots/cc_v1/bot.py), so training and play see identical inputs.

Everything is seen from the side to move ("mover"): for Black the board is flipped (square s ->
s ^ 56, rank 1 <-> rank 8) and colours are swapped, so own pieces are always "white" and own pawns
always move up. Observations are the arena's 64-character strings in absolute order a1, b1, ..., h8
('?' hidden, '-' visibly empty, PNBRQK / pnbrqk pieces). The referee sends one observation per ply
(after every move of either side, and at ply 0) to BOTH bots; Memory.update must see every one of
them, in order, and encode() uses the latest.

Planes (N_PLANES = 23, each 8 x 8, row = oriented rank, column = file):
  0-5   own pieces P N B R Q K
  6-11  enemy pieces seen now p n b r q k
  12    hidden squares ('?')
  13    visibly empty squares ('-')
  14-19 memory of enemy pieces p n b r q k on squares hidden now: 0.9 ** (plies since last seen
        there); cleared when the square is seen again; a king (or queen) seen anywhere clears its
        other memories
  20-21 own castling rights, kingside / queenside (whole plane 1 or 0)
  22    ply / 200, capped at 1 (whole plane)
Move index (policy target): oriented from-square * 64 + oriented to-square (promotions share the
index of their from/to squares; the bot then plays the queen promotion).
numpy + python-chess only (no torch), so it runs on the arena."""
import chess
import numpy as np

from referee import FowBoard, fow_moves

N_PLANES = 23
DECAY = 0.9
_OWN = 'PNBRQK'
_ENEMY = 'pnbrqk'


def orient(square, white):
    """Absolute square -> mover-oriented square (and back: the map is its own inverse)."""
    return square if white else square ^ 56


def move_index(move, white):
    return orient(move.from_square, white) * 64 + orient(move.to_square, white)


class Memory:
    """What the mover has seen so far. Call update() with every observation line, in order."""

    def __init__(self, white):
        self.white = white
        self.ply = -1
        self.last_seen = np.full((6, 64), -1, dtype=np.int64)  # ply when an enemy piece type was seen there
        rank = 0 if white else 7
        self.king_home = chess.square(4, rank)
        self.rook_home = (chess.square(7, rank), chess.square(0, rank))  # kingside, queenside
        self.rights = [True, True]
        self.current = None

    def update(self, observation):
        if len(observation) != 64:
            raise ValueError('observation must have 64 characters')
        self.ply += 1
        self.current = observation
        own_king, own_rook = ('K', 'R') if self.white else ('k', 'r')
        if observation[self.king_home] != own_king:
            self.rights = [False, False]
        for i, home in enumerate(self.rook_home):
            if observation[home] != own_rook:
                self.rights[i] = False
        enemy = _ENEMY if self.white else _OWN
        for square, char in enumerate(observation):
            if char == '?':
                continue
            s = orient(square, self.white)
            self.last_seen[:, s] = -1
            t = enemy.find(char)
            if t >= 0:
                if t >= 4:  # queen or king seen here: forget it elsewhere
                    self.last_seen[t, :] = -1
                self.last_seen[t, s] = self.ply

    def castling_mask(self):
        """Castling rights as python-chess wants them: a bitmask of the own rooks' home squares."""
        mask = 0
        for i, home in enumerate(self.rook_home):
            if self.rights[i]:
                mask |= chess.BB_SQUARES[home]
        return mask


def encode(memory):
    """Planes for the latest observation in memory (float32, N_PLANES x 8 x 8)."""
    obs = memory.current
    white = memory.white
    planes = np.zeros((N_PLANES, 64), dtype=np.float32)
    own, enemy = (_OWN, _ENEMY) if white else (_ENEMY, _OWN)
    hidden = np.zeros(64, dtype=bool)
    for square, char in enumerate(obs):
        s = orient(square, white)
        if char == '?':
            planes[12, s] = 1.0
            hidden[s] = True
        elif char == '-':
            planes[13, s] = 1.0
        else:
            t = own.find(char)
            if t >= 0:
                planes[t, s] = 1.0
            else:
                planes[6 + enemy.index(char), s] = 1.0
    seen = memory.last_seen >= 0
    age = memory.ply - memory.last_seen
    mem = np.where(seen & hidden[None, :], DECAY ** np.maximum(age, 0), 0.0)
    planes[14:20] = mem
    planes[20] = 1.0 if memory.rights[0] else 0.0
    planes[21] = 1.0 if memory.rights[1] else 0.0
    planes[22] = min(memory.ply, 200) / 200.0
    return planes.reshape(N_PLANES, 8, 8)


def candidates(observation, white, castling_mask):
    """The mover's legal moves, from its observation (as the course starter does; no en passant)."""
    board = FowBoard(None)
    board.turn = white
    for square, char in enumerate(observation):
        if char not in '?-':
            board.set_piece_at(square, chess.Piece.from_symbol(char))
    board.castling_rights = castling_mask
    result = []
    for move in fow_moves(board):
        if observation[move.to_square] == '?':
            continue
        piece = board.piece_at(move.from_square)
        if piece.piece_type != chess.KNIGHT and any(
                observation[sq] == '?' for sq in chess.SquareSet(chess.between(move.from_square, move.to_square))):
            continue
        result.append(move)
    return board, result
