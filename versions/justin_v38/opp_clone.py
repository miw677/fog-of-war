"""safe_v33 (task 4.48, plan logs/task448_plan.md): the champion clone as part of the belief's
opponent move model.

Over the parent board's N pseudo-legal moves (the opponent to move):
    p(m) = mix * [(1 - eps) * p_clone(m) + eps / N] + (1 - mix) * p_L(m)
p_L is the safe_v5 linear model (opponent_weights.py, unchanged). p_clone is the clone network on the
MOVER's view of the board (referee.observation), with no memory planes (a particle has no history of
the opponent's views), the castling planes from the board, the ply plane from the belief tracker
(plies played before the move), rounded to 1/255 as clone_prior.network_input; softmax of the
move-index logits over the pseudo-legal moves, an under-promotion getting its index logit - 7.
This is task 4.47's C0 + MIX0.5-v2-e0.01: offline +0.237 nats per opponent move over p_L alone on
22,427 held-out opponent moves of our arena games (+0.289 against teams rated >= 1600).

The network runs in its own onnxruntime session with 2 intra-op threads (the belief update runs
before the search, when the worker processes are idle), made once per process after the worker pool
has forked. Any error in the clone part switches it off for the rest of the game (one stderr line)
and the belief keeps p_L."""
import sys
import traceback

import chess
import numpy as np

import cc_core
import clone_prior
from referee import observation

UNDERPROMOTION_PENALTY = 7.0
THREADS = 2

_POLICY = None
_LOADED = False


def log(message):
    print(f'[safe_v33 oppnet] {message}', file=sys.stderr, flush=True)


def shared_policy():
    """The opponent model's ONNX session (THREADS threads), made once per process; None if unusable
    (clone_prior.load_policy has logged why)."""
    global _POLICY, _LOADED
    if not _LOADED:
        _LOADED = True
        _POLICY = clone_prior.load_policy(threads=THREADS)
    return _POLICY


def planes(board, ply):
    """Network input for the side to move on board: its current view, no memory, castling rights
    from the board, ply = plies played before this move (cc_core.Memory.ply at that decision)."""
    white = board.turn
    memory = cc_core.Memory(white)
    memory.ply = int(ply)
    memory.current = observation(board, white)
    memory.rights = [bool(board.has_kingside_castling_rights(white)),
                     bool(board.has_queenside_castling_rights(white))]
    return clone_prior.network_input(memory)


def clone_probabilities(logits, moves, white):
    """Softmax of the move-index logits over moves (an under-promotion: its index logit - 7)."""
    values = np.fromiter(
        (logits[cc_core.move_index(move, white)]
         - (UNDERPROMOTION_PENALTY if move.promotion and move.promotion != chess.QUEEN else 0.0)
         for move in moves), dtype=np.float64, count=len(moves))
    if not np.all(np.isfinite(values)):
        raise ValueError('the network gave a score that is not a finite number')
    values -= values.max()
    p = np.exp(values)
    return p / p.sum()


class MixModel:
    """move_model(board) -> [(move, probability)] for the belief (see the module docstring).
    linear: the opp_model=1 move model. The belief tracker sets .ply before each update."""

    def __init__(self, linear, policy, mix, eps):
        self.linear = linear
        self.policy = policy
        self.mix = float(mix)
        self.eps = float(eps)
        self.ply = 0
        self.off = policy is None
        self.calls = 0

    def __call__(self, board):
        pairs = list(self.linear(board))
        if self.off or not pairs:
            return pairs
        try:
            moves = [move for move, _ in pairs]
            logits = self.policy.logits(planes(board, self.ply))
            clone = clone_probabilities(logits, moves, board.turn)
            n = len(moves)
            mixed = [(move, self.mix * ((1.0 - self.eps) * float(clone[i]) + self.eps / n)
                      + (1.0 - self.mix) * float(p)) for i, (move, p) in enumerate(pairs)]
            self.calls += 1
            return mixed
        except Exception:
            self.off = True
            log('clone part failed: linear opponent model for the rest of the game\n'
                + traceback.format_exc(limit=3)[-1500:])
            return pairs
