"""safe_v31 (task 4.43): the champion clone's move prior.

The clone is the policy network of bots/cc_v1 (trained by imitation on public arena replays of
Greek Gift, the arena's #1 team; tools/cc_dataset.py + tools/cc_train.py). It reads what this bot
has seen so far (cc_core.Memory: the latest observation plus a fading memory of enemy pieces) and
scores every from-to move. Advisor.log_priors(moves) turns those scores into log-probabilities over
the bot's own candidate moves; bot.choose_move adds prior_weight * max(log p, prior_floor) to each
move's rule score, so the clone's favourites enter the shortlist that the PIMC search evaluates.

The advisor never breaks the bot: any error (missing onnxruntime, a broken model, a bad shape, a
failed memory update) turns it off for the rest of the game (logged once to stderr), and the bot
then plays exactly as safe_v30. It writes nothing to stdout.
"""
import os
import sys
import traceback
from pathlib import Path

import numpy as np

import cc_core

HERE = Path(__file__).resolve().parent
N_MOVES = 64 * 64  # policy outputs: oriented from-square * 64 + oriented to-square


def log(message):
    print(f'[safe_v31 prior] {message}', file=sys.stderr, flush=True)


def model_path():
    """policy.onnx next to this file, unless the environment variable CC_POLICY names another file."""
    override = os.environ.get('CC_POLICY')
    return Path(override) if override else HERE / 'policy.onnx'


class Policy:
    """The ONNX policy network: planes (N_PLANES, 8, 8) -> N_MOVES move scores (logits).

    One intra-op thread by default: the inference runs in the main process before the world search
    starts (about 5-10 ms), and the search's two worker processes need the cores. safe_v33: the
    belief's opponent model (opp_clone.py) uses its own session with 2 threads (the workers are idle
    during the belief update); no spinning, so the threads sleep between runs."""

    def __init__(self, path, threads=1):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        options.log_severity_level = 3  # errors only
        try:
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        except Exception:
            pass
        self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0].name
        outputs = [output.name for output in self.session.get_outputs()]
        self.output = 'policy' if 'policy' in outputs else outputs[0]
        self.version = ort.__version__
        self.logits(np.zeros((cc_core.N_PLANES, 8, 8), dtype=np.float32))  # warm-up; checks the shape

    def logits(self, planes):
        batch = np.ascontiguousarray(planes[None], dtype=np.float32)
        out = self.session.run([self.output], {self.input: batch})[0]
        out = np.asarray(out, dtype=np.float32).reshape(-1)
        if out.shape != (N_MOVES,):
            raise ValueError(f'the policy gave {out.size} values, expected {N_MOVES}')
        return out


def load_policy(path=None, threads=1):
    """A Policy, or None (logged) when the model is missing or cannot be used."""
    path = model_path() if path is None else Path(path)
    if not path.is_file():
        log(f'no model at {path}: no prior')
        return None
    try:
        return Policy(path, threads)
    except Exception:
        log(f'cannot use the model {path}: no prior\n' + traceback.format_exc(limit=2)[-1500:])
        return None


def network_input(memory):
    """cc_core.encode(memory) rounded to steps of 1/255, exactly as the training data stores the
    planes: tools/cc_dataset.quantize = uint8 rint(planes.astype(float64) * 255) (float64 first: a
    float32 product would round a memory value of 0.9 to 230 instead of 229); tools/cc_train.py
    divides by 255."""
    steps = np.rint(cc_core.encode(memory).astype(np.float64) * 255.0).astype(np.float32)
    return steps / np.float32(255.0)


def log_softmax_over(moves, logits, white):
    """{move: log p} where p is the softmax of the logits over the moves' distinct from-to indices
    (promotions to different pieces share one index and get the same value)."""
    indices = np.fromiter((cc_core.move_index(move, white) for move in moves), dtype=np.int64,
                          count=len(moves))
    unique, inverse = np.unique(indices, return_inverse=True)
    scores = logits[unique].astype(np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError('the policy gave a score that is not a finite number')
    scores -= scores.max()
    log_p = scores - np.log(np.exp(scores).sum())
    return {move: float(log_p[inverse[i]]) for i, move in enumerate(moves)}


class Advisor:
    """One game's prior: call observe() with every observation line, in order (the referee sends
    one per ply, after either side's move and at ply 0); log_priors(moves) at each decision."""

    def __init__(self, white, policy):
        self.white = bool(white)
        self.policy = policy
        self.memory = cc_core.Memory(self.white)
        self.off = policy is None
        self.calls = 0

    def turn_off(self, what):
        if not self.off:
            log(f'{what} failed: no prior for the rest of the game\n'
                + traceback.format_exc(limit=3)[-1500:])
        self.off = True

    def observe(self, observation):
        if self.off:
            return
        try:
            self.memory.update(observation)
        except Exception:
            self.turn_off('memory update')

    def log_priors(self, moves):
        """{move: log p} over `moves`, or None (no model, turned off, no observation yet, no moves)."""
        if self.off or self.memory.current is None or not moves:
            return None
        try:
            result = log_softmax_over(moves, self.policy.logits(network_input(self.memory)),
                                      self.white)
            self.calls += 1
            return result
        except Exception:
            self.turn_off('inference')
            return None
