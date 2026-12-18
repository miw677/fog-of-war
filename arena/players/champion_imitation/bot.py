"""Champion clone, version 1 (cc_v1): an arena bot that imitates Greek Gift, the arena's #1 team.

How it plays: a policy network, trained by imitation on Greek Gift's public arena replays
(tools/cc_dataset.py builds the samples, tools/cc_train.py trains the network and exports
policy.onnx), reads what this bot has seen so far (cc_core.encode: the latest observation plus a
fading memory of enemy pieces; rounded to 1/255 like the training data) and gives every from-to
move a score. The bot plays the best-scored move among the legal moves it can see
(cc_core.candidates). There is no search and no randomness. Promotions share the score of their
from-to squares; the bot always promotes to a queen.

Protocol (starter_kit/README.md): stdin first gives 'fow' and '<w|b> <base> <increment>'; the bot
loads the model, runs one warm-up inference and prints 'ready'. Then every 64-character line is an
observation (one per ply, after either side's move, and one at ply 0) and every number is a clock
prompt, answered with 'move <uci>'. stdout carries ONLY those lines: at start-up the bot keeps a
private copy of stdout for them and points file descriptor 1 at stderr, so stray output from any
library cannot reach the referee. Logs (one short line per move) go to stderr. Command-line
arguments (tools/run_matches.py passes '--seed N', maybe '--set name=value') are accepted; the only
setting used is '--set safety=1' (default 0 = the pure clone): it drops every candidate after which
a VISIBLE enemy piece could capture our king (on the board of the pieces we see; hidden squares
count as empty), unless that drops all of them.

Model file: policy.onnx next to this file, or the file named by the environment variable CC_POLICY
(for tests). If it is missing or cannot be loaded, the fallback plays every move; an error while
choosing one move makes the fallback play that move. The fallback captures the most valuable
visible piece, else plays the first candidate. build.sh runs self_check(), so an arena build
without a working model fails instead of going live with the fallback.
"""
import time

STARTED = time.monotonic()  # the start-up time in the log includes the imports below

import os  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import chess  # noqa: E402
import numpy as np  # noqa: E402

from cc_core import N_PLANES, Memory, candidates, encode, move_index  # noqa: E402

NAME = 'cc_v1'
HERE = Path(__file__).resolve().parent
N_MOVES = 64 * 64  # policy outputs: oriented from-square * 64 + oriented to-square
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9,
          chess.KING: 100}


def log(message):
    """One message to stderr (the arena keeps the last 16 KiB of it)."""
    print(f'[{NAME}] {message}', file=sys.stderr, flush=True)


def model_path():
    """policy.onnx next to this file, unless the environment variable CC_POLICY names another file."""
    override = os.environ.get('CC_POLICY')
    return Path(override) if override else HERE / 'policy.onnx'


class Policy:
    """The ONNX policy network: planes (N_PLANES, 8, 8) -> N_MOVES move scores (logits)."""

    def __init__(self, path):
        import onnxruntime as ort  # imported late: main() has already sent stray stdout to stderr
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 3  # errors only
        try:  # idle threads sleep instead of spinning: in local matches the opponent shares our cores
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        except Exception:
            log('could not turn off thread spinning (harmless)')
        self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0].name
        outputs = [output.name for output in self.session.get_outputs()]
        self.output = 'policy' if 'policy' in outputs else outputs[0]
        self.version = ort.__version__
        self.megabytes = path.stat().st_size / 1e6
        self.logits(np.zeros((N_PLANES, 8, 8), dtype=np.float32))  # warm-up; also checks the shape

    def logits(self, planes):
        """Move scores for one position: a float32 vector of N_MOVES values."""
        batch = np.ascontiguousarray(planes[None], dtype=np.float32)
        out = self.session.run([self.output], {self.input: batch})[0]
        out = np.asarray(out, dtype=np.float32).reshape(-1)
        if out.shape != (N_MOVES,):
            raise ValueError(f'the policy gave {out.size} values, expected {N_MOVES}')
        return out


def load_policy(path):
    """A Policy, or None when the file is missing or broken (logged; the fallback then plays)."""
    if not path.is_file():
        log(f'no model at {path}: the fallback plays every move')
        return None
    try:
        return Policy(path)
    except Exception:
        log(f'cannot use the model {path}: the fallback plays every move\n'
            + traceback.format_exc(limit=2)[-1500:])
        return None


def network_input(memory):
    """cc_core.encode(memory) rounded to steps of 1/255, exactly as the training data stores the planes
    (tools/cc_dataset.py keeps uint8 rint(planes * 255); tools/cc_train.py divides by 255), so the
    network sees what it was trained on. Only the fading-memory and ply planes change (by <= 1/510)."""
    steps = np.rint(encode(memory).astype(np.float64) * 255.0).astype(np.float32)
    return steps / np.float32(255.0)


def pick(moves, logits, white):
    """The candidate with the highest policy score, and its softmax probability over the candidates.

    Promotions to different pieces share one index (from-to), so each index counts once and is
    played as its queen promotion."""
    by_index = {}
    for move in moves:
        index = move_index(move, white)
        if index not in by_index or move.promotion == chess.QUEEN:
            by_index[index] = move
    indices = list(by_index)
    scores = logits[indices].astype(np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError('the policy gave a score that is not a finite number')
    best = int(np.argmax(scores))
    weights = np.exp(scores - scores[best])
    return by_index[indices[best]], float(weights[best] / weights.sum())


def fallback(board, moves):
    """A simple choice without the network: capture the most valuable visible piece, else play the
    first candidate (a queen promotion wins a tie)."""
    def gain(move):
        target = board.piece_at(move.to_square)
        return (VALUES[target.piece_type] if target is not None else 0,
                move.promotion == chess.QUEEN)
    return max(moves, key=gain)  # max() keeps the first of equal moves


def king_safe(board, move, white):
    """True unless, after `move` on the board of the pieces we see (hidden squares empty), a visible
    enemy piece could capture our king."""
    after = board.copy(stack=False)
    after.push(move)
    king = after.king(white)
    if king is None:
        return False
    return not any(m.to_square == king for m in after.generate_pseudo_legal_moves())


def parse_settings(argv):
    """The '--set name=value' pairs among the command-line arguments (others are ignored)."""
    settings = {}
    for i, arg in enumerate(argv[:-1]):
        if arg == '--set' and '=' in argv[i + 1]:
            name, value = argv[i + 1].split('=', 1)
            settings[name] = value
    return settings


class CloneBot:
    """One game of the champion clone: remembers every observation and chooses moves."""

    def __init__(self, white, policy, safety=False):
        self.white = white
        self.policy = policy
        self.safety = safety
        self.memory = Memory(white)

    def observe(self, observation):
        """Call for every observation line, in order (the referee sends one per ply)."""
        self.memory.update(observation)

    def choose(self):
        """(move, note, number of candidates) for the latest observation. move is None only when
        no candidate can be found; note is 'p=<probability>' or 'fallback'."""
        if self.memory.current is None:
            return None, 'no observation yet', 0
        try:
            board, moves = candidates(self.memory.current, self.white, self.memory.castling_mask())
        except Exception:
            log('cannot list the candidates\n' + traceback.format_exc(limit=2)[-1500:])
            return None, 'no candidates (error)', 0
        if not moves:
            return None, 'no candidates', 0
        if self.safety:
            safe = [move for move in moves if king_safe(board, move, self.white)]
            if safe:
                moves = safe
        if self.policy is not None:
            try:
                move, probability = pick(moves, self.policy.logits(network_input(self.memory)),
                                         self.white)
                return move, f'p={probability:.3f}', len(moves)
            except Exception:
                log('the policy failed: the fallback plays this move\n'
                    + traceback.format_exc(limit=2)[-1500:])
        return fallback(board, moves), 'fallback', len(moves)


def self_check():
    """For build.sh: the model loads, gives N_MOVES scores and picks a legal first move as White and
    as Black. Returns a process exit code (0 = all fine)."""
    from referee import FowBoard, fow_moves, observation
    policy = load_policy(model_path())
    if policy is None:
        log('self-check FAILED: no working model')
        return 1
    board = FowBoard()
    players = {chess.WHITE: CloneBot(True, policy), chess.BLACK: CloneBot(False, policy)}
    played = []
    for _ in range(2):
        for player in players.values():
            player.observe(observation(board, player.white))
        move, note, _ = players[board.turn].choose()
        if move is None or not note.startswith('p=') or move not in fow_moves(board):
            log(f'self-check FAILED: move {move} ({note}) in {board.fen()}')
            return 1
        played.append(f'{move.uci()} {note}')
        board.push(move)
    log(f'self-check OK: {model_path()} (onnxruntime {policy.version}); first moves: '
        + ', '.join(played))
    return 0


def main():
    # A private copy of stdout carries the protocol lines. File descriptor 1 now points at stderr,
    # so anything else written to stdout (by this code or by a library) cannot lose the game.
    protocol = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(2, 1)

    def send(line):
        protocol.write(line + '\n')
        protocol.flush()

    if sys.stdin.readline().strip().lower() != 'fow':
        log('the first line is not "fow"; exiting')
        return
    header = sys.stdin.readline().split()
    if not header or header[0].lower() not in ('w', 'b'):
        log(f'bad colour line {header!r}; exiting')
        return
    white = header[0].lower() == 'w'
    settings = parse_settings(sys.argv[1:])
    safety = settings.get('safety', '0') not in ('0', '', 'false', 'False')
    path = model_path()
    policy = load_policy(path)
    bot = CloneBot(white, policy, safety)
    model = (f'model {path} ({policy.megabytes:.2f} MB, onnxruntime {policy.version})'
             if policy is not None else 'NO MODEL, fallback only')
    log(f'{"white" if white else "black"} {" ".join(header[1:])}; {model}; '
        f'safety {int(safety)}; arguments: {sys.argv[1:]}; ready after {time.monotonic() - STARTED:.2f} s')
    send('ready')

    for raw in sys.stdin:
        line = raw.strip()
        if len(line) == 64:
            try:
                bot.observe(line)
            except Exception:
                log('bad observation ignored\n' + traceback.format_exc(limit=2)[-1500:])
            continue
        try:
            float(line)
        except ValueError:
            if line:
                log(f'ignored input line {line[:40]!r}')
            continue
        tick = time.perf_counter()
        try:
            move, note, count = bot.choose()
        except Exception:
            log('choosing failed\n' + traceback.format_exc(limit=2)[-1500:])
            move, note, count = None, 'error', 0
        think_ms = (time.perf_counter() - tick) * 1000
        if move is None:
            log(f'ply {bot.memory.ply}: {note}; no move to play, exiting')
            return
        send('move ' + move.uci())
        log(f'ply {bot.memory.ply} {move.uci()} {note} n={count} {think_ms:.1f}ms')


if __name__ == '__main__':
    main()
