# cc_v1: champion clone

This bot tries to play like **Greek Gift**, the arena's #1 team (rating about 2300).
A neural network learned, from Greek Gift's public arena replays, to predict which move
Greek Gift plays after seeing what it saw. In a game, the bot plays the move the network rates best.
It does no search, keeps no belief about hidden pieces, and uses no randomness.

Transparency: the training data are public replays of another team's games (downloaded from the
arena's public, read-only API). The network copies that team's choices. It does not use its code.

## How a move is chosen

1. Every observation line (one per ply, after either side's move) goes into `cc_core.Memory`.
   The bot must see all of them, in order.
2. At a clock prompt, `cc_core.candidates` lists the legal moves the bot can see from its latest
   observation. This is the course kit's rule: no move to or through a hidden square, no en passant.
3. `cc_core.encode` turns what the bot has seen into 23 planes of 8 x 8, all from the mover's side.
   The planes are: own pieces, enemy pieces seen now, hidden squares, visible empty squares, a fading
   memory of enemy pieces on squares that are hidden now, castling rights, and the ply number.
   The bot rounds the planes to steps of 1/255, exactly as the training data stores them.
4. `policy.onnx` (ONNX Runtime, CPU, 2 intra-op threads, 1 inter-op thread) gives a score to each
   of the 4096 from-to moves. The bot plays the candidate with the highest score. All promotions
   of one pawn to one square share a score, and the bot always promotes to a queen.
5. stderr gets one short line per move: the ply, the move, its probability among the candidates,
   the number of candidates and the thinking time. Example: `[cc_v1] ply 12 e2e4 p=0.734 n=31 0.4ms`.

stdout carries only `ready` and `move ...` lines. At start-up the bot keeps a private copy of
stdout for those lines and points stdout at stderr, so stray library output cannot lose a game.
Command-line arguments (`--seed 1001` and `--set name=value` from `tools/run_matches.py`) are
accepted and ignored.

**Fallback.** If `policy.onnx` is missing or cannot be loaded, every move uses a simple rule:
capture the most valuable visible piece, else play the first candidate. If the network fails on
one move, the same rule plays that move. If there is no candidate at all, which can only mean
the only legal move is en passant, the bot logs that and exits.

## Files

| File | What it is |
| --- | --- |
| `bot.py` | the arena bot: protocol, model loading, move choice, fallback, `self_check()` |
| `cc_core.py` | the shared encoding, memory, move index and candidates (also used for the dataset) |
| `referee.py` | the course kit's referee module (`FowBoard`, `fow_moves`) |
| `policy.onnx` | the trained network: input `planes` float32 (batch, 23, 8, 8) in [0, 1]; outputs `policy` (batch, 4096) raw logits and `value` (batch, 1), which the bot does not use |
| `policy.json` | written by `tools/cc_train.py` beside `policy.onnx`: settings, val/test metrics, inference time (the bot does not read it) |
| `run.sh` | starts the bot (`cd` to this folder, 2 threads for OpenMP / OpenBLAS / MKL) |
| `build.sh` | arena build check: the code imports, and `policy.onnx` loads and picks legal first moves; **the build fails without a working model** |
| `test_cc.py` | tests (not packed into the ZIP) |

The model file can also come from the environment variable `CC_POLICY`, which the tests use.

## How the network is trained

Two tools in `tools/` make `policy.onnx`; see their docstrings and `--help` for every option.

1. `tools/cc_dataset.py`, with the bot's Python (`~/.venvs/fow/bin/python`), reads the cached
   Greek Gift replays (`data/arena/greek-gift`, `data/arena/bulk/greek-gift`). For every Greek Gift
   move it saves the planes, the move index and the legal move indices into `data/cc/<name>/`.
   It feeds a `cc_core.Memory` with Greek Gift's own observations up to that move, exactly as the
   bot does in a game. Games are split into train / val / test sets by game id.
2. `tools/cc_train.py`, with the training Python (`~/.venvs/fowfit/bin/python`, which has torch),
   trains a ResNet policy and value network. The loss is cross-entropy over the legal moves only,
   plus the value error. `--export bots/cc_v1/policy.onnx` writes the best epoch as ONNX, checks it
   against torch, and writes `policy.json` (settings and metrics) next to it.

## Commands (from the development workspace)

These commands, the training scripts and test_cc.py belong to the development workspace and are not part of this
repo. Here, the bot plays in the home arena; `python3 arena/match.py` plays single games with it.


```sh
export PATH=~/.venvs/fow/bin:$PATH
(cd bots/cc_v1 && python3 -m unittest test_cc)      # 19 tests, a few seconds, no torch needed
(cd bots/cc_v1 && bash build.sh)                    # the arena build check (needs policy.onnx)
python3 tools/run_matches.py bots/cc_v1 baseline --games 20 --tag cc_smoke
grep -l ' fallback n=\|NO MODEL' matches/cc_v1_vs_baseline_cc_smoke/game_*.json   # must print nothing
python3 tools/pack_bot.py bots/cc_v1                # bots/cc_v1.zip, policy.onnx included
```

The tests also check the bot against the real dataset builder (`tools/cc_dataset.py`) on cached
replays: the same network input, ply, labels and legal moves at every decision, and the move played
is the best-scored candidate. They skip that part when the tools or replays are missing.

**Check every local match.** Without `policy.onnx` the bot still plays (the fallback), and the
environment variable `CC_POLICY` swaps the model, so a match can silently measure the wrong thing.
Each replay keeps the last 16 KiB of the bot's stderr: the `grep` above must print nothing, and the
first log line of a game names the model file it used (in games longer than about 700 plies that
line falls out of the 16 KiB).

## Known limits

- No search: the bot copies Greek Gift's habits, not its computation, so it can blunder where the
  champion would calculate. It never looks at the clock (one move takes a few milliseconds).
- It never plays en passant, and it never under-promotes.
- It is deterministic: the same game history always gives the same move. It does not know which
  positions it has already repeated, so it can drift into a threefold-repetition draw in a won game.
- By default nothing stops a move that leaves its own king capturable by a visible piece (an
  instant loss); only the network's training keeps it away from such moves. `--set safety=1` adds
  that filter: candidates after which a visible enemy piece could take our king are dropped (on the
  board of the pieces we see, hidden squares counted as empty), unless every candidate would go. In match summaries, count the games
  lost by "King capturable" and drawn by "Threefold repetition" before judging the clone.
