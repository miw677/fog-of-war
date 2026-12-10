# safe_v42: safe_v41 + arena belief cap 1.9 s + larger time target + heaviest worlds first + one opening-trap veto (Task 4.62)

Status (12/9, plan logs/task462_plan.md, pre-registered before any code or game of this task). The engine, its
licence and its credit are safe_v41's (below): stockfish/ is byte-identical, build.sh is unchanged. Expected arena
gain over safe_v41: about +6 Elo (a small, safe step; not expected to be visible in the arena).

- bot.py: two new WEIGHTS, both 0 by default (= safe_v41 exactly):
  - engine_order 1: engine_term sets engine.Pool.order, so the engine scores the distinct valid worlds heaviest
    first (a stable sort by summed belief weight) and a deadline drops the lightest worlds, not a random share.
    The move's log line gets ` sf_mass=<scored share of the valid worlds' weight>`.
  - trap_veto 1: trap_veto() drops e4d5 from the candidates (in choose_rule_move and choose_move, right after
    candidates()) when we are White, our 16 pieces stand on their start squares except pawns d4 and e4, knights
    c3 and f3 and the bishop d3, both castling rights are intact, and another candidate exists. Why: Ex Republics'
    line 1.d4 c6 2.Nc3 d6 3.e4 Qd7 4.Nf3 Qe6 5.Bd3 d5 6.exd5?? Qxe1 cost us 4 of 4 arena games (data/arena/live
    game_jlqblsjb, dyvpidsq, 3jxuwa1l, fzywnsid). The move's log line gets ` trap_veto`.
  - The weights line also shows time_reserve, time_moves_left, time_max_move, pimc_expand_seconds, engine_share,
    engine_order and trap_veto (the ZIP check needs every ZIP value in that line). Log prefix [safe_v42].
- engine.py: Pool.order (default False) and Pool.mass (the scored share of the last values() call). Stockfish keeps
  search state (history tables, hash) from world to world, so with engine_order 1 its values differ a little from
  engine_order 0 even when every world is scored (test_v42 OrderTests: at most about 0.01 of tanh(cp / 600)); the
  averaging itself does not depend on the order (fake engine: equal within 1e-9).
- The arena belief cap and the larger time target are existing WEIGHTS, set only in the ZIP (pack_bot --set, 11
  items): pimc_belief_seconds=1.9 prior_weight=0.2 opp_model=3 opp_net=1 opp_clone_mix=0.75 opp_clone_eps=0.01
  engine_w=2 time_reserve=40 time_moves_left=50 engine_order=1 trap_veto=1 (per-move target
  (clock - 40) / 50 + 1.5 s, at most 5 s and half the clock; 0.4 s below 30 s).
- Tests: test_v42.py (files; weights; defaults = safe_v41 move for move with the engine off and on; trap veto;
  heaviest-first order and its mass; time targets; protocol). The older test files change only the log prefix
  [safe_v41 -> [safe_v42, the weights-line tails, and test_v41.py skips its FilesTests, WeightsTests and
  SameMovesTests (replaced by test_v42.py).

# safe_v41: safe_v35 + Stockfish as an evaluator of the candidate moves (Task 4.60)

Status (12/5, plan logs/task460_plan.md). Credit: this bot uses **Stockfish 19** (https://stockfishchess.org,
https://github.com/official-stockfish/Stockfish), by the Stockfish developers (see stockfish/AUTHORS), free software
under the GNU General Public License v3 (stockfish/Copying.txt), with its default network nn-1a298aa575a0.nnue.
stockfish/ holds the unmodified official source (tag sf_19) and the network; stockfish/SOURCES.txt has the download
URLs and sha256s. build.sh compiles it with g++ (no make) into stockfish/stockfish-avx2.bin and
stockfish/stockfish-sse41.bin (the official Makefile's flags for those targets, no LTO, network read from the file).

- engine.py: engine.Pool starts `engine_count` (2) Stockfish processes (Threads 1, Hash 16) with a self-test, AVX2
  binary first, then SSE4.1/POPCNT; values() scores the candidate moves in each distinct sampled world that is a valid
  chess position (one `go depth N searchmoves ...` with MultiPV = the candidates), tanh(cp / 600) (mate = +-1; a
  move that leaves our king attacked = -1), belief-weighted mean; a deadline stops it; any failure closes the pool.
- bot.py: WEIGHTS engine_w (default 0 = safe_v35 exactly, no engine started), engine_share 0.3 (share of the
  decision time left, taken before the world search), engine_depth 3, engine_nodes 0, engine_count 2. The engines
  start in main() after the worker pool and before 'ready'; their stdout is a pipe read by engine.py (never the
  protocol). Combined score += engine_w x value. Log prefix [safe_v41]; moves log
  ` sf=done/valid sf_ms=engine time sf_v=value`.
- Tests: test_v41.py (files, weights, engine off = safe_v35 move for move, engine values, failures, protocol).

# safe_v35: safe_v34 + the pop_v2 opponent network (Task 4.49 Amendment 2)

Status (11/28, plan logs/task449_plan.md Amendment 2, written before any pop_v2 data).

- opp_policy.onnx / opp_policy.json: pop_v2's export (sha256 925e3a85a976...): the v2 clone fine-tuned
  (tools/cc_train.py --init, the Step 2 recipe) on data/opp/pop_v2 = pop_v1's samples (Greek Gift's
  opponents) + 30 arena teams' games, every side except Greek Gift's (tools/opp_dataset.py --sides all);
  best epoch 3, val n 53157, test n 57700. Same encoder files
  (sha256s in opp_policy.json) and the same input as safe_v34.
- bot.py: safe_v34's, only the version text changes (docstring, log prefix [safe_v35], description).
  Matches and the ZIP set opp_model=3 opp_net=1 opp_clone_mix=0.75 opp_clone_eps=0.01 (the
  pop_v2 gate's selection).
- Tests: test_v35.py (exact rebuild of safe_v34, pin of the network); test_v34's data, network,
  fallback and protocol tests run on this folder.

# safe_v34: safe_v33 + an opponent network trained on arena teams' moves (Task 4.49)

Status (11/28, plan logs/task449_plan.md + Amendment 1, written before any data of task 4.49).

- opp_policy.onnx / opp_policy.json: the v2 clone fine-tuned (tools/cc_train.py --init) on the moves
  of Greek Gift's opponents, the arena teams (tools/opp_dataset.py), encoded exactly as the belief
  feeds the network (opp_clone.planes: the mover's view, no memory planes, ply from the tracker).
- bot.py: WEIGHTS opp_net (default 0 = policy.onnx, exactly safe_v33; 1 = opp_policy.onnx);
  opponent_network() loads opp_policy.onnx once per process in its own session (2 threads) when
  opp_net=1; a missing or broken file -> the linear model (as safe_v33 for a missing network).
  The opponent model line names the model file. Log prefix [safe_v34].
- opp_clone.py, clone_prior.py, cc_core.py and referee.py are byte-identical to safe_v33's (the
  encoder that made the training data).
- Tests: test_v34.py.

# safe_v33: safe_v32 + the champion clone in the belief's opponent model (Task 4.48)

Status (11/28, plan logs/task448_plan.md, written after task 4.47's offline gate and before any
safe_v33 code or game). safe_v32 = safe_v31 with the v2 clone (policy.onnx from data/cc/gg_v2).

- opp_clone.py: MixModel = the belief's move model for opp_model=3 (default stays 1 = safe_v32; A448
  and the ZIP's run.sh set opp_model=3):
  p = opp_clone_mix x [(1 - opp_clone_eps) x p_clone + opp_clone_eps / N] + (1 - opp_clone_mix) x p_linear
  over the parent board's N pseudo-legal moves (mix 0.5, eps 0.01). p_linear = opponent_weights.py
  (opp_model=1, unchanged). p_clone = the clone network on the mover's view of the parent board
  (referee.observation), no memory planes, castling planes from the board, ply from the tracker.
  Its own ONNX session (2 threads, no spinning), once per process. A clone error -> the linear model
  for the rest of the game (one stderr line). Offline (task 4.47): +0.237 nats per opponent move over
  the linear model alone.
- bot.py: WEIGHTS opp_model (3 allowed), opp_clone_mix, opp_clone_eps; clone_mix_model() (checked on the start
  position; any problem -> the linear model); BeliefTracker.observe sets the model's ply; the move line
  adds oppnet=<clone calls this game>. Log prefix [safe_v33].
- clone_prior.py: Policy and load_policy take a thread count (default 1, as before).
- Tests: test_v33.py.

# safe_v31: safe_v30 + the champion clone's move prior (Task 4.43)

Status (11/27, plan logs/task443_plan.md, written before any trained clone model or safe_v31 game).

- clone_prior.py: Advisor = the cc_v1 policy network (ONNX Runtime, 1 thread; policy.onnx, trained by
  imitation on public arena replays of Greek Gift, the arena's #1 team) + cc_core.Memory, which sees
  every observation line. log_priors(moves) = log-softmax of the clone's from-to scores over our own
  candidate moves (promotions share their from-to index). Any error turns the advisor off for the
  game (logged once); the bot then plays as safe_v30.
- bot.py: WEIGHTS prior_weight (default 0 = safe_v30 exactly; the model is not even loaded) and
  prior_floor (-7 nats). After the rule scores and the P_TH term, every candidate gets
  + prior_weight x max(log p, prior_floor), so the clone's favourites enter the 8-move PIMC shortlist
  and the term stays in the final combined score. The risk filter and the search are unchanged.
  Decision lines add prior_top=<clone's favourite> prior_p=<chosen move's p> prior_rank=<its rank>.
- cc_core.py, policy.onnx, policy.json: copies of bots/cc_v1's files (the same model as the clone
  screens of task 4.42). The ZIP includes them (pack_bot.py skips only .pyc, .so and test_*).
- Tests: test_v31.py (exact rebuild of safe_v30, weights, softmax, advisor errors, choose_move with a
  fake policy, protocol with and without the model).

# safe_v30: safe_v29 + the hidden-attacker king-exposure term (Task 4.40)

Status (11/27, prepared during A439; plan logs/task440_plan.md, written before any safe_v30 data).

- fowcore.cpp (fow_version 4): kd_exposure(b, side, wqr, wmin) = wqr per enemy queen or rook and
  wmin per enemy bishop or knight that attacks a square of side's king zone (king square and its
  neighbours) from a square no piece of `side` attacks. The leaf balance subtracts the ROOT side's
  exposure (from the side to move's view), so with rel_eval the leaf measures the change since the
  root. Params gets kd_qr, kd_minor (19th, 20th parameters, in [0, 2]); 0 = safe_v29 exactly.
- pimc.py: the same term in the Python search (pimc.kd_exposure, same order of operations).
- fastsearch.py: VERSION 4, params() passes the two weights, supported() checks them, kd() test hook.
- bot.py: WEIGHTS kd_qr = kd_minor = 0.0 (default: safe_v29's play).
- Tests: test_v30.py (exact rebuild of safe_v29, C++ = Python reference, kd 0 = safe_v29's library,
  C++ = Python search values with the term on, protocol).

# safe_v29: safe_v28 + the leaf vision term (Task 4.39)

Status (11/27, prepared during A438; plan logs/task439_plan.md, written before any safe_v29 data).

- fowcore.cpp (fow_version 3): view_count(b, side), the squares the pieces of `side` other than the
  king see, own squares left out (belief.visible_mask without en passant and without the king's
  squares; plan Amendment 2). The leaf balance of the world search becomes material +
  leaf_vis x (view_count(side to move) - view_count(other side)); the root reference (rel_eval) gets
  the same term. Terminal values and move ordering do not change. leaf_vis is an 18th search
  parameter; 0 (default) = material only: exactly safe_v28 (values and node counts).
- fastsearch.py: VERSION 3, params() passes leaf_vis, supported() needs |leaf_vis| <= 1;
  fastsearch.vision() wraps the test hook fow_vision.
- pimc.py: view_count() and the same term in Search.balance (Codex 439a), so the Python search
  (no library, or a board fowcore rejects) gives the same values; test_v29 runs the C++ = Python
  value tests with leaf_vis on.
- bot.py: WEIGHTS leaf_vis 0.0; the weights line ends with leaf_vis.
- Every other file is byte-identical to safe_v28 (test_v29 FilesTests).

# safe_v28: safe_v25 + the P_TH term (Task 4.37)

Status (11/26, prepared during A435; plan logs/task437_plan.md, written before any safe_v28 data).

- fowcore.cpp: fow_th (fow_version 2), the hidden-check exposure flag of each of our moves: 1 when
  the opponent then has a non-capturing pseudo-legal reply that attacks our king from squares we
  cannot see (hidden_check, the referee's view rule); -2 when our king can be taken at once; -1 not
  pseudo-legal; else 0. fastsearch.th_flags wraps it.
- bot.th_shares: P_TH of each move over every particle with its weight (flags 0/1 only). The rule
  score loses th_weight x P_TH before the shortlist, so rare moves that avoid the exposure can enter
  the search. th_weight = 0 (default): exactly safe_v25. Log: pth=, pth_min= when the term is on.
- Every other file is byte-identical to safe_v25 (test_v28 FilesTests).

# safe_v25: safe_v23 + the PIMC world search in C++ (Task 4.34)

Status (11/26, prepared; tested only if A433 uploads safe_v23: logs/task434_plan.md Amendment 2).

- Exactly the safe_v24 change (bots/safe_v24/README.md) on top of safe_v23 (the pawn-shelter term,
  task 4.33): the same pimc.py, fastsearch.py, fowcore.cpp and build.sh; bot.py = safe_v23's + the
  same edits (cpp_search 1, cpp_extra 2, the fowcore load line, the [safe_v25] prefix).
- `cpp_search` = 0 or a missing / failing library: the Python search, exactly safe_v23.
- Every other file is byte-identical to safe_v23 (test_v25 FilesTests); bot.py and pimc.py rebuild
  safe_v23's from the documented changes; test_v23 and test_v20 chain on to safe_v20 and safe_v13.
- Made by a script from safe_v23 + safe_v24 (re-made after any safe_v24 fix).
- Tests: `./build.sh && python3 -m unittest test_v25` (inherited tests run the Python search).
