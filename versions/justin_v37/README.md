# safe_v37: safe_v35 + ISX3-min (task 4.54), flag isx=0 by default

Status (11/30, plan logs/task454_plan.md, WP2 stage 1: the C++ part and the calibration; stage 2: the Python part).

- fowcore.cpp (fow_version 5, changes inside "WP2 ISX3" blocks): fow_view = referee.observation;
  fow_balance = the reference world_value takes at a decision root; parameters 20 (isx_ref_mode) and
  21 (isx_ref_balance) score a row against a fixed decision-root reference. 17-20 parameters (bot.py,
  pimc.py today) give safe_v35's values and nodes exactly.
- fastsearch.py: VERSION 5; view(), balance(), params_ref(), row_ref(), move_codes(), row_codes().
- isx_calib.json: the reply-model calibration factors f[class, bin] (tools/calib_reply_model.py, S0').
- Stage 2 (11/30): isx.py (the reference classification and staleness functions copied verbatim from
  tools/calib_reply_model.py; the calibrated reply model; the per-world work; the information-set aggregation
  with I2 = (a, O_a, O_r)); workers.py: message kinds 'init_isx' (each worker builds its own 1-thread ONNX
  reply model before 'ready') and 'isx'; bot.py: WEIGHTS isx 0, isx_moves 6, isx_worlds 32, isx_min_worlds 8,
  isx_replies 8, isx_mass 0.9, isx_lambda 0.5, isx_min_clock 60 and the hook right after the PIMC search
  (V = 0.5 V_isx + 0.5 V_PIMC on the top 6 moves when at least 8 worlds are complete). Every move line ends with
  the cumulative counters isx_n=counted/eligible and isx_few (eligible decisions with fewer than 8 distinct
  particles). isx=0 plays exactly as safe_v35 and loads nothing new. fowcore.cpp: a move-code bounds check in
  fow_row and fow_push.
- Tests: test_v37.py (T1-T3 and the exact rebuild of safe_v35), test_v37b.py (stage 2: T2 through isx.py, T4,
  T5, the reference functions, the hook, the workers, the bot process). tools/isx_gate.py is the M-ISX health
  gate, tools/isx_s3.py the S3 decision check.
- Amendment 1 (11/30; verifier P2-1 and P2-2, Codex 454z): isx.heaviest_worlds breaks equal weights with a
  random order seeded by isx.tie_seed (SHA-256 of the root board's 10 fowcore words, our side and the ply).
  Every world heavier than the 32nd is kept, the tied block at the cut is a uniform choice, and each tied block
  is in random order (no index bias in a deadline-cut prefix). Distinct weights give the stage-2 list exactly.
  tools/isx_gate.py's rule is counted / (eligible - isx_few); tools/isx_s3.py can rerun S3 on frozen inputs
  (freeze, run --frozen). Tests: test_v37c.py, tools/test_isx_s3.py.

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
