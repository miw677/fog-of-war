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
