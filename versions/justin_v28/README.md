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
