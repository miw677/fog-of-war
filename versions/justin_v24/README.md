# safe_v24: safe_v20 + the PIMC world search in C++ (Task 4.34)

Status (11/26, in progress; logs/task434_plan.md). Stage 5 "speed-up".

- Why: arena v18 (safe_v20) lost 25 of 26 games to 1600+ teams, nearly all by sudden king captures
  by unseen pieces. Per sampled board the search sees only our move -> the opponent's best reply ->
  captures, in pure Python; 1800+ opponents think 4.7 s per move (we 1.9 s).
- What: `fowcore.cpp` ports pimc.Search.world_value / fog_world_value / quiescence / hidden_check
  to C++ (python-chess 1.11.2 rules with referee.FowBoard castling). `fastsearch.py` calls it with
  ctypes; `build.sh` builds `libfowcore.so` (the arena runs build.sh; locally run it once).
  `pimc.Search.world_row` uses it when `cpp_search` = 1 (default).
- `cpp_extra` = 0: every value equals the Python search exactly (test_v24.py); k > 0: k more
  full-width plies after the opponent's reply, before the capture search (default 2, chosen by the
  speed screen of the plan).
- `cpp_search` = 0, `eval_v2` = 1, or a missing / failing library: the Python search, exactly
  safe_v20. The bot logs `fowcore loaded` or the error on stderr.
- Every other file is byte-identical to safe_v20 (test_v24 FilesTests); bot.py and pimc.py rebuild
  safe_v20's from the documented changes.
- Tests: `./build.sh && python3 -m unittest test_v24` (inherited tests run the Python search).
