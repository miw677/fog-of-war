# safe_v26: safe_v25 + iterative deepening of the world search (Task 4.35)

Status (11/26, prepared during A434; plan logs/task435_plan.md, written before any safe_v26 data).

- fowcore.cpp: move ordering only (two killer moves per level in deep(); at the world root the reply
  that refuted the previous candidate of the row goes first). Every value equals safe_v25's
  (benchmark on 28 A434 rows, extra 0-4: identical; nodes -3% at extra 2, -11% at 3, -14% at 4).
- workers.deepen: after the normal pass (cpp_extra 2) has every row, while the time left is at least
  10x (to an odd extra) or 5x (to an even one) the last pass's time, search the same boards and
  moves again with one more ply, up to `deepen_max` (4). A complete pass replaces the rows; an
  incomplete one is dropped. Off with `deepen` = 0, an infinite deadline (fixed mode) or without the
  C++ search. The decision log line shows depth=k.
- Why: safe_v25 uses about half of its time per move; a third of its decisions search <= 32
  distinct boards (about 0.1 s), where one or two more plies fit easily.
- Every other file is byte-identical to safe_v25 (test_v26 FilesTests); bot.py, workers.py and
  fowcore.cpp rebuild safe_v25's from the documented changes.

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
