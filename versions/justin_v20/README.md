# safe_v20: safe_v13 + positional terms for quiet moves (Task 4.30)

Status (11/25, candidate; A430 decides, see logs/task430_plan.md). One new rule term in
`score_move`; every other file is byte-identical to safe_v13 (test_v20.py reconstructs safe_v13's
bot.py exactly from the documented changes).

- Why: the search leaf counts only material, so quiet moves all score about the same and the bot
  shuffles. Own quiet moves at plies 2-30: local safe_v13 rook 19%, queen 14%, centre pawns 11%,
  castling-forfeiting home-rook moves 0.61 per game, castled by ply 30 67%; the six strong arena
  teams 7%, 9%, 24%, 0.13, 78%. Arena v17 (safe_v13), first 8 games: rook 23%, queen 22%, castled
  by ply 30 in 1 of 8.
- Rule (`position_term`, added only at score_move's normal returns, never at the unsafe_king ones):
  pos_pst 0.5 x the piece-square-table change of a quiet move (castling = king + rook; tables:
  Simplified Evaluation Function, T. Michniewski, chessprogramming wiki; `pst.py`), pos_rights 0.3
  per castling side a non-castling king or rook move gives up, pos_queen 0.15 / pos_rook 0.1 for a
  quiet queen / rook move before own move pos_early = 15. All pos_* = 0 gives safe_v13's scores.
- No extra search time (root rule score only; about 40 cheap calls per decision).
- Bench no-harm screen (100 seeds, weighted d resL vs safe_v13): TRAIN -0.0002 (-0.0010,+0.0007),
  TEST -0.0006 (-0.0011,-0.0002); P(king), P(Qhang) unchanged. Early chosen moves: rook 13.5% ->
  4.8%, queen 15.1% -> 4.9%, centre pawns 9.0% -> 20.7%, castling +8% (TEST).
- Codex review 430c: no scoring bug; the tables match the published ones; test suggestions applied.
