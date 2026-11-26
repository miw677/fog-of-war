# safe_v23: safe_v20 + a pawn-shelter term for our pawn moves (Task 4.33)

Status (11/26, candidate; the bench screen and a match decide, see logs/task433_plan.md). One new
rule term inside `position_term`; every other file is byte-identical to safe_v20 (test_v23.py
rebuilds safe_v20's bot.py exactly from the documented changes, and test_v20.py chains on to
safe_v13).

- Why: arena v18 (= safe_v20) lost 14 of its first 17 games to a king capture by a hidden queen or
  rook. In 817 team arena games, after our move with the king castled, a hidden check within 10
  plies came 12x as often with a broken pawn shelter (< 1.6) as with an intact one (>= 2.6), 95% CI
  8-21x; inside game-phase strata with the enemy queen on the board still 4-8x (observational).
  The bot weakens its own shelter about 3 times per game (plies 10-80).
- shelter(board, side): king on its relative rank 1-2 and files a-c (or f-h): those three files,
  weight 1; king on its home square: files f-h x shield_prospect_k (0.5) if the kingside castling
  right is set, plus files a-c x shield_prospect_q (0.25) if the queenside right is; else 0. Per
  zone file our most useful pawn counts 1.0 / 0.6 / 0.3 on its relative rank 2 / 3 / 4.
- pos_shield (0.3): every pawn move of ours (push, capture, en passant, promotion) adds
  - pos_shield x (shelter before - shelter after). Other moves get nothing. Only our own pawns,
  king and castling rights are used, so the visible board gives the exact value.
- pos_shield 0 = safe_v20 exactly. Cost: one board copy and two short scans per pawn move.

## safe_v20 (Task 4.30), inherited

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
