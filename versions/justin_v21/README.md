# safe_v21: safe_v20 + a penalty for undefended pieces (Task 4.31)

Status (11/25, candidate; the bench screen and match A431 decide, see logs/task431_plan.md). One more
rule term inside `position_term`; every other file is byte-identical to safe_v20 (test_v21.py
rebuilds safe_v20's bot.py exactly from the documented changes, and test_v20.py chains on to
safe_v13).

- Why: material is lost mostly on undefended pieces, often to hidden attackers. Arena V10: net
  pawns lost per 100 own moves on undefended victims +3.75 (trade) / +3.49 (moved) / +2.93 (left)
  vs -2.04 / +0.89 / -3.88 on defended ones. Each loose own piece at ply 30 goes with -0.034 score in
  arena games. The term uses only our own pieces, which we know exactly.
- Rule: loose = our knights, bishops, rooks and queens that no piece of ours attacks (python-chess
  attackers_mask on the visible board; the king counts as a defender). position_term adds
  -pos_loose x (loose after the move - loose before), pos_loose = 0.15. Like the safe_v20 terms it is
  added only at score_move's normal returns. pos_loose = 0 gives safe_v20's scores exactly.
- King moves other than castling get no loose term (Codex 431c: otherwise a king step that newly
  defends three pieces would earn +0.45, more than king_walk -0.3).
- Limitation: the visible board can miss a hidden enemy piece on a line that the move opens, so a
  "new defender" can be wrong. The current position's lines are exact.
- Cost: one board copy, one push and two short counts per candidate move (well under 1 ms per
  decision); no change to the search.

## safe_v20 (Task 4.30), inherited

- Why: the search leaf counts only material, so quiet moves all score about the same and the bot
  shuffles. Own quiet moves at plies 2-30: local safe_v13 rook 19%, queen 14%, centre pawns 11%,
  castling-forfeiting home-rook moves 0.61 per game, castled by ply 30 67%; the six strong arena
  teams 7%, 9%, 24%, 0.13, 78%.
- Rule (`position_term`): pos_pst 0.5 x the piece-square-table change of a quiet move (castling =
  king + rook; tables: Simplified Evaluation Function, T. Michniewski, chessprogramming wiki;
  `pst.py`), pos_rights 0.3 per castling side a non-castling king or rook move gives up, pos_queen
  0.15 / pos_rook 0.1 for a quiet queen / rook move before own move pos_early = 15.
