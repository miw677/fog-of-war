# safe_v22: safe_v21 + passed pawns and quiet promotions in the search (Task 4.32)

Status (11/26): NOT adopted. Screen S1 passed (speed 1.05x safe_v20), screen S2 failed: on 168
decisions with an advanced passed pawn the choice changed at 13.1% (< 20%); own pushes doubled
(7 -> 14 of 32) but choices against enemy passed pawns barely moved; no match A432
(logs/task432_plan.md). Changes in
`pimc.py` (search) and `bot.py` (one rule term); every other file is byte-identical to safe_v21
(test_v22.py rebuilds safe_v21's bot.py and pimc.py exactly from the documented changes).

- Why: arena v17 lost 15 games to 1400-1599 teams; in 4 of them the opponent walked a passed pawn
  to a new queen while our pieces shuffled (Re2-d2-e2-d2, Rc6-c2-c6-c2, Ke7-d8-e7-d8, Nf1-d2-f1),
  and that queen then took our king. Another game was a draw 13 points ahead (rook checks instead
  of pushing the e6 pawn). The world search's leaf counts material only and its quiescence plays
  captures only, so a pawn two or three moves from promoting is invisible, for both sides.
- pp_leaf (pimc.py): the search balance adds pp6 = 0.5 per passed pawn on its relative rank 6 and
  pp7 = 1.5 per passed pawn on rank 7 (passed: no enemy pawn ahead on its own or an adjacent file),
  ours minus theirs. The world root uses the same balance, so with rel_eval only changes count.
- pp_qpromo (pimc.py): the quiescence move list also gets quiet queen promotions (gain 8).
- pos_passed (bot.py score_move): pushing our pawn to the relative ranks 5 / 6 / 7 gains
  pos_passed x (PW(to) - PW(from)), PW = 0.2 / 0.5 / 1.0, times the share of surviving belief
  boards in which the pawn is then passed (no belief: the visible board). Normal returns only.
- All three 0 = safe_v21 exactly. tools/decision_bench.py's true-board judge forces pp_leaf and
  pp_qpromo to 0, so the yardstick does not move.
- pos_loose = 0 by default: task 4.31 ended in rule (d) (A431: safe_v21 47.5% vs safe_v20), so
  the base is safe_v20 (safe_v21's code with pos_loose 0 = safe_v20 exactly). Default safe_v22 =
  safe_v20 + the three changes above; S1, S2 and match A432 compare it with safe_v20.
- Cost: a few bit operations per leaf (only pawns on the relative ranks 6-7 are tested) and at
  most a few quiet promotions per quiescence node.

## safe_v21 (Task 4.31), inherited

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
