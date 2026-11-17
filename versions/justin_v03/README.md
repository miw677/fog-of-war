# safe_v3: bounded PIMC on safe_v2

Only this directory is authored for Task 4.3. `belief.py`, `referee.py`,
`uniform_random.py`, `run.sh`, and the two original test files are copied from
safe_v2. The tracker algorithm is unchanged. No commit or arena upload is made.

## Decision

`--set pimc=0` calls the original safe_v2 chooser and keeps its belief update
budget, opening book, rule scores, and random-number calls. The original opening
book and missing-belief fallback are also kept when PIMC is enabled. PIMC starts
after the book move.

For each searched move:

1. Rank legal moves by the original rule score (including its small noise).
2. Keep the best eight and every move that takes a king in any belief particle.
3. Sample up to 24 worlds. Check king risk on **all legal moves**, using the same
   worlds for each move. Veto risk above 2%. If every move is risky, keep only
   moves with the lowest risk. If the shortlist has no eligible move, add the
   best eligible moves from outside the shortlist.
4. In each world, push our move, minimize over all opponent replies, then run
   capture-only quiescence for up to four more plies. Both players may stop
   capturing (stand pat). Captures use MVV-LVA ordering. Movement, castling,
   king-capture wins, no-move losses, and the 50-move draw use FOW rules.
5. Material is squashed with `tanh(material / 4)`, with terminal wins/losses at
   +1/-1. Combine worlds as `0.9 * mean + 0.1 * minimum`.
6. Add four times this value to the rule score. Randomly choose among at most
   three moves within 0.1 of the best combined score.

All new settings live in `bot.WEIGHTS` and accept `--set NAME=VALUE`.
The quick default check tried PIMC weights 2, 4, and 8 on a free queen, an attack
from a hidden bishop, and a pawn with a hidden defender. All three weights made
the desired choices. Weight 4 gives roughly one rule point per extra pawn near
equal material; this is a scale choice, not evidence of greater playing strength.

## Time and fallback

The chooser has a 0.4 s wall-clock deadline, including ranking and risk checks.
It also uses at most 2.5% of the remaining clock. K drops to eight at 30 s and
four at 10 s. The protocol loop deducts accumulated belief-update time from a
1.3 s turn target before assigning the chooser's budget.

When enabled, PIMC caps each belief update's **soft** budget at 0.18 s; the
original tracker still has its hard deadline and repair/rescue slices. This
leaves room for search. Disabling PIMC restores safe_v2's original update budget.
The wall-clock targets allow small overshoots for a rule score, a tracker batch,
and OS scheduling; an idle-machine timing check is still required.

Search uses push/pop with `finally`, on private world copies, and caches move
lists and quiescence bounds for one decision. Deadline checks are inside reply,
capture, risk, and world loops. A world contributes value only when every
candidate has a finished reply search. An interrupted minimization and an
incomplete candidate round are discarded. Risk uses complete world rounds too.
If no value round finishes, the risk-filtered rule scores decide. If ranking or
risk never finishes a round, the best completed rule score is the fallback.
Unexpected search errors also use the rule fallback and log only to stderr.

## Verification

From the repository root:

```bash
export PATH=~/.venvs/fow/bin:$PATH
(cd bots/safe_v3 && python3 -m unittest test_belief test_bot test_pimc)
python3 tools/run_matches.py bots/safe_v3 bots/safe_v2 --games 20 --workers 1 --tag task43_smoke
```

The 33 original tests and 12 new tests pass. New tests include fixed-seed v2
choice/RNG equivalence (120 cases), overriding a deliberately unsafe rule
choice, safety outside the top M, minimizing risk when all moves are risky,
winning a queen with rule scores removed, king-capture candidate retention,
reply/capture search, FOW castling and en passant, board restoration on timeout,
discarding partial world rounds, and a real 5 ms chooser deadline.

The smoke run used one worker while the separate belief evaluation used CPU.
It finished 20 games in 548 s: **7 wins / 7 draws / 6 losses**, score 52.5%
(the match tool's 95% interval: 34.4%–70.6%). There were no crashes, illegal
moves, timeouts, belief exceptions, or search exceptions on either side.
All seven draws were threefold repetition.

Across safe_v3's 1,032 moves, mean time was **0.356601 s**, max **0.607407 s**.
The match tool's mean of per-game means was 0.350775 s. All 1,012 searched moves
finished at least one value world; 620 finished every sampled world. Mean
completed value worlds was 18.21. The other 20 moves used the opening book.

These timing and outcome numbers are only a smoke check. Results, game
records, weights, and audit counts are in
`matches/safe_v3_vs_safe_v2_task43_smoke/smoke_summary.json` at the project root,
alongside the replays. Task 4.3b moved this generated summary out of the bot
folder so it is excluded from the upload ZIP.

## Task 4.3b: idle workstation A/B (2026-11-17)

Both sets used the unchanged default bots, 180 s + 2 s per move, and the
runner's default four workers. The sets ran sequentially, with no other heavy
jobs. All 45 safe_v3 tests passed once (31.377 s). Hashes confirm that no bot
Python or shell source changed during this task.

| Opponent | Games | W / D / L | Score (95% CI) | Mean / p99 / max move time |
|---|---|---|---|---|
| safe_v2 | 200 | 82 / 58 / 60 | 55.50% (49.70%–61.30%) | 0.351 / 0.598 / 0.795 s |
| safe_v1 | 200 | 186 / 5 / 9 | 94.25% (91.21%–97.29%) | 0.341 / 0.620 / 0.655 s |

Timing pools all safe_v3 moves: 9,859 against v2 and 6,179 against v1. The p99
uses nearest rank. These pooled means differ slightly from the match runner's
mean of per-game means. The sets took 1,336 s and 559 s, respectively (rounded).
Score intervals use the match runner's normal approximation, with draws worth
half a point.

Paired against `matches/safe_v2_vs_safe_v1_workstation`, the old v2 result was
183 / 7 / 10, or 93.25% (95% CI 90.02%–96.48%). V3 was better / worse / same in
17 / 14 / 169 games; the exact two-sided sign-test p-value is 0.7201. The paired
score difference is +1.00 percentage point (95% CI -3.61 to
+5.61 points). Neither this comparison nor the head-to-head
interval establishes a strength gain.

Seeds and colors match: our seed is `1000 + index`, the opponent's is
`5000 + index`, and our bot is white on even indices. The runner and v1 match
the tracked versions. Replaying all v1 decisions matched 6,112 old-run moves
and 6,265 new-run moves, with no mismatch. All 400 v2/v3 opening choices also
matched their expected seeds. PIMC's wall-clock deadlines can still change
later choices despite fixed seeds.

All 58 head-to-head draws and all five v1 draws were threefold repetition,
independently checked from the move histories. There were no 50-move draws or
move-limit draws. Both sides had zero crashes, illegal moves, time forfeits,
protocol violations, or logged search/belief exceptions across both sets.

`tools/why_lost.py` hardcodes v2's chooser and replay assumptions; adapting it
to PIMC is more than a trivial fix, so it was left unchanged. A lighter audit
found hidden queens in 28 of the 60 head-to-head losses. There were 29 queen,
24 rook, five knight, one bishop, and one pawn losses, with one attacker per
loss. One queen was visible before the losing move; all other attackers were
hidden then. Here "loss" means the king became capturable: the local referee
ends the game before an actual king capture.

Replays and match summaries are under
`matches/safe_v3_vs_safe_v2_task43b_h2h/` and
`matches/safe_v3_vs_safe_v1_task43b/`. The combined audit, seed checks, paired
comparison, and ZIP check are recorded in `matches/task43b/summary.json`.
The ZIP excludes the smoke summary and is checked after extraction into an
empty folder, exercising both colors and PIMC with only `ready` / `move` stdout.

## Limits

The search can only see threats represented in its sampled belief. With K=24,
one risky world is already 4.17%, so the 2% filter allows no sampled king losses.
Under load, fewer than K worlds may finish, and seeded choices can change when
the deadline interrupts a different round. Search assumes full information in
each world; it does not find a single future policy that works with fog. Eight
root moves and capture-only depth four can miss quiet plans. Absolute material
with tanh can saturate in unbalanced positions. The inherited opening book is
not searched. Search does not track repeated positions, so it cannot anticipate
the arena's threefold-repetition draw. No strength claim follows from 20 games.

Task 4.3b validation is recorded in `AI_USAGE.md` at the project root.
