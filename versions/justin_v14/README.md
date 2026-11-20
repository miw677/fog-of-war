# safe_v14: safe_v13 + a corrected repetition rule (Task 4.18)

Status (11/19, before any match): `repeat_ev` = 0.5 with `repeat_outcome` = 1 by default;
`repeat_ev` = 0 gives safe_v13 exactly (safe_v9's threshold rule).
- Why: safe_v10's expected-value rule took the move's PIMC value as the result of playing on, but with
  rel_eval=1 that value is the material change since the root (about 0 for a quiet move), so it
  almost never fired (A414 game 8: 11 ahead, P 0.79, penalty 0.026; safe_v9's rule 0.6; A414 interim:
  threefold draws with v10 >= 2 ahead 0.213 / game vs v9 0.085).
- Rule (`repetition.outcome_adjustment`): combined score -= repeat_ev x pimc_weight x P x
  tanh(lead / pimc_scale), lead from the material ledger, only when lead >= 2 (Codex 418v: a high
  relative search value alone does not mean we are ahead); never a bonus when behind. repeat_ev 0.5
  because a repeated view is a real repetition in about half the cases when ahead (A411/A412).
  Accepted trade-off (Codex 418v): a false repetition can make the bot prefer a move the search likes a
  little less (lead 11, P 0.79: penalty 1.57 = a PIMC value 0.39 lower); the match checks that the
  final score of games where we were ahead does not get worse.
- Tests: test_v14.py (formula, ledger-only gate, dispatch, the A414 scenario with realistic search
  values, a search with no completed world, the rule-only path, parity with safe_v13 at repeat_ev 0,
  weights line).

# safe_v13: safe_v12 + exact speed-ups (Task 4.16b)

Status (11/19): every result equals safe_v12's (search values and node counts, belief particles,
weights, reserve and RNG, deterministic self-play moves; test_v13.py); only the speed changes.
- `pimc.Search.has_move`: the quiescence search asks "is there any move?" with the first move of
  the generator instead of making and sorting the whole list (safe_v12 did this at every node
  without captures).
- `pimc.Search.sorted_captures`: the capture list straight from the bitboards, in python-chess's
  generation order with the same sort keys (python-chess also runs castling and pawn-push code for
  captures).
- `belief.visible_mask`: the visible squares from the attack tables instead of generating moves
  (`visible_mask_moves` keeps the safe_v12 code as the test reference; both are also checked against
  the referee's observation). Castling needs no code: whenever FowBoard can castle, our rook on h1/a1
  already sees the target square (the mutation check showed such code could never change a result).
Also `repeat_ev` = 0 (safe_v9's repetition rule): safe_v10's expected-value rule receives the PIMC
value, which with rel_eval=1 is the material CHANGE since the root (about 0 for a quiet move), so it
barely penalised a repetition even far ahead (A414 game 8: 11 ahead, P 0.79, penalty 0.026; v9's rule
0.6). A corrected rule is a separate change. With repeat_ev 0 the bot uses safe_v9's rule exactly.
Measured with no time limit on the same positions (machine busy with a match): search about 1.4x
(has_move about 1.3x, fast captures about 1.13x more), belief update about 1.3x (visible_mask alone
3.8x).

# safe_v12: safe_v11 + the world search in worker processes (Task 4.16)

Status (11/19, before A416): `workers` = 2 by default. `workers=0` runs the safe_v11 code exactly.

Why: A413 (half the compute vs normal v9, 400 games): 42.9% (38.6-47.2), about -50 Elo, so compute
matters. The arena runs each game on 2 physical cores / 4 hardware threads and pauses the opponent
on our turn (starter_kit/README.md); safe_v11 uses one core. In an instrumented v11 the world search
took about 60% of a decision (opening: rank 147 ms, risk 94 ms, world search 674 ms, belief 260 ms).

How (workers.py): `workers` processes are forked before `ready`. Per decision the main process hands
out the distinct world boards one at a time (one outstanding per worker); a worker searches a board
with the safe_v11 `Search.world_row` (its own caches for one decision; the weights travel with the
first board of each decision) and answers with the values and its node count. Workers stop at the
decision deadline themselves; the main process waits for every answer before sending the move, so
nothing runs on the opponent's time. Only the prefix of the draws whose rows are all complete counts
(same formula as `Search.evaluate`). Widening is decided at the start of the search (extras if
>= pimc_expand_seconds are left). A worker that dies or hangs (no answer by deadline + 0.25 s): the
pool is closed and the game continues on one core; an exception inside a worker's search: the usual
rule fallback. Measured: in 0.6 s, median completed worlds 32 -> 103 on 16 belief states (machine
busy with a match). Tests: test_v12.py (20 tests).

| Flag | Default | Meaning |
|---|---:|---|
| `workers` | 2 | worker processes for the world search; 0 = one core (safe_v11) |

# safe_v9: safe_v8 + a softer rule for positions with no safe move (Task 4.12)

Status (11/19 08:10): `nosafe_soft` = 40 is ON by default; the other three new weights are OFF.
With all four off the bot is exactly safe_v8 (tested). Chosen on the decision bench
(tools/decision_bench.py; safe_v8 belief at the arena budget, every move searched; points:
'nosafe' = the bot's own risk filter finds no safe move, 'incheck', 'last2', 10% controls; per game
with the controls weighted back to the natural mix; P(king) = our king can then be taken):
| rule | A411 (397 games) | arena live10 (79) | A410 (396) | pooled: d true / game | d P(king) / game |
|---|---|---|---|---|---|
| soft40 | +0.015 / -0.005 | +0.039 / -0.008 | +0.019 / -0.009 | +0.019 (+0.004, +0.034) | -0.007 (-0.022, +0.008) |
| boost2 (check worlds x2) | -0.002 / -0.020 | +0.009 / -0.025 | -0.032 / +0.005 | -0.015 (-0.047, +0.018) | -0.009 (-0.037, +0.019) |
| kingpen 0.05 | -0.023 / +0.018 | -0.015 / +0.013 | -0.029 / +0.010 | worse | worse |
(cells: d true / d P(king) per game). soft 60-120 behave like 40; boost helps real hidden checks
(missed 18% -> 13%) but costs as much in "phantom check" king walks; it is not robust across sets.

Why: v8 loses almost only by king capture from hidden pieces. A411 (v8 vs v6, 400 games): of 126
losses, 44% a missed hidden check although an escape existed, 35% our move exposed the king although
a safe move existed (the king itself walked in 42 of 44). About half of these fatal moves were made
when the belief said every move was risky (> pimc_risk), where safe_v8 simply takes the minimum-risk
move. Two failure kinds pull in opposite directions there: real hidden checks the bot does not
escape, and "phantom checks" (the belief thinks we may be in check, the king walks into a hidden
attacker while staying was safe).

| Flag | Default | Meaning |
|---|---:|---|
| `check_world_weight` | 1 | in the risk, worlds where our king is attacked NOW weigh this many times (1 = off; < 1 trusts phantom checks less) |
| `nosafe_wide` | -1 | >= 0: no safe move -> every move within the minimum risk + this is eligible, chosen by the combined score |
| `nosafe_soft` | 40 | > 0: no safe move -> every move is eligible, chosen by combined score - this x risk |
| `nosafe_kingpen` | 0 | > 0: no safe move -> quiet king moves count their risk + this |

The logged note of a decision without a safe move ends with ` nosafe`.
Tests: `test_v9.py` (defaults; reweight_checks and risk_check vs the bench formula on random
weights; a hand-made three-world position where every move is risky: each rule changes the choice
or the candidate set as defined, in fixed and anytime mode; positions with a safe move are never
touched; 40 random no-safe positions and self-play equal safe_v8 with every rule off; protocol).

---

# safe_v8: safe_v7 + grab rules for rooks and minor pieces, split fog-check miss rate (Task 4.12, draft)

Status (11/19): `grab_rook` 2 and `grab_minor` 1 are ON by default, chosen on the decision bench;
`fog_miss_us_capture` stays OFF (-1). With all three off the bot is exactly safe_v7 (tested).
Decision bench (tools/decision_bench.py, 82 v10 arena games replayed with this belief at the
arena budget, 941 decisions, 100 noise seeds, seed-0 agreement 941/941; true-board judge):
| variant | true value vs v6 (95% CI by game) | P(piece hangs) | P(queen hangs) | choices changed |
|---|---|---|---|---|
| v6 (base) | 0 | 0.132 | 0.019 | 0 |
| v7 (queen 2, back_rank, rim) | +0.0033 (-0.0006, +0.0072) | 0.128 | 0.012 | 4.9% |
| v8 = v7 + rook 2 + minor 1 | +0.0057 (-0.0004, +0.0117) | 0.115 | 0.012 | 6.8% |
| v7 + rook 2 + minor 2 | +0.0061 (-0.0001, +0.0123) | 0.112 | 0.012 | 7.1% |
Minor 1 rather than 2: almost the same gain with fewer changed choices (the belief flags more
good minor-piece captures than leaks). The judge sees material on the true board one move
ahead, so a paired match decides (logs/task411_plan.md, amendment).

1. `grab_rook`, `grab_minor`: safe_v7's queen_grab formula for other pieces. A rook, knight or
   bishop capture of a cheaper piece costs weight x (share of the surviving sampled boards where
   the capturing piece can then be won at once) x (its value - the captured piece's value).
   Why: in arena v10 replays the belief under-rates hidden defenders of capture targets for every
   piece (belief p_def 0.2-0.5 -> truly defended 0.5-0.9). Leaks after captures in 82 games:
   queen 28, rook 15, knight 18, bishop 11. For knights and bishops taking pawns the belief flags
   more good captures than leaks (p_def >= 0.2: knights 18 leaks vs 32 good), so they may need a
   lower weight than rooks (14 vs 9).
2. `fog_miss_us_capture`: the miss rate for a hidden check that CAPTURES one of our pieces (we see
   our piece vanish). Arena v10+v5: quiet hidden checks with an escape missed 38/90, capturing
   ones 1/47. -1 = the same rate as `fog_miss_us` (= safe_v7).

| Flag | Default | Meaning |
|---|---:|---|
| `grab_rook` | 2 | rook capture penalty weight (0 = off) |
| `grab_minor` | 1 | knight/bishop capture penalty weight (0 = off) |
| `fog_miss_us_capture` | -1 | miss rate for capturing hidden checks; -1 = `fog_miss_us` |

Tests: `test_v8.py` (exact grab deltas and no-change cases; fog_world_value with the split vs a
brute-force reference on random positions and a hand-made capturing hidden check; score_move
and self-play parity with safe_v7 with the v8 weights off; the defaults; protocol). The inherited
safe_v7 tests (test_v7.py) keep grab_rook = grab_minor = 0 for their whole module.

---

# safe_v7: safe_v6 + queen-grab discipline and no shuffling (Task 4.11)

Two leaks found in the arena v10 (safe_v4) replays by the v7-design workflow (task 4.11):

1. **Queen grabs into hidden defenders.** After our queen captured a lesser piece, the queen was
   taken on the next ply in 31 of 92 cases (strong teams: 107 of 864). Games with an untraded
   queen loss scored 28% (n=39) vs 57% (n=43). The belief usually knew: replayed at our 92 queen
   captures, safe_v6's belief gave p(defended) >= 0.3 at 26 of the 31 losing grabs and at 5 of the
   55 good ones. The rule score adds the captured value and subtracts the MEAN loss over the
   sampled boards, and PIMC compresses a queen loss with tanh, so a 50/50 grab looked playable.
   `queen_grab` adds, for a queen capture of a non-queen: -queen_grab x (share of the surviving
   sampled boards in which the opponent can then win our queen at once, `loss_on_square` > 0) x
   (9 - captured value). Boards where our king dies leave the share (they are already counted
   by `king_risk`). With the arena belief budget, queen_grab 1 changed almost none of the 31
   losing grabs in replays; 2 changed more and cost nothing on the kept captures (review).
2. **Shuffling.** In quiet opening positions every PIMC value is 0 (material-only leaf, capture
   search), so the rule score decides, and its only positional term was `develop` +0.1 for ANY
   knight/bishop move off the home rank. Retreats cost nothing and rim squares paid the same as
   central ones: v10 made 5.35 retreats to the home rank and 5.10 rim-knight moves per 100
   opening moves (top teams 1.32 and 0.91), with cycles like Nh6-Ng8-Nh6. `back_rank` charges a
   quiet knight/bishop move back to our home rank; `rim_knight` charges a quiet knight move to
   the a/h file. On 38 replayed decisions: retreat/rim choices 18.4% -> 0%, no true-board harm.

| Flag | Default | Meaning |
|---|---:|---|
| `queen_grab` | 2.0 | weight of the queen-grab penalty (0 = off) |
| `back_rank` | 0.25 | penalty for a quiet N/B move back to our home rank (0 = off) |
| `rim_knight` | 0.15 | penalty for a quiet knight move to the a- or h-file (0 = off) |

All three at 0: plays exactly like safe_v6 (same moves, notes and RNG use; tested).
Arena ZIPs from now on are packed with `python3 tools/pack_bot.py bots/safe_v7 --set
pimc_belief_seconds=0.9` (only the ZIP's run.sh changes): local matches run the belief with 0.4 s
of local wall time, which is about 0.9 s on the ~2.2x slower arena CPU. The bot logs its key
weights once at startup on stderr (`[safe_v7] weights: ...`).

Changed from safe_v6: `bot.py` only (the three weights, `score_move`, the startup log line, the
log label). Tests: new `test_v7.py` (17 tests; 4 edge cases added after the Codex review: exact deltas, formula, dead worlds, no-belief path,
an arena position, 2,400 random score_move cases against safe_v6, self-play parity with safe_v6,
protocol); the flags-off parity patches in `test_v4.py`, `test_v5_weights.py` and `test_v6_fog.py`
also set the three new weights to 0. Mutation checks: 4 of 6 caught; the 2 missed ones are
equivalent (queen x queen costs 9 - 9 = 0; a knight or bishop cannot move along its home rank).

---

# safe_v6: safe_v5 + hidden checks in the PIMC search (Task 4.10)

The PIMC search plays each sampled world with full information. So when the opponent's reply
checks our king, the search lets us answer the check perfectly, even when the checking piece
stands on a square we cannot see. Real games are different. In our cached arena games we missed
29% of the hidden checks we could have escaped (visible checks: 0%), and our opponents missed
30% of ours. The six top teams' opponents missed 23-30% of the top teams' hidden checks, and the
top teams give about twice as many hidden checks as they receive. In arena v10 (safe_v4), 14 of
31 losses were a hidden check with an escape that we did not play.

`pimc.Search.fog_world_value` (used when `fog_checks=1`):
- A reply that checks our king, with every checking piece on a square we cannot see, is worth
  (1 - `fog_miss_us`) x (our best answer) + `fog_miss_us` x (loss).
- Our move that checks their king, with every checking piece on a square they cannot see, is
  worth (1 - `fog_miss_them`) x (their best reply) + `fog_miss_them` x (win).
- A position where the side to move can take the enemy king stays a plain win (no blend).
- "Cannot see" follows the arena observation exactly (`pimc.sees_piece`): an enemy piece is
  visible iff one of the viewer's pieces could capture it with a pseudo-legal move, en passant
  included. Tested against `referee.observation` on random positions.
- The alpha-beta bounds for a blended reply are transformed, so the values equal a search without
  pruning (tested on random positions). About 7% more nodes than safe_v5.

| Flag | Default | Meaning |
|---|---:|---|
| `fog_checks` | 1 | 0 = off: plays exactly like safe_v5 (same moves, notes and RNG use; tested) |
| `fog_miss_us` | 0.25 | share of hidden checks on our king that we miss (arena v10: 29%; v5 locally 14%) |
| `fog_miss_them` | 0.2 | share of our hidden checks the opponent misses (arena: 23-30%; top teams 7-33%) |

Changed from safe_v5: `pimc.py` (`sees_piece`, `hidden_check`, `fog_world_value`), `bot.py`
(the three weights), `test_v5_weights.py` and `test_v4.py` (the safe_v4 / v3 parity tests also set
`fog_checks=0`). New: `test_v6_fog.py` (12 tests; one added after the Codex review).

---

# safe_v5: safe_v4 + an opponent move model in the belief (Task 4.9)

Real opponents do not move at random: they like captures and attacks on our king. safe_v4's
belief counted every consistent opponent move once, so a hidden attack on our king looked
unlikely. safe_v5 gives every possible board (particle) a weight:

- After the opponent's move: child weight = parent weight x pi(move | parent). pi is a softmax
  over all pseudo-legal moves with cheap features, fitted on arena games (`opponent_model.py`,
  weights in `opponent_weights.py`, made by `tools/fit_opponent_model.py`). pi is computed only
  for parents with at least one consistent child.
- After our move, a child keeps its parent's weight. The same board reached in several ways adds
  the weights; a way that reaches the fifty-move limit would have ended the game and adds nothing.
- Parents are expanded heaviest first, so the 0.4 s belief deadline drops the least likely ones.
- More than `particles` (300) boards: systematic resampling into 300 slots, merged into distinct
  boards with weight count / 300. The reserve keeps the boards that were not chosen (heaviest
  first, with their own weights). Repaired or rebuilt boards get equal weights.
- PIMC: with unequal weights, `belief.sample_weighted(k)` gives k systematic draws in random
  order, each with weight 1/k: a board appears floor or ceil of k x its weight times (the same
  object each time). So when the search deadline stops the world loop early (about half of the
  decisions), the completed draws are still a fair sample of the belief, not only its heaviest
  boards (review fix; heaviest-first worlds had left out the unlikely opponent moves).
  `Search(reuse=True)` (set when the worlds repeat a board) risk-checks and searches a repeated
  board once per decision. King risk = share of the COMPLETED draws; value = mean over them (the
  10% worst-world part stays a plain minimum). The rule ranking's `belief.sample(k)` uses the same
  systematic draws (multinomial draws had added up to 3 points of noise to the rule scores). The
  repetition hint checks a repeated board once, with its summed weight. With equal weights all of
  this is the safe_v4 code and arithmetic.

| Flag | Default | Meaning |
|---|---:|---|
| `opp_model` | 1 | 0 = off, plays exactly like safe_v4 (same moves, same RNG use; tested). 1 = `opponent_weights.py`. 2 = `opponent_weights_v4.py` (a model of safe_v4's own moves, for a mechanism test only) |
| `opp_eps` | -1 | pi = (1 - eps) softmax + eps / N; below 0 means the `EPS` of the weights file |

Safety. The model is imported lazily when `bot.BeliefTracker` is built and tried once on the
start position; any import, weight or output error turns it off (one stderr line per process)
and the belief is safe_v4's. During a game, a model error (exception, NaN or negative
probability, missing move) switches the model off for the rest of the game (one stderr line);
an exception in `update_belief` also switches it off. An error in the weighted samplers
(`sample`, `sample_weighted`) sets equal weights, switches the model off (one stderr line) and
uses safe_v4's sampler; `choose_move` also calls `sample_weighted` inside its `try`, so a sampling
bug gives the rule move, never `main()`'s random fallback move. `belief_stratify` only acts while
all weights are equal. With `keep_reserve=1`, the merge after our move gives each particle its
exact share from before the resampling (`belief.shares`) and each reserve board its own share,
so every board counts once (review fix: the resampled weights had counted the reserve twice).

Changed from safe_v4: `belief.py`, `pimc.py`, `anytime.py`, `bot.py`, `repetition.py` (optional
weights in `Repetitions.probability`), `test_v4.py` (`V3_FLAGS` also sets `opp_model=0`). New:
`opponent_model.py`, `opponent_weights.py`, `opponent_weights_v4.py`, `test_opponent_model.py`
(Part A) and `test_v5_weights.py` (Part B: safe_v4 parity on replays and decisions, weights,
brute-force reference update, samplers, weighted PIMC, failures, deadline order).

```bash
(cd bots/safe_v5 && python3 -m unittest discover -p 'test_*.py')
```

Timing (2026-11-18, this workstation, load average about 2 from other jobs): `observe()` through
`bot.update_belief` at a 180 s clock on 20 local replays (`matches/*task48*`, one side each, 965
opponent-move updates). The real model costs 6.8 us per move, the stub 11 us.
Script: `logs/task49_scratch/measure_observe.py`.

| Soft cap | Model | Opponent-move update: mean / p95 / max | Deadline stops | Mean particles |
|---|---|---|---:|---:|
| 0.4 s | off (safe_v4) | 126 / 410 / 427 ms | 7.8% | 176 |
| 0.4 s | stub, 11 us/move | 146 / 414 / 436 ms | 11.9% | 181 |
| 0.4 s | real | 132 / 411 / 429 ms | 9.0% | 177 |
| 0.18 s | off (safe_v4) | 91 / 191 / 208 ms | 29.8% | 176 |
| 0.18 s | stub, 10 us/move | 94 / 191 / 204 ms | 32.2% | 176 |
| 0.18 s | real | 90 / 192 / 207 ms | 30.8% | 173 |

0.18 s of local work is about what 0.4 s buys on the 2.2x slower arena CPU. Updates after our own
move: mean 7-9 ms, max about 0.1 s in all runs. No belief failures; the model never switched off.

Integration check (2026-11-18, idle machine, load below 1): the same 20 replays and 965
opponent-move updates, trackers built by `bot.BeliefTracker` with `opp_model` 0 or 1 (the real
model: 4.7-4.8 us per move, 15-17% of the opponent-move update time). "Cut" = the soft deadline
stopped the expansion. Script: `logs/task49_scratch/integ/time_observe.py`.

| Limit | opp_model | Opponent-move update: mean / p50 / p95 / max | Cut | Mean particles | Depletions |
|---|---|---|---:|---:|---:|
| none | 0 | 102 / 35 / 334 / 784 ms | - | 187 | 61 |
| none | 1 | 115 / 57 / 396 / 585 ms | - | 174 | 44 |
| 0.4 s (bot) | 0 | 101 / 36 / 340 / 427 ms | 0.7% | 187 | 59 |
| 0.4 s (bot) | 1 | 116 / 54 / 403 / 430 ms | 4.2% | 174 | 47 |
| 0.18 s (arena-like) | 0 | 75 / 31 / 188 / 200 ms | 23.5% | 184 | 51 |
| 0.18 s (arena-like) | 1 | 86 / 62 / 190 / 207 ms | 26.7% | 178 | 46 |

The model adds about 13-15% to the mean update; no optimization was needed (limit: 50%).

---

# safe_v4 base (the text below is safe_v4's README)

A copy of safe_v3 with clock management, anytime PIMC and a small repetition
preference enabled. Queen/rook stratification, larger beliefs and positional
leaf evaluation are implemented but **OFF until measured**. This task supplies
code and smoke checks, not evidence of a playing-strength gain or upload advice.

Only `bots/safe_v4/` was edited. `referee.py`, `uniform_random.py`, `run.sh` and
the three old test files are copied unchanged. `run.sh` uses LF. The v3 search
stays in `pimc.py`; its only change is a four-line `eval_v2` hook in `material()`.
Wider search is isolated in `anytime.py`. Review fixes to v3 can be applied to
v4 without merging a rewritten search.

## Clock and complete rounds

The protocol header is `color base_seconds increment_seconds`; subsequent
numeric prompts give our remaining seconds, before the current turn's work is
charged. Both players get an observation after every ply. Arena processes can
receive two buffered observations when resumed. All bookkeeping, both belief
updates, ranking, risk checks, repetition prediction and search share the turn
target:

```
clamp((remaining - 25) / 100 + 0.75 * increment, 0.15, 5.0)
```

Below 30 seconds the target becomes 0.4 seconds. It also shrinks below half the
remaining clock for emergencies. At 180 + 2 the initial target is 3.05 seconds;
book moves and small searches can return sooner. The 100 moves are a **rolling
horizon**, not an estimate counting down toward a particular ending move.
`data/arena/index.json` contains 549 unique games: median 83 plies, p90 140,
p95 162, p99 209, max 375 (about 188 moves per side). A rolling horizon protects
against games beyond these quantiles. With full budget use and a 2 s increment,
the clock approaches 75 s; allowing 50 ms extra per turn leaves about 94 s after
150 moves. These are allocation simulations, not runtime guarantees.

The observation handler times from each arrival. It accumulates work on the
preceding observation and subtracts all elapsed time since the latest arrival
before choosing. It excludes an opponent's idle thinking gap in the local
runner. The belief's 0.18 s soft update target remains; clock management adds
an absolute ceiling to expansion and rescue so they cannot intentionally extend
the turn target. Small overshoots remain possible for one rule score, book or
fallback work, final bookkeeping, and OS scheduling.

Anytime mode samples up to 256 worlds, checks every legal move for king risk,
and starts value search on eight candidates (plus any possible king capture).
After two complete rounds, it can grow to 16 if at least 0.8 s and twice the
estimated catch-up cost remain. Extra candidates must first finish **all prior
worlds**. A failed expansion keeps the old completed results. Subsequent
incomplete rounds are discarded, just as in v3. Search stops at the clock
ceiling or when all sampled worlds finish; it does not pad easy turns with sleep.
At low clock it retains v3's eight/four-world caps and skips widening.

## Repetition

The exported observation tracker records every real observation, including
those replayed by the position benchmark. The key contains our pieces, visible
enemy pieces, side to move and our castling rights. A candidate is a third-repeat
hint only if its resulting knowledge key already occurred twice in at least
90% of its risk worlds. Partial prediction samples supply no hint.

A material lead of at least two pawns in the capture/promotion ledger **or** a
PIMC value of at least `tanh(2 / pimc_scale)` triggers a 0.18 penalty. A lead of
at most -2 or correspondingly negative search value gives a 0.06 draw bonus.
Otherwise the adjustment is zero. If estimates conflict, the ahead criterion
takes precedence. These adjustments are small compared with a pawn (1 rule
point). They enter only after the king-risk filter. The rule-only path also
uses the ledger preference when it has history and sampled worlds.

This is a knowledge-based hint, not proof of the arena's actual repetition:
unseen pieces, enemy castling rights and en passant can differ. It only detects
a repetition immediately after our candidate move, not one on a later reply.

## Optional experiments

`belief_stratify=1` covers distinct enemy queen configurations first, then rook
squares, then fills the remaining slots randomly. It applies to capping and
sampling. Rare queen/rook hypotheses survive when space permits. This changes
the sampling distribution and can overrepresent rare threats; it cannot invent
a queen square already absent from all surviving worlds.

`belief_more_particles=1` raises the live cap to 600 when the allocated turn
target is at least 2 s; otherwise it uses `particles`. In deterministic mode it
uses at least 600 from construction, so the existing benchmark can measure it.
The default remains 300. `belief_stratify` is also honored when that benchmark
constructs `bot.BeliefTracker` directly.

`eval_v2=1` adds small symmetric centralization terms, pawn advancement, a
back-rank/side preference for kings, and king exposure along lines into fog.
Exposure uses a cheap vision approximation (attacks and pawn pushes; no
castling/EP vision) for each side of each sampled leaf. Values remain in pawn
units before the existing tanh compression. Terminal FOW rules are unchanged.

## Flags and defaults

Every entry is in `bot.WEIGHTS` and accepts `--set NAME=VALUE`. The following
switches control new behavior:

| Flag | Default | Meaning |
|---|---:|---|
| `clock_manage` | 1 | Whole-turn allocation and belief rescue ceiling |
| `pimc_anytime` | 1 | Up to the larger world cap; optional candidate expansion |
| `avoid_repeat` | 1 | Small lead-dependent third-repeat preference |
| `belief_stratify` | 0 | Queen/rook coverage during capping and sampling |
| `belief_more_particles` | 0 | Raise belief cap when time permits |
| `eval_v2` | 0 | Positional leaf evaluation |
| `deterministic` | 0 | Unlimited clock, fixed `pimc_worlds` / `pimc_candidates` |

| New setting | Default | Meaning |
|---|---:|---|
| `time_reserve` | 25 | Seconds kept in reserve |
| `time_moves_left` | 100 | Rolling horizon, own moves |
| `time_increment_fraction` | 0.75 | Fraction of actual protocol increment |
| `time_min_move`, `time_max_move` | 0.15, 5.0 | Normal lower and upper target, seconds |
| `time_low_clock`, `time_fast_seconds` | 30, 0.4 | Low-clock threshold / target, seconds |
| `time_clock_fraction` | 0.5 | Emergency fraction of remaining clock |
| `pimc_max_worlds` | 256 | Anytime world cap |
| `pimc_max_candidates` | 16 | Expansion cap, also at most twice the starting shortlist |
| `pimc_expand_rounds` | 2 | Complete rounds before expansion attempt |
| `pimc_expand_seconds` | 0.8 | Minimum spare seconds before expansion |
| `belief_large_particles`, `belief_large_seconds` | 600, 2 | Larger cap / required turn target |
| `repeat_probability`, `repeat_lead` | 0.9, 2 | Required agreement / material lead in pawns |
| `repeat_penalty`, `repeat_bonus` | 0.18, 0.06 | Ahead penalty / behind bonus, rule points |
| `eval_pst` | 1 | Multiplier for positional and pawn-advancement terms |
| `eval_pawn_advance` | 0.04 | Pawn advancement per rank, pawn units |
| `eval_king_exposure` | 0.04 | Penalty per open ray into fog, pawn units |

All inherited v3 defaults are retained:

| Setting(s) | Default(s) | Meaning |
|---|---|---|
| `unsafe_king`, `king_risk`, `check` | -1000, 50, 1 | Certain king loss, sampled risk, attack reward |
| `fog_ray`, `fog_knight`, `fog_pawn_risk`, `king_fog` | -0.2, -0.1, 0, 0 | Supplemental fog safety |
| `castle`, `king_walk`, `develop`, `noise` | 0.5, -0.3, 0.1, 0.05 | Rule preferences / random tie noise |
| `particles`, `sample` | 300, 48 | Belief cap / rule sample (16 at low clock) |
| `keep_reserve`, `hidden_check`, `moved_risk`, `queen_guard` | 0, 0, 0, 0 | Inherited optional experiments |
| `pimc` | 1 | Search enabled; 0 selects rules |
| `pimc_candidates`, `pimc_worlds` | 8, 24 | Initial shortlist / fixed-mode worlds |
| `pimc_low_worlds`, `pimc_critical_worlds` | 8, 4 | World caps at low/critical clock |
| `pimc_low_clock`, `pimc_critical_clock` | 30, 10 | Inherited low/critical thresholds, seconds |
| `pimc_depth`, `pimc_scale`, `pimc_mean` | 4, 4, 0.9 | Capture depth / tanh scale / mean fraction |
| `pimc_risk`, `pimc_weight` | 0.02, 4 | Risk veto threshold / search score multiplier |
| `pimc_margin`, `pimc_choices` | 0.1, 3 | Near-tie margin / random choices (at most 3) |
| `pimc_seconds`, `pimc_clock_fraction` | 0.4, 0.025 | Legacy chooser caps with `clock_manage=0` |
| `pimc_turn_seconds` | 1.3 | Legacy turn cap with `clock_manage=0` |
| `pimc_belief_seconds` | 0.18 | Soft target for each belief update |

Restore v3's decision and belief behavior with:

```bash
bash bots/safe_v4/run.sh --set clock_manage=0 --set pimc_anytime=0 \
  --set avoid_repeat=0 --set belief_stratify=0 --set belief_more_particles=0 \
  --set eval_v2=0 --set deterministic=0
```

The old `pimc=0` rule path is preserved. Disable the v4 switches as well to
restore full v2 behavior, including belief timing and repetition preferences.

## Deterministic position benchmark

`--set deterministic=1` uses fixed worlds/candidates and no chooser clock.
Belief replay should use `observe(..., deadline=None)`, as the benchmark does.
For compatibility, lifting **all four** legacy time caps to at least 1e9 also
selects this mode automatically. This is exactly what Task 4.4's existing
`tools/bench_positions.py` does; no tool changes are required. Counterfactual
suggestions do not modify real-move repetition history.

```bash
python3 tools/bench_positions.py run bots/safe_v4 --tag task46_fixed
python3 tools/bench_positions.py run bots/safe_v4 --tag task46_stratify --set belief_stratify=1
```

Fixed mode still honors explicitly enabled repetition, stratification and
evaluation flags, while stopping after the requested worlds. Realtime bench
mode inherits the existing driver's external `pimc_turn_seconds=1.3` allowance;
set that to 5 when measuring the new clock manager. The arena protocol loop
uses the computed whole-turn target directly.

## Verification

```bash
export PATH=~/.venvs/fow/bin:$PATH
(cd bots/safe_v4 && nice -n 10 python3 -m unittest test_belief test_bot test_pimc test_v4)
```

The original 45 tests are retained. The additional tests cover allocation caps,
low clock, actual increment, a simulated 150-move game, bounded belief rescue,
fixed-mode compatibility with the existing bench, atomic candidate expansion,
third occurrence and signed preferences, ledger promotions, rare queen/rook
survival, evaluation signs and exact flags-off v3 moves, notes, belief states
and both RNG streams. Flags-off comparisons freeze time so both copies complete
the same worlds; normal wall-clock cutoffs are not reproducible under load.

Task 4.6 verification completed (2026-11-18): **64 tests passed in 32.509 s**.
The four authorized smoke games used the unchanged `tools/run_matches.py`,
`--games 4 --workers 1 --tag task46_smoke`, under `nice -n 10`, at 180 + 2.
Its output root was redirected inside this folder, with absolute bot paths,
to honor the task's file restriction. Other independent jobs were running.

- Result: **2 wins / 1 draw / 1 loss** in 435 s. Score 62.5%; the runner's
  very wide 95% interval is 15.6%–100%. This is a smoke check only.
- Safe_v4: **207 moves, pooled mean 1.941095 s, maximum 3.207504 s**.
  The mean of the four per-game means is 1.954072 s. No move exceeded 5 s.
- **Zero crashes, illegal moves, time forfeits, invalid stdout, referee warnings,
  search exceptions or belief exceptions on either side.** Protocol traces were
  complete and every output was `ready` or `move ...`.
- All 203 searched moves completed at least one value world; mean completed
  worlds was **99.57**, and 164 searched moves used 16 candidates. Four moves
  used the inherited opening book. Minimum ending clock was **172.9 s**.
- The draw was a threefold repetition. Repetition preference is deliberately
  small and knowledge-based; it does not eliminate all such draws.

Audit and source hashes: [test_smoke_summary.json](test_smoke_summary.json).
Raw replays and the match runner summary are in
`test_artifacts/matches/safe_v4_vs_safe_v2_task46_smoke/`, named
`test_game_0000.json` through `test_game_0003.json` and `test_summary.json`.
The generated files use `test_` prefixes so `tools/pack_bot.py` excludes them,
just as it excludes test source and the `test_results.txt` unit-test log.

## Pending review and evidence

Review fixes, position-benchmark screening and paired 200+ game testing remain
for Tasks 4.7/4.8. Time use and repetition preferences have not yet established
a 95% CI gain. PIMC still assumes perfect information per world, has shallow
quiet-move search, and cannot detect threats missing from its belief. Large
risk samples can also change which moves pass the safety filter. Longer search
and optional positional terms need idle-machine timing and strength checks.

Suggested AI_USAGE.md row (the parent file was not edited in this task):

| 2026-11-18 | Codex | Task 4.6: copied safe_v3 to safe_v4; implemented clock-based whole-turn budgets, anytime PIMC, repetition preference, optional queen/rook stratification and leaf evaluation; added compatibility/regression tests and four smoke games; no strength claim. |

## safe_v10 (task 4.14): repetition draws as an expected value

safe_v9 penalised a move that repeats a position for the third time only when the share of
sampled worlds that repeat was at least 50% (then 0.6 points). Before our move the enemy king is
often hidden, so the worlds put it on several squares and only some of them repeat: in A412 game
290 (queen and 5 pawns against a bare king) the third repetition had P = 0.33, so nothing fired,
and the rule score's +1 for a check won. In A412, 10 of v9's 12 threefold draws with a lead of 5 or
more were made by its own move.

New weights:
- `repeat_ev` (1): in the share P of worlds where the move repeats, the game is a draw (value 0)
  instead of the move's value v, so the combined score drops by repeat_ev x pimc_weight x P x v.
  No threshold on P, but only when clearly ahead (material lead >= 2 or search value >=
  tanh(2/4), as for v9's penalty) and v > 0; never a bonus when worse. Reason (Codex 414v): the
  keys see only our pieces and the visible enemy pieces. On all decisions of A411 + A412, a view
  that repeats after our move is a real (referee) repetition in 54-64% of cases when >= 5 ahead,
  34-48% when 2-4 ahead, 4-5% when even and 0-1% when behind. Without a search value the
  material lead stands in for v (tanh(lead / pimc_scale)). The move's aggregate value is used,
  not a per-world replacement (an approximation). 0 = safe_v9's threshold rule.
- `repeat_reply` (0.25): also count the worlds where the opponent can answer with the reply it
  played from the same position before, into a position (us to move) already seen twice, with
  this weight (the chance it plays that reply again x the chance the repetition is real; the
  reply rule is real in 7-50% of cases). The tracker now remembers which position followed which.

With `repeat_ev=0` the bot plays exactly like safe_v9 (test_v10.py: scripted repetition cycles
and self-play, move by move with the same notes and random states).

## safe_v11 (task 4.15): separate miss rates for hidden checks that capture

The search (pimc.py, fog_world_value) assumes a check from squares the defender cannot see is
missed with some probability. safe_v10 used one rate for our checks (fog_miss_them 0.2) and, for
checks on our king, fog_miss_us 0.25 for quiet and capturing checks alike. A capturing check is
rarely missed, because the defender sees its piece vanish:
- 6 strong arena teams (100 games each): their opponents missed 29-39% of their quiet hidden
  checks but only 4-8% of the capturing ones (scratchpad arena_checks.py).
- A412 (v9 vs v8): v8 missed 19% of v9's quiet hidden checks and 8% of the capturing ones; v9
  missed 26% and 5% of v8's.

New values: fog_miss_them 0.25 (quiet), fog_miss_them_capture 0.06 (new), fog_miss_us_capture
0.06 (fog_miss_us stays 0.25). With fog_miss_us_capture -1, fog_miss_them 0.2 and
fog_miss_them_capture -1 the bot plays exactly like safe_v10 (test_v11.py: brute-force search
values on random positions, safe_v10's search values, self-play move by move).
