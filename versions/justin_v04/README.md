# safe_v4: Task 4.6 arena candidate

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
