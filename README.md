# Justin's Fog of War chess bots: the museum

This repo holds every version of the bot that Justin built for the Fog of War chess arena of MIT 6.7980 (team Fogbreakers). It starts with the first rule-based bot (2026-11-16) and ends with the last version (2026-12-09). Each version has its own folder.

- **Final arena bot:** [justin_v35](versions/justin_v35) (arena version v25). It went live on 2026-11-29 and played 1,376 games, more than any other version of the team. The later versions did not clearly beat it, so it was back in the arena at the end.
- **Team report:** [report/Fogbreakers_final_report.pdf](report/Fogbreakers_final_report.pdf), the final report of our team of five, exactly as it was submitted.
- **Home arena:** [arena/](arena) is a 1:1 working copy of the course arena: its web app and staff dashboard, its API, rules and rating, and its bot sandbox and runtime, with our bots as players. Clone this repo on a Linux computer, run two commands, and watch games or upload new bots from the web page. See [arena/README.md](arena/README.md).
- **Versions:** justin_v01 to justin_v42. Twelve of them played in the arena. Most of the others were careful experiments that did not pass their test rules, which we wrote down before each test.
- **v19:** it failed an offline check, and its folder was deleted during development. justin_v19 is rebuilt from the patch we kept.
- **v39:** it was planned but never built, because its first offline check failed. There is no justin_v39.
- **Languages:** Python 3. A C++ search core was added in v24, ONNX neural networks in v31, and the Stockfish 19 chess engine (C++, GPL v3) in v41.

## How the bot grew

1. **First bot (v1, 11/16).** The starter kit's random bot plus 8 scoring rules, such as king safety, fair trades and danger from the fog. It scored 80% against the course baseline. Arena v4.
2. **Belief (v2, 11/16).** A particle filter guesses where the hidden enemy pieces are, and each move is checked on 48 guessed boards. 93% against v1. Arena v5.
3. **Search (v3 to v13, 11/17 to 11/19).**
   - v3: PIMC search. On many guessed boards, try our move, the opponent's best reply and the captures that follow.
   - v4: thinking time based on the clock. About +141 Elo against v2. Arena v10.
   - v5 to v9: an opponent model learned from arena games, hidden checks, and rules for risky captures.
   - v12 and v13: the search runs in two worker processes, plus exact speed-ups. Arena v17.
4. **Many ideas, few wins (v14 to v30, 11/19 to 11/27).** We tested many ideas, most of them in 400-game matches and some only offline: repetition rules, a hidden-check bonus, 1000 particles, calibrated capture risk, loose pieces, passed pawns, deeper search, and vision and king-exposure terms. Most of them did not help. Three did:
   - v20: positional terms for quiet moves. Arena v18.
   - v23: a pawn-shield term. Arena v19.
   - v24 and v25: the search rewritten in C++. Arena v20.
5. **Learning from the champion (v31 to v35, 11/27 to 11/28).**
   - v31: a network that imitates Greek Gift, the arena's #1 team, gives move hints. About +92 Elo. Arena v22.
   - v33: the same network also predicts the opponent's moves inside the belief. Arena v23, 73% in 26 games.
   - v34 and v35: an opponent network retrained on the games of 30 teams. v35 became arena v25, our most-played version: 1,376 games, 629 wins, 183 draws and 564 losses.
6. **After v35 (v36 to v42, 11/29 to 12/9).** None of these clearly beat v35.
   - v36: an opening term from a value network learned from the champion's games. +2.4 points in 400 games, which is not significant, and 47.7% in 88 games against v35.
   - v37: information-set search. The opponent's replies follow what the opponent can see, and our next move follows what we would see. It failed its no-harm check twice and was dropped.
   - v38: a passed-pawn race term for pawns that the opponent cannot see. 49.7% in 352 games against v35.
   - v39 was never built.
   - v40: piece-square tables at the search leaves. The search became 2.5 times slower, so it stopped before any match.
   - v41: the Stockfish 19 engine scores each candidate move on the sampled boards. It beat v35 locally (57.7% in 136 games), but in the arena the two were about level. Arena v27.
   - v42: v41 with more thinking time, use of the idle clock and one opening-trap veto. 50.6% in 400 games against v41. Arena v28.

## Timeline

Arena version numbers (v4, v5, v10, ...) are shared by the whole team. The numbers that are missing belong to teammates' bots.

<!-- TIMELINE START -->
| Version | Date | Idea | Local test | Verdict / arena |
|---|---|---|---|---|
| [justin_v01](versions/justin_v01) | 2026-11-16 | Starter-kit random bot + 8 scoring rules: king safety, fair trades, fog danger | vs baseline.py, 200 games: 80.2% (75-86); vs random, 200 games: 97.5% (95-100) | first bot (missed the 90% goal vs baseline.py); uploaded as arena v4; arena: v4: 92 games, 17W 2D 73L = 19.6%, performance 1134 (995-1288) |
| [justin_v02](versions/justin_v02) | 2026-11-16 | v1 + particle-filter belief of hidden enemy pieces; moves checked on 48 guessed boards | vs v1, 200 games: 93.2% (90.0-96.5); vs baseline.py, 200 games: 99.0% (98-100) | new best; uploaded as arena v5; arena: v5: 106 games, 43W 9D 54L = 44.8%, performance 1408 (1293-1524) |
| [justin_v03](versions/justin_v03) | 2026-11-17 | v2 + PIMC search: on sampled boards try our move, best reply, captures | vs v2, 200 games: 55.5% (49.7-61.3) | not uploaded (gain unclear); base for v4 |
| [justin_v04](versions/justin_v04) | 2026-11-18 | v3 + clock-based thinking time, two search bug fixes, avoid repetition when ahead | vs v2, 200 games at 180+2: 69.2% (63.6-74.9), ~+141 Elo (+97..+190) | new best; uploaded as arena v10; arena: v10: 94 games, 40W 5D 49L = 45.2%, performance 1454 (1345-1563) |
| [justin_v05](versions/justin_v05) | 2026-11-18 | v4 + belief boards weighted by an opponent model learned from arena games | vs v4, 400 games (200 at 82+0.9, 200 at 180+2): 54.1% (49.9-58.3), ~+29 Elo (0..+58) | met its upload rule; ZIP ready but never uploaded |
| [justin_v06](versions/justin_v06) | 2026-11-18 | v5 + search knows checks from unseen squares are sometimes missed, by both sides | vs v5, 400 games: 52.0% (47.8-56.2), ~+14 Elo (-16..+44) | met its upload rule (score >= 50%); never uploaded |
| [justin_v07](versions/justin_v07) | 2026-11-18 | v6 + penalty for risky queen captures; stop knights shuffling and going to the edge | none (offline decision bench only: +0.0033, CI -0.0006..+0.0072) | building block for v8 (match A411 was switched to v8) |
| [justin_v08](versions/justin_v08) | 2026-11-19 | v7 + similar capture-risk penalty for rooks, knights and bishops | vs v6, 400 games: 54.2% (50.1-58.4), +30 Elo (+1..+59) | new best (CI above 50%); never uploaded |
| [justin_v09](versions/justin_v09) | 2026-11-19 | v8 + when no move looks safe, weigh risk against move value | vs v8, 400 games: 51.1% (46.9-55.3), +8 Elo (-21..+37) | met its upload rule ('no worse'); never uploaded |
| [justin_v10](versions/justin_v10) | 2026-11-19 | v9 + new repetition rule: draw penalty grows with the chance of repeating | vs v9, 400 games: 47.5% (43.5-51.5), -17 Elo (-46..+11) | not adopted (-17 Elo; design bug); v13 went back to v9's rule |
| [justin_v11](versions/justin_v11) | 2026-11-19 | v10 + separate miss rates for quiet and capturing hidden checks | none (no match of its own; tested only inside v13) | building block for v12 and v13 |
| [justin_v12](versions/justin_v12) | 2026-11-19 | v11 + guessed boards searched in two worker processes (both CPU cores) | none (no match of its own; tested only inside v13) | building block for v13 |
| [justin_v13](versions/justin_v13) | 2026-11-19 | v12 + exact speed-ups (same moves, faster); repetition rule back to v9's | vs v9, 400 games: 51.1% (47.2-55.1), +8 Elo (-20..+35); later vs v4, 400 games: 57.5% (53.3-61.7), +53 Elo (+23..+83) | new best; uploaded as arena v17; arena: v17: 64 games, 27W 7D 30L = 47.7%, performance 1494 (1386-1604) |
| [justin_v14](versions/justin_v14) | 2026-11-19 | v13 + fixed repetition penalty, based on our material lead | with more clock use, vs v13, 400 games: 49.6% (45.6-53.7), -3 Elo (-31..+25) | not adopted (-3 Elo, CI -31..+25) |
| [justin_v15](versions/justin_v15) | 2026-11-20 | v13 + search scores that depend on the current material lead (switch, off) | none (offline bench: 25 scoring settings, none better) | never used (switch left off, plays as v13) |
| [justin_v16](versions/justin_v16) | 2026-11-20 | v13 + bonus for moves that set up a hidden check next turn | vs v13, 400 games each: weight 0.5 51.8% (47.7-55.8), +12 Elo (-16..+40); weight 1.0 50.0% (46.0-54.0) | not adopted (mechanism checks failed; 800 games pooled 50.9%) |
| [justin_v17](versions/justin_v17) | 2026-11-21 | v16 + bonus for actually giving a hidden check | none (offline screen on 4124 arena positions: net effect negative for every weight) | not adopted (failed the offline screen; no match) |
| [justin_v18](versions/justin_v18) | 2026-11-22 | v13 with 1000 belief particles instead of 300 | vs v13, 400 games: 48.1% (44.1-52.1), -13 Elo (-41..+15) | not adopted (-13 Elo; slower belief took time from the search) |
| [justin_v19](versions/justin_v19) | 2026-11-25 | v13 + capture-risk penalty calibrated on arena data (grab_calib) | offline only: test set +0.0017 (CI -0.0002..+0.0036); extra check on 328 new arena games +0.0003 (CI -0.0016..+0.0022) | not adopted (failed the offline check); folder deleted, rebuilt here from the saved patch |
| [justin_v20](versions/justin_v20) | 2026-11-25 | v13 + position terms for quiet moves: piece-square tables, castling rights, no early queen/rook | vs v13, 400 games: 54.6% (50.7-58.5), ~+32 Elo | new best; uploaded as arena v18; arena: v18: 88 games, 36W 4D 48L = 43.2%, performance 1466 (1360-1570) |
| [justin_v21](versions/justin_v21) | 2026-11-25 | v20 + penalty for leaving our pieces undefended | vs v20, 400 games: 47.5% (43.8-51.2), ~-17 Elo (-44..+9) | not adopted (-17 Elo, CI -44..+9) |
| [justin_v22](versions/justin_v22) | 2026-11-26 | v21 (loose-piece term off) + passed-pawn bonuses in search and rules | none (stopped at a screen: 13.1% of key choices changed, 20% needed) | not adopted (stopped before a match) |
| [justin_v23](versions/justin_v23) | 2026-11-26 | v20 + penalty for pawn moves that weaken our king's pawn shield | vs v20, 400 games: 53.0% (49.2-56.8), ~+21 Elo (-6..+48) | adopted by rule (b) (score >= 50%, 58% fewer shield-breaking pawn moves); uploaded as arena v19; arena: v19: 14 games, 8W 1D 5L = 60.7%, performance 1549 (1290-1803) |
| [justin_v24](versions/justin_v24) | 2026-11-26 | v20 + search rewritten in C++ (much faster), looking two half-moves deeper | none (building block) | building block: the same change went onto v23 as v25 |
| [justin_v25](versions/justin_v25) | 2026-11-26 | v23 + the C++ search from v24 (faster, two half-moves deeper) | vs v23, 400 games: 54.6% (50.7-58.6), ~+32 Elo | new best; uploaded as arena v20; arena: v20: 114 games, 58W 7D 49L = 53.9%, performance 1530 (1437-1624) |
| [justin_v26](versions/justin_v26) | 2026-11-26 | v25 + when time is left, repeat the search one half-move deeper (max 4) | vs v25, 400 games: 48.1% (43.9-52.3), ~-13 Elo | not adopted (~-13 Elo) |
| [justin_v27](versions/justin_v27) | 2026-11-26 | v26 + extra depth only for the top 3 candidate moves | none (task skipped) | never tested (task 4.36 skipped after v26 failed) |
| [justin_v28](versions/justin_v28) | 2026-11-27 | v25 + penalty for moves that let the opponent give a hidden check | weight 1 vs v25, 400 games: 53.0% (49.0-57.0), ~+21 Elo (-7..+49) | not adopted (CI lower bound 49.0%, rule needs > 50%) |
| [justin_v29](versions/justin_v29) | 2026-11-27 | v28 + search rewards seeing more squares than the opponent | none (failed the offline no-harm check, -0.00103; no match) | not adopted (stopped at the offline check) |
| [justin_v30](versions/justin_v30) | 2026-11-27 | v29 + search penalty for hidden enemy pieces aiming at our king's area | with v28's term on, vs v25, 400 games: 49.5% (45.5-53.5), ~-3 Elo | not adopted (~-3 Elo) |
| [justin_v31](versions/justin_v31) | 2026-11-27 | v30 code (v28-v30 terms off) + move hints from a network copying the #1 team | vs v25, 400 games: 62.9% (59.0-66.8), ~+92 Elo (+63..+121) | new best (~+92 Elo); uploaded as arena v22; arena: v22: 64 games, 37W 3D 24L = 60.2%, performance 1599 (1458-1735) |
| [justin_v32](versions/justin_v32) | 2026-11-28 | v31 with version 2 of the champion network (more training data) | vs v31, 400 games: 51.6% (47.5-55.7), ~+11 Elo (-17..+40) | not adopted (gain not proven); base for v33 |
| [justin_v33](versions/justin_v33) | 2026-11-28 | v32 + the champion network also predicts opponent moves inside the belief | vs v25, 400 games: 69.0% (65.4-72.6); paired vs v31: +6.1 points (+0.8..+11.4) | new best; uploaded as arena v23; arena: v23: 26 games, 19W 0D 7L = 73.1%, performance 1720 (1484-1925) |
| [justin_v34](versions/justin_v34) | 2026-11-28 | v33 + opponent network: the champion network retrained on its opponents' moves | vs v25, 400 games: 70.6% (67.2-74.1); paired vs v33: +1.6 points (-3.1..+6.4) | met the 'no worse' rule; ZIP checked but never uploaded (v35 chosen) |
| [justin_v35](versions/justin_v35) | 2026-11-28 | v34 with a retrained opponent network (games of 30 teams we often meet added) | vs v25, 400 games: 71.1% (67.6-74.7); paired vs v34: +0.5 points (-4.1..+5.1) | chosen over v34 (better offline opponent prediction; strength gain not proven); uploaded as arena v25; arena: v25: 1,376 games, 629W 183D 564L = 52.4% (check of 2026-12-13, as in the team report); performance 1663 (1636-1689) over its first 1,238 games |
| [justin_v36](versions/justin_v36) | 2026-11-29 | v35 + an opening term from a value network learned from the champion's games (weight 0.5) | vs v25, 400 games: 73.5% (v35: 71.1%); paired vs v35: +2.4 points (-2.5..+7.2); SPRT vs v35: 88 games, 20W 44D 24L = 47.7% | not adopted (gain not proven; the SPRT against v35 rejected it) |
| [justin_v37](versions/justin_v37) | 2026-11-30 | v35 + information-set search: the opponent's replies follow what the opponent can see, and our second move follows what we would see (switch off by default) | offline no-harm check failed twice (bench -0.0017, lower bound -0.0031; the limit was -0.002) | dropped before any match (with the switch off it plays as v35) |
| [justin_v38](versions/justin_v38) | 2026-11-30 | v35 + passed-pawn race terms for pawns the opponent cannot see, and quiet promotions in the search | SPRT vs v35: 352 games, 77W 196D 79L = 49.7% (about -2 Elo) | rejected |
| [justin_v40](versions/justin_v40) | 2026-12-05 | v35 + piece-square tables at the search leaves | speed check failed: the search became 2.5 times slower (the limit was 1.5); boards finished per move 92% -> 76% | stopped before any match |
| [justin_v41](versions/justin_v41) | 2026-12-05 | v35 + the Stockfish 19 engine scores each candidate move on the sampled boards (depth 3, weight 2) | SPRT vs v35: accepted after 136 games, 46W 65D 25L = 57.7%; vs v25, 200 games: 74.0% (v35: 69.2% on the same games) | uploaded as arena v27; in the arena about level with v35 (same-period difference about +12 Elo, -59..+84); arena: v27: 224 games, 93W 32D 99L = 48.7%, performance 1645 (1586-1703) |
| [justin_v42](versions/justin_v42) | 2026-12-09 | v41 + more belief time (1.9 s), use of the idle clock, the engine on the likeliest boards first, one opening-trap veto | vs v41, 400 games at arena speed: 109W 187D 104L = 50.6% (about +4 Elo, -20..+29) | uploaded as arena v28; arena: v28: 26 games, 10W 2D 14L = 42.3%, performance 1667 (1486-1860) |
<!-- TIMELINE END -->

## What the folders contain
- **The code:** each folder is copied from our development repository, where the same version is called `safe_vNN`. That old name still appears inside the code and notes.
- **English only:** many comments and docstrings in our development code were in Chinese. Here they are translated into English, and the code itself is unchanged. For every translated Python file, `tools/museum.py check` confirms two things: the syntax tree is identical to the original once all strings are masked, and every string without Chinese text is unchanged.
- **run.sh:** for each version we packed for the arena, `run.sh` is the packed one, so it starts the bot with the arena settings. The development `run.sh` uses the default settings, where the newest features are off. All other files are the same as in the ZIP.
- **Tests:** `test_*.py` are the unit tests we ran in the development repository. Many of them compare a version with its parent folder, or read files that exist only there, so not all of them run here.
- **Stockfish (v41 and v42):** the `stockfish` folder holds the unchanged source of Stockfish 19 with its licence (`Copying.txt`, GPL v3) and `AUTHORS`. It also holds the engine's network file `nn-1a298aa575a0.nnue` (94 MiB), taken from the arena ZIP because it was too large for our development repository.
- **museum.json:** one record per version: the source folder and commit, the date, the idea, the test result, the verdict, the ZIP's SHA-256 and any files taken only from the ZIP.

## Run a version

```sh
cd versions/justin_v35
bash build.sh    # only versions with fowcore.cpp (v24 and later); v41 and v42 also build Stockfish (about 2 minutes)
python3 referee.py --trusted-local \
  --white 'bash run.sh' --black 'python3 uniform_random.py --seed 7' \
  --base-time 180 --increment 2 --output game.json
```

You need Python 3 with `chess==1.11.2`. From v31 on, you also need `numpy` and `onnxruntime`, and from v24 on `g++`. To upload a version, zip the folder's contents without `test_*.py`, `__pycache__`, `libfowcore.so` and the built `stockfish/*.bin` files.

## Add a new version

```sh
python3 tools/museum.py add --dev ~/FogOfWar --num 43 --date 2026-12-20T12:00:00-05:00 \
  --idea "v42 + ..." --test "..." --verdict "..." [--zip ~/FogOfWar/bots/safe_v43.zip [--zip-extra]]
python3 tools/museum.py check --dev ~/FogOfWar
```

`add` copies the committed folder and translates its Chinese comments with a line table that is kept outside this repo. Then it updates `museum.json` and this README's timeline, and makes one commit. `--zip-extra` also copies files that exist only in the ZIP, and `set` changes a record later. `check` confirms that every folder still matches its source.
