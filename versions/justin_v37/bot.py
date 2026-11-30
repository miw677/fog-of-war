#!/usr/bin/env python3
"""safe_v37: safe_v35 + ISX3-min (task 4.54, plan logs/task454_plan.md). isx=1: right after the PIMC search, the
top isx_moves eligible moves are valued again with what each side can see at plies 2-3 (isx.py: the calibrated
reply model at ply 2, our second move per information set (a, O_a, O_r) at ply 3; the workers do the per-world
work, messages 'init_isx' / 'isx'), and V = isx_lambda V_isx + (1 - isx_lambda) V_PIMC on those moves. isx=0
(the default) plays exactly as safe_v35 and loads nothing new. fowcore.cpp: fow_view, fow_balance and the fixed
decision-root reference (parameters 20-21).

safe_v35: safe_v34 + version 2 of the opponent network (task 4.49 amendment 2, plan logs/task449_plan.md).
opp_policy.onnx is replaced by the export of pop_v2: still version 2 of the champion network, fine-tuned on the pop_v1 data plus the arena games of 30 teams (the moves of each
side, except those of Greek Gift). The code is exactly the same as safe_v34; only the version text was changed.

safe_v34: safe_v33 + an opponent network made for guessing the moves of arena players (task 4.49, plan logs/task449_plan.md).
With opp_net=1 (set in matches and in the upload ZIP), the opponent model of the belief uses opp_policy.onnx: version 2 of the champion network, fine-tuned on the moves of the opponents of Greek Gift (the arena
teams); the input is exactly the same as in safe_v33 (opp_clone.planes); with opp_net=0 (default) it uses policy.onnx, the same as safe_v33
in every way. The mix ratio and eps are still set by opp_clone_mix / opp_clone_eps. Not one character of opp_clone.py or clone_prior.py was changed.

safe_v33: safe_v32 + "the champion network guesses the opponent moves" in the belief (task 4.48, plan logs/task448_plan.md).
When the opponent makes a move we cannot see, the belief gives each possible move a probability. Before, it used only the linear model (opponent_weights.py,
opp_model=1, still the default); opp_model=3 (set in matches and in the upload ZIP) mixes it half and half with the champion network: the network reads "what the opponent can see on this possible
board" (opp_clone.py). Offline, on our arena games, it guesses opponent moves 0.237 nats/move better than the linear model (task 4.47).
On a network error it falls back to the linear model for that game (logged once to stderr). safe_v32 = safe_v31 with only the champion network switched to version 2 (policy.onnx).

safe_v31: safe_v30 + "advice from the champion network" (task 4.43, plan logs/task443_plan.md).
The champion network (the policy network of bots/cc_v1: trained by imitation on the public replays of Greek Gift, number one in the arena) reads what we have seen so far
(cc_core.Memory) and scores each move; clone_prior.Advisor turns the scores into log probabilities over our own candidate moves.
In choose_move, after the rule score (and the P_TH term), each candidate gets prior_weight x max(log p, prior_floor) added, so moves the champion
likes get into the shortlist of the PIMC search; the king risk filter and the search are unchanged. prior_weight defaults to 0 (exactly the same as safe_v30,
the model is not even loaded). After any network error, it is not used again in that game (logged once to stderr), and the bot plays as safe_v30.

safe_v30: safe_v29 + the "king aimed at by hidden pieces" term kd_qr / kd_minor at the search leaves (task 4.40).
When the search on each possible board reaches a leaf, it also subtracts: kd_qr x (the number of enemy queens and rooks that attack the 9 squares around our king and that we
cannot see) + kd_minor x (the number of enemy bishops and knights under the same conditions). "Cannot see" = no piece of ours attacks the square it stands on (the view
rules of the referee). Only our own king counts (the side at the search root), as the change since the root. Both C++ (fowcore.kd_exposure) and Python
(pimc.kd_exposure) have it, and the values are exactly the same. Default 0 (exactly the same as safe_v29).
Why: in the arena, a king capture is almost always preceded by "hidden pieces aiming at the king"; once aimed at, we lose the king 2-6 times as often as the strong teams.

safe_v29: safe_v28 + the "view" term leaf_vis at the search leaves (task 4.39).
When the search on each possible board reaches its end (a leaf), it used to look only at the material change; now it also adds leaf_vis x the change in (squares the side to move can see
- squares the other side can see). Seen squares are counted by view_count in fowcore.cpp: same rules as the view of the referee,
but squares seen by the king do not count (else the search would like to send the king to open squares), en passant does not count, and squares where its own pieces stand do not count.
Both the C++ search and the Python search (pimc.view_count) have it, and the values are exactly the same.
leaf_vis defaults to 0 (exactly the same as safe_v28); A439 uses --set leaf_vis=0.05 (0.05 pawns per square).
Why: leaves look only at material, so the search does not reward activity and information; in the arena, at equal material, the side that sees more wins more (a correlation, not necessarily cause and effect).

safe_v28: safe_v25 + the "hidden check exposure" term P_TH (task 4.37).
For each legal move, look at every possible board of the belief (by weight): after the move, does the opponent have a "non-capturing" move that, from a square we cannot see,
gives check (fow_th in fowcore.cpp, same rules as the view of the referee)? The weight share of the boards where it does is called P_TH; the rule score subtracts
th_weight x P_TH, so the few moves that avoid this exposure (blocking, staying on guard, lighting up the checking square, moving the king to a safe square) can get into the shortlist.
Boards where the king can be captured right after the move are not counted (that is the job of the risk filter). th_weight defaults to 0 (the same as safe_v25);
first it is checked on arena positions (decision bench), then A437 is played with --set th_weight=... as planned.
Why: in arena v17-20, after 7.4% of our moves the opponent had such a "quiet hidden check"; after it, the risk of losing the king is 30 times as high,
and 71% of king losses went through it. The log line now also shows pth=<P_TH of the chosen move> pth_min=<smallest value> (when th_weight > 0).

safe_v25: safe_v23 + a search written in C++ (task 4.34), with exactly the same changes as safe_v24 (safe_v20 + C++ search).
The search on each possible board (our move -> best reply of the opponent -> capture extension) is now done in fowcore.cpp (fastsearch.py calls it via
ctypes; build.sh compiles it into libfowcore.so). With cpp_extra = 0, every value is exactly the same as in the Python search, just
tens of times faster; with cpp_extra = k, it searches k more plies of "all moves" after the opponent reply and only then does the capture extension. With cpp_search = 0, or when
the library did not build or fails to load, it uses the old Python search, exactly the same as safe_v23.

safe_v23: safe_v20 + "protect the pawns in front of the king" (task 4.33). Again only one rule is added, to the rule score (position_term); the search is unchanged.
Of the 17 games arena v18 lost, in 14 the king was captured by a queen or rook we could not see. The replays show: once the pawns in front of the king are broken up, in the next 10 plies
the chance of a check by a piece we cannot see is 12 times as high as with intact pawns (still 4–8 times in the same game phase with the enemy queen still on the board). New rule pos_shield: in front of the king,
on three files (king on its own rank 1–2 and on files a–c or f–h): for each file, look at our most forward pawn: on our own rank 2 it counts 1.0, rank 3 0.6, rank 4
0.3, and the sum is called shelter; while the king is still on its home square and can still castle, count the side it can castle to (kingside times 0.5, queenside times 0.25). Each pawn move of ours
(push, capture, en passant, promotion) loses pos_shield times the amount by which it lowers shelter; if shelter rises, it gains. Moves of other pieces are not affected.
When pos_shield is 0, it is exactly the same as safe_v20.

safe_v20: safe_v13 + a "position score" for quiet moves (task 4.30). Only one rule was added, to the rule score (score_move); the search is unchanged.
Before, with no capture, the search counted only material and all quiet moves scored almost the same, so the bot often moved its rooks and queen back and forth, did not push the center pawns, and gave up castling for nothing
(of the quiet opening moves of local safe_v13, rook 19% and queen 14%; strong teams 7% and 9%). New rules:
  - pos_pst: quiet moves (castling included) gain or lose points by the change in the piece-square table (the Simplified Evaluation Function by Michniewski);
  - pos_rights: a normal king or rook move loses this much for each side of castling rights it gives up;
  - pos_queen / pos_rook: before we have made pos_early moves, a quiet queen / rook move loses this much, respectively.
When all these weights are 0, it is exactly the same as safe_v13.

safe_v13: safe_v12 + three speed-ups that "leave the results exactly the same" (task 4.16b). All results (search values, node counts, belief particles,
moves) are identical one by one to safe_v12 (test_v13.py), only faster, so it can compute more in the same time:
  - pimc.Search.has_move: for "is there any move", the search finds only the first move, instead of generating and sorting all moves;
  - pimc.Search.sorted_captures: captures are generated directly from the bitboards (same order and sort keys as python-chess);
  - belief.visible_mask: the visible squares are computed directly from the bitboards, instead of generating moves one by one.
Measured (no time limit, same positions): search about 1.4 times as fast, belief update about 1.3 times as fast.
Also repeat_ev is set back to 0 (safe_v9's repetition rule): the search value that safe_v10's new rule gets is the "material change" (rel_eval),
about 0 for quiet moves, so even far ahead it subtracts almost nothing (A414 game 8: 11 points ahead, repetition probability 0.79, only 0.026 subtracted;
v9's rule subtracts 0.6). The corrected rule will be tested separately later.

safe_v12: safe_v11 + two worker processes search the possible boards in parallel (task 4.16).
The arena gives each game 2 physical cores, and the opponent is paused on our turn (resource table in starter_kit/README.md), but safe_v11 uses only
1 core. A413: half the compute loses about 50 Elo. Searching the possible boards takes about 60% of the time of a move, and the possible boards
are independent of each other, so before the game we fork the worker processes (as many as workers, default 2), and each move hands them different possible boards to compute
(workers.py). Only the samples "finished in an unbroken run from the start" count, and the formula is the same as safe_v11. The worker processes stop
by themselves when time is up, and the main process moves only after all of them have answered, so they never use the opponent's time. If a worker process fails, the remaining moves of this game
fall back to single-core search. With workers=0 it is exactly the same as safe_v11.

safe_v11: safe_v10 + the probability that "an unseen check is missed" is split into "quiet / capture" (task 4.15).
Arena (6 strong teams, 100 games each): opponents miss 29%–39% of quiet unseen checks, but only 4%–8% of capturing ones (on a capture the opponent can see
its own piece is gone); local A412: v8 missed 19% of v9's quiet checks and 8% of the capturing ones, v9 missed 26% / 5% of v8's.
v10 uses fog_miss_them = 0.2 for both kinds, and fog_miss_us = 0.25 for the capturing checks we receive. New values:
fog_miss_them 0.25 (quiet), fog_miss_them_capture 0.06, fog_miss_us_capture 0.06 (fog_miss_us stays 0.25).
With fog_miss_them_capture=-1, fog_miss_us_capture=-1, fog_miss_them=0.2 it is exactly the same as safe_v10.

safe_v10: safe_v9 + handles repeated positions by expected value (task 4.14). safe_v9 subtracts 0.6 points only when "repetition probability ≥ 50%";
but when we cannot see the enemy king before moving, the possible boards put the king on several squares, the computed probability is often below 50%, so when far ahead
the bot still plays into the third repetition (A412: of v9's 12 threefold-repetition draws with a lead of 5 or more points, in 10 it made the repetition itself).
New method: the possible boards that repeat count as a draw (value 0); the combined score drops by repeat_ev × pimc_weight × probability × value,
with no threshold; used only when clearly ahead (same condition as v9's penalty: material lead ≥ 2 or search value ≥ tanh(2/4)), no bonus when behind:
we only see our own pieces and the visible enemy pieces; "the seen position repeats" is a real repetition about half the time when ahead ≥ 2, while when level or behind
only 0%–5% are real (A411, A412 replays; Codex 414v). With repeat_reply > 0 it also counts "the opponent uses its last reply to go back to
a position that has already appeared twice" (this is less accurate, so its weight is small). With repeat_ev=0 it is exactly the same as safe_v9.

safe_v9: safe_v8 + a new way to choose when there is "no safe move" (task 4.12). When the belief thinks every move is risky (> pimc_risk),
safe_v8 looks only at the few moves with the lowest risk; about half of v8's lost games start from such positions (missed checks, the king walking into unseen attacks).
New switches (all in WEIGHTS; by default only nosafe_soft=40 is on, the rest off; with all off it is exactly the same as safe_v8):
  check_world_weight  when computing risk, possible boards where "our king is attacked right now" are weighted by this factor (1 = off)
  nosafe_wide         with no safe move, any move with risk at most "lowest risk + this number" may be chosen (< 0 = off)
  nosafe_soft         with no safe move, all moves may be chosen, picked by combined score − this number × risk (0 = off)
  nosafe_kingpen      with no safe move, add this number to the risk of king moves that do not capture (0 = off)

safe_v8: safe_v7 + rook, knight and bishop captures also check the risk (grab_rook, grab_minor, the same formula as queen_grab:
weight × share of possible boards where this piece is won after the capture × (value of this piece − value of the captured piece), only applied when the former is worth more),
and "missed checks" are counted separately by whether the opponent's check is a capture (fog_miss_us_capture: when the opponent captures our piece and gives check at the same time,
we can see the piece is gone and almost never miss it; in the arena we missed 42% of the quiet unseen checks and 2% of the capturing ones).
With the new weights at grab_rook=0, grab_minor=0, fog_miss_us_capture=-1 it is exactly the same as safe_v7.

safe_v7: safe_v6 + two rules (task 4.11, flaws found in arena replays).
  - queen_grab: when the queen captures a piece cheaper than a queen, a penalty based on the share of possible boards where "after the capture the opponent wins the queen":
    queen_grab × share × (9 − value of the captured piece). Arena v10 lost the queen right after a queen capture 31/92 times (strong teams 12%),
    and in most cases the belief already thought at that moment that the square was protected (when the belief said 0.1–0.5, the queen was really lost 7/12 times).
  - back_rank / rim_knight: penalty for quietly moving a knight or bishop back to the back rank, or a knight to the a/h file. Before, "develop" gave a bonus every time a piece left
    the back rank and no penalty for going back, so the knight jumped back and forth (Nh6-Ng8-Nh6).
With all three weights at 0 it is exactly the same as safe_v6.

safe_v6: safe_v5 + the search knows that "unseen checks" are often missed (fog_checks). In each possible board PIMC
"sees everything", so it always thinks it can surely escape when in check. In real games, of the checks from unseen squares, we miss about 29%,
the opponent about 25%. So such a check by the opponent counts as a loss with probability fog_miss_us, and such a check by us with probability fog_miss_them
counts as a win. With fog_checks=0 it is exactly the same as safe_v5.

safe_v5: safe_v4 + a model of the opponent's moves (opponent model). Each possible board in the belief has a weight:
after the opponent moves, weight of the child board = weight of the parent board × probability the model gives this move (real opponents like to capture and to attack the king).
PIMC's king risk and averages are computed with the weights. With opp_model=0 it is exactly the same as safe_v4.

safe_v4: safe_v3 + clock management, repetition avoidance, belief diversity and leaf evaluation (each can be turned off).

v1 only looks at what it sees now; for it, unseen pieces "do not exist". v2 keeps in mind a set of "possible true boards",
and on every move it takes a part of them to check:
  - King risk: after the move, in what fraction of the possible boards our king can be captured (pieces hidden in the fog count too).
    Captured in all possible boards → rejected at once; captured in some → points taken off by probability.
  - Losing material: on the possible boards, how much the opponent wins from us on average (hidden defenders and attackers in the fog both count).
  - Check: in what fraction of the possible boards we can attack the enemy king.
The other rules (captures, promotion, castling, development, opening book, and v1's "king exposed to the fog") are the same as in v1.
If belief tracking has a problem (an error, or not a single particle left), this move falls back fully to the v1 method
(including v1's fog rules and weights), so we never crash or give away pieces because of it; the next view rebuilds the belief.

The protocol allows only "ready" and "move xxxx" on stdout, so all other output goes to stderr.
"""
import argparse
import importlib
import math
import os
import random
import sys
import time
import traceback

import chess

from belief import BeliefTracker as BaseBeliefTracker, visible_mask
from pimc import Search, SearchExpired, equal_weights, repeated, world_pairs
from uniform_random import OBSERVATION_CHARACTERS, ObservationTracker as BaseObservationTracker, candidates
import anytime
import fastsearch
import workers
from repetition import Repetitions, adjustment, ev_adjustment, ledger_lead
from time_manager import deterministic, move_budget
import pst
import clone_prior
import opp_clone
from referee import FowBoard

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
          chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

# Scoring weights and belief settings. To change the bot's "personality", edit here, or change them temporarily with --set name=value.
WEIGHTS = {
    'unsafe_king': -1000.0,  # the king will surely be captured (in all possible boards): same as giving away the king
    'king_risk': 50.0,       # probability that the king is captured × this number, subtracted from the score (10% risk costs 5 points)
    'check': 1.0,            # probability that we can attack the enemy king × this number
    'fog_ray': -0.2,         # v1's "king exposed to the fog" rule (with the belief, its weight is halved)
    'fog_knight': -0.1,
    'fog_pawn_risk': 0.0,    # v1's "there may be a pawn in the fog" rule: the belief already covers it, so it is off by default
    'king_fog': 0.0,
    'castle': 0.5,           # castling
    'king_walk': -0.3,       # ordinary king move
    'develop': 0.1,          # a knight or bishop leaves the back rank (given every time it leaves, not only the first time)
    # safe_v7 (all three 0 = safe_v6). Quiet moves that the search scores alike were picked at
    # random, retreats and rim knights included (develop paid every exit, nothing for going back).
    'back_rank': 0.25,       # quiet knight/bishop move back to our home rank from another rank
    'rim_knight': 0.15,      # quiet knight move to the a- or h-file
    # A queen capture of a lesser piece costs queen_grab x (share of the sampled worlds where the
    # queen can then be won) x (9 - captured value). The belief rates hidden defenders too low.
    # 2, not 1: at the arena belief budget, 1 changed almost no losing grab (task 4.11 review).
    'queen_grab': 2.0,
    # safe_v8 (0 = safe_v7): the same penalty for rook / knight and bishop captures of cheaper
    # pieces: weight x hung share x (value of our piece - value of the captured piece).
    # Decision bench (82 v10 arena games, 941 decisions, 11/19): rook 2 + minor 1 vs off:
    # true-board value +0.0057 - +0.0033 (v7 alone) ; P(piece hangs) 0.128 -> 0.115.
    'grab_rook': 2.0,
    'grab_minor': 1.0,
    # safe_v20 (task 4.30; all 0 = safe_v13): quiet moves get pos_pst x the piece-square-table
    # change (pst.py); a non-castling king or rook move loses pos_rights per castling side it
    # gives up; quiet queen / rook moves lose pos_queen / pos_rook before own move pos_early.
    'pos_pst': 0.5,
    'pos_rights': 0.3,
    'pos_queen': 0.15,
    'pos_rook': 0.1,
    'pos_early': 15,
    # safe_v23 (task 4.33; pos_shield 0 = safe_v20): each pawn move of ours changes shelter(), the
    # pawns in front of our castled king (or of a castling side while the king is at home); a drop
    # costs pos_shield x the drop, a rise gains the same. Other moves get nothing.
    'pos_shield': 0.3,
    'shield_prospect_k': 0.5,   # zone weight of files f-h while the king is at home (right set)
    'shield_prospect_q': 0.25,  # the same for files a-c
    'noise': 0.05,           # random noise, used to pick at random between moves that are about equal
    'particles': 300,        # maximum number of possible boards kept in the belief
    'sample': 48,            # each time we decide, how many possible boards we use to check each move
    # The three below are switches for A/B tests, off (0) by default. Example: --set keep_reserve=1
    'keep_reserve': 0,       # 1: after our move, the reserve particles are updated too (a fuller belief, but it takes a bit more time)
    'hidden_check': 0,       # 1: reward only "checks the opponent cannot see" (a check they can see is almost always parried)
    'moved_risk': 0.0,       # average loss of the moved piece over the worst 20% of possible boards × this number
    'queen_guard': 0.0,      # a living enemy queen may attack the king along a straight line from the fog: count at most 3 squares
    'pimc': 1,              # 0: rule chooser; also disable v4 switches for exact v2
    'pimc_candidates': 8,
    'pimc_worlds': 24,
    'pimc_low_worlds': 8,
    'pimc_critical_worlds': 4,
    'pimc_low_clock': 30.0,
    'pimc_critical_clock': 10.0,
    'pimc_depth': 4,         # capture plies AFTER the opponent's full reply
    'pimc_scale': 4.0,       # tanh(material / scale)
    'pimc_mean': 0.9,        # remaining 0.1 goes to the worst world
    'pimc_risk': 0.02,
    'pimc_weight': 4.0,      # near equal material, one extra pawn ~= one rule point
    'pimc_margin': 0.1,
    'pimc_choices': 3,       # clamped to at most 3
    'pimc_seconds': 0.4,     # total choose_move budget, including rule ranking
    'pimc_clock_fraction': 0.025,
    'pimc_turn_seconds': 1.3,  # deduct observation/belief time before choosing
    # Soft limit (wall seconds) for one belief update; the tracker keeps its rescue logic.
    # 0.4, not 0.18: the arena CPU is ~2.2x slower, so 0.4 s there is about 0.18 s of local
    # work. Arena-speed matches (82 s + 0.9 s): local 0.18 -> 66.2%, local 0.08 -> 62.3%.
    'pimc_belief_seconds': 0.4,
    # v4 switches: set the six behaviour switches below to 0 for exact v3.
    'clock_manage': 1,
    'pimc_anytime': 1,
    'avoid_repeat': 1,
    'belief_stratify': 0,
    'belief_more_particles': 0,
    'eval_v2': 0,
    'q_evasions': 2,         # search replies to checks (no stand pat) up to 2x per line; 0 = v3
    'rel_eval': 1,           # leaf value = 0.9*tanh(material change since root / scale); 0 = v3
    'rank_min_clock': 5.0,   # below this clock the rule ranking may stop early (v3: always)
    'deterministic': 0,      # fixed v3 worlds/candidates, unlimited wall time
    'time_reserve': 25.0,
    'time_moves_left': 100,  # rolling horizon, NOT a countdown to move 100
    'time_increment_fraction': 0.75,
    'time_min_move': 0.15,
    'time_max_move': 5.0,
    'time_low_clock': 30.0,
    'time_fast_seconds': 0.4,
    'time_clock_fraction': 0.5,
    'pimc_max_worlds': 256,
    'pimc_max_candidates': 16,
    'pimc_expand_rounds': 2,
    'pimc_expand_seconds': 0.8,  # minimum spare time before trying expansion
    'belief_large_particles': 600,
    'belief_large_seconds': 2.0,
    # 11/18: 0.9 / 0.18 / 0.06 never fired in practice (29 of 55 draws vs safe_v2 came while
    # we were >= 2 pawns ahead, 20 of them completed by our own move). Sampled worlds rarely
    # agree 90% on the visible key, and 0.18 points is below normal score gaps.
    'repeat_probability': 0.5,
    'repeat_lead': 2.0,
    'repeat_penalty': 0.6,
    'repeat_bonus': 0.2,
    'eval_pst': 1.0,
    'eval_pawn_advance': 0.04,
    'eval_king_exposure': 0.04,
    # safe_v5: learned opponent move model in the belief (task 4.9).
    # 0 = off (plays exactly like safe_v4); 1 = opponent_weights.py; 2 = opponent_weights_v4.py
    # (a model of safe_v4's own moves, only for a mechanism test).
    # safe_v33 (task 4.48): 3 = opponent_weights.py mixed with the champion clone (opp_clone.py):
    # p = opp_clone_mix x [(1 - opp_clone_eps) x p_clone + opp_clone_eps / N] + (1 - opp_clone_mix) x p_linear.
    # The default stays 1 (safe_v32 exactly); A448 and the ZIP's run.sh set opp_model=3.
    'opp_model': 1,
    'opp_eps': -1,           # mixture with the uniform model; < 0: the EPS of the weights file
    'opp_clone_mix': 0.5,    # safe_v33: the clone's share in opp_model=3 (task 4.47: 0.5)
    'opp_clone_eps': 0.01,   # safe_v33: the clone's own uniform mixture in opp_model=3 (task 4.47: 0.01)
    # safe_v34 (task 4.49): the network of opp_model=3: 0 = policy.onnx (the v2 clone, exactly safe_v33),
    # 1 = opp_policy.onnx (the clone fine-tuned on arena teams' moves). Matches and the ZIP set it.
    'opp_net': 0,
    # safe_v6: the PIMC search knows that checks from hidden squares are often missed
    # (pimc.Search.fog_world_value). 0 = off (plays exactly like safe_v5).
    'fog_checks': 1,
    'fog_miss_us': 0.25,     # share of hidden checks on our king that we miss (arena: 29%)
    # safe_v8: the rate for hidden checks that CAPTURE one of our pieces (we see it vanish).
    # -1 = use fog_miss_us for them too (= safe_v7). Arena v10+v5: quiet 38/90 missed, capturing 1/47.
    # safe_v11: 0.06 (A412: v9 missed 5/100 capturing hidden checks, v8 10/128; strong arena teams
    # 0-7%). -1 = fog_miss_us (safe_v10).
    'fog_miss_us_capture': 0.06,
    # safe_v11: quiet hidden checks; arena opponents of the 6 strong teams miss 29-39%, A412 v8
    # missed 19% of v9's, our older arena versions' opponents 37% (safe_v10: 0.2).
    'fog_miss_them': 0.25,   # share of our hidden QUIET checks the opponent misses
    # safe_v11: our hidden checks that capture: strong teams' opponents miss 4-8%, A412 8%.
    # -1 = fog_miss_them (safe_v10).
    'fog_miss_them_capture': 0.06,
    # safe_v9 (task 4.12): the "no safe move" regime. All off = safe_v8 (tested).
    'check_world_weight': 1.0,  # risk: worlds where our king is attacked NOW weigh this many times
    'nosafe_wide': -1.0,     # >= 0: no safe move -> moves within min risk + this are eligible
    # 40: decision bench 11/19 (safe_v8 belief, A411 + arena live10 + A410, 872 games): per game
    # true value +0.019 (+0.004, +0.034), king captures -0.007 (-0.022, +0.008); same sign on all 3.
    'nosafe_soft': 40.0,     # > 0: no safe move -> every move, combined score - this x risk
    'nosafe_kingpen': 0.0,   # > 0: no safe move -> quiet king moves count risk + this
    # safe_v12 (task 4.16): worker processes for the world search (the arena gives each game 2
    # physical cores and pauses the opponent on our turn). 0 = one core (safe_v11).
    'workers': 2,
    # safe_v10 (task 4.14): repetition as an expected value. In the worlds where the move repeats
    # a position for the third time, the game is a draw (value 0) instead of the move's value;
    # only when clearly ahead (see repetition.ev_adjustment), never a bonus when behind.
    # 0 = off (safe_v9's threshold rule: repeat_probability / repeat_penalty / repeat_bonus).
    # safe_v13 (task 4.16, amendment 2): 0 = safe_v9's threshold rule. With rel_eval=1 the PIMC value
    # this rule receives is the material CHANGE since the root (about 0 for a quiet move), so with 1
    # the penalty was about 0 even far ahead (A414 game 8: 11 ahead, P 0.79, penalty 0.026; v9's
    # rule: 0.6). A corrected rule (absolute outcome from the ledger lead) is a separate change.
    'repeat_ev': 0.0,        # combined score -= repeat_ev x pimc_weight x P(draw) x value
    # > 0: also count the worlds where the opponent can answer with the reply it played from the
    # same position before, into a position (us to move) seen twice, with this weight (the chance
    # it plays it again x the chance the view repetition is real: ~0.5 x 0.1-0.5 in A411/A412).
    'repeat_reply': 0.25,
    # safe_v25 (task 4.34, as safe_v24): the PIMC world search runs in C++ (fowcore.cpp via
    # fastsearch.py). 0 = the Python search (exactly safe_v23; also used if the library is missing).
    'cpp_search': 1,
    # Full-width plies after the opponent's reply, before the capture search. 0 = the same values
    # as the Python search.
    'cpp_extra': 2,
    # safe_v28 (task 4.37): rule score -= th_weight x P_TH (th_shares). 0 = the base version.
    'th_weight': 0.0,
    # safe_v29 (task 4.39): leaf value += leaf_vis x (squares seen by the side to move's pieces other
    # than the king - the same for the other side), pawns per square, in the world search.
    # 0 = the base version (safe_v28).
    'leaf_vis': 0.0,
    # safe_v30 (task 4.40): leaf value -= kd_qr x (enemy queens and rooks that attack our king zone
    # from squares we do not attack) + kd_minor x (the same for bishops and knights), pawns, our
    # king only, change since the root. 0 = the base version (safe_v29).
    'kd_qr': 0.0,
    'kd_minor': 0.0,
    # safe_v31 (task 4.43): rule score += prior_weight x max(log p, prior_floor), p = the champion
    # clone's probability of the move among our candidates (clone_prior.py). 0 = safe_v30 exactly
    # (the model is not even loaded). A443 uses 0.2 (one rule point is about one pawn).
    'prior_weight': 0.0,
    'prior_floor': -7.0,
    # --- WP2 ISX3 begin: weights ---
    # safe_v37 (task 4.54, plan logs/task454_plan.md): ISX3-min. isx 1: right after the PIMC search, the top
    # isx_moves eligible moves (A0, by the combined score) get V = isx_lambda x V_isx + (1 - isx_lambda) x V_PIMC
    # (isx.py: the isx_worlds heaviest distinct particles, his top replies up to isx_mass or isx_replies under
    # the calibrated reply model) when at least isx_min_worlds worlds are complete, and the move is chosen in A0
    # by the combined score and the near-tie rule. Only with the clock above isx_min_clock, >= 2 eligible moves
    # and >= isx.MIN_SECONDS (0.35 s) left. 0 = safe_v35 exactly (isx.py and the reply models are not loaded).
    'isx': 0,
    'isx_moves': 6,
    'isx_worlds': 32,
    'isx_min_worlds': 8,
    'isx_replies': 8,
    'isx_mass': 0.9,
    'isx_lambda': 0.5,
    'isx_min_clock': 60.0,
    # --- WP2 ISX3 end ---
}


class BeliefTracker(BaseBeliefTracker):
    """The benchmark constructs this exported class after applying WEIGHTS.
    safe_v5: it also builds the opponent move model from WEIGHTS (opp_model, opp_eps), unless
    the caller passes move_model itself."""
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('stratify', bool(WEIGHTS['belief_stratify']))
        if WEIGHTS['belief_more_particles'] and deterministic(WEIGHTS):
            kwargs['max_particles'] = max(int(kwargs.get('max_particles', WEIGHTS['particles'])),
                                          int(WEIGHTS['belief_large_particles']))
        if 'move_model' not in kwargs:
            kwargs['move_model'] = opponent_move_model()
        super().__init__(*args, **kwargs)

    def observe(self, view, deadline=None, hard_deadline=None):
        # safe_v33: the clone part of the opponent model needs the plies played before the move that
        # this view follows. observe() first adds 1 to self.ply, so that number is self.ply now.
        if isinstance(self.move_model, opp_clone.MixModel):
            self.move_model.ply = self.ply
        return super().observe(view, deadline, hard_deadline)


MODEL_SOURCES = {1: 'opponent_weights', 2: 'opponent_weights_v4', 3: 'opponent_weights'}
_model_warned = False


def opponent_move_model():
    """move_model(board) -> [(move, probability)] for the belief, or None (safe_v4 belief).

    The model is imported lazily and tried once on the start position. Any import, weight or
    output error gives None and one stderr line (once per process)."""
    global _model_warned
    try:
        mode = int(WEIGHTS['opp_model'])
        if not mode:
            return None
        if mode not in MODEL_SOURCES:
            raise ValueError(f'opp_model={mode} (use 0, 1, 2 or 3)')
        model = importlib.import_module('opponent_model')
        source = importlib.import_module(MODEL_SOURCES[mode])
        weights = dict(source.WEIGHTS)
        eps = float(source.EPS if WEIGHTS['opp_eps'] < 0 else WEIGHTS['opp_eps'])
        if not 0.0 <= eps <= 1.0:
            raise ValueError(f'eps={eps} is outside [0, 1]')

        def move_model(board):
            return model.move_probabilities(board, weights, eps)

        board = chess.Board()
        pairs = move_model(board)
        total = sum(probability for _, probability in pairs)
        if (len(pairs) != len(list(board.generate_pseudo_legal_moves()))
                or not all(0.0 <= probability < math.inf for _, probability in pairs)
                or not abs(total - 1.0) < 1e-6):
            raise ValueError(f'bad probabilities on the start position (sum {total!r})')
        if mode == 3:
            return clone_mix_model(move_model)
        return move_model
    except Exception as error:
        if not _model_warned:
            _model_warned = True
            log(f'opponent model off ({error!r}); belief as in safe_v4')
        return None


_clone_announced = False
_clone_warned = False
OPP_NET_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'opp_policy.onnx')
_opp_net = None
_opp_net_loaded = False


def opponent_network():
    """safe_v34: (ONNX policy or None, model file) for opp_model=3. opp_net=0: opp_clone.shared_policy()
    (policy.onnx, as safe_v33); opp_net=1: opp_policy.onnx in its own session (opp_clone.THREADS threads),
    made once per process after the worker pool has forked. Another opp_net value raises ValueError."""
    global _opp_net, _opp_net_loaded
    net = WEIGHTS['opp_net']
    if net == 0:
        return opp_clone.shared_policy(), str(clone_prior.model_path())
    if net != 1:
        raise ValueError(f'opp_net={net!r} (use 0 or 1)')
    if not _opp_net_loaded:
        _opp_net_loaded = True
        _opp_net = clone_prior.load_policy(OPP_NET_FILE, threads=opp_clone.THREADS)
    return _opp_net, OPP_NET_FILE


def clone_mix_model(linear):
    """safe_v33, opp_model=3: the linear move model mixed with the champion clone (opp_clone.MixModel),
    tried once on the start position like the linear model. If the network or the settings can't be
    used, the linear model alone (opp_model=1 behaviour) and one stderr line per process."""
    global _clone_announced, _clone_warned
    try:
        mix, eps = float(WEIGHTS['opp_clone_mix']), float(WEIGHTS['opp_clone_eps'])
        if not (0.0 <= mix <= 1.0 and 0.0 <= eps <= 1.0):
            raise ValueError(f'opp_clone_mix={mix}, opp_clone_eps={eps} (both must be in [0, 1])')
        policy, model_file = opponent_network()
        if policy is None:
            raise ValueError(f'no opponent network ({model_file})')
        mixed = opp_clone.MixModel(linear, policy, mix, eps)
        board = FowBoard()
        pairs = mixed(board)
        moves = set(board.generate_pseudo_legal_moves())
        total = sum(probability for _, probability in pairs)
        if (mixed.off or mixed.calls != 1 or len(pairs) != len(moves)
                or {move for move, _ in pairs} != moves
                or not all(0.0 <= probability < math.inf for _, probability in pairs)
                or not abs(total - 1.0) < 1e-6):
            raise ValueError(f'bad mixed probabilities on the start position (sum {total!r})')
        mixed.calls = 0
        if not _clone_announced:
            _clone_announced = True
            log(f'opponent model: linear + clone (mix {mix:g}, eps {eps:g}, {opp_clone.THREADS} threads, '
                f'model {model_file})')
        return mixed
    except Exception as error:
        if not _clone_warned:
            _clone_warned = True
            log(f'opponent network off ({error!r}); linear opponent model (opp_model=1)')
        return linear


class ObservationTracker(BaseObservationTracker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ply = -1
        self.repetitions = Repetitions(self.side) if WEIGHTS['avoid_repeat'] else None

    def observe(self, view):
        super().observe(view)
        self.ply += 1
        if self.repetitions is not None:
            self.repetitions.observe(view, self.ply % 2 == 0, self.rights)

# When no belief is available, the fog rules use v1's original weights (v1 relies on them to avoid pawns in the fog)
V1_FOG = {'fog_ray': -0.4, 'fog_knight': -0.2, 'fog_pawn_risk': 0.5, 'king_fog': -2.0}
MAX_BELIEF_FAILURES = 3      # once belief updates have failed this many times in a game (in total), the belief is not used for the rest of that game

OPENING_BOOK = {
    chess.WHITE: [('d2d4', 66), ('c2c4', 30)],
    chess.BLACK: [('b8c6', 33), ('c7c6', 25), ('e7e6', 21), ('g8f6', 16)],
}

LINES = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def log(message):
    print(f'[safe_v37] {message}', file=sys.stderr, flush=True)


POOL = None  # safe_v12: workers.Pool, made in main() (None: search on one core, as safe_v11)
ADVISOR = None  # safe_v31: clone_prior.Advisor for this game, made in main() (None: no prior)
# --- WP2 ISX3 begin: globals ---
ISX = None  # safe_v37: isx.Game of this game when isx=1 (made in main() by isx_ready; None: no ISX3)
# --- WP2 ISX3 end ---


def search_values(search, eligible, extras, widening, value_worlds, risks, risk_worlds):
    """safe_v12: the PIMC values on the worker pool, or with the safe_v11 code when there is no
    pool. A broken pool is closed and this decision continues on one core with the time left."""
    global POOL
    if POOL is not None:
        try:
            return workers.evaluate(POOL, search, eligible, extras if widening else [],
                                    value_worlds, risks, risk_worlds)
        except workers.PoolBroken as failure:
            log(f'worker pool failed ({failure}); one core for the rest of the game')
            POOL.close()
            POOL = None
    if widening:
        return anytime.evaluate(search, eligible, extras, value_worlds, risks, risk_worlds)
    return search.evaluate(eligible, value_worlds, risks, risk_worlds), eligible


# safe_v28 (task 4.37, Codex 437a): P_TH may use at most this share of a decision's time left
TH_TIME_SHARE = 0.2


def th_shares(belief, moves, deadline):
    """safe_v28 (task 4.37): P_TH of each move, the belief weight of the boards where the opponent
    then has a quiet hidden check (fastsearch.th_flags == 1) over the weight of the boards where
    the flag is 0 or 1 (boards where the move is not pseudo-legal or hangs our king at once are left
    out: the risk filter handles those). Every particle with its weight (belief.weighted_particles,
    as the exact risk pass). Returns None when the C++ search is not loaded or the deadline passes
    (the term is then skipped for this decision); a board fowcore rejects is skipped."""
    if not fastsearch.available():
        return None
    moves = list(moves)
    hit, total = [0.0] * len(moves), [0.0] * len(moves)
    # weighted_particles() shuffles with the belief RNG when the weights differ; keep that RNG
    # untouched, so the rest of the decision (its world draws) is the same with or without the term
    rng = getattr(belief, 'rng', None)
    state = rng.getstate() if rng is not None else None
    try:
        pairs = belief.weighted_particles()
    finally:
        if state is not None:
            rng.setstate(state)
    try:
        for world, weight in pairs:
            board = world if not world.move_stack else world.copy(stack=False)
            try:
                flags = fastsearch.th_flags(board, moves, deadline)
            except fastsearch.Unsupported:
                continue
            for i, flag in enumerate(flags):
                if flag in (0, 1):
                    total[i] += weight
                    if flag == 1:
                        hit[i] += weight
    except fastsearch.Expired:
        return None
    return {move: hit[i] / total[i] if total[i] > 0 else 0.0 for i, move in enumerate(moves)}


def repeat_probability(tracker, move, worlds, deadline=float('inf')):
    """worlds: boards, or (board, weight) pairs (safe_v5 PIMC worlds: a weighted share).
    A board object that appears several times (weighted draws) is checked once, with the
    summed weight; distinct boards (safe_v4's samples) are passed on unchanged."""
    history = getattr(tracker, 'repetitions', None)
    if not WEIGHTS['avoid_repeat'] or history is None:
        return 0.0
    pairs = world_pairs(worlds)
    if repeated(pairs):
        merged = {}
        for board, weight in pairs:
            _, total = merged.get(id(board), (board, 0.0))
            merged[id(board)] = (board, total + weight)
        pairs = list(merged.values())
    weights = None if equal_weights(pairs) else [weight for _, weight in pairs]
    boards = [board for board, _ in pairs]
    if WEIGHTS['repeat_ev'] > 0:  # safe_v10: no threshold, so count the opponent's repeat as well
        return history.draw_probability(move, boards, deadline, weights,
                                        reply=max(0.0, WEIGHTS['repeat_reply']))
    return history.probability(move, boards, deadline, weights)


def repeat_adjustment(probability, lead, value):
    """safe_v10: the expected-value rule when repeat_ev > 0, else safe_v9's threshold rule."""
    if WEIGHTS['repeat_ev'] > 0:
        return ev_adjustment(probability, lead, value, WEIGHTS)
    return adjustment(probability, lead, value, WEIGHTS)


def loss_on_square(board, square, side):
    """If the opponent captures our piece on square, roughly how many points we lose."""
    attackers = board.attackers(not side, square)
    if not attackers:
        return 0
    value = VALUES[board.piece_at(square).piece_type]
    if not board.attackers(side, square):
        return value
    capturers = [VALUES[board.piece_at(s).piece_type] for s in attackers
                 if board.piece_at(s).piece_type != chess.KING]
    if not capturers:
        return 0
    return max(0, value - min(capturers))


def worst_loss(board, side):
    """The most the opponent can win from us on its next move (judged by our most endangered piece)."""
    worst = 0
    for square, piece in board.piece_map().items():
        if piece.color == side and piece.piece_type != chess.KING:
            worst = max(worst, loss_on_square(board, square, side))
    return worst


def hidden_pawn_threat(view, square, side):
    """Could an enemy pawn that can capture on square be hiding in the fog? (v1's rule)"""
    file, rank = chess.square_file(square), chess.square_rank(square)
    pawn_rank = rank + (1 if side == chess.WHITE else -1)
    if not 1 <= pawn_rank <= 6:
        return False
    return any(0 <= f <= 7 and view[chess.square(f, pawn_rank)] == '?'
               for f in (file - 1, file + 1))


def fog_exposure(board, view, side):
    """How exposed the king is to the fog: (how many lines lead into the fog, how many fog squares a knight could jump in from). (v1's rule)"""
    king = board.king(side)
    rays = 0
    for df, dr in LINES:
        f, r = chess.square_file(king) + df, chess.square_rank(king) + dr
        while 0 <= f <= 7 and 0 <= r <= 7:
            square = chess.square(f, r)
            if board.piece_at(square) is not None:
                break
            if view[square] == '?':
                rays += 1
                break
            f, r = f + df, r + dr
    knights = sum(1 for square in chess.SquareSet(chess.BB_KNIGHT_ATTACKS[king])
                  if view[square] == '?' and board.piece_at(square) is None)
    return rays, knights


def queen_fog_squares(board, view, side):
    """Count the fog squares that can attack our king along lines with no known piece in the way, at most three."""
    king = board.king(side)
    if king is None:
        return 0
    count = 0
    for df, dr in LINES:
        f, r = chess.square_file(king) + df, chess.square_rank(king) + dr
        while 0 <= f <= 7 and 0 <= r <= 7:
            square = chess.square(f, r)
            if board.piece_at(square) is not None:
                break
            if view[square] == '?':
                count += 1
                if count == 3:
                    return count
            f, r = f + df, r + dr
    return count


def enemy_queen_possible(belief):
    """Whether at least one of the queens in the ledger (the original queen and promoted queens) has not been captured."""
    return (belief is None or
            belief.captured[chess.QUEEN] < 1 + belief.promoted[chess.QUEEN])


SHIELD_COVER = {1: 1.0, 2: 0.6, 3: 0.3}  # our pawn's relative rank index -> cover of its file


def shelter(board, side):
    """safe_v23 (task 4.33): the pawn shelter of our king on `board` (only our own pieces and castling
    rights are used, so the visible board is exact). Zone: king on its relative rank 1 or 2 and on
    files a-c: files a-c, weight 1 (files f-h: files f-h). Else, king on its home square: files f-h
    with weight shield_prospect_k if our kingside castling right is set, plus files a-c with
    shield_prospect_q if the queenside right is. Else no zone: 0. Per zone file our most useful
    pawn counts 1.0 / 0.6 / 0.3 on its relative rank 2 / 3 / 4, else 0; sum times zone weight."""
    king = board.king(side)
    if king is None:
        return 0.0
    rank = chess.square_rank(king) if side == chess.WHITE else 7 - chess.square_rank(king)
    file = chess.square_file(king)
    if rank <= 1 and file <= 2:
        zones = ((0, 1.0),)  # (first file of the zone, weight)
    elif rank <= 1 and file >= 5:
        zones = ((5, 1.0),)
    elif king == (chess.E1 if side == chess.WHITE else chess.E8):
        zones = []
        if board.has_kingside_castling_rights(side):
            zones.append((5, WEIGHTS['shield_prospect_k']))
        if board.has_queenside_castling_rights(side):
            zones.append((0, WEIGHTS['shield_prospect_q']))
    else:
        return 0.0
    pawns = board.pawns & board.occupied_co[side]
    total = 0.0
    for first, weight in zones:
        cover = 0.0
        for file_index in range(first, first + 3):
            best = 0.0
            for square in chess.scan_forward(pawns & chess.BB_FILES[file_index]):
                relative = (chess.square_rank(square) if side == chess.WHITE
                            else 7 - chess.square_rank(square))
                best = max(best, SHIELD_COVER.get(relative, 0.0))
            cover += best
        total += weight * cover
    return total


def position_term(board, move, side, own_moves=None):
    """safe_v20 (task 4.30): the positional rule term of a move of `side` on the visible board
    `board` (before the move; its castling rights are ours). own_moves = our moves so far (None:
    no early-move terms). 0.0 when every pos_* weight is 0."""
    if not (WEIGHTS['pos_pst'] or WEIGHTS['pos_rights'] or WEIGHTS['pos_queen'] or WEIGHTS['pos_rook']
            or WEIGHTS['pos_shield']):
        return 0.0  # Codex 430c: no extra work when the term is off
    piece = board.piece_at(move.from_square)
    if piece is None:
        return 0.0
    castling = board.is_castling(move)
    quiet = (not move.promotion and not board.is_en_passant(move)
             and (castling or board.piece_at(move.to_square) is None))
    term = 0.0
    if quiet and WEIGHTS['pos_pst']:
        term += WEIGHTS['pos_pst'] * pst.quiet_delta(board, move, side)
    if (WEIGHTS['pos_rights'] and not castling
            and piece.piece_type in (chess.KING, chess.ROOK)):
        ours = board.castling_rights & (chess.BB_RANK_1 if side == chess.WHITE else chess.BB_RANK_8)
        if ours:
            after = board.copy(stack=False)
            after.push(move)
            term -= WEIGHTS['pos_rights'] * chess.popcount(ours & ~after.castling_rights)
    if (quiet and not castling and own_moves is not None
            and own_moves < WEIGHTS['pos_early']):
        if piece.piece_type == chess.QUEEN:
            term -= WEIGHTS['pos_queen']
        elif piece.piece_type == chess.ROOK:
            term -= WEIGHTS['pos_rook']
    if WEIGHTS['pos_shield'] and piece.piece_type == chess.PAWN:
        # safe_v23 (task 4.33): pushes, captures, en passant and promotions change our shelter
        after = board.copy(stack=False)
        after.push(move)
        term -= WEIGHTS['pos_shield'] * (shelter(board, side) - shelter(after, side))
    return term


def score_move(board, move, side, view, sample, queen_possible=True, own_moves=None):
    """Score one move. board has only the visible pieces; sample is the possible boards taken from the belief."""
    moving = board.piece_at(move.from_square)
    captured = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        captured = chess.Piece(chess.PAWN, not side)
    castling = board.is_castling(move)

    after = board.copy(stack=False)
    after.push(move)
    king = after.king(side)
    if king is not None and after.is_attacked_by(not side, king):
        return WEIGHTS['unsafe_king']  # visible danger: rejected at once

    score = 0.0
    if captured is not None:
        score += VALUES[captured.piece_type]
    if move.promotion:
        score += VALUES[move.promotion] - VALUES[chess.PAWN]

    # v1's "fog" rules: with a belief, they are an extra (small weights); without a belief, use v1's original weights
    fog = WEIGHTS if sample else V1_FOG
    rays, knights = fog_exposure(after, view, side)
    score += fog['fog_ray'] * rays + fog['fog_knight'] * knights
    if WEIGHTS['queen_guard'] and queen_possible:
        score -= WEIGHTS['queen_guard'] * queen_fog_squares(after, view, side) / 3
    if hidden_pawn_threat(view, move.to_square, side):
        if moving.piece_type == chess.KING:
            score += fog['king_fog']
        else:
            value = VALUES[move.promotion or moving.piece_type]
            score -= fog['fog_pawn_risk'] * max(0, value - VALUES[chess.PAWN])

    if castling:
        score += WEIGHTS['castle']
    elif moving.piece_type == chess.KING:
        score += WEIGHTS['king_walk']
    home_rank = 0 if side == chess.WHITE else 7
    if (moving.piece_type in (chess.KNIGHT, chess.BISHOP)
            and chess.square_rank(move.from_square) == home_rank):
        score += WEIGHTS['develop']
    if ((WEIGHTS['back_rank'] or WEIGHTS['rim_knight'])
            and captured is None and not move.promotion):  # safe_v7: quiet moves only
        if (moving.piece_type in (chess.KNIGHT, chess.BISHOP)
                and chess.square_rank(move.from_square) != home_rank
                and chess.square_rank(move.to_square) == home_rank):
            score -= WEIGHTS['back_rank']
        if moving.piece_type == chess.KNIGHT and chess.square_file(move.to_square) in (0, 7):
            score -= WEIGHTS['rim_knight']

    if not sample:
        # No belief available: fall back to the v1 method (visible pieces only)
        score -= worst_loss(after, side)
        enemy_king = after.king(not side)
        if enemy_king is not None and after.is_attacked_by(side, enemy_king):
            score += WEIGHTS['check']
        return score + position_term(board, move, side, own_moves)

    # Play this move on each possible board and see what happens
    dead = checks = hung = 0
    loss = 0.0
    # safe_v7 queen_grab / safe_v8 grab_rook, grab_minor: our piece captures a cheaper piece
    # (never the king); the share of surviving boards where it can then be won at once costs
    # weight x share x (our piece's value - the captured piece's value).
    grab = 0.0
    if captured is not None and captured.piece_type != chess.KING:
        gap = VALUES[moving.piece_type] - VALUES[captured.piece_type]
        if gap > 0:
            if moving.piece_type == chess.QUEEN:
                grab = WEIGHTS['queen_grab']
            elif moving.piece_type == chess.ROOK:
                grab = WEIGHTS['grab_rook']
            elif moving.piece_type in (chess.KNIGHT, chess.BISHOP):
                grab = WEIGHTS['grab_minor']
    moved = []  # on each possible board, how much the opponent wins from the piece that just moved (used by moved_risk)
    moved_square = move.to_square
    if castling:
        # After castling the king's square is surely safe (unsafe possible boards are already in dead); what may be captured is the rook landing on the f/d file
        moved_square = chess.square(5 if move.to_square > move.from_square else 3,
                                    chess.square_rank(move.from_square))
    for particle in sample:
        child = particle.copy(stack=False)
        child.push(move)
        our_king = child.king(side)
        if our_king is None or child.is_attacked_by(not side, our_king):
            dead += 1  # on this possible board, our king can be captured
            continue
        loss += worst_loss(child, side)
        if grab and loss_on_square(child, move.to_square, side) > 0:
            hung += 1  # in this world the opponent can win our capturing piece at once
        if WEIGHTS['moved_risk']:
            moved.append(loss_on_square(child, moved_square, side))
        enemy_king = child.king(not side)
        if enemy_king is not None and child.is_attacked_by(side, enemy_king):
            if not WEIGHTS['hidden_check'] or not (
                    child.attackers_mask(side, enemy_king) & visible_mask(child, not side)):
                checks += 1
    n = len(sample)
    if dead == n:
        return WEIGHTS['unsafe_king']
    score -= WEIGHTS['king_risk'] * dead / n
    score -= loss / (n - dead)
    score += WEIGHTS['check'] * checks / n
    if hung:
        score -= grab * hung / (n - dead) * gap
    if moved:
        moved.sort()
        tail = moved[int(0.8 * len(moved)):]  # the worst 20%
        score -= WEIGHTS['moved_risk'] * sum(tail) / len(tail)
    return score + position_term(board, move, side, own_moves)


def choose_rule_move(tracker, belief, rng, my_moves, remaining=180.0):
    """Choose a move. Returns (move, a one-line note for the log)."""
    board, moves = candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)
    if not moves:
        return None, 'no legal moves'
    if my_moves == 0:
        book = [(uci, weight) for uci, weight in OPENING_BOOK[tracker.side]
                if chess.Move.from_uci(uci) in moves]
        if book:
            uci = rng.choices([u for u, _ in book], weights=[w for _, w in book])[0]
            return chess.Move.from_uci(uci), 'opening book'

    size = int(WEIGHTS['sample']) if remaining > 30 else 16  # look at fewer boards when time is short
    sample = belief.sample(size) if belief is not None else []
    queen_possible = enemy_queen_possible(belief) if WEIGHTS['queen_guard'] else False
    best_move, best_score = None, None
    for move in moves:
        noisy = score_move(board, move, tracker.side, tracker.current, sample,
                           queen_possible, own_moves=my_moves) \
            + rng.uniform(0, WEIGHTS['noise'])
        if WEIGHTS['avoid_repeat']:
            noisy += repeat_adjustment(repeat_probability(tracker, move, sample),
                                       ledger_lead(board, belief, VALUES, move), None)
        if best_move is None or noisy > best_score:
            best_move, best_score = move, noisy
    detail = (f'particles={len(belief.particles)} consistent={belief.consistent_count}'
              if belief is not None else 'no belief')
    return best_move, f'score={best_score:.2f} legal={len(moves)} {detail}'


def risk_pairs(belief, worlds, count, remaining):
    """safe_v5 (Codex review): the (board, weight) pairs that the PIMC risk filter checks.

    Equal weights (opp_model=0): the worlds themselves, exactly as safe_v4. Unequal weights:
    every particle with its exact weight (belief.weighted_particles) when they fit in `count` or
    the clock is above pimc_low_clock (the risk check is cheap, the search is not); otherwise the
    draws, as before. Draws round weights to multiples of 1/count and can hide a rare danger."""
    if not belief.weighted():
        return worlds
    if len(belief.particles) <= count or remaining > WEIGHTS['pimc_low_clock']:
        return belief.weighted_particles()
    return worlds


def reweight_checks(pairs, side, factor):
    """safe_v9: (board, weight) pairs where the worlds in which our king is attacked NOW (before
    our move) weigh factor times as much. Only the risk uses them, never the values."""
    out = []
    for board, weight in world_pairs(pairs):
        king = board.king(side)
        attacked = king is not None and board.is_attacked_by(not side, king)
        out.append((board, weight * factor if attacked else weight))
    return out


def risk_check(search, belief, worlds, moves, side, count, remaining):
    """safe_v5: the PIMC risks. Returns (risks, completed draws, exact risks used).

    First the draws (the worlds the search will use), exactly as before. Then, with unequal
    weights, every particle with its exact weight (risk_pairs). The exact risks replace the draw
    risks only when that pass finished (Codex review, round 2): a pass cut by the deadline has
    seen a random subset of particles, which can miss a heavy dangerous board that the draws,
    taken in proportion to weight, would contain. search.reuse shares the rows of both passes."""
    factor = max(1e-6, float(WEIGHTS['check_world_weight']))
    checked = worlds if factor == 1.0 else reweight_checks(worlds, side, factor)
    risks, done = search.risks(moves, checked, side)
    if not risks or done < len(worlds):
        return risks, done, False
    exact = risk_pairs(belief, worlds, count, remaining)
    if exact is worlds:
        return risks, done, False
    if factor != 1.0:
        exact = reweight_checks(exact, side, factor)
    exact_risks, exact_done = search.risks(moves, exact, side)
    if exact_done == len(exact):
        return exact_risks, done, True
    return risks, done, False
# --- WP2 ISX3 begin: functions ---


# safe_v37 (task 4.54): the search settings the ISX3 rows need (fastsearch.params reads exactly these)
ISX_SEARCH_KEYS = ('pimc_scale', 'rel_eval', 'pimc_depth', 'q_evasions', 'fog_checks', 'fog_miss_us',
                   'fog_miss_us_capture', 'fog_miss_them', 'fog_miss_them_capture', 'cpp_extra', 'leaf_vis',
                   'kd_qr', 'kd_minor')
ISX_INIT_SECONDS = 8.0  # wait at most this long for the workers' 'init_isx' answers (15 s of setup time)
_isx = None


def isx_module():
    """safe_v37: isx.py, imported on first use (an isx=0 game never imports it)."""
    global _isx
    if _isx is None:
        _isx = importlib.import_module('isx')
    return _isx


def isx_start():
    """safe_v37 (task 4.54), main() right after the worker pool forked: check the calibration and send
    'init_isx' to every worker (each builds its own 1-thread reply model while the main process loads its own
    models). Returns None while the workers build, else why ISX3 is off for this game."""
    try:
        if POOL is None:
            return 'no worker pool'
        if not fastsearch.available() or not fastsearch.supported(WEIGHTS, VALUES):
            return 'fowcore not loaded or these search settings are not supported'
        isx = isx_module()
        _, record = isx.load_calibration()
        belief = (int(WEIGHTS['opp_model']), int(WEIGHTS['opp_net']), float(WEIGHTS['opp_clone_mix']),
                  float(WEIGHTS['opp_clone_eps']))
        if belief != (3, 1, float(record['mix']), float(record['eps'])):
            log(f'isx: the reply model is the calibrated one ({record["net"]}, mix {record["mix"]:g}, eps '
                f'{record["eps"]:g}); the belief uses opp_model={belief[0]} opp_net={belief[1]} '
                f'opp_clone_mix={belief[2]:g} opp_clone_eps={belief[3]:g}')
        POOL.isx_init_send({'calib': str(isx.CALIB_FILE), 'net': record['net'], 'mix': record['mix'],
                            'eps': record['eps'], 'threads': 1})
        return None
    except Exception as problem:
        return f'init: {problem!r}'


def isx_ready(side, waiting):
    """safe_v37, main() just before 'ready': wait for the workers' 'init_isx' answers (one 'isx init ok' line
    per worker) and make this game's isx.Game. Any problem turns ISX3 off for the game; the Game still counts
    the eligible decisions, so the move lines show it (isx_off) and the health gate fails."""
    global ISX, POOL
    reason = waiting
    if reason is None:
        try:
            answers = POOL.isx_init_wait(ISX_INIT_SECONDS)
            for ok, text in answers:
                log(('isx init ok: ' if ok else 'isx init problem: ') + text)
            if not all(ok for ok, _ in answers):
                reason = 'a worker could not build its reply model'
        except workers.PoolBroken as failure:
            log(f'worker pool failed during isx init ({failure}); one core for the rest of the game')
            POOL.close()
            POOL = None
            reason = 'no worker pool'
        except Exception as problem:
            reason = f'init: {problem!r}'
    try:
        ISX = isx_module().Game(side, off=reason)
    except Exception:
        ISX = None
        log('isx unavailable for this game:\n' + traceback.format_exc())
        return
    if reason is not None:
        log(f'isx off for this game: {reason}')


def isx_observe(ply, view):
    """safe_v37: every observation (both plies) feeds the staleness tracker of our pieces."""
    try:
        ISX.observe(ply, view)
    except Exception:
        if ISX.turn_off('staleness tracker'):
            log('isx off for this game (staleness tracker):\n' + traceback.format_exc())


def isx_moved(tracker, move):
    """safe_v37: before our own move is recorded, the piece(s) it moves restart as never seen."""
    try:
        board, _ = candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)
        ISX.moved(board, move)
    except Exception:
        if ISX.turn_off('staleness tracker'):
            log('isx off for this game (staleness tracker):\n' + traceback.format_exc())


def isx_decision(belief, tracker, board, eligible, ordered, combined, scores, probabilities, penalty, result,
                 remaining, deadline, rng):
    """safe_v37 (task 4.54): the ISX3-min hook, right after the PIMC search (plan: 'When it runs', 'Algorithm').
    Returns (ordered, combined, info). info is None when the hook's conditions do not hold (clock above
    isx_min_clock, >= 2 eligible moves, >= isx.MIN_SECONDS left; PIMC values for A0), else ISX.last, a dict;
    when at least isx_min_worlds worlds are complete, `ordered` is A0 sorted by the combined score with
    V = isx_lambda V_isx + (1 - isx_lambda) V_PIMC and `combined` holds those scores, so the caller's near-tie
    rule chooses within A0; otherwise both come back unchanged (PIMC's choice stands). info['pimc_choice']: the
    move the unchanged scores would give with the same random draw (the rng is left as it was). Never raises:
    a problem turns ISX3 off for the game and keeps PIMC's choice."""
    global POOL
    game = ISX
    started = time.monotonic()
    game.last = None
    a0 = ordered[:max(1, int(WEIGHTS['isx_moves']))]
    if not (remaining > WEIGHTS['isx_min_clock'] and len(eligible) >= 2
            and deadline - started >= isx_module().MIN_SECONDS and all(move in result.values for move in a0)):
        return ordered, combined, None
    info = {'eligible': True, 'counted': False, 'a0': a0, 'k': 0, 'worlds': 0, 'started': started,
            'deadline': deadline, 'note': ''}
    game.last = info
    game.eligible += 1
    if game.off is None and POOL is None:
        game.turn_off('no worker pool')
    if game.off is not None:
        info['note'] = ' isx=off'
        return ordered, combined, info
    try:
        isx = isx_module()
        ply = tracker.ply  # plies played: B1's ply is ply + 1
        # plan Amendment 1: equal weights are broken by a random order seeded with the decision position
        worlds = isx.heaviest_worlds(belief.particles, belief._weights(), int(WEIGHTS['isx_worlds']), Search.key,
                                     seed=isx.tie_seed(board, game.side, ply))
        if len(worlds) < int(WEIGHTS['isx_min_worlds']):
            game.few += 1  # diagnostic: too few distinct particles to count, whatever the time
        maps = isx.stale_maps(game.stale, board, a0, ply)
        search_weights = {name: WEIGHTS[name] for name in ISX_SEARCH_KEYS}
        settings = {'isx_mass': float(WEIGHTS['isx_mass']), 'isx_replies': int(WEIGHTS['isx_replies'])}
        jobs = [(world.copy(stack=False), a0, ply, maps, search_weights, dict(VALUES), settings)
                for world, _ in worlds]
        try:
            outcomes, nodes = POOL.isx_rows(jobs, deadline)
        except workers.PoolBroken as failure:
            log(f'worker pool failed during isx ({failure}); one core for the rest of the game')
            POOL.close()
            POOL = None
            game.turn_off('no worker pool')
            info['note'] = ' isx=off'
            return ordered, combined, info
        k = 0
        while k < len(outcomes) and outcomes[k] is not None:
            k += 1
        ended = time.monotonic()
        info.update(k=k, worlds=len(worlds), nodes=nodes, ended=ended, seconds=ended - started,
                    note=f' isx={k}/{len(a0)} isx_w={len(worlds)} isx_ms={1000 * (ended - started):.0f}')
        if k < int(WEIGHTS['isx_min_worlds']):
            return ordered, combined, info
        found = isx.aggregate(outcomes[:k], [weight for _, weight in worlds[:k]], a0)
        v_isx, v_pimc = found['values'], {move: result.values[move] for move in a0}
        leads = {move: ledger_lead(board, belief, VALUES, move) for move in a0}

        def adjust(move, value):
            return repeat_adjustment(probabilities[move], leads[move], value)

        lam = float(WEIGHTS['isx_lambda'])
        mixed = isx.mixed(a0, scores, v_pimc, v_isx, lam, WEIGHTS['pimc_weight'], adjust, penalty)
        state = rng.getstate()
        pimc_choice = rng.choice(isx.near_tie(ordered, combined, WEIGHTS['pimc_margin'], WEIGHTS['pimc_choices']))
        rng.setstate(state)
        game.counted += 1
        info.update(counted=True, v_isx=v_isx, v_pimc=v_pimc, mixed=mixed, lam=lam, rng_state=state,
                    pimc_choice=pimc_choice, groups=found['groups'], pooled=found['pooled'],
                    fusion=found['fusion'], scores={move: scores[move] for move in a0},
                    probabilities={move: probabilities[move] for move in a0}, leads=leads,
                    penalty={move: penalty.get(move, 0.0) for move in a0},
                    note=f' isx={k}/{len(a0)} I2={found["groups"]} pooled={found["pooled"]:.2f}')
        return sorted(a0, key=mixed.get, reverse=True), mixed, info
    except Exception:
        if game.turn_off('exception'):
            log('isx off for this game:\n' + traceback.format_exc())
        info['note'] = ' isx=off'
        return ordered, combined, info


def isx_note(info, chosen):
    """safe_v37: the move line's ISX3 part: counted: isx=K/|A0| I2= pooled= dV= chg= isx_ms= (dV = V_isx - V_PIMC
    of the chosen move; chg 1 when PIMC alone would have chosen another move with the same random draw); not
    counted: isx=K/|A0| isx_w=W isx_ms= (W = distinct worlds available); isx=off when ISX3 is off."""
    note = info['note']
    if info['counted']:
        dv = info['v_isx'][chosen] - info['v_pimc'][chosen]
        note += (f' dV={dv:+.3f} chg={int(chosen != info["pimc_choice"])}'
                 f' isx_ms={1000 * info["seconds"]:.0f}')
    return note
# --- WP2 ISX3 end ---


def choose_move(tracker, belief, rng, my_moves, remaining=180.0, budget=None, increment=2.0):
    """Keep the old book/fallback, then add bounded search and a hard risk filter."""
    if not WEIGHTS['pimc'] or belief is None or not belief.particles or my_moves == 0:
        return choose_rule_move(tracker, belief, rng, my_moves, remaining)
    started = time.monotonic()
    fixed = deterministic(WEIGHTS)
    if fixed:
        seconds = float('inf')
    elif WEIGHTS['clock_manage']:
        seconds = move_budget(remaining, increment, WEIGHTS)
    else:
        seconds = min(WEIGHTS['pimc_seconds'], max(0.0, remaining * WEIGHTS['pimc_clock_fraction']))
    if budget is not None and not fixed:
        seconds = min(seconds, max(0.0, budget))
    deadline = started + seconds
    board, moves = candidates(tracker.current, tracker.side, tracker.rights, tracker.previous)
    if not moves:
        return None, 'no legal moves'
    size = int(WEIGHTS['sample']) if remaining > 30 else 16
    sample = belief.sample(size)
    queen_possible = enemy_queen_possible(belief) if WEIGHTS['queen_guard'] else False
    scores = {}
    for move in moves:
        # Finish the rule ranking (about 50 ms) unless the clock is nearly gone: a partial
        # ranking could return an unchecked move, e.g. a king walk into an attack.
        if scores and time.monotonic() >= deadline and remaining < WEIGHTS['rank_min_clock']:
            break
        scores[move] = (score_move(board, move, tracker.side, tracker.current,
                                   sample, queen_possible, own_moves=my_moves)
                        + rng.uniform(0, WEIGHTS['noise']))
    # safe_v28 (task 4.37): minus th_weight x P_TH (the belief weight of boards where the opponent then
    # has a quiet hidden check). th_weight 0: the base version. Skipped on its own deadline (at most
    # TH_TIME_SHARE of the time left: the risk filter and the search need the rest), without C++ or on
    # any error (Codex 437a: never an exception out of choose_move, never a rule move past the risk filter).
    pth = None
    if WEIGHTS['th_weight'] and scores and len(scores) == len(moves):
        now = time.monotonic()
        th_deadline = now + TH_TIME_SHARE * (deadline - now) if math.isfinite(deadline) else deadline
        try:
            pth = th_shares(belief, moves, th_deadline)
        except Exception:
            log('P_TH failed; no term this move:\n' + traceback.format_exc())
            pth = None
        if pth is not None:
            for move in scores:
                scores[move] -= WEIGHTS['th_weight'] * pth[move]
    ranked = sorted(scores, key=scores.get, reverse=True)
    fallback = ranked[0]
    if len(scores) < len(moves) or time.monotonic() >= deadline:
        return fallback, f'PIMC ranking deadline legal={len(moves)} ranked={len(scores)}'
    # safe_v31 (task 4.43): the champion clone's prior (clone_prior.py), after a complete rule ranking
    # and before the shortlist. Every rule fallback below stays safe_v30's move (Codex 443a: a fallback
    # skips the risk filter, so the prior must not choose it). The advisor does not raise: any error
    # turns it off for the game (safe_v30's play).
    prior = None
    if WEIGHTS['prior_weight'] and ADVISOR is not None:
        prior = ADVISOR.log_priors(moves)
        if prior is not None:
            floor = WEIGHTS['prior_floor']
            for move in scores:
                scores[move] += WEIGHTS['prior_weight'] * max(prior[move], floor)
            ranked = sorted(scores, key=scores.get, reverse=True)

    widening = bool(WEIGHTS['pimc_anytime']) and not fixed
    count = max(1, int(WEIGHTS['pimc_max_worlds'] if widening else WEIGHTS['pimc_worlds']))
    if remaining <= WEIGHTS['pimc_low_clock'] and not fixed:
        count = min(count, max(1, int(WEIGHTS['pimc_low_worlds'])))
    if remaining <= WEIGHTS['pimc_critical_clock'] and not fixed:
        count = min(count, max(1, int(WEIGHTS['pimc_critical_worlds'])))
    try:
        # safe_v5: weighted draws (repeats, in random order) or safe_v4's sample if the weights
        # are equal. Inside the try: a sampling bug falls back to the rule move, never to a
        # random move in main().
        worlds = belief.sample_weighted(count)
        if not worlds:
            return fallback, 'PIMC no worlds; rule fallback'
        # With unequal weights the decision's caches are shared (reuse), so the exact risk pass in
        # risk_check only checks boards the draws did not contain. Equal weights: safe_v4's code.
        search = Search(deadline, WEIGHTS, VALUES, reuse=repeated(worlds) or belief.weighted())
        # A rare possible king capture must survive the top-M cutoff, even if it
        # is absent from the K sampled worlds. Root move visibility is exact.
        king_squares = 0
        for world in belief.particles:
            search.check_time()
            king_squares |= world.kings & world.occupied_co[not tracker.side]
        shortlist = ranked[:max(1, int(WEIGHTS['pimc_candidates']))]
        shortlist += [move for move in ranked if move not in shortlist
                      and chess.BB_SQUARES[move.to_square] & king_squares]
        risks, risk_worlds, exact_risk = risk_check(search, belief, worlds, moves, tracker.side,
                                                    count, remaining)
        if not risks:
            return fallback, 'PIMC risk deadline; rule fallback'
        value_worlds = worlds[:risk_worlds]  # the search only uses risk-checked draws
        safe = [move for move in ranked if risks[move] <= WEIGHTS['pimc_risk']]
        choice = risks  # safe_v9: the risk the no-safe rule minimises (kingpen adds to king moves)
        penalty = {}    # safe_v9 nosafe_soft: subtracted from the combined score
        before_soft = None  # safe_v9: the candidates without the soft rule (fallback, see below)
        if safe:
            eligible = [move for move in shortlist if move in safe]
            # Top-M may all be risky. Never overlook a safer legal move outside M.
            if not eligible:
                eligible = safe[:max(1, int(WEIGHTS['pimc_candidates']))]
        else:
            if WEIGHTS['nosafe_kingpen'] > 0:
                choice = {move: risks[move] + (WEIGHTS['nosafe_kingpen'] if (
                    board.piece_at(move.from_square).piece_type == chess.KING
                    and not board.is_capture(move)) else 0.0) for move in risks}
            minimum = min(choice.values())
            eligible = [move for move in shortlist if choice[move] == minimum]
            if not eligible:
                eligible = [move for move in ranked if choice[move] == minimum][
                    :max(1, int(WEIGHTS['pimc_candidates']))]
            if WEIGHTS['nosafe_wide'] >= 0:
                eligible = [move for move in ranked
                            if choice[move] <= minimum + WEIGHTS['nosafe_wide']] or eligible
            if WEIGHTS['nosafe_soft'] > 0:
                before_soft = eligible
                eligible = list(ranked)
                penalty = {move: WEIGHTS['nosafe_soft'] * choice[move] for move in ranked}
        extras = []
        if widening and remaining > WEIGHTS['time_low_clock']:
            # Keep king-capture exceptions and widen only within the risk filter.
            limit = max(len(eligible), min(int(WEIGHTS['pimc_max_candidates']),
                                          2 * max(1, int(WEIGHTS['pimc_candidates']))))
            minimum = min(choice.values())
            pool = safe if safe else [move for move in ranked if choice[move] == minimum]
            extras = [move for move in pool if move not in eligible][:limit - len(eligible)]
        probabilities = {move: repeat_probability(tracker, move, value_worlds, deadline)
                         for move in eligible + extras}
        result, eligible = search_values(search, eligible, extras, widening, value_worlds,
                                         risks, risk_worlds)
        if before_soft is not None and not result.worlds:
            # safe_v9 (Codex 412v): the clock stopped the search before one complete world, so no
            # move has a value. The soft rule was only measured with values: keep safe_v8's
            # minimum-risk candidates, without the penalty.
            eligible, penalty = before_soft, {}
        combined = {move: scores[move] + WEIGHTS['pimc_weight'] * result.values.get(move, 0.0)
                    + repeat_adjustment(probabilities[move],
                                        ledger_lead(board, belief, VALUES, move),
                                        result.values.get(move))
                    - penalty.get(move, 0.0)
                    for move in eligible}
        ordered = sorted(eligible, key=combined.get, reverse=True)
        # --- WP2 ISX3 begin: hook ---
        isx_info = None  # safe_v37 (task 4.54): ISX3-min may re-rank A0 here (isx_decision)
        if ISX is not None and WEIGHTS['isx']:
            ordered, combined, isx_info = isx_decision(belief, tracker, board, eligible, ordered, combined, scores,
                                                       probabilities, penalty, result, remaining, deadline, rng)
        # --- WP2 ISX3 end ---
        best = combined[ordered[0]]
        close = [move for move in ordered if combined[move] >= best - WEIGHTS['pimc_margin']]
        close = close[:max(1, min(3, int(WEIGHTS['pimc_choices'])))]
        chosen = rng.choice(close)
        if search.reuse:  # weighted draws: how many different boards the completed draws held
            extra = f' distinct={len({id(board) for board, _ in value_worlds[:result.worlds]})}'
        else:
            extra = '' if equal_weights(worlds) else f' mass={result.mass:.2f}'
        if exact_risk:
            extra += ' exact_risk'
        if not safe:
            extra += ' nosafe'
        if pth is not None:  # safe_v28: P_TH of the chosen move and the smallest P_TH of the decision
            extra += f' pth={pth.get(chosen, 0.0):.3f} pth_min={min(pth.values()):.3f}'
        if prior is not None:  # safe_v31: the clone's favourite; the chosen move's probability and rank
            top = max(prior, key=prior.get)
            rank = 1 + len({(move.from_square, move.to_square) for move, value in prior.items()
                            if value > prior[chosen]})  # promotions share one from-to pair
            extra += f' prior_top={top.uci()} prior_p={math.exp(prior[chosen]):.3f} prior_rank={rank}'
        # --- WP2 ISX3 begin: note ---
        if isx_info is not None:
            extra += isx_note(isx_info, chosen)
        # --- WP2 ISX3 end ---
        return chosen, (f'score={combined[chosen]:.2f} PIMC={result.worlds}/{len(value_worlds)} '
                        f'risk={risks[chosen]:.3f}/{risk_worlds} candidates={len(eligible)} '
                        f'nodes={result.nodes} expired={int(result.expired)}' + extra)
    except SearchExpired:
        return fallback, 'PIMC deadline; rule fallback'
    except Exception:
        # Search bugs cannot discard a valid rule decision or corrupt particles.
        log('PIMC failed; using rule score:\n' + traceback.format_exc())
        return fallback, 'PIMC error; rule fallback'


def update_belief(belief, view, clock, failures, hard_deadline=None):
    """Feed one view to the belief. Return (belief, total error count in this game).

    On an error we do not give up at once: clear the particles (this move falls back to v1 scoring), and the next view rebuilds them automatically;
    only after MAX_BELIEF_FAILURES errors in total in this game do we stop using the belief completely for the rest of the game.
    We count the "total", not "in a row": if only one kind of update always fails, successes and errors alternate, one after the other,
    so the "in a row" count never reaches the limit, and every turn we rebuild for nothing and write a long error message to the log."""
    if belief is None:
        return None, failures
    try:
        budget = min(2.0, max(0.1, clock / 40))  # the most time a belief update may take
        if WEIGHTS['pimc']:
            budget = min(budget, WEIGHTS['pimc_belief_seconds'])
        if hard_deadline is None:
            belief.observe(view, deadline=time.monotonic() + budget)
        else:
            belief.observe(view, deadline=min(time.monotonic() + budget, hard_deadline),
                           hard_deadline=hard_deadline)
        return belief, failures
    except Exception:
        failures += 1
        log(f'belief tracking failed ({failures} this game):\n' + traceback.format_exc())
        belief.particles, belief.reserve = [], []
        belief.weights, belief.reserve_weights, belief.shares = [], [], []
        if getattr(belief, 'move_model', None) is not None:
            belief.move_model = None  # safe_v5: back to the well-tested safe_v4 belief
            log('opponent model switched off for this game')
        if failures >= MAX_BELIEF_FAILURES:
            log('giving up on belief tracking for this game; using v1 scoring')
            return None, failures
        return belief, failures


def fallback_move(tracker, rng):
    """Fallback when something goes wrong: without inferring en passant, pick any legal move; that is still better than crashing."""
    try:
        _, moves = candidates(tracker.current, tracker.side, tracker.rights, None)
    except Exception:
        return None
    return rng.choice(moves) if moves else None


def main():
    parser = argparse.ArgumentParser(
        description='Fog of War PIMC bot (safe_v37: safe_v35 + ISX3-min, task 4.54)')
    parser.add_argument('--seed', type=int, default=None, help='fix randomness for repeatable games')
    parser.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                        help='override a weight, e.g. --set king_risk=0 (for A/B tests)')
    args = parser.parse_args()
    rng = random.Random(args.seed)
    for item in args.set:
        name, value = item.split('=', 1)
        if name not in WEIGHTS:
            raise SystemExit(f'unknown weight: {name}')
        WEIGHTS[name] = float(value)
    # stderr only. Lets a match log show which arena-only overrides (ZIP run.sh) were active.
    # --- WP2 ISX3 begin: weights line ---
    # safe_v37: isx=0 prints safe_v35's line exactly (the older tests read both of its ends); with ISX3 on, the
    # isx weights follow at its end (the ZIP check reads every run.sh setting from this one line)
    names = ('queen_grab', 'grab_rook', 'grab_minor', 'back_rank', 'rim_knight', 'fog_miss_us',
             'fog_miss_us_capture', 'fog_miss_them', 'pimc_belief_seconds', 'fog_checks', 'opp_model',
             'check_world_weight', 'nosafe_wide', 'nosafe_soft', 'nosafe_kingpen', 'repeat_ev',
             'repeat_reply', 'fog_miss_them_capture', 'workers', 'pos_pst', 'pos_rights', 'pos_queen',
             'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',
             'cpp_extra', 'th_weight', 'leaf_vis', 'kd_qr', 'kd_minor', 'prior_weight', 'prior_floor',
             'opp_clone_mix', 'opp_clone_eps', 'opp_net')
    if WEIGHTS['isx']:
        names += ('isx', 'isx_moves', 'isx_worlds', 'isx_min_worlds', 'isx_replies', 'isx_mass', 'isx_lambda',
                  'isx_min_clock')
    log('weights: ' + ' '.join(f'{name}={WEIGHTS[name]:g}' for name in names))
    # --- WP2 ISX3 end ---
    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.
    if WEIGHTS['cpp_search']:
        if fastsearch.load():
            log(f'fowcore loaded ({fastsearch.LIBRARY})')
        else:
            log(f'fowcore NOT loaded, Python search ({fastsearch.error()})')

    protocol = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(2, 1)

    global POOL, ADVISOR
    if int(WEIGHTS['workers']) > 0 and WEIGHTS['pimc']:
        try:
            # Before 'ready' (15 s of setup time). The workers close the protocol fd.
            POOL = workers.Pool(int(WEIGHTS['workers']), close_fds=(protocol.fileno(),))
            log(f'worker pool: {len(POOL.processes)} processes {POOL.pids()}')
        except Exception:
            log('could not start the worker pool; one core:\n' + traceback.format_exc())
            POOL = None
    # --- WP2 ISX3 begin: init send ---
    isx_waiting = isx_start() if WEIGHTS['isx'] else None  # safe_v37: the workers build their reply models now
    # --- WP2 ISX3 end ---

    # safe_v31: the clone's ONNX session, after the worker pool has forked (the workers never use it)
    # and before 'ready' (15 s of setup time; loading takes well under 1 s).
    policy = clone_prior.load_policy() if WEIGHTS['prior_weight'] else None
    if policy is not None:
        log(f'clone prior: onnxruntime {policy.version}, model {clone_prior.model_path()}')

    def send(line):
        protocol.write(line + '\n')
        protocol.flush()

    if sys.stdin.readline().strip().lower() != 'fow':
        return
    header = sys.stdin.readline().split()
    side = chess.WHITE if header and header[0].lower() == 'w' else chess.BLACK
    clock = float(header[1]) if len(header) > 1 else 180.0
    increment = float(header[2]) if len(header) > 2 else 2.0
    tracker = ObservationTracker(side)
    ADVISOR = clone_prior.Advisor(side == chess.WHITE, policy) if policy is not None else None
    belief = BeliefTracker(side, max_particles=int(WEIGHTS['particles']),
                           rng=random.Random(rng.random()),
                           keep_reserve=bool(WEIGHTS['keep_reserve']))
    # --- WP2 ISX3 begin: init wait ---
    if WEIGHTS['isx']:
        isx_ready(side, isx_waiting)  # safe_v37: the workers' 'init_isx' answers, before 'ready'
    # --- WP2 ISX3 end ---
    send('ready')

    my_moves = failures = 0
    belief_seconds = 0.0  # time spent updating the belief this turn (in the arena it also counts on our clock)
    observation_started = None
    prior_observation_seconds = 0.0
    for raw in sys.stdin:
        line = raw.strip()
        if len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS:
            started = time.monotonic()
            observation_started = started
            prior_observation_seconds = belief_seconds
            tracker.observe(line)
            if ADVISOR is not None:
                ADVISOR.observe(line)
            # --- WP2 ISX3 begin: observe ---
            if ISX is not None:
                isx_observe(tracker.ply, line)  # safe_v37: staleness of our pieces, every ply
            # --- WP2 ISX3 end ---
            hard_deadline = None
            if WEIGHTS['clock_manage'] and not deterministic(WEIGHTS):
                target = move_budget(clock, increment, WEIGHTS)
                hard_deadline = started + max(0.0, target - belief_seconds)
                if belief is not None and WEIGHTS['belief_more_particles']:
                    belief.max_particles = int(WEIGHTS['belief_large_particles']
                        if target >= WEIGHTS['belief_large_seconds'] else WEIGHTS['particles'])
            belief, failures = update_belief(belief, line, clock, failures, hard_deadline)
            belief_seconds += time.monotonic() - started
            continue
        try:
            clock = float(line)
        except ValueError:
            continue
        started = time.monotonic()
        try:
            budget = max(0.0, WEIGHTS['pimc_turn_seconds'] - belief_seconds)
            if WEIGHTS['clock_manage'] and not deterministic(WEIGHTS):
                # Arena buffers up to two observations while we are frozen.
                # Include both updates and all work since the latest arrival;
                # exclude an opponent's idle thinking gap in the local runner.
                spent = prior_observation_seconds + (
                    started - observation_started if observation_started is not None else 0.0)
                budget = max(0.0, move_budget(clock, increment, WEIGHTS) - spent)
            move, note = choose_move(tracker, belief, rng, my_moves, clock, budget=budget,
                                     increment=increment)
        except Exception:
            log('error while choosing a move:\n' + traceback.format_exc())
            move, note = fallback_move(tracker, rng), 'fallback'
        if move is None:
            log('no move available')
            return
        # --- WP2 ISX3 begin: moved ---
        if ISX is not None:
            isx_moved(tracker, move)  # safe_v37: before the tracker records it (castling needs the rights)
        # --- WP2 ISX3 end ---
        tracker.record_move(move)
        if belief is not None:
            belief.record_our_move(move)
        my_moves += 1
        send('move ' + move.uci())
        think = time.monotonic() - started
        stats = (f' depletions={belief.depletions} repairs={belief.repairs} '
                 f'regenerations={belief.regenerations} timeouts={belief.timeouts}'
                 if belief is not None else '')
        if belief is not None and isinstance(belief.move_model, opp_clone.MixModel):
            # safe_v33: clone calls so far this game; 'off' once the clone part has switched off
            stats += f' oppnet={belief.move_model.calls}' + ('off' if belief.move_model.off else '')
        # --- WP2 ISX3 begin: counters ---
        if ISX is not None:
            stats += ISX.counters()  # safe_v37: cumulative isx_n=counted/eligible on every move line
        # --- WP2 ISX3 end ---
        log(f'move {my_moves}: {move.uci()} {note} clock={clock:.1f}s '
            f'think={1000 * think:.0f}ms belief={1000 * belief_seconds:.0f}ms{stats}')
        belief_seconds = 0.0
        observation_started = None
        prior_observation_seconds = 0.0


if __name__ == '__main__':
    main()
