#!/usr/bin/env python3
"""safe_v27: safe_v26 + "focused deepening" (task 4.36).
After the full-pass deepening (safe_v26) stops, if there is still time, only the few moves with the highest combined score (focus_k = 3 moves, whose gap to the best is at most
focus_margin = 0.75) get one or two more plies (at most focus_max = 4 plies): the possible boards go by weight from high to low; finished boards use the deeper
value, unfinished ones keep the old value (on one board, these moves have the same number of plies); then the move is picked only among these moves. Only Python changed.
Why: in the safe_v26 speed test, 56% of decisions stopped at 2 plies (median 219 possible boards; one more ply for the full pass takes 10 times as long), and each move
used only half of the target time; in the end the move is picked only among the best few moves, so the time left goes to them. With focus = 0, it is the same as safe_v26.
The decision log line now also shows focus=<plies reached>/<boards deepened>/<number of boards>/<passes started> top=<whether the best move changed> and
m3=<weight share at 3 or more plies>.

safe_v26: safe_v25 + "search a few more plies when there is time" (task 4.35).
  - fowcore.cpp only changes the order in which the search tries moves: each ply remembers the two latest quiet moves that caused a "cutoff" (killer moves) and tries them first;
    on the same board, the strongest reply to the previous candidate move is searched first. Every value is the same as in safe_v25 (alpha starts at the lowest value -1),
    only with fewer nodes (about 11% fewer with 3 extra plies).
  - workers.deepen: after the normal pass (cpp_extra = 2) has finished all boards, if enough time is left (expected time of the next pass:
    10 times the last pass for an odd number of extra plies, 5 times for an even number), it searches the same boards and moves one ply deeper, up to deepen_max (4) plies.
    A finished pass replaces the values of the last pass; an unfinished pass is dropped and deepening stops. With deepen = 0, it is the same as safe_v25.
Why: on average safe_v25 used only about half of its time per move; with few possible boards (<= 32 in 30% of decisions), there is plenty of time for one or two more plies.
The decision log line now also shows depth=k (which pass the values came from).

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
    'opp_model': 1,
    'opp_eps': -1,           # mixture with the uniform model; < 0: the EPS of the weights file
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
    # safe_v26 (task 4.35): iterative deepening (workers.deepen). After the cpp_extra pass has every
    # row, search the same boards again with one more ply while the time left allows it, up to
    # deepen_max extra plies. 0 = one pass, as safe_v25.
    'deepen': 1,
    'deepen_max': 4,
    # safe_v27 (task 4.36): focused anytime deepening (workers.focus): after deepen(), the top
    # focus_k moves within focus_margin of the best combined score get more plies (up to
    # focus_max), boards heaviest first, while time is left; the move is chosen among them.
    # 0 = safe_v26.
    'focus': 1,
    'focus_k': 3,
    'focus_margin': 0.75,
    'focus_max': 4,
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


MODEL_SOURCES = {1: 'opponent_weights', 2: 'opponent_weights_v4'}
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
            raise ValueError(f'opp_model={mode} (use 0, 1 or 2)')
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
        return move_model
    except Exception as error:
        if not _model_warned:
            _model_warned = True
            log(f'opponent model off ({error!r}); belief as in safe_v4')
        return None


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
    print(f'[safe_v27] {message}', file=sys.stderr, flush=True)


POOL = None  # safe_v12: workers.Pool, made in main() (None: search on one core, as safe_v11)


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
            if failure.completed is not None:  # safe_v26: a deeper pass broke after a complete one
                return failure.completed
    if widening:
        return anytime.evaluate(search, eligible, extras, value_worlds, risks, risk_worlds)
    return search.evaluate(eligible, value_worlds, risks, risk_worlds), eligible


def focus_choice(search, result, eligible, combined):
    """safe_v27 (task 4.36): the focus set F (the top focus_k eligible moves by combined score,
    within focus_margin of the best) deepened by workers.focus on the pool. Returns (F, values,
    extras, reached, stages), or None when there is no pool, no FocusState or no completed world,
    or when focus_k / focus_margin are not numbers (Codex 436a: never lose the completed decision).
    values is {} when no stage finished a board deeper (always when F has fewer than 2 moves).
    A broken pool is closed (one core for the rest of the game) and the rows so far are used."""
    global POOL
    state = getattr(result, 'state', None)
    if POOL is None or state is None or not result.worlds:
        return None
    try:
        count = max(1, int(WEIGHTS['focus_k']))
        margin = float(WEIGHTS['focus_margin'])
    except (TypeError, ValueError, OverflowError):
        return None
    ranked = sorted(eligible, key=combined.get, reverse=True)
    best = combined[ranked[0]]
    chosen = [move for move in ranked if combined[move] >= best - margin][:count]
    if len(chosen) < 2:
        return chosen, {}, [None if row is None else state.depth for row in state.rows], state.depth, 0
    try:
        rows, extras, reached, nodes, stages = workers.focus(POOL, search, state, chosen)
    except workers.PoolBroken as failure:
        log(f'worker pool failed in focus ({failure}); one core for the rest of the game')
        POOL.close()
        POOL = None
        rows, extras, reached, nodes, stages = failure.focus
    result.nodes += nodes
    values = workers.focus_values(search, state, chosen, rows) if reached != state.depth else {}
    return chosen, values, extras, reached, stages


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
    ranked = sorted(scores, key=scores.get, reverse=True)
    fallback = ranked[0]
    if len(scores) < len(moves) or time.monotonic() >= deadline:
        return fallback, f'PIMC ranking deadline legal={len(moves)} ranked={len(scores)}'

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
        # safe_v27 (task 4.36): focused deepening of the top moves; the choice is made among them
        searched = len(eligible)
        focus_note = ''
        state = getattr(result, 'state', None)
        extras_used = None if state is None else [None if row is None else state.depth for row in state.rows]
        focused = focus_choice(search, result, eligible, combined) if WEIGHTS['focus'] else None
        if focused is not None:
            focus_moves, focus_values, extras, reached, stages = focused
            focus_note = f' fc={len(focus_moves)}'  # the focus candidates (a stage needs >= 2)
            changed = 0
            if focus_values:
                top_before = max(focus_moves, key=combined.get)
                eligible, extras_used = focus_moves, extras
                combined = {move: scores[move] + WEIGHTS['pimc_weight'] * focus_values[move]
                            + repeat_adjustment(probabilities[move],
                                                ledger_lead(board, belief, VALUES, move),
                                                focus_values[move])
                            - penalty.get(move, 0.0)
                            for move in focus_moves}
                changed = int(max(eligible, key=combined.get) != top_before)
            if stages:  # a focus stage started (none with an infinite deadline, e.g. fixed mode)
                deepened = sum(1 for e in extras if e is not None and e != state.depth)
                focus_note += f' focus={reached}/{deepened}/{len(state.boards)}/{stages} top={changed}'
        if extras_used is not None and state.depth is not None:
            focus_note += f' m3={workers.deep_share(state, extras_used, 3):.3f}'
        ordered = sorted(eligible, key=combined.get, reverse=True)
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
        if getattr(result, 'depth', None) is not None:  # safe_v26: extra plies of the values used
            extra += f' depth={result.depth}'
        if getattr(result, 'cut', None) is not None:  # safe_v26: a deeper pass dropped at the deadline
            extra += f' cut={result.cut}'
        extra += focus_note
        return chosen, (f'score={combined[chosen]:.2f} PIMC={result.worlds}/{len(value_worlds)} '
                        f'risk={risks[chosen]:.3f}/{risk_worlds} candidates={searched} '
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
        description='Fog of War PIMC bot (safe_v27: v26 + focused deepening)')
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
    log('weights: ' + ' '.join(f'{name}={WEIGHTS[name]:g}' for name in (
        'queen_grab', 'grab_rook', 'grab_minor', 'back_rank', 'rim_knight', 'fog_miss_us',
        'fog_miss_us_capture', 'fog_miss_them', 'pimc_belief_seconds', 'fog_checks', 'opp_model',
        'check_world_weight', 'nosafe_wide', 'nosafe_soft', 'nosafe_kingpen', 'repeat_ev',
        'repeat_reply', 'fog_miss_them_capture', 'workers', 'pos_pst', 'pos_rights', 'pos_queen',
        'pos_rook', 'pos_early', 'pos_shield', 'shield_prospect_k', 'shield_prospect_q', 'cpp_search',
        'cpp_extra', 'deepen', 'deepen_max', 'focus', 'focus_k', 'focus_margin', 'focus_max')))
    # safe_v25 (as safe_v24): load the C++ search before the workers fork, so they inherit it.
    if WEIGHTS['cpp_search']:
        if fastsearch.load():
            log(f'fowcore loaded ({fastsearch.LIBRARY})')
        else:
            log(f'fowcore NOT loaded, Python search ({fastsearch.error()})')

    protocol = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(2, 1)

    global POOL
    if int(WEIGHTS['workers']) > 0 and WEIGHTS['pimc']:
        try:
            # Before 'ready' (15 s of setup time). The workers close the protocol fd.
            POOL = workers.Pool(int(WEIGHTS['workers']), close_fds=(protocol.fileno(),))
            log(f'worker pool: {len(POOL.processes)} processes {POOL.pids()}')
        except Exception:
            log('could not start the worker pool; one core:\n' + traceback.format_exc())
            POOL = None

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
    belief = BeliefTracker(side, max_particles=int(WEIGHTS['particles']),
                           rng=random.Random(rng.random()),
                           keep_reserve=bool(WEIGHTS['keep_reserve']))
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
        tracker.record_move(move)
        if belief is not None:
            belief.record_our_move(move)
        my_moves += 1
        send('move ' + move.uci())
        think = time.monotonic() - started
        stats = (f' depletions={belief.depletions} repairs={belief.repairs} '
                 f'regenerations={belief.regenerations} timeouts={belief.timeouts}'
                 if belief is not None else '')
        log(f'move {my_moves}: {move.uci()} {note} clock={clock:.1f}s '
            f'think={1000 * think:.0f}ms belief={1000 * belief_seconds:.0f}ms{stats}')
        belief_seconds = 0.0
        observation_started = None
        prior_observation_seconds = 0.0


if __name__ == '__main__':
    main()
