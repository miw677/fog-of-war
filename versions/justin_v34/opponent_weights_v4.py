"""Opponent move model fitted on safe_v4 moves (tools/fit_opponent_model.py fit-v4, 2026-11-18). NOT the default model: for mechanism tests only.

Data: 1000 local games in matches/safe_v4_vs_safe_v2_task48*/, only the moves of the side named safe_v4: 51346 positions, 1295273 pseudo-legal moves.
Split by game (test if sha1(game id) % 5 == 0); lambda 0.01 (from the arena fit); EPS picked on the validation part of train (sha1 % 5 == 1).
Held-out test games: ll/move -2.4280 vs uniform -3.1484; top1 0.279, top3 0.473; king attack played 0.129, uniform 0.059, model 0.136. (The arena model on the same games: ll/move -2.5918.)
"""

WEIGHTS = {
    'cap_P': 2.728723,
    'cap_N': 5.725658,
    'cap_B': 5.990638,
    'cap_R': 6.993980,
    'cap_Q': 9.728286,
    'pc_N': -1.726518,
    'pc_B': -1.855532,
    'pc_R': -1.498251,
    'pc_Q': -1.656034,
    'pc_K': -3.147268,
    'check_direct': 1.432729,
    'check_disc': -0.060393,
    'check_capture': -0.806199,
    'check_R': -0.117730,
    'check_Q': -0.037301,
    'dist_king': 0.008608,
    'approach': -0.161079,
    'q_approach': 0.163834,
    'hang': 0.081986,
    'see_loss': -0.722408,
    'escape': 0.017724,
    'from_loss': 0.440008,
    'threat': 0.028715,
    'king_zone': 0.095469,
    'push': -1.871298,
    'double_push': -2.195940,
    'promo_Q': 3.134729,
    'promo_under': -2.296847,
    'castle': 4.503341,
    'forward': -0.104831,
    'center_gain': 0.232613,
    'pawn_center': 0.143630,
    'develop': 1.449365,
    'mobility_gain': -0.058095,
    'suicide': -3.898485,
    'suicide_check': -0.584998,
}
EPS = 0.02
