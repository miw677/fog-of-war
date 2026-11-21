"""Whole-turn clock targets. No wall-clock reads in the allocation formula."""


def deterministic(weights):
    # Task 4.4's existing driver lifts these v3 caps instead of passing a mode.
    return bool(weights['deterministic']) or all(
        weights[name] >= 1e9 for name in
        ('pimc_seconds', 'pimc_turn_seconds', 'pimc_clock_fraction', 'pimc_belief_seconds'))


def move_budget(remaining, increment, weights):
    """A rolling horizon avoids betting the clock on a predicted ending move."""
    remaining, increment = max(0.0, remaining), max(0.0, increment)
    ceiling = max(0.0, weights['time_max_move'])
    if remaining < weights['time_low_clock']:
        target = weights['time_fast_seconds']
    else:
        target = ((remaining - weights['time_reserve']) /
                  max(1.0, weights['time_moves_left']) +
                  weights['time_increment_fraction'] * increment)
        target = max(weights['time_min_move'], target)
    # At extremely small clocks, even the fast target must shrink.
    return max(0.0, min(target, ceiling,
                        remaining * weights['time_clock_fraction']))
