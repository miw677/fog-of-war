"""Optional wider PIMC, isolated from the reviewed v3 search implementation."""
import time

from pimc import Result, SearchExpired, completed_share, equal_weights, world_pairs


def evaluate(search, moves, extra_moves, worlds, risks, risk_worlds):
    """Grow the candidate set only after catching it up on ALL completed worlds.

    If expansion times out, retain the previous candidate set and its complete
    rounds. No candidate ever wins from a shorter or easier sample of worlds.

    safe_v5: worlds are (board, weight) pairs (plain boards weigh 1); the mean part is
    the weighted mean over the completed worlds, exactly as Search.evaluate. Rows come from
    search.world_row, so with search.reuse a repeated world is searched only once.
    """
    pairs = world_pairs(worlds)
    uniform = equal_weights(pairs)
    moves = list(moves)
    totals, minima = dict.fromkeys(moves, 0.0), dict.fromkeys(moves, float("inf"))  # safe_v15: values may exceed 1
    mass = 0.0
    result = Result({}, risks, risk_worlds=risk_worlds)
    started = time.monotonic()
    expanded = not extra_moves
    try:
        for world, weight in pairs:
            search.check_time()
            row = search.world_row(world, moves)
            for move, value in row.items():
                totals[move] += value if uniform else weight * value
                minima[move] = min(minima[move], value)
            mass += weight
            result.worlds += 1
            if not expanded and result.worlds >= min(
                    len(pairs), max(1, int(search.weights['pimc_expand_rounds']))):
                expanded = True  # At most one attempt per turn.
                elapsed = time.monotonic() - started
                estimate = elapsed * len(extra_moves) / len(moves)
                if search.deadline - time.monotonic() < max(
                        search.weights['pimc_expand_seconds'], 2 * estimate):
                    continue
                new_totals = dict.fromkeys(extra_moves, 0.0)
                new_minima = dict.fromkeys(extra_moves, float("inf"))  # safe_v15
                for previous, previous_weight in pairs[:result.worlds]:
                    row = search.world_row(previous, extra_moves)
                    for move, value in row.items():
                        new_totals[move] += value if uniform else previous_weight * value
                        new_minima[move] = min(new_minima[move], value)
                # Atomic expansion: every candidate now has the same worlds.
                moves += list(extra_moves)
                totals.update(new_totals)
                minima.update(new_minima)
    except SearchExpired:
        result.expired = True
    if result.worlds:
        mean_weight = search.weights['pimc_mean']
        denominator = result.worlds if uniform or not mass > 0 else mass
        result.values = {move: mean_weight * totals[move] / denominator +
                         (1 - mean_weight) * minima[move] for move in moves}
    result.mass = completed_share(pairs, result.worlds)
    result.nodes = search.nodes
    return result, moves
