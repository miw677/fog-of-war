"""Optional wider PIMC, isolated from the reviewed v3 search implementation."""
import time

from pimc import Result, SearchExpired


def evaluate(search, moves, extra_moves, worlds, risks, risk_worlds):
    """Grow the candidate set only after catching it up on ALL completed worlds.

    If expansion times out, retain the previous candidate set and its complete
    rounds. No candidate ever wins from a shorter or easier sample of worlds.
    """
    moves = list(moves)
    totals, minima = dict.fromkeys(moves, 0.0), dict.fromkeys(moves, 1.0)
    result = Result({}, risks, risk_worlds=risk_worlds)
    started = time.monotonic()
    expanded = not extra_moves
    try:
        for world in worlds:
            search.check_time()
            board = world.copy(stack=False)
            row = {move: search.world_value(board, move) for move in moves}
            for move, value in row.items():
                totals[move] += value
                minima[move] = min(minima[move], value)
            result.worlds += 1
            if not expanded and result.worlds >= min(
                    len(worlds), max(1, int(search.weights['pimc_expand_rounds']))):
                expanded = True  # At most one attempt per turn.
                elapsed = time.monotonic() - started
                estimate = elapsed * len(extra_moves) / len(moves)
                if search.deadline - time.monotonic() < max(
                        search.weights['pimc_expand_seconds'], 2 * estimate):
                    continue
                new_totals = dict.fromkeys(extra_moves, 0.0)
                new_minima = dict.fromkeys(extra_moves, 1.0)
                for previous in worlds[:result.worlds]:
                    board = previous.copy(stack=False)
                    row = {move: search.world_value(board, move) for move in extra_moves}
                    for move, value in row.items():
                        new_totals[move] += value
                        new_minima[move] = min(new_minima[move], value)
                # Atomic expansion: every candidate now has the same worlds.
                moves += list(extra_moves)
                totals.update(new_totals)
                minima.update(new_minima)
    except SearchExpired:
        result.expired = True
    if result.worlds:
        mean_weight = search.weights['pimc_mean']
        result.values = {move: mean_weight * totals[move] / result.worlds +
                         (1 - mean_weight) * minima[move] for move in moves}
    result.nodes = search.nodes
    return result, moves
