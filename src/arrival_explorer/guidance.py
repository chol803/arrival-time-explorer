"""Follow the arrival-time field downhill to the carrot (section 5 of the paper)."""

from __future__ import annotations

import numpy as np

from .grid import Grid


def descend(times: np.ndarray, grid: Grid, start, lookahead: float = 8.0) -> np.ndarray:
    """Integrate eq. (6) from ``start`` and return the path, one point per row.

    The path ends at the *carrot*: where it is ``lookahead`` metres from the start or where it
    meets a source of the wave. It is a single point when no source can be reached.
    """
    step = 0.5 * grid.resolution
    start = np.asarray(start, dtype=float)
    path = [start]
    if not np.isfinite(times[grid.cell(start)]):
        return np.array(path)
    for _ in range(int(20 * lookahead / step)):
        cell = grid.cell(path[-1])
        if times[cell] <= 0.0:
            break
        slope = _slope(times, cell)
        norm = np.linalg.norm(slope)
        if norm == 0.0:
            break
        point = path[-1] - step * slope / norm
        if not np.isfinite(times[grid.cell(point)]):
            # The straight step cuts a corner: go through the lowest neighbour instead.
            point = grid.center(_lowest_neighbor(times, cell))
        path.append(point)
        if np.linalg.norm(point - start) >= lookahead:
            break
    return np.array(path)


def _slope(times: np.ndarray, cell: tuple[int, ...]) -> np.ndarray:
    """Upwind gradient: along each axis only a lower neighbour counts."""
    here = times[cell]
    slope = np.zeros(times.ndim)
    for axis, before, after in _neighbors(times, cell):
        if min(before, after) < here:
            slope[axis] = here - before if before <= after else after - here
    return slope


def _lowest_neighbor(times: np.ndarray, cell: tuple[int, ...]) -> tuple[int, ...]:
    best, lowest = cell, times[cell]
    for axis, before, after in _neighbors(times, cell):
        for side, value in ((-1, before), (1, after)):
            if value < lowest:
                lowest = value
                best = tuple(i + side * (k == axis) for k, i in enumerate(cell))
    return best


def _neighbors(times: np.ndarray, cell: tuple[int, ...]):
    for axis in range(times.ndim):
        index = list(cell)
        values = []
        for side in (-1, 1):
            index[axis] = cell[axis] + side
            inside = 0 <= index[axis] < times.shape[axis]
            values.append(float(times[tuple(index)]) if inside else np.inf)
        yield axis, values[0], values[1]
