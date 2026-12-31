"""Frontier, distance, speed and arrival-time fields (sections 1 to 4 of the paper)."""

from __future__ import annotations

from heapq import heappop, heappush

import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt, generate_binary_structure, label

from .grid import FREE, OCCUPIED, UNKNOWN, Grid


def frontier_cells(grid: Grid, min_cells: int = 1) -> np.ndarray:
    """Mask of the free cells that touch an unknown cell through a face, eq. (2).

    Connected groups of fewer than ``min_cells`` cells are dropped.
    """
    unknown = grid.cells == UNKNOWN
    touches_unknown = np.zeros_like(unknown)
    for axis in range(grid.ndim):
        here = [slice(None)] * grid.ndim
        there = [slice(None)] * grid.ndim
        here[axis], there[axis] = slice(1, None), slice(None, -1)
        touches_unknown[tuple(here)] |= unknown[tuple(there)]
        touches_unknown[tuple(there)] |= unknown[tuple(here)]
    frontier = (grid.cells == FREE) & touches_unknown
    if min_cells > 1:
        groups, _ = label(frontier, generate_binary_structure(grid.ndim, grid.ndim))
        sizes = np.bincount(groups.ravel())
        frontier &= sizes[groups] >= min_cells
    return frontier


def distance_field(grid: Grid) -> np.ndarray:
    """Distance from every cell to the nearest observed occupied cell [m], eq. (3)."""
    occupied = grid.cells == OCCUPIED
    if not occupied.any():
        return np.full(grid.cells.shape, np.inf)
    return distance_transform_edt(~occupied, sampling=grid.resolution)


def speed_field(
    distance: np.ndarray, alpha: float = 2.0, beta: float = 2.0, epsilon: float = 0.05
) -> np.ndarray:
    """Fast Marching Square speed, eq. (4).

    The wave travels at full speed beyond ``alpha`` metres from the walls, slows down towards
    them with exponent ``beta`` and never drops below ``epsilon``.
    """
    return np.clip((np.minimum(distance, alpha) / alpha) ** beta, epsilon, 1.0)


def arrival_time(
    speed: np.ndarray,
    passable: np.ndarray,
    sources: np.ndarray,
    resolution: float,
    until: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Solve the Eikonal equation (5) with the Fast Marching Method.

    A wave leaves every cell of the mask ``sources`` at ``T = 0`` and spreads through the mask
    ``passable``. Cells it cannot reach are infinite. With ``until`` the march ends just after
    the wave reaches that cell. Everything downhill of the cell is then exact, and cells the
    wave has not reached yet stay infinite.
    """
    shape = speed.shape if speed.ndim == 3 else (*speed.shape, 1)
    target = -1
    if until is not None:
        target = int(np.ravel_multi_index(until, speed.shape))
    times = _march(
        np.ascontiguousarray(speed, dtype=np.float64).reshape(shape),
        np.ascontiguousarray(passable, dtype=np.bool_).reshape(shape),
        np.flatnonzero(sources & passable),
        float(resolution),
        target,
    )
    return times.reshape(speed.shape)


@njit(cache=True)
def _march(speed, passable, sources, resolution, target):
    nx, ny, nz = speed.shape
    shape = (nx, ny, nz)
    stride = (ny * nz, nz, 1)
    speed, passable = speed.ravel(), passable.ravel()
    times = np.full(speed.size, np.inf)
    accepted = np.zeros(speed.size, dtype=np.bool_)
    heap = [(0.0, np.int64(0)) for _ in range(0)]  # typed for Numba
    for cell in sources:
        times[cell] = 0.0
        heappush(heap, (0.0, np.int64(cell)))

    limit = np.inf
    while heap:
        time, cell = heappop(heap)
        if accepted[cell]:
            continue
        if time > limit:
            break
        accepted[cell] = True
        if cell == target:
            limit = time + 2.0 * resolution
        index = (cell // stride[0], cell // stride[1] % ny, cell % nz)
        for axis in range(3):
            for side in (-1, 1):
                if not 0 <= index[axis] + side < shape[axis]:
                    continue
                neighbor = cell + side * stride[axis]
                if accepted[neighbor] or not passable[neighbor]:
                    continue
                cost = resolution / speed[neighbor]
                candidate = _update(neighbor, times, accepted, shape, stride, cost)
                if candidate < times[neighbor]:
                    times[neighbor] = candidate
                    heappush(heap, (candidate, np.int64(neighbor)))
    for cell in range(times.size):
        if not accepted[cell]:
            times[cell] = np.inf
    return times


@njit(cache=True)
def _update(cell, times, accepted, shape, stride, cost):
    """Godunov upwind solution of the Eikonal equation in one cell."""
    index = (cell // stride[0], cell // stride[1] % shape[1], cell % shape[2])
    low, middle, high = np.inf, np.inf, np.inf
    for axis in range(3):
        upwind = np.inf
        if index[axis] > 0 and accepted[cell - stride[axis]]:
            upwind = times[cell - stride[axis]]
        if index[axis] < shape[axis] - 1 and accepted[cell + stride[axis]]:
            upwind = min(upwind, times[cell + stride[axis]])
        if upwind < low:
            low, middle, high = upwind, low, middle
        elif upwind < middle:
            middle, high = upwind, middle
        elif upwind < high:
            high = upwind
    # Use one axis, then two, then three, as long as the next neighbour is upwind.
    solution = low + cost
    if solution > middle:
        solution = 0.5 * (low + middle + np.sqrt(2 * cost**2 - (low - middle) ** 2))
    if solution > high:
        total = low + middle + high
        squares = low**2 + middle**2 + high**2
        solution = (total + np.sqrt(total**2 - 3 * (squares - cost**2))) / 3
    return solution
