"""An ideal omnidirectional range sensor."""

from __future__ import annotations

import numpy as np
from numba import njit

from .grid import FREE, OCCUPIED, Grid


class Lidar:
    """Casts evenly spread rays and writes what they see into a map."""

    def __init__(self, ndim: int, resolution: float, max_range: float = 10.0) -> None:
        self.max_range = max_range
        # Rays end at most half a cell apart, so none of the cells in range is skipped.
        spacing = 0.5 * resolution / max_range
        if ndim == 2:
            angle = np.arange(0.0, 2 * np.pi, spacing)
            self.directions = np.stack([np.cos(angle), np.sin(angle), 0 * angle], axis=1)
        else:
            count = int(4 * np.pi / spacing**2)
            height = 1 - (2 * np.arange(count) + 1) / count
            angle = np.pi * (3 - np.sqrt(5)) * np.arange(count)
            radius = np.sqrt(1 - height**2)
            self.directions = np.stack(
                [radius * np.cos(angle), radius * np.sin(angle), height], axis=1
            )

    def scan(self, world: Grid, position, known: Grid) -> None:
        """Mark the cells of ``world`` visible from ``position`` in ``known``."""
        origin = np.asarray(position, dtype=float) / world.resolution
        if world.ndim == 2:
            origin = np.append(origin, 0.5)
        shape = world.cells.shape if world.ndim == 3 else (*world.cells.shape, 1)
        _cast(
            world.cells.reshape(shape),
            known.cells.reshape(shape),
            origin,
            self.directions,
            self.max_range / world.resolution,
        )


@njit(cache=True)
def _cast(world, known, origin, directions, max_range):
    """Walk every ray from cell to cell until it hits something or runs out of range."""
    for ray in range(len(directions)):
        direction = directions[ray]
        cell = [int(np.floor(origin[k])) for k in range(3)]
        step = [1 if direction[k] > 0 else -1 for k in range(3)]
        delta = [abs(1 / direction[k]) if direction[k] != 0 else np.inf for k in range(3)]
        crossing = [np.inf, np.inf, np.inf]
        for k in range(3):
            if direction[k] > 0:
                crossing[k] = (cell[k] + 1 - origin[k]) * delta[k]
            elif direction[k] < 0:
                crossing[k] = (origin[k] - cell[k]) * delta[k]
        while True:
            if world[cell[0], cell[1], cell[2]] == OCCUPIED:
                known[cell[0], cell[1], cell[2]] = OCCUPIED
                break
            known[cell[0], cell[1], cell[2]] = FREE
            axis = 0
            if crossing[1] < crossing[axis]:
                axis = 1
            if crossing[2] < crossing[axis]:
                axis = 2
            if crossing[axis] > max_range:
                break
            cell[axis] += step[axis]
            if not 0 <= cell[axis] < world.shape[axis]:
                break
            crossing[axis] += delta[axis]
