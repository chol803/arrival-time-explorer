"""Random indoor maps."""

from __future__ import annotations

import numpy as np

from .grid import OCCUPIED, Grid


def random_rooms(
    seed: int = 0,
    size: tuple[float, ...] = (40.0, 40.0),
    resolution: float = 0.2,
    min_room: float = 7.0,
    door: tuple[float, float] = (2.0, 3.0),
    wall: float = 0.4,
) -> Grid:
    """Split a rectangle into rooms, with a door in every wall so that all rooms connect.

    Give ``size`` two numbers for a floor plan or three for a building with floor and ceiling.
    """
    rng = np.random.default_rng(seed)
    shape = tuple(round(length / resolution) for length in size)
    thick = max(1, round(wall / resolution))
    room = round(min_room / resolution)
    plan = np.zeros(shape[:2], dtype=np.uint8)
    plan[:thick] = plan[-thick:] = OCCUPIED
    plan[:, :thick] = plan[:, -thick:] = OCCUPIED

    def split(low: tuple[int, int], high: tuple[int, int]) -> None:
        sides = high[0] - low[0], high[1] - low[1]
        axis = 0 if sides[0] >= sides[1] else 1
        if sides[axis] < 2 * room + thick:
            return
        # Plan coordinates as seen along the wall: (across the wall, along the wall).
        view = plan if axis == 0 else plan.T
        first, last = low[1 - axis], high[1 - axis]
        candidates = [
            at
            for at in range(low[axis] + room, high[axis] - room - thick + 1)
            # Both ends must meet a wall and not a door.
            if view[at - 1 : at + thick + 1, [first - 1, last]].all()
        ]
        if not candidates:
            return
        at = int(rng.choice(candidates))
        width = round(rng.uniform(*door) / resolution)
        opening = int(rng.integers(first + thick, last - thick - width + 1))
        view[at : at + thick, first:last] = OCCUPIED
        view[at : at + thick, opening : opening + width] = 0
        corner_high, corner_low = list(high), list(low)
        corner_high[axis], corner_low[axis] = at, at + thick
        split(low, tuple(corner_high))
        split(tuple(corner_low), high)

    split((thick, thick), (shape[0] - thick, shape[1] - thick))
    if len(shape) == 2:
        return Grid(plan, resolution)
    cells = np.repeat(plan[:, :, None], shape[2], axis=2)
    cells[:, :, 0] = cells[:, :, -1] = OCCUPIED
    return Grid(cells, resolution)
