"""Occupancy grid with free, occupied and unknown cells."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FREE, OCCUPIED, UNKNOWN = 0, 1, 2


@dataclass
class Grid:
    """A 2D or 3D grid whose first cell starts at the origin.

    ``cells`` holds ``FREE``, ``OCCUPIED`` or ``UNKNOWN`` and is indexed ``[x, y]`` or
    ``[x, y, z]``.
    """

    cells: np.ndarray
    resolution: float

    def __post_init__(self) -> None:
        self.cells = np.asarray(self.cells, dtype=np.uint8)
        if self.cells.ndim not in (2, 3):
            raise ValueError("the grid must be 2D or 3D")
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")

    @classmethod
    def unknown_like(cls, other: Grid) -> Grid:
        """An entirely unknown grid with the shape of ``other``."""
        return cls(np.full_like(other.cells, UNKNOWN), other.resolution)

    @property
    def ndim(self) -> int:
        return self.cells.ndim

    @property
    def size(self) -> tuple[float, ...]:
        """Side lengths [m]."""
        return tuple(n * self.resolution for n in self.cells.shape)

    def cell(self, point) -> tuple[int, ...]:
        """Index of the cell that contains ``point``."""
        index = np.floor(np.asarray(point, dtype=float) / self.resolution).astype(int)
        if index.shape != (self.ndim,):
            raise ValueError(f"expected a point with {self.ndim} coordinates")
        if np.any(index < 0) or np.any(index >= self.cells.shape):
            raise ValueError(f"point {tuple(np.asarray(point))} is outside the grid")
        return tuple(int(i) for i in index)

    def center(self, index) -> np.ndarray:
        """Centre of a cell [m]."""
        return (np.asarray(index) + 0.5) * self.resolution
