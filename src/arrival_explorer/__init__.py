"""Autonomous exploration that follows the arrival time of a wave from the frontier."""

from .explorer import Exploration, ExplorerConfig, Guidance, explore, guide
from .field import arrival_time, distance_field, frontier_cells, speed_field
from .grid import FREE, OCCUPIED, UNKNOWN, Grid
from .guidance import descend
from .lidar import Lidar

__version__ = "1.0.0"

__all__ = [
    "FREE",
    "OCCUPIED",
    "UNKNOWN",
    "Exploration",
    "ExplorerConfig",
    "Grid",
    "Guidance",
    "Lidar",
    "arrival_time",
    "descend",
    "distance_field",
    "explore",
    "frontier_cells",
    "guide",
    "speed_field",
]
