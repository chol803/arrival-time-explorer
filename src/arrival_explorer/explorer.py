"""One guidance decision, and the closed loop that repeats it until the map is complete."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from .field import arrival_time, distance_field, frontier_cells, speed_field
from .grid import FREE, UNKNOWN, Grid
from .guidance import descend
from .lidar import Lidar


@dataclass(frozen=True)
class ExplorerConfig:
    """Lengths in metres, times in seconds. The defaults follow the simulations of the paper."""

    lookahead: float = 8.0
    alpha: float = 2.0
    beta: float = 2.0
    epsilon: float = 0.05
    robot_radius: float = 0.3
    min_frontier: int = 5
    sensor_range: float = 10.0
    replan_period: float = 0.1
    max_speed: float = 2.0
    max_acceleration: float = 4.0
    time_limit: float = 600.0


@dataclass(frozen=True)
class Guidance:
    """Result of one decision. ``path`` leads from the vehicle to the ``carrot``."""

    path: np.ndarray
    times: np.ndarray
    sources: np.ndarray

    @property
    def carrot(self) -> np.ndarray:
        return self.path[-1]


def guide(
    known: Grid,
    position,
    home=None,
    config: ExplorerConfig | None = None,
    full_field: bool = False,
) -> Guidance | None:
    """Decide where to fly next in the map ``known``.

    The wave starts at every frontier cell. If ``home`` is given it starts there instead, which
    turns the same computation into a way back. Returns ``None`` when the vehicle cannot reach
    any source, that is, when the exploration is complete.

    The wave stops once it reaches the vehicle unless ``full_field`` is set.
    """
    config = config or ExplorerConfig()
    distance = distance_field(known)
    passable = (known.cells == FREE) & (distance > config.robot_radius)
    if home is None:
        sources = frontier_cells(known, config.min_frontier) & passable
    else:
        sources = np.zeros_like(passable)
        sources[known.cell(home)] = True
    cell = known.cell(position)
    # Overshoot can carry the vehicle slightly into the band around a wall.
    passable[cell] = True
    if not sources.any():
        return None
    speed = speed_field(distance, config.alpha, config.beta, config.epsilon)
    until = None if full_field else cell
    times = arrival_time(speed, passable, sources, known.resolution, until)
    if not np.isfinite(times[cell]):
        return None
    path = descend(times, known, position, config.lookahead)
    if home is not None and known.cell(path[-1]) == known.cell(home):
        # The descent ends somewhere in the cell of the start; finish at the exact point.
        path = np.vstack([path, home])
    return Guidance(path, times, sources)


@dataclass
class Exploration:
    """Record of one run with one entry per decision."""

    known: Grid
    completed: bool = False
    returned: bool = False
    time: list[float] = field(default_factory=list)
    position: list[np.ndarray] = field(default_factory=list)
    velocity: list[np.ndarray] = field(default_factory=list)
    observed: list[int] = field(default_factory=list)
    frontier: list[int] = field(default_factory=list)
    decision_time: list[float] = field(default_factory=list)
    exploration_time: float = float("nan")

    @property
    def coverage(self) -> np.ndarray:
        """Observed cells relative to the final map [%]."""
        return 100.0 * np.array(self.observed) / self.observed[-1]

    @property
    def path_length(self) -> float:
        """Distance flown, including the way back [m]."""
        return float(np.linalg.norm(np.diff(self.position, axis=0), axis=1).sum())


def explore(
    world: Grid,
    start,
    config: ExplorerConfig | None = None,
    on_step: Callable[[Exploration, Guidance | None], None] | None = None,
) -> Exploration:
    """Explore ``world`` from ``start`` with an empty map, then fly back.

    ``on_step`` is called after every decision, for example to record an animation.
    """
    config = config or ExplorerConfig()
    known = Grid.unknown_like(world)
    lidar = Lidar(world.ndim, world.resolution, config.sensor_range)
    run = Exploration(known)
    position = np.asarray(start, dtype=float)
    home, velocity = position.copy(), np.zeros(world.ndim)

    for step in range(int(config.time_limit / config.replan_period)):
        lidar.scan(world, position, known)

        clock = perf_counter()
        guidance = guide(known, position, home if run.completed else None, config)
        if guidance is None and not run.completed:
            run.completed = True
            run.exploration_time = step * config.replan_period
            guidance = guide(known, position, home, config)
        run.decision_time.append(perf_counter() - clock)

        run.time.append(step * config.replan_period)
        run.position.append(position)
        run.velocity.append(velocity)
        run.observed.append(int(np.count_nonzero(known.cells != UNKNOWN)))
        run.frontier.append(
            0 if run.completed or guidance is None else int(np.count_nonzero(guidance.sources))
        )
        if on_step:
            on_step(run, guidance)
        if guidance is None:
            break
        if run.completed and np.linalg.norm(position - home) < world.resolution:
            run.returned = True
            break
        position, velocity = fly(position, velocity, guidance.path, config)
    return run


def fly(
    position: np.ndarray, velocity: np.ndarray, path: np.ndarray, config: ExplorerConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Move a point mass along ``path`` for one replanning period.

    Speed and acceleration are bounded. The mass aims at the point of the path that it needs to
    stop, and slows down so that it can stop at the end of the path.
    """
    substeps = max(1, round(config.replan_period / 0.02))
    dt = config.replan_period / substeps
    limit = config.max_acceleration
    travelled = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    for _ in range(substeps):
        nearest = int(np.argmin(np.linalg.norm(path - position, axis=1)))
        ahead = travelled[nearest] + config.max_speed**2 / (2 * limit)
        target = path[min(int(np.searchsorted(travelled, ahead)), len(path) - 1)]
        remaining = travelled[-1] - travelled[nearest] + np.linalg.norm(path[nearest] - position)
        speed = min(config.max_speed, np.sqrt(limit * remaining))
        offset = target - position
        wanted = speed * offset / max(np.linalg.norm(offset), 1e-9)
        change = wanted - velocity
        change *= min(1.0, limit * dt / max(np.linalg.norm(change), 1e-9))
        velocity = velocity + change
        position = position + dt * velocity
    return position, velocity
