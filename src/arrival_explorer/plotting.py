"""Matplotlib figures of an exploration (install with the ``plot`` extra)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .explorer import Exploration, ExplorerConfig, guide
from .field import distance_field, speed_field
from .grid import FREE, OCCUPIED, UNKNOWN, Grid

BLUE, RED, GREEN, INK = "#1565c0", "#c62828", "#2e7d32", "#1a1a1a"
UNKNOWN_COLOR, HIDDEN_WALL = "#d9d9d9", "#a3a3a3"
# The dark end is left out so that paths stay visible on top.
FIELD_COLORS = ListedColormap(plt.get_cmap("Oranges")(np.linspace(0.05, 0.62, 256)))


def _image(ax: Axes, grid: Grid, values: np.ndarray, **options):
    """Draw a 2D array indexed ``[x, y]`` with the origin in the lower left corner."""
    extent = (0, grid.size[0], 0, grid.size[1])
    axes = (1, 0, 2) if values.ndim == 3 else (1, 0)
    return ax.imshow(
        values.transpose(axes), origin="lower", extent=extent, interpolation="nearest", **options
    )


def _mask(ax: Axes, grid: Grid, mask: np.ndarray, color: str) -> None:
    image = np.zeros((*mask.shape, 4))
    image[mask] = to_rgba(color)
    _image(ax, grid, image)


def draw_map(ax: Axes, known: Grid, world: Grid | None = None, unknown: bool = True) -> None:
    """Draw a 2D map. Walls of ``world`` that have not been observed yet appear in grey."""
    if unknown:
        _mask(ax, known, known.cells == UNKNOWN, UNKNOWN_COLOR)
    if world is not None:
        hidden = (world.cells == OCCUPIED) & (known.cells != OCCUPIED)
        _mask(ax, known, hidden, HIDDEN_WALL)
    _mask(ax, known, known.cells == OCCUPIED, INK)
    ax.set(xlim=(0, known.size[0]), ylim=(0, known.size[1]), aspect="equal")


def draw_field(ax: Axes, known: Grid, times: np.ndarray, maximum: float | None = None):
    """Draw an arrival-time field with its level lines."""
    finite = np.isfinite(times)
    maximum = maximum or float(np.percentile(times[finite], 99))
    visible = np.where(finite, np.minimum(times, maximum), np.nan)
    image = _image(ax, known, visible, cmap=FIELD_COLORS, vmin=0, vmax=maximum)
    x, y = (known.resolution * (np.arange(n) + 0.5) for n in times.shape)
    levels = np.linspace(0, maximum, 16)[1:-1]
    ax.contour(x, y, visible.T, levels=levels, colors="white", linewidths=0.6, alpha=0.8)
    return image


def draw_guidance(ax: Axes, known: Grid, path: np.ndarray, sources: np.ndarray) -> None:
    """Draw the wave sources, the descent and the carrot."""
    x, y = (np.argwhere(sources).T + 0.5) * known.resolution
    ax.scatter(x, y, s=9, marker="s", color=RED, lw=0, zorder=4)
    ax.plot(*path.T, color="white", lw=4, zorder=5)
    ax.plot(*path.T, color=INK, lw=2, zorder=5)
    ax.plot(*path[-1], "*", color=RED, ms=17, mec="white", mew=1, zorder=7)
    ax.plot(*path[0], "o", color=BLUE, ms=9, mec="white", mew=1.2, zorder=7)


def plot_fields(
    known: Grid, position, world: Grid | None = None, config: ExplorerConfig | None = None
) -> Figure:
    """The four stages of one decision in a 2D map: map, distance, speed and arrival time."""
    config = config or ExplorerConfig()
    guidance = guide(known, position, config=config, full_field=True)
    if guidance is None:
        raise ValueError("no frontier can be reached from this position")
    distance = distance_field(known)
    speed = speed_field(distance, config.alpha, config.beta, config.epsilon)
    observed = known.cells == FREE
    figure, axes = plt.subplots(1, 4, figsize=(16, 4.4), sharey=True, layout="constrained")
    images = [
        None,
        _image(axes[1], known, np.where(observed, distance, np.nan), cmap="Blues", vmin=0),
        _image(axes[2], known, np.where(observed, speed, np.nan), cmap="Greens", vmin=0, vmax=1),
        draw_field(axes[3], known, guidance.times),
    ]
    titles = ("1. Occupancy grid", "2. Distance $d$ [m]", "3. Speed $F$", "4. Arrival time $T$ [s]")
    for ax, title, image in zip(axes, titles, images, strict=True):
        draw_map(ax, known, world)
        ax.plot(*position, "o", color=BLUE, ms=8, mec="white", mew=1.2)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("x [m]")
        if image is not None:
            figure.colorbar(image, ax=ax, shrink=0.85, pad=0.02)
    x, y = (np.argwhere(guidance.sources).T + 0.5) * known.resolution
    axes[0].scatter(x, y, s=7, marker="s", color=RED, lw=0)
    draw_guidance(axes[3], known, guidance.path, guidance.sources)
    axes[0].set_ylabel("y [m]")
    return figure


def plot_progress(runs: list[Exploration]) -> Figure:
    """Coverage and number of frontier cells over time."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    end = max(run.exploration_time for run in runs)
    time = np.linspace(0, end, 400)
    for ax, name, label in (
        (axes[0], "coverage", "Coverage [%]"),
        (axes[1], "frontier", "Frontier cells"),
    ):
        curves = np.array([np.interp(time, run.time, getattr(run, name)) for run in runs])
        ax.plot(time, curves.T, color=BLUE, lw=0.8, alpha=0.25)
        ax.plot(time, np.median(curves, axis=0), color=BLUE, lw=2.4)
        ax.set(xlabel="Time [s]", ylabel=label, xlim=(0, end), ylim=(0, None))
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    return figure


def plot_flight(run: Exploration) -> Figure:
    """Top view and 3D view of a finished run in a building."""
    known, path = run.known, np.array(run.position)
    explored = np.array(run.time) <= run.exploration_time
    height = known.size[2]
    layer = Grid(known.cells[:, :, known.cells.shape[2] // 2], known.resolution)

    figure = plt.figure(figsize=(12, 5.4), layout="constrained")
    top = figure.add_subplot(1, 2, 1)
    draw_map(top, layer)
    points = top.scatter(*path[explored, :2].T, c=np.array(run.time)[explored], s=14, zorder=4)
    top.plot(*path[~explored, :2].T, "--", color=RED, lw=2, zorder=5)
    top.plot(*path[0, :2], "s", color=GREEN, ms=10, mec="white", zorder=6)
    top.set(xlabel="x [m]", ylabel="y [m]")
    figure.colorbar(points, ax=top, shrink=0.85, label="Time [s]")

    view = figure.add_subplot(1, 2, 2, projection="3d", computed_zorder=False)
    for low, size in _wall_boxes(layer):
        view.bar3d(*low, 0, *size, height, color="#9fb6cd", alpha=0.22, shade=True, zorder=1)
    view.plot(*path[explored].T, color=BLUE, lw=2.4, zorder=5)
    view.plot(*path[~explored].T, "--", color=RED, lw=2, zorder=5)
    view.scatter(*path[0], color=GREEN, marker="s", s=60, zorder=6)
    view.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]", zlim=(0, height))
    view.set_box_aspect((*known.size[:2], 1.4 * height))
    view.view_init(elev=48, azim=-62)
    return figure


def _wall_boxes(layer: Grid):
    """Cover the occupied cells of a floor plan with a few rectangles."""
    left = layer.cells == OCCUPIED
    for i, j in np.argwhere(left):
        if not left[i, j]:
            continue
        wide = long = 1
        while i + wide < left.shape[0] and left[i + wide, j]:
            wide += 1
        while j + long < left.shape[1] and left[i, j + long]:
            long += 1
        if wide >= long:
            long = 1
            while j + long < left.shape[1] and left[i : i + wide, j + long].all():
                long += 1
        else:
            wide = 1
            while i + wide < left.shape[0] and left[i + wide, j : j + long].all():
                wide += 1
        left[i : i + wide, j : j + long] = False
        yield np.array([i, j]) * layer.resolution, np.array([wide, long]) * layer.resolution


def legend_handles() -> list:
    """Legend entries for :func:`draw_map`, :func:`draw_field` and :func:`draw_guidance`."""

    def marker(shape: str, color: str, name: str, size: int = 9) -> Line2D:
        return Line2D([], [], marker=shape, color=color, ls="", mec="white", ms=size, label=name)

    return [
        Patch(color=UNKNOWN_COLOR, label="Unknown"),
        Patch(color=INK, label="Wall"),
        Patch(color=HIDDEN_WALL, label="Unseen wall"),
        Patch(color=RED, label="Frontier"),
        Line2D([], [], color=BLUE, lw=2, label="Flown"),
        Line2D([], [], color=INK, lw=2, label="Descent"),
        marker("*", RED, "Carrot", 15),
        marker("o", BLUE, "Drone"),
    ]
