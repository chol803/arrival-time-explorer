"""Animate an exploration on top of its arrival-time field."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageColor

from arrival_explorer import explore, guide
from arrival_explorer.plotting import (
    BLUE,
    GREEN,
    draw_field,
    draw_guidance,
    draw_map,
    legend_handles,
)
from arrival_explorer.scenarios import random_rooms


def shared_palette(frames: list[Image.Image]) -> Image.Image:
    """One palette for all frames, with a patch of green so that the small marker keeps it."""
    sample = np.hstack([np.asarray(frame) for frame in frames[:: max(1, len(frames) // 6)]])
    sample[:60] = np.array(ImageColor.getrgb(GREEN))
    return Image.fromarray(sample).quantize(160, dither=Image.Dither.NONE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--every", type=float, default=0.8, help="simulated seconds per frame")
    parser.add_argument("--output", type=Path, default=Path("exploration.gif"))
    args = parser.parse_args()

    world = random_rooms(args.seed)
    start = np.array([2.4, 2.4])
    frames: list[Image.Image] = []
    figure, ax = plt.subplots(figsize=(6.4, 7.0), dpi=90)
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.10, top=0.94)
    figure.legend(handles=legend_handles(), loc="lower center", ncols=4, frameon=False)

    def record(run, guidance) -> None:
        if guidance is None or round(run.time[-1] / 0.1) % round(args.every / 0.1):
            return
        position = run.position[-1]
        home = start if run.completed else None
        full = guide(run.known, position, home, full_field=True)
        ax.clear()
        draw_field(ax, run.known, full.times, maximum=80.0)
        draw_map(ax, run.known, world)
        ax.plot(*np.array(run.position).T, color=BLUE, lw=2, zorder=3)
        ax.plot(*start, "s", color=GREEN, ms=9, mec="white", zorder=6)
        draw_guidance(ax, run.known, full.path, full.sources)
        ax.set(xticks=[], yticks=[])
        phase = "Returning home" if run.completed else "Exploring"
        ax.set_title(f"{phase}   {run.time[-1]:5.1f} s", fontsize=13)
        figure.canvas.draw()
        frames.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3]))

    run = explore(world, start, on_step=record)
    palette = shared_palette(frames)
    images = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    durations = [80] * (len(images) - 1) + [2000]
    images[0].save(args.output, save_all=True, append_images=images[1:], duration=durations, loop=0)
    print(f"explored in {run.exploration_time:.0f} s, back home after {run.time[-1]:.0f} s")
    print(f"{len(images)} frames -> {args.output}")


if __name__ == "__main__":
    main()
