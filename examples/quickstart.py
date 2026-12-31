"""Explore a random floor plan and plot one decision and the progress."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from arrival_explorer import Grid, Lidar, explore
from arrival_explorer.plotting import plot_fields, plot_progress
from arrival_explorer.scenarios import random_rooms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save", type=Path, help="write the figures to this folder")
    args = parser.parse_args()

    world = random_rooms(args.seed)
    run = explore(world, start=(2.4, 2.4))

    print(f"map complete       {run.completed}")
    print(f"back at the start  {run.returned}")
    print(f"exploration time   {run.exploration_time:.0f} s")
    print(f"distance flown     {run.path_length:.0f} m")
    print(f"decision time      {1e3 * np.median(run.decision_time):.0f} ms (median)")

    # Rebuild the map as it was after 20 s to show what happens inside one decision.
    known, lidar = Grid.unknown_like(world), Lidar(2, world.resolution)
    for position in run.position[:201]:
        lidar.scan(world, position, known)

    figures = {
        "fields": plot_fields(known, run.position[200], world),
        "progress": plot_progress([run]),
    }
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        for name, figure in figures.items():
            figure.savefig(args.save / f"{name}.png", dpi=130)
    else:
        plt.show()


if __name__ == "__main__":
    main()
