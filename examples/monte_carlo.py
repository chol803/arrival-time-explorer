"""Explore many random maps and report how often the map is completed."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from arrival_explorer import FREE, ExplorerConfig, explore
from arrival_explorer.plotting import plot_progress
from arrival_explorer.scenarios import random_rooms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=int, default=20)
    parser.add_argument("--height", type=float, help="explore buildings of this height in 3D [m]")
    parser.add_argument("--replan-period", type=float, default=0.1, help="[s]")
    parser.add_argument("--save", type=Path, help="write the progress figure to this file")
    args = parser.parse_args()

    size, start = (40.0, 40.0), (2.4, 2.4)
    if args.height:
        size, start = (*size, args.height), (*start, 1.5)
    config = ExplorerConfig(replan_period=args.replan_period)

    runs, clearances = [], []
    for seed in range(args.maps):
        world = random_rooms(seed, size)
        run = explore(world, start, config)
        to_wall = distance_transform_edt(world.cells == FREE) * world.resolution
        clearances.append(min(to_wall[world.cell(p)] for p in run.position))
        runs.append(run)
        seen = np.mean(run.known.cells[world.cells == FREE] == FREE)
        print(
            f"map {seed:3d}  completed {run.completed}  returned {run.returned}  "
            f"free space seen {100 * seen:.2f} %  exploration {run.exploration_time:.0f} s  "
            f"flown {run.path_length:.0f} m",
            flush=True,
        )

    times = [run.exploration_time for run in runs]
    decisions = 1e3 * np.concatenate([run.decision_time for run in runs])
    print(f"completed and returned   {sum(run.returned for run in runs)} / {len(runs)}")
    print(f"exploration time         {min(times):.0f} to {max(times):.0f} s")
    print(f"smallest wall distance   {min(clearances):.2f} m")
    print(
        f"decision time            {np.median(decisions):.0f} ms median, "
        f"{np.percentile(decisions, 95):.0f} ms 95th percentile"
    )
    if args.save:
        plot_progress(runs).savefig(args.save, dpi=130)


if __name__ == "__main__":
    main()
