"""Explore a building in 3D and plot the flight and the finished map."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from arrival_explorer import ExplorerConfig, explore
from arrival_explorer.plotting import plot_flight
from arrival_explorer.scenarios import random_rooms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replan-period", type=float, default=0.5, help="[s]")
    parser.add_argument("--save", type=Path, help="write the figure to this file")
    args = parser.parse_args()

    world = random_rooms(args.seed, size=(40.0, 40.0, 10.0))

    def report(run, _) -> None:
        if len(run.time) % 20 == 0:
            print(f"{run.time[-1]:5.0f} s   {run.frontier[-1]:6d} frontier cells", flush=True)

    config = ExplorerConfig(replan_period=args.replan_period)
    run = explore(world, start=(2.4, 2.4, 1.5), config=config, on_step=report)
    print(f"explored in {run.exploration_time:.0f} s, back home after {run.time[-1]:.0f} s")
    print(f"distance flown {run.path_length:.0f} m")
    print(f"decision time {1e3 * np.median(run.decision_time):.0f} ms (median)")

    figure = plot_flight(run)
    if args.save:
        figure.savefig(args.save, dpi=130)
    else:
        plt.show()


if __name__ == "__main__":
    main()
