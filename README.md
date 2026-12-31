# arrival-time-explorer

[![Paper](https://img.shields.io/badge/KSAS%202026%20Fall-paper-1f6fb4)](#citation)
[![Python](https://img.shields.io/badge/python-3.10%2B-1f6fb4)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2a9d5c)](LICENSE)

Explore an unknown building without ever choosing where to go. A wave starts from the whole
frontier at once, and the drone follows its arrival time downhill. There are no candidate
goals to score and no weights to balance them, and the same computation brings the drone home.

<p align="center">
  <img src="docs/images/exploration.gif" width="520" alt="A drone explores 16 rooms by descending the arrival-time field and returns to its start">
</p>

This is the reference implementation of *Frontier Arrival-Time Field-Based Autonomous Indoor
Exploration of UAVs* (KSAS Fall Conference, 2026).

## Install

```bash
git clone https://github.com/chol803/arrival-time-explorer.git
cd arrival-time-explorer
pip install -e ".[plot]"
```

The package needs only NumPy, SciPy and [Numba](https://numba.pydata.org). The `plot` extra
adds Matplotlib for the examples.

## Use

Run a complete exploration in a simulated building:

```python
from arrival_explorer import explore
from arrival_explorer.scenarios import random_rooms

run = explore(random_rooms(seed=1), start=(2.4, 2.4))
run.completed, run.returned  # True, True
run.position  # one entry per decision
```

Or ask for a single decision in a map of your own, in 2D or 3D:

```python
from arrival_explorer import Grid, guide

known = Grid(cells, resolution=0.2)  # 0 free, 1 occupied, 2 unknown
guidance = guide(known, position)
if guidance is None:
    guidance = guide(known, position, home=start)  # map complete, fly back
guidance.carrot  # where to fly next
guidance.path  # how to get there
```

| Example | What it shows |
|---|---|
| `python examples/quickstart.py` | One exploration, with plots of a decision and the progress |
| `python examples/animate_exploration.py` | The animation above |
| `python examples/building.py` | A 40 × 40 × 10 m building in 3D |
| `python examples/monte_carlo.py` | Success rate and exploration time over random maps |

## How it works

Every decision runs four steps on the current map.

<p align="center">
  <img src="docs/images/fields.png" width="960" alt="Occupancy grid, distance, speed and arrival time during one decision">
</p>

1. **Frontier.** The frontier $\Gamma$ is the set of free cells that touch an unknown cell.

2. **Speed.** The distance $d$ to the nearest wall sets how fast a wave may travel. It slows
   down near walls, so the quickest way runs through the middle of a passage:

   $$F(x) = \min\left(\max\left(\left(\frac{d(x)}{\alpha}\right)^{\beta}, \varepsilon\right), 1\right)$$

3. **Arrival time.** The Fast Marching Method solves the Eikonal equation for a wave that
   leaves the entire frontier at the same moment:

   $$\lVert \nabla T(x) \rVert F(x) = 1, \qquad T(x) = 0 \text{ on } \Gamma$$

   Each cell keeps the time of the first wave to arrive. Only frontier cells have $T = 0$, so
   going downhill always ends at the frontier.

4. **Carrot.** The drone follows $-\nabla T$ for a lookahead distance $L$. The end of that
   path is the carrot.

When a room is finished, the first wave to arrive comes through a door, and the carrot moves
on to the next room by itself. When no frontier is left, setting $T = 0$ at the start instead
gives the way back.

## Results

Random maps with the default settings, starting with an empty map in one corner.

| Maps | Map completed and back at the start | Exploration time | Flown |
|---|:-:|:-:|:-:|
| 100 floor plans, 40 × 40 m | 100 / 100 | 71 to 126 s | 207 to 281 m |
| 5 buildings, 40 × 40 × 10 m | 5 / 5 | 110 to 139 s | 261 to 291 m |

The drone never came closer than 1.0 m to a wall on the floor plans. One decision there took
4 ms (median) on one CPU core, against a replanning period of 100 ms. The buildings hold
2 million cells and took about 0.3 s per decision, so they were replanned every 0.5 s.

```bash
python examples/monte_carlo.py --maps 100
python examples/monte_carlo.py --maps 5 --height 10 --replan-period 0.5
```

<p align="center">
  <img src="docs/images/building.png" width="860" alt="Flight through a 3D building, coloured by time, with the way back in red">
</p>

## Options

| `ExplorerConfig` | Default | Meaning |
|---|:-:|---|
| `lookahead` | 8.0 | Distance $L$ to the carrot [m] |
| `alpha` | 2.0 | Distance from walls at which the wave reaches full speed [m] |
| `beta` | 2.0 | How sharply the wave slows down near walls |
| `epsilon` | 0.05 | Smallest wave speed |
| `robot_radius` | 0.3 | Cells closer than this to a wall are not entered [m] |
| `min_frontier` | 5 | Smaller groups of frontier cells are ignored |
| `sensor_range` | 10.0 | Range of the simulated LiDAR [m] |
| `replan_period` | 0.1 | Time between decisions [s] |
| `max_speed` | 2.0 | Speed limit of the simulated drone [m/s] |
| `max_acceleration` | 4.0 | Acceleration limit of the simulated drone [m/s²] |

## Limitations

- The drone is a point mass that tracks the descent path. The paper flew trajectories
  optimised inside safe flight corridors, like those of
  [bezier-sfc-planner](https://github.com/chol803/bezier-sfc-planner), so its flight times are
  not directly comparable.
- The LiDAR and the position are free of noise, and nothing in the map moves.
- The nearest frontier in time wins, even if a small leftover elsewhere will cost a detour
  later.
- 3D maps are slower than real time in this Python version.

## Citation

```bibtex
@inproceedings{choi2026arrival,
  author    = {Choi, JiWoong and Lee, Suwon},
  title     = {Frontier Arrival-Time Field-Based Autonomous Indoor Exploration of {UAVs}},
  booktitle = {Proceedings of the KSAS 2026 Fall Conference},
  year      = {2026},
  note      = {In Korean}
}
```

## License

[MIT](LICENSE)
