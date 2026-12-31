import numpy as np
import pytest
from scipy.ndimage import label

from arrival_explorer import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    ExplorerConfig,
    Grid,
    Lidar,
    explore,
    guide,
)
from arrival_explorer.scenarios import random_rooms

START = (2.4, 2.4)


@pytest.mark.parametrize("seed", range(20))
def test_all_rooms_are_connected(seed):
    _, regions = label(random_rooms(seed).cells == FREE)
    assert regions == 1


def test_lidar_sees_the_room_but_not_through_walls():
    cells = np.zeros((40, 40))
    cells[[0, 20, -1]] = OCCUPIED
    cells[:, [0, -1]] = OCCUPIED
    world = Grid(cells, 0.2)
    known = Grid.unknown_like(world)
    Lidar(2, 0.2).scan(world, (2.0, 4.0), known)
    np.testing.assert_array_equal(known.cells[1:20, 1:39], FREE)
    np.testing.assert_array_equal(known.cells[20, 1:39], OCCUPIED)
    np.testing.assert_array_equal(known.cells[21:], UNKNOWN)


def test_lidar_range():
    world = Grid(np.zeros((100, 100)), 0.2)
    known = Grid.unknown_like(world)
    Lidar(2, 0.2, max_range=5.0).scan(world, (10.0, 10.0), known)
    x, y = (np.argwhere(known.cells == FREE).T + 0.5) * 0.2
    assert np.hypot(x - 10, y - 10).max() == pytest.approx(5.0, abs=0.2)


def test_explores_everything_and_returns():
    world = random_rooms(0, size=(24.0, 24.0))
    run = explore(world, START)
    assert run.completed and run.returned
    free = world.cells == FREE
    assert np.mean(run.known.cells[free] == FREE) > 0.999
    np.testing.assert_allclose(run.position[-1], START, atol=0.2)
    assert run.coverage[-1] == 100
    assert all(world.cells[world.cell(p)] == FREE for p in run.position)


def test_speed_and_acceleration_limits():
    config = ExplorerConfig(max_speed=1.5, max_acceleration=3.0)
    run = explore(random_rooms(1, size=(20.0, 20.0)), START, config)
    velocity = np.array(run.velocity)
    assert np.linalg.norm(velocity, axis=1).max() <= 1.5 + 1e-9
    change = np.linalg.norm(np.diff(velocity, axis=0), axis=1)
    assert change.max() <= 3.0 * config.replan_period + 1e-9


def test_explores_a_building():
    world = random_rooms(2, size=(16.0, 16.0, 4.0), resolution=0.4, min_room=6.0, wall=0.4)
    run = explore(world, (*START, 1.5), ExplorerConfig(replan_period=0.5))
    assert run.completed and run.returned


def test_guide_has_nothing_to_do_in_a_complete_map():
    world = random_rooms(0, size=(20.0, 20.0))
    assert guide(world, START) is None
    way_back = guide(world, (15.0, 15.0), home=START)
    np.testing.assert_allclose(guide(world, (2.5, 2.5), home=START).carrot, START)
    assert np.isfinite(way_back.times[world.cell((15.0, 15.0))])


def test_point_outside_the_grid():
    with pytest.raises(ValueError, match="outside"):
        explore(random_rooms(0), (-1.0, 2.0))
