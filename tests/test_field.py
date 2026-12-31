import numpy as np
import pytest

from arrival_explorer import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    Grid,
    arrival_time,
    descend,
    distance_field,
    frontier_cells,
    speed_field,
)


def open_field(shape):
    return np.ones(shape), np.ones(shape, dtype=bool), np.zeros(shape, dtype=bool)


@pytest.mark.parametrize("shape", [(61, 61), (31, 31, 31)])
def test_arrival_time_is_distance_at_unit_speed(shape):
    speed, passable, sources = open_field(shape)
    centre = tuple(n // 2 for n in shape)
    sources[centre] = True
    times = arrival_time(speed, passable, sources, 0.1)
    offset = np.indices(shape) - np.array(centre).reshape(-1, *[1] * len(shape))
    distance = 0.1 * np.linalg.norm(offset, axis=0)
    assert times[centre] == 0
    assert np.abs(times - distance).max() < 0.25


def test_plane_wave_is_exact():
    speed, passable, sources = open_field((20, 12))
    speed[:] = 0.5
    sources[0] = True
    times = arrival_time(speed, passable, sources, 0.2)
    np.testing.assert_allclose(times, np.arange(20)[:, None] * 0.4 * np.ones((1, 12)))


def test_nearest_source_wins():
    speed, passable, sources = open_field((41, 5))
    sources[0] = sources[-1] = True
    both = arrival_time(speed, passable, sources, 1.0)
    np.testing.assert_allclose(both[:, 2], np.minimum(np.arange(41), 40 - np.arange(41)))


def test_wave_does_not_cross_walls():
    speed, passable, sources = open_field((20, 20))
    passable[10] = False
    sources[0, 0] = True
    times = arrival_time(speed, passable, sources, 1.0)
    assert np.isfinite(times[:10]).all()
    assert np.isinf(times[10:]).all()


def test_stopping_early_keeps_everything_downhill():
    rng = np.random.default_rng(0)
    speed, passable, sources = open_field((60, 60))
    speed = rng.uniform(0.2, 1.0, speed.shape)
    sources[3, 5] = True
    full = arrival_time(speed, passable, sources, 0.2)
    early = arrival_time(speed, passable, sources, 0.2, until=(30, 30))
    downhill = full <= full[30, 30]
    np.testing.assert_array_equal(early[downhill], full[downhill])
    assert np.isinf(early).any()


def test_frontier_is_free_and_touches_unknown():
    cells = np.full((8, 8), UNKNOWN)
    cells[2:6, 2:6] = FREE
    cells[2:6, 2] = OCCUPIED
    frontier = frontier_cells(Grid(cells, 1.0))
    expected = np.zeros((8, 8), dtype=bool)
    expected[2, 3:6] = expected[5, 3:6] = expected[2:6, 5] = True
    np.testing.assert_array_equal(frontier, expected)
    assert not frontier_cells(Grid(cells, 1.0), min_cells=9).any()


def test_distance_and_speed():
    cells = np.zeros((9, 9))
    cells[0] = OCCUPIED
    distance = distance_field(Grid(cells, 0.5))
    np.testing.assert_allclose(distance[:, 4], 0.5 * np.arange(9))
    speed = speed_field(distance, alpha=2.0, beta=2.0, epsilon=0.05)
    np.testing.assert_allclose(speed[:5, 4], [0.05, 0.0625, 0.25, 0.5625, 1.0])
    assert np.isinf(distance_field(Grid(np.zeros((3, 3)), 1.0))).all()
    np.testing.assert_allclose(speed_field(np.array([np.inf])), 1.0)


def test_descent_reaches_the_source_or_the_lookahead():
    speed, passable, sources = open_field((50, 50))
    sources[40, 25] = True
    grid = Grid(np.zeros((50, 50)), 0.2)
    times = arrival_time(speed, passable, sources, 0.2)
    near = descend(times, grid, (6.1, 5.1), lookahead=8.0)
    assert grid.cell(near[-1]) == (40, 25)
    far = descend(times, grid, (1.1, 5.1), lookahead=3.0)
    assert np.linalg.norm(far[-1] - far[0]) == pytest.approx(3.0, abs=0.11)
    values = [times[grid.cell(p)] for p in far]
    assert values[-1] < values[0]
