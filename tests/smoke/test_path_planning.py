import pytest

from src.path_planning.grid_path import grid_straight_path

pytestmark = pytest.mark.smoke


def test_straight_path_smoke() -> None:
    path = grid_straight_path((15, 9, 9), (15, 11, 11))
    assert path[0] == (15, 9, 9)
    assert path[-1] == (15, 11, 11)
    assert len(path) >= 3
