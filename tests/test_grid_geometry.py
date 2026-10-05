from __future__ import annotations

import numpy as np
import pytest

from Util.grid_geometry import cell_centers_from_edges, horizontal_cell_centers


def test_rectangular_world_grid_centres_are_half_a_cell_inside_edges() -> None:
    x, y = horizontal_cell_centers(
        {
            "minx": 100.0,
            "maxx": 160.0,
            "miny": 1000.0,
            "maxy": 1120.0,
            "dx": 20.0,
            "dy": 40.0,
            "nx": 3,
            "ny": 3,
        }
    )

    np.testing.assert_allclose(x, [110.0, 130.0, 150.0])
    np.testing.assert_allclose(y, [1020.0, 1060.0, 1100.0])


def test_cell_centres_reject_count_inconsistent_with_edge_span() -> None:
    with pytest.raises(ValueError, match="integer multiple"):
        cell_centers_from_edges(0.0, 100.0, 20.0, count=4, axis_name="x")
