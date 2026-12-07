from __future__ import annotations

import pytest

from Physical_rock_properties.assign_rock_prop import _resolve_grid_shape


def test_resolve_grid_shape_supports_rectangular_spacing() -> None:
    """Verify grid shape resolution honors independent `dx` and `dy` spacing."""
    params = {
        "minx": 1000.0,
        "maxx": 2200.0,
        "miny": 5000.0,
        "maxy": 6200.0,
        "dx": 100.0,
        "dy": 200.0,
    }

    nx, ny = _resolve_grid_shape(params)

    assert nx == 12
    assert ny == 6


def test_resolve_grid_shape_rejects_non_integer_counts() -> None:
    """Verify grid shape resolution rejects spans that do not fit integer samples."""
    params = {
        "minx": 0.0,
        "maxx": 950.0,
        "miny": 0.0,
        "maxy": 1000.0,
        "dx": 100.0,
        "dy": 200.0,
    }

    with pytest.raises(ValueError, match="non-integer nx"):
        _resolve_grid_shape(params)
