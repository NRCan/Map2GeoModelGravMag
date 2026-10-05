from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from Physical_rock_properties import constants
from Physical_rock_properties.assign_rock_prop import (
    _resolve_default_facies_code,
    extract_lf10_code_on_grid,
    generate_gaussian_den,
    generate_gaussian_sus,
    generate_gaussian_sus_from_log_transformed_susc,
)


def _params(value_column: str) -> dict:
    return {
        "value_column": value_column,
        "default_class_properties": {
            "density_mode": "zero_contrast",
            "susceptibility_si": 0.0,
        },
    }


def test_supported_classification_scheme_reserves_zero_for_default() -> None:
    assert constants.lf10_to_number["default"] == 0
    assert _resolve_default_facies_code(_params("10_classes")) == 0


def test_removed_8_class_scheme_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported value_column"):
        _resolve_default_facies_code(_params("8_classes"))


def test_rasterized_geology_row_zero_is_the_southern_cell() -> None:
    """Rasterio's north-up output is converted once to internal south-to-north order."""
    geology = gpd.GeoDataFrame(
        {"LITH_CLASS": ["felint"]},
        geometry=[box(0.0, 0.0, 1.0, 1.0)],
        crs="EPSG:3857",
    )

    grid = extract_lf10_code_on_grid(
        geology,
        constants.lf10_to_number,
        nrows=2,
        ncols=2,
        minx=0.0,
        maxx=2.0,
        miny=0.0,
        maxy=2.0,
        fill_value=constants.lf10_to_number["default"],
    )

    expected = np.array(
        [
            [constants.lf10_to_number["felint"], 0],
            [0, 0],
        ],
        dtype=np.int16,
    )
    np.testing.assert_array_equal(grid, expected)


def test_density_default_is_zero_and_defined_voxels_are_mean_centered() -> None:
    geology = np.array([0, 1, 2, 0], dtype=np.int16)

    density = generate_gaussian_den(geology, _params("10_classes"), sigma_scaler=0.0)

    assert np.all(density[geology == 0] == 0.0)
    assert np.mean(density[geology != 0]) == 0.0
    np.testing.assert_allclose(density, [0.0, -0.03, 0.03, 0.0])


def test_all_default_geology_returns_neutral_properties() -> None:
    geology = np.zeros((2, 3, 2), dtype=np.int16)
    params = _params("10_classes")

    density = generate_gaussian_den(geology, params)
    linear_susceptibility = generate_gaussian_sus(geology, params)
    log_susceptibility = generate_gaussian_sus_from_log_transformed_susc(geology, params)

    assert np.all(density == 0.0)
    assert np.all(linear_susceptibility == 0.0)
    assert np.all(log_susceptibility == 0.0)


def test_linear_susceptibility_leaves_default_at_zero_without_global_shift() -> None:
    geology = np.array([0, 1, 2], dtype=np.int16)

    susceptibility = generate_gaussian_sus(geology, _params("10_classes"), sigma_scaler=0.0)

    np.testing.assert_allclose(susceptibility, [0.0, 0.00408, 0.00812])


def test_log_susceptibility_leaves_default_at_zero_without_global_shift() -> None:
    geology = np.array([0, 1, 2], dtype=np.int16)

    susceptibility = generate_gaussian_sus_from_log_transformed_susc(
        geology,
        _params("10_classes"),
        sigma_scaler=0.0,
    )

    expected = np.array([0.0, 10**-0.05 / 1000.0, 10**0.077 / 1000.0])
    np.testing.assert_allclose(susceptibility, expected)


def test_property_sampling_remains_reproducible_with_fixed_seed() -> None:
    geology = np.array([0, 1, 1, 2, 2], dtype=np.int16)
    params = _params("10_classes")

    np.random.seed(1234)
    first = generate_gaussian_den(geology, params, sigma_scaler=0.35)
    np.random.seed(1234)
    second = generate_gaussian_den(geology, params, sigma_scaler=0.35)

    np.testing.assert_array_equal(first, second)
