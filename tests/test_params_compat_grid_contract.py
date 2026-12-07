from __future__ import annotations

import pytest

from Util.params_compat import (
    ensure_requested_field_derivative_methods,
    field_vertical_derivatives_enabled,
    finalize_grid_contract,
    inject_runtime_spatial_params,
    normalize_params,
    tilt_products_enabled,
)


def test_normalize_params_maps_legacy_spacing_and_padding_aliases() -> None:
    """Verify legacy spacing and padding keys are promoted to canonical params."""
    params = {
        "grid_spacing": 50.0,
        "hpadding_m": 500.0,
    }

    out = normalize_params(params)

    assert out["dx"] == 50.0
    assert out["dy"] == 50.0
    assert out["hpadding"] == 500.0


def test_inject_runtime_spatial_params_builds_rectangular_grid_contract() -> None:
    """Verify runtime AOI injection builds rectangular bounds and sample counts."""
    params = {}

    out = inject_runtime_spatial_params(
        params,
        minx=1000.0,
        maxx=2200.0,
        miny=5000.0,
        maxy=6200.0,
        dx=100.0,
        dy=200.0,
        hpadding=400.0,
    )

    # Runtime bounds are AOI bounds; modeled bounds add hpadding on each side.
    assert out["aoi_minx"] == 1000.0
    assert out["aoi_maxx"] == 2200.0
    assert out["aoi_miny"] == 5000.0
    assert out["aoi_maxy"] == 6200.0
    assert out["minx"] == 600.0
    assert out["maxx"] == 2600.0
    assert out["miny"] == 4600.0
    assert out["maxy"] == 6600.0
    assert out["nx"] == 20
    assert out["ny"] == 10
    assert out["hpadding_x"] == 400.0
    assert out["hpadding_y"] == 400.0
    assert out["hpadding_x_samples"] == 4
    assert out["hpadding_y_samples"] == 2
    assert out["grid_axis_order_2d"] == "(ny, nx)"
    assert out["grid_axis_order_3d"] == "(ny, nx, nz)"
    assert out["horizontal_bounds_role"] == "cell_edges"
    assert out["horizontal_coordinate_role"] == "cell_centers"
    assert out["horizontal_y_index_direction"] == "south_to_north"
    assert out["horizontal_grid_registration_version"] == 2


def test_finalize_grid_contract_rejects_non_integer_padding_samples() -> None:
    """Verify horizontal padding must map cleanly to integer cell counts."""
    params = {
        "minx": 0.0,
        "maxx": 960.0,
        "miny": 0.0,
        "maxy": 980.0,
        "dx": 60.0,
        "dy": 70.0,
        "hpadding": 100.0,
    }

    with pytest.raises(ValueError, match="hpadding must map to an integer number of cells"):
        finalize_grid_contract(params, require_bounds=True)


def test_normalize_params_eotvos_defaults_and_validation() -> None:
    """Verify `eotvos` defaults to enabled and rejects invalid values."""
    assert normalize_params({})["eotvos"] == 1
    assert normalize_params({"eotvos": 0})["eotvos"] == 0
    assert normalize_params({"eotvos": "1"})["eotvos"] == 1

    with pytest.raises(ValueError, match="Invalid eotvos value"):
        normalize_params({"eotvos": 2})


def test_normalize_params_derivative_flags_default_to_enabled() -> None:
    """Verify derivative-product flags default to enabled."""
    out = normalize_params({})

    assert out["compute_tilt_products"] == 1
    assert out["compute_field_vertical_derivatives"] == 1
    assert tilt_products_enabled(out) is True
    assert field_vertical_derivatives_enabled(out) is True


@pytest.mark.parametrize(
    "key",
    [
        "set_random_seed",
        "apply_deform_2D",
        "apply_deform_3D",
        "plot_pyvista",
        "save_vtk_file",
        "make_plots",
        "use_log_transformed_susc",
        "use_and_plot_field_mag",
        "use_and_plot_field_gravi",
    ],
)
def test_normalize_params_rejects_invalid_workflow_flags(key: str) -> None:
    with pytest.raises(ValueError, match=f"Invalid {key} value"):
        normalize_params({key: 2})


@pytest.mark.parametrize("key", ["compute_tilt_products", "compute_field_vertical_derivatives"])
def test_normalize_params_rejects_invalid_derivative_flags(key: str) -> None:
    """Verify derivative-product flags must be explicit 0/1 values."""
    with pytest.raises(ValueError, match=f"Invalid {key} value"):
        normalize_params({key: 2})


def test_ensure_requested_field_derivative_methods_appends_bzz_and_gzz() -> None:
    """Verify requested field derivatives append matching modeled vertical derivatives."""
    params = {
        "compute_field_vertical_derivatives": 1,
        "use_and_plot_field_mag": 1,
        "use_and_plot_field_gravi": 1,
        "mag_modeling_methods": [1, 6],
        "gravi_modeling_methods": [1, 4],
    }

    ensure_requested_field_derivative_methods(params)

    assert params["mag_modeling_methods"] == [1, 6, 11]
    assert params["gravi_modeling_methods"] == [1, 4, 9]


def test_ensure_requested_field_derivative_methods_leaves_empty_lists_empty() -> None:
    """Verify field-derivative requests do not force an otherwise-disabled modeled modality on."""
    params = {
        "compute_field_vertical_derivatives": 1,
        "use_and_plot_field_mag": 1,
        "use_and_plot_field_gravi": 1,
        "mag_modeling_methods": [],
        "gravi_modeling_methods": [],
    }

    ensure_requested_field_derivative_methods(params)

    assert params["mag_modeling_methods"] == []
    assert params["gravi_modeling_methods"] == []


@pytest.mark.parametrize("removed_key", ["fuse_agg_field_texture", "fusegravi", "path_to_agg_texture"])
def test_normalize_params_rejects_removed_agg_texture_keys(removed_key: str) -> None:
    """Verify removed AGG texture fusion params fail fast when present."""
    with pytest.raises(ValueError, match="AGG texture fusion has been removed"):
        normalize_params({removed_key: 1})


def test_normalize_params_reads_sampling_mode_from_elevation_modeling() -> None:
    """Verify nested elevation settings populate the canonical sampling mode."""
    params = {
        "elevation_modeling": {
            "sampling_mode": "z_linear_interpolation",
        }
    }

    out = normalize_params(params)

    assert out["sampling_mode"] == "z_linear_interpolation"
    assert out["apply_drape_continuation"] == 0


def test_normalize_params_sets_drape_continuation_for_downward_mode() -> None:
    """Verify downward continuation enables the legacy drape-continuation flag."""
    params = {
        "sampling_mode": "downward_continuation",
    }

    out = normalize_params(params)

    assert out["apply_drape_continuation"] == 1


def test_normalize_params_infers_sampling_mode_from_legacy_apply_drape_extrapolation() -> None:
    """Verify legacy drape extrapolation flags map to downward continuation."""
    params = {
        "apply_drape_extrapolation": 1,
    }

    out = normalize_params(params)

    assert out["sampling_mode"] == "downward_continuation"
    assert out["apply_drape_continuation"] == 1


def test_normalize_params_infers_sampling_mode_from_flat_level_mode() -> None:
    """Verify legacy flat-level mode maps to z-linear interpolation."""
    params = {
        "elevation_modeling": {
            "mode": "flat_level",
        },
    }

    out = normalize_params(params)

    assert out["sampling_mode"] == "z_linear_interpolation"
    assert out["apply_drape_continuation"] == 0


def test_normalize_params_infers_sampling_mode_from_draped_constant_elevation_mode() -> None:
    """Verify legacy draped constant-elevation mode maps to downward continuation."""
    params = {
        "elevation_modeling": {
            "mode": "draped_constant_elevation",
        },
    }

    out = normalize_params(params)

    assert out["sampling_mode"] == "downward_continuation"
    assert out["apply_drape_continuation"] == 1


def test_normalize_params_rejects_conflicting_legacy_and_canonical_sampling_controls() -> None:
    """Verify conflicting legacy and canonical sampling settings raise an error."""
    params = {
        "apply_drape_extrapolation": 1,
        "sampling_mode": "z_linear_interpolation",
    }

    with pytest.raises(ValueError, match="Conflicting elevation sampling controls"):
        normalize_params(params)
