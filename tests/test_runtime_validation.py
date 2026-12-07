from __future__ import annotations

import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from GravMagfft2DGauss.method_name_map import GRAV_PUBLIC_TO_INTERNAL, MAG_PUBLIC_TO_INTERNAL
from Util.runtime_validation import (
    TiltMethodConfigurationError,
    _inspect_raster_aoi,
    assess_external_field_coverage,
    validate_forward_control_params,
    validate_modeling_method_ids,
    validate_measured_field_component_contract,
    validate_required_field_paths,
    validate_tilt_method_contract,
    validate_vertical_grid_contract,
)


def test_public_method_ids_map_to_existing_kernel_ids() -> None:
    assert MAG_PUBLIC_TO_INTERNAL == {
        1: 2,
        2: 4,
        3: 5,
        4: 6,
        5: 7,
        6: 8,
        7: 9,
        8: 10,
        9: 11,
        10: 12,
        11: 13,
    }
    assert GRAV_PUBLIC_TO_INTERNAL == {
        1: 2,
        2: 3,
        3: 4,
        4: 5,
        5: 6,
        6: 7,
        7: 8,
        8: 9,
        9: 10,
    }


def test_validate_modeling_method_ids_accepts_supported_methods() -> None:
    params = {"mag_modeling_methods": [1, 11], "gravi_modeling_methods": [1, 9]}
    validate_modeling_method_ids(params)
    assert params["mag_modeling_methods"] == [1, 11]
    assert params["gravi_modeling_methods"] == [1, 9]


def test_validate_modeling_method_ids_rejects_empty_method_lists() -> None:
    params = {"mag_modeling_methods": [], "gravi_modeling_methods": []}

    with pytest.raises(ValueError, match="Configuration file error.*cannot both be empty"):
        validate_modeling_method_ids(params)


@pytest.mark.parametrize(
    ("key", "method_id"),
    (("mag_modeling_methods", 0), ("mag_modeling_methods", 12), ("gravi_modeling_methods", 10)),
)
def test_validate_modeling_method_ids_rejects_out_of_range_ids(key, method_id) -> None:
    params = {"mag_modeling_methods": [], "gravi_modeling_methods": [], key: [method_id]}
    with pytest.raises(ValueError, match="unsupported method ids"):
        validate_modeling_method_ids(params)


@pytest.mark.parametrize("value", [0, 1, 1.5, "bad", True])
def test_validate_forward_control_params_rejects_invalid_ix(value) -> None:
    with pytest.raises(ValueError, match="Ix"):
        validate_forward_control_params({"Ix": value})


def test_validate_forward_control_params_normalizes_valid_values() -> None:
    params = {"Ix": "4", "fft_workers": "2"}

    validate_forward_control_params(params)

    assert params["Ix"] == 4
    assert params["fft_workers"] == 2


def test_validate_tilt_method_contract_requires_method_1_for_each_requested_field() -> None:
    params = {
        "compute_tilt_products": 1,
        "mag_modeling_methods": [3, 11],
        "gravi_modeling_methods": [1, 9],
    }

    with pytest.raises(TiltMethodConfigurationError, match="mag_modeling_methods"):
        validate_tilt_method_contract(params)


def test_validate_tilt_method_contract_ignores_empty_or_disabled_field_lists() -> None:
    validate_tilt_method_contract(
        {"compute_tilt_products": 1, "mag_modeling_methods": [1], "gravi_modeling_methods": []}
    )
    validate_tilt_method_contract(
        {"compute_tilt_products": 0, "mag_modeling_methods": [11], "gravi_modeling_methods": [9]}
    )


def test_validate_vertical_grid_contract_accepts_exact_layers_and_target() -> None:
    validate_vertical_grid_contract(
        {
            "dz": 50.0,
            "maxz": 5000.0,
            "ztop": 150.0,
            "padding": 20,
            "elevation_modeling": {"target_elevation_m": 80.0},
        }
    )


def test_validate_vertical_grid_contract_rejects_fractional_layer_count() -> None:
    with pytest.raises(ValueError, match="exact multiple"):
        validate_vertical_grid_contract(
            {"dz": 50.0, "maxz": 5025.0, "ztop": 150.0, "padding": 20, "flight_elevation": 80.0}
        )


def test_validate_vertical_grid_contract_rejects_target_above_air_grid() -> None:
    with pytest.raises(ValueError, match="above the highest modeled air-cell center"):
        validate_vertical_grid_contract(
            {"dz": 50.0, "maxz": 5000.0, "ztop": 100.0, "padding": 20, "flight_elevation": 80.0}
        )


def test_validate_required_field_paths_allows_disabled_flags() -> None:
    """Verify no field-path requirement is enforced when both QC flags are disabled."""
    params = {
        "use_and_plot_field_mag": 0,
        "use_and_plot_field_gravi": 0,
    }

    validate_required_field_paths(params, exists_func=lambda _path: False)


def test_validate_required_field_paths_raises_for_missing_mag() -> None:
    """Verify magnetic QC requests require a configured magnetic field path."""
    params = {
        "use_and_plot_field_mag": 1,
        "path_input_mag": "C:/missing/mag.gxf",
    }

    with pytest.raises(FileNotFoundError, match="path_input_mag"):
        validate_required_field_paths(params, exists_func=lambda _path: False)


def test_validate_required_field_paths_raises_for_missing_gravi() -> None:
    """Verify gravity QC requests require a configured gravity field path."""
    params = {
        "use_and_plot_field_gravi": 1,
        "path_input_gravi": "C:/missing/gravi.gxf",
    }

    with pytest.raises(FileNotFoundError, match="path_input_gravi"):
        validate_required_field_paths(params, exists_func=lambda _path: False)


def test_validate_required_field_paths_accepts_existing_mag_and_gravi() -> None:
    """Verify valid magnetic and gravity field paths pass required-path validation."""
    params = {
        "use_and_plot_field_mag": 1,
        "path_input_mag": "C:/data/mag.gxf",
        "use_and_plot_field_gravi": 1,
        "path_input_gravi": "C:/data/gravi.gxf",
    }

    validate_required_field_paths(params, exists_func=lambda _path: True)


def test_validate_measured_field_component_contract_rejects_non_tmi_selector() -> None:
    params = {
        "use_and_plot_field_mag": 1,
        "mag_component_to_plot": 5,
        "mag_modeling_methods": [1, 5],
    }

    with pytest.raises(ValueError, match="mag_component_to_plot"):
        validate_measured_field_component_contract(params)


def test_validate_measured_field_component_contract_rejects_non_gz_selector() -> None:
    params = {
        "use_and_plot_field_gravi": 1,
        "gravi_component_to_plot": 9,
        "gravi_modeling_methods": [1, 9],
    }

    with pytest.raises(ValueError, match="gravi_component_to_plot"):
        validate_measured_field_component_contract(params)


def test_validate_measured_field_component_contract_requires_modeled_method_1_for_mag() -> None:
    params = {
        "use_and_plot_field_mag": 1,
        "mag_component_to_plot": 1,
        "mag_modeling_methods": [5, 11],
    }

    with pytest.raises(ValueError, match="mag_modeling_methods"):
        validate_measured_field_component_contract(params)


def test_validate_measured_field_component_contract_requires_modeled_method_1_for_gravity() -> None:
    params = {
        "use_and_plot_field_gravi": 1,
        "gravi_component_to_plot": 1,
        "gravi_modeling_methods": [4, 9],
    }

    with pytest.raises(ValueError, match="gravi_modeling_methods"):
        validate_measured_field_component_contract(params)


def test_validate_measured_field_component_contract_rejects_field_only_qc() -> None:
    params = {
        "use_and_plot_field_mag": 1,
        "mag_component_to_plot": 1,
        "mag_modeling_methods": [],
        "use_and_plot_field_gravi": 1,
        "gravi_component_to_plot": 1,
        "gravi_modeling_methods": [],
    }

    with pytest.raises(ValueError, match="Field-only magnetic QC is not supported"):
        validate_measured_field_component_contract(params)


def test_assess_external_field_coverage_marks_no_overlap_and_fallback() -> None:
    """Verify no-overlap field coverage enables fallback zero fields and warns clearly."""
    params = {
        "use_and_plot_field_mag": 1,
        "path_input_mag": "C:/data/mag.gxf",
        "default_mag_value": -99999.0,
        "use_and_plot_field_gravi": 0,
        "aoi_minx": 0.0,
        "aoi_miny": 0.0,
        "aoi_maxx": 10.0,
        "aoi_maxy": 10.0,
        "nx": 4,
        "ny": 3,
        "crs": "EPSG:3158",
    }

    def _inspect_no_overlap(_path, **_kwargs):
        """Return a stub field inspector that reports no spatial overlap."""
        return "no_overlap", (100.0, 100.0, 200.0, 200.0), None, None

    warnings = assess_external_field_coverage(params, inspect_fn=_inspect_no_overlap)

    assert len(warnings) == 1
    assert "does not intersect raster bounds" in warnings[0]
    assert params["fieldmag_status"] == "no_overlap"
    assert params["fieldmag_use_fallback_zero"] is True
    assert params["fieldgravi_status"] == "disabled"


def test_assess_external_field_coverage_marks_no_valid_data_and_fallback() -> None:
    """Verify no-valid-data coverage enables fallback zero fields and warns clearly."""
    params = {
        "use_and_plot_field_mag": 0,
        "use_and_plot_field_gravi": 1,
        "path_input_gravi": "C:/data/gravi.gxf",
        "default_gravi_value": -9999.0,
        "minx": 0.0,
        "miny": 0.0,
        "maxx": 20.0,
        "maxy": 20.0,
        "hpadding": 5.0,
        "nx": 4,
        "ny": 3,
        "crs": "EPSG:3158",
    }

    def _inspect_no_valid(_path, **_kwargs):
        """Return a stub field inspector that reports overlap but no valid samples."""
        return "no_valid_data", (0.0, 0.0, 100.0, 100.0), None, None

    warnings = assess_external_field_coverage(params, inspect_fn=_inspect_no_valid)

    assert len(warnings) == 1
    assert "contains no valid gravity samples" in warnings[0]
    assert params["fieldgravi_status"] == "no_valid_data"
    assert params["fieldgravi_use_fallback_zero"] is True
    # AOI should be derived from modeled bounds and hpadding in this test.
    assert params["fieldgravi_aoi_bounds"] == (5.0, 5.0, 15.0, 15.0)


def test_assess_external_field_coverage_rejects_read_error() -> None:
    """Verify unreadable enabled rasters stop instead of silently using zeros."""
    params = {
        "use_and_plot_field_mag": 1,
        "path_input_mag": "C:/data/mag.ers",
        "default_mag_value": -99999.0,
        "use_and_plot_field_gravi": 0,
        "aoi_minx": 0.0,
        "aoi_miny": 0.0,
        "aoi_maxx": 10.0,
        "aoi_maxy": 10.0,
        "nx": 4,
        "ny": 3,
        "crs": "EPSG:3158",
    }

    def _inspect_read_error(_path, **_kwargs):
        return "read_error", None, "missing ERS binary payload", None

    with pytest.raises(RuntimeError, match="missing ERS binary payload"):
        assess_external_field_coverage(params, inspect_fn=_inspect_read_error)


def test_assess_external_field_coverage_ok_has_no_fallback() -> None:
    """Verify valid overlapping coverage leaves fallback-zero flags disabled."""
    params = {
        "use_and_plot_field_mag": 1,
        "path_input_mag": "C:/data/mag.gxf",
        "default_mag_value": -99999.0,
        "use_and_plot_field_gravi": 1,
        "path_input_gravi": "C:/data/gravi.gxf",
        "default_gravi_value": -9999.0,
        "aoi_minx": 0.0,
        "aoi_miny": 0.0,
        "aoi_maxx": 10.0,
        "aoi_maxy": 10.0,
        "nx": 4,
        "ny": 3,
        "crs": "EPSG:3158",
    }

    def _inspect_ok(_path, **_kwargs):
        """Return a stub field inspector that reports valid overlapping coverage."""
        return "ok", (0.0, 0.0, 20.0, 20.0), None, {
            "model_crs": "EPSG:3158",
            "source_crs": "EPSG:3158",
            "source": "embedded",
            "reprojected_to_model_crs": False,
        }

    warnings = assess_external_field_coverage(params, inspect_fn=_inspect_ok)

    assert warnings == []
    assert params["fieldmag_status"] == "ok"
    assert params["fieldmag_use_fallback_zero"] is False
    assert params["fieldgravi_status"] == "ok"
    assert params["fieldgravi_use_fallback_zero"] is False
    assert params["fieldmag_crs_source"] == "embedded"


def test_inspect_raster_aoi_transforms_model_bounds_to_embedded_raster_crs() -> None:
    memory_file = MemoryFile()
    with memory_file.open(
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(10.0, 12.0, 1.0, 1.0),
    ) as dataset:
        dataset.write(np.ones((2, 2), dtype=np.float32), 1)

    model_bounds = transform_bounds("EPSG:4326", "EPSG:3857", 10.0, 10.0, 12.0, 12.0)
    status, _, error, crs_info = _inspect_raster_aoi(
        "memory.tif",
        aoi_bounds=model_bounds,
        valid_min_threshold=-9999.0,
        model_crs="EPSG:3857",
        configured_source_crs=None,
        open_raster_fn=lambda _path: memory_file.open(),
    )

    assert status == "ok"
    assert error is None
    assert crs_info["source"] == "embedded"
    assert crs_info["reprojected_to_model_crs"] is True
    memory_file.close()


def test_assess_external_field_coverage_records_missing_crs_assumption() -> None:
    params = {
        "use_and_plot_field_mag": 1,
        "path_input_mag": "mag.tif",
        "default_mag_value": -9999.0,
        "use_and_plot_field_gravi": 0,
        "aoi_minx": 0.0,
        "aoi_miny": 0.0,
        "aoi_maxx": 10.0,
        "aoi_maxy": 10.0,
        "nx": 2,
        "ny": 2,
        "crs": "EPSG:3158",
    }

    def _inspect_assumed(_path, **_kwargs):
        return "ok", (0.0, 0.0, 10.0, 10.0), None, {
            "model_crs": "EPSG:3158",
            "source_crs": "EPSG:3158",
            "source": "assumed_model_crs",
            "reprojected_to_model_crs": False,
        }

    warnings = assess_external_field_coverage(params, inspect_fn=_inspect_assumed)

    assert len(warnings) == 1
    assert "assuming it is already in model CRS" in warnings[0]
    assert params["fieldmag_crs_source"] == "assumed_model_crs"
    assert params["fieldmag_reprojected_to_model_crs"] is False
