"""Runtime validation helpers for config-driven I/O."""

from __future__ import annotations

import os
from typing import Callable

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from GravMagfft2DGauss.method_name_map import (
    GRAV_BASE_FIELD_METHOD_ID,
    MAG_BASE_FIELD_METHOD_ID,
    SUPPORTED_GRAV_METHOD_IDS,
    SUPPORTED_MAG_METHOD_IDS,
)
from Util.crs_utils import resolve_raster_crs
from Util.params_compat import (
    tilt_products_enabled,
    use_and_plot_field_gravi_enabled,
    use_and_plot_field_mag_enabled,
)


class TiltMethodConfigurationError(ValueError):
    """Raised when modeled tilt is requested without its base-field method."""


def validate_modeling_method_ids(params: dict) -> None:
    """Validate and normalize requested forward-model method identifiers."""
    specs = (
        ("mag_modeling_methods", SUPPORTED_MAG_METHOD_IDS),
        ("gravi_modeling_methods", SUPPORTED_GRAV_METHOD_IDS),
    )
    for key, supported in specs:
        raw = params.get(key, [])
        if raw is None:
            raw = []
        if not isinstance(raw, (list, tuple)):
            raise ValueError(f"`{key}` must be a list of integer method ids.")

        normalized: list[int] = []
        for value in raw:
            if isinstance(value, bool):
                raise ValueError(f"`{key}` contains a non-integer method id: {value!r}.")
            try:
                method_id = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"`{key}` contains a non-integer method id: {value!r}.") from exc
            if isinstance(value, float) and not value.is_integer():
                raise ValueError(f"`{key}` contains a non-integer method id: {value!r}.")
            normalized.append(method_id)

        duplicates = sorted({mid for mid in normalized if normalized.count(mid) > 1})
        if duplicates:
            raise ValueError(f"`{key}` contains duplicate method ids: {duplicates}.")
        unsupported = sorted(set(normalized) - supported)
        if unsupported:
            raise ValueError(
                f"`{key}` contains unsupported method ids {unsupported}. "
                f"Supported ids are {sorted(supported)}."
            )
        params[key] = normalized

    if not params["mag_modeling_methods"] and not params["gravi_modeling_methods"]:
        raise ValueError(
            "Configuration file error: `mag_modeling_methods` and "
            "`gravi_modeling_methods` cannot both be empty. Select at least one "
            "supported gravity or magnetic modeling method."
        )


def validate_forward_control_params(params: dict) -> None:
    """Validate controls that would otherwise fail deep in numerical code."""
    raw_ix = params.get("Ix")
    if isinstance(raw_ix, bool):
        raise ValueError(f"`Ix` must be an integer >= 2, got {raw_ix!r}.")
    try:
        ix = int(raw_ix)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"`Ix` must be an integer >= 2, got {raw_ix!r}.") from exc
    if isinstance(raw_ix, float) and not raw_ix.is_integer():
        raise ValueError(f"`Ix` must be an integer >= 2, got {raw_ix!r}.")
    if ix < 2:
        raise ValueError(f"`Ix` must be an integer >= 2, got {ix}.")
    params["Ix"] = ix

    raw_workers = params.get("fft_workers", 1)
    if isinstance(raw_workers, bool):
        raise ValueError(f"`fft_workers` must be an integer >= 1, got {raw_workers!r}.")
    try:
        workers = int(raw_workers)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"`fft_workers` must be an integer >= 1, got {raw_workers!r}.") from exc
    if isinstance(raw_workers, float) and not raw_workers.is_integer():
        raise ValueError(f"`fft_workers` must be an integer >= 1, got {raw_workers!r}.")
    if workers < 1:
        raise ValueError(f"`fft_workers` must be an integer >= 1, got {workers}.")
    params["fft_workers"] = workers


def validate_tilt_method_contract(params: dict) -> None:
    """Require the base-field method for every modeled field that will produce tilt."""
    if not tilt_products_enabled(params):
        return

    missing = []
    required_methods = {
        "mag_modeling_methods": MAG_BASE_FIELD_METHOD_ID,
        "gravi_modeling_methods": GRAV_BASE_FIELD_METHOD_ID,
    }
    for key, required_method in required_methods.items():
        methods = list(params.get(key) or [])
        if methods and required_method not in methods:
            missing.append(key)

    if missing:
        missing_text = ", ".join(f"`{key}`" for key in missing)
        raise TiltMethodConfigurationError(
            "`compute_tilt_products` is set to 1, but modeled tilt requires base-field method 1. "
            f"Method 1 must be activated in {missing_text}."
        )


def validate_vertical_grid_contract(params: dict, *, tolerance: float = 1e-9) -> None:
    """Validate exact earth/air layer counts and forward target elevation."""
    dz = float(params["dz"])
    maxz = float(params["maxz"])
    ztop = float(params.get("ztop", 0.0))
    if not np.isfinite(dz) or dz <= 0:
        raise ValueError(f"`dz` must be finite and > 0, got {dz!r}.")
    if not np.isfinite(maxz) or maxz <= 0:
        raise ValueError(f"`maxz` must be finite and > 0, got {maxz!r}.")
    if not np.isfinite(ztop) or ztop < 0:
        raise ValueError(f"`ztop` must be finite and >= 0, got {ztop!r}.")

    for key, value in (("maxz", maxz), ("ztop", ztop)):
        ratio = value / dz
        if not np.isclose(ratio, round(ratio), rtol=0.0, atol=tolerance):
            raise ValueError(f"`{key}` ({value}) must be an exact multiple of `dz` ({dz}).")

    padding = params.get("padding", 0)
    if isinstance(padding, bool) or not float(padding).is_integer() or int(padding) < 0:
        raise ValueError(f"`padding` must be a non-negative integer, got {padding!r}.")

    elevation_options = params.get("elevation_modeling", {}) or {}
    target = float(elevation_options.get("target_elevation_m", params.get("flight_elevation", 0.0)))
    if not np.isfinite(target) or target < 0:
        raise ValueError(f"Target elevation must be finite and >= 0, got {target!r}.")
    highest_cell_center = ztop - 0.5 * dz
    if target > highest_cell_center + tolerance:
        raise ValueError(
            "Forward target elevation lies above the highest modeled air-cell center: "
            f"target={target}, highest center={highest_cell_center}. Increase `ztop`."
        )


def validate_measured_field_component_contract(params: dict) -> None:
    """
    Validate the measured-field contract used for QC plots and tilt products.

    Contract:
    - `path_input_mag` must contain observed TMI/RTP-like magnetic scalar data.
    - `path_input_gravi` must contain observed Gz gravity data.
    - When measured magnetic field usage is enabled, `mag_component_to_plot` must be 1.
    - When measured gravity field usage is enabled, `gravi_component_to_plot` must be 1.
    - Each enabled measured field must have modeled method 1 for the same modality.
    """
    if use_and_plot_field_mag_enabled(params):
        selected_mag_method = int(params.get("mag_component_to_plot", MAG_BASE_FIELD_METHOD_ID))
        if selected_mag_method != MAG_BASE_FIELD_METHOD_ID:
            raise ValueError(
                "Measured magnetic field QC requires `path_input_mag` to be TMI/RTP and "
                "`mag_component_to_plot` to be 1 (`magnetic_TMI_prism_GaussFFT`)."
            )
        mag_methods = list(params.get("mag_modeling_methods", []))
        if MAG_BASE_FIELD_METHOD_ID not in mag_methods:
            raise ValueError(
                "Field-only magnetic QC is not supported. Measured magnetic field QC requires modeled method 1 "
                "(`magnetic_TMI_prism_GaussFFT`) in `mag_modeling_methods`."
            )

    if use_and_plot_field_gravi_enabled(params):
        selected_grav_method = int(params.get("gravi_component_to_plot", GRAV_BASE_FIELD_METHOD_ID))
        if selected_grav_method != GRAV_BASE_FIELD_METHOD_ID:
            raise ValueError(
                "Measured gravity field QC requires `path_input_gravi` to be Gz and "
                "`gravi_component_to_plot` to be 1 (`gravity_Gz_prism_GaussFFT`)."
            )
        grav_methods = list(params.get("gravi_modeling_methods", []))
        if GRAV_BASE_FIELD_METHOD_ID not in grav_methods:
            raise ValueError(
                "Field-only gravity QC is not supported. Measured gravity field QC requires modeled method 1 "
                "(`gravity_Gz_prism_GaussFFT`) in `gravi_modeling_methods`."
            )


def validate_required_field_paths(params: dict, exists_func=os.path.isfile) -> None:
    """
    Validate required measured-field input paths for enabled field usage flags.

    Raises
    ------
    FileNotFoundError
        If an enabled field flag requires a path that does not exist.
    """
    required_paths: list[tuple[str, str]] = []

    if use_and_plot_field_mag_enabled(params):
        required_paths.append(("path_input_mag", params.get("path_input_mag", "")))

    if use_and_plot_field_gravi_enabled(params):
        required_paths.append(("path_input_gravi", params.get("path_input_gravi", "")))

    for key, path in required_paths:
        if not path or not exists_func(path):
            raise FileNotFoundError(
                f"Required field input file for `{key}` was not found: '{path}'. "
                "Disable the corresponding `use_and_plot_field_*` flag or fix the path in config."
            )


def _resolve_aoi_bounds(params: dict) -> tuple[float, float, float, float]:
    """Return AOI bounds as (minx, miny, maxx, maxy)."""
    if all(key in params for key in ("aoi_minx", "aoi_maxx", "aoi_miny", "aoi_maxy")):
        return (
            float(params["aoi_minx"]),
            float(params["aoi_miny"]),
            float(params["aoi_maxx"]),
            float(params["aoi_maxy"]),
        )

    hpad_x = float(params.get("hpadding_x", params.get("hpadding", 0.0)))
    hpad_y = float(params.get("hpadding_y", params.get("hpadding", 0.0)))
    return (
        float(params["minx"]) + hpad_x,
        float(params["miny"]) + hpad_y,
        float(params["maxx"]) - hpad_x,
        float(params["maxy"]) - hpad_y,
    )


def _boxes_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """Return whether two axis-aligned boxes intersect."""
    a_minx, a_miny, a_maxx, a_maxy = a
    b_minx, b_miny, b_maxx, b_maxy = b
    return not (a_maxx <= b_minx or b_maxx <= a_minx or a_maxy <= b_miny or b_maxy <= a_miny)


def _inspect_raster_aoi(
    path: str,
    *,
    aoi_bounds: tuple[float, float, float, float],
    valid_min_threshold: float | None,
    model_crs,
    configured_source_crs,
    open_raster_fn,
) -> tuple[str, tuple[float, float, float, float] | None, str | None, dict | None]:
    """
    Inspect whether a raster has any valid data in AOI.

    Returns
    -------
    tuple
        (status, raster_bounds, error_message, crs_info)
        status in {"ok", "no_overlap", "no_valid_data", "read_error"}.
    """
    try:
        with open_raster_fn(path) as src:
            resolved_crs = resolve_raster_crs(
                embedded_crs=getattr(src, "crs", None),
                model_crs=model_crs,
                configured_source_crs=configured_source_crs,
            )
            crs_info = resolved_crs.as_dict()
            source_aoi_bounds = aoi_bounds
            if resolved_crs.reprojected_to_model_crs:
                source_aoi_bounds = transform_bounds(
                    resolved_crs.model_crs,
                    resolved_crs.source_crs,
                    *aoi_bounds,
                    densify_pts=21,
                )
            raster_bounds = (
                float(src.bounds.left),
                float(src.bounds.bottom),
                float(src.bounds.right),
                float(src.bounds.top),
            )
            if not _boxes_intersect(source_aoi_bounds, raster_bounds):
                return "no_overlap", raster_bounds, None, crs_info

            left = max(source_aoi_bounds[0], raster_bounds[0])
            bottom = max(source_aoi_bounds[1], raster_bounds[1])
            right = min(source_aoi_bounds[2], raster_bounds[2])
            top = min(source_aoi_bounds[3], raster_bounds[3])
            if left >= right or bottom >= top:
                return "no_overlap", raster_bounds, None, crs_info

            window = from_bounds(left, bottom, right, top, src.transform)
            data = src.read(1, window=window, masked=True)
            if data.size == 0:
                return "no_valid_data", raster_bounds, None, crs_info

            values = np.asarray(data, dtype=float)
            valid = np.isfinite(values)
            if np.ma.isMaskedArray(data):
                valid &= ~np.ma.getmaskarray(data)
            if valid_min_threshold is not None:
                valid &= values > float(valid_min_threshold)

            if not np.any(valid):
                return "no_valid_data", raster_bounds, None, crs_info
            return "ok", raster_bounds, None, crs_info
    except ValueError:
        raise
    except Exception as exc:  # pragma: no cover - exercised via injected inspector in tests
        return "read_error", None, str(exc), None


def assess_external_field_coverage(
    params: dict,
    *,
    open_raster_fn=rasterio.open,
    inspect_fn: Callable[
        ...,
        tuple[str, tuple[float, float, float, float] | None, str | None, dict | None],
    ] = _inspect_raster_aoi,
) -> list[str]:
    """
    Check AOI coverage for enabled external field rasters and set fallback flags.

    For each enabled field source, this sets:
    - `<prefix>_status`: one of {"disabled", "ok", "no_overlap", "no_valid_data"}
    - `<prefix>_use_fallback_zero`: bool
    - `<prefix>_aoi_bounds`: tuple(minx, miny, maxx, maxy)
    - `<prefix>_raster_bounds`: tuple(minx, miny, maxx, maxy) or None
    - `<prefix>_fallback_reason`: optional detail text

    Returns warning messages to be printed/logged by caller. Raster read errors
    are fatal because substituting zeros would produce scientifically invalid
    output without valid measured-field input.
    """
    warnings: list[str] = []
    aoi_bounds = _resolve_aoi_bounds(params)
    model_crs = params["crs"]
    params["model_crs"] = resolve_raster_crs(
        embedded_crs=None,
        model_crs=model_crs,
        configured_source_crs=None,
    ).model_crs.to_string()
    nx = int(params["nx"])
    ny = int(params["ny"])

    field_specs: list[tuple[str, bool, str, float | None, str, object]] = [
        (
            "fieldmag",
            use_and_plot_field_mag_enabled(params),
            str(params.get("path_input_mag", "")),
            float(params.get("default_mag_value")) if "default_mag_value" in params else None,
            "magnetic",
            params.get("field_mag_crs"),
        ),
        (
            "fieldgravi",
            use_and_plot_field_gravi_enabled(params),
            str(params.get("path_input_gravi", "")),
            float(params.get("default_gravi_value")) if "default_gravi_value" in params else None,
            "gravity",
            params.get("field_gravi_crs"),
        ),
    ]

    for prefix, enabled, path, valid_min, field_label, configured_source_crs in field_specs:
        params[f"{prefix}_aoi_bounds"] = aoi_bounds

        if not enabled:
            params[f"{prefix}_status"] = "disabled"
            params[f"{prefix}_use_fallback_zero"] = False
            params[f"{prefix}_raster_bounds"] = None
            params[f"{prefix}_fallback_reason"] = None
            params[f"{prefix}_source_crs"] = None
            params[f"{prefix}_crs_source"] = "disabled"
            params[f"{prefix}_reprojected_to_model_crs"] = False
            continue

        status, raster_bounds, error_message, crs_info = inspect_fn(
            path,
            aoi_bounds=aoi_bounds,
            valid_min_threshold=valid_min,
            model_crs=model_crs,
            configured_source_crs=configured_source_crs,
            open_raster_fn=open_raster_fn,
        )
        if status == "read_error":
            raise RuntimeError(
                f"Could not read enabled {field_label} raster '{path}' for AOI {aoi_bounds}. "
                f"Reason: {error_message}"
            )
        params[f"{prefix}_status"] = status
        params[f"{prefix}_raster_bounds"] = raster_bounds
        params[f"{prefix}_source_crs"] = None if crs_info is None else crs_info["source_crs"]
        params[f"{prefix}_crs_source"] = None if crs_info is None else crs_info["source"]
        params[f"{prefix}_reprojected_to_model_crs"] = bool(
            crs_info is not None and crs_info["reprojected_to_model_crs"]
        )

        if crs_info is not None and crs_info["source"] == "assumed_model_crs":
            warnings.append(
                f"WARNING: {field_label.capitalize()} raster '{path}' has no embedded CRS and no "
                f"configured field CRS; assuming it is already in model CRS {params['model_crs']}."
            )

        if status == "ok":
            params[f"{prefix}_use_fallback_zero"] = False
            params[f"{prefix}_fallback_reason"] = None
            continue

        params[f"{prefix}_use_fallback_zero"] = True
        if status == "no_overlap":
            reason = (
                f"AOI {aoi_bounds} does not intersect raster bounds {raster_bounds} for '{path}'. "
                f"Using zero fallback array ({ny}, {nx})."
            )
        elif status == "no_valid_data":
            reason = (
                f"AOI {aoi_bounds} intersects raster bounds {raster_bounds} but contains no valid "
                f"{field_label} samples in '{path}'. Using zero fallback array ({ny}, {nx})."
            )
        else:
            raise RuntimeError(f"Unexpected {field_label} raster coverage status: {status!r}.")

        params[f"{prefix}_fallback_reason"] = reason
        warnings.append(f"WARNING: {reason}")

    return warnings
