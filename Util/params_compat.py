"""Compatibility helpers for transitioning from nested params to flat keys."""

from __future__ import annotations

import math

from GravMagfft2DGauss.method_name_map import (
    GRAV_VERTICAL_DERIVATIVE_METHOD_ID,
    MAG_VERTICAL_DERIVATIVE_METHOD_ID,
)

LEGACY_NESTED_PARAM_KEYS = ("s3", "flat")
LEGACY_MODE_TO_SAMPLING_MODE = {
    "flat_level": "z_linear_interpolation",
    "z_linear_interpolation": "z_linear_interpolation",
    "downward_continuation": "downward_continuation",
    "drape": "downward_continuation",
    "draped": "downward_continuation",
    "draped_constant_elevation": "downward_continuation",
}

ROCK_PROPERTY_SAMPLING_DEFAULTS = {
    "density": 0.35,
    "magnetic_susceptibility_linear": 0.50,
    "magnetic_susceptibility_log10": 0.35,
}


def _normalize_binary_flag(params: dict, key: str, *, default: int) -> int:
    """Read, validate, and normalize one optional 0/1 config flag."""
    raw_value = params.get(key, default)
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {key} value: {raw_value}. Expected 0 or 1.") from exc
    if value not in (0, 1):
        raise ValueError(f"Invalid {key} value: {raw_value}. Expected 0 or 1.")
    params[key] = value
    return value


def _require_positive_float(params: dict, key: str, *, context: str) -> float:
    """Read, cast, and validate one required positive floating-point parameter."""
    if key not in params:
        raise KeyError(f"{context}: missing required param `{key}`")
    value = float(params[key])
    if value <= 0:
        raise ValueError(f"{context}: `{key}` must be > 0, got {value}")
    return value


def _normalize_nonnegative_float(value: object, *, path: str) -> float:
    """Cast and validate one finite, non-negative configuration value."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid `{path}` value: {value!r}. Expected a finite number >= 0.")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid `{path}` value: {value!r}. Expected a finite number >= 0."
        ) from exc
    if not math.isfinite(normalized) or normalized < 0:
        raise ValueError(
            f"Invalid `{path}` value: {value!r}. Expected a finite number >= 0."
        )
    return normalized


def _normalize_rock_property_sampling(params: dict) -> None:
    """Normalize within-class standard-deviation multipliers for rock properties."""
    section = params.get("rock_property_sampling", {})
    if not isinstance(section, dict):
        raise ValueError("`rock_property_sampling` must be a mapping.")

    density = section.get("density", {})
    if not isinstance(density, dict):
        raise ValueError("`rock_property_sampling.density` must be a mapping.")

    susceptibility = section.get("magnetic_susceptibility", {})
    if not isinstance(susceptibility, dict):
        raise ValueError("`rock_property_sampling.magnetic_susceptibility` must be a mapping.")

    linear = susceptibility.get("linear", {})
    if not isinstance(linear, dict):
        raise ValueError("`rock_property_sampling.magnetic_susceptibility.linear` must be a mapping.")

    log10 = susceptibility.get("log10", {})
    if not isinstance(log10, dict):
        raise ValueError("`rock_property_sampling.magnetic_susceptibility.log10` must be a mapping.")

    key = "within_class_stddev_multiplier"
    density[key] = _normalize_nonnegative_float(
        density.get(key, ROCK_PROPERTY_SAMPLING_DEFAULTS["density"]),
        path=f"rock_property_sampling.density.{key}",
    )
    linear[key] = _normalize_nonnegative_float(
        linear.get(key, ROCK_PROPERTY_SAMPLING_DEFAULTS["magnetic_susceptibility_linear"]),
        path=f"rock_property_sampling.magnetic_susceptibility.linear.{key}",
    )
    log10[key] = _normalize_nonnegative_float(
        log10.get(key, ROCK_PROPERTY_SAMPLING_DEFAULTS["magnetic_susceptibility_log10"]),
        path=f"rock_property_sampling.magnetic_susceptibility.log10.{key}",
    )

    susceptibility["linear"] = linear
    susceptibility["log10"] = log10
    section["density"] = density
    section["magnetic_susceptibility"] = susceptibility
    params["rock_property_sampling"] = section


def _samples_from_span(span: float, spacing: float, axis: str) -> int:
    """Compute integer sample count for one axis from span/spacing."""
    n_float = span / spacing
    n_int = int(round(n_float))
    if n_int <= 0:
        raise ValueError(f"grid contract: computed non-positive sample count on axis {axis}: {n_int}")
    if not math.isclose(n_float, n_int, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(
            "grid contract: non-integer sample count. "
            f"Axis {axis}: span={span}, spacing={spacing}, span/spacing={n_float}"
        )
    return n_int


def _samples_from_padding(padding_m: float, spacing: float, axis: str) -> int:
    """Compute integer padding sample count for one axis from physical padding/spacing."""
    n_float = padding_m / spacing
    n_int = int(round(n_float))
    if not math.isclose(n_float, n_int, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(
            "grid contract: hpadding must map to an integer number of cells on both axes. "
            f"Axis {axis}: hpadding={padding_m}, spacing={spacing}, hpadding/spacing={n_float}"
        )
    return max(0, n_int)


def _sampling_mode_from_legacy_flag(value: object, *, key: str) -> str:
    """Map a legacy continuation toggle to the canonical sampling mode."""
    try:
        flag = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid legacy elevation flag `{key}`={value!r}. Expected 0 or 1."
        ) from exc
    if flag not in (0, 1):
        raise ValueError(
            f"Invalid legacy elevation flag `{key}`={value!r}. Expected 0 or 1."
        )
    return "downward_continuation" if flag == 1 else "z_linear_interpolation"


def _normalize_legacy_sampling_mode(params: dict, elevation_modeling: dict | None) -> None:
    """
    Infer canonical sampling_mode from older saved params and strip legacy aliases.

    Older NPZ files may still carry deprecated elevation keys. Those files should
    continue to load, but conflicting metadata should still fail fast.
    """
    inferred_modes: list[tuple[str, str]] = []

    if "sampling_mode" in params:
        inferred_modes.append(("sampling_mode", str(params["sampling_mode"])))

    legacy_flag_keys = (
        "apply_drape_continuation",
        "apply_drape_extrapolation",
        "apply_vertical_derivative_extrapolation",
    )
    for key in legacy_flag_keys:
        if key in params:
            inferred_modes.append((key, _sampling_mode_from_legacy_flag(params[key], key=key)))

    if isinstance(elevation_modeling, dict):
        if "sampling_mode" in elevation_modeling and "sampling_mode" not in params:
            inferred_modes.append(("elevation_modeling.sampling_mode", str(elevation_modeling["sampling_mode"])))

        legacy_mode = elevation_modeling.get("mode")
        if legacy_mode is not None:
            normalized_mode = LEGACY_MODE_TO_SAMPLING_MODE.get(str(legacy_mode))
            if normalized_mode is None:
                raise ValueError(
                    "Deprecated parameter `elevation_modeling.mode` has an unknown value "
                    f"{legacy_mode!r}. Use `elevation_modeling.sampling_mode` with one of "
                    f"{sorted(set(LEGACY_MODE_TO_SAMPLING_MODE.values()))}."
                )
            inferred_modes.append(("elevation_modeling.mode", normalized_mode))

        for key in ("apply_drape_continuation", "apply_drape_extrapolation"):
            if key in elevation_modeling:
                inferred_modes.append(
                    (f"elevation_modeling.{key}", _sampling_mode_from_legacy_flag(elevation_modeling[key], key=key))
                )

    if inferred_modes:
        unique_modes = {mode for _, mode in inferred_modes}
        if len(unique_modes) > 1:
            details = ", ".join(f"{source}={mode}" for source, mode in inferred_modes)
            raise ValueError(
                "Conflicting elevation sampling controls found in params. "
                f"Resolved modes: {details}. Use only `sampling_mode`."
            )
        params["sampling_mode"] = inferred_modes[0][1]

    for key in legacy_flag_keys:
        params.pop(key, None)
    if isinstance(elevation_modeling, dict):
        elevation_modeling.pop("mode", None)
        elevation_modeling.pop("apply_drape_continuation", None)
        elevation_modeling.pop("apply_drape_extrapolation", None)
        params["elevation_modeling"] = elevation_modeling


def normalize_params(params: dict) -> dict:
    """
    Normalize parameter dictionary to top-level flat keys.

    Supports older/newer saved params where values may be nested under
    ``params["s3"]`` or ``params["flat"]``.
    Existing top-level values always take precedence over nested values.
    """
    if not isinstance(params, dict):
        return params

    for nested_key in LEGACY_NESTED_PARAM_KEYS:
        nested_params = params.get(nested_key)
        if not isinstance(nested_params, dict):
            continue

        for key, value in nested_params.items():
            if key not in params:
                params[key] = value

    if "dx" not in params and "grid_spacing" in params:
        params["dx"] = params["grid_spacing"]
    if "dy" not in params and "grid_spacing" in params:
        params["dy"] = params["grid_spacing"]
    if "hpadding" not in params and "hpadding_m" in params:
        params["hpadding"] = params["hpadding_m"]

    if "use_and_plot_field_mag" not in params and "plotmag" in params:
        params["use_and_plot_field_mag"] = params["plotmag"]
    if "use_and_plot_field_gravi" not in params and "plotgravi" in params:
        params["use_and_plot_field_gravi"] = params["plotgravi"]
    binary_flag_defaults = {
        "set_random_seed": 1,
        "apply_deform_2D": 0,
        "apply_deform_3D": 0,
        "plot_pyvista": 0,
        "save_vtk_file": 0,
        "make_plots": 1,
        "use_log_transformed_susc": 1,
        "use_and_plot_field_mag": 0,
        "use_and_plot_field_gravi": 0,
        "compute_tilt_products": 1,
        "compute_field_vertical_derivatives": 1,
        "eotvos": 1,
        "save_npz_file": 1,
        "add_air_layers": 0,
    }
    for key, default in binary_flag_defaults.items():
        _normalize_binary_flag(params, key, default=default)
    _normalize_rock_property_sampling(params)

    elevation_modeling = params.get("elevation_modeling")
    if isinstance(elevation_modeling, dict):
        if "flight_elevation" not in params and "target_elevation_m" in elevation_modeling:
            params["flight_elevation"] = elevation_modeling["target_elevation_m"]
        if "calc_field_above_ground" not in params and "compute_above_ground_only" in elevation_modeling:
            params["calc_field_above_ground"] = elevation_modeling["compute_above_ground_only"]
    _normalize_binary_flag(params, "calc_field_above_ground", default=1)
    _normalize_legacy_sampling_mode(params, elevation_modeling if isinstance(elevation_modeling, dict) else None)
    deprecated_top_level_keys = (
        "topo",
        "strict_elevation_pairing",
    )
    removed_top_level_keys = (
        "fuse_agg_field_texture",
        "fusegravi",
        "path_to_agg_texture",
    )
    deprecated_nested_elevation_keys = (
        "topo",
    )
    for key in deprecated_top_level_keys:
        if key in params:
            raise ValueError(
                f"Deprecated parameter `{key}` is no longer supported. "
                "Use `elevation_modeling.sampling_mode` as the single elevation control."
            )
    for key in removed_top_level_keys:
        if key in params:
            raise ValueError(
                f"Removed parameter `{key}` is no longer supported. "
                "AGG texture fusion has been removed from the modeling pipeline."
            )
    if isinstance(elevation_modeling, dict):
        for key in deprecated_nested_elevation_keys:
            if key in elevation_modeling:
                raise ValueError(
                    f"Deprecated parameter `elevation_modeling.{key}` is no longer supported. "
                    "Use `elevation_modeling.sampling_mode` as the single elevation control."
                )

    sampling_mode = str(params.get("sampling_mode", "downward_continuation"))
    valid_sampling_modes = {
        "downward_continuation",
        "z_linear_interpolation",
    }
    if sampling_mode not in valid_sampling_modes:
        raise ValueError(
            f"Invalid sampling_mode: {sampling_mode}. "
            f"Expected one of {sorted(valid_sampling_modes)}."
        )
    params["sampling_mode"] = sampling_mode
    params["apply_drape_continuation"] = 1 if sampling_mode == "downward_continuation" else 0

    if "dx" in params and "dy" in params:
        finalize_grid_contract(params, require_bounds=False)

    return params


def use_and_plot_field_mag_enabled(params: dict) -> bool:
    """Return whether field mag should be loaded, co-deformed with geology, and plotted."""
    return bool(params.get("use_and_plot_field_mag", params.get("plotmag", 0)))


def use_and_plot_field_gravi_enabled(params: dict) -> bool:
    """Return whether field gravity should be loaded, co-deformed with geology, and plotted."""
    return bool(params.get("use_and_plot_field_gravi", params.get("plotgravi", 0)))


def tilt_products_enabled(params: dict) -> bool:
    """Return whether tilt-derived products should be computed and saved."""
    return bool(params.get("compute_tilt_products", 1))


def field_vertical_derivatives_enabled(params: dict) -> bool:
    """Return whether field vertical-derivative products should be computed and saved."""
    return bool(params.get("compute_field_vertical_derivatives", 1))


def ensure_requested_field_derivative_methods(params: dict) -> None:
    """
    Ensure modeled vertical-derivative methods exist when matching field derivatives are requested.

    This only augments an already-enabled modeled modality; empty method lists stay empty.
    """
    if not field_vertical_derivatives_enabled(params):
        return

    mag_methods = list(params.get("mag_modeling_methods", []))
    grav_methods = list(params.get("gravi_modeling_methods", []))

    if (
        use_and_plot_field_mag_enabled(params)
        and len(mag_methods) > 0
        and MAG_VERTICAL_DERIVATIVE_METHOD_ID not in mag_methods
    ):
        mag_methods.append(MAG_VERTICAL_DERIVATIVE_METHOD_ID)
    if (
        use_and_plot_field_gravi_enabled(params)
        and len(grav_methods) > 0
        and GRAV_VERTICAL_DERIVATIVE_METHOD_ID not in grav_methods
    ):
        grav_methods.append(GRAV_VERTICAL_DERIVATIVE_METHOD_ID)

    params["mag_modeling_methods"] = mag_methods
    params["gravi_modeling_methods"] = grav_methods


def inject_runtime_spatial_params(
    params: dict,
    *,
    minx: float,
    maxx: float,
    miny: float,
    maxy: float,
    dx: float,
    dy: float,
    hpadding: float | None = None,
) -> dict:
    """
    Inject runtime spatial/grid args and finalize the canonical grid contract.

    Runtime convention:

    - Input bounds (`minx/maxx/miny/maxy`) represent the user AOI (no horizontal padding).
    - Internal modeling bounds (`params["minx"...]`) expand AOI by `hpadding` on each side.
    """
    aoi_minx = float(minx)
    aoi_maxx = float(maxx)
    aoi_miny = float(miny)
    aoi_maxy = float(maxy)
    params["aoi_minx"] = aoi_minx
    params["aoi_maxx"] = aoi_maxx
    params["aoi_miny"] = aoi_miny
    params["aoi_maxy"] = aoi_maxy
    params["dx"] = dx
    params["dy"] = dy
    if hpadding is not None:
        params["hpadding"] = hpadding
    hpad = float(params.get("hpadding", 0.0))
    params["minx"] = aoi_minx - hpad
    params["maxx"] = aoi_maxx + hpad
    params["miny"] = aoi_miny - hpad
    params["maxy"] = aoi_maxy + hpad
    finalize_grid_contract(params, require_bounds=True)
    return params


def finalize_grid_contract(params: dict, *, require_bounds: bool) -> dict:
    """
    Finalize canonical grid parameters used across the pipeline.

    Canonical contract:

    - 2D arrays use axis order `(ny, nx)`.
    - 3D arrays use axis order `(ny, nx, nz)`.
    - Horizontal min/max bounds are outer cell edges.
    - Cell centres are half a cell inside those bounds.
    - Array axis 0 increases from south to north.
    - `hpadding` is a single physical padding distance (meters) applied to both axes.
      Sample counts can differ: `hpadding_x_samples != hpadding_y_samples` when `dx != dy`.
    """
    if "dx" not in params and "grid_spacing" in params:
        params["dx"] = params["grid_spacing"]
    if "dy" not in params and "grid_spacing" in params:
        params["dy"] = params["grid_spacing"]

    dx = _require_positive_float(params, "dx", context="grid contract")
    dy = _require_positive_float(params, "dy", context="grid contract")

    params["grid_axis_order_2d"] = "(ny, nx)"
    params["grid_axis_order_3d"] = "(ny, nx, nz)"
    params["horizontal_bounds_role"] = "cell_edges"
    params["horizontal_coordinate_role"] = "cell_centers"
    params["horizontal_y_index_direction"] = "south_to_north"
    params["horizontal_grid_registration_version"] = 2

    has_bounds = all(key in params for key in ("minx", "maxx", "miny", "maxy"))
    if require_bounds and not has_bounds:
        raise KeyError("grid contract: missing one or more bounds among minx/maxx/miny/maxy")

    if has_bounds:
        minx = float(params["minx"])
        maxx = float(params["maxx"])
        miny = float(params["miny"])
        maxy = float(params["maxy"])
        if maxx <= minx or maxy <= miny:
            raise ValueError(
                "grid contract: invalid bounds. "
                f"Got minx={minx}, maxx={maxx}, miny={miny}, maxy={maxy}"
            )
        span_x = maxx - minx
        span_y = maxy - miny
        params["nx"] = _samples_from_span(span_x, dx, "x")
        params["ny"] = _samples_from_span(span_y, dy, "y")

    if "hpadding_m" in params and "hpadding" not in params:
        params["hpadding"] = params["hpadding_m"]

    if "hpadding" in params:
        hpadding = float(params["hpadding"])
        if hpadding < 0:
            raise ValueError(f"grid contract: `hpadding` must be >= 0, got {hpadding}")
        params["hpadding_x"] = hpadding
        params["hpadding_y"] = hpadding
        params["hpadding_x_samples"] = _samples_from_padding(hpadding, dx, "x")
        params["hpadding_y_samples"] = _samples_from_padding(hpadding, dy, "y")

    return params
