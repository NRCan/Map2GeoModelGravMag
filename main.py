"""Run the end-to-end synthetic geology and gravimetric/magnetic workflow."""

import argparse
import logging
import time
import uuid
import yaml

import geopandas as gpd
import numpy as np

from Physical_rock_properties.assign_rock_prop import (
    ConfigurationFileError,
    assign_modeling_lithofacies,
    generate_gaussian_den,
    generate_gaussian_sus,
    generate_gaussian_sus_from_log_transformed_susc,
    validate_rock_type_coding_swaps,
)
from Plotting import plot
from GridUtil import gridutil, postprocess
from shape_to_3D import shape_to_3D
from GravMagfft2DGauss import gravmagfft2dgauss, GravMagUtil
from GravMagfft2DGauss.method_name_map import (
    GRAV_BASE_FIELD_METHOD_ID,
    GRAV_METHOD_NAMES,
    MAG_BASE_FIELD_METHOD_ID,
    MAG_METHOD_NAMES,
)
from Util.params_compat import (
    ensure_requested_field_derivative_methods,
    field_vertical_derivatives_enabled,
    normalize_params,
    inject_runtime_spatial_params,
    finalize_grid_contract,
    tilt_products_enabled,
    use_and_plot_field_gravi_enabled,
    use_and_plot_field_mag_enabled,
)
from Util.grid_geometry import horizontal_cell_centers
from Util.npz_io import save_npz
from Util.path_utils import build_output_path
from Util.random_utils import configure_random_seed
from Util.runtime_validation import (
    TiltMethodConfigurationError,
    validate_required_field_paths,
    assess_external_field_coverage,
    validate_measured_field_component_contract,
    validate_forward_control_params,
    validate_modeling_method_ids,
    validate_tilt_method_contract,
    validate_vertical_grid_contract,
)


def get_args() -> argparse.Namespace:
    """Parse command-line arguments for one preprocessing/modeling run."""
    parser = argparse.ArgumentParser(description="Parameters for preprocessing workflow.")
    parser.add_argument("--config", "-c", type=str, required=True, help="yaml config file")
    parser.add_argument("--minx", type=float, required=True, help="AOI min x coordinate (without horizontal padding)")
    parser.add_argument("--maxx", type=float, required=True, help="AOI max x coordinate (without horizontal padding)")
    parser.add_argument("--miny", type=float, required=True, help="AOI min y coordinate (without horizontal padding)")
    parser.add_argument("--maxy", type=float, required=True, help="AOI max y coordinate (without horizontal padding)")
    parser.add_argument(
        "--grid_spacing",
        type=float,
        required=False,
        help="deprecated alias for isotropic spacing (`dx=dy=grid_spacing`)",
    )
    parser.add_argument("--dx", type=float, required=False, help="horizontal grid spacing in x (m)")
    parser.add_argument("--dy", type=float, required=False, help="horizontal grid spacing in y (m)")
    parser.add_argument(
        "--hpadding",
        type=float,
        required=True,
        help="horizontal padding distance (m), applied to both x and y around the AOI",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        required=False,
        help="optional per-run seed overriding config random_seed (useful for batch arrays)",
    )
    return parser.parse_args()


def _resolve_runtime_sampling(args: argparse.Namespace) -> tuple[float, float]:
    """Resolve runtime horizontal sampling with backward compatibility."""
    using_explicit = args.dx is not None or args.dy is not None
    using_legacy = args.grid_spacing is not None

    if using_explicit:
        if args.dx is None or args.dy is None:
            raise ValueError("Both --dx and --dy must be provided together.")
        if using_legacy and (args.grid_spacing != args.dx or args.grid_spacing != args.dy):
            raise ValueError(
                "Conflicting spacing arguments: either use --dx/--dy or use --grid_spacing, "
                "or set all three to the same value."
            )
        return float(args.dx), float(args.dy)

    if using_legacy:
        spacing = float(args.grid_spacing)
        return spacing, spacing

    raise ValueError("Missing spacing arguments. Provide --dx/--dy or --grid_spacing.")


def _load_params(args: argparse.Namespace) -> dict:
    """Load, normalize, and augment YAML parameters with runtime grid settings."""
    with open(args.config, "r") as stream:
        params = yaml.safe_load(stream)
    if not isinstance(params, dict):
        raise ConfigurationFileError(
            "Configuration file error: the YAML document must contain a top-level mapping."
        )
    validate_rock_type_coding_swaps(params)
    params = normalize_params(params)
    dx, dy = _resolve_runtime_sampling(args)
    params = inject_runtime_spatial_params(
        params,
        minx=args.minx,
        maxx=args.maxx,
        miny=args.miny,
        maxy=args.maxy,
        dx=dx,
        dy=dy,
        hpadding=args.hpadding,
    )
    if getattr(args, "random_seed", None) is not None:
        params["set_random_seed"] = 1
        params["random_seed"] = args.random_seed
    finalize_grid_contract(params, require_bounds=True)
    validate_vertical_grid_contract(params)
    validate_forward_control_params(params)
    return params


def _configure_random_seed(params: dict) -> None:
    """Seed Python and NumPy and record the effective seed for replay."""
    configure_random_seed(params)


def _setup_logging(params: dict) -> str:
    """Configure file logging for the current run and return the unique run id."""
    unik_filename = uuid.uuid4().hex
    logfile = build_output_path(params["path_output"], f"{unik_filename}.log")
    logging.basicConfig(filename=str(logfile), level=logging.INFO, filemode="w", format="%(message)s")
    logging.info("Input parameters (config.yaml):")
    for key, val in params.items():
        logging.info("  %s: %s", key, val)
    return unik_filename


def _generate_magnetic_susceptibility(three_d_lf10: np.ndarray, params: dict) -> np.ndarray:
    """Sample the magnetic susceptibility volume using the configured property mode."""
    susceptibility_sampling = params["rock_property_sampling"]["magnetic_susceptibility"]
    multiplier_key = "within_class_stddev_multiplier"
    if params["use_log_transformed_susc"] == 1:
        return generate_gaussian_sus_from_log_transformed_susc(
            geological_array=three_d_lf10,
            params=params,
            sigma_scaler=susceptibility_sampling["log10"][multiplier_key],
        )
    if params["use_log_transformed_susc"] == 0:
        return generate_gaussian_sus(
            geological_array=three_d_lf10,
            params=params,
            sigma_scaler=susceptibility_sampling["linear"][multiplier_key],
        )
    raise ValueError(
        f"use_log_transformed_susc must be 0 or 1, got {params['use_log_transformed_susc']}"
    )


def _generate_density(three_d_lf10: np.ndarray, params: dict) -> np.ndarray:
    """Sample the density volume using the configured within-class variability."""
    multiplier = params["rock_property_sampling"]["density"]["within_class_stddev_multiplier"]
    return generate_gaussian_den(
        geological_array=three_d_lf10,
        params=params,
        sigma_scaler=multiplier,
    )


def _run_forward_fields(
    density: np.ndarray | None,
    magsus: np.ndarray | None,
    geom: dict,
    fi: float,
    fd: float,
    tf: float,
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Run gravity and magnetic forward modeling for the enabled method lists."""
    grav_methods = list(params.get("gravi_modeling_methods", []))
    mag_methods = list(params.get("mag_modeling_methods", []))

    if len(grav_methods) > 0:
        if density is None:
            raise ValueError("density model is required when gravi_modeling_methods is non-empty")
        params["modeling"] = 2
        simgravfields = gravmagfft2dgauss.gravmagfft2dgauss(
            density,
            geom["xtopo"],
            geom["ytopo"],
            geom["zdrape"],
            geom["Ddrape"],
            geom["iddrape"],
            fi,
            fd,
            tf,
            geom["x"],
            geom["y"],
            geom["z"],
            geom["nx"],
            geom["ny"],
            geom["nz_forward"],
            geom["xc"],
            geom["yc"],
            geom["zc"],
            geom["X2d"],
            geom["Y2d"],
            params,
        )
        logging.info("simgravfields shape: %s", np.shape(simgravfields))
    else:
        simgravfields = np.zeros((0, int(geom["ny"]), int(geom["nx"])), dtype=np.float32)
        logging.info("gravi_modeling_methods is empty; skipping gravity forward modeling.")

    if len(mag_methods) > 0:
        if magsus is None:
            raise ValueError("susceptibility model is required when mag_modeling_methods is non-empty")
        params["modeling"] = 1
        simmagfields = gravmagfft2dgauss.gravmagfft2dgauss(
            magsus,
            geom["xtopo"],
            geom["ytopo"],
            geom["zdrape"],
            geom["Ddrape"],
            geom["iddrape"],
            fi,
            fd,
            tf,
            geom["x"],
            geom["y"],
            geom["z"],
            geom["nx"],
            geom["ny"],
            geom["nz_forward"],
            geom["xc"],
            geom["yc"],
            geom["zc"],
            geom["X2d"],
            geom["Y2d"],
            params,
        )
        logging.info("simmagfields shape: %s", np.shape(simmagfields))
    else:
        simmagfields = np.zeros((0, int(geom["ny"]), int(geom["nx"])), dtype=np.float32)
        logging.info("mag_modeling_methods is empty; skipping magnetic forward modeling.")
    return simgravfields, simmagfields


def _prepare_magnetic_fields(
    params: dict,
    geom: dict,
    simmagfields: np.ndarray,
    field_mag: np.ndarray | None,
    field_mag_valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Prepare modeled and observed magnetic grids plus QC derivatives and tilt."""
    if not use_and_plot_field_mag_enabled(params):
        return simmagfields, None, None, None

    if field_mag is None:
        if params.get("fieldmag_use_fallback_zero", False):
            field_mag = np.zeros((geom["ny"], geom["nx"]), dtype=np.float32)
            field_mag_valid_mask = np.zeros((geom["ny"], geom["nx"]), dtype=bool)
        else:
            # Legacy fallback if upstream did not provide deformed field mag.
            field_mag, field_mag_valid_mask = gridutil.GetFieldDataWithMask(
                params,
                params["path_input_mag"],
                params.get("default_mag_value", -99999.0),
                field_kind="magnetic",
            )

    field_mag = np.asarray(field_mag, dtype=float).copy()
    supplied_mask = field_mag_valid_mask is not None
    if supplied_mask:
        valid_mask = np.asarray(field_mag_valid_mask, dtype=bool) & np.isfinite(field_mag)
    else:
        valid_mask = np.isfinite(field_mag) & (field_mag > params.get("default_mag_value", -99999.0))
    fill_value = float(np.mean(field_mag[valid_mask])) if np.any(valid_mask) else 0.0
    field_mag[~np.isfinite(field_mag)] = fill_value
    if not supplied_mask:
        field_mag[~valid_mask] = fill_value

    fieldmag = GravMagUtil.butterworth_lowpass_nan_safe(field_mag, 0.5, fill="mean", restore_nan=False)
    field_bzz = None
    fieldmag_tilt = None
    if field_vertical_derivatives_enabled(params):
        _, _, field_bzz = GravMagUtil.gradient_filters(geom["nx"], geom["ny"], geom["dx"], geom["dy"], fieldmag)
        field_bzz = GravMagUtil.butterworth_lowpass_nan_safe(field_bzz, 0.5, fill="mean", restore_nan=False)
    if tilt_products_enabled(params):
        fieldmag_tilt, _ = GravMagUtil.Tilt_filter(geom["nx"], geom["ny"], geom["dx"], geom["dy"], fieldmag)
        fieldmag_tilt = GravMagUtil.butterworth_lowpass_nan_safe(fieldmag_tilt, 0.5, fill="mean", restore_nan=False)

    fieldmag = np.where(valid_mask, fieldmag, np.nan)
    if field_bzz is not None:
        field_bzz = np.where(valid_mask, field_bzz, np.nan)
    if fieldmag_tilt is not None:
        fieldmag_tilt = np.where(valid_mask, fieldmag_tilt, np.nan)
    return simmagfields, fieldmag, field_bzz, fieldmag_tilt


def _prepare_gravity_fields(
    params: dict,
    geom: dict,
    simgravfields: np.ndarray,
    field_gravi: np.ndarray | None,
    field_gravi_valid_mask: np.ndarray | None = None,
):
    """Prepare modeled and observed gravity grids plus QC derivatives and tilt."""
    if not use_and_plot_field_gravi_enabled(params):
        return simgravfields, None, None, None

    if field_gravi is None:
        if params.get("fieldgravi_use_fallback_zero", False):
            field_gravi = np.zeros((geom["ny"], geom["nx"]), dtype=np.float32)
            field_gravi_valid_mask = np.zeros((geom["ny"], geom["nx"]), dtype=bool)
        else:
            # Legacy fallback if upstream did not provide deformed field gravity.
            field_gravi, field_gravi_valid_mask = gridutil.GetFieldDataWithMask(
                params,
                params["path_input_gravi"],
                params.get("default_gravi_value", -99999.0),
                field_kind="gravity",
            )

    field_gravi = np.asarray(field_gravi, dtype=float).copy()
    supplied_mask = field_gravi_valid_mask is not None
    if supplied_mask:
        valid_mask = np.asarray(field_gravi_valid_mask, dtype=bool) & np.isfinite(field_gravi)
    else:
        valid_mask = np.isfinite(field_gravi) & (field_gravi > params.get("default_gravi_value", -99999.0))
    fill_value = float(np.mean(field_gravi[valid_mask])) if np.any(valid_mask) else 0.0
    field_gravi[~np.isfinite(field_gravi)] = fill_value
    if not supplied_mask:
        field_gravi[~valid_mask] = fill_value

    fieldgravi = GravMagUtil.butterworth_lowpass_nan_safe(field_gravi, 0.5, fill="mean", restore_nan=False)
    field_gzz = None
    fieldgravi_tilt = None
    if field_vertical_derivatives_enabled(params):
        _, _, field_gzz = GravMagUtil.gradient_filters(geom["nx"], geom["ny"], geom["dx"], geom["dy"], fieldgravi)
        field_gzz = GravMagUtil.butterworth_lowpass_nan_safe(field_gzz, 0.5, fill="mean", restore_nan=False)
    if tilt_products_enabled(params):
        fieldgravi_tilt, _ = GravMagUtil.Tilt_filter(
            geom["nx"], geom["ny"], geom["dx"], geom["dy"], fieldgravi
        )
        fieldgravi_tilt = GravMagUtil.butterworth_lowpass_nan_safe(fieldgravi_tilt, 0.2, fill="mean", restore_nan=False)

    fieldgravi = np.where(valid_mask, fieldgravi, np.nan)
    if field_gzz is not None:
        field_gzz = np.where(valid_mask, field_gzz, np.nan)
    if fieldgravi_tilt is not None:
        fieldgravi_tilt = np.where(valid_mask, fieldgravi_tilt, np.nan)
    return simgravfields, fieldgravi, field_gzz, fieldgravi_tilt

def _build_tiltmaps(simgrav_tilt, fieldgravi_tilt, fieldmag_tilt):
    """Stack available tilt maps into a single `(3, ny, nx)` array for plotting."""
    if all(v is not None for v in [simgrav_tilt, fieldgravi_tilt, fieldmag_tilt]):
        h, w = simgrav_tilt.shape
        tilt_maps = np.zeros((3, h, w), dtype=np.float32)
        tilt_maps[0] = simgrav_tilt
        tilt_maps[1] = fieldgravi_tilt
        tilt_maps[2] = fieldmag_tilt
        return tilt_maps
    return None


def _build_modeled_method_name_map(params: dict) -> dict:
    """Build compact method-id -> method-name mapping for modeled outputs."""
    grav_methods = params.get("gravi_modeling_methods", [])
    mag_methods = params.get("mag_modeling_methods", [])
    return {
        "gravity": {int(mid): GRAV_METHOD_NAMES.get(int(mid), f"gravity_method{mid}") for mid in grav_methods},
        "magnetic": {int(mid): MAG_METHOD_NAMES.get(int(mid), f"magnetic_method{mid}") for mid in mag_methods},
    }

def _compute_and_lowpass_tilt(nx: int, ny: int, dx: float, dy: float, field2d: np.ndarray):
    """Compute a tilt derivative and apply the repo-standard low-pass smoothing."""
    tilt, _ = GravMagUtil.Tilt_filter(nx, ny, dx, dy, field2d)
    tilt = GravMagUtil.butterworth_lowpass_nan_safe(tilt, 0.67, fill="mean", restore_nan=True)
    return tilt


def _compute_modeled_tilt_or_nan(
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    modeled_fields: np.ndarray,
    method_ids: list[int],
    label: str,
) -> np.ndarray:
    """Compute tilt from the modeled base field, or return a NaN map when unavailable."""
    if not isinstance(modeled_fields, np.ndarray) or modeled_fields.ndim < 3 or modeled_fields.shape[0] == 0:
        logging.info("No modeled %s components selected; storing NaN tilt map.", label)
        return np.full((ny, nx), np.nan, dtype=np.float32)
    base_method_id = (
        MAG_BASE_FIELD_METHOD_ID if label == "magnetic" else GRAV_BASE_FIELD_METHOD_ID
    )
    try:
        method_index = list(method_ids).index(base_method_id)
    except ValueError as exc:
        raise TiltMethodConfigurationError(
            f"Cannot compute modeled {label} tilt: method {base_method_id} must be activated."
        ) from exc
    return _compute_and_lowpass_tilt(nx, ny, dx, dy, modeled_fields[method_index, :, :])


def _first_layer_or_nan(field3d: np.ndarray | None, ny: int, nx: int) -> np.ndarray:
    """Extract first depth slice, or return NaN map when unavailable."""
    if isinstance(field3d, np.ndarray) and field3d.ndim == 3 and field3d.shape[2] > 0:
        return np.asarray(field3d[..., 0], dtype=np.float32)
    return np.full((ny, nx), np.nan, dtype=np.float32)


def _full_volume_or_nan(field3d: np.ndarray | None, shape: tuple[int, int, int]) -> np.ndarray:
    """Return full 3D field, or a NaN volume with the requested shape."""
    if isinstance(field3d, np.ndarray) and field3d.ndim == 3:
        return field3d
    return np.full(shape, np.nan, dtype=np.float32)


def _resolve_output_grid_mode(params: dict) -> str:
    """Resolve whether to save surface slices or full cropped 3D grids."""
    mode = str(params.get("save_output_grid_mode", "2d")).strip().lower()
    if mode not in {"2d", "3d"}:
        raise ValueError(
            f"Invalid save_output_grid_mode: {params.get('save_output_grid_mode')!r}. Expected '2d' or '3d'."
        )
    params["save_output_grid_mode"] = mode
    return mode


def _build_npz_payload(
    *,
    params: dict,
    cropped: dict,
    geom: dict,
    replay_2D,
    seed_3d: int,
    modeled_method_name_map: dict,
    has_grav_methods: bool,
    has_mag_methods: bool,
) -> tuple[dict, dict]:
    """Build pickle-free arrays and metadata for a model NPZ export."""
    save_mode = _resolve_output_grid_mode(params)
    cropped_3d = cropped["cropped_3d"]
    cropped_lf10 = cropped_3d["three_d_lf10"]
    saved_shape_2d = cropped_lf10.shape[:2]

    x_coords = np.asarray(geom["x_cell_centers"], dtype=float)
    y_coords = np.asarray(geom["y_cell_centers"], dtype=float)
    z_coords = np.asarray(geom["zc"], dtype=float)
    x_coords_cropped = x_coords[cropped["crop_slice_x"]]
    y_coords_cropped = y_coords[cropped["crop_slice_y"]]

    if x_coords.size != int(geom["nx"]) or y_coords.size != int(geom["ny"]):
        raise ValueError(
            "Horizontal cell-centre coordinates do not match model dimensions: "
            f"len(x)={x_coords.size}, nx={geom['nx']}, "
            f"len(y)={y_coords.size}, ny={geom['ny']}."
        )
    if x_coords_cropped.size != saved_shape_2d[1] or y_coords_cropped.size != saved_shape_2d[0]:
        raise ValueError(
            "Cropped horizontal coordinates do not match exported array dimensions: "
            f"coordinates=({y_coords_cropped.size}, {x_coords_cropped.size}), "
            f"array={saved_shape_2d}."
        )

    nz_earth = int(geom["nz_earth"])
    nz_forward = int(geom["nz_forward"])
    n_air_layers = int(geom["n_air_layers"])
    crop_z_start = n_air_layers
    crop_z_stop = crop_z_start + nz_earth
    z_coords_cropped = z_coords[crop_z_start:crop_z_stop]

    if cropped_lf10.shape[2] != nz_earth:
        raise ValueError(
            "Earth-only lithology depth does not match nz_earth: "
            f"volume has {cropped_lf10.shape[2]} layers, nz_earth={nz_earth}."
        )
    if z_coords_cropped.size != nz_earth:
        raise ValueError(
            "Earth-only z-coordinate count does not match nz_earth: "
            f"coordinates have {z_coords_cropped.size} layers, nz_earth={nz_earth}."
        )

    if save_mode == "3d":
        lf10_saved = cropped_lf10
        density_saved = _full_volume_or_nan(cropped_3d["density"], cropped_lf10.shape)
        susc_saved = _full_volume_or_nan(cropped_3d["magsus"], cropped_lf10.shape)
    else:
        lf10_saved = cropped_lf10[..., 0]
        density_saved = _first_layer_or_nan(cropped_3d["density"], int(saved_shape_2d[0]), int(saved_shape_2d[1]))
        susc_saved = _first_layer_or_nan(cropped_3d["magsus"], int(saved_shape_2d[0]), int(saved_shape_2d[1]))

    arrays = {
        "lf10_3D": lf10_saved,
        "density_3D": density_saved,
        "susc_3D": susc_saved,
        "gravfields": cropped["cropped_gravfields"],
        "magfields": cropped["cropped_magfields"],
        "x_coords": x_coords,
        "y_coords": y_coords,
        "z_coords": z_coords,
        "x_coords_cropped": x_coords_cropped,
        "y_coords_cropped": y_coords_cropped,
        "z_coords_cropped": z_coords_cropped,
    }
    optional_arrays = {
        "simgrav_tilt": cropped["cropped_2d"]["simgrav_tilt"],
        "simmag_tilt": cropped["cropped_2d"]["simmag_tilt"],
        "fieldmag": cropped["fieldmag"],
        "fieldmag_bzz": cropped["field_bzz"],
        "fieldmag_tilt": cropped["fieldmag_tilt"],
        "fieldgravi": cropped["fieldgravi"],
        "fieldgravi_gzz": cropped["field_gzz"],
        "fieldgravi_tilt": cropped["fieldgravi_tilt"],
        "fieldmag_valid_mask": cropped.get("fieldmag_valid_mask"),
        "fieldgravi_valid_mask": cropped.get("fieldgravi_valid_mask"),
    }
    arrays.update({name: value for name, value in optional_arrays.items() if value is not None})

    modeled_methods = {
        field_kind: [
            {"id": int(method_id), "name": str(method_name)}
            for method_id, method_name in method_names.items()
        ]
        for field_kind, method_names in modeled_method_name_map.items()
    }
    metadata = {
        "params": params,
        "replay_2d": replay_2D,
        "seed_3d": int(seed_3d),
        "modeled_methods": modeled_methods,
        "available_arrays": sorted(arrays),
        "fieldmag_quantity": "tmi",
        "fieldgravi_quantity": "gz",
        "fieldmag_compare_method": MAG_BASE_FIELD_METHOD_ID,
        "fieldgravi_compare_method": GRAV_BASE_FIELD_METHOD_ID,
        "model_crs": params.get("model_crs", params.get("crs")),
        "fieldmag_source_crs": params.get("fieldmag_source_crs"),
        "fieldmag_crs_source": params.get("fieldmag_crs_source"),
        "fieldmag_reprojected_to_model_crs": np.bool_(
            params.get("fieldmag_reprojected_to_model_crs", False)
        ),
        "fieldgravi_source_crs": params.get("fieldgravi_source_crs"),
        "fieldgravi_crs_source": params.get("fieldgravi_crs_source"),
        "fieldgravi_reprojected_to_model_crs": np.bool_(
            params.get("fieldgravi_reprojected_to_model_crs", False)
        ),
        "nx": int(geom["nx"]),
        "ny": int(geom["ny"]),
        "dx": float(geom["dx"]),
        "dy": float(geom["dy"]),
        "dz": float(geom["dz"]),
        "ztop": float(params["ztop"]),
        "hpadding": float(params["hpadding"]),
        "hpadding_x": float(params.get("hpadding_x", params["hpadding"])),
        "hpadding_y": float(params.get("hpadding_y", params["hpadding"])),
        "hpadding_x_samples": int(cropped["pad_x"]),
        "hpadding_y_samples": int(cropped["pad_y"]),
        "aoi_minx": float(params.get("aoi_minx", params["minx"] + params["hpadding"])),
        "aoi_maxx": float(params.get("aoi_maxx", params["maxx"] - params["hpadding"])),
        "aoi_miny": float(params.get("aoi_miny", params["miny"] + params["hpadding"])),
        "aoi_maxy": float(params.get("aoi_maxy", params["maxy"] - params["hpadding"])),
        "crop_x_start": int(cropped["pad_x"]),
        "crop_x_stop": int(geom["nx"] - cropped["pad_x"]),
        "crop_y_start": int(cropped["pad_y"]),
        "crop_y_stop": int(geom["ny"] - cropped["pad_y"]),
        "crop_z_start": crop_z_start,
        "crop_z_stop": crop_z_stop,
        "nx_cropped": int(cropped_lf10.shape[1]),
        "ny_cropped": int(cropped_lf10.shape[0]),
        "nz_cropped": int(cropped_lf10.shape[2]),
        "horizontal_bounds_role": "cell_edges",
        "horizontal_coordinate_role": "cell_centers",
        "horizontal_y_index_direction": "south_to_north",
        "horizontal_grid_registration_version": 2,
        "save_output_grid_mode": save_mode,
        "has_gravity_model": bool(has_grav_methods),
        "has_magnetic_model": bool(has_mag_methods),
        "has_density_model": bool(has_grav_methods and (cropped_3d["density"] is not None)),
        "has_susc_model": bool(has_mag_methods and (cropped_3d["magsus"] is not None)),
        "has_simgrav_tilt": bool(cropped["cropped_2d"]["simgrav_tilt"] is not None),
        "has_simmag_tilt": bool(cropped["cropped_2d"]["simmag_tilt"] is not None),
        "has_valid_fieldmag_data": bool(
            isinstance(cropped.get("fieldmag_valid_mask"), np.ndarray)
            and np.any(cropped["fieldmag_valid_mask"])
        ),
        "has_valid_fieldgravi_data": bool(
            isinstance(cropped.get("fieldgravi_valid_mask"), np.ndarray)
            and np.any(cropped["fieldgravi_valid_mask"])
        ),
    }
    return arrays, metadata


def main():
    """Execute the end-to-end synthetic geology, property, modeling, and export workflow."""
    start = time.time()
    args = get_args()
    params = _load_params(args)
    _resolve_output_grid_mode(params)
    unik_filename = _setup_logging(params)

    mag_methods = params.get("mag_modeling_methods") or []
    gravi_methods = params.get("gravi_modeling_methods") or []
    params["mag_modeling_methods"] = list(mag_methods)
    params["gravi_modeling_methods"] = list(gravi_methods)
    ensure_requested_field_derivative_methods(params)
    validate_modeling_method_ids(params)
    validate_tilt_method_contract(params)

    has_grav_methods = len(params["gravi_modeling_methods"]) > 0
    has_mag_methods = len(params["mag_modeling_methods"]) > 0
    validate_measured_field_component_contract(params)
    validate_required_field_paths(params)
    coverage_warnings = assess_external_field_coverage(params)
    for message in coverage_warnings:
        print(message)
        logging.warning(message)
    _configure_random_seed(params)

    gdf = gpd.read_file(params["infile"]).to_crs(params["crs"])
    minx, maxx = params["minx"], params["maxx"]
    miny, maxy = params["miny"], params["maxy"]
    dx, dy, dz = params["dx"], params["dy"], params["dz"]
    maxz = params["maxz"]
    ztop = params["ztop"]
    flight_elev = params["flight_elevation"]
    nx = params["nx"]
    ny = params["ny"]
    nz_earth = int(maxz / dz)
    logging.info("model nx, ny (AOI + hpadding): %s", (nx, ny))

    rock_array = assign_modeling_lithofacies(params)
    (
        three_d_lf10,
        field_mag,
        field_gravi,
        field_mag_valid_mask,
        field_gravi_valid_mask,
        replay_2D,
        seed_3d,
    ) = shape_to_3D.make3D(rock_array, params)
    logging.info("unique rock list: %s", np.unique(rock_array))
    default_voxel_count = int(np.count_nonzero(three_d_lf10 == 0))
    logging.info(
        "Default/no-data 3D voxels: %s of %s (%.2f%%)",
        default_voxel_count,
        three_d_lf10.size,
        100.0 * default_voxel_count / three_d_lf10.size,
    )

    density = None
    magsus = None
    if has_grav_methods:
        density = _generate_density(three_d_lf10, params)
    else:
        logging.info("Skipping density generation because gravi_modeling_methods is empty.")
    if has_mag_methods:
        magsus = _generate_magnetic_susceptibility(three_d_lf10, params)
    else:
        logging.info("Skipping susceptibility generation because mag_modeling_methods is empty.")

    density_for_geom = density if density is not None else np.zeros_like(three_d_lf10, dtype=np.float32)
    magsus_for_geom = magsus if magsus is not None else np.zeros_like(three_d_lf10, dtype=np.float32)

    (
        three_d_lf10,
        density_aug,
        magsus_aug,
        x,
        y,
        z,
        xc,
        yc,
        zc,
        xtopo,
        ytopo,
        ztopo,
        zdrape,
        Ddrape,
        iddrape,
        X2d,
        Y2d,
    ) = GravMagUtil.define_gravmag_params(
        params,
        minx,
        miny,
        maxx,
        maxy,
        dx,
        dy,
        dz,
        nx,
        ny,
        ztop,
        maxz,
        flight_elev,
        three_d_lf10,
        density_for_geom,
        magsus_for_geom,
    )
    density = density_aug if has_grav_methods else None
    magsus = magsus_aug if has_mag_methods else None

    x_cell_centers, y_cell_centers = horizontal_cell_centers(params)

    nz_forward = int(three_d_lf10.shape[2])
    n_air_layers = nz_forward - nz_earth
    if n_air_layers < 0:
        raise ValueError(
            f"Forward volume has fewer layers ({nz_forward}) than the earth model ({nz_earth})."
        )
    if density_aug.shape[2] != nz_forward or magsus_aug.shape[2] != nz_forward:
        raise ValueError(
            "Air-augmented lithology, density, and susceptibility volumes must have the same depth: "
            f"lithology={nz_forward}, density={density_aug.shape[2]}, susceptibility={magsus_aug.shape[2]}."
        )
    if len(zc) != nz_forward:
        raise ValueError(
            "Forward z-coordinate count must match the air-augmented property depth: "
            f"len(zc)={len(zc)}, nz_forward={nz_forward}."
        )
    logging.info(
        "vertical layer counts: nz_earth=%s, n_air_layers=%s, nz_forward=%s",
        nz_earth,
        n_air_layers,
        nz_forward,
    )

    geom = {
        "x": x,
        "y": y,
        "z": z,
        "xc": xc,
        "yc": yc,
        # World coordinates follow the public edge-bounds grid contract. The
        # legacy xc/yc vectors above remain isolated to the validated solver.
        "x_cell_centers": x_cell_centers,
        "y_cell_centers": y_cell_centers,
        "zc": zc,
        "xtopo": xtopo,
        "ytopo": ytopo,
        "zdrape": zdrape,
        "Ddrape": Ddrape,
        "iddrape": iddrape,
        "X2d": X2d,
        "Y2d": Y2d,
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "nx": nx,
        "ny": ny,
        # Keep earth-only and forward-solver depths distinct for internal
        # validation, cropping, and forward modeling.
        "nz": nz_earth,
        "nz_earth": nz_earth,
        "nz_forward": nz_forward,
        "n_air_layers": n_air_layers,
    }
    fi, fd, tf = params["inclinaison"], params["declinaison"], params["totalf"]

    simgravfields, simmagfields = _run_forward_fields(density, magsus, geom, fi, fd, tf, params)
    simgrav_tilt = (
        _compute_modeled_tilt_or_nan(
            nx, ny, dx, dy, simgravfields, params["gravi_modeling_methods"], "gravity"
        )
        if has_grav_methods and tilt_products_enabled(params)
        else None
    )
    simmag_tilt = (
        _compute_modeled_tilt_or_nan(
            nx, ny, dx, dy, simmagfields, params["mag_modeling_methods"], "magnetic"
        )
        if has_mag_methods and tilt_products_enabled(params)
        else None
    )

    simmagfields, fieldmag, field_bzz, fieldmag_tilt = _prepare_magnetic_fields(
        params, geom, simmagfields, field_mag, field_mag_valid_mask
    )
    simgravfields, fieldgravi, field_gzz, fieldgravi_tilt = _prepare_gravity_fields(
        params, geom, simgravfields, field_gravi, field_gravi_valid_mask
    )

    cropped = postprocess.crop_modeling_outputs(
        params=params,
        three_d_lf10=three_d_lf10,
        density=density,
        magsus=magsus,
        ztop=ztop,
        dz=dz,
        simgrav_tilt=simgrav_tilt,
        simmag_tilt=simmag_tilt,
        simgravfields=simgravfields,
        simmagfields=simmagfields,
        fieldmag=fieldmag,
        field_bzz=field_bzz,
        fieldmag_tilt=fieldmag_tilt,
        fieldgravi=fieldgravi,
        field_gzz=field_gzz,
        fieldgravi_tilt=fieldgravi_tilt,
        fieldmag_valid_mask=field_mag_valid_mask,
        fieldgravi_valid_mask=field_gravi_valid_mask,
    )

    if params["plot_pyvista"]:
        aoi_minx = float(params.get("aoi_minx", minx + float(params.get("hpadding_x", params["hpadding"]))))
        aoi_miny = float(params.get("aoi_miny", miny + float(params.get("hpadding_y", params["hpadding"]))))
        plot.plot_pyvista(
            cropped["cropped_3d"]["three_d_lf10"],
            cropped["cropped_3d"]["density"],
            cropped["cropped_3d"]["magsus"],
            aoi_minx,
            aoi_miny,
            dx,
            dy,
            dz,
            unik_filename,
            params,
        )

    tilt_maps = _build_tiltmaps(
        cropped["cropped_2d"]["simgrav_tilt"],
        cropped["fieldgravi_tilt"],
        cropped["fieldmag_tilt"],
    )

    logging.info("cropped simgravfields shape: %s", np.shape(cropped["cropped_gravfields"]))
    logging.info("cropped simmagfields shape: %s", np.shape(cropped["cropped_magfields"]))

    modeled_method_name_map = _build_modeled_method_name_map(params)

    outfn = build_output_path(params["path_output"], f"{unik_filename}.npz")
    logging.info("output npz archive: %s", outfn)
    arrays, metadata = _build_npz_payload(
        params=params,
        cropped=cropped,
        geom=geom,
        replay_2D=replay_2D,
        seed_3d=seed_3d,
        modeled_method_name_map=modeled_method_name_map,
        has_grav_methods=has_grav_methods,
        has_mag_methods=has_mag_methods,
    )
    save_npz(outfn, arrays=arrays, metadata=metadata)

    if params["make_plots"]:
        plot.generate_plots(
            params,
            cropped["cropped_3d"],
            cropped["cropped_2d"],
            cropped["cropped_gravfields"],
            cropped["cropped_magfields"],
            tilt_maps,
            cropped["fieldmag"],
            cropped["fieldgravi"],
            gdf,
            minx,
            miny,
            maxx,
            maxy,
            unik_filename,
            fieldmag_valid_mask=cropped["fieldmag_valid_mask"],
            fieldgravi_valid_mask=cropped["fieldgravi_valid_mask"],
        )

    end = time.time()
    logging.info("elapsed time : %s min", (end - start) / 60)
    print("Elapsed time :", (end - start) / 60, " min")


if __name__ == "__main__":
    try:
        main()
    except shape_to_3D.InsufficientRockUnitsError as exc:
        logging.exception(exc)
        print(str(exc))
        raise SystemExit(1)
    except FileNotFoundError as exc:
        logging.exception(exc)
        print(str(exc))
        raise SystemExit(1)
    except TiltMethodConfigurationError as exc:
        logging.error(exc)
        print(str(exc))
        raise SystemExit(1)
    except ConfigurationFileError as exc:
        print(str(exc))
        raise SystemExit(2)
    except Exception as exc:
        logging.exception(exc)
        raise
