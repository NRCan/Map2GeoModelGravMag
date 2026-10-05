"""Map source geology to lithofacies and generate modeled rock properties."""

import numpy as np
import pandas as pd
import geopandas as gpd
import logging
import math
from rasterio import features
from rasterio.transform import from_bounds

from Physical_rock_properties import constants


_LF_TO_NUMBER_BY_SCHEME = {
    "10_classes": constants.lf10_to_number,
}

_DENSITY_STATS_BY_SCHEME = {
    "10_classes": (constants.lf10_means_den, constants.lf10_sigmas_den),
}

_SUSC_STATS_BY_SCHEME = {
    "10_classes": (constants.lf10_means_sus, constants.lf10_sigmas_sus),
}

_LOG_SUSC_STATS_BY_SCHEME = {
    "10_classes": (constants.lf10_log_means_sus, constants.lf10_log_sigmas_sus),
}


class ConfigurationFileError(ValueError):
    """Raised when a required YAML configuration option is missing or invalid."""


def _resolve_value_column(params: dict, allowed: set[str], context: str) -> str:
    """Validate and return the configured lithofacies scheme name."""
    value_column = params.get("value_column")
    if value_column not in allowed:
        allowed_text = ", ".join(sorted(allowed))
        raise ValueError(f"{context}: unsupported value_column='{value_column}'. Allowed: {allowed_text}")
    return value_column


def _resolve_lf_to_number(params: dict) -> dict:
    """Return the facies-label to integer-code mapping for the selected scheme."""
    value_column = _resolve_value_column(params, set(_LF_TO_NUMBER_BY_SCHEME), "lithofacies mapping")
    return _LF_TO_NUMBER_BY_SCHEME[value_column]


def validate_rock_type_coding_swaps(
    params: dict,
    *,
    source_mapping: dict | None = None,
) -> dict[str, str]:
    """Validate and normalize configured source-unit to rock-class overrides."""
    option_name = "swap_rock_type_coding"
    if option_name not in params:
        raise ConfigurationFileError(
            "Configuration file error: required option `swap_rock_type_coding` is missing. "
            "Add a mapping such as `{P2: ulmaf}`, or `{}` to disable rock-type overrides."
        )

    configured_swaps = params[option_name]
    if not isinstance(configured_swaps, dict):
        raise ConfigurationFileError(
            "Configuration file error: `swap_rock_type_coding` must be a YAML mapping "
            "such as `{P2: ulmaf}`, or `{}` to disable rock-type overrides."
        )

    valid_rock_classes = _resolve_lf_to_number(params)
    normalized_swaps: dict[str, str] = {}
    for raw_source_code, raw_rock_class in configured_swaps.items():
        if not isinstance(raw_source_code, str) or not raw_source_code.strip():
            raise ConfigurationFileError(
                "Configuration file error: every `swap_rock_type_coding` source code "
                "must be a non-empty string."
            )
        if not isinstance(raw_rock_class, str) or not raw_rock_class.strip():
            raise ConfigurationFileError(
                "Configuration file error: every `swap_rock_type_coding` destination "
                "rock class must be a non-empty string."
            )

        source_code = raw_source_code.strip()
        rock_class = raw_rock_class.strip()
        if rock_class not in valid_rock_classes:
            allowed = ", ".join(sorted(valid_rock_classes))
            raise ConfigurationFileError(
                "Configuration file error: `swap_rock_type_coding` maps "
                f"{source_code!r} to unknown rock class {rock_class!r}. "
                f"Valid classes for `{params.get('value_column')}` are: {allowed}."
            )
        if source_mapping is not None and source_code not in source_mapping:
            raise ConfigurationFileError(
                "Configuration file error: `swap_rock_type_coding` contains source code "
                f"{source_code!r}, but that code does not exist in the configured "
                "rock-type lookup file."
            )
        normalized_swaps[source_code] = rock_class

    return normalized_swaps


def _resolve_default_facies_code(params: dict) -> int:
    """Return the numeric code reserved for no-data and unclassified geology."""
    lf_to_number = _resolve_lf_to_number(params)
    try:
        return int(lf_to_number["default"])
    except KeyError as exc:
        raise ValueError("lithofacies mapping must define a `default` class") from exc


def _resolve_default_class_properties(params: dict) -> tuple[int, float]:
    """Validate and return neutral-property settings for the default class."""
    config = params.get("default_class_properties", {})
    if not isinstance(config, dict):
        raise ValueError("default_class_properties must be a mapping")

    density_mode = config.get("density_mode", "zero_contrast")
    if density_mode != "zero_contrast":
        raise ValueError(
            "default_class_properties.density_mode must be 'zero_contrast', "
            f"got {density_mode!r}"
        )

    susceptibility_si = float(config.get("susceptibility_si", 0.0))
    if not np.isfinite(susceptibility_si) or susceptibility_si < 0.0:
        raise ValueError(
            "default_class_properties.susceptibility_si must be a finite, non-negative value"
        )

    return _resolve_default_facies_code(params), susceptibility_si


def _resolve_density_stats(params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return density means and sigmas for the selected facies scheme."""
    value_column = _resolve_value_column(params, set(_DENSITY_STATS_BY_SCHEME), "density stats")
    means, sigmas = _DENSITY_STATS_BY_SCHEME[value_column]
    return np.asarray(means, dtype=float), np.asarray(sigmas, dtype=float)


def _resolve_susc_stats(params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return susceptibility means/sigmas in SI units for the selected scheme."""
    value_column = _resolve_value_column(params, set(_SUSC_STATS_BY_SCHEME), "susceptibility stats")
    means, sigmas = _SUSC_STATS_BY_SCHEME[value_column]
    # Convert from 10^-3 SI to SI.
    return np.asarray(means, dtype=float) / 1000.0, np.asarray(sigmas, dtype=float) / 1000.0


def _resolve_log_susc_stats(params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return log10-susceptibility means and sigmas for the selected scheme."""
    value_column = _resolve_value_column(params, set(_LOG_SUSC_STATS_BY_SCHEME), "log susceptibility stats")
    means, sigmas = _LOG_SUSC_STATS_BY_SCHEME[value_column]
    return np.asarray(means, dtype=float), np.asarray(sigmas, dtype=float)


def _validate_facies_indices(geological_array: np.ndarray, n_classes: int, context: str) -> np.ndarray:
    """Validate that facies codes are in [0, n_classes - 1] and return unique codes."""
    unique_facies = np.unique(geological_array)
    invalid = unique_facies[(unique_facies < 0) | (unique_facies >= n_classes)]
    if invalid.size > 0:
        raise ValueError(
            f"{context}: found facies codes outside valid range [0, {n_classes - 1}]. "
            f"Invalid codes: {invalid.tolist()}"
        )
    return unique_facies


def _require_params(params: dict, required_keys: tuple[str, ...], context: str) -> None:
    """Raise KeyError if required parameter keys are missing."""
    missing = [k for k in required_keys if k not in params]
    if missing:
        raise KeyError(f"{context}: missing required params: {', '.join(missing)}")


def _validate_assign_modeling_inputs(params: dict) -> None:
    """Validate required keys and bounds for `assign_modeling_lithofacies`."""
    if "dy" not in params and "dx" in params:
        params["dy"] = params["dx"]

    _require_params(
        params,
        (
            "file_with_natmap_classes",
            "key_column",
            "value_column",
            "infile",
            "crs",
            "minx",
            "maxx",
            "miny",
            "maxy",
            "dx",
            "dy",
        ),
        "assign_modeling_lithofacies",
    )
    if params["dx"] <= 0:
        raise ValueError(f"assign_modeling_lithofacies: dx must be > 0, got {params['dx']}")
    if params["dy"] <= 0:
        raise ValueError(f"assign_modeling_lithofacies: dy must be > 0, got {params['dy']}")
    if params["maxx"] <= params["minx"] or params["maxy"] <= params["miny"]:
        raise ValueError(
            "assign_modeling_lithofacies: invalid bounds. "
            f"Got minx={params['minx']}, maxx={params['maxx']}, miny={params['miny']}, maxy={params['maxy']}"
        )


def _resolve_grid_shape(params: dict) -> tuple[int, int]:
    """
    Resolve model grid shape `(nx, ny)` from bounds and spacing.

    If `params['nx']`/`params['ny']` exist, they must match the computed values.
    """
    xmin = float(params["minx"])
    xmax = float(params["maxx"])
    ymin = float(params["miny"])
    ymax = float(params["maxy"])
    dx = float(params["dx"])
    dy = float(params["dy"])

    nx_float = (xmax - xmin) / dx
    ny_float = (ymax - ymin) / dy
    nx = int(round(nx_float))
    ny = int(round(ny_float))

    if not math.isclose(nx_float, nx, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(
            "assign_modeling_lithofacies: non-integer nx from bounds/spacing. "
            f"got (xmax-xmin)/dx={nx_float}"
        )
    if not math.isclose(ny_float, ny, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(
            "assign_modeling_lithofacies: non-integer ny from bounds/spacing. "
            f"got (ymax-ymin)/dy={ny_float}"
        )
    if nx <= 0 or ny <= 0:
        raise ValueError(f"assign_modeling_lithofacies: computed invalid grid size nx={nx}, ny={ny}")

    if "nx" in params and int(params["nx"]) != nx:
        raise ValueError(
            f"assign_modeling_lithofacies: params['nx']={params['nx']} inconsistent with bounds/spacing nx={nx}"
        )
    if "ny" in params and int(params["ny"]) != ny:
        raise ValueError(
            f"assign_modeling_lithofacies: params['ny']={params['ny']} inconsistent with bounds/spacing ny={ny}"
        )

    return nx, ny


def _count_independent_units(gdf: gpd.GeoDataFrame, key_column: str) -> int:
    """Count distinct non-empty source-unit identifiers in a clipped GeoDataFrame."""
    if key_column not in gdf.columns:
        raise KeyError(f"count independent units: missing key column `{key_column}` in clipped geology.")
    units = gdf[key_column].astype("string").str.strip()
    valid = units.notna() & units.ne("")
    return int(units[valid].nunique(dropna=True))


def _resolve_source_unit_column(gdf: gpd.GeoDataFrame, params: dict) -> str:
    """
    Resolve the shapefile column used as the original geological unit identifier.

    Prefer the historical NatMap ``UNIT_ID_NS`` column when present. Otherwise,
    use the configured lookup-table ``key_column`` when the shapefile uses the
    same column name.
    """
    configured_key_column = str(params.get("key_column", "")).strip()
    if "UNIT_ID_NS" in gdf.columns:
        return "UNIT_ID_NS"
    if configured_key_column and configured_key_column in gdf.columns:
        return configured_key_column
    raise KeyError(
        "assign_modeling_lithofacies: could not resolve the geological unit column in the shapefile. "
        f"Expected `UNIT_ID_NS` or configured `key_column` {configured_key_column!r}."
    )

def make_Natmap_to_classes_dict(params):
    """Build NatMap unit -> lithofacies-class mapping from an Excel table."""
    _require_params(
        params,
        ("file_with_natmap_classes", "key_column", "value_column"),
        "make_Natmap_to_classes_dict",
    )

    df = pd.read_excel(params['file_with_natmap_classes'])

    key_column = params['key_column']
    value_column = params['value_column']
    default_value = 'default'  # Change this to your desired default value

    # Fill empty cells in the value column
    df[value_column] = df[value_column].replace('', default_value)
    df[value_column] = df[value_column].replace(np.nan, default_value)

    # Convert to dictionary
    mapping_dict = df.set_index(key_column)[value_column].to_dict()

    configured_swaps = validate_rock_type_coding_swaps(params, source_mapping=mapping_dict)

    # update some default keys
    mapping_dict.update({'NOCR' : 'default', 'ORE' : 'default', 'UNKN' : 'default', 'NULL' : 'default','0' : 'default', 'nan' : 'default'})
    mapping_dict.update(configured_swaps)
    if configured_swaps:
        logging.info("Applied configured rock-type coding overrides: %s", configured_swaps)

    return mapping_dict

def extract_lf10_code_on_grid(
    gdf,
    lf10_to_number,
    nrows,
    ncols,
    minx,
    maxx,
    miny,
    maxy,
    *,
    fill_value=-1,
    all_touched=False
):
    """
    Rasterize polygon geology (`gdf['LITH_CLASS']`) onto a regular grid.

    Parameters
    ----------
    gdf : GeoDataFrame
        Must contain columns: 'geometry' (polygons) and 'LITH_CLASS' (string keys in lf10_to_number).
    lf10_to_number : dict
        Mapping from lithology class string -> integer code.
        Example: {'default':0, 'felint':1, ...}
    nrows, ncols : int
        Output raster shape.
    minx, maxx, miny, maxy : float
        Grid bounds in the SAME CRS/units as gdf geometry.
    fill_value : int
        Value for cells not covered by any polygon.
    all_touched : bool
        If True, any pixel touched by polygon is burned in. If False, only pixels whose center is inside.

    Returns
    -------
    np.ndarray
        int16 array of shape (nrows, ncols) with integer facies codes. Axis 0
        increases from south to north, matching the internal model convention.
    """

    if "LITH_CLASS" not in gdf.columns:
        raise ValueError("gdf must contain a 'LITH_CLASS' column.")
    if gdf.geometry is None:
        raise ValueError("gdf must contain geometries in 'geometry'.")

    # Ensure we have usable lith class strings; unmapped -> 'default'
    lith = gdf["LITH_CLASS"].astype("string").fillna("default").astype(str)
    codes = lith.map(lambda s: lf10_to_number.get(s, lf10_to_number.get("default", 0))).astype(np.int16)

    # Define affine transform for the output grid
    transform = from_bounds(minx, miny, maxx, maxy, ncols, nrows)

    # Build (geometry, value) iterable for rasterize
    shapes = (
        (geom, int(code))
        for geom, code in zip(gdf.geometry, codes)
        if geom is not None and (not geom.is_empty)
    )

    out = features.rasterize(
        shapes=shapes,
        out_shape=(nrows, ncols),
        fill=int(fill_value),
        transform=transform,
        dtype=np.int16,
        all_touched=all_touched,
    )

    # Rasterio creates north-up rasters (row zero is the northernmost cell).
    # Internally every horizontal array is indexed south-to-north so its row
    # indices increase with the canonical y-coordinate vector.
    return np.flipud(out)

def generate_gaussian_den(geological_array: np.ndarray, params: dict, sigma_scaler: float = 0.25 ) -> np.ndarray:
    """
    Sample density contrast values for defined facies from Gaussian distributions.

    Parameters
    ----------
    geological_array : np.ndarray
        Array of integer facies codes.
    params : dict
        Configuration dictionary containing `value_column` to select statistics.
    sigma_scaler : float, default 0.25
        Multiplier applied to per-facies standard deviation.

    Returns
    -------
    np.ndarray
        Array of sampled density contrasts. Default-class cells are exactly zero.
    """

    logging.info("Sigma scaler for density  : %s", sigma_scaler)

    geological_array = geological_array.astype(np.int32, copy=False)

    means_den, sigmas_den = _resolve_density_stats(params)
    unique_facies = _validate_facies_indices(geological_array, means_den.size, "generate_gaussian_den")
    default_code, _ = _resolve_default_class_properties(params)
    replaced_array = np.zeros_like(geological_array, dtype=float)
    defined_mask = geological_array != default_code

    if not np.any(defined_mask):
        logging.warning("Density generation: all voxels are default; returning zero density contrast.")
        return replaced_array

    for facies in unique_facies:
        if facies == default_code:
            continue
        #print(index,facies,means_den[facies])
        facies_mask = geological_array == facies
        if facies_mask.sum() == 0:
            continue
        # use facies as index to match means_den etc defined above
        sigma = max(sigmas_den[facies] * sigma_scaler, 0.0)
        samples = np.random.normal(loc=means_den[facies], scale=sigma, size=facies_mask.sum())
        replaced_array[facies_mask] = samples

    avg_density = np.mean(replaced_array[defined_mask])
    replaced_array[defined_mask] -= avg_density
    replaced_array[~defined_mask] = 0.0

    min_density = np.min(replaced_array)
    max_density = np.max(replaced_array)
    logging.info("Density reference (mean of defined voxels): %s g/cm^3", avg_density)
    logging.info("Min, Max density contrast: %s, %s", min_density, max_density)

    return replaced_array

def generate_gaussian_sus(geological_array: np.ndarray, params: dict, sigma_scaler: float = 0.35) -> np.ndarray:
    """
    Sample magnetic susceptibility for defined facies from Gaussian distributions.

    Parameters
    ----------
    geological_array : np.ndarray
        Array of integer facies codes.
    params : dict
        Configuration dictionary containing `value_column` to select statistics.
    sigma_scaler : float, default 0.35
        Multiplier applied to per-facies standard deviation.

    Returns
    -------
    np.ndarray
        Array of non-negative sampled susceptibilities. Default-class cells use
        `default_class_properties.susceptibility_si` (zero by default).
    """

    # sigma_scaler = 0.25 # use this to match simulation of July 31, 2024 (for QC purposes)

    logging.info("Sigma scaler for mag susc  : %s", sigma_scaler)

    geological_array = geological_array.astype(np.int32, copy=False)

    means_sus, sigmas_sus = _resolve_susc_stats(params)

    unique_facies = _validate_facies_indices(geological_array, means_sus.size, "generate_gaussian_sus")
    default_code, default_susceptibility = _resolve_default_class_properties(params)
    replaced_array = np.full_like(geological_array, default_susceptibility, dtype=float)
    defined_mask = geological_array != default_code

    if not np.any(defined_mask):
        logging.warning("Susceptibility generation: all voxels are default; returning neutral values.")
        return replaced_array

    for facies in unique_facies:
        if facies == default_code:
            continue
        #print(index, facies, means_sus[facies])
        facies_mask = geological_array == facies
        if facies_mask.sum() == 0:
            continue
        # use facies as index to match means_sus etc defined above
        sigma = max(sigmas_sus[facies] * sigma_scaler, 0.0)
        samples = np.random.normal(loc=means_sus[facies], scale=sigma, size=facies_mask.sum())
        replaced_array[facies_mask] = samples

    replaced_array[defined_mask] = np.maximum(replaced_array[defined_mask], 0.0)
    replaced_array[~defined_mask] = default_susceptibility

    min_susc = np.min(replaced_array)
    max_susc = np.max(replaced_array)
    mean_susc = np.mean(replaced_array)
    logging.info("Min, Max, Average mag susc: %s, %s, %s", min_susc, max_susc, mean_susc)

    return replaced_array


def generate_gaussian_sus_from_log_transformed_susc(geological_array: np.ndarray, params: dict,
                                                    sigma_scaler: float = 0.65) -> np.ndarray:
    """
    Sample susceptibility in log10 space, then convert back to SI units.

    Parameters
    ----------
    geological_array : np.ndarray
        Array of integer facies codes.
    params : dict
        Configuration dictionary containing `value_column` (must support log stats).
    sigma_scaler : float, default 0.65
        Multiplier applied to per-facies log-space standard deviation.

    Returns
    -------
    np.ndarray
        Array of sampled susceptibilities. Default-class cells use
        `default_class_properties.susceptibility_si` (zero by default).
    """

    logging.info("Sigma scaler for log(mag susc)  : %s", sigma_scaler)

    geological_array = geological_array.astype(np.int32, copy=False)

    means_sus, sigmas_sus = _resolve_log_susc_stats(params)
    unique_facies = _validate_facies_indices(
        geological_array, means_sus.size, "generate_gaussian_sus_from_log_transformed_susc"
    )
    default_code, default_susceptibility = _resolve_default_class_properties(params)
    replaced_array = np.full_like(geological_array, default_susceptibility, dtype=float)
    defined_mask = geological_array != default_code

    if not np.any(defined_mask):
        logging.warning("Log-susceptibility generation: all voxels are default; returning neutral values.")
        return replaced_array

    for facies in unique_facies:
        if facies == default_code:
            continue
        #print(index, facies, means_sus[facies])
        facies_mask = geological_array == facies
        if facies_mask.sum() == 0:
            continue
        # use facies as index to match means_sus etc defined above
        sigma = max(sigmas_sus[facies] * sigma_scaler, 0.0)
        samples = np.random.normal(loc=means_sus[facies], scale=sigma, size=facies_mask.sum())
        #samples = np.random.normal(loc=means_sus[facies], scale=sigmas_sus[facies],size=facies_mask.sum())
        # do backward log transform and tx in SI
        samples = 10**samples /1000.0
        replaced_array[facies_mask] = samples

    replaced_array[~defined_mask] = default_susceptibility

    min_susc = np.min(replaced_array)
    max_susc = np.max(replaced_array)
    mean_susc = np.mean(replaced_array)
    logging.info("Min, Max, Average mag susc: %s, %s, %s", min_susc, max_susc, mean_susc)

    return replaced_array

def assign_modeling_lithofacies(params: dict) -> np.ndarray:
    """
    Rasterize NatMap lithological units onto a regular grid and assign
    numeric lithofacies codes for geophysical/ML modeling.

    This function reads a geological shapefile (NatMap-style polygons),
    maps geological unit identifiers to simplified lithofacies classes and
    rasterizes the result onto a regular grid defined by spatial bounds and
    resolution in `params`.

    The output grid contains integer lithofacies codes suitable for
    downstream modeling (e.g., CNN training, forward modeling, or inversion).

    Parameters
    ----------
    params : dict
        Dictionary containing all configuration parameters. Expected keys:
        Required keys:
        `value_column`, `file_with_natmap_classes`, `key_column`,
        `swap_rock_type_coding`,
        `infile`, `crs`, `minx`, `maxx`, `miny`, `maxy`, `dx`, `dy`.

        Supported `value_column` scheme: `'10_classes'`.

    Behavior
    --------
    - Builds a mapping from NatMap unit codes to simplified lithofacies
      classes using `make_Natmap_to_classes_dict`.
    - Converts lithofacies labels to integer codes using predefined
      lookup tables in `constants`.
    - Clips geological polygons to the modeling domain.
    - Rasterizes lithofacies codes onto a regular grid.

    Notes
    -----
    - Grid dimensions are computed as:
        nx = (xmax - xmin) / dx
        ny = (ymax - ymin) / dy
    - Cells not intersecting any polygon are assigned the numeric `default`
      code (zero).
    - Rasterization uses `all_touched=False` for conservative polygon coverage.

    Returns
    -------
    np.ndarray
        2D array of shape (ny, nx) containing integer lithofacies codes.
        A value of 0 indicates no-data or unclassified cells.

    Raises
    ------
    KeyError
        If required keys are missing from `params`.
    ValueError
        If `params['value_column']` is unsupported or grid/bounds are invalid.
    """

    _validate_assign_modeling_inputs(params)
    natmap_to_classes_dict = make_Natmap_to_classes_dict(params)

    lf_to_number = _resolve_lf_to_number(params)

    xmin = params["minx"]
    xmax = params["maxx"]
    ymin = params["miny"]
    ymax = params["maxy"]
    nx, ny = _resolve_grid_shape(params)

    # read shape file
    gdf = gpd.read_file(params["infile"])
    gdf = gdf.to_crs(params["crs"])

    gdf_sub = gdf.clip((xmin, ymin, xmax, ymax), keep_geom_type=True).copy()
    source_unit_column = _resolve_source_unit_column(gdf_sub, params)
    num_independent_units = _count_independent_units(gdf_sub, source_unit_column)
    logging.info("Number of independent original geological units in clipped shapefile area: %s", num_independent_units)

    mapped_classes = gdf_sub[source_unit_column].map(natmap_to_classes_dict)
    unmapped_mask = mapped_classes.isna()
    unmapped_units = (
        gdf_sub.loc[unmapped_mask, source_unit_column]
        .astype("string")
        .str.strip()
        .dropna()
    )
    unmapped_units = sorted(unit for unit in unmapped_units.unique().tolist() if unit)
    if unmapped_units:
        logging.warning(
            "Unmapped source geological units assigned to default (%s total): %s",
            len(unmapped_units),
            unmapped_units,
        )

    gdf_sub["LITH_CLASS"] = mapped_classes
    default_code = _resolve_default_facies_code(params)

    lf10_grid = extract_lf10_code_on_grid(
        gdf_sub,
        lf_to_number,
        nrows=ny,
        ncols=nx,
        minx=xmin,
        maxx=xmax,
        miny=ymin,
        maxy=ymax,
        fill_value=default_code,
        all_touched=False,
    )

    default_cell_count = int(np.count_nonzero(lf10_grid == default_code))
    default_cell_percentage = 100.0 * default_cell_count / lf10_grid.size
    logging.info(
        "Default/no-data surface cells: %s of %s (%.2f%%)",
        default_cell_count,
        lf10_grid.size,
        default_cell_percentage,
    )

    return lf10_grid







