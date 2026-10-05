"""Load, reproject, interpolate, and smooth gridded geophysical data."""

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from scipy.interpolate import RegularGridInterpolator

from Util.crs_utils import resolve_raster_crs
from Util.grid_geometry import horizontal_cell_centers


def _source_raster_center_axes(raster, row_lo: int, row_hi: int, col_lo: int, col_hi: int):
    """Return separable source pixel-centre axes for an axis-aligned raster."""
    transform = raster.transform
    if not np.isclose(float(transform.b), 0.0) or not np.isclose(float(transform.d), 0.0):
        raise ValueError(
            "Rotated or sheared measured-field rasters are not supported; "
            "reproject the raster to an axis-aligned grid first."
        )

    xcoords = np.asarray(
        [raster.xy(row_lo, col, offset="center")[0] for col in range(col_lo, col_hi + 1)],
        dtype=float,
    )
    ycoords = np.asarray(
        [raster.xy(row, col_lo, offset="center")[1] for row in range(row_lo, row_hi + 1)],
        dtype=float,
    )
    return xcoords, ycoords

def GetFieldData(params: dict, fn: str) -> np.ndarray:
    """
    Read raster field data and interpolate it onto the model grid.

    The function extracts a local raster window around the model bounds and
    interpolates values at model-grid coordinates.

    Parameters:
        params (dict): Must contain `dx`, `dy`, `minx`, `maxx`, `miny`, `maxy`.
            If available, `nx`/`ny` are used to build exact target coordinates.
        fn (str): Path to raster file.

    Returns:
        np.ndarray: 2D array on the model grid with shape `(ny, nx)`.
    """


    # Internal grid bounds (modeled area = AOI + horizontal padding).
    mod_dx = params['dx']
    mod_dy = params['dy']
    mod_xmin = params['minx']
    mod_xmax = params['maxx']
    mod_ymin = params['miny']
    mod_ymax = params['maxy']

    # Public bounds are outer cell edges; arrays are indexed south-to-north.
    desired_xcoords, desired_ycoords = horizontal_cell_centers(params)

    raster = rasterio.open(fn)
    data = raster.read(1)

    # Get indices of modelled area with a margin.
    # raster.index(x, y) returns (row, col).
    min_row, min_col = raster.index(mod_xmin - 10 * mod_dx, mod_ymin - 10 * mod_dy)
    max_row, max_col = raster.index(mod_xmax + 10 * mod_dx, mod_ymax + 10 * mod_dy)

    row_lo = max(0, min(min_row, max_row))
    row_hi = min(raster.height - 1, max(min_row, max_row))
    col_lo = max(0, min(min_col, max_col))
    col_hi = min(raster.width - 1, max(min_col, max_col))

    if row_lo > row_hi or col_lo > col_hi:
        return np.full((len(desired_ycoords), len(desired_xcoords)), np.nan, dtype=float)

    # Interpolate from source pixel centres, not their upper-left corners.
    xcoords, ycoords = _source_raster_center_axes(raster, row_lo, row_hi, col_lo, col_hi)

    # Clip raster (row-major indexing: data[row, col]).
    data_clipped = data[row_lo:row_hi + 1, col_lo:col_hi + 1]

    # Interpolator axes follow data dimensions: (y, x) for (row, col).
    interp_fn = RegularGridInterpolator((ycoords, xcoords), data_clipped, bounds_error=False, fill_value=np.nan)

    # Interpolate on model-grid centers and return canonical shape (ny, nx).
    X, Y = np.meshgrid(desired_xcoords, desired_ycoords, indexing="xy")
    points = np.column_stack([Y.ravel(), X.ravel()])
    grid_i = interp_fn(points).reshape(len(desired_ycoords), len(desired_xcoords))

    return grid_i


def GetFieldDataWithMask(
        params: dict,
        fn: str,
        default_value: float,
        *,
        field_kind: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a measured field and its validity mask on the model grid.

    A sample is valid only when it is unmasked by the source raster, finite,
    and strictly greater than ``default_value``. Invalid source samples are
    replaced by the local valid mean before continuous interpolation so nodata
    sentinels cannot bleed into nearby values. The validity mask is resampled
    independently with nearest-neighbour interpolation.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Finite working field and boolean validity mask, both shaped ``(ny, nx)``.
        When no valid source sample is available, the field is zero and the
        mask is entirely false.
    """
    mod_dx = float(params["dx"])
    mod_dy = float(params["dy"])
    mod_xmin = float(params["minx"])
    mod_xmax = float(params["maxx"])
    mod_ymin = float(params["miny"])
    mod_ymax = float(params["maxy"])

    desired_xcoords, desired_ycoords = horizontal_cell_centers(params)

    if field_kind not in {None, "magnetic", "gravity"}:
        raise ValueError(f"Unknown field_kind {field_kind!r}; expected 'magnetic' or 'gravity'.")
    configured_crs_key = {
        "magnetic": "field_mag_crs",
        "gravity": "field_gravi_crs",
        None: None,
    }[field_kind]
    metadata_prefix = {"magnetic": "fieldmag", "gravity": "fieldgravi", None: None}[field_kind]

    with rasterio.open(fn) as raster:
        resolved_crs = resolve_raster_crs(
            embedded_crs=getattr(raster, "crs", None),
            model_crs=params["crs"],
            configured_source_crs=(params.get(configured_crs_key) if configured_crs_key else None),
        )
        if metadata_prefix is not None:
            crs_metadata = resolved_crs.as_dict()
            params["model_crs"] = crs_metadata["model_crs"]
            params[f"{metadata_prefix}_source_crs"] = crs_metadata["source_crs"]
            params[f"{metadata_prefix}_crs_source"] = crs_metadata["source"]
            params[f"{metadata_prefix}_reprojected_to_model_crs"] = crs_metadata[
                "reprojected_to_model_crs"
            ]

        source = raster.read(1, masked=True)
        source_values = np.asarray(source, dtype=float)
        source_valid = np.isfinite(source_values)
        if np.ma.isMaskedArray(source):
            source_valid &= ~np.ma.getmaskarray(source)
        source_valid &= source_values > float(default_value)

        output_shape = (len(desired_ycoords), len(desired_xcoords))
        if not np.any(source_valid):
            return np.zeros(output_shape, dtype=np.float32), np.zeros(output_shape, dtype=bool)

        fill_value = float(np.mean(source_values[source_valid]))
        values_filled = np.where(source_valid, source_values, fill_value)
        transform = raster.transform
        needs_warp = resolved_crs.reprojected_to_model_crs or not (
            np.isclose(float(transform.b), 0.0) and np.isclose(float(transform.d), 0.0)
        )
        if needs_warp:
            destination_transform = from_bounds(
                mod_xmin,
                mod_ymin,
                mod_xmax,
                mod_ymax,
                output_shape[1],
                output_shape[0],
            )
            field_north_up = np.full(output_shape, fill_value, dtype=np.float32)
            valid_north_up = np.zeros(output_shape, dtype=np.uint8)
            reproject(
                source=values_filled.astype(np.float32),
                destination=field_north_up,
                src_transform=transform,
                src_crs=resolved_crs.source_crs,
                dst_transform=destination_transform,
                dst_crs=resolved_crs.model_crs,
                resampling=Resampling.bilinear,
                init_dest_nodata=False,
            )
            reproject(
                source=source_valid.astype(np.uint8),
                destination=valid_north_up,
                src_transform=transform,
                src_crs=resolved_crs.source_crs,
                dst_transform=destination_transform,
                dst_crs=resolved_crs.model_crs,
                resampling=Resampling.nearest,
                init_dest_nodata=False,
            )
            field_grid = np.flipud(field_north_up)
            valid_grid = np.flipud(valid_north_up) > 0
            valid_grid &= np.isfinite(field_grid)
            field_grid = np.where(np.isfinite(field_grid), field_grid, fill_value)
            return field_grid.astype(np.float32), valid_grid.astype(bool)

        min_row, min_col = raster.index(mod_xmin - 10 * mod_dx, mod_ymin - 10 * mod_dy)
        max_row, max_col = raster.index(mod_xmax + 10 * mod_dx, mod_ymax + 10 * mod_dy)

        row_lo = max(0, min(min_row, max_row))
        row_hi = min(raster.height - 1, max(min_row, max_row))
        col_lo = max(0, min(min_col, max_col))
        col_hi = min(raster.width - 1, max(min_col, max_col))

        if row_lo > row_hi or col_lo > col_hi:
            return np.zeros(output_shape, dtype=np.float32), np.zeros(output_shape, dtype=bool)

        values_clipped = source_values[row_lo:row_hi + 1, col_lo:col_hi + 1]
        valid_clipped = source_valid[row_lo:row_hi + 1, col_lo:col_hi + 1]
        if not np.any(valid_clipped):
            return np.zeros(output_shape, dtype=np.float32), np.zeros(output_shape, dtype=bool)

        values_filled = np.where(valid_clipped, values_clipped, fill_value)

        xcoords, ycoords = _source_raster_center_axes(raster, row_lo, row_hi, col_lo, col_hi)

    X, Y = np.meshgrid(desired_xcoords, desired_ycoords, indexing="xy")
    points = np.column_stack([Y.ravel(), X.ravel()])

    field_interpolator = RegularGridInterpolator(
        (ycoords, xcoords),
        values_filled,
        bounds_error=False,
        fill_value=fill_value,
    )
    mask_interpolator = RegularGridInterpolator(
        (ycoords, xcoords),
        valid_clipped.astype(np.uint8),
        method="nearest",
        bounds_error=False,
        fill_value=0,
    )

    field_grid = field_interpolator(points).reshape(output_shape)
    valid_grid = mask_interpolator(points).reshape(output_shape) > 0
    valid_grid &= np.isfinite(field_grid)
    field_grid = np.where(np.isfinite(field_grid), field_grid, fill_value)
    return field_grid.astype(np.float32), valid_grid.astype(bool)

