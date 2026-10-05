"""Command-line plotting utility for magnetic rasters and survey coverage."""

import argparse
from pathlib import Path

import alphashape
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Rectangle
from shapely.geometry import box


DEFAULT_NULL_THRESHOLD = -9999.0
CREIGHTON_ALPHA = 0.005


def read_raster(
    raster_path: Path,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> tuple[np.ndarray, tuple[float, float, float, float], object]:
    """Load the first raster band and convert nodata or low sentinel values to NaN."""
    with rasterio.open(raster_path) as src:
        print(f"Source file: {raster_path}")
        print(f"Source CRS: {src.crs}")
        print(f"Width: {src.width}")
        print(f"Height: {src.height}")
        print(f"Band count: {src.count}")
        print(f"Bounds: {src.bounds}")
        print(f"Nodata: {src.nodata}")

        data = src.read(1).astype(np.float32)
        bounds = src.bounds
        crs = src.crs
        nodata = src.nodata

    if nodata is not None:
        data[data == nodata] = np.nan
    data[data < null_threshold] = np.nan
    return data, (bounds.left, bounds.bottom, bounds.right, bounds.top), crs


def load_creighton_outline(survey_file: Path, target_crs, alpha: float) -> gpd.GeoDataFrame:
    """Build an alpha-shape survey outline for the Creighton gravity points."""
    grav = gpd.read_file(survey_file)
    points = grav.geometry[grav.geometry.type == "Point"]
    outline = alphashape.alphashape(points, alpha)
    outline_gdf = gpd.GeoDataFrame(geometry=[outline], crs=grav.crs)
    if target_crs is not None and outline_gdf.crs != target_crs:
        outline_gdf = outline_gdf.to_crs(target_crs)
    return outline_gdf


def load_snow_lake_bounds(survey_file: Path, target_crs) -> tuple[float, float, float, float]:
    """Read the Snow Lake survey raster bounds and project them to the target CRS."""
    with rasterio.open(survey_file) as src:
        bounds = src.bounds
        survey_crs = src.crs

    survey_bounds = (bounds.left, bounds.bottom, bounds.right, bounds.top)
    return project_bounds(survey_bounds, survey_crs, target_crs)


def project_bounds(bounds: tuple[float, float, float, float], source_crs, target_crs) -> tuple[float, float, float, float]:
    """Project an axis-aligned bounding box between coordinate reference systems."""
    if target_crs is None or source_crs is None or source_crs == target_crs:
        return bounds

    bbox = gpd.GeoSeries([box(*bounds)], crs=source_crs).to_crs(target_crs)
    minx, miny, maxx, maxy = bbox.total_bounds
    return minx, miny, maxx, maxy


def plot_magnetic_raster(
    raster_path: Path,
    creighton_survey_file: Path,
    snow_lake_survey_file: Path,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
    alpha: float = CREIGHTON_ALPHA,
) -> plt.Figure:
    """Plot the regional magnetic raster with Creighton and Snow Lake survey overlays."""
    data, bounds, raster_crs = read_raster(raster_path, null_threshold)
    xmin, ymin, xmax, ymax = bounds

    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    image = ax.imshow(
        data,
        extent=(xmin, xmax, ymin, ymax),
        origin="upper",
        vmin=-800,
        vmax=1800,
        cmap="jet",
    )
    colorbar = fig.colorbar(image, ax=ax, label="Magnetic intensity")
    colorbar.ax.set_title("nT", pad=4)

    creighton_outline = load_creighton_outline(creighton_survey_file, raster_crs, alpha)
    creighton_outline.boundary.plot(ax=ax, color="black", linewidth=2, label="Creighton")

    snow_lake_bounds = load_snow_lake_bounds(snow_lake_survey_file, raster_crs)
    snow_xmin, snow_ymin, snow_xmax, snow_ymax = snow_lake_bounds
    ax.add_patch(
        Rectangle(
            (snow_xmin, snow_ymin),
            snow_xmax - snow_xmin,
            snow_ymax - snow_ymin,
            linewidth=2,
            edgecolor="red",
            facecolor="none",
            label="Snow Lake",
        )
    )

    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.legend(loc="upper right")
    return fig


def main() -> None:
    """Generate the magnetic mosaic figure and save PNG and JPG copies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raster", type=Path, required=True)
    parser.add_argument("--creighton-survey", type=Path, required=True)
    parser.add_argument("--snow-lake-survey", type=Path, required=True)
    parser.add_argument("--output-png", type=Path, required=True)
    parser.add_argument("--output-jpg", type=Path)
    parser.add_argument("--null-threshold", type=float, default=DEFAULT_NULL_THRESHOLD)
    parser.add_argument("--alpha", type=float, default=CREIGHTON_ALPHA)
    args = parser.parse_args()

    fig = plot_magnetic_raster(
        args.raster,
        args.creighton_survey,
        args.snow_lake_survey,
        null_threshold=args.null_threshold,
        alpha=args.alpha,
    )
    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_png, dpi=300, bbox_inches="tight")
    if args.output_jpg is not None:
        args.output_jpg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output_jpg, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
