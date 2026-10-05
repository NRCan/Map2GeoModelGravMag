"""Command-line utility for plotting geology and survey coverage."""

from __future__ import annotations

import argparse
from pathlib import Path

import alphashape
import geopandas as gpd
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import rasterio


def plot_shape_files(
    geology_file: str,
    mask_file: str,
    mineral_zone_file: str,
    gravity_raster_file: str,
    gravity_points_file: str,
    *,
    key_column: str,
    output_file: str,
    alpha: float = 0.005,
) -> None:
    """Plot geology, masks, mineral zones, and gravity survey footprints."""
    gdf = gpd.read_file(geology_file)
    gdf = gdf[~gdf.geometry.duplicated()]

    mask = gpd.read_file(mask_file)
    mask = mask[~mask.geometry.duplicated()]
    mask0 = mask.query("reg_flag == 0").dissolve()
    mineral_zone = gpd.read_file(mineral_zone_file)

    with rasterio.open(gravity_raster_file) as raster:
        agg_minx, agg_miny, agg_maxx, agg_maxy = raster.bounds

    gravity_points = gpd.read_file(gravity_points_file)
    points = gravity_points.geometry[gravity_points.geometry.type == "Point"]
    outline = alphashape.alphashape(points, alpha)
    gravity_outline = gpd.GeoDataFrame(geometry=[outline], crs=gravity_points.crs).to_crs(gdf.crs)

    fig, ax = plt.subplots(figsize=(10, 10))
    if "colors" in gdf.columns:
        gdf.plot(ax=ax, categorical=True, color=gdf["colors"], edgecolor=None)
    else:
        gdf.plot(ax=ax, column=key_column, categorical=True, cmap="tab20", edgecolor=None)
    mask0.plot(ax=ax, color="gray", alpha=0.5, edgecolor=None)
    mineral_zone.plot(ax=ax, marker="o", color="black", markersize=4)
    ax.add_patch(
        patches.Rectangle(
            (agg_minx, agg_miny),
            agg_maxx - agg_minx,
            agg_maxy - agg_miny,
            linewidth=2,
            edgecolor="red",
            facecolor="none",
        )
    )
    gravity_outline.boundary.plot(ax=ax, color="red", linewidth=2)

    xmin, ymin, xmax, ymax = gdf.total_bounds
    scale_length = 10000
    x0 = xmin + 0.005 * (xmax - xmin)
    y0 = ymin + 0.005 * (ymax - ymin)
    ax.plot([x0, x0 + scale_length], [y0, y0], color="black", linewidth=3)
    ax.text(x0 + scale_length / 2, y0 + (ymax - ymin) * 0.01, "10 km", ha="center", va="bottom")
    ax.set(title="Natmap Geology", xlabel="UTM x", ylabel="UTM y")

    destination = Path(output_file)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=300)
    plt.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geology", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--mineral-zone", required=True)
    parser.add_argument("--gravity-raster", required=True)
    parser.add_argument("--gravity-points", required=True)
    parser.add_argument("--key-column", default="UNIT_CODE")
    parser.add_argument("--output", required=True)
    parser.add_argument("--alpha", type=float, default=0.005)
    return parser


def main() -> None:
    """Parse command-line arguments and render the requested coverage plot."""
    args = _build_parser().parse_args()
    plot_shape_files(
        args.geology,
        args.mask,
        args.mineral_zone,
        args.gravity_raster,
        args.gravity_points,
        key_column=args.key_column,
        output_file=args.output,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
