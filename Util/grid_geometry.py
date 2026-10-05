"""Canonical horizontal grid geometry helpers.

Public/model coordinates use outer cell edges as bounds and cell centres as
sample coordinates.  The forward solver keeps its historical translated local
coordinates separately because its numerical implementation has been validated
against an independent reference code.
"""

from __future__ import annotations

import math

import numpy as np


def cell_centers_from_edges(
    minimum: float,
    maximum: float,
    spacing: float,
    count: int | None = None,
    *,
    axis_name: str = "axis",
) -> np.ndarray:
    """Return regularly spaced cell centres for edge-defined bounds."""
    minimum = float(minimum)
    maximum = float(maximum)
    spacing = float(spacing)
    if spacing <= 0.0:
        raise ValueError(f"{axis_name} spacing must be > 0, got {spacing}")
    if maximum <= minimum:
        raise ValueError(
            f"{axis_name} bounds must increase, got minimum={minimum}, maximum={maximum}"
        )

    exact_count = (maximum - minimum) / spacing
    resolved_count = int(round(exact_count)) if count is None else int(count)
    if resolved_count <= 0:
        raise ValueError(f"{axis_name} cell count must be > 0, got {resolved_count}")
    if not math.isclose(exact_count, resolved_count, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(
            f"{axis_name} span must be an integer multiple of spacing: "
            f"span={maximum - minimum}, spacing={spacing}, count={resolved_count}"
        )

    return minimum + (np.arange(resolved_count, dtype=float) + 0.5) * spacing


def horizontal_cell_centers(params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return west-to-east and south-to-north centres for the modeled grid."""
    x_centres = cell_centers_from_edges(
        params["minx"],
        params["maxx"],
        params["dx"],
        params.get("nx"),
        axis_name="x",
    )
    y_centres = cell_centers_from_edges(
        params["miny"],
        params["maxy"],
        params["dy"],
        params.get("ny"),
        axis_name="y",
    )
    return x_centres, y_centres
