from __future__ import annotations

from Util.crs_utils import resolve_raster_crs


def test_configured_raster_crs_overrides_embedded_metadata() -> None:
    info = resolve_raster_crs(
        embedded_crs="EPSG:4326",
        configured_source_crs="EPSG:32618",
        model_crs="EPSG:3158",
    )

    assert info.source == "configured"
    assert info.source_crs.to_epsg() == 32618
    assert info.reprojected_to_model_crs is True


def test_configured_raster_crs_is_used_when_embedded_crs_is_missing() -> None:
    info = resolve_raster_crs(
        embedded_crs=None,
        configured_source_crs="EPSG:4326",
        model_crs="EPSG:3158",
    )

    assert info.source == "configured"
    assert info.source_crs.to_epsg() == 4326
    assert info.reprojected_to_model_crs is True


def test_missing_raster_crs_is_assumed_to_match_model_without_reprojection() -> None:
    info = resolve_raster_crs(
        embedded_crs=None,
        configured_source_crs=None,
        model_crs="EPSG:3158",
    )

    assert info.source == "assumed_model_crs"
    assert info.source_crs == info.model_crs
    assert info.reprojected_to_model_crs is False
