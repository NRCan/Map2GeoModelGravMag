import geopandas as gpd
import pytest

from Physical_rock_properties.assign_rock_prop import _count_independent_units, _resolve_source_unit_column


def test_count_independent_units_ignores_blank_and_missing_values():
    """Verify blank and missing unit identifiers are excluded from unique counts."""
    gdf = gpd.GeoDataFrame(
        {
            "UNIT_CODE": ["A1", "B2", "A1", None, "  ", "C3"],
        }
    )

    count = _count_independent_units(gdf, "UNIT_CODE")

    assert count == 3


def test_resolve_source_unit_column_prefers_unit_id_ns_when_present():
    """Verify the historical NatMap UNIT_ID_NS column wins when available."""
    gdf = gpd.GeoDataFrame(
        {
            "UNIT_ID_NS": ["U1"],
            "UNIT_CODE": ["C1"],
        }
    )

    column = _resolve_source_unit_column(gdf, {"key_column": "UNIT_CODE"})

    assert column == "UNIT_ID_NS"


def test_resolve_source_unit_column_falls_back_to_configured_key():
    """Verify non-NatMap files can use the lookup key name in the shapefile."""
    gdf = gpd.GeoDataFrame({"UNIT_CODE": ["C1"]})

    column = _resolve_source_unit_column(gdf, {"key_column": "UNIT_CODE"})

    assert column == "UNIT_CODE"


def test_resolve_source_unit_column_rejects_missing_columns():
    gdf = gpd.GeoDataFrame({"OTHER": ["U1"]})

    with pytest.raises(KeyError, match="UNIT_ID_NS.*UNIT_CODE"):
        _resolve_source_unit_column(gdf, {"key_column": "UNIT_CODE"})
