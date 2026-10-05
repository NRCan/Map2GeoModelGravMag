"""CRS resolution helpers shared by field coverage and resampling."""

from __future__ import annotations

from dataclasses import dataclass

from rasterio.crs import CRS


@dataclass(frozen=True)
class RasterCRSInfo:
    """Resolved CRS and provenance for one measured-field raster."""

    model_crs: CRS
    source_crs: CRS
    source: str
    reprojected_to_model_crs: bool

    def as_dict(self) -> dict[str, str | bool]:
        """Return serialization-friendly CRS provenance."""
        return {
            "model_crs": self.model_crs.to_string(),
            "source_crs": self.source_crs.to_string(),
            "source": self.source,
            "reprojected_to_model_crs": self.reprojected_to_model_crs,
        }


def parse_crs(value, *, label: str) -> CRS:
    """Parse a user CRS value and raise a targeted configuration error."""
    if value is None or str(value).strip() == "":
        raise ValueError(f"Missing required CRS value for `{label}`.")
    try:
        return CRS.from_user_input(value)
    except Exception as exc:
        raise ValueError(f"Invalid CRS value for `{label}`: {value!r}.") from exc


def resolve_raster_crs(
    *,
    embedded_crs,
    model_crs,
    configured_source_crs=None,
) -> RasterCRSInfo:
    """Resolve a raster CRS using configured, embedded, then assumed-model precedence."""
    parsed_model = parse_crs(model_crs, label="crs")
    if configured_source_crs is not None and str(configured_source_crs).strip() != "":
        parsed_source = parse_crs(configured_source_crs, label="configured field raster CRS")
        source = "configured"
    elif embedded_crs is not None:
        parsed_source = parse_crs(embedded_crs, label="embedded raster CRS")
        source = "embedded"
    else:
        parsed_source = parsed_model
        source = "assumed_model_crs"

    return RasterCRSInfo(
        model_crs=parsed_model,
        source_crs=parsed_source,
        source=source,
        reprojected_to_model_crs=parsed_source != parsed_model,
    )
