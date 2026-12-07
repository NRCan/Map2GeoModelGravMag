from __future__ import annotations

import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from GridUtil import gridutil


class _FakeTransform:
    """Affine-like transform stub that scales integer indices to coordinates."""
    b = 0.0
    d = 0.0

    def __mul__(self, rc: tuple[int, int]) -> tuple[float, float]:
        """Convert raster indices to deterministic test coordinates."""
        col, row = rc
        return float(col), float(row)


class _FakeRaster:
    """Rasterio-like dataset stub with predictable data and index behavior."""
    def __init__(self) -> None:
        """Create a coordinate-valued raster band with a simple transform."""
        self.transform = _FakeTransform()
        row_centres = np.arange(300, dtype=float)[:, None] + 0.5
        col_centres = np.arange(300, dtype=float)[None, :] + 0.5
        self._data = row_centres * 100.0 + col_centres
        self.height, self.width = self._data.shape
        self.crs = None

    def read(self, _band: int, masked: bool = False) -> np.ndarray:
        """Return the stored raster band regardless of requested index."""
        if masked:
            return np.ma.array(self._data, mask=np.zeros_like(self._data, dtype=bool))
        return self._data

    def index(self, x: float, y: float) -> tuple[int, int]:
        """Convert world coordinates back to nearest integer raster indices."""
        # row, col
        return int(round(y)), int(round(x))

    def xy(self, row: int, col: int, offset: str = "center") -> tuple[float, float]:
        """Return pixel-centre coordinates like rasterio DatasetReader.xy."""
        assert offset == "center"
        return float(col) + 0.5, float(row) + 0.5

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        return None


def test_get_field_data_returns_canonical_ny_nx_shape(monkeypatch) -> None:
    """Verify field loading returns arrays in canonical `(ny, nx)` orientation."""
    monkeypatch.setattr(gridutil.rasterio, "open", lambda _fn: _FakeRaster())

    params = {
        "minx": 20.0,
        "maxx": 24.0,
        "miny": 40.0,
        "maxy": 46.0,
        "dx": 1.0,
        "dy": 2.0,
        "nx": 4,
        "ny": 3,
    }

    out = gridutil.GetFieldData(params, "fake.tif")

    assert out.shape == (3, 4)
    expected = np.array(
        [
            [4120.5, 4121.5, 4122.5, 4123.5],
            [4320.5, 4321.5, 4322.5, 4323.5],
            [4520.5, 4521.5, 4522.5, 4523.5],
        ]
    )
    np.testing.assert_allclose(out, expected)


def test_get_field_data_reads_pixel_centres_and_returns_south_to_north_rows(monkeypatch) -> None:
    """A north-up source raster is sampled at centres and converted to internal row order."""
    source = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    memory_file = MemoryFile()
    with memory_file.open(
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype=source.dtype,
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
    ) as dataset:
        dataset.write(source, 1)

    monkeypatch.setattr(gridutil.rasterio, "open", lambda _fn: memory_file.open())
    params = {
        "minx": 0.0,
        "maxx": 2.0,
        "miny": 0.0,
        "maxy": 2.0,
        "dx": 1.0,
        "dy": 1.0,
        "nx": 2,
        "ny": 2,
    }

    out = gridutil.GetFieldData(params, "memory.tif")

    np.testing.assert_allclose(out, [[30.0, 40.0], [10.0, 20.0]])
    memory_file.close()


def test_get_field_data_with_mask_uses_strict_greater_than_and_native_mask(monkeypatch) -> None:
    """Validity requires finite, unmasked values strictly greater than the threshold."""
    raster = _FakeRaster()
    raster._data[:] = 10.0
    source_mask = np.zeros_like(raster._data, dtype=bool)
    raster._data[41, 20] = -9999.0  # equality is invalid
    raster._data[43, 21] = -10000.0
    raster._data[41, 23] = np.nan
    source_mask[45, 22] = True

    def _read(_band: int, masked: bool = False):
        if masked:
            return np.ma.array(raster._data, mask=source_mask)
        return raster._data

    raster.read = _read
    monkeypatch.setattr(gridutil.rasterio, "open", lambda _fn: raster)

    params = {
        "minx": 20.0,
        "maxx": 24.0,
        "miny": 40.5,
        "maxy": 46.5,
        "dx": 1.0,
        "dy": 2.0,
        "nx": 4,
        "ny": 3,
        "crs": "EPSG:3158",
    }

    field, valid = gridutil.GetFieldDataWithMask(
        params, "fake.tif", -9999.0, field_kind="magnetic"
    )

    assert field.shape == valid.shape == (3, 4)
    assert np.all(np.isfinite(field))
    assert valid[0, 0] == np.bool_(False)
    assert valid[1, 1] == np.bool_(False)
    assert valid[2, 2] == np.bool_(False)
    assert valid[0, 3] == np.bool_(False)
    assert valid[0, 1] == np.bool_(True)
    assert params["fieldmag_crs_source"] == "assumed_model_crs"
    assert params["fieldmag_reprojected_to_model_crs"] is False


def test_get_field_data_with_mask_reprojects_embedded_crs_and_mask(monkeypatch) -> None:
    source = np.array([[1.0, 2.0], [3.0, -9999.0]], dtype=np.float32)
    memory_file = MemoryFile()
    with memory_file.open(
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype=source.dtype,
        crs="EPSG:4326",
        transform=from_origin(10.0, 12.0, 1.0, 1.0),
    ) as dataset:
        dataset.write(source, 1)

    monkeypatch.setattr(gridutil.rasterio, "open", lambda _fn: memory_file.open())
    minx, miny, maxx, maxy = transform_bounds("EPSG:4326", "EPSG:3857", 10.0, 10.0, 12.0, 12.0)
    params = {
        "minx": minx,
        "maxx": maxx,
        "miny": miny,
        "maxy": maxy,
        "dx": (maxx - minx) / 2.0,
        "dy": (maxy - miny) / 2.0,
        "nx": 2,
        "ny": 2,
        "crs": "EPSG:3857",
    }

    field, valid = gridutil.GetFieldDataWithMask(
        params, "memory.tif", -9999.0, field_kind="magnetic"
    )

    assert field.shape == valid.shape == (2, 2)
    assert np.all(np.isfinite(field))
    assert np.count_nonzero(valid) == 3
    assert params["fieldmag_source_crs"] == "EPSG:4326"
    assert params["fieldmag_crs_source"] == "embedded"
    assert params["fieldmag_reprojected_to_model_crs"] is True
    memory_file.close()
