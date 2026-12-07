from __future__ import annotations

import numpy as np
import pytest

from UBC_util.load_ubc_models import _read_ubc_model_with_optional_air_layers


def _write_values(path, arr: np.ndarray) -> None:
    """Write flat floating-point model values in the text format expected by the loader."""
    flat = arr.reshape(-1, order="C")
    path.write_text(" ".join(str(float(v)) for v in flat), encoding="utf-8")


def test_sus_loader_adds_3_air_layers_when_nz60(tmp_path) -> None:
    """Verify three zero air layers are prepended when a 60-layer model targets 63 layers."""
    nx, ny, nz_file, target_nz = 2, 3, 60, 63
    src = np.ones((nx, ny, nz_file), dtype=float)
    sus_path = tmp_path / "model60.sus"
    _write_values(sus_path, src)

    out = _read_ubc_model_with_optional_air_layers(
        str(sus_path),
        nx=nx,
        ny=ny,
        target_nz=target_nz,
        add_air_layers=True,
        number_of_air_layers_to_add=3,
    )

    assert out.shape == (nx, ny, target_nz)
    assert np.allclose(out[:, :, :3], 0.0)
    assert np.allclose(out[:, :, 3:], 1.0)


def test_sus_loader_leaves_target_nz_unchanged(tmp_path) -> None:
    """Verify no air layers are added when the file already matches the target layer count."""
    nx, ny, target_nz = 2, 2, 63
    src = np.arange(nx * ny * target_nz, dtype=float).reshape(nx, ny, target_nz)
    sus_path = tmp_path / "model63.sus"
    _write_values(sus_path, src)

    out = _read_ubc_model_with_optional_air_layers(
        str(sus_path),
        nx=nx,
        ny=ny,
        target_nz=target_nz,
        add_air_layers=False,
        number_of_air_layers_to_add=0,
    )

    assert out.shape == src.shape
    assert np.allclose(out, src)


def test_sus_loader_raises_for_incompatible_nz(tmp_path) -> None:
    """Verify incompatible file layer counts raise a descriptive error."""
    nx, ny, nz_file, target_nz = 2, 2, 59, 63
    src = np.ones((nx, ny, nz_file), dtype=float)
    sus_path = tmp_path / "model59.sus"
    _write_values(sus_path, src)

    with pytest.raises(ValueError, match="Model depth mismatch"):
        _read_ubc_model_with_optional_air_layers(
            str(sus_path),
            nx=nx,
            ny=ny,
            target_nz=target_nz,
            add_air_layers=False,
            number_of_air_layers_to_add=0,
        )


def test_sus_loader_raises_for_negative_air_layer_count(tmp_path) -> None:
    """Verify negative requested air-layer counts are rejected."""
    nx, ny, target_nz = 2, 2, 63
    src = np.ones((nx, ny, target_nz), dtype=float)
    sus_path = tmp_path / "model63.sus"
    _write_values(sus_path, src)

    with pytest.raises(ValueError, match="number_of_air_layers_to_add must be >= 0"):
        _read_ubc_model_with_optional_air_layers(
            str(sus_path),
            nx=nx,
            ny=ny,
            target_nz=target_nz,
            add_air_layers=True,
            number_of_air_layers_to_add=-1,
        )
