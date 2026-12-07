from __future__ import annotations

from types import SimpleNamespace

import albumentations as A
import numpy as np
import pytest

from UBC_util.UBC_grid_modeling import _save_npz_output
from Util.npz_io import read_npz_metadata, save_npz


def test_npz_round_trip_preserves_nonfinite_arrays_without_pickle(tmp_path) -> None:
    values = np.array([1.0, np.nan, np.inf, -np.inf], dtype=np.float32)
    archive_path = tmp_path / "nonfinite.npz"

    save_npz(
        archive_path,
        arrays={"values": values},
        metadata={"nonfinite_scalars": [np.nan, np.inf, -np.inf]},
    )

    with np.load(archive_path, allow_pickle=False) as archive:
        metadata = read_npz_metadata(archive)
        for name in archive.files:
            assert not archive[name].dtype.hasobject
        np.testing.assert_equal(archive["values"], values)

    decoded_scalars = metadata["nonfinite_scalars"]
    assert np.isnan(decoded_scalars[0])
    assert decoded_scalars[1] == np.inf
    assert decoded_scalars[2] == -np.inf


def test_albumentations_replay_survives_metadata_round_trip(tmp_path) -> None:
    compose = A.ReplayCompose([A.HorizontalFlip(p=1.0)])
    image = np.arange(6, dtype=np.float32).reshape(2, 3)
    mask = np.array([[1, 0, 0], [0, 1, 1]], dtype=np.uint8)
    replay = compose(image=image, mask=mask)["replay"]
    archive_path = tmp_path / "replay.npz"

    save_npz(archive_path, arrays={"image": image}, metadata={"replay_2d": replay})

    with np.load(archive_path, allow_pickle=False) as archive:
        decoded_replay = read_npz_metadata(archive)["replay_2d"]
    replayed = A.ReplayCompose.replay(decoded_replay, image=image, mask=mask)

    np.testing.assert_array_equal(replayed["image"], np.fliplr(image))
    np.testing.assert_array_equal(replayed["mask"], np.fliplr(mask))


@pytest.mark.parametrize("value", [None, np.array([object()], dtype=object)])
def test_save_npz_rejects_values_that_would_require_pickle(tmp_path, value) -> None:
    with pytest.raises(TypeError):
        save_npz(tmp_path / "unsafe.npz", arrays={"unsafe": value}, metadata={})


def test_optional_ubc_npz_uses_pickle_free_schema(tmp_path) -> None:
    ubc_inputs = SimpleNamespace(
        dx=10.0,
        dy=20.0,
        dz=30.0,
        x=np.array([0.0, 10.0]),
        y=np.array([0.0, 20.0]),
        z=np.array([0.0, -30.0]),
        xc=np.array([5.0]),
        yc=np.array([10.0]),
        zc=np.array([-15.0]),
    )
    archive_path = tmp_path / "ubc.npz"
    density = np.array([[[np.nan]]], dtype=np.float32)

    _save_npz_output(
        archive_path,
        density=density,
        magsus=np.ones((1, 1, 1), dtype=np.float32),
        gravfields=np.ones((1, 1, 1), dtype=np.float32),
        magfields=np.ones((1, 1, 1), dtype=np.float32),
        geom={"nx": 1, "ny": 1, "nz": 1},
        ubc_inputs=ubc_inputs,
        params={"path_output": "outputs/ubc/"},
        export_frame_mode="reference_compat",
    )

    with np.load(archive_path, allow_pickle=False) as archive:
        metadata = read_npz_metadata(archive)
        for name in archive.files:
            assert not archive[name].dtype.hasobject
        np.testing.assert_equal(archive["density_3D"], density)

    assert metadata["schema_version"] == 2
    assert metadata["format"] == "Map2GeoModelGravMag"
    assert metadata["producer"] == "Map2GeoModelGravMag"
    assert metadata["ubc_export_frame_mode"] == "reference_compat"
