from __future__ import annotations

import numpy as np

from GridUtil.postprocess import crop_modeling_outputs


def test_crop_modeling_outputs_includes_cropped_simulated_mag_tilt() -> None:
    """Verify cropping preserves simulated magnetic tilt maps alongside other outputs."""
    params = {"hpadding": 2.0, "dx": 1.0}
    ztop = 1.0
    dz = 1.0

    nx = ny = 8
    nz = 4
    three_d = np.arange(nx * ny * nz, dtype=np.float32).reshape(nx, ny, nz)
    density = three_d + 1.0
    magsus = three_d + 2.0

    simgrav_tilt = np.ones((nx, ny), dtype=np.float32) * 20
    simmag_tilt = np.ones((nx, ny), dtype=np.float32) * 40

    simgravfields = np.ones((3, nx, ny), dtype=np.float32)
    simmagfields = np.ones((3, nx, ny), dtype=np.float32) * 2

    out = crop_modeling_outputs(
        params=params,
        three_d_lf10=three_d,
        density=density,
        magsus=magsus,
        ztop=ztop,
        dz=dz,
        simgrav_tilt=simgrav_tilt,
        simmag_tilt=simmag_tilt,
        simgravfields=simgravfields,
        simmagfields=simmagfields,
    )

    assert out["cropped_2d"]["simmag_tilt"].shape == (4, 4)
    assert np.all(out["cropped_2d"]["simmag_tilt"] == 40)


def test_crop_modeling_outputs_rectangular_respects_dx_dy_padding_samples() -> None:
    """Verify rectangular grids use independent x/y padding sample counts when cropping."""
    params = {"hpadding": 2.0, "dx": 1.0, "dy": 0.5}
    ztop = 1.0
    dz = 1.0

    ny = 12
    nx = 14
    nz = 4
    three_d = np.arange(ny * nx * nz, dtype=np.float32).reshape(ny, nx, nz)
    density = three_d + 1.0
    magsus = three_d + 2.0

    simgrav_tilt = np.ones((ny, nx), dtype=np.float32) * 20
    simmag_tilt = np.ones((ny, nx), dtype=np.float32) * 40

    simgravfields = np.ones((3, ny, nx), dtype=np.float32)
    simmagfields = np.ones((3, ny, nx), dtype=np.float32) * 2

    out = crop_modeling_outputs(
        params=params,
        three_d_lf10=three_d,
        density=density,
        magsus=magsus,
        ztop=ztop,
        dz=dz,
        simgrav_tilt=simgrav_tilt,
        simmag_tilt=simmag_tilt,
        simgravfields=simgravfields,
        simmagfields=simmagfields,
    )

    assert out["pad_x"] == 2
    assert out["pad_y"] == 4
    assert out["cropped_2d"]["simmag_tilt"].shape == (4, 10)
    assert out["cropped_gravfields"].shape == (3, 4, 10)
    assert out["cropped_3d"]["three_d_lf10"].shape == (4, 10, 3)


def test_crop_modeling_outputs_allows_optional_models_and_tilts() -> None:
    """Verify cropping tolerates missing optional property volumes and tilt maps."""
    params = {"hpadding": 1.0, "dx": 1.0, "dy": 1.0}
    ztop = 1.0
    dz = 1.0
    ny = 6
    nx = 8
    nz = 3

    three_d = np.arange(ny * nx * nz, dtype=np.float32).reshape(ny, nx, nz)
    simgravfields = np.zeros((0, ny, nx), dtype=np.float32)
    simmagfields = np.zeros((0, ny, nx), dtype=np.float32)

    out = crop_modeling_outputs(
        params=params,
        three_d_lf10=three_d,
        density=None,
        magsus=None,
        ztop=ztop,
        dz=dz,
        simgrav_tilt=None,
        simmag_tilt=None,
        simgravfields=simgravfields,
        simmagfields=simmagfields,
    )

    assert out["cropped_3d"]["density"] is None
    assert out["cropped_3d"]["magsus"] is None
    assert out["cropped_2d"]["simgrav_tilt"] is None
    assert out["cropped_2d"]["simmag_tilt"] is None
    assert out["cropped_gravfields"].shape == (0, 4, 6)
    assert out["cropped_magfields"].shape == (0, 4, 6)


def test_crop_modeling_outputs_crops_measured_validity_masks() -> None:
    params = {"hpadding": 1.0, "dx": 1.0, "dy": 1.0}
    ny, nx, nz = 6, 8, 2
    three_d = np.ones((ny, nx, nz), dtype=np.float32)
    mag_mask = np.zeros((ny, nx), dtype=bool)
    grav_mask = np.ones((ny, nx), dtype=bool)
    mag_mask[2:4, 3:5] = True

    out = crop_modeling_outputs(
        params=params,
        three_d_lf10=three_d,
        density=None,
        magsus=None,
        ztop=0.0,
        dz=1.0,
        simgrav_tilt=None,
        simmag_tilt=None,
        simgravfields=np.zeros((0, ny, nx), dtype=np.float32),
        simmagfields=np.zeros((0, ny, nx), dtype=np.float32),
        fieldmag_valid_mask=mag_mask,
        fieldgravi_valid_mask=grav_mask,
    )

    assert out["fieldmag_valid_mask"].shape == (4, 6)
    assert out["fieldgravi_valid_mask"].shape == (4, 6)
    assert out["fieldmag_valid_mask"].dtype == np.bool_
    assert np.count_nonzero(out["fieldmag_valid_mask"]) == 4
    assert np.all(out["fieldgravi_valid_mask"])
