from __future__ import annotations

import numpy as np

import main
from GravMagfft2DGauss import GravMagUtil, gravmagfft2dgauss
from Util.grid_geometry import horizontal_cell_centers


def test_define_gravmag_params_adds_air_layers_with_ny_nx_shape() -> None:
    """Verify gravity/magnetic geometry arrays use `(ny, nx, nz)` after air-layer padding."""
    ny = 3
    nx = 2
    nz = 4
    ztop = 10.0
    dz = 10.0

    three_d = np.ones((ny, nx, nz), dtype=float)
    density = np.ones((ny, nx, nz), dtype=float) * 2.0
    magsus = np.ones((ny, nx, nz), dtype=float) * 3.0

    out = GravMagUtil.define_gravmag_params(
        params={},
        minx=0.0,
        miny=0.0,
        maxx=20.0,
        maxy=30.0,
        dx=10.0,
        dy=10.0,
        dz=dz,
        nx=nx,
        ny=ny,
        ztop=ztop,
        maxz=40.0,
        flight_elev=5.0,
        three_d_lf10=three_d,
        density=density,
        magsus=magsus,
    )

    out_three_d = out[0]
    out_density = out[1]
    out_magsus = out[2]
    Ddrape = out[13]

    assert out_three_d.shape == (ny, nx, nz + 1)
    assert out_density.shape == (ny, nx, nz + 1)
    assert out_magsus.shape == (ny, nx, nz + 1)
    assert Ddrape.shape == (ny, nx)
    np.testing.assert_allclose(out_three_d[:, :, 0], 0.0)
    np.testing.assert_allclose(out_density[:, :, 0], 0.0)
    np.testing.assert_allclose(out_magsus[:, :, 0], 0.0)


def test_world_centres_are_half_a_cell_inside_edges_without_changing_solver_centres() -> None:
    """World registration is corrected while the validated solver grid remains translated locally."""
    params = {
        "minx": 100.0,
        "maxx": 140.0,
        "miny": 200.0,
        "maxy": 260.0,
        "dx": 20.0,
        "dy": 20.0,
        "nx": 2,
        "ny": 3,
    }
    world_x, world_y = horizontal_cell_centers(params)
    np.testing.assert_allclose(world_x, [110.0, 130.0])
    np.testing.assert_allclose(world_y, [210.0, 230.0, 250.0])

    volume = np.ones((3, 2, 2), dtype=float)
    out = GravMagUtil.define_gravmag_params(
        params={},
        minx=100.0,
        miny=200.0,
        maxx=140.0,
        maxy=260.0,
        dx=20.0,
        dy=20.0,
        dz=10.0,
        nx=2,
        ny=3,
        ztop=10.0,
        maxz=20.0,
        flight_elev=5.0,
        three_d_lf10=volume,
        density=volume,
        magsus=volume,
    )
    np.testing.assert_allclose(out[6], [100.0, 120.0])
    np.testing.assert_allclose(out[7], [200.0, 220.0, 240.0])


def test_main_forward_calls_use_air_augmented_layer_count(monkeypatch) -> None:
    """Forward modeling must integrate every air and earth layer in the augmented volume."""
    ny, nx = 3, 2
    nz_earth = 4
    nz_forward = 5
    received_nz = []
    received_horizontal_coordinates = []

    def _fake_gravmagfft2dgauss(*args):
        received_nz.append(args[14])
        received_horizontal_coordinates.append(
            tuple(np.asarray(args[index]).copy() for index in (9, 10, 15, 16))
        )
        params = args[-1]
        methods = (
            params["gravi_modeling_methods"]
            if params["modeling"] == 2
            else params["mag_modeling_methods"]
        )
        return np.zeros((len(methods), ny, nx), dtype=np.float32)

    monkeypatch.setattr(main.gravmagfft2dgauss, "gravmagfft2dgauss", _fake_gravmagfft2dgauss)

    geom = {
        "xtopo": np.zeros(nx * ny),
        "ytopo": np.zeros(nx * ny),
        "zdrape": np.zeros(nx * ny),
        "Ddrape": np.zeros((ny, nx)),
        "iddrape": 0,
        "x": np.arange(nx + 2, dtype=float),
        "y": np.arange(ny + 2, dtype=float),
        "z": np.arange(nz_forward + 2, dtype=float),
        "nx": nx,
        "ny": ny,
        "nz": nz_earth,
        "nz_earth": nz_earth,
        "nz_forward": nz_forward,
        "n_air_layers": nz_forward - nz_earth,
        "xc": np.arange(nx, dtype=float),
        "yc": np.arange(ny, dtype=float),
        "zc": np.arange(nz_forward, dtype=float),
        "X2d": np.zeros((ny, nx)),
        "Y2d": np.zeros((ny, nx)),
    }
    params = {
        "gravi_modeling_methods": [1],
        "mag_modeling_methods": [1],
    }
    density = np.ones((ny, nx, nz_forward), dtype=np.float32)
    magsus = np.ones((ny, nx, nz_forward), dtype=np.float32)

    main._run_forward_fields(density, magsus, geom, 90.0, 0.0, 60000.0, params)

    assert received_nz == [nz_forward, nz_forward]
    for x_edges, y_edges, x_centres, y_centres in received_horizontal_coordinates:
        np.testing.assert_array_equal(x_edges, geom["x"])
        np.testing.assert_array_equal(y_edges, geom["y"])
        np.testing.assert_array_equal(x_centres, geom["xc"])
        np.testing.assert_array_equal(y_centres, geom["yc"])


def test_gravmagfft2dgauss_returns_components_as_ny_nx(monkeypatch) -> None:
    """Verify modeled component stacks are returned in `(n_components, ny, nx)` order."""
    ny = 3
    nx = 5
    received_kernel_methods = []

    def _fake_configure_fft_backend(*_args, **_kwargs):
        """Stand in for FFT backend configuration without touching global state."""
        return None

    def _fake_backend_info():
        """Return deterministic backend metadata for patched forward-model tests."""
        return "fake", 1

    def _fake_fwdmlayer_multi_methods_optimized(
        _modeling,
        methods,
        _sus,
        _nx,
        _ny,
        _nz,
        _x,
        _incx,
        _y,
        _incy,
        _z,
        _incz,
        _mi,
        _md,
        _fi,
        _fd,
        _TF,
        _z0,
        _apply_drape_extrapolation,
        _iddrape,
        _Ddrape,
        _Ix,
        _Iy,
    ):
        """Return deterministic synthetic fields shaped like the optimized kernel output."""
        received_kernel_methods.append(list(methods))
        n_methods = len(methods)
        fieldx = np.zeros((n_methods, ny, nx, 1), dtype=float)
        datadrape = np.zeros((n_methods, ny, nx), dtype=float)
        perf = [{"fwdmlayer_total_s": 0.0, "filter_generation_s": 0.0, "fft_ifft_s": 0.0} for _ in methods]
        return fieldx, datadrape, perf

    monkeypatch.setattr(gravmagfft2dgauss.fft_backend, "configure_fft_backend", _fake_configure_fft_backend)
    monkeypatch.setattr(gravmagfft2dgauss.fft_backend, "backend_info", _fake_backend_info)
    monkeypatch.setattr(
        gravmagfft2dgauss.fwd,
        "fwdmlayer_multi_methods_optimized",
        _fake_fwdmlayer_multi_methods_optimized,
    )

    params = {
        "fft_workers": 1,
        "sampling_mode": "downward_continuation",
        "Ix": 2,
        "modeling": 2,
        "gravi_modeling_methods": [1, 4],
        "calc_field_above_ground": 0,
    }

    out = gravmagfft2dgauss.gravmagfft2dgauss(
        three_d=np.zeros((ny, nx, 4), dtype=float),
        xtopo=np.zeros(nx * ny),
        ytopo=np.zeros(nx * ny),
        zdrape=np.zeros(nx * ny),
        Ddrape=np.zeros((ny, nx)),
        iddrape=0,
        fi=90.0,
        fd=0.0,
        TF=60000.0,
        x=np.arange(nx + 2, dtype=float),
        y=np.arange(ny + 2, dtype=float),
        z=np.arange(6, dtype=float),
        nx=nx,
        ny=ny,
        nz=4,
        xc=np.arange(nx, dtype=float),
        yc=np.arange(ny, dtype=float),
        zc=np.arange(4, dtype=float),
        X2d=np.zeros((ny, nx)),
        Y2d=np.zeros((ny, nx)),
        params=params,
    )

    assert out.shape == (2, ny, nx)
    assert received_kernel_methods == [[2, 5]]


def test_gravmagfft2dgauss_sampling_mode_is_authoritative(monkeypatch) -> None:
    """Verify canonical sampling mode overrides deprecated elevation toggles in saved params."""
    ny = 3
    nx = 5

    def _fake_configure_fft_backend(*_args, **_kwargs):
        """Stand in for FFT backend configuration without touching global state."""
        return None

    def _fake_backend_info():
        """Return deterministic backend metadata for patched forward-model tests."""
        return "fake", 1

    def _fake_fwdmlayer_multi_methods_optimized(
        _modeling,
        methods,
        _sus,
        _nx,
        _ny,
        _nz,
        _x,
        _incx,
        _y,
        _incy,
        _z,
        _incz,
        _mi,
        _md,
        _fi,
        _fd,
        _TF,
        _z0,
        _apply_drape_extrapolation,
        _iddrape,
        _Ddrape,
        _Ix,
        _Iy,
    ):
        """Return deterministic synthetic fields shaped like the optimized kernel output."""
        n_methods = len(methods)
        fieldx = np.zeros((n_methods, ny, nx, 1), dtype=float)
        datadrape = np.zeros((n_methods, ny, nx), dtype=float)
        perf = [{"fwdmlayer_total_s": 0.0, "filter_generation_s": 0.0, "fft_ifft_s": 0.0} for _ in methods]
        return fieldx, datadrape, perf

    monkeypatch.setattr(gravmagfft2dgauss.fft_backend, "configure_fft_backend", _fake_configure_fft_backend)
    monkeypatch.setattr(gravmagfft2dgauss.fft_backend, "backend_info", _fake_backend_info)
    monkeypatch.setattr(
        gravmagfft2dgauss.fwd,
        "fwdmlayer_multi_methods_optimized",
        _fake_fwdmlayer_multi_methods_optimized,
    )

    params = {
        "fft_workers": 1,
        "apply_drape_continuation": 0,
        "sampling_mode": "downward_continuation",
        "Ix": 2,
        "modeling": 2,
        "gravi_modeling_methods": [1],
        "calc_field_above_ground": 0,
    }

    out = gravmagfft2dgauss.gravmagfft2dgauss(
        three_d=np.zeros((ny, nx, 4), dtype=float),
        xtopo=np.zeros(nx * ny),
        ytopo=np.zeros(nx * ny),
        zdrape=np.zeros(nx * ny),
        Ddrape=np.zeros((ny, nx)),
        iddrape=0,
        fi=90.0,
        fd=0.0,
        TF=60000.0,
        x=np.arange(nx + 2, dtype=float),
        y=np.arange(ny + 2, dtype=float),
        z=np.arange(6, dtype=float),
        nx=nx,
        ny=ny,
        nz=4,
        xc=np.arange(nx, dtype=float),
        yc=np.arange(ny, dtype=float),
        zc=np.arange(4, dtype=float),
        X2d=np.zeros((ny, nx)),
        Y2d=np.zeros((ny, nx)),
        params=params,
    )

    assert out.shape == (1, ny, nx)
