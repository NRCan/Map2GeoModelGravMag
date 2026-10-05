"""Numerical kernels for FFT-based gravity and magnetic forward modeling."""

import numpy as np
from scipy.interpolate import griddata
from GravMagfft2DGauss import filters_OPT, fft_backend
import logging
import time

log = logging.getLogger(__name__)


def kvalue(i: int, j: int, nx: int, ny: int, du: float, dv: float) -> tuple[float, float]:
    """
    Subroutine KVALUE finds the wavenumber coordinates of one
    element of a rectangular grid from subroutine FOURN.

    Input parameters:
      i   - index in the ky direction. (v)
      j   - index in the kx direction (u)
      nx  - dimension of grid in ky direction (a power of two).
      ny  - dimension of grid in kx direction (a power of two).
      du  - sample interval in the kx direction.
      dv  - sample interval in the ky direction.

    Output parameters:
      u   - the wavenumber coordinate in the kx direction.
      v   - the wavenumber coordinate in the ky direction.
    """
    nyqx = nx // 2 + 1
    nyqy = ny // 2 + 1

    if i <= nyqx:
        u = (i - 1) * du
    else:
        u = (i - nx - 1) * du

    if j <= nyqy:
        v = (j - 1) * dv
    else:
        v = (j - ny - 1) * dv

    return u, v


def kvalue1D(i: int | np.ndarray, nx: int, du: float) -> float | np.ndarray:
    """
    Subroutine KVALUE finds the wavenumber coordinates of one
    element of a rectangular grid from subroutine FOURN.

    Input parameters:
       i  - index in the kx direction.(u)
       nx - dimension of grid in kx direction (a power of two).
       dkx - sample interval in the kx direction.

    Output parameters:
       kx - the wavenumber coordinate in the kx direction.
    """
    nyqx = nx // 2 + 1

    if i <= nyqx:
        u = (i - 1) * du
    else:
        u = (i - nx - 1) * du

    return u


def dircos(incl: float, decl: float, azim: float) -> tuple[float, float, float]:
    """
    Calculates the direction cosines of a vector given its inclination, declination,
    and azimuth angles. The function converts angles from degrees to radians,
    performs mathematical operations to compute the direction cosines, and ensures
    small numeric inaccuracies are set to zero.

    Parameters
    ----------
    incl : float
        Inclination angle in degrees.
    decl : float
        Declination angle in degrees.
    azim : float
        Azimuth angle in degrees.

    Returns
    -------
    tuple[float, float, float]
        Direction-cosine components ``(a, b, c)``.
    """
    d2rad = 0.017453293
    xincl = incl * d2rad
    xdecl = decl * d2rad
    xazim = azim * d2rad

    a = np.cos(xincl) * np.cos(xdecl - xazim)
    b = np.cos(xincl) * np.sin(xdecl - xazim)
    c = np.sin(xincl)

    if abs(a) < 1e-6:
        a = 0
    if abs(b) < 1e-6:
        b = 0
    if abs(c) < 1e-6:
        c = 0

    return a, b, c


def lgwt(N: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the Gauss-Legendre nodes (x) and weights (w) for the N-point quadrature
    over a specified interval [a, b]. The function employs an iterative algorithm to
    compute the roots of Legendre polynomials and their corresponding weights.

    Args:
        N (int): Number of points for the Gauss-Legendre quadrature. Must be a positive
            integer greater than 1.
        a (float): Lower boundary of the interval over which the quadrature is computed.
        b (float): Upper boundary of the interval over which the quadrature is computed.

    Returns:
        tuple: Two arrays containing the nodes (x) and weights (w).

    Source:
        original Matlab code Written by Greg von Winckel - 02/25/2004
        converted to Python 2023 by G. Bellefleur

    Raises:
        ValueError: If N is not greater than 1.
        FloatingPointError: If the algorithm fails to converge due to numerical precision
            issues.
    """
    N = N - 1
    N1 = N + 1
    N2 = N + 2


    xu = np.linspace(-1, 1, N1)
    y = np.cos((2 * np.arange(N + 1) + 1) * np.pi / (2 * N + 2)) + (0.27 / N1) * np.sin(np.pi * xu * N / N2)

    y0 = 2
    eps = np.finfo(float).eps

    while np.max(np.abs(y - y0)) > eps:
        L = np.zeros((N1, N2))
        Lp = np.zeros((N1, N2))

        L[:, 0] = 1
        Lp[:, 0] = 0

        L[:, 1] = y
        Lp[:, 1] = 1

        for k in np.arange(2, N1 + 1):
            L[:, k] = ((2 * k - 1) * y * L[:, k - 1] - (k - 1) * L[:, k - 2]) / k

        # changed G Bellefleur decembre 2023
        #Lp = (N2) * (L[:, N1] - y * L[:, N2]) / (1 - y ** 2)
        Lp = (N2) * (L[:, N1-1] - y * L[:, N2-1]) / (1 - y ** 2)

        y0 = y
        # changed G Bellefleur decembre 2023
        #y = y0 - L[:, N2] / Lp
        y = y0 - L[:, N2-1] / Lp

    x = (a * (1 - y) + b * (1 + y)) / 2
    w = (b - a) / ((1 - y ** 2) * Lp ** 2) * (N2 / N1) ** 2

    return x, w

def fwdblock3Dv2_GFFT(sus, store3D, storex, storey, storez, FIELDx, FIELDy, FIELDz, FILTERX, FILTERY, FILTERZ, nz, z, incz, incx, incy, level, TF, methode, modeling, X, Y, ix, iy, Aix, Aiy, Lix, Liy, du, dv, perf_stats=None):
    """
    Performs forward modeling of a 3D susceptibility distribution using FFT-based
    methods. This function computes field components Fx, Fy, and Fz based on
    input parameters and the selected modeling method and component.

    Args:
        sus (ndarray): 3D susceptibility distribution array.
        store3D (ndarray): Reserved to store 3D array values during computation.
        storex (ndarray): Reserve for x-component intermediate storage.
        storey (ndarray): Reserve for y-component intermediate storage.
        storez (ndarray): Reserve for z-component intermediate storage.
        FIELDx (ndarray): Precomputed x-component field in the spatial domain.
        FIELDy (ndarray): Precomputed y-component field in the spatial domain.
        FIELDz (ndarray): Precomputed z-component field in the spatial domain.
        FILTERX (ndarray): Filter in the spatial domain for x-component.
        FILTERY (ndarray): Filter in the spatial domain for y-component.
        FILTERZ (ndarray): Filter in the spatial domain for z-component.
        nz (int): Total number of layers in the z-dimension.
        z (ndarray): 1D array representing depth levels.
        incz (float): Increment in the z-dimension.
        incx (float): Increment in the x-dimension.
        incy (float): Increment in the y-dimension.
        level (int): Current level of interest in modeling.
        TF (float): Total field value, depends on the modeling type.
        methode (int): Method of computation (e.g., 1 or another custom definition).
        modeling (int): Type of modeling to apply (e.g., 1 for direct modeling).
        X (ndarray): Coordinate array in x-dimension.
        Y (ndarray): Coordinate array in y-dimension.
        ix (int): Index along x-direction in the grid.
        iy (int): Index along y-direction in the grid.
        Aix (ndarray): Precomputed transformation parameter for x.
        Aiy (ndarray): Precomputed transformation parameter for y.
        Lix (int): Placeholder unused parameter.
        Liy (int): Placeholder unused parameter.
        du (float): Frequency domain increment in x.
        dv (float): Frequency domain increment in y.

    Returns:
        tuple: A tuple of three ndarrays (Fx, Fy, Fz) representing the computed
        field components in the x, y, and z directions respectively.

    Notes:
        The optimized code path uses only the single-component (`Fx`) branch.
    """
    ISI = 1e5

    if modeling == 1:
        FAC = TF
        GCC2KG = 1
    elif modeling == 2:
        FAC = ISI
        GCC2KG = 1e3

    Fx = np.zeros_like(storex)
    Fy = np.zeros_like(storex)
    Fz = np.zeros_like(storex)

    EXP = np.exp(-1j * (Aix[ix] * du * X + Aiy[iy] * dv * Y))

    for ll in np.arange(nz):
        #TODO recheck this
        # change to account array starting at 0 in python (vs matlab) G Bellefleur
        indice = int((z[level] - z[ll]) / incz + nz - 1)
        #indice = int((z[level] - z[ll]) / incz + nz)

        fft_ifft_start = time.perf_counter()
        storex = fft_backend.fft2(sus[:, :, ll] * GCC2KG * EXP)

        Axy = fft_backend.ifft2(storex * FILTERX[:, :, indice])
        storex = np.real(Axy * np.conj(EXP))
        if perf_stats is not None:
            perf_stats['fft_ifft_s'] = perf_stats.get('fft_ifft_s', 0.0) + (time.perf_counter() - fft_ifft_start)

        if methode == 1:
            storex *= FAC
        else:
            storex *= FAC / (incx * incy)

        Fx += storex

    return Fx, Fy, Fz

def glayer_gfft(*args, **kwargs):
    """Placeholder for the removed legacy gravity forward kernel path."""
    raise RuntimeError("Legacy non-optimized gravity kernel has been removed.")


def mlayer_gfft(*args, **kwargs):
    """Placeholder for the removed legacy magnetic forward kernel path."""
    raise RuntimeError("Legacy non-optimized magnetic kernel has been removed.")


def _step1_required_filter_levels(nz, z, incz, obs_level):
    """Map observation level sampling to the filter-depth indices required in step 1."""
    raw_indices = [int((z[obs_level] - z[ll]) / incz + nz - 1) for ll in range(nz)]
    unique_indices = sorted(set(raw_indices))
    in_bounds = all(0 <= idx < (2 * nz - 1) for idx in unique_indices)
    expected_count = len(unique_indices) == nz
    return raw_indices, unique_indices, (in_bounds and expected_count)


def _step1_levels_to_compute(nz0, nz, z, incz):
    """Return the filter levels that must be computed for the requested observation setup."""
    full_levels = list(range(2 * nz - 1))
    if nz0 != 1:
        return full_levels, False
    _, unique_indices, ok = _step1_required_filter_levels(nz=nz, z=z, incz=incz, obs_level=0)
    if not ok:
        return full_levels, False
    return unique_indices, True


def fwdmlayer(*args, **kwargs):
    """Placeholder for the removed legacy single-method forward-model path."""
    raise RuntimeError(
        "Legacy single-method forward path has been removed. "
        "Use fwdmlayer_multi_methods_optimized for optimized multi-method modeling."
    )


def fwdmlayer_multi_methods_optimized(
    modeling,
    methods,
    sus,
    nx,
    ny,
    nz,
    x,
    incx,
    y,
    incy,
    z,
    incz,
    mi,
    md,
    fi,
    fd,
    TF,
    z0,
    apply_drape_extrapolation,
    iddrape,
    Ddrape,
    Ix,
    Iy,
):
    """fwdmlayer_multi_methods_optimized helper."""
    return fwdmlayer_multi_methods_optimized_step3(
        modeling,
        methods,
        sus,
        nx,
        ny,
        nz,
        x,
        incx,
        y,
        incy,
        z,
        incz,
        mi,
        md,
        fi,
        fd,
        TF,
        z0,
        apply_drape_extrapolation,
        iddrape,
        Ddrape,
        Ix,
        Iy,
    )


def fwdmlayer_multi_methods_optimized_step3(
    modeling,
    methods,
    sus,
    nx,
    ny,
    nz,
    x,
    incx,
    y,
    incy,
    z,
    incz,
    mi,
    md,
    fi,
    fd,
    TF,
    z0,
    apply_drape_extrapolation,
    iddrape,
    Ddrape,
    Ix,
    Iy,
):
    """Execute the optimized multi-method FFT batching path for one modeling pass."""
    methods = list(methods)
    n_methods = len(methods)
    nz0 = np.shape(z0)
    if not nz0:
        nz0 = 1
    else:
        nz0 = nz0[0]

    levels_to_compute, step1_active = _step1_levels_to_compute(nz0=nz0, nz=nz, z=z, incz=incz)
    if not step1_active and nz0 == 1:
        logging.warning('[STEP1] guard failed in optimized batch path; using full filter precompute.')
    if step1_active:
        logging.info('[STEP1] active in optimized batch path: computing %d/%d filter levels', len(levels_to_compute), 2 * nz - 1)

    Aix, Lix = lgwt(Ix, 0, 1)
    Aiy, Liy = lgwt(Iy, 0, 1)
    du = 2 * np.pi / (nx * incx)
    dv = 2 * np.pi / (ny * incy)
    u0 = [kvalue1D(i, nx, du) for i in range(1, nx + 1)]
    v0 = [kvalue1D(j, ny, dv) for j in range(1, ny + 1)]
    # Use legacy-validated internal convention:
    # - internal arrays in (nx, ny)
    # - x/east on first axis, y/north on second axis
    # The API still returns current pipeline shape (ny, nx).
    sus_work = np.transpose(sus, (1, 0, 2))
    Xeast, Ynorth = np.meshgrid(x, y, indexing="ij")
    nrow, ncol = nx, ny

    FIELDx_all = np.zeros((n_methods, nrow, ncol, nz0))
    DATAdrape_all = np.zeros((n_methods, nrow, ncol))
    perf_stats_all = [
        {
            "filter_generation_s": 0.0,
            "fft_ifft_s": 0.0,
            "fwdmlayer_total_s": 0.0,
        }
        for _ in methods
    ]

    if modeling == 1:
        FAC = TF
        GCC2KG = 1
    elif modeling == 2:
        FAC = 1e5
        GCC2KG = 1e3
    else:
        raise ValueError(f"Unsupported modeling value: {modeling}")

    method_scale = np.array(
        [FAC if methode == 1 else FAC / (incx * incy) for methode in methods],
        dtype=float,
    )

    total_start = time.perf_counter()
    shared_fft_s = 0.0
    dummy_rho = np.zeros((nrow, ncol))
    dummy_store = np.zeros((nrow, ncol))
    h0 = np.arange(-(nz - 1) * incz, (nz - 1) * incz + 1, incz)

    for iy in np.arange(Iy):
        for ix in np.arange(Ix):
            u = u0 + Aix[ix] * du
            v = v0 + Aiy[iy] * dv
            U, V = np.meshgrid(u, v, indexing="ij")
            S = np.sqrt(U ** 2 + V ** 2)
            EXP = np.exp(-1j * (Aix[ix] * du * Xeast + Aiy[iy] * dv * Ynorth))
            EXP_CONJ = np.conj(EXP)

            fft_start = time.perf_counter()
            layer_fft = [
                fft_backend.fft2(sus_work[:, :, ll] * GCC2KG * EXP)
                for ll in range(nz)
            ]
            shared_fft_s += time.perf_counter() - fft_start

            filters_by_method = []
            for im, methode in enumerate(methods):
                filter_start = time.perf_counter()
                FILTERX = np.zeros((nrow, ncol, 2 * nz - 1), dtype=complex)
                if modeling == 1:
                    for level in levels_to_compute:
                        FILTX, _, _ = filters_OPT.m2DspectrumOPT(
                            U, V, S, dummy_rho, nx, ny, nz, x, incx, y, incy, 0, incz,
                            mi, md, fi, fd, TF, dummy_store, h0[level], methode, level
                        )
                        FILTERX[:, :, level] = FILTX[:, :]
                else:
                    for level in levels_to_compute:
                        FILTX, _, _, _, _, _ = filters_OPT.g2DspectrumOPT(
                            U, V, S, dummy_rho, nx, ny, nz, x, incx, y, incy, 0,
                            incz, dummy_store, h0[level], methode, level
                        )
                        FILTERX[:, :, level] = FILTX[:, :]
                filters_by_method.append(FILTERX)
                perf_stats_all[im]["filter_generation_s"] += time.perf_counter() - filter_start

            ifft_start = time.perf_counter()
            quad_weight = Lix[ix] * Liy[iy]
            for level in range(nz0):
                fx_level = np.zeros((n_methods, nrow, ncol))
                for ll in range(nz):
                    indice = int((z[level] - z[ll]) / incz + nz - 1)
                    fft_ll = layer_fft[ll]
                    for im in range(n_methods):
                        Axy = fft_backend.ifft2(fft_ll * filters_by_method[im][:, :, indice])
                        spatial = np.real(Axy * EXP_CONJ)
                        fx_level[im, :, :] += method_scale[im] * spatial
                FIELDx_all[:, :, :, level] += quad_weight * fx_level
            elapsed_ifft = time.perf_counter() - ifft_start
            for im in range(n_methods):
                perf_stats_all[im]["fft_ifft_s"] += elapsed_ifft / n_methods

    if n_methods > 0:
        shared_per_method = shared_fft_s / n_methods
        for im in range(n_methods):
            perf_stats_all[im]["fft_ifft_s"] += shared_per_method

    if apply_drape_extrapolation:
        U0, V0 = np.meshgrid(u0, v0, indexing="ij")
        S0 = np.sqrt(U0 ** 2 + V0 ** 2)
        ddrape_arr = np.asarray(Ddrape, dtype=float)
        if ddrape_arr.shape == (ny, nx):
            ddrape_work = np.transpose(ddrape_arr, (1, 0))
        elif ddrape_arr.shape == (nx, ny):
            ddrape_work = ddrape_arr
        else:
            raise ValueError(
                f"Ddrape shape mismatch: expected {(ny, nx)} or {(nx, ny)}, got {ddrape_arr.shape}."
            )
        iddrape_idx = int(np.ravel(np.atleast_1d(iddrape))[0])
        for im in range(n_methods):
            DATAdrape_all[im, :, :] = filters_OPT.derivative_filter_OPT(
                U0, V0, S0, FIELDx_all[im, :, :, iddrape_idx], ddrape_work, nx, ny, 5
            )

    total_s = time.perf_counter() - total_start
    for im in range(n_methods):
        perf_stats_all[im]["fwdmlayer_total_s"] = (
            perf_stats_all[im]["filter_generation_s"] + perf_stats_all[im]["fft_ifft_s"]
        )
    logging.info(
        "[OPT] Multi-method one-pass batch path active: methods=%d shared_fft_s=%.6f total_wall_s=%.6f",
        n_methods,
        shared_fft_s,
        total_s,
    )
    fieldx_out = np.transpose(FIELDx_all, (0, 2, 1, 3))
    datadrape_out = np.transpose(DATAdrape_all, (0, 2, 1))
    return fieldx_out, datadrape_out, perf_stats_all



