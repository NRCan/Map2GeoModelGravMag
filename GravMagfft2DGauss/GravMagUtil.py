"""Grid, filtering, field-metadata, and model-preparation utilities."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.fftpack import fft2, ifft2
import scipy.fftpack as fftpack
import logging

log = logging.getLogger(__name__)

def compute_cutoff(delta_m, min_wavelength_m):
    """
    delta_m: sampling (50–200 m)
    min_wavelength_m: smallest wavelength to preserve
    Returns normalized cutoff (0-0.5)
    """
    nyquist = 1 / (2 * delta_m)
    fc = 1 / min_wavelength_m
    normalized = fc / nyquist
    return min(normalized, 0.5)

def butterworth_lowpass_2d(data, cutoff, order=4):
    """
    Apply a 2D Butterworth low-pass (high-cut) filter to remove
    high-frequency coherent noise from gravity or magnetic grids.

    Parameters
    ----------
    data : 2D numpy array
        Input gravity / magnetic grid.
    cutoff : float
        Normalized cutoff frequency (0–1), where 1 = Nyquist.
        Example: 0.1 keeps only smooth features, 0.3 keeps more detail.
    order : int
        Order of the Butterworth filter (higher = sharper cutoff).

    Returns
    -------
    filtered : 2D numpy array
        Low-pass filtered grid.
    """

    # FFT
    F = fftpack.fftshift(fftpack.fft2(data))

    ny, nx = data.shape
    y = np.linspace(-1, 1, ny)
    x = np.linspace(-1, 1, nx)
    xx, yy = np.meshgrid(x, y)
    r = np.sqrt(xx**2 + yy**2)

    # Butterworth low-pass filter
    H = 1 / (1 + (r / cutoff)**(2 * order))

    # Apply filter
    F_filtered = F * H

    # Inverse FFT
    filtered = np.real(fftpack.ifft2(fftpack.ifftshift(F_filtered)))

    return filtered

def butterworth_lowpass_nan_safe(field,
                                 cutoff,
                                 *,
                                 fill="mean",
                                 restore_nan=True):
    """
    Wrapper around butterworth_lowpass_2d(...) that handles NaNs
    by filling them before filtering and optionally restoring NaNs afterward.

    Parameters
    ----------
    field : array-like
        2D input array.
    cutoff : float
        Cutoff frequency passed to butterworth_lowpass_2d.
    fill : {"zero", "mean", "median"}
        Strategy to fill NaNs before filtering.
    restore_nan : bool
        If True, NaNs are restored at their original locations.

    Returns
    -------
    filtered : np.ndarray
        2D filtered array.
    """
    field = np.asarray(field, dtype=float)

    valid = np.isfinite(field)
    if not valid.all():
        if fill == "zero":
            field_filled = np.where(valid, field, 0.0)
        elif fill == "mean":
            m = np.nanmean(field)
            field_filled = np.where(valid, field, m)
        elif fill == "median":
            m = np.nanmedian(field)
            field_filled = np.where(valid, field, m)
        else:
            raise ValueError("fill must be one of: 'zero', 'mean', 'median'")
    else:
        field_filled = field

    # --- call your existing filter ---
    filtered = butterworth_lowpass_2d(field_filled, cutoff)

    if restore_nan and not valid.all():
        filtered = np.where(valid, filtered, np.nan)

    return filtered
def dircos(incl: float, decl: float, azim: float) -> tuple[float, float, float]:
    """
    Calculate direction cosines for inclination, declination, and azimuth angles.

    Values whose absolute magnitude is below ``1e-6`` are returned as zero.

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


def kvalue1D(i: int, nx: int, du: float) -> float:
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


def _build_uv_legacy_compatible(nx: int, ny: int, du: float, dv: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Build spectral wavenumber grids with legacy-compatible semantics.

    Legacy code used ``np.meshgrid(v, u)``. That preserves historical directional
    behavior on square grids, but it is not shape-safe for rectangular grids.
    """
    u = np.array([kvalue1D(i, nx, du) for i in range(1, nx + 1)])
    v = np.array([kvalue1D(j, ny, dv) for j in range(1, ny + 1)])
    if nx == ny:
        # Legacy parity path.
        return np.meshgrid(v, u)
    return np.meshgrid(u, v, indexing="xy")


def Upward_filter(nx: int, ny: int, incx: float, incy: float, Field: np.ndarray, h: float) -> np.ndarray:
    """
    Computes the upward continuation of a scalar field using the Fourier transform method.

    This function performs an upward continuation of a given 2D scalar field using Fourier
    domain filtering. The method applies a filter to the field in the wavenumber domain
    to simulate the continuation of the field to a higher plane. The upward continuation
    is commonly used in geophysics for processing potential field data.

    Args:
        nx (int): Number of points in the x-direction of the field.
        ny (int): Number of points in the y-direction of the field.
        incx (float): Increment in the x-direction of the field.
        incy (float): Increment in the y-direction of the field.
        Field (numpy.ndarray): 2D array representing the scalar field to be continued.
        h (float): Height at which the upward continuation is to be performed.

    Returns:
        numpy.ndarray: The upward continued scalar field as a 2D array.
    """
    logging.info('Upward continuation at: %s:', h)

    # Wavenumber
    du = 2 * np.pi / (nx * incx)
    dv = 2 * np.pi / (ny * incy)

    U, V = _build_uv_legacy_compatible(nx, ny, du, dv)
    S = np.sqrt(U ** 2 + V ** 2)

    FFTField = fft2(Field)
    FieldUpward = np.real(ifft2(np.exp(-S * h) * FFTField))

    return FieldUpward


def gradient_filters(nx: int, ny: int, incx: float, incy: float, Field: np.ndarray) -> tuple[
    np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute horizontal and vertical gradients of a given field using Fourier Transform.

    This function calculates the horizontal gradients in north and east directions along
    with the vertical gradient of a 2D field using the Fourier spectral method. The input
    field is transformed into the frequency domain, gradients are determined in this
    domain, and then transformed back into the spatial domain.

    Parameters
    ----------
    nx : int
        The number of grid points in the x-direction (longitude).
    ny : int
        The number of grid points in the y-direction (latitude).
    incx : float
        The grid spacing in the x-direction.
    incy : float
        The grid spacing in the y-direction.
    Field : numpy.ndarray
        A 2D numpy array representing the field for which gradients need to be calculated.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        A tuple containing three 2D numpy arrays:
        - The northward gradient of the field (DXField).
        - The eastward gradient of the field (DYField).
        - The vertical gradient of the field (DZField).
    """
    logging.info('Horizontal and Vertical gradients')
    # Wavenumber
    du = 2 * np.pi / (nx * incx)
    dv = 2 * np.pi / (ny * incy)

    U, V = _build_uv_legacy_compatible(nx, ny, du, dv)
    S = np.sqrt(U ** 2 + V ** 2)

    FFTField = fft2(Field)

    DXField = np.real(ifft2(1j * U * FFTField))  # North direction
    DYField = np.real(ifft2(1j * V * FFTField))  # East direction
    DZField = np.real(ifft2(S * FFTField))  # vertical direction

    return DXField, DYField, DZField


def Tilt_filter(nx: int, ny: int, incx: float, incy: float, Field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculates the tilt continuation of a given field and the horizontal gradient in Fourier domain.

    This function computes the tilt angle and horizontal gradient (first derivative of the field
    in the horizontal plane) from a given 2D input field using Fourier Transform methods. The tilt
    continuation is defined based on the slopes in all three directions: north (DX), east (DY), and
    vertical (DZ).

    Parameters:
        nx (int): Number of grid points in the x-direction.
        ny (int): Number of grid points in the y-direction.
        incx (float): Spacing increment in the x-direction.
        incy (float): Spacing increment in the y-direction.
        Field (np.ndarray): 2D array representing the field values in spatial domain.

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple where the first element is a 2D array representing
        the computed tilt angles (arctangent of vertical derivative to horizontal gradient),
        and the second element is a 2D array of the horizontal gradients (magnitude of the field's
        first derivative in the horizontal plane).
    """
    logging.info('Tilt continuation')
    # Wavenumber
    du = 2 * np.pi / (nx * incx)
    dv = 2 * np.pi / (ny * incy)

    U, V = _build_uv_legacy_compatible(nx, ny, du, dv)
    S = np.sqrt(U ** 2 + V ** 2)

    FFTField = fft2(Field)

    DXField = np.real(ifft2(1j * U * FFTField))  # North direction
    DYField = np.real(ifft2(1j * V * FFTField))  # east direction
    DZField = np.real(ifft2(S * FFTField))  # vertical direction

    HorizGradient1 = np.sqrt(DXField ** 2 + DYField ** 2)
    Tilt1 = np.arctan2(DZField, HorizGradient1)

    return Tilt1, HorizGradient1

def RTP_filter(nx: int, ny: int, incx: float, incy: float, Field: np.ndarray, TF: float, incl: float, decl: float,
               lowlat: int, epsilon: float) -> np.ndarray:
    """
        Perform Reduced to Pole (RTP) filtering on magnetic data.

        This function converts magnetic anomaly data from an observed profile into
        its equivalent as if measured at the magnetic pole, where inclination equals
        90 degrees. The calculation differs depending on whether the input data is
        at low magnetic latitude or if noise is included. The operation includes
        Fourier domain transformations and uses wavenumber calculations for regional
        field adjustments. The processed field data is returned to the spatial domain
        after application of RTP filtering in the Fourier domain.

        Parameters:
            nx (int): Number of grid points along the x-direction.
            ny (int): Number of grid points along the y-direction.
            incx (float): Grid spacing in the x-direction.
            incy (float): Grid spacing in the y-direction.
            Field (np.ndarray): 2D array representing the observed magnetic field anomaly.
            TF (float): Total field intensity.
            incl (float): Magnetic inclination angle in degrees.
            decl (float): Magnetic declination angle in degrees.
            lowlat (int): Flag indicating if data is at low latitude (1 = low latitude,
                0 = otherwise).
            epsilon (float): Small value added to stabilize inversion computations.

        Returns:
            np.ndarray: A 2D array representing the magnetic field after RTP processing.
    """
    np.seterr(divide='ignore', invalid='ignore')

    l, m, n = dircos(incl, decl, 0)
    incl = incl

    logging.info('Reduced to Pole (RTP) calculation')
    # Wavenumber
    du = 2 * np.pi / (nx * incx)
    dv = 2 * np.pi / (ny * incy)

    U, V = _build_uv_legacy_compatible(nx, ny, du, dv)
    S = np.sqrt(U ** 2 + V ** 2)
    #S[0, 0]  # equivalent to S(1,1) in MATLAB

    fieldRTP = Field

    if (lowlat == 0) and (incl != 90):
        logging.info('RTP 0 without noise')

        FFTField = fft2(Field)
        P = S / (S * n + 1j * (U * l + V * m))
        P[0, 0] = 0
        #Q = S / (-S * n + 1j * (U * l + V * m))
        #Q[0, 0] = 0
        #R = ((-S * n + 1j * (U * l + V * m)) ** 2) / (S * n + 1j * (U * l + V * m)) ** 2
        #R[0, 0] = 1
        fieldRTPFFT = FFTField * (P ** 2)
        fieldRTP = np.real(ifft2(fieldRTPFFT))
        #fieldRTPFFTreverse = np.real(ifft2(FFTField * (Q.conj() * Q)))

    elif (lowlat == 1) and (incl != 90):
        logging.info('RTP 1 - with noise')

        noise = 0 * np.random.randn(*Field.shape)
        Fieldnoise = Field + noise

        FFTField = fft2(Fieldnoise)
        P = ((S * n + 1j * (U * l + V * m)) / S) ** 2
        P[0, 0] = 1
        alpha0 = P.conj() / (P.conj() * P + epsilon)
        fieldRTPFFT = FFTField * alpha0
        fieldRTP = np.real(ifft2(fieldRTPFFT))

    return fieldRTP


def grav_print(*args, **kwargs):
    """Placeholder for the removed UBC gravity export helper."""
    raise RuntimeError("UBC export support has been removed.")


def mag_print(*args, **kwargs):
    """Placeholder for the removed UBC magnetic export helper."""
    raise RuntimeError("UBC export support has been removed.")


def print_F_surface2D(*args, **kwargs):
    """Placeholder for the removed 2D surface export helper."""
    raise RuntimeError("UBC export support has been removed.")


def mag_field(field: int) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    """
    Retrieve and process specific magnetic field data based on the field input.

    This function uses a dictionary `switcher` to map an integer key (field) to a tuple
    containing specific magnetic field parameters (inclination, declination,
    and total field strength). If the provided field value exists in the dictionary,
    the corresponding values are returned. Otherwise, an indication to add a new
    field case is displayed, and the function returns `None` values.

    Parameters
    ----------
    field : int
        Key representing the magnetic-field configuration.

    Returns
    -------
    tuple[float | None, float | None, float | None, float | None, float | None]:
        Total field strength, inclination, declination, modified inclination,
        and modified declination: ``(TF, fi, fd, mi, md)``. Unknown field IDs
        return five ``None`` values.
    """
    # Specific magnetic Field

    switcher = {
        1: (90, 0, 60000),
        2: (75, 45, 60000),
        3: (75, 30, 60000),
        4: (75.7, 19.7, 56499),
        6: (79.3, 9.0, 60600),
    }

    fi, fd, TF = switcher.get(field, (None, None, None))

    if fi is None:
        print('Add a new case')
        return None, None, None, None, None

    mi = fi
    md = fd

    print(f'TF = {TF}, Inclination = {fi}, Declination = {fd}')

    return TF, fi, fd, mi, md

def vecteurX(x):
    """Return sorted unique coordinate values while preserving numeric comparisons."""
    X = []
    I = list(range(len(x)))

    while I:
        x = [x[i] for i in I]
        X.append(x[0])
        I = [i for i in range(len(x)) if x[0] != x[i]]

    xi = sorted(X)
    return xi


def topo_calculation(topo, nx, ny, x, y, z0, incz, f0topo, f0drape, fac, zDC, zDrape, nametopo, namedrape):
    """Build synthetic or file-backed topography and drape surfaces for modeling."""

    def calculate_topography():
        """Synthesize sinusoidal topography and drape surfaces on the modeling grid."""
        print('Calculate topography')

        xM = max(x) / fac
        yM = max(y) / fac
        a = 0.2

        print('TOPO parameters')
        print(f'Topo f0 = {f0topo}, fac = {fac}, a = {a}')
        print(f'Drape f0 = {f0drape}, fac = {fac}, a = {a}')
        print(f'zDC = {zDC}, zDrape = {zDrape}')

        v2 = []
        ll = 1
        for j in range(ny):
            for i in range(nx):
                zsurf_val = f0topo * np.sin(x[i] * y[j] * 4 * np.pi / (xM * yM)) * np.exp(
                    -abs((x[i] ** 2 + y[j] ** 2) / (a * xM * yM))) + zDC
                drape_val = f0drape * np.sin(x[i] * y[j] * 4 * np.pi / (xM * yM)) * np.exp(
                    -abs((x[i] ** 2 + y[j] ** 2) / (a * xM * yM))) + zDC + zDrape

                xtopo.append(x[i])
                ytopo.append(y[j])
                ztopo.append(zsurf_val)
                zdrape.append(drape_val)

                v2.append([x[i], y[j], zsurf_val, drape_val])
                ll += 1

        X2d, Y2d = np.meshgrid(x, y)

        with open('topo.loc', 'w') as fid:
            fid.write(f'{nx * ny}\n')
            for i in range(nx * ny):
                fid.write(f'{v2[i][0]:.2f} {v2[i][1]:.2f} {v2[i][2]:.2f}\n')

        with open('drape.loc', 'w') as fid:
            fid.write(f'{nx * ny}\n')
            for i in range(nx * ny):
                fid.write(f'{v2[i][0]:.2f} {v2[i][1]:.2f} {v2[i][3]:.2f}\n')

        return xtopo, ytopo, ztopo, zsurf, zdrape, drape, Ddrape, iddrape, X2d, Y2d

    def download_topography():
        """Load topography and drape surfaces from external XYZ text files."""
        print('Download topography')

        with open(nametopo, 'r') as fid0:
            ll = 1
            nob = int(fid0.readline())
            while not fid0.closed:
                w = [float(value) for value in fid0.readline().split()]
                if not w:
                    break
                xtopo.append(w[0])
                ytopo.append(w[1])
                ztopo.append(w[2])
                ll += 1

        xt = vecteurX(xtopo)
        yt = vecteurX(ytopo)

        incx = xt[1] - xt[0]
        incy = yt[1] - yt[0]
        incz = incx  # or specify a different value if needed
        # incz = 100  # uncomment and use this line if you want to set incz to a specific value

        ztm = np.min(ztopo)
        ztM = np.max(ztopo)

        X2d, Y2d = np.meshgrid(xt, yt)

        zsurf = griddata((xtopo, ytopo), ztopo, (X2d, Y2d), method='linear')

        with open(namedrape, 'r') as fid1:
            ll = 1
            nob = int(fid1.readline())
            while not fid1.closed:
                w = [float(value) for value in fid1.readline().split()]
                if not w:
                    break
                zdrape.append(w[2])
                ll += 1

        # the following 10 lines don't appear to be used...
        zdm = np.min(zdrape)
        zdM = np.max(zdrape)

        zm = np.min([ztm, zdm])
        zM = np.max([ztM, zdM])
        z = z0
        x = xt
        y = yt
        nx = len(x)
        ny = len(y)
        nz = len(np.atleast_1d(z))

        drape = griddata((xtopo, ytopo), zdrape, (X2d, Y2d), method='linear')

        nz0 = len(np.atleast_1d(z0))
        zsurf = -1 * zsurf
        drape = -1 * drape
        drapeM = np.min(drape)
        if nz0 > 1 :
            id = np.argwhere(np.abs(drapeM - z0) < incz)
            iddrape = id[0][0]
            drapeM = z0[iddrape]
        else:
            iddrape = np.abs(drapeM - z0)
            drapeM = z0

        Ddrape = drape - drapeM

        #plt.figure()
        #plt.subplot(2, 2, 1)
        #plt.imshow(-drape, extent=(min(xtopo), max(xtopo), min(ytopo), max(ytopo)), aspect='auto')
        #plt.title('drape')
        #plt.colorbar()
        #plt.subplot(2, 2, 2)
        #plt.imshow(drape, extent=(min(xtopo), max(xtopo), min(ytopo), max(ytopo)), aspect='auto')
        #plt.title('-drape')
        #plt.colorbar()
        #plt.subplot(2, 2, 3)
        #plt.imshow(Ddrape, extent=(min(xtopo), max(xtopo), min(ytopo), max(ytopo)), aspect='auto')
        #plt.title('Ddrape')
        #plt.colorbar()
        #plt.show()

        logging.info('iddrape for downward continuation : %s', iddrape)

        return xtopo, ytopo, ztopo, zsurf, zdrape, drape, Ddrape, iddrape, X2d, Y2d

    logging.info('topo_calculation')

    zsurf = []
    zdrape = []
    drape = []
    Ddrape = []
    xtopo = []
    ytopo = []
    ztopo = []
    iddrape = []
    X2d = []
    Y2d = []

    switch_dict = {
        1: 'Topography calculation',
        2: 'Topography from DEM & DRAPE files'
    }

    logging.info('Topo switch : %s', switch_dict[topo])

    switch_case = {
        1: calculate_topography,
        2: download_topography
    }

    xtopo, ytopo, ztopo, zsurf, zdrape, drape, Ddrape, iddrape, X2d, Y2d = switch_case[topo]()

    return xtopo, ytopo, ztopo, zsurf, zdrape, drape, Ddrape, iddrape, X2d, Y2d


def define_gravmag_params(
        params: list,
        minx: float,
        miny: float,
        maxx: float,
        maxy: float,
        dx: float,
        dy: float,
        dz: float,
        nx: int,
        ny: int,
        ztop: float,
        maxz: float,
        flight_elev: float,
        three_d_lf10: np.ndarray,
        density: np.ndarray,
        magsus: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """
    Defines gravity and magnetic simulation parameters and calculates a variety of related spatial coordinates
    and properties for simulations based on the provided grid specifications.

    The function computes grid coordinates, cell centers, surface elevations, drape elevation arrays, and various other
    parameters used in gravity and magnetic forward or inverse modeling. It also modifies the provided 3D property grids
    such as density and magnetic susceptibility to add air layers above ground level, ensuring alignment with the defined
    elevation properties. Input parameters determine the spatial resolution, domain extents, and other modeling aspects.

    Args:
        params (list): General simulation parameters.
        minx (float): Minimum x-coordinate of the grid domain.
        miny (float): Minimum y-coordinate of the grid domain.
        maxx (float): Maximum x-coordinate of the grid domain.
        maxy (float): Maximum y-coordinate of the grid domain.
        dx (float): Cell size in the x-direction (grid resolution in x).
        dy (float): Cell size in the y-direction (grid resolution in y).
        dz (float): Cell size in the z-direction (grid resolution in z).
        ztop (float): Elevation of the top of the model domain.
        maxz (float): Maximum depth extent of the grid domain.
        flight_elev (float): Surface elevation at which measurements are taken.
        three_d_lf10 (np.ndarray): Initial 3D array of a physical property (e.g., density or susceptibility).
        density (np.ndarray): 3D array of density values for the grid.
        magsus (np.ndarray): 3D array of magnetic susceptibility values for the grid.

    Returns:
        tuple: A tuple of calculated and updated model parameters:
            - three_d_lf10 (np.ndarray): Updated 3D array of physical property with additional air layers.
            - density (np.ndarray): Updated 3D density array with additional air layers.
            - magsus (np.ndarray): Updated 3D magnetic susceptibility array with additional air layers.
            - x (np.ndarray): Historical solver-local x edge coordinates.
            - y (np.ndarray): Historical solver-local y edge coordinates.
            - z (np.ndarray): Grid z-coordinates.
            - xc (np.ndarray): Historical solver-local cell center x-coordinates.
            - yc (np.ndarray): Historical solver-local cell center y-coordinates.
            - zc (np.ndarray): Cell center z-coordinates.
            - xtopo (np.ndarray): Meshgrid of x-coordinates for surface topology.
            - ytopo (np.ndarray): Meshgrid of y-coordinates for surface topology.
            - ztopo (np.ndarray): Topography elevation (zeros for flat surface).
            - zdrape (np.ndarray): Drape elevation array covering ground surface.
            - Ddrape (np.ndarray): Vertical offset between drape elevation and grid model z-coordinates.
            - iddrape (int): Index of the closest drape elevation to the grid surface.
    """
    # Preserve the historical solver-local coordinate system. The public
    # geospatial grid uses separate half-cell-inside world coordinates; keeping
    # this translated local system unchanged protects the validated FFT result.
    x0 = minx - 0.5 * dx
    y0 = miny - 0.5 * dy
    z0 = ztop

    # Calculate coordinates
    x = np.arange(x0, maxx + 0.5 * dx + dx, dx)
    y = np.arange(y0, maxy + 0.5 * dy + dy, dy)
    z = np.arange(z0, -1 * maxz - 0.5 * dz - dz, -1 * dz)

    # Calculate cell centers
    xc = x[:-2] + 0.5 * dx
    yc = y[:-2] + 0.5 * dy
    zc = z[:-2] - 0.5 * dz

    z0 = -1 * np.array(
        zc
    )  # z0 is now the elev where field is calculated - should use a different variable name but kept it for consistency with OB's code
    nz0 = np.shape(z0)[0]
    if not nz0:
        nz0 = 1

    # this assumes flat topo, flat drape at constant elev for simplicity (use OB code for variable top and drape)
    zsurf = np.zeros((ny, nx))
    drape = np.ones((ny, nx)) * -1.0 * flight_elev

    drapeM = np.min(drape)
    if nz0 > 1:
        id = np.argwhere(np.abs(drapeM - z0) < dz)
        iddrape = id[0][0]
    else:
        iddrape = np.abs(
            drapeM - z0[0]
        )  # left over from OB code conversion, not sure this works; nz0 always > 1 in this version of the code...

    Ddrape = np.ones((ny, nx)) * (np.min(drape) - z0[iddrape])

    zdrape = np.ones(nx * ny) * flight_elev
    xtopo = np.zeros(nx * ny)
    ytopo = np.zeros(nx * ny)
    ztopo = np.zeros(nx * ny)

    ll = 0
    for ii in np.arange(len(yc)):
        for jj in np.arange(len(xc)):
            xtopo[ll] = xc[jj]
            ytopo[ll] = yc[ii]
            ll += 1

    X2d, Y2d = np.meshgrid(xc, yc)

    # add air layers to 3D phys rock prop model
    empty = np.zeros((ny, nx))
    for air_layer in np.arange(int(ztop / dz)):
        three_d_lf10 = np.insert(three_d_lf10, 0, empty, axis=2)
        density = np.insert(density, 0, empty, axis=2)
        magsus = np.insert(magsus, 0, empty, axis=2)

    return three_d_lf10, density, magsus, x, y, z, xc, yc, zc, xtopo, ytopo, ztopo, zdrape, Ddrape, iddrape, X2d, Y2d
