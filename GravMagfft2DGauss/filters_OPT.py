"""Frequency-domain filters and kernels for gravity and magnetic modeling."""

import numpy as np
import scipy
import logging
import math

log = logging.getLogger(__name__)

# Les données Gdd sont en Eotvos. Et le programme calcule les gradients gravi en
# mGal/m (1 eotvos = 1e-4 mGal/m). Donc il faut multiplier les données calculées par 1e4
# lorsque la conversion Eotvos est activée.
DEFAULT_EOTVOS_SCALE = 1e4
Eotvos = DEFAULT_EOTVOS_SCALE


def set_eotvos_enabled(enabled: bool) -> None:
    """Enable/disable conversion of gravity gradient filters to Eotvos units."""
    global Eotvos
    Eotvos = DEFAULT_EOTVOS_SCALE if enabled else 1.0

def dircos(incl, decl, azim):
    """Convert inclination, declination, and azimuth angles to direction cosines."""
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
def derivative_filter_OPT(U, V, S, DATA, zsurf, nx, ny, NDerivative):
    """Apply a truncated spectral derivative continuation series to a surface grid."""
    DATAtopo = np.copy(DATA)
    FFTDATA = scipy.fft.fft2(DATA)

    for n in range(1, NDerivative + 1):
        power_term = (zsurf ** n)
        complex_term = scipy.fft.ifft2(np.multiply(np.complex64(S ** n), FFTDATA))
        DATAtopo = DATAtopo + power_term * np.real(complex_term) / math.factorial(n)

    return DATAtopo

# #### Gravi ####


def gz_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism gravity `Gz` responses."""
    gamma = 6.67259e-11

    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx))
    H = np.zeros((ny, nx))

    if (z1 < 0) and (z2 < 0):  # cas 1 et cas 2
        H = (np.exp(S * z1) - np.exp(S * z2))
    elif (z1 >= 0) and (z2 < 0):  # cas 3 et 4
        H = (np.exp(-S * z1) - np.exp(S * z2))
    elif (z1 > 0) and (z2 >= 0):  # cas 5
        H = -(np.exp(-S * z2) - np.exp(-S * z1))

    B = (4 * np.sin(U * b0) * np.sin(V * c0)) / (U * V * S)

    if S[0, 0] == 0:
        B[0, 0] = 2 * b0 * 2 * c0

        if (z1 < 0) and (z2 < 0):  # cas 1 et cas 2
            H[0, 0] = (h2 - h1)
        elif (z1 >= 0) and (z2 < 0):  # cas 3 et 4
            H[0, 0] = (h1 + h2 - 2 * z0)
        elif (z1 > 0) and (z2 >= 0):  # cas 5
            H[0, 0] = (h1 - h2)

    gfilt = 2 * np.pi * gamma * B * H
    T = B

    return gfilt, T

def gx_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism gravity `Gx` responses."""
    gamma = 6.67259e-11

    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)
    H = np.zeros((ny, nx), dtype=complex)

    if z1 <= 0 and z2 < 0:  # cas 1 et cas 2
        H = (np.exp(S * z1) - np.exp(S * z2))
    elif z1 > 0 and z2 <= 0:  # cas 3 et 4
        H = (2 - np.exp(-S * z1) - np.exp(S * z2))
    elif z1 > 0 and z2 > 0:  # cas 5
        H = -(np.exp(-S * z2) - np.exp(-S * z1))

    B = (4j * np.sin(U * b0) * np.sin(V * c0)) / (V * S**2)

    if S[0, 0] == 0:  # s=0
        B[0, 0] = 2j * (b0 * c0)
        H[0, 0] = h2 - h1

    gfilt = 2 * np.pi * gamma * B * H

    T = B

    return gfilt, T

def gy_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism gravity `Gy` responses."""
    gamma = 6.67259e-11

    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        H = (np.exp(S * z1) - np.exp(S * z2))
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        H = (2 - np.exp(-S * z1) - np.exp(S * z2))
    elif (z1 > 0) and (z2 > 0):  # cas 5
        H = (np.exp(-S * z2) - np.exp(-S * z1))

    B = np.csingle([0 + ((4 * np.sin(U * b0) * np.sin(V * c0)) / (U * S ** 2)) * 1j])

    if S[0, 0] == 0:  # s=0
        B[0, 0] = complex(0, (2 * b0) * (2 * c0))
        H[0, 0] = h2 - h1

    gfilt = 2 * np.pi * gamma * B * H

    T = B

    return gfilt, T

def gxx_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism gravity `Gxx` responses."""
    gamma = 6.67259e-11

    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx))

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        H = np.exp(S * z1) - np.exp(S * z2)
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        H = 2 - np.exp(-S * z1) - np.exp(S * z2)
    elif (z1 > 0) and (z2 > 0):  # cas 5
        H = np.exp(-S * z2) - np.exp(-S * z1)

    B = (-4 * U * np.sin(U * b0) * np.sin(V * c0)) / (V * S ** 2)

    if S[0, 0] == 0:  # s=0
        B[0, 0] = 0

    gfilt = 2 * np.pi * gamma * B * H * Eotvos

    T = B

    return gfilt, T

def gxy_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism gravity `Gxy` responses."""
    gamma = 6.67259e-11

    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx))

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        H = np.exp(S * z1) - np.exp(S * z2)
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        H = 2 - np.exp(-S * z1) - np.exp(S * z2)
    elif (z1 > 0) and (z2 > 0):  # cas 5
        H = np.exp(-S * z2) - np.exp(-S * z1)

    B = (-4 * np.sin(U * b0) * np.sin(V * c0)) / S ** 2

    if S[0, 0] == 0:  # s=0
        B[0, 0] = 0

    gfilt = 2 * np.pi * gamma * B * H * Eotvos

    T = B

    return gfilt, T

def gxz_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism gravity `Gxz` responses."""
    gamma = 6.67259e-11

    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        H = np.exp(S * z1) - np.exp(S * z2)
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        H = np.exp(-S * z1) - np.exp(S * z2)
    elif (z1 > 0) and (z2 > 0):  # cas 5
        H = -(np.exp(-S * z2) - np.exp(-S * z1))

    B = np.csingle([0 + ((4 * np.sin(U * b0) * np.sin(V * c0)) / (V * S)) * 1j])

    if S[0, 0] == 0:  # s=0
        B[0, 0] = 0

    gfilt = 2 * np.pi * gamma * B * H * Eotvos

    T = B

    return gfilt, T

def gyy_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism gravity `Gyy` responses."""
    gamma = 6.67259e-11

    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx))

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        H = (np.exp(S * z1) - np.exp(S * z2))
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        H = (2 - np.exp(-S * z1) - np.exp(S * z2))
    elif (z1 > 0) and (z2 > 0):  # cas 5
        H = (np.exp(-S * z2) - np.exp(-S * z1))

    B = (-4 * V * np.sin(U * b0) * np.sin(V * c0)) / (U * S ** 2)

    if S[0, 0] == 0:  # s=0
        B[0, 0] = 0

    gfilt = 2 * np.pi * gamma * B * H * Eotvos

    T = B

    return gfilt, T

def gyz_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism gravity `Gyz` responses."""
    gamma = 6.67259e-11

    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)
    #B = np.zeros((ny, nx))
    H = np.zeros((ny, nx))

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        H = (np.exp(S * z1) - np.exp(S * z2))
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        H = (np.exp(-S * z1) - np.exp(S * z2))
    elif (z1 > 0) and (z2 > 0):  # cas 5
        H = -(np.exp(-S * z2) - np.exp(-S * z1))

    B = np.csingle([0 + ((4 * np.sin(U * b0) * np.sin(V * c0)) / (U * S))*1j])

    if S[0, 0] == 0:  # s=0
        B[0, 0] = 0

    gfilt = 2 * np.pi * gamma * B * H * Eotvos

    T = B

    return gfilt, T

def gzz_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism gravity `Gzz` responses."""

    gamma = 6.67259e-11

    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx))
    H = np.zeros((ny, nx))

    if (z1 <= 0) and (z2 < 0):  # cas 1 et 2
        H = (np.exp(S * z1) - np.exp(S * z2))
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        H = -(np.exp(-S * z1) + np.exp(S * z2))
    elif (z1 > 0) and (z2 > 0):  # cas 5
        H = (np.exp(-S * z2) - np.exp(-S * z1))

    B = (4 * np.sin(U * b0) * np.sin(V * c0)) / (U * V)

    if S[0, 0] == 0:
        B[0, 0] = 2 * b0 * c0 * 1j
        H[0, 0] = h2 - h1

    gfilt = 2 * np.pi * gamma * B * H * Eotvos

    T = B

    return gfilt, T
def g2DspectrumOPT(U, V, S, rho, nx, ny, nz, x, incx, y, incy, zn, incz, store, z0, methode, layer):
    """Select and build the requested gravity filter for one depth layer."""
    FILTER = None

    GCC2KG = 1e3
    ISI = 1e5

    du = 2 * np.pi / (nx * incx)
    dv = 2 * np.pi / (ny * incy)

    z1 = (zn - 0.5 * incz)
    z2 = (zn + 0.5 * incz)

    if methode == 1:
        #u, v = kvalue(1, 1, nx, ny, 2 * np.pi / (nx * incx), 2 * np.pi / (ny * incy))
        FILTER = gz_point_filter(u, v, x1, x2, y1, y2, z1, z2, z0)
    elif methode == 2:
        FILTER, T = gz_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 3:
        FILTER, T = gx_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 4:
        FILTER, T = gy_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 5:
        FILTER, T = gxx_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 6:
        FILTER, T = gxy_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 7:
        FILTER, T = gxz_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 8:
        FILTER, T = gyy_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 9:
        FILTER, T = gyz_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 10:
        FILTER, T = gzz_prism_filter_OPT(U, V, S, nx, ny, x, y, incx, incy, z1, z2, z0)
    else:
        print("Invalid methode value")

    return FILTER,U,V,du,dv,T

# ##### MAG ######

def HxHyHz_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build intermediate magnetic field filters used by multiple tensor components."""
    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    # Align with repo-wide filter convention: arrays are (ny, nx).
    C = np.zeros((ny, nx), dtype=complex)
    Hx = np.zeros((ny, nx), dtype=complex)
    Hy = np.zeros((ny, nx), dtype=complex)
    Hz = np.zeros((ny, nx), dtype=complex)

    #U, V = np.meshgrid(U, V)
    #S = U**2 + V**2

    C1 = L * U + M * V
    C2 = N * S

    F = 1 / (4 * np.pi)

    if np.abs(z1) == np.abs(z2):
        E2 = (np.exp(-S * z1) - np.exp(S * z2))
        E3 = (np.exp(-S * z1) + np.exp(S * z2))
        Hz = -C2 * E3 + 1j * C1 * E2
    elif (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        E0 = (np.exp(S * z1) - np.exp(S * z2))
        Hx = -C1 * E0 + 1j * C2 * E0
        Hy = -C1 * E0 + 1j * C2 * E0
        Hz = C2 * E0 + 1j * C1 * E0
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        E1 = (2 - np.exp(-S * z1) - np.exp(S * z2))
        E2 = (np.exp(-S * z1) - np.exp(S * z2))
        E3 = (np.exp(-S * z1) + np.exp(S * z2))
        Hx = -C1 * E1 + 1j * C2 * E2
        Hy = -C1 * E1 + 1j * C2 * E2
        Hz = -C2 * E3 + 1j * C1 * E2
    elif (z1 > 0) and (z2 > 0):  # cas 5
        E4 = (np.exp(-S * z2) - np.exp(-S * z1))
        Hx = -C1 * E4 - 1j * C2 * E4
        Hy = -C1 * E4 - 1j * C2 * E4
        Hz = C2 * E4 - 1j * C1 * E4

    C = F * 2 * np.pi * 4 * np.sin(U * b0) * np.sin(V * c0) / (U * V * S**2)

    if S[0, 0] == 0:
        C[0, 0] = 2 * np.pi * 4 * b0 * c0 * F
        if abs(z1) == abs(z2):
            Hz[0, 0] = -2 * N
        elif z1 <= 0 and z2 < 0:  # cas 1 et cas 2
            H[0, 0] = 0
        elif z1 > 0 and z2 <= 0:  # cas 3 et 4
            Hz[0, 0] = -2 * N
        elif z1 > 0 and z2 > 0:  # cas 5
            H[0, 0] = 0

    mfiltx = Hx * U * C
    mfilty = Hy * V * C
    mfiltz = Hz * S * C

    if S[0, 0] == 0:
        mfiltz[0, 0] = Hz[0, 0] * C[0, 0]

    return mfiltx, mfilty, mfiltz

def tmi_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism total magnetic intensity responses."""

    # Olivier Boulanger - Geological Survey of Canada
    # Calculation of the magnetic field TMI

    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx))

    C1 = L * U + M * V
    C2 = N * S

    if (z1 <= 0) and (z2 < 0):  # cas 1 et 2
        E0 = (np.exp(S * z1) - np.exp(S * z2))
        H = ((l * U + m * V) * np.csingle([-C1 + C2 *1j]) + n * S * np.csingle([C2 + C1 *1j])) * E0
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et4
        E1 = 2 - np.exp(-S * z1) - np.exp(S * z2)
        E2 = np.exp(-S * z1) - np.exp(S * z2)
        E3 = np.exp(-S * z1) + np.exp(S * z2)
        H = ((l * U + m * V) * np.csingle([(-C1 * E1) + (C2 * E2) * 1j]) + n * S * np.csingle([(-C2 * E3) + (C1 * E2) * 1j]))
    elif (z1 > 0) and (z2 > 0):  # cas 4 et 5
        E4 = np.exp(-S * z2) - np.exp(-S * z1)
        H = (-(l * U + m * V) * np.csingle([C1 + C2 *1j]) + n * S * np.csingle([C2 - C1 * 1j])) * E4

    B = (4 * np.sin(U * b0) * np.sin(V * c0)) / (U * V * (S ** 2))
    # Begin adding
    # u=0
    B[0, :] = (4 * b0 * np.sin(V[0, :] * c0)) / (V[0, :] * S[0, :] ** 2)
    #v=0
    B[:, 0] = (4 * c0 * np.sin(U[:, 0] * b0)) / (U[:, 0] * S[:, 0] ** 2)
    # end adding

    # s=0
    if S[0, 0] == 0:
        B[0, 0] = 4 * b0 * c0
        if (z1 <= 0) and (z2 < 0):  # cas 1 et 2
            H[0, 0] = 0
        elif (z1 > 0) and (z2 <= 0):  # cas 3 et4
            H[0, 0] = -2 * N
        elif (z1 > 0) and (z2 > 0):  # cas 4 et 5
            H[0, 0] = 0

    mfilt = 0.5 * B * H

    return mfilt

def Bx_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, h1, h2, z0):
    """
    Computes an optimized magnetic field component (Bx) filtered by a prism model using
    complex mathematical operations. This function calculates the magnetic field
    response for given geometric and physical parameters of a prism and the
    observational grid. It returns the filtered result for the specified components.

    Args:
        U (np.ndarray): Array representing the wavenumber in the x-direction.
        V (np.ndarray): Array representing the wavenumber in the y-direction.
        S (np.ndarray): Array representing the radial wavenumber.
        L (float): Parameter related to the horizontal component of the dipole
            orientation of the prism.
        M (float): Parameter related to the vertical component of the dipole
            orientation of the prism.
        N (float): Parameter representing the normal vector component of the dipole
            orientation.
        l (float): Parameter related to the location of the prism in the x-direction.
        m (float): Parameter related to the location of the prism in the y-direction.
        n (float): Parameter related to the location of the prism in the z-direction.
        nx (int): Number of grid points in the x-direction.
        ny (int): Number of grid points in the y-direction.
        x (np.ndarray): Array representing the x-coordinates of the grid.
        y (np.ndarray): Array representing the y-coordinates of the grid.
        incx (float): Increment step in the x-direction.
        incy (float): Increment step in the y-direction.
        h1 (float): Depth of the top of the prism model.
        h2 (float): Depth of the base of the prism model.
        z0 (float): Height of the observational plane.

    Returns:
        np.ndarray: Filtered result for the magnetic field component based on the
            prism model.

    Raises:
        ValueError: If the input arrays U, V, or S have incompatible dimensions
            or shapes.

    """
    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)

    C1 = (L * U + M * V)
    C2 = N * S

    if abs(z1) == abs(z2):
        H = np.zeros((ny, nx), dtype=complex)
    elif (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        E0 = np.exp(S * z1) - np.exp(S * z2)
        H = (-C1 + 1j * C2) * E0
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        E1 = 2 - np.exp(-S * z1) - np.exp(S * z2)
        E2 = np.exp(-S * z1) - np.exp(S * z2)
        H = (-C1 * E1 + 1j * C2 * E2)
    elif (z1 > 0) and (z2 > 0):  # cas 5
        E4 = np.exp(-S * z2) - np.exp(-S * z1)
        H = -(C1 + 1j * C2) * E4

    B = (4 * np.sin(U * b0) * np.sin(V * c0)) / (V * (S ** 2))

    if S[0, 0] == 0:
        B[0, 0] = 0

    mfilt = 0.5 * B * H

    return mfilt

def By_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism magnetic `By` responses."""
    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2
    fac = 0.5

    B = np.zeros((ny, nx), dtype=complex)

    C1 = (L * U + M * V)
    C2 = N * S

    if abs(z1) == abs(z2):
        H = np.zeros((ny, nx), dtype=complex)
    elif (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        E0 = np.exp(S * z1) - np.exp(S * z2)
        H = (-C1 + 1j * C2) * E0
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        E1 = 2 - np.exp(-S * z1) - np.exp(S * z2)
        E2 = np.exp(-S * z1) - np.exp(S * z2)
        H = (-C1 * E1 + 1j * C2 * E2)
    elif (z1 > 0) and (z2 > 0):  # cas 5
        E4 = np.exp(-S * z2) - np.exp(-S * z1)
        H = -(C1 + 1j * C2) * E4

    B = (4 / (U * S ** 2)) * np.sin(U * b0) * np.sin(V * c0)

    if S[0, 0] == 0:
        B[0, 0] = 0

    mfilt = fac * B * H

    return mfilt

def Bz_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism magnetic `Bz` responses."""
    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)
    H = np.zeros((ny, nx), dtype=complex)

    C1 = L * U + M * V
    C2 = N * S

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        E0 = np.exp(S * z1) - np.exp(S * z2)
        H = np.csingle([C2 + C1 * 1j]) * E0
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        E2 = np.exp(-S * z1) - np.exp(S * z2)
        E3 = np.exp(-S * z1) + np.exp(S * z2)
        H = np.csingle([(-C2 * E3) + (C1 * E2) * 1j])
    elif (z1 > 0) and (z2 > 0):  # cas 5
        E4 = np.exp(-S * z2) - np.exp(-S * z1)
        H = np.csingle([C2 - C1 * 1j]) * E4

    B = (4 / (U * V * S)) * np.sin(U * b0) * np.sin(V * c0)

    if S[0, 0] == 0:
        B[0, 0] = 4 * b0 * c0
        if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
            H[0, 0] = 0
        elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
            H[0, 0] = -2 * N
        elif (z1 > 0) and (z2 > 0):  # cas 5
            H[0, 0] = 0

    mfilt = 0.5 * B * H

    return mfilt

def Bxx_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism magnetic `Bxx` responses."""
    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)
    H = np.zeros((ny, nx), dtype=complex)

    C1 = L * U + M * V
    C2 = N * S

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        E0 = np.exp(S * z1) - np.exp(S * z2)
        H = np.csingle([-C2 -C1 * 1j]) * E0
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        E1 = 2 - np.exp(-S * z1) - np.exp(S * z2)
        E2 = np.exp(-S * z1) - np.exp(S * z2)
        H = np.csingle([(-C2 * E2) + (-C1 * E1) * 1j])
    elif (z1 > 0) and (z2 > 0):  # cas 5
        E4 = np.exp(-S * z2) - np.exp(-S * z1)
        H = np.csingle([C2 - C1 * 1j]) * E4

    B = (4 * U * np.sin(U * b0) * np.sin(V * c0)) / (V * (S**2))

    if S[0, 0] == 0:
        B[0, 0] = 0

    mfilt = 0.5 * B * H

    return mfilt

def Bxy_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism magnetic `Bxy` responses."""
    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)
    H = np.zeros((ny, nx), dtype=complex)

    C1 = L * U + M * V
    C2 = N * S

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        E0 = np.exp(S * z1) - np.exp(S * z2)
        H = np.csingle([-C2 - C1 * 1j]) * E0
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        E1 = 2 - np.exp(-S * z1) - np.exp(S * z2)
        E2 = np.exp(-S * z1) - np.exp(S * z2)
        H = np.csingle([(-C2 * E2) + (-C1 * E1) * 1j])
    elif (z1 > 0) and (z2 > 0):  # cas 5
        E4 = np.exp(-S * z2) - np.exp(-S * z1)
        H = np.csingle([C2 - C1 * 1j]) * E4

    B = (4 * np.sin(U * b0) * np.sin(V * c0)) / (S**2)

    if S[0, 0] == 0:
        B[0, 0] = 0

    mfilt = 0.5 * B * H

    return mfilt

def Bxz_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism magnetic `Bxz` responses."""
    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)
    H = np.zeros((ny, nx), dtype=complex)

    C1 = L * U + M * V
    C2 = N * S

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        E0 = np.exp(S * z1) - np.exp(S * z2)
        H = np.csingle([-C1 + C2 * 1j]) * E0
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        E2 = np.exp(-S * z1) - np.exp(S * z2)
        E3 = np.exp(-S * z1) + np.exp(S * z2)
        H = np.csingle([(-C1 * E2) + (-C2 * E3) * 1j])
    elif (z1 > 0) and (z2 > 0):  # cas 5
        E4 = np.exp(-S * z2) - np.exp(-S * z1)
        H = np.csingle([C1 + C2 * 1j]) * E4

    B = (4 * np.sin(U * b0) * np.sin(V * c0)) / (V * S)

    if S[0, 0] == 0:
        B[0, 0] = 0

    mfilt = 0.5 * B * H

    return mfilt

def Byy_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism magnetic `Byy` responses."""
    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)
    H = np.zeros((ny, nx), dtype=complex)

    C1 = L * U + M * V
    C2 = N * S

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        E0 = np.exp(S * z1) - np.exp(S * z2)
        H = np.csingle([-C2 - C1 * 1j]) * E0
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        E1 = (2 - np.exp(-S * z1) - np.exp(S * z2))
        E2 = np.exp(-S * z1) - np.exp(S * z2)
        H = np.csingle([(-C2 * E2) + (-C1 * E1) * 1j])
    elif (z1 > 0) and (z2 > 0):  # cas 5
        E4 = np.exp(-S * z2) - np.exp(-S * z1)
        H = np.csingle([C2 - C1 * 1j]) * E4

    B = (4 * V * np.sin(U * b0) * np.sin(V * c0)) / (U * S**2)

    if S[0, 0] == 0:
        B[0, 0] = 0

    mfilt = 0.5 * B * H

    return mfilt

def Byz_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism magnetic `Byz` responses."""
    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)
    H = np.zeros((ny, nx), dtype=complex)

    C1 = L * U + M * V
    C2 = N * S

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        E0 = np.exp(S * z1) - np.exp(S * z2)
        H = np.csingle([-C1 + C2 * 1j]) * E0
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        E2 = np.exp(-S * z1) - np.exp(S * z2)
        E3 = np.exp(-S * z1) + np.exp(S * z2)
        H = np.csingle([(-C1 * E2) + (-C2 * E3) * 1j])
    elif (z1 > 0) and (z2 > 0):  # cas 5
        E4 = np.exp(-S * z2) - np.exp(-S * z1)
        H = np.csingle([C1 + C2 * 1j]) * E4

    B = (4 * np.sin(U * b0) * np.sin(V * c0)) / (U * S)

    if S[0, 0] == 0:
        B[0, 0] = 0

    mfilt = 0.5 * B * H

    return mfilt

def Bzz_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, h1, h2, z0):
    """Build the spectral filter for prism magnetic `Bzz` responses."""
    b0 = 0.5 * incx
    c0 = 0.5 * incy

    z1 = z0 - h1
    z2 = z0 - h2

    B = np.zeros((ny, nx), dtype=complex)
    H = np.zeros((ny, nx), dtype=complex)

    C1 = L * U + M * V
    C2 = N * S

    if (z1 <= 0) and (z2 < 0):  # cas 1 et cas 2
        E0 = np.exp(S * z1) - np.exp(S * z2)
        H = np.csingle([C2 + C1 * 1j]) * E0
    elif (z1 > 0) and (z2 <= 0):  # cas 3 et 4
        E2 = np.exp(-S * z1) - np.exp(S * z2)
        E3 = np.exp(-S * z1) + np.exp(S * z2)
        H = np.csingle([(C2 * E2) + (-C1 * E3) * 1j])
    elif (z1 > 0) and (z2 > 0):  # cas 5
        E4 = np.exp(-S * z2) - np.exp(-S * z1)
        H = np.csingle([-C2 + C1 * 1j]) * E4

    B = (4 * np.sin(U * b0) * np.sin(V * c0)) / (U * V)

    if S[0, 0] == 0:
        B[0, 0] = 0

    mfilt = 0.5 * B * H

    return mfilt

def m2DspectrumOPT(U, V, S, rho, nx, ny, nz, x, incx, y, incy, zn, incz, mi, md, fi, fd, TF, store_ce, z0, methode, layer):
    """Select and build the requested magnetic filter for one depth layer."""
    # Book: R. Blakely, 1995, Potential Theory in gravity & magnetic applications

    methodeMAG = methode
    t2nt = 1

    # On change L et M car on inverse x (ves le Nord) et y (vers l'Est) et (z vers le bas)
    # x -> y donc M -> L et m -> l
    # y -> x donc L -> M et l -> m
    L, M, N = dircos(mi, md, 0)
    l, m, n = dircos(fi, fd, 0)
    a12 = L * m + M * l
    a13 = L * n + N * l
    a23 = M * n + N * m

    # disp('m2DspectrumOPT')
    # zn=zn
    z1 = zn - 0.5 * incz
    z2 = zn + 0.5 * incz

    FILTER = []
    FILTERX = []
    FILTERY = []
    FILTERZ = []

    u = 0
    v = 0
    x1 = 0
    x2 = 0
    y1 = 0
    y2 = 0

    if methode == 1:
        # filtre Blakely =>
        # FILTERX = tmi_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
        pass
    elif methode == 2:
        # filtre Bhattacharyya (Geophysics 1966)
        FILTERX = tmi_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 3:
        # filtre Bhattacharyya => NE FONCTIONNE PAS COMME ECRITURE
        FILTERX = mpfilterprismSpectre2(u, v, L, M, N, l, m, n, x1, x2, y1, y2, z1, z2, z0)
    elif methode == 4:
        # filtre Bhattacharyya and Navolio (Geophysical Prospecting 1975)
        # FILTERX(i, j) = mpfilterprism(u, v, L, M, N, l, m, n, x1, x2, y1, y2, z1, z2, z0)
        FILTERX = tmi_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 5:
        FILTERX = Bx_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 6:
        FILTERX = By_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 7:
        FILTERX = Bz_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 8:
        FILTERX = Bxx_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 9:
        FILTERX = Bxy_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 10:
        FILTERX = Bxz_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 11:
        FILTERX = Byy_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 12:
        FILTERX = Byz_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 13:
        FILTERX = Bzz_prism_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)
    elif methode == 14:
        FILTERX, FILTERY, FILTERZ = HxHyHz_filter_OPT(U, V, S, L, M, N, l, m, n, nx, ny, x, y, incx, incy, z1, z2, z0)

    return FILTERX, FILTERY, FILTERZ
