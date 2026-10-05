"""Configure and execute the SciPy FFT backend used by forward modeling."""

import logging

from scipy import fft as scipy_fft

log = logging.getLogger(__name__)

_BACKEND = "scipy"
_WORKERS = 1


def configure_fft_backend(workers=1):
    """Configure the shared FFT worker count used by SciPy FFT calls."""
    global _WORKERS
    workers = int(workers) if workers is not None else 1
    _WORKERS = max(1, workers)


def backend_info():
    """Return the active FFT backend name and configured worker count."""
    return _BACKEND, _WORKERS


def fft2(x):
    """Compute a 2D forward FFT using the configured backend settings."""
    return scipy_fft.fft2(x, workers=_WORKERS, norm="backward")


def ifft2(x):
    """Compute a 2D inverse FFT using the configured backend settings."""
    return scipy_fft.ifft2(x, workers=_WORKERS, norm="backward")
