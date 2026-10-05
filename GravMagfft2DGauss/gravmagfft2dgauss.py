"""Dispatch FFT-based gravity and magnetic forward-model calculations."""

import logging
import time

import numpy as np

from GravMagfft2DGauss import fft_backend, filters_OPT, fwd
from GravMagfft2DGauss.method_name_map import GRAV_PUBLIC_TO_INTERNAL, MAG_PUBLIC_TO_INTERNAL

log = logging.getLogger(__name__)


def _sample_fields_at_target_elevation(
    field_stack: np.ndarray,
    z0_levels: np.ndarray,
    target_elevation_m: float,
) -> tuple[np.ndarray, dict]:
    """
    Sample modeled fields at target elevation using linear interpolation in z.

    field_stack shape: (n_methods, ny, nx, nz0), z0_levels shape: (nz0,).
    """
    if field_stack.ndim != 4:
        raise ValueError(f"Expected field_stack with 4 dims, got {field_stack.ndim}")

    z0_levels = np.asarray(z0_levels, dtype=float)
    if z0_levels.ndim != 1:
        raise ValueError(f"Expected z0_levels as 1D array, got shape {z0_levels.shape}")
    if field_stack.shape[-1] != z0_levels.size:
        raise ValueError(
            f"Field z-level count ({field_stack.shape[-1]}) does not match z0 levels ({z0_levels.size})."
        )

    target_z = -abs(float(target_elevation_m))
    zmin = float(np.min(z0_levels))
    zmax = float(np.max(z0_levels))
    if target_z < zmin or target_z > zmax:
        raise ValueError(
            f"Target elevation {target_elevation_m} m (z={target_z}) is outside modeled z0 range [{zmin}, {zmax}]."
        )

    dz = np.diff(z0_levels)
    increasing = np.all(dz > 0)
    decreasing = np.all(dz < 0)
    if not (increasing or decreasing):
        raise ValueError("z0 levels must be strictly monotonic for interpolation.")

    if decreasing:
        z_samples = z0_levels[::-1]
        fields = field_stack[..., ::-1]
    else:
        z_samples = z0_levels
        fields = field_stack

    upper_idx = int(np.searchsorted(z_samples, target_z, side="left"))
    if upper_idx == 0:
        lower_idx = upper_idx = 0
    elif upper_idx >= z_samples.size:
        lower_idx = upper_idx = z_samples.size - 1
    else:
        lower_idx = upper_idx - 1

    z_low = float(z_samples[lower_idx])
    z_high = float(z_samples[upper_idx])
    if lower_idx == upper_idx or np.isclose(z_high, z_low):
        sampled = fields[..., lower_idx]
        w_low = 1.0
        w_high = 0.0
    else:
        w_high = (target_z - z_low) / (z_high - z_low)
        w_low = 1.0 - w_high
        sampled = w_low * fields[..., lower_idx] + w_high * fields[..., upper_idx]

    meta = {
        "target_elevation_m": float(target_elevation_m),
        "target_z": target_z,
        "z_low": z_low,
        "z_high": z_high,
        "w_low": float(w_low),
        "w_high": float(w_high),
        "lower_idx": int(lower_idx),
        "upper_idx": int(upper_idx),
    }
    return sampled, meta


def _resolve_target_elevation_m(params: dict, default_value: float = 80.0) -> float:
    """Resolve target elevation from nested config first, then flat fallback."""
    elevation_modeling = params.get("elevation_modeling", {})
    if isinstance(elevation_modeling, dict) and "target_elevation_m" in elevation_modeling:
        return float(elevation_modeling["target_elevation_m"])
    return float(params.get("flight_elevation", default_value))


def gravmagfft2dgauss(
    three_d,
    xtopo,
    ytopo,
    zdrape,
    Ddrape,
    iddrape,
    fi,
    fd,
    TF,
    x,
    y,
    z,
    nx,
    ny,
    nz,
    xc,
    yc,
    zc,
    X2d,
    Y2d,
    params,
):
    """
    Gravity/Magnetic forward modeling (optimized permanent path).
    """
    logging.info("Modelisation mag et gravi d'une couche par FFT")
    fft_backend.configure_fft_backend(workers=params.get("fft_workers", 1))
    filters_OPT.set_eotvos_enabled(bool(params.get("eotvos", 1)))
    fft_name, fft_workers = fft_backend.backend_info()
    logging.info("[FFT] backend=%s workers=%d", fft_name, fft_workers)

    sampling_mode = str(params.get("sampling_mode", "downward_continuation"))
    if sampling_mode == "downward_continuation":
        apply_drape_continuation = True
    elif sampling_mode == "z_linear_interpolation":
        apply_drape_continuation = False
    else:
        raise ValueError(
            f"Invalid sampling_mode at runtime: {sampling_mode}. "
            "Expected 'downward_continuation' or 'z_linear_interpolation'."
        )
    Ix = params["Ix"]
    Iy = Ix
    mi = fi
    md = fd

    x = np.array(xc)
    y = np.array(yc)
    z = -1.0 * np.array(zc)
    incx = abs(xc[1] - xc[0])
    incy = abs(yc[1] - yc[0])
    incz = abs(zc[1] - zc[0])

    z0 = -1 * np.array(zc)
    logging.info(
        "[ELEVATION] z-level convention: center-based sampling on z0=-zc (cell centers), not layer interfaces."
    )
    if params["calc_field_above_ground"]:
        maxind_above_ground = int(np.max(np.where(z0 <= 0)) + 2)
        logging.info("ind of z0 above ground: %s", np.where(z0 <= 0))
        z0 = z0[:maxind_above_ground]

    def _pct(part, total):
        """Return the percentage contribution of one timing term to a total."""
        return 100.0 * part / total if total > 0 else 0.0

    def _log_split(prefix, total_s, filter_s, fft_s):
        """Log the timing breakdown for filter generation, FFT work, and residual overhead."""
        other_s = max(total_s - filter_s - fft_s, 0.0)
        logging.info(
            "[PERF][%s] total_s=%.6f filter_generation_s=%.6f fft_ifft_s=%.6f other_s=%.6f "
            "split_pct=[filter_generation=%.2f, fft_ifft=%.2f, other=%.2f]",
            prefix,
            total_s,
            filter_s,
            fft_s,
            other_s,
            _pct(filter_s, total_s),
            _pct(fft_s, total_s),
            _pct(other_s, total_s),
        )

    def _run_multi_method_batch(modeling_mode, methods):
        """Run the optimized forward kernel for the requested modeling mode and methods."""
        return fwd.fwdmlayer_multi_methods_optimized(
            modeling_mode,
            methods,
            three_d,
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
            apply_drape_continuation,
            iddrape,
            Ddrape,
            Ix,
            Iy,
        )

    if params["modeling"] == 1:
        logging.info("Modeling MAGNETIC")
        methods = params["mag_modeling_methods"]
        internal_method_ids = MAG_PUBLIC_TO_INTERNAL
        field_label = "MAG"
    elif params["modeling"] == 2:
        logging.info("Modeling GRAVITY")
        methods = params["gravi_modeling_methods"]
        internal_method_ids = GRAV_PUBLIC_TO_INTERNAL
        field_label = "GRAV"
    else:
        raise ValueError(f"Unsupported modeling value: {params['modeling']}")

    pass_start = time.perf_counter()
    output_fields = np.zeros((len(methods), ny, nx))
    fwd_total_s = 0.0
    filter_total_s = 0.0
    fft_total_s = 0.0

    try:
        kernel_methods = [internal_method_ids[int(method)] for method in methods]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported {field_label.lower()} method ids: {methods}") from exc

    FIELDx_all, DATAdrape_all, perf_stats_all = _run_multi_method_batch(
        params["modeling"], kernel_methods
    )
    if sampling_mode == "z_linear_interpolation":
        target_elevation_m = _resolve_target_elevation_m(params, default_value=80.0)
        output_fields, interp_meta = _sample_fields_at_target_elevation(
            FIELDx_all,
            z0,
            target_elevation_m=target_elevation_m,
        )
        logging.info(
            "[ELEVATION] sampling_mode=z_linear_interpolation target_elevation_m=%.3f "
            "z_low=%.3f z_high=%.3f w_low=%.6f w_high=%.6f",
            interp_meta["target_elevation_m"],
            interp_meta["z_low"],
            interp_meta["z_high"],
            interp_meta["w_low"],
            interp_meta["w_high"],
        )
    else:
        output_fields = DATAdrape_all
        logging.info("[ELEVATION] sampling_mode=downward_continuation")
    for ii, methode in enumerate(methods):
        method_fwd_total_s = perf_stats_all[ii].get("fwdmlayer_total_s", 0.0)
        method_filter_s = perf_stats_all[ii].get("filter_generation_s", 0.0)
        method_fft_s = perf_stats_all[ii].get("fft_ifft_s", 0.0)
        fwd_total_s += method_fwd_total_s
        filter_total_s += method_filter_s
        fft_total_s += method_fft_s
        logging.info("[PERF][%s][method=%s] fwdmlayer_wall_s=%.6f", field_label, methode, method_fwd_total_s)
        _log_split(f"{field_label}][method={methode}", method_fwd_total_s, method_filter_s, method_fft_s)

    pass_wall_s = time.perf_counter() - pass_start
    logging.info("[PERF][%s][TOTAL_PASS] wall_s=%.6f methods=%d", field_label, pass_wall_s, len(methods))
    _log_split(f"{field_label}][TOTAL_FWDMLAYER", fwd_total_s, filter_total_s, fft_total_s)

    return output_fields
