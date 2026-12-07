"""Load UBC property models and align their air and earth layers."""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from UBC_util.UBC_util import ubc_read_mesh, ubc_read_model
except ModuleNotFoundError:
    from UBC_util import ubc_read_mesh, ubc_read_model

DENSITY_ABOVE_SURFACE_MASK_VALUE = -100.0


def _diag_env_true(name: str) -> bool:
    """Return True when a diagnostics environment toggle is enabled."""
    value = os.environ.get(name, "")
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class UBCModelingInputs:
    """Container for UBC inputs transformed to this project's modeling conventions."""
    mesh_path: str
    density_path: str
    susceptibility_path: str
    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    dz: float
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    xc: np.ndarray
    yc: np.ndarray
    zc: np.ndarray
    density: np.ndarray
    susceptibility: np.ndarray
    xtopo: np.ndarray
    ytopo: np.ndarray
    ztopo: np.ndarray
    zdrape: np.ndarray
    Ddrape: np.ndarray
    iddrape: int
    X2d: np.ndarray
    Y2d: np.ndarray

    def to_gravmag_kwargs(self) -> dict:
        """Return geometry arguments expected by `gravmagfft2dgauss`."""
        return {
            "xtopo": self.xtopo,
            "ytopo": self.ytopo,
            "zdrape": self.zdrape,
            "Ddrape": self.Ddrape,
            "iddrape": self.iddrape,
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "nx": self.nx,
            "ny": self.ny,
            "nz": self.nz,
            "xc": self.xc,
            "yc": self.yc,
            "zc": self.zc,
            "X2d": self.X2d,
            "Y2d": self.Y2d,
        }


def _uniform_step(centers: np.ndarray, axis_name: str) -> float:
    """Infer constant cell spacing from center coordinates."""
    diffs = np.diff(centers)
    if diffs.size == 0:
        raise ValueError(f"Cannot infer spacing for axis {axis_name}: not enough cells.")
    if not np.allclose(diffs, diffs[0]):
        raise ValueError(
            f"Non-uniform {axis_name} spacing detected in mesh. "
            "Current FFT forward kernel expects a regular grid."
        )
    return float(diffs[0])


def _ubc_to_modeling_order(arr_nx_ny_nz: np.ndarray) -> np.ndarray:
    """Convert UBC `(nx, ny, nz)` volumes to the modeling kernel's `(ny, nx, nz)` order."""
    # UBC loader returns (nx, ny, nz). Forward modeling expects (ny, nx, nz).
    if _diag_env_true("GRAVMAG_DIAG_DISABLE_UBC_TRANSPOSE"):
        logging.warning(
            "[DIAG] GRAVMAG_DIAG_DISABLE_UBC_TRANSPOSE=1 -> keeping UBC order (nx, ny, nz)."
        )
        return arr_nx_ny_nz
    return np.transpose(arr_nx_ny_nz, (1, 0, 2))


def _log_array_stats(name: str, values: np.ndarray) -> None:
    """Log summary statistics for a numeric array."""
    arr = np.asarray(values, dtype=float)
    logging.info(
        "%s stats: mean=%.6e std=%.6e min=%.6e max=%.6e",
        name,
        float(np.mean(arr)),
        float(np.std(arr)),
        float(np.min(arr)),
        float(np.max(arr)),
    )


def _read_ubc_model_with_optional_air_layers(
    model_path: str,
    nx: int,
    ny: int,
    target_nz: int,
    *,
    add_air_layers: bool,
    number_of_air_layers_to_add: int,
) -> np.ndarray:
    """
    Read a UBC model and optionally prepend zero-value layers.
    """
    with open(model_path, "r", encoding="utf-8") as fid:
        values = np.fromstring(fid.read(), sep=" ", dtype=float)

    cells_per_layer = nx * ny
    if cells_per_layer <= 0:
        raise ValueError("Invalid mesh dimensions while reading UBC model.")
    if values.size % cells_per_layer != 0:
        raise ValueError(
            f"Model value count {values.size} in `{model_path}` is not divisible by nx*ny={cells_per_layer}."
        )

    nz_in_file = int(values.size // cells_per_layer)
    model = values.reshape((nx, ny, nz_in_file), order="C")

    n_air = int(number_of_air_layers_to_add)
    if n_air < 0:
        raise ValueError(f"number_of_air_layers_to_add must be >= 0, got {n_air}.")
    if add_air_layers and n_air > 0:
        air = np.zeros((nx, ny, n_air), dtype=model.dtype)
        model = np.concatenate((air, model), axis=2)
        nz_in_file = model.shape[2]
        logging.info("Prepended %d zero air layers to `%s`.", n_air, model_path)

    if nz_in_file != target_nz:
        raise ValueError(
            f"Model depth mismatch for `{model_path}`: file nz={nz_in_file}, mesh nz={target_nz}."
        )

    return model


def load_ubc_models_for_modeling(
    mesh_path: str | Path,
    density_path: str | Path,
    susceptibility_path: str | Path,
    flight_elevation_m: float = 80.0,
    add_air_layers: bool = False,
    number_of_air_layers_to_add: int = 0,
) -> UBCModelingInputs:
    """Load mesh/models and prepare arrays/geometry for forward modeling."""
    mesh_path = str(mesh_path)
    density_path = str(density_path)
    susceptibility_path = str(susceptibility_path)

    x, y, z, nx, ny, nz, _x0, _y0, _z0, xc, yc, zc = ubc_read_mesh(mesh_path)
    _den_flat, den_ubc = ubc_read_model(density_path, nx, ny, nz)
    sus_ubc = _read_ubc_model_with_optional_air_layers(
        susceptibility_path,
        nx=nx,
        ny=ny,
        target_nz=nz,
        add_air_layers=add_air_layers,
        number_of_air_layers_to_add=number_of_air_layers_to_add,
    )

    above_surface_mask = np.isclose(den_ubc, DENSITY_ABOVE_SURFACE_MASK_VALUE)
    masked_count = int(np.count_nonzero(above_surface_mask))
    if masked_count > 0:
        den_ubc = np.where(above_surface_mask, 0.0, den_ubc)
        logging.info(
            "Replaced %d density mask cells (%s) with 0.0 before modeling.",
            masked_count,
            DENSITY_ABOVE_SURFACE_MASK_VALUE,
        )

    if den_ubc.shape != (nx, ny, nz):
        raise ValueError(
            f"Density model shape mismatch: expected {(nx, ny, nz)}, got {den_ubc.shape}."
        )
    if sus_ubc.shape != (nx, ny, nz):
        raise ValueError(
            f"Susceptibility model shape mismatch: expected {(nx, ny, nz)}, got {sus_ubc.shape}."
        )

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    xc = np.asarray(xc, dtype=float)
    yc = np.asarray(yc, dtype=float)
    zc = np.asarray(zc, dtype=float)

    density = _ubc_to_modeling_order(den_ubc.astype(np.float32))
    susceptibility = _ubc_to_modeling_order(sus_ubc.astype(np.float32))
    _log_array_stats("Density", density)
    _log_array_stats("Magnetic susceptibility", susceptibility)

    dx = _uniform_step(xc, "x")
    dy = _uniform_step(yc, "y")
    dz = abs(_uniform_step(zc, "z"))

    # Mirrors GravMagUtil.define_gravmag_params conventions for drape arrays.
    z0 = -1.0 * zc
    drape_level = -abs(float(flight_elevation_m))
    if _diag_env_true("GRAVMAG_DIAG_LEGACY_IDDRAPE_ARGMIN"):
        iddrape = int(np.argmin(np.abs(drape_level - z0)))
        logging.warning(
            "[DIAG] GRAVMAG_DIAG_LEGACY_IDDRAPE_ARGMIN=1 -> using argmin iddrape selection."
        )
    else:
        near = np.argwhere(np.abs(drape_level - z0) < dz)
        if near.size > 0:
            iddrape = int(near[0][0])
        else:
            iddrape = int(np.argmin(np.abs(drape_level - z0)))
    Ddrape = np.ones((ny, nx), dtype=float) * (drape_level - z0[iddrape])

    X2d, Y2d = np.meshgrid(xc, yc)
    xtopo = X2d.reshape(-1)
    ytopo = Y2d.reshape(-1)
    ztopo = np.zeros(nx * ny, dtype=float)
    zdrape = np.ones(nx * ny, dtype=float) * abs(float(flight_elevation_m))

    return UBCModelingInputs(
        mesh_path=mesh_path,
        density_path=density_path,
        susceptibility_path=susceptibility_path,
        nx=nx,
        ny=ny,
        nz=nz,
        dx=dx,
        dy=dy,
        dz=dz,
        x=x,
        y=y,
        z=z,
        xc=xc,
        yc=yc,
        zc=zc,
        density=density,
        susceptibility=susceptibility,
        xtopo=xtopo,
        ytopo=ytopo,
        ztopo=ztopo,
        zdrape=zdrape,
        Ddrape=Ddrape,
        iddrape=iddrape,
        X2d=X2d,
        Y2d=Y2d,
    )


def load_ubc_models_from_config(params: dict) -> UBCModelingInputs:
    """Load UBC paths/options from config dict and return prepared inputs."""
    ubc_inputs = params.get("ubc_inputs")
    if not isinstance(ubc_inputs, dict):
        raise KeyError("Missing `ubc_inputs` section in config.")

    mesh_path = ubc_inputs.get("mesh_file")
    density_path = ubc_inputs.get("density_file")
    susceptibility_path = ubc_inputs.get("susceptibility_file")
    if not mesh_path or not density_path or not susceptibility_path:
        raise KeyError(
            "`ubc_inputs` must define `mesh_file`, `density_file`, and `susceptibility_file`."
        )

    flight_elevation_m = float(params.get("flight_elevation", 80.0))
    add_air_layers = bool(int(params.get("add_air_layers", 0)))
    number_of_air_layers_to_add = int(params.get("number_of_air_layers_to_add", 0))
    return load_ubc_models_for_modeling(
        mesh_path=mesh_path,
        density_path=density_path,
        susceptibility_path=susceptibility_path,
        flight_elevation_m=flight_elevation_m,
        add_air_layers=add_air_layers,
        number_of_air_layers_to_add=number_of_air_layers_to_add,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for UBC mesh/model loading utility."""
    parser = argparse.ArgumentParser(description="Load UBC mesh+models for GravMag FFT modeling.")
    parser.add_argument("--mesh", required=True, help="Path to UBC mesh file (*.ubc).")
    parser.add_argument("--density", required=True, help="Path to UBC density model (*.den).")
    parser.add_argument("--sus", required=True, help="Path to UBC susceptibility model (*.sus).")
    parser.add_argument(
        "--flight_elevation_m",
        type=float,
        default=80.0,
        help="Flight elevation above ground in meters used to build drape arrays.",
    )
    return parser


def main() -> None:
    """CLI entrypoint for loading and validating UBC inputs."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            filename="load_ubc_models.log",
            level=logging.INFO,
            filemode="a",
            format="%(asctime)s %(levelname)s %(message)s",
        )
    args = _build_parser().parse_args()
    inputs = load_ubc_models_for_modeling(
        mesh_path=args.mesh,
        density_path=args.density,
        susceptibility_path=args.sus,
        flight_elevation_m=args.flight_elevation_m,
    )
    logging.info("UBC models loaded.")
    logging.info("mesh: %s", inputs.mesh_path)
    logging.info("density: %s", inputs.density_path)
    logging.info("susceptibility: %s", inputs.susceptibility_path)
    logging.info("grid (nx, ny, nz): (%d, %d, %d)", inputs.nx, inputs.ny, inputs.nz)
    logging.info("spacing (dx, dy, dz): (%s, %s, %s) m", inputs.dx, inputs.dy, inputs.dz)
    logging.info("density shape for modeling: %s (ny, nx, nz)", inputs.density.shape)
    logging.info(
        "susceptibility shape for modeling: %s (ny, nx, nz)", inputs.susceptibility.shape
    )
    logging.info("drape index: %d", inputs.iddrape)


if __name__ == "__main__":
    main()
