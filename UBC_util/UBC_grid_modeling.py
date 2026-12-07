"""Run gravity and magnetic modeling from UBC-format property grids."""

from __future__ import annotations

import argparse
import logging
import time
import uuid
from pathlib import Path

import numpy as np
import yaml

from GravMagfft2DGauss import gravmagfft2dgauss
from Util.npz_io import save_npz
from Util.params_compat import normalize_params
from Util.random_utils import configure_random_seed
from Util.runtime_validation import validate_forward_control_params, validate_modeling_method_ids

try:
    from UBC_util.load_ubc_models import load_ubc_models_from_config
    from UBC_util.UBC_util import (
        ubc_write_gravity_modeled_data,
        ubc_write_magnetic_modeled_data,
    )
    from GravMagfft2DGauss.method_name_map import GRAV_METHOD_NAMES, MAG_METHOD_NAMES
except ModuleNotFoundError:
    from load_ubc_models import load_ubc_models_from_config
    from UBC_util import (
        ubc_write_gravity_modeled_data,
        ubc_write_magnetic_modeled_data,
    )
    from GravMagfft2DGauss.method_name_map import GRAV_METHOD_NAMES, MAG_METHOD_NAMES


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for standalone UBC-based forward modeling."""
    parser = argparse.ArgumentParser(description="Standalone gravity/magnetic modeling from UBC mesh+models.")
    parser.add_argument(
        "--config",
        "-c",
        default="UBC_util/UBC_config.yaml",
        help="Path to UBC modeling config yaml.",
    )
    return parser


def _load_params(config_path: str) -> dict:
    """Load and normalize UBC workflow parameters from YAML."""
    with open(config_path, "r", encoding="utf-8") as stream:
        params = yaml.safe_load(stream)
    params = normalize_params(params)
    validate_forward_control_params(params)
    validate_modeling_method_ids(params)
    return params


def _configure_random_seed(params: dict) -> None:
    """Initialize RNG state and record its exact effective seed."""
    configure_random_seed(params)


def _setup_logging(params: dict) -> str:
    """Create per-run log file and return generated run id."""
    out_dir = Path(params["path_output"])
    out_dir.mkdir(parents=True, exist_ok=True)
    unik_filename = uuid.uuid4().hex
    logfile = out_dir / f"{unik_filename}.log"
    logging.basicConfig(filename=str(logfile), level=logging.INFO, filemode="w", format="%(message)s")
    logging.info("Input parameters (UBC_config.yaml):")
    for key, val in params.items():
        logging.info("  %s: %s", key, val)
    return unik_filename


def _run_forward_fields(
    density: np.ndarray,
    magsus: np.ndarray,
    geom: dict,
    fi: float,
    fd: float,
    tf: float,
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Run gravity then magnetic forward modeling and return both field stacks."""
    grav_methods = list(params.get("gravi_modeling_methods", []))
    if len(grav_methods) > 0:
        params["modeling"] = 2
        simgravfields = gravmagfft2dgauss.gravmagfft2dgauss(
            density,
            geom["xtopo"],
            geom["ytopo"],
            geom["zdrape"],
            geom["Ddrape"],
            geom["iddrape"],
            fi,
            fd,
            tf,
            geom["x"],
            geom["y"],
            geom["z"],
            geom["nx"],
            geom["ny"],
            geom["nz"],
            geom["xc"],
            geom["yc"],
            geom["zc"],
            geom["X2d"],
            geom["Y2d"],
            params,
        )
        logging.info("simgravfields shape: %s", np.shape(simgravfields))
    else:
        logging.info("gravi_modeling_methods is empty; skipping gravity forward modeling.")
        simgravfields = np.zeros((0, int(geom["ny"]), int(geom["nx"])), dtype=float)

    params["modeling"] = 1
    simmagfields = gravmagfft2dgauss.gravmagfft2dgauss(
        magsus,
        geom["xtopo"],
        geom["ytopo"],
        geom["zdrape"],
        geom["Ddrape"],
        geom["iddrape"],
        fi,
        fd,
        tf,
        geom["x"],
        geom["y"],
        geom["z"],
        geom["nx"],
        geom["ny"],
        geom["nz"],
        geom["xc"],
        geom["yc"],
        geom["zc"],
        geom["X2d"],
        geom["Y2d"],
        params,
    )
    logging.info("simmagfields shape: %s", np.shape(simmagfields))
    return simgravfields, simmagfields


def _write_ubc_modeled_components(
    out_dir: Path,
    run_id: str,
    geom: dict,
    params: dict,
    simgravfields: np.ndarray,
    simmagfields: np.ndarray,
) -> None:
    """Write modeled gravity/magnetic components to UBC `.dat` files."""
    easting = np.asarray(geom["xc"], dtype=float)
    northing = np.asarray(geom["yc"], dtype=float)
    nx = int(geom["nx"])
    ny = int(geom["ny"])
    z_obs = float(params.get("flight_elevation", 80.0))
    elevation_modeling = params.get("elevation_modeling", {})
    if isinstance(elevation_modeling, dict) and "target_elevation_m" in elevation_modeling:
        z_obs = float(elevation_modeling["target_elevation_m"])
    incl = float(params["inclinaison"])
    decl = float(params["declinaison"])
    totalf = float(params["totalf"])
    export_frame_mode = str(params.get("ubc_export_frame_mode", "current"))

    for idx, method_id in enumerate(params["gravi_modeling_methods"]):
        # Coordinates are written as Easting (x) then Northing (y).
        data_nx_ny = np.asarray(simgravfields[idx], dtype=float)
        comp_name = GRAV_METHOD_NAMES.get(int(method_id), f"gravity_method{method_id}")
        outfile = out_dir / f"{run_id}_{comp_name}.dat"
        ubc_write_gravity_modeled_data(
            str(outfile),
            data_nx_ny,
            nx,
            ny,
            easting,
            northing,
            z_obs,
            export_frame_mode=export_frame_mode,
        )

    for idx, method_id in enumerate(params["mag_modeling_methods"]):
        data_nx_ny = np.asarray(simmagfields[idx], dtype=float)
        comp_name = MAG_METHOD_NAMES.get(int(method_id), f"magnetic_method{method_id}")
        outfile = out_dir / f"{run_id}_{comp_name}.dat"
        ubc_write_magnetic_modeled_data(
            str(outfile),
            data_nx_ny,
            nx,
            ny,
            easting,
            northing,
            z_obs,
            incl,
            decl,
            totalf,
            export_frame_mode=export_frame_mode,
        )


def _apply_export_frame_mode_to_fields(
    fields: np.ndarray,
    export_frame_mode: str,
    *,
    nx: int,
    ny: int,
) -> np.ndarray:
    """Map modeled fields to the same value frame used by UBC .dat export."""
    arr = np.asarray(fields, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"Expected fields shape (n_methods, ny, nx), got {arr.shape}.")
    if arr.shape[1:] != (ny, nx):
        raise ValueError(
            f"Field shape mismatch: expected trailing dims {(ny, nx)}, got {arr.shape[1:]}."
        )

    if export_frame_mode == "current":
        return arr
    if export_frame_mode == "reference_compat":
        if nx != ny:
            raise ValueError(
                "ubc_export_frame_mode=reference_compat requires nx == ny "
                "to apply transpose-style value mapping."
            )
        return np.transpose(arr, (0, 2, 1))
    raise ValueError(
        f"Unsupported ubc_export_frame_mode `{export_frame_mode}`. Use `current` or `reference_compat`."
    )


def _save_npz_output(
    outfn: Path,
    *,
    density: np.ndarray,
    magsus: np.ndarray,
    gravfields: np.ndarray,
    magfields: np.ndarray,
    geom: dict,
    ubc_inputs,
    params: dict,
    export_frame_mode: str,
) -> None:
    """Write the optional UBC-workflow NPZ using the shared pickle-free schema."""
    array_names = [
        "density_3D",
        "gravfields",
        "magfields",
        "susc_3D",
        "x",
        "xc",
        "y",
        "yc",
        "z",
        "zc",
    ]
    save_npz(
        outfn,
        arrays={
            "density_3D": density,
            "susc_3D": magsus,
            "gravfields": gravfields,
            "magfields": magfields,
            "x": ubc_inputs.x,
            "y": ubc_inputs.y,
            "z": ubc_inputs.z,
            "xc": ubc_inputs.xc,
            "yc": ubc_inputs.yc,
            "zc": ubc_inputs.zc,
        },
        metadata={
            "params": params,
            "nx": int(geom["nx"]),
            "ny": int(geom["ny"]),
            "nz": int(geom["nz"]),
            "dx": float(ubc_inputs.dx),
            "dy": float(ubc_inputs.dy),
            "dz": float(ubc_inputs.dz),
            "ubc_export_frame_mode": export_frame_mode,
            "ubc_dat_export_value_mapping": (
                "data[j,i]" if export_frame_mode == "current" else "data[i,j]"
            ),
            "available_arrays": array_names,
        },
    )


def main() -> None:
    """Execute standalone UBC mesh/model forward workflow."""
    start = time.time()
    args = _build_parser().parse_args()
    params = _load_params(args.config)
    _configure_random_seed(params)
    unik_filename = _setup_logging(params)

    ubc_inputs = load_ubc_models_from_config(params)
    geom = ubc_inputs.to_gravmag_kwargs()
    density = ubc_inputs.density
    magsus = ubc_inputs.susceptibility

    fi = float(params["inclinaison"])
    fd = float(params["declinaison"])
    tf = float(params["totalf"])

    simgravfields, simmagfields = _run_forward_fields(density, magsus, geom, fi, fd, tf, params)
    save_npz_file = bool(int(params.get("save_npz_file", 1)))
    export_frame_mode = str(params.get("ubc_export_frame_mode", "current"))
    logging.info("[EXPORT] ubc_export_frame_mode=%s applied to .dat outputs.", export_frame_mode)
    outfn = Path(params["path_output"]) / f"{unik_filename}.npz"
    if save_npz_file:
        npz_gravfields = _apply_export_frame_mode_to_fields(
            simgravfields, export_frame_mode, nx=int(geom["nx"]), ny=int(geom["ny"])
        )
        npz_magfields = _apply_export_frame_mode_to_fields(
            simmagfields, export_frame_mode, nx=int(geom["nx"]), ny=int(geom["ny"])
        )
        logging.info(
            "[EXPORT] save_npz_file=1: applying ubc_export_frame_mode=%s to .npz arrays.",
            export_frame_mode,
        )
        _save_npz_output(
            outfn,
            density=density,
            magsus=magsus,
            gravfields=npz_gravfields,
            magfields=npz_magfields,
            geom=geom,
            ubc_inputs=ubc_inputs,
            params=params,
            export_frame_mode=export_frame_mode,
        )
    else:
        logging.info("[EXPORT] save_npz_file=0: skipping .npz export and .npz frame remapping.")
    _write_ubc_modeled_components(
        out_dir=Path(params["path_output"]),
        run_id=unik_filename,
        geom=geom,
        params=params,
        simgravfields=simgravfields,
        simmagfields=simmagfields,
    )

    elapsed_min = (time.time() - start) / 60.0
    logging.info("elapsed time : %s min", elapsed_min)
    if save_npz_file:
        print(f"Saved: {outfn}")
    else:
        print("Saved: .dat files only (npz disabled by save_npz_file=0)")
    print(f"Elapsed time: {elapsed_min:.2f} min")


if __name__ == "__main__":
    main()
