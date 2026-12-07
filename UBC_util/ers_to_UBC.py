"""
Standalone ERS -> UBC DAT converter.

Reads an ER Mapper `.ers` header plus its companion binary raster file, then writes
UBC-style gravity observation text:

    <n_points>
    <x> <y> <z> <value> <stddev>
    ...

All runtime parameters are configured in this file.
"""

from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
from pathlib import Path
import math
import re
import xml.etree.ElementTree as ET


# ---------------------------------------------------------------------------
# Conversion defaults
# ---------------------------------------------------------------------------
OBS_ELEVATION_Z = 80.0
STDDEV_VALUE = 0.0

# Keep native Eotvos units:
#   1 -> keep values unchanged
#   0 -> divide values by 10000
KEEP_EOTVOS = 0

# Orientation switch:
#   1 -> keep ERS-native orientation/coordinates
#   0 -> convert to orientation used by this repo's UBC flow
#        (cell-center coordinates + south-to-north row ordering)
KEEP_ERS_NATIVE_ORIENTATION = 0

# Component frame conversion switch (explicit):
#   1 -> convert ERS component frame ENU (x=East, y=North, z=Up)
#        to UBC workflow frame NED (x=North, y=East, z=Down),
#        and adapt component names/signs accordingly.
#   0 -> keep component names/values in ERS-native frame.
CONVERT_ERS_ENU_TO_UBC_NED = 1

# ERS source sign-fix switch for cross-vertical components:
#   1 -> invert sign of ERS source Gxz and Gyz before any frame conversion
#   0 -> keep ERS source signs unchanged
FIX_ERS_XZ_YZ_SIGN = 1

# If None, attempt auto-detection using `<ers>.aux.xml` band means.
# Valid values: "BSQ", "BIL", "BIP"
DATA_LAYOUT = None

# Skip NullCellValue cells (recommended for UBC point data).
SKIP_NULL_CELLS = True

# Fallback ERS gravity gradiometry band names (1-based order) when `.aux.xml`
# band descriptions are missing.
BAND_COMPONENT_NAMES_FALLBACK = [
    "Gxx",
    "Gxy",
    "Gxz",
    "Gyy",
    "Gyz",
    "Gzz",
    "Guv",
    "Gne",
]


@dataclass
class ERSMetadata:
    """Parsed ERS raster metadata needed to read values and emit UBC point data."""
    n_lines: int
    n_cells_per_line: int
    n_bands: int
    cell_type: str
    byte_order: str
    null_cell_value: float | None
    x_dim: float
    y_dim: float
    easting: float
    northing: float
    data_file: Path


def _parse_ers_header(ers_path: Path) -> dict[str, str]:
    """Parse simple key-value pairs from an ER Mapper `.ers` header file."""
    kv: dict[str, str] = {}
    pattern = re.compile(r"^\s*([A-Za-z0-9_]+)\s*=\s*(.+?)\s*$")
    for raw_line in ers_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.endswith("Begin") or line.endswith("End"):
            continue
        match = pattern.match(line)
        if not match:
            continue
        key = match.group(1)
        val = match.group(2).strip().strip('"')
        kv[key] = val
    return kv


def _resolve_data_file(ers_path: Path, header_kv: dict[str, str]) -> Path:
    """Resolve the companion binary raster referenced by an ERS header."""
    if "DataFile" in header_kv:
        candidate = Path(header_kv["DataFile"])
        if not candidate.is_absolute():
            candidate = ers_path.parent / candidate
        if candidate.exists():
            return candidate

    stem_candidate = ers_path.with_suffix("")
    if stem_candidate.exists():
        return stem_candidate

    raise FileNotFoundError(
        f"Could not resolve binary raster for ERS header: {ers_path}"
    )


def _build_metadata(ers_path: Path) -> ERSMetadata:
    """Read an ERS header and package the required fields into `ERSMetadata`."""
    kv = _parse_ers_header(ers_path)

    required = [
        "NrOfLines",
        "NrOfCellsPerLine",
        "NrOfBands",
        "CellType",
        "ByteOrder",
        "Xdimension",
        "Ydimension",
        "Eastings",
        "Northings",
    ]
    missing = [k for k in required if k not in kv]
    if missing:
        raise ValueError(f"Missing ERS keys: {missing}")

    null_val = float(kv["NullCellValue"]) if "NullCellValue" in kv else None
    data_file = _resolve_data_file(ers_path, kv)

    return ERSMetadata(
        n_lines=int(kv["NrOfLines"]),
        n_cells_per_line=int(kv["NrOfCellsPerLine"]),
        n_bands=int(kv["NrOfBands"]),
        cell_type=kv["CellType"],
        byte_order=kv["ByteOrder"],
        null_cell_value=null_val,
        x_dim=float(kv["Xdimension"]),
        y_dim=float(kv["Ydimension"]),
        easting=float(kv["Eastings"]),
        northing=float(kv["Northings"]),
        data_file=data_file,
    )


def _array_typecode_for_celltype(cell_type: str) -> str:
    """Map ERS cell-type strings to Python `array` typecodes."""
    mapping = {
        "IEEE4ByteReal": "f",
        "IEEE8ByteReal": "d",
        "Signed8BitInteger": "b",
        "Unsigned8BitInteger": "B",
        "Signed16BitInteger": "h",
        "Unsigned16BitInteger": "H",
        "Signed32BitInteger": "i",
        "Unsigned32BitInteger": "I",
    }
    if cell_type not in mapping:
        raise ValueError(f"Unsupported ERS CellType: {cell_type}")
    return mapping[cell_type]


def _read_binary_values(meta: ERSMetadata) -> array:
    """Read and byte-swap raw raster samples according to ERS metadata."""
    typecode = _array_typecode_for_celltype(meta.cell_type)
    values = array(typecode)
    with meta.data_file.open("rb") as f:
        values.frombytes(f.read())

    expected = meta.n_lines * meta.n_cells_per_line * meta.n_bands
    if len(values) != expected:
        raise ValueError(
            f"Binary size mismatch for {meta.data_file}. "
            f"Expected {expected} samples, found {len(values)}."
        )

    needs_byteswap = (
        (meta.byte_order == "MSBFirst" and _is_little_endian_host())
        or (meta.byte_order == "LSBFirst" and not _is_little_endian_host())
    )
    if needs_byteswap:
        values.byteswap()
    return values


def _is_little_endian_host() -> bool:
    """Return whether the current machine stores integers in little-endian order."""
    probe = array("I", [1])
    return probe.tobytes()[0] == 1


def _parse_aux_means(aux_xml_path: Path) -> list[float]:
    """Read per-band statistics means from the optional GDAL PAM sidecar XML."""
    if not aux_xml_path.exists():
        return []
    root = ET.parse(aux_xml_path).getroot()
    means: list[float] = []
    for band in root.findall("PAMRasterBand"):
        md = band.find("Metadata")
        if md is None:
            means.append(math.nan)
            continue
        mean_node = None
        for mdi in md.findall("MDI"):
            if mdi.attrib.get("key") == "STATISTICS_MEAN":
                mean_node = mdi
                break
        means.append(float(mean_node.text) if mean_node is not None else math.nan)
    return means


def _parse_aux_component_names(aux_xml_path: Path, n_bands: int) -> list[str]:
    """Read per-band component names from the optional GDAL PAM sidecar XML."""
    names = [f"Band{i+1}" for i in range(n_bands)]
    if not aux_xml_path.exists():
        return names

    root = ET.parse(aux_xml_path).getroot()
    for band in root.findall("PAMRasterBand"):
        band_attr = band.attrib.get("band")
        if band_attr is None:
            continue
        try:
            band_idx_1 = int(band_attr)
        except ValueError:
            continue
        if not (1 <= band_idx_1 <= n_bands):
            continue

        description = band.findtext("Description", default="").strip()
        # Prefer a gravity-component token when present (e.g., "... Gzz").
        match = re.search(
            r"\b(G(?:xx|xy|xz|yy|yz|zz|uv|ne))\b", description, flags=re.IGNORECASE
        )
        if match:
            names[band_idx_1 - 1] = match.group(1)
        elif description:
            names[band_idx_1 - 1] = description.replace(" ", "_")
    return names


def _get_component_names(ers_path: Path, n_bands: int) -> tuple[list[str], str]:
    """Resolve component names from auxiliary metadata or fallback band labels."""
    aux_path = ers_path.with_suffix(".ers.aux.xml")
    aux_names = _parse_aux_component_names(aux_path, n_bands)

    # If aux did not populate meaningful names, use fallback list where possible.
    populated = any(not name.startswith("Band") for name in aux_names)
    if populated:
        return aux_names, "aux_xml"

    names = []
    for i in range(n_bands):
        if i < len(BAND_COMPONENT_NAMES_FALLBACK):
            names.append(BAND_COMPONENT_NAMES_FALLBACK[i])
        else:
            names.append(f"Band{i+1}")
    return names, "fallback"


def _mean_abs_error(a: list[float], b: list[float]) -> float:
    """Compute mean absolute error between two band-mean sequences."""
    n = min(len(a), len(b))
    if n == 0:
        return math.inf
    err = 0.0
    used = 0
    for i in range(n):
        ai = a[i]
        bi = b[i]
        if math.isnan(ai) or math.isnan(bi):
            continue
        err += abs(ai - bi)
        used += 1
    return err / used if used > 0 else math.inf


def _band_means(values: array, meta: ERSMetadata, layout: str) -> list[float]:
    """Compute mean values for each raster band under a candidate storage layout."""
    n_lines = meta.n_lines
    n_cells = meta.n_cells_per_line
    n_bands = meta.n_bands
    cells_per_band = n_lines * n_cells

    means = [0.0] * n_bands
    if layout == "BSQ":
        for b in range(n_bands):
            start = b * cells_per_band
            stop = start + cells_per_band
            total = 0.0
            for i in range(start, stop):
                total += values[i]
            means[b] = total / cells_per_band
        return means

    if layout == "BIL":
        for b in range(n_bands):
            total = 0.0
            for line in range(n_lines):
                start = (line * n_bands + b) * n_cells
                stop = start + n_cells
                for i in range(start, stop):
                    total += values[i]
            means[b] = total / cells_per_band
        return means

    if layout == "BIP":
        for b in range(n_bands):
            total = 0.0
            for i in range(b, len(values), n_bands):
                total += values[i]
            means[b] = total / cells_per_band
        return means

    raise ValueError(f"Unsupported layout: {layout}")


def _detect_layout(values: array, meta: ERSMetadata, ers_path: Path) -> str:
    """Infer whether the multiband raster is stored as BSQ, BIL, or BIP."""
    if DATA_LAYOUT is not None:
        layout = DATA_LAYOUT.upper()
        if layout not in {"BSQ", "BIL", "BIP"}:
            raise ValueError("DATA_LAYOUT must be one of: BSQ, BIL, BIP, or None.")
        return layout

    aux_means = _parse_aux_means(ers_path.with_suffix(".ers.aux.xml"))
    if len(aux_means) != meta.n_bands:
        return "BSQ"

    candidates = ["BSQ", "BIL", "BIP"]
    best_layout = "BSQ"
    best_score = math.inf
    for candidate in candidates:
        means = _band_means(values, meta, candidate)
        score = _mean_abs_error(means, aux_means)
        if score < best_score:
            best_layout = candidate
            best_score = score
    return best_layout


def _extract_band(values: array, meta: ERSMetadata, layout: str, band_index_0: int) -> list[float]:
    """Extract one band from a multiband ERS raster for the chosen storage layout."""
    n_lines = meta.n_lines
    n_cells = meta.n_cells_per_line
    n_bands = meta.n_bands
    cells_per_band = n_lines * n_cells

    if layout == "BSQ":
        start = band_index_0 * cells_per_band
        stop = start + cells_per_band
        return [float(v) for v in values[start:stop]]

    out: list[float] = []
    out_extend = out.extend

    if layout == "BIL":
        for line in range(n_lines):
            start = (line * n_bands + band_index_0) * n_cells
            stop = start + n_cells
            out_extend(float(v) for v in values[start:stop])
        return out

    if layout == "BIP":
        for line in range(n_lines):
            for col in range(n_cells):
                idx = (line * n_cells + col) * n_bands + band_index_0
                out.append(float(values[idx]))
        return out

    raise ValueError(f"Unsupported layout: {layout}")


def _is_null(val: float, null_val: float | None) -> bool:
    """Return whether a raster sample should be treated as null/nodata."""
    if null_val is None:
        return False
    return val == null_val or math.isclose(val, null_val, rel_tol=0.0, abs_tol=1e-12)


def _component_name_for_band(
    band_index_1_based: int, component_names: list[str]
) -> str:
    """Return the preferred component label for one 1-based raster band index."""
    if 1 <= band_index_1_based <= len(component_names):
        return component_names[band_index_1_based - 1]
    return f"Band{band_index_1_based}"


def _build_output_path(ers_path: Path, component: str) -> Path:
    """Build the UBC DAT output path for one converted component band."""
    return ers_path.with_name(f"{ers_path.stem}_{component}.dat")


def _write_ubc_dat(
    meta: ERSMetadata,
    band_values: list[float],
    out_path: Path,
    value_scale: float = 1.0,
) -> int:
    """Write one ERS band as UBC-style point observations with coordinates and stddev."""
    n_lines = meta.n_lines
    n_cells = meta.n_cells_per_line

    if KEEP_ERS_NATIVE_ORIENTATION not in (0, 1):
        raise ValueError(
            f"KEEP_ERS_NATIVE_ORIENTATION must be 0 or 1, got {KEEP_ERS_NATIVE_ORIENTATION}."
        )

    points: list[tuple[float, float, float, float, float]] = []
    if KEEP_ERS_NATIVE_ORIENTATION == 1:
        for row in range(n_lines):
            y = meta.northing - row * meta.y_dim
            for col in range(n_cells):
                x = meta.easting + col * meta.x_dim
                idx = row * n_cells + col
                val = band_values[idx]
                val = val * value_scale
                if SKIP_NULL_CELLS and _is_null(val, meta.null_cell_value):
                    continue
                if KEEP_EOTVOS == 0:
                    val = val / 10000.0
                points.append((x, y, OBS_ELEVATION_Z, val, STDDEV_VALUE))
    else:
        # Repo UBC-flow orientation:
        # - coordinates at cell centers
        # - rows emitted south -> north (source rows reversed)
        for out_row in range(n_lines):
            src_row = (n_lines - 1) - out_row
            y = meta.northing - src_row * meta.y_dim - 0.5 * meta.y_dim
            for col in range(n_cells):
                x = meta.easting + col * meta.x_dim + 0.5 * meta.x_dim
                idx = src_row * n_cells + col
                val = band_values[idx]
                val = val * value_scale
                if SKIP_NULL_CELLS and _is_null(val, meta.null_cell_value):
                    continue
                if KEEP_EOTVOS == 0:
                    val = val / 10000.0
                points.append((x, y, OBS_ELEVATION_Z, val, STDDEV_VALUE))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"{len(points)}\n")
        for x, y, z, v, sd in points:
            f.write(f"{x:.3f} {y:.3f} {z:.3f} {v:.8e} {sd:.8e}\n")

    return len(points)


def _map_component_enu_to_ned(component_name: str) -> tuple[str, float]:
    """
    Map ERS ENU tensor component names to UBC NED names and sign convention.

    ENU axes: x=E, y=N, z=Up
    NED axes: x=N, y=E, z=Down
    """
    key = component_name.strip().upper()
    # name, multiplier
    mapping = {
        "GXX": ("Gyy", 1.0),   # EE -> yy (E becomes NED y)
        "GYY": ("Gxx", 1.0),   # NN -> xx (N becomes NED x)
        "GZZ": ("Gzz", 1.0),   # UU -> DD (double sign flip)
        "GXY": ("Gxy", 1.0),   # EN -> NE
        "GXZ": ("Gyz", -1.0),  # EU -> ED
        "GYZ": ("Gxz", -1.0),  # NU -> ND
        "GNE": ("Gxy", 1.0),   # NE equivalent
        "GUV": ("Guv", 1.0),   # leave as-is (rotated horiz. invariant convention-dependent)
    }
    if key in mapping:
        return mapping[key]
    return component_name, 1.0


def main() -> None:
    """Convert an ERS raster into one or more UBC DAT component files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ers_file", type=Path, help="ERS header to convert")
    args = parser.parse_args()
    ers_path = args.ers_file
    if not ers_path.exists():
        raise FileNotFoundError(f"ERS file not found: {ers_path}")
    if KEEP_EOTVOS not in (0, 1):
        raise ValueError(f"KEEP_EOTVOS must be 0 or 1, got {KEEP_EOTVOS}.")
    if KEEP_ERS_NATIVE_ORIENTATION not in (0, 1):
        raise ValueError(
            "KEEP_ERS_NATIVE_ORIENTATION must be 0 or 1, "
            f"got {KEEP_ERS_NATIVE_ORIENTATION}."
        )
    if CONVERT_ERS_ENU_TO_UBC_NED not in (0, 1):
        raise ValueError(
            "CONVERT_ERS_ENU_TO_UBC_NED must be 0 or 1, "
            f"got {CONVERT_ERS_ENU_TO_UBC_NED}."
        )
    if FIX_ERS_XZ_YZ_SIGN not in (0, 1):
        raise ValueError(
            "FIX_ERS_XZ_YZ_SIGN must be 0 or 1, "
            f"got {FIX_ERS_XZ_YZ_SIGN}."
        )

    meta = _build_metadata(ers_path)
    component_names, component_source = _get_component_names(ers_path, meta.n_bands)

    values = _read_binary_values(meta)
    layout = _detect_layout(values, meta, ers_path)

    print("ERS metadata")
    print(f"  Header file: {ers_path}")
    print(f"  Binary file: {meta.data_file}")
    print(f"  Dimensions: lines={meta.n_lines}, cells/line={meta.n_cells_per_line}, bands={meta.n_bands}")
    print(f"  CellType: {meta.cell_type}")
    print(f"  ByteOrder: {meta.byte_order}")
    print(f"  Cell size: dx={meta.x_dim}, dy={meta.y_dim}")
    print(f"  Registration: Eastings={meta.easting}, Northings={meta.northing}")
    print(f"  NullCellValue: {meta.null_cell_value}")
    print(f"  Data layout: {layout}")
    print(f"  Component source: {component_source}")
    print("  Components by band:")
    for band_idx in range(1, meta.n_bands + 1):
        cname = _component_name_for_band(band_idx, component_names)
        if CONVERT_ERS_ENU_TO_UBC_NED == 1:
            mapped_name, mapped_scale = _map_component_enu_to_ned(cname)
            if mapped_scale == -1.0:
                print(f"    band {band_idx}: {cname} -> {mapped_name} (value sign inverted)")
            else:
                print(f"    band {band_idx}: {cname} -> {mapped_name}")
        else:
            print(f"    band {band_idx}: {cname}")
    print(f"  keep_eotvos: {KEEP_EOTVOS}")
    print(f"  keep_ers_native_orientation: {KEEP_ERS_NATIVE_ORIENTATION}")
    print(f"  convert_ers_enu_to_ubc_ned: {CONVERT_ERS_ENU_TO_UBC_NED}")
    print(f"  fix_ers_xz_yz_sign: {FIX_ERS_XZ_YZ_SIGN}")

    print("Writing DAT files")
    total_written = 0
    for band_idx in range(1, meta.n_bands + 1):
        band_index_0 = band_idx - 1
        component_name_src = _component_name_for_band(band_idx, component_names)
        source_scale = (
            -1.0
            if (FIX_ERS_XZ_YZ_SIGN == 1 and component_name_src.strip().upper() in {"GXZ", "GYZ"})
            else 1.0
        )
        if CONVERT_ERS_ENU_TO_UBC_NED == 1:
            component_name_out, frame_scale = _map_component_enu_to_ned(component_name_src)
        else:
            component_name_out, frame_scale = component_name_src, 1.0
        value_scale = source_scale * frame_scale
        output_file = _build_output_path(ers_path, component_name_out)
        band_values = _extract_band(values, meta, layout, band_index_0)
        n_written = _write_ubc_dat(
            meta,
            band_values,
            output_file,
            value_scale=value_scale,
        )
        total_written += n_written
        scale_note = "" if value_scale == 1.0 else f", scale={value_scale:+.1f}"
        print(
            f"  band {band_idx} ({component_name_src} -> {component_name_out}) -> {output_file} "
            f"[points: {n_written}{scale_note}]"
        )

    print("ERS -> UBC conversion complete")
    print(f"  ERS header: {ers_path}")
    print(f"  Binary raster: {meta.data_file}")
    print(f"  Layout: {layout}")
    print(f"  Bands exported: {meta.n_bands}")
    print(f"  Total points written across files: {total_written}")


if __name__ == "__main__":
    main()
