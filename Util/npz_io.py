"""Pickle-free helpers for versioned NumPy ``.npz`` archives."""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


NPZ_SCHEMA_VERSION = 2
NPZ_FORMAT = "Map2GeoModelGravMag"
NPZ_PRODUCER = "Map2GeoModelGravMag"
METADATA_KEY = "metadata_json"

_TYPE_KEY = "__map2geomodelgravmag_type__"
_SAFE_METADATA_ARRAY_KINDS = frozenset("biufcSU")


def _encode_metadata_value(value: Any) -> Any:
    """Convert supported metadata values to strict, data-only JSON values."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {_TYPE_KEY: "float", "value": "nan"}
        if math.isinf(value):
            return {_TYPE_KEY: "float", "value": "inf" if value > 0 else "-inf"}
        return value
    if isinstance(value, complex):
        return {
            _TYPE_KEY: "complex",
            "real": _encode_metadata_value(float(value.real)),
            "imag": _encode_metadata_value(float(value.imag)),
        }
    if isinstance(value, np.generic):
        return _encode_metadata_value(value.item())
    if isinstance(value, bytes):
        return {
            _TYPE_KEY: "bytes",
            "data": base64.b64encode(value).decode("ascii"),
        }
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.kind not in _SAFE_METADATA_ARRAY_KINDS:
            raise TypeError(f"Unsupported metadata array dtype: {value.dtype}")
        contiguous = np.ascontiguousarray(value)
        return {
            _TYPE_KEY: "ndarray",
            "dtype": contiguous.dtype.str,
            "shape": list(contiguous.shape),
            "data": base64.b64encode(contiguous.tobytes(order="C")).decode("ascii"),
        }
    if isinstance(value, tuple):
        return {_TYPE_KEY: "tuple", "items": [_encode_metadata_value(item) for item in value]}
    if isinstance(value, list):
        return [_encode_metadata_value(item) for item in value]
    if isinstance(value, Mapping):
        encoded: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"Metadata mapping keys must be strings, got {type(key).__name__}")
            encoded[key] = _encode_metadata_value(item)
        return encoded
    raise TypeError(f"Unsupported metadata value type: {type(value).__name__}")


def _decode_metadata_value(value: Any) -> Any:
    """Restore values produced by :func:`_encode_metadata_value`."""
    if isinstance(value, list):
        return [_decode_metadata_value(item) for item in value]
    if not isinstance(value, dict):
        return value

    type_name = value.get(_TYPE_KEY)
    if type_name is None:
        return {key: _decode_metadata_value(item) for key, item in value.items()}
    if type_name == "float":
        token = value.get("value")
        values = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}
        if not isinstance(token, str) or token not in values:
            raise ValueError(f"Unsupported non-finite float token: {token!r}")
        return values[token]
    if type_name == "complex":
        return complex(
            _decode_metadata_value(value.get("real")),
            _decode_metadata_value(value.get("imag")),
        )
    if type_name == "bytes":
        return base64.b64decode(value.get("data", ""), validate=True)
    if type_name == "tuple":
        return tuple(_decode_metadata_value(item) for item in value.get("items", []))
    if type_name == "ndarray":
        dtype_name = value.get("dtype")
        if not isinstance(dtype_name, str):
            raise ValueError("Tagged metadata array must declare a string dtype")
        dtype = np.dtype(dtype_name)
        if dtype.hasobject or dtype.kind not in _SAFE_METADATA_ARRAY_KINDS:
            raise ValueError(f"Unsupported metadata array dtype: {dtype.str}")
        shape = tuple(int(size) for size in value.get("shape", []))
        if any(size < 0 for size in shape):
            raise ValueError(f"Metadata array shape cannot contain negative dimensions: {shape}")
        raw = base64.b64decode(value.get("data", ""), validate=True)
        expected_size = math.prod(shape) * dtype.itemsize
        if len(raw) != expected_size:
            raise ValueError(
                f"Metadata array byte count does not match dtype and shape: "
                f"got {len(raw)}, expected {expected_size}"
            )
        return np.frombuffer(raw, dtype=dtype).copy().reshape(shape)
    raise ValueError(f"Unsupported tagged metadata type: {type_name!r}")


def encode_metadata(metadata: Mapping[str, Any]) -> np.ndarray:
    """Encode metadata as a one-dimensional UTF-8 byte array without pickle."""
    encoded = _encode_metadata_value(metadata)
    json_bytes = json.dumps(
        encoded,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return np.frombuffer(json_bytes, dtype=np.uint8).copy()


def decode_metadata(metadata_bytes: np.ndarray) -> dict[str, Any]:
    """Decode and validate a metadata byte array from a pickle-free archive."""
    array = np.asarray(metadata_bytes)
    if array.dtype != np.dtype(np.uint8) or array.ndim != 1:
        raise ValueError(f"{METADATA_KEY} must be a one-dimensional uint8 array")
    decoded = json.loads(array.tobytes().decode("utf-8"))
    metadata = _decode_metadata_value(decoded)
    if not isinstance(metadata, dict):
        raise ValueError("Decoded NPZ metadata must be a mapping")
    return metadata


def read_npz_metadata(archive: np.lib.npyio.NpzFile) -> dict[str, Any]:
    """Read the versioned metadata manifest from an open ``NpzFile``."""
    if METADATA_KEY not in archive.files:
        raise ValueError(f"Archive does not contain required {METADATA_KEY!r} member")
    metadata = decode_metadata(archive[METADATA_KEY])
    if metadata.get("schema_version") != NPZ_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported NPZ schema version: {metadata.get('schema_version')!r}; "
            f"expected {NPZ_SCHEMA_VERSION}"
        )
    return metadata


def save_npz(
    path: str | Path,
    *,
    arrays: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> None:
    """Write arrays and JSON metadata while rejecting pickle-requiring values."""
    if METADATA_KEY in arrays:
        raise ValueError(f"{METADATA_KEY!r} is reserved for the metadata manifest")

    payload: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        if value is None:
            raise TypeError(f"NPZ member {name!r} is None; omit unavailable arrays instead")
        array = np.asanyarray(value)
        if array.dtype.hasobject:
            raise TypeError(f"NPZ member {name!r} has object dtype and would require pickle")
        payload[name] = array

    manifest = dict(metadata)
    manifest["schema_version"] = NPZ_SCHEMA_VERSION
    manifest["format"] = NPZ_FORMAT
    manifest["producer"] = NPZ_PRODUCER
    payload[METADATA_KEY] = encode_metadata(manifest)
    np.savez(path, **payload)
