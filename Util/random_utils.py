"""Reproducible random-seed helpers shared by modeling entry points."""

from __future__ import annotations

import hashlib
import random
import secrets

import numpy as np


MAX_NUMPY_SEED = 2**32 - 1


def _validate_seed(value: object, *, key: str) -> int:
    """Return an integer seed accepted by NumPy's legacy global RNG."""
    if isinstance(value, bool):
        raise ValueError(f"`{key}` must be an integer in [0, {MAX_NUMPY_SEED}], got {value!r}.")
    try:
        seed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"`{key}` must be an integer in [0, {MAX_NUMPY_SEED}], got {value!r}."
        ) from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"`{key}` must be an integer in [0, {MAX_NUMPY_SEED}], got {value!r}.")
    if not 0 <= seed <= MAX_NUMPY_SEED:
        raise ValueError(f"`{key}` must be in [0, {MAX_NUMPY_SEED}], got {seed}.")
    return seed


def configure_random_seed(params: dict) -> int:
    """Seed Python/NumPy and record the exact effective seed in output params."""
    if int(params.get("set_random_seed", 1)) == 1:
        seed = _validate_seed(params.get("random_seed", 1234), key="random_seed")
    else:
        seed = secrets.randbits(32)

    random.seed(seed)
    np.random.seed(seed)
    params["effective_random_seed"] = seed
    return seed


def derive_child_seed(params: dict, namespace: str) -> int:
    """Derive a stable, independent positive seed from the effective run seed."""
    base_seed = _validate_seed(
        params.get("effective_random_seed", params.get("random_seed", 1234)),
        key="effective_random_seed",
    )
    digest = hashlib.blake2s(f"{base_seed}:{namespace}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, byteorder="little") & 0x7FFFFFFF
