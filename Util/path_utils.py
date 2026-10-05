"""Filesystem-path helpers for config-driven outputs."""

from __future__ import annotations

from pathlib import Path


def ensure_output_directory(path_output: str | Path) -> Path:
    """Return the output directory as a Path and create it when necessary."""
    output_dir = Path(path_output).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def build_output_path(path_output: str | Path, filename: str) -> Path:
    """Join an output directory and filename without requiring a trailing slash."""
    return ensure_output_directory(path_output) / filename
