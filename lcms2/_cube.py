"""
Read and write ``.cube`` 3D LUTs (the Adobe / Resolve format used for colour grading looks).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from . import _lcms2

__all__ = ["is_cube_data", "open_cube", "write_cube"]

_CUBE_KEYWORDS = (b"LUT_3D_SIZE", b"LUT_1D_SIZE")


def is_cube_data(data: bytes) -> bool:
    """True when ``data`` looks like a ``.cube`` text file rather than an ICC profile."""
    if len(data) >= 40 and data[36:40] == b"acsp":
        return False
    head = data[:65536]
    return any(k in head for k in _CUBE_KEYWORDS)


def open_cube(source: str | os.PathLike[str] | bytes | bytearray | memoryview) -> Any:
    """Profile capsule of the RGB device link of a ``.cube`` file (a path) or its content (bytes)."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        with open(source, "rb") as f:
            data = f.read()
    # LittleCMS reads only from a file name through fopen(), which takes ANSI paths on Windows,
    # and wants a line end after the last number; a temporary copy handles both.
    if not data.endswith(b"\n"):
        data += b"\n"
    fd, tmp = tempfile.mkstemp(suffix=".cube")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return _lcms2.profile_from_cube(tmp)
    finally:
        os.remove(tmp)


def write_cube(apply: Any, path: str | os.PathLike[str] | None, size: int, title: str | None) -> Any:
    """Sample ``apply`` (float RGB 0..1 -> RGB) on a ``size``\\ :sup:`3` grid as ``.cube`` text.

    Writes to ``path`` and returns it as a :class:`~pathlib.Path`, or returns the text when
    ``path`` is None.
    """
    size = int(size)
    if not 2 <= size <= 65:
        raise ValueError(f"size must be between 2 and 65 (the .cube limit LittleCMS reads), got {size}")
    axis = np.linspace(0.0, 1.0, size)
    # .cube order: red changes fastest, then green, then blue.
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    values = np.clip(np.asarray(apply(grid), dtype=np.float64).reshape(-1, 3), 0.0, 1.0)
    lines = []
    if title:
        lines.append('TITLE "{}"'.format(str(title).replace('"', "'")))
    lines.append(f"LUT_3D_SIZE {size}")
    body = "\n".join(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in values)
    text = "\n".join(lines) + "\n" + body + "\n"
    if path is None:
        return text
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return Path(path)
