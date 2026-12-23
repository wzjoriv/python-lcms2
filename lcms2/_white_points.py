"""
White point resolution shared by every function that takes a white point.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._data import WHITE_POINTS
from ._names import unknown_name

__all__ = ["illuminant_xyY", "white_xyz"]


def illuminant_xyY(name: str, degrees: int = 2) -> tuple[float, float, float]:
    """xyY of a named illuminant in :data:`lcms2.WHITE_POINTS` (case-insensitive).

    Raises
    ------
    UnknownNameError
        For an unknown illuminant, suggesting close names (a subclass of ``ValueError``).
    ValueError
        For an observer other than 2 or 10.
    """
    if degrees not in WHITE_POINTS:
        raise ValueError(f"degrees must be 2 or 10, got {degrees!r}")
    table = WHITE_POINTS[degrees]
    key = {k.upper(): k for k in table}.get(name.strip().upper())
    if key is None:
        raise unknown_name("illuminant", name, table, f"lcms2.WHITE_POINTS[{degrees}]")
    return tuple(table[key]["xyY"])  # type: ignore[return-value]


def white_xyz(white_point: ArrayLike | str | None, name: str = "white_point") -> np.ndarray:
    """XYZ of a white point given as an illuminant name or an XYZ array; None gives D50.

    ``"D50"`` and ``"D65"`` give :data:`D50` and :data:`D65` (the ICC and sRGB values), other names
    the 2° observer CIE chromaticity of :data:`lcms2.WHITE_POINTS` with ``Y = 1``.
    """
    from .colorimetry import D50, D65, as_float_array

    if white_point is None:
        return D50
    if isinstance(white_point, str):
        key = white_point.strip().upper()
        if key in ("D50", "D65"):
            return D50 if key == "D50" else D65
        x, y, big_y = illuminant_xyY(white_point)
        return np.array([x / y * big_y, big_y, (1.0 - x - y) / y * big_y])
    arr = as_float_array(white_point)
    if arr.ndim == 0 or arr.shape[-1] != 3:
        raise ValueError(
            f"{name} must be an illuminant name or XYZ with a last axis of length 3, got shape {arr.shape}"
        )
    return arr
