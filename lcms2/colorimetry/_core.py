"""
Reference whites and argument checking shared by the colorimetry modules.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["D50", "D50_xyY", "D65", "D65_xyY", "as_float_array"]


def as_float_array(x: ArrayLike) -> np.ndarray:
    """`x` as a float64 array, with traced placeholders passed through unchanged.

    Use it instead of ``np.asarray(x, dtype=np.float64)`` in ``to_xyz``/``from_xyz`` helpers so
    that ICC authoring can trace them into an exact profile.

    Parameters
    ----------
    x : array_like
        Values to convert.

    Returns
    -------
    ndarray
        `x` as float64, or `x` itself when it is a placeholder being traced.

    Examples
    --------
    >>> as_float_array([1, 2]).dtype
    dtype('float64')
    """
    if getattr(type(x), "_lcms2_traced", False):
        return x
    return np.asarray(x, dtype=np.float64)


def _const(values: ArrayLike) -> np.ndarray:
    arr = np.array(values, dtype=np.float64)
    arr.flags.writeable = False
    return arr


# ICC PCS and sRGB specification values, not the CIE tables of WHITE_POINTS (those differ by ~1e-4).
#: ICC D50 illuminant as XYZ with ``Y = 1``.
D50 = _const([0.9642, 1.0, 0.8249])
#: D65 illuminant as XYZ with ``Y = 1``.
D65 = _const([0.95047, 1.0, 1.08883])
#: D50 as xyY.
D50_xyY = _const([0.3457, 0.3585, 1.0])
#: D65 as xyY.
D65_xyY = _const([0.3127, 0.3290, 1.0])


def _triple(x: ArrayLike, name: str) -> np.ndarray:
    """Float64 array with a last axis of length 3, with a helpful error otherwise."""
    arr = as_float_array(x)
    if arr.ndim == 0 or arr.shape[-1] != 3:
        raise ValueError(f"{name} must have a last axis of length 3 (shape (..., 3)), got shape {arr.shape}")
    return arr
