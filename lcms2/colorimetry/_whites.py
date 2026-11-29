"""
White points and correlated color temperature.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .. import _lcms2
from ._convert import xyz_to_xyy
from ._core import _triple

__all__ = ["temperature_from_white_point", "white_point_from_temperature"]


def white_point_from_temperature(kelvin: ArrayLike) -> np.ndarray:
    """Chromaticity of the CIE daylight illuminant at a correlated color temperature.

    Parameters
    ----------
    kelvin : float or array_like
        Temperature in kelvin, 4000 to 25000.

    Returns
    -------
    numpy.ndarray
        xyY with ``Y = 1``; shape ``(3,)`` for a scalar, ``(..., 3)`` for an array.

    Raises
    ------
    ValueError
        If a temperature is outside 4000-25000 K.

    See Also
    --------
    temperature_from_white_point : The inverse.

    Examples
    --------
    >>> from lcms2.colorimetry import white_point_from_temperature
    >>> white_point_from_temperature(6504).round(3).tolist()
    [0.313, 0.329, 1.0]
    """
    return _lcms2.white_from_temp(np.asarray(kelvin, dtype=np.float64))


def temperature_from_white_point(xyy: ArrayLike, *, space: str = "xyY") -> np.ndarray:
    """Correlated color temperature of a white point.

    Parameters
    ----------
    xyy : array_like
        The white point: xyY of shape ``(..., 3)`` or ``(x, y)`` of shape ``(..., 2)``, or XYZ of shape
        ``(..., 3)`` with ``space="XYZ"``.
    space : {"xyY", "XYZ"}, optional
        How ``xyy`` is given. Defaults to "xyY".

    Returns
    -------
    numpy.ndarray
        Temperature in kelvin (a scalar for a single white point).

    Raises
    ------
    ValueError
        If ``space`` is not "xyY" or "XYZ".

    See Also
    --------
    white_point_from_temperature : The inverse.

    Examples
    --------
    >>> from lcms2.colorimetry import D65_xyY, temperature_from_white_point
    >>> round(float(temperature_from_white_point(D65_xyY)))
    6504
    >>> from lcms2.colorimetry import D65
    >>> round(float(temperature_from_white_point(D65, space="XYZ")))
    6502
    """
    if space.upper() == "XYZ":
        xyy = xyz_to_xyy(xyy)
    elif space.lower() != "xyy":
        raise ValueError(f'space must be "xyY" or "XYZ", got {space!r}')
    arr = np.asarray(xyy, dtype=np.float64)
    if arr.ndim >= 1 and arr.shape[-1] == 2:
        arr = np.concatenate([arr, np.ones(arr.shape[:-1] + (1,))], axis=-1)
    out = _lcms2.temp_from_white(_triple(arr, "xyy"))
    return out[()] if out.ndim == 0 else out
