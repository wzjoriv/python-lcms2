"""
sRGB (IEC 61966-2-1).
"""

from __future__ import annotations

import numpy as np

from ..colorimetry import D50, D65, adaptation_matrix
from ._rgb import RGBSpace

D65_TO_D50 = adaptation_matrix(D65, D50)

_GAMMA = 2.4
_SCALE = 1.055
_OFFSET = 0.055
_LINEAR_SLOPE = 12.92
_DECODE_KNEE = 0.04045
_ENCODE_KNEE = 0.0031308

SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)


def d65_white_matrix(rgb_to_xyz_d65: np.ndarray) -> np.ndarray:
    """Scale the rows of an RGB-to-XYZ (D65) matrix so RGB white maps to `D65`.

    Published matrices are rounded and some assume a slightly different D65,
    which would leave white off the D65 point (and so off D50 after adaptation).
    """
    return rgb_to_xyz_d65 * (D65 / (rgb_to_xyz_d65 @ np.ones(3)))[:, None]


def srgb_decode(v: np.ndarray) -> np.ndarray:
    """Apply the sRGB transfer function from device values to linear light.

    Negative values mirror the curve (``-decode(-v)``), as in CSS Color 4, so
    out-of-gamut colours keep their hue and round-trip through `srgb_encode`.

    Parameters
    ----------
    v : ndarray
        Device values, 0..1 in gamut; values outside that range are extended.

    Returns
    -------
    ndarray
        The transformed values, same shape as `v`.

    See Also
    --------
    srgb_encode : The inverse.

    Examples
    --------
    >>> import numpy as np
    >>> from lcms2.spaces._srgb import srgb_decode
    >>> srgb_decode(np.array([-0.5, 0.5, 1.0])).round(4).tolist()
    [-0.214, 0.214, 1.0]
    """
    a = np.abs(v)
    if not isinstance(v, np.ndarray) or v.ndim == 0:
        return np.copysign(
            np.where(a <= _DECODE_KNEE, a / _LINEAR_SLOPE, np.power((a + _OFFSET) / _SCALE, _GAMMA)), v
        )
    out = a + _OFFSET
    out /= _SCALE
    np.power(out, _GAMMA, out=out)
    np.divide(a, _LINEAR_SLOPE, out=out, where=a <= _DECODE_KNEE)
    return np.copysign(out, v, out=out)


def srgb_encode(v: np.ndarray) -> np.ndarray:
    """Apply the inverse sRGB transfer function from linear light to device values.

    Negative values mirror the curve (``-encode(-v)``), as in CSS Color 4.

    Parameters
    ----------
    v : ndarray
        Linear-light values, 0..1 in gamut; values outside that range are extended.

    Returns
    -------
    ndarray
        The transformed values, same shape as `v`.

    See Also
    --------
    srgb_decode : The inverse.

    Examples
    --------
    >>> import numpy as np
    >>> from lcms2.spaces._srgb import srgb_encode
    >>> srgb_encode(np.array([-0.5, 0.5, 1.0])).round(4).tolist()
    [-0.7354, 0.7354, 1.0]
    """
    a = np.abs(v)
    if not isinstance(v, np.ndarray) or v.ndim == 0:
        return np.copysign(
            np.where(a <= _ENCODE_KNEE, a * _LINEAR_SLOPE, _SCALE * np.power(a, 1.0 / _GAMMA) - _OFFSET), v
        )
    out = np.power(a, 1.0 / _GAMMA)
    out *= _SCALE
    out -= _OFFSET
    np.multiply(a, _LINEAR_SLOPE, out=out, where=a <= _ENCODE_KNEE)
    return np.copysign(out, v, out=out)


class SRGBSpace(RGBSpace):
    """sRGB: IEC 61966-2-1 primaries and transfer function, D65 adapted to D50.

    Parameters
    ----------
    **kwargs
        Passed to `ColorSpace`.

    Examples
    --------
    >>> from lcms2.spaces import srgb, xyz_d50
    >>> srgb.transform([1.0, 0.0, 0.0], xyz_d50).round(2).tolist()
    [0.44, 0.22, 0.01]
    """

    name = "srgb"
    matrix = D65_TO_D50 @ SRGB_TO_XYZ_D65
    decode = staticmethod(srgb_decode)
    encode = staticmethod(srgb_encode)


srgb = SRGBSpace()

__all__ = ["SRGBSpace", "d65_white_matrix", "srgb", "srgb_decode", "srgb_encode"]
