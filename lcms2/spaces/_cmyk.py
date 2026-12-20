"""
Formula CMYK over sRGB.
"""

from __future__ import annotations

import numpy as np

from .._constants import INK_PERCENT
from ..colorimetry import as_float_array
from ._base import ColorSpace
from ._srgb import srgb


class CMYKSpace(ColorSpace):
    """Formula CMYK over sRGB, with ink in percent (0..100) as in Photoshop and Little CMS.

    Derived from the complement of sRGB with ``K = min(C, M, Y)``; not an ink model.

    Parameters
    ----------
    **kwargs
        Passed to `ColorSpace`.

    Examples
    --------
    >>> from lcms2.spaces import srgb, cmyk
    >>> srgb.transform([1.0, 0.0, 0.0], cmyk).round(2).tolist()
    [0.0, 100.0, 100.0, 0.0]
    """

    name = "cmyk"
    n_channels = 4
    icc_colour_space_signature = b"CMYK"
    device_domain = [(0.0, INK_PERCENT)] * 4

    def to_xyz(self, cmyk: np.ndarray) -> np.ndarray:
        cmyk = as_float_array(cmyk) / INK_PERCENT
        k = 1.0 - cmyk[..., 3]
        rgb = np.stack([(1.0 - cmyk[..., i]) * k for i in range(3)], axis=-1)
        return srgb.to_xyz(rgb)

    def from_xyz(self, xyz: np.ndarray) -> np.ndarray:
        cmy = 1.0 - srgb.from_xyz(xyz)
        k = np.minimum(np.minimum(cmy[..., 0], cmy[..., 1]), cmy[..., 2])
        ink = k < 1.0 - 1e-12
        denom = np.where(ink, 1.0 - k, 1.0)
        c, m, y = (np.where(ink, (cmy[..., i] - k) / denom, 0.0) for i in range(3))
        return np.stack([c, m, y, k], axis=-1) * INK_PERCENT


cmyk = CMYKSpace()

__all__ = ["CMYKSpace", "cmyk"]
