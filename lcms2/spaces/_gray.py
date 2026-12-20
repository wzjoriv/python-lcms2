"""
Gamma-encoded grayscale.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._deprecation import renamed_keywords
from .._white_points import white_xyz
from ..colorimetry import D50, as_float_array
from ._base import ColorSpace


class GraySpace(ColorSpace):
    """Grayscale with luminance ``Y = g ** gamma`` along a white point.

    Parameters
    ----------
    gamma : float, optional
        Exponent from device value to luminance. Defaults to 2.2.
    white_point : str or array_like, shape (3,), optional
        White of device value 1: an illuminant name (``"D65"``) or XYZ. Defaults to D50. Stored
        as the ``white`` attribute.
    **kwargs
        Passed to `ColorSpace`.

    Raises
    ------
    ValueError
        If `gamma` is not positive and finite, or `white_point` does not have shape ``(3,)``.

    Examples
    --------
    >>> from lcms2.spaces import GraySpace
    >>> GraySpace(gamma=2.0).to_xyz([0.5]).round(4).tolist()
    [0.241, 0.25, 0.2062]
    """

    name = "gray"
    n_channels = 1

    @renamed_keywords("GraySpace", white="white_point")
    def __init__(self, gamma: float = 2.2, white_point: Any = None, **kwargs: Any) -> None:
        """Create the space.

        Parameters
        ----------
        gamma : float, optional
            Exponent from device value to luminance. Defaults to 2.2.
        white_point : str or array_like, shape (3,), optional
            White of device value 1: an illuminant name (``"D65"``) or XYZ. Defaults to D50.
        **kwargs
            Passed to `ColorSpace`.

        Raises
        ------
        ValueError
            If `gamma` is not positive and finite, or `white_point` does not have shape ``(3,)``.

        Examples
        --------
        >>> from lcms2.spaces import GraySpace
        >>> GraySpace(gamma=1.0).from_xyz([0.4, 0.5, 0.4]).tolist()
        [0.5]
        """
        if not (isinstance(gamma, (int, float, np.number)) and np.isfinite(gamma) and gamma > 0):
            raise ValueError(f"gamma must be a positive number, got {gamma!r}")
        self.gamma = float(gamma)
        if isinstance(white_point, str):
            white_point = white_xyz(white_point)
        self.white = np.array(D50 if white_point is None else white_point, dtype=np.float64)
        if self.white.shape != (3,):
            raise ValueError(f"white_point must have shape (3,), got {self.white.shape}")
        super().__init__(**kwargs)

    def to_xyz(self, gray: np.ndarray) -> np.ndarray:
        gray = as_float_array(gray)
        with np.errstate(invalid="ignore"):
            y = np.power(gray[..., 0], self.gamma)
        return y[..., None] * self.white

    def from_xyz(self, xyz: np.ndarray) -> np.ndarray:
        xyz = as_float_array(xyz)
        with np.errstate(invalid="ignore"):
            return np.power(xyz[..., 1:2] / self.white[1], 1.0 / self.gamma)


gray = GraySpace()

__all__ = ["GraySpace", "gray"]
