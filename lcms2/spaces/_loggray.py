"""
Logarithmic grayscale.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._deprecation import renamed_keywords
from .._white_points import white_xyz
from ..colorimetry import D50, as_float_array
from ._base import ColorSpace


class LogGraySpace(ColorSpace):
    """Grayscale with luminance ``Y = black * (1 / black) ** g`` along a white point.

    Parameters
    ----------
    black : float, optional
        Luminance of device value 0. Defaults to 0.001.
    white_point : str or array_like, shape (3,), optional
        White of device value 1: an illuminant name (``"D65"``) or XYZ. Defaults to D50. Stored
        as the ``white`` attribute.
    **kwargs
        Passed to `ColorSpace`.

    Raises
    ------
    ValueError
        If `black` is not in ``(0, 1)`` or `white_point` does not have shape ``(3,)``.

    Examples
    --------
    >>> from lcms2.spaces import LogGraySpace
    >>> LogGraySpace(black=0.01).to_xyz([0.5]).round(4).tolist()
    [0.0964, 0.1, 0.0825]
    """

    name = "loggray"
    n_channels = 1

    @renamed_keywords("LogGraySpace", white="white_point")
    def __init__(self, black: float = 0.001, white_point: Any = None, **kwargs: Any) -> None:
        """Create the space.

        Parameters
        ----------
        black : float, optional
            Luminance of device value 0. Defaults to 0.001.
        white_point : str or array_like, shape (3,), optional
            White of device value 1: an illuminant name (``"D65"``) or XYZ. Defaults to D50.
        **kwargs
            Passed to `ColorSpace`.

        Raises
        ------
        ValueError
            If `black` is not in ``(0, 1)`` or `white_point` does not have shape ``(3,)``.

        Examples
        --------
        >>> from lcms2.spaces import LogGraySpace
        >>> LogGraySpace(black=0.01).black
        0.01
        """
        if not (isinstance(black, (int, float, np.number)) and 0.0 < black < 1.0):
            raise ValueError(f"black must be a number in (0, 1), got {black!r}")
        self.black = float(black)
        if isinstance(white_point, str):
            white_point = white_xyz(white_point)
        self.white = np.array(D50 if white_point is None else white_point, dtype=np.float64)
        if self.white.shape != (3,):
            raise ValueError(f"white_point must have shape (3,), got {self.white.shape}")
        super().__init__(**kwargs)

    def to_xyz(self, gray: np.ndarray) -> np.ndarray:
        gray = as_float_array(gray)
        y = self.black * np.power(1.0 / self.black, gray[..., 0])
        return y[..., None] * self.white

    def from_xyz(self, xyz: np.ndarray) -> np.ndarray:
        xyz = as_float_array(xyz)
        y = xyz[..., 1:2] / self.white[1]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log(y / self.black) / np.log(1.0 / self.black)


loggray = LogGraySpace()

__all__ = ["LogGraySpace", "loggray"]
