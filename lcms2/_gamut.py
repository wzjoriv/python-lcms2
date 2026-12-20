"""
Gamut boundary descriptors: which Lab colours a device can reproduce.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import _lcms2

__all__ = ["Gamut"]


class Gamut:
    """The gamut of a set of Lab colours, as a LittleCMS gamut boundary descriptor.

    The descriptor divides Lab space around ``L* = 50, a* = b* = 0`` into 16 x 16 sectors of
    direction and keeps the farthest colour in each, so :meth:`contains` is a fast, approximate
    test (colours within a few delta E of the boundary can go either way). For the exact answer
    for a printer, use a proofing transform with ``gamut_check=True``. Build one from a profile
    with :meth:`lcms2.Profile.gamut`.

    Parameters
    ----------
    lab : array_like
        Lab colours, shaped ``(..., 3)``, whose outer surface is the gamut. Non-finite rows are
        ignored.

    Raises
    ------
    ValueError
        If ``lab`` does not have a last axis of 3 or holds no colour.
    CMSError
        If LittleCMS cannot compute the boundary.

    See Also
    --------
    Profile.gamut : The gamut of a device profile.

    Examples
    --------
    >>> import numpy as np, lcms2
    >>> rgb = np.random.default_rng(0).random((20000, 3))
    >>> g = lcms2.Gamut(lcms2.convert(rgb, "sRGB", "Lab"))
    >>> g.contains([[50, 0, 0], [50, 120, 0]]).tolist()
    [True, False]
    """

    __slots__ = ("_handle", "size")

    def __init__(self, lab: ArrayLike) -> None:
        arr = np.asarray(lab, dtype=np.float64)
        self._handle = _lcms2.gamut_new(arr)
        #: Number of colours the gamut was built from.
        self.size: int = arr.size // 3

    def contains(self, lab: ArrayLike) -> np.ndarray:
        """Which Lab colours are inside the gamut.

        Parameters
        ----------
        lab : array_like
            Lab colours, shaped ``(..., 3)``. NaN rows are outside.

        Returns
        -------
        numpy.ndarray or numpy.bool
            Boolean array shaped ``lab.shape[:-1]``; a NumPy scalar for a single colour.

        Raises
        ------
        ValueError
            If the last axis is not 3.

        See Also
        --------
        Transform : ``gamut_check=True`` marks out-of-gamut colours exactly when proofing.

        Examples
        --------
        >>> import lcms2
        >>> g = lcms2.Profile("sRGB").gamut()
        >>> bool(g.contains([60, 20, 20]))
        True
        """
        out = _lcms2.gamut_contains(self._handle, np.asarray(lab, dtype=np.float64))
        return out[()] if out.ndim == 0 else out

    def __contains__(self, lab: Any) -> bool:
        """``[L, a, b] in gamut`` for a single colour."""
        arr = np.asarray(lab, dtype=np.float64)
        if arr.shape != (3,):
            raise ValueError(
                f"'in' tests one Lab colour of shape (3,); use contains() for arrays, got {arr.shape}"
            )
        return bool(self.contains(arr))

    def __repr__(self) -> str:
        return f"<Gamut of {self.size} Lab colours>"
