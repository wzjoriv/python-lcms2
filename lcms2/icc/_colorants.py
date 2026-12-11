"""
Colorant tables with their PCS values decoded.
"""

from __future__ import annotations

import numpy as np

from ._io.colorant_tags import decode_colorant_table
from ._pcs import decode_lab_pcs, decode_xyz_pcs

__all__ = ["read_colorant_table"]


def read_colorant_table(body: bytes, pcs: str, *, legacy: bool = False) -> list[tuple[str, np.ndarray]]:
    """The colorants of a ``clrt`` or ``clro`` tag body with their PCS values decoded.

    Parameters
    ----------
    body : bytes
        The tag body, for example from `lcms2.Profile.read_tag_raw`.
    pcs : str
        The profile connection space the values are encoded in: ``"Lab"`` or ``"XYZ"``.
    legacy : bool, optional
        Decode L*a*b* with the 16-bit encoding of ICC v2 profiles instead of v4's. Defaults to False.

    Returns
    -------
    list of tuple of (str, numpy.ndarray)
        ``(name, values)`` per colorant: L*a*b* or XYZ, shape ``(3,)``.

    Raises
    ------
    ICCParseError
        If the body is not a colorantTableType.

    See Also
    --------
    lcms2.Profile.colorant_table : The same for a profile.

    Examples
    --------
    >>> from lcms2.icc import read_colorant_table
    >>> from lcms2.icc._io.colorant_tags import encode_colorant_table
    >>> read_colorant_table(encode_colorant_table([("Cyan", (65535, 32896, 32896))]), "Lab")[0][1].round(1)
    array([100.,   0.,   0.])
    """

    def decode(v: np.ndarray) -> np.ndarray:
        return decode_lab_pcs(v, legacy16=legacy) if pcs == "Lab" else decode_xyz_pcs(v)

    return [
        (name, decode(np.asarray(codes, dtype=np.float64) / 65535.0))
        for name, codes in decode_colorant_table(body)
    ]
