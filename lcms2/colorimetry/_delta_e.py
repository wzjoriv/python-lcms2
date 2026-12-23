"""
CIELAB color differences.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .. import _lcms2
from .._names import unknown_name
from .._parallel import parallel_worthwhile, run_chunks
from ._core import _triple

__all__ = ["delta_e"]

_DE_METHODS = {"76": 0, "94": 1, "2000": 2, "cmc": 3, "bfd": 4}
_DE_PARAMS = {2: ("Kl", "Kc", "Kh"), 3: ("l", "c")}
_DE_DEFAULTS = {2: (1.0, 1.0, 1.0), 3: (2.0, 1.0)}


def delta_e(
    lab1: ArrayLike, lab2: ArrayLike, method: str = "2000", **params: float
) -> np.ndarray | np.float64:
    """Color difference between CIELAB colors.

    Parameters
    ----------
    lab1, lab2 : array_like
        Lab values of shape ``(..., 3)``; the two operands broadcast against each other.
    method : {"2000", "76", "94", "cmc", "bfd"}, optional
        CIEDE2000, CIE76 (Euclidean), CIE94, CMC l:c or BFD. A leading "de" or
        "cie" is accepted ("de2000"). Defaults to ``"2000"``.
    **params
        ``Kl``, ``Kc``, ``Kh`` (all default 1) for ``"2000"``; ``l`` (2) and ``c`` (1) for
        ``"cmc"``.

    Returns
    -------
    numpy.ndarray or numpy.float64
        Differences with the broadcast shape minus the last axis; a ``numpy.float64`` scalar
        for one pair.

    Raises
    ------
    UnknownNameError
        For an unknown method, suggesting close ones (a subclass of ``ValueError``).
    ValueError
        For an array whose last axis is not 3.
    TypeError
        For a parameter the chosen method does not take.

    See Also
    --------
    lcms2.colorimetry.xyz_to_lab : Get Lab values from XYZ.

    Examples
    --------
    >>> from lcms2.colorimetry import delta_e
    >>> round(float(delta_e([50, 2.6772, -79.7751], [50, 0, -82.7485])), 4)
    2.0425
    >>> float(delta_e([50, 0, 0], [53, 4, 0], method="76"))
    5.0
    """
    key = str(method).lower().removeprefix("cie").removeprefix("de").strip()
    if key not in _DE_METHODS:
        raise unknown_name("delta E method", method, sorted(_DE_METHODS))
    code = _DE_METHODS[key]
    names = _DE_PARAMS.get(code, ())
    extra = set(params) - set(names)
    if extra:
        accepted = f"accepts {', '.join(names)}" if names else "takes no parameters"
        raise TypeError(f"delta E method {key!r} {accepted}; got {', '.join(sorted(extra))}")
    values = [params.get(n, d) for n, d in zip(names, _DE_DEFAULTS.get(code, ()), strict=False)]
    a, b = np.broadcast_arrays(_triple(lab1, "lab1"), _triple(lab2, "lab2"))
    a, b = np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)
    params_f = [float(v) for v in values]
    n = a.size // 3
    if not parallel_worthwhile(n):
        out = _lcms2.delta_e(a, b, code, *params_f)
        return out[()] if out.ndim == 0 else out
    flat_a, flat_b = a.reshape(n, 3), b.reshape(n, 3)
    out = np.empty(n)

    def work(start: int, stop: int) -> None:
        out[start:stop] = _lcms2.delta_e(flat_a[start:stop], flat_b[start:stop], code, *params_f)

    run_chunks(n, work)
    return out.reshape(a.shape[:-1])
