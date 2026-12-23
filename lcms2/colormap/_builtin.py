"""
A small set of named colormaps made by this package's own generators.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from .._deprecation import warn_deprecated
from .._names import normalize_name, unknown_name

#: 12 categories picked so that every pair stays at least 11 dE2000 apart for normal vision and under
#: deuteranopia, protanopia and tritanopia; the first four are at least 15.8 apart.
_MOSAIC = (
    "#98a20e", "#2af0d5", "#6d66e0", "#28b093", "#e9d401", "#aae496",
    "#958cde", "#f8b6fe", "#a15e9c", "#2e8f5b", "#f896ac", "#c25335",
)  # fmt: skip

_SPECS: dict[str, Callable[[Any], Any]] = {
    "glacier": lambda c: c.sequential(250, name="glacier"),
    "ember": lambda c: c.sequential(35, 70, lightness=(0.14, 0.97), chroma=0.15, name="ember"),
    "meadow": lambda c: c.sequential(165, 110, chroma=0.13, name="meadow"),
    "orchid": lambda c: c.sequential(330, name="orchid"),
    "lagoon": lambda c: c.sequential(260, 170, chroma=0.12, name="lagoon"),
    "sunrise": lambda c: c.sequential(300, 80, lightness=(0.2, 0.95), chroma=0.15, name="sunrise"),
    "polar": lambda c: c.diverging(250, 40, name="polar"),
    "verdant": lambda c: c.diverging(160, 330, name="verdant"),
    "halo": lambda c: c.cyclic(30, name="halo"),
    "parade": lambda c: c.qualitative(8, name="parade"),
    "graphite": lambda c: c.sequential(0, chroma=0.0, name="graphite"),
    "mosaic": lambda c: c.from_colors(_MOSAIC, n=len(_MOSAIC), name="mosaic"),
}


def names() -> list[str]:
    """Sorted names of the built-in colormaps.

    Returns
    -------
    list of str
        The names accepted by `get`, without the ``_r`` variants.

    See Also
    --------
    lcms2.colormap.get : Build one by name.

    Examples
    --------
    >>> from lcms2.colormap import names
    >>> "glacier" in names()
    True
    """
    return sorted(_SPECS)


def build(name: str, cls: Any) -> Any:
    """The built-in colormap `name` as an instance of `cls` (a ``_r`` suffix reverses it)."""
    key = normalize_name(name)
    match = re.fullmatch(r"(.+?)[\s_-]*r", name.strip().lower())
    reverse = key not in _SPECS and match is not None and normalize_name(match.group(1)) in _SPECS
    base = normalize_name(match.group(1)) if reverse else key
    if base not in _SPECS:
        raise unknown_name("colormap", name, names(), "Colormap.names()")
    cm = _SPECS[base](cls)
    return cm.reversed() if reverse else cm


def get(name: str, cls: type | None = None) -> Any:
    """Build the named colormap (a ``_r`` suffix reverses it); the same as `Colormap.get`.

    Parameters
    ----------
    name : str
        Built-in name, optionally ending in ``_r``. Case, spaces, ``-`` and ``_`` are ignored.
    cls : type, optional
        Deprecated: call ``Subclass.get(name)`` instead. Removed in 1.0.

    Returns
    -------
    Colormap
        The named colormap.

    Raises
    ------
    UnknownNameError
        For an unknown name (a :class:`KeyError`); the message suggests close matches.

    See Also
    --------
    lcms2.colormap.names : The built-in names.

    Examples
    --------
    >>> from lcms2.colormap import get
    >>> get("glacier").name
    'glacier'
    """
    if cls is not None:
        warn_deprecated("lcms2.colormap.get(name, cls)", "cls.get(name)")
        return build(name, cls)
    from ._colormap import Colormap

    return build(name, Colormap)


def list() -> list[str]:  # noqa: A001
    """Deprecated alias of `names`; removed in 1.0.

    Returns
    -------
    list of str
        The built-in names.
    """
    warn_deprecated("lcms2.colormap.list()", "lcms2.colormap.names()")
    return names()
