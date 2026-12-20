"""
The dict-like header properties of a CGATS table.
"""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from typing import TYPE_CHECKING

from .. import _lcms2

if TYPE_CHECKING:
    from ._core import CGATS

__all__ = ["Properties"]


class Properties(MutableMapping):
    """Dict-like view of the header properties of the current table."""

    def __init__(self, owner: CGATS):
        self._owner = owner

    def __getitem__(self, key: str) -> str:
        h = self._owner._sel()
        value = _lcms2.it8_get_property(h, str(key))
        if value is None:
            raise KeyError(key)
        return value

    def __setitem__(self, key: str, value: str | float) -> None:
        h = self._owner._sel()
        if isinstance(value, bool):
            value = int(value)
        quoted = isinstance(value, str)
        text = value if quoted else repr(float(value)) if isinstance(value, float) else str(value)
        _lcms2.it8_set_property(h, str(key), text, quoted)

    def __delitem__(self, key: str) -> None:
        raise TypeError("CGATS properties cannot be removed; build a new CGATS without the property")

    def __iter__(self) -> Iterator[str]:
        return iter(_lcms2.it8_properties(self._owner._sel()))

    def __len__(self) -> int:
        return len(_lcms2.it8_properties(self._owner._sel()))

    def __repr__(self) -> str:
        return repr(dict(self))
