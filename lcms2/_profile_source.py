"""
Open the sources :class:`lcms2.Profile` accepts: names, paths, bytes, profiles and colour spaces.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from . import _lcms2
from ._builtins import builtin_names, lookup_builtin, resolve_white_point
from ._errors import UnknownProfileError
from ._names import unknown_name

if TYPE_CHECKING:
    from ._profile import Profile

__all__ = ["open_source"]


def open_source(
    profile_cls: type[Profile], source: Any, white_point: Any, degrees: int, temperature: float | None
) -> tuple[Any, bytes | None]:
    """``(capsule, source bytes)`` for any source :class:`lcms2.Profile` accepts."""
    if (white_point is not None or temperature is not None) and not (
        isinstance(source, str) and lookup_builtin(source) in ("Lab", "Lab v2")
    ):
        raise ValueError(
            "white_point/temperature only apply to Profile('Lab'); use Profile.rgb/gray otherwise"
        )
    if source is None:
        return _lcms2.profile_create_null(), None
    if isinstance(source, profile_cls):
        data = source.to_bytes()
        return _lcms2.profile_open(data), source._source_bytes
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        return _lcms2.profile_open(data), data
    if isinstance(source, str):
        name = lookup_builtin(source)
        if name in ("Lab", "Lab v2"):
            wp = resolve_white_point(white_point, degrees, temperature)
            return _lcms2.profile_create_lab(4 if name == "Lab" else 2, wp), None
        if name is not None:
            source = profile_cls.get(name)
        elif os.path.isfile(source):
            source = profile_cls.load(source)
        else:
            raise unknown_name(
                "built-in profile or file",
                source,
                builtin_names(),
                "Profile.names()",
                UnknownProfileError,
            )
        return source._handle, source._source_bytes
    if isinstance(source, os.PathLike):
        source = profile_cls.load(source)
        return source._handle, source._source_bytes
    if hasattr(source, "to_icc_profile"):
        source = profile_cls.from_space(source)
        return source._handle, source._source_bytes
    raise TypeError(
        f"cannot make a Profile from {type(source).__name__}; pass a built-in name, a path, bytes or a ColorSpace"
    )
