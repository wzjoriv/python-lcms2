"""
Type aliases for the values the public API accepts.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias, Union

from numpy.typing import ArrayLike

from ._constants import Flag, Intent

if TYPE_CHECKING:
    from ._profile import Profile
    from .spaces import ColorSpace

__all__ = ["ColorSpaceLike", "FlagLike", "IntentLike", "ProfileLike", "WhitePointLike"]

#: A rendering intent: an :class:`Intent`, its number or a name such as ``"perceptual"`` or ``"relative"``.
IntentLike: TypeAlias = Intent | int | str
#: Transform flags: a :class:`Flag`, an int or names such as ``"NOOPTIMIZE,BLACKPOINTCOMPENSATION"``.
FlagLike: TypeAlias = Flag | int | str
#: A white point: an illuminant name (``"D65"``) or numbers (XYZ or xyY, depending on the function).
WhitePointLike: TypeAlias = str | float | Sequence[float] | ArrayLike
#: Anything :class:`Profile` accepts: a profile, a built-in name, a path, ICC bytes or a colour space.
ProfileLike: TypeAlias = Union[
    "Profile", str, os.PathLike[str], bytes, bytearray, memoryview, "ColorSpace", None
]
#: A colour space: an object with ``to_xyz``/``from_xyz`` or a registered name.
ColorSpaceLike: TypeAlias = Union["ColorSpace", str]
