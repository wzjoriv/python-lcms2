"""
Profile coercion, ink scaling and device-domain helpers for :class:`lcms2.Transform`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _lcms2
from ._constants import INK_PERCENT, DeviceClass
from ._device_range import is_ink_signature, split_domain, unpack_device_domain
from ._profile import Profile

__all__ = [
    "as_profile",
    "device_domain",
    "is_ink",
    "output_side_is_pcs",
    "private_copy",
    "scale_ink_in",
    "scale_ink_out",
]


def device_domain(profile: Profile) -> tuple[np.ndarray, np.ndarray] | None:
    """``(lo, span)`` from a generated profile's ``crsD`` tag; such profiles take plain [0, 1] device values."""
    if not profile.has_tag("crsD"):
        return None
    return split_domain(unpack_device_domain(profile.read_tag_raw("crsD")))


def private_copy(profile: Profile) -> Profile:
    """A copy for Little CMS to read when building a transform would rewrite the profile's v2 Lab tables."""
    if profile.version >= 4 or str(profile.pcs) != "Lab":
        return profile
    return Profile._from_handle(_lcms2.profile_open(_lcms2.profile_to_bytes(profile._handle)))


def as_profile(obj: Any) -> Profile:
    """``obj`` itself if it is a Profile, else ``Profile(obj)`` (name, path, bytes, colour space)."""
    return obj if isinstance(obj, Profile) else Profile(obj)


def is_ink(obj: Any) -> bool:
    """True for ink profiles or colour spaces (CMY, CMYK, nCLR), whose float values are percentages."""
    if isinstance(obj, Profile):
        return is_ink_signature(str(obj.color_space))
    return is_ink_signature(getattr(obj, "icc_colour_space_signature", None) or b"")


def scale_ink_in(data: Any, ink: bool) -> Any:
    """Float ink values in 0..1 as the 0..100 percentages Little CMS expects; other data unchanged."""
    if ink and not isinstance(data, str):
        arr = np.asarray(data)
        if arr.dtype.kind == "f":
            return arr * np.asarray(INK_PERCENT, arr.dtype)
    return data


def scale_ink_out(result: np.ndarray, ink: bool) -> np.ndarray:
    """In place: float ink percentages back to 0..1."""
    if ink and result.dtype.kind == "f":
        result /= INK_PERCENT
    return result


def output_side_is_pcs(p: Profile) -> bool:
    """True when the last profile of a chain emits PCS values (device links and abstract profiles)."""
    return p.device_class in (DeviceClass.LINK, DeviceClass.ABSTRACT)
