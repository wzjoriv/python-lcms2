"""
Header colour space signature, text tags and the ``clrt`` colorant table of written profiles.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..._channels import default_channel_names
from ..._constants import U16_MAX
from ..._errors import ICCWriteError
from ...colorimetry import xyz_to_lab
from .._io import colorant_tags
from .._io import tagtypes as tt
from .._io.constants import CS_GRAY, CS_LAB, CS_RGB
from .._pcs import encode_lab_pcs, encode_xyz_pcs
from .context import Context

if TYPE_CHECKING:
    from ...spaces import ColorSpace

__all__ = ["colour_space_signature", "text_tags", "write_colorant_table"]


def colour_space_signature(colorspace: ColorSpace) -> bytes:
    """The header data colour space of `colorspace`: its own signature, else by channel count."""
    explicit = colorspace.icc_colour_space_signature
    if explicit is not None:
        return explicit
    n = colorspace.n_channels
    if n == 3:
        return CS_RGB
    if n == 1:
        return CS_GRAY
    if n <= 15:
        return f"{n:X}CLR".encode("ascii")
    raise ICCWriteError(f"ICC supports at most 15 device channels, got {n}")


def write_colorant_table(colorspace: ColorSpace, ctx: Context, tags: dict, notes: list) -> None:
    """Store custom channel names of an ``nCLR`` space in a ``clrt`` tag, each colorant at its PCS value."""
    signature = colour_space_signature(colorspace)
    n = colorspace.n_channels
    names = tuple(colorspace.channel_names)
    if not signature.endswith(b"CLR") or names == default_channel_names(signature, n):
        return
    lo, hi = np.asarray(ctx.domain, dtype=np.float64).T
    full = np.where(np.eye(n, dtype=bool), hi, lo)
    xyz = np.nan_to_num(colorspace.to_xyz(full))
    pcs = encode_lab_pcs(xyz_to_lab(xyz), ctx.major == 2) if ctx.pcs == CS_LAB else encode_xyz_pcs(xyz)
    codes = np.rint(pcs * U16_MAX).astype(int)
    try:
        tags[b"clrt"] = colorant_tags.encode_colorant_table(zip(names, codes.tolist(), strict=True))
    except ValueError as e:
        notes.append(f"channel_names not stored in a 'clrt' tag: {e}")
        return
    notes.append(f"channel_names {list(names)} stored in a 'clrt' tag")


def text_tags(description: str, copyright: str, version_major: int) -> dict:
    """``desc`` and ``cprt`` tags in the text type of the ICC major version."""
    if version_major == 2:
        return {b"desc": tt.encode_desc_v2(description), b"cprt": tt.encode_text(copyright)}
    return {
        b"desc": tt.encode_mluc({("en", "US"): description}),
        b"cprt": tt.encode_mluc({("en", "US"): copyright}),
    }
