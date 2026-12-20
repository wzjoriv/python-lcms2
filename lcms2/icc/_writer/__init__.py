"""
Serialize a ColorSpace into ICC profile bytes.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..._constants import DEFAULT_COPYRIGHT, DEFAULT_RENDERING_INTENT
from ..._deprecation import stacklevel_past_wrappers
from ..._device_range import INK_SIGNATURES, is_unit_domain, pack_circular_channels, pack_device_domain
from ..._errors import ICCWriteError, ICCWriteWarning
from ...colorimetry import D50
from .._io import tagtypes as tt
from .._io.constants import CLASS_COLORSPACE, CLASS_DISPLAY, CLASS_INPUT
from .._io.profile import ICCProfile
from .clut import write_clut
from .context import Context
from .medium import PerceptualMedium
from .result import ICCWriteResult
from .tables import clip_reason, write_tables
from .tags import colour_space_signature, text_tags, write_colorant_table
from .verify import measure_sampled

if TYPE_CHECKING:
    from ...spaces import ColorSpace

__all__ = ["write_icc_bytes"]

# LittleCMS scales floats of these data colour spaces; crsD makes readers pass plain [0, 1] values.
_SCALED_FLOAT_SPACES = INK_SIGNATURES | {b"XYZ ", b"Lab "}


def write_icc_bytes(
    colorspace: ColorSpace,
    *,
    version: Sequence[int] = (4, 4, 0),
    rendering_intent: int = DEFAULT_RENDERING_INTENT,
    grid_size: int | None = None,
    description: str | None = None,
    copyright: str = DEFAULT_COPYRIGHT,
    force_clut: bool = False,
    strict: bool = False,
) -> ICCWriteResult:
    """Serialize a ColorSpace into ICC profile bytes.

    Parameters
    ----------
    colorspace : ColorSpace
        The space to write.
    version : tuple of int, optional
        ``(major, minor, bugfix)``. Defaults to ``(4, 4, 0)``.
    rendering_intent : int, optional
        Header rendering intent. Defaults to 1.
    grid_size : int, optional
        CLUT grid points per axis for a sampled fallback. Defaults to a size chosen from the
        channel count, denser when the functions cannot be traced.
    description, copyright : str, optional
        Profile description and copyright text. Default to the class name and a generic notice.
    force_clut : bool, optional
        Always write sampled CLUTs. Defaults to False.
    strict : bool, optional
        Require an exact profile (traced, or found by probing the functions numerically and
        verified): raise `ICCWriteError`, naming the operation that could not be traced,
        instead of falling back to sampled CLUTs. Defaults to False.

    Returns
    -------
    ICCWriteResult
        The profile bytes, the representation written and notes. When the sampled fallback
        is used, `notes` says why (naming the untraceable operation) and `sampled_error`
        holds its measured error.

    Warns
    -----
    ICCWriteWarning
        When the functions cannot be traced and sampled tables are written instead.

    Raises
    ------
    ICCWriteError
        If the space cannot be written at all, or with ``strict=True`` when only a sampled
        fallback would be possible.

    See Also
    --------
    lcms2.spaces.ColorSpace.to_icc_profile : Method form, optionally writing a file.

    Examples
    --------
    >>> from lcms2.icc import write_icc_bytes
    >>> from lcms2.spaces import srgb
    >>> write_icc_bytes(srgb).method
    'exact_matrix_trc'
    """
    ctx = Context(colorspace, version[0], grid_size)
    description = description or f"{type(colorspace).__name__} (python-lcms2)"
    tags = text_tags(description, copyright, ctx.major)
    tags[b"wtpt"] = tt.encode_XYZType([tuple(D50)])
    notes: list[str] = []

    if ctx.one_way is not None:
        if strict:
            raise ICCWriteError(f"cannot write an exact profile: {ctx.one_way}")
        write_clut(ctx, tags, notes, a2b_only=True)
        notes.append(f"A2B0 only (an input profile): {ctx.one_way}")
        method = "clut_fallback"
    else:
        method = write_tables(ctx, tags, notes, force_clut, strict)

    if colour_space_signature(colorspace) in _SCALED_FLOAT_SPACES or not is_unit_domain(ctx.domain):
        tags[b"crsD"] = pack_device_domain(ctx.domain)
        notes.append(f"device_domain {ctx.domain} mapped onto [0, 1] and stored in a 'crsD' tag")
    circular = sorted(colorspace.circular_device_channels)
    if circular:
        tags[b"crsC"] = pack_circular_channels(circular)
        notes.append(f"circular device channel(s) {circular} stored in a 'crsC' tag")
    write_colorant_table(colorspace, ctx, tags, notes)

    def build() -> bytes:
        return ICCProfile.build_bytes(
            version=version,
            device_class=(
                CLASS_INPUT
                if ctx.one_way is not None
                else CLASS_DISPLAY
                if method in ("exact_matrix_trc", "exact_gray_trc")
                else CLASS_COLORSPACE
            ),
            data_colour_space=colour_space_signature(colorspace),
            pcs=ctx.pcs,
            rendering_intent=rendering_intent,
            pcs_illuminant=tuple(D50),
            tags=tags,
        )

    error = None
    if method == "clut_fallback":
        error = measure_sampled(ctx, build())
        notes.append(f"sampled tables reproduce the space to {error}")
        if ctx.trace_failures and not force_clut:
            warnings.warn(
                f"{colorspace.name!r} written as sampled lookup tables ({error}): "
                + "; ".join(ctx.trace_failures.values()),
                ICCWriteWarning,
                stacklevel=stacklevel_past_wrappers(3),
            )
    if method == "clipped_lut":
        notes.append(clip_reason(ctx))
        warnings.warn(
            f"{colorspace.name!r}: {clip_reason(ctx)}",
            ICCWriteWarning,
            stacklevel=stacklevel_past_wrappers(3),
        )
    if ctx.major == 4 and ctx.one_way is None and method not in ("exact_matrix_trc", "exact_gray_trc"):
        perceptual = Context(PerceptualMedium(colorspace), ctx.major, grid_size)
        ptags: dict = {}
        write_tables(perceptual, ptags, [], force_clut, False, dense=ctx.dense)
        tags[b"A2B1"], tags[b"B2A1"] = tags[b"A2B0"], tags[b"B2A0"]
        tags[b"A2B0"], tags[b"B2A0"] = ptags[b"A2B0"], ptags[b"B2A0"]
        notes.append(
            "colorimetric tables in A2B1/B2A1; perceptual A2B0/B2A0 put device black on the "
            "ICC v4 perceptual reference medium black"
        )
        for sig in (b"crsD", b"crsC", b"clrt"):
            if sig in tags:
                tags[sig] = tags.pop(sig)
    return ICCWriteResult(build(), method, tuple(notes), error)
