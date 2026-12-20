"""
Choose and write the lookup or matrix tags of a profile, with a sampled fallback.
"""

from __future__ import annotations

from ..._errors import ICCWriteError
from .clut import write_clut
from .context import Context
from .lut import pcs_overflow, write_exact_lut
from .trc import write_gray_trc, write_matrix_trc
from .v5 import write_calc, write_mpet

__all__ = ["clip_reason", "fallback_reasons", "write_tables"]


def clip_reason(ctx: Context) -> str:
    """Why a ``clipped_lut`` profile loses part of the XYZ range."""
    return (
        f"to_xyz leaves the v2/v4 XYZ range 0..1.99997 for {pcs_overflow(ctx):.0%} of the device range, "
        "so the lookup tables clip it (version=5 holds any XYZ)"
    )


def fallback_reasons(ctx: Context, forced: bool) -> list:
    """Why no exact representation was written."""
    if forced:
        return ["force_clut=True"]
    if ctx.trace_failures:
        return list(ctx.trace_failures.values())
    if ctx.major == 5:
        return ["the functions trace, but no matrix/curve chain or calculator program reproduces them"]
    return [
        "the functions are not a per-channel curve and matrix chain, which is all a v2/v4 "
        "profile can hold exactly (version=5 adds calculator elements)"
    ]


def write_tables(
    ctx: Context, tags: dict, notes: list, force_clut: bool, strict: bool, dense: bool | None = None
) -> str:
    """Write A2B0/B2A0 (or the matrix/TRC tags) for `ctx` and return the method name.

    Sampled tables are denser when `dense`, which defaults to whether tracing failed.
    """
    method = None
    if not force_clut:
        ctx.fwd_root  # noqa: B018 - traces, so `trace_failures` is complete
    if not force_clut and ctx.deterministic:
        if ctx.major in (2, 4):
            if ctx.n == 3 and write_matrix_trc(ctx, tags, notes):
                method = "exact_matrix_trc"
            elif ctx.n == 1 and write_gray_trc(ctx, tags, notes):
                method = "exact_gray_trc"
            elif write_exact_lut(ctx, tags, notes):
                method = "clipped_lut" if pcs_overflow(ctx) else "exact_lut"
        else:
            if write_mpet(ctx, tags, notes):
                method = "exact_mpet"
            elif write_calc(ctx, tags, notes):
                method = "exact_calc"
    if method == "clipped_lut" and strict:
        raise ICCWriteError("no exact ICC representation: " + clip_reason(ctx))
    if method is None:
        reasons = fallback_reasons(ctx, force_clut)
        if strict and not force_clut:
            raise ICCWriteError("no exact ICC representation: " + "; ".join(reasons))
        ctx.dense = bool(ctx.trace_failures) and not force_clut if dense is None else dense
        write_clut(ctx, tags, notes)
        notes.extend(f"sampled fallback: {r}" for r in reasons)
        method = "clut_fallback"
    elif ctx.trace_failures:
        notes.extend(f"structure found by probing: {r}" for r in ctx.trace_failures.values())
    return method
