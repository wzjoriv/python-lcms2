"""
Black-only ink for black and neutral RGB or gray input (``Transform(preserve_black=...)``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ._constants import INK_PERCENT, ColorSpaceSignature
from ._profile import Profile
from ._transform_inputs import output_side_is_pcs

__all__ = ["black_ink", "put_black"]

_LEVELS = 257


def black_ink(
    profiles: Sequence[Profile], intent: Any, mode: bool | str, transform: Callable[..., Any]
) -> tuple[str, int, np.ndarray, np.ndarray]:
    """``(mode, input channels, grey levels, black ink in percent)`` for ``preserve_black``, via `transform`."""

    mode = "black" if mode is True else mode
    if mode not in ("black", "gray"):
        raise ValueError(f"preserve_black must be True, False, 'black' or 'gray', got {mode!r}")
    src, dst = profiles[0], profiles[-1]
    if src.color_space not in (ColorSpaceSignature.RGB, ColorSpaceSignature.GRAY) or (
        dst.color_space != ColorSpaceSignature.CMYK or output_side_is_pcs(dst)
    ):
        raise ValueError(
            f"preserve_black needs RGB or gray input and CMYK output, got {src.color_space} to {dst.color_space}"
        )
    levels = np.linspace(0.0, 1.0, _LEVELS)
    n = 1 if src.color_space == ColorSpaceSignature.GRAY else 3
    if mode == "black":
        return mode, n, levels, np.full(levels.size, INK_PERCENT)
    grey = np.repeat(levels[:, None], n, axis=1)
    lab = Profile.lab()
    src_l = transform([*profiles[:-1], lab], intent=intent).apply(grey)[:, 0]
    ink = np.zeros((levels.size, 4))
    ink[:, 3] = levels * INK_PERCENT
    k_l = transform(dst, lab, intent=intent).apply(ink)[:, 0]
    s = (src_l - src_l[0]) / (src_l[-1] - src_l[0])
    t = (k_l - k_l[-1]) / (k_l[0] - k_l[-1])
    return mode, n, levels, np.interp(s, t[::-1], ink[::-1, 3])


def put_black(
    data: np.ndarray, out: np.ndarray, mode: str, n: int, levels: np.ndarray, black: np.ndarray
) -> None:
    """Overwrite `out` with black-only ink where `data` is black (or neutral, for ``"gray"``)."""
    v = np.asarray(data)
    if v.ndim == out.ndim - 1:
        v = v[..., None]
    v = v[..., :n]
    v = v / np.iinfo(v.dtype).max if v.dtype.kind in "ui" else v.astype(np.float64)
    neutral = np.all(v == v[..., :1], axis=-1)
    mask = neutral & (v[..., 0] <= 0.0) if mode == "black" else neutral
    if not mask.any():
        return
    k = np.interp(v[..., 0][mask], levels, black)
    ink = np.zeros((k.size, 4))
    ink[:, 3] = k
    if out.dtype.kind == "f":
        out[..., :4][mask] = ink
    else:
        out[..., :4][mask] = np.rint(ink / INK_PERCENT * np.iinfo(out.dtype).max)
