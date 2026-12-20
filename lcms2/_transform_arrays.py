"""
Array shapes, output buffers and parallel application for :class:`lcms2.Transform`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _lcms2
from ._parallel import parallel_worthwhile, run_chunks

__all__ = ["out_shape", "output_array", "per_profile_values", "run_transform"]


def run_transform(handle: Any, arr: np.ndarray, out: np.ndarray, fin: Any, fout: Any) -> None:
    """Transform ``arr`` into ``out``, in parallel pixel chunks when the image is large."""
    npix = arr.size // fin.channels
    if fin.planar or fout.planar or not parallel_worthwhile(npix):
        _lcms2.transform_apply(handle, arr, out)
        return
    src = arr.reshape(npix, fin.channels)
    dst = out.reshape(npix, fout.channels)
    run_chunks(npix, lambda a, b: _lcms2.transform_apply(handle, src[a:b], dst[a:b]))


def per_profile_values(value: Any, n: int, what: str, conv: Any) -> list[Any]:
    """`value` converted with `conv` once per profile: repeated if scalar, else checked for length `n`."""
    if isinstance(value, (str, int, bool)) or value is None:
        return [conv(value)] * n
    values = list(value)
    if len(values) != n:
        raise ValueError(f"{what} needs one value per profile ({n}), got {len(values)}")
    return [conv(v) for v in values]


def output_array(out: np.ndarray | None, shape: tuple[int, ...], odt: np.dtype) -> np.ndarray:
    """A new output array, or `out` once checked against the expected shape and dtype."""
    if out is None:
        return np.empty(shape, odt)
    if not isinstance(out, np.ndarray) or out.shape != shape or out.dtype != odt:
        got = (out.shape, out.dtype) if isinstance(out, np.ndarray) else type(out).__name__
        raise ValueError(f"out must be an array of shape {shape} and dtype {odt}, got {got}")
    if not out.flags.c_contiguous or not out.flags.writeable:
        raise ValueError("out must be C-contiguous and writable")
    return out


def out_shape(arr: np.ndarray, fin: Any, fout: Any) -> tuple[int, ...]:
    """The output array shape for input `arr` with input and output formats `fin` and `fout`."""
    if fin.planar or fout.planar:
        if fin.planar and arr.ndim and arr.shape[0] == fin.channels:
            lead = arr.shape[1:]
        elif not fin.planar and arr.ndim and arr.shape[-1] == fin.channels:
            lead = arr.shape[:-1]
        else:
            raise ValueError(
                f"expected {fin.channels} channels ({'first' if fin.planar else 'last'} axis), "
                f"got shape {arr.shape}"
            )
        return (fout.channels, *lead) if fout.planar else (*lead, fout.channels)
    keep = False
    if fin.channels == 1:
        keep = arr.ndim > 0 and arr.shape[-1] == 1
        lead = arr.shape[:-1] if keep else arr.shape
    else:
        if arr.ndim == 0 or arr.shape[-1] != fin.channels:
            raise ValueError(f"the last axis must hold {fin.channels} channels, got shape {arr.shape}")
        lead = arr.shape[:-1]
    return (*lead, fout.channels) if fout.channels > 1 or keep else tuple(lead)
