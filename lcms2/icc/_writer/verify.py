"""
Sample-based checks that a written representation reproduces a space.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ..._constants import XYZ_U1F15_SCALE
from ..._device_range import from_unit, split_domain, to_unit
from .result import SampledError

if TYPE_CHECKING:
    from .context import Context

VERIFY_RTOL = 1e-5

VERIFY_MAX_RTOL = 1e-3


def call(fn: Callable[[np.ndarray], ArrayLike], x: np.ndarray) -> np.ndarray:
    """Evaluate `fn` at `x` as float64 without floating-point warnings."""
    with np.errstate(all="ignore"):
        return np.asarray(fn(x), dtype=np.float64)


def agrees(
    expected: np.ndarray,
    actual: np.ndarray,
    periods: Mapping[int, float] | None = None,
    rtol: float = VERIFY_RTOL,
    max_rtol: float = VERIFY_MAX_RTOL,
) -> bool:
    """Whether `actual` matches `expected` at the 99th percentile and at the maximum.

    Channels in `periods` are compared modulo their period.
    """
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if periods:
        diff = actual - expected
        for ch, period in periods.items():
            diff[..., ch] = (diff[..., ch] + 0.5 * period) % period - 0.5 * period
        actual = expected + diff
    ok = np.isfinite(expected)
    if not ok.any() or not np.all(np.isfinite(actual[ok])):
        return False
    scale = max(float(np.max(np.abs(expected[ok]))), 1.0)
    err = np.abs(expected[ok] - actual[ok])
    return bool(np.percentile(err, 99) <= rtol * scale and err.max() <= max_rtol * scale)


def encodable(ctx: Context) -> np.ndarray:
    """The space's XYZ gamut samples that PCS XYZ can encode."""
    xyz = ctx.xyz_finite
    return xyz[np.all((xyz >= 0.0) & (xyz <= XYZ_U1F15_SCALE), axis=-1)]


def _p99_max(err: np.ndarray) -> tuple[float, float]:
    err = err[np.all(np.isfinite(err), axis=-1)]
    if err.size == 0:
        return float("nan"), float("nan")
    err = np.abs(err).max(axis=-1)
    return float(np.percentile(err, 99)), float(err.max())


def measure_sampled(ctx: Context, raw: bytes) -> SampledError:
    """XYZ error of the colorimetric tables in profile `raw` against the functions of `ctx`."""
    from .._space import ICCSpace

    space = ICCSpace(raw)
    lo, span = split_domain(ctx.domain)
    device = ctx.device_samples[:2048]
    with np.errstate(all="ignore"):
        fwd = _p99_max(space.to_xyz(from_unit(device, lo, span)) - ctx.xyz_samples[: len(device)])
        if ctx.one_way is not None:
            return SampledError(*fwd, float("nan"), float("nan"))
        xyz = (ctx.xyz_finite if ctx.major == 5 else encodable(ctx))[:2048]
        got = call(ctx.fwd, to_unit(space.from_xyz(xyz), lo, span))
        expected = call(ctx.fwd, np.clip(np.nan_to_num(call(ctx.bwd, xyz)), 0.0, 1.0))
    return SampledError(*fwd, *_p99_max(got - expected))
