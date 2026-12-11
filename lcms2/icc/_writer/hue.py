"""
PCS-to-device tables of spaces with a hue channel, sampled on a CIELab grid.

Interpolating a hue table between nodes on both sides of its seam (where hue turns from one
end of its range to the other) gives any value in between, and chroma and hue change fastest
near the neutral axis. The B curves and matrix of an ``'mBA '`` tag compute CIELab exactly,
rotated so that the seam lies along the positive a axis; the M curves crowd nodes towards
the neutral axis and jump one grid cell at b = 0, so that no cell spans the seam.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ...colorimetry import D50, lab_to_xyz, xyz_to_lab
from .._io import tagtypes as tt
from .._io.constants import TYPE_MBA
from .._reader import XYZ_U1F15_SCALE
from . import curves as cv
from .verify import call

if TYPE_CHECKING:
    from .context import Context

_POWER = 0.5
_MAX_SPREAD = np.radians(5.0)


def _cie_f(t: ArrayLike) -> np.ndarray:
    """The CIELab companding function of a relative tristimulus value."""
    return (xyz_to_lab(np.multiply.outer(np.asarray(t, dtype=np.float64), D50))[..., 0] + 16.0) / 116.0


def encodable(ctx: Context) -> np.ndarray:
    """The space's XYZ gamut samples that PCS XYZ can encode."""
    xyz = ctx.xyz_finite
    return xyz[np.all((xyz >= 0.0) & (xyz <= XYZ_U1F15_SCALE), axis=-1)]


def _seam_angle(xyz: np.ndarray, ctx: Context, channel: int) -> float | None:
    """CIELab hue angle, in radians, where the hue channel wraps; None unless it is one direction.

    The angle is the CIELab hue minus the channel's hue near the seam, which for an LCh-like
    space hardly changes with lightness and chroma.
    """
    lab = xyz_to_lab(xyz)
    turn = 2.0 * np.pi * call(ctx.bwd, xyz)[:, channel]
    near = (np.abs(np.angle(np.exp(1j * turn))) < 0.05) & (np.hypot(lab[:, 1], lab[:, 2]) > 5.0)
    if near.sum() < 8:
        return None
    offset = np.angle(np.exp(1j * (np.arctan2(lab[near, 2], lab[near, 1]) - turn[near])))
    mean = float(np.angle(np.exp(1j * offset).sum()))
    spread = np.percentile(np.abs(np.angle(np.exp(1j * (offset - mean)))), 99)
    return mean if spread < _MAX_SPREAD else None


def hue_b2a(ctx: Context, grid: int) -> bytes | None:
    """A v4 B2A tag over a rotated CIELab grid with the hue seam between nodes, or None.

    Parameters
    ----------
    ctx : Context
        The space being written; it needs exactly one circular channel.
    grid : int
        CLUT grid points per axis.

    Returns
    -------
    bytes or None
        The ``'mBA '`` tag, or None for other versions or spaces.
    """
    xyz = encodable(ctx)
    if ctx.major != 4 or len(ctx.periods) != 1 or grid < 5 or len(xyz) < 16:
        return None
    theta = _seam_angle(xyz, ctx, next(iter(ctx.periods)))
    if theta is None:
        return None
    cos, sin = np.cos(theta), np.sin(theta)
    lab = xyz_to_lab(xyz)
    a, b = lab[:, 1], lab[:, 2]
    reach = 1.05 * max(float(np.abs(cos * a + sin * b).max()), float(np.abs(cos * b - sin * a).max()), 1.0)
    l_lo, l_hi = float(lab[:, 0].min()), float(lab[:, 0].max())
    pad = 0.05 * (l_hi - l_lo) + 1e-3
    l_lo, l_span = l_lo - pad, l_hi - l_lo + 2.0 * pad
    top = _cie_f(XYZ_U1F15_SCALE / D50)
    to_a = np.array([500.0 * top[0], -500.0 * top[1], 0.0])
    to_b = np.array([0.0, 200.0 * top[1], -200.0 * top[2]])
    matrix = np.stack(
        [
            np.array([0.0, 116.0 * top[1], 0.0]) / l_span,
            (cos * to_a + sin * to_b) / (2.0 * reach),
            (cos * to_b - sin * to_a) / (2.0 * reach),
        ]
    )
    offset = np.array([(-16.0 - l_lo) / l_span, 0.5, 0.5])
    step = 1.0 / (grid - 1)

    def warp_a(m: ArrayLike) -> np.ndarray:
        d = 2.0 * np.asarray(m, dtype=np.float64) - 1.0
        return 0.5 + 0.5 * np.sign(d) * np.abs(d) ** _POWER

    def warp_b(m: ArrayLike) -> np.ndarray:
        d = 2.0 * np.asarray(m, dtype=np.float64) - 1.0
        return np.where(
            d < 0.0, 0.5 - 0.5 * np.abs(d) ** _POWER, 0.5 + step + (0.5 - step) * np.abs(d) ** _POWER
        )

    t = np.linspace(0.0, 1.0, grid)
    a = reach * np.sign(t - 0.5) * np.abs(2.0 * t - 1.0) ** (1.0 / _POWER)
    upper = np.clip((t - 0.5 - step) / (0.5 - step), 0.0, 1.0) ** (1.0 / _POWER)
    lower = -(np.clip(1.0 - 2.0 * t, 1e-9, 1.0) ** (1.0 / _POWER))
    b = reach * np.where(t > 0.5, upper, lower)
    nodes = np.stack(np.meshgrid(l_lo + t * l_span, a, b, indexing="ij"), axis=-1)
    lab_nodes = nodes.copy()
    lab_nodes[..., 1] = cos * nodes[..., 1] - sin * nodes[..., 2]
    lab_nodes[..., 2] = sin * nodes[..., 1] + cos * nodes[..., 2]
    with np.errstate(all="ignore"):
        clut = call(ctx.bwd, lab_to_xyz(lab_nodes.reshape(-1, 3))).reshape(nodes.shape[:-1] + (ctx.n,))
    clut = np.clip(np.nan_to_num(clut), 0.0, 1.0)
    return tt.encode_lutAtoB_or_BtoA(
        TYPE_MBA,
        3,
        ctx.n,
        B_curves=[
            cv.sampled_curve(lambda e, i=i: _cie_f(np.asarray(e) * (XYZ_U1F15_SCALE / D50[i])) / top[i])
            for i in range(3)
        ],
        matrix=matrix,
        matrix_offset=offset,
        M_curves=[cv.identity_curve(), cv.sampled_curve(warp_a), cv.sampled_curve(warp_b)],
        clut=clut,
        A_curves=[cv.identity_curve() for _ in range(ctx.n)],
    )
