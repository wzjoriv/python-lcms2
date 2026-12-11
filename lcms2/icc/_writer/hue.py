"""
PCS-to-device tables of spaces with a hue channel, sampled on a CIELab grid.

Interpolating a hue table between nodes on both sides of its seam (where hue turns from one
end of its range to the other) gives any value in between, and chroma and hue change fastest
near the neutral axis. The B curves and matrix of an ``'mBA '`` tag compute CIELab exactly,
rotated so that the seam lies along the positive a axis; the M curves crowd nodes towards
the neutral axis and jump one grid cell at b = 0, so that no cell spans the seam.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ...colorimetry import D50, lab_to_xyz, xyz_to_lab
from .._io import tagtypes as tt
from .._io.constants import TYPE_MBA
from .._pcs import decode_lab_pcs, encode_lab_pcs
from .._reader import XYZ_U1F15_SCALE
from . import curves as cv
from .lut import encode_lut
from .sampling import sample_grid
from .verify import call

if TYPE_CHECKING:
    from .context import Context

_POWER = 0.5
_MAX_SPREAD = np.radians(5.0)
_MAX_V2_SEAM = np.radians(2.0)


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


class _SeamGrid:
    """A CIELab grid rotated by `theta`, its seam between nodes and nodes crowded to the neutral axis.

    Grid coordinates are ``(L - l_lo) / l_span`` and the warped rotated a and b, each over
    ``[-reach, reach]``.
    """

    def __init__(self, ctx: Context, xyz: np.ndarray, grid: int, theta: float):
        self.cos, self.sin = np.cos(theta), np.sin(theta)
        lab = xyz_to_lab(xyz)
        a, b = lab[:, 1], lab[:, 2]
        cos, sin = self.cos, self.sin
        self.reach = 1.05 * max(
            float(np.abs(cos * a + sin * b).max()), float(np.abs(cos * b - sin * a).max()), 1.0
        )
        l_lo, l_hi = float(lab[:, 0].min()), float(lab[:, 0].max())
        pad = 0.05 * (l_hi - l_lo) + 1e-3
        self.l_lo, self.l_span = l_lo - pad, l_hi - l_lo + 2.0 * pad
        self.step = 1.0 / (grid - 1)
        self.grid = grid

    def warp_a(self, m: ArrayLike) -> np.ndarray:
        d = 2.0 * np.asarray(m, dtype=np.float64) - 1.0
        return 0.5 + 0.5 * np.sign(d) * np.abs(d) ** _POWER

    def warp_b(self, m: ArrayLike) -> np.ndarray:
        d = 2.0 * np.asarray(m, dtype=np.float64) - 1.0
        step = self.step
        return np.where(
            d < 0.0, 0.5 - 0.5 * np.abs(d) ** _POWER, 0.5 + step + (0.5 - step) * np.abs(d) ** _POWER
        )

    def clut(self, ctx: Context) -> np.ndarray:
        """Device values at the grid nodes, clipped to [0, 1]."""
        t = np.linspace(0.0, 1.0, self.grid)
        reach, step = self.reach, self.step
        a = reach * np.sign(t - 0.5) * np.abs(2.0 * t - 1.0) ** (1.0 / _POWER)
        upper = np.clip((t - 0.5 - step) / (0.5 - step), 0.0, 1.0) ** (1.0 / _POWER)
        lower = -(np.clip(1.0 - 2.0 * t, 1e-9, 1.0) ** (1.0 / _POWER))
        b = reach * np.where(t > 0.5, upper, lower)
        nodes = np.stack(np.meshgrid(self.l_lo + t * self.l_span, a, b, indexing="ij"), axis=-1)
        lab_nodes = nodes.copy()
        lab_nodes[..., 1] = self.cos * nodes[..., 1] - self.sin * nodes[..., 2]
        lab_nodes[..., 2] = self.sin * nodes[..., 1] + self.cos * nodes[..., 2]
        with np.errstate(all="ignore"):
            clut = call(ctx.bwd, lab_to_xyz(lab_nodes.reshape(-1, 3))).reshape(nodes.shape[:-1] + (ctx.n,))
        return np.clip(np.nan_to_num(clut), 0.0, 1.0)


def _seam_grid(ctx: Context, grid: int, xyz: np.ndarray) -> tuple[_SeamGrid, float] | None:
    """The seam grid of a space with one circular channel and its seam angle, or None."""
    if len(ctx.periods) != 1 or grid < 5 or len(xyz) < 16:
        return None
    theta = _seam_angle(xyz, ctx, next(iter(ctx.periods)))
    if theta is None:
        return None
    return _SeamGrid(ctx, xyz, grid, theta), theta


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
    if ctx.major != 4:
        return None
    found = _seam_grid(ctx, grid, encodable(ctx))
    if found is None:
        return None
    g = found[0]
    cos, sin, reach = g.cos, g.sin, g.reach
    top = _cie_f(XYZ_U1F15_SCALE / D50)
    to_a = np.array([500.0 * top[0], -500.0 * top[1], 0.0])
    to_b = np.array([0.0, 200.0 * top[1], -200.0 * top[2]])
    matrix = np.stack(
        [
            np.array([0.0, 116.0 * top[1], 0.0]) / g.l_span,
            (cos * to_a + sin * to_b) / (2.0 * reach),
            (cos * to_b - sin * to_a) / (2.0 * reach),
        ]
    )
    offset = np.array([(-16.0 - g.l_lo) / g.l_span, 0.5, 0.5])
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
        M_curves=[cv.identity_curve(), cv.sampled_curve(g.warp_a), cv.sampled_curve(g.warp_b)],
        clut=g.clut(ctx),
        A_curves=[cv.identity_curve() for _ in range(ctx.n)],
    )


def lab_pcs_tables(ctx: Context, a2b_grid: int, b2a_grid: int) -> tuple[bytes, bytes] | None:
    """v2 lut16 A2B0/B2A0 tags over a Lab PCS with the hue seam between B2A nodes, or None.

    A v2 Lab table has no matrix to rotate the grid, so the seam is put at b = 0 by the input
    tables; that suits spaces whose seam lies within a few degrees of the positive a axis.

    Parameters
    ----------
    ctx : Context
        The space being written; it needs exactly one circular channel.
    a2b_grid, b2a_grid : int
        CLUT grid points per axis of the two tables.

    Returns
    -------
    tuple of bytes or None
        ``(A2B0, B2A0)`` lut16 tags, or None for other spaces.
    """
    xyz = encodable(ctx)
    found = _seam_grid(ctx, b2a_grid, xyz)
    if found is None or abs(found[1]) > _MAX_V2_SEAM:
        return None
    g = _SeamGrid(ctx, xyz, b2a_grid, 0.0)

    def l_in(e: ArrayLike) -> np.ndarray:
        lab = decode_lab_pcs(np.repeat(np.asarray(e, dtype=np.float64)[..., None], 3, axis=-1), True)
        return np.clip((lab[..., 0] - g.l_lo) / g.l_span, 0.0, 1.0)

    def ab_in(warp: Callable[[ArrayLike], np.ndarray]) -> Callable[[ArrayLike], np.ndarray]:
        def fn(e: ArrayLike) -> np.ndarray:
            lab = decode_lab_pcs(np.repeat(np.asarray(e, dtype=np.float64)[..., None], 3, axis=-1), True)
            return warp(np.clip(0.5 + lab[..., 1] / (2.0 * g.reach), 0.0, 1.0))

        return fn

    lab = xyz_to_lab(sample_grid(ctx.fwd, [(0.0, 1.0)] * ctx.n, a2b_grid))
    a2b = encode_lab_pcs(np.nan_to_num(lab), True)
    b2a = encode_lut(2, ctx.n, True, [l_in, ab_in(g.warp_a), ab_in(g.warp_b)], g.clut(ctx), None)
    return encode_lut(2, ctx.n, False, None, a2b, None), b2a
