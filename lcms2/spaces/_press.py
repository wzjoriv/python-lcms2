"""
Neugebauer ink model of a CMYK press and its separation (GCR, black start, ink limit).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .._constants import CIE_EPSILON, CIE_OFFSET, CIE_SLOPE, INK_PERCENT
from ..colorimetry import D50, lab_to_xyz, xyz_to_lab

INKS = ("paper", "c", "m", "y", "k", "my", "cy", "cm", "cmy")

_SURFACE = 0.01
_DIAG = np.arange(3)
_RAMP = 257
_TVI_GAIN = 4.0
_TINY = 1e-300
_DAMPING = 1e-3
_MAX_DAMPING = 1e4
_STALLED_DAMPING = 1e10
_DAMPING_DOWN = 0.3
_DAMPING_UP = 10.0
_CONVERGED = 1e-6
_MIN_IMPROVEMENT = 1e-3
_SHARP = np.array([[1.2694, -0.0988, -0.1706], [-0.8364, 1.8006, 0.0357], [0.0297, -0.0315, 1.0018]])
_MID = 0.5


def _combine(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Reflectance of two layers, with a surface reflection that keeps overprints from going black."""
    return _SURFACE + (r1 - _SURFACE) * (r2 - _SURFACE) / (1.0 - _SURFACE)


def neugebauer_primaries(primaries: Mapping[str, Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Paper XYZ and the 16 Neugebauer primaries as reflectance relative to paper.

    Index bit 0 is cyan, 1 magenta, 2 yellow, 3 black. Overprints with black, and any of
    ``my``, ``cy``, ``cm``, ``cmy`` left out, are layered from the solids.
    """
    paper = lab_to_xyz(np.asarray(primaries["paper"], dtype=np.float64))

    def refl(ink: str) -> np.ndarray:
        return lab_to_xyz(np.asarray(primaries[ink], dtype=np.float64)) / paper

    out = np.empty((16, 3))
    out[0] = 1.0
    for bit, ink in enumerate("cmyk"):
        out[1 << bit] = refl(ink)
    for idx, ink in ((6, "my"), (5, "cy"), (3, "cm"), (7, "cmy")):
        if primaries.get(ink) is not None:
            out[idx] = refl(ink)
        else:
            low = idx & -idx
            out[idx] = _combine(out[low], out[idx ^ low])
    for idx in range(9, 16):
        out[idx] = _combine(out[idx - 8], out[8])
    return paper, out


class PressModel:
    """Forward model and separation of a CMYK press; coverages are fractions 0..1.

    Parameters
    ----------
    primaries : mapping of str to (L, a, b)
        Absolute D50 Lab of the paper, solids and overprints (see `INKS`).
    tvi : sequence of float
        Tone value increase at 50 % for C, M, Y and K, in percent.
    yule_nielsen : float
        Yule-Nielsen factor n (1 is Murray-Davies), applied per channel of a spectrally sharpened
        RGB so that tints keep the hue and chroma of their ink. The dot area is set so that each
        ink still shows its `tvi` at 50 % in the channel it absorbs most, as a densitometer would.
    tac : float
        Total ink limit as a fraction (3.3 for 330 %).
    gcr : float
        Grey component replacement strength, 0 (none) to 1 (neutrals in black only).
    black_start, black_max : float
        Fractions: grey level where black starts, and the most black used.
    """

    def __init__(
        self,
        primaries: Mapping[str, Sequence[float]],
        tvi: Sequence[float],
        yule_nielsen: float,
        tac: float,
        gcr: float,
        black_start: float,
        black_max: float,
    ):
        self.paper, prim = neugebauer_primaries(primaries)
        self.n = float(yule_nielsen)
        white = _SHARP @ D50
        self._to_xyz = np.linalg.inv(_SHARP) * white / D50[:, None]
        sharp = np.maximum(prim @ (_SHARP * D50 / white[:, None]).T, _TINY)
        self._cube = (sharp ** (1.0 / self.n)).reshape(2, 2, 2, 2, 3)
        sub = np.array(
            [[(-1) ** bin(i ^ j).count("1") if i & j == j else 0 for j in range(8)] for i in range(8)]
        )
        poly = (sub[None, :, :, None] * self._cube.reshape(2, 1, 8, 3)).sum(2)
        self._poly = np.stack([poly[0], poly[1] - poly[0]])
        self.tvi = np.asarray(tvi, dtype=np.float64) / INK_PERCENT
        self._gain = self._dot_gain(self.tvi)
        self.tac, self.gcr = float(tac), float(gcr)
        self.black_start, self.black_max = float(black_start), min(float(black_max), float(tac))
        ramp = self._ramp = np.linspace(0.0, 1.0, _RAMP)
        zero = np.zeros_like(ramp)
        self._k_ramp = self.lab(np.stack([zero, zero, zero, ramp], axis=-1))
        self._k_lab = self._k_ramp[:, 0]
        grey_l = self.lab(np.stack([ramp, ramp, ramp, zero], axis=-1))[:, 0]
        self._grey_k = self.k_for_lightness(grey_l)

    def _dot_gain(self, tvi: np.ndarray) -> np.ndarray:
        """Per ink, the dot-area increase at 50 % giving Murray-Davies tone ``0.5 + tvi`` in its densest channel."""
        area = np.linspace(0.0, 1.0, _RAMP)[:, None]
        solids = self._cube.reshape(16, 3)[[1, 2, 4, 8]]
        dense = solids.min(axis=-1)
        tone = (1.0 - (1.0 - area + area * dense) ** self.n) / (1.0 - dense**self.n)
        return np.array([np.interp(_MID + t, tone[:, i], area[:, 0]) - _MID for i, t in enumerate(tvi)])

    def reflectance(self, ink: np.ndarray) -> np.ndarray:
        """``(N, 4)`` coverages to ``(N, 3)`` XYZ reflectance relative to paper."""
        a = np.clip(ink, 0.0, 1.0)
        a = a + self._gain * _TVI_GAIN * a * (1.0 - a)
        total = self._cube[1] * a[:, 3, None, None, None, None] + self._cube[0] * (
            1.0 - a[:, 3, None, None, None, None]
        )
        for bit in (2, 1, 0):
            t = a[:, bit].reshape((-1,) + (1,) * (bit + 1))
            total = total[:, 0] + t * (total[:, 1] - total[:, 0])
        return np.maximum(total, 0.0) ** self.n @ self._to_xyz.T

    def lab(self, ink: np.ndarray) -> np.ndarray:
        """Media-relative Lab (paper at L = 100) of ``(N, 4)`` coverages."""
        return xyz_to_lab(self.reflectance(ink) * D50)

    def k_for_lightness(self, lightness: np.ndarray) -> np.ndarray:
        """Black-only coverage with the given relative L* (1 when darker than solid black)."""
        return np.interp(lightness, self._k_lab[::-1], self._ramp[::-1])

    def _black(self, lab: np.ndarray, cmy0: np.ndarray, neutral: np.ndarray, k_l: np.ndarray) -> np.ndarray:
        grey = np.interp(cmy0.min(axis=-1), self._ramp, self._grey_k)
        target = np.maximum(grey, neutral * k_l)
        start = self.black_start
        ramp = np.clip((target - start) / start, 0.0, 1.0) if start > 0.0 else 1.0
        return np.minimum(self.gcr * target * ramp, self.black_max)

    def separate(self, lab: np.ndarray) -> np.ndarray:
        """``(N, 3)`` relative Lab to ``(N, 4)`` coverages, clipping out-of-gamut colours.

        Near-neutral targets move onto the black ink's own neutral axis in proportion to `gcr`,
        so with ``gcr=1`` greys print in black alone.
        """
        lab = np.asarray(lab, dtype=np.float64).reshape(-1, 3)
        neutral = np.clip(1.0 - np.hypot(lab[:, 1], lab[:, 2]) / 8.0, 0.0, 1.0)
        k_l = self.k_for_lightness(lab[:, 0])
        tint = np.stack([np.interp(k_l, self._ramp, self._k_ramp[:, i]) for i in (1, 2)], axis=-1)
        lab = lab.copy()
        lab[:, 1:] += (self.gcr * neutral)[:, None] * tint
        none = np.zeros(len(lab))
        start = np.full((len(lab), 3), 0.3)
        cmy0, _ = self._solve(lab, none, np.full(len(lab), 3.0), start, iters=20)
        k = self._black(lab, cmy0, neutral, k_l)
        cmy, err = self._solve(lab, k, self.tac - k, np.clip(cmy0 - k[:, None], 0.0, 1.0))
        for f in (1.0 / 3.0, 2.0 / 3.0, 1.0):
            retry = np.flatnonzero((err > 0.5) & (lab[:, 0] < 50.0) & (k < self.black_max))
            if not retry.size:
                break
            k2 = k[retry] + f * (self.black_max - k[retry])
            cmy2, err2 = self._solve(lab[retry], k2, self.tac - k2, cmy[retry])
            better = err2 < err[retry]
            idx = retry[better]
            cmy[idx], k[idx], err[idx] = cmy2[better], k2[better], err2[better]
        return np.concatenate([cmy, k[:, None]], axis=-1)

    def _coefficients(self, k: np.ndarray) -> np.ndarray:
        """``(8, 3, N)`` multilinear coefficients in C, M, Y at black `k`; index bits c=1, m=2, y=4."""
        kk = np.clip(k, 0.0, 1.0)
        kk = kk + self._gain[3] * _TVI_GAIN * kk * (1.0 - kk)
        return self._poly[0][..., None] + kk * self._poly[1][..., None]

    def _lab_jac(self, cmy: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Lab ``(3, N)`` of C, M, Y ``(3, N)`` with `_coefficients` `p`, and the ``(3, 3, N)`` Jacobian."""
        x = np.clip(cmy, 0.0, 1.0)
        tvi = self._gain[:3, None] * _TVI_GAIN
        a = x + tvi * x * (1.0 - x)
        da = (1.0 + tvi * (1.0 - 2.0 * x)) * (x == cmy)
        ac, am, ay = a
        my = p[6] + ac * p[7]
        dc = p[1] + am * p[3] + ay * (p[5] + am * p[7])
        ds = np.stack([dc, p[2] + ac * p[3] + ay * my, p[4] + ac * p[5] + am * my], 1) * da
        r = p[0] + ac * dc + am * (p[2] + ay * p[6]) + ay * p[4]
        if self.n != 1.0:
            root = np.maximum(r, _TINY)
            r = root**self.n
            ds *= (self.n * r / root)[:, None]
        r = np.einsum("ij,jn->in", self._to_xyz, r)
        ds = np.einsum("ij,jkn->ikn", self._to_xyz, ds)
        cube = np.cbrt(r)
        lin = r <= CIE_EPSILON
        f = np.where(lin, CIE_SLOPE * r + CIE_OFFSET, cube)
        df = np.where(lin, CIE_SLOPE, 1.0 / (3.0 * np.maximum(cube, 1e-100) ** 2))[:, None] * ds
        lab = np.stack([116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])])
        jac = np.stack([116.0 * df[1], 500.0 * (df[0] - df[1]), 200.0 * (df[1] - df[2])])
        return lab, jac

    def _solve(
        self, lab: np.ndarray, k: np.ndarray, limit: np.ndarray, x: np.ndarray, iters: int = 60
    ) -> tuple[np.ndarray, np.ndarray]:
        """Levenberg-Marquardt for C, M, Y at fixed K within ``[0, 1]`` and ``c + m + y <= limit``."""
        limit = np.maximum(limit, 0.0)
        x = x_all = _project(np.array(x.T), limit)
        err_all = np.empty(len(limit))
        idx = np.arange(len(limit))
        lab, poly = lab.T, self._coefficients(k)
        f, jac = self._lab_jac(x, poly)
        r = f - lab
        err = (r * r).sum(0)
        lam = np.full(len(err), _DAMPING)
        for _ in range(iters):
            keep = (err > _CONVERGED) & (lam < _MAX_DAMPING)
            if not keep.any():
                break
            if keep.sum() < 0.9 * len(keep):
                done = idx[~keep]
                x_all[:, done], err_all[done] = x[:, ~keep], err[~keep]
                idx, x, r, jac, lab = idx[keep], x[:, keep], r[:, keep], jac[..., keep], lab[:, keep]
                err, lam, limit, poly = err[keep], lam[keep], limit[keep], poly[..., keep]
                keep = keep[keep]
            a = np.einsum("ijn,ikn->jkn", jac, jac)
            g = np.einsum("ijn,in->jn", jac, r)
            a[_DIAG, _DIAG] += lam * a[_DIAG, _DIAG] + 1e-9
            free = ~(((x <= 0.0) & (g > 0.0)) | ((x >= 1.0) & (g < 0.0)))
            a *= free[:, None] & free[None]
            a[_DIAG, _DIAG] += ~free
            xn = _project(x - _solve3(a, g * free), limit)
            fn, jn = self._lab_jac(xn, poly)
            rn = fn - lab
            en = (rn * rn).sum(0)
            better = keep & (en < err)
            stalled = better & (err - en < _MIN_IMPROVEMENT * err)
            x, r, jac = np.where(better, xn, x), np.where(better, rn, r), np.where(better, jn, jac)
            lam = np.where(
                stalled,
                _STALLED_DAMPING,
                np.where(better, lam * _DAMPING_DOWN, np.where(keep, lam * _DAMPING_UP, lam)),
            )
            err = np.where(better, en, err)
        x_all[:, idx], err_all[idx] = x, err
        return x_all.T, np.sqrt(err_all)


def _solve3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve ``(3, 3, N)`` systems for ``(3, N)`` right-hand sides by Cramer's rule (no LAPACK)."""
    (a00, a01, a02), (a10, a11, a12), (a20, a21, a22) = a
    c00, c01, c02 = a11 * a22 - a12 * a21, a12 * a20 - a10 * a22, a10 * a21 - a11 * a20
    c10, c11, c12 = a02 * a21 - a01 * a22, a00 * a22 - a02 * a20, a01 * a20 - a00 * a21
    c20, c21, c22 = a01 * a12 - a02 * a11, a02 * a10 - a00 * a12, a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c01 + a02 * c02
    det = np.where(np.abs(det) < _TINY, _TINY, det)
    b0, b1, b2 = b
    return (
        np.stack(
            [c00 * b0 + c10 * b1 + c20 * b2, c01 * b0 + c11 * b1 + c21 * b2, c02 * b0 + c12 * b1 + c22 * b2]
        )
        / det
    )


def _project(x: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """Nearest point of ``[0, 1]^3`` with ``sum <= limit``, for ``(3, N)`` points."""
    x = np.clip(x, 0.0, 1.0)
    over = np.flatnonzero(x.sum(0) > limit)
    if not over.size:
        return x
    xo, lim = x[:, over], limit[over]
    knots = np.concatenate([xo - 1.0, xo])
    total = np.clip(xo[None] - knots[:, None], 0.0, 1.0).sum(1)
    lo = np.where(total >= lim, knots, -np.inf).max(0)
    hi = np.where(total <= lim, knots, np.inf).min(0)
    s_lo = np.clip(xo - lo, 0.0, 1.0).sum(0)
    s_hi = np.clip(xo - hi, 0.0, 1.0).sum(0)
    t = np.where(s_lo > s_hi, (s_lo - lim) / np.where(s_lo > s_hi, s_lo - s_hi, 1.0), 0.0)
    x[:, over] = np.clip(xo - (lo + t * (hi - lo)), 0.0, 1.0)
    return x
