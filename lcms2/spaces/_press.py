"""
Neugebauer ink model of a CMYK press and its separation (GCR, black start, ink limit).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ..colorimetry import D50, lab_to_xyz, xyz_to_lab

INKS = ("paper", "c", "m", "y", "k", "my", "cy", "cm", "cmy")

_SURFACE = 0.01
_STEP = 1e-4
_DIAG = np.arange(3)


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
    for idx in range(8, 16):
        if idx != 8:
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
        Yule-Nielsen factor n (1 is Murray-Davies).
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
        self._cube = (prim ** (1.0 / self.n)).reshape(2, 2, 2, 2, 3)
        self.tvi = np.asarray(tvi, dtype=np.float64) / 100.0
        self.tac, self.gcr = float(tac), float(gcr)
        self.black_start, self.black_max = float(black_start), min(float(black_max), float(tac))
        ramp = self._ramp = np.linspace(0.0, 1.0, 257)
        zero = np.zeros_like(ramp)
        self._k_ramp = self.lab(np.stack([zero, zero, zero, ramp], axis=-1))
        self._k_lab = self._k_ramp[:, 0]
        grey_l = self.lab(np.stack([ramp, ramp, ramp, zero], axis=-1))[:, 0]
        self._grey_k = self.k_for_lightness(grey_l)

    def reflectance(self, ink: np.ndarray) -> np.ndarray:
        """``(N, 4)`` coverages to ``(N, 3)`` XYZ reflectance relative to paper."""
        a = np.clip(ink, 0.0, 1.0)
        a = a + self.tvi * 4.0 * a * (1.0 - a)
        total = self._cube[1] * a[:, 3, None, None, None, None] + self._cube[0] * (
            1.0 - a[:, 3, None, None, None, None]
        )
        for bit in (2, 1, 0):
            t = a[:, bit].reshape((-1,) + (1,) * (bit + 1))
            total = total[:, 0] + t * (total[:, 1] - total[:, 0])
        return total**self.n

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

    def _solve(
        self, lab: np.ndarray, k: np.ndarray, limit: np.ndarray, x: np.ndarray, iters: int = 60
    ) -> tuple[np.ndarray, np.ndarray]:
        """Levenberg-Marquardt for C, M, Y at fixed K within ``[0, 1]`` and ``c + m + y <= limit``."""
        limit = np.maximum(limit, 0.0)
        x = project(x, limit)

        def residual(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
            return self.lab(np.concatenate([x, k[rows, None]], axis=-1)) - lab[rows]

        r = residual(x, np.arange(len(x)))
        err = (r * r).sum(-1)
        lam = np.full(len(x), 1e-3)
        for _ in range(iters):
            rows = np.flatnonzero((err > 1e-6) & (lam < 1e4))
            if not rows.size:
                break
            xa, ra, lim = x[rows], r[rows], limit[rows]
            jac = np.empty((len(rows), 3, 3))
            for j in range(3):
                h = np.where(xa[:, j] + _STEP > 1.0, -_STEP, _STEP)
                xp = xa.copy()
                xp[:, j] += h
                jac[:, :, j] = (residual(xp, rows) - ra) / h[:, None]
            a = (jac[:, :, :, None] * jac[:, :, None, :]).sum(1)
            g = (jac * ra[:, :, None]).sum(1)
            a[:, _DIAG, _DIAG] += lam[rows, None] * a[:, _DIAG, _DIAG] + 1e-9
            xn = project(xa - solve3(a, g), lim)
            rn = residual(xn, rows)
            en = (rn * rn).sum(-1)
            better = en < err[rows]
            stalled = better & (err[rows] - en < 1e-3 * err[rows])
            upd = rows[better]
            x[upd], r[upd], err[upd] = xn[better], rn[better], en[better]
            lam[rows] = np.where(stalled, np.inf, np.where(better, lam[rows] * 0.3, lam[rows] * 10.0))
        return x, np.sqrt(err)


def solve3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve ``(N, 3, 3)`` systems by Cramer's rule (no LAPACK, safe in worker threads)."""
    c0 = np.cross(a[:, 1], a[:, 2])
    c1 = np.cross(a[:, 2], a[:, 0])
    c2 = np.cross(a[:, 0], a[:, 1])
    det = (a[:, 0] * c0).sum(-1)
    det = np.where(np.abs(det) < 1e-300, 1e-300, det)
    inv_t = np.stack([c0, c1, c2], axis=-1) / det[:, None, None]
    return (inv_t * b[:, :, None]).sum(1)


def project(x: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """Nearest point of ``[0, 1]^3`` with ``sum <= limit`` (per row)."""
    x = np.clip(x, 0.0, 1.0)
    over = x.sum(-1) > limit
    if not over.any():
        return x
    xo, lim = x[over], limit[over]
    lo, hi = np.zeros(len(xo)), np.ones(len(xo))
    for _ in range(40):
        tau = 0.5 * (lo + hi)
        s = np.clip(xo - tau[:, None], 0.0, 1.0).sum(-1)
        lo, hi = np.where(s > lim, tau, lo), np.where(s > lim, hi, tau)
    x[over] = np.clip(xo - hi[:, None], 0.0, 1.0)
    return x
