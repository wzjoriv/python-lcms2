"""
Output (printer) profiles: Lab PCS lookup tables for every rendering intent, with gamut mapping.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..._constants import DEFAULT_A2B_GRID, DEFAULT_B2A_GRID, DEFAULT_COPYRIGHT
from ..._device_range import from_unit, split_domain, to_unit
from ...colorimetry import D50, lab_to_lch, lab_to_xyz, lch_to_lab, xyz_to_lab
from .._interp import sample_clut
from .._io import tagtypes as tt
from .._io.constants import CLASS_OUTPUT, CS_LAB
from .._io.profile import ICCProfile
from .._pcs import decode_lab_pcs, encode_lab_pcs
from .lut import encode_lut
from .medium import PRM_BLACK
from .result import ICCWriteResult
from .sampling import grid_points
from .tags import colour_space_signature, text_tags

if TYPE_CHECKING:
    from ...spaces import ColorSpace


_KNEE = 0.8
_ANCHOR = 0.65
_ANCHOR_LOW = 0.1
_ANCHORS = 7
_SEARCH_STEPS = 10
_ANCHOR_SOFTNESS = 1.0
_LIGHTNESS_WEIGHT = 0.5
_HUE_SLACK = 3
_HUES = 72
_LIGHTNESS = 41
_OUT_OF_GAMUT = 0.5
_PALE_WEIGHT = 4.0
_PALE_EXCESS = (15.0, 40.0)
_PALE_ABOVE_CUSP = 1.0


class _NeutralAxis:
    """Input curves of the PCS-to-device table that put paper white and greys on grid nodes.

    Lab PCS encodes a* = 0 at 128/255, between nodes of any odd grid, and the legacy 16-bit
    encoding puts L* = 100 below the last node; without the curves neutral colours, paper
    white above all, interpolate ink from chromatic neighbours.
    """

    def __init__(self, legacy: bool):
        self.legacy = legacy
        self.white, self.zero = (float(v) for v in encode_lab_pcs(np.array([100.0, 0.0, 0.0]), legacy)[:2])

    def warp(self, e: np.ndarray) -> np.ndarray:
        z = self.zero
        ab = np.where(e[..., 1:] <= z, 0.5 * e[..., 1:] / z, 0.5 + 0.5 * (e[..., 1:] - z) / (1.0 - z))
        return np.concatenate([np.clip(e[..., :1] / self.white, 0.0, 1.0), ab], axis=-1)

    def unwarp(self, t: np.ndarray) -> np.ndarray:
        z = self.zero
        ab = np.where(t[..., 1:] <= 0.5, 2.0 * t[..., 1:] * z, z + (2.0 * t[..., 1:] - 1.0) * (1.0 - z))
        return np.concatenate([t[..., :1] * self.white, ab], axis=-1)

    def encode(self, lab: np.ndarray) -> np.ndarray:
        return self.warp(encode_lab_pcs(lab, self.legacy))

    def decode(self, t: np.ndarray) -> np.ndarray:
        return decode_lab_pcs(self.unwarp(t), self.legacy)

    def curves(self) -> list:
        return [
            lambda e, i=i: self.warp(np.repeat(np.asarray(e)[..., None], 3, axis=-1))[..., i]
            for i in range(3)
        ]


def _soft_clip(c: np.ndarray, cmax: np.ndarray, knee: float) -> np.ndarray:
    """Chroma compression: unchanged below ``knee * cmax``, approaching `cmax` smoothly above."""
    k = knee * cmax
    span = np.maximum(cmax - k, 1e-9)
    return np.where(c <= k, c, k + span * np.tanh((c - k) / span))


class _GamutMap:
    """Perceptual mapping of PCS Lab into the gamut of a device, from its colorimetric tables."""

    def __init__(self, fwd, sep, ref_black: float):
        self.fwd, self.sep = fwd, sep
        self.ref_black = ref_black
        self.black = float(fwd(sep(np.zeros((1, 3))))[0, 0])
        lightness = np.linspace(0.0, 100.0, _LIGHTNESS)
        hue = np.arange(_HUES) * (360.0 / _HUES)
        ll, hh = (v.ravel() for v in np.meshgrid(lightness, hue, indexing="ij"))
        lo, hi = np.zeros(ll.size), np.full(ll.size, 200.0)
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            lab = lch_to_lab(np.stack([ll, mid, hh], axis=-1))
            inside = np.linalg.norm(fwd(sep(lab)) - lab, axis=-1) < 1.5
            lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
        shifts = np.arange(-_HUE_SLACK, _HUE_SLACK + 1)
        near = np.array([np.roll(lo.reshape(_LIGHTNESS, _HUES), -k, axis=1) for k in shifts])
        cmax, drift = near.max(axis=0), shifts[near.argmax(axis=0)] * (360.0 / _HUES)
        self.cmax = np.concatenate([cmax, cmax[:, :1]], axis=1)
        self.drift = np.concatenate([drift, drift[:, :1]], axis=1)
        self.cusp = lightness[np.argmax(self.cmax, axis=0)]

    def boundary(self, lightness: np.ndarray, hue: np.ndarray) -> np.ndarray:
        """Largest in-gamut chroma at each lightness and hue (bilinear in the sampled boundary)."""
        return self._sample(self.cmax, lightness, hue)

    def _sample(self, table: np.ndarray, lightness: np.ndarray, hue: np.ndarray) -> np.ndarray:
        coords = np.stack([np.clip(lightness / 100.0, 0.0, 1.0), (hue % 360.0) / 360.0], axis=-1)
        return sample_clut(table[..., None], coords)[..., 0]

    def to_device_lightness(self, lightness: np.ndarray) -> np.ndarray:
        r, b = self.ref_black, self.black
        return np.clip(b + (100.0 - b) * (lightness - r) / (100.0 - r), b, 100.0)

    def from_device_lightness(self, lightness: np.ndarray) -> np.ndarray:
        r, b = self.ref_black, self.black
        return r + (100.0 - r) * (lightness - b) / (100.0 - b)

    def cusp_lightness(self, hue: np.ndarray) -> np.ndarray:
        """Lightness of the most saturated printable colour at each hue."""
        return np.interp(hue % 360.0, np.arange(_HUES + 1) * (360.0 / _HUES), self.cusp)

    def _fit(
        self, lightness: np.ndarray, chroma: np.ndarray, hue: np.ndarray, anchor: np.ndarray, steps: int = 24
    ) -> np.ndarray:
        """Largest scale toward `anchor` that keeps a colour inside the boundary."""
        column = (hue % 360.0) * (_HUES / 360.0)
        col = np.minimum(column.astype(np.int64), _HUES - 1)
        frac = column - col
        rows = self.cmax.shape[1]
        flat = self.cmax.ravel()
        lo, hi = np.zeros_like(chroma), np.full_like(chroma, 4.0)
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            pos = np.clip(anchor + mid * (lightness - anchor), 0.0, 100.0) * ((_LIGHTNESS - 1) / 100.0)
            row = np.minimum(pos.astype(np.int64), _LIGHTNESS - 2)
            t, i = pos - row, row * rows + col
            below = flat[i] + frac * (flat[i + 1] - flat[i])
            above = flat[i + rows] + frac * (flat[i + rows + 1] - flat[i + rows])
            inside = mid * chroma <= below + t * (above - below)
            lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
        return lo

    def paleness(self, lightness: np.ndarray, chroma: np.ndarray, hue: np.ndarray) -> np.ndarray:
        """How pale a colour is, 0..1: lighter than the cusp and little outside the boundary.

        1 up to the first of `_PALE_EXCESS` chroma units outside the boundary, falling to 0 at
        the second, and scaled by the lightness above the cusp over `_PALE_ABOVE_CUSP` of the
        range from the cusp to white.
        """
        lo, hi = _PALE_EXCESS
        cusp = self.cusp_lightness(hue)
        near = np.clip((hi - chroma + self.boundary(lightness, hue)) / (hi - lo), 0.0, 1.0)
        return near * np.clip((lightness - cusp) / (_PALE_ABOVE_CUSP * (100.0 - cusp)), 0.0, 1.0)

    def _anchor(
        self, lightness: np.ndarray, chroma: np.ndarray, hue: np.ndarray, weight: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Soft choice of a grey to fit a colour toward, and the fit toward it.

        The greys run from near black up to the cusp, each scored by how far the colour moves to
        reach the boundary toward it, a lightness miss counting `weight` times a chroma miss.
        With `paleness` the greys reach up to the colour's own lightness and the weight rises to
        `_PALE_WEIGHT`, so pale colours keep their lightness and give up chroma.
        """
        pale = self.paleness(lightness, chroma, hue)
        cusp = self.cusp_lightness(hue)
        low = _ANCHOR_LOW * cusp
        top = cusp + pale * np.maximum(lightness - cusp, 0.0)
        anchors = low + np.multiply.outer(np.linspace(0.0, 1.0, _ANCHORS), top - low)
        fits = np.minimum(
            self._fit(*np.broadcast_arrays(lightness, chroma, hue, anchors), _SEARCH_STEPS), 1.0
        )
        weight = weight + (_PALE_WEIGHT - weight) * pale
        miss = (1.0 - fits) * np.hypot(weight * (lightness - anchors), chroma)
        score = np.exp(-(miss - miss.min(axis=0)) / _ANCHOR_SOFTNESS)
        anchor = (score * anchors).sum(axis=0) / score.sum(axis=0)
        return anchor, self._fit(lightness, chroma, hue, anchor)

    def clip(self, lab: np.ndarray) -> np.ndarray:
        """Clip onto the boundary at constant hue, toward a grey chosen as in `_anchor` (weight 1)."""
        lch = lab_to_lch(lab)
        lightness, chroma, hue = np.clip(lch[..., 0], self.black, 100.0), lch[..., 1], lch[..., 2]
        anchor, fit = self._anchor(lightness, chroma, hue, 1.0)
        scale = np.minimum(fit, 1.0)
        return lch_to_lab(np.stack([anchor + scale * (lightness - anchor), scale * chroma, hue], axis=-1))

    def __call__(self, lab: np.ndarray) -> np.ndarray:
        """Compress toward a grey, turning hue toward the nearby hue that prints most chroma.

        The grey is a soft choice (see `_anchor`), a lightness miss counting half a chroma miss
        unless the colour is pale. The boundary at each hue is the widest within a few degrees;
        the more a colour that is not pale is compressed, the further its hue turns toward
        where it was found.
        """
        lch = lab_to_lch(lab)
        lightness, chroma, hue = self.to_device_lightness(lch[..., 0]), lch[..., 1], lch[..., 2]
        anchor = _ANCHOR * self.cusp_lightness(hue)
        fit = self._fit(lightness, chroma, hue, anchor, _SEARCH_STEPS)
        out = fit < 1.0 / _KNEE
        anchor[out], fit[out] = self._anchor(lightness[out], chroma[out], hue[out], _LIGHTNESS_WEIGHT)
        turn = 1.0 - self.paleness(lightness, chroma, hue)
        scale = _soft_clip(np.ones_like(chroma), fit, _KNEE)
        lightness = anchor + scale * (lightness - anchor)
        hue = hue + turn * (1.0 - scale) * self._sample(self.drift, lightness, hue)
        return lch_to_lab(np.stack([lightness, scale * chroma, hue], axis=-1))


def write_output_profile(
    colorspace: ColorSpace,
    *,
    version: Sequence[int] = (4, 4, 0),
    media_white: Sequence[float] | None = None,
    a2b_grid: int = DEFAULT_A2B_GRID,
    b2a_grid: int = DEFAULT_B2A_GRID,
    description: str | None = None,
    copyright: str = DEFAULT_COPYRIGHT,
) -> ICCWriteResult:
    """Serialize a device space as an output (printer) profile with tables for every intent.

    The space's `to_xyz`/`from_xyz` are taken as media-relative colorimetry, with `from_xyz`
    clipping into the gamut (as a separation does). A2B1/B2A1 hold them sampled over a Lab
    PCS, except that pale colours outside the gamut are clipped at constant hue keeping their
    lightness; the perceptual (and saturation) tables map the PCS lightness range onto the
    device's and compress chroma smoothly into the device gamut.

    Parameters
    ----------
    colorspace : ColorSpace
        The device space, for example a `~lcms2.spaces.PrintCMYKSpace`.
    version : tuple of int, optional
        ``(major, minor, bugfix)``, major 2 or 4. Defaults to ``(4, 4, 0)``.
    media_white : sequence of float, optional
        Absolute XYZ of the medium (paper), stored as the media white point that absolute
        colorimetric uses. Defaults to the space's ``media_white`` attribute, else D50.
    a2b_grid, b2a_grid : int, optional
        Grid points per axis of the device-to-PCS and PCS-to-device tables. Default to 17 and 33.
    description, copyright : str, optional
        Profile description and copyright text. Default to the class name and a generic notice.

    Returns
    -------
    ICCWriteResult
        The profile, with method ``'output_clut'``.

    Raises
    ------
    ValueError
        If the version is not 2 or 4.

    See Also
    --------
    write_icc_bytes : Exact or sampled profiles of any space (colour space class).

    Examples
    --------
    >>> from lcms2.icc import write_output_profile
    >>> from lcms2.spaces import PrintCMYKSpace
    >>> write_output_profile(PrintCMYKSpace(), b2a_grid=9).data[12:16]
    b'prtr'
    """
    major = int(version[0])
    if major not in (2, 4):
        raise ValueError(f"output profiles are written as ICC v2 or v4, got version {tuple(version)}")
    legacy = major == 2
    n = colorspace.n_channels
    lo, span = split_domain(colorspace.device_domain)

    def fwd(dev01: np.ndarray) -> np.ndarray:
        return xyz_to_lab(colorspace.to_xyz(from_unit(np.asarray(dev01), lo, span)))

    axis = _NeutralAxis(legacy)
    nodes = axis.decode(grid_points([(0.0, 1.0)] * 3, b2a_grid))
    dev = to_unit(colorspace.from_xyz(lab_to_xyz(nodes.reshape(-1, 3))), lo, span)
    b2a1 = np.clip(np.nan_to_num(dev), 0.0, 1.0).reshape(nodes.shape[:-1] + (n,))

    def sep(lab: np.ndarray) -> np.ndarray:
        return sample_clut(b2a1, axis.encode(lab))

    ref_black = 0.0 if legacy else float(xyz_to_lab(PRM_BLACK)[0])
    gamut = _GamutMap(fwd, sep, ref_black)
    flat, targets = b2a1.reshape(-1, n), nodes.reshape(-1, 3)
    out = np.flatnonzero(np.linalg.norm(fwd(flat) - targets, axis=-1) > _OUT_OF_GAMUT)
    lch = lab_to_lch(targets[out])
    pale = gamut.paleness(np.clip(lch[:, 0], gamut.black, 100.0), lch[:, 1], lch[:, 2])
    out, pale = out[pale > 0.0], pale[pale > 0.0, None]
    flat[out] = (1.0 - pale) * flat[out] + pale * sep(gamut.clip(targets[out]))
    b2a0 = sep(gamut(nodes))

    a2b1 = fwd(grid_points([(0.0, 1.0)] * n, a2b_grid).reshape(-1, n))
    a2b0 = a2b1.copy()
    a2b0[:, 0] = gamut.from_device_lightness(a2b0[:, 0])
    shape = (a2b_grid,) * n + (3,)

    tags = text_tags(description or f"{type(colorspace).__name__} (python-lcms2)", copyright, major)
    white = getattr(colorspace, "media_white", D50) if media_white is None else media_white
    tags[b"wtpt"] = tt.encode_XYZType([tuple(np.asarray(white, dtype=np.float64))])
    for intent, a2b, b2a in (("0", a2b0, b2a0), ("1", a2b1, b2a1), ("2", a2b0, b2a0)):
        a2b_clut = encode_lab_pcs(a2b, legacy).reshape(shape)
        tags[b"A2B" + intent.encode()] = encode_lut(major, n, False, None, a2b_clut, None)
        tags[b"B2A" + intent.encode()] = encode_lut(major, n, True, axis.curves(), b2a, None)
    raw = ICCProfile.build_bytes(
        version=version,
        device_class=CLASS_OUTPUT,
        data_colour_space=colour_space_signature(colorspace),
        pcs=CS_LAB,
        rendering_intent=0,
        pcs_illuminant=tuple(D50),
        tags=tags,
    )
    notes = [
        f"A2B/B2A over Lab PCS, grids {a2b_grid} and {b2a_grid}; device black L* {gamut.black:.2f}",
        "perceptual and saturation tables map PCS lightness onto the device range and compress chroma",
    ]
    return ICCWriteResult(raw, "output_clut", tuple(notes))
