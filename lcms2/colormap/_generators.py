"""
Generators for sequential, diverging, cyclic and qualitative colormaps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .._parse import parse_color
from ..spaces import oklab, srgb
from ._build import oklab_to_lch, oklch_to_srgb

if TYPE_CHECKING:
    from ._colormap import Colormap

_DEGREES = 360.0
_N_COLORS = 256
_CENTER = "#f2f2f2"
_END_LIGHTNESS = 0.4
_END_CHROMA = 0.14
_MIN_END_CHROMA = 0.04
_ALTERNATE_ABOVE = 6
_LIGHTNESS_STEP = 0.07


def _hue_chroma(value: Any) -> tuple[float, float | None, float | None]:
    """Hue (degrees) of a number or colour, plus its OKLab chroma and lightness if a colour."""
    if isinstance(value, (int, float, np.floating, np.integer)):
        return float(value), None, None
    lch = oklab_to_lch(srgb.transform(parse_color(value)[:3], oklab))
    return float(lch[2] * _DEGREES), float(lch[1]), float(lch[0])


def _check_n(n: int) -> None:
    if n < 2:
        raise ValueError(f"n must be at least 2, got {n}")


class GeneratorsMixin:
    """Perceptually designed colormap generators for `Colormap`."""

    __slots__ = ()

    @classmethod
    def sequential(
        cls,
        hue_start: Any,
        hue_end: Any = None,
        *,
        lightness: tuple[float, float] = (0.15, 0.97),
        chroma: float = 0.12,
        n: int = _N_COLORS,
        name: str | None = None,
    ) -> Colormap:
        """A lightness ramp in OKLCh with monotonic lightness.

        Parameters
        ----------
        hue_start : float or colour
            Starting hue in degrees (0 red, 90 yellow, 145 green, 250 blue), or a colour
            whose hue is used.
        hue_end : float or colour, optional
            Final hue; the hue sweeps linearly from `hue_start` to `hue_end` (the numbers
            are used as given, so ``260`` to ``-100`` goes the other way round). Defaults to
            a single hue.
        lightness : tuple of float, optional
            OKLab lightness at the two ends; ``(0.97, 0.15)`` gives a dark-high map.
            Defaults to ``(0.15, 0.97)``.
        chroma : float, optional
            Peak OKLCh chroma, reduced where sRGB cannot reach it. Defaults to 0.12.
        n : int, optional
            Number of samples. Defaults to 256.
        name : str, optional
            Display name. Defaults to ``"sequential-<hue>"``.

        Returns
        -------
        Colormap
            The generated colormap.

        Raises
        ------
        ValueError
            If ``n < 2``.

        See Also
        --------
        Colormap.diverging : A two-armed map with a neutral centre.

        Examples
        --------
        >>> from lcms2.colormap import Colormap
        >>> cm = Colormap.sequential(250)
        >>> cm.is_lightness_monotonic(), len(cm)
        (True, 256)
        """
        _check_n(n)
        h0 = _hue_chroma(hue_start)[0]
        h1 = h0 if hue_end is None else _hue_chroma(hue_end)[0]
        t = np.linspace(0.0, 1.0, n)
        L = lightness[0] + (lightness[1] - lightness[0]) * t
        C = chroma * (0.25 + 0.75 * np.sin(np.pi * t))
        h = (h0 + (h1 - h0) * t) / _DEGREES
        rgb = oklch_to_srgb(np.stack([L, C, np.mod(h, 1.0)], axis=-1))
        return cls(rgb, name=name or f"sequential-{h0:g}", space="oklch")

    @classmethod
    def diverging(
        cls,
        low: Any,
        high: Any,
        *,
        center: Any = _CENTER,
        n: int = _N_COLORS,
        name: str | None = None,
    ) -> Colormap:
        """A two-armed map with a neutral centre and lightness symmetric about it.

        Parameters
        ----------
        low, high : float or colour
            Hue in degrees, or a colour, for each arm. Both arms end at the same
            lightness (the mean of the two colours' lightness, or 0.4 for hues).
        center : colour or None, optional
            Midpoint colour; ``None`` picks a neutral light grey automatically.
            Defaults to ``"#f2f2f2"``.
        n : int, optional
            Number of samples. Defaults to 256.
        name : str, optional
            Display name. Defaults to ``"diverging"``.

        Returns
        -------
        Colormap
            The generated colormap.

        Raises
        ------
        ValueError
            If ``n < 2``.

        See Also
        --------
        Colormap.sequential : A single-arm lightness ramp.

        Examples
        --------
        >>> import numpy as np
        >>> from lcms2.colormap import Colormap
        >>> cm = Colormap.diverging(250, 40)
        >>> bool(np.allclose(cm.lightness(), cm.lightness()[::-1], atol=1e-6))
        True
        """
        _check_n(n)
        (hl, cl, ll), (hh, ch, lh) = _hue_chroma(low), _hue_chroma(high)
        known = [x for x in (ll, lh) if x is not None]
        end_l = float(np.mean(known)) if known else _END_LIGHTNESS
        cl = _END_CHROMA if cl is None else max(cl, _MIN_END_CHROMA)
        ch = _END_CHROMA if ch is None else max(ch, _MIN_END_CHROMA)
        ends = oklch_to_srgb(np.array([[end_l, cl, hl / _DEGREES % 1.0], [end_l, ch, hh / _DEGREES % 1.0]]))
        mid = parse_color(_CENTER if center is None else center)[:3]
        return cls.from_colors(
            [ends[0], mid, ends[1]], space="oklab", n=n, name=name or "diverging", gamut="chroma"
        )

    @classmethod
    def cyclic(
        cls,
        hue_start: float = 0.0,
        *,
        lightness: float = 0.7,
        chroma: float = 0.1,
        n: int = _N_COLORS,
        name: str | None = None,
    ) -> Colormap:
        """A constant-lightness hue wheel whose last colour wraps to the first.

        Parameters
        ----------
        hue_start : float, optional
            Hue in degrees of the first colour; the hue then rotates a full turn
            (the end point is not repeated, so the map wraps seamlessly). Defaults to 0.
        lightness : float, optional
            OKLCh lightness. Defaults to 0.7.
        chroma : float, optional
            OKLCh chroma, reduced where sRGB cannot reach it. Defaults to 0.1.
        n : int, optional
            Number of samples. Defaults to 256.
        name : str, optional
            Display name. Defaults to ``"cyclic"``.

        Returns
        -------
        Colormap
            The generated colormap.

        Raises
        ------
        ValueError
            If ``n < 2``.

        See Also
        --------
        Colormap.qualitative : Separate categorical colours.

        Examples
        --------
        >>> from lcms2.colormap import Colormap
        >>> cm = Colormap.cyclic(30)
        >>> float(cm.lightness().std()) < 0.01
        True
        """
        _check_n(n)
        h = (hue_start / _DEGREES + np.arange(n) / n) % 1.0
        rgb = oklch_to_srgb(np.stack([np.full(n, lightness), np.full(n, chroma), h], axis=-1))
        return cls(rgb, name=name or "cyclic", space="oklch")

    @classmethod
    def qualitative(
        cls,
        k: int,
        *,
        lightness: float = 0.7,
        chroma: float = 0.12,
        hue_start: float = 25.0,
        name: str | None = None,
    ) -> Colormap:
        """``k`` well-separated categorical colours.

        Hues are evenly spaced around OKLCh; beyond six colours the lightness alternates
        slightly so neighbours differ in more than hue. The result has exactly ``k``
        entries (use ``cm.colors[i]`` or ``to_matplotlib()``).

        Parameters
        ----------
        k : int
            Number of colours (at least 1).
        lightness : float, optional
            OKLCh lightness. Defaults to 0.7.
        chroma : float, optional
            OKLCh chroma. Defaults to 0.12.
        hue_start : float, optional
            Hue in degrees of the first colour. Defaults to 25.
        name : str, optional
            Display name. Defaults to ``"qualitative-<k>"``.

        Returns
        -------
        Colormap
            A colormap with exactly `k` entries.

        Raises
        ------
        ValueError
            If ``k < 1``.

        See Also
        --------
        Colormap.cyclic : A continuous hue wheel.

        Examples
        --------
        >>> from lcms2.colormap import Colormap
        >>> Colormap.qualitative(5).hex()
        ['#df7f78', '#b49e3b', '#3db691', '#50a7e2', '#b887d3']
        """
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        h = (hue_start / _DEGREES + np.arange(k) / k) % 1.0
        L = np.full(k, lightness)
        if k > _ALTERNATE_ABOVE:
            L = L + np.where(np.arange(k) % 2 == 0, _LIGHTNESS_STEP, -_LIGHTNESS_STEP)
        rgb = oklch_to_srgb(np.stack([L, np.full(k, chroma), h], axis=-1))
        return cls(rgb, name=name or f"qualitative-{k}", space="oklch")
