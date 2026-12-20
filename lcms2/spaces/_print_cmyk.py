"""
CMYK of a printing press: Neugebauer ink model, black generation and total ink limit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from .._constants import (
    DEFAULT_B2A_GRID,
    DEFAULT_COPYRIGHT,
    DEFAULT_ICC_VERSION,
    DEFAULT_RENDERING_INTENT,
    INK_PERCENT,
)
from .._data import CMYK_SPACES
from .._deprecation import renamed_keywords
from .._types import IntentLike
from ..colorimetry import D50, as_float_array, xyz_to_lab
from ._base import ColorSpace
from ._press import INKS, PressModel

if TYPE_CHECKING:
    from ..icc import ICCWriteResult


class PrintCMYKSpace(ColorSpace):
    """CMYK of a printing press, with ink in percent (0..100); saves as an output ('prtr') profile.

    Device to colour uses a Yule-Nielsen modified Neugebauer model of the paper, the four
    solid inks and their overprints, with a tone value increase (dot gain) curve per ink.
    Colour to device is a separation: grey component replacement chooses the black, then
    cyan, magenta and yellow are solved so that ``C + M + Y + K <= tac``; colours out of the
    gamut are clipped to the nearest printable colour. Colour values are media relative
    (the paper is the white).

    Parameters
    ----------
    condition : str, optional
        Print condition the defaults come from: ``"Coated CMYK"`` or ``"Uncoated CMYK"``
        (rows of ``lcms2/_data/cmyk_spaces.csv``). They approximate ISO 12647-2 aims; they
        are not FOGRA characterization data. Defaults to ``"Coated CMYK"``.
    primaries : mapping of str to (L, a, b), optional
        Measured absolute D50 Lab overriding entries of the condition: ``"paper"``, the solids
        ``"c"``, ``"m"``, ``"y"``, ``"k"`` and the overprints ``"my"`` (red), ``"cy"`` (green),
        ``"cm"`` (blue), ``"cmy"``. Defaults to None.
    tac : float, optional
        Total area coverage (ink limit) in percent. Defaults to the condition's (330 coated).
    gcr : float, optional
        Grey component replacement, 0 (black only where the inks run out) to 1 (neutrals in
        black ink only). Defaults to the condition's (0.5).
    black_start : float, optional
        Black level, in percent, below which no black is used; black reaches its full GCR
        amount at twice this level. Defaults to the condition's (10).
    black_max : float, optional
        Most black ink, in percent. Defaults to the condition's (95).
    tvi : sequence of float, optional
        Tone value increase at 50 % for C, M, Y and K, in percent. Defaults to the condition's.
    yule_nielsen : float, optional
        Yule-Nielsen factor n (1 is Murray-Davies); higher for papers that scatter more light
        under the dots. Defaults to the condition's (1.5 coated, 2 uncoated).
    **kwargs
        Passed to `ColorSpace`.

    Attributes
    ----------
    media_white : numpy.ndarray
        Absolute XYZ of the paper; written as the profile's media white point.

    Raises
    ------
    ValueError
        For an unknown condition or primary name, or settings out of range.

    See Also
    --------
    CMYKSpace : Formula CMYK over sRGB, not an ink model.
    lcms2.Profile.cmyk : The output profile of a press in one call.

    Examples
    --------
    >>> from lcms2.spaces import PrintCMYKSpace, srgb
    >>> press = PrintCMYKSpace(tac=300, gcr=1.0, black_start=0)
    >>> ink = press.from_xyz(srgb.to_xyz([0.5, 0.5, 0.5]))
    >>> ink.round(0).tolist()
    [0.0, 0.0, 0.0, 65.0]
    """

    name = "print-cmyk"
    n_channels = 4
    icc_colour_space_signature = b"CMYK"
    device_domain = [(0.0, INK_PERCENT)] * 4
    has_rendering_intents = True

    def __init__(
        self,
        condition: str = "Coated CMYK",
        *,
        primaries: Mapping[str, Sequence[float]] | None = None,
        tac: float | None = None,
        gcr: float | None = None,
        black_start: float | None = None,
        black_max: float | None = None,
        tvi: Sequence[float] | None = None,
        yule_nielsen: float | None = None,
        **kwargs: Any,
    ):
        if condition not in CMYK_SPACES:
            raise ValueError(f"unknown print condition {condition!r}; known: {', '.join(CMYK_SPACES)}")
        base = CMYK_SPACES[condition]
        prim = dict(base["primaries"])
        unknown = set(primaries or {}) - set(INKS)
        if unknown:
            raise ValueError(f"unknown primaries {sorted(unknown)}; known: {', '.join(INKS)}")
        prim.update(primaries or {})
        self.condition = condition
        self.tac = float(base["tac"] if tac is None else tac)
        self.gcr = float(base["gcr"] if gcr is None else gcr)
        self.black_start = float(base["black_start"] if black_start is None else black_start)
        self.black_max = float(base["black_max"] if black_max is None else black_max)
        self.tvi = tuple(float(v) for v in (base["tvi"] if tvi is None else tvi))
        self.yule_nielsen = float(base["yule_nielsen"] if yule_nielsen is None else yule_nielsen)
        if not 0.0 <= self.gcr <= 1.0:
            raise ValueError(f"gcr must be in 0..1, got {self.gcr}")
        if not 100.0 <= self.tac <= 400.0:
            raise ValueError(f"tac must be in 100..400 percent, got {self.tac}")
        if not 0.0 <= self.black_start < 100.0 or not 0.0 < self.black_max <= 100.0:
            raise ValueError("black_start must be in 0..100 and black_max in (0, 100]")
        if len(self.tvi) != 4:
            raise ValueError(f"tvi needs four values (C, M, Y, K), got {len(self.tvi)}")
        self.model = PressModel(
            prim,
            self.tvi,
            self.yule_nielsen,
            self.tac / INK_PERCENT,
            self.gcr,
            self.black_start / INK_PERCENT,
            self.black_max / INK_PERCENT,
        )
        self.media_white = self.model.paper
        super().__init__(**kwargs)
        if "name" not in kwargs:
            self.name = condition

    def to_xyz(self, cmyk: np.ndarray) -> np.ndarray:
        cmyk = as_float_array(cmyk)
        flat = cmyk.reshape(-1, 4) / INK_PERCENT
        return (self.model.reflectance(flat) * D50).reshape(cmyk.shape[:-1] + (3,))

    def from_xyz(self, xyz: np.ndarray) -> np.ndarray:
        xyz = as_float_array(xyz)
        ink = self.model.separate(xyz_to_lab(xyz.reshape(-1, 3))) * INK_PERCENT
        return ink.reshape(xyz.shape[:-1] + (4,))

    @renamed_keywords("PrintCMYKSpace.to_icc_profile", rendering_intent="intent")
    def to_icc_profile(
        self,
        path: str | None = None,
        *,
        version: int | tuple = DEFAULT_ICC_VERSION,
        intent: IntentLike = DEFAULT_RENDERING_INTENT,
        grid_size: int | None = None,
        description: str | None = None,
        copyright: str = DEFAULT_COPYRIGHT,
        force_clut: bool = False,
        strict: bool = False,
        **kwargs: Any,
    ) -> ICCWriteResult:
        """Write this press as an ICC output profile with tables for every rendering intent.

        Parameters
        ----------
        path : str, optional
            File to write the profile to.
        version : int or tuple of int, optional
            ``2`` or ``4`` (or a ``(major, minor, bugfix)`` revision). Defaults to 4.
        intent : Intent, int or str, optional
            Accepted for compatibility; the profile carries tables for every intent. Defaults to
            relative colorimetric.
        grid_size : int, optional
            Grid points per axis of the Lab to CMYK tables. Defaults to 33.
        description : str, optional
            Profile description text. Defaults to the print condition with its settings.
        copyright : str, optional
            Profile copyright text. Defaults to a generic notice.
        force_clut : bool, optional
            Accepted for compatibility; an ink model is always written as tables. Defaults to False.
        strict : bool, optional
            Accepted for compatibility; True raises, as an ink model has no exact representation.
            Defaults to False.
        **kwargs
            Other `ColorSpace.to_icc_profile` options; ignored.

        Returns
        -------
        ICCWriteResult
            The profile, with method ``'output_clut'``.

        Raises
        ------
        ICCWriteError
            With ``strict=True``.
        ValueError
            If the version is not 2 or 4.

        See Also
        --------
        lcms2.icc.write_output_profile : The writer used.

        Examples
        --------
        >>> from lcms2.spaces import PrintCMYKSpace
        >>> PrintCMYKSpace().to_icc_profile(grid_size=9).method
        'output_clut'
        """
        from ..icc import ICCWriteError, normalize_icc_version, write_output_profile

        if strict:
            raise ICCWriteError("cannot write an exact profile: an ink model separates by iteration")
        if description is None:
            description = (
                f"{self.condition} (TAC {self.tac:g}%, GCR {self.gcr:g}, python-lcms2 approximation)"
            )
        result = write_output_profile(
            self,
            version=normalize_icc_version(version),
            b2a_grid=grid_size or DEFAULT_B2A_GRID,
            description=description,
            copyright=copyright,
        )
        if path is not None:
            with open(path, "wb") as f:
                f.write(result.data)
        return result


print_cmyk = PrintCMYKSpace()

__all__ = ["PrintCMYKSpace", "print_cmyk"]
