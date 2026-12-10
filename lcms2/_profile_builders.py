"""
Constructors of :class:`lcms2.Profile` that build a profile from parameters.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from . import _lcms2
from ._builtins import resolve_white_point

if TYPE_CHECKING:
    from ._profile import Profile

__all__ = ["ProfileBuilders"]


class ProfileBuilders:
    """Mixin of the :class:`~lcms2.Profile` constructors for standard and generated profiles."""

    __slots__ = ()

    # ---- Standard profiles ----
    @classmethod
    def srgb(cls) -> Profile:
        """LittleCMS's built-in sRGB profile.

        Returns
        -------
        Profile
            An sRGB display profile.

        See Also
        --------
        Profile.rgb : A custom matrix-shaper RGB profile.

        Examples
        --------
        >>> from lcms2 import Profile
        >>> Profile.srgb().color_space
        <ColorSpaceSignature.RGB: 'RGB'>
        """
        return cls._from_handle(_lcms2.profile_create_srgb())

    @classmethod
    def lab(
        cls, white_point: Any = None, *, version: int = 4, degrees: int = 2, temperature: float | None = None
    ) -> Profile:
        """Lab identity profile (v4 or v2) relative to a white point (D50 by default).

        Parameters
        ----------
        white_point : str or sequence of float, optional
            Illuminant name or xyY of the Lab white. Defaults to D50.
        version : int, optional
            ICC major version, 4 or 2. Defaults to 4.
        degrees : {2, 10}, optional
            Observer for illuminant names. Defaults to 2.
        temperature : float, optional
            White point as a daylight colour temperature in kelvin.

        Returns
        -------
        Profile
            The Lab profile.

        See Also
        --------
        Profile.xyz : The XYZ identity profile.

        Examples
        --------
        >>> from lcms2 import Profile
        >>> Profile.lab("D65").color_space
        <ColorSpaceSignature.LAB: 'Lab'>
        """
        wp = resolve_white_point(white_point, degrees, temperature)
        return cls._from_handle(_lcms2.profile_create_lab(version, wp))

    @classmethod
    def xyz(cls) -> Profile:
        """XYZ identity profile (D50 PCS, Y = 1 for the white).

        Returns
        -------
        Profile
            The XYZ profile.

        See Also
        --------
        Profile.lab : The Lab identity profile.

        Examples
        --------
        >>> from lcms2 import Profile
        >>> Profile.xyz().color_space
        <ColorSpaceSignature.XYZ: 'XYZ'>
        """
        return cls._from_handle(_lcms2.profile_create_xyz())

    @classmethod
    def rgb(
        cls,
        white_point: Any = "D65",
        primaries: Sequence[Sequence[float]] = ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)),
        gamma: Any = 2.2,
        *,
        degrees: int = 2,
        description: str | None = None,
    ) -> Profile:
        """Matrix-shaper RGB profile.

        Parameters
        ----------
        white_point : str or sequence of float
            Illuminant name or xyY.
        primaries : three (x, y) or (x, y, Y) sequences
            Red, green and blue chromaticities.
        gamma : float, ToneCurve, (type, params) or a sequence of 3 of those
            Transfer function(s) from encoded to linear values.
        degrees : {2, 10}, optional
            Observer for illuminant names. Defaults to 2.
        description : str, optional
            Profile description text. Defaults to one naming the white point and gamma,
            such as ``"RGB (D65, gamma 2.2)"``.

        Returns
        -------
        Profile
            The RGB profile.

        Raises
        ------
        ValueError
            If ``primaries`` does not have three entries.

        See Also
        --------
        Profile.srgb : The built-in sRGB profile.
        Profile.gray : A gray profile.

        Examples
        --------
        >>> from lcms2 import Profile
        >>> Profile.rgb("D65", gamma=2.2).description
        'RGB (D65, gamma 2.2)'
        >>> p = Profile.rgb("D65", gamma=2.2, description="my RGB")
        >>> p.description, p.is_matrix_shaper
        ('my RGB', True)
        """
        wp = resolve_white_point(white_point, degrees)
        prims = tuple(tuple(float(v) for v in p) for p in primaries)
        if len(prims) != 3:
            raise ValueError(f"primaries must be (red, green, blue), got {len(prims)} entries")
        is_parametric = (
            isinstance(gamma, tuple)
            and len(gamma) == 2
            and isinstance(gamma[0], int)
            and not isinstance(gamma[1], (int, float))
        )
        curves = list(gamma) if isinstance(gamma, (list, tuple)) and not is_parametric else [gamma]
        if description is None:
            wp_name = white_point if isinstance(white_point, str) else "custom white"
            g = f"gamma {gamma:g}" if isinstance(gamma, (int, float)) else "custom curves"
            description = f"RGB ({wp_name}, {g})"
        return cls._from_handle(_lcms2.profile_create_rgb(wp, prims, curves), description)

    @classmethod
    def gray(cls, white_point: Any = "D50", gamma: Any = 2.2, *, degrees: int = 2) -> Profile:
        """Gray profile from a white point and a transfer function (gamma, ToneCurve or (type, params)).

        Parameters
        ----------
        white_point : str or sequence of float, optional
            Illuminant name or xyY. Defaults to ``"D50"``.
        gamma : float, ToneCurve or (type, params), optional
            Transfer function from encoded to linear values. Defaults to 2.2.
        degrees : {2, 10}, optional
            Observer for illuminant names. Defaults to 2.

        Returns
        -------
        Profile
            The gray profile.

        See Also
        --------
        Profile.rgb : A matrix-shaper RGB profile.

        Examples
        --------
        >>> from lcms2 import Profile
        >>> Profile.gray(gamma=2.2).channels
        1
        """
        return cls._from_handle(_lcms2.profile_create_gray(resolve_white_point(white_point, degrees), gamma))

    @classmethod
    def abstract(
        cls,
        brightness: float = 0.0,
        contrast: float = 1.0,
        hue: float = 0.0,
        saturation: float = 0.0,
        *,
        temp_src: int = 0,
        temp_dst: int = 0,
        lut_points: int = 17,
    ) -> Profile:
        """Abstract Lab profile adjusting brightness, contrast, hue, saturation and white temperature.

        Parameters
        ----------
        brightness : float, optional
            Brightness offset. Defaults to 0.0.
        contrast : float, optional
            Contrast multiplier. Defaults to 1.0.
        hue : float, optional
            Hue rotation in degrees. Defaults to 0.0.
        saturation : float, optional
            Saturation offset. Defaults to 0.0.
        temp_src : int, optional
            Source white temperature in kelvin; 0 disables the adjustment. Defaults to 0.
        temp_dst : int, optional
            Destination white temperature in kelvin; 0 disables the adjustment. Defaults to 0.
        lut_points : int, optional
            Lookup table grid points per dimension. Defaults to 17.

        Returns
        -------
        Profile
            The abstract profile.

        See Also
        --------
        Profile.linearization : A per-channel curve device link.

        Examples
        --------
        >>> from lcms2 import Profile
        >>> Profile.abstract(contrast=1.2).device_class
        <DeviceClass.ABSTRACT: 'abstract'>
        """
        return cls._from_handle(
            _lcms2.profile_create_bchsw(lut_points, brightness, contrast, hue, saturation, temp_src, temp_dst)
        )

    @classmethod
    def ink_limiting(cls, limit: float = 300.0, color_space: str = "CMYK") -> Profile:
        """CMYK device link limiting total ink coverage to ``limit`` percent.

        Parameters
        ----------
        limit : float, optional
            Maximum total ink coverage in percent. Defaults to 300.0.
        color_space : str, optional
            ``"CMYK"`` or ``"CMY"``. Defaults to ``"CMYK"``.

        Returns
        -------
        Profile
            The device link profile.

        Raises
        ------
        CMSError
            If the colour space is not supported.

        See Also
        --------
        Profile.cmyk : A CMYK output profile with an ink limit and black generation.
        Profile.linearization : A per-channel curve device link.

        Examples
        --------
        >>> from lcms2 import Profile
        >>> Profile.ink_limiting(280).device_class
        <DeviceClass.LINK: 'link'>
        """
        return cls._from_handle(_lcms2.profile_create_ink_limiting(color_space, limit))

    @classmethod
    def cmyk(
        cls,
        condition: str = "Coated CMYK",
        *,
        tac: float | None = None,
        gcr: float | None = None,
        black_start: float | None = None,
        black_max: float | None = None,
        version: int = 4,
        **model: Any,
    ) -> Profile:
        """CMYK output profile of a press, with total ink limit and black generation.

        Builds a `lcms2.spaces.PrintCMYKSpace` and writes it as an output ('prtr') profile with
        A2B and B2A tables for the perceptual, relative colorimetric and saturation intents.

        Parameters
        ----------
        condition : str, optional
            Print condition the ink model and defaults come from, ``"Coated CMYK"`` or
            ``"Uncoated CMYK"`` (approximations of ISO 12647-2, not FOGRA data). Defaults to
            ``"Coated CMYK"``.
        tac : float, optional
            Total ink limit in percent. Defaults to the condition's (330 coated, 300 uncoated).
        gcr : float, optional
            Grey component replacement, 0..1; 1 prints neutrals in black only. Defaults to the
            condition's (0.5).
        black_start : float, optional
            Grey level, in percent black, where black generation starts. Defaults to the condition's.
        black_max : float, optional
            Most black ink in percent. Defaults to the condition's (95).
        version : int, optional
            ICC version, 2 or 4. Defaults to 4.
        **model
            Further `~lcms2.spaces.PrintCMYKSpace` settings: ``primaries`` (measured paper,
            solid and overprint Lab), ``tvi``, ``yule_nielsen``.

        Returns
        -------
        Profile
            The output profile.

        Raises
        ------
        ValueError
            For an unknown condition or settings out of range.

        See Also
        --------
        Profile.ink_limiting : An ink limiting CMYK to CMYK device link.
        lcms2.spaces.PrintCMYKSpace : The ink model and separation.

        Examples
        --------
        >>> from lcms2 import Profile
        >>> p = Profile.cmyk(tac=300, gcr=1.0)
        >>> p.device_class, bool(p.tac <= 300.5)
        (<DeviceClass.OUTPUT: 'output'>, True)
        """
        from .spaces import PrintCMYKSpace

        space = PrintCMYKSpace(
            condition, tac=tac, gcr=gcr, black_start=black_start, black_max=black_max, **model
        )
        return cls.from_bytes(space.to_icc_profile(version=version)["bytes"])

    @classmethod
    def linearization(cls, curves: Sequence[Any], color_space: str = "RGB") -> Profile:
        """Device link applying one curve (gamma, ToneCurve or (type, params)) per channel.

        Parameters
        ----------
        curves : sequence of float, ToneCurve or (type, params)
            One transfer function per channel.
        color_space : str, optional
            Colour space of the link. Defaults to ``"RGB"``.

        Returns
        -------
        Profile
            The device link profile.

        Raises
        ------
        CMSError
            If the colour space or curves are not supported.

        See Also
        --------
        Profile.ink_limiting : A CMYK ink limiting device link.

        Examples
        --------
        >>> from lcms2 import Profile
        >>> Profile.linearization([2.2, 2.2, 2.2]).device_class
        <DeviceClass.LINK: 'link'>
        """
        return cls._from_handle(_lcms2.profile_create_linearization(color_space, list(curves)))
