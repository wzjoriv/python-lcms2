"""
Tag access, tag readers and capability queries of :class:`lcms2.Profile`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _lcms2
from ._constants import Intent
from ._profile_meta import ProfileMetadata, locale_key, parse_locale, text_tag

if TYPE_CHECKING:
    from ._gamut import Gamut

__all__ = ["ProfileData"]

_DIRECTIONS = {"input": 0, "output": 1, "proof": 2}


def _wrap_curve(cap: Any) -> Any:
    """A `ToneCurve` wrapping the curve capsule `cap`."""
    from ._curves import ToneCurve

    return ToneCurve._from_handle(cap)


def _direction(direction: str | int) -> int:
    if isinstance(direction, int):
        return direction
    try:
        return _DIRECTIONS[direction.lower()]
    except KeyError:
        raise ValueError(f"direction must be 'input', 'output' or 'proof', got {direction!r}") from None


class ProfileData:
    """Mixin with the tag-level API; the concrete class stores the capsule in ``_handle``."""

    __slots__ = ()
    _handle: Any
    _source_bytes: bytes | None
    _source_space: Any

    # ---- Tags ----
    @property
    def tags(self) -> list[str]:
        """Tag signatures present in the profile (4-character strings)."""
        return _lcms2.profile_tags(self._handle)

    def has_tag(self, sig: str) -> bool:
        """Whether the profile has tag ``sig``.

        Parameters
        ----------
        sig : str
            The 4-character tag signature, such as ``"wtpt"``.

        Returns
        -------
        bool
            True if the tag is present.

        See Also
        --------
        ProfileData.read_tag_raw : Read the tag data.

        Examples
        --------
        >>> import lcms2
        >>> lcms2.Profile("sRGB").has_tag("wtpt")
        True
        """
        return _lcms2.profile_is_tag(self._handle, sig)

    def read_tag_raw(self, sig: str) -> bytes:
        """Serialised tag data including its 8-byte type header.

        Parameters
        ----------
        sig : str
            The 4-character tag signature.

        Returns
        -------
        bytes
            The raw tag data.

        Raises
        ------
        KeyError
            If the tag is absent.

        See Also
        --------
        ProfileData.write_tag_raw : Store raw tag data.

        Examples
        --------
        >>> import lcms2
        >>> lcms2.Profile("sRGB").read_tag_raw("wtpt")[:4]
        b'XYZ '
        """
        return _lcms2.profile_read_raw_tag(self._handle, sig)

    def write_tag_raw(self, sig: str, data: bytes) -> None:
        """Store raw tag data (with its type header) under ``sig``.

        Parameters
        ----------
        sig : str
            The 4-character tag signature.
        data : bytes
            Tag data including its type header.

        See Also
        --------
        ProfileData.read_tag_raw : Read raw tag data.

        Examples
        --------
        >>> import lcms2
        >>> p = lcms2.Profile("sRGB")
        >>> p.write_tag_raw("wtpt", p.read_tag_raw("wtpt"))
        >>> p.has_tag("wtpt")
        True
        """
        _lcms2.profile_write_raw_tag(self._handle, sig, data)
        self._handle = _lcms2.profile_open(_lcms2.profile_to_bytes(self._handle))
        self._source_space = None
        self._source_bytes = None

    # ---- Metadata and text ----
    @property
    def metadata(self) -> ProfileMetadata:
        """The ``meta`` tag as a live, ``dict``-like mapping of strings (settable).

        Item assignment, ``del``, ``update()`` and assigning a whole mapping all write the tag at
        once; :meth:`to_bytes` and :meth:`save` keep it. An empty mapping removes the tag. Only the
        name/value strings are handled, not the optional localised display names.

        Examples
        --------
        >>> import lcms2
        >>> p = lcms2.Profile("sRGB")
        >>> p.metadata = {"Look": "warm", "Camera": "X100"}
        >>> p.metadata["Look"]
        'warm'
        >>> del p.metadata["Look"]
        >>> dict(p.metadata)
        {'Camera': 'X100'}
        """
        return ProfileMetadata(self)

    @metadata.setter
    def metadata(self, items: Mapping[str, str]) -> None:
        ProfileMetadata(self)._store(dict(items))

    def translations(self, field: str = "description") -> dict[str, str]:
        """Every translation of a text field, keyed by language.

        The :attr:`description`, :attr:`manufacturer`, :attr:`model` and :attr:`copyright`
        properties read and write one (English) text; this reads them all.

        Parameters
        ----------
        field : {"description", "manufacturer", "model", "copyright"}, optional
            The text field. Defaults to ``"description"``.

        Returns
        -------
        dict of str to str
            Text by ``"ll-CC"`` key (``"en-US"``), ``"ll"`` when no country is set and ``""``
            when no language is; empty when the field is absent.

        Raises
        ------
        ValueError
            For an unknown field.

        See Also
        --------
        ProfileData.set_translations : Write several translations.

        Examples
        --------
        >>> import lcms2
        >>> lcms2.Profile("sRGB").translations("copyright")
        {'en-US': 'No copyright, use freely'}
        """
        items = _lcms2.profile_get_translations(self._handle, text_tag(field))
        return {locale_key(lang, country): text for lang, country, text in items}

    def set_translations(self, field: str, translations: Mapping[str, str]) -> None:
        """Replace a text field with one or more translations.

        Readers pick the translation matching their language and fall back to the first one, so
        list the default (usually ``"en-US"``) first. Version 4 profiles keep every translation;
        version 2 text types hold a single text, so a v2 profile keeps the first only.

        Parameters
        ----------
        field : {"description", "manufacturer", "model", "copyright"}
            The text field.
        translations : mapping of str to str
            Text by ``"ll-CC"`` or ``"ll"`` key (ISO 639-1 language, ISO 3166 country), as returned
            by :meth:`translations`.

        Raises
        ------
        ValueError
            For an unknown field, a malformed key or an empty mapping.

        See Also
        --------
        ProfileData.translations : Read them back.

        Examples
        --------
        >>> import lcms2
        >>> p = lcms2.Profile("sRGB")
        >>> p.set_translations("description", {"en-US": "My sRGB", "de-DE": "Mein sRGB"})
        >>> p.description, p.translations()["de-DE"]
        ('My sRGB', 'Mein sRGB')
        """
        sig = text_tag(field)
        items = [(*parse_locale(key), str(text)) for key, text in dict(translations).items()]
        if not items:
            raise ValueError("set_translations needs at least one translation")
        _lcms2.profile_set_translations(self._handle, sig, items)
        self._source_bytes = None

    def _xyz(self, sig: str) -> np.ndarray | None:
        v = _lcms2.profile_read_xyz(self._handle, sig)
        return None if v is None else np.array(v)

    @property
    def media_white_point(self) -> np.ndarray | None:
        """XYZ of the media white point tag, or None."""
        return self._xyz("wtpt")

    @property
    def luminance(self) -> np.ndarray | None:
        """XYZ of the luminance tag (cd/m²), or None."""
        return self._xyz("lumi")

    @property
    def colorants(self) -> np.ndarray | None:
        """3x3 array of the rXYZ, gXYZ, bXYZ rows, or None when not a matrix-shaper."""
        rows = [self._xyz(s) for s in ("rXYZ", "gXYZ", "bXYZ")]
        return None if any(r is None for r in rows) else np.array(rows)

    @property
    def chromatic_adaptation(self) -> np.ndarray | None:
        """The ``chad`` 3x3 matrix, or None."""
        m = _lcms2.profile_read_chad(self._handle)
        return None if m is None else np.array(m)

    @property
    def trc(self) -> dict[str, Any]:
        """Tone curves by tag (``rTRC``, ``gTRC``, ``bTRC``, ``kTRC``) that are present."""
        out = {}
        for sig in ("rTRC", "gTRC", "bTRC", "kTRC"):
            c = _lcms2.profile_read_trc(self._handle, sig)
            if c is not None:
                out[sig] = _wrap_curve(c)
        return out

    @property
    def named_colors(self) -> list[tuple] | None:
        """Named colours ``(name, prefix, suffix, pcs, colorants)`` or None."""
        return _lcms2.profile_named_colors(self._handle)

    # ---- Capabilities ----
    @property
    def is_matrix_shaper(self) -> bool:
        """Whether the profile is a matrix-shaper."""
        return _lcms2.profile_is_matrix_shaper(self._handle)

    def is_clut(self, intent: Any = "perceptual", direction: str = "input") -> bool:
        """Whether ``intent`` is implemented by a CLUT in ``direction`` (input/output/proof).

        Parameters
        ----------
        intent : Intent or str, optional
            Rendering intent. Defaults to ``"perceptual"``.
        direction : {"input", "output", "proof"}, optional
            Direction of use. Defaults to ``"input"``.

        Returns
        -------
        bool
            True if a lookup table implements the intent.

        Raises
        ------
        ValueError
            For an unknown intent or direction.

        See Also
        --------
        ProfileData.is_intent_supported : Whether any implementation exists.

        Examples
        --------
        >>> import lcms2
        >>> lcms2.Profile("sRGB").is_clut()
        False
        """
        return _lcms2.profile_is_clut(self._handle, int(Intent.parse(intent)), _direction(direction))

    def is_intent_supported(self, intent: Any, direction: str = "input") -> bool:
        """Whether the profile implements ``intent`` in ``direction`` (input/output/proof).

        Parameters
        ----------
        intent : Intent or str
            Rendering intent.
        direction : {"input", "output", "proof"}, optional
            Direction of use. Defaults to ``"input"``.

        Returns
        -------
        bool
            True if the intent is implemented.

        Raises
        ------
        ValueError
            For an unknown intent or direction.

        See Also
        --------
        ProfileData.is_clut : Whether a lookup table implements it.

        Examples
        --------
        >>> import lcms2
        >>> lcms2.Profile("sRGB").is_intent_supported("relative")
        True
        """
        return _lcms2.profile_is_intent_supported(
            self._handle, int(Intent.parse(intent)), _direction(direction)
        )

    @property
    def supported_intents(self) -> list[Intent]:
        """ICC intents the profile implements as input or output."""
        h = self._handle
        return [
            i
            for i in list(Intent)[:4]
            if _lcms2.profile_is_intent_supported(h, int(i), 0)
            or _lcms2.profile_is_intent_supported(h, int(i), 1)
        ]

    @property
    def tac(self) -> float:
        """Total area coverage (max ink sum, percent) of an output profile; 0 when not applicable."""
        return _lcms2.profile_detect_tac(self._handle)

    def black_point(self, intent: Any = "perceptual", *, destination: bool = False) -> np.ndarray | None:
        """Detected black point XYZ (Y = 1 white) or None.

        Parameters
        ----------
        intent : Intent or str, optional
            Rendering intent. Defaults to ``"perceptual"``.
        destination : bool, optional
            Detect the black point as a destination profile. Defaults to False.

        Returns
        -------
        numpy.ndarray or None
            The XYZ black point, or None if it cannot be determined.

        Raises
        ------
        ValueError
            For an unknown intent.

        Examples
        --------
        >>> import lcms2
        >>> bp = lcms2.Profile("sRGB").black_point("relative")
        >>> bool(bp[1] < 0.01)
        True
        """
        v = _lcms2.profile_detect_black_point(self._handle, int(Intent.parse(intent)), 0, destination)
        return None if v is None else np.array(v)

    def estimate_gamma(self, precision: float = 0.01) -> float:
        """Estimate the gamma of an RGB profile from the lightness of its grey axis.

        Useful to tell a "gamma 2.2" or "gamma 1.8" profile from a linear one, whatever its tags
        look like (matrix-shaper or lookup tables).

        Parameters
        ----------
        precision : float, optional
            Maximum acceptable mean error. When no single gamma reaches it (as for sRGB, which is
            not a pure power law), the tolerance is relaxed step by step up to 0.5, as in
            :meth:`ToneCurve.estimate_gamma`. Defaults to 0.01.

        Returns
        -------
        float
            The estimated gamma.

        Raises
        ------
        ValueError
            If the profile is not an RGB input, display, output or colour space profile.
        CMSError
            If no gamma fits within the relaxed tolerance.

        See Also
        --------
        ToneCurve.estimate_gamma : The same for a single curve.

        Examples
        --------
        >>> import lcms2
        >>> round(lcms2.Profile.rgb(gamma=1.8).estimate_gamma(), 2)
        1.8
        >>> round(lcms2.Profile("sRGB").estimate_gamma(), 1)
        2.2
        """
        if self.header["color_space"] != "RGB " or self.header["device_class"] in ("link", "abst", "nmcl"):
            raise ValueError(
                f"estimate_gamma needs an RGB device profile, not {self.header['color_space'].strip()} "
                f"{self.header['device_class']}"
            )
        tol = float(precision)
        while True:
            try:
                return _lcms2.profile_detect_gamma(self._handle, tol)
            except _lcms2.LCMSError:
                if tol >= 0.5:
                    raise
                tol = min(tol * 2.0, 0.5)

    def gamut(self, intent: Any = "relative", *, steps: int | None = None) -> Gamut:
        """The gamut of a device profile, for fast "can this device show this colour?" tests.

        Device values on a grid of ``steps`` per channel are converted to Lab with ``intent`` and
        their outer surface becomes a :class:`~lcms2.Gamut`.

        Parameters
        ----------
        intent : Intent or str, optional
            Rendering intent from the device to Lab. Defaults to ``"relative"``.
        steps : int, optional
            Grid points per channel. Defaults to 33 for RGB, 17 for CMYK and 9 otherwise.

        Returns
        -------
        Gamut
            The gamut; test colours with :meth:`Gamut.contains`.

        Raises
        ------
        ValueError
            For a gray, device link, abstract or PCS (Lab, XYZ) profile, or ``steps`` below 2.

        See Also
        --------
        Gamut : Build a gamut from any Lab colours.
        Transform : ``gamut_check=True`` marks out-of-gamut colours when proofing.

        Examples
        --------
        >>> import lcms2
        >>> srgb = lcms2.Profile("sRGB").gamut()
        >>> srgb.contains([[60, 20, 20], [60, 0, -120]]).tolist()
        [True, False]
        """
        from ._convert import convert
        from ._gamut import Gamut

        cls = self.header["device_class"]
        space = str(self.header["color_space"]).strip()
        n = self.header["channels"]
        if cls in ("link", "abst", "nmcl") or space in ("Lab", "XYZ") or n < 2:
            raise ValueError(
                f"gamut() needs a colour device profile (RGB, CMYK, ...), not a {space} {cls} profile"
            )
        steps = int(steps) if steps is not None else {3: 33, 4: 17}.get(n, 9)
        if steps < 2:
            raise ValueError(f"steps must be at least 2, got {steps}")
        axis = np.linspace(0.0, 1.0, steps)
        grid = np.stack(np.meshgrid(*([axis] * n), indexing="ij"), axis=-1).reshape(-1, n)
        surface = grid[np.any((grid == 0.0) | (grid == 1.0), axis=1)]
        return Gamut(convert(surface, self, "Lab", intent=intent, normalized=True))
