"""
Text fields and header access of :class:`lcms2.Profile`.
"""

from __future__ import annotations

import datetime
from typing import Any

import numpy as np

from . import _lcms2
from ._channels import default_channel_names
from ._constants import ColorSpaceSignature, DeviceClass, Intent
from ._device_range import default_device_domain, unpack_device_domain

__all__ = ["ProfileHeader"]

_INFO = {"description": 0, "manufacturer": 1, "model": 2, "copyright": 3}


def _info_property(name: str, doc: str) -> property:
    """A settable property for one of the profile's text fields."""
    which = _INFO[name]

    def fget(self: ProfileHeader) -> str:
        return _lcms2.profile_get_info(self._handle, which)

    def fset(self: ProfileHeader, text: str) -> None:
        _lcms2.profile_set_info(self._handle, which, str(text))
        self._source_bytes = None

    return property(fget, fset, doc=doc)


class ProfileHeader:
    """Mixin with the text and header API; the concrete class stores the capsule in ``_handle``."""

    __slots__ = ()

    _handle: Any
    _source_bytes: bytes | None

    description = _info_property("description", "Profile description text (settable).")
    manufacturer = _info_property("manufacturer", "Device manufacturer text (settable).")
    model = _info_property("model", "Device model text (settable).")
    copyright = _info_property("copyright", "Copyright text (settable).")

    @property
    def header(self) -> dict[str, Any]:
        """Raw header fields (signatures as 4-character strings)."""
        return _lcms2.profile_get_header(self._handle)

    def set_header(self, **fields: Any) -> None:
        """Change header fields in place.

        Parameters
        ----------
        **fields
            Any of ``device_class``, ``color_space``, ``pcs``, ``version``, ``rendering_intent``,
            ``flags``, ``manufacturer``, ``model``, ``attributes`` and ``profile_id``.

        Raises
        ------
        CMSError
            For an unknown field or invalid value.

        See Also
        --------
        Profile.header : The current header fields.

        Examples
        --------
        >>> from lcms2 import Profile
        >>> p = Profile("sRGB")
        >>> p.set_header(version=2.1)
        >>> p.version
        2.1
        """
        _lcms2.profile_set_header(self._handle, **fields)
        self._source_bytes = None

    @property
    def color_space(self) -> ColorSpaceSignature | str:
        """Data colour space (``"RGB"``, ``"CMYK"``, ``"Lab"`` ...)."""
        return ColorSpaceSignature.from_signature(self.header["color_space"])

    @property
    def pcs(self) -> ColorSpaceSignature | str:
        """Profile connection space (``"XYZ"`` or ``"Lab"``)."""
        return ColorSpaceSignature.from_signature(self.header["pcs"])

    @property
    def device_class(self) -> DeviceClass | str:
        """Profile class (``display``, ``output``, ``link`` ...)."""
        return DeviceClass.from_signature(self.header["device_class"])

    @device_class.setter
    def device_class(self, value: DeviceClass | str) -> None:
        sig = value.signature if isinstance(value, DeviceClass) else DeviceClass(value).signature
        self.set_header(device_class=sig)

    @property
    def version(self) -> float:
        """ICC version, e.g. 4.3 or 2.1 (settable)."""
        return round(self.header["version"], 2)

    @version.setter
    def version(self, value: float) -> None:
        self.set_header(version=float(value))

    @property
    def channels(self) -> int:
        """Number of channels of the data colour space."""
        return self.header["channels"]

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Names of the data colour space channels, in channel order.

        The names in the ``clrt`` colorant table when it lists one per channel, otherwise the
        conventional lower-case names of `color_space`: ``r, g, b``, ``c, m, y, k``, ``l, a, b``,
        ``gray`` and ``ch1`` to ``chN`` for multichannel spaces.

        Returns
        -------
        tuple of str
            One name per channel.

        Raises
        ------
        ICCParseError
            If the ``clrt`` tag is malformed.

        See Also
        --------
        Profile.colorant_table : The table with its PCS values, and the ``clro`` table of links.
        lcms2.spaces.ColorSpace.channel_names : The same for color spaces.

        Examples
        --------
        >>> import lcms2
        >>> lcms2.Profile("sRGB").channel_names
        ('r', 'g', 'b')
        """
        table = self.colorant_table()
        if table is not None and len(table) == self.channels:
            return tuple(name for name, _ in table)
        return default_channel_names(self.header["color_space"], self.channels)

    def colorant_table(self, output: bool = False) -> list[tuple[str, np.ndarray]] | None:
        """The colorant table of the device side, or of the output side of a device link.

        Parameters
        ----------
        output : bool, optional
            Read the ``clro`` table (the output colorants of a device link) instead of ``clrt``.
            Defaults to False.

        Returns
        -------
        list of tuple of (str, ndarray) or None
            ``(name, pcs)`` per colorant, `pcs` being the colorant's L*a*b* or XYZ (this profile's
            `pcs`, shape ``(3,)``), or None when the profile has no such table.

        Raises
        ------
        ICCParseError
            If the tag is malformed.

        See Also
        --------
        Profile.channel_names : The names alone.

        Examples
        --------
        >>> import lcms2
        >>> lcms2.Profile("sRGB").colorant_table() is None
        True
        """
        sig = "clro" if output else "clrt"
        if not self.has_tag(sig):
            return None
        from .icc import read_colorant_table

        return read_colorant_table(self.read_tag_raw(sig), str(self.pcs), legacy=self.version < 4)

    @property
    def device_domain(self) -> list[tuple[float, float]]:
        """Range of each data colour space channel in the float values `transform` takes.

        The ``crsD`` ranges of a generated profile when it has them. Otherwise 0 to 1, except ink
        spaces (CMY, CMYK, nCLR) at 0 to 100 percent (0 to 1 with ``normalized=True``), Lab at
        L* 0 to 100 and a*, b* -128 to 127, and XYZ at 0 to 1.99997.

        Returns
        -------
        list of tuple of float
            One ``(lo, hi)`` pair per channel.

        Raises
        ------
        ICCParseError
            If the ``crsD`` tag is malformed.

        See Also
        --------
        lcms2.spaces.ColorSpace.device_domain : The same for color spaces.

        Examples
        --------
        >>> import lcms2
        >>> lcms2.Profile("sRGB").device_domain
        [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
        >>> lcms2.Profile("Lab").device_domain[1]
        (-128.0, 127.0)
        """
        if self.has_tag("crsD"):
            return unpack_device_domain(self.read_tag_raw("crsD"), self.channels)
        return default_device_domain(self.header["color_space"], self.channels)

    @property
    def rendering_intent(self) -> Intent | int:
        """Header rendering intent (settable)."""
        v = self.header["rendering_intent"]
        try:
            return Intent(v)
        except ValueError:
            return v

    @rendering_intent.setter
    def rendering_intent(self, value: Intent | int | str) -> None:
        self.set_header(rendering_intent=int(Intent.parse(value)))

    @property
    def creation_date(self) -> datetime.datetime | None:
        """Creation date from the header."""
        d = self.header["creation_date"]
        try:
            return datetime.datetime(*d) if d else None
        except ValueError:
            return None

    @property
    def profile_id(self) -> bytes:
        """The 16-byte MD5 profile ID (zeros when unset); see :meth:`compute_id`."""
        return self.header["profile_id"]

    def compute_id(self) -> bytes:
        """Compute the MD5 profile ID, store it in the header and return it.

        Returns
        -------
        bytes
            The 16-byte profile ID.

        See Also
        --------
        Profile.profile_id : The stored ID.

        Examples
        --------
        >>> from lcms2 import Profile
        >>> len(Profile("sRGB").compute_id())
        16
        """
        self._source_bytes = None
        return _lcms2.profile_compute_id(self._handle)
