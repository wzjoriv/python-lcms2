"""
ICC profiles.
"""

from __future__ import annotations

import datetime
import os
import threading
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import DTypeLike

from . import _lcms2
from ._builtins import builtin_names, create_builtin, lookup_builtin, resolve_white_point
from ._channels import default_channel_names
from ._constants import ColorSpaceSignature, DeviceClass, Intent
from ._device_range import default_device_domain, unpack_device_domain
from ._profile_builders import ProfileBuilders
from ._profile_data import ProfileData

if TYPE_CHECKING:
    from .icc import ICCSpace

__all__ = ["Profile"]

_INFO = {"description": 0, "manufacturer": 1, "model": 2, "copyright": 3}


def _info_property(name: str, doc: str) -> property:
    which = _INFO[name]

    def fget(self: Profile) -> str:
        return _lcms2.profile_get_info(self._handle, which)

    def fset(self: Profile, text: str) -> None:
        _lcms2.profile_set_info(self._handle, which, str(text))
        self._source_bytes = None

    return property(fget, fset, doc=doc)


class Profile(ProfileBuilders, ProfileData):
    """An ICC profile.

    Parameters
    ----------
    source : str, os.PathLike, bytes, Profile, colour space or None
        A built-in name (case-insensitive, lenient: ``"adobe rgb"``, ``"display p3"``, ``"prophoto"``;
        see :meth:`builtins`), a path to an ``.icc``/``.icm`` file, raw profile bytes, an object with
        ``to_icc_profile()`` (a ``ColorSpace``) or None for the NULL profile.
    white_point : str or sequence of float, optional
        For ``"Lab"`` only: illuminant name (``"D65"``) or xyY of the Lab white (D50 by default).
    degrees : {2, 10}, optional
        Observer for illuminant names. Defaults to 2.
    temperature : float, optional
        For ``"Lab"`` only: white point as a daylight colour temperature in kelvin.

    Raises
    ------
    FileNotFoundError
        For a string that is neither a built-in name nor an existing file.
    CMSError
        When the data is not a valid ICC profile.
    ValueError
        If ``white_point`` or ``temperature`` is given for a profile other than Lab.
    TypeError
        If ``source`` is of an unsupported type.

    See Also
    --------
    Profile.builtins : Names of the built-in profiles.
    Profile.open : Read a profile from a file.

    Examples
    --------
    >>> import lcms2
    >>> p = lcms2.Profile("sRGB")
    >>> p.color_space, p.device_class
    (<ColorSpaceSignature.RGB: 'RGB'>, <DeviceClass.DISPLAY: 'display'>)
    >>> lcms2.Profile("display p3").description
    'Display P3'
    """

    __slots__ = ("__weakref__", "_handle", "_source_space", "_source_bytes")

    def __init__(
        self,
        source: Any = None,
        *,
        white_point: Any = None,
        degrees: int = 2,
        temperature: float | None = None,
    ) -> None:
        self._handle, self._source_bytes = _open_source(source, white_point, degrees, temperature)
        self._source_space: Any = None

    # ---- Construction ----
    @classmethod
    def _from_handle(
        cls, handle: Any, description: str | None = None, source_bytes: bytes | None = None
    ) -> Profile:
        self = cls.__new__(cls)
        self._handle = handle
        self._source_space = None
        self._source_bytes = source_bytes
        if description is not None:
            self.description = description
        return self

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> Profile:
        """Read a profile file (any path, including non-ASCII ones on Windows).

        Parameters
        ----------
        path : str or os.PathLike
            Path of the ``.icc``/``.icm`` file.

        Returns
        -------
        Profile
            The loaded profile.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        CMSError
            If the file is not a valid ICC profile.

        See Also
        --------
        Profile.save : Write a profile to a file.

        Examples
        --------
        >>> import os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "p.icc")
        >>> Profile("sRGB").save(path)
        >>> Profile.open(path).color_space
        <ColorSpaceSignature.RGB: 'RGB'>
        """
        with open(path, "rb") as f:
            return cls.from_bytes(f.read())

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> Profile:
        """Parse a profile from memory.

        Parameters
        ----------
        data : bytes, bytearray or memoryview
            The raw ICC profile.

        Returns
        -------
        Profile
            The parsed profile.

        Raises
        ------
        CMSError
            If the data is not a valid ICC profile.

        See Also
        --------
        Profile.to_bytes : The inverse.

        Examples
        --------
        >>> p = Profile.from_bytes(Profile("sRGB").to_bytes())
        >>> p.description
        'sRGB built-in'
        """
        data = bytes(data)
        return cls._from_handle(_lcms2.profile_open(data), source_bytes=data)

    @classmethod
    def from_space(cls, space: Any, strict: bool = False) -> Profile:
        """An exact profile of a colour space object (anything with ``to_icc_profile()``).

        Parameters
        ----------
        space : ColorSpace
            The space; its NumPy ``to_xyz``/``from_xyz`` are traced into an exact profile.
        strict : bool, optional
            Raise :class:`~lcms2.ICCWriteError` instead of falling back to sampled lookup
            tables when the functions cannot be traced (data-dependent branching, ``float()``,
            random numbers, non-NumPy libraries). Defaults to False.

        Returns
        -------
        Profile
            The profile of the colour space.

        Raises
        ------
        ICCWriteError
            With ``strict=True``, naming the operation that prevents an exact profile.
        TypeError
            If ``space`` has no ``to_icc_profile()``.

        See Also
        --------
        Profile.space : The opposite direction, a colour space view of a profile.

        Examples
        --------
        >>> import lcms2
        >>> Profile.from_space(lcms2.spaces.get("srgb")).color_space
        <ColorSpaceSignature.RGB: 'RGB'>
        """
        make = getattr(space, "to_icc_profile", None)
        if make is None:
            raise TypeError(f"{type(space).__name__} has no to_icc_profile(); pass a ColorSpace")
        data = make(strict=True) if strict else make()
        if isinstance(data, Profile):
            return data
        if isinstance(data, dict):  # a third-party to_icc_profile() returning the former dict
            data = data["bytes"]
        data = getattr(data, "data", data)
        profile = cls.from_bytes(data)
        profile._source_space = space
        return profile

    @classmethod
    def builtin(cls, name: str) -> Profile:
        """A built-in profile by (lenient) name; see :meth:`builtins`.

        Parameters
        ----------
        name : str
            Built-in profile name, case-insensitive (``"adobe rgb"``, ``"display p3"``).

        Returns
        -------
        Profile
            The built-in profile.

        Raises
        ------
        ValueError
            If the name is unknown, listing the available names.

        See Also
        --------
        Profile.builtins : List the available names.

        Examples
        --------
        >>> Profile.builtin("display p3").description
        'Display P3'
        """
        canonical = lookup_builtin(name)
        if canonical is None:
            raise ValueError(f"unknown built-in profile {name!r}; available: {', '.join(builtin_names())}")
        return cls._from_handle(*create_builtin(canonical))

    @staticmethod
    def builtins() -> list[str]:
        """Names of the built-in profiles.

        Returns
        -------
        list of str
            The canonical built-in names.

        See Also
        --------
        Profile.builtin : Create one by name.

        Examples
        --------
        >>> "Display P3" in Profile.builtins()
        True
        """
        return builtin_names()

    # ---- Serialisation ----
    @property
    def space(self) -> ICCSpace:
        """A :class:`lcms2.spaces.ColorSpace` view of this profile (pure NumPy evaluation).

        Examples
        --------
        >>> import lcms2
        >>> lcms2.Profile("sRGB").space.n_channels
        3
        """
        from .icc import ICCSpace

        return ICCSpace(self.to_bytes())

    def to_bytes(self) -> bytes:
        """The profile as ICC bytes.

        A profile read from bytes or a file returns exactly those bytes until it is modified, so
        the result does not change when transforms are built or tags are read.

        Returns
        -------
        bytes
            The serialized profile.

        See Also
        --------
        Profile.from_bytes : The inverse.

        Examples
        --------
        >>> Profile("sRGB").to_bytes()[36:40]
        b'acsp'
        """
        if self._source_bytes is not None:
            return self._source_bytes
        return _lcms2.profile_to_bytes(self._handle)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the profile to a file.

        Parameters
        ----------
        path : str or os.PathLike
            Destination file path.

        See Also
        --------
        Profile.open : Read a profile file.

        Examples
        --------
        >>> import os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "srgb.icc")
        >>> Profile("sRGB").save(path)
        >>> os.path.getsize(path) > 0
        True
        """
        data = self.to_bytes()
        with open(path, "wb") as f:
            f.write(data)

    def __reduce__(self) -> tuple[Any, ...]:
        return (Profile.from_bytes, (self.to_bytes(),))

    def __copy__(self) -> Profile:
        return Profile.from_bytes(self.to_bytes())

    # ---- Text and header ----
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
        >>> len(Profile("sRGB").compute_id())
        16
        """
        self._source_bytes = None
        return _lcms2.profile_compute_id(self._handle)

    # ---- Conversion ----
    def transform(
        self,
        data: Any,
        to: Any,
        *,
        intent: Any = "relative",
        bpc: bool = False,
        proof: Any = None,
        gamut_check: bool = False,
        alarm: Any = None,
        optimize: bool = True,
        precision: str = "auto",
        flags: Any = None,
        out: np.ndarray | None = None,
        out_dtype: DTypeLike | None = None,
        normalized: bool = False,
    ) -> np.ndarray:
        """Convert ``data`` from this profile to ``to``; same keywords as :func:`lcms2.convert`.

        Parameters
        ----------
        data : array_like
            Values in this profile's colour space, shaped ``(..., channels)``.
        to : str, Profile or colour space
            Destination profile or colour space.
        intent : Intent or str, optional
            Rendering intent. Defaults to ``"relative"``.
        bpc : bool, optional
            Apply black point compensation. Defaults to False.
        proof : str, Profile or colour space, optional
            Soft-proofing profile. Defaults to None.
        gamut_check : bool, optional
            Mark out-of-gamut colours when proofing. Defaults to False.
        alarm : sequence of float, optional
            Gamut-check colour in output device values 0..1; see :class:`lcms2.Transform`. Defaults to None.
        optimize : bool, optional
            Allow transform optimization. Defaults to True.
        precision : str, optional
            Evaluation precision, as in :func:`lcms2.convert`. Defaults to ``"auto"``.
        flags : Flag, int or str, optional
            Extra transform flags. Defaults to None.
        out : numpy.ndarray, optional
            Array to write the result to. Defaults to None.
        out_dtype : dtype, optional
            Data type of the result. Defaults to None.
        normalized : bool, optional
            Take and return float ink (CMYK, CMY, nCLR) in 0..1 instead of 0..100. Defaults to False.

        Returns
        -------
        numpy.ndarray
            The converted values.

        Raises
        ------
        CMSError
            If LittleCMS cannot build the transform.

        See Also
        --------
        lcms2.convert : The equivalent function taking a source argument.

        Examples
        --------
        >>> Profile("sRGB").transform([255, 255, 255], "Lab").round(2) + 0.0
        array([100.,   0.,   0.])
        """
        from ._convert import convert

        return convert(
            data,
            self,
            to,
            intent=intent,
            bpc=bpc,
            proof=proof,
            gamut_check=gamut_check,
            alarm=alarm,
            optimize=optimize,
            precision=precision,
            flags=flags,
            out=out,
            out_dtype=out_dtype,
            normalized=normalized,
        )

    def __repr__(self) -> str:
        if self._handle is None:
            return "<Profile closed>"
        return f"<Profile {self.description!r} {self.color_space} {self.device_class} v{self.version:g}>"


_shared: dict[str, Profile] = {}
_shared_lock = threading.Lock()


def shared_builtin(name: str) -> Profile:
    """One cached Profile per built-in name, shared by conversions that never modify it."""
    with _shared_lock:
        profile = _shared.get(name)
        if profile is None:
            profile = _shared[name] = Profile.builtin(name)
        return profile


def _open_source(
    source: Any, white_point: Any, degrees: int, temperature: float | None
) -> tuple[Any, bytes | None]:
    if (white_point is not None or temperature is not None) and not (
        isinstance(source, str) and lookup_builtin(source) in ("Lab", "Lab v2")
    ):
        raise ValueError(
            "white_point/temperature only apply to Profile('Lab'); use Profile.rgb/gray otherwise"
        )
    if source is None:
        return _lcms2.profile_create_null(), None
    if isinstance(source, Profile):
        data = source.to_bytes()
        return _lcms2.profile_open(data), source._source_bytes
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        return _lcms2.profile_open(data), data
    if isinstance(source, str):
        name = lookup_builtin(source)
        if name in ("Lab", "Lab v2"):
            wp = resolve_white_point(white_point, degrees, temperature)
            return _lcms2.profile_create_lab(4 if name == "Lab" else 2, wp), None
        if name is not None:
            source = Profile.builtin(name)
        elif os.path.isfile(source):
            source = Profile.open(source)
        else:
            raise FileNotFoundError(
                f"{source!r} is neither a built-in profile name nor an existing file; "
                f"built-ins: {', '.join(builtin_names())}"
            )
        return source._handle, source._source_bytes
    if isinstance(source, os.PathLike):
        source = Profile.open(source)
        return source._handle, source._source_bytes
    if hasattr(source, "to_icc_profile"):
        source = Profile.from_space(source)
        return source._handle, source._source_bytes
    raise TypeError(
        f"cannot make a Profile from {type(source).__name__}; pass a built-in name, a path, bytes or a ColorSpace"
    )
