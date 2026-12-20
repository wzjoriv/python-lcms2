"""
ICC profiles.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import DTypeLike

from . import _lcms2
from ._builtins import builtin_names, create_builtin, lookup_builtin
from ._cube import is_cube_data, open_cube
from ._deprecation import warn_deprecated
from ._errors import UnknownProfileError
from ._names import unknown_name
from ._profile_builders import ProfileBuilders
from ._profile_data import ProfileData
from ._profile_header import ProfileHeader
from ._profile_source import open_source
from ._types import ProfileLike, WhitePointLike

if TYPE_CHECKING:
    from .icc import ICCSpace

__all__ = ["Profile"]


class Profile(ProfileBuilders, ProfileData, ProfileHeader):
    """An ICC profile.

    Parameters
    ----------
    source : str, os.PathLike, bytes, Profile, colour space or None
        A built-in name (case-insensitive, lenient: ``"adobe rgb"``, ``"display p3"``, ``"prophoto"``;
        see :meth:`names`), a path to an ``.icc``/``.icm`` file or a ``.cube`` 3D LUT (see
        :meth:`from_cube`), raw profile bytes, an object with ``to_icc_profile()`` (a
        ``ColorSpace``) or None for the NULL profile.
    white_point : str or sequence of float, optional
        For ``"Lab"`` only: illuminant name (``"D65"``) or xyY of the Lab white (D50 by default).
    degrees : {2, 10}, optional
        Observer for illuminant names. Defaults to 2.
    temperature : float, optional
        For ``"Lab"`` only: white point as a daylight colour temperature in kelvin.

    Raises
    ------
    UnknownProfileError
        For a string that is neither a built-in name nor an existing file; a subclass of both
        :class:`~lcms2.UnknownNameError` and :class:`FileNotFoundError`.
    CMSError
        When the data is not a valid ICC profile.
    ValueError
        If ``white_point`` or ``temperature`` is given for a profile other than Lab.
    TypeError
        If ``source`` is of an unsupported type.

    See Also
    --------
    Profile.names : Names of the built-in profiles.
    Profile.load : Read a profile from a file.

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
        source: ProfileLike = None,
        *,
        white_point: WhitePointLike | None = None,
        degrees: int = 2,
        temperature: float | None = None,
    ) -> None:
        self._handle, self._source_bytes = open_source(Profile, source, white_point, degrees, temperature)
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
    def load(cls, path: str | os.PathLike[str]) -> Profile:
        """Read a profile file (any path, including non-ASCII ones on Windows).

        A ``.cube`` 3D LUT (recognised by its extension or its content) becomes an RGB device
        link, as with :meth:`from_cube`. :meth:`open` is the same method under its earlier name.

        Parameters
        ----------
        path : str or os.PathLike
            Path of the ``.icc``/``.icm`` or ``.cube`` file.

        Returns
        -------
        Profile
            The loaded profile.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        CMSError
            If the file is not a valid ICC profile or ``.cube`` LUT.

        See Also
        --------
        Profile.save : Write a profile to a file.
        Profile.from_cube : Read a ``.cube`` LUT from a path or from memory.

        Examples
        --------
        >>> import os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "p.icc")
        >>> _ = Profile("sRGB").save(path)
        >>> Profile.load(path).color_space
        <ColorSpaceSignature.RGB: 'RGB'>
        """
        with open(path, "rb") as f:
            data = f.read()
        if os.fspath(path).lower().endswith(".cube") or is_cube_data(data):
            return cls._from_handle(open_cube(path))
        return cls.from_bytes(data)

    @classmethod
    def from_cube(cls, source: str | os.PathLike[str] | bytes | bytearray | memoryview) -> Profile:
        """An RGB device link from a ``.cube`` 3D LUT (a colour grading "look").

        The LUT's ``TITLE`` becomes the :attr:`description`. Apply it with
        ``lcms2.Transform(profile)(image)``, follow it with a conversion as in
        ``lcms2.Transform([lut, "sRGB", "Display P3"])`` (the look is graded in sRGB, the result
        shown on a P3 display), or save it as an ICC device link.
        ``Profile("look.cube")`` and :meth:`load` read ``.cube`` files too.

        Parameters
        ----------
        source : str, os.PathLike, bytes, bytearray or memoryview
            Path of the ``.cube`` file, or its content as bytes. ``LUT_3D_SIZE`` (2 to 65),
            ``LUT_1D_SIZE`` shapers, ``DOMAIN_MIN``/``DOMAIN_MAX`` and ``TITLE`` are supported.

        Returns
        -------
        Profile
            A version 4.4 RGB to RGB device link. The grid is stored with 16-bit precision, and
            output values outside 0..1 are clipped.

        Raises
        ------
        FileNotFoundError
            If the path does not exist.
        CMSError
            If the content is not a valid ``.cube`` LUT.

        See Also
        --------
        Transform.to_cube : Write a transform as a ``.cube`` LUT.

        Examples
        --------
        >>> import numpy as np, lcms2
        >>> rows = [f"{r * 0.5} {g} {b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)]  # halve red
        >>> text = "\\n".join(["LUT_3D_SIZE 2", *rows]).encode()
        >>> lut = lcms2.Profile.from_cube(text)
        >>> lcms2.Transform(lut)(np.array([255, 128, 0], np.uint8))
        array([128, 128,   0], dtype=uint8)
        """
        return cls._from_handle(open_cube(source))

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> Profile:
        """Read a profile file; the same as :meth:`load`.

        Parameters
        ----------
        path : str or os.PathLike
            Path of the ``.icc``/``.icm`` file.

        Returns
        -------
        Profile
            The loaded profile.

        See Also
        --------
        Profile.load : The canonical name.
        """
        return cls.load(path)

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
    def get(cls, name: str) -> Profile:
        """A built-in profile by name; see :meth:`names`.

        Parameters
        ----------
        name : str
            Built-in profile name. Case, spaces, ``-``, ``_`` and punctuation are ignored, and
            short aliases are accepted (``"adobe rgb"``, ``"display_p3"``, ``"prophoto"``).

        Returns
        -------
        Profile
            The built-in profile.

        Raises
        ------
        UnknownNameError
            If the name is unknown; the message suggests close matches.

        See Also
        --------
        Profile.names : List the available names.

        Examples
        --------
        >>> Profile.get("display p3").description
        'Display P3'
        """
        canonical = lookup_builtin(name)
        if canonical is None:
            raise unknown_name(
                "built-in profile", name, builtin_names(), "Profile.names()", UnknownProfileError
            )
        return cls._from_handle(*create_builtin(canonical))

    @classmethod
    def names(cls) -> list[str]:
        """Names of the built-in profiles.

        Returns
        -------
        list of str
            The canonical built-in names, each accepted by :meth:`get` and ``Profile(name)``.

        See Also
        --------
        Profile.get : Create one by name.

        Examples
        --------
        >>> "Display P3" in Profile.names()
        True
        """
        return builtin_names()

    @classmethod
    def builtin(cls, name: str) -> Profile:
        """Deprecated alias of :meth:`get`; removed in 1.0.

        Parameters
        ----------
        name : str
            Built-in profile name.

        Returns
        -------
        Profile
            The built-in profile.
        """
        warn_deprecated("Profile.builtin()", "Profile.get()")
        return cls.get(name)

    @classmethod
    def builtins(cls) -> list[str]:
        """Deprecated alias of :meth:`names`; removed in 1.0.

        Returns
        -------
        list of str
            The canonical built-in names.
        """
        warn_deprecated("Profile.builtins()", "Profile.names()")
        return cls.names()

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

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the profile to a file.

        Parameters
        ----------
        path : str or os.PathLike
            Destination file path.

        Returns
        -------
        pathlib.Path
            The path written.

        See Also
        --------
        Profile.load : Read a profile file.

        Examples
        --------
        >>> import os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "srgb.icc")
        >>> Profile("sRGB").save(path).stat().st_size > 0
        True
        """
        data = self.to_bytes()
        with open(path, "wb") as f:
            f.write(data)
        return Path(path)

    def __reduce__(self) -> tuple[Any, ...]:
        return (Profile.from_bytes, (self.to_bytes(),))

    def __copy__(self) -> Profile:
        return Profile.from_bytes(self.to_bytes())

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
        return f"<Profile {self.description!r} {self.color_space} {self.device_class} v{self.version:g}>"
