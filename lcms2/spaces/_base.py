"""
The `ColorSpace` base class and its registry.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import DTypeLike

from .._channels import check_channel_names, default_channel_names
from .._parse import parse_color_text
from ._domain import check_circular_channels, resolve_channels_and_domain

if TYPE_CHECKING:
    from .._profile import Profile

__all__ = ["ColorSpace"]

_REGISTRY: dict[str, type[ColorSpace]] = {}


def _shape(values: Any) -> tuple:
    shape = getattr(values, "shape", None)
    return tuple(shape) if shape is not None else np.shape(values)


def _validated(fn: Callable, n_in: int, n_out: int, method: str) -> Callable:
    def call(values: Any, *args: Any, **kwargs: Any) -> Any:
        if not hasattr(values, "shape") or (isinstance(values, np.ndarray) and values.dtype.kind != "f"):
            values = np.asarray(values, dtype=np.float64)
        in_shape = _shape(values)
        if len(in_shape) == 0 or in_shape[-1] != n_in:
            raise ValueError(f"{method}: expected last dimension {n_in}, got shape {in_shape}")
        out = fn(values, *args, **kwargs)
        out_shape = _shape(out)
        if out_shape != in_shape[:-1] + (n_out,):
            raise ValueError(
                f"{method}: returned shape {out_shape} for input shape {in_shape}, "
                f"expected {in_shape[:-1] + (n_out,)}"
            )
        return out

    return call


class ColorSpace:
    """A color space defined by conversions between device values and CIE XYZ (D50).

    Define one by subclassing and overriding `to_xyz`/`from_xyz`, or by
    passing `to_xyz`/`from_xyz` callables.

    Parameters
    ----------
    n_channels : int, optional
        Number of device channels. Defaults to the class attribute, and to the
        length of `device_domain` when that lists one pair per channel.
    to_xyz : callable, optional
        Maps ``(..., n_channels)`` device values to ``(..., 3)`` XYZ.
        Required unless a subclass overrides `to_xyz`.
    from_xyz : callable, optional
        Maps ``(..., 3)`` XYZ to ``(..., n_channels)`` device values.
        Required unless a subclass overrides `from_xyz`.
    name : str, optional
        Display name. Defaults to the registered name.
    device_domain : tuple or list of tuple, optional
        Device value range written to ICC profiles: one ``(lo, hi)`` pair
        shared by every channel, or one pair per channel. Defaults to the
        class attribute, ``(0.0, 1.0)``. Values outside it are clamped in a
        saved profile. Each end must be finite and ``lo < hi``.
    channel_names : sequence of str, optional
        One name per channel, unique ignoring case. Defaults to the class attribute, and to the
        conventional names of the ICC data colour space (``"r"``, ``"g"``, ``"b"`` for RGB;
        ``"ch1"`` to ``"chN"`` when there is none).

    Attributes
    ----------
    n_channels : int
        Number of device channels.
    device_domain : list of tuple
        One ``(lo, hi)`` pair per channel, whichever form was given.
    channel_names : tuple of str
        One name per channel, in channel order; `lcms2.Profile.channel_names` is the profile
        counterpart, and `lcms2.Profile.device_domain` the counterpart of `device_domain`.
    circular_device_channels : frozenset of int
        Device channels holding an angle; they wrap over their `device_domain` range (0..360 for degrees).
    icc_colour_space_signature : bytes or None
        ICC data colour space written to profiles; inferred when None.

    Raises
    ------
    TypeError
        If a direction has no implementation, or has both an override and a
        callable, or the channel count is neither declared nor implied by
        `device_domain`.
    ValueError
        If `n_channels` disagrees with `device_domain`, a range is invalid, or
        `circular_device_channels` names a channel the space does not have, or `channel_names`
        has the wrong length, an empty name or two names equal ignoring case.

    Examples
    --------
    >>> import numpy as np
    >>> from lcms2.spaces import ColorSpace
    >>> gray = ColorSpace(
    ...     n_channels=1,
    ...     to_xyz=lambda v: np.repeat(v, 3, axis=-1),
    ...     from_xyz=lambda xyz: xyz[..., 1:2],
    ...     name="flat-gray",
    ... )
    >>> gray.to_xyz([0.5]).tolist()
    [0.5, 0.5, 0.5]

    """

    n_channels: int | None = None
    icc_colour_space_signature: bytes | None = None
    circular_device_channels: frozenset = frozenset()
    device_domain: tuple | list = (0.0, 1.0)
    channel_names: Sequence[str] | None = None
    _registry_name: str | None = None

    def __init__(
        self,
        n_channels: int | None = None,
        to_xyz: Callable | None = None,
        from_xyz: Callable | None = None,
        name: str | None = None,
        device_domain: tuple | list | None = None,
        channel_names: Sequence[str] | None = None,
    ):
        """Create a color space from callables, or as a configured subclass.

        Parameters
        ----------
        n_channels : int, optional
            Number of device channels. Defaults to the class attribute, and to the
            length of `device_domain` when that lists one pair per channel.
        to_xyz : callable, optional
            Maps ``(..., n_channels)`` device values to ``(..., 3)`` XYZ.
            Required unless a subclass overrides `to_xyz`.
        from_xyz : callable, optional
            Maps ``(..., 3)`` XYZ to ``(..., n_channels)`` device values.
            Required unless a subclass overrides `from_xyz`.
        name : str, optional
            Display name. Defaults to the registered name.
        device_domain : tuple or list of tuple, optional
            Device value range written to ICC profiles: one ``(lo, hi)`` pair
            shared by every channel, or one pair per channel. Defaults to the
            class attribute, ``(0.0, 1.0)``.
        channel_names : sequence of str, optional
            One name per channel, unique ignoring case. Defaults to the class attribute, and to the
            conventional names of the ICC data colour space.

        Raises
        ------
        TypeError
            If a direction has no implementation, or has both an override and a
            callable, or the channel count is neither declared nor implied by
            `device_domain`.
        ValueError
            If `n_channels` disagrees with `device_domain`, a range is invalid, or
            `channel_names` is not one unique name per channel.

        Examples
        --------
        >>> from lcms2.spaces import ColorSpace
        >>> space = ColorSpace(
        ...     to_xyz=lambda v: v,
        ...     from_xyz=lambda xyz: xyz,
        ...     device_domain=[(0.0, 1.0)] * 3,
        ...     name="identity",
        ... )
        >>> space.n_channels
        3
        """
        cls = type(self)
        declared = n_channels if n_channels is not None else self.n_channels
        domain = device_domain if device_domain is not None else self.device_domain
        try:
            self.n_channels, self.device_domain = resolve_channels_and_domain(declared, domain)
        except TypeError as e:
            raise TypeError(f"{cls.__name__}: {e}") from e
        self.circular_device_channels = check_circular_channels(
            self.circular_device_channels, self.n_channels
        )

        names = channel_names if channel_names is not None else self.channel_names
        if names is None:
            names = default_channel_names(self.icc_colour_space_signature, self.n_channels)
        self.channel_names = check_channel_names(names, self.n_channels)

        for direction, given, n_in, n_out in (
            ("to_xyz", to_xyz, self.n_channels, 3),
            ("from_xyz", from_xyz, 3, self.n_channels),
        ):
            overridden = getattr(cls, direction) is not getattr(ColorSpace, direction)
            if overridden and given is not None:
                raise TypeError(
                    f"{cls.__name__} overrides {direction}() and was also given a {direction}= callable"
                )
            if not overridden and given is None:
                raise TypeError(f"{cls.__name__} has no {direction} implementation")
            impl = given if given is not None else getattr(cls, direction).__get__(self, cls)
            setattr(self, direction, _validated(impl, n_in, n_out, f"{cls.__name__}.{direction}"))

        self.name = name or cls._registry_name or cls.__name__

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Register the subclass under its ``name`` class attribute or class
        name, lowercased, unless it sets ``_abstract = True``."""
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("_abstract", False):
            return
        key = cls.__dict__.get("name")
        key = _key(key if isinstance(key, str) else cls.__name__)
        cls._registry_name = key
        if cls.channel_names is not None:
            cls.channel_names = check_channel_names(cls.channel_names, cls.n_channels)
        existing = _REGISTRY.get(key)
        redefined = existing is not None and (existing.__module__, existing.__qualname__) == (
            cls.__module__,
            cls.__qualname__,
        )
        if existing is not None and existing is not cls and not redefined:
            warnings.warn(
                f"ColorSpace {cls.__module__}.{cls.__qualname__} replaces "
                f"{existing.__module__}.{existing.__qualname__} as {key!r}; "
                "set a distinct `name` class attribute to keep both",
                stacklevel=2,
            )
        _REGISTRY[key] = cls

    @classmethod
    def list(cls) -> list:
        """Return the sorted names of all registered color spaces.

        Returns
        -------
        list of str
            Registered names, lowercase with ``-`` separators.

        See Also
        --------
        lcms2.spaces.get : Look a registered space up by name.

        Examples
        --------
        >>> from lcms2.spaces import ColorSpace
        >>> "oklab" in ColorSpace.list()
        True
        """
        return sorted(_REGISTRY)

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
        """Convert ``data`` from this space to ``to``, exactly like :meth:`lcms2.Profile.transform`.

        Parameters
        ----------
        data : array_like, shape (..., n_channels)
            Values in this space.
        to : ColorSpace, Profile or str
            Destination: a color space, a profile, a built-in profile name or an ICC file.
        intent : int, str or Intent, optional
            Rendering intent. Defaults to ``"relative"``.
        bpc : bool, optional
            Use black point compensation. Defaults to False.
        proof : Profile or str, optional
            Soft-proofing profile. Defaults to None.
        gamut_check : bool, optional
            Mark out-of-gamut colors with the alarm codes when proofing. Defaults to False.
        alarm : sequence of float, optional
            Gamut-check colour in output device values 0..1; see :class:`lcms2.Transform`. Defaults to None.
        optimize : bool, optional
            Let Little CMS optimize the transform. Defaults to True.
        precision : str, optional
            ``"auto"``, ``"high"`` or ``"low"``. Defaults to ``"auto"``.
        flags : int or Flag, optional
            Extra Little CMS flags. Defaults to None.
        out : ndarray, optional
            Array to write the result into. Defaults to a new array.
        out_dtype : dtype, optional
            Output dtype. Defaults to following the input.
        normalized : bool, optional
            Take and return float ink (CMYK, CMY, nCLR) in 0..1 instead of 0..100. Defaults to False.

        Returns
        -------
        ndarray, shape (..., n_out)
            The converted values. Between two colour spaces the conversion is analytic NumPy
            (``to.from_xyz(self.to_xyz(data))``), run in parallel chunks for large arrays.

        Raises
        ------
        ValueError
            If `to` is a colour space and a non-default `intent`, `bpc`, `proof` or `gamut_check`
            is given: those need an ICC profile at one end.

        See Also
        --------
        lcms2.convert : The underlying function.

        Examples
        --------
        >>> from lcms2.spaces import oklab
        >>> oklab.transform([1.0, 0.0, 0.0], "sRGB").round(3)
        array([1., 1., 1.])
        """
        from .._convert import convert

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

    def to(self, target: str | ColorSpace, array: Any) -> np.ndarray:
        """Convert values from this space into `target`.

        .. deprecated:: 0.5
            Use ``transform(array, target)`` (note the argument order); ``to`` will be removed in
            0.6. Pass a colour space object to `transform` to stay analytic: names that are also
            built-in profiles (``"srgb"``, ``"display-p3"``) resolve to the ICC profile there.

        Parameters
        ----------
        target : str or ColorSpace
            A registered name (see `ColorSpace.list`) or a color space instance.
        array : array_like, shape (..., n_channels)
            Values in this space.

        Returns
        -------
        ndarray, shape (..., target.n_channels)
            The converted values.

        Raises
        ------
        TypeError
            If `target` names a space that needs constructor arguments.

        See Also
        --------
        ColorSpace.transform : The replacement.
        """
        warnings.warn(
            "ColorSpace.to(target, array) is deprecated and will be removed in 0.6; "
            "use ColorSpace.transform(array, target), passing a space object for the analytic path "
            '(names such as "srgb" there mean the built-in ICC profile)',
            DeprecationWarning,
            stacklevel=2,
        )
        array = parse_color_text(array)
        if (isinstance(target, str) and _key(target) not in _REGISTRY) or (
            not isinstance(target, (str, ColorSpace))
        ):
            from .._convert import convert

            return convert(array, self, target)
        if isinstance(target, str):
            target_cls = _REGISTRY[_key(target)]
            try:
                target = get(target)
            except TypeError as e:
                raise TypeError(f"{target_cls.__name__} needs constructor arguments; pass an instance") from e
        arr = np.asarray(array)
        if target is self:
            return np.array(arr, dtype=np.float64)
        from .._convert import convert

        return convert(arr, self, target)

    def to_xyz(self, values: Any) -> np.ndarray:
        """Convert device values to CIE XYZ (D50).

        Parameters
        ----------
        values : array_like, shape (..., C)
            Device values, with ``C = n_channels`` channels.

        Returns
        -------
        ndarray, shape (..., 3)
            XYZ relative to D50, with Y 0..1 for the white point.

        Raises
        ------
        ValueError
            If the input's last dimension is not `n_channels`, or the result
            does not have shape ``(..., 3)``.

        See Also
        --------
        ColorSpace.from_xyz : The inverse.

        Examples
        --------
        >>> from lcms2.spaces import srgb
        >>> srgb.to_xyz([1.0, 1.0, 1.0]).round(4).tolist()
        [0.9642, 1.0, 0.8249]
        """
        raise NotImplementedError

    def from_xyz(self, xyz: Any) -> np.ndarray:
        """Convert CIE XYZ (D50) to device values.

        Parameters
        ----------
        xyz : array_like, shape (..., 3)
            XYZ relative to D50.

        Returns
        -------
        ndarray, shape (..., C)
            Device values, with ``C = n_channels`` channels.

        Raises
        ------
        ValueError
            If the input's last dimension is not 3, or the result does not
            have shape ``(..., n_channels)``.

        See Also
        --------
        ColorSpace.to_xyz : The inverse.

        Examples
        --------
        >>> from lcms2.spaces import srgb
        >>> srgb.from_xyz([0.9642, 1.0, 0.8249]).round(2).tolist()
        [1.0, 1.0, 1.0]
        """
        raise NotImplementedError

    @property
    def profile(self) -> Profile:
        """This space as an :class:`lcms2.Profile` (built once, exactly when possible).

        Returns
        -------
        Profile
            The cached profile.

        Examples
        --------
        >>> from lcms2.spaces import display_p3
        >>> display_p3.profile.color_space == "RGB"
        True
        """
        cached = self.__dict__.get("_profile")
        if cached is None:
            from .._profile import Profile

            cached = self.__dict__["_profile"] = Profile.from_space(self)
        return cached

    def to_icc_profile(
        self,
        path: str | None = None,
        *,
        version: int | tuple = 4,
        rendering_intent: int = 1,
        grid_size: int | None = None,
        description: str | None = None,
        copyright: str = "No copyright, generated by python-lcms2",
        force_clut: bool = False,
        strict: bool = False,
    ) -> dict:
        """Write this space as an ICC profile.

        Parameters
        ----------
        path : str, optional
            File to write the profile to.
        version : int or tuple of int, optional
            ``2``, ``4``, ``5`` or a published ``(major, minor, bugfix)``
            revision such as ``(4, 2, 0)``. Defaults to 4.
        rendering_intent : int, optional
            Header rendering intent. Defaults to 1 (relative colorimetric).
        grid_size : int, optional
            Grid points per axis of sampled lookup tables. Defaults to a size chosen
            from the channel count.
        description : str, optional
            Profile description text. Defaults to the class name.
        copyright : str, optional
            Profile copyright text. Defaults to a generic notice.
        force_clut : bool, optional
            Always write sampled lookup tables. Defaults to False.
        strict : bool, optional
            Raise :class:`~lcms2.ICCWriteError` instead of falling back to sampled lookup
            tables when `to_xyz` or `from_xyz` has no exact representation, for example
            because it branches on values or calls a non-NumPy library. The message names
            the operation that could not be traced. Defaults to False.

        Returns
        -------
        dict
            ``{'bytes': bytes, 'method': str, 'notes': list of str}`` where
            `method` is the representation written:

            - ``'exact_matrix_trc'``: v2/v4 rXYZ/gXYZ/bXYZ matrix and TRC curves.
            - ``'exact_gray_trc'``: v2/v4 kTRC gray curve.
            - ``'exact_lut'``: v2/v4 A2B0/B2A0 lookup tables holding the
              curves and linear map exactly.
            - ``'exact_mpet'``: v5 chain of matrix and curve elements.
            - ``'exact_calc'``: v5 calculator elements.
            - ``'clut_fallback'``: sampled lookup tables; `notes` says why.

        Raises
        ------
        ICCWriteError
            If the version or `device_domain` is invalid, if `to_xyz` or `from_xyz`
            fails on every input, or with ``strict=True`` if there is no exact
            representation.

        See Also
        --------
        lcms2.icc.write_icc_bytes : Function form that returns bytes only.
        lcms2.icc.ICCSpace : Read a profile back as a color space.

        Examples
        --------
        >>> from lcms2.spaces import srgb
        >>> srgb.to_icc_profile()["method"]
        'exact_matrix_trc'
        """
        from ..icc import normalize_icc_version, write_icc_bytes

        result = write_icc_bytes(
            self,
            version=normalize_icc_version(version),
            rendering_intent=rendering_intent,
            grid_size=grid_size,
            description=description,
            copyright=copyright,
            force_clut=force_clut,
            strict=strict,
        )
        if path is not None:
            with open(path, "wb") as f:
                f.write(result["bytes"])
        return result

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} n_channels={self.n_channels}>"


_INSTANCES: dict[type, ColorSpace] = {}


def _key(name: object) -> str:
    return str(name).lower().replace("_", "-")


def get(name: str) -> ColorSpace:
    """The registered color space called `name` (case-insensitive; ``_`` and ``-`` match), as an instance.

    The instance is shared: repeated calls return the same object until another class is
    registered under that name.

    Parameters
    ----------
    name : str
        Registered name, for example ``"oklab"`` or ``"display-p3"``.

    Returns
    -------
    ColorSpace
        The shared instance.

    Raises
    ------
    KeyError
        If no space is registered under `name`.
    TypeError
        If the space needs constructor arguments.

    See Also
    --------
    lcms2.spaces.ColorSpace.list : The registered names.

    Examples
    --------
    >>> from lcms2.spaces import get
    >>> get("OKLab").n_channels
    3
    """
    cls = _REGISTRY.get(_key(name))
    if cls is None:
        raise KeyError(f"no color space registered as {name!r}; registered: {ColorSpace.list()}")
    space = _INSTANCES.get(cls)
    if space is None:
        space = _INSTANCES[cls] = cls()
    return space
