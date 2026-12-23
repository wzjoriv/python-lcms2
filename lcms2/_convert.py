"""
``lcms2.convert``: one-call conversions between profiles and colour spaces.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from ._builtins import lookup_builtin
from ._constants import Intent
from ._errors import UnknownNameError
from ._names import unknown_name
from ._parallel import parallel_worthwhile, run_chunks
from ._parse import parse_color_text
from ._profile import Profile
from ._transform import Transform
from ._transform_inputs import is_ink, scale_ink_in, scale_ink_out
from ._types import ColorSpaceLike, ProfileLike

__all__ = ["convert"]

_shared: dict[str, Profile] = {}
_shared_lock = threading.Lock()


def _shared_builtin(name: str) -> Profile:
    """One cached Profile per built-in name, shared by conversions that never modify it."""
    with _shared_lock:
        profile = _shared.get(name)
        if profile is None:
            profile = _shared[name] = Profile.get(name)
        return profile


_OPTIONS = (
    "intent",
    "bpc",
    "proof",
    "proof_intent",
    "gamut_check",
    "alarm",
    "preserve_black",
    "optimize",
    "precision",
    "flags",
    "adaptation",
)
_CACHE_SIZE = 64
_cache: OrderedDict[tuple, tuple[tuple, Transform]] = OrderedDict()
_lock = threading.Lock()


def _is_space(obj: Any) -> bool:
    return callable(getattr(obj, "to_xyz", None)) and callable(getattr(obj, "from_xyz", None))


def _lookup_space_name(name: str) -> Any:
    """The registered ColorSpace called ``name``, or None."""
    from . import spaces

    try:
        return spaces.get(name)
    except (KeyError, TypeError):
        return None


def _resolve_space(obj: Any) -> Profile | Any:
    """A Profile, or a colour space object (``to_xyz``/``from_xyz``) for analytic conversions.

    Built-in profile names win, then registered colour space names; other strings are treated as
    file paths.
    """
    if isinstance(obj, Profile):
        return obj
    if isinstance(obj, str):
        name = lookup_builtin(obj)
        if name is not None:
            return _shared_builtin(name)
        space = _lookup_space_name(obj)
        if space is not None:
            return space
        if not os.path.isfile(obj):
            if not os.path.splitext(obj)[1] and not any(c in obj for c in "/\\"):
                from .spaces import ColorSpace

                names = [*Profile.names(), *ColorSpace.names()]
                err = unknown_name(
                    "color space or profile", obj, names, "Profile.names() and ColorSpace.names()"
                )
                raise UnknownNameError(f"{err.args[0]} Or pass a path to an ICC file.")
        return Profile(obj)
    if _is_space(obj):
        return obj
    return Profile(obj)


def _hashable(v: Any) -> Any:
    if isinstance(v, (list, tuple)):
        return tuple(_hashable(x) for x in v)
    if isinstance(v, Profile):
        return ("profile", id(v))
    return v


def _transform(src: Profile, dst: Profile, options: dict[str, Any]) -> Transform:
    key = (id(src), id(dst), tuple(sorted((k, _hashable(v)) for k, v in options.items())))
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit[1]
    t = Transform(src, dst, **options)
    with _lock:
        _cache[key] = ((src, dst, options.get("proof")), t)
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return t


def _between_spaces(s: Any, d: Any, values: np.ndarray) -> np.ndarray:
    """``d.from_xyz(s.to_xyz(values))``, in parallel pixel chunks for large ``(..., n)`` arrays."""
    n_in, n_out = getattr(s, "n_channels", None), getattr(d, "n_channels", None)
    n = values.size // n_in if n_in else 0
    if n_out is None or values.ndim < 2 or values.shape[-1] != n_in or not parallel_worthwhile(n):
        return np.asarray(d.from_xyz(np.asarray(s.to_xyz(values), dtype=np.float64)))
    flat = values.reshape(n, n_in)
    out = np.empty((n, n_out))

    def work(a: int, b: int) -> None:
        out[a:b] = d.from_xyz(s.to_xyz(flat[a:b]))

    run_chunks(n, work)
    return out.reshape(*values.shape[:-1], n_out)


def _check_options(options: dict[str, Any]) -> None:
    """Refuse profile-only options that two colour spaces would silently ignore."""
    used = [
        k for k in ("bpc", "proof", "gamut_check", "preserve_black") if options.get(k) not in (None, False)
    ]
    if Intent.parse(options.get("intent", Intent.RELATIVE_COLORIMETRIC)) != Intent.RELATIVE_COLORIMETRIC:
        used.insert(0, "intent")
    if used:
        raise ValueError(
            f"{', '.join(used)} {'needs' if len(used) == 1 else 'need'} an ICC profile endpoint; between two "
            "colour spaces the conversion is analytic. Convert to or from a Profile "
            "(for example Profile.from_space(space))"
        )


def convert(
    data: ArrayLike | str,
    src: ProfileLike | ColorSpaceLike,
    dst: ProfileLike | ColorSpaceLike,
    *,
    out: np.ndarray | None = None,
    out_dtype: DTypeLike | None = None,
    normalized: bool = False,
    **options: Any,
) -> np.ndarray:
    """Convert colours from ``src`` to ``dst``.

    ``src`` and ``dst`` may be :class:`Profile` objects, built-in profile names, paths, or colour
    space objects (anything with ``to_xyz``/``from_xyz`` working in XYZ D50, Y = 1). Mixed
    conversions go through XYZ D50. Transforms are cached (LRU) per profile pair and options.

    Parameters
    ----------
    data : array-like or str
        ``(..., channels)`` pixels, or CSS colours (``"#ff8000"``, ``"rebeccapurple"``,
        ``"rgb(255 128 0)"``, or a list of them), which become sRGB floats in 0..1.
    src, dst : Profile, str, path or colour space
        Source and destination.
    out : numpy.ndarray, optional
        Array to write the result to; see :meth:`Transform.apply`. Defaults to None.
    out_dtype : dtype, optional
        Data type of the result; see :meth:`Transform.apply`. Defaults to None.
    normalized : bool, optional
        Take and return float ink (CMYK, CMY, nCLR) in 0..1 instead of 0..100. Defaults to False.
    **options
        :class:`Transform` keywords: ``intent``, ``bpc``, ``proof``, ``gamut_check``, ``alarm``,
        ``preserve_black``, ``optimize``, ``precision``, ``flags``, ``proof_intent``, ``adaptation``. With a colour space at one
        end the profile side honours them (``preserve_black`` needs profiles at both ends);
        between two colour spaces the conversion is analytic, run in parallel chunks for large
        arrays.

    Returns
    -------
    numpy.ndarray
        Between two profiles the dtype follows the input (see :meth:`Transform.apply`); when a
        colour space object is involved the result is ``float64``, since analytic spaces work in
        floats. Pass ``out_dtype`` to choose.

    Raises
    ------
    UnknownNameError
        For a name that is neither a built-in profile, a registered colour space nor a file (a :class:`KeyError`).
    TypeError
        For an option that `convert` does not accept.
    ValueError
        For a non-default ``intent``, ``bpc``, ``proof``, ``gamut_check`` or ``preserve_black``
        between two colour spaces, and ``preserve_black`` with any colour space endpoint.
    CMSError
        If LittleCMS cannot build the transform.

    See Also
    --------
    Profile.transform : The same conversion starting from a profile.
    Transform : Reusable transform for repeated conversions.

    Examples
    --------
    >>> import lcms2
    >>> lcms2.convert([255, 255, 255], "sRGB", "Lab").round(2) + 0.0
    array([100.,   0.,   0.])
    >>> lcms2.convert([[1.0, 0.0, 0.0]], "sRGB", "Display P3").round(3)
    array([[0.917, 0.2  , 0.139]])
    >>> lcms2.convert("#ffffff", "sRGB", "Lab").round(2) + 0.0
    array([100.,   0.,   0.])
    >>> lcms2.convert([1.0, 0.0, 0.0], "sRGB", "cmyk", normalized=True).round(2)
    array([0., 1., 1., 0.])
    """
    unknown = sorted(set(options) - set(_OPTIONS))
    if unknown:
        raise TypeError(
            f"convert() got unexpected option(s) {', '.join(map(repr, unknown))}; "
            f"valid options are {', '.join(_OPTIONS)}"
        )
    data = parse_color_text(data)
    s, d = _resolve_space(src), _resolve_space(dst)
    if normalized:
        data = scale_ink_in(data, is_ink(s))
        result = scale_ink_out(_convert(data, s, d, None, out_dtype, options), is_ink(d))
        if out is None:
            return result
        out[...] = result
        return out
    return _convert(data, s, d, out, out_dtype, options)


def _convert(
    data: Any, s: Any, d: Any, out: np.ndarray | None, out_dtype: DTypeLike | None, options: dict[str, Any]
) -> np.ndarray:
    s_profile, d_profile = isinstance(s, Profile), isinstance(d, Profile)
    if s_profile and d_profile:
        return _transform(s, d, options).apply(data, out, out_dtype=out_dtype)
    if not (s_profile or d_profile):
        _check_options(options)
        result = _between_spaces(s, d, np.asarray(data, dtype=np.float64))
    elif options.get("preserve_black"):
        raise ValueError(
            "preserve_black needs profiles at both ends; a colour space endpoint goes through XYZ"
        )
    elif s_profile:
        xyz = _transform(s, _shared_builtin("XYZ"), options).apply(data, out_dtype=np.float64)
        result = np.asarray(d.from_xyz(xyz))
    else:
        xyz = np.asarray(s.to_xyz(np.asarray(data, dtype=np.float64)), dtype=np.float64)
        return _transform(_shared_builtin("XYZ"), d, options).apply(xyz, out, out_dtype=out_dtype)
    if out_dtype is not None:
        result = result.astype(out_dtype)
    if out is not None:
        out[...] = result
        return out
    return result
