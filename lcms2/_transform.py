"""
Colour transforms between profiles.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from . import _lcms2
from ._cms_settings import alarm_codes
from ._constants import MAX_CHANNELS, ColorSpaceSignature, DeviceClass, Flag, Intent
from ._cube import write_cube
from ._device_range import from_unit, is_ink_signature, split_domain, to_unit
from ._formats import as_array, dtype_spec, format_info, format_name, is_format_name, parse_format
from ._preserve_black import black_ink, put_black
from ._profile import Profile
from ._transform_arrays import out_shape, output_array, per_profile_values, run_transform
from ._transform_inputs import (
    as_profile,
    device_domain,
    is_ink,
    output_side_is_pcs,
    private_copy,
    scale_ink_in,
    scale_ink_out,
)
from ._types import FlagLike, IntentLike, ProfileLike

__all__ = ["Transform"]

_PRECISION = {"auto": Flag.NONE, "high": Flag.HIGHRESPRECALC, "low": Flag.LOWRESPRECALC}
_FLOAT_SPACES = (ColorSpaceSignature.LAB, ColorSpaceSignature.XYZ)
_COLORSPACE_BITS = 0x1F << 16


class Transform:
    """A colour transform from one profile to another (or through a chain of profiles).

    Pixel formats are inferred from each input array (dtype, channel count, alpha) and one
    LittleCMS transform is cached per format pair. The explicit form with format strings,
    ``Transform(src, "RGB_8", dst, "RGB_16")``, fixes the formats instead.

    Parameters
    ----------
    src : Profile, str, path or list of those
        Source profile; a list makes a multi-profile transform (``dst`` omitted).
    *args
        Either ``dst`` (a Profile, str or path), or the explicit form ``src_format, dst,
        dst_format[, intent[, flags]]``. A device link takes no argument.
    intent : Intent, str or int, or one per profile, optional
        Rendering intent: ``"relative"`` (in-gamut colors unchanged), ``"perceptual"``,
        ``"saturation"`` or ``"absolute"``. Defaults to relative colorimetric.
    flags : Flag, int or str, optional
        Any other ``cmsFLAGS_*``. Defaults to None.
    proof : Profile, optional
        Proofing profile: simulate ``proof`` on ``dst`` (soft proofing). Defaults to None.
    proof_intent : Intent, str or int, optional
        Intent from the source to the proofing device (0-3). Defaults to relative colorimetric.
    gamut_check : bool, optional
        Mark colours outside the ``proof`` gamut with the ``alarm`` colour. Defaults to False.
    alarm : sequence of float, optional
        The gamut-check colour, one output device value in 0..1 per channel (e.g. ``(0, 1, 0)`` for
        green RGB). Defaults to magenta for RGB, CMY and CMYK output, and LittleCMS's mid-grey otherwise.
    bpc : bool or one per profile, optional
        Black point compensation. Defaults to False.
    optimize : bool, optional
        Allow LittleCMS to precalculate (False adds ``NOOPTIMIZE``). Defaults to True.
    precision : {"auto", "high", "low"}, optional
        Precalculation table size. Defaults to ``"auto"``.
    adaptation : sequence of float, optional
        Per-profile adaptation states (makes an extended transform). Defaults to None.
    normalized : bool, optional
        Take and return float ink (CMYK, CMY, nCLR) in 0..1 instead of the ICC convention of 0..100.
        Defaults to False.
    preserve_black : bool or {"black", "gray"}, optional
        RGB or gray to CMYK only: print black input (all channels 0) in black ink alone,
        ``0/0/0/100``, instead of a four-colour rich black (True or ``"black"``); ``"gray"``
        also prints every neutral input (equal channels) in black ink alone, with the black
        that matches its lightness between paper white and solid black. LittleCMS's
        black-preserving intents work only from CMYK. Defaults to False.

    Raises
    ------
    CMSError
        When LittleCMS cannot build the transform (e.g. incompatible profiles).
    ValueError
        For an invalid ``precision``, ``proof_intent`` or proofing setup.
    TypeError
        For an unsupported combination of arguments.

    See Also
    --------
    convert : One-call conversion with a transform cache.
    Profile.transform : Convert starting from a profile.

    Examples
    --------
    >>> import numpy as np, lcms2
    >>> t = lcms2.Transform("sRGB", "Lab", intent="relative")
    >>> t(np.array([255, 0, 0], np.uint8)).round(2)
    array([54.29, 80.81, 69.89])
    >>> t = lcms2.Transform(lcms2.Profile("sRGB"), "RGB_8", lcms2.Profile("Lab"), "Lab_DBL")
    >>> t.apply([255, 255, 255]).round(3) + 0.0
    array([100.,   0.,   0.])
    """

    def __init__(
        self,
        src: ProfileLike,
        *args: ProfileLike,
        intent: IntentLike | Sequence[IntentLike] = Intent.RELATIVE_COLORIMETRIC,
        flags: FlagLike | None = None,
        proof: ProfileLike = None,
        proof_intent: IntentLike = Intent.RELATIVE_COLORIMETRIC,
        gamut_check: bool = False,
        bpc: bool | Sequence[bool] = False,
        optimize: bool = True,
        precision: str = "auto",
        adaptation: Sequence[float] | None = None,
        normalized: bool = False,
        alarm: Sequence[float] | None = None,
        preserve_black: bool | str = False,
    ) -> None:
        self.normalized = normalized
        profiles, intent, flags = self._parse_profiles(src, args, intent, flags)
        self.profiles: tuple[Profile, ...] = tuple(profiles)
        n = len(profiles)

        per_profile = (
            not isinstance(intent, (str, int)) or not isinstance(bpc, bool) or adaptation is not None
        )
        if per_profile:
            self._intents = per_profile_values(intent, n, "intent", Intent.parse)
            self._bpc = per_profile_values(bpc, n, "bpc", bool)
            self._adaptation = (
                per_profile_values(adaptation, n, "adaptation", float)
                if adaptation is not None
                else [1.0] * n
            )
            self.intent = self._intents[-1]
        else:
            self.intent = Intent.parse(intent)
        self._per_profile = per_profile
        self.flags = self._build_flags(
            flags, bpc, optimize, precision, proof, proof_intent, gamut_check, alarm
        )
        self._alarm = alarm_codes(alarm, self._out_space()) if gamut_check else None
        self._cache: dict[tuple[int, int], Any] = {}
        self._formats_for: dict[tuple[str, int | None, str | None], tuple[int, int, np.dtype]] = {}
        self._lock = threading.Lock()
        self._in_domain = device_domain(self.profiles[0])
        last = self.profiles[-1]
        self._out_domain = None if output_side_is_pcs(last) else device_domain(last)
        self._proof_chain: tuple[Transform, Transform] | None = None
        if self.proof is not None and not gamut_check and not per_profile and self.proof.is_matrix_shaper:
            self._proof_chain = (
                Transform(
                    profiles[0], self.proof, intent=self.intent, flags=flags, bpc=bpc, precision=precision
                ),
                Transform(
                    self.proof, profiles[1], intent=self.proof_intent, flags=flags, precision=precision
                ),
            )
        self._exact_out = self._exact_output(flags, bpc)
        self._black = None
        if preserve_black:
            self._black = black_ink(self.profiles, self.intent, preserve_black, Transform)
        if self._formats is not None:
            self._get(*self._formats)

    def _parse_profiles(
        self, src: Any, args: tuple, intent: Any, flags: Any
    ) -> tuple[list[Profile], Any, Any]:
        """The profile chain, intent and flags from the positional forms; sets explicit formats."""
        self._formats: tuple[int, int] | None = None
        if len(args) >= 3 and is_format_name(args[0]):
            if len(args) > 5:
                raise TypeError("Transform(src, src_format, dst, dst_format[, intent[, flags]])")
            self._formats = (parse_format(args[0]), parse_format(args[2]))
            if len(args) > 3:
                intent = args[3]
            if len(args) > 4:
                flags = args[4]
            return [as_profile(src), as_profile(args[1])], intent, flags
        if len(args) == 1:
            return [as_profile(src), as_profile(args[0])], intent, flags
        if not args and not isinstance(src, (list, tuple)):
            link = as_profile(src)
            if link.device_class != DeviceClass.LINK:
                raise TypeError("Transform(profile) needs a device link; use Transform(src, dst)")
            return [link], intent, flags
        if not args:
            profiles = [as_profile(p) for p in src]
            if not profiles:
                raise ValueError("a multi-profile transform needs at least one profile")
            return profiles, intent, flags
        raise TypeError(
            "use Transform(src, dst, ...), Transform([p1, p2, ...], ...) or "
            "Transform(src, 'RGB_8', dst, 'RGB_16', intent, flags)"
        )

    def _build_flags(
        self,
        flags: Any,
        bpc: Any,
        optimize: bool,
        precision: str,
        proof: Any,
        proof_intent: Any,
        gamut_check: bool,
        alarm: Any,
    ) -> Flag:
        """The ``cmsFLAGS_*`` for the options; sets and validates the proofing setup."""
        f = Flag.parse(flags) | Flag.NOCACHE
        if not self._per_profile and bpc:
            f |= Flag.BLACKPOINTCOMPENSATION
        if not optimize:
            f |= Flag.NOOPTIMIZE
        if precision not in _PRECISION:
            raise ValueError(f"precision must be 'auto', 'high' or 'low', got {precision!r}")
        f |= _PRECISION[precision]
        self.proof = None if proof is None else as_profile(proof)
        self.proof_intent = Intent.parse(proof_intent)
        if self.proof_intent > Intent.ABSOLUTE_COLORIMETRIC:
            raise ValueError(
                "proof_intent must be an ICC intent (perceptual, relative, saturation, absolute)"
            )
        if gamut_check:
            if self.proof is None:
                raise ValueError("gamut_check=True needs a proof= profile to check against")
            f |= Flag.GAMUTCHECK
        elif alarm is not None:
            raise ValueError("alarm= needs gamut_check=True")
        if self.proof is not None:
            if len(self.profiles) != 2:
                raise ValueError("proof= works with exactly two profiles (src, dst)")
            f |= Flag.SOFTPROOFING
        return f

    def _exact_output(self, flags: Any, bpc: Any) -> tuple[Transform, Any] | None:
        """``(to XYZ, colour space)`` when the output is a generated space without rendering intents."""
        profiles = self.profiles
        out_profile = profiles[-1]
        if (
            self.proof is not None
            or self._per_profile
            or len(profiles) < 2
            or output_side_is_pcs(out_profile)
        ):
            return None
        space = getattr(out_profile, "_source_space", None)
        if space is None and out_profile.has_tag("crsC"):
            from .icc import ICCSpace

            space = ICCSpace(out_profile.to_bytes())
        if space is None or getattr(space, "has_rendering_intents", False):
            return None
        to_xyz = Transform([*profiles[:-1], Profile.xyz()], intent=self.intent, flags=flags, bpc=bpc)
        return to_xyz, space

    # ---- Creation ----
    def _create(self, in_fmt: int, out_fmt: int) -> Any:
        flags = int(self.flags)
        if format_info(in_fmt).extra:
            flags |= Flag.COPY_ALPHA
        if any(x.device_class == DeviceClass.LINK for x in self.profiles):
            # A device link (a .cube look, say) decides where white goes; LittleCMS would otherwise
            # force white to white in 8- and 16-bit transforms.
            flags |= Flag.NOWHITEONWHITEFIXUP
        p = [private_copy(x) for x in self.profiles]
        proof = None if self.proof is None else private_copy(self.proof)
        if self._per_profile:
            gamut = proof if self.flags & Flag.GAMUTCHECK else None
            return _lcms2.transform_create_extended(
                list(p),
                self._bpc,
                [int(i) for i in self._intents],
                self._adaptation,
                gamut,
                len(p) - 1 if gamut else 0,
                in_fmt,
                out_fmt,
                flags,
                self._alarm,
            )
        if self.proof is not None:
            return _lcms2.transform_create_proofing(
                p[0],
                p[1],
                proof,
                in_fmt,
                out_fmt,
                int(self.intent),
                int(self.proof_intent),
                flags,
                self._alarm,
            )
        if len(p) == 2:
            return _lcms2.transform_create(p[0], p[1], in_fmt, out_fmt, int(self.intent), flags)
        return _lcms2.transform_create_multi(list(p), in_fmt, out_fmt, int(self.intent), flags)

    def _get(self, in_fmt: int, out_fmt: int) -> Any:
        key = (in_fmt, out_fmt)
        h = self._cache.get(key)
        if h is None:
            with self._lock:
                h = self._cache.get(key)
                if h is None:
                    h = self._cache[key] = self._create(in_fmt, out_fmt)
        return h

    # ---- Format resolution ----
    @property
    def input_profile(self) -> Profile:
        """The first profile."""
        return self.profiles[0]

    @property
    def output_profile(self) -> Profile:
        """The last profile."""
        return self.profiles[-1]

    @property
    def input_format(self) -> str | None:
        """Explicit input format name, or None when formats are inferred."""
        return None if self._formats is None else format_name(self._formats[0])

    @property
    def output_format(self) -> str | None:
        """Explicit output format name, or None when formats are inferred."""
        return None if self._formats is None else format_name(self._formats[1])

    def _out_space(self) -> Any:
        last = self.profiles[-1]
        return last.pcs if output_side_is_pcs(last) else last.color_space

    def _infer(self, arr: np.ndarray, out_dtype: DTypeLike | None) -> tuple[int, int, np.dtype]:
        key = (
            arr.dtype.str,
            arr.shape[-1] if arr.ndim and arr.shape[-1] <= MAX_CHANNELS else None,
            None if out_dtype is None else np.dtype(out_dtype).str,
        )
        hit = self._formats_for.get(key)
        if hit is None:
            hit = self._formats_for[key] = self._resolve(arr, out_dtype)
        return hit

    def _resolve(self, arr: np.ndarray, out_dtype: DTypeLike | None) -> tuple[int, int, np.dtype]:
        nbytes, is_float = dtype_spec(arr.dtype)
        first, last = self.profiles[0], self.profiles[-1]
        base = format_info(_lcms2.format_for_profile(first, nbytes, is_float, 0)).channels
        extra = 0
        if base != 1:
            got = arr.shape[-1] if arr.ndim else None
            if got == base + 1:
                extra = 1
            elif got != base:
                raise ValueError(
                    f"{first.description!r} is {first.color_space} with {base} channels: the last axis must be "
                    f"{base} (or {base + 1} with alpha), got shape {arr.shape}"
                )
        if out_dtype is None:
            out_dtype = arr.dtype
            if arr.dtype.kind == "u" and self._out_space() in _FLOAT_SPACES:
                out_dtype = np.dtype(np.float64)
        out_dtype = np.dtype(out_dtype)
        obytes, ofloat = dtype_spec(out_dtype)
        in_fmt = _lcms2.format_for_profile(first, nbytes, is_float, extra)
        out_fmt = _lcms2.format_for_profile(last, obytes, ofloat, extra, output_side_is_pcs(last))
        if self._in_domain is not None:
            in_fmt &= ~_COLORSPACE_BITS
        if self._out_domain is not None:
            out_fmt &= ~_COLORSPACE_BITS
        return in_fmt, out_fmt, out_dtype

    # ---- Apply ----
    def apply(
        self, data: Any, out: np.ndarray | None = None, *, out_dtype: DTypeLike | None = None
    ) -> np.ndarray:
        """Transform pixel data; the last axis holds the channels.

        Parameters
        ----------
        data : array-like
            ``(..., channels)`` pixels (``(H, W)`` works for gray). Lists of ints become uint8/uint16,
            floats float64; lists into a Lab or XYZ source are always float64. Non-contiguous input is copied.
        out : numpy.ndarray, optional
            Preallocated C-contiguous output of the right shape and dtype.
        out_dtype : dtype, optional
            Output dtype (inferred transforms only). Default: the input dtype, except integer input into
            Lab/XYZ which gives float64.

        Returns
        -------
        numpy.ndarray
            The transformed pixels (``out`` when given).

        Examples
        --------
        >>> import lcms2
        >>> t = lcms2.Transform("sRGB", "sRGB")
        >>> t.apply([[0, 128, 255]])
        array([[  0, 128, 255]], dtype=uint8)
        """
        if self._black is not None:
            data = as_array(data, None)
        if self.normalized:
            data = scale_ink_in(data, is_ink(self.profiles[0]))
        result = self._apply(data, out, out_dtype)
        if self._black is not None:
            put_black(data, result, *self._black)
        if self.normalized:
            scale_ink_out(result, is_ink_signature(str(self._out_space())))
        return result

    __call__ = apply

    def _apply(self, data: Any, out: np.ndarray | None, out_dtype: DTypeLike | None) -> np.ndarray:
        if self._formats is not None:
            arr, in_fmt, out_fmt, odt = self._explicit_input(data, out_dtype)
            in_info = format_info(in_fmt)
        else:
            lab_or_xyz = self.profiles[0].color_space in _FLOAT_SPACES
            arr = as_array(data, np.float64 if lab_or_xyz and isinstance(data, (list, tuple)) else None)
            in_fmt, out_fmt, odt = self._infer(arr, out_dtype)
            if self._proof_chain is not None:
                to_proof, from_proof = self._proof_chain
                mid = to_proof.apply(arr, out_dtype=np.float64)
                np.clip(mid, 0.0, 1.0, out=mid)
                return from_proof.apply(mid, out=out, out_dtype=odt)
            in_info = format_info(in_fmt)
            if self._exact_out is not None and in_info.extra == 0:
                return self._apply_exact(arr, out, in_info, format_info(out_fmt), odt)
            if self._in_domain is not None and arr.dtype.kind == "f":
                arr = to_unit(arr.astype(np.float64, copy=True), *self._in_domain, inplace=True)
                arr = arr.astype(in_info.dtype, copy=False)
        out = output_array(out, out_shape(arr, in_info, format_info(out_fmt)), odt)
        if arr.size:
            run_transform(self._get(in_fmt, out_fmt), arr, out, in_info, format_info(out_fmt))
            if self._formats is None and self._out_domain is not None and out.dtype.kind == "f":
                from_unit(out, *self._out_domain, inplace=True)
        return out

    def _explicit_input(
        self, data: Any, out_dtype: DTypeLike | None
    ) -> tuple[np.ndarray, int, int, np.dtype]:
        """``(array, input format, output format, output dtype)`` for the explicit-format form."""
        if out_dtype is not None:
            raise ValueError("out_dtype cannot be used with explicit formats; pick the output format instead")
        in_fmt, out_fmt = self._formats
        in_info = format_info(in_fmt)
        arr = as_array(data, None if isinstance(data, np.ndarray) else in_info.dtype)
        if arr.dtype != in_info.dtype:
            raise TypeError(
                f"input dtype {arr.dtype} does not match format {self.input_format} ({in_info.dtype}); "
                f"use .astype(np.{in_info.dtype})"
            )
        return arr, in_fmt, out_fmt, format_info(out_fmt).dtype

    def _apply_exact(
        self, arr: np.ndarray, out: np.ndarray | None, in_info: Any, out_info: Any, odt: np.dtype
    ) -> np.ndarray:
        """Convert through XYZ and the output colour space's own ``from_xyz``."""
        to_xyz, space = self._exact_out
        result = space.from_xyz(to_xyz.apply(arr, out_dtype=np.float64))
        if odt.kind == "f":
            result = result.astype(odt, copy=False)
        else:
            scaled = (
                np.clip(to_unit(result, *split_domain(space.device_domain)), 0.0, 1.0) * np.iinfo(odt).max
            )
            result = np.rint(scaled).astype(odt)
        result = result.reshape(out_shape(arr, in_info, out_info))
        if out is None:
            return result
        out[...] = result
        return out

    def to_device_link(self, version: float = 4.3, flags: Any = None) -> Profile:
        """A device link profile equivalent to this transform.

        Parameters
        ----------
        version : float, optional
            ICC version of the device link. Defaults to 4.3.
        flags : Flag, int or str, optional
            Extra ``cmsFLAGS_*`` for building the link. Defaults to None.

        Returns
        -------
        Profile
            The device link profile.

        Raises
        ------
        CMSError
            If the device link cannot be created.

        See Also
        --------
        Profile.ink_limiting : A ready-made CMYK device link.

        Examples
        --------
        >>> import lcms2
        >>> link = lcms2.Transform("sRGB", "Lab").to_device_link()
        >>> str(link.device_class)
        'link'
        """
        if self._formats is not None:
            h = self._get(*self._formats)
        else:
            first, last = self.profiles[0], self.profiles[-1]
            h = self._get(
                _lcms2.format_for_profile(first, 2, False),
                _lcms2.format_for_profile(last, 2, False, 0, output_side_is_pcs(last)),
            )
        return Profile._from_handle(
            _lcms2.transform_to_device_link(h, float(version), int(Flag.parse(flags)))
        )

    def to_cube(
        self, path: str | os.PathLike[str] | None = None, size: int = 33, *, title: str | None = None
    ) -> Path | str:
        """Write an RGB to RGB transform as a ``.cube`` 3D LUT, for video and photo editors.

        The transform is sampled on a ``size`` x ``size`` x ``size`` grid of float RGB in 0..1;
        outputs are clipped to 0..1. :meth:`Profile.from_cube` reads the file back.

        Parameters
        ----------
        path : str or os.PathLike, optional
            Destination file. Defaults to None, which returns the text instead.
        size : int, optional
            Grid points per axis, 2 to 65 (17, 33 and 65 are usual). Defaults to 33.
        title : str, optional
            The ``TITLE`` line. Defaults to None (no title).

        Returns
        -------
        pathlib.Path or str
            The path written, or the ``.cube`` text when ``path`` is None.

        Raises
        ------
        ValueError
            If the transform is not RGB to RGB, or ``size`` is outside 2..65.

        See Also
        --------
        Profile.from_cube : Read a ``.cube`` LUT as a device link.
        Transform.to_device_link : Save the transform as an ICC device link instead.

        Examples
        --------
        >>> import lcms2
        >>> text = lcms2.Transform("Display P3", "sRGB").to_cube(size=17, title="P3 to sRGB")
        >>> text.splitlines()[:2]
        ['TITLE "P3 to sRGB"', 'LUT_3D_SIZE 17']
        """
        first = self.profiles[0]
        src = first.color_space
        if first.device_class == DeviceClass.LINK and len(self.profiles) == 1:
            dst = first.pcs
        else:
            dst = self._out_space()
        if src != ColorSpaceSignature.RGB or dst != ColorSpaceSignature.RGB:
            raise ValueError(f"to_cube needs an RGB to RGB transform, not {src} to {dst}")
        apply = self if self._formats is None else Transform(self.to_device_link())
        return write_cube(apply, path, size, title)

    def __repr__(self) -> str:
        chain = " -> ".join(repr(p.description) for p in self.profiles)
        fmt = f" {self.input_format} -> {self.output_format}" if self._formats else ""
        extra = f" proof={self.proof.description!r}" if self.proof is not None else ""
        flags = self.flags & ~Flag.NOCACHE
        shown = f" flags={flags!r}" if flags else ""
        return f"<Transform {chain}{fmt} {self.intent.name.lower()}{extra}{shown}>"
