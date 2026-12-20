"""
One-dimensional tone curves (gamma, parametric and tabulated).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import _lcms2

__all__ = ["CurveSegment", "ToneCurve"]

_TABLE_SIZE = 4096

# Number of parameters each parametric curve type takes (the sign selects the inverse).
_PARAM_COUNTS = {1: 1, 2: 3, 3: 4, 4: 5, 5: 7, 6: 4, 7: 5, 8: 5, 108: 1, 109: 1}

# LittleCMS's stand-in for an unbounded segment end.
_INF = 1e22


@dataclass(frozen=True)
class CurveSegment:
    """One piece of a segmented :class:`ToneCurve`, covering ``start < x <= end``.

    A segment is either parametric (``type`` and ``params`` as in :meth:`ToneCurve.parametric`)
    or sampled (``type=0`` and ``samples``, evenly spaced from ``start`` to ``end``).

    Parameters
    ----------
    start, end : float
        The domain of the segment; ``-math.inf`` / ``math.inf`` leave it open.
    type : int, optional
        Parametric curve type, or 0 for a sampled segment. Defaults to 0.
    params : sequence of float, optional
        The parameters of a parametric segment. Defaults to ().
    samples : array_like, optional
        For ``type=0``: at least 2 output values spanning the (finite) segment. Defaults to None.

    Raises
    ------
    ValueError
        For ``end <= start``, a sampled segment without samples or with an open end, or the wrong
        parameter count.

    See Also
    --------
    ToneCurve.segmented : Build a curve from segments.

    Examples
    --------
    >>> from lcms2 import CurveSegment
    >>> CurveSegment(0.0, 1.0, type=1, params=[2.2])
    CurveSegment(start=0.0, end=1.0, type=1, params=(2.2,), samples=None)
    """

    start: float
    end: float
    type: int = 0
    params: tuple[float, ...] = ()
    samples: np.ndarray | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "start", float(self.start))
        set_(self, "end", float(self.end))
        set_(self, "type", int(self.type))
        set_(self, "params", tuple(float(p) for p in np.atleast_1d(np.asarray(self.params, np.float64))))
        if not self.end > self.start:
            raise ValueError(f"a segment needs start < end, got {self.start} and {self.end}")
        if self.type == 0:
            if self.samples is None:
                raise ValueError("a sampled segment (type=0) needs samples")
            if math.isinf(self.start) or math.isinf(self.end):
                raise ValueError("a sampled segment needs a finite start and end")
            samples = np.asarray(self.samples, dtype=np.float32)
            if samples.ndim != 1 or samples.size < 2:
                raise ValueError(f"samples must be 1-D with at least 2 values, got shape {samples.shape}")
            samples.setflags(write=False)
            set_(self, "samples", samples)
            return
        count = _PARAM_COUNTS.get(abs(self.type))
        if count is None:
            raise ValueError(
                f"unsupported segment type {self.type}; use 0 (sampled) or one of {sorted(_PARAM_COUNTS)}"
            )
        if len(self.params) != count:
            raise ValueError(f"segment type {self.type} takes {count} parameter(s), got {len(self.params)}")
        if self.samples is not None:
            raise ValueError("samples only apply to sampled segments (type=0)")

    def _spec(self) -> tuple[float, float, int, Any]:
        lo = -_INF if math.isinf(self.start) else self.start
        hi = _INF if math.isinf(self.end) else self.end
        return (lo, hi, self.type, self.samples if self.type == 0 else self.params)


class ToneCurve:
    """A one-dimensional tone curve mapping 0..1 to 0..1.

    Build curves with the class methods :meth:`gamma`, :meth:`parametric`,
    :meth:`tabulated` or the presets :meth:`srgb`, :meth:`rec709` and :meth:`linear`,
    then evaluate them by calling the object on any array.

    Parameters
    ----------
    source : float or array_like
        A float builds a pure gamma curve; a 1-D ``uint16`` or float array builds a
        tabulated curve. (Internal code also passes an existing curve handle.)

    Raises
    ------
    ValueError
        If a table is not 1-D.
    TypeError
        If a table is of an unsupported dtype.

    See Also
    --------
    ToneCurve.parametric : Curves from the ICC parametric types.

    Examples
    --------
    >>> import numpy as np
    >>> from lcms2 import ToneCurve
    >>> g = ToneCurve.gamma(2.0)
    >>> g(np.array([0.0, 0.5, 1.0])).round(4).tolist()
    [0.0, 0.25, 1.0]
    """

    def __init__(self, source: float | ArrayLike | Any):
        if isinstance(source, (int, float, np.floating, np.integer)) and not isinstance(source, bool):
            source = _lcms2.curve_gamma(float(source))
        elif not _is_capsule(source):
            source = _lcms2.curve_tabulated(_table_array(source))
        self._handle = source

    @classmethod
    def _from_handle(cls, handle: Any) -> ToneCurve:
        """Wrap a curve capsule returned by the extension."""
        self = cls.__new__(cls)
        self._handle = handle
        return self

    # ---- Construction ----
    @classmethod
    def gamma(cls, gamma: float) -> ToneCurve:
        """Pure power-law curve ``y = x ** gamma``.

        Parameters
        ----------
        gamma : float
            The exponent (2.2 is a typical display gamma).

        Returns
        -------
        ToneCurve
            The power-law curve.

        See Also
        --------
        ToneCurve.parametric : Curves with offsets and linear segments.

        Examples
        --------
        >>> from lcms2 import ToneCurve
        >>> round(float(ToneCurve.gamma(2.2)(0.5)), 4)
        0.2176
        """
        return cls(_lcms2.curve_gamma(float(gamma)))

    @classmethod
    def parametric(cls, type: int, params: ArrayLike) -> ToneCurve:
        """Parametric curve of one of the ICC / LittleCMS types.

        Parameters
        ----------
        type : int
            1 (gamma), 2 (CIE 122-1966), 3 (IEC 61966-3), 4 (sRGB-style), 5, 6, 7, 8,
            108 or 109 (sigmoids). A negative type is the inverse curve.
        params : sequence of float
            Parameters for the type; the required count is 1, 3, 4, 5, 7, 4, 5, 5, 1, 1
            for types 1-8, 108, 109 respectively.

        Returns
        -------
        ToneCurve
            The parametric curve.

        Raises
        ------
        ValueError
            For an unknown type or the wrong number of parameters.

        See Also
        --------
        ToneCurve.gamma : The simple power-law case.

        Examples
        --------
        >>> from lcms2 import ToneCurve
        >>> ToneCurve.parametric(1, [2.0])(0.5)
        np.float64(0.25)
        """
        type = int(type)
        if abs(type) not in _PARAM_COUNTS:
            raise ValueError(
                f"unsupported parametric curve type {type}; use one of {sorted(_PARAM_COUNTS)} "
                "(negative for the inverse)"
            )
        values = np.atleast_1d(np.asarray(params, dtype=np.float64))
        if values.ndim != 1 or values.size != _PARAM_COUNTS[abs(type)]:
            raise ValueError(
                f"parametric curve type {type} takes {_PARAM_COUNTS[abs(type)]} parameter(s), "
                f"got {values.size}"
            )
        return cls(_lcms2.curve_parametric(type, values))

    @classmethod
    def tabulated(cls, values: ArrayLike) -> ToneCurve:
        """Curve interpolated from a table of samples evenly spaced on 0..1.

        Parameters
        ----------
        values : array_like
            1-D ``uint16`` (0..65535) or floating point (0..1) samples, at least 2.

        Returns
        -------
        ToneCurve
            The tabulated curve.

        Raises
        ------
        ValueError
            If ``values`` is not 1-D.
        TypeError
            If ``values`` is not a ``uint16`` or float array.

        See Also
        --------
        ToneCurve.table : The curve as a ``uint16`` table.

        Examples
        --------
        >>> import numpy as np
        >>> from lcms2 import ToneCurve
        >>> ToneCurve.tabulated(np.array([0.0, 0.25, 1.0]))(0.5)
        np.float64(0.25)
        """
        return cls(_lcms2.curve_tabulated(_table_array(values)))

    @classmethod
    def segmented(cls, segments: Sequence[CurveSegment | tuple]) -> ToneCurve:
        """Curve made of consecutive parametric and sampled segments.

        This is the ICC multi-segment curve: for example a linear toe joined to a power law, or a
        curve defined beyond 0..1 for floating point data.

        Parameters
        ----------
        segments : sequence of CurveSegment or tuple
            The pieces in increasing order, each a :class:`CurveSegment` or a tuple of its
            arguments ``(start, end, type, params)``, where a ``type`` 0 tuple takes its samples
            in place of ``params``. Each ``start`` should equal the previous ``end``.

        Returns
        -------
        ToneCurve
            The segmented curve; :attr:`segments` returns the pieces.

        Raises
        ------
        ValueError
            For an invalid segment, or segments that do not follow each other.
        CMSError
            If LittleCMS cannot build the curve.

        See Also
        --------
        CurveSegment : One piece.
        ToneCurve.segments : The pieces of an existing curve.

        Examples
        --------
        >>> import math
        >>> from lcms2 import CurveSegment, ToneCurve
        >>> c = ToneCurve.segmented([
        ...     CurveSegment(-math.inf, 0.5, type=6, params=[1.0, 0.5, 0.0, 0.0]),  # y = 0.5 x
        ...     CurveSegment(0.5, 1.0, samples=[0.25, 1.0]),  # then a steeper line to (1, 1)
        ... ])
        >>> c([0.2, 0.5, 0.75]).round(3).tolist()
        [0.1, 0.25, 0.625]
        """
        pieces = [s if isinstance(s, CurveSegment) else _segment_from_tuple(s) for s in segments]
        if not pieces:
            raise ValueError("a segmented curve needs at least one segment")
        for a, b in zip(pieces, pieces[1:], strict=False):
            if not math.isclose(a.end, b.start, rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(
                    f"segments must follow each other: one ends at {a.end}, the next starts at {b.start}"
                )
        return cls(_lcms2.curve_segmented([s._spec() for s in pieces]))

    @classmethod
    def srgb(cls) -> ToneCurve:
        """The sRGB transfer curve (encoded to linear).

        Returns
        -------
        ToneCurve
            The sRGB curve.

        See Also
        --------
        ToneCurve.rec709 : The Rec. 709 curve.

        Examples
        --------
        >>> from lcms2 import ToneCurve
        >>> round(float(ToneCurve.srgb()(0.5)), 4)
        0.214
        """
        return cls.parametric(4, [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045])

    @classmethod
    def rec709(cls) -> ToneCurve:
        """The Rec. 709 transfer curve (encoded to linear).

        Returns
        -------
        ToneCurve
            The Rec. 709 curve.

        See Also
        --------
        ToneCurve.srgb : The sRGB curve.

        Examples
        --------
        >>> from lcms2 import ToneCurve
        >>> round(float(ToneCurve.rec709()(1.0)), 4)
        1.0
        """
        return cls.parametric(4, [1 / 0.45, 1 / 1.099, 0.099 / 1.099, 1 / 4.5, 0.081])

    @classmethod
    def linear(cls) -> ToneCurve:
        """The identity curve.

        Returns
        -------
        ToneCurve
            A curve with ``y = x``.

        See Also
        --------
        ToneCurve.gamma : Curves with other exponents.

        Examples
        --------
        >>> from lcms2 import ToneCurve
        >>> ToneCurve.linear().is_linear
        True
        """
        return cls.gamma(1.0)

    # ---- Evaluation ----
    def __call__(self, x: ArrayLike) -> np.ndarray | np.float64 | np.uint16:
        """Evaluate the curve over an array (or scalar) of any shape.

        Floating point input (0..1) gives ``float64`` output; ``uint16`` input gives
        ``uint16`` output. Other integer dtypes are rejected to avoid guessing a scale.

        Parameters
        ----------
        x : array_like
            Input values, floats in 0..1 or ``uint16``.

        Returns
        -------
        numpy.ndarray, numpy.float64 or numpy.uint16
            The curve values, with the shape of ``x``; a NumPy scalar (``float64``, or ``uint16``
            for ``uint16`` input) when ``x`` is a scalar.

        Raises
        ------
        TypeError
            For integer input other than ``uint16``.

        See Also
        --------
        ToneCurve.table : The curve as a table.

        Examples
        --------
        >>> import numpy as np
        >>> from lcms2 import ToneCurve
        >>> ToneCurve.gamma(2.0)(np.array([[0.0, 1.0], [0.5, 0.5]])).shape
        (2, 2)
        """
        arr = np.asarray(x)
        if arr.dtype == np.uint16:
            out = _lcms2.curve_eval16(self._handle, arr)
        elif arr.dtype.kind in "iu":
            raise TypeError(
                f"cannot evaluate a curve on {arr.dtype} data; pass floats in 0..1 or a uint16 array "
                "(for example x.astype(np.float64) / 255)"
            )
        else:
            out = _lcms2.curve_eval(self._handle, arr)
        return out[()] if out.ndim == 0 else out

    # ---- Derived curves ----
    def inverse(self, n: int = _TABLE_SIZE) -> ToneCurve:
        """Inverse curve, analytic when possible, otherwise sampled at ``n`` points.

        Parameters
        ----------
        n : int, optional
            Number of samples used when no analytic inverse exists. Defaults to 4096.

        Returns
        -------
        ToneCurve
            The inverse curve.

        See Also
        --------
        ToneCurve.join : Combine a curve with the inverse of another.

        Examples
        --------
        >>> from lcms2 import ToneCurve
        >>> round(float(ToneCurve.gamma(2.0).inverse()(0.25)), 4)
        0.5
        """
        return ToneCurve(_lcms2.curve_reverse(self._handle, int(n)))

    def join(self, other: ToneCurve, n: int = _TABLE_SIZE) -> ToneCurve:
        """Join two curves: ``x -> other.inverse()(self(x))``, sampled at ``n`` points.

        This is the curve that, applied after ``other``, reproduces ``self``; joining a
        curve with itself gives the identity. To apply one curve after another, use
        :meth:`then`.

        Parameters
        ----------
        other : ToneCurve
            The curve whose inverse is applied.
        n : int, optional
            Number of samples. Defaults to 4096.

        Returns
        -------
        ToneCurve
            The joined curve.

        See Also
        --------
        ToneCurve.then : Apply one curve after another.

        Examples
        --------
        >>> from lcms2 import ToneCurve
        >>> round(float(ToneCurve.gamma(2.0).join(ToneCurve.gamma(2.0))(0.3)), 3)
        0.3
        """
        return ToneCurve(_lcms2.curve_join(self._handle, other, int(n)))

    def then(self, other: ToneCurve, n: int = _TABLE_SIZE) -> ToneCurve:
        """Compose two curves: ``x -> other(self(x))``, sampled at ``n`` points.

        Parameters
        ----------
        other : ToneCurve
            The curve applied after this one.
        n : int, optional
            Number of samples. Defaults to 4096.

        Returns
        -------
        ToneCurve
            The composed curve.

        Raises
        ------
        TypeError
            If ``other`` is not a :class:`ToneCurve`.

        See Also
        --------
        ToneCurve.join : Combine a curve with the inverse of another.

        Examples
        --------
        >>> from lcms2 import ToneCurve
        >>> c = ToneCurve.gamma(2.0).then(ToneCurve.gamma(1.5))
        >>> round(float(c(0.5)), 3)
        0.125
        """
        if not isinstance(other, ToneCurve):
            raise TypeError(f"expected a ToneCurve, got {type(other).__name__}")
        x = np.linspace(0.0, 1.0, int(n))
        return ToneCurve.tabulated(np.asarray(other(np.asarray(self(x), dtype=np.float64)), dtype=np.float64))

    def smooth(self, lam: float) -> ToneCurve:
        """Smoothed copy of the curve, for noisy tabulated curves (raises ``CMSError`` if the result
        would not be monotonic).

        Parameters
        ----------
        lam : float
            Smoothing strength; larger is smoother (0.1 to 1000 is typical).

        Returns
        -------
        ToneCurve
            The smoothed curve.

        Raises
        ------
        CMSError
            If the smoothed curve would not be monotonic.

        See Also
        --------
        ToneCurve.copy : Unsmoothed duplicate.

        Examples
        --------
        >>> import numpy as np
        >>> from lcms2 import ToneCurve
        >>> table = (np.linspace(0, 1, 64) ** 2.2 * 65535).astype(np.uint16)
        >>> ToneCurve.tabulated(table).smooth(1.0).is_monotonic
        True
        """
        return ToneCurve(_lcms2.curve_smooth(self._handle, float(lam)))

    def copy(self) -> ToneCurve:
        """Independent duplicate of the curve.

        Returns
        -------
        ToneCurve
            A copy that does not share state with this curve.

        See Also
        --------
        ToneCurve.smooth : A smoothed copy.

        Examples
        --------
        >>> from lcms2 import ToneCurve
        >>> c = ToneCurve.gamma(2.0)
        >>> c.copy() is c
        False
        """
        return ToneCurve(_lcms2.curve_copy(self._handle))

    def estimate_gamma(self, precision: float = 0.01) -> float:
        """Estimate the gamma that best matches the curve.

        Parameters
        ----------
        precision : float, optional
            Maximum acceptable mean error. When no single gamma reaches it (as for the sRGB
            curve), the tolerance is relaxed step by step up to 0.5 before :class:`~lcms2.CMSError` is
            raised. Defaults to 0.01.

        Returns
        -------
        float
            The estimated gamma.

        Raises
        ------
        CMSError
            If no gamma fits within the relaxed tolerance.

        See Also
        --------
        ToneCurve.gamma : Build a power-law curve.

        Examples
        --------
        >>> from lcms2 import ToneCurve
        >>> round(ToneCurve.gamma(2.2).estimate_gamma(), 1)
        2.2
        """
        tol = float(precision)
        while True:
            try:
                return _lcms2.curve_estimate_gamma(self._handle, tol)
            except _lcms2.LCMSError:
                if tol >= 0.5:
                    raise
                tol = min(tol * 2.0, 0.5)

    # ---- Properties ----
    @property
    def is_linear(self) -> bool:
        """True when the curve is the identity."""
        return _lcms2.curve_info(self._handle)["linear"]

    @property
    def is_monotonic(self) -> bool:
        """True when the curve never decreases (or never increases)."""
        return _lcms2.curve_info(self._handle)["monotonic"]

    @property
    def is_descending(self) -> bool:
        """True when the curve goes from high to low."""
        return _lcms2.curve_info(self._handle)["descending"]

    @property
    def is_multisegment(self) -> bool:
        """True when the curve is built from several segments."""
        return _lcms2.curve_info(self._handle)["multisegment"]

    @property
    def parametric_type(self) -> int:
        """Parametric type (negative for inverses); 0 for tabulated curves."""
        return _lcms2.curve_info(self._handle)["parametric_type"]

    @property
    def segments(self) -> list[CurveSegment]:
        """The pieces of the curve, as :class:`CurveSegment` (``-math.inf`` / ``math.inf`` for open ends).

        A gamma or parametric curve is one open segment; a float table is a sampled segment on
        0..1 between two constant ones; a 16-bit table has none.
        """
        out = []
        for lo, hi, kind, params in _lcms2.curve_segments(self._handle):
            lo = -math.inf if lo <= -_INF * 0.999 else lo
            hi = math.inf if hi >= _INF * 0.999 else hi
            if kind == 0:
                out.append(CurveSegment(lo, hi, samples=params))
            else:
                out.append(CurveSegment(lo, hi, type=kind, params=params))
        return out

    @property
    def table(self) -> np.ndarray:
        """The curve as a ``uint16`` table (4096 entries for parametric curves)."""
        return _lcms2.curve_table(self._handle)

    def __repr__(self) -> str:
        info = _lcms2.curve_info(self._handle)
        kind = f"parametric type {info['parametric_type']}" if info["parametric_type"] else "tabulated"
        try:
            gamma = f", gamma~{self.estimate_gamma(0.05):.3g}"
        except _lcms2.LCMSError:
            gamma = ""
        return f"ToneCurve({kind}, {info['entries']} entries{gamma})"


def _segment_from_tuple(spec: Any) -> CurveSegment:
    if not isinstance(spec, (tuple, list)) or len(spec) != 4:
        raise TypeError(f"a segment is a CurveSegment or a (start, end, type, params) tuple, got {spec!r}")
    start, end, kind, params = spec
    if int(kind) == 0:
        return CurveSegment(start, end, samples=params)
    return CurveSegment(start, end, type=kind, params=params)


def _is_capsule(obj: object) -> bool:
    return type(obj).__name__ == "PyCapsule"


def _table_array(values: ArrayLike) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"curve values must be a 1-D array, got shape {arr.shape}")
    if arr.dtype == np.uint16 or arr.dtype.kind == "f":
        return arr
    if arr.dtype.kind in "iu":
        raise TypeError(
            f"integer curve values must be uint16 (0..65535), got {arr.dtype}; "
            "use .astype(np.uint16) or pass floats in 0..1"
        )
    raise TypeError(f"curve values must be a uint16 or float array, got {arr.dtype}")
