"""
Device ranges and circular channels of generated profiles: the ``crsD`` and ``crsC`` tags.

Generated profiles map each device channel from its ``(lo, hi)`` range onto [0, 1]; ``crsD``
stores the ranges (``>I`` count, then ``>ff`` pairs) and ``crsC`` the channels holding an angle
(``>I`` count, then ``>I`` indices).
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from ._errors import ICCParseError

__all__ = [
    "INK_SIGNATURES",
    "MAX_ENCODEABLE_XYZ",
    "default_device_domain",
    "from_unit",
    "is_ink_signature",
    "is_unit_domain",
    "pack_circular_channels",
    "pack_device_domain",
    "split_domain",
    "to_unit",
    "unpack_circular_channels",
    "unpack_device_domain",
]

#: Ink data colour spaces, whose float values are percent of ink in Little CMS (``IsInkSpace``).
INK_SIGNATURES = frozenset({b"CMY ", b"CMYK"} | {f"{c}CLR".encode() for c in "56789ABCDEF"})


#: Largest XYZ value a 16-bit PCS code holds, and the top of Little CMS float XYZ.
MAX_ENCODEABLE_XYZ = 1.0 + 32767.0 / 32768.0


def is_ink_signature(signature: bytes | str) -> bool:
    """Whether a data colour space signature (padded or not) is an ink space.

    Parameters
    ----------
    signature : bytes or str
        Header signature such as ``b"CMYK"``, ``"CMY"`` or ``b"6CLR"``.

    Returns
    -------
    bool
        True for CMY, CMYK and 5CLR to FCLR.

    Examples
    --------
    >>> is_ink_signature("CMY"), is_ink_signature(b"RGB ")
    (True, False)
    """
    raw = signature.encode("ascii") if isinstance(signature, str) else bytes(signature)
    return raw.ljust(4)[:4] in INK_SIGNATURES


def default_device_domain(signature: bytes | str, n_channels: int) -> list[tuple[float, float]]:
    """The float device ranges Little CMS uses for a data colour space.

    Parameters
    ----------
    signature : bytes or str
        Header signature, padded or not.
    n_channels : int
        Channel count.

    Returns
    -------
    list of tuple of float
        One ``(lo, hi)`` pair per channel: 0 to 100 for ink spaces, L* 0 to 100 and a*, b* -128 to
        127 for Lab, 0 to `MAX_ENCODEABLE_XYZ` for XYZ, and 0 to 1 otherwise.

    See Also
    --------
    lcms2.Profile.device_domain : The ranges of a profile, honouring a ``crsD`` tag.

    Examples
    --------
    >>> default_device_domain("Lab", 3)
    [(0.0, 100.0), (-128.0, 127.0), (-128.0, 127.0)]
    """
    raw = (signature.encode("ascii") if isinstance(signature, str) else bytes(signature)).ljust(4)[:4]
    if is_ink_signature(raw):
        return [(0.0, 100.0)] * n_channels
    if raw == b"Lab ":
        return [(0.0, 100.0), (-128.0, 127.0), (-128.0, 127.0)]
    if raw == b"XYZ ":
        return [(0.0, MAX_ENCODEABLE_XYZ)] * 3
    return [(0.0, 1.0)] * n_channels


def pack_device_domain(domain: Sequence[tuple[float, float]]) -> bytes:
    """Body of a ``crsD`` tag.

    Parameters
    ----------
    domain : sequence of (lo, hi)
        One range per device channel.

    Returns
    -------
    bytes
        The tag body.

    Examples
    --------
    >>> unpack_device_domain(pack_device_domain([(0.0, 100.0)]))
    [(0.0, 100.0)]
    """
    return struct.pack(">I", len(domain)) + b"".join(struct.pack(">ff", lo, hi) for lo, hi in domain)


def unpack_device_domain(tag: bytes, n_channels: int | None = None) -> list[tuple[float, float]]:
    """The ``(lo, hi)`` pairs of a ``crsD`` tag body.

    Parameters
    ----------
    tag : bytes
        The tag body.
    n_channels : int, optional
        Expected channel count. Defaults to None (any count).

    Returns
    -------
    list of tuple of float
        One pair per channel.

    Raises
    ------
    ICCParseError
        If the tag is malformed or lists another channel count.

    Examples
    --------
    >>> unpack_device_domain(b"\\0\\0\\0\\0")
    []
    """
    count = struct.unpack_from(">I", tag, 0)[0] if len(tag) >= 4 else -1
    if count < 0 or (n_channels is not None and count != n_channels) or len(tag) < 4 + 8 * count:
        raise ICCParseError("malformed 'crsD' device domain tag")
    return [struct.unpack_from(">ff", tag, 4 + 8 * i) for i in range(count)]


def pack_circular_channels(channels: Iterable[int]) -> bytes:
    """Body of a ``crsC`` tag.

    Parameters
    ----------
    channels : iterable of int
        Device channels holding an angle.

    Returns
    -------
    bytes
        The tag body, channels sorted.

    Examples
    --------
    >>> sorted(unpack_circular_channels(pack_circular_channels({2, 0})))
    [0, 2]
    """
    ordered = sorted(channels)
    return struct.pack(">I", len(ordered)) + b"".join(struct.pack(">I", i) for i in ordered)


def unpack_circular_channels(tag: bytes) -> frozenset[int]:
    """The channels of a ``crsC`` tag body.

    Parameters
    ----------
    tag : bytes
        The tag body.

    Returns
    -------
    frozenset of int
        The circular channels.

    Raises
    ------
    ICCParseError
        If the tag is malformed.

    Examples
    --------
    >>> unpack_circular_channels(pack_circular_channels([1]))
    frozenset({1})
    """
    count = struct.unpack_from(">I", tag, 0)[0] if len(tag) >= 4 else -1
    if count < 0 or len(tag) < 4 + 4 * count:
        raise ICCParseError("malformed 'crsC' circular channel tag")
    return frozenset(struct.unpack_from(">I", tag, 4 + 4 * i)[0] for i in range(count))


def is_unit_domain(domain: Sequence[tuple[float, float]]) -> bool:
    """Whether every channel already spans [0, 1] (within ``numpy.allclose``).

    Parameters
    ----------
    domain : sequence of (lo, hi)
        One range per device channel.

    Returns
    -------
    bool
        True when no scaling is needed.

    Examples
    --------
    >>> is_unit_domain([(0.0, 1.0)] * 3), is_unit_domain([(0.0, 360.0)])
    (True, False)
    """
    lo, span = split_domain(domain)
    return bool(np.allclose(lo, 0.0) and np.allclose(span, 1.0))


def split_domain(domain: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(lo, span)`` float64 arrays of a domain.

    Parameters
    ----------
    domain : sequence of (lo, hi)
        One range per device channel.

    Returns
    -------
    tuple of numpy.ndarray
        Lower ends and widths.

    Examples
    --------
    >>> split_domain([(0.0, 360.0)])
    (array([0.]), array([360.]))
    """
    lo, hi = np.asarray(domain, dtype=np.float64).reshape(-1, 2).T
    return lo, hi - lo


def _array(values: Any) -> Any:
    """Arrays (and traced placeholders) as they are, other values as float64 arrays."""
    return values if hasattr(values, "shape") else np.asarray(values, dtype=np.float64)


def to_unit(values: Any, lo: np.ndarray, span: np.ndarray, *, inplace: bool = False) -> np.ndarray:
    """Device values in ``[lo, lo + span]`` mapped onto [0, 1].

    Parameters
    ----------
    values : array-like
        ``(..., channels)`` device values; a single channel may lack the channel axis.
    lo, span : numpy.ndarray
        From `split_domain`.
    inplace : bool, optional
        Overwrite `values` (a float64 array). Defaults to False.

    Returns
    -------
    numpy.ndarray
        The scaled values.

    Examples
    --------
    >>> to_unit([50.0], *split_domain([(0.0, 100.0)]))
    array([0.5])
    """
    if not inplace:
        return (_array(values) - lo) / span
    view = values[..., : lo.size] if lo.size > 1 else values
    view -= lo
    view /= span
    return values


def from_unit(values: Any, lo: np.ndarray, span: np.ndarray, *, inplace: bool = False) -> np.ndarray:
    """[0, 1] values mapped back onto the device range; the inverse of `to_unit`.

    Parameters
    ----------
    values : array-like
        ``(..., channels)`` values in [0, 1]; a single channel may lack the channel axis.
    lo, span : numpy.ndarray
        From `split_domain`.
    inplace : bool, optional
        Overwrite `values` (a float array). Defaults to False.

    Returns
    -------
    numpy.ndarray
        The device values.

    Examples
    --------
    >>> from_unit([0.5], *split_domain([(0.0, 100.0)]))
    array([50.])
    """
    if not inplace:
        return _array(values) * span + lo
    view = values[..., : lo.size] if lo.size > 1 else values
    view *= span
    view += lo
    return values
