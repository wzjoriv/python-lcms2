"""
The colorantTableType tag body of ``clrt`` and ``clro``.
"""

from __future__ import annotations

__all__ = ["decode_colorant_table", "encode_colorant_table"]

import struct
from collections.abc import Iterable, Sequence

from ..._errors import ICCParseError

_ENTRY = struct.Struct(">32s3H")
_HEADER = struct.Struct(">4s4xI")


def decode_colorant_table(body: bytes) -> list[tuple[str, tuple[int, int, int]]]:
    """Decode a colorantTableType body.

    Parameters
    ----------
    body : bytes
        The tag body: ``'clrt'``, 4 reserved bytes, a ``>I`` count, then per colorant a
        32-byte null-padded ASCII name and three ``>H`` PCS values.

    Returns
    -------
    list of tuple
        ``(name, (v1, v2, v3))`` per colorant, the PCS values still as 16-bit codes.

    Raises
    ------
    ICCParseError
        If the body is not a complete colorantTableType.

    See Also
    --------
    encode_colorant_table : The inverse.

    Examples
    --------
    >>> decode_colorant_table(encode_colorant_table([("Cyan", (1, 2, 3))]))
    [('Cyan', (1, 2, 3))]
    """
    if len(body) < _HEADER.size or body[:4] != b"clrt":
        raise ICCParseError("malformed colorantTableType tag")
    count = _HEADER.unpack_from(body)[1]
    if len(body) < _HEADER.size + _ENTRY.size * count:
        raise ICCParseError("truncated colorantTableType tag")
    out = []
    for i in range(count):
        raw, *pcs = _ENTRY.unpack_from(body, _HEADER.size + _ENTRY.size * i)
        out.append((raw.split(b"\0", 1)[0].decode("ascii", errors="replace"), tuple(pcs)))
    return out


def encode_colorant_table(entries: Iterable[tuple[str, Sequence[int]]]) -> bytes:
    """Encode a colorantTableType body.

    Parameters
    ----------
    entries : iterable of (str, sequence of int)
        A colorant name (at most 31 ASCII characters) and its three 16-bit PCS values.

    Returns
    -------
    bytes
        The tag body.

    Raises
    ------
    ValueError
        If a name is not ASCII or longer than 31 characters.

    See Also
    --------
    decode_colorant_table : The inverse.

    Examples
    --------
    >>> len(encode_colorant_table([("Cyan", (0, 0, 0))]))
    50
    """
    entries = list(entries)
    out = _HEADER.pack(b"clrt", len(entries))
    for name, pcs in entries:
        raw = name.encode("ascii")
        if len(raw) > 31:
            raise ValueError(f"colorant name {name!r} is longer than 31 characters")
        out += _ENTRY.pack(raw, *(int(v) for v in pcs))
    return out
