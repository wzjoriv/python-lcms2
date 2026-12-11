"""
Channel names of device colour spaces.
"""

from __future__ import annotations

from collections.abc import Iterable

from ._constants import ColorSpaceSignature

__all__ = ["check_channel_names", "default_channel_names"]

_NAMES: dict[str, tuple[str, ...]] = {
    ColorSpaceSignature.RGB: ("r", "g", "b"),
    ColorSpaceSignature.GRAY: ("gray",),
    ColorSpaceSignature.CMYK: ("c", "m", "y", "k"),
    ColorSpaceSignature.CMY: ("c", "m", "y"),
    ColorSpaceSignature.LAB: ("l", "a", "b"),
    ColorSpaceSignature.XYZ: ("x", "y", "z"),
    ColorSpaceSignature.LUV: ("l", "u", "v"),
    ColorSpaceSignature.YCBCR: ("y", "cb", "cr"),
    ColorSpaceSignature.YXY: ("lum", "x", "y"),
    ColorSpaceSignature.HSV: ("h", "s", "v"),
    ColorSpaceSignature.HLS: ("h", "l", "s"),
}


def default_channel_names(signature: bytes | str | None, n_channels: int) -> tuple[str, ...]:
    """The conventional channel names of a data colour space.

    Parameters
    ----------
    signature : bytes, str or None
        ICC data colour space signature, padded or not (``b"CMYK"``, ``"Lab"``). None means
        the one an ICC writer picks: gray for one channel, RGB for three, ``nCLR`` otherwise.
    n_channels : int
        Channel count; a name table of another length falls back to ``ch1`` to ``chN``.

    Returns
    -------
    tuple of str
        One lower-case name per channel, unique within the space.

    See Also
    --------
    lcms2.Profile.channel_names : The names of a profile.

    Examples
    --------
    >>> default_channel_names(b"CMYK", 4)
    ('c', 'm', 'y', 'k')
    >>> default_channel_names("6CLR", 6)
    ('ch1', 'ch2', 'ch3', 'ch4', 'ch5', 'ch6')
    """
    if signature is None:
        signature = {1: "GRAY", 3: "RGB"}.get(n_channels, "")
    if isinstance(signature, bytes):
        signature = signature.decode("ascii", errors="replace")
    names = _NAMES.get(ColorSpaceSignature.from_signature(signature))
    if names is None or len(names) != n_channels:
        return tuple(f"ch{i}" for i in range(1, n_channels + 1))
    return names


def check_channel_names(names: Iterable[str], n_channels: int | None = None) -> tuple[str, ...]:
    """Validate channel names.

    Parameters
    ----------
    names : iterable of str
        One name per channel.
    n_channels : int, optional
        Expected channel count. Defaults to None (any count).

    Returns
    -------
    tuple of str
        The names.

    Raises
    ------
    TypeError
        If `names` is a single string or holds a non-string.
    ValueError
        If a name is empty, two names match ignoring case, or the count is not `n_channels`.

    Examples
    --------
    >>> check_channel_names(["h", "s", "v"], 3)
    ('h', 's', 'v')
    """
    if isinstance(names, str):
        raise TypeError(f"channel_names must be a sequence of names, not the string {names!r}")
    names = tuple(names)
    if not all(isinstance(n, str) for n in names):
        raise TypeError(f"channel_names must be strings, got {names!r}")
    if not names or not all(names):
        raise ValueError(f"channel_names must be non-empty strings, got {names!r}")
    if len({n.lower() for n in names}) != len(names):
        raise ValueError(f"channel_names must be unique ignoring case, got {names!r}")
    if n_channels is not None and len(names) != n_channels:
        raise ValueError(f"channel_names lists {len(names)} names but there are {n_channels} channels")
    return names
