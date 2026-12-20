"""
The registry of named color spaces and its shared instances.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from .._names import normalize_name, unknown_name

if TYPE_CHECKING:
    from ._base import ColorSpace

__all__ = ["INSTANCES", "REGISTRY", "get", "lookup", "register", "registry_key"]

REGISTRY: dict[str, type[ColorSpace]] = {}
INSTANCES: dict[type, ColorSpace] = {}


def registry_key(name: object) -> str:
    """The registry key for `name`: lower case with ``-`` separators."""
    return str(name).lower().replace("_", "-")


def register(cls: type[ColorSpace], key: str) -> None:
    """Register `cls` as `key`, warning when it replaces an unrelated class."""
    existing = REGISTRY.get(key)
    redefined = existing is not None and (existing.__module__, existing.__qualname__) == (
        cls.__module__,
        cls.__qualname__,
    )
    if existing is not None and existing is not cls and not redefined:
        warnings.warn(
            f"ColorSpace {cls.__module__}.{cls.__qualname__} replaces "
            f"{existing.__module__}.{existing.__qualname__} as {key!r}; "
            "set a distinct `name` class attribute to keep both",
            stacklevel=3,
        )
    REGISTRY[key] = cls


def lookup(name: str) -> type[ColorSpace] | None:
    """The class registered as `name` (case, spaces, ``-`` and ``_`` ignored), or None."""
    cls = REGISTRY.get(registry_key(name))
    if cls is None:
        key = normalize_name(name)
        cls = next((c for k, c in REGISTRY.items() if normalize_name(k) == key), None)
    return cls


def get(name: str) -> ColorSpace:
    """The registered color space called `name` (case, spaces, ``-`` and ``_`` ignored), as an instance.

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
    UnknownNameError
        If no space is registered under `name` (a :class:`KeyError`); the message suggests
        close matches.
    TypeError
        If the space needs constructor arguments.

    See Also
    --------
    lcms2.spaces.ColorSpace.names : The registered names.

    Examples
    --------
    >>> from lcms2.spaces import get
    >>> get("OKLab").n_channels
    3
    """
    cls = lookup(name)
    if cls is None:
        raise unknown_name("color space", name, sorted(REGISTRY), "ColorSpace.names()")
    space = INSTANCES.get(cls)
    if space is None:
        space = INSTANCES[cls] = cls()
    return space
