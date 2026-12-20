"""
The ``meta`` dictionary and multi-language text of :class:`lcms2.Profile`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from typing import Any

from . import _lcms2

__all__ = ["ProfileMetadata", "TEXT_TAGS", "locale_key", "parse_locale", "text_tag"]

#: Tag signature of each text field of a profile.
TEXT_TAGS = {"description": "desc", "manufacturer": "dmnd", "model": "dmdd", "copyright": "cprt"}


def text_tag(field: str) -> str:
    """The tag signature of a text field name such as ``"description"``."""
    try:
        return TEXT_TAGS[str(field).lower()]
    except KeyError:
        raise ValueError(f"unknown text field {field!r}; use one of {', '.join(TEXT_TAGS)}") from None


def locale_key(language: str, country: str) -> str:
    """``"en-US"`` from ``("en", "US")``; ``"en"`` without a country, ``""`` without a language."""
    return f"{language}-{country}" if country else language


def parse_locale(key: str) -> tuple[str, str]:
    """``("en", "US")`` from ``"en-US"``, ``"en_US"`` or ``"en"``; ``("", "")`` from ``""``."""
    if not isinstance(key, str):
        raise TypeError(f"a language key must be a string such as 'en-US', got {type(key).__name__}")
    parts = key.replace("_", "-").split("-") if key else ["", ""]
    if len(parts) == 1:
        parts.append("")
    language, country = parts if len(parts) == 2 else ("?", "?")
    if len(language) not in (0, 2) or len(country) not in (0, 2) or (country and not language):
        raise ValueError(
            f"language key must be 'll' or 'll-CC' (ISO 639-1 language, ISO 3166 country), got {key!r}"
        )
    return language.lower(), country.upper()


class ProfileMetadata(MutableMapping[str, str]):
    """Live ``dict``-like view of a profile's ``meta`` tag (an ICC ``dict`` of name/value strings).

    Reading returns the entries in file order; every change is written to the profile at once and
    kept by :meth:`~lcms2.Profile.to_bytes` and :meth:`~lcms2.Profile.save`. Removing the last
    entry removes the tag. Localised display names, which the ICC ``dict`` type allows, are not
    read or written.

    Examples
    --------
    >>> import lcms2
    >>> p = lcms2.Profile("sRGB")
    >>> p.metadata["Look"] = "warm"
    >>> dict(lcms2.Profile.from_bytes(p.to_bytes()).metadata)
    {'Look': 'warm'}
    """

    __slots__ = ("_profile",)

    def __init__(self, profile: Any) -> None:
        self._profile = profile

    def _items(self) -> dict[str, str]:
        return dict(_lcms2.profile_read_dict(self._profile._handle))

    def _store(self, items: Mapping[str, str]) -> None:
        pairs = []
        for name, value in items.items():
            if not isinstance(name, str) or not isinstance(value, str):
                raise TypeError(
                    f"metadata names and values must be str, got {type(name).__name__}: {type(value).__name__}"
                )
            if not name:
                raise ValueError("metadata names must not be empty")
            pairs.append((name, value))
        profile = self._profile
        _lcms2.profile_write_dict(profile._handle, pairs)
        profile._handle = _lcms2.profile_open(_lcms2.profile_to_bytes(profile._handle))
        profile._source_bytes = None
        profile._source_space = None

    def __getitem__(self, name: str) -> str:
        return self._items()[name]

    def __setitem__(self, name: str, value: str) -> None:
        items = self._items()
        items[name] = value
        self._store(items)

    def __delitem__(self, name: str) -> None:
        items = self._items()
        del items[name]
        self._store(items)

    def __iter__(self) -> Iterator[str]:
        return iter(self._items())

    def __len__(self) -> int:
        return len(self._items())

    def update(self, other: Any = (), /, **kwargs: str) -> None:  # one write instead of one per item
        """Add or replace entries from a mapping or ``(name, value)`` pairs, in one write."""
        items = self._items()
        items.update(other, **kwargs)
        self._store(items)

    def clear(self) -> None:
        """Remove every entry (and the ``meta`` tag)."""
        self._store({})

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return self._items() == dict(other)
        return NotImplemented

    def __repr__(self) -> str:
        return f"ProfileMetadata({self._items()!r})"
