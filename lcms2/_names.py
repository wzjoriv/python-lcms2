"""
Name lookup shared by the registries: one normalizer and one error for unknown names.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable

from ._errors import UnknownNameError

__all__ = ["normalize_name", "unknown_name"]


def normalize_name(name: object) -> str:
    """The lookup key of a registry name: lower case with everything but letters and digits removed.

    ``"display_p3"``, ``"Display-P3"`` and ``"display p3"`` all give ``"displayp3"``.

    Examples
    --------
    >>> normalize_name("Display-P3") == normalize_name("display p3") == normalize_name("display_p3")
    True
    """
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def unknown_name(
    kind: str,
    name: object,
    names: Iterable[str],
    listing: str | None = None,
    error: type[UnknownNameError] = UnknownNameError,
) -> UnknownNameError:
    """An `error` for `name`, suggesting close matches among `names`.

    The message points to `listing` (for example ``"Profile.names()"``), or lists `names` when there is none.
    """
    names = list(names)
    by_key = {normalize_name(n): n for n in names}
    close = difflib.get_close_matches(normalize_name(name), list(by_key), n=3, cutoff=0.6)
    hint = f"; did you mean {', '.join(repr(by_key[k]) for k in close)}?" if close else "."
    see = f"See {listing} for the available names." if listing else f"Use one of: {', '.join(names)}."
    return error(f"unknown {kind} {name!r}{hint} {see}")
