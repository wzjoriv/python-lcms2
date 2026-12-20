"""
Deprecated aliases kept until 1.0: a warning helper and a decorator for renamed keywords.
"""

from __future__ import annotations

import functools
import sys
import warnings
from collections.abc import Callable
from typing import Any, TypeVar

__all__ = ["renamed_keywords", "stacklevel_past_wrappers", "warn_deprecated"]

F = TypeVar("F", bound=Callable[..., Any])


def warn_deprecated(old: str, new: str, stacklevel: int = 3) -> None:
    """Issue the DeprecationWarning for `old`, naming its replacement `new`."""
    warnings.warn(
        f"{old} is deprecated; use {new} instead. It will be removed in 1.0.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def renamed_keywords(owner: str, **renames: str) -> Callable[[F], F]:
    """Accept the old keyword names in `renames` (old=new) with a DeprecationWarning.

    Passing both spellings raises TypeError.
    """

    def decorate(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            for old, new in renames.items():
                if old in kwargs:
                    if new in kwargs:
                        raise TypeError(f"{owner}() got both {old!r} and {new!r}; pass only {new!r}")
                    warn_deprecated(f"{owner}({old}=...)", f"{owner}({new}=...)")
                    kwargs[new] = kwargs.pop(old)
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def stacklevel_past_wrappers(stacklevel: int) -> int:
    """`stacklevel` for a ``warnings.warn`` in the calling function, not counting the frames of
    `renamed_keywords` wrappers on the way up, so the warning still points at the same caller."""
    frame = sys._getframe(1)
    level, extra = 1, 0
    while level < stacklevel and frame.f_back is not None:
        frame = frame.f_back
        if frame.f_code.co_filename == __file__:
            extra += 1
        else:
            level += 1
    return stacklevel + extra
