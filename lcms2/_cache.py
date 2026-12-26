"""
On-disk cache of the built-in CMYK profiles, so a new process reads them instead of building them again.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

from ._constants import CACHE_DIR_ENV, NO_CACHE_ENV

__all__ = ["cache_dir", "clear_cache", "load", "store"]

_APP = "python-lcms2"
_SUFFIX = ".icc"
_PACKAGE = Path(__file__).parent
#: sources whose code decides the built CMYK profiles, hashed into each cache key
_SOURCES = (
    "spaces/_press.py",
    "spaces/_print_cmyk.py",
    "icc/_writer/output.py",
    "icc/_writer/medium.py",
    "icc/_interp.py",
    "_data/cmyk_spaces.csv",
)


def cache_dir() -> Path | None:
    """The folder the cache lives in, or None when caching is off or there is no file system to use."""
    if os.environ.get(NO_CACHE_ENV):
        return None
    if override := os.environ.get(CACHE_DIR_ENV):
        return Path(override)
    if sys.platform == "emscripten":
        return None
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        return Path(base) / _APP / "Cache" if base else None
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Caches" / _APP
    return Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache") / _APP


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in name.lower())


def _key(name: str, version: str) -> str:
    digest = hashlib.sha256(f"{version}\0{name}".encode())
    for rel in _SOURCES:
        try:
            digest.update((_PACKAGE / rel).read_bytes())
        except OSError:
            pass
    return digest.hexdigest()[:16]


def _path(folder: Path, name: str, version: str) -> Path:
    return folder / f"{_slug(name)}-{_key(name, version)}{_SUFFIX}"


def load(name: str, version: str) -> bytes | None:
    """The cached profile bytes for a built-in name, or None when there are none."""
    folder = cache_dir()
    if folder is None:
        return None
    try:
        return _path(folder, name, version).read_bytes()
    except OSError:
        return None


def store(name: str, version: str, data: bytes) -> None:
    """Save profile bytes for a built-in name and remove that name's files from other versions.

    Failures are ignored: the profile is then built again by the next process.
    """
    folder = cache_dir()
    if folder is None:
        return
    target = _path(folder, name, version)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, target)
        for old in folder.glob(f"{_slug(name)}-*{_SUFFIX}"):
            if old != target:
                old.unlink(missing_ok=True)
    except OSError:
        pass


def clear_cache() -> None:
    """Delete the built-in CMYK profiles python-lcms2 saved on disk.

    ``Profile.get("Coated CMYK")`` and ``"Uncoated CMYK"`` build a profile of about 1.6 MB on first
    use, which takes a second or two, and save it in the user cache folder so later processes read it
    instead: ``%LOCALAPPDATA%\\python-lcms2\\Cache`` on Windows, ``~/Library/Caches/python-lcms2`` on
    macOS and ``~/.cache/python-lcms2`` elsewhere (``$XDG_CACHE_HOME`` when set). The folder holds at
    most one file per built-in CMYK profile, about 3.2 MB in all; files from other python-lcms2
    versions are removed when a new one is saved.

    Set ``LCMS2_NO_CACHE=1`` to never read or write the folder, or ``LCMS2_CACHE_DIR`` to use another
    folder. Profiles already loaded in this process stay in memory.

    See Also
    --------
    Profile.get : Open a built-in profile by name.

    Examples
    --------
    >>> import lcms2
    >>> lcms2.clear_cache()
    """
    folder = cache_dir()
    if folder is None or not folder.is_dir():
        return
    for path in folder.iterdir():
        if path.suffix == _SUFFIX or path.name.endswith(".tmp"):
            path.unlink(missing_ok=True)
    try:
        folder.rmdir()
    except OSError:
        pass
