"""On-disk cache of the built-in CMYK profiles."""

import pytest

import lcms2
from lcms2 import _builtins, _cache

NAME = "Coated CMYK"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.delenv("LCMS2_NO_CACHE", raising=False)
    monkeypatch.setenv("LCMS2_CACHE_DIR", str(tmp_path / "cache"))
    _builtins._cmyk_bytes.cache_clear()
    yield tmp_path / "cache"
    _builtins._cmyk_bytes.cache_clear()


def test_first_use_saves_and_next_process_reads(folder):
    built = _builtins._cmyk_bytes(NAME)
    files = list(folder.glob("*.icc"))
    assert len(files) == 1 and files[0].read_bytes() == built
    files[0].write_bytes(built[:-4] + b"MARK")
    _builtins._cmyk_bytes.cache_clear()
    assert _builtins._cmyk_bytes(NAME).endswith(b"MARK")


def test_profile_from_cache_matches_built(folder):
    built = lcms2.Profile.get(NAME).to_bytes()
    _builtins._cmyk_bytes.cache_clear()
    assert lcms2.Profile.get(NAME).to_bytes() == built


def test_damaged_file_is_rebuilt(folder):
    _builtins._cmyk_bytes(NAME)
    (path,) = folder.glob("*.icc")
    path.write_bytes(b"not a profile")
    _builtins._cmyk_bytes.cache_clear()
    data = _builtins._cmyk_bytes(NAME)
    assert len(data) > 1_000_000 and path.read_bytes() == data


def test_other_versions_are_removed(folder):
    folder.mkdir(parents=True)
    old = folder / "coated-cmyk-0123456789abcdef.icc"
    other = folder / "uncoated-cmyk-0123456789abcdef.icc"
    old.write_bytes(b"x")
    other.write_bytes(b"x")
    _builtins._cmyk_bytes(NAME)
    assert not old.exists() and other.exists()
    assert len(list(folder.glob("coated-cmyk-*.icc"))) == 1


def test_key_changes_with_version():
    assert _cache._key(NAME, "1.0.0") != _cache._key(NAME, "1.0.1")


def test_clear_cache(folder):
    _builtins._cmyk_bytes(NAME)
    lcms2.clear_cache()
    assert not folder.exists()
    lcms2.clear_cache()


def test_no_cache_env_writes_nothing(folder, monkeypatch):
    monkeypatch.setenv("LCMS2_NO_CACHE", "1")
    _builtins._cmyk_bytes(NAME)
    assert not folder.exists()


def test_unwritable_folder_falls_back(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_bytes(b"")
    monkeypatch.delenv("LCMS2_NO_CACHE", raising=False)
    monkeypatch.setenv("LCMS2_CACHE_DIR", str(blocker / "cache"))
    _builtins._cmyk_bytes.cache_clear()
    try:
        assert len(_builtins._cmyk_bytes(NAME)) > 1_000_000
    finally:
        _builtins._cmyk_bytes.cache_clear()


def test_default_folder_per_platform(monkeypatch):
    monkeypatch.delenv("LCMS2_NO_CACHE", raising=False)
    monkeypatch.delenv("LCMS2_CACHE_DIR", raising=False)
    folder = _cache.cache_dir()
    assert folder is not None and "python-lcms2" in str(folder)
