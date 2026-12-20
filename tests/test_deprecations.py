"""The 0.9 deprecated aliases: each warns, names its replacement and gives the same result."""

from __future__ import annotations

import numpy as np
import pytest

import lcms2
from lcms2 import ColorSpace, Profile, colormap
from lcms2.colorimetry import D50, D65, adapt, adaptation_matrix, lab_to_xyz, xyz_to_lab
from lcms2.colormap import Colormap
from lcms2.icc import ICCSpace
from lcms2.spaces import GraySpace, LogGraySpace, PrintCMYKSpace, srgb


def _undated(data: bytes) -> bytes:
    """Profile bytes without the header's creation date and profile ID."""
    out = bytearray(data)
    out[24:36] = bytes(12)
    out[84:100] = bytes(16)
    return bytes(out)


def _warns(old: str, new: str):
    return pytest.warns(DeprecationWarning, match=rf"{old}.* is deprecated; use {new}.*removed in 1\.0")


def test_profile_builtins():
    with _warns(r"Profile\.builtins\(\)", r"Profile\.names\(\)"):
        assert Profile.builtins() == Profile.names()


def test_profile_builtin():
    with _warns(r"Profile\.builtin\(\)", r"Profile\.get\(\)"):
        p = Profile.builtin("display p3")
    assert p.to_bytes() == Profile.get("display p3").to_bytes()


def test_profile_builtin_unknown_is_still_a_value_error():
    with _warns(r"Profile\.builtin", r"Profile\.get"), pytest.raises(ValueError):
        Profile.builtin("nope")


def test_colorspace_list():
    with _warns(r"ColorSpace\.list\(\)", r"ColorSpace\.names\(\)"):
        assert ColorSpace.list() == ColorSpace.names()


def test_colormap_list():
    with _warns(r"lcms2\.colormap\.list\(\)", r"lcms2\.colormap\.names\(\)"):
        assert colormap.list() == colormap.names() == Colormap.names()


def test_colormap_get_cls():
    class Sub(Colormap):
        pass

    with _warns(r"lcms2\.colormap\.get\(name, cls\)", r"cls\.get\(name\)"):
        cm = colormap.get("glacier", Sub)
    assert type(cm) is Sub and cm == Sub.get("glacier")


@pytest.mark.parametrize("func, arg", [(xyz_to_lab, D65), (lab_to_xyz, [50.0, 10.0, -5.0])])
def test_lab_white(func, arg):
    with _warns(rf"{func.__name__}\(white=\.\.\.\)", rf"{func.__name__}\(white_point=\.\.\.\)"):
        old = func(arg, white=D65)
    np.testing.assert_array_equal(old, func(arg, white_point=D65))


def test_adapt_white_keywords():
    with _warns(r"adapt\(src_white=", r"adapt\(src_white_point="):
        old = adapt(D65, src_white=D65, dst_white_point=D50)
    np.testing.assert_array_equal(old, adapt(D65, D65, D50))
    with pytest.warns(DeprecationWarning, match="dst_white"):
        old = adaptation_matrix(D65, dst_white=D50)
    np.testing.assert_array_equal(old, adaptation_matrix(D65, D50))


def test_renamed_keyword_twice_is_an_error():
    with pytest.raises(TypeError, match="both"):
        xyz_to_lab(D65, white=D65, white_point=D65)


@pytest.mark.parametrize("cls", [GraySpace, LogGraySpace])
def test_gray_white(cls):
    with _warns(rf"{cls.__name__}\(white=", rf"{cls.__name__}\(white_point="):
        old = cls(white=D65)
    np.testing.assert_array_equal(old.white, cls(white_point=D65).white)


def test_to_icc_profile_rendering_intent():
    with _warns(r"ColorSpace\.to_icc_profile\(rendering_intent=", r"ColorSpace\.to_icc_profile\(intent="):
        old = srgb.to_icc_profile(rendering_intent=0)
    assert (
        _undated(old.data)
        == _undated(srgb.to_icc_profile(intent=0).data)
        == _undated(srgb.to_icc_profile(intent="perceptual").data)
    )
    assert Profile.from_bytes(old.data).rendering_intent == lcms2.Intent.PERCEPTUAL


def test_icc_space_to_icc_profile_rendering_intent():
    icc = ICCSpace(srgb.to_icc_profile(version=2).data)
    with _warns(r"ICCSpace\.to_icc_profile\(rendering_intent=", r"ICCSpace\.to_icc_profile\(intent="):
        old = icc.to_icc_profile(version=2, rendering_intent=2)
    assert _undated(old.data) == _undated(icc.to_icc_profile(version=2, intent="saturation").data)
    assert old.data[64:68] == b"\x00\x00\x00\x02"


def test_print_cmyk_to_icc_profile_rendering_intent():
    space = PrintCMYKSpace()
    with _warns(
        r"PrintCMYKSpace\.to_icc_profile\(rendering_intent=", r"PrintCMYKSpace\.to_icc_profile\(intent="
    ):
        old = space.to_icc_profile(grid_size=5, rendering_intent=0)
    assert _undated(old.data) == _undated(space.to_icc_profile(grid_size=5, intent=0).data)


def test_profile_open_is_not_deprecated(tmp_path, recwarn):
    path = Profile("sRGB").save(tmp_path / "s.icc")
    assert Profile.open(path).to_bytes() == Profile.load(path).to_bytes()
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]
