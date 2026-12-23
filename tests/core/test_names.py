"""Registry names, UnknownNameError, white point names and intent spellings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import lcms2
from lcms2 import CGATS, Colormap, ColorSpace, Profile, UnknownNameError
from lcms2.colorimetry import CIECAM02, D50, D65, adapt, adaptation_matrix, lab_to_xyz, xyz_to_lab
from lcms2.spaces import GraySpace, LogGraySpace


@pytest.mark.parametrize("name", ["display_p3", "Display-P3", "display p3", "DISPLAY P3"])
def test_one_normalizer_for_every_registry(name):
    assert Profile.get(name).description == "Display P3"
    assert Profile(name).description == "Display P3"
    assert ColorSpace.get(name) is lcms2.spaces.get("display-p3")


@pytest.mark.parametrize("name", ["glacier_r", "Glacier-R", "glacier r", "GLACIER_R"])
def test_colormap_names_normalize(name):
    assert Colormap.get(name) == Colormap.get("glacier").reversed()


def test_listed_names_are_canonical():
    assert all(Profile.get(n).description for n in Profile.names())
    assert all(ColorSpace.get(n).name == n for n in ColorSpace.names() if n not in ("print-cmyk",))
    assert all(Colormap.get(n).name == n for n in Colormap.names())
    assert lcms2.colormap.names() == Colormap.names()


def test_private_srgb_is_hidden_but_resolves():
    assert "_sRGB" not in lcms2.RGB_SPACES and "_sRGB" not in Profile.names()
    assert Profile("_sRGB").color_space == Profile("sRGB").color_space


@pytest.mark.parametrize(
    "lookup, typo, listing",
    [
        (Profile.get, "displya p3", r"Profile\.names\(\)"),
        (ColorSpace.get, "displya p3", r"ColorSpace\.names\(\)"),
        (lcms2.spaces.get, "displya p3", r"ColorSpace\.names\(\)"),
        (Colormap.get, "glaicer", r"Colormap\.names\(\)"),
        (lcms2.colormap.get, "glaicer", r"Colormap\.names\(\)"),
    ],
)
def test_unknown_name_error(lookup, typo, listing):
    with pytest.raises(UnknownNameError, match=rf"did you mean .*See {listing}"):
        lookup(typo)
    with pytest.raises(KeyError):
        lookup("zzzz")
    with pytest.raises(ValueError):
        lookup("zzzz")


def test_unknown_profile_is_also_file_not_found():
    with pytest.raises(FileNotFoundError) as info:
        Profile("dispaly p3")
    assert isinstance(info.value, UnknownNameError)
    assert "'Display P3'" in str(info.value)


def test_convert_unknown_name():
    with pytest.raises(UnknownNameError, match=r"Profile\.names\(\) and ColorSpace\.names\(\)"):
        lcms2.convert([0.5, 0.5, 0.5], "nope", "sRGB")


def test_white_point_names():
    np.testing.assert_array_equal(xyz_to_lab(D65, white_point="d65"), xyz_to_lab(D65, white_point=D65))
    np.testing.assert_array_equal(lab_to_xyz([50, 1, 2], white_point="D50"), lab_to_xyz([50, 1, 2]))
    np.testing.assert_array_equal(adapt(D65, "D65", "D50"), adapt(D65, D65, D50))
    np.testing.assert_array_equal(adaptation_matrix("D65", "D50"), adaptation_matrix(D65, D50))
    assert (
        CIECAM02("D65").forward([0.2, 0.2, 0.2]).tolist() == CIECAM02(D65).forward([0.2, 0.2, 0.2]).tolist()
    )
    np.testing.assert_array_equal(GraySpace(white_point="D65").white, D65)
    np.testing.assert_array_equal(LogGraySpace(white_point="D65").white, D65)
    a = lcms2.WHITE_POINTS[2]["A"]["xyY"]
    np.testing.assert_allclose(
        xyz_to_lab([a[0] / a[1], 1, (1 - a[0] - a[1]) / a[1]], white_point="A"), [100, 0, 0], atol=1e-9
    )
    with pytest.raises(ValueError, match="unknown illuminant"):
        xyz_to_lab(D65, white_point="D66")


@pytest.mark.parametrize(
    "text, intent",
    [
        ("perc", lcms2.Intent.PERCEPTUAL),
        ("rel", lcms2.Intent.RELATIVE_COLORIMETRIC),
        ("relative-colorimetric", lcms2.Intent.RELATIVE_COLORIMETRIC),
        ("sat", lcms2.Intent.SATURATION),
        ("abs", lcms2.Intent.ABSOLUTE_COLORIMETRIC),
        ("Absolute Colorimetric", lcms2.Intent.ABSOLUTE_COLORIMETRIC),
    ],
)
def test_intent_spellings(text, intent):
    assert lcms2.Intent.parse(text) is intent


def test_intent_error_lists_spellings():
    with pytest.raises(ValueError, match="Use one of: perceptual, .*, perc, .*numbers 0-3"):
        lcms2.Intent.parse("vivid")


def test_save_returns_the_path(tmp_path):
    assert Profile("sRGB").save(tmp_path / "a.icc") == Path(tmp_path / "a.icc")
    assert CGATS.from_columns({"A": [1.0]}).save(str(tmp_path / "a.txt")) == tmp_path / "a.txt"
    assert Profile.load(tmp_path / "a.icc").to_bytes() == Profile("sRGB").to_bytes()


@pytest.mark.parametrize(
    ("call", "suggestion"),
    [
        (lambda: lcms2.convert([1.0, 0.0, 0.0], "sRGB", "oklhc"), "'oklch'"),
        (lambda: lcms2.Profile.rgb("D6S"), "'D65'"),
        (lambda: lcms2.convert([255, 0, 0], "sRGB", "Lab", intent="perceptul"), "'perceptual'"),
        (lambda: lcms2.delta_e([50, 0, 0], [51, 0, 0], method="200"), "'2000'"),
    ],
)
def test_every_name_lookup_suggests_close_names(call, suggestion):
    with pytest.raises(lcms2.UnknownNameError, match="did you mean") as info:
        call()
    assert suggestion in str(info.value)
    assert isinstance(info.value, ValueError)


def test_short_choices_are_listed_and_long_ones_point_to_a_listing():
    with pytest.raises(lcms2.UnknownNameError, match=r"Use one of: 2000, 76, 94, bfd, cmc\."):
        lcms2.delta_e([50, 0, 0], [51, 0, 0], method="xyz")
    with pytest.raises(lcms2.UnknownNameError, match=r"lcms2\.WHITE_POINTS\[2\]"):
        lcms2.Profile.rgb("Q99")
    with pytest.raises(lcms2.UnknownNameError, match="pass a path to an ICC file"):
        lcms2.convert([1.0, 0.0, 0.0], "sRGB", "nosuchspace")
