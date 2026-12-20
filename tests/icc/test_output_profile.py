"""Output profiles from PrintCMYKSpace / Profile.cmyk and the built-in CMYK profiles."""

import os
import time

import numpy as np
import pytest

import lcms2
from lcms2.colorimetry import delta_e, xyz_to_lab
from lcms2.spaces import PrintCMYKSpace


@pytest.fixture(scope="module")
def coated():
    return lcms2.Profile("Coated CMYK")


def _lab_grid(n=11):
    axes = [np.linspace(0, 100, n), np.linspace(-128, 127, n), np.linspace(-128, 127, n)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def test_builtin_header(coated):
    assert coated.device_class == lcms2.DeviceClass.OUTPUT
    assert coated.color_space == "CMYK" and coated.pcs == "Lab"
    for intent in ("perceptual", "relative", "saturation"):
        assert coated.is_clut(intent, "output") and coated.is_clut(intent, "input")
    assert "approximation" in coated.copyright.lower()
    assert lcms2.Profile("uncoated").description == "Uncoated CMYK"
    assert {"Coated CMYK", "Uncoated CMYK"} <= set(lcms2.Profile.builtins())


@pytest.mark.parametrize("intent", ["perceptual", "relative", "saturation", "absolute"])
def test_b2a_respects_the_ink_limit(coated, intent):
    ink = lcms2.Transform("Lab", coated, intent=intent)(_lab_grid())
    assert ink.sum(-1).max() <= 330.5
    assert coated.tac <= 330.5


def test_a2b_matches_the_model(coated):
    space = PrintCMYKSpace()
    ink = np.random.default_rng(1).random((2000, 4)) * 100
    lab = lcms2.Transform(coated, "Lab", intent="relative")(ink)
    de = delta_e(lab, xyz_to_lab(space.to_xyz(ink)), "76")
    assert np.percentile(de, 99) < 0.5


def test_relative_round_trip_in_gamut(coated):
    ink = np.random.default_rng(2).random((3000, 4)) * 100
    ink = ink[ink.sum(-1) <= 300]
    to_lab = lcms2.Transform(coated, "Lab", intent="relative")
    lab = to_lab(ink)
    back = to_lab(lcms2.Transform("Lab", coated, intent="relative")(lab))
    de = delta_e(lab, back, "2000")
    assert np.median(de) < 0.5
    assert np.percentile(de, 95) < 2.0


def test_paper_white_and_black(coated):
    t = lcms2.Transform("sRGB", coated, intent="relative")
    white, black = t(np.array([[1.0, 1, 1], [0, 0, 0]]))
    assert np.abs(white).max() < 0.5
    assert 300 < black.sum() <= 330.5 and black[3] > 80


@pytest.mark.parametrize("intent", ["perceptual", "relative"])
def test_srgb_red_prints_magenta_and_yellow(coated, intent):
    c, m, y, k = lcms2.Transform("sRGB", coated, intent=intent)(np.array([1.0, 0, 0]))
    assert m > 75 and y > 75 and c < 10 and k < 10


def test_perceptual_keeps_shadow_detail(coated):
    dark = np.array([[0.0, 0, 0], [0.04, 0.04, 0.04]])
    rel = lcms2.Transform("sRGB", coated, intent="relative")(dark)
    per = lcms2.Transform("sRGB", coated, intent="perceptual")(dark)
    to_lab = lcms2.Transform(coated, "Lab", intent="relative")
    assert np.ptp(to_lab(per)[:, 0]) > np.ptp(to_lab(rel)[:, 0])


def test_absolute_keeps_paper_colour(coated):
    lab = lcms2.Transform(coated, "Lab", intent="absolute")(np.zeros(4))
    assert lab[0] == pytest.approx(95, abs=0.3) and lab[2] == pytest.approx(-2, abs=0.3)


@pytest.mark.parametrize("version", [2, 4])
def test_profile_cmyk(version):
    p = lcms2.Profile.cmyk(tac=280, gcr=1.0, black_start=0, version=version)
    assert p.version // 1 == version
    ink = lcms2.Transform("Lab", p)(_lab_grid(7))
    assert ink.sum(-1).max() <= 280.5
    grey = lcms2.Transform("Lab", p)(np.array([50.0, 0, 0]))
    assert grey[:3].max() < 1.5 and grey[3] > 50
    white = lcms2.Transform("Lab", p)(np.array([100.0, 0, 0]))
    assert np.abs(white).max() < 0.5


def test_space_profile_uses_the_intent_tables():
    p = lcms2.Profile(PrintCMYKSpace(tac=300))
    per = lcms2.Transform("sRGB", p, intent="perceptual")(np.array([1.0, 0, 0]))
    rel = lcms2.Transform("sRGB", p, intent="relative")(np.array([1.0, 0, 0]))
    assert not np.allclose(per, rel, atol=0.5)


def test_strict_and_bad_version():
    with pytest.raises(lcms2.ICCWriteError):
        PrintCMYKSpace().to_icc_profile(strict=True)
    with pytest.raises(ValueError):
        PrintCMYKSpace().to_icc_profile(version=5)


@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timing bound is unreliable on shared CI runners")
def test_cmyk_tables_are_quick_to_build():
    start = time.process_time()
    PrintCMYKSpace("Uncoated CMYK").to_icc_profile()
    assert time.process_time() - start < 2.0


def _chroma(profile, rgb, intent):
    lab = lcms2.Transform(profile, "Lab", intent="relative")(
        lcms2.Transform("sRGB", profile, intent=intent)(rgb)
    )
    return np.hypot(lab[..., 1], lab[..., 2])


@pytest.mark.parametrize("name", ["Coated CMYK", "Uncoated CMYK"])
def test_perceptual_keeps_primary_chroma(name):
    p = lcms2.Profile(name)
    red_blue = np.array([[1.0, 0, 0], [0, 0, 1]])
    assert (_chroma(p, red_blue, "perceptual") > _chroma(p, red_blue, "relative") - 4).all()


@pytest.mark.parametrize("name", ["Coated CMYK", "Uncoated CMYK"])
@pytest.mark.parametrize("colour", [[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1]])
def test_perceptual_chroma_grows_toward_the_primary(name, colour):
    ramp = 1.0 - np.linspace(0, 1, 33)[:, None] * (1.0 - np.array(colour))
    chroma = _chroma(lcms2.Profile(name), ramp, "perceptual")
    assert chroma[-1] > chroma.max() - 1.0
