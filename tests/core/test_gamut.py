"""Gamut boundary descriptors: lcms2.Gamut and Profile.gamut()."""

import threading

import numpy as np
import pytest

import lcms2


@pytest.fixture(scope="module")
def srgb():
    return lcms2.Profile("sRGB").gamut()


def test_contains_shapes_and_scalars(srgb):
    assert srgb.contains([50, 0, 0]) and isinstance(srgb.contains([50, 0, 0]), np.bool_)
    out = srgb.contains(np.zeros((4, 5, 3)) + [50, 0, 0])
    assert out.shape == (4, 5) and out.dtype == bool and out.all()
    assert [60, 20, 20] in srgb and [60, 0, -120] not in srgb
    with pytest.raises(ValueError, match="one Lab colour"):
        [[50, 0, 0]] in srgb  # noqa: B015


def test_device_colours_are_inside_and_far_colours_outside(srgb):
    rgb = np.random.default_rng(3).random((2000, 3)) * 0.9 + 0.05
    assert srgb.contains(lcms2.convert(rgb, "sRGB", "Lab")).mean() > 0.99
    assert not srgb.contains([[50, 150, 0], [50, 0, 150], [50, -150, 0], [110, 0, 0], [-10, 0, 0]]).any()


def test_wider_gamut_contains_more(srgb):
    p3 = lcms2.Profile("Display P3").gamut()
    lab = lcms2.convert(np.random.default_rng(4).random((5000, 3)), "Display P3", "Lab")
    assert p3.contains(lab).sum() > srgb.contains(lab).sum()


def test_agrees_with_proofing_gamut_check(srgb):
    lab = lcms2.convert(np.random.default_rng(5).random((3000, 3)), "ProPhoto RGB", "Lab")
    rgb = lcms2.convert(lab, "Lab", "sRGB")
    exact = np.all((rgb >= -1e-3) & (rgb <= 1 + 1e-3), axis=-1)
    assert (srgb.contains(lab) == exact).mean() > 0.8  # 16 x 16 sectors: approximate near the boundary


def test_nan_is_outside_and_ignored_when_building(srgb):
    assert not srgb.contains([np.nan, 0, 0])
    g = lcms2.Gamut([[50, 20, 20], [np.nan, 0, 0], [50, -20, -20]])
    assert g.size == 3 and "Gamut" in repr(g)


def test_cmyk_profile():
    cmyk = lcms2.Profile.cmyk().gamut(steps=9)
    assert cmyk.contains([50, 0, 0]) and not cmyk.contains([50, 0, -100])


def test_contains_from_threads(srgb):
    lab = lcms2.convert(np.random.default_rng(6).random((20000, 3)), "sRGB", "Lab")
    expected = srgb.contains(lab)
    results = [None] * 4

    def work(i):
        results[i] = srgb.contains(lab)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for r in results:
        np.testing.assert_array_equal(r, expected)


def test_errors():
    with pytest.raises(ValueError, match="at least one"):
        lcms2.Gamut(np.zeros((0, 3)))
    with pytest.raises(ValueError, match="length 3"):
        lcms2.Gamut([[1, 2]])
    for p in (lcms2.Profile("Lab"), lcms2.Profile.gray()):
        with pytest.raises(ValueError, match="colour device profile"):
            p.gamut()
    with pytest.raises(ValueError, match="colour device profile"):
        lcms2.Transform("sRGB", "Adobe RGB").to_device_link().gamut()
    with pytest.raises(ValueError, match="steps"):
        lcms2.Profile("sRGB").gamut(steps=1)


@pytest.mark.parametrize("name", ["sRGB", "Display P3"])
def test_neutral_axis_is_inside_to_white_and_black(name):
    g = lcms2.Profile(name).gamut()
    L = np.array([0, 0.1, 1, 2, 50, 98, 99, 99.9, 100])
    assert g.contains(np.c_[L, 0 * L, 0 * L]).all()
    assert not g.contains([[100.5, 0, 0], [-0.5, 0, 0]]).any()


def test_cmyk_paper_white_is_inside():
    g = lcms2.Profile.cmyk().gamut(steps=9)
    L = np.array([98, 99, 100])
    assert g.contains(np.c_[L, 0 * L, 0 * L]).all()
