"""Transform(preserve_black=...): RGB and gray black into black ink only."""

import numpy as np
import pytest

import lcms2


@pytest.fixture(scope="module")
def coated():
    return lcms2.Profile("Coated CMYK")


@pytest.mark.parametrize("intent", ["perceptual", "relative"])
def test_text_black_is_k_only(coated, intent):
    t = lcms2.Transform("sRGB", coated, intent=intent, preserve_black=True)
    assert t(np.array([0, 0, 0], np.uint8)).tolist() == [0, 0, 0, 255]
    assert t(np.array([0, 0, 0], np.uint16)).tolist() == [0, 0, 0, 65535]
    assert t(np.array([0.0, 0, 0])).tolist() == [0, 0, 0, 100]
    other = t(np.array([[0.5, 0.5, 0.5], [1.0, 0, 0]]))
    plain = lcms2.Transform("sRGB", coated, intent=intent)(np.array([[0.5, 0.5, 0.5], [1.0, 0, 0]]))
    assert np.allclose(other, plain)


def test_gray_mode_prints_neutrals_in_black(coated):
    t = lcms2.Transform("sRGB", coated, preserve_black="gray")
    out = t(np.array([[0, 0, 0], [64, 64, 64], [128, 128, 128], [255, 255, 255], [128, 128, 129]], np.uint8))
    assert out[:4, :3].max() == 0
    assert out[0, 3] == 255 and out[3, 3] == 0
    assert out[0, 3] > out[1, 3] > out[2, 3] > out[3, 3]
    assert out[4, :3].max() > 0


def test_normalized_alpha_gray_input_and_convert(coated):
    t = lcms2.Transform("sRGB", coated, preserve_black=True, normalized=True)
    assert t(np.array([0.0, 0, 0])).tolist() == [0, 0, 0, 1]
    rgba = lcms2.Transform("sRGB", coated, preserve_black=True)(np.array([[0, 0, 0, 7]], np.uint8))
    assert rgba.tolist() == [[0, 0, 0, 255, 7]]
    gray = lcms2.Transform(lcms2.Profile.gray(), coated, preserve_black="gray")(
        np.array([[0, 255]], np.uint8)
    )
    assert gray.tolist() == [[[0, 0, 0, 255], [0, 0, 0, 0]]]
    assert lcms2.convert([0, 0, 0], "sRGB", "Coated CMYK", preserve_black=True).tolist() == [0, 0, 0, 255]


def test_needs_rgb_to_cmyk(coated):
    with pytest.raises(ValueError, match="RGB or gray input and CMYK output"):
        lcms2.Transform("sRGB", "Lab", preserve_black=True)
    with pytest.raises(ValueError, match="preserve_black must be"):
        lcms2.Transform("sRGB", coated, preserve_black="cmy")
