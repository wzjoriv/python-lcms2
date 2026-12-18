"""
The API a browser (Pyodide) app uses: profiles from bytes, CMYK built-ins and large image transforms.
"""

import numpy as np

import lcms2
from lcms2.spaces import oklab


def test_srgb_to_coated_cmyk_from_bytes():
    srgb = lcms2.Profile.from_bytes(lcms2.Profile.srgb().to_bytes())
    cmyk = lcms2.Profile.from_bytes(lcms2.Profile.builtin("Coated CMYK").to_bytes())
    t = lcms2.Transform(srgb, cmyk, intent="perceptual")
    out = t.apply(np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
    assert out.shape == (2, 4) and np.all(out[1] < 0.02)


def test_profile_transform_single_colour():
    lab = lcms2.Profile.srgb().transform(np.array([1.0, 1.0, 1.0]), "Lab")
    assert abs(lab[0] - 100) < 0.01


def test_large_image_transform():
    image = np.random.default_rng(0).integers(0, 256, (600, 500, 3), dtype=np.uint8)
    t = lcms2.Transform(lcms2.Profile.srgb(), "RGB_8", lcms2.Profile("Display P3"), "RGB_8")
    out = t.apply(image)
    assert out.shape == image.shape and out.dtype == np.uint8


def test_profile_from_space():
    p = lcms2.Profile.from_space(oklab)
    assert isinstance(oklab, lcms2.ColorSpace) and p.to_bytes()[36:40] == b"acsp"
