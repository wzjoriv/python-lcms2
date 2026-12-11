"""
Generated profiles keep their accuracy after a round trip through bytes or a file.
"""

import numpy as np
import pytest

from lcms2 import Intent, Profile, Transform
from lcms2.icc._io.profile import ICCProfile
from lcms2.spaces import cmyk, hsv, lch, oklab, oklch, srgb


def _rgb():
    rng = np.random.default_rng(7)
    corners = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1], [0.5, 0.5, 0.5]],
        dtype=np.float64,
    )
    return np.concatenate([corners, 0.1 + 0.9 * rng.random((2000, 3))])


def _reloaded(space, how, tmp_path):
    profile = Profile.from_space(space)
    if how == "bytes":
        return Profile.from_bytes(profile.to_bytes())
    path = tmp_path / f"{space.name}.icc"
    profile.save(path)
    return Profile.open(path)


def _errors(space, profile, intent=Intent.RELATIVE_COLORIMETRIC):
    rgb = _rgb()
    got = Transform([Profile.srgb(), profile], intent=intent).apply(rgb)
    expected = srgb.transform(rgb, space)
    lo, hi = np.array(space.device_domain, dtype=np.float64).T
    err = np.abs(got - expected) / (hi - lo)
    for ch in space.circular_device_channels:
        err[:, ch] = np.minimum(err[:, ch], 1.0 - err[:, ch])
    return err.max(axis=-1)


@pytest.mark.parametrize("how", ["bytes", "file"])
def test_cmyk_red_survives_round_trip(how, tmp_path):
    profile = _reloaded(cmyk, how, tmp_path)
    assert profile._source_space is None
    got = Transform([Profile.srgb(), profile]).apply(np.array([[1.0, 0.0, 0.0]]))
    np.testing.assert_allclose(got[0], [0.0, 100.0, 100.0, 0.0], atol=0.5)


@pytest.mark.parametrize("how", ["bytes", "file"])
@pytest.mark.parametrize(
    ("space", "p99", "worst"),
    [(cmyk, 0.004, 0.02), (hsv, 0.01, 0.5), (oklab, 0.002, 0.01)],
    ids=["cmyk", "hsv", "oklab"],
)
def test_reloaded_profile_accuracy(space, p99, worst, how, tmp_path):
    err = _errors(space, _reloaded(space, how, tmp_path))
    assert np.percentile(err, 99) < p99
    assert err[:7].max() < worst / 4
    assert err.max() < worst


@pytest.mark.parametrize("space", [cmyk, oklab], ids=["cmyk", "oklab"])
def test_perceptual_matches_colorimetric_from_srgb(space):
    profile = Profile.from_bytes(Profile.from_space(space).to_bytes())
    assert profile.has_tag("A2B1") and profile.has_tag("B2A1")
    perceptual = _errors(space, profile, Intent.PERCEPTUAL)
    assert np.percentile(perceptual, 99) < 0.004


def test_version2_cmyk_accuracy():
    data = cmyk.to_icc_profile(version=2)["bytes"]
    assert np.percentile(_errors(cmyk, Profile.from_bytes(data)), 99) < 0.004


def _without_circular_tag(data):
    parsed = ICCProfile.from_bytes(data)
    h = parsed.header
    return ICCProfile.build_bytes(
        version=h.version,
        device_class=h.device_class,
        data_colour_space=h.data_colour_space,
        pcs=h.pcs,
        rendering_intent=h.rendering_intent,
        tags={sig: body for sig, body in parsed.tags.items() if sig != b"crsC"},
    )


@pytest.mark.parametrize(
    ("space", "p99", "worst", "p99_plain"),
    [(lch, 0.006, 0.02, 0.01), (oklch, 0.012, 0.04, 0.025)],
    ids=["lch", "oklch"],
)
@pytest.mark.parametrize("version", [2, 4])
def test_hue_seam_stays_between_grid_nodes(space, p99, worst, p99_plain, version):
    data = space.to_icc_profile(version=version)["bytes"]
    if version == 2:
        assert ICCProfile.from_bytes(data).header.pcs == b"Lab "
    chromatic = np.delete(np.arange(len(_rgb())), [6, 7])
    err = _errors(space, Profile.from_bytes(data))[chromatic]
    assert np.percentile(err, 99) < p99
    assert err.max() < worst
    plain = _errors(space, Profile.from_bytes(_without_circular_tag(data)))
    assert np.percentile(plain, 99) < p99_plain
