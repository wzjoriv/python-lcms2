"""Profile.channel_names, colorant_table and device_domain."""

import numpy as np
import pytest

import lcms2
from lcms2 import spaces
from lcms2.icc._io.colorant_tags import encode_colorant_table
from lcms2.icc._pcs import encode_lab_pcs


@pytest.mark.parametrize("name", lcms2.Profile.builtins())
def test_builtin_names_match_channel_count(name):
    p = lcms2.Profile(name)
    assert len(p.channel_names) == p.channels == len(p.device_domain)


def test_names_by_color_space():
    assert lcms2.Profile("sRGB").channel_names == ("r", "g", "b")
    assert lcms2.Profile("Lab").channel_names == ("l", "a", "b")
    assert lcms2.Profile("Coated CMYK").channel_names == ("c", "m", "y", "k")
    assert lcms2.Profile("sRGB").colorant_table() is None


def test_ranges_of_device_spaces():
    assert lcms2.Profile("sRGB").device_domain == [(0.0, 1.0)] * 3
    assert lcms2.Profile("Lab").device_domain == [(0.0, 100.0), (-128.0, 127.0), (-128.0, 127.0)]
    assert lcms2.Profile("Coated CMYK").device_domain == [(0.0, 100.0)] * 4
    assert lcms2.Profile("XYZ").device_domain[0] == (0.0, pytest.approx(1.99997, abs=1e-5))


def test_generated_profile_uses_crsd():
    p = lcms2.Profile.from_space(spaces.oklch)
    assert p.device_domain == spaces.oklch.device_domain
    assert p.channel_names == ("l", "c", "h")


def test_clrt_round_trip_with_pcs_values():
    p = lcms2.Profile("Coated CMYK")
    labs = np.array([[50.0, -20.0, 30.0], [60.0, 40.0, 10.0], [90.0, -5.0, 80.0], [5.0, 0.0, 0.0]])
    names = ["Cyan", "Magenta", "Yellow", "Black"]
    codes = np.rint(encode_lab_pcs(labs) * 65535.0).astype(int)
    p.write_tag_raw("clrt", encode_colorant_table(zip(names, codes.tolist(), strict=True)))
    assert p.channel_names == tuple(names)
    table = p.colorant_table()
    assert [n for n, _ in table] == names
    assert np.allclose([lab for _, lab in table], labs, atol=0.01)
    assert p.colorant_table(output=True) is None


def test_clrt_with_wrong_count_falls_back():
    p = lcms2.Profile("Coated CMYK")
    p.write_tag_raw("clrt", encode_colorant_table([("Only", (0, 0, 0))]))
    assert p.channel_names == ("c", "m", "y", "k")


def test_clro_is_read_separately():
    p = lcms2.Profile("Coated CMYK")
    p.write_tag_raw("clro", encode_colorant_table([("A", (0, 0, 0))]))
    assert [n for n, _ in p.colorant_table(output=True)] == ["A"]
    assert p.colorant_table() is None


def test_saved_nclr_space_gives_names_and_ranges():
    class Inks(spaces.ColorSpace):
        name = "test-profile-inks"
        n_channels = 5
        icc_colour_space_signature = b"5CLR"
        channel_names = ("cyan", "magenta", "yellow", "black", "spot")
        device_domain = (0.0, 100.0)

        def to_xyz(self, v):
            return np.stack([1 - v[..., 0] / 100, 1 - v[..., 1] / 100, 1 - v[..., 2] / 100], -1)

        def from_xyz(self, x):
            return np.concatenate([(1 - x) * 100, np.zeros_like(x[..., :2])], -1)

    p = lcms2.Profile.from_space(Inks())
    assert p.channel_names == Inks.channel_names
    assert p.device_domain == [(0.0, 100.0)] * 5
    assert all(len(lab) == 3 for _, lab in p.colorant_table())


def test_colorant_table_v2_lab_encoding():
    from lcms2.icc import read_colorant_table
    from lcms2.icc._io.colorant_tags import encode_colorant_table

    body = encode_colorant_table([("Paper", (0xFF00, 0x8000, 0x8000))])
    lab = read_colorant_table(body, "Lab", legacy=True)[0][1]
    assert abs(lab[0] - 100.0) < 1e-3 and abs(lab[1]) < 1e-3 and abs(lab[2]) < 1e-3
