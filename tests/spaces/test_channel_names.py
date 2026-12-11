"""Channel names of color spaces."""

import pytest

from lcms2 import spaces
from lcms2.icc import ICCSpace
from lcms2.spaces import ColorSpace


@pytest.mark.parametrize("name", ColorSpace.list())
def test_every_registered_space_has_valid_names(name):
    try:
        space = spaces.get(name)
    except TypeError:
        pytest.skip("needs constructor arguments")
    names = space.channel_names
    assert isinstance(names, tuple) and len(names) == space.n_channels
    assert len({n.lower() for n in names}) == len(names)


@pytest.mark.parametrize(
    ("space", "names"),
    [
        (spaces.srgb, ("r", "g", "b")),
        (spaces.cmyk, ("c", "m", "y", "k")),
        (spaces.gray, ("gray",)),
        (spaces.loggray, ("gray",)),
        (spaces.xyz_d50, ("x", "y", "z")),
        (spaces.hsv, ("h", "s", "v")),
        (spaces.hwb, ("h", "w", "b")),
        (spaces.lch, ("l", "c", "h")),
        (spaces.oklab, ("l", "a", "b")),
        (spaces.oklch, ("l", "c", "h")),
        (spaces.rec2100_pq, ("r", "g", "b")),
    ],
)
def test_builtin_names(space, names):
    assert space.channel_names == names


def test_unknown_signature_numbers_channels():
    space = ColorSpace(n_channels=5, to_xyz=lambda v: v[..., :3], from_xyz=lambda x: x.repeat(2, -1)[..., :5])
    assert space.channel_names == ("ch1", "ch2", "ch3", "ch4", "ch5")


def test_constructor_names_override():
    space = ColorSpace(
        to_xyz=lambda v: v,
        from_xyz=lambda x: x,
        device_domain=[(0.0, 1.0)] * 3,
        channel_names=["p", "q", "s"],
    )
    assert space.channel_names == ("p", "q", "s")


@pytest.mark.parametrize(
    ("names", "error"),
    [
        (("a", "b"), ValueError),
        (("a", "A", "c"), ValueError),
        (("a", "", "c"), ValueError),
        ("abc", TypeError),
    ],
)
def test_invalid_names_rejected_at_class_creation(names, error):
    with pytest.raises(error):

        class Bad(ColorSpace):
            _abstract = False
            n_channels = 3
            channel_names = names

            def to_xyz(self, v):
                return v

            def from_xyz(self, x):
                return x


def test_instance_length_checked():
    with pytest.raises(ValueError, match="2 names"):
        ColorSpace(
            to_xyz=lambda v: v, from_xyz=lambda x: x, device_domain=[(0.0, 1.0)] * 3, channel_names=["a", "b"]
        )


def test_subclass_names_survive_icc_round_trip():
    class Inks(ColorSpace):
        name = "test-channel-inks"
        n_channels = 5
        icc_colour_space_signature = b"5CLR"
        channel_names = ("cyan", "magenta", "yellow", "black", "spot")
        device_domain = (0.0, 100.0)

        def to_xyz(self, v):
            return v[..., :3] / 100.0

        def from_xyz(self, x):
            return x.repeat(2, -1)[..., :5] * 100.0

    result = Inks().to_icc_profile()
    assert any("clrt" in n for n in result["notes"])
    assert ICCSpace(result["bytes"]).channel_names == Inks.channel_names
