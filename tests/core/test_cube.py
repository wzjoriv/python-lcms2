"""``.cube`` 3D LUTs: reading as device links and writing transforms."""

import pickle

import numpy as np
import pytest

import lcms2


def look(rgb):
    """An asymmetric test look: every channel does something different."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.stack([0.5 * r, 0.25 + 0.5 * g, b**2], axis=-1)


def cube_text(size=5, title="Test look", fn=look, shaper=None):
    axis = np.linspace(0, 1, size)
    lines = [f'TITLE "{title}"'] if title else []
    if shaper is not None:
        lines.append(f"LUT_1D_SIZE {len(shaper)}")
    lines.append(f"LUT_3D_SIZE {size}")
    if shaper is not None:
        lines += [f"{v} {v} {v}" for v in shaper]
    for b in axis:  # red changes fastest
        for g in axis:
            for r in axis:
                lines.append(" ".join(f"{v:.6f}" for v in fn(np.array([r, g, b]))))
    return "\n".join(lines) + "\n"


@pytest.fixture
def cube_file(tmp_path):
    path = tmp_path / "look.cube"
    path.write_text(cube_text())
    return path


def test_from_cube_applies_the_look_in_rgb_order(cube_file):
    lut = lcms2.Profile.from_cube(cube_file)
    assert lut.device_class == lcms2.DeviceClass.LINK
    assert lut.description == "Test look"
    rgb = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0.5, 0.5, 0.5]])
    np.testing.assert_allclose(lcms2.Transform(lut)(rgb), look(rgb), atol=1e-3)


def test_profile_and_load_read_cube_files(cube_file):
    for lut in (lcms2.Profile(str(cube_file)), lcms2.Profile(cube_file), lcms2.Profile.load(cube_file)):
        assert lut.device_class == lcms2.DeviceClass.LINK
    out = lcms2.Transform(str(cube_file))(np.array([255, 255, 255], np.uint8))
    np.testing.assert_array_equal(out, [128, 191, 255])


def test_cube_detected_by_content(tmp_path):
    path = tmp_path / "look.txt"
    path.write_text(cube_text())
    assert lcms2.Profile.load(path).device_class == lcms2.DeviceClass.LINK


def test_from_bytes_without_final_newline_and_title():
    lut = lcms2.Profile.from_cube(cube_text(title=None).rstrip("\n").encode())
    np.testing.assert_allclose(
        lcms2.Transform(lut)([0.0, 1.0, 1.0]), look(np.array([0.0, 1.0, 1.0])), atol=1e-3
    )


def test_non_ascii_path(tmp_path):
    path = tmp_path / "lóok ü.cube"
    path.write_text(cube_text())
    assert lcms2.Profile(path).description == "Test look"


def test_shaper_and_cube(tmp_path):
    shaper = np.linspace(0, 1, 16) ** 2
    lut = lcms2.Profile.from_cube(cube_text(fn=lambda v: v, shaper=shaper).encode())
    np.testing.assert_allclose(lcms2.Transform(lut)([0.5, 0.5, 0.5]), [0.25, 0.25, 0.25], atol=5e-3)


def test_cube_profile_round_trips_as_icc(cube_file, tmp_path):
    lut = lcms2.Profile.from_cube(cube_file)
    again = pickle.loads(pickle.dumps(lut))
    saved = lcms2.Profile.load(lut.save(tmp_path / "look.icc"))
    rgb = np.random.default_rng(1).random((50, 3))
    expected = lcms2.Transform(lut)(rgb)
    np.testing.assert_allclose(lcms2.Transform(again)(rgb), expected, atol=1e-6)
    np.testing.assert_allclose(lcms2.Transform(saved)(rgb), expected, atol=1e-6)


def test_cube_in_a_profile_chain(cube_file):
    out = lcms2.Transform([lcms2.Profile(cube_file), "sRGB", "sRGB"])(np.array([0, 0, 255], np.uint8))
    np.testing.assert_array_equal(out, [0, 64, 255])
    lab = lcms2.Transform([lcms2.Profile(cube_file), "sRGB", "Lab"])(np.array([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(lab, lcms2.convert([0.0, 0.25, 0.0], "sRGB", "Lab"), atol=0.05)


@pytest.mark.parametrize(
    "text",
    [b"LUT_3D_SIZE 2\n0 0 0\n", b"LUT_3D_SIZE 99\n0 0 0\n", b"not a cube\n", b"LUT_IN_VIDEO_RANGE\n"],
)
def test_invalid_cube(text):
    with pytest.raises(lcms2.CMSError):
        lcms2.Profile.from_cube(text)


def test_missing_cube_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        lcms2.Profile.from_cube(tmp_path / "missing.cube")


def test_to_cube_round_trip_is_exact_on_the_grid(tmp_path):
    t = lcms2.Transform(lcms2.Profile.from_cube(cube_text().encode()))
    path = t.to_cube(tmp_path / "again.cube", size=5, title="Again")
    assert path.read_text().startswith('TITLE "Again"\nLUT_3D_SIZE 5\n')
    back = lcms2.Transform(lcms2.Profile(path))
    nodes = np.stack(np.meshgrid(*[np.linspace(0, 1, 5)] * 3), axis=-1).reshape(-1, 3)
    np.testing.assert_allclose(back(nodes), look(nodes), atol=1e-3)


def test_to_cube_approximates_a_profile_conversion(tmp_path):
    t = lcms2.Transform("Adobe RGB", "sRGB")
    back = lcms2.Transform(lcms2.Profile(t.to_cube(tmp_path / "a.cube", size=33)))
    rgb = np.random.default_rng(2).random((200, 3))
    err = np.abs(back(rgb) - np.clip(t(rgb), 0, 1))
    assert np.median(err) < 0.002 and err.max() < 0.05  # interpolation error, larger where clipped


def test_to_cube_text_and_device_link_and_explicit_formats():
    text = lcms2.Transform(lcms2.Profile.from_cube(cube_text().encode())).to_cube(size=5)
    assert text.splitlines()[0] == "LUT_3D_SIZE 5"
    assert len(text.splitlines()) == 1 + 5**3
    explicit = lcms2.Transform("sRGB", "RGB_8", "Adobe RGB", "RGB_8").to_cube(size=3)
    assert len(explicit.splitlines()) == 1 + 27


def test_to_cube_errors():
    with pytest.raises(ValueError, match="RGB to RGB"):
        lcms2.Transform("sRGB", "Lab").to_cube()
    with pytest.raises(ValueError, match="size"):
        lcms2.Transform("sRGB", "Adobe RGB").to_cube(size=1)
