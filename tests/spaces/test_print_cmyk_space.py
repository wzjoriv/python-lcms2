"""PrintCMYKSpace: ink model, separation, ink limit and black generation."""

import numpy as np
import pytest

from lcms2.colorimetry import delta_e, lab_to_xyz, xyz_to_lab
from lcms2.spaces import PrintCMYKSpace, srgb

GREEN_TINT = np.array([20.0, 0.0, 20.0, 0.0])
GREEN_TINT_AIMS = {"Coated CMYK": (91.0, 10.6), "Uncoated CMYK": (90.1, 12.7)}
TINT_TOLERANCE = 1.5
RAMPS = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0]]
)


@pytest.fixture(scope="module")
def press():
    return PrintCMYKSpace()


def _printable(n, tac, seed=0):
    ink = np.random.default_rng(seed).random((n, 4)) * 100.0
    return ink[ink.sum(-1) <= tac]


def test_paper_is_white_and_solids_match_the_aims(press):
    lab = xyz_to_lab(press.to_xyz(np.array([[0, 0, 0, 0], [0, 0, 0, 100]], float)))
    assert np.allclose(lab[0], [100, 0, 0], atol=1e-9)
    assert lab[1, 0] < 20


def test_round_trip_of_printable_colours(press):
    ink = _printable(3000, press.tac)
    lab = xyz_to_lab(press.to_xyz(ink))
    back = xyz_to_lab(press.to_xyz(press.from_xyz(press.to_xyz(ink))))
    de = delta_e(lab, back, "76")
    assert np.median(de) < 0.05
    assert np.percentile(de, 95) < 1.0


@pytest.mark.parametrize("tac", [240, 300, 330])
def test_separation_respects_the_ink_limit(tac):
    space = PrintCMYKSpace(tac=tac)
    lab = np.stack(np.meshgrid(np.linspace(0, 100, 9), *[np.linspace(-120, 120, 9)] * 2, indexing="ij"), -1)
    ink = space.from_xyz(lab_to_xyz(lab.reshape(-1, 3)))
    assert ink.sum(-1).max() <= tac + 1e-6
    assert ink.min() >= 0 and ink.max() <= 100


def test_full_gcr_prints_greys_in_black_only():
    space = PrintCMYKSpace(gcr=1.0, black_start=0)
    grey = srgb.to_xyz(np.linspace(0.3, 0.95, 8)[:, None].repeat(3, 1))
    ink = space.from_xyz(grey)
    assert np.abs(ink[:, :3]).max() < 0.5


def test_more_gcr_means_more_black():
    grey = srgb.to_xyz(np.array([0.5, 0.5, 0.5]))
    k = [PrintCMYKSpace(gcr=g).from_xyz(grey)[3] for g in (0.0, 0.5, 1.0)]
    assert k[0] < k[1] < k[2]


def test_black_start_and_black_max():
    light = srgb.to_xyz(np.array([0.95, 0.95, 0.95]))
    assert PrintCMYKSpace(gcr=1.0, black_start=30).from_xyz(light)[3] == 0.0
    dark = np.zeros(3)
    assert PrintCMYKSpace(black_max=80).from_xyz(dark)[3] <= 80 + 1e-9


def test_overrides_and_validation():
    paper = PrintCMYKSpace(primaries={"paper": (90, 0, 5)}).media_white
    assert paper[2] < PrintCMYKSpace().media_white[2]
    with pytest.raises(ValueError, match="unknown print condition"):
        PrintCMYKSpace("Newsprint")
    with pytest.raises(ValueError, match="unknown primaries"):
        PrintCMYKSpace(primaries={"orange": (60, 50, 60)})
    with pytest.raises(ValueError, match="gcr"):
        PrintCMYKSpace(gcr=2)
    with pytest.raises(ValueError, match="tac"):
        PrintCMYKSpace(tac=500)


def test_uncoated_is_duller_than_coated():
    red = srgb.to_xyz(np.array([1.0, 0.0, 0.0]))
    chroma = []
    for cond in ("Coated CMYK", "Uncoated CMYK"):
        space = PrintCMYKSpace(cond)
        lab = xyz_to_lab(space.to_xyz(space.from_xyz(red)))
        chroma.append(np.hypot(lab[1], lab[2]))
    assert chroma[1] < chroma[0]


def test_separation_reaches_the_gamut_boundary(press):
    axes = [np.linspace(0, 100, 11), np.linspace(-128, 127, 11), np.linspace(-128, 127, 11)]
    lab = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    ink = press.from_xyz(lab_to_xyz(lab))
    de = np.linalg.norm(xyz_to_lab(press.to_xyz(ink)) - lab, axis=-1)
    assert de.mean() < 55.2


@pytest.mark.parametrize("condition", list(GREEN_TINT_AIMS))
def test_overprint_tints_keep_their_chroma(condition):
    lab = xyz_to_lab(PrintCMYKSpace(condition).to_xyz(GREEN_TINT))
    lightness, chroma = GREEN_TINT_AIMS[condition]
    assert abs(lab[0] - lightness) < TINT_TOLERANCE
    assert abs(np.hypot(lab[1], lab[2]) - chroma) < TINT_TOLERANCE


@pytest.mark.parametrize("n", [1.0, 1.5, 2.0, 3.0])
def test_tone_value_increase_holds_for_any_yule_nielsen(n):
    space = PrintCMYKSpace("Uncoated CMYK", yule_nielsen=n)
    cube = space.model._cube.reshape(16, 3)
    xyz = space.model.reflectance(np.vstack([np.eye(4) * 0.5, np.eye(4)]))
    dense = np.argmin(cube[[1, 2, 4, 8]], axis=-1)
    sharp = np.linalg.solve(space.model._to_xyz, xyz.T).T
    half, solid = sharp[:4, dense].diagonal(), sharp[4:, dense].diagonal()
    assert np.allclose((1.0 - half) / (1.0 - solid) - 0.5, np.array(space.tvi) / 100.0, atol=2e-3)


@pytest.mark.parametrize("condition", list(GREEN_TINT_AIMS))
def test_tint_ramps_darken_and_saturate_steadily(condition):
    tints = np.linspace(0.0, 100.0, 101)[:, None, None] * RAMPS
    lab = xyz_to_lab(PrintCMYKSpace(condition).to_xyz(tints))
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    assert (np.diff(lab[..., 0], axis=0) < 0).all()
    assert (np.diff(chroma[-10:, :3], axis=0) > 0).all()
    assert (np.diff(chroma[-10:, 4:], axis=0) > 0).all()
