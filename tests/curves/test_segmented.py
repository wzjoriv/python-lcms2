"""Segmented tone curves: ToneCurve.segmented, CurveSegment and ToneCurve.segments."""

import math

import numpy as np
import pytest

import lcms2
from lcms2 import CurveSegment, ToneCurve


def srgb_like():
    """The sRGB curve as a linear toe and a power law (two parametric segments)."""
    return ToneCurve.segmented(
        [
            CurveSegment(-math.inf, 0.04045, type=6, params=[1.0, 1 / 12.92, 0.0, 0.0]),
            CurveSegment(0.04045, math.inf, type=6, params=[2.4, 1 / 1.055, 0.055 / 1.055, 0.0]),
        ]
    )


def test_two_parametric_segments_match_srgb():
    x = np.linspace(0, 1, 101)
    np.testing.assert_allclose(srgb_like()(x), ToneCurve.srgb()(x), atol=1e-5)
    assert srgb_like().is_multisegment


def test_sampled_segment_and_tuples():
    c = ToneCurve.segmented([(-math.inf, 0.0, 6, [1.0, 0.0, 0.0, 0.0]), (0.0, 1.0, 0, [0.0, 0.81, 1.0])])
    np.testing.assert_allclose(c([0.0, 0.25, 0.5, 1.0]), [0.0, 0.405, 0.81, 1.0], atol=1e-4)


def test_segments_round_trip():
    pieces = srgb_like().segments
    assert len(pieces) == 2
    assert pieces[0].start == -math.inf and pieces[1].end == math.inf
    assert pieces[0].type == 6 and pieces[0].params == pytest.approx((1.0, 1 / 12.92, 0.0, 0.0))
    again = ToneCurve.segmented(pieces)
    x = np.linspace(0, 1, 33)
    np.testing.assert_allclose(again(x), srgb_like()(x), atol=1e-6)


def test_segments_of_other_curves():
    (only,) = ToneCurve.gamma(2.2).segments
    assert (only.start, only.end, only.type, only.params) == (-math.inf, math.inf, 1, (2.2,))
    assert ToneCurve.tabulated(np.array([0, 65535], np.uint16)).segments == []
    sampled = [s for s in ToneCurve.tabulated(np.array([0.0, 0.5, 1.0])).segments if s.type == 0]
    np.testing.assert_allclose(sampled[0].samples, [0.0, 0.5, 1.0])


def test_segmented_curve_in_a_profile():
    p = lcms2.Profile.rgb(gamma=srgb_like())
    q = lcms2.Profile.from_bytes(p.to_bytes())
    rgb = np.random.default_rng(0).random((20, 3))
    np.testing.assert_allclose(
        q.transform(rgb, "XYZ"), lcms2.Profile.rgb(gamma=ToneCurve.srgb()).transform(rgb, "XYZ"), atol=2e-4
    )


def test_segment_is_frozen_and_compares():
    s = CurveSegment(0, 1, type=1, params=[2.0])
    assert s == CurveSegment(0.0, 1.0, 1, (2.0,))
    with pytest.raises(AttributeError):
        s.start = 0.5  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"start": 1, "end": 0, "type": 1, "params": [2.0]}, "start < end"),
        ({"start": 0, "end": 1}, "needs samples"),
        ({"start": 0, "end": math.inf, "samples": [0, 1]}, "finite"),
        ({"start": 0, "end": 1, "samples": [0]}, "at least 2"),
        ({"start": 0, "end": 1, "type": 4, "params": [1.0]}, "takes 5"),
        ({"start": 0, "end": 1, "type": 42, "params": [1.0]}, "unsupported"),
        ({"start": 0, "end": 1, "type": 1, "params": [1.0], "samples": [0, 1]}, "only apply"),
    ],
)
def test_segment_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        CurveSegment(**kwargs)


def test_segmented_errors():
    with pytest.raises(ValueError, match="at least one"):
        ToneCurve.segmented([])
    with pytest.raises(ValueError, match="follow each other"):
        ToneCurve.segmented([CurveSegment(0, 0.5, 1, [1.0]), CurveSegment(0.6, 1, 1, [1.0])])
    with pytest.raises(TypeError, match="CurveSegment"):
        ToneCurve.segmented([(0, 1, 1)])
