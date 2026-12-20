"""Profile metadata (the 'meta' dict tag), multi-language text and gamma estimation."""

import pickle

import numpy as np
import pytest

import lcms2


def reload(p):
    return lcms2.Profile.from_bytes(p.to_bytes())


# ---- metadata ----
def test_metadata_is_empty_by_default():
    p = lcms2.Profile("sRGB")
    assert dict(p.metadata) == {} and len(p.metadata) == 0 and "meta" not in p.tags


def test_metadata_item_set_persists_in_order(tmp_path):
    p = lcms2.Profile("sRGB")
    p.metadata["b"] = "2"
    p.metadata["a"] = "1"
    p.metadata["ünï"] = "ç ✓"
    assert "meta" in p.tags
    for q in (reload(p), lcms2.Profile.load(p.save(tmp_path / "m.icc")), pickle.loads(pickle.dumps(p))):
        assert list(q.metadata.items()) == [("b", "2"), ("a", "1"), ("ünï", "ç ✓")]


def test_metadata_assign_update_delete_clear():
    p = lcms2.Profile("Display P3")
    p.metadata = {"x": "1", "y": "2"}
    p.metadata.update({"y": "3"}, z="4")
    assert p.metadata == {"x": "1", "y": "3", "z": "4"}
    del p.metadata["x"]
    assert reload(p).metadata == {"y": "3", "z": "4"}
    with pytest.raises(KeyError):
        p.metadata["missing"]
    p.metadata.clear()
    assert "meta" not in p.tags and reload(p).metadata == {}


def test_metadata_does_not_disturb_the_profile():
    p = lcms2.Profile("sRGB")
    p.metadata["k"] = "v"
    plain = reload(lcms2.Profile("sRGB"))
    np.testing.assert_allclose(p.transform([1.0, 0.5, 0.0], "Lab"), plain.transform([1.0, 0.5, 0.0], "Lab"))
    assert p.description == "sRGB built-in"


def test_metadata_errors():
    p = lcms2.Profile("sRGB")
    with pytest.raises(TypeError, match="str"):
        p.metadata["n"] = 3
    with pytest.raises(ValueError, match="empty"):
        p.metadata[""] = "v"
    assert "ProfileMetadata" in repr(p.metadata)


# ---- translations ----
def test_translations_of_builtins():
    p = lcms2.Profile("sRGB")
    assert p.translations() == {"en-US": "sRGB built-in"}
    assert p.translations("manufacturer") == p.translations("MANUFACTURER")


def test_set_translations_round_trip():
    p = lcms2.Profile("sRGB")
    p.set_translations("description", {"en-US": "Screen", "de_DE": "Bildschirm", "fr": "Écran"})
    q = reload(p)
    assert q.translations() == {"en-US": "Screen", "de-DE": "Bildschirm", "fr": "Écran"}
    assert q.description == "Screen"
    p.set_translations("copyright", {"en-US": "CC0"})
    assert reload(p).copyright == "CC0"


def test_description_setter_still_single_language():
    p = lcms2.Profile("sRGB")
    p.set_translations("description", {"en-US": "a", "de-DE": "b"})
    p.description = "c"
    assert reload(p).translations() == {"en-US": "c"}


def test_translations_v2_keeps_one():
    p = lcms2.Profile("sRGB")
    p.version = 2.1
    p.set_translations("description", {"en-US": "first", "de-DE": "zweite"})
    assert reload(p).description == "first"


def test_translations_errors():
    p = lcms2.Profile("sRGB")
    with pytest.raises(ValueError, match="unknown text field"):
        p.translations("title")
    for bad in ("english", "e-US", "-US", "en-USA"):
        with pytest.raises(ValueError, match="language key"):
            p.set_translations("description", {bad: "x"})
    with pytest.raises(ValueError, match="at least one"):
        p.set_translations("description", {})
    with pytest.raises(TypeError):
        p.set_translations("description", {("en", "US"): "x"})


# ---- gamma ----
@pytest.mark.parametrize("gamma", [1.0, 1.8, 2.2, 2.6])
def test_estimate_gamma_of_power_law_profiles(gamma):
    assert lcms2.Profile.rgb(gamma=gamma).estimate_gamma() == pytest.approx(gamma, abs=0.01)


def test_estimate_gamma_of_srgb_relaxes_the_tolerance():
    assert lcms2.Profile("sRGB").estimate_gamma() == pytest.approx(2.2, abs=0.1)
    assert lcms2.Profile("sRGB").estimate_gamma(0.5) == pytest.approx(2.2, abs=0.1)


@pytest.mark.parametrize(
    "make", [lambda: lcms2.Profile("Lab"), lcms2.Profile.gray, lambda: lcms2.Profile("Coated CMYK")]
)
def test_estimate_gamma_needs_rgb(make):
    with pytest.raises(ValueError, match="RGB device profile"):
        make().estimate_gamma()


def test_estimate_gamma_rejects_device_links():
    with pytest.raises(ValueError, match="RGB device profile"):
        lcms2.Transform("sRGB", "Adobe RGB").to_device_link().estimate_gamma()
