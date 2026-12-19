"""The same spaces written in many user styles trace to exact profiles that reload accurately."""

import warnings

import numpy as np
import pytest

from lcms2.colorimetry import D50, as_float_array
from lcms2.icc import ICCWriteError, ICCWriteWarning
from lcms2.icc._tracer.chain import decompose_chain
from lcms2.icc._tracer.tracing import trace_function
from lcms2.spaces import ColorSpace, ICCSpace, a98_rgb, display_p3, srgb

G = 2.2
A = np.array([[0.9, 0.2, -0.1], [0.05, 1.1, 0.0], [0.1, -0.05, 0.8]])
DIAG = np.array([2.0, 0.5, 4.0])


def _srgb_dec(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _srgb_enc(v):
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


SPECS = {
    "srgb": (srgb.matrix, _srgb_dec, _srgb_enc),
    "p3": (display_p3.matrix, _srgb_dec, _srgb_enc),
    "g22": (a98_rgb.matrix, lambda v: v**G, lambda v: v ** (1 / G)),
}
RGB = tuple(SPECS)
PIECEWISE = ("srgb", "p3")


def _split3(v):
    return v[..., 0], v[..., 1], v[..., 2]


def _expanded(v, m):
    r, g, b = _split3(v)
    x = m[0, 0] * r
    x = x + g * m[0, 1]
    x -= -m[0, 2] * b
    y = (m[1, 0] * r + m[1, 1] * g) / 1.0 + b / (1 / m[1, 2]) + 0.0
    z = -(-m[2, 0] * r) + m[2, 1] * g - (-m[2, 2]) * b - 0.0
    return x, y, z


def _scalar(op):
    def to_xyz(v, s):
        m, dec, _ = s
        return op(dec(v), m)

    def from_xyz(v, s):
        m, _, enc = s
        return enc(op(v, np.linalg.inv(m)))

    return to_xyz, from_xyz


def _matrix_style(op):
    return {"specs": RGB, "fns": _scalar(op)}


def _access_style(split):
    def to_xyz(v, s):
        m, dec, _ = s
        r, g, b = split(v)
        return np.stack([dec(r), dec(g), dec(b)], axis=-1) @ m.T

    def from_xyz(v, s):
        m, _, enc = s
        r, g, b = split(v @ np.linalg.inv(m).T)
        return np.stack([enc(r), enc(g), enc(b)], axis=-1)

    return {"specs": RGB, "fns": (to_xyz, from_xyz)}


def _curve_style(dec, enc, specs=("g22",)):
    def to_xyz(v, s):
        return dec(v) @ s[0].T

    def from_xyz(v, s):
        return enc(v @ np.linalg.inv(s[0]).T)

    return {"specs": specs, "fns": (to_xyz, from_xyz)}


def _wrap_style(pre_to, post_to, pre_from, post_from, specs=RGB):
    def to_xyz(v, s):
        m, dec, _ = s
        return post_to(dec(pre_to(v)), m)

    def from_xyz(v, s):
        m, _, enc = s
        return post_from(enc(pre_from(v, np.linalg.inv(m))))

    return {"specs": specs, "fns": (to_xyz, from_xyz)}


def _ident(v, *_):
    return v


def _mat(v, m):
    return v @ m.T


def _two_matrices(v, m):
    return v @ A.T @ (m @ np.linalg.inv(A)).T


def _matrix_diag_matrix(v, m):
    b = m @ np.linalg.inv(A) @ np.diag(1 / DIAG)
    return ((v @ A.T) * DIAG) @ b.T


def _offset_matrices(v, m):
    off = np.array([0.1, -0.2, 0.3])
    b = m @ np.linalg.inv(A)
    return (v @ A.T + off) @ b.T - off @ b.T


def _piecewise_dec(v):
    return np.piecewise(
        v, [v <= 0.04045, v > 0.04045], [lambda t: t / 12.92, lambda t: ((t + 0.055) / 1.055) ** 2.4]
    )


def _piecewise_enc(v):
    return np.piecewise(
        v, [v <= 0.0031308, v > 0.0031308], [lambda t: t * 12.92, lambda t: 1.055 * t ** (1 / 2.4) - 0.055]
    )


def _select_dec(v):
    return np.select([v <= 0.04045, v > 0.04045], [v / 12.92, ((v + 0.055) / 1.055) ** 2.4])


def _select_enc(v):
    return np.select([v <= 0.0031308], [v * 12.92], 1.055 * v ** (1 / 2.4) - 0.055)


def _mirror(f):
    return lambda v: np.sign(v) * f(np.abs(v))


def _stack0_assembly(v, m):
    return np.moveaxis(np.stack(_expanded(v, m)), 0, -1)


def _keepdims_rows(v, m):
    return np.concatenate([np.sum(v * m[i], axis=-1, keepdims=True) for i in range(3)], axis=-1)


STYLES = {
    "matmul": _matrix_style(lambda v, m: v @ m.T),
    "rmatmul_transposed": _matrix_style(lambda v, m: (m @ v.T).T),
    "np_dot": _matrix_style(lambda v, m: np.dot(v, m.T)),
    "np_matmul": _matrix_style(lambda v, m: np.matmul(v, m.T)),
    "einsum": _matrix_style(lambda v, m: np.einsum("...i,ji->...j", v, m)),
    "tensordot": _matrix_style(lambda v, m: np.tensordot(v, m, axes=([-1], [1]))),
    "expanded_stack": _matrix_style(lambda v, m: np.stack(_expanded(v, m), axis=-1)),
    "expanded_concat": _matrix_style(
        lambda v, m: np.concatenate([c[..., None] for c in _expanded(v, m)], axis=-1)
    ),
    "expanded_stack0_moveaxis": _matrix_style(_stack0_assembly),
    "expanded_stack0_transpose": _matrix_style(lambda v, m: np.stack(_expanded(v, m), axis=0).T),
    "weighted_sums": _matrix_style(lambda v, m: np.stack([np.sum(v * m[i], axis=-1) for i in range(3)], -1)),
    "keepdims_sums": _matrix_style(_keepdims_rows),
    "column_vectors": _matrix_style(lambda v, m: (m @ v[..., None])[..., 0]),
    "column_vectors_squeeze": _matrix_style(lambda v, m: np.squeeze(m @ v[..., None], -1)),
    "row_dots": _matrix_style(lambda v, m: np.stack([v @ m[i] for i in range(3)], axis=-1)),
    "access_colon": _access_style(lambda v: (v[:, 0], v[:, 1], v[:, 2])),
    "access_moveaxis": _access_style(lambda v: tuple(np.moveaxis(v, -1, 0))),
    "access_T": _access_style(lambda v: tuple(v.T)),
    "access_split": {
        "specs": RGB,
        "fns": (
            lambda v, s: np.concatenate([s[1](c) for c in np.split(v, 3, axis=-1)], axis=-1) @ s[0].T,
            lambda v, s: np.concatenate([s[2](c) for c in np.split(v @ np.linalg.inv(s[0]).T, 3, -1)], -1),
        ),
    },
    "gamma_pow_op": _curve_style(lambda v: v**G, lambda v: v ** (1 / G)),
    "gamma_np_power": _curve_style(lambda v: np.power(v, G), lambda v: np.power(v, 1 / G)),
    "gamma_float_power": _curve_style(lambda v: np.float_power(v, G), lambda v: np.float_power(v, 1 / G)),
    "gamma_exp_log": _curve_style(lambda v: np.exp(G * np.log(v)), lambda v: np.exp(np.log(v) / G)),
    "gamma_sign_abs": _curve_style(_mirror(lambda v: v**G), _mirror(lambda v: v ** (1 / G))),
    "gamma_clip": _curve_style(lambda v: np.clip(v, 0, 1) ** G, lambda v: np.clip(v, 0, None) ** (1 / G)),
    "gamma_maximum": _curve_style(lambda v: np.maximum(v, 0) ** G, lambda v: np.maximum(v, 0.0) ** (1 / G)),
    "gamma_scaled_base": _curve_style(
        lambda v: (v * 2.0 + 0.0) ** G / 2.0**G, lambda v: (v * 4.0) ** (1 / G) / 4 ** (1 / G)
    ),
    "piecewise_where": _curve_style(_srgb_dec, _srgb_enc, PIECEWISE),
    "piecewise_select": _curve_style(_select_dec, _select_enc, PIECEWISE),
    "piecewise_np_piecewise": _curve_style(_piecewise_dec, _piecewise_enc, PIECEWISE),
    "piecewise_mirrored": _curve_style(_mirror(_srgb_dec), _mirror(_srgb_enc), PIECEWISE),
    "piecewise_clipped": _curve_style(
        lambda v: _srgb_dec(np.clip(v, 0.0, 1.0)), lambda v: _srgb_enc(np.clip(v, 0, 1)), PIECEWISE
    ),
    "two_matrices": _wrap_style(_ident, _two_matrices, _two_matrices, _ident),
    "matrix_diag_matrix": _wrap_style(_ident, _matrix_diag_matrix, _matrix_diag_matrix, _ident),
    "matrices_with_offsets": _wrap_style(_ident, _offset_matrices, _offset_matrices, _ident),
    "identity_ops": _wrap_style(
        lambda v: (v * 1) ** 1 + 0,
        lambda v, m: (v @ m.T - 0.0) * 1.0,
        lambda v, m: v @ m.T + 0,
        lambda v: v**1 / 1,
    ),
    "astype_as_float_array": _wrap_style(
        lambda v: as_float_array(v).astype(float), lambda v, m: as_float_array(v) @ m.T, _mat, as_float_array
    ),
    "byte_domain": {
        "specs": RGB,
        "domain": (0.0, 255.0),
        "fns": (
            lambda v, s: s[1](v / 255) @ s[0].T,
            lambda v, s: s[2](v @ np.linalg.inv(s[0]).T) * 255.0,
        ),
    },
    "scale_offset_around_curve": _wrap_style(
        lambda v: (v * 0.5 + 0.25 - 0.25) * 2.0,
        lambda v, m: (v * 3.0) @ (m.T / 3.0),
        _mat,
        lambda v: (v + 1.0) - 1.0,
    ),
}

GRAY_STYLES = {
    "gray_vector_scale": (lambda v: v[..., 0:1] ** G * D50, lambda v: v[..., 1:2] ** (1 / G)),
    "gray_stack": (
        lambda v: np.stack([v[..., 0] ** G * D50[0], v[..., 0] ** G, v[..., 0] ** G * D50[2]], -1),
        lambda v: (v[..., 1] ** (1 / G))[..., None],
    ),
    "gray_exp_log": (lambda v: np.exp(G * np.log(v)) * D50, lambda v: np.exp(np.log(v[..., 1:2]) / G)),
    "gray_power_outer": (
        lambda v: np.power(v, G) @ D50[None, :],
        lambda v: np.float_power(v @ [[0.0], [1.0], [0.0]], 1 / G),
    ),
}

CASES = [(name, spec) for name, style in STYLES.items() for spec in style["specs"]] + [
    (n, "gray") for n in GRAY_STYLES
]


def _make(name, spec):
    if spec == "gray":
        to_xyz, from_xyz = GRAY_STYLES[name]
        n = 1
    else:
        fwd, bwd = STYLES[name]["fns"]
        s = SPECS[spec]
        to_xyz, from_xyz = (lambda v: fwd(v, s)), (lambda v: bwd(v, s))
        n = 3
    domain = STYLES.get(name, {}).get("domain", (0.0, 1.0))
    attrs = {
        "device_domain": domain,
        "name": f"{name}-{spec}",
        "n_channels": n,
        "to_xyz": lambda self, x: to_xyz(x),
        "from_xyz": lambda self, x: from_xyz(x),
    }
    return type("Styled", (ColorSpace,), attrs)()


def _reference(spec, x):
    if spec == "gray":
        return x[..., 0:1] ** G * D50
    m, dec, _ = SPECS[spec]
    return dec(x) @ m.T


def traced_chains(space):
    """Whether to_xyz and from_xyz each decompose into a matrix/curve chain."""
    n = space.n_channels
    out = []
    for fn, n_in, n_out in ((space.to_xyz, n, 3), (space.from_xyz, 3, n)):
        try:
            root, _ = trace_function(fn, n_in)
            out.append(decompose_chain(root, n_in, n_out) is not None)
        except Exception:  # noqa: BLE001
            out.append(False)
    return tuple(out)


@pytest.mark.parametrize(("name", "spec"), CASES)
def test_style_traces_to_a_chain(name, spec):
    assert traced_chains(_make(name, spec)) == (True, True)


@pytest.mark.parametrize("version", [4, 5])
@pytest.mark.parametrize(("name", "spec"), CASES)
def test_style_is_exact_and_reloads(name, spec, version, tmp_path):
    space = _make(name, spec)
    path = tmp_path / "p.icc"
    result = space.to_icc_profile(str(path), version=version)
    assert result.exact, (result.method, result.notes)
    x = np.random.default_rng(1).random((200, space.n_channels)) * 0.98 + 0.01
    reloaded = ICCSpace(str(path))
    xyz = _reference(spec, x)
    scale = space.device_domain[0][1]
    assert np.max(np.abs(reloaded.to_xyz(x * scale) - xyz)) < 2e-4
    assert np.max(np.abs(reloaded.from_xyz(xyz) / scale - x)) < 2e-3


@pytest.mark.parametrize(
    "to_xyz",
    [
        lambda v: np.max(v, axis=-1, keepdims=True) * np.ones(3) + v * 0.1,
        lambda v: np.stack([np.arctan2(v[..., 1], v[..., 0] + 1.0), v[..., 1], v[..., 2]], axis=-1),
    ],
    ids=["channel_max", "arctan2"],
)
def test_non_separable_styles_still_fall_back(to_xyz):
    attrs = {
        "name": "mixed",
        "n_channels": 3,
        "to_xyz": lambda self, x: to_xyz(x),
        "from_xyz": lambda self, x: x,
    }
    space = type("Mixed", (ColorSpace,), attrs)()
    assert space.to_icc_profile(version=4).method == "clut_fallback"
    assert traced_chains(space)[0] is False


def _affine_space(offset):
    a = np.array([[0.5, 0.3, 0.2], [0.25, 0.6, 0.15], [0.05, 0.15, 0.8]])
    attrs = {
        "name": "affine",
        "n_channels": 3,
        "to_xyz": lambda self, x: x @ a.T + offset,
        "from_xyz": lambda self, x: (x - offset) @ np.linalg.inv(a).T,
    }
    return type("Affine", (ColorSpace,), attrs)()


def test_xyz_outside_the_v4_pcs_is_not_reported_exact():
    space = _affine_space(np.array([0.01, -0.02, 0.05]))
    with pytest.warns(ICCWriteWarning, match="clip"):
        result = space.to_icc_profile(version=4)
    assert result.method == "clipped_lut"
    assert not result.exact
    with pytest.raises(ICCWriteError, match="clip"):
        space.to_icc_profile(version=4, strict=True)
    assert space.to_icc_profile(version=5).method == "exact_mpet"


def test_xyz_inside_the_v4_pcs_stays_exact():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _affine_space(np.array([0.01, 0.02, 0.05])).to_icc_profile(version=4).method == "exact_lut"


def test_untraceable_inverse_is_probed_with_the_traced_forward_matrix():
    m = srgb.matrix

    def from_xyz(self, xyz):
        out = np.empty(xyz.shape, dtype=float)
        out[..., :] = _srgb_enc(xyz @ np.linalg.inv(m).T)
        return out

    attrs = {
        "name": "probed",
        "n_channels": 3,
        "to_xyz": lambda self, x: _srgb_dec(x) @ m.T,
        "from_xyz": from_xyz,
    }
    space = type("Probed", (ColorSpace,), attrs)()
    assert space.to_icc_profile(version=5).method == "exact_mpet"
