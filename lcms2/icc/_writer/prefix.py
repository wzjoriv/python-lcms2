"""
Split a traced ``from_xyz`` into a leading matrix/curve stage and the rest.

A space such as formula CMYK computes ``from_xyz`` as ``rest(curves(xyz @ M))``: the matrix and
curves fit the B2A matrix and M curves exactly, and the CLUT then samples only ``rest``, which is
far smoother over the intermediate coordinates than over XYZ.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ..._constants import XYZ_U1F15_SCALE
from .._io import tagtypes as tt
from .._io.constants import TYPE_MBA
from .._tracer.chain import decompose_chain
from .._tracer.tracing import BINARY_FUNCS, COMPARISON_FUNCS, UNARY_FUNCS, Node
from .._tracer.tracing.graph import stack_node
from . import curves as cv
from .sampling import grid_points, sample_grid
from .structure import chain_as_matrix_curves
from .verify import call

if TYPE_CHECKING:
    from .context import Context

_Prefix = tuple[np.ndarray, np.ndarray, list, Callable[[np.ndarray], np.ndarray]]


def _nodes(root: Node) -> list[Node]:
    """Every node reachable from `root`, operands before users."""
    order, seen, stack = [], set(), [(root, False)]
    while stack:
        node, done = stack.pop()
        if done:
            order.append(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.append((node, True))
        stack.extend((a, False) for a in node.args if isinstance(a, Node))
    return order


def _is_linear(node: Node) -> bool:
    """Whether `node` is ``x @ M`` or ``x @ M + offset``."""
    if node.op == "add":
        return any(isinstance(a, Node) and a.op == "matmul" for a in node.args)
    return node.op == "matmul"


def _deps(order: list[Node], leaf: Callable[[Node], bool]) -> dict[int, frozenset]:
    """Leaf channels each node reads, keyed by node id (``'input'`` for any other input read).

    A leaf channel is ``(id(parent), index)`` of a ``select`` whose parent satisfies `leaf`.
    """
    deps: dict[int, frozenset] = {}
    for node in order:
        if node.op == "const":
            deps[id(node)] = frozenset()
        elif node.op == "select" and leaf(node.args[0]):
            deps[id(node)] = frozenset({(id(node.args[0]), node.meta["index"])})
        elif node.op == "input":
            deps[id(node)] = frozenset({"input"})
        else:
            deps[id(node)] = frozenset().union(*(deps[id(a)] for a in node.args if isinstance(a, Node)))
    return deps


def _only_through(node: Node, cut: Node) -> bool:
    """Whether every path from `node` down to a ``select`` or ``input`` passes through `cut`."""
    seen, stack = set(), [node]
    while stack:
        n = stack.pop()
        if n is cut or id(n) in seen:
            continue
        seen.add(id(n))
        if n.op in ("select", "input"):
            return False
        stack.extend(a for a in n.args if isinstance(a, Node))
    return True


def evaluate(root: Node, x: np.ndarray, subs: dict[int, np.ndarray] | None = None) -> np.ndarray:
    """Evaluate a traced graph at ``(k, n)`` inputs `x`, with node values replaced by `subs`.

    Every value is kept two-dimensional, ``(k, width)`` or a broadcastable constant.
    """
    values: dict[int, np.ndarray] = {key: np.reshape(v, (len(x), -1)) for key, v in (subs or {}).items()}
    for node in _nodes(root):
        if id(node) in values:
            continue
        args = [values[id(a)] for a in node.args]
        op = node.op
        if op == "input":
            out = x
        elif op == "const":
            out = np.asarray(node.meta["value"], dtype=np.float64)
        elif op == "select":
            a = args[0]
            out = a[:, node.meta["index"], None] if a.ndim == 2 and a.shape[1] > 1 else a
        elif op == "stack":
            out = np.concatenate(
                [np.broadcast_to(np.reshape(a, (-1, 1)) if a.ndim < 2 else a, (len(x), 1)) for a in args],
                axis=1,
            )
        elif op == "matmul":
            out = args[0] @ node.meta["matrix"]
        elif op == "clip":
            out = np.clip(*args)
        elif op == "where":
            out = np.where(*args)
        elif op == "pow":
            out = np.power(*args)
        elif op == "interp":
            out = np.interp(args[0], node.meta["xp"], node.meta["fp"])
        elif op in UNARY_FUNCS:
            out = UNARY_FUNCS[op](*args)
        elif op in BINARY_FUNCS:
            out = BINARY_FUNCS[op](*args)
        elif op in COMPARISON_FUNCS:
            out = COMPARISON_FUNCS[op](*args)
        else:
            raise ValueError(f"cannot evaluate traced op {op!r}")
        out = np.asarray(out)
        if out.ndim > 2 or (out.ndim == 2 and out.shape[0] not in (1, len(x))):
            raise ValueError(f"traced op {op!r} gave shape {out.shape}")
        values[id(node)] = out
    return np.broadcast_to(np.asarray(values[id(root)], dtype=np.float64), (len(x), (root.width or 1)))


def shaper_prefix(root: Node | None) -> _Prefix | None:
    """``(matrix, offset, curves, rest)`` with ``from_xyz(x) == rest(curves(x @ matrix + offset))``.

    Parameters
    ----------
    root : Node or None
        Traced graph of the normalized ``from_xyz``.

    Returns
    -------
    tuple or None
        The 3x3 matrix, its offset, three curves and the remaining function of the three
        intermediate channels; None when the graph does not start with such a stage.
    """
    if root is None:
        return None
    order = _nodes(root)
    for leaf in (_is_linear, lambda n: n.op == "input"):
        deps = _deps(order, leaf)
        keys = sorted({k for d in deps.values() for k in d if k != "input"}, key=lambda k: k[1])
        if len(keys) == 3 and "input" not in deps[id(root)] and len({k[0] for k in keys}) == 1:
            break
    else:
        return None
    users: dict[int, list[Node]] = {}
    for node in order:
        for a in node.args:
            users.setdefault(id(a), []).append(node)
    boundary = []
    for key in keys:
        found = [
            n
            for n in order
            if deps[id(n)] == {key} and (n is root or any(deps[id(u)] != {key} for u in users.get(id(n), ())))
        ]
        cut = [b for b in found if all(_only_through(n, b) for n in found)]
        if not cut:
            return None
        boundary.append(cut[0])
    try:
        chain = decompose_chain(stack_node(boundary), 3, 3)
    except Exception:  # noqa: BLE001 - any trace shape it cannot split means no prefix
        return None
    found = chain_as_matrix_curves(chain, 3)
    if found is None:
        return None
    matrix, offset, curves = found

    def rest(u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        subs = {id(b): u[:, i, None] for i, b in enumerate(boundary)}
        return evaluate(root, np.zeros((len(u), 3)), subs)

    return matrix, offset, curves, rest


def prefix_b2a(ctx: Context, grid: int) -> bytes | None:
    """A v2/v4 B2A0 tag holding the leading matrix/curve stage of ``from_xyz`` exactly, or None.

    The matrix and M curves (v4 'mBA ') or matrix and input tables (v2 'mft2') map PCS XYZ onto
    the intermediate channels, normalized over the range they take for the space's gamut; the
    CLUT samples the rest of ``from_xyz`` there.
    """
    if ctx.major not in (2, 4):
        return None
    found = shaper_prefix(ctx.bwd_root)
    if found is None:
        return None
    w, b, curves, rest = found
    corners = call(ctx.fwd, grid_points([(0.0, 1.0)] * ctx.n, 2).reshape(-1, ctx.n))
    xyz = np.concatenate([ctx.xyz_finite, corners[np.all(np.isfinite(corners), axis=-1)]])
    v = xyz @ w + b
    matrix, offset, shaped = np.zeros((3, 3)), np.zeros(3), []
    for j, h in enumerate(curves):
        lo, hi = float(v[:, j].min()), float(v[:, j].max())
        if ctx.major == 2 and b[j] > lo + 1e-9 * max(1.0, abs(lo)):
            return None
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        trimmed = cv.finite_range(h, float(b[j]) if ctx.major == 2 else lo - pad, hi + pad, lo, hi)
        if trimmed is None:
            return None
        lo, hi = trimmed
        span = hi - lo if hi > lo else 1.0
        matrix[j] = w[:, j] * XYZ_U1F15_SCALE / span
        offset[j] = (b[j] - lo) / span
        u = cv.evaluate(h, v[:, j])
        u = u[np.isfinite(u)]
        if u.size == 0:
            return None
        shaped.append((h, lo, span, float(u.min()), float(u.max())))
    ulo = np.array([s[3] for s in shaped])
    uhi = np.array([s[4] for s in shaped])
    if uhi.max() - ulo.min() <= 1.5 * (uhi - ulo).min():
        ulo, uhi = np.full(3, ulo.min()), np.full(3, uhi.max())
    uspan = np.where(uhi > ulo, uhi - ulo, 1.0)

    def m_curve(j: int) -> Callable[[ArrayLike], np.ndarray]:
        h, lo, span = shaped[j][:3]

        def fn(s: ArrayLike) -> np.ndarray:
            out = (cv.evaluate(h, lo + np.asarray(s, dtype=np.float64) * span) - ulo[j]) / uspan[j]
            return np.clip(np.nan_to_num(out), 0.0, 1.0)

        return fn

    m_curves = [m_curve(j) for j in range(3)]
    try:
        clut = sample_grid(lambda t: rest(ulo + t * uspan), [(0.0, 1.0)] * 3, grid)
    except (ValueError, TypeError, IndexError):
        return None
    clut = np.clip(np.nan_to_num(clut), 0.0, 1.0)
    if ctx.major == 2:
        samples = np.linspace(0.0, 1.0, cv.TRC_SAMPLES)
        return tt.encode_lut16(
            3,
            ctx.n,
            grid,
            matrix,
            np.array([m(samples) for m in m_curves]),
            clut,
            np.tile(np.array([0.0, 1.0]), (ctx.n, 1)),
        )
    return tt.encode_lutAtoB_or_BtoA(
        TYPE_MBA,
        3,
        ctx.n,
        B_curves=[cv.identity_curve() for _ in range(3)],
        matrix=matrix,
        matrix_offset=offset,
        M_curves=[cv.sampled_curve(m) for m in m_curves],
        clut=clut,
        A_curves=[cv.identity_curve() for _ in range(ctx.n)],
    )
