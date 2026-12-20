"""
Peel per-channel curve sets off traced graphs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .tracing import (
    BINARY_FUNCS,
    COMPARISON_FUNCS,
    ELEMENTWISE_OPS,
    UNARY_FUNCS,
    Node,
    TraceAbort,
)

__all__ = [
    "compile_scalar_expr",
    "find_unique_select",
    "node_width",
    "peel_curveset",
    "peel_vectorized_curveset",
]

_Curve = Callable[[np.ndarray], np.ndarray]


def peel_curveset(node: Node) -> tuple[Node, list[_Curve], list[int]] | None:
    """Split ``stack(curve_i(select(parent, idx_i)))`` into ``(parent, curves, idxs)``, or None."""
    if node.op != "stack":
        return None
    shared = None
    curve_fns = []
    idxs = []
    for child in node.args:
        fn, upstream = _extract_single_channel_curve(child)
        if fn is None:
            return None
        if upstream.op == "input":
            idx, parent = 0, upstream
        else:
            idx, parent = upstream.meta.get("index"), upstream.args[0]
        if idx is None:
            return None
        if shared is None:
            shared = parent
        elif parent is not shared:
            return None
        curve_fns.append(fn)
        idxs.append(idx)
    return shared, curve_fns, idxs


def node_width(node: Node) -> int | None:
    """Channel count of `node`, or None if unknown."""
    if node.width is not None:
        return node.width
    if node.op == "input":
        return node.meta["n_channels"]
    if node.op == "matmul":
        return node.meta["matrix"].shape[-1]
    if node.op == "stack":
        return len(node.args)
    if node.op == "select":
        return 1
    if node.op == "clip":
        return node_width(node.args[0])
    return None


def _extract_single_channel_curve(node: Node) -> tuple[_Curve | None, Node | None]:
    """``(curve, select_node)`` if `node` reads one channel selection, else ``(None, None)``."""
    select_node = find_unique_select(node)
    if select_node is None:
        return None, None
    try:
        fn = compile_scalar_expr(node, select_node)
    except TraceAbort:
        return None, None
    return fn, select_node


def find_unique_select(node: Node) -> Node | None:
    """The only 'select' node reachable from `node`, or None."""
    found = []

    def walk(n: Node) -> None:
        if n.op == "select" or (n.op == "input" and n.width == 1):
            found.append(n)
            return
        if n.op == "const":
            return
        for a in n.args:
            if isinstance(a, Node):
                walk(a)

    walk(node)
    uniq = {id(f): f for f in found}
    if len(uniq) != 1:
        return None
    return next(iter(uniq.values()))


def compile_scalar_expr(node: Node, select_node: Node) -> _Curve:
    """Compile the scalar graph at `node` into ``f(x)`` with `select_node` as ``x``."""
    consts: list = []
    lines: list = []
    names: dict = {}

    def const(value: Any) -> str:
        consts.append(value)
        return f"c[{len(consts) - 1}]"

    def emit(n: Node) -> str:
        if n is select_node:
            return "x"
        cached = names.get(id(n))
        if cached is not None:
            return cached
        op, args = n.op, n.args
        if op == "const":
            value = np.asarray(n.meta["value"], dtype=np.float64)
            if value.size != 1:
                raise TraceAbort("vector constant in a scalar curve")
            return const(float(value.reshape(-1)[0]))
        if op == "clip":
            expr = f"np.clip({emit(args[0])}, {emit(args[1])}, {emit(args[2])})"
        elif op == "pow":
            base, exponent = args
            if (
                exponent.op == "const"
                and float(np.asarray(exponent.meta["value"]).reshape(-1)[0]).is_integer()
            ):
                e = int(np.asarray(exponent.meta["value"]).reshape(-1)[0])
                expr = f"np.power({emit(base)}, {e})"
            else:
                expr = f"np.power(np.clip({emit(base)}, 0, None), {emit(exponent)})"
        elif op in BINARY_FUNCS or op in COMPARISON_FUNCS:
            fn = BINARY_FUNCS.get(op) or COMPARISON_FUNCS[op]
            expr = f"{const(fn)}({emit(args[0])}, {emit(args[1])})"
        elif op in UNARY_FUNCS:
            expr = f"{const(UNARY_FUNCS[op])}({emit(args[0])})"
        elif op == "where":
            expr = f"np.where({emit(args[0])}, {emit(args[1])}, {emit(args[2])})"
        elif op == "interp":
            expr = f"np.interp({emit(args[0])}, {const(n.meta['xp'])}, {const(n.meta['fp'])})"
        else:
            raise TraceAbort(f"op {op} is not a pure elementwise scalar op")
        name = f"t{len(lines)}"
        lines.append(f"    {name} = {expr}")
        names[id(n)] = name
        return name

    result = emit(node)
    source = "def f(x):\n" + "\n".join(lines + [f"    return np.broadcast_to({result}, np.shape(x))"])
    scope: dict = {"np": np, "c": consts}
    exec(compile(source, "<curve>", "exec"), scope)
    return scope["f"]


def peel_vectorized_curveset(node: Node, expected_ch: int) -> tuple[Node, list[_Curve]] | None:
    """Split ``f(leaf)`` applied to every channel into ``(leaf, [f] * expected_ch)``, or None."""

    def find_leaf(n: Node) -> Node | None:
        if n.op == "const":
            return None
        if n.op not in ELEMENTWISE_OPS:
            return n
        leaves = []
        for a in n.args:
            if isinstance(a, Node):
                leaf = find_leaf(a)
                if leaf is not None:
                    leaves.append(leaf)
        uniq = {id(leaf_): leaf_ for leaf_ in leaves}
        if len(uniq) > 1:
            raise TraceAbort("more than one upstream node feeds this elementwise chain")
        if not uniq:
            return None
        return next(iter(uniq.values()))

    try:
        leaf = find_leaf(node)
    except TraceAbort:
        return None
    if leaf is None or leaf is node or node_width(leaf) != expected_ch:
        return None
    try:
        fn = compile_scalar_expr(node, leaf)
    except TraceAbort:
        return None
    return leaf, [fn] * expected_ch
