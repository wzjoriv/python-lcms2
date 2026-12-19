"""
Decompose traced graphs into chains of matrix and per-channel curve stages.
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
    const_node,
    select_node,
    stack_node,
)

_Curve = Callable[[np.ndarray], np.ndarray]


def _peel_one_matmul(node: Node) -> tuple[Node, np.ndarray, np.ndarray] | None:
    """Split ``X @ M (+ offset)`` into ``(X, M, offset)``, or None."""
    n = node
    offset = None
    if n.op == "add":
        left, right = n.args
        if right.op == "const":
            n, off_node = left, right
        elif left.op == "const":
            n, off_node = right, left
        else:
            return None
        offset = off_node.meta["value"]
    if n.op != "matmul":
        return None
    (pre,) = n.args
    matrix = n.meta["matrix"]
    if offset is None:
        offset = np.zeros(matrix.shape[-1])
    offset = np.broadcast_to(offset, (matrix.shape[-1],)).astype(np.float64).copy()
    return pre, matrix, offset


def _peel_matrix(node: Node) -> tuple[Node, np.ndarray, np.ndarray] | None:
    """Split consecutive ``@ M (+ offset)`` layers into ``(X, M_total, offset_total)``, or None."""
    layers = []
    cur = node
    while True:
        peeled = _peel_one_matmul(cur)
        if peeled is None:
            break
        pre, matrix, offset = peeled
        layers.append((matrix, offset))
        cur = pre
    if not layers:
        return None
    layers.reverse()
    total_matrix, total_offset = layers[0]
    for matrix, offset in layers[1:]:
        total_offset = total_offset @ matrix + offset
        total_matrix = total_matrix @ matrix
    return cur, total_matrix, total_offset


def _linear_terms(node: Node) -> tuple[float, dict[tuple[int, int], tuple[Node, float]]] | None:
    """Express `node` as ``const + sum(coeff * select(...))``.



    Returns


    -------


    tuple or None


        ``(const, {(id(parent), index): (parent, coeff)})``, or None if `node`


        is not affine in channel selections.


    """
    if node.op == "const":
        value = np.asarray(node.meta["value"])
        if value.size != 1:
            return None
        return float(value.reshape(-1)[0]), {}
    if node.op == "select":
        shared = node.args[0]
        idx = node.meta["index"]
        return 0.0, {(id(shared), idx): (shared, 1.0)}
    if node.op == "neg":
        (a,) = node.args
        sub = _linear_terms(a)
        if sub is None:
            return None
        c, terms = sub
        return -c, {k: (s, -co) for k, (s, co) in terms.items()}
    if node.op in ("add", "sub"):
        a, b = node.args
        ta, tb = _linear_terms(a), _linear_terms(b)
        if ta is None or tb is None:
            return None
        ca, tsa = ta
        cb, tsb = tb
        sign = 1.0 if node.op == "add" else -1.0
        merged = dict(tsa)
        for k, (s, co) in tsb.items():
            if k in merged:
                s0, co0 = merged[k]
                merged[k] = (s0, co0 + sign * co)
            else:
                merged[k] = (s, sign * co)
        return ca + sign * cb, merged
    if node.op == "mul":
        a, b = node.args
        if a.op == "const":
            const_node, other = a, b
        elif b.op == "const":
            const_node, other = b, a
        else:
            return None
        if np.asarray(const_node.meta["value"]).size != 1:
            return None
        const_val = float(np.asarray(const_node.meta["value"]).reshape(-1)[0])
        sub = _linear_terms(other)
        if sub is None:
            return None
        c, terms = sub
        return c * const_val, {k: (s, co * const_val) for k, (s, co) in terms.items()}
    if node.op == "div":
        a, b = node.args
        if b.op != "const" or np.asarray(b.meta["value"]).size != 1:
            return None
        const_val = float(np.asarray(b.meta["value"]).reshape(-1)[0])
        sub = _linear_terms(a)
        if sub is None:
            return None
        c, terms = sub
        return c / const_val, {k: (s, co / const_val) for k, (s, co) in terms.items()}
    return None


def _peel_implicit_linear_stack(node: Node, expected_ch: int) -> tuple[Node, np.ndarray, np.ndarray] | None:
    """Split a stack of affine channel combinations into ``(parent, M, offset)``, or None."""
    if node.op != "stack" or len(node.args) != expected_ch:
        return None
    parsed = []
    shared_ids = set()
    for child in node.args:
        lt = _linear_terms(child)
        if lt is None:
            return None
        c, terms = lt
        parsed.append((c, terms))
        shared_ids.update(id(s) for s, _ in terms.values())
    if len(shared_ids) > 1:
        return None
    if not shared_ids:
        return None
    shared_obj = None
    for _, terms in parsed:
        for s, _ in terms.values():
            shared_obj = s
            break
        if shared_obj is not None:
            break
    width = _node_width(shared_obj)
    if width is None:
        return None
    matrix = np.zeros((width, expected_ch))
    offset = np.zeros(expected_ch)
    for j, (c, terms) in enumerate(parsed):
        offset[j] = c
        for (_, idx), (_, coeff) in terms.items():
            if idx >= width:
                return None
            matrix[idx, j] += coeff
    return shared_obj, matrix, offset


def _scalar(node: Node) -> float | None:
    """The value of a scalar constant node, else None."""
    if node.op != "const" or np.asarray(node.meta["value"]).size != 1:
        return None
    return float(np.asarray(node.meta["value"]).reshape(-1)[0])


def _is_linear(node: Node) -> bool:
    """Whether `node` is an affine operation on its non-constant arguments."""
    op, args = node.op, node.args
    if op in ("add", "sub", "neg"):
        return True
    if op == "mul":
        return _scalar(args[0]) is not None or _scalar(args[1]) is not None
    if op == "div":
        return _scalar(args[1]) is not None
    if op == "matmul":
        return node.width == 1
    return op == "select" and args[0].op == "matmul"


def _atom_key(node: Node) -> tuple:
    if node.op == "select":
        return ("select", id(node.args[0]), node.meta["index"])
    if node.op == "input" and node.width == 1:
        return ("select", id(node), 0)
    return ("node", id(node))


Affine = tuple[float, dict[tuple, tuple[Node, float]]]


def _affine(node: Node) -> Affine:
    """Express `node` as ``const + sum(coeff * atom)``, with non-linear nodes as atoms."""
    value = _scalar(node)
    if value is not None:
        return value, {}
    if not _is_linear(node):
        return 0.0, {_atom_key(node): (node, 1.0)}
    op, args = node.op, node.args
    if op in ("matmul", "select"):
        mm = node if op == "matmul" else args[0]
        col = mm.meta["matrix"][:, 0 if op == "matmul" else node.meta["index"]]
        pre = mm.args[0]
        parts = [(pre.args[i] if pre.op == "stack" else select_node(pre, i), c) for i, c in enumerate(col)]
    elif op in ("add", "sub"):
        parts = [(args[0], 1.0), (args[1], 1.0 if op == "add" else -1.0)]
    elif op == "neg":
        parts = [(args[0], -1.0)]
    elif op == "div":
        parts = [(args[0], 1.0 / _scalar(args[1]))]
    else:
        k = 0 if _scalar(args[0]) is not None else 1
        parts = [(args[1 - k], _scalar(args[k]))]
    const, terms = 0.0, {}
    for part, scale in parts:
        c, sub = _affine(part)
        const += scale * c
        for key, (atom, co) in sub.items():
            terms[key] = (atom, terms.get(key, (atom, 0.0))[1] + scale * co)
    return const, {k: v for k, v in terms.items() if v[1] != 0.0}


def _is_source(node: Node) -> bool:
    return (node.op == "select" and node.args[0].op != "matmul") or (node.op == "input" and node.width == 1)


def _boundary(node: Node) -> list[Node]:
    """Channel sources and outermost affine sub-expressions of `node`, also inside their atoms."""
    found: dict[int, Node] = {}

    def walk(n: Node) -> None:
        if n.op == "const" or id(n) in found:
            return
        if _is_source(n):
            found[id(n)] = n
        elif _is_linear(n):
            found[id(n)] = n
            for atom, _ in _affine(n)[1].values():
                if not _is_source(atom):
                    walk(atom)
        else:
            for a in n.args:
                walk(a)

    walk(node)
    return list(found.values())


def _lift_affine(node: Node, expected_ch: int) -> Node | tuple[Node, np.ndarray, np.ndarray] | None:
    """Rewrite a stack of affine combinations, or of curves of one combination each, around a matrix.

    Returns
    -------
    Node, tuple or None
        ``(pre, M, offset)`` when every channel is affine in shared atoms, a stack of
        curves of ``select(pre @ M, j)`` when every channel is a curve of one combination,
        else None.
    """
    if node.op != "stack" or len(node.args) != expected_ch:
        return None
    if all(_is_linear(c) for c in node.args):
        forms = [_affine(c) for c in node.args]
    else:
        forms = []
        for child in node.args:
            found = [(b, _affine(b)) for b in _boundary(child)]
            kept = [(b, f) for b, f in found if len(f[1]) > 1 or all(_is_source(a) for a, _ in f[1].values())]
            if not kept:
                return None
            forms.append(kept)
        if not any(_is_linear(b) for kept in forms for b, _ in kept):
            return None
    atoms: dict[tuple, Node] = {}
    for f in forms:
        for b in f if isinstance(f, list) else [(None, f)]:
            atoms.update((k, a) for k, (a, _) in b[1][1].items())
    keys = list(atoms)
    if not keys:
        return None
    parents = {k[1] for k in keys if k[0] == "select"}
    if len(parents) == 1 and all(k[0] == "select" for k in keys):
        pre = atoms[keys[0]] if atoms[keys[0]].op == "input" else atoms[keys[0]].args[0]
        width = _node_width(pre)
        if width is None:
            return None
        rows = {k: k[2] for k in keys}
    else:
        keys.sort(key=lambda k: _select_index(atoms[k]))
        pre = stack_node([atoms[k] for k in keys])
        if len(keys) == expected_ch and all(a is b for a, b in zip(pre.args, node.args, strict=True)):
            return None
        width, rows = len(keys), {k: i for i, k in enumerate(keys)}
    matrix = np.zeros((width, expected_ch))
    offset = np.zeros(expected_ch)
    if not isinstance(forms[0], list):
        for j, (c, terms) in enumerate(forms):
            offset[j] = c
            for k, (_, co) in terms.items():
                matrix[rows[k], j] = co
        return pre, matrix, offset
    for j, mixing in enumerate(forms):
        _, (_, terms) = max(mixing, key=lambda bf: len(bf[1][1]))
        for k, (_, co) in terms.items():
            matrix[rows[k], j] = co
    lifted = Node("matmul", (pre,), {"matrix": matrix}, width=expected_ch)
    children = []
    for j, (child, mixing) in enumerate(zip(node.args, forms, strict=True)):
        y = Node("select", (lifted,), {"index": j}, width=1)
        v = matrix[:, j]
        if not v.any():
            return None
        subs = {}
        for b, (c, terms) in mixing:
            row = np.zeros(width)
            for k, (_, co) in terms.items():
                row[rows[k]] = co
            scale = row @ v / (v @ v)
            if not np.allclose(row, scale * v, rtol=1e-12, atol=0.0):
                return None
            subs[id(b)] = Node("add", (Node("mul", (y, const_node(scale)), width=1), const_node(c)), width=1)
        new_child = _substitute(child, subs)
        if _find_unique_select(new_child) is not y or _reads_input(new_child):
            return None
        children.append(new_child)
    return stack_node(children)


def _select_index(node: Node) -> int:
    src = _find_unique_select(node)
    return src.meta["index"] if src is not None else 0


def _substitute(node: Node, subs: dict[int, Node]) -> Node:
    """`node` with the sub-expressions keyed by id in `subs` replaced."""
    memo: dict[int, Node] = {}

    def visit(n: Node) -> Node:
        if id(n) in subs:
            return subs[id(n)]
        if id(n) not in memo:
            args = tuple(visit(a) for a in n.args)
            memo[id(n)] = n if args == n.args else Node(n.op, args, n.meta, n.width)
        return memo[id(n)]

    return visit(node)


def _reads_input(node: Node) -> bool:
    """Whether `node` reaches an input other than through a 'select' node."""
    seen: set[int] = set()

    def walk(n: Node) -> bool:
        if n.op == "input":
            return True
        if n.op == "select" or id(n) in seen:
            return False
        seen.add(id(n))
        return any(walk(a) for a in n.args)

    return walk(node)


def _peel_curveset(node: Node) -> tuple[Node, list[_Curve], list[int]] | None:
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


def _node_width(node: Node) -> int | None:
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
        return _node_width(node.args[0])
    return None


def _extract_single_channel_curve(node: Node) -> tuple[_Curve | None, Node | None]:
    """``(curve, select_node)`` if `node` reads one channel selection, else ``(None, None)``."""
    select_node = _find_unique_select(node)
    if select_node is None:
        return None, None
    try:
        fn = _compile_scalar_expr(node, select_node)
    except TraceAbort:
        return None, None
    return fn, select_node


def _find_unique_select(node: Node) -> Node | None:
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


def _compile_scalar_expr(node: Node, select_node: Node) -> _Curve:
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


def _peel_vectorized_curveset(node: Node, expected_ch: int) -> tuple[Node, list[_Curve]] | None:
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
    if leaf is None or leaf is node or _node_width(leaf) != expected_ch:
        return None
    try:
        fn = _compile_scalar_expr(node, leaf)
    except TraceAbort:
        return None
    return leaf, [fn] * expected_ch


def decompose_chain(root: Node, n_in: int, n_out: int, max_stages: int = 6) -> list[tuple[Any, ...]] | None:
    """Decompose a traced graph into matrix and curve-set stages.



    Returns


    -------


    list or None


        Stages in application order, each ``('matrix', M, offset)`` with


        ``y = x @ M + offset`` or ``('curveset', [f_0, ...])``; None if the


        graph is not such a chain from the `n_in`-channel input.


    """
    stages = []
    cur = root
    if cur.op == "clip":
        cur = cur.args[0]
    if n_out == 1 and cur.op not in ("stack", "matmul"):
        cur = stack_node([cur])
    expected_ch = n_out

    for _ in range(max_stages):
        peeled = _peel_matrix(cur) or _peel_implicit_linear_stack(cur, expected_ch)
        if peeled is None:
            peeled_c = _peel_curveset(cur)
            if peeled_c is not None:
                shared, curve_fns, idxs = peeled_c
                if len(curve_fns) != expected_ch:
                    return None
                stages.append(("curveset", curve_fns))
                cur = shared
                if idxs == list(range(len(idxs))):
                    continue
                width = _node_width(shared)
                if width is None or any(idx >= width for idx in idxs):
                    return None
                perm = np.zeros((width, len(idxs)))
                perm[idxs, range(len(idxs))] = 1.0
                stages.append(("matrix", perm, np.zeros(len(idxs))))
                expected_ch = width
                continue
            peeled_v = _peel_vectorized_curveset(cur, expected_ch)
            if peeled_v is not None:
                cur, curve_fns = peeled_v
                stages.append(("curveset", curve_fns))
                continue
            peeled = _lift_affine(cur, expected_ch)
            if peeled is None:
                break
            if isinstance(peeled, Node):
                cur = peeled
                continue
        pre, matrix, offset = peeled
        if matrix.shape[-1] != expected_ch:
            return None
        if stages and stages[-1][0] == "matrix":
            _, outer, outer_off = stages.pop()
            offset = offset @ outer + outer_off
            matrix = matrix @ outer
        stages.append(("matrix", matrix, offset))
        cur = pre
        expected_ch = matrix.shape[0]

    if cur.op == "input" and cur.meta.get("n_channels") == n_in and expected_ch == n_in:
        stages.reverse()
        return stages

    return None
