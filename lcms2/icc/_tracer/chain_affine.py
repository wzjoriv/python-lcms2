"""
Peel matrix and affine (linear plus offset) stages off traced graphs.
"""

from __future__ import annotations

import numpy as np

from .chain_curves import find_unique_select, node_width
from .tracing import (
    Node,
    const_node,
    select_node,
    stack_node,
)

__all__ = ["lift_affine", "peel_implicit_linear_stack", "peel_matrix"]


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


def peel_matrix(node: Node) -> tuple[Node, np.ndarray, np.ndarray] | None:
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


def peel_implicit_linear_stack(node: Node, expected_ch: int) -> tuple[Node, np.ndarray, np.ndarray] | None:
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
    width = node_width(shared_obj)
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


def lift_affine(node: Node, expected_ch: int) -> Node | tuple[Node, np.ndarray, np.ndarray] | None:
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
        width = node_width(pre)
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
        if find_unique_select(new_child) is not y or _reads_input(new_child):
            return None
        children.append(new_child)
    return stack_node(children)


def _select_index(node: Node) -> int:
    src = find_unique_select(node)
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
