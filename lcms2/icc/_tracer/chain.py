"""
Decompose traced graphs into chains of matrix and per-channel curve stages.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .chain_affine import lift_affine, peel_implicit_linear_stack, peel_matrix
from .chain_curves import node_width, peel_curveset, peel_vectorized_curveset
from .tracing import Node, stack_node

__all__ = ["decompose_chain"]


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
        peeled = peel_matrix(cur) or peel_implicit_linear_stack(cur, expected_ch)
        if peeled is None:
            peeled_c = peel_curveset(cur)
            if peeled_c is not None:
                shared, curve_fns, idxs = peeled_c
                if len(curve_fns) != expected_ch:
                    return None
                stages.append(("curveset", curve_fns))
                cur = shared
                if idxs == list(range(len(idxs))):
                    continue
                width = node_width(shared)
                if width is None or any(idx >= width for idx in idxs):
                    return None
                perm = np.zeros((width, len(idxs)))
                perm[idxs, range(len(idxs))] = 1.0
                stages.append(("matrix", perm, np.zeros(len(idxs))))
                expected_ch = width
                continue
            peeled_v = peel_vectorized_curveset(cur, expected_ch)
            if peeled_v is not None:
                cur, curve_fns = peeled_v
                stages.append(("curveset", curve_fns))
                continue
            peeled = lift_affine(cur, expected_ch)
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
