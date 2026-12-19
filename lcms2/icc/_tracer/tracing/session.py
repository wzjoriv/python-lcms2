"""
Tracing a function on a placeholder array.

Nothing in NumPy is patched: the placeholder records what reaches it through ``__array_ufunc__``,
``__array_function__`` and its operators, and aborts when it is turned into a plain array
(``np.asarray``, ``np.array``, ``np.vectorize``, ``float()``). Random numbers are not detected
here; the writer compares two calls numerically.
"""

from __future__ import annotations

import os
import traceback
from collections.abc import Callable
from typing import Any

from .array import TracedArray
from .functions import _stack
from .graph import Node, TraceAbort, per_channel


def _numpy_frame(error: BaseException) -> str:
    """`` (inside numpy's <function>)`` for the first NumPy function an exception passed through."""
    for frame, _ in traceback.walk_tb(error.__traceback__):
        if f"{os.sep}numpy{os.sep}" in frame.f_code.co_filename:
            return f" (inside numpy's {getattr(frame.f_code, 'co_qualname', frame.f_code.co_name)})"
    return ""


def trace_function(fn: Callable[[Any], Any], n_channels: int) -> tuple[Node, int]:
    """Trace ``fn`` on an `n_channels` placeholder.

    Parameters
    ----------
    fn : callable
        Function of a ``(..., n_channels)`` array.
    n_channels : int
        Number of input channels.

    Returns
    -------
    tuple
        ``(root, width)``: the optimized output node and its channel count.

    Raises
    ------
    TraceAbort
        If `fn` uses anything the tracer cannot record.
    """
    x = TracedArray.input(n_channels)
    try:
        y = fn(x)
    except TraceAbort:
        raise
    except Exception as e:  # noqa: BLE001
        raise TraceAbort(f"exception while tracing: {e!r}{_numpy_frame(e)}") from e
    if isinstance(y, (list, tuple)):
        y = _stack(y, axis=-1)
    if not isinstance(y, TracedArray):
        raise TraceAbort("traced function did not return an array expression")
    from ..optimize import optimize_node

    return optimize_node(per_channel(y.node)), y.n_channels
