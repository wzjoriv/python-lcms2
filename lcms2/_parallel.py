"""
Thread pool shared by the large-array operations (transforms, colour differences, colormaps).
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

__all__ = ["get_threads", "parallel_worthwhile", "run_chunks", "set_threads"]

_MIN_ITEMS = 1 << 18
_ITEMS_PER_TASK = 1 << 16


def _default_threads() -> int:
    if sys.platform == "emscripten":
        return 1
    return min(os.cpu_count() or 1, 16)


_threads = _default_threads()
_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()


def set_threads(n: int | None) -> None:
    """Set how many threads large transforms use.

    Transforms, colour differences and colormap lookups over 262,144 pixels or more are split
    into chunks run in parallel. Pass 1 to work on the calling thread only.

    Parameters
    ----------
    n : int or None
        Number of threads; ``None`` restores the default, ``min(os.cpu_count(), 16)``
        Pyodide has no threads, so there it is always 1.

    Raises
    ------
    ValueError
        If `n` is less than 1.

    See Also
    --------
    get_threads : The current setting.

    Examples
    --------
    >>> import lcms2
    >>> lcms2.set_threads(1)
    >>> lcms2.get_threads()
    1
    >>> lcms2.set_threads(None)
    """
    global _threads, _pool
    if n is None:
        n = _default_threads()
    if int(n) < 1:
        raise ValueError(f"threads must be at least 1, got {n}")
    if sys.platform == "emscripten":
        n = 1
    with _pool_lock:
        _threads = int(n)
        if _pool is not None:
            _pool.shutdown(wait=False)
            _pool = None


def get_threads() -> int:
    """Number of threads large transforms use.

    Returns
    -------
    int

    See Also
    --------
    set_threads : Change it.

    Examples
    --------
    >>> import lcms2
    >>> lcms2.get_threads() >= 1
    True
    """
    return _threads


def parallel_worthwhile(n: int) -> bool:
    """Whether ``n`` items are worth splitting across threads."""
    return _threads > 1 and n >= _MIN_ITEMS


def run_chunks(n: int, work: Callable[[int, int], object]) -> None:
    """Call ``work(start, stop)`` over contiguous ranges of ``range(n)`` on the shared pool."""
    global _pool
    tasks = max(1, min(_threads, n // _ITEMS_PER_TASK))
    bounds = np.linspace(0, n, tasks + 1, dtype=np.int64)
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(_threads, thread_name_prefix="lcms2")
        pool = _pool
    ranges = [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    jobs = []
    try:
        for a, b in ranges:
            jobs.append(pool.submit(work, a, b))
    except RuntimeError:
        _no_threads()
        for a, b in ranges[len(jobs) :]:
            work(a, b)
    for job in jobs:
        job.result()


def _no_threads() -> None:
    """Fall back to one thread for good where the platform cannot start threads."""
    global _threads, _pool
    with _pool_lock:
        _threads, _pool = 1, None
