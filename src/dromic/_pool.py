"""Process-wide lazy bounded thread pool for GIL-free NumPy and pyproj batch execution.

Provides :func:`run_in_pool` shared across ``dromic._rhumb_numpy`` and ``dromic._geodesic``.
Design invariants:

- **Zero import/1T overhead**: no OS threads are created until a multi-threaded batch runs,
  and ``ThreadPoolExecutor`` spawns workers lazily on demand up to ``_MAX_POOL_WORKERS``.
- **Warm TLS workspaces**: worker threads stay alive across calls so thread-local 64-byte-
  aligned NumPy scratch pools are reused instead of page-faulted on every call.
- **Deadlock-proof**: every pool thread is tagged via ``initializer=_mark_pool_worker`` in
  thread-local storage; nested calls from inside a worker execute inline on the calling
  thread so the task dependency DAG strictly has depth 1.
- **Fork-safe**: acquires ``_POOL_LOCK`` before ``os.fork()`` and re-initializes the lock
  and pool reference in the child process, plus validates ``os.getpid()`` on acquisition.
- **Shutdown- and exception-safe**: registers an ``atexit`` shutdown hook, guards against
  ``sys.is_finalizing()`` and ``RuntimeError`` from ``pool.submit``, and cancels + waits for
  all in-flight futures before propagating any exception so no worker can mutate a caller's
  ``out=`` buffer after return.
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import TypeVar

_T = TypeVar("_T")
_R = TypeVar("_R")

_POOL_LOCK: threading.Lock = threading.Lock()
_POOL: ThreadPoolExecutor | None = None
_POOL_PID: int = 0
_MAX_POOL_WORKERS: int = min(32, max(8, os.cpu_count() or 8))
_WORKER_TLS = threading.local()


def _mark_pool_worker() -> None:
    _WORKER_TLS.is_pool_thread = True


def _before_fork() -> None:
    _POOL_LOCK.acquire()


def _after_fork_parent() -> None:
    _POOL_LOCK.release()


def _after_fork_child() -> None:
    global _POOL_LOCK, _POOL, _POOL_PID
    _POOL_LOCK = threading.Lock()
    _POOL = None
    _POOL_PID = 0


def _shutdown_pool() -> None:
    global _POOL
    with _POOL_LOCK:
        pool = _POOL
        _POOL = None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


atexit.register(_shutdown_pool)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_parent,
        after_in_child=_after_fork_child,
    )


def _get_shared_pool() -> ThreadPoolExecutor | None:
    """Return the shared lazy pool, or ``None`` if inside a pool worker or finalizing."""
    global _POOL, _POOL_PID
    if getattr(_WORKER_TLS, "is_pool_thread", False) or sys.is_finalizing():
        return None
    pid = os.getpid()
    pool = _POOL
    if pool is not None and _POOL_PID == pid:
        return pool
    with _POOL_LOCK:
        if sys.is_finalizing():
            return None
        if _POOL is None or _POOL_PID != pid:
            _POOL = ThreadPoolExecutor(
                max_workers=_MAX_POOL_WORKERS,
                thread_name_prefix="dromic-pool",
                initializer=_mark_pool_worker,
            )
            _POOL_PID = pid
        return _POOL


def run_in_pool(fn: Callable[[_T], _R], items: Sequence[_T]) -> list[_R]:
    """Execute ``fn(item)`` across ``items`` using the shared lazy bounded thread pool.

    Parameters
    ----------
    fn : Callable[[T], R]
        Worker function invoked once per element of ``items``.
    items : Sequence[T]
        Work descriptors (e.g. slice bounds). When ``len(items) <= 1`` or when called
        re-entrantly from inside a pool worker, execution stays inline with zero pool
        overhead. Otherwise the caller thread executes ``items[0]`` inline while
        ``items[1:]`` run concurrently on pooled worker threads.

    Returns
    -------
    list[R]
        Results aligned with ``items`` order.
    """
    n = len(items)
    if n == 0:
        return []
    if n == 1:
        return [fn(items[0])]
    pool = _get_shared_pool()
    if pool is None:
        return [fn(item) for item in items]

    futs: list[Future[_R]] = []
    inline_tail_start = n
    try:
        for idx in range(1, n):
            try:
                futs.append(pool.submit(fn, items[idx]))
            except RuntimeError:
                inline_tail_start = idx
                break
        first = fn(items[0])
        tail = [fn(items[idx]) for idx in range(inline_tail_start, n)]
        results: list[_R] = [first]
        for fut in futs:
            results.append(fut.result())
        results.extend(tail)
        return results
    except BaseException:
        for fut in futs:
            fut.cancel()
        if futs:
            wait(futs)
        raise


def run_in_ranges(fn: Callable[[slice], object], n: int, workers: int) -> None:
    """Call ``fn`` for ``workers`` contiguous parts of ``n`` elements, on several threads."""
    run_in_pool(fn, [slice((i * n) // workers, ((i + 1) * n) // workers) for i in range(workers)])
