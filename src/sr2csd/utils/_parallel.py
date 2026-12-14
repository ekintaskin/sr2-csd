"""Process pool for the parallel voxel-wise fits.

Each voxel is fitted exactly as in the serial code, so results do not depend
on ``n_jobs``.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

_BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def resolve_n_jobs(n_jobs):
    """Number of worker processes; ``-1`` means one per CPU."""
    n_jobs = 1 if n_jobs is None else int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs must be a non-zero integer")
    if n_jobs < 0:
        n_jobs = max(1, (os.cpu_count() or 1) + 1 + n_jobs)
    return n_jobs


@contextmanager
def _single_threaded_blas():
    """Start worker processes with one BLAS thread each (unless set by the user).

    Many workers with multithreaded BLAS each would oversubscribe the CPUs.
    """
    saved = {var: os.environ.get(var) for var in _BLAS_THREAD_VARS}
    for var in _BLAS_THREAD_VARS:
        os.environ.setdefault(var, "1")
    try:
        yield
    finally:
        for var, value in saved.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value


@contextmanager
def process_pool(n_jobs):
    """Yield a process pool with ``n_jobs`` workers, or None if ``n_jobs`` is 1.

    Workers are started with "spawn" on every platform, so they behave the same
    everywhere and do not inherit threads from the parent.
    """
    n_jobs = resolve_n_jobs(n_jobs)
    if n_jobs == 1:
        yield None
        return
    context = multiprocessing.get_context("spawn")
    with _single_threaded_blas(), ProcessPoolExecutor(n_jobs, mp_context=context) as pool:
        yield pool
