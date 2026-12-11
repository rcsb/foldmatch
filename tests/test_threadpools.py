"""foldmatch.utils.threadpools: threadpoolctl through one listing per process, reused by a forked child.

With libffi 3.5 or later (conda-forge 3.5.2, 3.7.0) a forked child that creates a ctypes callback once its parent has
created one crashes, and threadpoolctl lists the loaded libraries with one on Linux. Before the reuse, a parent that
entered the in-process BLAS regime once and forked children that entered it again lost most of them (SIGSEGV, SIGBUS:
NERSC 2026-12-11, v0.15.0 code, 12-14 of 16 children). Elsewhere (macOS, libffi 3.4.8) only
test_a_forked_child_reuses_the_parents_listing can fail when a child lists them: it counts the listings.
"""

import multiprocessing as mp
import sys
import warnings
from unittest import mock

import pytest

from foldmatch.search import code_alignment as ca
from foldmatch.search import swkern
from foldmatch.utils import threadpools

threadpoolctl = pytest.importorskip("threadpoolctl")

needs_fork = pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="no fork start method here")


class _Counting(threadpoolctl.ThreadpoolController):
    """A ThreadpoolController that counts the listings made (class-wide, so a forked child sees the parent's count)."""

    made = 0

    def __init__(self):
        _Counting.made += 1
        super().__init__()


@pytest.fixture
def counting():
    _Counting.made = 0
    with mock.patch.object(threadpoolctl, "ThreadpoolController", _Counting):
        yield _Counting


def _blas_threads():
    return [i["num_threads"] for i in threadpools.info() if i.get("user_api") == "blas"]


def _forked(target, *args, n=1):
    """Exit codes of ``n`` forked children running ``target(*args)`` (two waves at most 8 wide)."""
    ctx = mp.get_context("fork")
    codes = []
    for start in range(0, n, 8):
        procs = [ctx.Process(target=target, args=args) for _ in range(min(8, n - start))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)    # Python 3.12+: fork of a multi-threaded process
            for p in procs:
                p.start()
        for p in procs:
            p.join(120)
            if p.is_alive():
                p.kill()
                p.join()
        codes += [p.exitcode for p in procs]
    return codes


def test_the_listing_process_lists_again(counting):
    first = threadpools.controller()
    second = threadpools.controller()
    assert counting.made == 2 and first is not second       # libraries loaded since the last listing are seen
    assert threadpools._LAST[2] is second


def test_without_threadpoolctl():
    with mock.patch.dict(sys.modules, {"threadpoolctl": None}):     # import threadpoolctl raises ImportError
        assert threadpools.controller() is None
        assert threadpools.info() == []
        assert threadpools.limit(1, "blas") is None


def test_limit_is_in_effect_from_the_call_and_restored():
    before = _blas_threads()
    if not before:
        pytest.skip("threadpoolctl finds no BLAS it can limit here (for example Apple Accelerate)")
    limiter = threadpools.limit(1, "blas")
    try:
        assert _blas_threads() == [1] * len(before)
    finally:
        limiter.restore_original_limits()
    assert _blas_threads() == before


def _child_lists_nothing(made, listing_id):
    assert threadpools._LAST[0] == 0                          # marked inherited at the fork
    assert id(threadpools.controller()) == listing_id
    limiter = ca._limit_blas_threads()
    if limiter is not None:
        limiter.restore_original_limits()
    ca._openmp_thread_counts()
    ca._blas_controllable()
    ca._numpy_blas_limited.__wrapped__()
    swkern.blas_info()
    with ca._in_process_regime():
        pass
    assert _Counting.made == made, (_Counting.made, made)


@needs_fork
def test_a_forked_child_reuses_the_parents_listing(counting):
    listing = threadpools.controller()
    assert _forked(_child_lists_nothing, counting.made, id(listing)) == [0]


def _child_enters_the_regime():
    for _ in range(5):
        with ca._in_process_regime():
            pass


@needs_fork
def test_forked_children_enter_the_regime_after_the_parent():
    """The case that crashed: the parent enters the in-process regime once and leaves; forked children enter it
    again (as align_query_codes, panel_q90 and the structural Stage 2 do on every call)."""
    with ca._in_process_regime():
        pass
    assert _forked(_child_enters_the_regime, n=16) == [0] * 16
