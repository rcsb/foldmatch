"""threadpoolctl through one controller per process, safe in a forked child.

threadpoolctl lists the loaded BLAS and OpenMP libraries with a ctypes callback on Linux (``dl_iterate_phdr``), in every
``ThreadpoolController()``, ``threadpool_info()`` and ``threadpool_limits()``. With libffi 3.5 or later (conda-forge
3.5.2 and 3.7.0; not 3.4.8, not macOS, where threadpoolctl lists them without a callback) a forked child that creates a
ctypes callback once its parent has created one crashes (SIGSEGV, SIGBUS or SIGABRT). So FoldMatch's library code (the
in-process BLAS regime of ``code_alignment``, ``swkern.blas_info``) lists the libraries only through :func:`controller`
(the CLI's build-time thread handling, in its main process, still calls threadpoolctl directly): the process that made
the last listing lists them again on every call, which sees every library loaded since, and a forked child reuses its
parent's last listing instead of listing them itself (reading and setting thread counts through a listing are plain
ctypes calls, which are safe). A child misses every library first loaded after its parent's last listing through
FoldMatch, before the fork or after it (numpy's BLAS, loaded when numpy is imported, is always in it). A child whose
parent listed them through threadpoolctl directly, not through FoldMatch, still crashes when it lists them.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional

#: ``(pid, threadpoolctl module, ThreadpoolController)`` of the last listing, made in this process or, in a forked
#: child, in a parent (one tuple, assigned at once, so threads read a whole one). A forked child gets pid 0 here
#: (:func:`_inherited`), so a descendant that is given its lister's pid again still reuses the listing; the pid check
#: alone covers a fork that runs no Python at-fork hooks.
_LAST: Optional[tuple] = None


def _inherited() -> None:
    global _LAST
    if _LAST is not None:
        _LAST = (0,) + _LAST[1:]                # pid 0 is no process's own


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_inherited)


def controller() -> Optional[Any]:
    """A ``threadpoolctl.ThreadpoolController`` of this process's libraries, or None when threadpoolctl is not
    installed: a new listing in the process that made the last one (or with none yet), else (a forked child) the
    parent's last listing."""
    global _LAST
    try:
        import threadpoolctl
    except ImportError:
        return None
    last = _LAST
    if last is not None and last[0] != os.getpid() and last[1] is threadpoolctl:
        return last[2]
    listing = threadpoolctl.ThreadpoolController()
    _LAST = (os.getpid(), threadpoolctl, listing)
    return listing


def info() -> List[dict]:
    """``threadpool_info()`` through :func:`controller`; empty without threadpoolctl."""
    listing = controller()
    return [] if listing is None else listing.info()


def limit(limits, user_api):
    """``threadpool_limits(limits=limits, user_api=user_api)`` through :func:`controller`: in effect from the call
    (``ThreadpoolController.limit`` sets the limits when it is called, as ``threadpool_limits`` does), undone by the
    returned limiter's ``restore_original_limits()`` or on leaving it as a context manager; None without
    threadpoolctl."""
    listing = controller()
    return None if listing is None else listing.limit(limits=limits, user_api=user_api)
