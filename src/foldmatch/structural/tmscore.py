"""E1's bounded TM-score of fixed residue pairs (``e1b_tm_score`` of ``_fmstruct``), as the research scorer calls it.

The call is the research wrapper's (``e1.bounded.tm_score_bounded`` with ``conventions=("US",)`` and no seed
transform): US-align's convention, the Kabsch superposition of all pairs as the only start of the detailed search, at
most :data:`N_IT` refinements per start, ``L_q`` and ``L_t`` the full CA counts of the two chains. Coordinates are
copied to C-contiguous float64 ``(n, 3)`` arrays; transforms follow ``x_target = R @ x_query + t``.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from foldmatch.structural import native

#: At most this many refinements per start (E1 PROTOCOL §4.5).
N_IT = 20
#: ``want`` bit of the US convention (``e0_tm_score``).
_WANT_US = 1
#: Slots of ``TmOut.u`` / ``TmOut.t`` (e0 ``tm.py`` ``_SLOT``): the US transforms normalised by L_q and by L_t.
_SLOT_Q_US, _SLOT_T_US = 0, 1

Transform = Tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class BoundedTM:
    """``qtm`` / ``ttm``: TM-scores normalised by the query's and the target's CA count (US convention);
    ``n_within_d8``: pairs within the d8 cutoff of the final superposition; ``transform_q`` / ``transform_t``: the
    superposition ``(R [3, 3], t [3])`` that gave ``qtm`` / ``ttm`` (``None`` when no pair is within d8: the kernel
    leaves them unset then)."""
    qtm: float
    ttm: float
    n_pairs: int
    n_within_d8: int
    transform_q: Optional[Transform]
    transform_t: Optional[Transform]


def _coords(a, name: str) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"{name} must be (n, 3), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} has non-finite coordinates")
    return a


def _transform(out, slot: int) -> Transform:
    return (np.array(out.u[slot][:], dtype=np.float64).reshape(3, 3), np.array(out.t[slot][:], dtype=np.float64))


def tm_score_bounded(X, Y, L_q: int, L_t: int, *, n_it: int = N_IT,
                     library: Optional[native.Library] = None) -> BoundedTM:
    """The bounded TM-score of the fixed pairs ``X[k] <-> Y[k]`` (query CA, target CA), with the full CA counts
    ``L_q`` and ``L_t``."""
    if int(L_q) <= 0 or int(L_t) <= 0:
        raise ValueError(f"lengths must be positive, got L_q={L_q}, L_t={L_t}")
    X = _coords(X, "X")
    Y = _coords(Y, "Y")
    if X.shape != Y.shape:
        raise ValueError(f"X {X.shape} and Y {Y.shape} differ")
    n = X.shape[0]
    lib = library or native.load()
    su = np.zeros((1, 9))
    st = np.zeros((1, 3))
    out = native.TmOut()
    mask = np.ones(max(n, 1), dtype=np.uint8)
    dp = C.POINTER(C.c_double)
    rc = lib.e1b_tm_score(X.ctypes.data_as(dp), Y.ctypes.data_as(dp), n, int(L_q), int(L_t), su.ctypes.data_as(dp),
                          st.ctypes.data_as(dp), 0, int(n_it), 0, 0, _WANT_US, C.byref(out),
                          mask.ctypes.data_as(C.POINTER(C.c_ubyte)))
    if rc != 0:
        raise native.FmstructError(f"e1b_tm_score failed with status {rc}")
    within = int(out.n_within_d8) if n else 0
    has = within > 0
    return BoundedTM(qtm=float(out.tm[0]), ttm=float(out.tm[1]), n_pairs=n, n_within_d8=within,
                     transform_q=_transform(out, _SLOT_Q_US) if has else None,
                     transform_t=_transform(out, _SLOT_T_US) if has else None)
