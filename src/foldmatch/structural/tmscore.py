"""E1's bounded TM-score of fixed residue pairs (``e1b_tm_score`` of ``_fmstruct``), as the research scorer calls it,
and the other TM kernels of the structural Stage 2.

:func:`tm_score_bounded` is the research wrapper ``e1.bounded.tm_score_bounded`` with ``conventions=("US",)``:
US-align's convention, the given seed transforms (none on the chain path; the polish's given transform on the
assembly path) and then the Kabsch superposition of all pairs as the starts of the detailed search, at most
:data:`N_IT` refinements per start, ``L_q`` and ``L_t`` the full CA counts of the two sides. The chain path calls it
without seeds, exactly as before (research ``seeds=()``). :func:`apply_min_pairs_rule` is E0's rule on its result
(US convention only). :func:`bounded_search` is research's ``e1.bounded.search`` (one seeded bounded search, the
polish's superposition ``S``), :func:`params_final` / :func:`params_search` are US-align's parameter sets
(``e0.tm.d0``/``d0_search``/``search_params``) and :func:`tmc_short` is E1b's TMc (step 1 of the assembly path).

Coordinates are copied to C-contiguous float64 ``(n, 3)`` arrays; transforms follow ``x_target = R @ x_query + t``.
"""
from __future__ import annotations

import ctypes as C
import dataclasses
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from foldmatch.errors import InternalError
from foldmatch.structural import native

#: At most this many refinements per start (E1 PROTOCOL §4.5).
N_IT = 20
#: At most this many given seed transforms (research ``bounded.MAX_SEEDS`` = E1_MAX_STARTS - 2).
MAX_SEEDS = 14
#: E0's rule: fewer final pairs, or fewer pairs within d8, than this score 0 (research polish ``min_pairs_score``).
MIN_PAIRS_SCORE = 3
#: TMc step sizes of step 1 (E1b variant f).
TMC_STEPS = (40, 40)
#: ``want`` bit of the US convention (``e0_tm_score``).
_WANT_US = 1
#: Slots of ``TmOut.u`` / ``TmOut.t`` (e0 ``tm.py`` ``_SLOT``): the US transforms normalised by L_q and by L_t.
_SLOT_Q_US, _SLOT_T_US = 0, 1

Transform = Tuple[np.ndarray, np.ndarray]
_DP = C.POINTER(C.c_double)


@dataclass(frozen=True)
class BoundedTM:
    """``qtm`` / ``ttm`` (also ``tm_q`` / ``tm_t``): TM-scores normalised by the query's and the target's CA count (US
    convention); ``n_pairs``: the fixed pairs scored; ``n_within_d8``: pairs within the d8 cutoff of the detailed
    superposition; ``transform_q`` / ``transform_t``: the superposition ``(R [3, 3], t [3])`` that gave ``qtm`` /
    ``ttm`` (``None`` when no pair is within d8: the kernel leaves them unset then, or when
    :func:`apply_min_pairs_rule` zeroed the scores); ``mask_d8``: bool ``[n_pairs]``, the pairs within d8 (only with
    ``return_mask``); ``rmsd``: always ``None`` (the bounded scorer computes none, as research's); ``n_evals``: the
    kernel's score evaluations."""
    qtm: float
    ttm: float
    n_pairs: int
    n_within_d8: int
    transform_q: Optional[Transform]
    transform_t: Optional[Transform]
    mask_d8: Optional[np.ndarray] = None
    rmsd: Optional[float] = None
    n_evals: int = 0

    @property
    def tm_q(self) -> float:
        return self.qtm

    @property
    def tm_t(self) -> float:
        return self.ttm


def _coords(a, name: str) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"{name} must be (n, 3), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} has non-finite coordinates")
    return a


def _seed_arrays(seeds: Sequence[Optional[Transform]]) -> Tuple[np.ndarray, np.ndarray, int]:
    """Research ``bounded._seed_arrays``: the non-None seeds as row-major ``(max(1, n), 9)`` and ``(max(1, n), 3)``
    float64 arrays and their count."""
    good = [s for s in seeds if s is not None]
    if len(good) > MAX_SEEDS:
        raise ValueError(f"at most {MAX_SEEDS} seed transforms, got {len(good)}")
    su = np.zeros((max(1, len(good)), 9))
    st = np.zeros((max(1, len(good)), 3))
    for k, (R, t) in enumerate(good):
        R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        t = np.asarray(t, dtype=np.float64).reshape(3)
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
            raise ValueError("seed transform has non-finite entries")
        su[k] = R.reshape(9)
        st[k] = t
    return np.ascontiguousarray(su), np.ascontiguousarray(st), len(good)


def _transform(out, slot: int) -> Transform:
    return (np.array(out.u[slot][:], dtype=np.float64).reshape(3, 3), np.array(out.t[slot][:], dtype=np.float64))


def tm_score_bounded(X, Y, L_q: int, L_t: int, *, seeds: Sequence[Optional[Transform]] = (), n_it: int = N_IT,
                     return_mask: bool = False, library: Optional[native.Library] = None) -> BoundedTM:
    """The bounded TM-score of the fixed pairs ``X[k] <-> Y[k]`` (query CA, target CA), with the full CA counts
    ``L_q`` and ``L_t``. ``seeds``: given transforms tried before Kabsch (``None`` entries skipped, at most
    :data:`MAX_SEEDS`); ``return_mask``: also return the d8 mask."""
    if int(L_q) <= 0 or int(L_t) <= 0:
        raise ValueError(f"lengths must be positive, got L_q={L_q}, L_t={L_t}")
    X = _coords(X, "X")
    Y = _coords(Y, "Y")
    if X.shape != Y.shape:
        raise ValueError(f"X {X.shape} and Y {Y.shape} differ")
    n = X.shape[0]
    lib = library or native.load()
    su, st, ns = _seed_arrays(seeds)
    out = native.TmOut()
    mask = np.ones(max(n, 1), dtype=np.uint8)
    rc = lib.e1b_tm_score(X.ctypes.data_as(_DP), Y.ctypes.data_as(_DP), n, int(L_q), int(L_t), su.ctypes.data_as(_DP),
                          st.ctypes.data_as(_DP), ns, int(n_it), 0, 0, _WANT_US, C.byref(out),
                          mask.ctypes.data_as(C.POINTER(C.c_ubyte)))
    if rc != 0:
        raise native.FmstructError(f"e1b_tm_score failed with status {rc}")
    within = int(out.n_within_d8) if n else 0
    has = within > 0
    return BoundedTM(qtm=float(out.tm[0]), ttm=float(out.tm[1]), n_pairs=n, n_within_d8=within,
                     transform_q=_transform(out, _SLOT_Q_US) if has else None,
                     transform_t=_transform(out, _SLOT_T_US) if has else None,
                     mask_d8=mask[:n].astype(bool) if return_mask else None, rmsd=None, n_evals=int(out.n_evals))


def apply_min_pairs_rule(r: BoundedTM, min_pairs: int = MIN_PAIRS_SCORE) -> BoundedTM:
    """E0's rule (research ``polish.apply_min_pairs_rule``, US convention): fewer than ``min_pairs`` pairs, or fewer
    than ``min_pairs`` pairs within d8, score 0 (``qtm = ttm = 0.0``, no transforms); otherwise ``r`` unchanged."""
    if r.n_pairs < min_pairs or r.n_within_d8 < min_pairs:
        return dataclasses.replace(r, qtm=0.0, ttm=0.0, transform_q=None, transform_t=None)
    return r


def bounded_search(X, Y, *, d0: float, d0_search: float, Lnorm: float, score_d8: float = 0.0,
                   score_sum_method: int = 0, seeds: Sequence[Optional[Transform]] = (), add_kabsch: bool = True,
                   n_it: int = N_IT, library: Optional[native.Library] = None
                   ) -> Tuple[float, np.ndarray, np.ndarray, int]:
    """One seeded bounded search on the fixed pairs (research ``e1.bounded.search``, ``standard`` off): starts = the
    given seeds (``None`` skipped), then Kabsch on all pairs (``add_kabsch``), each refined by TMscore8_search's inner
    loop for at most ``n_it`` rounds; the first strict maximum wins. Returns ``(score, R [3, 3], t [3], n_evals)``.
    Needs at least one pair."""
    X = _coords(X, "X")
    Y = _coords(Y, "Y")
    if X.shape != Y.shape or X.shape[0] < 1:
        raise InternalError(f"bounded search needs matching non-empty pair arrays, got {X.shape} and {Y.shape}")
    lib = library or native.load()
    su, st, ns = _seed_arrays(seeds)
    sc = C.c_double()
    ne = C.c_longlong()
    t = np.zeros(3)
    u = np.zeros(9)
    rc = lib.e1b_search(X.ctypes.data_as(_DP), Y.ctypes.data_as(_DP), X.shape[0], su.ctypes.data_as(_DP),
                        st.ctypes.data_as(_DP), ns, int(bool(add_kabsch)), int(n_it), int(score_sum_method),
                        float(d0_search), float(Lnorm), float(score_d8), float(d0), 0, C.byref(sc),
                        t.ctypes.data_as(_DP), u.ctypes.data_as(_DP), C.byref(ne))
    if rc != 0:
        raise native.FmstructError(f"e1b_search failed with status {rc}")
    return sc.value, u.reshape(3, 3), t, int(ne.value)


def params_final(L, *, library: Optional[native.Library] = None) -> Tuple[float, float]:
    """US-align's final parameters of length ``L`` (``parameter_set4final``): ``(d0, d0_search)``."""
    lib = library or native.load()
    a, b = C.c_double(), C.c_double()
    lib.e0_params_final(float(L), C.byref(a), C.byref(b))
    return a.value, b.value


def params_search(L_q: int, L_t: int, *, library: Optional[native.Library] = None
                  ) -> Tuple[float, float, float, float]:
    """US-align's search parameters (``parameter_set4search(L_q, L_t)``): ``(Lnorm, d0, d0_search, score_d8)``."""
    lib = library or native.load()
    ln, a, b, c = (C.c_double() for _ in range(4))
    lib.e0_params_search(int(L_q), int(L_t), C.byref(ln), C.byref(a), C.byref(b), C.byref(c))
    return ln.value, a.value, b.value, c.value


def tmc_short(X, Y, L_q: int, L_t: int, steps: Tuple[int, int] = TMC_STEPS, flags: int = 0, *,
              library: Optional[native.Library] = None) -> float:
    """E1b's TMc of the fixed pairs ``X[k] <-> Y[k]`` (``e1b_tmc_short``), ``L_q`` / ``L_t`` the CA counts of the two
    chains. A kernel status other than 0 is a :class:`~foldmatch.structural.native.FmstructError`."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    Y = np.ascontiguousarray(Y, dtype=np.float64)
    lib = library or native.load()
    tm, nd = C.c_double(), C.c_int()
    rc = lib.e1b_tmc_short(X.ctypes.data_as(_DP), Y.ctypes.data_as(_DP), len(X), int(L_q), int(L_t), int(steps[0]),
                           int(steps[1]), int(flags), C.byref(tm), C.byref(nd))
    if rc != 0:
        raise native.FmstructError(f"e1b_tmc_short status {rc}")
    return float(tm.value)
