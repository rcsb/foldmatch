"""The assembly path's chain mapper: d1_seed's chain rule with Stage B's two C loops (research "algorithm C").

Two parts, ported from the research code with its numerics unchanged (bit for bit on the same platform):

* **Stage A** (:meth:`MapperSide.build`, per assembly, outside every pair): the d1_seed ``Side`` fields (chain
  centroids ``cen``, radii ``rmax_c``/``rmax``) and the automorphism orbits at tolerance :data:`ORBIT_TOL`
  (``e0/mappers/d1_seed.py`` ``Side``, ``detect_orbits``): NumPy SVD Kabsch, SciPy ``cKDTree`` ball queries. Residue
  numbers are looked up through an offset table, so numbers below 1 (PDB input) map to their own residue; for numbers
  all >= 1 the lookups are the research ones.
* **The search** (:func:`map_chains`, per pair): ``d1_search`` with the chain claim rule, segments off, the d8 cut on
  and the kNN prescore and candidate scan in C (``d1x_prescore`` / ``d1x_extend`` of ``_fmstruct``; ``code_e``
  ``c_engine._search_x`` / ``_extend_x``). Seeds: anchor chains of the query orbits x the first chain of every target
  orbit, each superposed on its correspondences (``d1s_tm_superpose``), prescored on its nearest chains; the best
  :data:`S_FULL` are extended (assign, refine, re-assign, refine, complete, refine) and the largest TM sum wins.

Chains are kept-chain indices (``i`` query, ``j`` target) and residues 0-based CA indices throughout; transforms
follow ``x_target = R @ x_query + t``. Importing this module does not import SciPy.
"""
from __future__ import annotations

import ctypes as C
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from foldmatch.errors import InternalError
from foldmatch.structural import native

if TYPE_CHECKING:  # pragma: no cover
    from foldmatch.structural.outcome import Deadline, Where

#: A chain pair's correspondence counts as compatible from this many residue pairs on (d1_seed ``min_pairs``).
COMPAT_MIN_PAIRS = 1
#: Orbit tolerance (A): centroid within ORBIT_TOL, marker CAs within ORBIT_TOL + 1.
ORBIT_TOL = 3.0
#: At most this many anchor chains.
A_MAX = 8
#: An anchor's query orbit needs a chain pair with at least this many correspondences.
ANCHOR_MIN_PAIRS = 3
#: Seed cap.
S_MAX = 4096
#: Seed superposition: refinements and fragment starts.
SEED_ITER = 6
SEED_STARTS = 6
#: Prescore: the seed anchor's nearest query chains.
K_NB = 6
#: A target chain is near a moved query chain within qrmax + trmax + NEAR_EXTRA (A).
NEAR_EXTRA = 4.0
#: Seeds extended, best prescore first.
S_FULL = 3
#: A later seed wins only if its TM sum is larger by more than TIE_TOL x max(1, best).
TIE_TOL = 1e-9
#: Stop extending once the best TM sum reaches EARLY x the coverable query residues.
EARLY = 0.97
#: A chain-pair claim needs a mean TM term >= MIN_MEAN over its pairs and >= MIN_CLAIM pairs within D_KEEP (A).
MIN_MEAN = 0.2
D_KEEP = 8.0
MIN_CLAIM = 10
#: Completion pass: any mean, any distance.
COMPLETE_MIN = 0.0
COMPLETE_D_KEEP = 1e9
#: Refinement superpositions: iterations, and fragment starts of the last one.
REFINE_ITER = 10
FINAL_STARTS = 6
#: The claim rule and search rule of algorithm C (d1_seed's residue rule and segment pass are not used).
RULE = "chain"

#: ``seed_ties``: seeds whose prescore is within this fraction of the best (diagnostic only).
_TIE_FRAC = 0.99

_DP = C.POINTER(C.c_double)
_IP = C.POINTER(C.c_int64)
_U8 = C.POINTER(C.c_uint8)

Transform = Tuple[np.ndarray, np.ndarray]
#: One claim: (query chain, target chain, hit index (always 0), selected correspondence rows int64 [k]).
Claim = Tuple[int, int, int, np.ndarray]


# =====================================================================================================================
# Stage A
# =====================================================================================================================
@dataclass(frozen=True)
class MapperSide:
    """One assembly's mapper data (d1_seed ``Side`` + orbits), kept chains in record order: ``ca`` float64
    ``[n_i, 3]``, ``pos`` int64 ``[n_i]`` (residue numbers: label_seq_id), ``ent`` the orbit grouping (entity id),
    ``L`` the CA counts and ``total`` their sum; ``cen`` float64 ``[n, 3]`` the chain centroids, ``rmax_c`` each chain's
    largest CA distance from its centroid and ``rmax`` their maximum (0.0 without chains); ``orbits`` each chain's
    orbit id (ids in order of first appearance)."""
    n: int
    ca: Tuple[np.ndarray, ...]
    pos: Tuple[np.ndarray, ...]
    ent: Tuple[str, ...]
    L: Tuple[int, ...]
    total: int
    cen: np.ndarray
    rmax_c: Tuple[float, ...]
    rmax: float
    orbits: Tuple[int, ...]

    @classmethod
    def build(cls, ca: Sequence[np.ndarray], pos: Sequence[np.ndarray], ent: Sequence[str], L: Sequence[int],
              total: int) -> "MapperSide":
        """Stage A of one assembly (d1_seed ``Side.__init__`` then ``detect_orbits`` at :data:`ORBIT_TOL`)."""
        from scipy.spatial import cKDTree

        ca = tuple(np.ascontiguousarray(x, dtype=np.float64).reshape(-1, 3) for x in ca)
        pos = tuple(np.asarray(p, dtype=np.int64).reshape(-1) for p in pos)
        ent = tuple(str(e) for e in ent)
        L = tuple(int(x) for x in L)
        n = len(ca)
        if not (len(pos) == len(ent) == len(L) == n):
            raise ValueError(f"mapper side: {n} CA arrays, {len(pos)} residue-number arrays, {len(ent)} entities, "
                             f"{len(L)} lengths")
        for i in range(n):
            if not (len(ca[i]) == len(pos[i]) == L[i]) or L[i] < 1:
                raise ValueError(f"mapper side: chain {i} has {len(ca[i])} CAs, {len(pos[i])} residue numbers, "
                                 f"length {L[i]}")
        if int(total) != sum(L):
            raise ValueError(f"mapper side: total {total} != sum of chain lengths {sum(L)}")
        cen = np.array([x.mean(0) for x in ca]) if n else np.zeros((0, 3))
        rmax_c = tuple(float(np.sqrt(((x - x.mean(0)) ** 2).sum(1).max())) for x in ca)
        rmax = max(rmax_c) if n else 0.0
        tree = cKDTree(cen) if n else None
        orbits = _detect_orbits(n, ca, pos, ent, cen, tree, ORBIT_TOL)
        cen.setflags(write=False)
        return cls(n=n, ca=ca, pos=pos, ent=ent, L=L, total=int(total), cen=cen, rmax_c=rmax_c, rmax=rmax,
                   orbits=tuple(orbits))


def _kabsch(X: np.ndarray, Y: np.ndarray) -> Transform:
    """SVD Kabsch, ``Y ~ R x + t`` (d1_seed ``kabsch``)."""
    mx, my = X.mean(0), Y.mean(0)
    H = (X - mx).T @ (Y - my)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, my - R @ mx


def _apply(T: Transform, x: np.ndarray) -> np.ndarray:
    """d1_seed ``apply``."""
    return x @ T[0].T + T[1]


def _pos2idx(p: np.ndarray) -> Tuple[np.ndarray, int]:
    """Residue number -> residue index table of one chain, offset by the smallest number: the index of number ``v`` is
    ``lut[v - lo]`` (``-1`` when not modelled; a repeated number: its last residue). Numbers below 1 are their own
    residue's (the research table, indexed by the number itself, sent them to the last residue); for numbers all >= 1
    every lookup of a present number equals the research one."""
    p = np.asarray(p, dtype=np.int64)
    lo = int(p.min()) if len(p) else 0
    hi = int(p.max()) if len(p) else -1
    lut = np.full(hi - lo + 1, -1, dtype=np.int64)
    lut[p - lo] = np.arange(len(p), dtype=np.int64)
    return lut, lo


def _detect_orbits(n: int, ca: Sequence[np.ndarray], pos: Sequence[np.ndarray], ent: Sequence[str],
                   cen: np.ndarray, tree, tol: float) -> List[int]:
    """d1_seed ``detect_orbits``: for each entity, superpose its first copy onto every other copy and accept the
    transform as an automorphism if it maps every chain onto a chain of the same entity (centroid within ``tol``, 3
    marker CAs within ``tol + 1``); orbits = union-find classes, ids in order of first appearance."""
    parent = list(range(n))
    luts: Dict[int, Tuple[np.ndarray, int]] = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def idx(i: int, values: np.ndarray) -> np.ndarray:
        if i not in luts:
            luts[i] = _pos2idx(pos[i])
        lut, lo = luts[i]
        return lut[values - lo]

    def near(p: np.ndarray, r: float) -> List[int]:
        return tree.query_ball_point(p, r, return_sorted=True)

    by_ent: Dict[str, List[int]] = {}
    for i in range(n):
        by_ent.setdefault(ent[i], []).append(i)
    for _, idxs in by_ent.items():
        i0 = idxs[0]
        for k in idxs[1:]:
            if find(k) == find(i0):
                continue
            common = np.intersect1d(pos[i0], pos[k])
            if len(common) < 10:
                continue
            T = _kabsch(ca[i0][idx(i0, common)], ca[k][idx(k, common)])
            img: Optional[List[int]] = []
            for i in range(n):
                p = _apply(T, cen[i][None])[0]
                ok = None
                for d in near(p, tol):
                    if ent[d] != ent[i]:
                        continue
                    cm = np.intersect1d(pos[i], pos[d])
                    if len(cm) < 3:
                        continue
                    mk = cm[[0, len(cm) // 2, -1]]
                    dist = np.linalg.norm(_apply(T, ca[i][idx(i, mk)]) - ca[d][idx(d, mk)], axis=1)
                    if np.all(dist < tol + 1):
                        ok = d
                        break
                if ok is None:
                    img = None
                    break
                img.append(ok)
            if img is not None and len(set(img)) == n:
                for i in range(n):
                    a, b = find(i), find(img[i])
                    if a != b:
                        parent[a] = b
    roots: Dict[int, int] = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(n)]


# =====================================================================================================================
# results
# =====================================================================================================================
@dataclass(frozen=True)
class D1Detail:
    """The search's internals (the dual trace's ``d1`` fields). ``s`` / ``T`` / ``acc`` / ``seed``: the winning
    seed's TM sum, transform, claims in claim order ``(i, j, h, sel)`` and seed ``(a, j, h)`` (``-1.0`` / ``None``
    without one; ``h`` is the hit index, always 0); ``anchors``; ``evaluated`` the seeds ``(a, j)`` whose
    superposition succeeded, in seed order; ``n_seeds`` (after the :data:`S_MAX` cap), ``n_scored``, ``n_extended``,
    ``early_exit``, ``seed_ties``; the two sides' orbits; ``ub`` the coverable query residues; ``d0q``, ``d8sq``;
    ``comp`` the compatible chain pairs ``(i, j, qi, tj)`` in ``(i, j)`` order; ``prescore`` ``(s0, prescore)`` per
    evaluated seed; ``extend_seed`` ``(seed transform, (s, T, acc) or None)`` per extended seed."""
    s: float
    T: Optional[Transform]
    acc: Optional[Tuple[Claim, ...]]
    seed: Optional[Tuple[int, int, int]]
    rule: str
    anchors: Tuple[int, ...]
    evaluated: Tuple[Tuple[int, int], ...]
    n_seeds: int
    n_scored: int
    n_extended: int
    early_exit: bool
    seed_ties: int
    q_orbit: np.ndarray
    t_orbit: np.ndarray
    ub: float
    search_rule: str
    d0q: float
    d8sq: Optional[float]
    comp: Tuple[Tuple[int, int, np.ndarray, np.ndarray], ...]
    prescore: Tuple[Tuple[float, float], ...]
    extend_seed: Tuple[Tuple[Transform, Optional[Tuple[float, Optional[Transform], Tuple[Claim, ...]]]], ...]


@dataclass(frozen=True)
class MapperResult:
    """The mapper's answer: ``status`` (``"ok"``; failures raise), ``pairs`` the chain mapping ``(i, j)`` in query-chain
    order (empty without a winning seed), ``transform`` the winning superposition (``None`` without one)."""
    status: str
    pairs: Tuple[Tuple[int, int], ...]
    transform: Optional[Transform]
    detail: D1Detail


# =====================================================================================================================
# numerics shared by the search
# =====================================================================================================================
def d0_of(L: float) -> float:
    """d1_seed's d0 (US-align's final d0)."""
    return max(0.5, 1.24 * np.cbrt(L - 15) - 1.8) if L > 21 else 0.5


def score_d8(L_q: int, L_t: int) -> float:
    """US-align's d8 cut: 1.5 Lnorm^0.3 + 3.5 with Lnorm = min(L_q, L_t)."""
    return 1.5 * float(min(L_q, L_t)) ** 0.3 + 3.5


def _superpose(X: np.ndarray, Y: np.ndarray, d0: float, d8sq: Optional[float], library: native.Library,
               init: Optional[Transform] = None, frag: bool = True, n_iter: int = 10,
               max_starts: int = 12) -> Tuple[float, Optional[Transform]]:
    """d1_seed ``tm_superpose_c``: the rigid ``T`` maximising the TM sum of the fixed pairs ``X[k] <-> Y[k]``
    (``d1s_tm_superpose``). Returns ``(sum, T)``, ``(-1.0, None)`` when the kernel finds no superposition."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    Y = np.ascontiguousarray(Y, dtype=np.float64)
    out_s = C.c_double()
    R = np.zeros(9)
    t = np.zeros(3)
    cops = (C.c_longlong * 3)(0, 0, 0)
    if init is not None:
        iR = np.ascontiguousarray(init[0], dtype=np.float64).reshape(9).copy()
        it = np.ascontiguousarray(init[1], dtype=np.float64).reshape(3).copy()
        pR, pt = iR.ctypes.data_as(_DP), it.ctypes.data_as(_DP)
    else:
        pR = pt = None
    rc = library.d1s_tm_superpose(X.ctypes.data_as(_DP), Y.ctypes.data_as(_DP), int(len(X)), float(d0),
                                  -1.0 if d8sq is None else float(d8sq), pR, pt, int(bool(frag)), int(n_iter),
                                  int(max_starts), C.byref(out_s), R.ctypes.data_as(_DP), t.ctypes.data_as(_DP),
                                  cops)
    if rc < 0:
        raise native.FmstructError(f"d1s_tm_superpose failed with status {rc}")
    if rc == 1:
        return -1.0, None
    return float(out_s.value), (R.reshape(3, 3), t)


def _rt(T: Transform) -> Tuple[np.ndarray, np.ndarray]:
    R = np.ascontiguousarray(T[0], dtype=np.float64).reshape(9)
    t = np.ascontiguousarray(T[1], dtype=np.float64).reshape(3)
    return R, t


def nearest_chains(side: MapperSide, a: int) -> np.ndarray:
    """The :data:`K_NB` chains nearest to chain ``a`` by centroid, int64 (equal distances in numpy's order)."""
    dd = np.linalg.norm(side.cen - side.cen[a], axis=1)
    return np.array([i for i in np.argsort(dd) if i != a][:int(K_NB)], dtype=np.int64)


def _check(deadline: Optional["Deadline"], where: Optional["Where"]) -> None:
    if deadline is not None:
        deadline.check(where)


# =====================================================================================================================
# one candidate pair
# =====================================================================================================================
Comp = Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]


def _compat(Q: MapperSide, T: MapperSide, corr) -> Comp:
    """``(i, j) -> (qi, tj)`` int64 for every chain pair with >= :data:`COMPAT_MIN_PAIRS` correspondences, in
    ``(i, j)`` order (d1_seed ``_compat``). ``corr``: a mapping ``(i, j) -> int [n, 2]`` or ``(i, j, int [n, 2])``
    triples (the cell's correspondences)."""
    items = corr.items() if isinstance(corr, Mapping) else (((i, j), a) for (i, j, a) in corr)
    lookup: Dict[Tuple[int, int], np.ndarray] = {}
    for (i, j), arr in items:
        i, j = int(i), int(j)
        if not (0 <= i < Q.n and 0 <= j < T.n):
            raise InternalError(f"correspondence for unknown chain pair {(i, j)} ({Q.n} query, {T.n} target chains)")
        a = np.asarray(arr).reshape(-1, 2)
        if len(a) < max(1, int(COMPAT_MIN_PAIRS)):
            continue
        if a.size and (a[:, 0].min() < 0 or a[:, 0].max() >= Q.L[i] or a[:, 1].min() < 0
                       or a[:, 1].max() >= T.L[j]):
            raise InternalError(f"correspondence of {(i, j)} indexes outside the chains")
        lookup[(i, j)] = a
    comp: Comp = {}
    for key in sorted(lookup):
        a = lookup[key]
        qi, tj = a[:, 0].astype(np.int64), a[:, 1].astype(np.int64)
        qi.setflags(write=False)
        tj.setflags(write=False)
        comp[key] = (qi, tj)
    return comp


class _Candidate:
    """One pair's search state (d1_seed ``_Ctx`` + Stage B's packed correspondences): ``comp``, ``targets_of``,
    ``d0q``, ``d8sq``, the gathered coordinates and the kernel's scratch buffers (reused by every kernel call; never
    referenced by a result)."""

    def __init__(self, Q: MapperSide, T: MapperSide, comp: Comp, library: native.Library):
        self.Q, self.T, self.comp, self.lib = Q, T, comp, library
        self.targets_of: Dict[int, List[int]] = {}
        for (i, j) in comp:                       # insertion order = (query chain, target chain) order
            self.targets_of.setdefault(i, []).append(j)
        self.d0q = d0_of(Q.total)
        self.d8 = float(score_d8(Q.total, T.total))
        self.d8sq = self.d8 * self.d8
        keys = list(comp)
        self.keys = keys
        qis = [comp[k][0] for k in keys]
        tjs = [comp[k][1] for k in keys]
        lens = [len(x) for x in qis]
        self.off = np.zeros(len(keys) + 1, dtype=np.int64)
        self.off[1:] = np.cumsum(lens)
        M = int(self.off[-1])
        self.X = np.ascontiguousarray(np.concatenate([Q.ca[i][q] for (i, j), q in zip(keys, qis)])
                                      if keys else np.zeros((0, 3)), dtype=np.float64)
        self.Y = np.ascontiguousarray(np.concatenate([T.ca[j][t] for (i, j), t in zip(keys, tjs)])
                                      if keys else np.zeros((0, 3)), dtype=np.float64)
        self.pi = np.array([k[0] for k in keys], dtype=np.int64)
        self.pj = np.array([k[1] for k in keys], dtype=np.int64)
        self.istart = np.searchsorted(self.pi, np.arange(Q.n + 1)).astype(np.int64)
        self.qcen = np.ascontiguousarray(Q.cen, dtype=np.float64)
        self.qrmax = np.ascontiguousarray(Q.rmax_c, dtype=np.float64)
        self.tcen = np.ascontiguousarray(T.cen, dtype=np.float64)
        maxlen = max(lens) if lens else 0
        self.scratch = np.zeros(3 * maxlen + 1)
        self.flag = np.zeros(max(T.n, 1), dtype=np.uint8)
        self.cs = np.zeros(len(keys) + 1)
        self.ck = np.zeros(len(keys) + 1, dtype=np.int64)
        self.kidx = np.zeros(M + maxlen + 1, dtype=np.int64)
        self.koff = np.zeros(len(keys) + 2, dtype=np.int64)
        self.evals = np.zeros(1, dtype=np.int64)
        self.nb: Dict[int, np.ndarray] = {}
        self.c = native.D1xCtx(Q.n, T.n, len(keys), self.qcen.ctypes.data_as(_DP), self.qrmax.ctypes.data_as(_DP),
                               self.tcen.ctypes.data_as(_DP), float(T.rmax), float(NEAR_EXTRA), float(self.d0q),
                               float(self.d8sq),
                               self.pi.ctypes.data_as(_IP), self.pj.ctypes.data_as(_IP),
                               self.off.ctypes.data_as(_IP), self.istart.ctypes.data_as(_IP),
                               self.X.ctypes.data_as(_DP), self.Y.ctypes.data_as(_DP))

    def superpose(self, X: np.ndarray, Y: np.ndarray, **kw) -> Tuple[float, Optional[Transform]]:
        return _superpose(X, Y, self.d0q, self.d8sq, self.lib, **kw)


def _extend(cand: _Candidate, Tq2t: Transform, min_mean: float, d_keep: float,
            init_acc: Optional[Sequence[Claim]] = None) -> List[Claim]:
    """Chain-rule claims under ``Tq2t`` (``c_engine._extend_x``, chain branch): the kernel scans the chain pairs near
    the moved query chains; candidates by TM sum descending (stable); ``init_acc`` (completion) is claimed first with
    all its rows; then one claim per query chain and per target chain. Returns the claims in claim order."""
    R, t = _rt(Tq2t)
    cand.evals[0] = 0
    nc = cand.lib.d1x_extend(C.byref(cand.c), R.ctypes.data_as(_DP), t.ctypes.data_as(_DP), float(d_keep * d_keep),
                             int(MIN_CLAIM), float(min_mean), cand.cs.ctypes.data_as(_DP),
                             cand.ck.ctypes.data_as(_IP), cand.kidx.ctypes.data_as(_IP),
                             cand.koff.ctypes.data_as(_IP), cand.scratch.ctypes.data_as(_DP),
                             cand.flag.ctypes.data_as(_U8), cand.evals.ctypes.data_as(_IP))
    found = []
    for c in range(nc):
        i, j = cand.keys[int(cand.ck[c])]
        found.append((float(cand.cs[c]), i, j, 0, cand.kidx[cand.koff[c]:cand.koff[c + 1]].copy()))
    found.sort(key=lambda x: -x[0])
    acc: List[Claim] = []
    used_qc, used_tc = set(), set()
    if init_acc:
        for (i, j, h, sel) in init_acc:
            if i in used_qc or j in used_tc:
                continue
            used_qc.add(i)
            used_tc.add(j)
            acc.append((i, j, h, np.arange(len(cand.comp[(i, j)][0]))))
    for (s, i, j, h, sel) in found:
        if i in used_qc or j in used_tc:
            continue
        used_qc.add(i)
        used_tc.add(j)
        acc.append((i, j, h, sel))
    return acc


def _stack(cand: _Candidate, acc: Sequence[Claim]) -> Tuple[np.ndarray, np.ndarray]:
    """The claimed pairs' coordinates, concatenated in claim order."""
    if not acc:
        return np.zeros((0, 3)), np.zeros((0, 3))
    X = np.concatenate([cand.Q.ca[i][cand.comp[(i, j)][0][sel]] for (i, j, h, sel) in acc])
    Y = np.concatenate([cand.T.ca[j][cand.comp[(i, j)][1][sel]] for (i, j, h, sel) in acc])
    return X, Y


def _extend_seed(cand: _Candidate, Ts: Transform, deadline, where):
    """One seed's extension: assign, refine, re-assign, refine, complete, refine with fragment starts. Returns
    ``(sum, T, acc)`` or ``None`` when fewer than 3 pairs were assigned."""
    acc = _extend(cand, Ts, MIN_MEAN, D_KEEP)
    X, Y = _stack(cand, acc)
    if len(X) < 3:
        return None
    _check(deadline, where)
    s1, T1 = cand.superpose(X, Y, init=Ts, frag=False, n_iter=REFINE_ITER)
    _check(deadline, where)
    acc = _extend(cand, T1, MIN_MEAN, D_KEEP)
    X, Y = _stack(cand, acc)
    _check(deadline, where)
    s2, T2 = cand.superpose(X, Y, init=T1, frag=False, n_iter=REFINE_ITER)
    # completion: keep every compatible, non-conflicting, nearby pair, then re-optimise the superposition
    _check(deadline, where)
    acc = _extend(cand, T2, COMPLETE_MIN, COMPLETE_D_KEEP, init_acc=acc)
    X, Y = _stack(cand, acc)
    _check(deadline, where)
    s3, T3 = cand.superpose(X, Y, init=T2, frag=True, n_iter=REFINE_ITER, max_starts=FINAL_STARTS)
    return s3, T3, acc


def _coverable(Q: MapperSide, comp: Comp) -> List[np.ndarray]:
    cov = [np.zeros(L, bool) for L in Q.L]
    for (i, j), (qi, tj) in comp.items():
        cov[i][qi] = True
    return cov


def _search(cand: _Candidate, q_orbit: Sequence[int], t_orbit: Sequence[int], ub: float, deadline, where,
            trace_pre: List[Tuple[float, float]], trace_ext: List[Any]) -> Dict[str, Any]:
    """``c_engine._search_x`` with the chain rule (segment pass off)."""
    Q, T, comp = cand.Q, cand.T, cand.comp
    orbs: Dict[int, List[int]] = {}
    for i, o in enumerate(q_orbit):
        orbs.setdefault(o, []).append(i)
    amin = int(ANCHOR_MIN_PAIRS)
    reps = []
    for v in orbs.values():
        r = next((i for i in v if any(len(comp[(i, j)][0]) >= amin for j in cand.targets_of.get(i, ()))), None)
        if r is not None:
            reps.append(r)
    anchors = sorted(reps, key=lambda i: (len(orbs[q_orbit[i]]), -Q.L[i]))[:int(A_MAX)]
    trep: Dict[int, int] = {}
    for j, o in enumerate(t_orbit):
        trep.setdefault(o, j)
    seeds = []
    for a in anchors:
        for o, j in trep.items():
            if (a, j) in comp:
                seeds.append((a, j, 0))
    seeds = seeds[:int(S_MAX)]
    scored = []
    evaluated = []
    for (a, j, h) in seeds:
        _check(deadline, where)
        qi, tj = comp[(a, j)]
        s0, Ts = cand.superpose(Q.ca[a][qi], T.ca[j][tj], frag=True, n_iter=SEED_ITER, max_starts=SEED_STARTS)
        if Ts is None:
            continue
        evaluated.append((a, j))
        nb = cand.nb.get(a)
        if nb is None:
            nb = cand.nb[a] = nearest_chains(Q, a)
        R, t = _rt(Ts)
        cand.evals[0] = 0
        pre = cand.lib.d1x_prescore(C.byref(cand.c), R.ctypes.data_as(_DP), t.ctypes.data_as(_DP), float(s0),
                                    nb.ctypes.data_as(_IP), len(nb), cand.scratch.ctypes.data_as(_DP),
                                    cand.flag.ctypes.data_as(_U8), cand.evals.ctypes.data_as(_IP))
        trace_pre.append((float(s0), pre))
        scored.append((pre, a, j, h, Ts))
    scored.sort(key=lambda x: -round(float(x[0]), 6))
    mult = sum(1 for x in scored if x[0] >= _TIE_FRAC * scored[0][0]) if scored else 0
    best = (-1.0, None, None, None, RULE)
    n_ext = 0
    early_exit = False
    for (pre, a, j, h, Ts) in scored[:int(S_FULL)]:
        _check(deadline, where)
        n_ext += 1
        r = _extend_seed(cand, Ts, deadline, where)
        trace_ext.append((Ts, None if r is None else (r[0], r[1], tuple(r[2]))))
        if r is None:
            continue
        s, Tr, acc, rule_k = r[0], r[1], r[2], RULE
        if s > best[0] + TIE_TOL * max(1.0, abs(best[0])):
            best = (s, Tr, acc, (a, j, h), rule_k)
        if best[0] >= EARLY * ub:
            early_exit = True
            break
    return dict(s=best[0], T=best[1], acc=best[2], seed=best[3], rule=best[4], anchors=anchors,
                evaluated=evaluated, n_seeds=len(seeds), n_scored=len(scored), n_extended=n_ext,
                early_exit=early_exit, seed_ties=mult)


def _validate(pairs: Sequence[Tuple[int, int]], comp: Comp) -> None:
    """The mapping is one-to-one and maps compatible chain pairs only."""
    qs = [i for i, _ in pairs]
    ts = [j for _, j in pairs]
    if len(set(qs)) != len(qs) or len(set(ts)) != len(ts):
        raise InternalError(f"chain mapping is not one-to-one: {list(pairs)}")
    bad = [p for p in pairs if p not in comp]
    if bad:
        raise InternalError(f"chain mapping has pairs without correspondences: {bad}")


# =====================================================================================================================
# the mapper
# =====================================================================================================================
def map_chains(qside: MapperSide, tside: MapperSide, corr, deadline: Optional["Deadline"], where: Optional["Where"],
               *, library: Optional[native.Library] = None,
               trace: Optional[Callable[[str, Any], None]] = None) -> MapperResult:
    """The chain mapping of one pair from the cell's correspondences ``corr`` (``(i, j) -> int [n, 2]`` of query and
    target CA indices, or ``(i, j, int [n, 2])`` triples): d1_seed's ``d1_search`` (chain rule, d8 cut, segments off)
    with Stage B's C loops. ``deadline.check(where)`` runs after the compatibility filter, before each seed's
    superposition, before each extension and between the steps of an extension; ``where`` is not changed here.
    ``trace``, when given, receives ``("mapper", result)``."""
    lib = library or native.load()
    comp = _compat(qside, tside, corr)
    _check(deadline, where)
    cand = _Candidate(qside, tside, comp, lib)
    cov = _coverable(qside, comp)
    ub = float(sum(int(c.sum()) for c in cov))
    pre: List[Tuple[float, float]] = []
    ext: List[Any] = []
    res = _search(cand, qside.orbits, tside.orbits, ub, deadline, where, pre, ext)
    acc = res["acc"] or []
    pairs = sorted(((i, j) for (i, j, h, sel) in acc), key=lambda p: p[0])
    _validate(pairs, comp)
    T = res["T"]
    transform = None if T is None else (np.asarray(T[0], float), np.asarray(T[1], float))
    detail = D1Detail(
        s=res["s"], T=T, acc=None if res["acc"] is None else tuple(res["acc"]), seed=res["seed"], rule=res["rule"],
        anchors=tuple(res["anchors"]), evaluated=tuple(res["evaluated"]), n_seeds=res["n_seeds"],
        n_scored=res["n_scored"], n_extended=res["n_extended"], early_exit=res["early_exit"],
        seed_ties=res["seed_ties"], q_orbit=np.asarray(qside.orbits, dtype=np.int64),
        t_orbit=np.asarray(tside.orbits, dtype=np.int64), ub=ub, search_rule=RULE, d0q=float(cand.d0q),
        d8sq=cand.d8sq, comp=tuple((i, j, qi, tj) for (i, j), (qi, tj) in comp.items()), prescore=tuple(pre),
        extend_seed=tuple(ext))
    result = MapperResult(status="ok", pairs=tuple(pairs), transform=transform, detail=detail)
    if trace is not None:
        trace("mapper", result)
    return result
