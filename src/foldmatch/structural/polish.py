"""The assembly path's polish and final score: E1's correction level K3 with the bounded search, then E1's bounded
TM-score of the final residue pairs (research ``e1/polish.py``, ``run_level(level="K3", search="bounded",
policy="F2n", prune=True)``, as algorithm C calls it).

Per (query, target) pair, after the mapper (:func:`refine_and_score`):

1. Start: one whole-chain unit per mapped chain pair (i, j), in the mapper's order, holding **all** the pair's
   correspondence rows (none: an empty unit, still mapped) (:func:`start_units`).
2. K3 rounds, at most ``max(2, 5 - Lmin // 200)`` (``Lmin`` = the smaller assembly CA count): S = the TM-optimal
   superposition of the current residue pairs (d0(Lmin), normalised by Lmin; seeded with the given transform plus
   Kabsch on all pairs, :func:`foldmatch.structural.tmscore.bounded_search`); the se-DP of every mapped unit under S
   (``e1p_se_units``: NWDP_SE with d0(Lmin) + 0.8 and gap 0, pairs within d8(Lmin) kept, credit
   Σ 1/(1 + (d/d0(Lmin))^2), exact pruning by the chain bounds); then the completion: the se-DP of every admissible
   pair of a query chain and a target chain left free by the mapped units (both of >= 3 CAs), added greedily by
   credit > 0, ties ``(-credit, i, j)``. A round is adopted only when its summed credit exceeds the last adopted
   one's (first: 0) by more than 1e-12; fewer than :data:`MIN_PAIRS_S` current pairs: no S, stop.
3. The final score: the bounded TM-score of the last adopted round's pairs (US-align order) with the two assemblies'
   CA counts, seeded with the last adopted S (else the mapper's transform), then E0's min-pairs rule (fewer than 3
   pairs, or fewer than 3 within d8: 0).

Admissible = the chain pairs whose step-1 code (after the under-length override) is consistent or unrelated-orphan
(policy F2n). Chain pairs are kept-chain indices ``(i, j)`` throughout; residues are CA indices within a chain. Every
numeric step is the research code's, in its order (credit sums as Python float additions, stable sorts, the same
kernel calls); see E-engine.md §4.5 and §8 (R5-1 to R5-6).
"""
from __future__ import annotations

import ctypes as C
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from foldmatch.errors import InternalError
from foldmatch.structural import native, tmscore
from foldmatch.structural.failures import chain_label, pair_label
from foldmatch.structural.tmscore import BoundedTM, Transform

#: Step-1 chain-pair codes admissible in the completion (policy F2n: consistent, unrelated-orphan; TI:67-68 values).
CONSISTENT, ORPHAN = 0, 2
F2N = (CONSISTENT, ORPHAN)
#: Fewer current residue pairs than this: no superposition S, the rounds stop (PO:777).
MIN_PAIRS_S = 3
#: The first round is adopted only when its summed credit exceeds this (MMalign_iter's max_total_score start).
STOP_START = 0.0
#: A round whose summed credit is <= the last adopted total + this stops the rounds.
STOP_SLACK = 1e-12
#: Exact pruning of the se-DP: skip a unit when |S c_i - c_j| > rho_i + rho_j + d8 + this margin (A).
PRUNE = True
PRUNE_MARGIN = 1e-6
#: The se-DP's gap opening (NWDP_SE).
SE_GAP_OPEN = 0.0
#: Refinements per start of the bounded searches (S and the final score).
N_IT = 20
#: US-align gives chains under 3 residues TMave -1: never added by the completion.
MIN_CHAIN_CA = 3

_D = C.POINTER(C.c_double)
_I = C.POINTER(C.c_int)

Pair = Tuple[int, int]


@dataclass(frozen=True)
class Unit:
    """A chain pair ``(i, j)`` (kept-chain indices) on the rectangle ``[qa, qb) x [ta, tb)`` (always the whole chains
    here), with its residue pairs ``qi[k] <-> ti[k]`` (int64 CA indices within the chains, read-only) and the se
    credit of the round that made it (0.0 for a start unit)."""
    i: int
    j: int
    qa: int
    qb: int
    ta: int
    tb: int
    qi: np.ndarray
    ti: np.ndarray
    credit: float = 0.0

    def copy_with(self, qi, ti, credit: float = 0.0) -> "Unit":
        return Unit(self.i, self.j, self.qa, self.qb, self.ta, self.tb, _owned(qi), _owned(ti), float(credit))


@dataclass(frozen=True)
class IterateResult:
    """The K3 rounds: ``final`` units (mapped units then completion units, of the last adopted round; the start units
    if none was adopted), ``given`` (that round's S, else the mapper's transform), ``rounds`` run (an S computed),
    ``rounds_adopted``, ``credit_total`` (the last adopted round's summed credit; None when none was adopted, as the
    research meta), ``no_S`` (the start had fewer than :data:`MIN_PAIRS_S` pairs) and ``max_iter``."""
    final: Tuple[Unit, ...]
    given: Optional[Transform]
    rounds: int
    rounds_adopted: int
    credit_total: Optional[float]
    no_S: bool
    max_iter: int


@dataclass(frozen=True)
class PolishResult:
    """The polish's answer: ``given`` (the final scorer's seed), ``mapping`` (the final chain pairs, sorted, including
    units left without pairs), ``final_pairs`` ``(i, j, qi, ti)`` per final unit in unit order, ``q_global`` /
    ``t_global`` (int64 assembly CA indices in US-align order, the scorer's input), ``min_pairs_rule`` (the scores
    were zeroed by E0's rule), ``qtm`` / ``ttm`` (after the rule), ``n_pairs`` (pairs given to the scorer, research
    ``n_pairs``), ``n_map`` (``len(mapping)``, research ``n_map``), ``score`` (the scorer's
    :class:`~foldmatch.structural.tmscore.BoundedTM` after the rule, with the d8 mask) and ``t_score`` (seconds spent
    in the scorer call alone, the row's ``t_score``)."""
    given: Optional[Transform]
    mapping: Tuple[Pair, ...]
    final_pairs: Tuple[Tuple[int, int, np.ndarray, np.ndarray], ...]
    q_global: np.ndarray
    t_global: np.ndarray
    min_pairs_rule: bool
    qtm: float
    ttm: float
    n_pairs: int
    n_map: int
    score: BoundedTM
    t_score: float

    @property
    def n_chain_pairs(self) -> int:
        """Research ``n_map``: the final chain pairs, including mapped units left empty."""
        return self.n_map


def _owned(a) -> np.ndarray:
    a = np.asarray(a, np.int64)
    a.setflags(write=False)
    return a


def _f64(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def chain_bounds(ca_all: np.ndarray, offsets: np.ndarray, library: Optional[native.Library] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Per kept chain, the CA centroid ``cen`` float64 ``[max(n, 1), 3]`` and the largest CA distance from it ``rad``
    float64 ``[max(n, 1)]`` (``e1p_chain_bounds``; the se-DP's pruning bounds). One call per record (PO:252-260)."""
    lib = library or native.load()
    x = _f64(ca_all)
    n = len(offsets) - 1
    cen = np.zeros((max(n, 1), 3))
    rad = np.zeros(max(n, 1))
    o = np.ascontiguousarray(offsets, dtype=np.int32)
    rc = lib.e1p_chain_bounds(x.ctypes.data_as(_D), n, o.ctypes.data_as(_I), cen.ctypes.data_as(_D),
                              rad.ctypes.data_as(_D))
    if rc != 0:
        raise native.FmstructError(f"e1p_chain_bounds failed with status {rc}")
    cen.setflags(write=False)
    rad.setflags(write=False)
    return cen, rad


class _PolishCtx:
    """Per (query, target) constants (research ``Context``, K3 bounded only): CA counts, US-align's se/search
    parameters of ``Lmin``, the chain layouts and bounds."""

    def __init__(self, qrec, trec, library: native.Library):
        self.L_q, self.L_t = int(qrec.L), int(trec.L)
        if self.L_q <= 0 or self.L_t <= 0:
            raise InternalError(f"polish of an empty assembly: L_q={self.L_q}, L_t={self.L_t}")
        self.Lmin = min(self.L_q, self.L_t)
        _, d0_dp, _, d8 = tmscore.params_search(self.Lmin, self.Lmin, library=library)
        self.d0_dp = float(d0_dp)             # d0(Lmin) + 0.8 (0.168 + 0.8 when Lmin <= 19)
        self.d8 = float(d8)                   # 1.5 Lmin^0.3 + 3.5
        d0u, d0s_u = tmscore.params_final(self.Lmin, library=library)
        self.d0u = float(d0u)                 # the credit's d0 (parameter_set4final(Lmin))
        self.d0s_u = float(d0s_u)
        self.max_iter = max(2, 5 - self.Lmin // 200)      # USalign.cpp:1077-1079
        self.xq = _f64(qrec.ca_all)
        self.yt = _f64(trec.ca_all)
        self.q_off = np.asarray(qrec.offsets, dtype=np.int64)
        self.t_off = np.asarray(trec.offsets, dtype=np.int64)
        self.q_len = np.diff(self.q_off).astype(np.int64)
        self.t_len = np.diff(self.t_off).astype(np.int64)
        self.nq, self.nt = int(qrec.n_chains), int(trec.n_chains)
        self.qcen, self.qrad = (_f64(a) for a in qrec.bounds)
        self.tcen, self.trad = (_f64(a) for a in trec.bounds)
        self.qrec, self.trec = qrec, trec
        self.library = library


def _corr_map(corr) -> Dict[Pair, np.ndarray]:
    """The correspondences as ``{(i, j): rows}``: a mapping, or ``(i, j, rows)`` triples."""
    if isinstance(corr, Mapping):
        return {(int(k[0]), int(k[1])): v for k, v in corr.items()}
    return {(int(i), int(j)): a for i, j, a in corr}


def start_units(qrec, trec, corr, pairs: Sequence[Pair]) -> Tuple[Unit, ...]:
    """P0 of the mapper's answer (PO:353-364, no segments): per mapped chain pair, in ``pairs`` order, one whole-chain
    unit with **all** its correspondence rows ``corr[(i, j)]`` (int64; none: an empty unit, still mapped). Checked
    as research does (PO:312-333): residues inside the chains, one-to-one within a unit, chain mapping one-to-one;
    a failure is an :class:`~foldmatch.errors.InternalError`."""
    cm = _corr_map(corr)
    q_len = np.diff(np.asarray(qrec.offsets, np.int64))
    t_len = np.diff(np.asarray(trec.offsets, np.int64))
    units = []
    for i, j in pairs:
        i, j = int(i), int(j)
        if not (0 <= i < len(q_len) and 0 <= j < len(t_len)):
            raise InternalError(f"mapped chain pair {(i, j)} outside the assemblies ({len(q_len)} x {len(t_len)})")
        a = cm.get((i, j))
        a = np.zeros((0, 2), np.int64) if a is None else np.asarray(a, np.int64).reshape(-1, 2)
        units.append(Unit(i, j, 0, int(q_len[i]), 0, int(t_len[j]), _owned(a[:, 0].copy()), _owned(a[:, 1].copy())))
    _check_start(qrec, trec, units)
    return tuple(units)


def _check_start(qrec, trec, units: Sequence[Unit]) -> None:
    for u in units:
        if len(u.qi) != len(u.ti):
            raise InternalError("start unit: qi and ti differ in length")
        if len(u.qi):
            if u.qi.min() < u.qa or u.qi.max() >= u.qb or u.ti.min() < u.ta or u.ti.max() >= u.tb:
                raise InternalError(f"residue pairs of {_label(qrec, trec, [(u.i, u.j)])} outside the chains")
            if len(np.unique(u.qi)) != len(u.qi) or len(np.unique(u.ti)) != len(u.ti):
                raise InternalError(f"residue pairs of {_label(qrec, trec, [(u.i, u.j)])} are not one-to-one")
    qs = [u.i for u in units]
    ts = [u.j for u in units]
    if len(set(qs)) != len(qs) or len(set(ts)) != len(ts):
        raise InternalError(f"chain mapping is not one-to-one: {_label(qrec, trec, list(zip(qs, ts)))}")


def _label(qrec, trec, pairs: Sequence[Pair]) -> Optional[str]:
    """``failures.pair_label`` of chain pairs (query chains in first-appearance order), None for none."""
    groups: Dict[int, List[str]] = {}
    for i, j in pairs:
        groups.setdefault(i, []).append(chain_label(*trec.chain_keys[j]))
    if not groups:
        return None
    return pair_label([(chain_label(*qrec.chain_keys[i]), ts) for i, ts in groups.items()])


def _admissible(codes, nq: int, nt: int) -> Set[Pair]:
    """The chain pairs whose step-1 code (after the under-length override) is in :data:`F2N` (PO:936-939)."""
    m = np.asarray(codes)
    if m.size != nq * nt:
        raise InternalError(f"chain-pair codes hold {m.size} entries for {nq} x {nt} chains")
    m = m.reshape(nq, nt)
    return {(i, j) for i in range(nq) for j in range(nt) if int(m[i, j]) in F2N}


def _global_pairs(ctx: _PolishCtx, units: Sequence[Unit]) -> Tuple[np.ndarray, np.ndarray]:
    """The units' residue pairs as assembly CA indices in US-align order (PO:534-544): units by ``(i, j)``, within a
    unit by target index (stable); empty units skipped."""
    qg, tg = [], []
    for u in sorted(units, key=lambda u: (u.i, u.qa, u.j, u.ta)):
        if len(u.qi) == 0:
            continue
        o = np.argsort(u.ti, kind="stable")
        qg.append(ctx.q_off[u.i] + u.qi[o])
        tg.append(ctx.t_off[u.j] + u.ti[o])
    if not qg:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(qg).astype(np.int64), np.concatenate(tg).astype(np.int64)


def _superpose_S(ctx: _PolishCtx, X: np.ndarray, Y: np.ndarray, given: Optional[Transform]) -> Transform:
    """S(P): the TM-optimal superposition of all current pairs, d0(Lmin), normalised by Lmin (PO:552-564, bounded)."""
    _, R, t, _ = tmscore.bounded_search(X, Y, d0=ctx.d0u, d0_search=ctx.d0s_u, Lnorm=ctx.Lmin, score_d8=ctx.d8,
                                        score_sum_method=0, seeds=[given], add_kabsch=True, n_it=N_IT,
                                        library=ctx.library)
    return R, t


def _se_units(ctx: _PolishCtx, units: Sequence[Pair], S: Transform
              ) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """The se-DP of whole-chain units ``(i, j)`` under S in one kernel call (PO:581-619): per unit its residue pairs
    ``(qi, ti)`` (int64, within the chains, target-ascending) and the credits."""
    k = len(units)
    if k == 0:
        return [], np.zeros(0)
    arr = np.zeros((k, 6), dtype=np.int32)
    cap = 0
    for n, (i, j) in enumerate(units):
        ql, tl = int(ctx.q_len[i]), int(ctx.t_len[j])
        arr[n] = (ctx.q_off[i], ql, ctx.t_off[j], tl, i, j)
        cap += min(ql, tl)
    R, t = S
    u = _f64(np.asarray(R).reshape(9))
    tv = _f64(np.asarray(t).reshape(3))
    off = np.zeros(k + 1, dtype=np.int32)
    cap = max(cap, 1)
    oq = np.zeros(cap, dtype=np.int32)
    ot = np.zeros(cap, dtype=np.int32)
    cred = np.zeros(k)
    pruned = np.zeros(k, dtype=np.uint8)
    cells = C.c_longlong()
    rc = ctx.library.e1p_se_units(
        ctx.xq.ctypes.data_as(_D), len(ctx.xq), ctx.yt.ctypes.data_as(_D), len(ctx.yt), k, arr.ctypes.data_as(_I),
        ctx.qcen.ctypes.data_as(_D), ctx.qrad.ctypes.data_as(_D), ctx.nq, ctx.tcen.ctypes.data_as(_D),
        ctx.trad.ctypes.data_as(_D), ctx.nt, tv.ctypes.data_as(_D), u.ctypes.data_as(_D), ctx.d0_dp * ctx.d0_dp,
        float(SE_GAP_OPEN), ctx.d8, ctx.d0u, int(PRUNE), float(PRUNE_MARGIN), off.ctypes.data_as(_I), cap,
        oq.ctypes.data_as(_I), ot.ctypes.data_as(_I), cred.ctypes.data_as(_D),
        pruned.ctypes.data_as(C.POINTER(C.c_ubyte)), C.byref(cells))
    if rc != 0:
        raise native.FmstructError(f"e1p_se_units failed with status {rc}")
    out = []
    for n in range(k):
        a, b = int(off[n]), int(off[n + 1])
        out.append((oq[a:b].astype(np.int64), ot[a:b].astype(np.int64)))
    return out, cred


def _eligible(ctx: _PolishCtx, i: int, j: int) -> bool:
    """US-align gives chains under 3 residues TMave -1 (MMalign.h:1316-1347): never added."""
    return ctx.q_len[i] >= MIN_CHAIN_CA and ctx.t_len[j] >= MIN_CHAIN_CA


def _iterate_k3(ctx: _PolishCtx, start: Sequence[Unit], adm: Set[Pair], seed0: Optional[Transform], deadline,
                where) -> IterateResult:
    """K3's rounds (PO:763-805, PO:824-832; module docstring, step 2)."""
    mapped = [u.copy_with(u.qi, u.ti) for u in start]
    added: List[Unit] = []
    best_total = float(STOP_START)
    given = seed0
    rounds = adopted = 0
    no_S = False
    for _ in range(ctx.max_iter):
        cur = mapped + added
        qg, tg = _global_pairs(ctx, cur)
        if len(qg) < MIN_PAIRS_S:
            no_S = rounds == 0
            break
        where.chains = _label(ctx.qrec, ctx.trec, [(u.i, u.j) for u in cur])
        deadline.check(where)
        S = _superpose_S(ctx, ctx.xq[qg], ctx.yt[tg], given)
        rounds += 1
        total = 0.0
        new_added: List[Unit] = []
        where.chains = _label(ctx.qrec, ctx.trec, [(u.i, u.j) for u in mapped])
        deadline.check(where)
        res, cred = _se_units(ctx, [(u.i, u.j) for u in mapped], S)
        new_mapped = []
        for u, (qi, ti), c in zip(mapped, res, cred):
            new_mapped.append(u.copy_with(qi, ti, c))
            total += float(c)
        used_q = {u.i for u in mapped}
        used_t = {u.j for u in mapped}
        cand_units = [(i, j) for i in range(ctx.nq) if i not in used_q
                      for j in range(ctx.nt) if j not in used_t and (i, j) in adm and _eligible(ctx, i, j)]
        where.chains = _label(ctx.qrec, ctx.trec, cand_units)
        deadline.check(where)
        res, cred = _se_units(ctx, cand_units, S)
        cand = [(float(c), cu[0], cu[1], r) for cu, r, c in zip(cand_units, res, cred) if c > 0]
        cand.sort(key=lambda x: (-x[0], x[1], x[2]))
        for c, i, j, (qi, ti) in cand:
            if i in used_q or j in used_t:
                continue
            used_q.add(i)
            used_t.add(j)
            new_added.append(Unit(i, j, 0, int(ctx.q_len[i]), 0, int(ctx.t_len[j]), _owned(qi), _owned(ti), c))
            total += c
        if total <= best_total + STOP_SLACK:
            break
        best_total = total
        mapped, added = new_mapped, new_added
        given = S
        adopted += 1
    return IterateResult(final=tuple(mapped + added), given=given, rounds=rounds, rounds_adopted=adopted,
                         credit_total=None if adopted == 0 else best_total, no_S=no_S, max_iter=ctx.max_iter)


def _score_final(ctx: _PolishCtx, qg: np.ndarray, tg: np.ndarray, given: Optional[Transform]
                 ) -> Tuple[BoundedTM, bool, float]:
    """The final score (PO:669-681, bounded): E1's bounded TM-score of the pairs ``qg`` / ``tg`` (assembly CA
    indices) with the full CA counts, seeded with ``given`` (US convention, d8 mask), then E0's min-pairs rule.
    Returns ``(score after the rule, whether the rule zeroed it, seconds in the scorer call)``."""
    t0 = time.perf_counter()
    raw = tmscore.tm_score_bounded(ctx.xq[qg], ctx.yt[tg], ctx.L_q, ctx.L_t, seeds=[given], n_it=N_IT,
                                   return_mask=True, library=ctx.library)
    t_score = time.perf_counter() - t0
    rule = raw.n_pairs < tmscore.MIN_PAIRS_SCORE or raw.n_within_d8 < tmscore.MIN_PAIRS_SCORE
    return tmscore.apply_min_pairs_rule(raw, tmscore.MIN_PAIRS_SCORE), bool(rule), t_score


def _seed(transform) -> Optional[Transform]:
    if transform is None:
        return None
    R0, t0 = transform
    return _f64(np.asarray(R0).reshape(3, 3)), _f64(np.asarray(t0).reshape(3))


def refine_and_score(qrec, trec, corr, codes, mapping, deadline, where, *, library: Optional[native.Library] = None,
                     trace: Optional[Callable[[str, object], None]] = None) -> PolishResult:
    """K3 polish and the final score of one pair (module docstring).

    ``qrec`` / ``trec``: the two assembly records (``L``, ``n_chains``, ``chain_keys``, ``ca_all``, ``offsets``,
    ``bounds``); ``corr``: the correspondences (``{(i, j): int (n, 2)}`` or ``(i, j, rows)`` triples); ``codes``: the
    step-1 chain-pair codes after the under-length override (``[n_q, n_t]`` or flat row-major); ``mapping``: the
    mapper's answer (``pairs`` in query-chain order, ``transform`` or None). ``deadline.check(where)`` runs before each
    round's superposition and se-DP calls and before the final scorer; ``where`` names the stage (``"polish"``, then
    ``"final score"``) and the chain pairs being processed. ``trace(event, payload)`` receives ``"start"`` (the start
    units), ``"iterate"`` (:class:`IterateResult`) and ``"polish"`` (:class:`PolishResult`).

    Broken invariants (start pairs outside the admissible set or not one-to-one, codes of the wrong size) raise
    :class:`~foldmatch.errors.InternalError`; a kernel failure raises
    :class:`~foldmatch.structural.native.FmstructError`.
    """
    lib = library or native.load()
    where.stage = "polish"
    where.chains = None
    ctx = _PolishCtx(qrec, trec, lib)
    start = start_units(qrec, trec, corr, mapping.pairs)
    if trace is not None:
        trace("start", start)
    adm = _admissible(codes, ctx.nq, ctx.nt)
    bad = [(u.i, u.j) for u in start if (u.i, u.j) not in adm]
    if bad:
        raise InternalError(f"K3: start pairs outside the admissible set: {_label(qrec, trec, bad)}")
    it = _iterate_k3(ctx, start, adm, _seed(mapping.transform), deadline, where)
    if trace is not None:
        trace("iterate", it)
    final = it.final
    qg, tg = _global_pairs(ctx, final)
    qg.setflags(write=False)
    tg.setflags(write=False)
    pairs = tuple(dict.fromkeys((u.i, u.j) for u in sorted(final, key=lambda u: (u.i, u.j, u.qa, u.ta))))
    where.stage = "final score"
    where.chains = _label(qrec, trec, pairs)
    deadline.check(where)
    sc, rule, t_score = _score_final(ctx, qg, tg, it.given)
    res = PolishResult(given=it.given, mapping=pairs, final_pairs=tuple((u.i, u.j, u.qi, u.ti) for u in final),
                       q_global=qg, t_global=tg, min_pairs_rule=rule, qtm=float(sc.qtm), ttm=float(sc.ttm),
                       n_pairs=int(sc.n_pairs), n_map=len(pairs), score=sc, t_score=t_score)
    if trace is not None:
        trace("polish", res)
    return res
