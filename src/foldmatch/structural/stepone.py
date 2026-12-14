"""Step 1 of the assembly path: which chain pairs are related (research ``c_engine.step1``, E1b's tier rule C).

Per (query entity ``e``, target entity ``f``) — entities = distinct ``entity_seq_id`` in first-appearance order,
each represented by its chain with the most CA residues (research ``Rec.rep``) — in ``e``-outer, ``f``-inner order:

1. identical entity sequences: ``R = 1.0`` (counted ``n_ident``);
2. a representative under :data:`LMIN` CA residues: undetermined (``n_und``; unrelated-orphan after the tiers);
3. the gate: ``float(np.dot(q.vec[i], t.vec[j])) < kappa`` (L2-normalised float64 chain vectors; BLAS ddot) is not
   related (``n_gated``); NaN cosines pass; ``kappa=None`` skips the gate;
4. the rest: S8 code Smith-Waterman at setting s14, ONE kernel call per query representative over its target
   representatives (:func:`sw_many`, ``n_sw_tiers`` per pair), then, in ``e``/``f`` order, E1b's TMc (variant f,
   :func:`foldmatch.structural.tmscore.tmc_short`) of a hit with at least :data:`TMC_MIN_PAIRS` CA pairs (``n_tmc``).

Then E1's :func:`entity_tiers` (``related_min`` :data:`TAU`, ``tol`` :data:`TOL`), the undetermined entity pairs set
to ORPHAN, and :func:`chain_pair_codes`: one tier code per kept chain pair, query chains outer. Everything is
index-keyed (kept-chain indices ``i``, ``j``; CA-residue indices).

The query side is a :class:`PreparedQuery`: the query record and the kernel's query prep (and S6 table) of each kept
chain, made the first time :func:`sw_many` sends that chain to the kernel (after the constant-row guard), once per
scoring call (research ``Rec.qp``). A query prep failure (NaN or Inf encodings) is then a failure of the pair that reached it.

Records (query and target) are read through these attributes: ``n_chains``, ``chain_keys`` (``(name, copy)``),
``ent_seq``, ``chain_ent``, ``rep``, ``chain_len`` (CA counts), ``vec`` (float64, L2-normalised), ``ca`` (float64
``[n_ca, 3]`` per kept chain), ``ri`` (int64 row -> CA index per kept chain); query: ``q16`` (float16 ``[n_rows, 64]``
per kept chain); target: ``codes_all``, ``code_start``, ``code_len``.

numpy only at import (the fmsw module is imported inside the calls).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, MutableMapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from foldmatch.structural import tmscore
from foldmatch.structural.failures import chain_label, pair_label
from foldmatch.structural.outcome import Deadline, Where

#: Tier codes (E1 ``tiers``).
CONSISTENT, PARALOG, ORPHAN, PARTNERED = 0, 1, 2, 3
#: The tiers policy F2n admits (consistent, unrelated-orphan).
F2N = (CONSISTENT, ORPHAN)
#: TMc at least this is related (E1b tau* for variant f).
TAU = 0.35
#: Best-match tolerance of :func:`entity_tiers` in step 1 (E1b's rule; makes ``best == related``).
TOL = 1.0
#: A representative with fewer CA residues than this is undetermined.
LMIN = 30
#: TMc needs at least this many CA pairs from the code alignment.
TMC_MIN_PAIRS = 3
#: The counters step 1 sets (``StageCounts`` field names).
STEP1_COUNTS = ("n_ident", "n_und", "n_gated", "n_sw_tiers", "n_tmc", "n_related_ep")
#: SW statuses of one chain pair.
HIT, NO_HIT, FAILED = "hit", "no_hit", "failed"

Trace = Optional[Callable[[str, object], None]]


class SwHit(NamedTuple):
    """One chain pair's code alignment: ``status`` (``"hit"``, ``"no_hit"``, or ``"failed"`` when the kernel skipped
    the pair as too large); ``qi`` / ``ti`` int32 ``[n]``: the aligned CA-residue indices in path order, rows without
    a CA dropped (``None`` unless a hit); ``S``: the alignment score (NaN for a constant query chain or a skipped
    pair)."""
    status: str
    qi: Optional[np.ndarray]
    ti: Optional[np.ndarray]
    S: float


@dataclass(frozen=True)
class SwCall:
    """One :func:`sw_many` call (trace event ``"sw"``): ``setting`` (``"s14"`` step 1, ``"D"`` correspondences), the
    query chain ``i``, the target chains ``js`` and one :class:`SwHit` per target chain."""
    setting: str
    i: int
    js: Tuple[int, ...]
    results: Tuple[SwHit, ...]


@dataclass(frozen=True)
class StepOne:
    """Step 1's result (trace event ``"step1"``), entity matrices ``[nE_q, nE_t]``: ``R`` float64 (TMc, 1.0 for
    identical sequences, ``-inf`` not computed), ``identical``, ``tier_pre`` int8 (:func:`entity_tiers` before the
    undetermined override), ``best``, ``related``, ``und`` (undetermined), ``gate_cos`` float64 (the gate's cosine,
    NaN when not computed); ``codes`` int8 ``[n_q * n_t]``: one tier code per kept chain pair, query chains outer,
    AFTER the undetermined override; ``counts``: ``n_ident``, ``n_und``, ``n_gated``, ``n_sw_tiers``, ``n_tmc``,
    ``n_related_ep`` of this pair. Arrays are read-only."""
    R: np.ndarray
    identical: np.ndarray
    tier_pre: np.ndarray
    best: np.ndarray
    related: np.ndarray
    codes: np.ndarray
    und: np.ndarray
    gate_cos: np.ndarray
    counts: Dict[str, int]

    def code(self, i: int, j: int, n_t: int) -> int:
        """The tier code of chain pair ``(i, j)`` (``n_t`` kept target chains)."""
        return int(self.codes[i * n_t + j])


class PreparedQuery:
    """The query of one scoring call: its record and the fmsw query prep of each kept chain, computed the first time
    :meth:`qp` is called for it and kept for the call (research ``Rec.qp``), and the chain's S6 table
    (:func:`foldmatch.search.swkern.query_table`), built the first time :meth:`table` is called for it and kept next
    to its prep."""

    def __init__(self, record, kernel):
        self.record = record
        self.kernel = kernel
        self._qp: List[Optional[np.ndarray]] = [None] * int(record.n_chains)
        self._table: List[Optional[object]] = [None] * int(record.n_chains)

    def qp(self, i: int) -> np.ndarray:
        if self._qp[i] is None:
            from foldmatch.search import swkern
            self._qp[i] = swkern.query_prep(self.record.q16[i], self.kernel)
        return self._qp[i]

    def table(self, i: int):
        """The S6 table of chain ``i``'s :meth:`qp` (a :class:`foldmatch.search.swkern.QueryTable`)."""
        if self._table[i] is None:
            from foldmatch.search import swkern
            self._table[i] = swkern.query_table(self.qp(i), self.kernel)
        return self._table[i]


def _frozen(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def _count(counts: MutableMapping[str, int], key: str, n: int = 1) -> None:
    counts[key] = counts.get(key, 0) + n


def _hits_from(result, k: int, ri_q: np.ndarray, ri_t: np.ndarray) -> SwHit:
    """Candidate ``k`` of a kernel :class:`~foldmatch.search.swkern.AlignResult` as a :class:`SwHit`: skipped ->
    ``failed``; the path's matched rows re-indexed to CA residues through ``ri_q`` / ``ri_t`` (rows without a CA
    dropped, DV2); nothing left -> ``no_hit``."""
    if result.skipped[k]:
        return SwHit(FAILED, None, None, float("nan"))
    S = float(result.scores[k])
    path = np.asarray(result.path_of(k)).reshape(-1, 2)
    m = (path[:, 0] >= 0) & (path[:, 1] >= 0)
    pr = path[m]
    if not len(pr):
        return SwHit(NO_HIT, None, None, S)
    qi, ti = ri_q[pr[:, 0]], ri_t[pr[:, 1]]
    keep = (qi >= 0) & (ti >= 0)
    if not keep.any():
        return SwHit(NO_HIT, None, None, S)
    return SwHit(HIT, _frozen(qi[keep].astype(np.int32)), _frozen(ti[keep].astype(np.int32)), S)


def sw_many(pq: PreparedQuery, i: int, target, js: Sequence[int], params, *, kernel) -> List[SwHit]:
    """S8 code SW of query chain ``i`` against target chains ``js`` in ONE kernel call (research ``sw_many``): one
    :class:`SwHit` per ``js`` entry, in order. A query chain of fewer than 2 rows, or whose float16 rows are all
    bitwise equal, gives ``no_hit`` with NaN scores, without a kernel call (and without its query prep)."""
    from foldmatch.search import swkern
    js = list(js)
    if not js:
        return []
    q16 = np.ascontiguousarray(pq.record.q16[i])
    if len(q16) < 2 or np.all(q16.view(np.uint16) == q16.view(np.uint16)[0]):
        return [SwHit(NO_HIT, None, None, float("nan"))] * len(js)
    jj = np.asarray(js, np.int64)
    tab = pq.table(i)
    r2 = swkern.align(tab.qp, target.codes_all, target.code_start[jj], params, lengths=target.code_len[jj],
                      table=tab, kernel=kernel)
    ri_q = pq.record.ri[i]
    return [_hits_from(r2, k, ri_q, target.ri[j]) for k, j in enumerate(js)]


def sw_batch(pq: PreparedQuery, i: int, target, js: Sequence[int], params, setting: str,
             counts: MutableMapping[str, int], deadline: Deadline, where: Where, *, kernel,
             trace: Trace = None) -> List[SwHit]:
    """:func:`sw_many` as the stages run it: ``where.chains`` set to the batch's chain pairs and the deadline checked
    first, kernel-skipped pairs counted (``n_sw_skipped``) and the ``"sw"`` trace event."""
    qk, tk = pq.record.chain_keys, target.chain_keys
    where.chains = pair_label([(chain_label(*qk[i]), [chain_label(*tk[j]) for j in js])])
    deadline.check(where)
    hits = sw_many(pq, i, target, js, params, kernel=kernel)
    skipped = sum(1 for h in hits if h.status == FAILED)
    if skipped:
        _count(counts, "n_sw_skipped", skipped)
    if trace is not None:
        trace("sw", SwCall(setting=setting, i=int(i), js=tuple(int(j) for j in js), results=tuple(hits)))
    return hits


def entity_tiers(R: np.ndarray, related_min: float = TAU, tol: float = TOL,
                 identical: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """E1's tiers (research ``tiers.entity_tiers``, verbatim) for every (query entity, target entity): ``(tier code
    int8, best, related = R >= related_min)``; ``identical`` entity pairs count as best."""
    R = np.asarray(R, dtype=np.float64)
    related = R >= related_min
    has = related.any(axis=1) if R.shape[1] else np.zeros(R.shape[0], dtype=bool)
    if R.shape[1]:
        mx = np.where(related, R, -np.inf).max(axis=1)
    else:
        mx = np.full(R.shape[0], -np.inf)
    best = related & (R >= (mx - tol)[:, None])
    if identical is not None and identical.size:
        best = best | identical
    tier = np.where(best, CONSISTENT, np.where(related, PARALOG, np.where(has[:, None], PARTNERED, ORPHAN)))
    return tier.astype(np.int8), best, related


def chain_pair_codes(ent_tier: np.ndarray, q_chain_ent: np.ndarray, t_chain_ent: np.ndarray) -> np.ndarray:
    """One tier code per chain pair, query chains outer, target chains inner (row-major Q x T; research
    ``tiers.chain_pair_codes``)."""
    if len(q_chain_ent) == 0 or len(t_chain_ent) == 0:
        return np.zeros(0, dtype=np.int8)
    return ent_tier[np.ix_(np.asarray(q_chain_ent), np.asarray(t_chain_ent))].reshape(-1).astype(np.int8)


def _tmc(qca: np.ndarray, tca: np.ndarray, qi: np.ndarray, ti: np.ndarray, library) -> float:
    X = np.ascontiguousarray(qca[qi], np.float64)
    Y = np.ascontiguousarray(tca[ti], np.float64)
    return tmscore.tmc_short(X, Y, len(qca), len(tca), tmscore.TMC_STEPS, 0, library=library)


def step_one(pq: PreparedQuery, target, counts: MutableMapping[str, int], deadline: Deadline, where: Where, *,
             params_s14, kappa: Optional[float], kernel, library, trace: Trace = None) -> StepOne:
    """Step 1 of one pair (module docstring). ``counts`` (keys: the ``StageCounts`` field names) is incremented in
    place; ``params_s14``: the fmsw ``DPParams`` of setting s14; ``kappa``: the gate (``None``: no gate). Emits the
    ``"sw"`` events of its kernel calls and ``"step1"``. The counters are incremented as research's (live), so a pair
    that fails or times out keeps those accumulated so far; ``StepOne.counts`` reads them from ``counts`` at the end
    (the pair's accumulator, fresh per pair)."""
    q = pq.record
    for k in STEP1_COUNTS + ("n_sw_skipped",):
        counts.setdefault(k, 0)
    nq, nt = len(q.ent_seq), len(target.ent_seq)
    Rm = np.full((nq, nt), -np.inf)
    ident = np.zeros((nq, nt), bool)
    und = np.zeros((nq, nt), bool)
    gate_cos = np.full((nq, nt), np.nan)
    todo: Dict[int, List[Tuple[int, int, int]]] = {}
    for e in range(nq):
        for f in range(nt):
            if q.ent_seq[e] == target.ent_seq[f]:
                ident[e, f] = True
                Rm[e, f] = 1.0
                _count(counts, "n_ident")
                continue
            i, j = q.rep[e], target.rep[f]
            if q.chain_len[i] < LMIN or target.chain_len[j] < LMIN:
                und[e, f] = True
                _count(counts, "n_und")
                continue
            if kappa is not None:
                cos = float(np.dot(q.vec[i], target.vec[j]))
                gate_cos[e, f] = cos
                if cos < kappa:
                    _count(counts, "n_gated")
                    continue
            todo.setdefault(i, []).append((e, f, j))
    res = {}
    for i, lst in todo.items():
        hits = sw_batch(pq, i, target, [x[2] for x in lst], params_s14, "s14", counts, deadline, where,
                        kernel=kernel, trace=trace)
        for (e, f, j), r_ in zip(lst, hits):
            res[(e, f)] = (i, j, r_)
            _count(counts, "n_sw_tiers")
    for e in range(nq):
        for f in range(nt):
            if (e, f) not in res:
                continue
            i, j, (s, qi, ti, _S) = res[(e, f)]
            if s != HIT or len(qi) < TMC_MIN_PAIRS:
                continue
            where.chains = pair_label([(chain_label(*q.chain_keys[i]), [chain_label(*target.chain_keys[j])])])
            deadline.check(where)
            Rm[e, f] = _tmc(q.ca[i], target.ca[j], qi, ti, library)
            _count(counts, "n_tmc")
    tier_pre, best, related = entity_tiers(Rm, related_min=TAU, tol=TOL, identical=ident)
    tier = tier_pre.copy()
    tier[und] = ORPHAN
    counts["n_related_ep"] = int(related.sum())
    codes = chain_pair_codes(tier.astype(np.int8), q.chain_ent, target.chain_ent)
    c = {k: int(counts.get(k, 0)) for k in STEP1_COUNTS}
    out = StepOne(R=_frozen(Rm), identical=_frozen(ident), tier_pre=_frozen(tier_pre), best=_frozen(best),
                  related=_frozen(related), codes=_frozen(codes), und=_frozen(und), gate_cos=_frozen(gate_cos),
                  counts=c)
    if trace is not None:
        trace("step1", out)
    return out
