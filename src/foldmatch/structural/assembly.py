"""The assembly path of the structural Stage 2: research "algorithm C" (``assembly/allvsall/code_e``), pair by pair.

Per (query assembly, target assembly), as research's ``c_engine.align_pair`` runs it:

1. step 1 (:func:`foldmatch.structural.stepone.step_one`): which entity pairs are related (identical sequences, the
   chain-vector gate ``kappa``, S8 code Smith-Waterman at setting s14, E1b's TMc), E1's tiers, one tier code per kept
   chain pair;
2. the correspondences (:func:`foldmatch.structural.cells.correspondences`): the mapper input (MI-rel, F2n) and, per
   input chain pair, the identity map of identical sequences or the S8 code alignment at setting D; no chain pair
   with a correspondence: status ``empty``;
3. the chain mapping (:func:`foldmatch.structural.mapper.map_chains`): d1_seed's chain rule with Stage B's C loops,
   on each record's Stage A (:class:`foldmatch.structural.mapper.MapperSide`, built with the record);
4. the polish and final score (:func:`foldmatch.structural.polish.refine_and_score`): E1's level K3 with the bounded
   search, then the bounded TM-score of the final residue pairs with E0's min-pairs rule. ``qtm`` / ``ttm`` are
   normalised by the query's and the target's CA counts (``L``, kept chains); ``tm = max(qtm, ttm)``.

A record (:class:`AssemblyRecord`) keeps the chains with at least one CA residue, in order (research ``Rec``); a
record without any is allowed (its pairs are ``empty``). Statuses: ``ok``, ``empty``, ``timeout`` (the pair ran past
its time limit, :func:`foldmatch.structural.outcome.pair_time_limit`: 600 s up to 24 kept chains on both sides,
else 3,600 s, or ``time_limit``), ``error`` (a failure inside the pair under ``on_error="warn"``). Every non-ok row
scores 0. ``on_error="raise"`` (the default) raises :class:`~foldmatch.errors.PairScoringError` naming the pair, the
stage and the chains instead; KeyboardInterrupt and SystemExit always propagate. One WARNING is logged per failed or
timed-out pair; the run summary is the caller's (``rerank_assemblies``), not these functions'.

Scoring runs with BLAS at one thread (``code_alignment._in_process_regime``, entered by :func:`score_assemblies`,
:func:`align_assemblies` and the record constructor): the limit is process-wide, so other threads of the process run
BLAS at one thread while a scoring call or a record build is active. Builders of many records should enter that
regime once around their loop (and leave it before forking).

The pairs run in C (:mod:`foldmatch.structural.assembly_kernel`): one call per pair does all of the above, bit for bit.
The Python stages named above are the reference it is compared with, and they score the pairs it leaves to them: a pair
that fails, so that its error is theirs. With ``num_workers`` (:func:`score_assemblies`, :func:`score_stored`) a
query's targets are scored on threads of this process, the largest first: the C calls run without Python's global
lock. A pair's values depend only on the pair, so they are the same for any number of threads.

numpy only at import (SciPy is imported by Stage A, the kernels when first used).
"""
from __future__ import annotations

import math
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from foldmatch.structural import assembly_kernel, cells, mapper, native, polish, stepone
from foldmatch.structural.failures import chain_label, check_on_error, logger, pair_failed, pair_label
from foldmatch.structural.outcome import Deadline, PairTimeout, Where, check_time_limit, pair_time_limit
from foldmatch.structural.records import NO_INS_CODE, ChainGeometry, ChainRecord
from foldmatch.structural.tmscore import Transform

#: The most threads ``num_workers=None`` uses: a query's 500 candidates took 0.17 s at the median on 16 threads
#: against 0.25 s on 8 (AMD EPYC 7763 cores).
MAX_DEFAULT_WORKERS = 16

#: A chain of an assembly: ``(name, copy)`` (copy = biotite ``sym_id``, 0 when absent).
ChainKey = Tuple[str, int]
#: A residue of an assembly in alignments: ``(chain name, copy, residue number, insertion code; "" = none)``.
AssemblyResidueKey = Tuple[str, int, int, str]
#: The chain-vector gate of step 1: an entity pair whose representatives' cosine is below it is not related.
KAPPA = 0.25
#: Query encoding width (fmsw).
Q16_DIM = 64

Trace = Optional[Callable[[str, object], None]]


# =====================================================================================================================
# records
# =====================================================================================================================
@dataclass(frozen=True)
class AssemblyChain:
    """One protein chain of an assembly as the engine takes it (every chain; the record drops those without a CA).

    ``entity``: the chain's entity (groups the copies of a molecule: ``label_entity_id`` for mmCIF and BinaryCIF,
    ``entity_seq_id`` for PDB input); ``entity_seq_id``: ``"s"`` + sha1 of the entity's sequence (identical
    sequences); ``vector``: the chain vector, float32 ``[d]`` as the aggregator gave it (the record normalises it in
    float64; ``None`` only for scoring with ``kappa=None``); ``row_ca`` int ``[n_rows]``: each row's index among the
    residues with a CA (``-1`` none); ``ca`` ``[n_ca, 3]``; ``res_id`` int32 ``[n_rows]`` (``label_seq_id`` for
    mmCIF; read only for rows with a CA); ``ins_code``: one character per row (``" "`` = none); ``codes`` uint8
    ``[n_rows, code_bytes]`` (target role) and ``q16`` float16 ``[n_rows, 64]`` (query role)."""
    name: str
    copy: int
    entity: str
    entity_seq_id: str
    vector: Optional[np.ndarray]
    row_ca: np.ndarray
    ca: np.ndarray
    res_id: np.ndarray
    ins_code: str
    codes: Optional[np.ndarray] = None
    q16: Optional[np.ndarray] = None

    @classmethod
    def from_record(cls, rec: ChainRecord, *, q16=None) -> "AssemblyChain":
        """A chain of an assembly structure store (its ``entity``, ``entity_seq_id``, ``copy`` and ``vector``), with
        its stored codes and, for a query, ``q16``."""
        if rec.entity is None or rec.entity_seq_id is None:
            raise ValueError(f"chain {chain_label(rec.name, int(rec.copy))}: not an assembly structure record "
                             f"(no entity or entity_seq_id)")
        return cls(name=str(rec.name), copy=int(rec.copy), entity=str(rec.entity),
                   entity_seq_id=str(rec.entity_seq_id), vector=rec.vector, row_ca=rec.row_ca, ca=rec.ca,
                   res_id=rec.res_id, ins_code=rec.ins_code, codes=rec.codes, q16=q16)

    @classmethod
    def from_geometry(cls, geometry: ChainGeometry, *, copy: int, entity: str, entity_seq_id: str, vector,
                      q16=None, codes=None) -> "AssemblyChain":
        """A chain from its parse (:class:`~foldmatch.structural.records.ChainGeometry`): the rows with a finite CA
        get the CA indices in order, as the build's records do."""
        ca = np.asarray(geometry.ca)
        has = np.isfinite(ca).all(axis=1)
        row_ca = np.full(len(geometry), -1, dtype=np.int64)
        row_ca[has] = np.arange(int(has.sum()))
        return cls(name=str(geometry.name), copy=int(copy), entity=str(entity), entity_seq_id=str(entity_seq_id),
                   vector=vector, row_ca=row_ca, ca=np.ascontiguousarray(ca[has]),
                   res_id=np.asarray(geometry.res_id, dtype=np.int32),
                   ins_code="".join(str(c) for c in np.asarray(geometry.ins_code).tolist()), codes=codes, q16=q16)


def _ro(a: np.ndarray) -> np.ndarray:
    """A read-only view of ``a`` (the caller's array keeps its flags)."""
    v = a.view()
    v.setflags(write=False)
    return v


class AssemblyRecord:
    """One assembly as both roles of the engine read it (research ``Rec`` + d1_seed's Stage A + the polish's chain
    bounds). Immutable after construction.

    Kept chains = the chains with at least one CA residue, in the order given (``chain_keys``, ``n_chains``); ``L``
    their CA count (the TM-score normaliser). Per kept chain: ``ca`` float64 ``[n_i, 3]``, ``label_seq_id`` int32 (the
    residue numbers of the CA residues), ``ca_ins_code`` (their insertion codes), ``ri`` int64 (row -> CA index),
    ``vec`` (the chain vector as float64, L2-normalised; ``None`` without a vector), ``eid`` (``entity_seq_id``),
    ``entity``, ``codes`` / ``q16`` (``None`` where absent). Entities (distinct ``entity_seq_id``, first appearance):
    ``ent_seq``, ``chain_ent``, ``rep`` (each entity's chain with the most CA residues, the first on ties);
    ``chain_len`` int64 = the CA counts. ``ca_all`` / ``offsets``: all CAs concatenated; ``codes_all`` /
    ``code_start`` / ``code_len``: all codes concatenated (``codes_all`` ``None`` when a kept chain has none);
    ``side``: Stage A (:class:`~foldmatch.structural.mapper.MapperSide`); ``bounds``: the polish's chain centroids
    and radii.

    Malformed chains (row and CA counts that disagree, codes or q16 of other row counts, q16 not float16
    ``[n_rows, 64]``, a non-finite CA, a repeated ``(name, copy)``) are a ``ValueError``. Query encodings are not
    checked for finiteness here (a query prep failure is a failure of the pair that reaches it).

    The whole construction (the vector normalisation and Stage A) runs with BLAS at one thread
    (``code_alignment._in_process_regime``), as research's whole process did (CE:22-24); bulk builders should enter
    that regime once around their loop."""

    def __init__(self, id: str, chains: Sequence[AssemblyChain], *, library: Optional[native.Library] = None):
        from foldmatch.search import code_alignment
        with code_alignment._in_process_regime():
            self._build(id, chains, library)

    def _build(self, id: str, chains: Sequence[AssemblyChain], library: Optional[native.Library]) -> None:
        self.id = str(id)
        chains = tuple(chains)
        seen = set()
        kept = []
        for c in chains:
            key = (str(c.name), int(c.copy))
            if key in seen:
                raise ValueError(f"{self.id}: chain {chain_label(*key)} appears twice")
            seen.add(key)
            if _check_chain(self.id, c):
                kept.append(c)
        self.chains: Tuple[AssemblyChain, ...] = tuple(kept)
        self.n_chains = len(kept)
        self.chain_keys: Tuple[ChainKey, ...] = tuple((str(c.name), int(c.copy)) for c in kept)
        self.entity: Tuple[str, ...] = tuple(str(c.entity) for c in kept)
        self.eid: Tuple[str, ...] = tuple(str(c.entity_seq_id) for c in kept)
        ca, lsi, ins, ri, vec, codes, q16 = [], [], [], [], [], [], []
        for c in kept:
            r = np.asarray(c.row_ca, dtype=np.int64)
            has = r >= 0
            ca.append(_ro(np.ascontiguousarray(c.ca, dtype=np.float64).reshape(-1, 3)))
            lsi.append(_ro(np.ascontiguousarray(np.asarray(c.res_id)[has], dtype=np.int32)))
            ins.append("".join(ch for ch, h in zip(c.ins_code, has.tolist()) if h))
            ri.append(_ro(r))
            if c.vector is None:
                vec.append(None)
            else:
                v = np.ascontiguousarray(c.vector, dtype=np.float64)
                vec.append(_ro(v / np.linalg.norm(v)))
            codes.append(None if c.codes is None else _ro(np.ascontiguousarray(c.codes)))
            q16.append(None if c.q16 is None else _ro(np.ascontiguousarray(c.q16)))
        self.ca: Tuple[np.ndarray, ...] = tuple(ca)
        self.label_seq_id: Tuple[np.ndarray, ...] = tuple(lsi)
        self.ca_ins_code: Tuple[str, ...] = tuple(ins)
        self.ri: Tuple[np.ndarray, ...] = tuple(ri)
        self.vec: Tuple[Optional[np.ndarray], ...] = tuple(vec)
        self.codes: Tuple[Optional[np.ndarray], ...] = tuple(codes)
        self.q16: Tuple[Optional[np.ndarray], ...] = tuple(q16)
        # entities in first-appearance order, representatives (CE:390-398)
        order: Dict[str, int] = {}
        for s in self.eid:
            order.setdefault(s, len(order))
        self.ent_seq: Tuple[str, ...] = tuple(order)
        self.chain_ent = _ro(np.array([order[s] for s in self.eid], np.int64))
        lens = np.array([len(x) for x in self.ca], np.int64)
        self.chain_len = _ro(lens)
        self.rep: Tuple[int, ...] = tuple(
            min(np.flatnonzero(self.chain_ent == e).tolist(), key=lambda i: (-int(lens[i]), i))
            for e in range(len(order)))
        self.L = int(lens.sum())
        self.offsets = _ro(np.cumsum([0] + [len(x) for x in self.ca]).astype(np.int64))
        self.ca_all = _ro(np.ascontiguousarray(np.concatenate(self.ca, axis=0)) if self.ca else np.zeros((0, 3)))
        # all codes in one array (one SW call per query chain, CE:401-403)
        if all(x is not None for x in codes):
            if codes:
                self.codes_all = _ro(np.ascontiguousarray(np.concatenate(codes)))
            else:
                width = next((np.asarray(c.codes).shape[1] for c in chains if c.codes is not None), 0)
                self.codes_all = _ro(np.zeros((0, width), np.uint8))
        else:
            self.codes_all = None
        self.code_start = _ro(np.concatenate([[0], np.cumsum([len(r) for r in ri])])[:-1].astype(np.int64))
        self.code_len = _ro(np.array([len(r) for r in ri], np.int64))
        self.side = mapper.MapperSide.build(self.ca, self.label_seq_id, self.entity, lens.tolist(), self.L)
        self.bounds = polish.chain_bounds(self.ca_all, self.offsets, library)

    @classmethod
    def from_records(cls, id: str, records: Sequence[ChainRecord], *, q16=None,
                     library: Optional[native.Library] = None) -> "AssemblyRecord":
        """An entry of an assembly structure store (``store.get(ids)[id]``, chains in order); ``q16``: one query
        encoding array per record, for a query."""
        records = list(records)
        if q16 is not None and len(q16) != len(records):
            raise ValueError(f"{id}: {len(q16)} query encoding arrays for {len(records)} chains")
        return cls(id, [AssemblyChain.from_record(r, q16=None if q16 is None else q16[k])
                        for k, r in enumerate(records)], library=library)

    def __repr__(self) -> str:
        return f"AssemblyRecord({self.id!r}, n_chains={self.n_chains}, L={self.L})"


def _check_chain(id: str, c: AssemblyChain) -> bool:
    """Refuse a malformed chain (``ValueError``); whether it is kept (has a CA residue)."""
    where = f"{id}: chain {chain_label(str(c.name), int(c.copy))}"
    r = np.asarray(c.row_ca)
    if r.ndim != 1 or not np.issubdtype(r.dtype, np.integer):
        raise ValueError(f"{where}: row_ca must be a 1-D integer array, got {r.dtype} {r.shape}")
    n_rows = len(r)
    has = r >= 0
    n_ca = int(has.sum())
    if np.any(r < -1) or not np.array_equal(r[has], np.arange(n_ca)):
        raise ValueError(f"{where}: row_ca must number the rows with a CA 0, 1, ... in order (-1 for none)")
    ca = np.asarray(c.ca)
    if ca.ndim != 2 or ca.shape != (n_ca, 3):
        raise ValueError(f"{where}: {ca.shape} CA coordinates for {n_ca} rows with a CA")
    if not np.all(np.isfinite(ca)):
        raise ValueError(f"{where}: non-finite CA coordinates")
    if np.asarray(c.res_id).shape != (n_rows,):
        raise ValueError(f"{where}: {np.asarray(c.res_id).shape} residue numbers for {n_rows} rows")
    if len(c.ins_code) != n_rows:
        raise ValueError(f"{where}: {len(c.ins_code)} insertion codes for {n_rows} rows")
    if c.codes is not None:
        k = np.asarray(c.codes)
        if k.dtype != np.uint8 or k.ndim != 2 or len(k) != n_rows:
            raise ValueError(f"{where}: target codes {k.dtype} {k.shape} for {n_rows} rows (expected uint8 "
                             f"[{n_rows}, code_bytes])")
    if c.q16 is not None:
        q = np.asarray(c.q16)
        if q.dtype != np.float16 or q.shape != (n_rows, Q16_DIM):
            raise ValueError(f"{where}: query encodings {q.dtype} {q.shape} for {n_rows} rows (expected float16 "
                             f"[{n_rows}, {Q16_DIM}])")
    if c.vector is not None and np.asarray(c.vector).ndim != 1:
        raise ValueError(f"{where}: the chain vector must be 1-D, got {np.asarray(c.vector).shape}")
    return n_ca > 0


# =====================================================================================================================
# results
# =====================================================================================================================
@dataclass(frozen=True)
class StageCounts:
    """Research's row counters (``c_engine.align_pair``): step 1 (``n_ident`` identical entity pairs, ``n_und``
    undetermined (a representative under 30 CAs), ``n_gated`` below the gate, ``n_sw_tiers`` code alignments,
    ``n_tmc`` TMc calls, ``n_related_ep`` related entity pairs), ``n_sw_corr`` code alignments of the correspondences,
    and ``n_sw_skipped`` chain pairs the SW kernel skipped as too large (both settings; not a research field)."""
    n_ident: int = 0
    n_und: int = 0
    n_gated: int = 0
    n_sw_tiers: int = 0
    n_tmc: int = 0
    n_related_ep: int = 0
    n_sw_corr: int = 0
    n_sw_skipped: int = 0


_COUNT_FIELDS = tuple(StageCounts.__dataclass_fields__)


@dataclass(frozen=True)
class StageTimes:
    """Research's row timers, in seconds (``perf_counter``; ``cpu_total``: the CPU time of the thread that scored the
    pair, ``thread_time``): step 1, the correspondences, the mapper, the polish (without the final scorer), the final
    scorer, the whole pair."""
    t_step1: float = 0.0
    t_corr: float = 0.0
    t_map: float = 0.0
    t_refine: float = 0.0
    t_score: float = 0.0
    t_total: float = 0.0
    cpu_total: float = 0.0


@dataclass(frozen=True)
class AssemblyPairScore:
    """One (query, target) row: ``status`` (``ok``, ``empty``, ``timeout``, ``error``); ``qtm`` / ``ttm`` (0.0 unless
    ok); ``n_aligned`` (residue pairs given to the final scorer), ``n_chain_pairs`` (chain pairs of the final mapping,
    including mapped units left without pairs); ``qL`` / ``tL`` CA counts and ``qn`` / ``tn`` chain counts of the kept
    chains; counters and timers; ``reason`` (``""`` ok, the empty reason, ``"time limit {s} s"``, or
    ``"{type}: {message}"`` of an error); ``stage`` and ``chains`` (where a timeout or error happened, when known)."""
    query: str
    target: str
    status: str
    qtm: float
    ttm: float
    n_aligned: int
    n_chain_pairs: int
    qL: int
    tL: int
    qn: int
    tn: int
    counts: StageCounts
    times: StageTimes
    reason: str
    stage: Optional[str]
    chains: Optional[str]

    @property
    def tm(self) -> float:
        """``max(qtm, ttm)``."""
        return max(self.qtm, self.ttm)


@dataclass(frozen=True)
class AssemblyAlignment:
    """One pair's alignment (:func:`align_assemblies`; D8): the row (``score``), the final chain mapping
    (``chain_pairs``: query chain, target chain, residue pairs of that chain pair, sorted), the residue pairs the final
    score used in its order (``query_keys`` / ``target_keys``), which of them lie within d8 under the reported
    superposition (``within_d8``) and that superposition (``transform``: of ``max(qtm, ttm)``, ``x_target = R @
    x_query + t``; ``None`` when the pair scored 0). A pair that is not ``ok`` has empty fields."""
    score: AssemblyPairScore
    chain_pairs: Tuple[Tuple[ChainKey, ChainKey, int], ...]
    query_keys: Tuple[AssemblyResidueKey, ...]
    target_keys: Tuple[AssemblyResidueKey, ...]
    within_d8: np.ndarray
    transform: Optional[Transform]


# =====================================================================================================================
# the pair driver
# =====================================================================================================================
def _pairs_label(q: AssemblyRecord, t: AssemblyRecord, pairs) -> Optional[str]:
    """:func:`~foldmatch.structural.failures.pair_label` of chain pairs ``(i, j)`` (query chains in first-appearance
    order), ``None`` for none."""
    groups: Dict[int, List[str]] = {}
    for i, j in pairs:
        groups.setdefault(int(i), []).append(chain_label(*t.chain_keys[int(j)]))
    if not groups:
        return None
    return pair_label([(chain_label(*q.chain_keys[i]), ts) for i, ts in groups.items()])


@dataclass
class _Run:
    """What one scoring call shares across its pairs. With a ``clock`` or a ``trace`` they run in Python."""
    pq: stepone.PreparedQuery
    kappa: Optional[float]
    time_limit: Optional[float]
    on_error: str
    kernel: object
    library: native.Library
    params_s14: object
    params_d: object
    code_bytes: int
    clock: Optional[Callable[[], float]]
    trace: Trace


def _warn_timeout(query: str, target: str, stage: str, chains: Optional[str], reason: str) -> None:
    logger.warning(f"structural Stage 2: pair {query} / {target} timed out in {stage}"
                   + (f" (chains {chains})" if chains else "") + f": {reason}; scored 0 (status timeout)")


def _run_pair(run: _Run, target: AssemblyRecord):
    """One pair by the Python stages, research ``c_engine.align_pair``'s flow and timer boundaries: ``(row, polish
    result or None)``."""
    q = run.pq.record
    counts: Dict[str, int] = {k: 0 for k in _COUNT_FIELDS}
    where = Where("pair start")
    limit = pair_time_limit(q.n_chains, target.n_chains, run.time_limit)
    c0, w0 = time.thread_time(), time.perf_counter()
    deadline = Deadline(w0, limit) if run.clock is None else Deadline(run.clock(), limit, clock=run.clock)
    status, reason, stage, chains = "ok", "", None, None
    qtm = ttm = 0.0
    n_aligned = n_chain_pairs = 0
    t_step1 = t_corr = t_map = t_refine = t_score = 0.0
    res = None
    failure: Optional[Exception] = None
    try:
        deadline.check(where)
        where.stage = "step 1"
        step = stepone.step_one(run.pq, target, counts, deadline, where, params_s14=run.params_s14, kappa=run.kappa,
                                kernel=run.kernel, library=run.library, trace=run.trace)
        w1 = time.perf_counter()
        t_step1 = w1 - w0
        where.stage, where.chains = "correspondences", None
        ci = cells.correspondences(run.pq, target, step, counts, deadline, where, params_d=run.params_d,
                                   kernel=run.kernel, trace=run.trace)
        w2 = time.perf_counter()
        t_corr = w2 - w1
        if ci.empty_reason is not None:
            status, reason = "empty", ci.empty_reason
        else:
            where.stage, where.chains = "mapper", _pairs_label(q, target, ci.mi)
            m = mapper.map_chains(q.side, target.side, ci.corr, deadline, where, library=run.library,
                                  trace=run.trace)
            w3 = time.perf_counter()
            t_map = w3 - w2
            r = polish.refine_and_score(q, target, ci.corr, step.codes, m, deadline, where, library=run.library,
                                        trace=run.trace)
            w4 = time.perf_counter()
            t_score = r.t_score
            t_refine = (w4 - w3) - t_score
            res = r
            qtm, ttm = float(r.qtm), float(r.ttm)
            n_aligned, n_chain_pairs = int(r.n_pairs), int(r.n_map)
    except PairTimeout:
        status, reason, stage, chains = "timeout", f"time limit {limit:g} s", where.stage, where.chains
    except Exception as e:  # noqa: BLE001 -- every failure of one pair (MemoryError included); not BaseException
        status, stage, chains = "error", where.stage, where.chains
        failure = e
    t_total = time.perf_counter() - w0
    cpu_total = time.thread_time() - c0
    if status != "ok":
        qtm = ttm = 0.0
        n_aligned = n_chain_pairs = 0
        res = None
    if failure is not None:
        reason = pair_failed(failure, run.on_error, query=q.id, target=target.id, stage=stage, chains=chains)
    elif status == "timeout":
        _warn_timeout(q.id, target.id, stage, chains, reason)
    row = AssemblyPairScore(
        query=q.id, target=target.id, status=status, qtm=qtm, ttm=ttm, n_aligned=n_aligned,
        n_chain_pairs=n_chain_pairs, qL=int(q.L), tL=int(target.L), qn=int(q.n_chains), tn=int(target.n_chains),
        counts=StageCounts(**{k: int(counts.get(k, 0)) for k in _COUNT_FIELDS}),
        times=StageTimes(t_step1=t_step1, t_corr=t_corr, t_map=t_map, t_refine=t_refine, t_score=t_score,
                         t_total=t_total, cpu_total=cpu_total),
        reason=reason, stage=stage, chains=chains)
    if run.trace is not None:
        run.trace("pair", row)
    return row, res


@dataclass(frozen=True)
class _Target:
    """A target of a scoring call: its chains, as a record has them or as the store does (``record`` None)."""
    id: str
    chains: Sequence
    record: Optional[AssemblyRecord] = None


@dataclass(frozen=True)
class _Aligned:
    """What :func:`align_assemblies` takes from an ok pair: the final pairs as CA indices of the assemblies, which lie
    within d8, the final chain pairs ``(i, j, residue pairs)`` and the superposition."""
    q_global: np.ndarray
    t_global: np.ndarray
    within_d8: np.ndarray
    mapping: Sequence[Tuple[int, int, int]]
    transform: Optional[Transform]


def _python_pair(run: _Run, target: _Target) -> Tuple[AssemblyPairScore, Optional[_Aligned]]:
    """One pair by the Python stages, its record built first if the store's chains came. A record refused is the pair's
    failure (stage ``"target record"``), a record the query cannot be scored against the call's (``ValueError``)."""
    q, record = run.pq.record, target.record
    if record is None:
        try:
            record = AssemblyRecord.from_records(target.id, target.chains, library=run.library)
        except Exception as e:  # noqa: BLE001 -- the pair's failure; not BaseException
            stage = "target record"
            reason = pair_failed(e, run.on_error, query=q.id, target=target.id, stage=stage)
            return AssemblyPairScore(
                query=q.id, target=target.id, status="error", qtm=0.0, ttm=0.0, n_aligned=0, n_chain_pairs=0,
                qL=int(q.L), tL=0, qn=int(q.n_chains), tn=0, counts=StageCounts(), times=StageTimes(), reason=reason,
                stage=stage, chains=None), None
        _check_targets(q, [record], run.code_bytes, run.kappa)
    row, res = _run_pair(run, record)
    if res is None:
        return row, None
    sc, n_of = res.score, {(i, j): len(qi) for i, j, qi, _ in res.final_pairs}
    return row, _Aligned(q_global=res.q_global, t_global=res.t_global, within_d8=np.array(sc.mask_d8, dtype=bool),
                         mapping=tuple((i, j, n_of[(i, j)]) for i, j in res.mapping),
                         transform=sc.transform_q if row.qtm >= row.ttm else sc.transform_t)


def _kernel_row(run: _Run, target: _Target, pair: assembly_kernel.KernelPair, limit: float) -> AssemblyPairScore:
    """The row of a pair scored in C."""
    q, out = run.pq.record, pair.out
    counts = StageCounts(*out.counts)
    status, reason, stage, chains = "ok", "", None, None
    if pair.code == assembly_kernel.EMPTY:
        status = "empty"
        reason = cells.EMPTY_NO_CORR.format(n=out.n_input) if out.n_input else cells.EMPTY_NO_INPUT
    elif pair.code == assembly_kernel.TIMEOUT:
        status, reason, stage = "timeout", f"time limit {limit:g} s", assembly_kernel.STAGES[out.stage]
        keys = [chain_label(str(c.name), int(c.copy)) for c in target.chains if len(c.ca)]
        groups: Dict[int, List[str]] = {}
        for i, j in pair.where:
            groups.setdefault(i, []).append(keys[j])
        if groups:
            chains = pair_label([(chain_label(*q.chain_keys[i]), ts) for i, ts in groups.items()])
        _warn_timeout(q.id, target.id, stage, chains, reason)
    if counts.n_sw_skipped:
        from foldmatch.search import swkern
        swkern._note_skipped(counts.n_sw_skipped, out.skipped_rows, swkern.DEFAULT_MAX_PAIR_CELLS)
    return AssemblyPairScore(
        query=q.id, target=target.id, status=status, qtm=out.qtm, ttm=out.ttm, n_aligned=out.n_aligned,
        n_chain_pairs=out.n_chain_pairs, qL=int(q.L), tL=out.L, qn=int(q.n_chains), tn=out.n, counts=counts,
        times=StageTimes(*out.times), reason=reason, stage=stage, chains=chains)


def _score_pairs(run: _Run, targets: Sequence[_Target], alignment: bool = False, workers: int = 1
                 ) -> List[Tuple[AssemblyPairScore, Optional[_Aligned]]]:
    """Every target's row, in order, with the alignment of an ok pair if asked. The C calls run on ``workers`` threads
    (on one other thread when called from the main thread with one worker, so that the main one takes Ctrl-C
    meanwhile), the largest targets first; Ctrl-C or an error ends the running pairs at their next kernel call and
    drops the others. The pairs left to the Python stages run on the calling thread, in turn."""
    from foldmatch.search.alignment import submit
    if run.trace is not None or run.clock is not None or not assembly_kernel.supported(run.kernel, run.library):
        return [_python_pair(run, t) for t in targets]
    q = run.pq.record
    sizes = [sum(len(c.ca) for c in t.chains) for t in targets]
    limits = [pair_time_limit(q.n_chains, sum(len(c.ca) > 0 for c in t.chains), run.time_limit) for t in targets]
    engine = assembly_kernel.AssemblyKernel(run.pq, run.kappa, run.params_s14, run.params_d, run.library)
    on_main = threading.current_thread() is threading.main_thread()           # the only one that takes Ctrl-C
    workers = min(workers, len(targets))
    executor = (ThreadPoolExecutor(max(1, workers), thread_name_prefix="foldmatch-assembly")
                if workers > 1 or on_main else None)
    rows = []
    try:
        def score(k):
            return engine.score(targets[k].id, targets[k].chains, limits[k], alignment=alignment)

        def in_order():
            """The C calls' answers in the order of the targets. The calling thread waits on a queue and not on the
            futures, and scores alone once the main thread has ended (:func:`foldmatch.search.alignment.submit`)."""
            done, ready = queue.SimpleQueue(), {}
            for k in sorted(range(len(targets)), key=lambda k: -sizes[k]):
                submit(executor, done, k, score, k)
            for k in range(len(targets)):
                while k not in ready:
                    tag, pair, error = done.get()
                    if error is not None:
                        raise error
                    ready[tag] = pair
                yield ready.pop(k)
        pairs = map(score, range(len(targets))) if executor is None else in_order()
        for target, limit, pair in zip(targets, limits, pairs):
            if pair is None:
                rows.append(_python_pair(run, target))
                continue
            aligned = None
            if alignment and pair.code == assembly_kernel.OK:
                aligned = _Aligned(q_global=pair.residues[:, 0], t_global=pair.residues[:, 1],
                                   within_d8=pair.within_d8, mapping=pair.mapping, transform=pair.transform)
            rows.append((_kernel_row(run, target, pair, limit), aligned))
    except BaseException:
        engine.cancel()
        raise
    finally:
        if executor is not None:
            executor.shutdown(cancel_futures=True)
        engine.close()
    return rows


# =====================================================================================================================
# public API
# =====================================================================================================================
def _check_args(query: AssemblyRecord, targets: Sequence[AssemblyRecord], system, kappa, time_limit,
                on_error) -> Tuple[str, Optional[float], Optional[float]]:
    """The argument refusals (``ValueError``, before any pair)."""
    mode = check_on_error(on_error)
    if kappa is not None:
        try:
            k = float(kappa)
        except (TypeError, ValueError):
            raise ValueError(f"kappa must be None or a finite number, got {kappa!r}") from None
        if not math.isfinite(k):
            raise ValueError(f"kappa must be None or a finite number, got {kappa!r}")
        kappa = k
    time_limit = check_time_limit(time_limit)
    for rec in (query, *targets):
        if not isinstance(rec, AssemblyRecord):
            raise ValueError(f"expected AssemblyRecord objects, got {type(rec).__name__}")
    for i, x in enumerate(query.q16):
        if x is None:
            raise ValueError(f"query {query.id}: chain {chain_label(*query.chain_keys[i])} has no query encodings "
                             f"(q16)")
    _check_targets(query, targets, int(system.code_bytes), kappa)
    return mode, kappa, time_limit


def _check_targets(query: AssemblyRecord, targets: Sequence[AssemblyRecord], width: int, kappa: Optional[float]
                   ) -> None:
    """The refusals of targets (and vectors) the query cannot be scored with."""
    for t in targets:
        for j, x in enumerate(t.codes):
            if x is None:
                raise ValueError(f"target {t.id}: chain {chain_label(*t.chain_keys[j])} has no target codes")
            if x.shape[1] != width:
                raise ValueError(f"target {t.id}: chain {chain_label(*t.chain_keys[j])} has {x.shape[1]}-byte codes, "
                                 f"the system's are {width} bytes")
    if kappa is not None:
        dim = None
        for rec in (query, *targets):
            for i, v in enumerate(rec.vec):
                label = f"{'query' if rec is query else 'target'} {rec.id}: chain {chain_label(*rec.chain_keys[i])}"
                if v is None:
                    raise ValueError(f"{label} has no chain vector (needed by the gate kappa={kappa:g}; "
                                     f"kappa=None scores without vectors)")
                if dim is None:
                    dim = len(v)
                elif len(v) != dim:
                    raise ValueError(f"{label} has a {len(v)}-dimensional chain vector, the query's are {dim}")


def _make_run(query, system, kappa, time_limit, on_error, kernel, library, trace, clock) -> _Run:
    from foldmatch.search import swkern
    kern = kernel or swkern.load()
    lib = library or native.load()
    return _Run(pq=stepone.PreparedQuery(query, kern), kappa=kappa, time_limit=time_limit, on_error=on_error,
                kernel=kern, library=lib, params_s14=system.setting_chain.params(),
                params_d=system.setting_corr.params(), code_bytes=int(system.code_bytes), clock=clock, trace=trace)


def score_assemblies(query: AssemblyRecord, targets: Sequence[AssemblyRecord], system, *,
                     kappa: Optional[float] = KAPPA, time_limit: Optional[float] = None, on_error: str = "raise",
                     kernel=None, library: Optional[native.Library] = None, num_workers: Optional[int] = 1,
                     _trace: Trace = None, _clock: Optional[Callable[[], float]] = None) -> List[AssemblyPairScore]:
    """The assembly path's rows of ``query`` against every target, in order (module docstring).

    ``system``: the structure-code system (its settings ``setting_chain`` (s14) and ``setting_corr`` (D) and
    ``code_bytes``); ``kappa``: the chain-vector gate of step 1 (``None``: no gate, vectors never read);
    ``time_limit``: seconds per pair (``None``: research's rule, 600 s up to 24 kept chains on both sides, else
    3,600 s; ``0`` times out every pair; ``math.inf`` disables it); ``on_error``: ``"raise"`` or ``"warn"`` (module
    docstring). Refused (``ValueError``, before any pair): another ``on_error``, a non-finite ``kappa``, a negative or
    NaN ``time_limit``, a query chain without query encodings, a target chain without codes or with codes of another
    width, and with ``kappa`` set a chain without a vector or a target vector of another dimension, and a
    ``num_workers`` :func:`~foldmatch.structural.chain.worker_threads` refuses.

    ``num_workers``: the threads that score the targets (:func:`~foldmatch.structural.chain.worker_threads`: 0 or 1 one
    thread, the default; ``None`` one per physical core, at most
    :data:`MAX_DEFAULT_WORKERS`, 16). They change no value; the WARNINGs of several pairs can
    come in another order, and a pair's time limit is wall-clock time, so more threads than cores make it come
    sooner.

    The query's kernel prep of each chain is made once per call. Logs one WARNING per failed (``warn``) or timed-out
    pair and no summary. Runs with BLAS at one thread, process-wide, for the call."""
    from foldmatch.search import code_alignment
    from foldmatch.structural.chain import worker_threads
    targets = list(targets)
    mode, kappa, time_limit = _check_args(query, targets, system, kappa, time_limit, on_error)
    workers = worker_threads(num_workers, MAX_DEFAULT_WORKERS)
    with code_alignment._in_process_regime():
        run = _make_run(query, system, kappa, time_limit, mode, kernel, library, _trace, _clock)
        return [row for row, _ in _score_pairs(run, [_Target(t.id, t.chains, t) for t in targets], workers=workers)]


def score_stored(query: AssemblyRecord, targets: Sequence[Tuple[str, Sequence[ChainRecord]]], system, *,
                 kappa: Optional[float] = KAPPA, time_limit: Optional[float] = None, on_error: str = "raise",
                 kernel=None, library: Optional[native.Library] = None,
                 num_workers: Optional[int] = 1) -> List[AssemblyPairScore]:
    """The rows of :func:`score_assemblies` for entries of an assembly structure store, each ``(id, its records)``
    (``store.get(ids)[id]``), without an :class:`AssemblyRecord` of each: the C call makes what it needs of the target.
    An entry that :class:`AssemblyRecord` refuses is a failed pair (stage ``"target record"``, ``tL`` and ``tn`` 0).
    Arguments and refusals as :func:`score_assemblies`, the targets' when their pair comes."""
    from foldmatch.search import code_alignment
    from foldmatch.structural.chain import worker_threads
    mode, kappa, time_limit = _check_args(query, [], system, kappa, time_limit, on_error)
    workers = worker_threads(num_workers, MAX_DEFAULT_WORKERS)
    with code_alignment._in_process_regime():
        run = _make_run(query, system, kappa, time_limit, mode, kernel, library, None, None)
        return [row for row, _ in _score_pairs(run, [_Target(str(i), tuple(records)) for i, records in targets],
                                               workers=workers)]


def _residue_keys(rec: AssemblyRecord, g: np.ndarray) -> Tuple[AssemblyResidueKey, ...]:
    """The residue keys of assembly CA indices ``g``."""
    c = np.searchsorted(rec.offsets, g, side="right") - 1
    out = []
    for gi, ci in zip(np.asarray(g).tolist(), c.tolist()):
        k = gi - int(rec.offsets[ci])
        name, copy = rec.chain_keys[ci]
        ins = rec.ca_ins_code[ci][k]
        out.append((name, copy, int(rec.label_seq_id[ci][k]), "" if ins == NO_INS_CODE else ins))
    return tuple(out)


def align_assemblies(query: AssemblyRecord, target: AssemblyRecord, system, *, kappa: Optional[float] = KAPPA,
                     time_limit: Optional[float] = None, on_error: str = "raise", kernel=None,
                     library: Optional[native.Library] = None,
                     _clock: Optional[Callable[[], float]] = None) -> AssemblyAlignment:
    """One pair's alignment (D8): :func:`score_assemblies`'s row of ``target`` (same code path, equal bits) with the
    final chain mapping, the residue pairs of the final score and its superposition. Arguments and refusals as
    :func:`score_assemblies`."""
    from foldmatch.search import code_alignment
    mode, kappa, time_limit = _check_args(query, [target], system, kappa, time_limit, on_error)
    with code_alignment._in_process_regime():
        run = _make_run(query, system, kappa, time_limit, mode, kernel, library, None, _clock)
        row, al = _score_pairs(run, [_Target(target.id, target.chains, target)], alignment=True)[0]
    if al is None:
        return AssemblyAlignment(score=row, chain_pairs=(), query_keys=(), target_keys=(),
                                 within_d8=np.zeros(0, dtype=bool), transform=None)
    chain_pairs = tuple((query.chain_keys[i], target.chain_keys[j], n) for i, j, n in al.mapping)
    return AssemblyAlignment(score=row, chain_pairs=chain_pairs, query_keys=_residue_keys(query, al.q_global),
                             target_keys=_residue_keys(target, al.t_global), within_d8=al.within_d8,
                             transform=al.transform)
