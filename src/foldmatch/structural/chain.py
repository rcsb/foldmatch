"""The chain path of the structural Stage 2: S8 code alignment, then the bounded TM-score of the aligned CA pairs.

Per query, as the research scorer does it (``single_allvsall/code/sw_score.py``, run ``single_allvsall/full``):

1. Smith-Waterman of the query's S8 query encodings (float16 ``[L, 64]``) against each target's S8 codes
   (uint8 ``[L, 8]``) with the fmsw kernel (:func:`foldmatch.search.swkern.align`), at the system's chain setting
   (s14: offset 0.25, gap open 5, gap extend 0.5), with traceback; targets in chunks of :data:`CHUNK`.
2. The path's matched rows are mapped to CA residues through each side's ``row_ca`` (rows without a CA are dropped:
   by residue key, as the records were built, never by position).
3. E1's bounded TM-score of those fixed pairs (:func:`foldmatch.structural.tmscore.tm_score_bounded`), with the two
   sides' full CA counts.
4. Fewer than :data:`MIN_PAIRS` pairs (or no path) score 0. No cosine gate. ``tm = max(qtm, ttm)``.

A pair the kernel skips (its similarity matrix exceeds :data:`foldmatch.search.swkern.DEFAULT_MAX_PAIR_CELLS`) has no
score (NaN). A side of several chain records (:meth:`ChainSide.from_records`) is their rows in order, as the research
scorer joined the chains of one file.

Steps 2-4 run natively, one call per chunk (:func:`_score_pairs`: fmstruct's ``fmstruct_chain_pairs``, the same
``e1b_tm_score`` call as :func:`~foldmatch.structural.tmscore.tm_score_bounded`'s, bit for bit). A pair it does not
score (a side not in :class:`ChainSide`'s documented layout, a row or CA index numpy would refuse, a kernel status
such as non-finite coordinates) is scored by the per-pair code (:func:`_score`), so its result, or its failure, is
that code's.

With ``num_workers`` (:func:`score_chains`) a query's targets are scored in slices on threads of this process: the
kernels run without Python's global lock. A pair's values depend only on the pair, so they are the same for every
``chunk`` and number of threads.
"""
from __future__ import annotations

import functools
import queue
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from foldmatch.structural import native
from foldmatch.structural.records import NO_INS_CODE, ChainGeometry, ChainRecord
from foldmatch.structural.tmscore import BoundedTM, Transform, tm_score_bounded

#: Fewer aligned CA pairs than this score 0 (E0's rule).
MIN_PAIRS = 3
#: Targets per fmsw call.
CHUNK = 2000
#: The most similarity cells (query length x target lengths) of a thread's slice, a fraction of a second: an error or
#: Ctrl-C waits for the slices that run. A pair with more is a slice of its own.
SLICE_CELLS = 1 << 26
#: The most threads ``num_workers=None`` uses for chains: a search of the default 500 candidates got slower with
#: more (assemblies: :data:`foldmatch.structural.assembly.MAX_DEFAULT_WORKERS`).
MAX_DEFAULT_WORKERS = 8

#: A residue's key in alignments: (chain name, residue number, insertion code; "" = none).
ResidueKey = Tuple[str, int, str]


def _record_keys(records: Sequence[ChainRecord]) -> Tuple[ResidueKey, ...]:
    return tuple((rec.name, k[0], k[1]) for rec in records for k in rec.row_keys())


class ChainSide:
    """One side's residue map: ``row_ca`` int64 ``[L]`` (each code row's index among the residues with a CA, ``-1``
    for none), ``ca`` float64 ``[n_ca, 3]`` C-contiguous, and ``keys``, each row's :data:`ResidueKey` (or a function
    that makes them, called when they are first read: the scores do not need them)."""

    def __init__(self, row_ca: np.ndarray, ca: np.ndarray,
                 keys: Union[Tuple[ResidueKey, ...], Callable[[], Tuple[ResidueKey, ...]]]):
        self.row_ca = row_ca
        self.ca = ca
        self._keys = keys

    @property
    def keys(self) -> Tuple[ResidueKey, ...]:
        keys = self._keys                       # read once: another thread may be making them too
        if callable(keys):
            keys = self._keys = keys()
        return keys

    @property
    def n_rows(self) -> int:
        return len(self.row_ca)

    @property
    def n_ca(self) -> int:
        return len(self.ca)

    @classmethod
    def from_records(cls, records: Sequence[ChainRecord]) -> "ChainSide":
        """The rows of ``records`` in order (several records: their ``row_ca`` shifted by the CAs before them)."""
        records = tuple(records)
        row_ca, ca, off = [], [], 0
        for rec in records:
            r = np.asarray(rec.row_ca, dtype=np.int64)
            row_ca.append(np.where(r >= 0, r + off, -1))
            ca.append(np.asarray(rec.ca, dtype=np.float64))
            off += rec.n_ca
        return cls(row_ca=np.concatenate(row_ca) if row_ca else np.zeros(0, np.int64),
                   ca=np.ascontiguousarray(np.concatenate(ca) if ca else np.zeros((0, 3))),
                   keys=functools.partial(_record_keys, records))

    @classmethod
    def from_geometry(cls, geometry: ChainGeometry) -> "ChainSide":
        """A chain's side from its parse (:class:`~foldmatch.structural.records.ChainGeometry`): the rows with a
        finite CA, in order, as :func:`foldmatch.structural.records.pack` records them."""
        has = np.isfinite(geometry.ca).all(axis=1)
        row_ca = np.full(len(geometry), -1, dtype=np.int64)
        row_ca[has] = np.arange(int(has.sum()))
        keys = tuple((geometry.name, int(r), "" if c == NO_INS_CODE else str(c))
                     for r, c in zip(np.asarray(geometry.res_id).tolist(), geometry.ins_code.tolist()))
        return cls(row_ca=row_ca, ca=np.ascontiguousarray(geometry.ca[has], dtype=np.float64), keys=keys)


@dataclass(frozen=True)
class ChainTarget:
    """A database entry for the chain path: its S8 target codes (uint8 ``[L, code_bytes]``) and residue map."""
    id: str
    codes: np.ndarray
    side: ChainSide

    @classmethod
    def from_records(cls, id: str, records: Sequence[ChainRecord]) -> "ChainTarget":
        codes = np.ascontiguousarray(np.concatenate([np.asarray(r.codes, np.uint8) for r in records]))
        side = ChainSide.from_records(records)
        if len(codes) != side.n_rows:
            raise ValueError(f"{id}: {len(codes)} code rows for {side.n_rows} residues")
        return cls(id=id, codes=codes, side=side)


@dataclass(frozen=True)
class ChainQuery:
    """A query for the chain path: its S8 query encodings (float16 ``[L, 64]``) and residue map."""
    id: str
    q16: np.ndarray
    side: ChainSide

    def __post_init__(self):
        if self.q16.dtype != np.float16 or self.q16.ndim != 2 or len(self.q16) != self.side.n_rows:
            raise ValueError(f"{self.id}: query encodings {self.q16.dtype} {self.q16.shape} for "
                             f"{self.side.n_rows} residues")


#: The statuses of a chain-path pair: scored, skipped by the kernel (too large; no score), failed (``on_error="warn"``).
STATUSES = ("ok", "skipped", "error")
#: The reason recorded on a pair the kernel skipped.
SKIPPED_REASON = "too large for the code alignment kernel"


@dataclass(frozen=True)
class ChainScores:
    """Per target (in the order given): ``qtm``, ``ttm`` float64, ``n_aligned`` int64 (aligned CA pairs), ``sw_score``
    float32 (the code alignment's score), ``status`` (``"ok"``, ``"skipped"``: the kernel skipped the pair as too
    large, ``"error"``: the pair failed under ``on_error="warn"``) and ``reason`` (``""`` for ok, the reason
    otherwise). A skipped pair has NaN scores and 0 aligned pairs; a failed one ``qtm = ttm = 0.0``, 0 aligned pairs
    and a NaN ``sw_score``."""
    qtm: np.ndarray
    ttm: np.ndarray
    n_aligned: np.ndarray
    sw_score: np.ndarray
    status: np.ndarray
    reason: Tuple[str, ...]

    @property
    def skipped(self) -> np.ndarray:
        """``status == "skipped"``."""
        return self.status == "skipped"

    @property
    def tm(self) -> np.ndarray:
        """``max(qtm, ttm)`` (NaN for a skipped pair)."""
        return np.maximum(self.qtm, self.ttm)


@dataclass(frozen=True)
class ChainAlignment:
    """One pair's alignment (:func:`align_chains`): the scores, the aligned residue pairs the TM-score used
    (``query_rows`` / ``target_rows``: code rows; ``query_keys`` / ``target_keys``: their residue keys) and the
    superposition of the reported score (``transform``: ``x_target = R @ x_query + t``; ``None`` when there is none),
    plus the full code-alignment path (``path``: int32 ``[P, 2]`` rows, ``-1`` = gap). ``status`` and ``reason`` as
    :class:`ChainScores`'; a pair that is not ``ok`` has no pairs, path or transform."""
    qtm: float
    ttm: float
    n_aligned: int
    sw_score: float
    status: str
    query_rows: np.ndarray
    target_rows: np.ndarray
    query_keys: Tuple[ResidueKey, ...]
    target_keys: Tuple[ResidueKey, ...]
    transform: Optional[Transform]
    path: np.ndarray
    reason: str = ""

    @property
    def skipped(self) -> bool:
        return self.status == "skipped"

    @property
    def tm(self) -> float:
        return max(self.qtm, self.ttm)


def _pairs(query: ChainSide, target: ChainSide, path: np.ndarray):
    """The path's matched rows whose residues both have a CA: ``(query rows, target rows, query CA idx, target CA
    idx)``."""
    path = np.asarray(path).reshape(-1, 2)
    pr = path[(path[:, 0] >= 0) & (path[:, 1] >= 0)]
    qi, ti = query.row_ca[pr[:, 0]], target.row_ca[pr[:, 1]]
    m = (qi >= 0) & (ti >= 0)
    return pr[m, 0], pr[m, 1], qi[m], ti[m]


def _score(query: ChainSide, target: ChainSide, path: np.ndarray, library) -> Tuple[int, Optional[BoundedTM], tuple]:
    qr, tr, qi, ti = _pairs(query, target, path)
    n = len(qi)
    if n < MIN_PAIRS:
        return n, None, (qr, tr)
    return n, tm_score_bounded(query.ca[qi], target.ca[ti], query.n_ca, target.n_ca, library=library), (qr, tr)


_I64, _F64 = np.dtype(np.int64), np.dtype(np.float64)


def _side_view(side: ChainSide) -> Optional[Tuple[int, int, int, int]]:
    """``(row_ca address, rows, ca address, CA count)`` of a side in :class:`ChainSide`'s documented layout (``row_ca``
    int64 ``[L]``, ``ca`` float64 ``[n_ca, 3]``, both C-contiguous; what its constructors make), else None."""
    rc, ca = side.row_ca, side.ca
    if (isinstance(rc, np.ndarray) and isinstance(ca, np.ndarray) and rc.dtype == _I64 and ca.dtype == _F64
            and rc.ndim == 1 and ca.ndim == 2 and ca.shape[1] == 3 and rc.flags.c_contiguous
            and ca.flags.c_contiguous):
        return rc.ctypes.data, rc.shape[0], ca.ctypes.data, ca.shape[0]
    return None


def _score_pairs(query: ChainSide, sides: Sequence[ChainSide], r, library
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Steps 2-4 for the pairs of one code-alignment chunk (``r``: :class:`foldmatch.search.swkern.AlignResult` of
    ``query`` against ``sides``) in one native call (``fmstruct_chain_pairs``): per pair ``(qtm, ttm, n_aligned,
    code)``. ``code`` 0: scored, the values :func:`_score` gives (``e1b_tm_score`` with
    :func:`~foldmatch.structural.tmscore.tm_score_bounded`'s arguments on the same pairs); otherwise the pair's
    values are unset and the caller scores it: skipped by the kernel, a side not in the documented layout
    (:func:`_side_view`), a row or CA index :func:`_pairs`' indexing refuses, or the TM kernel's status."""
    from foldmatch.structural import tmscore
    K = len(sides)
    qtm, ttm = np.zeros(K), np.zeros(K)
    n_aligned = np.zeros(K, np.int64)
    code = np.ones(K, np.int32)
    qv = _side_view(query)
    path, off, skipped = r.path, r.path_off, r.skipped
    if (qv is None or not K or not isinstance(path, np.ndarray) or path.dtype != np.int32 or path.ndim != 2
            or path.shape[1] != 2 or not path.flags.c_contiguous or not isinstance(off, np.ndarray)
            or off.dtype != _I64 or off.shape != (K + 1,) or not off.flags.c_contiguous
            or np.shape(skipped) != (K,)):
        return qtm, ttm, n_aligned, code
    views = [_side_view(s) for s in sides]
    todo = ~np.asarray(skipped, bool) & np.fromiter((v is not None for v in views), bool, K)
    if not todo.any():
        return qtm, ttm, n_aligned, code
    tab = np.zeros((K, 4), np.int64)
    for k in np.flatnonzero(todo).tolist():
        tab[k] = views[k]
    lens = np.diff(off)[todo]
    cap = max(1, int(lens.max()))
    x, y = np.empty((cap, 3)), np.empty((cap, 3))
    mask = np.empty(cap, np.uint8)
    todo8 = todo.astype(np.uint8)
    D, I64, I32, UC = native._D, native._I64, native._I32, native._UC
    rc = library.fmstruct_chain_pairs(
        path.ctypes.data_as(I32), path.shape[0], off.ctypes.data_as(I64), K, todo8.ctypes.data_as(UC),
        query.row_ca.ctypes.data_as(I64), qv[1], query.ca.ctypes.data_as(D), qv[3], tab.ctypes.data_as(I64),
        MIN_PAIRS, tmscore.N_IT, tmscore._WANT_US, x.ctypes.data_as(D), y.ctypes.data_as(D), mask.ctypes.data_as(UC),
        cap, qtm.ctypes.data_as(D), ttm.ctypes.data_as(D), n_aligned.ctypes.data_as(I64), code.ctypes.data_as(I32))
    if rc != 0:
        raise native.FmstructError(f"fmstruct_chain_pairs failed with status {rc}")
    return qtm, ttm, n_aligned, code


def _layout(targets: Sequence[ChainTarget]):
    lens = np.array([len(t.codes) for t in targets], np.int64)
    starts = np.zeros(len(targets), np.int64)
    if len(targets) > 1:
        np.cumsum(lens[:-1], out=starts[1:])
    codes = np.ascontiguousarray(np.concatenate([t.codes for t in targets])) if targets else np.zeros((0, 8), np.uint8)
    return codes, starts, lens


def _chains_label(query: ChainSide, target: ChainSide) -> str:
    """The chains of a pair in messages (:func:`~foldmatch.structural.failures.pair_label`): each query chain vs the
    target's chains."""
    from foldmatch.structural.failures import pair_label
    tnames = list(dict.fromkeys(k[0] for k in target.keys))
    return pair_label([(q, tnames) for q in dict.fromkeys(k[0] for k in query.keys)])


def _query_prep(query: ChainQuery, kern) -> np.ndarray:
    """The query's kernel prep, once per call. Query encodings the kernel refuses (NaN or Inf) are an
    :class:`~foldmatch.errors.InternalError`: the query builders refuse them before (``chain_queries``), so reaching
    the scorer with them is a bug, never a refusal."""
    from foldmatch.errors import InternalError
    from foldmatch.search import swkern
    try:
        return swkern.query_prep(np.ascontiguousarray(query.q16), kern)
    except ValueError as e:
        raise InternalError(f"{query.id}: the query encodings cannot be prepared for the code alignment kernel: "
                            f"{e}") from e


def _on_threads(fn, slices: Sequence[Tuple[int, int]], workers: int) -> None:
    """``fn(c0, c1)`` of every slice on ``workers`` threads. After an error the slices not started yet are dropped and
    those running end. The slices start in order, so the error raised is the one a loop over ``slices`` meets first."""
    from foldmatch.search import code_alignment, swkern
    from foldmatch.search.alignment import submit

    def task(c0, c1):
        try:
            fn(c0, c1)
        finally:
            swkern.default_workspace().release(code_alignment.WORKSPACE_KEEP_BYTES)     # this thread's buffers

    done: "queue.SimpleQueue" = queue.SimpleQueue()
    ended = []                                                      # (slice number, None, its error or None)
    executor = ThreadPoolExecutor(workers, thread_name_prefix="foldmatch-chain")
    try:
        for i, (c0, c1) in enumerate(slices):
            submit(executor, done, i, task, c0, c1)
        while len(ended) < len(slices) and not (ended and ended[-1][2]):
            ended.append(done.get())
    finally:
        executor.shutdown(cancel_futures=True)
    while not done.empty():
        ended.append(done.get())
    errors = [(isinstance(error, Exception), i, error) for i, _, error in ended if error is not None]
    if errors:                                                      # KeyboardInterrupt and SystemExit first
        raise min(errors, key=lambda e: e[:2])[2]


def worker_threads(num_workers: Optional[int], cap: int = MAX_DEFAULT_WORKERS) -> int:
    """The threads ``num_workers`` asks for: ``0`` or ``1`` the calling thread alone, ``N > 1`` N threads, ``None`` one
    per physical core, at most ``cap``. Anything else is a ``ValueError``. More than one widens
    the process's CPU affinity, as Stage 2 of a sequence query does."""
    from foldmatch.search.code_alignment import CodeAlignmentPool
    n = CodeAlignmentPool(num_workers).workers()
    return min(n, cap) if num_workers is None else n


def score_chains(query: ChainQuery, targets: Sequence[ChainTarget], system, *, kernel=None,
                 library: Optional[native.Library] = None, chunk: int = CHUNK,
                 on_error: str = "raise", num_workers: Optional[int] = 1) -> ChainScores:
    """The chain path's scores of ``query`` against every target (module docstring).

    ``on_error`` (:mod:`foldmatch.structural.failures`): what a failure of one pair does. ``"raise"`` (the default)
    raises :class:`~foldmatch.errors.PairScoringError` naming the pair and the stage (``"code alignment"``,
    ``"TM-score"``), of the first pair that fails in the order of ``targets``; ``"warn"`` logs one WARNING for the
    pair and scores it 0 with status ``error``. A chunk of targets whose code alignment fails is aligned again one
    target per call, so the failure is the pair's that fails alone, and every other pair's bits are those of the
    chunked call (a chunk whose targets all align alone logs one WARNING with the chunk's exception). Only
    ``Exception`` is handled: KeyboardInterrupt and SystemExit propagate. The query's kernel prep is not a pair's:
    query encodings it refuses (NaN or Inf) raise :class:`~foldmatch.errors.InternalError`. No summary is logged (the
    rerank's). Another ``on_error`` is a ``ValueError``.

    ``num_workers``: the threads that score (:func:`worker_threads`; default: the calling thread alone). They change
    no value; the WARNINGs of several failed pairs can come in another order. Each thread needs about 5 bytes per
    residue pair of the longest pair it aligns (up to 1.3 GiB for the longest the kernel takes).

    Runs with BLAS at one thread (``code_alignment._in_process_regime``): the limit is process-wide, so other threads
    of the process run BLAS at one thread while the call is active."""
    from foldmatch.search import code_alignment
    from foldmatch.structural.failures import check_on_error
    mode = check_on_error(on_error)
    workers = worker_threads(num_workers)
    with code_alignment._in_process_regime():
        return _score_chains(query, targets, system, kernel, library, int(chunk), mode, workers)


def _score_chains(query, targets, system, kernel, library, chunk, on_error, workers) -> ChainScores:
    from foldmatch.search import code_alignment, swkern
    from foldmatch.structural.failures import logger, pair_failed
    kern = kernel or swkern.load()
    lib = library or native.load()
    params = system.setting_chain.params()
    n = len(targets)
    qtm = np.full(n, np.nan)
    ttm = np.full(n, np.nan)
    n_aligned = np.zeros(n, np.int64)
    sw = np.full(n, np.nan, np.float32)
    status = np.full(n, "ok", dtype="<U7")
    reason = [""] * n
    if not n:
        return ChainScores(qtm, ttm, n_aligned, sw, status, ())

    def failed(j, exc, stage):
        reason[j] = pair_failed(exc, on_error, query=query.id, target=targets[j].id, stage=stage,
                                chains=_chains_label(query.side, targets[j].side))
        status[j] = "error"
        qtm[j] = ttm[j] = 0.0
        n_aligned[j] = 0
        sw[j] = np.nan

    def scored(j, r, k):
        if r.skipped[k]:
            status[j], reason[j] = "skipped", SKIPPED_REASON
            return
        qtm[j] = ttm[j] = 0.0
        sw[j] = r.scores[k]
        try:
            path = r.path_of(k)
        except Exception as e:  # noqa: BLE001 -- one pair's failure; not BaseException
            failed(j, e, "code alignment")
            return
        try:
            count, res, _ = _score(query.side, targets[j].side, path, lib)
        except Exception as e:  # noqa: BLE001
            failed(j, e, "TM-score")
            return
        n_aligned[j] = count
        if res is not None:
            qtm[j], ttm[j] = res.qtm, res.ttm

    table = swkern.query_table(_query_prep(query, kern), kern)   # S6 table: once per query, for every align call
    qp = table.qp                                       # its read-only copy: each call's table check is an identity
    codes, starts, lens = _layout(targets)

    def score_slice(c0, c1):
        """Targets ``c0`` to ``c1``: one ``align`` call. Writes only those targets' values."""
        js = np.arange(c0, c1)
        try:
            r = swkern.align(qp, codes, starts[js], params, lengths=lens[js], table=table, kernel=kern)
        except Exception as chunk_exc:  # noqa: BLE001 -- a chunk's failure: each of its pairs alone says whose it is
            n_failed = 0
            for j in js.tolist():
                one = np.array([j])
                try:
                    r1 = swkern.align(qp, codes, starts[one], params, lengths=lens[one], table=table, kernel=kern)
                except Exception as e:  # noqa: BLE001
                    n_failed += 1
                    failed(j, e, "code alignment")
                    continue
                scored(j, r1, 0)
            if not n_failed:                                # no pair to blame: the chunk's failure is still said
                logger.warning(f"structural Stage 2: code alignment of {len(js)} target(s) of query {query.id} "
                               f"failed as one call ({type(chunk_exc).__name__}: {chunk_exc}); each aligned alone")
                logger.debug("structural Stage 2: traceback of the failed chunk", exc_info=chunk_exc)
            return
        cq, ct, cn, code = _score_pairs(query.side, [targets[j].side for j in js.tolist()], r, lib)
        ok = code == 0
        if ok.any():
            jo = js[ok]
            qtm[jo], ttm[jo], n_aligned[jo], sw[jo] = cq[ok], ct[ok], cn[ok], r.scores[ok]
        for k in np.flatnonzero(~ok).tolist():                    # skipped, and the pairs left to the per-pair code
            scored(int(js[k]), r, k)

    slices = [(0, n)]
    if workers > 1:
        n_rows, rows = len(qp), lens.tolist()
        cells = code_alignment.target_task_cells(n_rows * sum(rows), workers, SLICE_CELLS)
        slices = code_alignment.plan_chunks(n_rows, rows, cells)
    slices = [(c0, min(c1, c0 + chunk)) for k0, c1 in slices for c0 in range(k0, c1, chunk)]
    if workers > 1 and len(slices) > 1:
        _on_threads(score_slice, slices, min(workers, len(slices)))
    else:
        for c0, c1 in slices:
            score_slice(c0, c1)
    return ChainScores(qtm, ttm, n_aligned, sw, status, tuple(reason))


def align_chains(query: ChainQuery, target: ChainTarget, system, *, kernel=None,
                 library: Optional[native.Library] = None, on_error: str = "raise") -> ChainAlignment:
    """One pair's chain-path alignment, with the aligned residue pairs and the superposition (D8: the library API;
    the scores equal :func:`score_chains`'s). ``on_error`` as :func:`score_chains`'s (a failed pair under ``"warn"``:
    status ``error``, scores 0, no pairs). Runs with BLAS at one thread, process-wide, for the call."""
    from foldmatch.search import code_alignment
    from foldmatch.structural.failures import check_on_error
    mode = check_on_error(on_error)
    with code_alignment._in_process_regime():
        return _align_chains(query, target, system, kernel, library, mode)


def _align_chains(query, target, system, kernel, library, on_error) -> ChainAlignment:
    from foldmatch.search import swkern
    from foldmatch.structural.failures import pair_failed
    kern = kernel or swkern.load()
    lib = library or native.load()
    table = swkern.query_table(_query_prep(query, kern), kern)   # S6 table and its qp, as score_chains uses them
    qp = table.qp
    empty = np.zeros(0, np.int64)
    stage = "code alignment"
    try:
        codes, starts, lens = _layout([target])
        r = swkern.align(qp, codes, starts, system.setting_chain.params(), lengths=lens, table=table, kernel=kern)
        if r.skipped[0]:
            return ChainAlignment(np.nan, np.nan, 0, float("nan"), "skipped", empty, empty, (), (), None,
                                  np.zeros((0, 2), np.int32), SKIPPED_REASON)
        sw = float(r.scores[0])
        path = np.asarray(r.path_of(0)).reshape(-1, 2).copy()
        stage = "TM-score"
        count, res, (qr, tr) = _score(query.side, target.side, path, lib)
    except Exception as e:  # noqa: BLE001 -- the pair's failure; not BaseException
        reason = pair_failed(e, on_error, query=query.id, target=target.id, stage=stage,
                             chains=_chains_label(query.side, target.side))
        return ChainAlignment(0.0, 0.0, 0, float("nan"), "error", empty, empty, (), (), None,
                              np.zeros((0, 2), np.int32), reason)
    qtm = ttm = 0.0
    transform = None
    if res is not None:
        qtm, ttm = res.qtm, res.ttm
        transform = res.transform_q if qtm >= ttm else res.transform_t
    return ChainAlignment(qtm=qtm, ttm=ttm, n_aligned=count, sw_score=sw, status="ok",
                          query_rows=qr.astype(np.int64), target_rows=tr.astype(np.int64),
                          query_keys=tuple(query.side.keys[i] for i in qr.tolist()),
                          target_keys=tuple(target.side.keys[i] for i in tr.tolist()),
                          transform=transform, path=path)


def query_encodings(rows, head) -> np.ndarray:
    """A chain's S8 query encodings from its ESM3 rows ``[L + 2, 1536]`` (BOS and EOS included) and the system's head
    (:class:`foldmatch.model.residue_code_encoder.ResidueCodeHead`): ``encode_query`` of rows ``1..L``, as the build's
    structure records encode rows ``1..L`` (``modules/residue_payloads.py``), float16 C-contiguous ``[L, 64]``."""
    return np.ascontiguousarray(head.encode_query(rows[1:-1]).cpu().numpy(), dtype=np.float16)


def query_from_rows(id: str, rows, geometry: ChainGeometry, head) -> ChainQuery:
    """A chain's query from its ESM3 rows with coordinates (``[L + 2, 1536]``, BOS and EOS included), its parse and
    the system's head: :func:`query_encodings`."""
    if rows.dim() != 2 or rows.shape[0] != len(geometry) + 2:
        raise ValueError(f"{id}: ESM3 gave {tuple(rows.shape)} rows for {len(geometry)} residues "
                         f"(expected {len(geometry) + 2} with BOS and EOS)")
    return ChainQuery(id=id, q16=query_encodings(rows, head), side=ChainSide.from_geometry(geometry))


def targets_from_store(store, ids: Sequence[str]) -> List[ChainTarget]:
    """The chain-path targets of ``ids`` from a structure store (:class:`foldmatch.structural.store.StructureStore`),
    in the order of ``ids``."""
    records = store.get(ids)
    return [ChainTarget.from_records(i, records[i]) for i in ids]
