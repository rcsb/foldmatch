"""esm-codes Stage 2: align Stage-1 candidates with ESM3 residue codes (plan section 8 P6.4; method S5-S14, S16).

For each query (its S5 encoding in the per-run query memmap, :class:`~foldmatch.search.query_encodings.
QueryEncodingIndex`) and its Stage-1 candidates (their S4 codes in the database's
:class:`~foldmatch.search.residue_code_store.ResidueCodeStore`, looked up **by id**: the ``.bin`` order depends on the
number of build ranks), :func:`align_candidates_esm_codes` runs::

    parent    drop fully degenerate queries (S13b: n = 1 or all q rows bitwise identical; no Stage-2 work, no hits)
    round 1   score only, per pair: S_f and S_r (S9; one similarity matrix per pair, S_r on its row-reversed view)
              over the panel members (D11: only when E-values are needed) and the candidates, in chunked tasks
    parent    S = fp64(S_f) - fp64(S_r); Q90 = quantile(panel S, 0.9) (S10); S' = S - Q90, ln E, bits (S11);
              survivors: ln E <= ln(max_evalue), or every candidate when there is no E filter
    round 2   survivors only: forward traceback of S_f (S12); its score must equal round 1's S_f bit for bit
              (:class:`~foldmatch.errors.InternalError` otherwise); in the worker too, the paths' vectorised S12
              column tallies and the requested CIGAR / alignment strings, the targets' non-standard counts and
              whether they have enough distinct codes (S13)
    parent    identity and coverage, ecal (S13), filters (alnlen > 0, identity, min(qcov, tcov)), sort (S14)

**Tasks.** A round-1 task is ``(task id, source, query memmap offset, query length, [(offset, length), ...])``: the
rows of its targets in the panel codes or in the code store; a round-2 task also carries the query and target
sequences and which strings the output needs. Workers hold everything else (:func:`_load_state`: the kernel,
the scoring npz through :meth:`~foldmatch.search.scoring_system.WorkerSpec.load_panel`, the code-store memmap, the
query memmap and a :class:`~foldmatch.search.swkern.Workspace`) and return numpy arrays. The task size adapts to the
batch: at most ``task_cells`` similarity cells, and small enough for at least 4 tasks per worker (but not below
2^20 cells), so that one interactive query still uses every core. Workers import neither torch nor biotite.

**Dataflow** (:class:`_Dataflow`). A batch's round-1 tasks are queued longest first (LPT, by ``n x sum(m)``); each
query moves on as soon as its own tasks are back: statistics and survivors when its round 1 is complete (its round-2
tasks are queued ahead of round 1), hits when its round 2 is complete (its paths are then released). The next batch is
looked up and queued while the workers still have this one's tasks (at most two batches open). Tasks are submitted one
at a time, at most twice the pool's workers in flight (:class:`_Session`), and their results consumed in completion
order: the parent holds the round-2 payload of the queries in flight only, and builds hits while the workers compute.

**Reproducibility (S16).** Every pair's similarity is the kernel's fixed-order table sum (S6, n16: the query's table
is built once per task and shared by its calls) into a 64-byte-aligned buffer, so a pair's bits depend only on the
pair: the output is bit-identical for any ``task_cells``, ``block_floats``, ``query_batch``, worker count (in-process
or pool), candidate order, BLAS library or thread count. The kernel outputs (S_f, S_r, ends, paths) are also the same
for every kernel ISA and machine; ln E and the bits computed from them go through numpy's float64 log, so they are
bit-identical for the same numpy and CPU SIMD features, and the E-value is libm's ``math.exp`` of ln E, the function
behind the printed E-value. The pool's workers are started with
``OMP/OPENBLAS/MKL/VECLIB_*_NUM_THREADS=1`` (and limited with threadpoolctl when it is installed); in-process tasks run
under a threadpoolctl limit of 1 thread, so without threadpoolctl a pool that was asked for workers never runs tasks
in-process (each worker is meant to use one core).

**Pool.** :class:`CodeAlignmentPool` is the persistent ``spawn`` pool of one run (a
:class:`~foldmatch.search.workerpool.WorkerPool`: a pipe per worker), started lazily at the first batch that needs it
and reused for both rounds and every batch; without a worker count it starts only as many workers as the batch's work
justifies (one per :data:`MIN_WORKER_CELLS` similarity cells, up to one per physical core); ``None``, ``0`` or ``1``
as the aligner's ``pool`` runs the same task functions in-process. A worker that ends without returning its task
(killed, e.g. by the out-of-memory killer, even while it writes its answer, or unable to start) stops the run with
:class:`WorkerPoolError` instead of leaving it waiting, and the workers of a process that is killed end too (an idle
one at once, a busy one within a second). Spawn workers re-import the main module, so a script that runs this
Stage 2 with a pool must guard its entry point with ``if __name__ == "__main__":`` (the ``fm-search`` command does);
without the guard the workers cannot start and the run fails with :class:`WorkerPoolError`.

**In memory** (provisional in 0.14). :func:`align_query_codes` runs the same Stage 2 for one query against any number
of targets given as arrays (:class:`CodeQuery`: the S5 encoding; :class:`CodeTarget`: the S4 codes), in this process,
with no database, query memmap or code store: the same leaf helpers as the task functions (``_score_rows``,
``_trace_rows``), the same statistics and hits (``_statistics``, ``_hits``), so the hits are fm-search's bit for bit,
and each hit's path comes back as explicit row pairs (:class:`AlignedResidues`).
:func:`panel_q90` computes a query's Q90 once for many calls; :func:`load_code_targets` reads targets, N and the
system from a database.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
import math
import multiprocessing as mp
import os
import queue
import threading
import time
from collections import OrderedDict, deque
from contextlib import ExitStack, contextmanager
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Dict, Hashable, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

import foldmatch
from foldmatch.errors import InternalError, RefusalError
from foldmatch.search import code_statistics as cs
from foldmatch.search import output
from foldmatch.search import scoring_system as ss
from foldmatch.search import stage2_profile
from foldmatch.search import swkern
from foldmatch.search.alignment import (
    _BIOTITE_ALPHABET, AlignmentMetrics, Hit, _expand_cpu_affinity,
)
from foldmatch.search import workerpool
from foldmatch.search.workerpool import WorkerPoolError
from foldmatch.utils.sequence import STANDARD_AMINO_ACIDS, normalize_sequence, seq_sha1
from foldmatch.utils import threadpools

logger = logging.getLogger(__name__)

__all__ = [
    # the in-memory API (provisional in 0.14)
    "CodeQuery", "CodeTarget", "Provenance", "PanelQ90", "AlignedResidues", "QueryCodeAlignment",
    "CodeDatabaseTargets", "align_query_codes", "panel_q90", "load_code_targets",
    # fm-search's Stage 2
    "align_candidates_esm_codes", "CodeAlignmentPool", "OutputNeeds", "plan_chunks", "WorkerPoolError",
]

PANEL_POLICIES = ("auto", "always", "never")
#: Output fields whose values need the panel pass (Q90): with none of them requested and no finite ``max_evalue``,
#: ``panel_policy="auto"`` skips the panel (D11). ``q90`` and ``rawadj`` are esm-codes fields (P6.5).
PANEL_FIELDS = frozenset({"evalue", "bits", "q90", "rawadj"})
DEFAULT_TASK_CELLS = 1 << 24
TASK_CELLS_FLOOR = 1 << 20
TASKS_PER_WORKER = 4
#: A pool sized by default (``num_workers=None``) starts at most one worker per this many similarity cells of a batch
#: (about 40 ms of one EPYC core, against about 0.3 s to start a spawn worker), so a small query does not start a
#: worker on every CPU; a later batch with more work grows it (by restart, at least doubling). 2^23 gives a 300-aa
#: query with 100 candidates and the panel 14 workers.
MIN_WORKER_CELLS = 1 << 23
DEFAULT_QUERY_BATCH = 256
#: A worker keeps its kernel buffers (:class:`~foldmatch.search.swkern.Workspace`) between tasks up to this size:
#: after a task whose pairs needed more (a long pair: up to ``max_pair_cells`` float32 cells of similarity, about
#: 1 GiB, plus its traceback flags) they are released, so only the workers on such a pair at the time hold that
#: memory. 128 MiB covers the pairs of the calibrated domain (966 x 3,000 aa: 11 MiB of similarity) many times over.
WORKSPACE_KEEP_BYTES = 128 << 20
_BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                     "BLIS_NUM_THREADS")
_PANEL, _CODES = 0, 1
_EXAMPLES = 10


#: swkern's once-per-process warning about pairs above ``max_pair_cells``. Stage 2 drops it (in a pool worker it
#: would bypass the parent's logging setup, once per worker) and the parent logs the run's count once instead.
_SWKERN_SKIP_WARNING = "esm-codes Stage 2: skipping pairs whose similarity exceeds max_pair_cells"


class _DropSwkernSkipWarning(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not str(record.msg).startswith(_SWKERN_SKIP_WARNING)


_DROP_SKIP_WARNING = _DropSwkernSkipWarning()


# =====================================================================================================================
# output needs
# =====================================================================================================================
@dataclass(frozen=True)
class OutputNeeds:
    """What the requested output columns need beyond the always-computed scalars: the heavy strings, and whether any
    column needs the panel pass (``significance``: evalue, bits, q90 or rawadj)."""
    cigar: bool = False
    qaln: bool = False
    taln: bool = False
    qseq: bool = False
    tseq: bool = False
    significance: bool = False

    @classmethod
    def from_fields(cls, fields: Iterable[str]) -> "OutputNeeds":
        fs = set(fields)
        return cls(cigar="cigar" in fs, qaln="qaln" in fs, taln="taln" in fs, qseq="qseq" in fs,
                   tseq="tseq" in fs, significance=bool(fs & PANEL_FIELDS))

    @classmethod
    def coerce(cls, value) -> "OutputNeeds":
        """An :class:`OutputNeeds`, or the ``--format-output`` field names to derive it from."""
        if isinstance(value, cls):
            return value
        if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
            raise TypeError(f"output_needs must be an OutputNeeds or a sequence of output field names, got {value!r}")
        return cls.from_fields(value)


# =====================================================================================================================
# task planning
# =====================================================================================================================
def target_task_cells(total_cells: int, workers: int, task_cells: int) -> int:
    """Similarity cells per task for a batch of ``total_cells``: at most ``task_cells``, and small enough to give at
    least ``TASKS_PER_WORKER`` tasks per worker, but not below ``TASK_CELLS_FLOOR`` (2^20) unless ``task_cells`` is."""
    adaptive = max(TASK_CELLS_FLOOR, -(-int(total_cells) // (TASKS_PER_WORKER * max(1, int(workers)))))
    return max(1, min(int(task_cells), adaptive))


def plan_chunks(n: int, lengths: Sequence[int], target_cells: int) -> List[Tuple[int, int]]:
    """Ranges ``[k0, k1)`` of consecutive targets whose ``n x m`` cells add up to at most ``target_cells`` (greedy,
    in order); a target that alone exceeds it is its own chunk. Chunking never changes a pair's bits."""
    out: List[Tuple[int, int]] = []
    k0, acc = 0, 0
    for k, m in enumerate(lengths):
        cells = n * int(m)
        if k > k0 and acc + cells > target_cells:
            out.append((k0, k))
            k0, acc = k, 0
        acc += cells
    if k0 < len(lengths):
        out.append((k0, len(lengths)))
    return out


def _lpt(tasks: list, costs: list) -> list:
    """Longest-processing-time-first order (stable: equal costs keep their task id order)."""
    order = sorted(range(len(tasks)), key=lambda i: -costs[i])
    return [tasks[i] for i in order]


# =====================================================================================================================
# worker state and task functions (also run in-process by the serial path)
# =====================================================================================================================
@dataclass(frozen=True)
class _WorkerInit:
    """Picklable worker setup: the kernel ISA, the scoring system's worker view, the code store and query memmaps as
    ``(path, rows, width)``, and the kernel blocking limits."""
    isa: str
    spec: Any                         # scoring_system.WorkerSpec
    codes: Tuple[str, int, int]       # code store .bin, N_res, code_bytes
    queries: Tuple[str, int, int]     # query encodings, rows, width
    block_floats: int
    max_pair_cells: int
    profile: bool = False             # profiling mode (stage2_profile): tasks also return their timing record


class _WorkerState:
    __slots__ = ("init", "kernel", "params", "panel_codes", "codes", "queries", "workspace", "blas_limit", "error",
                 "init_record")

    def __init__(self, init: _WorkerInit, error: Optional[BaseException] = None):
        self.init = init
        self.error = error
        self.kernel = self.params = self.panel_codes = self.codes = self.queries = self.workspace = None
        self.blas_limit = None
        self.init_record = None       # profiling: this process's start-up, sent with its first task


#: The state of a worker process, set by :func:`_init_worker` there only. In-process tasks are given theirs
#: (:class:`_Session`): several threads of one process can align at once, and a state (its workspace, its database)
#: serves one at a time.
_STATE: Optional[_WorkerState] = None


def _open_rows(path: str, rows: int, width: int, dtype) -> np.ndarray:
    """A raw ``[rows, width]`` file mapped read-only (an empty array for 0 rows, which np.memmap cannot map)."""
    if rows == 0:
        return np.empty((0, width), dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", shape=(int(rows), int(width)))


def _blas_limit_available() -> bool:
    """Whether this process can limit its BLAS to one thread at run time (threadpoolctl is installed)."""
    try:
        import threadpoolctl  # noqa: F401
    except ImportError:
        return False
    return True


def _limit_blas_threads():
    """threadpoolctl's limiter of the BLAS pools to 1 thread (:func:`foldmatch.utils.threadpools.limit`, safe in a
    forked child), or None when threadpoolctl is not installed."""
    return threadpools.limit(1, "blas")


def _blas_controllable() -> bool:
    """Whether threadpoolctl finds a BLAS it can limit in this process. It cannot see every BLAS: Apple Accelerate
    (numpy's BLAS on macOS) is not one it supports, so a limit there has no effect."""
    return any(info.get("user_api") == "blas" for info in threadpools.info())


def _load_state(init: _WorkerInit, limit_blas: bool = False) -> _WorkerState:
    """Load what every task needs: in a pool worker once (``limit_blas``: its BLAS at one thread for good), in-process
    once per state of a pool (:meth:`CodeAlignmentPool._take_state`)."""
    if init.profile:
        t_unix, t0 = time.time(), time.perf_counter()
    st = _WorkerState(init)
    st.kernel = swkern.load(init.isa)
    st.params = init.spec.dp_params()
    st.panel_codes, _ = init.spec.load_panel()
    st.codes = _open_rows(*init.codes, dtype=np.uint8)
    st.queries = _open_rows(*init.queries, dtype=np.float16)
    st.workspace = swkern.Workspace()
    if limit_blas:
        st.blas_limit = _limit_blas_threads()
    if init.profile:
        st.init_record = stage2_profile.init_record(t_unix, time.perf_counter() - t0)
    return st


def _init_worker(init: _WorkerInit) -> None:
    """Load the state of this worker process. An error is kept and raised by every task instead (a failing
    initializer would only report a broken pool)."""
    global _STATE
    _STATE = None
    try:
        _STATE = _load_state(init, limit_blas=True)
    except Exception as e:  # noqa: BLE001  (re-raised by every task of this worker)
        # Not KeyboardInterrupt or SystemExit (Ctrl-C while the worker starts, say), which would be the answer of
        # every task for good: the worker ends instead, and the pool with it (the next batch starts a new one).
        _STATE = _WorkerState(init, error=e)


def _init_pool_worker(init: _WorkerInit) -> None:
    """The pool's initializer: swkern's oversize-pair warning dropped for the life of the worker process (the parent
    reports the run's count), then :func:`_init_worker` with its errors kept for the tasks."""
    logging.getLogger(swkern.__name__).addFilter(_DROP_SKIP_WARNING)
    _init_worker(init)


def _state() -> _WorkerState:
    """The state of this worker process."""
    st = _STATE
    if st is None:
        raise InternalError("esm-codes Stage-2 task run in a process whose worker state was not initialised")
    if st.error is not None:
        raise st.error
    return st


def _query_prep(st: _WorkerState, q_off: int, n: int) -> np.ndarray:
    return swkern.query_prep(np.asarray(st.queries[q_off:q_off + n]), st.kernel)


def _task_timer(st: _WorkerState) -> Optional[stage2_profile.TaskTimer]:
    return stage2_profile.TaskTimer() if st.init.profile else None


def _task_record(st: _WorkerState, timer: stage2_profile.TaskTimer, kind: str, n: int, pairs, result: tuple) -> dict:
    init, st.init_record = st.init_record, None
    return timer.record(kind, n, pairs, result, init)


def _score_rows(qp: np.ndarray, codes: np.ndarray, pairs: np.ndarray, *, params, block_floats: int,
                max_pair_cells: int, kernel, workspace, table, timings=None) -> "swkern.ScoreResult":
    """Round 1's leaf, shared by the task function and the in-memory API: S_f, S_r and the skipped flags of the
    prepared query ``qp`` (``table``: its S6 table, :func:`foldmatch.search.swkern.query_table`) against the targets
    ``codes[o:o + m]`` of ``pairs`` int64 ``[(o, m), ...]``, then the workspace released above
    :data:`WORKSPACE_KEEP_BYTES`."""
    r = swkern.score_fwd_rev(qp, codes, pairs[:, 0], params, lengths=pairs[:, 1], block_floats=block_floats,
                             max_pair_cells=max_pair_cells, table=table, kernel=kernel, workspace=workspace,
                             timings=timings)
    workspace.release(WORKSPACE_KEEP_BYTES)
    return r


def _round1_task(task, st: Optional[_WorkerState] = None):
    """Round 1: ``(task id, S_f float32 [k], S_r float32 [k], skipped bool [k])`` of one query against a chunk of
    panel members or candidates (profiling mode: plus the task's timing record). ``st``: the state of an in-process
    task (default: the worker process's)."""
    tid, source, q_off, n, pairs = task
    st = _state() if st is None else st
    timer = _task_timer(st)
    table = swkern.query_table(_query_prep(st, q_off, n), st.kernel)   # S6 table: once per task
    qp = table.qp                                        # its read-only copy: each call's table check is an identity
    if timer is not None:
        timer.lap("prep")
    codes = st.panel_codes if source == _PANEL else st.codes
    r = _score_rows(qp, codes, pairs, params=st.params, block_floats=st.init.block_floats,
                    max_pair_cells=st.init.max_pair_cells, kernel=st.kernel, workspace=st.workspace, table=table,
                    timings=None if timer is None else timer.t)
    if timer is None:
        return tid, r.s_fwd, r.s_rev, r.skipped
    timer.lap("swkern")
    out = (tid, r.s_fwd, r.s_rev, r.skipped)
    return out + (_task_record(st, timer, "panel" if source == _PANEL else "candidates", n, pairs, out),)


def _distinct_codes(codes: np.ndarray, cap: int) -> int:
    """``min(distinct codes, cap)``: S13 only asks whether a target has at least ``cap``
    (``target_min_distinct_codes``) distinct codes, so the count stops there. For ``cap <= 2`` (esm-codes-v1: 2)
    that is one comparison of every code with the first instead of a sort."""
    if len(codes) == 0:
        return 0
    v = np.ascontiguousarray(codes).view(np.uint64).ravel()
    if cap <= 1:
        return 1
    if cap == 2:
        return 2 if bool((v != v[0]).any()) else 1
    return min(int(np.unique(v).size), int(cap))


#: the S12 column tallies a round-2 task returns per survivor (``path_columns`` keys), in this order
_COLUMNS = ("aln_len", "n_ident", "mismatch", "gap_open", "q_aligned", "t_aligned", "q_start", "q_end", "t_start",
            "t_end")


def _round2_task(task, st: Optional[_WorkerState] = None):
    """Round 2: the forward traceback of survivors, and what the output needs from their paths, so the parent only
    builds the hits: ``(task id, S_f float32 [k], ends int32 [k, 2], columns int64 [k, len(_COLUMNS)] (S12 tallies),
    end_ok bool [k] (a nonempty path ends at the best cell), non-standard residues int64 [k], distinct codes int64 [k]
    (counted up to ``target_min_distinct_codes``), skipped bool [k], strings)``; ``strings`` holds the CIGAR, qaln,
    taln and tseq strings asked for by ``want`` (else None each). The task is ``(task id, query memmap offset,
    query length, [(offset, length), ...], query sequence, [target sequences], want (cigar, qaln, taln, tseq))``
    (profiling mode: plus the task's timing record). ``st``: as for :func:`_round1_task`."""
    tid, q_off, n, pairs, qseq, t_seqs, want = task
    st = _state() if st is None else st
    timer = _task_timer(st)
    table = swkern.query_table(_query_prep(st, q_off, n), st.kernel)   # S6 table: once per task
    qp = table.qp                                        # its read-only copy: each call's table check is an identity
    if timer is not None:
        timer.lap("prep")
    _aligned, outputs = _trace_rows(qp, st.codes, pairs, qseq, t_seqs, want, params=st.params,
                                    block_floats=st.init.block_floats, max_pair_cells=st.init.max_pair_cells,
                                    kernel=st.kernel, workspace=st.workspace, table=table,
                                    cap=st.init.spec.calibrated_domain.target_min_distinct_codes, timer=timer)
    out = (tid,) + outputs
    if timer is None:
        return out
    timer.lap("metrics")
    return out + (_task_record(st, timer, "round2", n, pairs, out),)


def _trace_rows(qp: np.ndarray, codes: np.ndarray, pairs: np.ndarray, qseq: str, t_seqs: Sequence[str], want, *,
                params, block_floats: int, max_pair_cells: int, kernel, workspace, table, cap: int,
                timer: Optional[stage2_profile.TaskTimer] = None):
    """Round 2's leaf, shared by the task function and the in-memory API: the forward traceback of the prepared
    query ``qp`` (``table``: its S6 table) against the targets ``codes[o:o + m]`` of ``pairs`` (the workspace
    released above :data:`WORKSPACE_KEEP_BYTES`), the targets' distinct codes up to ``cap`` and
    :func:`_path_outputs`. Returns
    ``(AlignResult, (S_f, ends, columns, end_ok, nonstd, distinct, skipped, strings))``: the second item is a
    round-2 task's result after its task id; the task drops the ``AlignResult``, the API keeps its paths. ``timer``
    (profiling mode) gets the task's ``swkern`` and ``distinct`` laps."""
    a = swkern.align(qp, codes, pairs[:, 0], params, lengths=pairs[:, 1], traceback=True, block_floats=block_floats,
                     max_pair_cells=max_pair_cells, table=table, kernel=kernel, workspace=workspace,
                     timings=None if timer is None else timer.t)
    workspace.release(WORKSPACE_KEEP_BYTES)
    if timer is not None:
        timer.lap("swkern")
    distinct = np.array([_distinct_codes(codes[o:o + m], cap) for o, m in pairs.tolist()], np.int64)
    if timer is not None:
        timer.lap("distinct")
    columns, end_ok, nonstd, strings = _path_outputs(a, qseq, t_seqs, pairs[:, 1], want)
    return a, (a.scores, a.ends, columns, end_ok, nonstd, distinct, a.skipped, strings)


def _path_outputs(a: "swkern.AlignResult", qseq: str, t_seqs: Sequence[str], lengths: np.ndarray, want):
    """Round 2's per-survivor outputs of :func:`_round2_task` from the kernel's paths: the S12 column tallies
    (:func:`path_columns` over the sanitised sequences), whether each nonempty path ends at its best cell, the
    targets' non-standard counts (S13) and the requested strings (CIGAR, gapped query and target, sanitised
    target), each exactly as the parent built them per hit before."""
    want_cigar, want_qaln, want_taln, want_tseq = want
    k = len(t_seqs)
    q_bytes = np.frombuffer(sanitized_bytes(qseq), np.uint8)
    t_clean = [sanitized_bytes(x) for x in t_seqs]
    nonstd = np.array([nonstandard_count(x) for x in t_seqs], np.int64)
    t_starts = np.zeros(k, np.int64)
    if k > 1:
        np.cumsum(np.asarray(lengths, np.int64)[:-1], out=t_starts[1:])
    t_bytes = np.frombuffer(b"".join(t_clean), np.uint8)
    path_off = np.asarray(a.path_off, np.int64)
    cols = path_columns(a.path, path_off, q_bytes, t_bytes, t_starts)
    columns = np.stack([cols[c] for c in _COLUMNS], axis=1) if k else np.zeros((0, len(_COLUMNS)), np.int64)
    end_ok = np.ones(k, bool)
    nonempty = np.flatnonzero(np.diff(path_off) > 0)
    if nonempty.size:
        path = np.asarray(a.path).reshape(-1, 2)
        end_ok[nonempty] = np.all(np.asarray(a.ends)[nonempty] == path[path_off[nonempty + 1] - 1] + 1, axis=1)
    cigars = q_alns = t_alns = t_strs = None
    if want_cigar or want_qaln or want_taln:
        ps = _PathStrings(a.path, path_off, q_bytes, t_bytes, t_starts, cigar=want_cigar, qaln=want_qaln,
                          taln=want_taln)
        bounds = list(zip(path_off[:-1].tolist(), path_off[1:].tolist()))
        if want_cigar:
            cigars = [ps.cigar(lo, hi) for lo, hi in bounds]
        if want_qaln:
            q_alns = [ps.qaln[lo:hi].decode("ascii") for lo, hi in bounds]
        if want_taln:
            t_alns = [ps.taln[lo:hi].decode("ascii") for lo, hi in bounds]
    if want_tseq:
        t_strs = [x.decode("ascii") for x in t_clean]
    return columns, end_ok, nonstd, (cigars, q_alns, t_alns, t_strs)


# =====================================================================================================================
# the pool
# =====================================================================================================================
@contextmanager
def _single_threaded_blas_env():
    """``*_NUM_THREADS=1`` in this process's environment while the pool's workers are spawned (they inherit it)."""
    saved = {k: os.environ.get(k) for k in _BLAS_THREAD_VARS}
    os.environ.update(dict.fromkeys(_BLAS_THREAD_VARS, "1"))
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _openmp_thread_counts() -> list:
    """``(controller, threads)`` for every OpenMP runtime threadpoolctl finds in this process; empty without
    threadpoolctl, or when it cannot list them."""
    try:
        listing = threadpools.controller()
        if listing is None:
            return []
        return [(lib, lib.num_threads) for lib in listing.select(user_api="openmp").lib_controllers]
    except Exception:  # noqa: BLE001  (nothing to set back then: threadpoolctl's own restore only)
        return []


@contextmanager
def _blas_one_thread_here():
    """BLAS at one thread for the block, as in a pool worker (threadpoolctl); every thread count as before after it.

    An OpenMP BLAS keeps no thread count of its own (OpenBLAS 0.3.15's OpenMP build, the faiss-cpu wheel's BLAS on
    Linux): the limit sets the OpenMP count of its runtime, the one FAISS runs (and torch, which shares it when torch
    is loaded first), and threadpoolctl's restore sets that count to the one the BLAS reported at entry, which lags
    behind FAISS's until a BLAS call (P9: FAISS set to 7 came back at 128). So once threadpoolctl has restored its
    pools, each OpenMP runtime gets its count at entry again.
    """
    openmp = _openmp_thread_counts()
    limiter = _limit_blas_threads()
    try:
        yield
    finally:
        if limiter is not None:
            limiter.restore_original_limits()
            for lib, threads in openmp:
                if lib.num_threads != threads:
                    lib.set_num_threads(threads)


@contextmanager
def _swkern_skip_warning_dropped():
    """In-process tasks: swkern's oversize-pair warning dropped, as in a pool worker (the parent logs the count)."""
    log = logging.getLogger(swkern.__name__)
    added = _DROP_SKIP_WARNING not in log.filters
    log.addFilter(_DROP_SKIP_WARNING)
    try:
        yield
    finally:
        if added:
            log.removeFilter(_DROP_SKIP_WARNING)


_REGIME_LOCK = threading.Lock()
_REGIME_USERS = 0
_REGIME_STACK: Optional[ExitStack] = None


def _fresh_locks() -> None:
    """In a forked child: another thread of the parent can have held a lock at the fork, and the child's copy would
    stay locked for good (every in-process alignment of the child then waits for it). What the locks guard is whole at
    any fork. A child forked during another thread's regime keeps that regime: nobody is left to leave it."""
    global _REGIME_LOCK, _API_LOCK
    _REGIME_LOCK, _API_LOCK = threading.Lock(), threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_fresh_locks)


@contextmanager
def _in_process_regime():
    """The in-process regime of every in-process user (fm-search's in-process Stage 2 and the in-memory API):
    :func:`_blas_one_thread_here` and :func:`_swkern_skip_warning_dropped`, entered by the first user and left by the
    last. Both are process-wide and restore what they found at entry, so users overlapping in two threads must
    share one entry: otherwise the first to leave would restore BLAS's thread count and drop the filter while the
    other's tasks still run."""
    global _REGIME_USERS, _REGIME_STACK
    with _REGIME_LOCK:
        if _REGIME_USERS == 0:
            stack = ExitStack()
            try:
                stack.enter_context(_blas_one_thread_here())
                stack.enter_context(_swkern_skip_warning_dropped())
            except BaseException:
                stack.close()
                raise
            _REGIME_STACK = stack
        _REGIME_USERS += 1
    try:
        yield
    finally:
        with _REGIME_LOCK:
            _REGIME_USERS -= 1
            if _REGIME_USERS == 0:
                stack, _REGIME_STACK = _REGIME_STACK, None
                stack.close()


#: What a lost worker's :class:`WorkerPoolError` says about its memory (:func:`foldmatch.search.workerpool._lost`).
_WORKER_MEMORY = ("If it was killed by the out-of-memory killer: a worker holds the similarity matrix of its largest "
                  "pair, up to max_pair_cells float32 cells, so fewer --align-workers need less memory")


class CodeAlignmentPool:
    """The persistent Stage-2 worker pool of one run (plan P7 design): ``spawn`` workers of a
    :class:`~foldmatch.search.workerpool.WorkerPool`, created lazily at the first batch with more than one task (after
    ESM3 and the aggregator are freed) and started as its tasks are submitted, reused for both rounds and every
    batch, restarted only when the worker setup (database, query memmap, limits) changes.

    ``num_workers``: ``None`` uses up to one worker per physical core (the CPU affinity mask is widened first, as for
    BLOSUM62; SMT siblings count once), but starts only as many workers as the work justifies (one per ``min_worker_cells`` similarity cells of the batch,
    :data:`MIN_WORKER_CELLS`; a later, larger batch restarts the pool with more); ``0`` or ``1`` runs the task
    functions in-process; ``N > 1`` uses N workers, started as tasks are submitted (a small first batch starts fewer,
    and later batches start the rest). While no pool is running, a batch with a single task, or (``None``) with less
    work than one worker's share, runs in-process, but only when BLAS can be limited to one thread here
    (threadpoolctl); otherwise a pool of one worker is started, whose BLAS runs at one thread.

    A worker that ends without returning its task (killed, even while it writes its answer, or unable to start) raises
    :class:`WorkerPoolError` in the parent instead of a wait that never ends; the pool is stopped and the next batch
    starts a new one. Each worker has a pipe of its own to the parent, so the workers also end when the process that
    holds the pool is killed: an idle one at once, a busy one within a second. Spawn workers re-import the main
    module: a script that uses a pool needs an ``if __name__ == "__main__":`` guard. Use it as a context manager, or
    call :meth:`close`.
    """

    def __init__(self, num_workers: Optional[int] = None, *, start_method: str = "spawn",
                 min_worker_cells: int = MIN_WORKER_CELLS):
        if num_workers is not None and (isinstance(num_workers, bool) or not isinstance(num_workers, int)
                                        or num_workers < 0):
            raise ValueError(f"num_workers must be None or an int >= 0, got {num_workers!r}")
        if start_method not in mp.get_all_start_methods():
            raise ValueError(f"start method {start_method!r} is not available here ({mp.get_all_start_methods()})")
        self.num_workers = num_workers
        self.start_method = start_method
        self.min_worker_cells = _positive_int("min_worker_cells", min_worker_cells)
        self._pool: Optional[workerpool.WorkerPool] = None
        self._init: Optional[_WorkerInit] = None
        self._requested: Optional[int] = None
        self._idle: List[_WorkerState] = []      # in-process states that no session uses now
        self.workers = 0          # worker processes the running pool may start (0 = in-process or not started)
        self.starts = 0           # process pools started so far

    def __enter__(self) -> "CodeAlignmentPool":
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(terminate=exc_type is not None)

    def __repr__(self):
        return (f"CodeAlignmentPool(num_workers={self.num_workers!r}, start_method={self.start_method!r}, "
                f"workers={self.workers})")

    @property
    def serial(self) -> bool:
        return self.num_workers is not None and self.num_workers <= 1

    def requested_workers(self) -> int:
        """The worker budget: 1 when serial, else ``num_workers`` or one per physical core of the usable CPUs (after
        widening affinity; SMT siblings count once: two workers on one core run slower than one, P7.2)."""
        if self.serial:
            return 1
        if self._requested is None:
            _expand_cpu_affinity()
            self._requested = max(1, _physical_cpus() if self.num_workers is None else int(self.num_workers))
        return self._requested

    def plan_workers(self, cells: int) -> int:
        """The workers a batch of ``cells`` similarity cells is planned for (task sizes) and runs on: 1 when serial,
        ``num_workers`` when given, else (``None``) one per ``min_worker_cells`` cells, at least the running pool's
        workers and at most the budget (:meth:`requested_workers`)."""
        budget = self.requested_workers()
        if self.serial or self.num_workers is not None:
            return budget
        work = max(1, -(-max(int(cells), 0) // self.min_worker_cells))
        return min(budget, max(work, self.workers))

    @property
    def processes(self) -> int:
        """Worker processes the running pool has started so far (it starts them as tasks are submitted)."""
        return self._pool.processes if self._pool is not None else 0

    def run(self, fn, tasks: list, init: _WorkerInit, profile: Optional[stage2_profile.Stage2Profile] = None,
            workers: Optional[int] = None) -> Iterator:
        """The results of ``fn`` over ``tasks``, in completion order, on ``workers`` workers (default: the budget;
        the aligner passes :meth:`plan_workers`); in-process, of ``fn(task, state)``. ``profile`` (profiling mode)
        receives the pool's start-up and each task's submit time."""
        if not tasks:
            return
        if self._pool is not None and self._init != init:
            logger.info("esm-codes Stage 2: the worker setup changed; restarting the worker pool")
            self.close()
        want = self.requested_workers() if workers is None else max(1, min(int(workers), self.requested_workers()))
        if self._pool is None:
            if self.serial or (min(want, len(tasks)) <= 1 and _blas_limit_available()):
                yield from self._run_here(fn, tasks, init)
                return
            self._start(init, want, profile)
        elif want > self.workers:
            logger.info(f"esm-codes Stage 2: this batch needs {want} workers; restarting the pool of {self.workers}")
            self.close()
            self._start(init, want, profile)
        yield from self._run_in_pool(fn, tasks, profile)

    def _run_here(self, fn, tasks, init):
        with _Session(self, init, True, None) as session:
            for task in tasks:
                yield fn(task, session.state)

    def _take_state(self, init: _WorkerInit) -> _WorkerState:
        """An in-process state for ``init`` that nobody else uses: the one an earlier call gave back, else a new one
        (its errors are raised). States of another setup are dropped."""
        while self._idle:
            try:
                st = self._idle.pop()
            except IndexError:                             # another thread took the last one
                break
            if st.init == init:
                return st
        return _load_state(init)

    def _run_in_pool(self, fn, tasks, profile=None):
        """Submit every task (longest first: the caller's order), then yield the results as they complete. Tasks not
        started yet are dropped when the caller stops early (an error); a lost worker raises
        :class:`WorkerPoolError`."""
        with _Session(self, self._init, False, profile) as session:
            session.window = len(tasks)
            for k, task in enumerate(tasks):
                session.submit(fn, task, k)
            while not session.idle:
                yield session.next()[1]

    def session(self, init: _WorkerInit, cells: int, tasks: int,
                profile: Optional[stage2_profile.Stage2Profile] = None) -> "_Session":
        """A :class:`_Session` for one aligner call whose first batch has ``cells`` similarity cells in ``tasks``
        round-1 tasks: in-process (serial, or no pool running and the batch qualifies, as in :meth:`run`), else on
        this pool, started or grown to :meth:`plan_workers` (a pool with another worker setup is restarted)."""
        if self._pool is not None and self._init != init:
            logger.info("esm-codes Stage 2: the worker setup changed; restarting the worker pool")
            self.close()
        want = self.plan_workers(cells)
        if self._pool is None:
            if self.serial or (min(want, tasks) <= 1 and _blas_limit_available()):
                return _Session(self, init, True, profile)
            self._start(init, want, profile)
        elif want > self.workers:
            logger.info(f"esm-codes Stage 2: this batch needs {want} workers; restarting the pool of {self.workers}")
            self.close()
            self._start(init, want, profile)
        return _Session(self, init, False, profile)

    def _start(self, init: _WorkerInit, workers: int, profile=None):
        t0 = time.perf_counter()
        ctx = mp.get_context(self.start_method)
        # workers is the pool's size for the rest of the run: the pool starts the workers as tasks are submitted, so
        # a small first batch starts fewer and a larger batch later starts the rest; they inherit *_NUM_THREADS=1
        self._pool = workerpool.WorkerPool(workers, context=ctx, initializer=_init_pool_worker, initargs=(init,),
                                           start_env=_single_threaded_blas_env, stage="esm-codes Stage 2",
                                           memory=_WORKER_MEMORY)
        self._init, self.workers = init, workers
        self.starts += 1
        if profile is not None:
            profile.executor_created(time.perf_counter() - t0, workers)
        logger.info(f"esm-codes Stage 2: a pool of up to {workers} {self.start_method} workers")

    def close(self, terminate: bool = False) -> None:
        """Stop the workers and release the in-process state. The workers are stopped at once either way
        (``terminate`` is kept for callers that pass it): a session still waiting for an answer gets
        :class:`WorkerPoolError`."""
        pool, self._pool = self._pool, None
        if pool is not None:
            self._init, self.workers = None, 0
            pool.close()
        self._idle = []                                    # a session still running gives its state to the old list


class _Session:
    """The tasks of one aligner call: submitted one at a time and their results taken in completion order, on the
    pool's workers (at most :attr:`window` in flight: twice the pool's workers, so every worker has its next task
    queued while the parent bounds what it holds) or in-process (each task runs when it is submitted, one in flight).
    ``with`` it: leaving drops the tasks not sent to a worker yet (the answers of those running are thrown away). A
    worker that ends without returning its task raises :class:`WorkerPoolError` (the pool is stopped). An in-process
    session has a :class:`_WorkerState` of its own (:attr:`state`) from the pool, and gives it back when it is left,
    for the next call: sessions of several threads, of one pool or of several, never share one."""

    state: Optional[_WorkerState] = None

    def __init__(self, pool: CodeAlignmentPool, init: _WorkerInit, in_process: bool,
                 profile: Optional[stage2_profile.Stage2Profile]):
        self.pool, self.init, self.in_process, self.profile = pool, init, in_process, profile
        self.done: "queue.SimpleQueue" = queue.SimpleQueue()
        self.local: deque = deque()
        self.inflight = 0
        self._exit = None
        self._workers: Optional[workerpool.WorkerPool] = None
        if in_process:
            self._idle = pool._idle
            self.state = pool._take_state(init)
            self.workers, self.window = 1, 1
        else:
            self._workers = pool._pool
            self.workers = pool.workers
            self.window = max(2 * pool.workers, 2)

    def __enter__(self) -> "_Session":
        if self.in_process:
            regime = _in_process_regime()
            regime.__enter__()
            self._exit = (regime,)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._workers is not None:
            self._workers.cancel(self.done)
        if self._exit is not None:
            for cm in self._exit:
                cm.__exit__(None, None, None)
            self._exit = None
        if self.state is not None:
            st, self.state = self.state, None
            self._idle.append(st)

    @property
    def full(self) -> bool:
        return (len(self.local) if self.in_process else self.inflight) >= self.window

    def submit(self, fn, task, tag, rnd: Optional[int] = None) -> None:
        """Run ``fn(task)`` (in-process ``fn(task, state)``); its result comes back from :meth:`next` with ``tag``
        (``rnd``: the profile's round)."""
        if self.in_process:
            self.local.append((tag, fn(task, self.state)))
            return
        if self.profile is not None:
            self.profile.submitted(task, rnd)
        try:
            self._workers.submit(fn, task, tag, self.done)
        except WorkerPoolError:
            self._stop_pool()
            raise
        self.inflight += 1

    def next(self):
        """``(tag, result)`` of a finished task (the oldest in-process one, else the next to complete)."""
        if self.local:
            return self.local.popleft()
        tag, ok, value = self.done.get()
        if ok is None:                                     # a worker was lost, or the pool closed: it is stopped
            self._stop_pool()
            raise value
        self.inflight -= 1
        if not ok:
            raise value
        return tag, workerpool.answer(value)

    def _stop_pool(self) -> None:
        """Close the pool's workers if they are still this session's: the pool may have started new ones since."""
        if self.pool._pool is self._workers:
            self.pool.close(terminate=True)

    @property
    def idle(self) -> bool:
        return not self.local and self.inflight == 0


def _physical_cpus(cpus: Optional[Iterable[int]] = None, siblings=None) -> int:
    """The physical cores among the usable CPUs (``cpus``, default: this process's affinity mask): on Linux, CPUs that
    share a core (SMT siblings, ``/sys/devices/system/cpu/cpuN/topology/thread_siblings_list``) count once; where the
    topology cannot be read (or off Linux) every CPU counts. ``siblings(cpu) -> str`` replaces the sysfs read
    (tests)."""
    if cpus is None:
        try:
            cpus = os.sched_getaffinity(0)
        except AttributeError:
            return os.cpu_count() or 1
    cpus = sorted(set(int(c) for c in cpus))
    if not cpus:
        return 1
    if siblings is None:
        def siblings(cpu):
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
                return f.read()
    cores = set()
    try:
        for cpu in cpus:
            group = []
            for part in siblings(cpu).strip().split(","):
                lo, _, hi = part.partition("-")
                group.extend(range(int(lo), int(hi or lo) + 1))
            cores.add(frozenset(group) if cpu in group else frozenset((cpu,)))
    except (OSError, ValueError):
        return len(cpus)
    return max(1, len(cores))


def _as_pool(pool) -> Tuple[CodeAlignmentPool, bool]:
    """``(pool, owned)``: a :class:`CodeAlignmentPool` as given, or a new one (closed by the caller) for ``None``
    (in-process) or a worker count."""
    if isinstance(pool, CodeAlignmentPool):
        return pool, False
    if pool is None:
        return CodeAlignmentPool(0), True
    if isinstance(pool, int) and not isinstance(pool, bool):
        return CodeAlignmentPool(pool), True
    raise TypeError(f"pool must be a CodeAlignmentPool, a worker count or None, got {type(pool).__name__}")


# =====================================================================================================================
# sequences and path metrics (numpy only)
# =====================================================================================================================
def _sanitize_table() -> bytes:
    table = bytearray(b"X" * 256)
    for b in range(128):
        ch = chr(b).upper()
        if ch in _BIOTITE_ALPHABET:
            table[b] = ord(ch)
    return bytes(table)


_SANITIZE = _sanitize_table()
_STANDARD_BYTES = STANDARD_AMINO_ACIDS.encode("ascii")


def sanitized_bytes(sequence: str) -> bytes:
    """``alignment.sanitize_sequence(sequence)`` as ASCII bytes, for the normalised sequences Stage 2 sees (no
    surrounding whitespace): every residue upper-cased and anything outside the biotite protein alphabet made ``X``,
    one byte per residue (a non-ASCII character becomes ``X``)."""
    return sequence.encode("ascii", "replace").translate(_SANITIZE)


def nonstandard_count(sequence: str) -> int:
    """Residues outside the 20 standard amino acids (S13, S15)."""
    return len(sequence.encode("ascii", "replace").translate(None, _STANDARD_BYTES))


def path_columns(path: np.ndarray, path_off: np.ndarray, q_bytes: np.ndarray, t_bytes: np.ndarray,
                 t_starts: np.ndarray) -> Dict[str, np.ndarray]:
    """S12 column tallies of K forward paths at once (vectorised over every column of every path).

    ``path`` int [P, 2] (query i, target j; 0-based, -1 = gap) with path k at ``path[path_off[k]:path_off[k + 1]]``;
    ``q_bytes`` the sanitised query as uint8; ``t_bytes`` the sanitised targets concatenated, target k starting at
    ``t_starts[k]``. Returns int64 [K] arrays ``aln_len``, ``n_ident``, ``n_aligned`` (pairs), ``mismatch``,
    ``gap_open`` (maximal gap runs, each side counted separately), ``q_aligned`` / ``t_aligned`` (columns with a
    query / target residue) and the 1-based bounds ``q_start``, ``q_end``, ``t_start``, ``t_end`` (0 for an empty
    path). Equal, path by path, to :func:`foldmatch.search.swkern.path_metrics`."""
    path = np.asarray(path, np.int64).reshape(-1, 2)
    path_off = np.asarray(path_off, np.int64)
    k = len(path_off) - 1
    lens = np.diff(path_off)
    seg = np.repeat(np.arange(k), lens)
    qi, tj = path[:, 0], path[:, 1]
    q_gap, t_gap = qi < 0, tj < 0
    both = ~q_gap & ~t_gap
    ident = np.zeros(len(path), bool)
    if both.any():
        ident[both] = q_bytes[qi[both]] == t_bytes[np.asarray(t_starts, np.int64)[seg[both]] + tj[both]]

    def count(mask):
        return np.bincount(seg, weights=mask, minlength=k).astype(np.int64)

    nonempty = lens > 0
    head = np.zeros(len(path), bool)
    head[path_off[:-1][nonempty]] = True
    q_open = q_gap & (head | ~np.r_[False, q_gap[:-1]])
    t_open = t_gap & (head | ~np.r_[False, t_gap[:-1]])
    out = dict(aln_len=lens.astype(np.int64), n_ident=count(ident), n_aligned=count(both),
               gap_open=count(q_open) + count(t_open), q_aligned=count(~q_gap), t_aligned=count(~t_gap))
    out["mismatch"] = out["n_aligned"] - out["n_ident"]
    big = np.int64(1) << 62
    starts = path_off[:-1][nonempty]
    for name, idx, gap, aligned in (("q", qi, q_gap, out["q_aligned"]), ("t", tj, t_gap, out["t_aligned"])):
        lo, hi = np.zeros(k, np.int64), np.zeros(k, np.int64)
        if starts.size:
            lo[nonempty] = np.minimum.reduceat(np.where(gap, big, idx), starts)
            hi[nonempty] = np.maximum.reduceat(np.where(gap, -1, idx), starts)
        has = aligned > 0
        out[f"{name}_start"] = np.where(has, lo + 1, 0)
        out[f"{name}_end"] = np.where(has, hi + 1, 0)
    return out


def _gapped(idx: np.ndarray, seq: np.ndarray) -> str:
    out = np.full(len(idx), ord("-"), np.uint8)
    res = idx >= 0
    out[res] = seq[idx[res]]
    return out.tobytes().decode("ascii")


class _PathStrings:
    """The CIGAR and gapped-string columns of many paths at once (``path`` int [P, 2] with path k at
    ``path[path_off[k]:path_off[k + 1]]``): per path the same strings as :func:`swkern.cigar_from_path` and
    :func:`_gapped` of its segment, from one vectorised pass over all the columns. ``q_bytes`` the sanitised query,
    ``t_bytes`` the sanitised targets concatenated (target k from ``t_starts[k]``)."""

    def __init__(self, path, path_off, q_bytes, t_bytes, t_starts, *, cigar: bool, qaln: bool, taln: bool):
        path = np.asarray(path).reshape(-1, 2)
        self.path_off = np.asarray(path_off, np.int64)
        self.cigar_tokens = self.run_starts = self.qaln = self.taln = None
        if cigar:
            ops = swkern.path_ops(path)
            boundary = np.ones(len(ops), bool)
            if len(ops) > 1:
                boundary[1:] = ops[1:] != ops[:-1]
            heads = self.path_off[:-1][np.diff(self.path_off) > 0]
            boundary[heads] = True                          # every path starts a run
            starts = np.flatnonzero(boundary)
            runs = np.diff(np.append(starts, len(ops)))
            self.run_starts = starts
            self.cigar_tokens = [f"{r}{chr(o)}" for r, o in zip(runs.tolist(), ops[starts].tolist())]
        if qaln or taln:
            qi, tj = path[:, 0], path[:, 1]
            if qaln:
                g = np.full(len(path), ord("-"), np.uint8)
                res = qi >= 0
                g[res] = q_bytes[qi[res]]
                self.qaln = g.tobytes()
            if taln:
                g = np.full(len(path), ord("-"), np.uint8)
                res = tj >= 0
                seg = np.repeat(np.arange(len(self.path_off) - 1), np.diff(self.path_off))
                g[res] = t_bytes[np.asarray(t_starts, np.int64)[seg[res]] + tj[res]]
                self.taln = g.tobytes()

    def cigar(self, lo: int, hi: int) -> str:
        if hi <= lo:
            return ""
        a, b = np.searchsorted(self.run_starts, (lo, hi)).tolist()
        return "".join(self.cigar_tokens[a:b])


# =====================================================================================================================
# the aligner
# =====================================================================================================================
class _Query:
    """One query of a batch: its encoding rows, candidates and the results of both rounds. ``q90_preset`` (the
    in-memory API's reused Q90; fm-search never sets it) replaces the panel pass's Q90 in :func:`_statistics`."""
    __slots__ = ("qid", "off", "n", "seq", "cand_ids", "cand_emb", "cand_off", "cand_len", "s_f", "s_r", "skipped",
                 "panel_f", "panel_r", "q90", "q90_preset", "s", "s_prime", "lne", "bits", "surv", "parts", "inside",
                 "r1_left", "r2_left")

    def __init__(self, qid, off, n, seq, cand_ids, cand_emb, inside: bool):
        self.qid, self.off, self.n, self.seq = qid, off, n, seq
        self.cand_ids, self.cand_emb = cand_ids, cand_emb
        self.inside = inside           # the query side of S13
        self.panel_f = self.panel_r = None
        self.q90 = self.q90_preset = None
        self.parts: list = []
        self.r1_left = self.r2_left = 0


def _log_threshold(max_evalue) -> Optional[float]:
    """``ln(max_evalue)``, ``-inf`` for 0, or None for no E filter (None or +inf)."""
    if max_evalue is None:
        return None
    try:
        value = float(max_evalue)
    except (TypeError, ValueError):
        raise ValueError(f"max_evalue must be a number or None, got {max_evalue!r}") from None
    if math.isnan(value) or value < 0:
        raise ValueError(f"max_evalue must be >= 0 (or None / inf for no E-value filter), got {max_evalue!r}")
    if value == math.inf:
        return None
    return -math.inf if value == 0 else math.log(value)


def _check_fraction(name: str, value) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number in [0, 1], got {value!r}") from None
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return v


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    return int(value)


def align_candidates_esm_codes(
        query_index,
        prefilter_results: Mapping[str, Tuple[Sequence[str], Sequence[float]]],
        code_store,
        fetch_subject_sequences,
        prepared,
        db_residues: int,
        pool,
        *,
        query_sequences: Mapping[str, str],
        min_seq_identity: float = 0.0,
        min_coverage: float = 0.0,
        max_evalue: Optional[float] = 1e-3,
        output_needs,
        block_floats: int = swkern.DEFAULT_BLOCK_FLOATS,
        task_cells: int = DEFAULT_TASK_CELLS,
        max_pair_cells: int = swkern.DEFAULT_MAX_PAIR_CELLS,
        query_batch: int = DEFAULT_QUERY_BATCH,
        panel_policy: str = "auto",
        stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[Hit]]:
    """esm-codes Stage 2 (module docstring): ``{query_id: [Hit, ...]}`` in ``prefilter_results`` order, each list
    sorted by S descending, then the embedding score descending, then the target id (S14).

    Args:
        query_index: the run's :class:`~foldmatch.search.query_encodings.QueryEncodingIndex` (``entries``,
            ``memmap()``, ``memmap_args()``). Every query in ``prefilter_results`` must have an encoding whose length
            and ``seq_sha1`` match ``query_sequences``; queries are processed in memmap order.
        prefilter_results: Stage-1 output ``{query_id: ([target_ids], [embedding scores])}``.
        code_store: the database's :class:`~foldmatch.search.residue_code_store.ResidueCodeStore` (complete;
            ``lookup_rows()`` by id, its ``.bin`` mapped by the workers).
        fetch_subject_sequences: ``ids -> {id: sequence}`` (``SequenceStore.fetch``), called once per query with
            survivors, for its survivors only; every survivor's sequence must be there, with as many residues as its
            codes.
        prepared: the :class:`~foldmatch.search.scoring_system.PreparedSystem` of the database's system.
        db_residues: N, the database's residue count (manifest ``total_residues``); E-values need N > 0.
        pool: a :class:`CodeAlignmentPool` (reused, not closed), a worker count (a pool for this call only) or
            ``None`` (in-process). Its spawn workers re-import the main module: a script that calls this function
            with a pool must guard its entry point with ``if __name__ == "__main__":``. A worker that ends without
            returning its task (killed, even while it writes its answer, or unable to start) raises
            :class:`WorkerPoolError`.
        query_sequences: ``{query_id: sequence}`` (normalised here, S15), for identity, the strings and S13.
        min_seq_identity / min_coverage: keep a hit only if ``fident >= min_seq_identity`` and
            ``min(qcov, tcov) >= min_coverage`` (D8: both 0 under esm-codes).
        max_evalue: survivors are ``ln E <= ln(max_evalue)``; ``None`` or ``inf`` traces every candidate.
        output_needs: an :class:`OutputNeeds` or the ``--format-output`` field names: the strings are built only for
            the requested columns, and the panel policy looks at the E-value columns.
        block_floats / max_pair_cells: kernel blocking (``swkern``); a pair above ``max_pair_cells`` cells is skipped
            (no score, no hit) and counted.
        task_cells / query_batch: task-size cap and queries per batch (scheduling only; the output does not depend
            on them).
        panel_policy: ``"auto"`` (D11) skips the panel pass when there is no finite ``max_evalue`` and no
            evalue / bits / q90 / rawadj column: hits are still ranked by S, and those columns render empty;
            ``"always"`` runs it; ``"never"`` skips it and refuses a finite ``max_evalue``.
        stats: a dict to receive the run's counters (also logged once at INFO): pairs, survivors, tasks, workers,
            the per-query Q90, the fully degenerate queries (S13b) and the calibrated-domain counts (S13); in the
            profiling mode (``FOLDMATCH_STAGE2_PROFILE=1``, :mod:`~foldmatch.search.stage2_profile`) also
            ``stats["profile"]``, the time breakdown of the parent and the workers (the hits do not change).
    """
    t_start = time.perf_counter()
    prof = stage2_profile.Stage2Profile() if stage2_profile.profiling_enabled() else None
    needs = OutputNeeds.coerce(output_needs)
    min_seq_identity = _check_fraction("min_seq_identity", min_seq_identity)
    min_coverage = _check_fraction("min_coverage", min_coverage)
    ln_max = _log_threshold(max_evalue)
    block_floats = _positive_int("block_floats", block_floats)
    task_cells = _positive_int("task_cells", task_cells)
    max_pair_cells = _positive_int("max_pair_cells", max_pair_cells)
    query_batch = _positive_int("query_batch", query_batch)
    if isinstance(db_residues, bool) or not isinstance(db_residues, (int, np.integer)) or db_residues < 0:
        raise ValueError(f"db_residues must be an int >= 0 (the database's total residues), got {db_residues!r}")
    db_residues = int(db_residues)
    if panel_policy not in PANEL_POLICIES:
        raise ValueError(f"panel_policy must be one of {PANEL_POLICIES}, got {panel_policy!r}")
    if panel_policy == "never" and ln_max is not None:
        raise ValueError("panel_policy='never' cannot filter by E-value: pass max_evalue=None (or inf)")
    need_panel = panel_policy == "always" or (panel_policy == "auto" and (ln_max is not None or needs.significance))

    system = prepared.system
    spec = prepared.for_worker()
    kernel = swkern.load()
    run = _Run(spec, needs, need_panel, ln_max, min_seq_identity, min_coverage, db_residues, task_cells)
    run.prof = prof
    results: Dict[str, List[Hit]] = {qid: [] for qid in prefilter_results}
    if prof is not None:
        t_phase = time.perf_counter()
        prof.add("setup", t_phase - t_start)
    queries = _collect_queries(query_index, prefilter_results, query_sequences, run)
    if prof is not None:
        prof.add("collect", time.perf_counter() - t_phase)
    if queries and need_panel and db_residues <= 0:
        raise ValueError("E-values need a non-empty database (db_residues > 0), but the database has "
                         f"{db_residues} residues; pass max_evalue=None and panel_policy='never' to rank by S only")
    logger.info(
        f"esm-codes Stage 2: system {system.name} (digest {system.digest()}, calibration {system.calibration_version}, "
        f"bundle {system.bundle_repo}@{system.bundle_revision}), kernel {kernel.info()}, N = {db_residues} database "
        f"residues, {len(prefilter_results)} queries ({len(queries)} to align), panel "
        f"{'on' if need_panel else 'skipped'} (policy {panel_policy})")
    pool, owned = _as_pool(pool)
    try:
        if queries:
            _check_code_store(code_store)
            manifest = code_store.manifest()
            init = _WorkerInit(isa=kernel.isa, spec=spec,
                               codes=(str(code_store.bin_path), int(manifest["total_residues"]),
                                      int(manifest["code_bytes"])),
                               queries=tuple(query_index.memmap_args()), block_floats=block_floats,
                               max_pair_cells=max_pair_cells, profile=prof is not None)
            if need_panel:
                _codes, panel_offsets = spec.load_panel()
                run.set_panel(panel_offsets)
            _Dataflow(queries, run, pool, init, code_store, fetch_subject_sequences, results, query_batch).execute()
    except BaseException:
        if owned:
            pool.close(terminate=True)
        raise
    if owned:
        if prof is not None:
            t_phase = time.perf_counter()
        pool.close()
        if prof is not None:
            prof.add("pool_close", time.perf_counter() - t_phase)
    if prof is not None:
        t_phase = time.perf_counter()
    run.finish(results, time.perf_counter() - t_start, max_pair_cells, stats)
    if prof is not None:
        prof.add("finish", time.perf_counter() - t_phase)
        summary = prof.summary(run.workers)
        logger.info(stage2_profile.Stage2Profile.log_line(summary))
        if stats is not None:
            stats["profile"] = summary
    return results


def _check_code_store(code_store) -> None:
    """The workers map the ``.bin`` with the manifest's shape; :meth:`open_memmap` checks its size first."""
    codes = code_store.open_memmap()
    del codes


class _Run:
    """Counters and settings of one :func:`align_candidates_esm_codes` call."""

    def __init__(self, spec, needs, need_panel, ln_max, min_id, min_cov, db_residues, task_cells):
        self.spec, self.needs, self.need_panel, self.ln_max = spec, needs, need_panel, ln_max
        self.min_id, self.min_cov, self.db_residues, self.task_cells = min_id, min_cov, db_residues, task_cells
        self.domain = spec.calibrated_domain
        self.panel_pairs = None
        self.panel_lengths: List[int] = []
        self.panel_residues = 0
        self.queries = self.no_candidates = 0
        self.degenerate: List[str] = []
        self.batches = self.round1_tasks = self.round2_tasks = self.workers = 0
        self.candidate_pairs = self.panel_pair_count = self.skipped_pairs = self.survivors = 0
        self.largest_skipped = (0, 0)  # (query length, target length) of the largest skipped pair
        self.q90: Dict[str, float] = {}
        self.query_domain = dict(aligned=0, short=0, long=0, nonstandard=0)
        self.hit_domain = dict(hits=0, ecal0=0, query_outside=0, target_long=0, target_nonstandard=0,
                               target_low_distinct=0)
        self.prof: Optional[stage2_profile.Stage2Profile] = None     # profiling mode only

    def query_inside(self, seq: str) -> bool:
        """The query side of S13 (length, non-standard fraction), counted for the once-per-run warning."""
        d, qd, n = self.domain, self.query_domain, len(seq)
        short, long = n < d.query_min_length, n > d.query_max_length
        nonstandard = nonstandard_count(seq) / n > d.max_nonstandard_fraction
        qd["aligned"] += 1
        qd["short"] += int(short)
        qd["long"] += int(long)
        qd["nonstandard"] += int(nonstandard)
        return not (short or long or nonstandard)

    def set_panel(self, offsets: np.ndarray):
        offsets = np.asarray(offsets, np.int64)
        lengths = np.diff(offsets)
        self.panel_pairs = np.column_stack((offsets[:-1], lengths)).astype(np.int64)
        self.panel_lengths = lengths.tolist()
        self.panel_residues = int(lengths.sum())

    def finish(self, results, seconds: float, max_pair_cells: int, stats: Optional[dict]):
        qd, hd = self.query_domain, self.hit_domain
        logger.info(
            f"esm-codes Stage 2 done in {seconds:.2f}s: {self.candidate_pairs} candidate pairs"
            f"{f' and {self.panel_pair_count} panel pairs' if self.need_panel else ''} scored in "
            f"{self.round1_tasks} round-1 tasks, {self.survivors} survivors traced back in {self.round2_tasks} "
            f"round-2 tasks ({self.batches} batches, {self.workers or 'no'} worker processes); {hd['hits']} hits, "
            f"{hd['hits'] - hd['ecal0']} inside the calibrated domain (S13); queries: {qd['aligned']} aligned, "
            f"{self.no_candidates} without candidates, {len(self.degenerate)} fully degenerate (S13b, no hits); "
            f"{self.skipped_pairs} pairs skipped above max_pair_cells={max_pair_cells}")
        if self.skipped_pairs:
            n, m = self.largest_skipped
            logger.warning(
                f"esm-codes Stage 2: {self.skipped_pairs} candidate pair(s) skipped because their similarity matrix "
                f"(query length x target length) exceeds max_pair_cells={max_pair_cells} cells (the largest: {n} x "
                f"{m}); they get no score and no hit")
        outside = qd["short"] + qd["long"] + qd["nonstandard"]
        if outside or hd["ecal0"] or self.degenerate:
            d = self.domain
            logger.warning(
                "esm-codes: E-values are calibrated only inside the calibrated domain (S13: queries of "
                f"{d.query_min_length}-{d.query_max_length} aa, targets up to {d.target_max_length} aa, at most "
                f"{d.max_nonstandard_fraction:.0%} non-standard residues, targets with at least "
                f"{d.target_min_distinct_codes} distinct codes); outside it hits are reported with ecal=0. This run: "
                f"{qd['short']} queries shorter than {d.query_min_length} aa, {qd['long']} longer than "
                f"{d.query_max_length} aa, {qd['nonstandard']} with too many non-standard residues; {hd['ecal0']} of "
                f"{hd['hits']} hits with ecal=0 ({hd['query_outside']} for the query, {hd['target_long']} target too "
                f"long, {hd['target_nonstandard']} target non-standard, {hd['target_low_distinct']} target with too "
                f"few distinct codes); {len(self.degenerate)} fully degenerate queries (one residue, or all encoding "
                f"rows identical) report no hits (S13b)"
                + (f": {', '.join(self.degenerate[:_EXAMPLES])}" if self.degenerate else ""))
        if stats is not None:
            stats.update(
                queries=self.queries, queries_without_candidates=self.no_candidates,
                degenerate_queries=list(self.degenerate), panel=self.need_panel, batches=self.batches,
                round1_tasks=self.round1_tasks, round2_tasks=self.round2_tasks, workers=self.workers,
                candidate_pairs=self.candidate_pairs, panel_pairs=self.panel_pair_count,
                skipped_pairs=self.skipped_pairs, survivors=self.survivors, q90=dict(self.q90),
                query_domain=dict(qd), hit_domain=dict(hd), hits=sum(len(h) for h in results.values()))


def _is_degenerate(q16: np.ndarray) -> bool:
    """S13b: one residue, or every q fp16 row bitwise identical (then S_f = S_r for every target)."""
    if len(q16) < 2:
        return True
    rows = np.ascontiguousarray(q16).view(np.uint16)
    return bool(np.all(rows == rows[0]))


def _check_query_sequence(label: str, seq: str, length: int, sha1: Optional[bytes], *, rows: str = "encoding") -> str:
    """S15 and the binding of a sequence to its rows: ``seq`` normalised (``ValueError`` naming ``label`` when it
    cannot be), with ``length`` residues (the rows of its ``rows``, "encoding" or "codes") and, unless ``sha1`` is
    None, that seq_sha1. Returns the normalised sequence."""
    try:
        seq = normalize_sequence(seq)                      # S15 (a no-op for the run's normalised sequences)
    except ValueError as e:
        raise ValueError(f"{label}: {e} (S15)") from e
    if len(seq) != length:
        raise ValueError(f"{label}: its sequence has {len(seq)} residues, its {rows} {length} rows")
    if sha1 is not None and seq_sha1(seq) != sha1:
        raise ValueError(f"{label}: its sequence is not the one its {rows} was computed from (seq_sha1 differs)")
    return seq


def _check_query_rows(label: str, q16: np.ndarray) -> None:
    """S5: a query encoding must be finite."""
    if not np.all(np.isfinite(q16)):
        raise ValueError(f"{label}: its encoding contains NaN or Inf (S5)")


def _collect_queries(query_index, prefilter_results, query_sequences, run: _Run) -> List[_Query]:
    """The queries to align, in memmap order: checked against their encodings; those without candidates and the
    fully degenerate ones (S13b) left out (and counted)."""
    entries = query_index.entries
    memmap = None
    out: List[_Query] = []
    for qid, value in prefilter_results.items():
        run.queries += 1
        subject_ids, emb_scores = value
        subject_ids, emb_scores = list(subject_ids), [float(s) for s in emb_scores]
        if len(subject_ids) != len(emb_scores):
            raise ValueError(f"query {qid!r}: {len(subject_ids)} candidate ids but {len(emb_scores)} scores")
        entry = entries.get(qid)
        if entry is None:
            raise ValueError(f"query {qid!r} has no query encoding in {query_index.path} (the ESM3 pass did not "
                             "encode it)")
        seq = query_sequences.get(qid)
        if seq is None:
            raise ValueError(f"query {qid!r} has no sequence")
        seq = _check_query_sequence(f"query {qid!r}", seq, entry.length, bytes(entry.seq_sha1))
        if not subject_ids:
            run.no_candidates += 1
            continue
        if memmap is None:
            memmap = query_index.memmap()
        q16 = memmap[entry.offset:entry.offset + entry.length]
        _check_query_rows(f"query {qid!r}", q16)
        if _is_degenerate(q16):
            run.degenerate.append(qid)
            continue
        out.append(_Query(qid, int(entry.offset), int(entry.length), seq, subject_ids, emb_scores,
                          run.query_inside(seq)))
    out.sort(key=lambda q: q.off)
    return out


class _Batch:
    """One batch of queries in the dataflow: its round-1 task size, the queries not finished yet, its profile
    rounds."""
    __slots__ = ("index", "queries", "target", "open", "r1_round", "r2_round", "r1_left", "r2_left", "sequences")

    def __init__(self, index: int, queries: List[_Query]):
        self.index, self.queries = index, queries
        self.target = 0
        self.open = len(queries)
        self.r1_round = self.r2_round = None
        self.r1_left = self.r2_left = 0
        self.sequences: Dict[str, str] = {}      # the batch's survivor sequences fetched so far (as one batch fetch)


class _Dataflow:
    """Stage 2 of one call as a dataflow on a :class:`_Session` instead of two barriers per batch:

    * a batch's round-1 tasks (panel and candidate chunks of every query, longest first) are queued when the batch
      is opened (code lookup, task plan); the next batch is opened, at most two at a time, while the workers still
      have this one's tasks, so its lookup and plan overlap their work;
    * a query whose round-1 tasks are all back gets its statistics (S, Q90, ln E, survivors) at once, its survivors'
      sequences, and its round-2 tasks, queued ahead of any round-1 task;
    * a query whose round-2 tasks are all back gets its hits at once (``_hits``), and its paths are released: the
      parent holds the round-2 payload of the queries in flight only (at most the session's window of tasks), not of
      a whole batch, and builds hits while the workers compute;
    * a batch that needs more workers than the session has (the pool sized by default: more work than any batch
      before; or an in-process session and a batch with more than one worker's share) is opened once the workers are
      idle, on a session of the grown pool (at least twice the workers, up to the budget; :meth:`_grow`), so a
      small first batch does not keep the whole call in-process or on a few workers.

    Scheduling only: every pair is the same task function on the same worker setup, so the output is the same, bit for
    bit, as with any other order, task size or worker count (S16)."""

    def __init__(self, queries: List[_Query], run: _Run, pool: CodeAlignmentPool, init: _WorkerInit, code_store,
                 fetch_subject_sequences, results: Dict[str, List[Hit]], query_batch: int):
        self.run, self.pool, self.init = run, pool, init
        self.code_store, self.fetch, self.results = code_store, fetch_subject_sequences, results
        self.pending = [queries[b0:b0 + query_batch] for b0 in range(0, len(queries), query_batch)]
        self.pending.reverse()                       # pop() gives the next batch
        self.round1: deque = deque()                 # (fn, task, tag, rnd) to submit, low priority
        self.round2: deque = deque()                 # high priority
        self.open_batches: List[_Batch] = []
        self.tid = 0
        self.session: Optional[_Session] = None

    def _cells(self, batch_queries) -> int:
        run = self.run
        return sum(q.n * ((run.panel_residues if run.need_panel else 0) + int(q.cand_len.sum()))
                   for q in batch_queries)

    def execute(self):
        run, prof = self.run, self.run.prof
        first = self._lookup(self.pending.pop())
        cells = self._cells(first)
        self._enter_session(cells, self._round1_tasks_estimate(first, cells))
        staged = None            # (batch, cells) of a batch waiting for the workers to be idle, to grow the pool
        try:
            self._open(first, cells)
            while True:
                session = self.session
                if (staged is None and self.pending and len(self.open_batches) < 2
                        and len(self.round1) < 4 * session.window):
                    q = self._lookup(self.pending.pop())
                    staged = self._open_or_stage(q, self._cells(q))
                while not session.full and (self.round2 or self.round1):
                    fn, task, tag, rnd = (self.round2 or self.round1).popleft()
                    if prof is not None:
                        prof.round_started(rnd)
                    session.submit(fn, task, tag, rnd)
                if session.idle:
                    if self.open_batches:                   # every open query has a task in flight or queued
                        raise InternalError(f"esm-codes Stage 2: {sum(b.open for b in self.open_batches)} queries "
                                            "left unfinished with no task in flight")
                    if staged is None:
                        if not self.pending:
                            break
                        q = self._lookup(self.pending.pop())
                        staged = self._open_or_stage(q, self._cells(q))
                    if staged is not None:
                        self._grow(*staged)
                        self._open(*staged)
                        staged = None
                    continue
                tag, res = session.next()
                if prof is not None:
                    res = prof.received(res, tag[1].r1_round if tag[0] == 1 else tag[1].r2_round)
                if tag[0] == 1:
                    self._round1_result(tag, res)
                else:
                    self._round2_result(tag, res)
        except BaseException as exc:
            self._exit_session(exc)
            raise
        self._exit_session(None)

    # ---------------------------------------------------------------------------------------------------- sessions
    def _enter_session(self, cells: int, tasks: int) -> None:
        session = self.pool.session(self.init, cells, tasks, self.run.prof)
        session.__enter__()
        self.session = session

    def _exit_session(self, exc: Optional[BaseException]) -> None:
        session, self.session = self.session, None
        if session is not None:
            self.run.workers = max(self.run.workers, self.pool.processes)
            session.__exit__(None if exc is None else type(exc), exc, None)

    def _open_or_stage(self, batch: List[_Query], cells: int):
        """Open ``batch`` on the current session, or return it as ``(batch, cells)`` when it needs a larger pool
        (:meth:`_needs_growth`): it is then opened by :meth:`_grow` once the session's tasks are done."""
        if self._needs_growth(batch, cells):
            return batch, cells
        self._open(batch, cells)
        return None

    def _needs_growth(self, batch: List[_Query], cells: int) -> bool:
        """Whether ``batch`` needs more workers than the session has: an in-process session whose pool would start
        workers for this batch (as :meth:`CodeAlignmentPool.session` decides at the first batch), or a pool sized by
        default that plans more workers for this batch than it has."""
        pool, session = self.pool, self.session
        if pool.serial:
            return False
        want = pool.plan_workers(cells)
        if session.in_process:
            return min(want, self._round1_tasks_estimate(batch, cells)) > 1
        return want > session.workers

    def _grow(self, batch: List[_Query], cells: int) -> None:
        """A new session for ``batch`` once the current one is idle, on a pool grown to at least twice the
        session's workers (at most the budget; geometric, so a call restarts its pool only a few times)."""
        workers = self.session.workers
        self._exit_session(None)
        self._enter_session(max(int(cells), 2 * workers * self.pool.min_worker_cells),
                            max(2, self._round1_tasks_estimate(batch, cells)))

    # ---------------------------------------------------------------------------------------------------- batches
    def _lookup(self, batch: List[_Query]) -> List[_Query]:
        """The candidates' code rows by id (the .bin order depends on the build's ranks)."""
        prof = self.run.prof
        if prof is not None:
            t0 = time.perf_counter()
        offsets, lengths = self.code_store.lookup_rows([tid for q in batch for tid in q.cand_ids])
        start = 0
        for q in batch:
            end = start + len(q.cand_ids)
            q.cand_off, q.cand_len = offsets[start:end], lengths[start:end]
            start = end
        if prof is not None:
            prof.add("lookup", time.perf_counter() - t0)
        return batch

    def _round1_tasks_estimate(self, batch: List[_Query], cells: int) -> int:
        """How many round-1 tasks the first batch will have (for the in-process decision of a one-task batch)."""
        if len(batch) > 1 or self.run.need_panel:
            return 2
        target = target_task_cells(cells, self.pool.plan_workers(cells), self.run.task_cells)
        return len(plan_chunks(batch[0].n, batch[0].cand_len.tolist(), target))

    def _open(self, batch_queries: List[_Query], cells: int):
        run, prof, session = self.run, self.run.prof, self.session
        if prof is not None:
            t0 = time.perf_counter()
        b = _Batch(run.batches, batch_queries)
        run.batches += 1
        workers = session.workers if session.in_process else min(self.pool.plan_workers(cells), session.workers)
        b.target = target = target_task_cells(cells, workers, run.task_cells)
        tasks, costs = [], []
        panel_chunks: Dict[int, List[Tuple[int, int]]] = {}
        for qi, q in enumerate(batch_queries):
            k = len(q.cand_ids)
            q.s_f = np.full(k, np.nan, np.float32)
            q.s_r = np.full(k, np.nan, np.float32)
            q.skipped = np.zeros(k, bool)
            q.r1_left = 0
            if run.need_panel:
                p = len(run.panel_lengths)
                q.panel_f = np.full(p, np.nan, np.float32)
                q.panel_r = np.full(p, np.nan, np.float32)
                chunks = panel_chunks.get(q.n)
                if chunks is None:
                    chunks = panel_chunks[q.n] = plan_chunks(q.n, run.panel_lengths, target)
                for k0, k1 in chunks:
                    pairs = run.panel_pairs[k0:k1]
                    tasks.append(((self._next_tid(), _PANEL, q.off, q.n, pairs), (1, b, qi, _PANEL, k0, k1)))
                    costs.append(q.n * int(pairs[:, 1].sum()))
                    q.r1_left += 1
                run.panel_pair_count += p
            for k0, k1 in plan_chunks(q.n, q.cand_len.tolist(), target):
                pairs = np.column_stack((q.cand_off[k0:k1], q.cand_len[k0:k1]))
                tasks.append(((self._next_tid(), _CODES, q.off, q.n, pairs), (1, b, qi, _CODES, k0, k1)))
                costs.append(q.n * int(pairs[:, 1].sum()))
                q.r1_left += 1
            run.candidate_pairs += k
        run.round1_tasks += len(tasks)
        b.r1_left = len(tasks)
        if prof is not None:
            prof.add("plan_r1", time.perf_counter() - t0)
            b.r1_round = prof.begin_round("round1", min(workers, len(tasks)))
        for task, tag in _lpt(tasks, costs):
            self.round1.append((_round1_task, task, tag, b.r1_round))
        self.open_batches.append(b)
        for qi, q in enumerate(batch_queries):        # a query without round-1 tasks (no candidates: never here)
            if q.r1_left == 0:
                self._statistics_and_round2(b, qi)

    def _next_tid(self) -> int:
        self.tid += 1
        return self.tid - 1

    def _close_query(self, b: _Batch):
        b.open -= 1
        if b.open == 0:
            self.open_batches.remove(b)
            prof = self.run.prof
            if prof is not None and b.r2_round is not None:
                prof.add("round2", prof.end_round(None, self._round_workers(), b.r2_round))

    def _round_workers(self) -> int:
        return 1 if self.session.in_process else self.session.workers

    # ---------------------------------------------------------------------------------------------------- round 1
    def _round1_result(self, tag, res):
        prof = self.run.prof
        if prof is not None:
            tc = time.perf_counter()
        _kind, b, qi, source, k0, k1 = tag
        tid, s_f, s_r, skipped = res
        q = b.queries[qi]
        if source == _PANEL:
            q.panel_f[k0:k1], q.panel_r[k0:k1] = s_f, s_r
            if np.any(skipped):
                raise ValueError(f"query {q.qid!r} ({q.n} residues) is too long for the panel pass: its similarity "
                                 f"with a panel member exceeds max_pair_cells={self.init.max_pair_cells} cells")
        else:
            q.s_f[k0:k1], q.s_r[k0:k1], q.skipped[k0:k1] = s_f, s_r, skipped
        q.r1_left -= 1
        b.r1_left -= 1
        if prof is not None:
            prof.add("consume_r1", time.perf_counter() - tc)
            if b.r1_left == 0:
                prof.add("round1", prof.end_round(None, self._round_workers(), b.r1_round))
        if q.r1_left == 0:
            self._statistics_and_round2(b, qi)

    def _statistics_and_round2(self, b: _Batch, qi: int):
        run, prof = self.run, self.run.prof
        q = b.queries[qi]
        if prof is not None:
            t0 = time.perf_counter()
        _statistics(q, run)
        q.panel_f = q.panel_r = None
        if prof is not None:
            prof.add("statistics", time.perf_counter() - t0)
        if not q.surv.size:
            self._close_query(b)
            return
        if prof is not None:
            t0 = time.perf_counter()
        # the sequences of this query's survivors not fetched for the batch yet (queries of a batch share targets)
        known = b.sequences
        surv_ids = [q.cand_ids[k] for k in q.surv.tolist()]
        wanted = {t for t in surv_ids if t not in known}
        if wanted:
            fetched = self.fetch(wanted)
            missing = sorted(t for t in wanted if t not in fetched)
            if missing:
                raise ValueError(f"{len(missing)} target(s) have residue codes but no sequence in the sequence store "
                                 f"(first: {', '.join(missing[:_EXAMPLES])}): the code store and the database "
                                 "disagree")
            known.update((t, fetched[t]) for t in wanted)
        t_seqs = [known[t] for t in surv_ids]
        ln_l = q.cand_len[q.surv].tolist()
        bad = [t for t, x, m in zip(surv_ids, t_seqs, ln_l) if len(x) != m]
        if bad:
            raise ValueError(f"{len(bad)} target(s) have residue codes of another length than their stored sequence "
                             f"(first: {', '.join(bad[:_EXAMPLES])}): the code store and the database disagree")
        if prof is not None:
            t1 = time.perf_counter()
            prof.add("fetch", t1 - t0)
        # round-2 tasks: the survivors in chunks of the batch's task size, longest first, ahead of round 1; each
        # carries its sequences, so the worker also returns the path metrics and strings the output needs
        q.parts = []
        needs = run.needs
        want = (needs.cigar, needs.qaln, needs.taln, needs.tseq)
        off, ln = q.cand_off[q.surv], q.cand_len[q.surv]
        tasks, costs = [], []
        for k0, k1 in plan_chunks(q.n, ln_l, b.target):
            pairs = np.column_stack((off[k0:k1], ln[k0:k1]))
            tasks.append(((self._next_tid(), q.off, q.n, pairs, q.seq, t_seqs[k0:k1], want), (2, b, qi, k0, k1)))
            costs.append(q.n * int(pairs[:, 1].sum()))
        q.r2_left = len(tasks)
        b.r2_left += len(tasks)
        run.round2_tasks += len(tasks)
        if prof is not None:
            prof.add("plan_r2", time.perf_counter() - t1)
            if b.r2_round is None:
                b.r2_round = prof.begin_round("round2", self._round_workers())
        for task, tag in _lpt(tasks, costs):
            self.round2.append((_round2_task, task, tag, b.r2_round))

    # ---------------------------------------------------------------------------------------------------- round 2
    def _round2_result(self, tag, res):
        run, prof = self.run, self.run.prof
        if prof is not None:
            tc = time.perf_counter()
        _kind, b, qi, k0, k1 = tag
        tid, scores, ends, columns, end_ok, nonstd, distinct, skipped, strings = res
        q = b.queries[qi]
        _check_round2(q, k0, k1, scores, skipped)
        part = _round2_part(k0, ends, columns, end_ok, nonstd, distinct, strings)
        q.parts.append(part)
        q.r2_left -= 1
        b.r2_left -= 1
        if prof is not None:
            prof.round2_payload(_part_bytes(part), len(part[5]))
            prof.add("consume_r2", time.perf_counter() - tc)
        if q.r2_left == 0:
            if prof is not None:
                held = sum(_part_bytes(p) for p in q.parts)
            self.results[q.qid] = _hits(q, run)
            if prof is not None:
                prof.round2_payload(-held, -int(q.surv.size))
            self._close_query(b)


def _check_round2(q: _Query, k0: int, k1: int, scores, skipped) -> None:
    """Survivors ``[k0, k1)`` of ``q``: their round-2 traceback scores must be their round-1 S_f bit for bit, and none
    may be skipped (:class:`~foldmatch.errors.InternalError` otherwise)."""
    want = q.s_f[q.surv[k0:k1]]
    if np.any(skipped) or not np.array_equal(np.asarray(scores, np.float32).view(np.uint32),
                                             want.view(np.uint32)):
        bad = np.flatnonzero(np.asarray(scores, np.float32).view(np.uint32) != want.view(np.uint32))
        raise InternalError(
            f"esm-codes Stage 2: the round-2 traceback score of query {q.qid!r} differs from its round-1 S_f "
            f"(targets {[q.cand_ids[int(q.surv[k0 + i])] for i in bad[:_EXAMPLES].tolist()]}: "
            f"{np.asarray(scores)[bad[:_EXAMPLES]].tolist()} vs {want[bad[:_EXAMPLES]].tolist()}); the reported "
            "raw score would not be the one behind the E-value")


def _round2_part(k0: int, ends, columns, end_ok, nonstd, distinct, strings) -> tuple:
    """One round-2 result as the part :func:`_assemble` reads (survivors from ``k0``)."""
    return (k0, np.asarray(ends), np.asarray(columns, np.int64), np.asarray(end_ok, bool),
            np.asarray(nonstd, np.int64), np.asarray(distinct, np.int64), strings)


def _panel_q90(panel_f: np.ndarray, panel_r: np.ndarray, spec) -> float:
    """S10: Q90, the ``panel_quantile`` of the panel scores S = fp64(S_f) - fp64(S_r)."""
    return cs.q90(panel_f.astype(np.float64) - panel_r.astype(np.float64), spec.panel_quantile, spec.quantile_method)


def _statistics(q: _Query, run: _Run):
    """S9-S11 in the parent: S, Q90 (or the query's preset Q90), S', ln E (only with N: ``run.db_residues`` None
    leaves it None), bits; then the survivors."""
    spec = run.spec
    valid = ~q.skipped
    if q.skipped.any():
        run.skipped_pairs += int(q.skipped.sum())
        m = int(q.cand_len[q.skipped].max())
        if q.n * m > run.largest_skipped[0] * run.largest_skipped[1]:
            run.largest_skipped = (q.n, m)
    q.s = q.s_f.astype(np.float64) - q.s_r.astype(np.float64)
    q.s_prime = q.lne = q.bits = None
    if run.need_panel:
        if q.q90_preset is None:
            q.q90 = _panel_q90(q.panel_f, q.panel_r, spec)
        elif q.panel_f is not None:
            raise InternalError(f"esm-codes Stage 2: query {q.qid!r} has both a preset Q90 and panel scores")
        else:
            q.q90 = q.q90_preset
        run.q90[q.qid] = q.q90
        q.s_prime = q.s - q.q90
        q.lne = None if run.db_residues is None else np.full(len(q.s), np.nan)
        q.bits = np.full(len(q.s), np.nan)
        if valid.any():
            if q.lne is not None:
                q.lne[valid] = cs.log_evalue(q.s_prime[valid], q.n, run.db_residues, spec)
            q.bits[valid] = cs.bit_score(q.s_prime[valid], q.n, spec)
    if run.ln_max is None:
        surv = valid
    else:
        surv = valid & (np.nan_to_num(q.lne, nan=np.inf) <= run.ln_max)
    q.surv = np.flatnonzero(surv)
    run.survivors += int(q.surv.size)


def _part_bytes(part) -> int:
    """The round-2 payload of one task result the parent holds (arrays and strings)."""
    n = sum(int(x.nbytes) for x in part[1:6])
    for lst in part[6]:
        if lst is not None:
            n += sum(len(x) for x in lst)
    return n


def _assemble(q: _Query):
    """The round-2 parts of a query in survivor order: ends [S, 2], columns [S, len(_COLUMNS)], end_ok [S],
    non-standard counts [S], distinct [S], and the four string lists (or None)."""
    parts = sorted(q.parts, key=lambda p: p[0])
    s = int(q.surv.size)
    if sum(len(p[5]) for p in parts) != s:
        raise InternalError(f"esm-codes Stage 2: round 2 returned {sum(len(p[5]) for p in parts)} of {s} survivors "
                            f"of query {q.qid!r}")
    ends = np.concatenate([p[1] for p in parts]).reshape(-1, 2)
    columns = np.concatenate([p[2] for p in parts]).reshape(-1, len(_COLUMNS))
    end_ok = np.concatenate([p[3] for p in parts])
    nonstd = np.concatenate([p[4] for p in parts])
    distinct = np.concatenate([p[5] for p in parts])
    strings = []
    for j in range(4):
        lists = [p[6][j] for p in parts]
        strings.append(None if any(x is None for x in lists) else [x for lst in lists for x in lst])
    q.parts = []
    return ends, columns, end_ok, nonstd, distinct, strings


def _evalue(lne: float) -> float:
    """E from ln E with libm's ``math.exp``, the function behind the printed E-value (numpy's float64 exp has its own
    code on some x86 CPUs and can differ in the last bit). ``inf`` when E is beyond the float range."""
    try:
        return math.exp(lne)
    except OverflowError:
        return math.inf


def _hits(q: _Query, run: _Run) -> List[Hit]:
    """Identity and coverage, filters, ecal (S13) and the S14 order of one query's survivors, from the column
    tallies, string and count lists the round-2 workers returned (:func:`_path_outputs`). The per-hit values come
    from the arrays as Python lists (``tolist`` gives the same ints and floats as ``int()`` / ``float()`` of each
    element), so the loop only builds the objects."""
    needs, d = run.needs, run.domain
    prof = run.prof
    if prof is not None:
        t0 = time.perf_counter()
    ends, columns, end_ok, nonstd, distinct, (cig_l, qaln_l, taln_l, tseq_l) = _assemble(q)
    if prof is not None:
        t1 = time.perf_counter()
        prof.add("hits_assemble", t1 - t0)
    surv = q.surv
    cols = {c: columns[:, j] for j, c in enumerate(_COLUMNS)}
    t_len = q.cand_len[surv]
    aln_len = cols["aln_len"]
    with np.errstate(divide="ignore", invalid="ignore"):
        identity = np.where(aln_len > 0, cols["n_ident"] / np.maximum(aln_len, 1), 0.0)
        qcov = cols["q_aligned"] / q.n
        tcov = np.where(t_len > 0, cols["t_aligned"] / np.maximum(t_len, 1), 0.0)
    kept = (aln_len > 0) & (identity >= run.min_id) & (np.minimum(qcov, tcov) >= run.min_cov)
    kidx = np.flatnonzero(kept)
    hits: List[Hit] = []
    if kidx.size:
        # every kept path (aln_len > 0) must end at the kernel's best cell
        off_end = ~end_ok[kidx]
        if off_end.any():
            i = int(kidx[np.flatnonzero(off_end)[0]])
            raise InternalError(f"esm-codes Stage 2: the path of query {q.qid!r} against "
                                f"{q.cand_ids[int(surv[i])]!r} does not end at the kernel's best cell "
                                f"{ends[i].tolist()}")
        ks = surv[kidx]
        kidx_l, ks_l, m_l = kidx.tolist(), ks.tolist(), t_len[kidx].tolist()
        ident_l, qcov_l, tcov_l = identity[kidx].tolist(), qcov[kidx].tolist(), tcov[kidx].tolist()
        aln_l, nid_l, mis_l, gap_l = (cols[c][kidx].tolist() for c in ("aln_len", "n_ident", "mismatch", "gap_open"))
        qs_l, qe_l, ts_l, te_l = (cols[c][kidx].tolist() for c in ("q_start", "q_end", "t_start", "t_end"))
        sf_l, sr_l, dist_l = q.s_f[ks].tolist(), q.s_r[ks].tolist(), distinct[kidx].tolist()
        ns_l = nonstd[kidx].tolist()
        if run.need_panel:
            lne_l = None if q.lne is None else q.lne[ks].tolist()
            bits_l, sp_l = q.bits[ks].tolist(), q.s_prime[ks].tolist()
    if prof is not None:
        t2 = time.perf_counter()
        prof.add("hits_metrics", t2 - t1)

    q_inside, n = q.inside, q.n
    hd = run.hit_domain
    q_str = sanitized_bytes(q.seq).decode("ascii") if needs.qseq else None
    t_max, ns_max, cap = d.target_max_length, d.max_nonstandard_fraction, d.target_min_distinct_codes
    cand_ids, cand_emb, q90 = q.cand_ids, q.cand_emb, q.q90
    lne = evalue = bit_score = s_prime = None
    with np.errstate(over="ignore", under="ignore"):
        for j, i in enumerate(kidx_l if kidx.size else ()):
            k, m = ks_l[j], m_l[j]
            t_nonstd = ns_l[j] / m if m else 1.0
            t_long, t_nonstandard = m > t_max, t_nonstd > ns_max
            t_low = dist_l[j] < cap
            ecal = q_inside and not (t_long or t_nonstandard or t_low)
            hd["hits"] += 1
            if not ecal:
                hd["ecal0"] += 1
                hd["query_outside"] += int(not q_inside)
                hd["target_long"] += int(t_long)
                hd["target_nonstandard"] += int(t_nonstandard)
                hd["target_low_distinct"] += int(t_low)
            cigar = cig_l[i] if needs.cigar else None
            q_aln = qaln_l[i] if needs.qaln else None
            t_aln = taln_l[i] if needs.taln else None
            if run.need_panel:
                if lne_l is not None:                # without N (the in-memory API): no ln E, no E-value
                    lne = lne_l[j]
                    evalue = _evalue(lne)
                bit_score, s_prime = bits_l[j], sp_l[j]
            n_ident = nid_l[j]
            metrics = AlignmentMetrics(
                identity_aln=ident_l[j], identity_shorter=n_ident / min(n, m),
                query_coverage=qcov_l[j], subject_coverage=tcov_l[j], aln_len=aln_l[j],
                score=sf_l[j], bit_score=bit_score, pvalue=None, evalue=evalue, query_len=n, subject_len=m,
                n_ident=n_ident, mismatch=mis_l[j], gap_open=gap_l[j],
                q_start=qs_l[j], q_end=qe_l[j], t_start=ts_l[j], t_end=te_l[j], cigar=cigar, q_aln=q_aln,
                t_aln=t_aln, q_seq=q_str, t_seq=tseq_l[i] if needs.tseq else None,
                score_rev=sr_l[j], q90=q90 if run.need_panel else None, score_adj=s_prime, log_evalue=lne,
                ecal=bool(ecal))
            hits.append(Hit(subject_id=cand_ids[k], emb_score=cand_emb[k], metrics=metrics))
    if prof is not None:
        t3 = time.perf_counter()
        prof.add("hits_objects", t3 - t2)
    # S14: S = fp64(S_f) - fp64(S_r) descending (score and score_rev hold the exact float32 values), then the
    # embedding score descending, then the target id ascending
    hits.sort(key=lambda h: (-(h.metrics.score - h.metrics.score_rev), -h.emb_score, h.subject_id))
    if prof is not None:
        prof.add("hits_sort", time.perf_counter() - t3)
    return hits


# =====================================================================================================================
# the in-memory API: one query against any number of targets, in-process (provisional in 0.14)
# =====================================================================================================================
#: The in-memory API's task size (cells per kernel call: both rounds and the panel run in chunks of at most this
#: many similarity cells, so the kernel buffers and the round-2 path buffer stay bounded) and its oversize-pair limit
#: (fm-search's default). Read at call time, so tests can patch them; neither changes a pair's bits.
_API_TASK_CELLS = DEFAULT_TASK_CELLS
_API_MAX_PAIR_CELLS = swkern.DEFAULT_MAX_PAIR_CELLS
#: Serialises the API's calls (the panel cache; the one-thread regime is shared with fm-search through
#: :func:`_in_process_regime`).
_API_LOCK = threading.Lock()
_API_QUERY_ID = "<query>"
#: ``(system digest, scoring npz path) -> (panel codes, panel pairs [(offset, length)], lengths, longest)``, filled
#: through :meth:`WorkerSpec.load_panel` (which re-hashes the 3 MB npz) once per system, at most two systems.
_PANEL_CACHE: "OrderedDict[Tuple[str, str], tuple]" = OrderedDict()
_PANEL_CACHE_SIZE = 2


def _as_rows(value, what: str) -> np.ndarray:
    """``np.asarray(value)``; a CUDA / MPS tensor or one that requires grad (torch raises TypeError or RuntimeError)
    becomes one TypeError that says what to do."""
    try:
        return np.asarray(value)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise TypeError(f"{what} must be a numpy array or a CPU tensor without grad: call .detach().cpu() "
                        f"({type(exc).__name__}: {exc})") from exc


def _frozen_copy(rows: np.ndarray) -> np.ndarray:
    out = np.array(rows, order="C", copy=True)
    out.setflags(write=False)
    return out


def _check_record(owner: str, sequence, n_rows: int, sha1, keys, *, rows: str, empty: str):
    """The checks shared by :class:`CodeQuery` and :class:`CodeTarget`: ``(normalised sequence, its seq_sha1, the
    keys as a tuple or None)``. Wrong types are TypeError; data that cannot serve is RefusalError."""
    if not isinstance(sequence, str):
        raise TypeError(f"{owner}.sequence must be a str, got {type(sequence).__name__}")
    if sha1 is not None:
        if not isinstance(sha1, (bytes, bytearray, memoryview)):
            raise TypeError(f"{owner}.seq_sha1 must be bytes (the 20-byte SHA-1 that predict() returns) or None, "
                            f"got {type(sha1).__name__}")
        sha1 = bytes(sha1)
    if keys is not None:
        if isinstance(keys, (str, bytes, bytearray)):
            raise TypeError(f"{owner}.residue_keys must be a sequence of keys (one per row), not a "
                            f"{type(keys).__name__}")
        try:
            keys = tuple(keys)
        except TypeError:
            raise TypeError(f"{owner}.residue_keys must be a sequence of hashable keys (one per row) or None, got "
                            f"{type(keys).__name__}") from None
    if n_rows == 0:
        raise RefusalError(f"{owner}: {empty}")
    try:
        seq = _check_query_sequence(owner, sequence, n_rows, sha1, rows=rows)
    except ValueError as exc:
        raise RefusalError(str(exc)) from exc
    if keys is not None:
        if len(keys) != n_rows:
            raise RefusalError(f"{owner}: {len(keys)} residue_keys for {n_rows} rows (one key per row)")
        if any(k is None for k in keys):
            raise RefusalError(f"{owner}: residue_keys may not contain None (None marks a gap in query_keys() / "
                               "target_keys())")
        try:
            distinct = set(keys)
        except TypeError as exc:
            raise RefusalError(f"{owner}: residue_keys must be hashable ({exc})") from exc
        if len(distinct) != n_rows:
            seen, dup = set(), None
            for k in keys:
                if k in seen:
                    dup = k
                    break
                seen.add(k)
            raise RefusalError(f"{owner}: residue_keys must be unique; {dup!r} names more than one row")
    return seq, seq_sha1(seq), keys


@dataclass(frozen=True, eq=False)
class CodeQuery:
    """One query of :func:`align_query_codes`: its sequence and its S5 query encoding.

    ``encoding``: native ``float16 [n, 64]``, ``n >= 1``, finite (never cast: float32 or a byte-swapped ``'>f2'``
    is refused, as ``swkern.query_prep`` refuses it); 0-based row ``i`` is character ``i`` of the normalised
    sequence. The record keeps a read-only C-contiguous copy. ``sequence`` is normalised (S15: ASCII whitespace
    removed, ASCII letters upper-cased; non-ASCII refused) and must have ``n`` characters. ``seq_sha1`` (optional,
    as ``predict`` returns it) must be the SHA-1 of the normalised sequence; after construction the field holds that
    SHA-1 in any case. ``residue_keys`` (optional): one opaque, hashable, unique key per row (a mmCIF
    ``(label_asym_id, label_seq_id)``, a UniProt position, ...; not None, which marks a gap, and not a str, which
    would be one key per character), kept as a tuple. Fields after the first two are
    keyword-only. Wrong types or shapes raise TypeError; anything else that cannot serve raises
    :class:`~foldmatch.errors.RefusalError`."""
    sequence: str
    encoding: np.ndarray
    _: KW_ONLY
    seq_sha1: Optional[bytes] = None
    residue_keys: Optional[Sequence[Hashable]] = None

    def __post_init__(self):
        enc = _as_rows(self.encoding, "CodeQuery.encoding")
        if enc.ndim != 2 or enc.shape[1] != swkern.DIM or enc.dtype != np.dtype(np.float16):
            raise TypeError(f"CodeQuery.encoding must be a native float16 [n, {swkern.DIM}] array (the S5 query "
                            f"encoding, never cast), got {enc.dtype.str} {enc.shape}")
        seq, sha1, keys = _check_record(
            "CodeQuery", self.sequence, len(enc), self.seq_sha1, self.residue_keys, rows="encoding",
            empty="its encoding has 0 rows: there is nothing to align (fm-search refuses an empty query encoding)")
        try:
            _check_query_rows("CodeQuery", enc)
        except ValueError as exc:
            raise RefusalError(str(exc)) from exc
        enc = _frozen_copy(enc)
        object.__setattr__(self, "sequence", seq)
        object.__setattr__(self, "encoding", enc)
        object.__setattr__(self, "seq_sha1", sha1)
        object.__setattr__(self, "residue_keys", keys)
        object.__setattr__(self, "_sha256", hashlib.sha256(enc.astype("<f2", copy=False).tobytes()).hexdigest())

    @property
    def encoding_sha256(self) -> str:
        """sha256 hex of the encoding's ``'<f2'`` C-contiguous bytes (n x 128 B): what :class:`PanelQ90` is tied
        to."""
        return self._sha256

    def __len__(self) -> int:
        return len(self.encoding)

    def __repr__(self):
        return (f"CodeQuery(n={len(self.encoding)}, sequence={self.sequence[:20]!r}"
                f"{'...' if len(self.sequence) > 20 else ''}, keys={self.residue_keys is not None})")


@dataclass(frozen=True, eq=False)
class CodeTarget:
    """One target of :func:`align_query_codes`: its sequence and its S4 residue codes.

    ``codes``: ``uint8 [m, 8]`` (64 bits per row, packbits MSB first), ``m >= 1``; 0-based row ``i`` is character
    ``i`` of the normalised sequence. The ``[0, 8]`` table that ``predict`` returns for a sequence whose codes
    failed (:class:`~foldmatch.errors.MissingResidueCodesError`) is refused. Otherwise as :class:`CodeQuery`
    (``sequence``, ``seq_sha1``, ``residue_keys``, a read-only copy, keyword-only fields after the first two)."""
    sequence: str
    codes: np.ndarray
    _: KW_ONLY
    seq_sha1: Optional[bytes] = None
    residue_keys: Optional[Sequence[Hashable]] = None

    def __post_init__(self):
        codes = _as_rows(self.codes, "CodeTarget.codes")
        if codes.ndim != 2 or codes.shape[1] != swkern.CODE_BYTES or codes.dtype != np.uint8:
            raise TypeError(f"CodeTarget.codes must be a uint8 [m, {swkern.CODE_BYTES}] array (the S4 residue "
                            f"codes), got {codes.dtype.str} {codes.shape}")
        seq, sha1, keys = _check_record(
            "CodeTarget", self.sequence, len(codes), self.seq_sha1, self.residue_keys, rows="codes",
            empty="its codes have 0 rows: the [0, 8] table predict() returns for a sequence whose residue codes "
                  "could not be computed (MissingResidueCodesError); there is nothing to align")
        object.__setattr__(self, "sequence", seq)
        object.__setattr__(self, "codes", _frozen_copy(codes))
        object.__setattr__(self, "seq_sha1", sha1)
        object.__setattr__(self, "residue_keys", keys)

    def __len__(self) -> int:
        return len(self.codes)

    def __repr__(self):
        return (f"CodeTarget(m={len(self.codes)}, sequence={self.sequence[:20]!r}"
                f"{'...' if len(self.sequence) > 20 else ''}, keys={self.residue_keys is not None})")


@dataclass(frozen=True)
class Provenance:
    """The setup of a result besides its inputs: the FoldMatch version, the scoring system (name, digest,
    calibration), the kernel (ISA, DP id, source sha256, compiler), numpy and its BLAS (numpy's build configuration:
    name, version), and whether the one-thread BLAS limit reaches numpy's own BLAS (``blas_limited``: False with
    Apple Accelerate, without threadpoolctl, or when numpy's BLAS cannot be identified among the libraries
    threadpoolctl limits; another library's BLAS does not count). The similarity (S6) is the kernel's fixed-order
    sum, so the Stage-2 scores do not depend on the BLAS or its thread count; both are recorded all the same."""
    foldmatch_version: str
    system_name: str
    system_digest: str
    calibration_version: str
    kernel: str
    numpy_version: str
    blas: Tuple[Tuple[str, str], ...]
    blas_limited: bool


@dataclass(frozen=True)
class PanelQ90:
    """A query's Q90 (S10, float64, exactly as fm-search computes it), tied to its encoding (``encoding_sha256``,
    :attr:`CodeQuery.encoding_sha256`) and to the setup that computed it (``provenance``). Pass it as
    ``align_query_codes(..., q90=...)`` to skip the panel pass; another query's or another setup's is refused."""
    value: float
    encoding_sha256: str
    provenance: Provenance

    def __post_init__(self):
        if not isinstance(self.provenance, Provenance):
            raise TypeError(f"PanelQ90.provenance must be a Provenance, got {type(self.provenance).__name__}")
        try:
            value = float(self.value)
        except (TypeError, ValueError):
            raise TypeError(f"PanelQ90.value must be a float, got {self.value!r}") from None
        if not math.isfinite(value):
            raise ValueError(f"PanelQ90.value must be finite, got {self.value!r}")
        object.__setattr__(self, "value", value)


@dataclass(frozen=True, eq=False)
class AlignedResidues:
    """One hit's alignment path as explicit row pairs.

    ``rows``: int32 ``[P, 2]``, read-only, the kernel's path in forward order: column ``c`` is ``(query row, target
    row)``, 0-based indices into the arrays given (``CodeQuery.encoding``, ``CodeTarget.codes``), -1 for a gap. They
    are row indices, not residue numbers: never join them to atom lists by position. Without residue keys a row's
    identity is ``(seq_sha1 of the normalised sequence, row)``, hence ``query_seq_sha1`` and ``target_seq_sha1``;
    with keys, :meth:`query_keys` / :meth:`target_keys` / :meth:`matched_keys` give each column's keys (built when
    asked for). ``query_residue_keys`` / ``target_residue_keys`` are the records' per-row key tuples (or None)."""
    rows: np.ndarray
    query_seq_sha1: bytes
    target_seq_sha1: bytes
    _: KW_ONLY
    query_residue_keys: Optional[Tuple[Hashable, ...]] = field(default=None, repr=False)
    target_residue_keys: Optional[Tuple[Hashable, ...]] = field(default=None, repr=False)

    @staticmethod
    def _keys(keys, rows) -> Optional[tuple]:
        if keys is None:
            return None
        return tuple(None if r < 0 else keys[r] for r in rows.tolist())

    def query_keys(self) -> Optional[tuple]:
        """The query key of every path column (None at a gap), or None without query keys."""
        return self._keys(self.query_residue_keys, self.rows[:, 0])

    def target_keys(self) -> Optional[tuple]:
        """The target key of every path column (None at a gap), or None without target keys."""
        return self._keys(self.target_residue_keys, self.rows[:, 1])

    def matched(self) -> np.ndarray:
        """int32 ``[A, 2]``: the aligned pairs (the columns with both rows >= 0), in path order."""
        return self.rows[(self.rows[:, 0] >= 0) & (self.rows[:, 1] >= 0)]

    def matched_keys(self) -> List[Tuple[Hashable, Hashable]]:
        """``[(query key, target key), ...]`` of the aligned pairs; ValueError unless both records have keys."""
        if self.query_residue_keys is None or self.target_residue_keys is None:
            raise ValueError("matched_keys() needs residue_keys on both the query and the target; without keys use "
                             "matched() (row pairs) with query_seq_sha1 / target_seq_sha1")
        qk, tk = self.query_residue_keys, self.target_residue_keys
        return [(qk[i], tk[j]) for i, j in self.matched().tolist()]

    def __len__(self) -> int:
        return len(self.rows)

    def __eq__(self, other):
        if not isinstance(other, AlignedResidues):
            return NotImplemented
        return (np.array_equal(self.rows, other.rows) and self.query_seq_sha1 == other.query_seq_sha1
                and self.target_seq_sha1 == other.target_seq_sha1
                and self.query_residue_keys == other.query_residue_keys
                and self.target_residue_keys == other.target_residue_keys)

    __hash__ = None


@dataclass(frozen=True, eq=False)
class QueryCodeAlignment:
    """The result of :func:`align_query_codes`.

    ``hits``: fm-search's hits for this query (``results[query_id]`` of ``align_candidates_esm_codes``): the same
    :class:`~foldmatch.search.alignment.Hit` fields, bits and order (S14), ``subject_id`` the ``targets`` key;
    ``output.format_row(query_id, hit, fields)`` renders fm-search's columns. ``paths``: target id ->
    :class:`AlignedResidues`, exactly one entry per hit, in hit order. ``q90``: the query's :class:`PanelQ90` when
    the panel was computed or reused; None when the call needs no panel (as ``Hit.q90``), for an empty ``targets``
    (even with ``q90=`` given) and for a degenerate query. ``degenerate``: the query gets no hits by
    rule (S13b: one row, or every row bitwise equal), not an error. ``skipped``: the targets whose pair exceeds the
    oversize limit (n x m > 2^28 cells), in ``targets`` order: no score, no hit. ``db_residues``: the N the E-values
    refer to (None: no E-values). ``provenance``: the setup besides the inputs (:class:`Provenance`)."""
    hits: List[Hit]
    paths: Dict[str, AlignedResidues]
    q90: Optional[PanelQ90]
    degenerate: bool
    skipped: Tuple[str, ...]
    db_residues: Optional[int]
    provenance: Provenance


@functools.lru_cache(maxsize=1)
def _numpy_blas() -> Tuple[Tuple[str, str], ...]:
    """numpy's BLAS ``((name, version),)`` from its build configuration (``()`` when numpy cannot tell): numpy's
    own, not the other BLAS libraries in the process (FAISS's, torch's)."""
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return ((str(blas.get("name", "unknown")), str(blas.get("version", "unknown"))),)
    except Exception:  # noqa: BLE001  (an older numpy without mode="dicts", or another layout)
        return ()


#: numpy's BLAS names (``show_config``) -> threadpoolctl's ``internal_api`` for them.
_BLAS_FAMILIES = ("openblas", "mkl", "blis", "flexiblas")


def _blas_family(name: str) -> Optional[str]:
    """``openblas`` for numpy's ``scipy-openblas`` / ``openblas64`` / ``openblas``, ``mkl`` for ``mkl-sdl`` ..., the
    same for BLIS and FlexiBLAS; None for any other name (Accelerate, a generic ``blas``, ``unknown``)."""
    name = name.lower()
    return next((family for family in _BLAS_FAMILIES if family in name), None)


@functools.lru_cache(maxsize=1)
def _numpy_blas_limited() -> bool:
    """Whether the one-thread limit of :func:`_blas_one_thread_here` reaches numpy's own BLAS: threadpoolctl lists a
    BLAS that is numpy's (its file inside numpy's install, as a wheel bundles it, or of numpy's BLAS family).
    Another library's BLAS (FAISS's, torch's) does not count. False without threadpoolctl, with Apple Accelerate
    (threadpoolctl cannot limit it) and whenever numpy's BLAS cannot be identified. numpy loads its BLAS when it is
    imported, so the answer is fixed for the process (cached)."""
    try:
        infos = [i for i in threadpools.info() if i.get("user_api") == "blas"]
    except Exception:  # noqa: BLE001  (threadpoolctl cannot list the libraries; none listed without threadpoolctl)
        return False
    if not infos:
        return False
    names = _numpy_blas()
    family = _blas_family(names[0][0]) if names else None
    np_dir = os.path.dirname(os.path.realpath(np.__file__))
    np_dirs = (np_dir + os.sep, np_dir + ".libs" + os.sep)   # numpy/ (numpy/.dylibs) and numpy.libs/ of a wheel
    for info in infos:
        path = os.path.realpath(str(info.get("filepath") or ""))
        if path.startswith(np_dirs):
            return True
        if family is not None and str(info.get("internal_api", "")).lower() == family:
            return True
    return False


def _provenance(system, kernel: "swkern.Kernel") -> Provenance:
    return Provenance(
        foldmatch_version=str(foldmatch.__version__), system_name=system.name, system_digest=system.digest(),
        calibration_version=system.calibration_version,
        kernel=f"isa={kernel.isa} dp={kernel.dp_id} source_sha256={kernel.source_sha256} compiler={kernel.compiler}",
        numpy_version=np.__version__, blas=_numpy_blas(), blas_limited=_numpy_blas_limited())


def _check_same_provenance(q90: PanelQ90, provenance: Provenance) -> None:
    if q90.provenance != provenance:
        diff = [f"{f.name} {getattr(q90.provenance, f.name)!r} (q90) vs {getattr(provenance, f.name)!r} (this call)"
                for f in dataclasses.fields(Provenance)
                if getattr(q90.provenance, f.name) != getattr(provenance, f.name)]
        raise RefusalError("q90 was computed in another setup, so its bits need not be this call's: "
                           + "; ".join(diff) + ". Recompute it here with panel_q90().")


def _check_db_residues(db_residues) -> Optional[int]:
    if db_residues is None:
        return None
    if isinstance(db_residues, bool) or not isinstance(db_residues, (int, np.integer)) or db_residues < 1:
        raise ValueError(f"db_residues must be an int > 0 (N, the search space of the E-values in residues: the "
                         f"database's total residues) or None, got {db_residues!r}; pass None for no E-values")
    return int(db_residues)


def _check_emb_scores(emb_scores, targets: Mapping) -> List[float]:
    """The embedding scores in ``targets`` order (0.0 each without them)."""
    if emb_scores is None:
        return [0.0] * len(targets)
    if not isinstance(emb_scores, Mapping):
        raise TypeError(f"emb_scores must be a Mapping of target id (str) to score or None, got "
                        f"{type(emb_scores).__name__}")
    for key in emb_scores:
        if not isinstance(key, str):
            raise TypeError(f"emb_scores keys must be the str target ids, got {key!r}")
    if len(emb_scores) != len(targets) or any(t not in emb_scores for t in targets):
        missing = [t for t in targets if t not in emb_scores]
        extra = [t for t in emb_scores if t not in targets]
        raise ValueError(f"emb_scores must have exactly the targets' ids: {len(missing)} missing (first: "
                         f"{missing[:_EXAMPLES]}), {len(extra)} not a target (first: {extra[:_EXAMPLES]})")
    out = []
    for t in targets:
        v = emb_scores[t]
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"emb_scores[{t!r}] must be a number, got {v!r}") from None
        if not math.isfinite(f):
            raise ValueError(f"emb_scores[{t!r}] must be finite, got {v!r}")
        out.append(f)
    return out


def _api_output_needs(output_needs) -> OutputNeeds:
    """``output_needs`` as an :class:`OutputNeeds` (None: fm-search's default columns). Field names are checked as
    ``output.parse_format_output`` checks fm-search's: a misspelt name would otherwise decide nothing, and a
    misspelt ``bits`` would silently drop the panel pass."""
    if output_needs is None:
        return OutputNeeds.coerce(output.DEFAULT_OUTPUT_FIELDS)
    if isinstance(output_needs, OutputNeeds):
        return output_needs
    if isinstance(output_needs, (str, bytes)) or not hasattr(output_needs, "__iter__"):
        return OutputNeeds.coerce(output_needs)                  # its TypeError
    fields = list(output_needs)
    unknown = [f for f in fields if not isinstance(f, str) or f not in output.OUTPUT_FIELD_DESCRIPTIONS]
    if unknown:
        raise ValueError(f"unknown output_needs field(s): {', '.join(map(repr, unknown))}. Supported fields: "
                         f"{', '.join(output.SUPPORTED_OUTPUT_FIELDS)}.")
    return OutputNeeds.coerce(fields)


def _api_query(query) -> None:
    if not isinstance(query, CodeQuery):
        raise TypeError(f"query must be a CodeQuery, got {type(query).__name__}")


def _api_panel(prepared, spec) -> tuple:
    """The system's panel from the module cache (call under :data:`_API_LOCK`)."""
    key = (prepared.system.digest(), str(prepared.scoring_path))
    hit = _PANEL_CACHE.get(key)
    if hit is None:
        codes, offsets = spec.load_panel()
        offsets = np.asarray(offsets, np.int64)
        lengths = np.diff(offsets)
        pairs = np.column_stack((offsets[:-1], lengths)).astype(np.int64)
        hit = (codes, pairs, lengths.tolist(), int(lengths.max()) if lengths.size else 0)
        _PANEL_CACHE[key] = hit
        while len(_PANEL_CACHE) > _PANEL_CACHE_SIZE:
            _PANEL_CACHE.popitem(last=False)
    else:
        _PANEL_CACHE.move_to_end(key)
    return hit


def _check_panel_fits(n: int, longest: int, max_pair_cells: int) -> None:
    if n * longest > max_pair_cells:
        raise RefusalError(f"the query ({n} residues) is too long for the panel pass: its similarity with the "
                           f"longest panel member ({longest} residues) exceeds max_pair_cells={max_pair_cells} "
                           f"cells (fm-search refuses it too, after its panel pass)")


def _api_score(qp, codes, pairs, lengths: List[int], *, params, kernel, workspace, table, task_cells: int,
               max_pair_cells: int):
    """Round 1 (or the panel) in chunks of at most ``task_cells`` cells, each chunk's results at its offset (one S6
    ``table`` for every chunk)."""
    k = len(lengths)
    s_f, s_r = np.full(k, np.nan, np.float32), np.full(k, np.nan, np.float32)
    skipped = np.zeros(k, bool)
    for k0, k1 in plan_chunks(qp.shape[0], lengths, task_cells):
        r = _score_rows(qp, codes, pairs[k0:k1], params=params, block_floats=swkern.DEFAULT_BLOCK_FLOATS,
                        max_pair_cells=max_pair_cells, kernel=kernel, workspace=workspace, table=table)
        s_f[k0:k1], s_r[k0:k1], skipped[k0:k1] = r.s_fwd, r.s_rev, r.skipped
    return s_f, s_r, skipped


def _api_panel_scores(qp, panel, *, params, kernel, workspace, table, task_cells: int, max_pair_cells: int):
    codes, pairs, lengths, _longest = panel
    panel_f, panel_r, skipped = _api_score(qp, codes, pairs, lengths, params=params, kernel=kernel,
                                           workspace=workspace, table=table, task_cells=task_cells,
                                           max_pair_cells=max_pair_cells)
    if skipped.any():                                 # the pre-check refuses these first
        raise InternalError("esm-codes Stage 2: a panel pair was skipped after the panel pre-check passed")
    return panel_f, panel_r


def _empty_result(db_residues, provenance, degenerate: bool) -> QueryCodeAlignment:
    return QueryCodeAlignment(hits=[], paths={}, q90=None, degenerate=degenerate, skipped=(),
                              db_residues=db_residues, provenance=provenance)


def align_query_codes(
        query: CodeQuery,
        targets: Mapping[str, CodeTarget],
        *,
        scoring_system,
        db_residues: Optional[int],
        emb_scores: Optional[Mapping[str, float]] = None,
        q90: Optional[PanelQ90] = None,
        min_seq_identity: float = 0.0,
        min_coverage: float = 0.0,
        max_evalue: Optional[float] = 1e-3,
        output_needs=None,
) -> QueryCodeAlignment:
    """The esm-codes Stage 2 of ``fm-search query sequences --scoring esm-codes`` on arrays in memory: one query
    against any number of targets, in this process, with no database, query-encoding file or residue-code store.
    Provisional in 0.14 (a structure-conditioned system may change the records and the ``scoring_system`` type).

    Args:
        query: a :class:`CodeQuery` (sequence, S5 query encoding ``float16 [n, 64]``).
        targets: target id (str, the ``Hit.subject_id``) -> :class:`CodeTarget` (sequence, S4 codes
            ``uint8 [m, 8]``).
        scoring_system: the system that made the encodings and codes: a name, an ``EsmCodesSystem`` (exactly the
            registry entry) or a ``PreparedSystem``. Required. A name or a system is prepared on every call (the
            ~26 MB bundle hashed, downloaded if not cached); ``ss.prepare(ss.get(name))`` once per process avoids
            that, and with ``local_files_only=True`` it never downloads.
        db_residues: N, the search space of the E-values in residues; required, no default. The database's
            ``total_residues`` reproduces fm-search's E-values (``load_code_targets(...).total_residues``); for a
            collection of one's own, the summed lengths of its distinct ids. None: no E-values (``log_evalue`` and
            ``evalue`` None), but Q90, the adjusted score and the bit score are still computed when needed (the bit
            score needs no N: E = n N 2^-bits); a finite ``max_evalue`` then is a ValueError.
        emb_scores: target id -> Stage-1 embedding score (``Hit.emb_score`` and the S14 tie-break), exactly the
            ``targets`` keys; None gives 0.0 to every target (ties then go by id).
        q90: a :class:`PanelQ90` from :func:`panel_q90` or an earlier result, to skip the panel pass; refused
            unless the panel is needed, and unless it is this query's (``encoding_sha256``) from this setup
            (``provenance``).
        min_seq_identity, min_coverage: keep a hit only if ``fident >= min_seq_identity`` and ``min(qcov, tcov) >=
            min_coverage``.
        max_evalue: keep a hit only if ``E <= max_evalue``; None or inf keeps every target with a non-empty
            alignment.
        output_needs: an ``OutputNeeds`` or the ``--format-output`` field names the caller will render (None:
            ``output.DEFAULT_OUTPUT_FIELDS``, fm-search's default columns); a name ``--format-output`` does not
            know is a ValueError. The cigar / qaln / taln / qseq / tseq strings are built only when named, and
            render empty otherwise. The panel pass (Q90) runs when the panel is needed: a finite ``max_evalue`` or
            one of evalue, bits, q90, rawadj among the fields.

    Returns:
        :class:`QueryCodeAlignment`: the hits, each hit's path (:class:`AlignedResidues`), the query's Q90, the
        degenerate flag, the skipped targets, N and the provenance. A target missing from ``hits`` and ``skipped``
        was filtered by the E-value, an empty path or the identity / coverage filters.

    Residue indexing:
        1. Rows. 0-based row i of ``CodeQuery.encoding`` or of ``CodeTarget.codes`` is character i of the normalised
           sequence (residue i + 1, counting from 1) and 0-based row i + 1 of ESM3's ``[L + 2, 1536]`` table.
           ESM3's rows 0 (BOS) and L + 1 (EOS) are never rows here. Paths are 0-based rows; ``q_start``, ``q_end``,
           ``t_start`` and ``t_end`` are 1-based.
        2. Input mode. esm-codes-v1 encodings and codes are defined only for sequence-only ESM3 (FASTA input); the
           producer refuses structure input. Structure-conditioned ESM3 rows run through the head by hand are not
           valid input, and nothing can detect them.
        3. BOS / EOS. The producer drops them in one place (it refuses a table without L + 2 rows, then keeps
           ``[1:-1]``); an array whose rows differ from the normalised length is refused here.
        4. Paths. ``AlignedResidues.rows`` is the kernel path itself: 0-based rows into the arrays given, -1 for a
           gap, in forward order; its last cell + 1 is the kernel's 1-based best cell (checked). Rows are indices
           into the arrays, not residue numbers: never join them to atom lists by position.
        5. Bounds. ``q_start = rows[rows[:, 0] >= 0, 0].min() + 1``, ``q_end = ... .max() + 1``, and the same for
           the target with column 1.
        6. Keys. With ``residue_keys``, the key of path column c is ``residue_keys[rows[c, side]]``, None at a gap.
           Keys are opaque; the caller joins them to atoms or features. Without keys the identity of a row is
           ``(seq_sha1 of the normalised sequence, row)``, which ``AlignedResidues`` carries.
        7. Sequence use. The sequence enters only identity, the strings, the S13 non-standard fractions and the
           length / sha1 checks; the scoring never reads letters.

    Reproducibility:
        For the same S5 encoding and S4 code arrays, sequences, emb scores, N, thresholds, output fields and
        system, ``hits`` equals ``fm-search query sequences --scoring esm-codes``'s hits for that query bit for
        bit (every ``AlignmentMetrics`` field, ``emb_score``, ``subject_id``, the order and the rendered row), for
        the same FoldMatch install (kernel, numpy), whichever ``FOLDMATCH_SW_ISA`` each uses (every ISA library
        computes the same bits), and for candidate lists without repeated ids. The similarity (S6) is the kernel's
        fixed-order sum: the bits do not depend on the BLAS or its thread count. Arrays recomputed elsewhere agree
        within S16 only.

    Threads: for the length of a call BLAS and OpenMP run at one thread process-wide (other threads, torch or
    FAISS, too); calls are serialised by a module lock, and they share that one-thread regime with an in-process
    fm-search Stage 2 in another thread (the last of them to finish restores the thread counts). There is no pool: for throughput run calls in a spawn
    ``ProcessPoolExecutor`` whose initializer sets ``OMP/OPENBLAS/MKL/VECLIB_MAXIMUM/BLIS_NUM_THREADS=1`` before
    importing foldmatch, with one ``PreparedSystem`` per worker and ``panel_q90`` once per query.

    Raises:
        TypeError / ValueError: the call is wrong (types, values, combinations of parameters), before the system
            is prepared. :class:`~foldmatch.errors.RefusalError` (a ValueError): the data cannot serve (a Q90 of
            another query or setup, a query too long for the panel pass). The system's own errors
            (``UnknownScoringSystemError``, ``BundleUnavailableError``, ...) as ``scoring_system.prepare`` raises
            them. :class:`~foldmatch.errors.InternalError`: a FoldMatch bug.
    """
    # 1. arguments (no system)
    _api_query(query)
    if not isinstance(targets, Mapping):
        raise TypeError(f"targets must be a Mapping of target id (str) to CodeTarget, got {type(targets).__name__}")
    for tid, target in targets.items():
        if not isinstance(tid, str):
            raise TypeError(f"targets keys must be str target ids, got {tid!r}")
        if not isinstance(target, CodeTarget):
            raise TypeError(f"targets[{tid!r}] must be a CodeTarget, got {type(target).__name__}")
    cand_emb = _check_emb_scores(emb_scores, targets)
    needs = _api_output_needs(output_needs)
    min_seq_identity = _check_fraction("min_seq_identity", min_seq_identity)
    min_coverage = _check_fraction("min_coverage", min_coverage)
    ln_max = _log_threshold(max_evalue)
    db_residues = _check_db_residues(db_residues)
    need_panel = ln_max is not None or needs.significance
    if db_residues is None and ln_max is not None:
        raise ValueError(f"max_evalue={max_evalue!r} filters by E-value, which needs db_residues (N): pass the "
                         "database's total residues, or max_evalue=None")
    if q90 is not None:
        if not isinstance(q90, PanelQ90):
            raise TypeError(f"q90 must be a PanelQ90 (from panel_q90() or a result's .q90) or None, got "
                            f"{type(q90).__name__}")
        if not need_panel:
            raise ValueError("q90 is given, but this call needs no panel (no finite max_evalue, and none of evalue, "
                             "bits, q90, rawadj among the output fields), so it would be ignored: leave it out")
        if q90.encoding_sha256 != query.encoding_sha256:
            raise RefusalError("q90 is the panel quantile of another query encoding (its encoding_sha256 differs "
                               "from this query's)")
    # 2. the system, without the bundle
    system = ss.resolve_system(scoring_system)
    kernel = swkern.load()
    provenance = _provenance(system, kernel)
    if q90 is not None:
        _check_same_provenance(q90, provenance)
    # 3. no targets: no hits, no Q90 (fm-search skips a query without candidates before anything else)
    if not targets:
        return _empty_result(db_residues, provenance, False)
    # 4. a fully degenerate query (S13b): no hits by rule
    if _is_degenerate(query.encoding):
        return _empty_result(db_residues, provenance, True)
    # 5. the bundle
    prepared = ss.resolve(scoring_system)
    spec = prepared.for_worker()
    params = spec.dp_params()
    task_cells, max_pair_cells = _API_TASK_CELLS, _API_MAX_PAIR_CELLS
    run = _Run(spec, needs, need_panel, ln_max, min_seq_identity, min_coverage, db_residues, task_cells)
    ids = list(targets)
    records = [targets[t] for t in ids]
    n = len(query.encoding)
    q = _Query(_API_QUERY_ID, 0, n, query.sequence, ids, cand_emb, run.query_inside(query.sequence))
    q.cand_len = np.fromiter((len(t.codes) for t in records), np.int64, len(records))
    q.cand_off = np.zeros(len(records), np.int64)
    if len(records) > 1:
        np.cumsum(q.cand_len[:-1], out=q.cand_off[1:])
    q.q90_preset = None if q90 is None else q90.value
    run_panel = need_panel and q90 is None
    paths_by_k: Dict[int, np.ndarray] = {}
    with _API_LOCK:
        panel = None
        if run_panel:
            panel = _api_panel(prepared, spec)
            # 6. the panel pre-check (fm-search refuses the same condition after its panel pass)
            _check_panel_fits(n, panel[3], max_pair_cells)
        codes = np.concatenate([t.codes for t in records])
        pairs = np.column_stack((q.cand_off, q.cand_len))
        # 7. the kernel work: the same leaves as fm-search's task functions, BLAS at one thread as in-process
        with _in_process_regime():
            workspace = swkern.Workspace()
            table = swkern.query_table(swkern.query_prep(query.encoding, kernel), kernel)   # S6 table: once for the
            qp = table.qp                                     # call (panel, rounds 1 and 2), and its read-only qp
            kw = dict(params=params, kernel=kernel, workspace=workspace, table=table, task_cells=task_cells,
                      max_pair_cells=max_pair_cells)
            if run_panel:
                q.panel_f, q.panel_r = _api_panel_scores(qp, panel, **kw)
            q.s_f, q.s_r, q.skipped = _api_score(qp, codes, pairs, q.cand_len.tolist(), **kw)
            _statistics(q, run)
            q.panel_f = q.panel_r = None
            surv = q.surv
            q.parts = []
            if surv.size:
                want = (needs.cigar, needs.qaln, needs.taln, needs.tseq)
                surv_l = surv.tolist()
                t_seqs = [records[k].sequence for k in surv_l]
                off, ln = q.cand_off[surv], q.cand_len[surv]
                cap = spec.calibrated_domain.target_min_distinct_codes
                for k0, k1 in plan_chunks(n, ln.tolist(), task_cells):
                    chunk = np.column_stack((off[k0:k1], ln[k0:k1]))
                    a, (scores, ends, columns, end_ok, nonstd, distinct, skipped, strings) = _trace_rows(
                        qp, codes, chunk, q.seq, t_seqs[k0:k1], want, params=params,
                        block_floats=swkern.DEFAULT_BLOCK_FLOATS, max_pair_cells=max_pair_cells, kernel=kernel,
                        workspace=workspace, table=table, cap=cap)
                    _check_round2(q, k0, k1, scores, skipped)
                    q.parts.append(_round2_part(k0, ends, columns, end_ok, nonstd, distinct, strings))
                    for i, k in enumerate(surv_l[k0:k1]):
                        path = a.path_of(i).copy()
                        path.setflags(write=False)
                        paths_by_k[k] = path
                    del a
            del codes, workspace, table
    hits = _hits(q, run) if surv.size else []
    position = {tid: k for k, tid in enumerate(ids)}
    paths: Dict[str, AlignedResidues] = {}
    for h in hits:
        k = position[h.subject_id]
        t = records[k]
        paths[h.subject_id] = AlignedResidues(paths_by_k[k], query.seq_sha1, t.seq_sha1,
                                              query_residue_keys=query.residue_keys,
                                              target_residue_keys=t.residue_keys)
    if not need_panel:
        q90_out = None
    elif q90 is not None:
        q90_out = q90
    else:
        q90_out = PanelQ90(q.q90, query.encoding_sha256, provenance)
    return QueryCodeAlignment(hits=hits, paths=paths, q90=q90_out, degenerate=False,
                              skipped=tuple(ids[k] for k in np.flatnonzero(q.skipped).tolist()),
                              db_residues=db_residues, provenance=provenance)


def panel_q90(query: CodeQuery, *, scoring_system) -> Optional[PanelQ90]:
    """The panel pass of :func:`align_query_codes` alone (the same chunks and the same ``cs.q90`` call): the
    query's :class:`PanelQ90`, to pass as ``q90=`` to many calls with the same query (the pass costs n x 355,626
    similarity cells for esm-codes-v1, whatever the targets). None for a fully degenerate query (S13b), which never
    needs a Q90. ``scoring_system`` as for :func:`align_query_codes`. A query too long for the panel pass is a
    :class:`~foldmatch.errors.RefusalError`."""
    _api_query(query)
    system = ss.resolve_system(scoring_system)
    kernel = swkern.load()
    provenance = _provenance(system, kernel)
    if _is_degenerate(query.encoding):
        return None
    prepared = ss.resolve(scoring_system)
    spec = prepared.for_worker()
    task_cells, max_pair_cells = _API_TASK_CELLS, _API_MAX_PAIR_CELLS
    with _API_LOCK:
        panel = _api_panel(prepared, spec)
        _check_panel_fits(len(query.encoding), panel[3], max_pair_cells)
        with _in_process_regime():
            workspace = swkern.Workspace()
            table = swkern.query_table(swkern.query_prep(query.encoding, kernel), kernel)
            panel_f, panel_r = _api_panel_scores(table.qp, panel, params=spec.dp_params(), kernel=kernel,
                                                 workspace=workspace, table=table,
                                                 task_cells=task_cells, max_pair_cells=max_pair_cells)
    return PanelQ90(_panel_q90(panel_f, panel_r, spec), query.encoding_sha256, provenance)


class CodeDatabaseTargets(NamedTuple):
    """What :func:`load_code_targets` read from a database: the targets, N (the database's ``total_residues``, the
    search space of fm-search's E-values) and the prepared scoring system the database names."""
    targets: Dict[str, CodeTarget]
    total_residues: int
    prepared: Any                     # scoring_system.PreparedSystem


def load_code_targets(db_path: str, ids: Sequence[str]) -> CodeDatabaseTargets:
    """The :class:`CodeTarget` of every id in ``ids`` from a database built with ``fm-search build sequences
    --residue-codes``, with its N and its system, for :func:`align_query_codes` to reproduce fm-search's Stage 2 on
    it: ``align_query_codes(q, d.targets, scoring_system=d.prepared, db_residues=d.total_residues)``.

    It runs fm-search's own read-only database resolution (``resolve_esm_codes_database``: complete stores, the
    registry entry the manifest names, ``check_compatible``, the kernel, ``prepare``), with its
    :class:`~foldmatch.errors.RefusalError` messages, then reads each id's codes (by id, a copy each), stored
    sequence and seq_sha1. That resolution imports the inference module, and so torch. ``ids`` is required (a
    database can hold hundreds of millions of residues) and may not repeat an id; an id the database lacks is a
    RefusalError. The stores keep no residue keys: the targets have ``residue_keys=None``, and a row's identity is
    ``(seq_sha1, row)``."""
    if isinstance(ids, (str, bytes)) or not isinstance(ids, Iterable):
        raise TypeError(f"ids must be a sequence of target ids (str), got {type(ids).__name__}")
    ids = list(ids)
    for i in ids:
        if not isinstance(i, str):
            raise TypeError(f"ids must be str target ids, got {i!r}")
    if len(set(ids)) != len(ids):
        seen, dup = set(), None
        for i in ids:
            if i in seen:
                dup = i
                break
            seen.add(i)
        raise ValueError(f"ids lists {dup!r} more than once: each target is one entry of the result")
    from foldmatch.cli.search import resolve_esm_codes_database
    from foldmatch.search.residue_code_store import ResidueCodeStoreError
    database = resolve_esm_codes_database(str(db_path), None)
    targets: Dict[str, CodeTarget] = {}
    if ids:
        try:
            entries = database.code_store.lookup(ids)
        except ResidueCodeStoreError as exc:
            raise RefusalError(f"{db_path}: {exc}") from exc
        sequences = database.sequence_store.fetch(ids)
        missing = [i for i in ids if i not in sequences]
        if missing:
            raise RefusalError(f"{db_path}: {len(missing)} target(s) have residue codes but no sequence in the "
                               f"sequence store (first: {', '.join(missing[:_EXAMPLES])}): the code store and the "
                               "database disagree")
        codes = database.code_store.open_memmap()
        for i in ids:
            e = entries[i]
            try:
                targets[i] = CodeTarget(sequences[i], codes[e.offset:e.offset + e.length],
                                        seq_sha1=bytes(e.seq_sha1))
            except RefusalError as exc:
                raise RefusalError(f"{db_path}: target {i!r}: {exc}") from exc
        del codes
    return CodeDatabaseTargets(targets=targets, total_residues=database.total_residues, prepared=database.prepared)
