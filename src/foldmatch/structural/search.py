"""Structural Stage 2 of a structure query (``fm-search query structure(s) --scoring structure``): the reranks.

Stage 1 (the embedding search) gives each query its top K database entries; a rerank scores every one of them from
the database's structure store and sorts them:

* chains (:func:`rerank_chains`, :mod:`foldmatch.structural.chain`): by ``tm`` (descending; a pair the kernel
  skipped, without a score, last), then by the embedding score (descending), then by target id;
* assemblies (:func:`rerank_assemblies`, :mod:`foldmatch.structural.assembly`): by ``tm`` (descending; every pair
  that is not ``ok`` at 0), then by the embedding score (descending), then by target id.

Each hit has a ``status``: chains ``ok``, ``skipped`` (too large for the code alignment kernel: no score) or
``error``; assemblies ``ok``, ``empty`` (no chain pair to align), ``timeout`` (the per-pair time limit) or ``error``.
A failure while scoring one pair raises :class:`~foldmatch.errors.PairScoringError` (``on_error="raise"``, the
default) or scores the pair 0 with status ``error`` and logs a WARNING naming it (``on_error="warn"``;
:mod:`foldmatch.structural.failures`). A target the store holds but the scorer cannot take (its record is refused)
is such a failure (stage ``"target record"``); a store fault (a missing id, a corrupt store) is the database's and
always raises. After a rerank, one summary per kind (failed pairs: WARNING; timeouts: WARNING; empty pairs: INFO;
skipped pairs: WARNING; assembly chain pairs the kernel skipped: INFO), counted before ``min_tm``.

Both reranks score a query's targets on ``num_workers`` threads (the hits are the same for any number) and run with
BLAS at one thread for the whole call (``code_alignment._in_process_regime``): the limit is
process-wide, so other threads of the process run BLAS at one thread while a rerank is active.

:class:`StructureQueryComputer` makes the queries: one ESM3 pass with coordinates per chain gives the vectors (the
aggregator) and the S8 query encodings.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from foldmatch.structural import system as _system
from foldmatch.structural.chain import (ChainQuery, ChainTarget, query_encodings, query_from_rows, score_chains,
                                        worker_threads)

if TYPE_CHECKING:  # imported lazily where used
    from foldmatch.structural.assembly import AssemblyRecord

logger = logging.getLogger(__name__)

#: Failed pairs named in the summary warning.
_SHOWN_FAILURES = 10


@dataclass(frozen=True)
class StructureHit:
    """One chain-path Stage-2 row. ``status``: ``ok``, ``skipped`` (the code alignment was too large for the kernel:
    ``qtm`` / ``ttm`` NaN) or ``error`` (the pair failed under ``on_error="warn"``: ``qtm = ttm = 0``, ``n_aligned``
    0); ``reason``: ``""`` for ok, else why."""
    target: str
    embscore: float
    qtm: float
    ttm: float
    n_aligned: int
    status: str = "ok"
    reason: str = ""

    @property
    def skipped(self) -> bool:
        return self.status == "skipped"

    @property
    def tm(self) -> float:
        return max(self.qtm, self.ttm)


@dataclass(frozen=True)
class AssemblyStructureHit:
    """One assembly-path Stage-2 row. ``status``: ``ok``, ``empty`` (no chain pair to align), ``timeout`` (the
    per-pair time limit) or ``error`` (a failure under ``on_error="warn"``); every row that is not ok has ``qtm = ttm
    = 0`` and ``n_aligned = n_chain_pairs = 0``. ``n_aligned``: the residue pairs of the final superposition;
    ``n_chain_pairs``: the chain pairs of the final mapping (including mapped chain pairs left without residue pairs);
    ``reason``: ``""`` for ok, else why."""
    target: str
    embscore: float
    qtm: float
    ttm: float
    n_aligned: int
    n_chain_pairs: int
    status: str
    reason: str = ""

    @property
    def tm(self) -> float:
        return max(self.qtm, self.ttm)


def _order(hit: StructureHit):
    return (hit.skipped, -(0.0 if hit.skipped else hit.tm), -hit.embscore, hit.target)


def _assembly_order(hit: AssemblyStructureHit):
    return (-hit.tm, -hit.embscore, hit.target)


def _warn_failed(failed: List[Tuple[str, str]], total: int) -> None:
    """The summary of the failed pairs ``(query, target)`` of a rerank of ``total`` pairs."""
    if not failed:
        return
    shown = ", ".join(f"{q} / {t}" for q, t in failed[:_SHOWN_FAILURES])
    more = ", ..." if len(failed) > _SHOWN_FAILURES else ""
    logger.warning(f"{len(failed)} of {total} pair(s) failed and were scored 0 (status error): {shown}{more}")


def _filtered(hits: list, min_tm: Optional[float], *, skipped: bool = False) -> list:
    """``hits`` with ``tm >= min_tm`` (every status; a pair scored 0 is dropped when ``min_tm > 0``; with
    ``skipped``, pairs without a score dropped)."""
    if min_tm is None:
        return hits
    return [h for h in hits if not (skipped and h.skipped) and h.tm >= min_tm]


def rerank_chains(queries: Mapping[str, ChainQuery], results: Mapping[str, Tuple[Sequence[str], Sequence[float]]],
                  store, system, *, min_tm: Optional[float] = None, on_error: str = "raise",
                  num_workers: Optional[int] = 1) -> Dict[str, List[StructureHit]]:
    """Each query's Stage-1 hits (``results``: ``{query id: (target ids, embedding scores)}``) scored by the chain
    path and sorted (module docstring). ``min_tm``: keep only hits with ``tm >= min_tm`` (skipped pairs dropped; a
    failed pair, scored 0, too when ``min_tm > 0``). ``on_error``: ``"raise"`` or ``"warn"`` (module docstring); per
    query, one ``store.get`` of its targets (a store fault raises), then each target's record (a record the scorer
    refuses: stage ``"target record"``), then :func:`~foldmatch.structural.chain.score_chains`.
    ``num_workers``: the threads that score a query's targets, as there (0 or 1: the calling thread; ``None``: one per
    physical core, at most :data:`~foldmatch.structural.chain.MAX_DEFAULT_WORKERS`). The hits are the same.

    Runs with BLAS at one thread for the whole call (process-wide while it is active)."""
    from foldmatch.search import code_alignment, swkern
    from foldmatch.structural import native
    from foldmatch.structural.failures import check_on_error, pair_failed
    mode = check_on_error(on_error)
    workers = worker_threads(num_workers)
    kern, lib = swkern.load(), native.load()
    out: Dict[str, List[StructureHit]] = {}
    n_skipped = total = 0
    failed: List[Tuple[str, str]] = []
    with code_alignment._in_process_regime():
        for qid, (tids, scores) in results.items():
            tids = list(tids)
            records = store.get(tids)                       # a store fault: the database's, never a pair's
            rows: List[Optional[tuple]] = [None] * len(tids)
            built: List[Tuple[int, ChainTarget]] = []
            for k, t in enumerate(tids):
                rec = records[t]                            # an id the store left out: a store fault, raised
                try:
                    built.append((k, ChainTarget.from_records(t, rec)))
                except Exception as e:  # noqa: BLE001 -- the pair's failure; not BaseException
                    rows[k] = (0.0, 0.0, 0, "error", pair_failed(e, mode, query=qid, target=t,
                                                                  stage="target record"))
            s = score_chains(queries[qid], [b for _, b in built], system, kernel=kern, library=lib, on_error=mode,
                             num_workers=workers)
            for i, (k, _) in enumerate(built):
                rows[k] = (float(s.qtm[i]), float(s.ttm[i]), int(s.n_aligned[i]), str(s.status[i]), s.reason[i])
            hits = [StructureHit(t, float(e), *row) for t, e, row in zip(tids, scores, rows)]
            total += len(hits)
            n_skipped += sum(h.skipped for h in hits)
            failed.extend((qid, h.target) for h in hits if h.status == "error")
            out[qid] = sorted(_filtered(hits, min_tm, skipped=True), key=_order)
    if n_skipped:
        where = "listed after the scored hits" if min_tm is None else "dropped by min_tm"
        logger.warning(f"{n_skipped} pair(s) were too large for the code alignment kernel and have no structural "
                       f"score (empty tm, qtm, ttm and n_aligned; {where})")
    _warn_failed(failed, total)
    return out


def rerank_assemblies(queries: Mapping[str, "AssemblyRecord"],
                      results: Mapping[str, Tuple[Sequence[str], Sequence[float]]], store, system, *,
                      min_tm: Optional[float] = None, on_error: str = "raise", time_limit: Optional[float] = None,
                      num_workers: Optional[int] = 1) -> Dict[str, List[AssemblyStructureHit]]:
    """Each query assembly's Stage-1 hits (``results``: ``{query id: (target ids, embedding scores)}``) scored by the
    assembly path (:func:`~foldmatch.structural.assembly.score_stored`, its default gate) and sorted (module
    docstring). ``queries``: ``{query id: AssemblyRecord}`` with query encodings
    (:meth:`StructureQueryComputer.assembly_queries`); ``store``: an assembly structure store. Per query, one
    ``store.get`` of its targets (a store fault raises), then one
    :func:`~foldmatch.structural.assembly.score_stored` call with them (a record the engine refuses: stage
    ``"target record"``).

    ``min_tm``: keep only hits with ``tm >= min_tm`` (every status; a pair scored 0 is dropped when ``min_tm > 0``);
    ``on_error``: ``"raise"`` or ``"warn"`` (module docstring); ``time_limit``: seconds per pair (``None``: 600 s up
    to 24 kept chains on both sides, else 3,600 s; ``math.inf`` disables it); ``num_workers``: the threads that score
    a query's targets, as in :func:`rerank_chains` but ``None`` uses at most
    :data:`~foldmatch.structural.assembly.MAX_DEFAULT_WORKERS` (16). The hits are the same. The summaries count every
    pair, before ``min_tm``.

    Runs with BLAS at one thread for the whole call (process-wide while it is active)."""
    from foldmatch.search import code_alignment, swkern
    from foldmatch.structural import native
    from foldmatch.structural.assembly import MAX_DEFAULT_WORKERS, score_stored
    from foldmatch.structural.failures import check_on_error
    from foldmatch.structural.outcome import check_time_limit
    mode = check_on_error(on_error)
    time_limit = check_time_limit(time_limit)               # a ValueError before any store read or pair
    workers = worker_threads(num_workers, MAX_DEFAULT_WORKERS)
    kern, lib = swkern.load(), native.load()
    out: Dict[str, List[AssemblyStructureHit]] = {}
    total = n_timeout = n_empty = n_sw_skipped = n_sw_skipped_pairs = 0
    failed: List[Tuple[str, str]] = []
    with code_alignment._in_process_regime():
        for qid, (tids, scores) in results.items():
            query = queries[qid]
            tids = list(tids)
            records = store.get(tids)                       # a store fault: the database's, never a pair's
            entries = [(t, records[t]) for t in tids]       # an id the store left out: a store fault, raised
            rows = []
            for r in score_stored(query, entries, system, time_limit=time_limit, on_error=mode, kernel=kern,
                                  library=lib, num_workers=workers):
                rows.append((float(r.qtm), float(r.ttm), int(r.n_aligned), int(r.n_chain_pairs), r.status, r.reason))
                if r.counts.n_sw_skipped:
                    n_sw_skipped += int(r.counts.n_sw_skipped)
                    n_sw_skipped_pairs += 1
            hits = [AssemblyStructureHit(t, float(e), *row) for t, e, row in zip(tids, scores, rows)]
            total += len(hits)
            n_timeout += sum(h.status == "timeout" for h in hits)
            n_empty += sum(h.status == "empty" for h in hits)
            failed.extend((qid, h.target) for h in hits if h.status == "error")
            out[qid] = sorted(_filtered(hits, min_tm), key=_assembly_order)
    _warn_failed(failed, total)
    if n_timeout:
        logger.warning(f"{n_timeout} pair(s) reached the per-pair time limit and were scored 0 (status timeout)")
    if n_empty:
        logger.info(f"{n_empty} pair(s) had no chain pair to align (status empty, scored 0)")
    if n_sw_skipped:
        logger.info(f"{n_sw_skipped} chain pair(s) in {n_sw_skipped_pairs} assembly pair(s) were too large for the "
                    f"code alignment kernel and were not aligned (taken as unrelated)")
    return out


def _vector(tensor) -> np.ndarray:
    """A torch vector (or array) as float32 ``[D]``."""
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu().numpy()
    return np.asarray(tensor, dtype=np.float32).reshape(-1)


def _refuse_non_finite(path: Path, label: str, q16: np.ndarray) -> None:
    from foldmatch.errors import RefusalError
    if not np.isfinite(q16).all():
        raise RefusalError(f"{path}: chain {label}: its query encodings are not finite (NaN or Inf); the structural "
                           f"Stage 2 cannot score this query")


class StructureQueryComputer:
    """ESM3 (with coordinates), the aggregator and the system's S8 head, loaded once; :meth:`chain_queries` gives a
    structure file's chain ids, chain vectors and chain-path queries, :meth:`assembly_queries` an assembly's id,
    vector and assembly-path query."""

    def __init__(self, system=_system.DEFAULT_STRUCTURE_CODES, *, min_res: int = 10, max_res: Optional[int] = None,
                 accelerator="auto", local_files_only: bool = False):
        import torch
        from foldmatch.search.embedding_computer import load_foldmatch
        self.system = _system.get(system) if isinstance(system, str) else _system.registered(system)
        accelerator = getattr(accelerator, "value", accelerator)
        if accelerator == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif accelerator == "cpu":
            device = torch.device("cpu")
        else:
            device = torch.device("cuda")
        self.device = device
        # the head first: a missing bundle is refused before ESM3 is loaded
        self.head = _system.load_head(self.system, device=device, local_files_only=local_files_only)
        self.foldmatch = load_foldmatch(min_res=min_res, max_res=max_res, accelerator=accelerator)

    def chain_queries(self, path, structure_format="mmcif",
                      chain_id: Optional[str] = None) -> Tuple[List[str], np.ndarray, Dict[str, ChainQuery]]:
        """``(ids, vectors float32 [B, D], {id: ChainQuery})`` of the file's protein chains (or of ``chain_id``),
        ids ``<file stem>.<chain>`` as the build names them. A file without such a chain gives no ids. A chain whose
        query encodings are not finite is refused (:class:`~foldmatch.errors.RefusalError` naming the file and the
        chain)."""
        path = Path(path)
        chains = self.foldmatch.residue_embedding_by_chain_with_geometry(
            src_structure=path, structure_format=structure_format, chain_id=chain_id)
        ids, vectors, queries = [], [], {}
        for name, (rows, geometry) in chains.items():
            qid = f"{path.stem}.{name}"
            query = query_from_rows(qid, rows, geometry, self.head)
            _refuse_non_finite(path, name, query.q16)
            ids.append(qid)
            vectors.append(_vector(self.foldmatch.aggregator_embedding(rows)))
            queries[qid] = query
        arr = (np.ascontiguousarray(np.stack(vectors)) if vectors else np.zeros((0, 0), np.float32))
        return ids, arr, queries

    def assembly_queries(self, path, structure_format="mmcif", assembly_id: Optional[str] = None, max_res_n: int = 0
                         ) -> Tuple[List[str], np.ndarray, Dict[str, "AssemblyRecord"]]:
        """``([id], vectors float32 [1, D], {id: AssemblyRecord})`` of the file's assembly ``assembly_id``, or of the
        whole file without it; id ``<file stem>-<assembly_id>`` (``<file stem>-0`` for the whole file) as the build
        names it.

        Every protein chain of the assembly, one per copy, is a chain of the query (one ESM3 pass each,
        :meth:`foldmatch.foldmatch.FoldMatch.residue_embedding_by_assembly_with_geometry`), with its chain vector
        (:meth:`~foldmatch.foldmatch.FoldMatch.chain_vector`, as the build records it) and its S8 query encodings;
        the Stage-1 vector is the aggregator over the rows of the chains of at least ``min_res`` residues, the
        embedding scoring's assembly vector bit for bit. No such chain: ``([], (0, 0), {})`` (the caller refuses, as
        for embedding scoring). Refused (:class:`~foldmatch.errors.RefusalError`, naming the file and the chain):
        query encodings that are not finite, and an assembly without a chain with a CA atom. ``max_res`` refuses as
        in the embedding scoring; never a truncation. ``max_res_n`` > 0 truncates: the query, its Stage-1 vector and
        its chains alike, is the assembly up to the chain that takes the rows of the embedded chains over it, as
        ``build structures --max-res-n`` stores an entry. ESM3 and the aggregator run outside the one-thread BLAS
        limit; the record (its Stage A) is built after them, inside it."""
        import torch
        from foldmatch.errors import RefusalError
        from foldmatch.structural.assembly import AssemblyChain, AssemblyRecord
        from foldmatch.structural.failures import chain_label
        from foldmatch.utils.structure_parser import WHOLE_FILE_ASSEMBLY_ID
        path = Path(path)
        chains = self.foldmatch.residue_embedding_by_assembly_with_geometry(
            src_structure=path, structure_format=structure_format, assembly_id=assembly_id, max_res_n=max_res_n)
        embedded = [rows for rows, info in chains if info.embedded]
        if not embedded:
            return [], np.zeros((0, 0), np.float32), {}
        qid = f"{path.stem}-{assembly_id if assembly_id is not None else WHOLE_FILE_ASSEMBLY_ID}"
        vector = _vector(self.foldmatch.aggregator_embedding(torch.cat(embedded, dim=0)))
        members = []
        for rows, info in chains:
            label = chain_label(info.geometry.name, info.copy)
            if rows.dim() != 2 or rows.shape[0] != len(info.geometry) + 2:
                raise ValueError(f"{path}: chain {label}: ESM3 gave {tuple(rows.shape)} rows for "
                                 f"{len(info.geometry)} residues (expected {len(info.geometry) + 2} with BOS and EOS)")
            q16 = query_encodings(rows, self.head)
            _refuse_non_finite(path, label, q16)
            members.append(AssemblyChain.from_geometry(
                info.geometry, copy=info.copy, entity=info.entity, entity_seq_id=info.entity_seq_id,
                vector=_vector(self.foldmatch.chain_vector(rows)), q16=q16))
        if not any(len(c.ca) for c in members):
            where = "the structure" if assembly_id is None else f"assembly {assembly_id}"
            raise RefusalError(f"{path}: no protein chain of {where} has a CA atom (chains "
                               f"{', '.join(chain_label(c.name, c.copy) for c in members)}); the structural Stage 2 "
                               f"cannot score this query")
        return [qid], np.ascontiguousarray(vector[None, :]), {qid: AssemblyRecord(qid, members)}
