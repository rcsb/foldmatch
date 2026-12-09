"""Structural Stage 2 of a structure query (``fm-search query structure(s) --scoring structure``), chain path.

Stage 1 (the embedding search) gives each query chain its top K database chains; :func:`rerank_chains` scores every
one of them with the chain path (:mod:`foldmatch.structural.chain`) from the database's structure store and sorts
them by ``tm`` (descending; a pair the kernel skipped, without a score, last), then by the embedding score
(descending), then by target id. :class:`StructureQueryComputer` makes the queries: one ESM3 pass with coordinates
per chain gives both the chain vector (the aggregator) and the S8 query encodings.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from foldmatch.structural import system as _system
from foldmatch.structural.chain import ChainQuery, query_from_rows, score_chains, targets_from_store

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StructureHit:
    """One Stage-2 row: ``qtm`` / ``ttm`` NaN when the code alignment was skipped (too large for the kernel)."""
    target: str
    embscore: float
    qtm: float
    ttm: float
    n_aligned: int

    @property
    def skipped(self) -> bool:
        return math.isnan(self.qtm)

    @property
    def tm(self) -> float:
        return max(self.qtm, self.ttm)


def _order(hit: StructureHit):
    return (hit.skipped, -(0.0 if hit.skipped else hit.tm), -hit.embscore, hit.target)


def rerank_chains(queries: Mapping[str, ChainQuery], results: Mapping[str, Tuple[Sequence[str], Sequence[float]]],
                  store, system, *, min_tm: Optional[float] = None) -> Dict[str, List[StructureHit]]:
    """Each query's Stage-1 hits (``results``: ``{query id: (target ids, embedding scores)}``) scored by the chain
    path and sorted (module docstring). ``min_tm``: keep only hits with ``tm >= min_tm`` (skipped pairs dropped)."""
    from foldmatch.search import swkern
    from foldmatch.structural import native
    kern, lib = swkern.load(), native.load()
    out: Dict[str, List[StructureHit]] = {}
    n_skipped = 0
    for qid, (tids, scores) in results.items():
        tids = list(tids)
        targets = targets_from_store(store, tids)
        s = score_chains(queries[qid], targets, system, kernel=kern, library=lib)
        hits = [StructureHit(target=t, embscore=float(e), qtm=float(s.qtm[k]), ttm=float(s.ttm[k]),
                             n_aligned=int(s.n_aligned[k])) for k, (t, e) in enumerate(zip(tids, scores))]
        n_skipped += int(s.skipped.sum())
        if min_tm is not None:
            hits = [h for h in hits if not h.skipped and h.tm >= min_tm]
        out[qid] = sorted(hits, key=_order)
    if n_skipped:
        logger.warning(f"{n_skipped} pair(s) were too large for the code alignment kernel and have no structural "
                       f"score (empty tm, qtm, ttm and n_aligned; listed after the scored hits)")
    return out


class StructureQueryComputer:
    """ESM3 (with coordinates), the aggregator and the system's S8 head, loaded once; :meth:`chain_queries` gives a
    structure file's chain ids, chain vectors and chain-path queries."""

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
        ids ``<file stem>.<chain>`` as the build names them. A file without such a chain gives no ids."""
        path = Path(path)
        chains = self.foldmatch.residue_embedding_by_chain_with_geometry(
            src_structure=path, structure_format=structure_format, chain_id=chain_id)
        ids, vectors, queries = [], [], {}
        for name, (rows, geometry) in chains.items():
            qid = f"{path.stem}.{name}"
            vector = self.foldmatch.aggregator_embedding(rows)
            if hasattr(vector, "detach"):
                vector = vector.detach().cpu().numpy()
            ids.append(qid)
            vectors.append(np.asarray(vector, dtype=np.float32).reshape(-1))
            queries[qid] = query_from_rows(qid, rows, geometry, self.head)
        arr = (np.ascontiguousarray(np.stack(vectors)) if vectors else np.zeros((0, 0), np.float32))
        return ids, arr, queries
