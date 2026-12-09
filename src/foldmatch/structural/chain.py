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
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from foldmatch.structural import native
from foldmatch.structural.records import NO_INS_CODE, ChainGeometry, ChainRecord
from foldmatch.structural.tmscore import BoundedTM, Transform, tm_score_bounded

#: Fewer aligned CA pairs than this score 0 (E0's rule).
MIN_PAIRS = 3
#: Targets per fmsw call.
CHUNK = 2000

#: A residue's key in alignments: (chain name, residue number, insertion code; "" = none).
ResidueKey = Tuple[str, int, str]


@dataclass(frozen=True)
class ChainSide:
    """One side's residue map: ``row_ca`` int64 ``[L]`` (each code row's index among the residues with a CA, ``-1``
    for none), ``ca`` float64 ``[n_ca, 3]`` C-contiguous, and ``keys``, each row's :data:`ResidueKey`."""
    row_ca: np.ndarray
    ca: np.ndarray
    keys: Tuple[ResidueKey, ...]

    @property
    def n_rows(self) -> int:
        return len(self.row_ca)

    @property
    def n_ca(self) -> int:
        return len(self.ca)

    @classmethod
    def from_records(cls, records: Sequence[ChainRecord]) -> "ChainSide":
        """The rows of ``records`` in order (several records: their ``row_ca`` shifted by the CAs before them)."""
        row_ca, ca, keys, off = [], [], [], 0
        for rec in records:
            r = np.asarray(rec.row_ca, dtype=np.int64)
            row_ca.append(np.where(r >= 0, r + off, -1))
            ca.append(np.asarray(rec.ca, dtype=np.float64))
            keys.extend((rec.name, k[0], k[1]) for k in rec.row_keys())
            off += rec.n_ca
        return cls(row_ca=np.concatenate(row_ca) if row_ca else np.zeros(0, np.int64),
                   ca=np.ascontiguousarray(np.concatenate(ca) if ca else np.zeros((0, 3))),
                   keys=tuple(keys))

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


@dataclass(frozen=True)
class ChainScores:
    """Per target (in the order given): ``qtm``, ``ttm`` float64 (NaN = skipped by the kernel), ``n_aligned`` int64
    (aligned CA pairs), ``sw_score`` float32 (the code alignment's score; NaN = skipped) and ``skipped``."""
    qtm: np.ndarray
    ttm: np.ndarray
    n_aligned: np.ndarray
    sw_score: np.ndarray
    skipped: np.ndarray

    @property
    def tm(self) -> np.ndarray:
        """``max(qtm, ttm)`` (NaN for a skipped pair)."""
        return np.maximum(self.qtm, self.ttm)


@dataclass(frozen=True)
class ChainAlignment:
    """One pair's alignment (:func:`align_chains`): the scores, the aligned residue pairs the TM-score used
    (``query_rows`` / ``target_rows``: code rows; ``query_keys`` / ``target_keys``: their residue keys) and the
    superposition of the reported score (``transform``: ``x_target = R @ x_query + t``; ``None`` when there is none),
    plus the full code-alignment path (``path``: int32 ``[P, 2]`` rows, ``-1`` = gap)."""
    qtm: float
    ttm: float
    n_aligned: int
    sw_score: float
    skipped: bool
    query_rows: np.ndarray
    target_rows: np.ndarray
    query_keys: Tuple[ResidueKey, ...]
    target_keys: Tuple[ResidueKey, ...]
    transform: Optional[Transform]
    path: np.ndarray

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


def _layout(targets: Sequence[ChainTarget]):
    lens = np.array([len(t.codes) for t in targets], np.int64)
    starts = np.zeros(len(targets), np.int64)
    if len(targets) > 1:
        np.cumsum(lens[:-1], out=starts[1:])
    codes = np.ascontiguousarray(np.concatenate([t.codes for t in targets])) if targets else np.zeros((0, 8), np.uint8)
    return codes, starts, lens


def score_chains(query: ChainQuery, targets: Sequence[ChainTarget], system, *, kernel=None,
                 library: Optional[native.Library] = None, chunk: int = CHUNK) -> ChainScores:
    """The chain path's scores of ``query`` against every target (module docstring)."""
    from foldmatch.search import swkern
    kern = kernel or swkern.load()
    lib = library or native.load()
    params = system.setting_chain.params()
    n = len(targets)
    qtm = np.full(n, np.nan)
    ttm = np.full(n, np.nan)
    n_aligned = np.zeros(n, np.int64)
    sw = np.full(n, np.nan, np.float32)
    skipped = np.zeros(n, bool)
    if not n:
        return ChainScores(qtm, ttm, n_aligned, sw, skipped)
    qp = swkern.query_prep(np.ascontiguousarray(query.q16), kern)
    codes, starts, lens = _layout(targets)
    for c0 in range(0, n, int(chunk)):
        js = np.arange(c0, min(n, c0 + int(chunk)))
        r = swkern.align(qp, codes, starts[js], params, lengths=lens[js], kernel=kern)
        for k, j in enumerate(js.tolist()):
            if r.skipped[k]:
                skipped[j] = True
                continue
            qtm[j] = ttm[j] = 0.0
            sw[j] = r.scores[k]
            count, res, _ = _score(query.side, targets[j].side, r.path_of(k), lib)
            n_aligned[j] = count
            if res is not None:
                qtm[j], ttm[j] = res.qtm, res.ttm
    return ChainScores(qtm, ttm, n_aligned, sw, skipped)


def align_chains(query: ChainQuery, target: ChainTarget, system, *, kernel=None,
                 library: Optional[native.Library] = None) -> ChainAlignment:
    """One pair's chain-path alignment, with the aligned residue pairs and the superposition (D8: the library API;
    the scores equal :func:`score_chains`'s)."""
    from foldmatch.search import swkern
    kern = kernel or swkern.load()
    lib = library or native.load()
    qp = swkern.query_prep(np.ascontiguousarray(query.q16), kern)
    codes, starts, lens = _layout([target])
    r = swkern.align(qp, codes, starts, system.setting_chain.params(), lengths=lens, kernel=kern)
    empty = np.zeros(0, np.int64)
    if r.skipped[0]:
        return ChainAlignment(np.nan, np.nan, 0, float("nan"), True, empty, empty, (), (), None,
                              np.zeros((0, 2), np.int32))
    path = np.asarray(r.path_of(0)).reshape(-1, 2).copy()
    count, res, (qr, tr) = _score(query.side, target.side, path, lib)
    qtm = ttm = 0.0
    transform = None
    if res is not None:
        qtm, ttm = res.qtm, res.ttm
        transform = res.transform_q if qtm >= ttm else res.transform_t
    return ChainAlignment(qtm=qtm, ttm=ttm, n_aligned=count, sw_score=float(r.scores[0]), skipped=False,
                          query_rows=qr.astype(np.int64), target_rows=tr.astype(np.int64),
                          query_keys=tuple(query.side.keys[i] for i in qr.tolist()),
                          target_keys=tuple(target.side.keys[i] for i in tr.tolist()),
                          transform=transform, path=path)


def query_from_rows(id: str, rows, geometry: ChainGeometry, head) -> ChainQuery:
    """A chain's query from its ESM3 rows with coordinates (``[L + 2, 1536]``, BOS and EOS included), its parse and
    the system's head (:class:`foldmatch.model.residue_code_encoder.ResidueCodeHead`): ``encode_query`` of rows
    ``1..L``, as the build's structure records encode rows ``1..L`` (``modules/residue_payloads.py``)."""
    if rows.dim() != 2 or rows.shape[0] != len(geometry) + 2:
        raise ValueError(f"{id}: ESM3 gave {tuple(rows.shape)} rows for {len(geometry)} residues "
                         f"(expected {len(geometry) + 2} with BOS and EOS)")
    q16 = np.ascontiguousarray(head.encode_query(rows[1:-1]).cpu().numpy(), dtype=np.float16)
    return ChainQuery(id=id, q16=q16, side=ChainSide.from_geometry(geometry))


def targets_from_store(store, ids: Sequence[str]) -> List[ChainTarget]:
    """The chain-path targets of ``ids`` from a structure store (:class:`foldmatch.structural.store.StructureStore`),
    in the order of ``ids``."""
    records = store.get(ids)
    return [ChainTarget.from_records(i, records[i]) for i in ids]
