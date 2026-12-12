"""The correspondences of the assembly path: E1's cell P-id (research ``c_engine.corr_for`` + ``e1.cells``).

The mapper input (:func:`mapper_input`, MI-rel under policy F2n) is the consistent chain pairs of step 1's codes; a
pair without any gives every admissible pair (consistent or unrelated-orphan: the remote fallback). On each mapper
input pair, in ``(i, j)`` order: chains with identical entity sequences get the identity map on ``label_seq_id``
(:func:`identity_map`, in value order); the others, and identical pairs whose identity map is undefined (repeated
numbers), get the S8 code alignment at setting D, one kernel call per query chain (``i`` ascending, its target chains
``j`` ascending), counted ``n_sw_corr`` per pair. A pair whose alignment has no hit has no correspondence. With no
mapper input pair holding a correspondence, the pair's status is ``empty`` with research's reason text.

Index-keyed: chain pairs ``(i, j)`` (kept-chain indices), correspondences int32 ``[n, 2]`` (query, target CA-residue
indices). Records are read as :mod:`foldmatch.structural.stepone` says, plus ``eid`` (``entity_seq_id`` per kept
chain) and ``label_seq_id`` (int32 per kept chain, one per CA residue).

numpy only at import.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, MutableMapping, Optional, Sequence, Tuple

import numpy as np

from foldmatch.structural import stepone
from foldmatch.structural.outcome import Deadline, Where

Pair = Tuple[int, int]
Trace = Optional[Callable[[str, object], None]]

#: Research's empty reasons (cells ``build_cell_input`` under cell P-id: MI-rel, F2n, codes+id).
EMPTY_NO_INPUT = "no mapper-input pair (MI-rel, F2n)"
EMPTY_NO_CORR = "no codes+id correspondence on the {n} mapper-input chain pairs"


@dataclass(frozen=True)
class CellInput:
    """The mapper's input for one pair (trace event ``"cell"``).

    ``identical``: chain pairs with identical entity sequences, sorted; ``corr_keys`` / ``corr_score``: the code
    alignments at D that hit (research ``corr_set``: keys, and ``(i, j, S)``), the non-identical pairs first, then
    the identical pairs without an identity map, each in ``(i, j)`` order; ``mi``: the mapper input, sorted;
    ``corr``: ``(i, j, int32 [n, 2])`` per mapper input pair with a correspondence (possibly empty), in ``(i, j)``
    order; ``effective``: the ``corr`` pairs with at least one row; ``adm``: the pairs F2n admits; ``allowed``: the
    pairs the mapper may map (= ``mi``); ``fallback``: the remote fallback applied; ``counts``: research's cell counts;
    ``empty_reason``: set when ``effective`` is empty (status ``empty``); ``scores``: ``corr_score``'s finite scores;
    ``n_sw_corr``: code alignments run; ``n_identity``: identity maps used."""
    identical: Tuple[Pair, ...]
    corr_keys: Tuple[Pair, ...]
    corr_score: Tuple[Tuple[int, int, float], ...]
    mi: Tuple[Pair, ...]
    corr: Tuple[Tuple[int, int, np.ndarray], ...]
    effective: Tuple[Pair, ...]
    adm: Tuple[Pair, ...]
    allowed: Tuple[Pair, ...]
    fallback: bool
    counts: Dict[str, Optional[int]]
    empty_reason: Optional[str]
    scores: Tuple[Tuple[int, int, float], ...]
    n_sw_corr: int
    n_identity: int

    def corr_dict(self) -> Dict[Pair, np.ndarray]:
        """``corr`` as ``{(i, j): int32 [n, 2]}`` in its order."""
        return {(i, j): a for i, j, a in self.corr}


def identity_map(lsi_q: np.ndarray, lsi_t: np.ndarray) -> Optional[np.ndarray]:
    """E0's identity map (research ``cells.identity_map``, verbatim): residue pairs with equal ``label_seq_id``, int32
    ``[n, 2]`` (query, target CA-residue indices) in ``label_seq_id`` value order; ``None`` when a chain's numbers are
    not unique."""
    a = np.asarray(lsi_q, dtype=np.int64)
    b = np.asarray(lsi_t, dtype=np.int64)
    if len(np.unique(a)) != len(a) or len(np.unique(b)) != len(b):
        return None
    _, ia, ib = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    return np.stack([ia.astype(np.int32), ib.astype(np.int32)], axis=1).reshape(-1, 2)


def _pairs_with(codes: np.ndarray, n_t: int, allowed: Sequence[int]) -> Tuple[Pair, ...]:
    ks = np.flatnonzero(np.isin(np.asarray(codes), np.asarray(allowed, dtype=np.int8))).tolist()
    return tuple(divmod(k, n_t) for k in ks)


def mapper_input(codes: np.ndarray, n_t: int) -> Tuple[Pair, ...]:
    """MI-rel under F2n (research ``cells.mapper_input``): the consistent chain pairs of ``codes`` (int8
    ``[n_q * n_t]``, query chains outer), else every admissible pair (consistent or unrelated-orphan); sorted."""
    pairs = _pairs_with(codes, n_t, (stepone.CONSISTENT,))
    if pairs:
        return pairs
    return _pairs_with(codes, n_t, stepone.F2N)


def admissible(codes: np.ndarray, n_t: int) -> Tuple[Pair, ...]:
    """The chain pairs F2n admits (consistent or unrelated-orphan), sorted."""
    return _pairs_with(codes, n_t, stepone.F2N)


def remote_fallback(codes: np.ndarray) -> bool:
    """Whether MI-rel's remote fallback applies: no consistent chain pair."""
    return not bool((np.asarray(codes) == stepone.CONSISTENT).any())


def _frozen(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def correspondences(pq: "stepone.PreparedQuery", target, step: "stepone.StepOne", counts: MutableMapping[str, int],
                    deadline: Deadline, where: Where, *, params_d, kernel, trace: Trace = None) -> CellInput:
    """The cell input of one pair (module docstring). ``counts`` gets ``n_sw_corr`` (and ``n_sw_skipped``) in place;
    ``params_d``: the fmsw ``DPParams`` of setting D. Emits the ``"sw"`` events of its kernel calls and ``"cell"``."""
    q = pq.record
    n_q, n_t = int(q.n_chains), int(target.n_chains)
    identical = tuple((i, j) for i in range(n_q) for j in range(n_t) if q.eid[i] == target.eid[j])
    ident = set(identical)
    mi = mapper_input(step.codes, n_t)
    imaps: Dict[Pair, Optional[np.ndarray]] = {}
    for p in mi:
        if p in ident:
            imaps[p] = identity_map(q.label_seq_id[p[0]], target.label_seq_id[p[1]])
    first = [p for p in mi if p not in ident]
    second = [p for p in mi if p in ident and imaps[p] is None]
    need: Dict[int, List[int]] = {}
    for (i, j) in sorted(first + second):
        need.setdefault(i, []).append(j)
    got: Dict[Pair, stepone.SwHit] = {}
    for i, js in need.items():
        hits = stepone.sw_batch(pq, i, target, js, params_d, "D", counts, deadline, where, kernel=kernel,
                                trace=trace)
        for j, r_ in zip(js, hits):
            got[(i, j)] = r_
    base: Dict[Pair, np.ndarray] = {}
    score: Dict[Pair, float] = {}
    n_sw_corr = 0
    for p in first + second:
        s, qi, ti, S = got[p]
        n_sw_corr += 1
        if s == stepone.HIT:
            base[p] = _frozen(np.stack([qi, ti], 1).astype(np.int32))
            score[p] = S
    stepone._count(counts, "n_sw_corr", n_sw_corr)
    corr: Dict[Pair, np.ndarray] = {}
    n_identity = n_identity_skipped = 0
    for p in mi:
        if p in ident:
            im = imaps[p]
            if im is not None:
                corr[p] = _frozen(im)
                n_identity += 1
                continue
            n_identity_skipped += 1
        a = base.get(p)
        if a is not None:
            corr[p] = np.asarray(a, dtype=np.int32).reshape(-1, 2)
    effective = tuple(p for p in sorted(corr) if len(corr[p]) > 0)
    cell_counts = dict(n_input=len(mi), n_listed=sum(1 for k in mi if k in base), n_with_corr=len(effective),
                       n_identity_map=n_identity, n_identity_skipped=n_identity_skipped, n_failed=None)
    why = None
    if not effective:
        why = EMPTY_NO_INPUT if not mi else EMPTY_NO_CORR.format(n=len(mi))
    out = CellInput(identical=identical, corr_keys=tuple(base),
                    corr_score=tuple((i, j, float(S)) for (i, j), S in score.items()), mi=mi,
                    corr=tuple((i, j, a) for (i, j), a in corr.items()), effective=effective,
                    adm=admissible(step.codes, n_t), allowed=mi, fallback=remote_fallback(step.codes),
                    counts=cell_counts, empty_reason=why,
                    scores=tuple((i, j, float(S)) for (i, j), S in score.items()
                                 if S is not None and math.isfinite(float(S))),
                    n_sw_corr=n_sw_corr, n_identity=n_identity)
    if trace is not None:
        trace("cell", out)
    return out
