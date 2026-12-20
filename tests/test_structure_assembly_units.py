"""P11 step 5 W2: the assembly path's records, pair driver and public API (``foldmatch.structural.assembly``).

Unit tests on hand-built integer inputs (no research code): the record (kept chains, CA counts, entities and
representatives, float64 chain vectors, codes layout, Stage A and bounds, read-only arrays, refusals,
``from_record`` / ``from_geometry`` / ``from_records``), the argument refusals of ``score_assemblies``, the pair
driver (statuses, the ``"pair start"`` deadline check, an injected clock, ``on_error`` raise / warn through an
explicit library whose TMc fails, MemoryError, KeyboardInterrupt, the stage and chains of a failure, the lazy query
prep, counters, trace events and their payload ownership), ``align_assemblies`` (equal to ``score_assemblies``, its
residue keys and its non-ok fields) and the import footprint.

Chains: +-1 query rows of a pattern with their sign bits as target codes (a chain aligned with a chain of the same
pattern gives a clean diagonal hit) and integer random-walk CA coordinates.
"""
import copy
import ctypes as C
import dataclasses
import logging
import math
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from foldmatch.errors import InternalError, PairScoringError
from foldmatch.structural import cells, mapper, native, polish, stepone
from foldmatch.structural import system as structure_system
from foldmatch.structural.assembly import (KAPPA, AssemblyAlignment, AssemblyChain, AssemblyPairScore,
                                           AssemblyRecord, StageCounts, align_assemblies, score_assemblies)
from foldmatch.structural.records import ChainGeometry, ChainRecord
from structure_assembly_cases import python_stages

_SRC = Path(__file__).resolve().parents[1] / "src"
N = 40
LOGGER = "foldmatch.structural"
STAGES = ("pair start", "step 1", "correspondences", "mapper", "polish", "final score")


@pytest.fixture(scope="module")
def libs(fmsw_libs):
    from foldmatch.search import swkern
    return swkern.load(), native.load()


@pytest.fixture(scope="module")
def system():
    return structure_system.get(structure_system.DEFAULT_STRUCTURE_CODES)


# =====================================================================================================================
# hand-built chains
# =====================================================================================================================
def _pattern(seed, n_rows):
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 2, size=(n_rows, 64)) * 2 - 1).astype(np.float16)


def _walk(seed, n):
    rng = np.random.default_rng(1000 + seed)
    return np.cumsum(rng.integers(-3, 4, size=(n, 3)), axis=0).astype(np.float64)


def achain(name, eid, *, n=N, copy=0, seed=1, shift=(0, 0, 0), ca=None, vec=(1.0, 0.0, 0.0), rows_without_ca=(),
           res_id=None, entity=None, q16=True, codes=True, ins=None):
    """A chain of ``n`` CA residues plus rows without a CA at ``rows_without_ca``; pattern and coordinates from
    ``seed``."""
    n_rows = n + len(rows_without_ca)
    row_ca = np.full(n_rows, -1, np.int64)
    has = np.ones(n_rows, bool)
    has[list(rows_without_ca)] = False
    row_ca[has] = np.arange(n)
    pat = _pattern(seed, n_rows)
    xyz = (_walk(seed, n) + np.asarray(shift, float)) if ca is None else np.asarray(ca, float)
    rid = np.arange(1, n_rows + 1, dtype=np.int32) if res_id is None else np.asarray(res_id, np.int32)
    return AssemblyChain(name=name, copy=copy, entity=entity or eid, entity_seq_id=eid,
                         vector=None if vec is None else np.asarray(vec, np.float32), row_ca=row_ca,
                         ca=xyz.astype(np.float32), res_id=rid, ins_code=ins or " " * n_rows,
                         codes=np.ascontiguousarray(np.packbits(pat > 0, axis=1)) if codes else None,
                         q16=np.ascontiguousarray(pat) if q16 else None)


def two_chain(id="Q", **kw):
    """Chains A (entity sA) and B (entity sB) 30 A apart."""
    return AssemblyRecord(id, [achain("A", "sA", seed=1, **kw), achain("B", "sB", seed=2, shift=(30, 0, 0), **kw)])


def moved(id, rec_chains, R, t):
    """The chains with CAs moved rigidly (``x -> R x + t``, integer R: exact)."""
    return AssemblyRecord(id, [dataclasses.replace(c, ca=(np.asarray(c.ca, float) @ np.asarray(R, float).T
                                                          + np.asarray(t, float)).astype(np.float32))
                               for c in rec_chains])


ROT = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])


def _canon(x):
    """A comparable form of a payload (floats by bits, arrays by dtype/shape/bytes)."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return (type(x).__name__,) + tuple((f.name, _canon(getattr(x, f.name))) for f in dataclasses.fields(x))
    if isinstance(x, np.ndarray):
        return ("nd", x.dtype.str, x.shape, x.tobytes())
    if isinstance(x, float):
        return ("f", x.hex())
    if isinstance(x, np.floating):
        return ("f", float(x).hex())
    if isinstance(x, dict):
        return ("d",) + tuple((k, _canon(v)) for k, v in x.items())
    if isinstance(x, (tuple, list)):
        return ("t",) + tuple(_canon(v) for v in x)
    return x


def _row_bits(r: AssemblyPairScore):
    return (r.query, r.target, r.status, r.qtm.hex(), r.ttm.hex(), r.n_aligned, r.n_chain_pairs, r.qL, r.tL, r.qn,
            r.tn, r.counts, r.reason, r.stage, r.chains)


class _FailingTmc:
    """A library whose TMc kernel reports status -2 (everything else is the real one)."""

    def __init__(self, lib):
        self._lib = lib
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self._lib, name)

    def e1b_tmc_short(self, *args):
        self.calls += 1
        return -2


def _tmc_pair():
    """Query A (sA) vs target B (sB): same pattern and coordinates, different entities -> SW at s14, then TMc."""
    return (AssemblyRecord("Q", [achain("A", "sA", seed=5)]),
            AssemblyRecord("T", [achain("B", "sB", seed=5)]))


# =====================================================================================================================
# records
# =====================================================================================================================
def test_record_keeps_chains_with_a_ca_and_counts_cas_not_rows(libs):
    zero = achain("Z", "sZ", n=0, rows_without_ca=(0, 1, 2))
    a = achain("A", "sA", seed=1, rows_without_ca=(0, 5, 41))
    b = achain("B", "sA", seed=2, n=45, shift=(30, 0, 0))
    c = achain("C", "sC", seed=3, n=45, shift=(0, 30, 0), copy=2)
    r = AssemblyRecord("X", [zero, a, b, c])
    assert r.n_chains == 3 and r.chain_keys == (("A", 0), ("B", 0), ("C", 2))
    assert r.chain_len.tolist() == [40, 45, 45] and r.L == 130
    assert r.offsets.tolist() == [0, 40, 85, 130] and r.ca_all.shape == (130, 3) and r.ca_all.dtype == np.float64
    assert [len(x) for x in r.ri] == [43, 45, 45] and r.ri[0].dtype == np.int64
    assert r.label_seq_id[0].dtype == np.int32
    assert r.label_seq_id[0].tolist() == [i + 1 for i in range(43) if i not in (0, 5, 41)]
    # entities in first appearance, representative = most CAs, first on ties
    assert r.ent_seq == ("sA", "sC") and r.chain_ent.tolist() == [0, 0, 1] and r.rep == (1, 2)
    assert r.code_start.tolist() == [0, 43, 88] and r.code_len.tolist() == [43, 45, 45]
    assert r.codes_all.shape == (133, 8) and r.codes_all.dtype == np.uint8
    assert r.side.n == 3 and r.side.L == (40, 45, 45) and r.side.total == 130 and r.side.ent == ("sA", "sA", "sC")
    assert r.bounds[0].shape == (3, 3) and r.bounds[1].shape == (3,)
    # float64 vectors, normalised as research does (float64 cast, then v / norm(v))
    v = np.asarray(a.vector, np.float64)
    assert np.array_equal(r.vec[0], v / np.linalg.norm(v)) and r.vec[0].dtype == np.float64
    for arr in (r.ca[0], r.ri[0], r.label_seq_id[0], r.ca_all, r.codes_all, r.q16[0], r.vec[0]):
        assert not arr.flags.writeable
    assert a.row_ca.flags.writeable and np.asarray(a.q16).flags.writeable      # the caller's arrays keep their flags


def test_record_with_rows_beyond_cas_uses_ca_counts_for_lmin(libs, system):
    """A 29-CA chain with 40 rows is under Lmin: undetermined, never aligned in step 1 (BI7)."""
    q = AssemblyRecord("Q", [achain("A", "sA", n=29, seed=5, rows_without_ca=tuple(range(29, 40)))])
    t = AssemblyRecord("T", [achain("B", "sB", n=40, seed=5)])
    row = score_assemblies(q, [t], system)[0]
    assert row.counts.n_und == 1 and row.counts.n_sw_tiers == 0 and row.qL == 29


def test_record_without_kept_chains_scores_empty(libs, system):
    q = two_chain()
    t = AssemblyRecord("T", [achain("Z", "sZ", n=0, rows_without_ca=(0, 1))])
    assert t.n_chains == 0 and t.L == 0 and t.side.n == 0 and t.codes_all.shape == (0, 8)
    row = score_assemblies(q, [t], system)[0]
    assert row.status == "empty" and row.reason == cells.EMPTY_NO_INPUT and row.tm == 0.0 and row.stage is None


@pytest.mark.parametrize("bad, match", [
    (dict(row_ca=np.array([0, 2, -1])), "row_ca"),
    (dict(row_ca=np.array([0, 1, -2])), "row_ca"),
    (dict(ca=np.zeros((2, 3), np.float32)), "CA coordinates"),
    (dict(ca=np.array([[0, 0, 0], [1, np.nan, 0], [2, 0, 0]], np.float32)), "non-finite"),
    (dict(res_id=np.zeros(2, np.int32)), "residue numbers"),
    (dict(ins_code="  "), "insertion codes"),
    (dict(codes=np.zeros((2, 8), np.uint8)), "target codes"),
    (dict(codes=np.zeros((3, 8), np.int8)), "target codes"),
    (dict(q16=np.zeros((3, 64), np.float32)), "query encodings"),
    (dict(q16=np.zeros((3, 32), np.float16)), "query encodings"),
    (dict(vector=np.zeros((2, 3), np.float32)), "1-D"),
])
def test_record_refuses_malformed_chains(libs, bad, match):
    c = AssemblyChain(name="A", copy=0, entity="e", entity_seq_id="s", vector=np.ones(3, np.float32),
                      row_ca=np.array([0, 1, 2]), ca=np.arange(9, dtype=np.float32).reshape(3, 3),
                      res_id=np.array([1, 2, 3], np.int32), ins_code="   ")
    AssemblyRecord("ok", [c])
    with pytest.raises(ValueError, match=match):
        AssemblyRecord("X", [dataclasses.replace(c, **bad)])


def test_record_refuses_a_repeated_chain_key(libs):
    with pytest.raises(ValueError, match="A:1 appears twice"):
        AssemblyRecord("X", [achain("A", "s1", copy=1), achain("A", "s2", copy=1, seed=2)])
    AssemblyRecord("X", [achain("A", "s1", copy=0), achain("A", "s2", copy=1, seed=2)])


def test_from_geometry_and_from_records(libs):
    ca = _walk(3, 6).astype(np.float32)
    ca[[1, 4]] = np.nan
    g = ChainGeometry(name="A", res_id=np.array([-2, -1, 0, 1, 1, 2], np.int32),
                      ins_code=np.array([" ", " ", " ", " ", "A", " "], dtype="U1"), ca=ca)
    c = AssemblyChain.from_geometry(g, copy=1, entity="1", entity_seq_id="sX", vector=np.ones(4, np.float32))
    assert c.row_ca.tolist() == [0, -1, 1, 2, -1, 3] and c.ins_code == "    A " and c.copy == 1
    assert np.array_equal(c.ca, ca[[0, 2, 3, 5]])
    rec = ChainRecord(name="A", codes=np.zeros((6, 8), np.uint8), row_ca=c.row_ca.astype(np.int32), ca=c.ca,
                      res_id=g.res_id, ins_code=c.ins_code, sequence="AAAAAA", entity_seq_id="sX",
                      vector=np.ones(4, np.float32), entity="1", copy=1)
    q16 = np.zeros((6, 64), np.float16)
    r = AssemblyRecord.from_records("E-0", [rec], q16=[q16])
    assert r.chain_keys == (("A", 1),) and r.label_seq_id[0].tolist() == [-2, 0, 1, 2] and r.ca_ins_code == ("    ",)
    assert r.q16[0].shape == (6, 64) and r.codes[0].shape == (6, 8)
    with pytest.raises(ValueError, match="not an assembly structure record"):
        AssemblyChain.from_record(dataclasses.replace(rec, entity=None))
    with pytest.raises(ValueError, match="2 query encoding arrays for 1 chains"):
        AssemblyRecord.from_records("E-0", [rec], q16=[q16, q16])


# =====================================================================================================================
# argument refusals
# =====================================================================================================================
def test_argument_refusals(libs, system):
    q, t = two_chain(), two_chain("T")
    for kw, match in [(dict(on_error="ignore"), "on_error"), (dict(kappa=float("nan")), "kappa"),
                      (dict(kappa=math.inf), "kappa"), (dict(kappa=-math.inf), "kappa"),
                      (dict(time_limit=-1.0), "time_limit"), (dict(time_limit=float("nan")), "time_limit")]:
        with pytest.raises(ValueError, match=match):
            score_assemblies(q, [t], system, **kw)
        with pytest.raises(ValueError, match=match):
            align_assemblies(q, t, system, **kw)
    with pytest.raises(ValueError, match="query Q: chain A has no query encodings"):
        score_assemblies(two_chain(q16=False), [t], system)
    with pytest.raises(ValueError, match="target T: chain A has no target codes"):
        score_assemblies(q, [two_chain("T", codes=False)], system)
    narrow = AssemblyRecord("T", [dataclasses.replace(achain("A", "sA"), codes=np.zeros((N, 4), np.uint8))])
    with pytest.raises(ValueError, match="4-byte codes"):
        score_assemblies(q, [narrow], system)
    with pytest.raises(ValueError, match="query Q: chain A has no chain vector"):
        score_assemblies(two_chain(vec=None), [t], system)
    with pytest.raises(ValueError, match="target T: chain A has no chain vector"):
        score_assemblies(q, [t, two_chain("T", vec=None)], system)
    with pytest.raises(ValueError, match="4-dimensional chain vector, the query's are 3"):
        score_assemblies(q, [two_chain("T", vec=(1, 0, 0, 0))], system)
    with pytest.raises(ValueError, match="AssemblyRecord"):
        score_assemblies(q, ["T"], system)


def test_kappa_none_scores_without_vectors(libs, system):
    q, t = two_chain(vec=None), two_chain("T", vec=None)
    rows = score_assemblies(q, [t], system, kappa=None)
    assert rows[0].status == "ok" and rows[0].tm > 0.99
    assert rows[0].counts.n_gated == 0


def test_kappa_gate(libs, system):
    """Orthogonal chain vectors are gated under kappa 0.25 and aligned under kappa=None."""
    q = AssemblyRecord("Q", [achain("A", "sA", seed=5, vec=(1, 0, 0))])
    t = AssemblyRecord("T", [achain("B", "sB", seed=5, vec=(0, 1, 0))])
    assert score_assemblies(q, [t], system)[0].counts.n_gated == 1
    r = score_assemblies(q, [t], system, kappa=None)[0]
    assert r.counts.n_gated == 0 and r.counts.n_sw_tiers == 1 and r.counts.n_tmc == 1 and r.status == "ok"


# =====================================================================================================================
# statuses, deadline
# =====================================================================================================================
def test_ok_rows_self_and_moved_copy(libs, system):
    chains = [achain("A", "sA", seed=1), achain("B", "sB", seed=2, shift=(30, 0, 0))]
    q = AssemblyRecord("Q", chains)
    t = moved("T", chains, ROT, (5, -7, 11))
    rows = score_assemblies(q, [q, t], system)
    for r in rows:
        assert r.status == "ok" and r.reason == "" and r.stage is None and r.chains is None
        assert r.qtm > 0.999 and r.ttm > 0.999 and r.n_aligned == 80 and r.n_chain_pairs == 2
        assert (r.qL, r.tL, r.qn, r.tn) == (80, 80, 2, 2)
        assert r.counts.n_ident == 2 and r.counts.n_sw_corr == 0
        assert r.times.t_total >= r.times.t_step1 >= 0.0 and r.times.cpu_total >= 0.0
        assert r.tm == max(r.qtm, r.ttm)


def test_time_limit_zero_times_out_every_pair_at_pair_start(libs, system, caplog):
    q = two_chain()
    empty = AssemblyRecord("E", [achain("Z", "sZ", n=0, rows_without_ca=(0,))])
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        rows = score_assemblies(q, [two_chain("T"), empty], system, time_limit=0, on_error="raise")
    for r in rows:
        assert r.status == "timeout" and r.stage == "pair start" and r.reason == "time limit 0 s"
        assert r.qtm == r.ttm == 0.0 and r.n_aligned == r.n_chain_pairs == 0 and r.counts == StageCounts()
    warns = [x.getMessage() for x in caplog.records if x.levelno == logging.WARNING]
    assert len(warns) == 2 and all("timed out in pair start" in w and "scored 0 (status timeout)" in w
                                   for w in warns)
    assert score_assemblies(q, [two_chain("T")], system, time_limit=math.inf)[0].status == "ok"


class _Clock:
    """A clock that reads 0.0 for its first ``k`` calls, then 1e9."""

    def __init__(self, k=None):
        self.k = k
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return 0.0 if self.k is None or self.calls <= self.k else 1e9


def test_injected_clock_expires_at_the_kth_check(libs, system):
    q, t = two_chain(), moved("T", two_chain().chains, ROT, (1, 2, 3))
    probe = _Clock()
    assert score_assemblies(q, [t], system, _clock=probe)[0].status == "ok"
    n = probe.calls          # the deadline's start, then every check
    assert n >= 5
    last = score_assemblies(q, [t], system, _clock=_Clock(n - 1))[0]
    assert last.status == "timeout" and last.stage == "final score" and last.chains == "A vs A; B vs B"
    assert last.reason == "time limit 600 s" and last.counts.n_ident == 2
    first = score_assemblies(q, [t], system, _clock=_Clock(1))[0]
    assert first.status == "timeout" and first.stage == "pair start"
    seen = {score_assemblies(q, [t], system, _clock=_Clock(k))[0].stage for k in range(1, n)}
    assert seen <= set(STAGES) and {"pair start", "mapper", "polish", "final score"} <= seen


# =====================================================================================================================
# on_error
# =====================================================================================================================
def test_on_error_raise_and_warn_with_a_failing_tmc_kernel(libs, system, caplog):
    q, t = _tmc_pair()
    lib = _FailingTmc(libs[1])
    with pytest.raises(PairScoringError) as e:
        score_assemblies(q, [t], system, library=lib)
    err = e.value
    assert isinstance(err, InternalError) and not isinstance(err, ValueError)
    assert (err.query, err.target, err.stage, err.chains) == ("Q", "T", "step 1", "A vs B")
    assert isinstance(err.__cause__, native.FmstructError)
    good = AssemblyRecord("G", [achain("A", "sA", seed=5)])
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        rows = score_assemblies(q, [t, good], system, library=lib, on_error="warn")
    bad, ok = rows
    assert bad.status == "error" and bad.stage == "step 1" and bad.chains == "A vs B"
    assert bad.reason.startswith("FmstructError: e1b_tmc_short status -2")
    assert bad.qtm == bad.ttm == 0.0 and bad.n_aligned == 0 and bad.counts.n_sw_tiers == 1 and bad.counts.n_tmc == 0
    assert ok.status == "ok" and ok.tm > 0.99
    warns = [x.getMessage() for x in caplog.records if x.levelno == logging.WARNING]
    assert len(warns) == 1 and "pair Q / T failed in step 1 (chains A vs B): FmstructError" in warns[0]


def test_memory_error_is_a_pair_failure(libs, system):
    q, t = two_chain(), two_chain("T")
    with python_stages(), mock.patch.object(stepone, "step_one", side_effect=MemoryError("too big")):
        row = score_assemblies(q, [t], system, on_error="warn")[0]
        assert row.status == "error" and row.reason == "MemoryError: too big" and row.stage == "step 1"
        with pytest.raises(PairScoringError) as e:
            score_assemblies(q, [t], system)
        assert isinstance(e.value.__cause__, MemoryError)


@pytest.mark.parametrize("on_error", ["raise", "warn"])
def test_keyboard_interrupt_propagates(libs, system, on_error):
    q, t = two_chain(), two_chain("T")
    with python_stages(), mock.patch.object(mapper, "map_chains", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            score_assemblies(q, [t], system, on_error=on_error)


def test_where_names_stage_and_chains(libs, system):
    q, t = two_chain(), two_chain("T")
    with python_stages(), mock.patch.object(mapper, "map_chains", side_effect=RuntimeError("boom")):
        r = score_assemblies(q, [t], system, on_error="warn")[0]
    assert (r.status, r.stage, r.chains, r.reason) == ("error", "mapper", "A vs A; B vs B", "RuntimeError: boom")
    assert r.counts.n_ident == 2 and r.times.t_corr > 0.0 and r.times.t_map == 0.0
    with python_stages(), mock.patch.object(polish, "_score_final", side_effect=RuntimeError("late")):
        r = score_assemblies(q, [t], system, on_error="warn")[0]
    assert (r.stage, r.chains) == ("final score", "A vs A; B vs B")
    with python_stages(), mock.patch.object(cells, "identity_map", side_effect=RuntimeError("corr")):
        r = score_assemblies(q, [t], system, on_error="warn")[0]
    assert (r.stage, r.chains) == ("correspondences", None)
    # copies are labelled name:copy
    q1 = AssemblyRecord("Q", [achain("A", "sA", seed=5, copy=1)])
    t1 = AssemblyRecord("T", [achain("B", "sB", seed=5, copy=2)])
    r = score_assemblies(q1, [t1], system, library=_FailingTmc(native.load()), on_error="warn")[0]
    assert r.chains == "A:1 vs B:2"


def test_sw_skips_are_counted(libs, system):
    q, t = _tmc_pair()
    failed = stepone.SwHit(stepone.FAILED, None, None, float("nan"))
    with python_stages(), mock.patch.object(stepone, "sw_many",
                                            side_effect=lambda pq, i, tg, js, *a, **k: [failed] * len(js)):
        r = score_assemblies(q, [t], system)[0]
    # step 1 (s14) skipped -> unrelated orphan -> the remote fallback aligns the pair at D, skipped again
    assert r.counts.n_sw_skipped == 2 and r.counts.n_sw_tiers == 1 and r.counts.n_sw_corr == 1
    assert r.status == "empty" and r.reason == cells.EMPTY_NO_CORR.format(n=1)


# =====================================================================================================================
# lazy query prep
# =====================================================================================================================
def test_query_prep_nan_on_a_chain_never_sent_to_the_kernel_scores(libs, system):
    a = achain("A", "sA", seed=1)
    q16 = np.array(a.q16)
    q16[3, 7] = np.nan
    q = AssemblyRecord("Q", [dataclasses.replace(a, q16=q16)])
    t = moved("T", [a], ROT, (1, 1, 1))
    r = score_assemblies(q, [t], system)[0]
    assert r.status == "ok" and r.tm > 0.99 and r.counts.n_sw_tiers == r.counts.n_sw_corr == 0


def test_query_prep_nan_on_a_chain_sent_to_the_kernel_fails_the_pair(libs, system):
    q0, t = _tmc_pair()
    q16 = np.array(q0.q16[0])
    q16[3, 7] = np.nan
    q = AssemblyRecord("Q", [dataclasses.replace(q0.chains[0], q16=q16)])
    same = AssemblyRecord("S", [q0.chains[0]])
    rows = score_assemblies(q, [t, same], system, on_error="warn")
    assert rows[0].status == "error" and rows[0].stage == "step 1" and rows[0].chains == "A vs B"
    assert rows[0].reason.startswith("ValueError: query encoding contains NaN")
    assert rows[1].status == "ok"
    with pytest.raises(PairScoringError) as e:
        score_assemblies(q, [t], system)
    assert e.value.stage == "step 1" and isinstance(e.value.__cause__, ValueError)


def test_query_prep_once_per_call(libs, system):
    from foldmatch.search import swkern
    q, t = _tmc_pair()
    with mock.patch.object(swkern, "query_prep", wraps=swkern.query_prep) as spy, \
            mock.patch.object(swkern, "query_table", wraps=swkern.query_table) as table:
        score_assemblies(q, [t, t, t], system)
    assert spy.call_count == 1 and table.call_count == 1          # the S6 table is cached next to the prep


def test_kernel_calls_pass_the_tables_own_qp(libs, system):
    """Every step-1 and correspondence kernel call passes its table's own ``qp``: the table check is then an identity
    test, where another qp array is compared bit for bit on every one of assembly scoring's many small calls."""
    from foldmatch.search import swkern
    q, t = _tmc_pair()
    real, seen = swkern.align, []

    def align(qp, *a, **kw):
        seen.append(qp is kw["table"].qp)
        return real(qp, *a, **kw)
    with python_stages(), mock.patch.object(swkern, "align", align):
        score_assemblies(q, [t, t, t], system)
    assert seen and all(seen)


# =====================================================================================================================
# determinism, align
# =====================================================================================================================
def _mixed_targets():
    a = achain("A", "sA", seed=1)
    b = achain("B", "sB", seed=2, shift=(30, 0, 0))
    return [moved("T1", [a, b], ROT, (3, 4, 5)), AssemblyRecord("T2", [achain("C", "sC", seed=1)]),
            AssemblyRecord("T3", [achain("D", "sD", seed=9), achain("E", "sB", seed=2, shift=(25, 5, 0))])]


def test_deterministic(libs, system):
    q = two_chain()
    a = [_row_bits(r) for r in score_assemblies(q, _mixed_targets(), system)]
    b = [_row_bits(r) for r in score_assemblies(q, _mixed_targets(), system)]
    assert a == b
    one_by_one = [_row_bits(score_assemblies(q, [t], system)[0]) for t in _mixed_targets()]
    assert one_by_one == a


def test_align_equals_score_and_returns_residue_keys(libs, system):
    q = two_chain()
    for t in _mixed_targets():
        row = score_assemblies(q, [t], system)[0]
        al = align_assemblies(q, t, system)
        assert isinstance(al, AssemblyAlignment) and _row_bits(al.score) == _row_bits(row)
        if row.status != "ok":
            continue
        assert len(al.query_keys) == len(al.target_keys) == row.n_aligned == len(al.within_d8)
        assert al.within_d8.dtype == bool and len(al.chain_pairs) == row.n_chain_pairs
        assert sum(n for _, _, n in al.chain_pairs) == row.n_aligned
        if row.tm > 0:
            assert al.transform is not None and al.transform[0].shape == (3, 3)
    t = _mixed_targets()[0]
    al = align_assemblies(q, t, system)
    assert al.chain_pairs == ((("A", 0), ("A", 0), N), (("B", 0), ("B", 0), N))
    assert al.query_keys[:2] == (("A", 0, 1, ""), ("A", 0, 2, "")) and al.target_keys[-1] == ("B", 0, N, "")
    R, tv = al.transform
    assert np.allclose(R, ROT, atol=1e-6) and np.allclose(tv, (3, 4, 5), atol=1e-5) and al.within_d8.all()


def test_align_non_ok_fields(libs, system):
    q = two_chain()
    al = align_assemblies(q, two_chain("T"), system, time_limit=0)
    assert al.score.status == "timeout"
    assert al.chain_pairs == () and al.query_keys == () and al.target_keys == () and al.transform is None
    assert al.within_d8.dtype == bool and al.within_d8.shape == (0,)
    empty = AssemblyRecord("E", [achain("Z", "sZ", n=0, rows_without_ca=(0,))])
    al = align_assemblies(q, empty, system)
    assert al.score.status == "empty" and al.chain_pairs == () and al.transform is None


def test_align_keys_carry_insertion_codes_and_copies(libs, system):
    ins = " " * 10 + "A" + " " * (N - 11)
    a = achain("A", "sA", seed=1, copy=1, ins=ins, res_id=np.r_[np.arange(-4, 6), 5, np.arange(6, N - 5)])
    q = AssemblyRecord("Q", [a])
    al = align_assemblies(q, q, system)
    assert al.score.status == "ok" and al.score.tm > 0.99
    assert al.query_keys[:2] == (("A", 1, -4, ""), ("A", 1, -3, "")) and ("A", 1, 5, "A") in al.query_keys


# =====================================================================================================================
# trace
# =====================================================================================================================
def test_trace_events_and_payload_ownership(libs, system):
    q = two_chain()
    targets = _mixed_targets() + [_tmc_pair()[1]]
    seen, copies = [], []

    def sink(event, payload):
        seen.append((event, payload))
        copies.append((event, _canon(copy.deepcopy(payload))))

    rows = score_assemblies(q, targets, system, _trace=sink)
    assert [_canon(p) for _, p in seen] == [c for _, c in copies]
    events = [e for e, _ in seen]
    assert events.count("pair") == len(targets) and events[-1] == "pair"
    assert [p for e, p in seen if e == "pair"] == rows
    first = events[:events.index("pair") + 1]
    assert first[-6:] == ["cell", "mapper", "start", "iterate", "polish", "pair"] and "step1" in first
    assert {e for e in events} <= {"sw", "step1", "cell", "mapper", "start", "iterate", "polish", "pair"}
    assert "sw" in events
    untraced = score_assemblies(q, targets, system)
    assert [_row_bits(r) for r in untraced] == [_row_bits(r) for r in rows]


# =====================================================================================================================
# imports
# =====================================================================================================================
def test_import_without_torch_biotite_scipy():
    code = ("import sys\n"
            "import foldmatch.structural.assembly\n"
            "bad = [m for m in ('torch', 'biotite', 'scipy', 'esm', 'threadpoolctl', 'foldmatch.search.swkern',"
            " 'foldmatch.search.code_alignment') if m in sys.modules]\n"
            "assert not bad, bad\n")
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(_SRC)})


def test_kappa_default():
    assert KAPPA == 0.25
