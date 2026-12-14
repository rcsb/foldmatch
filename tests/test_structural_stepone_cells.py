"""P11 step 5 W2a: the assembly path's step 1, correspondences, per-pair deadline and the TM-kernel wrappers.

Unit tests on hand-built integer inputs (no research code): ``foldmatch.structural.outcome`` (time limit rule,
deadline, location), ``tmscore``'s extension (seeds, d8 mask, E0's min-pairs rule, the bounded search with
``standard`` off, the US parameter sets, TMc) with the chain path's call unchanged, ``stepone`` (the SW batch with its
constant-row guard and statuses, identity -> Lmin -> gate -> SW -> TMc, E1's tiers, codes after the undetermined
override, lazy query prep, counters, trace events) and ``cells`` (identity maps in value order, MI-rel under F2n,
correspondences, research's empty reasons).

Records are plain namespaces with the attributes the stage modules read (``stepone`` module docstring), built the
way research's ``Rec`` builds them: query encodings are +-1 rows and a chain's target codes their sign bits, so a
chain aligned with a chain of the same pattern gives a clean diagonal hit.
"""
import copy
import ctypes as C
import math
import sys
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from foldmatch.errors import InternalError
from foldmatch.search import swkern
from foldmatch.structural import cells, native, outcome, stepone, tmscore
from foldmatch.structural.cells import identity_map, mapper_input
from foldmatch.structural.outcome import Deadline, PairTimeout, Where, pair_time_limit
from foldmatch.structural.stepone import CONSISTENT, ORPHAN, PARALOG, PARTNERED, PreparedQuery, SwHit
from foldmatch.structural.tmscore import BoundedTM, apply_min_pairs_rule

_SRC = Path(__file__).resolve().parents[1] / "src"
S14 = swkern.DPParams(0.25, 5.0, 0.5)
SD = swkern.DPParams(1.0, 5.0, 0.5)


@pytest.fixture(scope="module")
def kern(fmsw_libs):
    return swkern.load()


@pytest.fixture(scope="module")
def lib(fmsw_libs):
    return native.load()


# =====================================================================================================================
# hand-built records
# =====================================================================================================================
def _pattern(seed, n_rows):
    """+-1 float16 query rows ``[n_rows, 64]`` (integer values) of a pattern."""
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 2, size=(n_rows, 64)) * 2 - 1).astype(np.float16)


def _coords(seed, n):
    rng = np.random.default_rng(1000 + seed)
    return np.cumsum(rng.integers(-3, 4, size=(n, 3)), axis=0).astype(np.float64) * 1.0


def chain(name, eid, n_ca, *, copy=0, pattern=None, coords=None, rows_without_ca=(), lsi=None, vec=None,
          entity=None):
    """One chain: ``n_ca`` residues with a CA plus rows without one at ``rows_without_ca`` (row positions)."""
    n_rows = n_ca + len(rows_without_ca)
    row_ca = np.full(n_rows, -1, np.int64)
    has = np.ones(n_rows, bool)
    has[list(rows_without_ca)] = False
    row_ca[has] = np.arange(n_ca)
    q16 = _pattern(pattern if pattern is not None else int.from_bytes(eid.encode(), "little") % 1000, n_rows)
    codes = np.ascontiguousarray(np.packbits(q16 > 0, axis=1))
    ca = _coords(coords if coords is not None else 0, n_ca) if not isinstance(coords, np.ndarray) else coords
    lsi = np.arange(1, n_ca + 1, dtype=np.int32) if lsi is None else np.asarray(lsi, np.int32)
    v = np.asarray(vec if vec is not None else [1.0, 0.0, 0.0], np.float64)
    return dict(name=name, copy=copy, eid=eid, entity=entity or eid, ri=row_ca, ca=np.ascontiguousarray(ca, float),
                q16=np.ascontiguousarray(q16), codes=codes, lsi=lsi, vec=v / np.linalg.norm(v))


def record(chains):
    """The attributes of research's ``Rec`` (c_engine ``Rec.__init__``) from :func:`chain` dicts (all kept)."""
    eids = [c["eid"] for c in chains]
    order = {}
    for s in eids:
        order.setdefault(s, len(order))
    chain_ent = np.array([order[s] for s in eids], np.int64)
    chain_len = np.array([len(c["ca"]) for c in chains], np.int64)
    rep = [min(np.flatnonzero(chain_ent == e).tolist(), key=lambda i: (-int(chain_len[i]), i))
           for e in range(len(order))]
    codes = [c["codes"] for c in chains]
    return SimpleNamespace(
        n_chains=len(chains), chain_keys=tuple((c["name"], c["copy"]) for c in chains), eid=tuple(eids),
        ent_seq=list(order), chain_ent=chain_ent, chain_len=chain_len, rep=rep,
        vec=tuple(c["vec"] for c in chains), ca=tuple(c["ca"] for c in chains), ri=tuple(c["ri"] for c in chains),
        label_seq_id=tuple(c["lsi"] for c in chains), q16=tuple(c["q16"] for c in chains),
        codes_all=np.ascontiguousarray(np.concatenate(codes)) if codes else np.zeros((0, 8), np.uint8),
        code_start=np.concatenate([[0], np.cumsum([len(c) for c in codes])])[:-1].astype(np.int64),
        code_len=np.array([len(c) for c in codes], np.int64))


class Recorder:
    """A trace sink keeping each payload, and with ``convert`` also a deep copy made inside the callback."""

    def __init__(self, convert=False):
        self.events = []
        self.copies = []
        self.convert = convert

    def __call__(self, event, payload):
        self.events.append((event, payload))
        if self.convert:
            self.copies.append((event, copy.deepcopy(payload)))

    def names(self):
        return [e for e, _ in self.events]


def _never():
    return Deadline(0.0, math.inf)


def _run_step1(q, t, kern, lib, *, kappa=0.25, trace=None, counts=None, where=None, deadline=None):
    counts = {} if counts is None else counts
    pq = PreparedQuery(q, kern)
    st = stepone.step_one(pq, t, counts, deadline or _never(), where or Where("step 1"), params_s14=S14, kappa=kappa,
                          kernel=kern, library=lib, trace=trace)
    return pq, st, counts


def _run_pair(q, t, kern, lib, *, kappa=0.25, trace=None):
    counts, where = {}, Where("step 1")
    pq, st, counts = _run_step1(q, t, kern, lib, kappa=kappa, trace=trace, counts=counts, where=where)
    where.stage = "correspondences"
    ci = cells.correspondences(pq, t, st, counts, _never(), where, params_d=SD, kernel=kern, trace=trace)
    return st, ci, counts


# =====================================================================================================================
# outcome: time limit, deadline, location
# =====================================================================================================================
def test_pair_time_limit_rule():
    assert pair_time_limit(24, 1) == 600.0 and pair_time_limit(3, 24) == 600.0
    assert pair_time_limit(25, 1) == 3600.0 and pair_time_limit(1, 25) == 3600.0
    assert pair_time_limit(30, 30, 5.5) == 5.5
    assert pair_time_limit(1, 1, 0) == 0.0
    assert pair_time_limit(1, 1, math.inf) == math.inf
    for bad in (-1.0, float("nan"), "x"):
        with pytest.raises(ValueError):
            pair_time_limit(1, 1, bad)
    assert outcome.check_time_limit(None) is None


def test_deadline_expires_after_k_checks_with_an_injected_clock():
    ticks = iter([0.0, 1.0, 2.0, 3.0, 10.0])
    d = Deadline(0.0, 3.5, clock=lambda: next(ticks))
    w = Where("mapper", "A vs B")
    for _ in range(4):
        d.check(w)
    with pytest.raises(PairTimeout) as e:
        d.check(w)
    assert e.value.stage == "mapper" and e.value.limit == 3.5
    assert isinstance(e.value, Exception)


def test_deadline_zero_fires_at_the_first_check_and_inf_never():
    w = Where()
    assert w.stage == "pair start" and w.chains is None
    import time
    with pytest.raises(PairTimeout) as e:
        Deadline(time.perf_counter(), 0.0).check(w)
    assert e.value.stage == "pair start"
    d = Deadline(time.perf_counter(), math.inf)
    d.check(w)
    assert not d.expired()


# =====================================================================================================================
# tmscore extension
# =====================================================================================================================
def _pairs(n, seed=0, noise=1):
    rng = np.random.default_rng(seed)
    X = np.cumsum(rng.integers(-3, 4, size=(n, 3)), axis=0).astype(np.float64)
    Y = X @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float).T + np.array([5.0, -2.0, 7.0])
    Y = Y + rng.integers(-noise, noise + 1, size=(n, 3))
    return X, Y


def _old_chain_path_call(lib, X, Y, Lq, Lt):
    """The chain path's kernel call as tmscore made it before the extension (no seeds)."""
    dp = C.POINTER(C.c_double)
    X, Y = np.ascontiguousarray(X, float), np.ascontiguousarray(Y, float)
    su, st, out = np.zeros((1, 9)), np.zeros((1, 3)), native.TmOut()
    mask = np.ones(max(len(X), 1), np.uint8)
    assert lib.e1b_tm_score(X.ctypes.data_as(dp), Y.ctypes.data_as(dp), len(X), Lq, Lt, su.ctypes.data_as(dp),
                            st.ctypes.data_as(dp), 0, 20, 0, 0, 1, C.byref(out),
                            mask.ctypes.data_as(C.POINTER(C.c_ubyte))) == 0
    return out


def test_tm_score_bounded_without_seeds_is_the_chain_path_call(lib):
    X, Y = _pairs(60)
    r = tmscore.tm_score_bounded(X, Y, 80, 70, library=lib)
    out = _old_chain_path_call(lib, X, Y, 80, 70)
    assert r.qtm.hex() == out.tm[0].hex() and r.ttm.hex() == out.tm[1].hex()
    assert r.n_within_d8 == out.n_within_d8 and r.n_pairs == 60
    assert np.array_equal(r.transform_q[0], np.array(out.u[0][:]).reshape(3, 3))
    assert r.mask_d8 is None and r.rmsd is None and r.n_evals == out.n_evals
    assert (r.tm_q, r.tm_t) == (r.qtm, r.ttm)
    # None seeds are skipped (research's [given] with no given transform)
    r2 = tmscore.tm_score_bounded(X, Y, 80, 70, seeds=(None,), library=lib)
    assert (r2.qtm.hex(), r2.ttm.hex(), r2.n_evals) == (r.qtm.hex(), r.ttm.hex(), r.n_evals)


def test_tm_score_bounded_seeds_and_mask(lib):
    X, Y = _pairs(50, seed=3, noise=2)
    seed = (np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float), np.array([5.0, -2.0, 7.0]))
    r = tmscore.tm_score_bounded(X, Y, 50, 60, seeds=(seed,), return_mask=True, library=lib)
    dp = C.POINTER(C.c_double)
    su, st = np.ascontiguousarray(seed[0].reshape(1, 9)), np.ascontiguousarray(seed[1].reshape(1, 3))
    out, mask = native.TmOut(), np.ones(50, np.uint8)
    assert lib.e1b_tm_score(X.ctypes.data_as(dp), Y.ctypes.data_as(dp), 50, 50, 60, su.ctypes.data_as(dp),
                            st.ctypes.data_as(dp), 1, 20, 0, 0, 1, C.byref(out),
                            mask.ctypes.data_as(C.POINTER(C.c_ubyte))) == 0
    assert r.qtm.hex() == out.tm[0].hex() and r.ttm.hex() == out.tm[1].hex() and r.n_evals == out.n_evals
    assert r.mask_d8.dtype == bool and r.mask_d8.shape == (50,)
    assert np.array_equal(r.mask_d8, mask.astype(bool)) and int(r.mask_d8.sum()) == r.n_within_d8
    with pytest.raises(ValueError):
        tmscore.tm_score_bounded(X, Y, 50, 60, seeds=[seed] * 15, library=lib)
    with pytest.raises(ValueError):
        tmscore.tm_score_bounded(X, Y, 50, 60, seeds=[(np.full((3, 3), np.nan), np.zeros(3))], library=lib)


def test_tm_score_bounded_no_pairs(lib):
    r = tmscore.tm_score_bounded(np.zeros((0, 3)), np.zeros((0, 3)), 10, 12, return_mask=True, library=lib)
    assert (r.qtm, r.ttm, r.n_pairs, r.n_within_d8) == (0.0, 0.0, 0, 0)
    assert r.transform_q is None and r.transform_t is None and r.mask_d8.shape == (0,)


def _btm(n_pairs, n8):
    T = (np.eye(3), np.zeros(3))
    return BoundedTM(qtm=0.5, ttm=0.6, n_pairs=n_pairs, n_within_d8=n8, transform_q=T, transform_t=T,
                     mask_d8=np.ones(n_pairs, bool))


@pytest.mark.parametrize("n_pairs,n8", [(2, 2), (0, 0), (10, 0), (10, 1), (10, 2)])
def test_min_pairs_rule_zeroes(n_pairs, n8):
    r = apply_min_pairs_rule(_btm(n_pairs, n8))
    assert (r.qtm, r.ttm) == (0.0, 0.0) and r.transform_q is None and r.transform_t is None
    assert (r.n_pairs, r.n_within_d8) == (n_pairs, n8) and r.mask_d8 is not None


def test_min_pairs_rule_keeps_three():
    b = _btm(3, 3)
    assert apply_min_pairs_rule(b) is b
    assert tmscore.MIN_PAIRS_SCORE == 3


def test_min_pairs_rule_on_two_kernel_pairs(lib):
    X, Y = _pairs(2)
    r = apply_min_pairs_rule(tmscore.tm_score_bounded(X, Y, 30, 30, library=lib))
    assert (r.qtm, r.ttm, r.n_pairs) == (0.0, 0.0, 2)


class _Spy:
    """A library whose calls are recorded and forwarded to the real one (or answered by ``answers``)."""

    def __init__(self, lib, **answers):
        self.lib, self.answers, self.calls = lib, answers, []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, args))
            if name in self.answers:
                return self.answers[name]
            return getattr(self.lib, name)(*args)
        return call


def test_bounded_search_passes_standard_off_in_kernel_order(lib):
    X, Y = _pairs(40, seed=5, noise=2)
    spy = _Spy(lib)
    s, R, t, ne = tmscore.bounded_search(X, Y, d0=3.1, d0_search=4.5, Lnorm=40, score_d8=7.5, score_sum_method=0,
                                         seeds=[None], add_kabsch=True, n_it=20, library=spy)
    (name, args), = spy.calls
    assert name == "e1b_search"
    # n_starts, add_kabsch, n_it, score_sum_method, d0_search, Lnorm, score_d8, d0, standard
    assert args[5:14] == (0, 1, 20, 0, 4.5, 40.0, 7.5, 3.1, 0)
    assert isinstance(args[10], float)
    assert R.shape == (3, 3) and t.shape == (3,) and ne > 0 and 0 < s <= 1
    s2, R2, t2, ne2 = tmscore.bounded_search(X, Y, d0=3.1, d0_search=4.5, Lnorm=40, score_d8=7.5, library=lib)
    assert s2.hex() == s.hex() and np.array_equal(R2, R) and np.array_equal(t2, t) and ne2 == ne


def test_bounded_search_refusals(lib):
    with pytest.raises(InternalError):
        tmscore.bounded_search(np.zeros((0, 3)), np.zeros((0, 3)), d0=1, d0_search=4.5, Lnorm=1, library=lib)
    X, Y = _pairs(5)
    with pytest.raises(native.FmstructError):
        tmscore.bounded_search(X, Y, d0=1, d0_search=4.5, Lnorm=5, library=_Spy(lib, e1b_search=-2))


def test_params_final_and_search(lib):
    for L in (10, 21, 22, 100, 1000):
        d0, d0s = tmscore.params_final(L, library=lib)
        want = 0.5 if L <= 21 else 1.24 * (L - 15) ** (1 / 3) - 1.8
        assert d0 == pytest.approx(want, rel=1e-12) and d0s == pytest.approx(min(max(want, 4.5), 8.0), rel=1e-12)
    Ln, d0, d0s, d8 = tmscore.params_search(300, 120, library=lib)
    assert Ln == 120.0 and d8 == pytest.approx(1.5 * 120 ** 0.3 + 3.5, rel=1e-12)
    assert d0 == pytest.approx(1.24 * 105 ** (1 / 3) - 1.8 + 0.8, rel=1e-12)


def test_tmc_short(lib):
    X = _coords(1, 40)
    assert tmscore.tmc_short(X, X, 40, 40, library=lib) == pytest.approx(1.0, abs=1e-9)
    spy = _Spy(lib)
    tmscore.tmc_short(X[:10], X[:10], 40, 50, library=spy)
    (name, args), = spy.calls
    assert name == "e1b_tmc_short" and args[2:8] == (10, 40, 50, 40, 40, 0)
    with pytest.raises(native.FmstructError, match="status -2"):
        tmscore.tmc_short(X, X, 40, 40, library=_Spy(lib, e1b_tmc_short=-2))


# =====================================================================================================================
# stepone: SW batch
# =====================================================================================================================
def _align_result(paths, scores, skipped):
    off = np.concatenate([[0], np.cumsum([len(p) for p in paths])]).astype(np.int64)
    path = np.concatenate([np.asarray(p, np.int32).reshape(-1, 2) for p in paths]) if paths else np.zeros((0, 2))
    return swkern.AlignResult(scores=np.asarray(scores, np.float32), ends=np.zeros((len(paths), 2), np.int32),
                              path=path.astype(np.int32), path_off=off, skipped=np.asarray(skipped, bool))


def test_hits_from_statuses():
    ri_q = np.array([0, -1, 1, 2, 3], np.int64)
    ri_t = np.array([0, 1, -1, 2], np.int64)
    r = _align_result([[], [[0, 0], [1, 1], [2, -1], [3, 2], [4, 3]], [[-1, 0], [1, 2]], [[0, 0]]],
                      [2.5, 7.0, 1.0, np.nan], [False, False, False, True])
    h0 = stepone._hits_from(r, 0, ri_q, ri_t)
    assert h0.status == "no_hit" and h0.qi is None and h0.S == 2.5
    h1 = stepone._hits_from(r, 1, ri_q, ri_t)
    # rows (0,0) -> (0,0); (1,1) dropped (query row without CA); (2,-1) gap; (3,2) dropped (target row without CA);
    # (4,3) -> (3,2)
    assert h1.status == "hit" and h1.qi.dtype == np.int32 and h1.ti.dtype == np.int32
    assert h1.qi.tolist() == [0, 3] and h1.ti.tolist() == [0, 2] and h1.S == 7.0
    assert not h1.qi.flags.writeable
    h2 = stepone._hits_from(r, 2, ri_q, ri_t)       # the only matched row has no CA on the query side
    assert h2.status == "no_hit" and h2.S == 1.0
    h3 = stepone._hits_from(r, 3, ri_q, ri_t)
    assert h3.status == "failed" and h3.qi is None and math.isnan(h3.S)
    assert isinstance(h3, tuple) and h3 == SwHit("failed", None, None, h3.S)


def test_sw_many_guard_and_call(kern):
    a = chain("A", "sA", 40, pattern=1)
    one = chain("B", "sB", 1, pattern=2)
    const = chain("C", "sC", 5, pattern=3)
    const["q16"][:] = const["q16"][0]
    signed = chain("D", "sD", 5, pattern=4)
    signed["q16"][:] = signed["q16"][0]
    signed["q16"][:, 7] = 0.0
    signed["q16"][2, 7] = np.float16(-0.0)                    # -0.0 differs bitwise: not constant
    q = record([a, one, const, signed])
    t = record([chain("T", "sT", 40, pattern=1), chain("U", "sU", 30, pattern=9)])
    pq = PreparedQuery(q, kern)
    assert stepone.sw_many(pq, 0, t, [], S14, kernel=kern) == []
    for i in (1, 2):
        hits = stepone.sw_many(pq, i, t, [0, 1], S14, kernel=kern)
        assert [h.status for h in hits] == ["no_hit", "no_hit"] and all(math.isnan(h.S) for h in hits)
        assert pq._qp[i] is None and pq._table[i] is None  # no query prep (or S6 table) for a guarded chain
    with mock.patch.object(swkern, "align", wraps=swkern.align) as spy:
        hits = stepone.sw_many(pq, 0, t, [1, 0], S14, kernel=kern)
    with mock.patch.object(swkern, "align", return_value=_align_result([[[0, 0]]], [3.0], [False])) as fake:
        (h3,) = stepone.sw_many(pq, 3, t, [0], S14, kernel=kern)
    assert fake.call_count == 1 and h3.status == "hit" and h3.S == 3.0
    assert spy.call_count == 1
    args, kw = spy.call_args_list[0]
    assert set(kw) == {"lengths", "kernel", "table"}       # module defaults for max_pair_cells / block_floats
    assert args[1] is t.codes_all and args[2].tolist() == [40, 0] and kw["lengths"].tolist() == [30, 40]
    assert args[3] is S14 and kw["kernel"] is kern and kw["table"] is pq.table(0)     # the chain's cached S6 table
    assert hits[1].status == "hit" and hits[1].qi.tolist() == list(range(40)) == hits[1].ti.tolist()
    assert pq._qp[0] is not None and pq._qp[3] is not None


def test_sw_batch_counts_skipped_pairs_and_names_chains(kern):
    q = record([chain("A", "sA", 40, pattern=1)])
    t = record([chain("B", "sB", 40, pattern=1), chain("C", "sC", 40, pattern=2, copy=1)])
    pq, counts, where, rec = PreparedQuery(q, kern), {}, Where("step 1"), Recorder()
    fake = _align_result([[], []], [np.nan, np.nan], [True, True])
    with mock.patch.object(swkern, "align", return_value=fake):
        hits = stepone.sw_batch(pq, 0, t, [0, 1], S14, "s14", counts, _never(), where, kernel=kern, trace=rec)
    assert [h.status for h in hits] == ["failed", "failed"] and counts == {"n_sw_skipped": 2}
    assert where.chains == "A vs B,C:1"
    (ev, call), = rec.events
    assert ev == "sw" and call.setting == "s14" and call.i == 0 and call.js == (0, 1) and call.results == tuple(hits)


# =====================================================================================================================
# stepone: step 1
# =====================================================================================================================
def test_entity_tiers_closed_form_under_tol_1():
    rng = np.random.default_rng(7)
    vals = np.array([-np.inf, 0.1, 0.3499, 0.35, 0.5, 0.97, 1.0])
    for _ in range(300):
        nq, nt = rng.integers(0, 5, size=2)
        R = vals[rng.integers(0, len(vals), size=(nq, nt))]
        ident = R == 1.0
        tier, best, related = stepone.entity_tiers(R, related_min=0.35, tol=1.0, identical=ident)
        assert tier.dtype == np.int8 and tier.shape == (nq, nt)
        rel = R >= 0.35
        has = rel.any(axis=1, keepdims=True) if nt else np.zeros((nq, 1), bool)
        want = np.where(rel, CONSISTENT, np.where(has, PARTNERED, ORPHAN))
        assert np.array_equal(tier, want) and np.array_equal(best, rel) and np.array_equal(related, rel)
        assert not (tier == PARALOG).any()
    # with a small tolerance PARALOG exists (the verbatim port is not the closed form)
    tier, _, _ = stepone.entity_tiers(np.array([[0.9, 0.5]]), related_min=0.35, tol=1e-9)
    assert tier.tolist() == [[CONSISTENT, PARALOG]]


def test_chain_pair_codes_query_outer():
    ent = np.array([[0, 2], [3, 1]], np.int8)
    codes = stepone.chain_pair_codes(ent, np.array([1, 0, 1]), np.array([0, 1]))
    assert codes.tolist() == [3, 1, 0, 2, 3, 1] and codes.dtype == np.int8
    assert stepone.chain_pair_codes(ent, np.array([], np.int64), np.array([0])).shape == (0,)


def test_step_one_identity_lmin_gate_sw_tmc(kern, lib):
    # query entities: s1 (identical to a target entity), s2 (29 CA: undetermined), s3 (gated), s4 (SW + TMc)
    q = record([chain("A", "s1", 40, pattern=1, coords=1), chain("B", "s2", 29, pattern=2, coords=2),
                chain("C", "s3", 40, pattern=3, coords=3, vec=[0.0, 1.0, 0.0]),
                chain("D", "s4", 50, pattern=4, coords=4)])
    t = record([chain("W", "s1", 40, pattern=1, coords=11), chain("X", "s9", 50, pattern=4, coords=4)])
    rec = Recorder()
    pq, st, counts = _run_step1(q, t, kern, lib, trace=rec)
    assert st.R.shape == (4, 2) and st.R[0, 0] == 1.0 and st.identical.tolist() == [[1, 0], [0, 0], [0, 0], [0, 0]]
    assert st.und[1].tolist() == [True, True] and np.isneginf(st.R[1]).all()
    # gate: C (cos 0 with both target vectors) gated; A vs X and D vs X computed (cos 1)
    assert st.gate_cos[2].tolist() == [0.0, 0.0] and st.gate_cos[0, 1] == 1.0 and math.isnan(st.gate_cos[0, 0])
    assert st.R[3, 1] == pytest.approx(1.0, abs=1e-9)     # same pattern and coordinates: TMc 1
    assert counts == dict(n_ident=1, n_und=2, n_gated=2, n_sw_tiers=3, n_tmc=st.counts["n_tmc"],
                          n_related_ep=int(st.related.sum()), n_sw_skipped=0)
    assert st.counts == {k: counts[k] for k in stepone.STEP1_COUNTS}
    # one SW call per query representative (A vs X; D vs W, X), at s14
    sw = [p for e, p in rec.events if e == "sw"]
    assert [(c.setting, c.i, c.js) for c in sw] == [("s14", 0, (1,)), ("s14", 3, (0, 1))]
    assert rec.names()[-1] == "step1" and rec.events[-1][1] is st
    assert st.codes.shape == (8,) and st.codes.dtype == np.int8
    assert st.code(3, 1, 2) == CONSISTENT and st.code(0, 0, 2) == CONSISTENT
    for a in (st.R, st.codes, st.tier_pre, st.und, st.gate_cos, st.best, st.related, st.identical):
        assert not a.flags.writeable


def test_codes_after_the_undetermined_override(kern, lib):
    # query entity s1 is identical to target W (related) and undetermined with target Y (20 CA)
    q = record([chain("A", "s1", 40, pattern=1)])
    t = record([chain("W", "s1", 40, pattern=1), chain("Y", "s7", 20, pattern=7)])
    _, st, _ = _run_step1(q, t, kern, lib)
    assert st.tier_pre.tolist() == [[CONSISTENT, PARTNERED]]
    assert st.codes.tolist() == [CONSISTENT, ORPHAN]
    assert mapper_input(st.codes, 2) == ((0, 0),)
    assert cells.admissible(st.codes, 2) == ((0, 0), (0, 1))
    # without a consistent pair the fallback takes the undetermined (orphan) pair
    q2 = record([chain("A", "s2", 25, pattern=2)])
    t2 = record([chain("Y", "s7", 40, pattern=7)])
    st2, ci2, _ = _run_pair(q2, t2, kern, lib)
    assert st2.tier_pre.tolist() == [[ORPHAN]] and st2.codes.tolist() == [ORPHAN]
    assert ci2.mi == ((0, 0),) and ci2.fallback and ci2.adm == ((0, 0),)


def test_ca_counts_not_rows(kern, lib):
    # 29 CA residues in 35 rows: undetermined (Lmin counts CA residues)
    q = record([chain("A", "s1", 29, pattern=1, rows_without_ca=(0, 3, 10, 11, 20, 30))])
    t = record([chain("B", "s2", 40, pattern=1)])
    assert len(q.q16[0]) == 35
    _, st, counts = _run_step1(q, t, kern, lib)
    assert st.und.tolist() == [[True]] and counts["n_und"] == 1 and counts["n_sw_tiers"] == 0


def test_lmin_boundary_and_no_gate(kern, lib):
    q = record([chain("A", "s1", 30, pattern=1, vec=[0.0, 1.0, 0.0])])
    t = record([chain("B", "s2", 30, pattern=1, vec=[1.0, 0.0, 0.0])])
    _, st, counts = _run_step1(q, t, kern, lib)
    assert counts["n_gated"] == 1 and counts["n_und"] == 0 and st.gate_cos[0, 0] == 0.0
    _, st, counts = _run_step1(q, t, kern, lib, kappa=None)
    assert counts["n_gated"] == 0 and counts["n_sw_tiers"] == 1 and math.isnan(st.gate_cos[0, 0])


def test_nan_cosine_passes_the_gate(kern, lib):
    a = chain("A", "s1", 40, pattern=1)
    a["vec"] = np.full(3, np.nan)                         # a zero vector normalised: NaN, not gated (research)
    q = record([a])
    t = record([chain("B", "s2", 40, pattern=1)])
    _, st, counts = _run_step1(q, t, kern, lib)
    assert counts["n_gated"] == 0 and counts["n_sw_tiers"] == 1 and math.isnan(st.gate_cos[0, 0])


def test_query_prep_is_lazy(kern, lib):
    bad = chain("A", "s1", 40, pattern=1)
    bad["q16"][3, 5] = np.float16(np.nan)
    t = record([chain("W", "s1", 40, pattern=1)])
    pq, st, _ = _run_step1(record([bad]), t, kern, lib)      # identical entity: never sent to SW
    assert st.identical.all() and pq._qp == [None]
    t2 = record([chain("W", "s5", 40, pattern=1)])
    with pytest.raises(ValueError, match="NaN or Inf"):
        _run_step1(record([bad]), t2, kern, lib)
    # memoised: one prep per chain per call
    q = record([chain("A", "s1", 40, pattern=1)])
    pq = PreparedQuery(q, kern)
    with mock.patch.object(swkern, "query_prep", wraps=swkern.query_prep) as spy:
        for _ in range(3):
            stepone.sw_many(pq, 0, t2, [0], S14, kernel=kern)
    assert spy.call_count == 1


def test_step_one_deadline_and_tmc_failure(kern, lib):
    q = record([chain("A", "s1", 40, pattern=1)])
    t = record([chain("B", "s2", 40, pattern=1), chain("C", "s3", 40, pattern=1, copy=2)])
    ticks = iter([0.0, 0.0, 9.0])
    where = Where("step 1")
    with pytest.raises(PairTimeout) as e:
        _run_step1(q, t, kern, lib, where=where, deadline=Deadline(0.0, 5.0, clock=lambda: next(ticks)))
    assert e.value.stage == "step 1" and where.chains == "A vs C:2"        # expired at the second TMc, named
    where = Where("step 1")
    counts = {}
    with pytest.raises(native.FmstructError):
        _run_step1(q, t, kern, _Spy(lib, e1b_tmc_short=-2), where=where, counts=counts)
    assert where.chains == "A vs B" and counts["n_sw_tiers"] == 2 and counts["n_tmc"] == 0


def test_trace_payloads_are_owned(kern, lib):
    q = record([chain("A", "s1", 40, pattern=1), chain("B", "s4", 50, pattern=4, coords=4),
                chain("E", "s5", 45, pattern=5, coords=5)])
    t = record([chain("W", "s1", 40, pattern=1), chain("X", "s9", 50, pattern=4, coords=4),
                chain("Y", "s8", 45, pattern=5, coords=6)])
    rec = Recorder(convert=True)
    _run_pair(q, t, kern, lib, trace=rec)
    assert rec.names().count("sw") >= 2 and rec.names()[-1] == "cell"

    def same(a, b):
        if isinstance(a, np.ndarray):
            return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if hasattr(a, "__dataclass_fields__"):
            return all(same(getattr(a, k), getattr(b, k)) for k in a.__dataclass_fields__)
        if isinstance(a, float) and math.isnan(a):
            return math.isnan(b)
        return a == b

    for (e1, p1), (e2, p2) in zip(rec.copies, rec.events):
        assert e1 == e2 and same(p1, p2), e1


# =====================================================================================================================
# cells
# =====================================================================================================================
def test_identity_map_value_order():
    im = identity_map(np.array([5, 3, 9, 1]), np.array([9, 1, 7, 3]))
    # common numbers 1, 3, 9 in value order
    assert im.dtype == np.int32 and im.tolist() == [[3, 1], [1, 3], [2, 0]]
    im = identity_map(np.array([-2, 0, 4, 10]), np.array([10, 11, -2]))
    assert im.tolist() == [[0, 2], [3, 0]]
    assert identity_map(np.array([1, 2, 2]), np.array([1, 2])) is None
    assert identity_map(np.array([1, 2]), np.array([3, 3])) is None
    assert identity_map(np.array([1, 2]), np.array([3, 4])).shape == (0, 2)


def test_mapper_input_mi_rel_f2n():
    codes = np.array([PARTNERED, CONSISTENT, ORPHAN, ORPHAN, CONSISTENT, PARALOG], np.int8)   # 2 x 3
    assert mapper_input(codes, 3) == ((0, 1), (1, 1))
    assert not cells.remote_fallback(codes)
    codes = np.array([PARTNERED, ORPHAN, ORPHAN, PARALOG, PARTNERED, ORPHAN], np.int8)
    assert mapper_input(codes, 3) == ((0, 1), (0, 2), (1, 2))
    assert cells.remote_fallback(codes)
    assert mapper_input(np.array([PARTNERED, PARALOG], np.int8), 1) == ()
    assert mapper_input(np.zeros(0, np.int8), 0) == ()


def test_correspondences_identity_and_codes(kern, lib):
    lsi_dup = np.r_[np.arange(1, 40), 39].astype(np.int32)
    q = record([chain("A", "s1", 40, pattern=1, coords=1, lsi=np.arange(1, 41)),  # identical to W: identity map
                chain("B", "s2", 40, pattern=2, coords=2, lsi=lsi_dup),            # identical to X, repeated numbers
                chain("C", "s3", 50, pattern=3, coords=3)])                        # SW + TMc with Y
    t = record([chain("W", "s1", 30, pattern=1, coords=11, lsi=np.arange(11, 41)),
                chain("X", "s2", 40, pattern=2, coords=12),
                chain("Y", "s9", 50, pattern=3, coords=3)])
    rec = Recorder()
    st, ci, counts = _run_pair(q, t, kern, lib, trace=rec)
    assert ci.identical == ((0, 0), (1, 1))
    assert ci.mi == ((0, 0), (1, 1), (2, 2)) and ci.allowed == ci.mi and not ci.fallback
    corr = ci.corr_dict()
    assert list(corr) == [(0, 0), (1, 1), (2, 2)] and [(i, j) for i, j, _ in ci.corr] == list(corr)
    assert corr[(0, 0)].tolist() == [[k, k - 10] for k in range(10, 40)]        # label_seq_id 11..40
    assert corr[(1, 1)].dtype == np.int32 and corr[(2, 2)].tolist() == [[k, k] for k in range(50)]
    assert ci.n_identity == 1 and ci.n_sw_corr == 2 and counts["n_sw_corr"] == 2
    assert ci.counts == dict(n_input=3, n_listed=2, n_with_corr=3, n_identity_map=1, n_identity_skipped=1,
                             n_failed=None)
    # SW at D: the non-identical pair first, then the identical one without an identity map (corr_set order)
    assert ci.corr_keys == ((2, 2), (1, 1)) and [k[:2] for k in ci.corr_score] == [(2, 2), (1, 1)]
    assert ci.scores == ci.corr_score and ci.effective == ((0, 0), (1, 1), (2, 2)) and ci.empty_reason is None
    d = [p for e, p in rec.events if e == "sw" and p.setting == "D"]
    assert [(c.i, c.js) for c in d] == [(1, (1,)), (2, (2,))]                  # i ascending
    assert rec.names()[-1] == "cell" and rec.events[-1][1] is ci
    assert all(not a.flags.writeable for _, _, a in ci.corr)


def test_correspondences_batch_per_query_chain(kern, lib):
    # one consistent query chain against three target copies of its entity (different coordinates frame)
    q = record([chain("A", "s1", 40, pattern=1, coords=1)])
    t = record([chain("X", "s2", 40, pattern=1, coords=1), chain("X", "s2", 40, pattern=1, coords=1, copy=1),
                chain("Z", "s2", 40, pattern=1, coords=1, copy=2)])
    rec = Recorder()
    st, ci, counts = _run_pair(q, t, kern, lib, trace=rec)
    assert ci.mi == ((0, 0), (0, 1), (0, 2))
    d = [p for e, p in rec.events if e == "sw" and p.setting == "D"]
    assert [(c.i, c.js) for c in d] == [(0, (0, 1, 2))] and counts["n_sw_corr"] == 3


def test_empty_reasons_verbatim(kern, lib):
    # no mapper-input pair: every chain pair unrelated-partnered (the query entity relates to another target entity
    # only through ... ) -> use a pair whose codes are all PARTNERED via a hand-made StepOne
    q = record([chain("A", "s1", 40, pattern=1)])
    t = record([chain("B", "s2", 40, pattern=2)])
    pq = PreparedQuery(q, kern)
    base = stepone.StepOne(R=np.zeros((1, 1)), identical=np.zeros((1, 1), bool), tier_pre=np.zeros((1, 1), np.int8),
                           best=np.zeros((1, 1), bool), related=np.zeros((1, 1), bool),
                           codes=np.array([PARTNERED], np.int8), und=np.zeros((1, 1), bool),
                           gate_cos=np.zeros((1, 1)), counts={})
    ci = cells.correspondences(pq, t, base, {}, _never(), Where("correspondences"), params_d=SD, kernel=kern)
    assert ci.mi == () and ci.empty_reason == "no mapper-input pair (MI-rel, F2n)" and ci.n_sw_corr == 0
    # mapper input without any correspondence: an identity map with no common number
    q = record([chain("A", "s1", 40, pattern=1, lsi=np.arange(1, 41))])
    t = record([chain("B", "s1", 40, pattern=1, lsi=np.arange(101, 141))])
    st, ci, counts = _run_pair(q, t, kern, lib)
    assert ci.mi == ((0, 0),) and ci.corr_dict()[(0, 0)].shape == (0, 2) and ci.effective == ()
    assert ci.empty_reason == "no codes+id correspondence on the 1 mapper-input chain pairs"
    assert cells.EMPTY_NO_CORR.format(n=3) == "no codes+id correspondence on the 3 mapper-input chain pairs"


def test_correspondences_deadline_names_chains(kern, lib):
    q = record([chain("A", "s1", 40, pattern=1)])
    t = record([chain("B", "s2", 40, pattern=1, copy=3)])
    pq, st, counts = _run_step1(q, t, kern, lib)
    where = Where("correspondences")
    with pytest.raises(PairTimeout) as e:
        cells.correspondences(pq, t, st, counts, Deadline(0.0, 0.0, clock=lambda: 1.0), where, params_d=SD,
                              kernel=kern)
    assert e.value.stage == "correspondences" and where.chains == "A vs B:3"   # the first batch's chains, not None
    assert "n_sw_corr" not in counts


# =====================================================================================================================
# imports
# =====================================================================================================================
def test_modules_import_without_torch_biotite_scipy_or_the_kernels():
    code = ("import sys\n"
            "import foldmatch.structural.outcome, foldmatch.structural.tmscore, foldmatch.structural.stepone, "
            "foldmatch.structural.cells\n"
            "bad = [m for m in ('torch', 'biotite', 'scipy', 'foldmatch.search.swkern', 'esm') if m in sys.modules]\n"
            "assert not bad, bad\n")
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(_SRC)})
    code = "import sys, foldmatch.structural.outcome\nassert 'numpy' not in sys.modules\n"
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(_SRC)})
