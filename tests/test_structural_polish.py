"""The assembly path's K3 polish and final score (``foldmatch.structural.polish``) on hand-built integer assemblies.

No research code: the records are small fakes with the attributes the polish reads (``L``, ``n_chains``,
``chain_keys``, ``ca_all``, ``offsets``, ``bounds``), coordinates on an integer grid; the kernels are the real
``_fmstruct`` ones.
"""
import math
import time
import unittest
from types import SimpleNamespace

import numpy as np

from foldmatch.errors import InternalError
from foldmatch.structural import outcome, polish

CONSISTENT, ORPHAN, PARTNERED = 0, 2, 3


def _chain(n, shift=(0, 0, 0)):
    """``n`` CAs on an irregular integer path (no two collinear triples by construction of the moduli)."""
    k = np.arange(n)
    return np.stack([3 * k, (k * k) % 7, (5 * k) % 11], 1) + np.asarray(shift)


class FakeRecord:
    """The record attributes the polish reads, from per-chain integer CA arrays."""

    def __init__(self, chains, names=None):
        ca = [np.asarray(c, np.float64).reshape(-1, 3) for c in chains]
        names = names or [chr(ord("A") + k) for k in range(len(ca))]
        self.id = "x"
        self.n_chains = len(ca)
        self.chain_keys = tuple((nm, 0) for nm in names)
        self.L = int(sum(len(c) for c in ca))
        self.offsets = np.concatenate([[0], np.cumsum([len(c) for c in ca])]).astype(np.int64)
        self.ca_all = np.ascontiguousarray(np.concatenate(ca)) if ca else np.zeros((0, 3))
        self.bounds = polish.chain_bounds(self.ca_all, self.offsets)


def _ident(n):
    return np.stack([np.arange(n), np.arange(n)], 1).astype(np.int32)


def _codes(nq, nt, entries):
    c = np.full((nq, nt), PARTNERED, np.int8)
    for (i, j), v in entries.items():
        c[i, j] = v
    return c


def _run(q, t, corr, codes, pairs, transform=None, *, clock=None, limit=math.inf, trace=None):
    where = outcome.Where("polish")
    kw = {} if clock is None else {"clock": clock}
    dl = outcome.Deadline(time.perf_counter() if clock is None else 0.0, limit, **kw)
    res = polish.refine_and_score(q, t, corr, codes, SimpleNamespace(pairs=pairs, transform=transform), dl, where,
                                  trace=trace)
    return res, where


class ChainBoundsTest(unittest.TestCase):
    def test_centroid_and_radius(self):
        ca = np.array([[0, 0, 0], [2, 0, 0], [0, 0, 0], [0, 4, 0], [0, 0, 3]], float)
        cen, rad = polish.chain_bounds(ca, np.array([0, 2, 5]))
        np.testing.assert_array_equal(cen, [[1, 0, 0], [0, 4 / 3, 1]])
        self.assertEqual(rad[0], 1.0)
        self.assertAlmostEqual(rad[1], math.sqrt((8 / 3) ** 2 + 1), places=12)
        self.assertFalse(cen.flags.writeable)

    def test_no_chain(self):
        cen, rad = polish.chain_bounds(np.zeros((0, 3)), np.array([0]))
        self.assertEqual(cen.shape, (1, 3))
        self.assertEqual(rad.shape, (1,))


class StartUnitsTest(unittest.TestCase):
    def setUp(self):
        self.q = FakeRecord([_chain(10), _chain(6, (0, 50, 0))])
        self.t = FakeRecord([_chain(8), _chain(7, (0, 50, 0))])

    def test_all_rows_in_mapping_order_and_empty_units(self):
        corr = {(0, 0): np.array([[5, 1], [0, 7], [2, 2]], np.int32)}   # every row kept, as given (not sorted)
        units = polish.start_units(self.q, self.t, corr, [(1, 1), (0, 0)])
        self.assertEqual([(u.i, u.j) for u in units], [(1, 1), (0, 0)])
        self.assertEqual(len(units[0].qi), 0)
        np.testing.assert_array_equal(units[1].qi, [5, 0, 2])
        np.testing.assert_array_equal(units[1].ti, [1, 7, 2])
        self.assertEqual(units[1].qi.dtype, np.int64)
        self.assertEqual((units[1].qa, units[1].qb, units[1].ta, units[1].tb), (0, 10, 0, 8))
        self.assertEqual(units[1].credit, 0.0)
        self.assertFalse(units[1].qi.flags.writeable)

    def test_triples_accepted(self):
        units = polish.start_units(self.q, self.t, [(0, 0, np.array([[1, 1], [2, 3]], np.int32))], [(0, 0)])
        np.testing.assert_array_equal(units[0].ti, [1, 3])

    def test_broken_starts_are_internal_errors(self):
        with self.assertRaises(InternalError):
            polish.start_units(self.q, self.t, {(0, 0): np.array([[1, 1], [1, 2]])}, [(0, 0)])
        with self.assertRaises(InternalError):
            polish.start_units(self.q, self.t, {(0, 0): np.array([[10, 1]])}, [(0, 0)])
        with self.assertRaises(InternalError):
            polish.start_units(self.q, self.t, {}, [(0, 0), (0, 1)])


class GlobalPairsTest(unittest.TestCase):
    def test_us_align_order(self):
        ctx = SimpleNamespace(q_off=np.array([0, 10, 20]), t_off=np.array([0, 100, 200]))
        U = polish.Unit
        units = [U(1, 0, 0, 10, 0, 100, np.array([3, 1, 2]), np.array([9, 4, 4])),
                 U(0, 1, 0, 10, 0, 100, np.array([0, 5]), np.array([7, 2])),
                 U(0, 0, 0, 10, 0, 100, np.zeros(0, np.int64), np.zeros(0, np.int64))]
        qg, tg = polish._global_pairs(ctx, units)
        np.testing.assert_array_equal(qg, [5, 0, 11, 12, 13])     # (0, 1) first; ti ties keep their order (stable)
        np.testing.assert_array_equal(tg, [102, 107, 4, 4, 9])
        self.assertEqual(qg.dtype, np.int64)
        qg, tg = polish._global_pairs(ctx, units[2:])
        self.assertEqual((len(qg), len(tg)), (0, 0))


class MaxIterTest(unittest.TestCase):
    def test_lmin_thresholds(self):
        lib = polish.native.load()
        big = FakeRecord([_chain(700)])
        for L, want in ((199, 5), (200, 4), (599, 3), (600, 2), (1000, 2)):
            small = FakeRecord([_chain(L)])
            self.assertEqual(polish._PolishCtx(small, big, lib).max_iter, want, L)
            self.assertEqual(polish._PolishCtx(big, small, lib).max_iter, want, L)


class K3Test(unittest.TestCase):
    def setUp(self):
        self.a = _chain(40)
        self.b = _chain(20, (0, 30, 40))       # under 30 CAs: ORPHAN after step 1's override

    def test_identical_assemblies_complete_and_stop_after_one_adopted_round(self):
        q = FakeRecord([self.a, self.b])
        t = FakeRecord([self.a, self.b])
        events = []
        res, where = _run(q, t, {(0, 0): _ident(40)}, _codes(2, 2, {(0, 0): CONSISTENT, (1, 1): ORPHAN}), [(0, 0)],
                          trace=lambda e, p: events.append((e, p)))
        self.assertEqual([e for e, _ in events], ["start", "iterate", "polish"])
        it = events[1][1]
        self.assertEqual((it.rounds, it.rounds_adopted, it.max_iter, it.no_S), (2, 1, 5, False))
        self.assertAlmostEqual(it.credit_total, 60.0, places=6)
        self.assertEqual([(u.i, u.j) for u in it.final], [(0, 0), (1, 1)])     # mapped units, then the completion
        self.assertEqual(res.mapping, ((0, 0), (1, 1)))
        self.assertEqual(res.n_map, 2)
        self.assertEqual(res.n_chain_pairs, 2)
        self.assertEqual(res.n_pairs, 60)
        np.testing.assert_array_equal(res.q_global, np.arange(60))
        np.testing.assert_array_equal(res.t_global, np.arange(60))
        self.assertAlmostEqual(res.qtm, 1.0, places=9)
        self.assertAlmostEqual(res.ttm, 1.0, places=9)
        self.assertFalse(res.min_pairs_rule)
        self.assertIs(res.given, it.given)
        np.testing.assert_allclose(res.given[0], np.eye(3), atol=1e-9)
        self.assertEqual(res.score.n_within_d8, 60)
        self.assertTrue(res.score.mask_d8.all())
        self.assertEqual((where.stage, where.chains), ("final score", "A vs A; B vs B"))
        for arr in (res.q_global, res.t_global, res.final_pairs[1][2], it.final[0].ti):
            self.assertFalse(arr.flags.writeable)

    def test_inadmissible_pair_is_not_added(self):
        q = FakeRecord([self.a, self.b])
        res, _ = _run(q, FakeRecord([self.a, self.b]), {(0, 0): _ident(40)}, _codes(2, 2, {(0, 0): CONSISTENT}),
                      [(0, 0)])
        self.assertEqual(res.mapping, ((0, 0),))
        self.assertAlmostEqual(res.qtm, 40 / 60, places=9)

    def test_chain_under_three_cas_is_never_added(self):
        tiny = _chain(2, (0, 30, 40))
        res, _ = _run(FakeRecord([self.a, tiny]), FakeRecord([self.a, tiny]), {(0, 0): _ident(40)},
                      _codes(2, 2, {(0, 0): CONSISTENT, (1, 1): ORPHAN}).ravel(), [(0, 0)])
        self.assertEqual(res.mapping, ((0, 0),))

    def test_mapped_unit_left_empty_counts_in_n_map(self):
        q = FakeRecord([self.a, self.b])
        t = FakeRecord([self.a, self.b + 1000])
        res, _ = _run(q, t, {(0, 0): _ident(40)}, _codes(2, 2, {(0, 0): CONSISTENT, (1, 1): ORPHAN}),
                      [(0, 0), (1, 1)])
        self.assertEqual(res.mapping, ((0, 0), (1, 1)))
        self.assertEqual(res.n_map, 2)
        self.assertEqual(len(res.final_pairs[1][2]), 0)
        self.assertEqual(res.n_pairs, 40)

    def test_stop_at_round_one(self):
        # three pairs that no rigid motion brings within d8 (each target CA moved far, in different directions): the
        # first round's credit is 0, not adopted (0 <= 0 + 1e-12); final pairs = the start's, given = the mapper's
        # transform (None), and the final scorer finds no pair within d8 either
        base = _chain(3)
        far = base + np.array([[100, 0, 0], [200, -100, 300], [300, 0, 100]])
        events = []
        res, _ = _run(FakeRecord([base]), FakeRecord([far]), {(0, 0): _ident(3)}, _codes(1, 1, {(0, 0): CONSISTENT}),
                      [(0, 0)], trace=lambda e, p: events.append((e, p)))
        it = events[1][1]
        self.assertEqual((it.rounds, it.rounds_adopted, it.credit_total, it.no_S), (1, 0, None, False))
        self.assertIsNone(it.given)
        self.assertIsNone(res.given)
        np.testing.assert_array_equal(it.final[0].qi, [0, 1, 2])
        self.assertEqual((res.n_pairs, res.score.n_within_d8, res.qtm, res.ttm, res.min_pairs_rule),
                         (3, 0, 0.0, 0.0, True))

    def test_too_few_pairs_no_superposition(self):
        q = FakeRecord([self.a])
        res, _ = _run(q, FakeRecord([self.a]), {(0, 0): _ident(2)}, _codes(1, 1, {(0, 0): CONSISTENT}), [(0, 0)],
                      trace=None)
        self.assertEqual((res.n_pairs, res.qtm, res.ttm, res.min_pairs_rule), (2, 0.0, 0.0, True))

    def test_empty_mapper_answer_scores_zero(self):
        res, _ = _run(FakeRecord([self.a]), FakeRecord([self.a]), {}, _codes(1, 1, {}), [])
        self.assertEqual((res.n_pairs, res.n_map, res.qtm, res.ttm, res.min_pairs_rule), (0, 0, 0.0, 0.0, True))
        self.assertEqual(res.score.n_within_d8, 0)

    def test_start_outside_admissible_set_is_internal_error(self):
        q = FakeRecord([self.a])
        with self.assertRaises(InternalError):
            _run(q, FakeRecord([self.a]), {(0, 0): _ident(40)}, _codes(1, 1, {(0, 0): PARTNERED}), [(0, 0)])
        with self.assertRaises(InternalError):
            _run(q, FakeRecord([self.a]), {(0, 0): _ident(40)}, np.zeros(2, np.int8), [(0, 0)])

    def test_deterministic(self):
        q = FakeRecord([self.a, self.b])
        t = FakeRecord([_chain(40, (1, 0, 2)), self.b])
        args = ({(0, 0): _ident(40)}, _codes(2, 2, {(0, 0): CONSISTENT, (1, 1): ORPHAN}), [(0, 0)])
        r1, _ = _run(q, t, *args)
        r2, _ = _run(q, t, *args)
        self.assertEqual((r1.qtm, r1.ttm), (r2.qtm, r2.ttm))
        np.testing.assert_array_equal(r1.q_global, r2.q_global)


class FinalScoreRuleTest(unittest.TestCase):
    """E0's min-pairs rule on the final scorer: 3 pairs, ``k`` of them exact and the others far off, give
    ``n_within_d8 == k``; fewer than 3 within d8 score 0."""

    def test_n_within_d8(self):
        base = _chain(3)
        lib = polish.native.load()
        for k in (0, 1, 2, 3):
            Y = base.copy()
            for m in range(k, 3):
                Y[m] = base[m] + np.array([100 * (m + 1), -100 * (m % 2), 100 * ((3 * m) % 5)])
            q, t = FakeRecord([base, _chain(37, (0, 60, 0))]), FakeRecord([Y, _chain(37, (0, 60, 0))])
            ctx = polish._PolishCtx(q, t, lib)
            idx = np.arange(3)
            sc, rule, _ = polish._score_final(ctx, idx, idx, None)
            self.assertEqual(sc.n_within_d8, k)
            self.assertEqual(rule, k < 3)
            if k < 3:
                self.assertEqual((sc.qtm, sc.ttm), (0.0, 0.0))
            else:
                self.assertAlmostEqual(sc.qtm, 3 / 40, places=9)


class DeadlineTest(unittest.TestCase):
    def setUp(self):
        a = _chain(40)
        self.args = (FakeRecord([a]), FakeRecord([a]), {(0, 0): _ident(40)}, _codes(1, 1, {(0, 0): CONSISTENT}),
                     [(0, 0)])

    def test_expired_before_the_first_superposition(self):
        with self.assertRaises(outcome.PairTimeout) as cm:
            _run(*self.args, limit=0.0)
        self.assertEqual(cm.exception.stage, "polish")

    def test_expiry_before_the_final_scorer(self):
        # checks: 2 rounds x 3 (S, mapped se-DP, completion se-DP), then the final scorer's
        ticks = iter(range(100))
        with self.assertRaises(outcome.PairTimeout) as cm:
            _run(*self.args, clock=lambda: float(next(ticks)), limit=6.0)
        self.assertEqual(cm.exception.stage, "final score")


if __name__ == "__main__":
    unittest.main()
