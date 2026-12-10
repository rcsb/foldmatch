"""P11 step 5 (W2b): the assembly path's chain mapper (``foldmatch.structural.mapper``).

Hand-built integer coordinates only (no research code): Stage A on an exact C4 (ties) and on residue numbers below 1,
the offset residue-number table, the compatibility filter's one-row pairs, empty mapper answers, a rigid hetero
mapping, the deadline check points and the ownership of the trace payload.
"""
import dataclasses
import os
import subprocess
import sys

import numpy as np
import pytest

from foldmatch.errors import InternalError
from foldmatch.structural import mapper, native
from foldmatch.structural.mapper import MapperSide, map_chains


@pytest.fixture(scope="module")
def lib(fmsw_libs):
    return native.open_library()


# =====================================================================================================================
# helpers
# =====================================================================================================================
def residue(k):
    """An integer CA position, not collinear or planar along k."""
    return (20 + 3 * (k % 4), 3 * (k // 4) - 3 + (k % 2), 2 * k - 11)


def base_chain(n=12, first=0):
    return np.array([residue(k) for k in range(first, first + n)], dtype=np.float64)


def rot_z90(x):
    return np.stack([-x[:, 1], x[:, 0], x[:, 2]], 1)


def rot_z180(x):
    return np.stack([-x[:, 0], -x[:, 1], x[:, 2]], 1)


def rot_x90(x):
    return np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1)


def side(chains, ents, pos=None):
    pos = pos or [np.arange(1, len(x) + 1, dtype=np.int32) for x in chains]
    return MapperSide.build(chains, pos, ents, [len(x) for x in chains], sum(len(x) for x in chains))


def ident(n):
    return np.stack([np.arange(n), np.arange(n)], 1).astype(np.int32)


def c4():
    ca = [base_chain()]
    for _ in range(3):
        ca.append(rot_z90(ca[-1]))
    return ca


class Checks:
    """A deadline that counts its checks, raises ``Stop`` at check ``stop_at`` (1-based) and records ``where``."""

    class Stop(Exception):
        pass

    def __init__(self, stop_at=None):
        self.n, self.stop_at, self.wheres = 0, stop_at, []

    def check(self, where):
        self.n += 1
        self.wheres.append(where)
        if self.stop_at is not None and self.n >= self.stop_at:
            raise self.Stop(self.n)


def plain(x):
    """A deep, owned copy of a payload (arrays as dtype, shape and bytes)."""
    if dataclasses.is_dataclass(x):
        return {f.name: plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, np.ndarray):
        return (x.dtype.str, x.shape, x.tobytes())
    if isinstance(x, (tuple, list)):
        return tuple(plain(v) for v in x)
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    return x


# =====================================================================================================================
# Stage A
# =====================================================================================================================
class TestStageA:
    def test_exact_c4_ties(self):
        s = side(c4(), ["1"] * 4)
        assert s.n == 4 and s.L == (12,) * 4 and s.total == 48
        assert s.orbits == (0, 0, 0, 0)
        # the centroids are exact rotations of each other, the radii identical bit for bit
        np.testing.assert_array_equal(s.cen[1], [-s.cen[0][1], s.cen[0][0], s.cen[0][2]])
        assert len(set(s.rmax_c)) == 1 and s.rmax == s.rmax_c[0]
        # chains 1 and 3 are exactly as far from chain 0 (the prescore's neighbour ranking ties)
        dd = np.linalg.norm(s.cen - s.cen[0], axis=1)
        assert dd[1] == dd[3] and dd[2] > dd[1]

    def test_entities_split_orbits(self):
        s = side(c4(), ["1", "2", "1", "2"])
        # 0 <-> 2 is a symmetry of the entity-1 chains but a C2 maps 1 onto 3: both orbits found
        assert s.orbits == (0, 1, 0, 1)
        s = side(c4()[:3], ["1"] * 3)
        assert s.orbits == (0, 1, 2)                    # three quarters of a C4: no automorphism

    def test_mean_and_radius_are_the_numpy_ones(self):
        ca = c4()
        s = side(ca, ["1"] * 4)
        want_cen = np.array([x.mean(0) for x in ca])
        assert s.cen.tobytes() == want_cen.tobytes()
        assert s.rmax_c == tuple(float(np.sqrt(((x - x.mean(0)) ** 2).sum(1).max())) for x in ca)

    def test_residue_numbers_below_one(self):
        # copy B is copy A turned by 180 degrees, numbered one further: number 0 is residue 1 of A, residue 0 of B
        a_num = np.arange(-1, 11, dtype=np.int32)
        b_num = np.arange(0, 12, dtype=np.int32)
        a = np.array([residue(v + 1) for v in a_num], dtype=np.float64)
        b = rot_z180(np.array([residue(v + 1) for v in b_num], dtype=np.float64))
        s = side([a, b], ["1", "1"], pos=[a_num, b_num])
        assert s.orbits == (0, 0)
        assert s.pos[0].dtype == np.int64

    def test_pos2idx_offsets(self):
        p = np.array([-3, -2, 0, 1, 4], dtype=np.int64)
        lut, lo = mapper._pos2idx(p)
        np.testing.assert_array_equal(lut[p - lo], np.arange(5))
        assert lut[-1 - lo] == -1                           # a number not modelled
        # a repeated number (insertion codes): its last residue
        p = np.array([5, 6, 6, 7], dtype=np.int64)
        lut, lo = mapper._pos2idx(p)
        assert lut[6 - lo] == 2
        # numbers all >= 1: the research table (indexed by the number) gives the same lookups
        rng = np.random.default_rng(0)
        for _ in range(20):
            p = np.unique(rng.integers(1, 60, size=25)).astype(np.int64)
            rng.shuffle(p)
            research = np.full(int(p.max(initial=0)) + 2, -1, dtype=np.int64)
            ok = p >= 1
            research[p[ok]] = np.nonzero(ok)[0]
            lut, lo = mapper._pos2idx(p)
            q = rng.choice(p, size=10)
            np.testing.assert_array_equal(lut[q - lo], research[q])

    def test_ownership(self):
        names = {f.name for f in dataclasses.fields(MapperSide)}
        assert names == {"n", "ca", "pos", "ent", "L", "total", "cen", "rmax_c", "rmax", "orbits"}
        s = side(c4(), ["1"] * 4)
        with pytest.raises(dataclasses.FrozenInstanceError):
            s.orbits = (0, 1, 2, 3)
        assert not s.cen.flags.writeable
        assert not hasattr(s, "tree")
        # no memo at module level: building again recomputes the same values
        t = side(c4(), ["1"] * 4)
        assert plain(s) == plain(t)
        assert not any(isinstance(v, (dict, list, set)) for k, v in vars(mapper).items() if not k.startswith("__"))

    def test_empty_and_refusals(self):
        s = MapperSide.build([], [], [], [], 0)
        assert s.n == 0 and s.cen.shape == (0, 3) and s.rmax == 0.0 and s.orbits == ()
        with pytest.raises(ValueError):
            MapperSide.build([base_chain()], [np.arange(1, 12)], ["1"], [12], 12)
        with pytest.raises(ValueError):
            MapperSide.build([base_chain()], [np.arange(1, 13)], ["1"], [12], 13)

    def test_import_does_not_import_scipy(self):
        code = ("import sys, foldmatch.structural.mapper; "
                "sys.exit(int(any(m in sys.modules for m in ('scipy', 'torch', 'biotite'))))")
        assert subprocess.run([sys.executable, "-c", code], env=dict(os.environ)).returncode == 0


# =====================================================================================================================
# compatibility filter
# =====================================================================================================================
class TestCompat:
    def setup_method(self):
        self.q = side([base_chain(), base_chain(first=5)], ["1", "2"])
        self.t = side([base_chain(first=8)], ["1"])

    def test_one_row_pair_kept_empty_dropped(self):
        comp = mapper._compat(self.q, self.t, {(1, 0): np.array([[3, 4]], np.int32), (0, 0): np.zeros((0, 2))})
        assert list(comp) == [(1, 0)]
        qi, tj = comp[(1, 0)]
        assert qi.dtype == np.int64 and tj.dtype == np.int64 and qi.tolist() == [3] and tj.tolist() == [4]
        assert not qi.flags.writeable
        assert mapper.COMPAT_MIN_PAIRS == 1

    def test_sorted_keys_from_triples(self):
        comp = mapper._compat(self.q, self.t, [(1, 0, ident(5)), (0, 0, ident(4))])
        assert list(comp) == [(0, 0), (1, 0)]

    def test_broken_inputs_are_internal_errors(self):
        with pytest.raises(InternalError):
            mapper._compat(self.q, self.t, {(2, 0): ident(3)})
        with pytest.raises(InternalError):
            mapper._compat(self.q, self.t, {(0, 0): np.array([[0, 12]], np.int32)})
        with pytest.raises(InternalError):
            mapper._compat(self.q, self.t, {(0, 0): np.array([[-1, 0]], np.int32)})


# =====================================================================================================================
# the search
# =====================================================================================================================
def detail_fields():
    return {"s", "T", "acc", "seed", "rule", "anchors", "evaluated", "n_seeds", "n_scored", "n_extended",
            "early_exit", "seed_ties", "q_orbit", "t_orbit", "ub", "search_rule", "d0q", "d8sq", "comp", "prescore",
            "extend_seed"}


def hetero():
    """Query A (entity 1), B (entity 2); target = (B', A'), ' = 90 degrees about x then a shift."""
    a, b = base_chain(), base_chain(first=3) + np.array([0.0, 0.0, 40.0])
    move = (lambda x: rot_x90(x) + np.array([5.0, -7.0, 11.0]))
    q = side([a, b], ["1", "2"])
    t = side([move(b), move(a)], ["2", "1"])
    return q, t, {(0, 1): ident(12), (1, 0): ident(12)}


class TestMapChains:
    def test_result_fields(self):
        assert {f.name for f in dataclasses.fields(mapper.MapperResult)} == {"status", "pairs", "transform", "detail"}
        assert {f.name for f in dataclasses.fields(mapper.D1Detail)} == detail_fields()

    def test_rigid_hetero_mapping(self, lib):
        q, t, corr = hetero()
        m = map_chains(q, t, corr, None, None, library=lib)
        assert m.status == "ok" and m.pairs == ((0, 1), (1, 0))
        R, tr = m.transform
        for i, j in m.pairs:
            np.testing.assert_allclose(q.ca[i] @ R.T + tr, t.ca[j], atol=1e-6)
        d = m.detail
        assert d.anchors == (0, 1) and d.evaluated == ((0, 1), (1, 0)) and d.n_seeds == 2 and d.n_scored == 2
        assert d.n_extended == 1 and d.early_exit and d.seed == (0, 1, 0) and d.rule == d.search_rule == "chain"
        assert d.ub == 24.0 and abs(d.s - 24.0) < 1e-9
        assert [(i, j, h) for (i, j, h, sel) in d.acc] == [(0, 1, 0), (1, 0, 0)]
        assert all(sel.dtype == np.int64 and sel.tolist() == list(range(12)) for (*_, sel) in d.acc)
        assert d.q_orbit.dtype == np.int64 and d.q_orbit.tolist() == [0, 1] and d.t_orbit.tolist() == [0, 1]
        assert d.d0q == float(max(0.5, 1.24 * np.cbrt(24 - 15) - 1.8))
        d8 = 1.5 * 24.0 ** 0.3 + 3.5
        assert d.d8sq == d8 * d8
        assert [(i, j) for (i, j, qi, tj) in d.comp] == [(0, 1), (1, 0)]
        assert len(d.prescore) == 2 and len(d.extend_seed) == 1
        assert d.extend_seed[0][1][0] == d.s and d.T is d.extend_seed[0][1][1]

    def test_c4_ties_identity(self, lib):
        q = side(c4(), ["1"] * 4)
        corr = {(i, j): ident(12) for i in range(4) for j in range(4)}
        m1 = map_chains(q, q, corr, None, None, library=lib)
        m2 = map_chains(q, q, corr, None, None, library=lib)
        assert m1.pairs == ((0, 0), (1, 1), (2, 2), (3, 3))
        np.testing.assert_allclose(m1.transform[0], np.eye(3), atol=1e-9)
        assert m1.detail.anchors == (0,) and m1.detail.n_seeds == 1 and m1.detail.early_exit
        assert plain(m1) == plain(m2)                       # deterministic, bit for bit

    def test_empty_answers(self, lib):
        q, t, _ = hetero()
        # a one-row pair is compatible, but no query orbit has an anchor (>= 3 pairs): no seed
        m = map_chains(q, t, {(0, 1): np.array([[0, 0]], np.int32), (1, 0): ident(2)}, None, None, library=lib)
        assert m.status == "ok" and m.pairs == () and m.transform is None
        d = m.detail
        assert d.s == -1.0 and d.T is None and d.acc is None and d.seed is None and d.anchors == ()
        assert d.n_seeds == 0 and d.ub == 3.0 and len(d.comp) == 2 and d.prescore == () and d.extend_seed == ()
        # no correspondence at all
        m = map_chains(q, t, {(0, 1): np.zeros((0, 2), np.int32)}, None, None, library=lib)
        assert m.pairs == () and m.detail.comp == () and m.detail.ub == 0.0
        # a seed whose extension claims fewer than 3 pairs (min_claim 10 > 5 rows): extended, no answer
        m = map_chains(q, t, {(0, 1): ident(5)}, None, None, library=lib)
        assert m.pairs == () and m.detail.n_extended == 1 and m.detail.extend_seed[0][1] is None

    def test_deadline_check_points(self, lib):
        q, t, corr = hetero()
        where = object()
        ck = Checks()
        map_chains(q, t, corr, ck, where, library=lib)
        # after _compat, 2 seed superpositions, 1 extension + 5 steps inside it
        assert ck.n == 1 + 2 + 1 + 5
        assert all(w is where for w in ck.wheres)
        for k in (1, 2, 4, 9):
            with pytest.raises(Checks.Stop):
                map_chains(q, t, corr, Checks(stop_at=k), where, library=lib)

    def test_pair_timeout_propagates(self, lib):
        from foldmatch.structural.outcome import Deadline, PairTimeout, Where
        q, t, corr = hetero()
        ticks = iter(range(100))
        where = Where(stage="mapper", chains="A vs B")
        with pytest.raises(PairTimeout) as e:
            map_chains(q, t, corr, Deadline(0.0, 3.0, clock=lambda: float(next(ticks))), where, library=lib)
        assert e.value.stage == "mapper"
        assert (where.stage, where.chains) == ("mapper", "A vs B")      # the mapper does not change where

    def test_trace_payload_ownership(self, lib):
        q, t, corr = hetero()
        seen = []
        m = map_chains(q, t, corr, None, None, library=lib, trace=lambda ev, p: seen.append((ev, p, plain(p))))
        assert len(seen) == 1 and seen[0][0] == "mapper" and seen[0][1] is m
        # more searches reuse nothing of the first one's state
        cq = side(c4(), ["1"] * 4)
        map_chains(cq, cq, {(i, j): ident(12) for i in range(4) for j in range(4)}, None, None, library=lib)
        map_chains(q, t, {(0, 1): ident(11), (1, 0): ident(12)}, None, None, library=lib)
        assert plain(seen[0][1]) == seen[0][2]

    def test_kernel_failure_status(self, lib):
        class Failing:
            def __getattr__(self, name):
                if name == "d1s_tm_superpose":
                    return lambda *a: -1
                return getattr(lib, name)

        q, t, corr = hetero()
        with pytest.raises(native.FmstructError):
            map_chains(q, t, corr, None, None, library=Failing())
