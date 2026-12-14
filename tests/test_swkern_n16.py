"""The S6 similarity of fmsw ABI 2 (n16, definition in fmsw.h): the query table (``fmsw_sim_table``,
:func:`foldmatch.search.swkern.query_table`), the block fill (``fmsw_sim_fill``) and the reference
(``fmsw_sim_ref``).

(a) the production fill equals ``fmsw_sim_ref`` bit for bit on every ISA library of this machine (random inputs and
    edges: n = 1, n not a multiple of 16, m = 1, m not a multiple of 8, zero query rows, +-0, large values, codes
    0x00 and 0xFF, contiguous and non-contiguous blocks, multi-pair blocks, calls spanning several blocks), and
    ``fmsw_sim_ref`` equals a numpy float32 evaluation of the definition;
(b) one pinned sha256 of the similarity bits of a fixed, portable case: the same on every machine and ISA;
(c) a table reused across calls gives what a table built per call gives; a table of another query, or one whose
    buffer does not fit its query, is refused.

numpy and the kernel only, so the kernel jobs and the sanitizer job run it on every ISA.
"""
import copy
import hashlib
import pickle
import unittest
from unittest import mock

import numpy as np
import pytest

from foldmatch import _native
from foldmatch.search import swkern

D = swkern.SETTING_D

# sha256 of the <f4 bytes of fmsw_sim_ref (and of the production fill) on _golden_case(), pair after pair. Computed
# 2026-12-12: Apple clang neon / generic (arm64) and GCC 14 avx2 / sse2 / generic (x86_64, Perlmutter) all agree.
SIM_GOLDEN_SHA256 = "aeec6ef4b1b4bad5799d3294c704c8e4460bb74a7083aa2f1257975cdb665756"

GOLDEN_SHAPES = ((1, 1), (1, 9), (7, 8), (15, 1), (16, 16), (17, 7), (31, 33), (64, 100), (100, 250), (333, 61))


def _kernels():
    """Every kernel build of this machine that can run here (avx2 only on an AVX2 CPU)."""
    out = []
    for isa in _native.machine_isas():
        if _native.find_library(isa) is None:
            continue
        try:
            out.append(swkern.load(isa))
        except swkern.KernelError:
            if isa != "avx2":
                raise
    return out


def _bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, np.float32).view(np.uint32)


def _definition(qp: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """The n16 definition in numpy float32 arithmetic (every operation one IEEE single addition)."""
    qp = np.asarray(qp, np.float32)
    n, m = len(qp), len(codes)
    nib = np.empty((m, 16), np.int64)
    nib[:, 0::2] = codes >> 4
    nib[:, 1::2] = codes & 15
    v = np.arange(16)
    T = np.empty((n, 16, 16), np.float32)                     # T[i, p, value]
    for p in range(16):
        acc = np.zeros((n, 16), np.float32)
        for t in range(4):
            col = qp[:, 4 * p + t][:, None]
            acc = acc + np.where(((v >> (3 - t)) & 1)[None, :] == 1, col, -col)
        T[:, p, :] = acc
    out = T[:, 0, nib[:, 0]]
    for p in range(1, 16):
        out = out + T[:, p, nib[:, p]]
    return out.reshape(n, m)


def _random_qp(rng, n, kind="normal"):
    if kind == "normal":
        return (rng.standard_normal((n, 64)) / 8).astype(np.float32)
    if kind == "large":
        return (rng.standard_normal((n, 64)) * 1e30).astype(np.float32)
    if kind == "mixed":                     # magnitudes 2^-30 .. 2^30: absorption and cancellation in every sum
        return (rng.standard_normal((n, 64)) * 2.0 ** rng.integers(-30, 31, (n, 64))).astype(np.float32)
    if kind == "zeros":                     # zero rows, +0 and -0 entries
        q = (rng.standard_normal((n, 64)) / 8).astype(np.float32)
        q[rng.random(n) < 0.3] = 0.0
        z = rng.random((n, 64)) < 0.3
        q[z] = np.where(rng.random(int(z.sum())) < 0.5, np.float32(0.0), np.float32(-0.0))
        return q
    raise ValueError(kind)


def _random_codes(rng, m, kind="random"):
    if kind == "random":
        return rng.integers(0, 256, (m, 8), dtype=np.uint8)
    if kind == "extremes":                  # 0x00 and 0xFF bytes, whole rows and mixed
        c = np.where(rng.random((m, 8)) < 0.5, 0x00, 0xFF).astype(np.uint8)
        c[::3] = 0x00
        c[1::3] = 0xFF
        return c
    raise ValueError(kind)


def _table(k, qp):
    n = len(qp)
    tab = swkern.aligned_empty(k.lib.fmsw_sim_table_floats(n))
    assert k.lib.fmsw_sim_table(qp.ctypes.data, n, tab.ctypes.data, tab.size) == 0
    return tab


def _fill(k, tab, n, codes, starts, lens, pair_off, total):
    """fmsw_sim_fill of one block straight through ctypes; the buffer starts filled with a NaN sentinel."""
    sim = swkern.aligned_empty(max(total, 1))
    sim.view(np.uint32)[:] = 0x7FC0DEAD
    starts = np.ascontiguousarray(starts, np.int64)
    lens = np.ascontiguousarray(lens, np.int32)
    pair_off = np.ascontiguousarray(pair_off, np.int64)
    ows = np.empty(max(k.sim_fill_ints(int(lens.max()) if len(lens) else 0), 1), np.int32)
    st = k.lib.fmsw_sim_fill(tab.ctypes.data, n, codes.ctypes.data, len(codes), starts.ctypes.data, lens.ctypes.data,
                             len(lens), sim.ctypes.data, pair_off.ctypes.data, ows.ctypes.data, ows.size)
    return st, sim


def _layout(n, lens):
    """64-byte-padded pair offsets (floats) of one block, as swkern lays a block out."""
    padded = [-(-n * m // 16) * 16 for m in lens]
    off = np.zeros(len(lens), np.int64)
    if len(lens) > 1:
        off[1:] = np.cumsum(padded[:-1])
    return off, int(sum(padded))


def _golden_case():
    """Portable inputs (integer arithmetic only): qp entries are 24-bit integers times 2^-26 (exact in float32, every
    mantissa bit used), codes the bytes of a splitmix64 stream."""
    g = swkern._SplitMix64(20261212)
    out = []
    for n, m in GOLDEN_SHAPES:
        qint = (g.u64(n * 64) >> np.uint64(40)).astype(np.int64) - (1 << 23)
        qp = (qint.astype(np.float32) * np.float32(2.0 ** -26)).reshape(n, 64)
        out.append((np.ascontiguousarray(qp), g.code_rows(m)))
    return out


# =====================================================================================================================
# (a) production fill == fmsw_sim_ref, bit for bit
# =====================================================================================================================
@pytest.mark.usefixtures("fmsw_libs")
class FillEqualsReferenceTest(unittest.TestCase):

    def test_reference_is_the_definition(self):
        rng = np.random.default_rng(1)
        k = swkern.load()
        for n, m, qk, ck in ((1, 1, "normal", "random"), (17, 9, "mixed", "random"), (33, 13, "zeros", "extremes"),
                             (5, 40, "large", "random"), (16, 8, "mixed", "extremes")):
            qp, codes = _random_qp(rng, n, qk), _random_codes(rng, m, ck)
            with self.subTest(n=n, m=m, q=qk, c=ck):
                np.testing.assert_array_equal(_bits(swkern.sim_ref(qp, codes, kernel=k)), _bits(_definition(qp, codes)))

    def test_single_pairs_on_every_isa(self):
        rng = np.random.default_rng(2)
        ns = (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 64, 100)
        ms = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 25, 63)
        cases = [(n, m, qk, ck) for n in ns for m in ms
                 for qk, ck in (("normal", "random"), ("mixed", "extremes"), ("zeros", "random"))]
        cases += [(n, m, "large", "random") for n, m in ((1, 1), (17, 9), (40, 33))]
        for k in _kernels():
            for n, m, qk, ck in cases:
                qp, codes = _random_qp(rng, n, qk), _random_codes(rng, m, ck)
                ref = swkern.sim_ref(qp, codes, kernel=k)
                out = swkern.aligned_empty(n * m).reshape(n, m)
                swkern.similarity(qp, codes, out, kernel=k)
                if not np.array_equal(_bits(out), _bits(ref)):
                    self.fail(f"{k.isa} n={n} m={m} q={qk} codes={ck}: the fill differs from fmsw_sim_ref")

    def test_multi_pair_blocks_contiguous_and_not(self):
        rng = np.random.default_rng(3)
        for k in _kernels():
            for n in (1, 13, 16, 29, 48):
                qp = _random_qp(rng, n, "mixed")
                tab = _table(k, qp)
                lens = [int(x) for x in rng.integers(0, 40, 9)] + [1, 8, 0, 17]
                codes = _random_codes(rng, sum(lens) + 50, "random")
                codes[::7] = 0xFF
                off, total = _layout(n, lens)
                for contiguous in (True, False):
                    if contiguous:
                        starts = np.concatenate([[0], np.cumsum(lens[:-1])]).astype(np.int64)
                    else:
                        starts = np.array([int(rng.integers(0, len(codes) - m + 1)) for m in lens], np.int64)
                    st, sim = _fill(k, tab, n, codes, starts, lens, off, total)
                    self.assertEqual(st, 0)
                    for s, m, o in zip(starts.tolist(), lens, off.tolist()):
                        if m:
                            got = sim[o:o + n * m].reshape(n, m)
                            want = swkern.sim_ref(qp, codes[s:s + m], kernel=k)
                            self.assertTrue(np.array_equal(_bits(got), _bits(want)),
                                            f"{k.isa} n={n} m={m} contiguous={contiguous}")
                    # padding between pairs and every m = 0 pair's slot are never written
                    written = np.zeros(max(total, 1), bool)
                    for m, o in zip(lens, off.tolist()):
                        written[o:o + n * m] = True
                    self.assertTrue(np.all(sim.view(np.uint32)[~written] == 0x7FC0DEAD), k.isa)

    def test_calls_spanning_several_blocks_equal_the_reference_path(self):
        """score_fwd_rev / align with a small block_floats (several blocks; a pair alone over the budget is its own
        block), candidates in non-contiguous order, equal the reference_sim path bit for bit."""
        rng = np.random.default_rng(4)
        for k in _kernels():
            for n in (1, 19, 64):
                qp = swkern.query_prep(rng.standard_normal((n, 64)).astype(np.float16), k)
                lens = rng.integers(1, 90, 12)
                lens[3] = 300                                          # over the budget alone
                codes = _random_codes(rng, int(lens.sum()), "random")
                perm = rng.permutation(len(lens))                      # candidates out of row order
                starts = np.concatenate([[0], np.cumsum(lens[:-1])])[perm]
                lens = lens[perm]
                for bf in (1 << 10, 1 << 13, swkern.DEFAULT_BLOCK_FLOATS):
                    r = swkern.score_fwd_rev(qp, codes, starts, D, lengths=lens, block_floats=bf, kernel=k)
                    g = swkern.score_fwd_rev(qp, codes, starts, D, lengths=lens, block_floats=bf, kernel=k,
                                             reference_sim=True)
                    a = swkern.align(qp, codes, starts, D, lengths=lens, block_floats=bf, kernel=k)
                    b = swkern.align(qp, codes, starts, D, lengths=lens, block_floats=bf, kernel=k,
                                     reference_sim=True)
                    with self.subTest(isa=k.isa, n=n, block_floats=bf):
                        self.assertTrue(np.array_equal(_bits(r.s_fwd), _bits(g.s_fwd)))
                        self.assertTrue(np.array_equal(_bits(r.s_rev), _bits(g.s_rev)))
                        self.assertTrue(np.array_equal(_bits(a.scores), _bits(b.scores)))
                        self.assertTrue(np.array_equal(a.ends, b.ends))
                        self.assertTrue(np.array_equal(a.path, b.path) and np.array_equal(a.path_off, b.path_off))

    def test_every_isa_gives_the_same_table(self):
        rng = np.random.default_rng(5)
        kernels = _kernels()
        for n in (1, 15, 16, 17, 70):
            qp = _random_qp(rng, n, "mixed")
            tabs = [_table(k, qp) for k in kernels]
            for k, t in zip(kernels[1:], tabs[1:]):
                self.assertTrue(np.array_equal(_bits(t), _bits(tabs[0])), (k.isa, n))
            # rows past n in the last slice are +0
            last = tabs[0][-16 * 16 * 16:].reshape(16, 16, 16)
            r = n % 16
            if r:
                self.assertTrue(np.all(_bits(last[:, :, r:]) == 0))

    def test_refusals(self):
        rng = np.random.default_rng(6)
        for k in _kernels():
            n, m = 20, 11
            qp = _random_qp(rng, n)
            codes = _random_codes(rng, 30)
            nt = k.lib.fmsw_sim_table_floats(n)
            self.assertEqual(nt, 2 * 4096)
            self.assertEqual(k.lib.fmsw_sim_table_floats(0), 0)
            tab = swkern.aligned_empty(nt + 16)
            self.assertEqual(k.lib.fmsw_sim_table(qp.ctypes.data, n, tab.ctypes.data, nt - 1), 1)       # short
            self.assertEqual(k.lib.fmsw_sim_table(qp.ctypes.data, n, tab[1:].ctypes.data, nt), 2)       # misaligned
            self.assertEqual(k.lib.fmsw_sim_table(qp.ctypes.data, 0, tab.ctypes.data, nt), 2)           # n = 0
            self.assertEqual(k.lib.fmsw_sim_table(qp.ctypes.data, n, tab.ctypes.data, nt), 0)
            sim = swkern.aligned_empty(n * 16 * 2)
            ows = np.empty(16 * m, np.int32)

            def fill(starts, lens, offs, t=tab, w=ows, wn=None):
                starts, lens, offs = (np.asarray(starts, np.int64), np.asarray(lens, np.int32),
                                      np.asarray(offs, np.int64))
                return k.lib.fmsw_sim_fill(t.ctypes.data, n, codes.ctypes.data, len(codes), starts.ctypes.data,
                                           lens.ctypes.data, len(lens), sim.ctypes.data, offs.ctypes.data,
                                           w.ctypes.data, w.size if wn is None else wn)

            self.assertEqual(fill([0], [m], [0]), 0)
            self.assertEqual(fill([0, 3], [m, m], [0, 4]), 2)                    # pair 1 off the 64-byte grid
            self.assertEqual(fill([25], [m], [0]), 2)                            # past the end of codes
            self.assertEqual(fill([-1], [m], [0]), 2)
            self.assertEqual(fill([0], [-1], [0]), 2)
            self.assertEqual(fill([0], [m], [-16]), 2)
            self.assertEqual(fill([0], [m], [0], t=tab[1:]), 2)                   # misaligned table
            self.assertEqual(fill([0], [m], [0], wn=16 * m - 1), 1)              # short offsets workspace
            self.assertEqual(fill([0, 0], [0, 0], [3, 5]), 0)                    # m = 0: no output, no alignment rule


# =====================================================================================================================
# (b) the cross-platform golden of the similarity bits
# =====================================================================================================================
@pytest.mark.usefixtures("fmsw_libs")
class SimilarityGoldenTest(unittest.TestCase):

    def test_pinned_digest_on_every_isa(self):
        cases = _golden_case()
        for k in _kernels():
            h_ref, h_fill = hashlib.sha256(), hashlib.sha256()
            for qp, codes in cases:
                n, m = len(qp), len(codes)
                h_ref.update(swkern.sim_ref(qp, codes, kernel=k).astype("<f4").tobytes())
                out = swkern.aligned_empty(n * m).reshape(n, m)
                h_fill.update(swkern.similarity(qp, codes, out, kernel=k).astype("<f4").tobytes())
            self.assertEqual(h_ref.hexdigest(), SIM_GOLDEN_SHA256, k.info())
            self.assertEqual(h_fill.hexdigest(), SIM_GOLDEN_SHA256, k.info())


# =====================================================================================================================
# (c) table reuse and refusal
# =====================================================================================================================
@pytest.mark.usefixtures("fmsw_libs")
class QueryTableTest(unittest.TestCase):

    def test_reuse_equals_building_per_call(self):
        rng = np.random.default_rng(7)
        k = swkern.load()
        q16 = rng.standard_normal((57, 64)).astype(np.float16)
        qp = swkern.query_prep(q16, k)
        table = swkern.query_table(qp, k)
        self.assertEqual(table.n, 57)
        lens = rng.integers(1, 120, 25)
        codes = _random_codes(rng, int(lens.sum()))
        offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        for c0, c1 in ((0, 25), (0, 10), (10, 25), (3, 4)):
            off = offsets[c0:c1 + 1]
            r0 = swkern.score_fwd_rev(qp, codes, off, D, kernel=k)
            r1 = swkern.score_fwd_rev(qp, codes, off, D, table=table, kernel=k)
            a0 = swkern.align(qp, codes, off, D, kernel=k)
            a1 = swkern.align(qp, codes, off, D, table=table, kernel=k)
            self.assertTrue(np.array_equal(_bits(r0.s_fwd), _bits(r1.s_fwd)))
            self.assertTrue(np.array_equal(_bits(r0.s_rev), _bits(r1.s_rev)))
            self.assertTrue(np.array_equal(_bits(a0.scores), _bits(a1.scores)))
            self.assertTrue(np.array_equal(a0.path, a1.path) and np.array_equal(a0.ends, a1.ends))
        # an equal qp in another array is accepted (the table checks bits, not identity)
        swkern.score_fwd_rev(qp.copy(), codes, offsets[:2], D, table=table, kernel=k)

    def test_a_table_of_another_query_is_refused(self):
        rng = np.random.default_rng(8)
        k = swkern.load()
        qp = swkern.query_prep(rng.standard_normal((30, 64)).astype(np.float16), k)
        table = swkern.query_table(qp, k)
        other = qp.copy()
        other[29, 63] = np.nextafter(other[29, 63], np.float32(1))          # one ulp in one entry
        shorter = np.ascontiguousarray(qp[:29])
        codes = _random_codes(rng, 40)
        off = np.array([0, 40], np.int64)
        for bad in (other, shorter):
            for fn in (swkern.score_fwd_rev, swkern.align):
                with self.assertRaisesRegex(ValueError, "built for another query"):
                    fn(bad, codes, off, D, table=table, kernel=k)
        with self.assertRaisesRegex(ValueError, "built for another query"):            # even when every pair skips
            swkern.align(other, codes, off, D, table=table, kernel=k, max_pair_cells=1)
        with self.assertRaisesRegex(ValueError, "built for another query"):
            swkern.similarity(other, codes, swkern.aligned_empty(30 * 40).reshape(30, 40), table=table, kernel=k)
        with self.assertRaises(TypeError):
            swkern.score_fwd_rev(qp, codes, off, D, table=table.tab, kernel=k)
        # the table keeps its own copy: changing the caller's array afterwards is caught
        qp[0, 0] += np.float32(1.0)
        with self.assertRaisesRegex(ValueError, "built for another query"):
            swkern.score_fwd_rev(qp, codes, off, D, table=table, kernel=k)

    def test_the_tables_own_qp_is_an_identity_check(self):
        """``table.qp`` is a read-only copy with the same bits; passed as the query, it is accepted without the bit
        compare. The buffer is checked once, and again when ``tab`` or ``qp`` is replaced and in a copy."""
        rng = np.random.default_rng(10)
        k = swkern.load()
        qp = swkern.query_prep(rng.standard_normal((40, 64)).astype(np.float16), k)
        table = swkern.query_table(qp, k)
        self.assertIsNot(table.qp, qp)
        self.assertTrue(np.array_equal(table.qp.view(np.uint32), qp.view(np.uint32)))
        self.assertFalse(table.qp.flags.writeable or table.tab.flags.writeable)
        with self.assertRaises(ValueError):
            table.qp[0, 0] = 1.0
        codes = _random_codes(rng, 50)
        off = np.array([0, 20, 50], np.int64)
        ref = swkern.align(qp, codes, off, D, kernel=k)
        with mock.patch.object(np, "array_equal", side_effect=AssertionError("bit compare")):
            got = swkern.align(table.qp, codes, off, D, table=table, kernel=k)
            with self.assertRaisesRegex(AssertionError, "bit compare"):                 # another array: compared
                swkern.align(qp, codes, off, D, table=table, kernel=k)
        self.assertTrue(np.array_equal(_bits(ref.scores), _bits(got.scores)))
        self.assertTrue(np.array_equal(ref.path, got.path) and np.array_equal(ref.ends, got.ends))
        refuse = mock.Mock()                                    # a kernel whose buffer check refuses every table
        refuse.lib.fmsw_sim_table_floats.return_value = 1 << 40
        self.assertIs(table.require(table.qp, refuse), table)                           # checked: not again
        for copied in (copy.copy(table), pickle.loads(pickle.dumps(table))):            # a copy: checked again
            with self.assertRaisesRegex(ValueError, "at least"):
                copied.require(copied.qp, refuse)
        longer = swkern.query_prep(rng.standard_normal((80, 64)).astype(np.float16), k)
        other = swkern.query_table(qp, k).require(qp, k)
        other.qp = swkern.query_table(longer, k).qp                                     # qp replaced: checked again
        with self.assertRaisesRegex(ValueError, "at least"):
            swkern.align(other.qp, codes, off, D, table=other, kernel=k)
        table.tab = swkern.query_table(qp[:16].copy(), k).tab                          # replaced: checked again
        with self.assertRaisesRegex(ValueError, "at least"):
            swkern.align(table.qp, codes, off, D, table=table, kernel=k)

    def test_a_table_whose_buffer_does_not_fit_its_query_is_refused(self):
        """``fmsw_sim_fill`` takes no table length: a hand-made QueryTable with a short, misaligned or non-float32
        buffer is refused before the fill reads it."""
        rng = np.random.default_rng(9)
        k = swkern.load()
        big = swkern.query_prep(rng.standard_normal((200, 64)).astype(np.float16), k)
        small = swkern.query_prep(rng.standard_normal((16, 64)).astype(np.float16), k)
        good = swkern.query_table(big, k).tab
        codes = _random_codes(rng, 40)
        off = np.array([0, 40], np.int64)
        shifted = swkern.aligned_empty(good.size + 1)[1:]
        shifted[:] = good
        for tab, err, text in ((swkern.query_table(small, k).tab, ValueError, "at least 53248 floats"),
                               (shifted, ValueError, "64-byte"),
                               (good.astype(np.float64), TypeError, "float32")):
            bad = swkern.QueryTable(big.copy(), tab)
            for fn in (swkern.score_fwd_rev, swkern.align):
                with self.assertRaisesRegex(err, text):
                    fn(big, codes, off, D, table=bad, kernel=k)
        ok = swkern.score_fwd_rev(big, codes, off, D, table=swkern.QueryTable(big.copy(), good), kernel=k)
        ref = swkern.score_fwd_rev(big, codes, off, D, kernel=k)
        self.assertTrue(np.array_equal(_bits(ok.s_fwd), _bits(ref.s_fwd)))
