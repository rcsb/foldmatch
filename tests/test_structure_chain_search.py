"""P11 step 4: the chain path of the structural Stage 2 and ``fm-search query structure(s) --scoring structure``.

The scorer tests use the real esm-codes-s8 head on fake ESM3 rows (one fixed table per sequence,
tests/structure_fakes.py) and the parse of the test structures, and compare :func:`score_chains` with a per-pair
computation written from the research scorer (``single_allvsall/code/sw_score.py``). The CLI tests build a small
database with the same fake rows (the masked-mean fake aggregator), so every chain of the database is a Stage-1
candidate; one test runs ESM3 on CPU end to end.

P11 step 5 (A3, U1): every pair has a status (ok, skipped: too large for the kernel, error: failed under
``on_error="warn"``); a failure raises :class:`PairScoringError` (``on_error="raise"``) or scores the pair 0 with a
WARNING; a failed code-alignment chunk is aligned again one target per call; the scorers run with BLAS at one thread.
"""
import ctypes as C
import logging
import math
from contextlib import ExitStack
import pickle
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from huggingface_hub import constants as hf_constants
from typer.testing import CliRunner

from foldmatch.errors import InternalError, PairScoringError
from foldmatch.search import code_alignment, swkern
from foldmatch.search.scoring_system import BundleUnavailableError
from foldmatch.structural import native
from foldmatch.structural import system as S
from foldmatch.structural import chain as chain_module
from foldmatch.structural.chain import (ChainQuery, ChainSide, ChainTarget, align_chains, query_encodings,
                                        query_from_rows, score_chains)
from foldmatch.structural.records import ChainRecord, chain_geometry, pack, unpack
from foldmatch.structural.search import StructureHit, rerank_chains
from foldmatch.structural.tmscore import tm_score_bounded
from structure_fakes import chain_build_patches, fake_rows, query_patches

_PDB = Path(__file__).parent / "resources" / "pdb"
SYSTEM = S.get(S.DEFAULT_STRUCTURE_CODES)
FIELDS = ["query", "target", "embscore", "tm", "qtm", "ttm", "n_aligned", "status"]


def _bundle_files():
    try:
        return S.get_bundle(SYSTEM)
    except BundleUnavailableError as e:
        if hf_constants.HF_HUB_OFFLINE:
            raise unittest.SkipTest(f"offline and the esm-codes-s8 bundle is not cached: {e}")
        raise


def _parsed_chains():
    """[(id, ProteinChain, ChainGeometry)] of the test structures, as the build parses them."""
    from foldmatch.utils.esm.chain_parser import parse_chain
    from foldmatch.utils.structure_parser import get_structure_from_src, protein_chain_iter
    out = []
    for path in sorted(_PDB.glob("*.cif")):
        for atom_ch in protein_chain_iter(get_structure_from_src(str(path), "mmcif"), 10):
            name = str(atom_ch.chain_id[0])
            pc, _ = parse_chain(atom_ch)
            out.append((f"{path.stem}.{name}", pc, chain_geometry(pc, name)))
    return out


def _research_pair(query: ChainQuery, target: ChainTarget, lib):
    """One pair as sw_score.py's one_query scores it: (qtm, ttm, n_pairs, sw), NaN for a skipped pair. In
    score_chains' regime (BLAS at one thread); the S6 table sum uses no BLAS, so any thread count gives these bits."""
    kern = swkern.load()
    qp = swkern.query_prep(query.q16, kern)
    with code_alignment._in_process_regime():
        r = swkern.align(qp, target.codes, np.array([0]), SYSTEM.setting_chain.params(),
                         lengths=np.array([len(target.codes)]), kernel=kern)
    if r.skipped[0]:
        return math.nan, math.nan, 0, math.nan
    path = np.asarray(r.path_of(0)).reshape(-1, 2)
    pr = path[(path[:, 0] >= 0) & (path[:, 1] >= 0)]
    if not len(pr):
        return 0.0, 0.0, 0, float(r.scores[0])
    qi, ti = query.side.row_ca[pr[:, 0]], target.side.row_ca[pr[:, 1]]
    m = (qi >= 0) & (ti >= 0)
    n = int(m.sum())
    if n < 3:
        return 0.0, 0.0, n, float(r.scores[0])
    X = np.ascontiguousarray(query.side.ca[qi[m]], np.float64)
    Y = np.ascontiguousarray(target.side.ca[ti[m]], np.float64)
    su, st, out, mask = np.zeros((1, 9)), np.zeros((1, 3)), native.TmOut(), np.ones(n, np.uint8)
    dp = C.POINTER(C.c_double)
    rc = lib.e1b_tm_score(X.ctypes.data_as(dp), Y.ctypes.data_as(dp), n, query.side.n_ca, target.side.n_ca,
                          su.ctypes.data_as(dp), st.ctypes.data_as(dp), 0, 20, 0, 0, 1, C.byref(out),
                          mask.ctypes.data_as(C.POINTER(C.c_ubyte)))
    assert rc == 0
    return out.tm[0], out.tm[1], n, float(r.scores[0])


class TmScoreTest(unittest.TestCase):

    def test_a_rigid_copy_scores_one_and_gives_its_transform(self):
        rng = np.random.default_rng(0)
        X = np.cumsum(rng.integers(-3, 4, size=(60, 3)), axis=0).astype(np.float64)
        theta = 0.7
        R = np.array([[math.cos(theta), -math.sin(theta), 0], [math.sin(theta), math.cos(theta), 0], [0, 0, 1]])
        t = np.array([5.0, -2.0, 1.0])
        res = tm_score_bounded(X, X @ R.T + t, 60, 60)
        self.assertAlmostEqual(res.qtm, 1.0, places=9)
        self.assertAlmostEqual(res.ttm, 1.0, places=9)
        self.assertEqual(res.n_within_d8, 60)
        R_got, t_got = res.transform_q
        np.testing.assert_allclose(R_got, R, atol=1e-9)
        np.testing.assert_allclose(t_got, t, atol=1e-9)
        # normalised by the full lengths
        half = tm_score_bounded(X, X @ R.T + t, 60, 120)
        self.assertAlmostEqual(half.ttm, 0.5, delta=0.05)

    def test_refusals(self):
        X = np.zeros((4, 3))
        with self.assertRaises(ValueError):
            tm_score_bounded(X, np.zeros((3, 3)), 4, 4)
        with self.assertRaises(ValueError):
            tm_score_bounded(X, X, 0, 4)
        bad = X.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            tm_score_bounded(bad, X, 4, 4)


class ChainPathTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.head = S.load_head(SYSTEM, files=_bundle_files())
        cls.lib = native.load()
        cls.queries, cls.targets = [], []
        for cid, pc, geo in _parsed_chains():
            rows = fake_rows(pc.sequence)
            cls.queries.append(query_from_rows(cid, rows, geo, cls.head))
            rec = unpack(pack(cls.head.encode_target(rows[1:-1]).numpy(), geo, pc.sequence), SYSTEM.code_bytes)
            cls.targets.append(ChainTarget.from_records(cid, [rec]))

    def test_scores_equal_the_research_per_pair_computation(self):
        for q in self.queries:
            got = score_chains(q, self.targets, SYSTEM)
            chunked = score_chains(q, self.targets, SYSTEM, chunk=1)
            for k, t in enumerate(self.targets):
                with self.subTest(query=q.id, target=t.id):
                    qtm, ttm, n, sw = _research_pair(q, t, self.lib)
                    self.assertEqual(got.qtm[k], qtm)
                    self.assertEqual(got.ttm[k], ttm)
                    self.assertEqual(got.n_aligned[k], n)
                    self.assertEqual(got.sw_score[k], np.float32(sw))
                    self.assertEqual(chunked.qtm[k], qtm)
                    self.assertEqual(chunked.ttm[k], ttm)

    def test_align_chains_gives_the_scores_pairs_and_superposition(self):
        q, t = self.queries[0], self.targets[0]
        a = align_chains(q, t, SYSTEM)
        s = score_chains(q, [t], SYSTEM)
        self.assertEqual((a.qtm, a.ttm, a.n_aligned), (s.qtm[0], s.ttm[0], s.n_aligned[0]))
        self.assertEqual(len(a.query_rows), a.n_aligned)
        self.assertEqual(a.query_keys, tuple(q.side.keys[i] for i in a.query_rows))
        self.assertEqual(a.target_keys, tuple(t.side.keys[i] for i in a.target_rows))
        X = q.side.ca[q.side.row_ca[a.query_rows]]
        Y = t.side.ca[t.side.row_ca[a.target_rows]]
        again = tm_score_bounded(X, Y, q.side.n_ca, t.side.n_ca)
        self.assertEqual((again.qtm, again.ttm), (a.qtm, a.ttm))
        self.assertEqual(a.transform is None, again.n_within_d8 == 0)
        if a.transform is not None:
            want = again.transform_q if a.qtm >= a.ttm else again.transform_t
            np.testing.assert_array_equal(a.transform[0], want[0])
            np.testing.assert_array_equal(a.transform[1], want[1])

    def test_skipped_pairs_have_no_score(self):
        real = swkern.align
        with patch("foldmatch.search.swkern.align", lambda *a, **k: real(*a, **{**k, "max_pair_cells": 1})):
            s = score_chains(self.queries[0], self.targets[:2], SYSTEM)
        self.assertTrue(s.skipped.all())
        self.assertTrue(np.isnan(s.tm).all())
        self.assertTrue(np.isnan(s.sw_score).all())

    def test_a_side_of_several_records_shifts_their_ca_rows(self):
        def rec(name, row_ca, n_ca):
            n = len(row_ca)
            return ChainRecord(name=name, codes=np.zeros((n, 8), np.uint8), row_ca=np.array(row_ca, np.int32),
                               ca=np.arange(3 * n_ca, dtype=np.float32).reshape(n_ca, 3),
                               res_id=np.arange(1, n + 1, dtype=np.int32), ins_code=" " * n, sequence="A" * n)
        side = ChainSide.from_records([rec("A", [0, -1, 1], 2), rec("B", [0, 1], 2)])
        np.testing.assert_array_equal(side.row_ca, [0, -1, 1, 2, 3])
        self.assertEqual(side.n_ca, 4)
        keys = (("A", 1, ""), ("A", 2, ""), ("A", 3, ""), ("B", 1, ""), ("B", 2, ""))
        self.assertEqual(pickle.loads(pickle.dumps(side)).keys, keys)      # before and after they are first read
        self.assertEqual(side.keys, keys)
        self.assertIs(side.keys, side.keys)
        self.assertEqual(pickle.loads(pickle.dumps(side)).keys, keys)


class _BlasSpy:
    """``code_alignment._limit_blas_threads`` stand-in: a BLAS of 8 threads that the limiter sets to 1 until its
    restore (threadpoolctl cannot see macOS's Accelerate, so the real pools cannot show it everywhere)."""

    def __init__(self):
        self.threads = 8
        self.seen = []

    def limit(self):
        spy = self
        spy.threads = 1

        class _Limiter:
            def restore_original_limits(self):
                spy.threads = 8
        return _Limiter()

    def patches(self):
        return [patch.object(code_alignment, "_limit_blas_threads", side_effect=self.limit)]


def _entered(patches):
    stack = ExitStack()
    for p in patches:
        stack.enter_context(p)
    return stack


def _per_pair(pred):
    """Patch: the pairs whose target side satisfies ``pred`` are left by the native chunk stage
    (``chain._score_pairs``) to the per-pair code (``chain._score``), as a pair the native stage cannot score is."""
    real = chain_module._score_pairs

    def score_pairs(query, sides, r, library):
        qtm, ttm, n, code = real(query, sides, r, library)
        code[[k for k, side in enumerate(sides) if pred(side)]] = 1
        return qtm, ttm, n, code
    return patch.object(chain_module, "_score_pairs", score_pairs)


class RerankTest(unittest.TestCase):

    def _rerank(self, hits, **kwargs):
        def from_records(i, records):
            if records == "bad":
                raise ValueError(f"{i}: 3 code rows for 4 residues")
            return i
        records = kwargs.pop("records", {})
        store = Mock()
        store.get.side_effect = lambda ids: {i: records.get(i, "rec") for i in ids}
        statuses = {"skipped": "skipped", "error": "error"}

        def score(q, targets, system, **kw):
            by = {h.target: h for h in hits}
            rows = [by[t] for t in targets]
            return Mock(qtm=np.array([h.qtm for h in rows]), ttm=np.array([h.ttm for h in rows]),
                        n_aligned=np.array([h.n_aligned for h in rows]),
                        status=np.array([statuses.get(h.status, "ok") for h in rows]),
                        reason=tuple(h.reason for h in rows))
        with patch("foldmatch.structural.search.ChainTarget") as ct, \
                patch("foldmatch.structural.search.score_chains", side_effect=score) as sc:
            ct.from_records.side_effect = from_records
            results = {"q": ([h.target for h in hits], [h.embscore for h in hits])}
            out = rerank_chains({"q": None}, results, store, SYSTEM, **kwargs)
        return out, sc, store

    def test_order_filter_and_output_rows(self):
        from foldmatch.search.output import write_structure_results
        hits = [StructureHit("b", 0.9, 0.5, 0.6, 50), StructureHit("a", 0.7, math.nan, math.nan, 0, "skipped"),
                StructureHit("c", 0.95, 0.6, 0.5, 40), StructureHit("d", 0.8, 0.2, 0.1, 10),
                StructureHit("e", 0.99, 0.0, 0.0, 0, "error", "RuntimeError: boom")]
        ranked, sc, store = self._rerank(hits, on_error="warn")
        filtered, _, _ = self._rerank(hits, min_tm=0.55)
        zero, _, _ = self._rerank(hits, min_tm=0.0)
        store.get.assert_called_once_with(["b", "a", "c", "d", "e"])        # one store read per query
        self.assertEqual(sc.call_args.kwargs["on_error"], "warn")
        self.assertEqual(sc.call_args.kwargs["num_workers"], 1)
        self.assertEqual(self._rerank(hits, num_workers=3)[1].call_args.kwargs["num_workers"], 3)
        # tm desc (c and b tie at 0.6: embscore desc), then d, the error row at tm 0, the skipped pair last
        self.assertEqual([h.target for h in ranked["q"]], ["c", "b", "d", "e", "a"])
        self.assertEqual([h.status for h in ranked["q"]], ["ok", "ok", "ok", "error", "skipped"])
        self.assertEqual(ranked["q"][3].reason, "RuntimeError: boom")
        self.assertEqual([h.target for h in filtered["q"]], ["c", "b"])
        self.assertEqual([h.target for h in zero["q"]], ["c", "b", "d", "e"])  # min_tm 0 keeps the error row
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hits.tsv"
            write_structure_results(ranked, str(out), "tsv")
            lines = out.read_text().splitlines()
        self.assertEqual(lines[0].split("\t"), FIELDS)
        self.assertEqual(lines[1].split("\t"), ["q", "c", "0.950000", "0.6000", "0.6000", "0.5000", "40", "ok"])
        self.assertEqual(lines[4].split("\t"), ["q", "e", "0.990000", "0.0000", "0.0000", "0.0000", "0", "error"])
        self.assertEqual(lines[5].split("\t"), ["q", "a", "0.700000", "", "", "", "", "skipped"])

    def test_summaries_are_counted_before_min_tm(self):
        hits = [StructureHit(f"t{k}", 0.5, 0.0, 0.0, 0, "error", "E: x") for k in range(12)]
        hits.append(StructureHit("s", 0.5, math.nan, math.nan, 0, "skipped"))
        with self.assertLogs("foldmatch.structural.search", logging.WARNING) as logs:
            out, _, _ = self._rerank(hits, on_error="warn", min_tm=0.5)
        self.assertEqual(out["q"], [])
        text = "\n".join(logs.output)
        self.assertIn("12 of 13 pair(s) failed and were scored 0 (status error): "
                      + ", ".join(f"q / t{k}" for k in range(10)) + ", ...", text)
        self.assertIn("1 pair(s) were too large for the code alignment kernel and have no structural score (empty "
                      "tm, qtm, ttm and n_aligned; dropped by min_tm)", text)      # min_tm drops the skipped rows
        hits = [StructureHit("b", 0.9, 0.5, 0.6, 50), StructureHit("s", 0.5, math.nan, math.nan, 0, "skipped")]
        with self.assertLogs("foldmatch.structural.search", logging.WARNING) as logs:
            out, _, _ = self._rerank(hits)
        self.assertEqual([h.target for h in out["q"]], ["b", "s"])
        self.assertIn("(empty tm, qtm, ttm and n_aligned; listed after the scored hits)", "\n".join(logs.output))

    def test_a_target_record_failure(self):
        hits = [StructureHit("b", 0.9, 0.5, 0.6, 50), StructureHit("x", 0.8, 0.0, 0.0, 0)]
        with self.assertLogs("foldmatch.structural", logging.WARNING) as logs:
            out, sc, _ = self._rerank(hits, on_error="warn", records={"x": "bad"})
        self.assertEqual(sc.call_args.args[1], ["b"])                     # x is never scored
        x = next(h for h in out["q"] if h.target == "x")
        self.assertEqual((x.status, x.qtm, x.ttm, x.n_aligned), ("error", 0.0, 0.0, 0))
        self.assertEqual(x.reason, "ValueError: x: 3 code rows for 4 residues")
        self.assertIn("pair q / x failed in target record: ValueError", "\n".join(logs.output))
        with self.assertRaises(PairScoringError) as cm:
            self._rerank(hits, records={"x": "bad"})
        self.assertNotIsInstance(cm.exception, ValueError)
        self.assertEqual((cm.exception.query, cm.exception.target, cm.exception.stage), ("q", "x", "target record"))
        self.assertIsInstance(cm.exception.__cause__, ValueError)

    def test_a_store_fault_is_not_a_pair_failure(self):
        store = Mock()
        store.get.side_effect = KeyError("x")
        with self.assertRaises(KeyError):
            rerank_chains({"q": None}, {"q": (["x"], [0.5])}, store, SYSTEM, on_error="warn")
        store.get.side_effect = lambda ids: {}                # a store that leaves out an id: not a pair's
        with self.assertRaises(KeyError):
            rerank_chains({"q": None}, {"q": (["x"], [0.5])}, store, SYSTEM, on_error="warn")

    def test_on_error_is_checked(self):
        with self.assertRaisesRegex(ValueError, "on_error"):
            rerank_chains({}, {}, Mock(), SYSTEM, on_error="ignore")


class ChainFailureTest(unittest.TestCase):
    """A3 on the chain scorers: statuses, raise and warn, chunk isolation, the BLAS scope."""

    @classmethod
    def setUpClass(cls):
        cls.head = S.load_head(SYSTEM, files=_bundle_files())
        cls.queries, cls.targets = [], []
        for cid, pc, geo in _parsed_chains():
            rows = fake_rows(pc.sequence)
            cls.queries.append(query_from_rows(cid, rows, geo, cls.head))
            rec = unpack(pack(cls.head.encode_target(rows[1:-1]).numpy(), geo, pc.sequence), SYSTEM.code_bytes)
            cls.targets.append(ChainTarget.from_records(cid, [rec]))
        cls.query, cls.three = cls.queries[0], cls.targets[:3]

    def _failing_align(self, bad: int):
        """``swkern.align`` failing on any call that includes target ``bad`` of :attr:`three`."""
        real = swkern.align
        starts = np.cumsum([0] + [len(t.codes) for t in self.three])[:-1]

        def align(qp, codes, st, params, **kw):
            if starts[bad] in np.asarray(st).tolist():
                raise RuntimeError("kernel failure")
            return real(qp, codes, st, params, **kw)
        return patch("foldmatch.search.swkern.align", side_effect=align)

    def test_statuses(self):
        s = score_chains(self.query, self.three, SYSTEM)
        self.assertEqual(s.status.tolist(), ["ok"] * 3)
        self.assertEqual(s.reason, ("", "", ""))
        self.assertFalse(s.skipped.any())
        real = swkern.align
        with patch("foldmatch.search.swkern.align", lambda *a, **k: real(*a, **{**k, "max_pair_cells": 1})):
            s = score_chains(self.query, self.three, SYSTEM)
            a = align_chains(self.query, self.three[0], SYSTEM)
        self.assertEqual(s.status.tolist(), ["skipped"] * 3)
        self.assertTrue(s.skipped.all())
        self.assertTrue(all(s.reason))
        self.assertEqual((a.status, a.skipped), ("skipped", True))
        self.assertTrue(math.isnan(a.tm))

    def test_chunk_isolation(self):
        want = score_chains(self.query, self.three, SYSTEM)
        for chunk in (3, 2):
            with self.subTest(chunk=chunk), self._failing_align(1), self.assertLogs("foldmatch.structural",
                                                                                     logging.WARNING) as logs:
                got = score_chains(self.query, self.three, SYSTEM, chunk=chunk, on_error="warn")
            self.assertEqual(got.status.tolist(), ["ok", "error", "ok"])
            for k in (0, 2):                                          # the other rows: bit for bit
                for field in ("qtm", "ttm", "n_aligned", "sw_score"):
                    self.assertEqual(getattr(got, field)[k].tobytes(), getattr(want, field)[k].tobytes(), field)
            self.assertEqual((got.qtm[1], got.ttm[1], got.n_aligned[1]), (0.0, 0.0, 0))
            self.assertTrue(np.isnan(got.sw_score[1]))
            self.assertEqual(got.reason[1], "RuntimeError: kernel failure")
            q, t = self.query.id, self.three[1].id
            qc, tc = q.split(".")[-1], t.split(".")[-1]
            self.assertEqual(len(logs.output), 1)
            self.assertIn(f"pair {q} / {t} failed in code alignment (chains {qc} vs {tc}): RuntimeError: kernel "
                          f"failure; scored 0 (status error)", logs.output[0])

    def test_a_chunk_failure_no_pair_explains_is_logged(self):
        """A chunked call that fails while every target aligns alone: rows as unchunked, one WARNING, any mode."""
        want = score_chains(self.query, self.three, SYSTEM)
        real = swkern.align

        def align(qp, codes, st, params, **kw):
            if len(np.asarray(st)) > 1:
                raise MemoryError("batch too big")
            return real(qp, codes, st, params, **kw)
        for mode in ("raise", "warn"):
            with self.subTest(on_error=mode), patch("foldmatch.search.swkern.align", side_effect=align), \
                    self.assertLogs("foldmatch.structural", logging.WARNING) as logs:
                got = score_chains(self.query, self.three, SYSTEM, on_error=mode)
            self.assertEqual(got.status.tolist(), ["ok"] * 3)
            for field in ("qtm", "ttm", "n_aligned", "sw_score"):
                self.assertEqual(getattr(got, field).tobytes(), getattr(want, field).tobytes(), field)
            self.assertEqual(len(logs.output), 1)
            self.assertIn(f"code alignment of 3 target(s) of query {self.query.id} failed as one call (MemoryError: "
                          f"batch too big); each aligned alone", logs.output[0])

    def test_the_s6_table_is_built_once_per_query(self):
        """One ``query_table`` per score_chains / align_chains call, passed to every ``align`` call (a failed chunk's
        single-target retries included) with the table's own ``qp``: a lost ``table=`` would build one per call, and
        another qp array would be compared bit for bit per call; the same bits, slower."""
        real_align, real_table = swkern.align, swkern.query_table
        bad = int(np.cumsum([0] + [len(t.codes) for t in self.three])[1])
        built, used, qps = [], [], []

        def table(*a, **kw):
            built.append(real_table(*a, **kw))
            return built[-1]

        def align(qp, codes, st, params, **kw):
            used.append(kw.get("table"))
            qps.append(qp)
            if bad in np.asarray(st).tolist():
                raise RuntimeError("kernel failure")
            return real_align(qp, codes, st, params, **kw)
        with patch("foldmatch.search.swkern.query_table", side_effect=table), \
                patch("foldmatch.search.swkern.align", side_effect=align), \
                self.assertLogs("foldmatch.structural", logging.WARNING):
            got = score_chains(self.query, self.three, SYSTEM, chunk=2, on_error="warn")
        self.assertEqual(got.status.tolist(), ["ok", "error", "ok"])
        self.assertEqual(len(built), 1)
        self.assertEqual(len(used), 4)                           # chunk [0, 1] fails, 0 and 1 alone, chunk [2]
        self.assertTrue(all(t is built[0] for t in used))
        self.assertTrue(all(q is built[0].qp for q in qps))
        built.clear()
        used.clear()
        qps.clear()
        with patch("foldmatch.search.swkern.query_table", side_effect=table), \
                patch("foldmatch.search.swkern.align", side_effect=lambda *a, **kw: used.append(kw.get("table"))
                      or qps.append(a[0]) or real_align(*a, **kw)):
            align_chains(self.query, self.three[0], SYSTEM)
        self.assertEqual(len(built), 1)
        self.assertEqual(len(used), 1)
        self.assertIs(used[0], built[0])
        self.assertIs(qps[0], built[0].qp)

    def test_raise_is_an_internal_error_not_a_refusal(self):
        with self._failing_align(2), self.assertRaises(PairScoringError) as cm:
            score_chains(self.query, self.three, SYSTEM)
        e = cm.exception
        self.assertIsInstance(e, InternalError)
        self.assertNotIsInstance(e, ValueError)
        self.assertEqual((e.query, e.target, e.stage), (self.query.id, self.three[2].id, "code alignment"))
        self.assertIsInstance(e.__cause__, RuntimeError)

    def test_a_tm_score_failure(self):
        real = chain_module._score
        bad = self.three[0].side

        def score(query, target, path, library):
            if target is bad:
                raise FloatingPointError("bad pair")
            return real(query, target, path, library)
        with _per_pair(lambda side: side is bad), patch.object(chain_module, "_score", side_effect=score):
            with self.assertRaises(PairScoringError) as cm:
                score_chains(self.query, self.three, SYSTEM)
            self.assertEqual(cm.exception.stage, "TM-score")
            with self.assertLogs("foldmatch.structural", logging.WARNING) as logs:
                s = score_chains(self.query, self.three, SYSTEM, on_error="warn")
                a = align_chains(self.query, self.three[0], SYSTEM, on_error="warn")
        self.assertEqual(s.status.tolist(), ["error", "ok", "ok"])
        self.assertEqual(s.reason[0], "FloatingPointError: bad pair")
        self.assertEqual((a.status, a.tm, a.n_aligned, a.transform, len(a.path)), ("error", 0.0, 0, None, 0))
        self.assertTrue(all("in TM-score" in line for line in logs.output))

    def test_threads_give_the_same_bits(self):
        """Any number of threads: every output of the serial call, skipped and failed pairs included, the pairs the
        native stage leaves to the per-pair code too."""
        targets = [self.targets[i % len(self.targets)] for i in range(40)]
        want = score_chains(self.query, targets, SYSTEM)
        starts = np.cumsum([0] + [len(t.codes) for t in targets])[:-1].tolist()
        real = swkern.align

        def align(qp, codes, st, params, **kw):
            st = np.asarray(st).tolist()
            if starts[7] in st:
                raise RuntimeError("kernel failure")
            return real(qp, codes, np.array(st), params, **(
                {**kw, "max_pair_cells": 1} if st == [starts[9]] else kw))
        side = targets[3].side
        for workers in (2, 8, 100, None):
            with self.subTest(workers=workers), patch.object(code_alignment, "TASK_CELLS_FLOOR", 1):
                seen = []
                real_pairs = chain_module._score_pairs

                def score_pairs(*args):
                    seen.append(threading.current_thread().name)
                    return real_pairs(*args)
                with patch.object(chain_module, "_score_pairs", score_pairs):
                    got = score_chains(self.query, targets, SYSTEM, num_workers=workers)
                if workers is not None:
                    self.assertGreaterEqual(len(seen), min(workers, len(targets)))
                    self.assertTrue(all(name.startswith("foldmatch-chain") for name in seen))
                self._assert_equal(got, want)
                self.assertFalse([t for t in threading.enumerate() if t.name.startswith("foldmatch-chain")])
                with _per_pair(lambda s: s is side):
                    self._assert_equal(score_chains(self.query, targets, SYSTEM, num_workers=workers), want)
        out = {}
        for workers in (1, 8):
            with patch.object(code_alignment, "TASK_CELLS_FLOOR", 1), \
                    patch("foldmatch.search.swkern.align", side_effect=align), \
                    self.assertLogs("foldmatch.structural", logging.WARNING) as logs:
                out[workers] = score_chains(self.query, targets, SYSTEM, chunk=1, on_error="warn",
                                            num_workers=workers)
            self.assertEqual(len(logs.output), 1)
        self.assertEqual([out[1].status[k] for k in (7, 9)], ["error", "skipped"])
        self._assert_equal(out[8], out[1])

    def _assert_equal(self, got, want):
        for field in ("qtm", "ttm", "n_aligned", "sw_score"):
            self.assertEqual(getattr(got, field).tobytes(), getattr(want, field).tobytes(), field)
        self.assertEqual(got.status.tolist(), want.status.tolist())
        self.assertEqual(got.reason, want.reason)

    def test_threads_run_at_the_same_time(self):
        """Two slices inside the kernel call together (each waits for the other)."""
        both, real = threading.Barrier(2, timeout=30), swkern.align

        def align(*args, **kw):
            both.wait()
            return real(*args, **kw)
        with patch.object(code_alignment, "TASK_CELLS_FLOOR", 1), \
                patch("foldmatch.search.swkern.align", side_effect=align):
            s = score_chains(self.query, self.targets[:2], SYSTEM, num_workers=2)
        self.assertEqual(s.status.tolist(), ["ok", "ok"])

    def test_threads_raise_the_first_failing_pair(self):
        """Two pairs fail, the later one first: the error is the earlier pair's, as serially; an error that is no
        pair's and an interrupt propagate; no thread stays behind."""
        real, later_failed = swkern.align, threading.Event()
        starts = np.cumsum([0] + [len(t.codes) for t in self.three])[:-1].tolist()

        def align(qp, codes, st, params, **kw):
            if starts[2] in np.asarray(st).tolist():
                later_failed.set()
                raise RuntimeError("later")
            if starts[1] in np.asarray(st).tolist():
                self.assertTrue(later_failed.wait(30))
                raise RuntimeError("earlier")
            return real(qp, codes, st, params, **kw)
        with patch.object(code_alignment, "TASK_CELLS_FLOOR", 1):
            with patch("foldmatch.search.swkern.align", side_effect=align), \
                    self.assertRaises(PairScoringError) as cm:
                score_chains(self.query, self.three, SYSTEM, num_workers=3)
            self.assertEqual((cm.exception.target, str(cm.exception.__cause__)), (self.three[1].id, "earlier"))
            for error in (native.FmstructError("status 3"), KeyboardInterrupt(), SystemExit(2)):
                with self.subTest(error=error), patch.object(chain_module, "_score_pairs", side_effect=error), \
                        self.assertRaises(type(error)):
                    score_chains(self.query, self.three, SYSTEM, on_error="warn", num_workers=3)
        self.assertFalse([t for t in threading.enumerate() if t.name.startswith("foldmatch-chain")])
        self.assertEqual(code_alignment._REGIME_USERS, 0)

    def test_an_error_drops_the_waiting_slices(self):
        """Slice 1 fails while slice 0 runs: slice 0 ends, slice 2 (its thread's next) may have started, no other."""
        for error in (RuntimeError("no pair's"), KeyboardInterrupt()):
            with self.subTest(error=error):
                failed, ran = threading.Event(), []

                def fn(c0, c1):
                    ran.append(c0)
                    if c0 == 1:
                        failed.set()
                        raise error
                    failed.wait(30)
                    threading.Event().wait(0.2)               # the calling thread takes the error meanwhile
                with self.assertRaises(type(error)):
                    chain_module._on_threads(fn, [(k, k + 1) for k in range(60)], 2)
                self.assertLessEqual(set(ran), {0, 1, 2})
                self.assertFalse([t for t in threading.enumerate() if t.name.startswith("foldmatch-chain")])

    def test_an_interrupt_is_raised_before_a_failure(self):
        interrupted = threading.Event()

        def fn(c0, c1):
            if c0 == 1:
                interrupted.set()
                raise KeyboardInterrupt
            interrupted.wait(30)
            raise RuntimeError("no pair's")
        with self.assertRaises(KeyboardInterrupt):
            chain_module._on_threads(fn, [(0, 1), (1, 2)], 2)

    def test_keys_read_by_two_threads_first(self):
        """A second thread reads the keys, and makes them, just after the first has seen that they are not made."""
        keys, other = (("A", 1, ""),), []

        class Side(ChainSide):
            @property
            def _keys(self):
                value = self.value
                if not other:
                    other.append(None)
                    thread = threading.Thread(target=lambda: other.append(self.keys))
                    thread.start()
                    thread.join()
                return value

            @_keys.setter
            def _keys(self, value):
                self.value = value
        side = Side(np.zeros(1, np.int64), np.zeros((1, 3)), lambda: keys)
        self.assertEqual((side.keys, other[1]), (keys, keys))

    def test_the_number_of_threads(self):
        with patch.object(code_alignment, "_physical_cpus", return_value=64):
            self.assertEqual([chain_module.worker_threads(n) for n in (None, 0, 1, 2, 64)], [8, 1, 1, 2, 64])
        with patch.object(code_alignment, "_physical_cpus", return_value=4):
            self.assertEqual(chain_module.worker_threads(None), 4)
        for bad in (-1, True, 2.0, "2"):
            with self.subTest(num_workers=bad):
                with self.assertRaisesRegex(ValueError, "num_workers"):
                    score_chains(self.query, self.three, SYSTEM, num_workers=bad)
                store = Mock()
                with self.assertRaisesRegex(ValueError, "num_workers"):
                    rerank_chains({"q": None}, {"q": (["x"], [0.5])}, store, SYSTEM, num_workers=bad)
                store.get.assert_not_called()

    def test_keyboard_interrupt_propagates(self):
        with patch.object(chain_module, "_score_pairs", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                score_chains(self.query, self.three, SYSTEM, on_error="warn")
        with _per_pair(lambda side: True), patch.object(chain_module, "_score", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                score_chains(self.query, self.three, SYSTEM, on_error="warn")

    def test_non_finite_query_encodings_are_an_internal_error(self):
        q16 = self.query.q16.copy()
        q16[0, 0] = np.nan
        bad = ChainQuery(self.query.id, q16, self.query.side)
        with self.assertRaises(InternalError) as cm:
            score_chains(bad, self.three, SYSTEM, on_error="warn")
        self.assertNotIsInstance(cm.exception, ValueError)

    def test_on_error_values(self):
        for value in ("ignore", None, 1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "on_error"):
                score_chains(self.query, self.three, SYSTEM, on_error=value)
        from foldmatch.types.api_types import OnPairError
        s = score_chains(self.query, self.three, SYSTEM, on_error=OnPairError.warn)
        self.assertEqual(s.status.tolist(), ["ok"] * 3)

    def test_blas_one_thread_inside_the_scorers_and_restored(self):
        spy = _BlasSpy()
        real, real_pairs = chain_module._score, chain_module._score_pairs

        def score(*args):
            spy.seen.append(spy.threads)
            return real(*args)

        def score_pairs(*args):
            spy.seen.append(spy.threads)
            return real_pairs(*args)
        with _entered(spy.patches()), patch.object(chain_module, "_score", side_effect=score), \
                patch.object(chain_module, "_score_pairs", side_effect=score_pairs):
            score_chains(self.query, self.three, SYSTEM)
            align_chains(self.query, self.three[0], SYSTEM)
            self.assertEqual(spy.threads, 8)
            store = Mock()
            store.get.side_effect = lambda ids: {i: None for i in ids}
            with patch("foldmatch.structural.search.ChainTarget") as ct:
                ct.from_records.side_effect = lambda i, r: next(t for t in self.three if t.id == i)
                rerank_chains({"q": self.query}, {"q": ([t.id for t in self.three], [0.1] * 3)}, store, SYSTEM)
        self.assertEqual(spy.seen, [1] * 3)          # score_chains' chunk, align_chains' pair, rerank's chunk
        self.assertEqual(spy.threads, 8)
        self.assertEqual(code_alignment._REGIME_USERS, 0)

    def test_query_encodings(self):
        pc, geo = next((pc, geo) for cid, pc, geo in _parsed_chains())
        rows = fake_rows(pc.sequence)
        q16 = query_encodings(rows, self.head)
        self.assertEqual((q16.dtype, q16.shape, q16.flags.c_contiguous), (np.float16, (len(geo), 64), True))
        np.testing.assert_array_equal(q16, query_from_rows("x", rows, geo, self.head).q16)


def _fake_models():
    """Patches making chain build and query runs use the fake ESM3 rows and the masked-mean fake aggregator."""
    return chain_build_patches() + query_patches()


def _app():
    from foldmatch.cli.search import app
    return app


def _read(path):
    return [line.split("\t") for line in Path(path).read_text().splitlines()]


class CliTest(unittest.TestCase):
    """A database of the test structures' chains built with fake rows; the structural search on it."""

    @classmethod
    def setUpClass(cls):
        cls.head = S.load_head(SYSTEM, files=_bundle_files())
        cls.tmp = Path(tempfile.mkdtemp())
        cls.db = str(cls.tmp / "db")
        cls.patches = _fake_models()
        for p in cls.patches:
            p.start()
        from foldmatch.cli.search import build_database_from_structures
        from foldmatch.types.api_types import Accelerator, Granularity, StructureFormat
        build_database_from_structures(structure_folder=_PDB, output_db=cls.db, tmp_embedding_folder=cls.tmp,
                                       structure_format=StructureFormat.mmcif, granularity=Granularity.chain,
                                       file_extension=".cif", min_res=10, accelerator=Accelerator.cpu,
                                       structure_store=True, cleanup_embeddings=True)
        cls.chains = {cid: (pc, geo) for cid, pc, geo in _parsed_chains()}

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _query(self, command, *args):
        out = self.tmp / f"hits-{command}-{len(list(self.tmp.glob('hits-*')))}.tsv"
        where = (["--query-structure", str(_PDB / "1acb.cif")] if command == "structure"
                 else ["--structure-folder", str(_PDB)])
        r = CliRunner().invoke(_app(), ["query", command, "--db-path", self.db, *where, "--output-file", str(out),
                                        "--accelerator", "cpu", "--format-mode", "tsv", *args])
        return r, out

    def _direct(self, qid):
        """The chain path's scores of query ``qid`` against every database chain, from the records directly."""
        from foldmatch.structural.store import StructureStore
        pc, geo = self.chains[qid]
        q = query_from_rows(qid, fake_rows(pc.sequence), geo, self.head)
        ids = sorted(self.chains)
        with StructureStore.from_db_path(self.db) as store:
            targets = [ChainTarget.from_records(i, store.get([i])[i]) for i in ids]
        s = score_chains(q, targets, SYSTEM)
        return {i: (s.qtm[k], s.ttm[k], int(s.n_aligned[k])) for k, i in enumerate(ids)}

    def test_query_structure_scores_every_candidate_and_ranks_by_tm(self):
        r, out = self._query("structure", "--scoring", "structure")
        self.assertEqual(r.exit_code, 0, r.output)
        rows = _read(out)
        self.assertEqual(rows[0], FIELDS)
        body = rows[1:]
        by_query = {}
        for row in body:
            by_query.setdefault(row[0], []).append(row)
        self.assertEqual(sorted(by_query), ["1acb.A", "1acb.B"])
        for qid, qrows in by_query.items():
            self.assertEqual(sorted(r[1] for r in qrows), sorted(self.chains))     # every chain is a candidate
            tms = [float(r[3]) for r in qrows]
            self.assertEqual(tms, sorted(tms, reverse=True))
            want = self._direct(qid)
            for row in qrows:
                qtm, ttm, n = want[row[1]]
                self.assertEqual(row[3:], [f"{max(qtm, ttm):.4f}", f"{qtm:.4f}", f"{ttm:.4f}", str(n), "ok"])

    def test_align_workers_change_no_row(self):
        real, seen = chain_module.score_chains, []

        def score(*args, **kw):
            seen.append(kw["num_workers"])
            return real(*args, **kw)
        with patch.object(code_alignment, "TASK_CELLS_FLOOR", 1), \
                patch("foldmatch.structural.search.score_chains", side_effect=score):
            for command in ("structure", "structures"):
                out = {}
                for args in ((), ("--align-workers", "0"), ("--align-workers", "3")):
                    del seen[:]
                    r, path = self._query(command, "--scoring", "structure", *args)
                    self.assertEqual(r.exit_code, 0, r.output)
                    self.assertEqual(set(seen), {int(args[1]) or 1 if args else chain_module.worker_threads(None)})
                    out[args] = path.read_bytes()
                self.assertEqual(len(set(out.values())), 1, command)

    def test_chain_id_and_min_tm(self):
        want = self._direct("1acb.B")
        cut = float(np.median([max(q, t) for q, t, _ in want.values()]))       # fake rows: low TM-scores
        r, out = self._query("structure", "--scoring", "structure", "--chain-id", "B", "--min-tm", repr(cut))
        self.assertEqual(r.exit_code, 0, r.output)
        rows = _read(out)[1:]
        self.assertTrue(rows)
        self.assertEqual({row[0] for row in rows}, {"1acb.B"})
        self.assertEqual(sorted(row[1] for row in rows),
                         sorted(i for i, (q, t, _) in want.items() if max(q, t) >= cut))

    def test_query_structures_equals_one_query_per_file(self):
        r, out = self._query("structures", "--scoring", "structure", "--top-k", "3")
        self.assertEqual(r.exit_code, 0, r.output)
        rows = _read(out)[1:]
        self.assertEqual({row[0] for row in rows}, set(self.chains))
        self.assertTrue(all(sum(row[0] == q for row in rows) == min(3, len(self.chains)) for q in self.chains))
        r1, out1 = self._query("structure", "--scoring", "structure", "--top-k", "3")
        self.assertEqual(r1.exit_code, 0, r1.output)
        self.assertEqual([row for row in rows if row[0].startswith("1acb.")], _read(out1)[1:])
        # embedding scoring: Stage 1's rows, the threshold applied
        r2, out2 = self._query("structures", "--threshold", "-1")
        self.assertEqual(r2.exit_code, 0, r2.output)
        rows2 = _read(out2)
        self.assertEqual(rows2[0], ["query", "target", "embscore"])
        self.assertEqual(len(rows2) - 1, len(self.chains) ** 2)

    def test_refusals_before_esm3(self):
        with patch("foldmatch.foldmatch.get_residue_model", Mock(side_effect=AssertionError("ESM3 was loaded"))):
            for args, code, text in (
                    (["--scoring", "structure", "--threshold", "0.5"], 2, "--min-tm"),
                    (["--min-tm", "0.5"], 2, "--scoring"),
                    (["--scoring", "structure", "--min-tm", "1.5"], 2, "between 0 and 1"),
                    (["--scoring", "structure", "--top-k", "0"], 2, "at least 1"),
                    (["--align-workers", "2"], 2, "--align-workers applies to the structural Stage 2"),
                    (["--scoring", "structure", "--align-workers", "-1"], 2, "must be >= 0"),
                    (["--scoring", "structure", "--granularity", "assembly", "--align-workers", "2"], 2,
                     "needs --granularity chain")):
                with self.subTest(args=args):
                    r, _ = self._query("structure", *args)
                    self.assertEqual(r.exit_code, code, r.output)
                    self.assertIn(text, " ".join(r.output.replace("│", " ").split()))
            # a database without a structure store
            other = self.tmp / "nostore"
            other.mkdir(exist_ok=True)
            for suffix in (".index", ".metadata"):
                src = Path(self.db + suffix)
                if src.exists():
                    (other / f"db{suffix}").write_bytes(src.read_bytes())
            out = self.tmp / "nostore.tsv"
            r = CliRunner().invoke(_app(), ["query", "structure", "--db-path", str(other / "db"), "--query-structure",
                                            str(_PDB / "1acb.cif"), "--output-file", str(out), "--scoring",
                                            "structure", "--accelerator", "cpu"])
            self.assertEqual(r.exit_code, 1, r.output)
            self.assertIn("--structure-store", str(r.exception))
            self.assertFalse(out.exists())

    def test_native_kernels_refused_before_esm3(self):
        """A missing or stale native kernel (a pure-Python install) is refused before ESM3, with its message."""
        from foldmatch.structural import native
        with patch("foldmatch.foldmatch.get_residue_model", Mock(side_effect=AssertionError("ESM3 was loaded"))), \
                patch("foldmatch.structural.native.load", Mock(side_effect=native.FmstructError("rebuild it"))):
            for command in ("structure", "structures"):
                with self.subTest(command=command):
                    r, out = self._query(command, "--scoring", "structure")
                    self.assertEqual(r.exit_code, 1, r.output)
                    self.assertIn("native kernels", str(r.exception))
                    self.assertIn("rebuild it", str(r.exception))
                    self.assertFalse(out.exists())


def test_default_structure_extension_by_format(tmp_path):
    """--file-extension left out: .pdb, .cif or .bcif by --structure-format (binarycif looked for .pdb before)."""
    from foldmatch.cli.search import _query_structure_files
    from foldmatch.types.api_types import StructureFormat, default_structure_extension
    assert [default_structure_extension(f) for f in ("pdb", "mmcif", "binarycif")] == [".pdb", ".cif", ".bcif"]
    for name in ("a.bcif", "b.cif", "c.pdb"):
        (tmp_path / name).write_bytes(b"")
    for fmt, want in ((StructureFormat.bciff, "a.bcif"), (StructureFormat.mmcif, "b.cif"),
                      (StructureFormat.pdb, "c.pdb")):
        assert [p.name for p in _query_structure_files(tmp_path, fmt, None)] == [want]


class RealEsm3Test(unittest.TestCase):
    """ESM3 on CPU: build with --structure-store, then query structure --scoring structure."""

    def test_end_to_end(self):
        from foldmatch.cli.search import build_database_from_structures
        from foldmatch.types.api_types import Accelerator, Granularity, StructureFormat
        _bundle_files()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = str(tmp / "db")
            build_database_from_structures(structure_folder=_PDB, output_db=db, tmp_embedding_folder=tmp,
                                           structure_format=StructureFormat.mmcif, granularity=Granularity.chain,
                                           file_extension=".cif", min_res=10, accelerator=Accelerator.cpu,
                                           structure_store=True, cleanup_embeddings=True)
            out = tmp / "hits.tsv"
            r = CliRunner().invoke(_app(), ["query", "structure", "--db-path", db, "--query-structure",
                                            str(_PDB / "2uzi.cif"), "--output-file", str(out), "--scoring",
                                            "structure", "--accelerator", "cpu"])
            self.assertEqual(r.exit_code, 0, r.output)
            rows = _read(out)
        queries = sorted({row[0] for row in rows})
        self.assertTrue(queries)
        for qid in queries:
            qrows = [row for row in rows if row[0] == qid]
            with self.subTest(query=qid):
                self.assertEqual(qrows[0][1], qid)
                self.assertGreater(float(qrows[0][3]), 0.95)


if __name__ == "__main__":
    unittest.main()
