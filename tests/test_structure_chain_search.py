"""P11 step 4: the chain path of the structural Stage 2 and ``fm-search query structure(s) --scoring structure``.

The scorer tests use the real esm-codes-s8 head on fake ESM3 rows (one fixed table per sequence) and the parse of the
test structures, and compare :func:`score_chains` with a per-pair computation written from the research scorer
(``single_allvsall/code/sw_score.py``). The CLI tests build a small database with the same fake rows (fake aggregator),
so every chain of the database is a Stage-1 candidate; one test runs ESM3 on CPU end to end.
"""
import ctypes as C
import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch
from huggingface_hub import constants as hf_constants
from typer.testing import CliRunner

from foldmatch.search import swkern
from foldmatch.search.scoring_system import BundleUnavailableError
from foldmatch.structural import native
from foldmatch.structural import system as S
from foldmatch.structural.chain import (ChainQuery, ChainSide, ChainTarget, align_chains, query_from_rows,
                                        score_chains)
from foldmatch.structural.records import ChainRecord, chain_geometry, pack, unpack
from foldmatch.structural.search import StructureHit, rerank_chains
from foldmatch.structural.tmscore import tm_score_bounded

_PDB = Path(__file__).parent / "resources" / "pdb"
SYSTEM = S.get(S.DEFAULT_STRUCTURE_CODES)
FIELDS = ["query", "target", "embscore", "tm", "qtm", "ttm", "n_aligned"]


def _bundle_files():
    try:
        return S.get_bundle(SYSTEM)
    except BundleUnavailableError as e:
        if hf_constants.HF_HUB_OFFLINE:
            raise unittest.SkipTest(f"offline and the esm-codes-s8 bundle is not cached: {e}")
        raise


def _fake_rows(sequence):
    seed = int.from_bytes(hashlib.sha256(sequence.encode()).digest()[:4], "little")
    return torch.randn(len(sequence) + 2, 1536, generator=torch.Generator().manual_seed(seed))


def _parsed_chains():
    """[(id, ProteinChain, ChainGeometry)] of the test structures, as the build parses them."""
    from esm.utils.structure.protein_chain import ProteinChain
    from foldmatch.utils.structure_parser import (filter_residues, get_structure_from_src, protein_chain_iter,
                                                  rename_atom_attr)
    out = []
    for path in sorted(_PDB.glob("*.cif")):
        for atom_ch in protein_chain_iter(get_structure_from_src(str(path), "mmcif"), 10):
            name = str(atom_ch.chain_id[0])
            atom_ch = filter_residues(atom_ch)
            pc = ProteinChain.from_atomarray(rename_atom_attr(atom_ch))
            out.append((f"{path.stem}.{name}", pc, chain_geometry(atom_ch, pc, name)))
    return out


def _research_pair(query: ChainQuery, target: ChainTarget, lib):
    """One pair as sw_score.py's one_query scores it: (qtm, ttm, n_pairs, sw), NaN for a skipped pair."""
    kern = swkern.load()
    qp = swkern.query_prep(query.q16, kern)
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
            rows = _fake_rows(pc.sequence)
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
        self.assertEqual(side.keys, (("A", 1, ""), ("A", 2, ""), ("A", 3, ""), ("B", 1, ""), ("B", 2, "")))


class RerankTest(unittest.TestCase):

    def test_order_filter_and_output_rows(self):
        from foldmatch.search.output import write_structure_results
        hits = {"q": [StructureHit("b", 0.9, 0.5, 0.6, 50), StructureHit("a", 0.7, math.nan, math.nan, 0),
                      StructureHit("c", 0.95, 0.6, 0.5, 40), StructureHit("d", 0.8, 0.2, 0.1, 10)]}
        store = Mock()
        with patch("foldmatch.structural.search.targets_from_store", lambda st, ids: ids), \
                patch("foldmatch.structural.search.score_chains") as sc:
            sc.side_effect = lambda q, targets, system, **kw: Mock(
                qtm=np.array([h.qtm for h in hits["q"]]), ttm=np.array([h.ttm for h in hits["q"]]),
                n_aligned=np.array([h.n_aligned for h in hits["q"]]), skipped=np.array([h.skipped for h in hits["q"]]))
            results = {"q": ([h.target for h in hits["q"]], [h.embscore for h in hits["q"]])}
            ranked = rerank_chains({"q": None}, results, store, SYSTEM)
            filtered = rerank_chains({"q": None}, results, store, SYSTEM, min_tm=0.55)
        # tm desc (c and b tie at 0.6: embscore desc), then d, the skipped pair last
        self.assertEqual([h.target for h in ranked["q"]], ["c", "b", "d", "a"])
        self.assertEqual([h.target for h in filtered["q"]], ["c", "b"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hits.tsv"
            write_structure_results(ranked, str(out), "tsv")
            lines = out.read_text().splitlines()
        self.assertEqual(lines[0].split("\t"), FIELDS)
        self.assertEqual(lines[1].split("\t"), ["q", "c", "0.950000", "0.6000", "0.6000", "0.5000", "40"])
        self.assertEqual(lines[4].split("\t"), ["q", "a", "0.700000", "", "", "", ""])


class _FakeAggregator:
    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, rows):
        return rows[1:-1].mean(0)


def _fake_models():
    """Patches making build and query runs use the fake ESM3 rows and a mean aggregator (no model loaded)."""
    def rows(_model, prot):
        return _fake_rows(prot.sequence)
    return [patch("foldmatch.inference.chain_complete_inference.get_residue_model", Mock()),
            patch("foldmatch.inference.chain_complete_inference.get_aggregator_model",
                  Mock(return_value=lambda x, m: x.mean(1))),
            patch("foldmatch.modules.chain_complete_module.per_residue_embedding", side_effect=rows),
            patch("foldmatch.foldmatch.get_residue_model", Mock()),
            patch("foldmatch.foldmatch.get_aggregator_model", Mock(return_value=_FakeAggregator())),
            patch("foldmatch.foldmatch.per_residue_embedding", side_effect=rows)]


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
        q = query_from_rows(qid, _fake_rows(pc.sequence), geo, self.head)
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
                self.assertEqual(row[3:], [f"{max(qtm, ttm):.4f}", f"{qtm:.4f}", f"{ttm:.4f}", str(n)])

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
                    (["--scoring", "structure", "--granularity", "assembly"], 2, "chains only"),
                    (["--min-tm", "0.5"], 2, "--scoring"),
                    (["--scoring", "structure", "--min-tm", "1.5"], 2, "between 0 and 1"),
                    (["--scoring", "structure", "--top-k", "0"], 2, "at least 1")):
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
