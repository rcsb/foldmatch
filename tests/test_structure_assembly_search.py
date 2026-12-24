"""P11 step 5 (W3a): the assembly path of the structural Stage 2 at library level, the query side and the rerank.

A small assembly structure store is built once (EmbeddingComputer, the real esm-codes-s8 head on fake ESM3 rows and
the masked-mean fake aggregator, tests/structure_fakes.py) from 1acb variants (tests/test_assembly_structures.py):
``1acb-1`` (one assembly, two copies of A and B), ``1acb_noasm-0`` (no assemblies: the whole file), ``1acb_noca-0``
(chain B without CA atoms: one kept chain) and ``1acb_allnoca-0`` (no CA atom at all: no kept chain, every pair
``empty``). 1acb's protein chains: A (241 residues, entity 1), B (63 residues, entity 2); ``min_res`` 100 embeds A only
(Stage 1) while every chain takes part in the Stage 2 (A2).

Covered: :meth:`StructureQueryComputer.assembly_queries` (ids, chains equal the store's, the Stage-1 vector equal the
embedding scoring's bit for bit, no one-thread regime around ESM3 and the aggregator, refusals); the ``max_res``
refusal through ``n_res``; :func:`rerank_assemblies` (rows equal direct :func:`score_assemblies` calls, order,
``min_tm``, the empty target, statuses, summaries, ``on_error`` E1-E5 by patching a stage for one target, the
target-record failure, KeyboardInterrupt / SystemExit, ``time_limit=0.0``, BLAS at one thread); the output writer per
status; a PDB assembly with non-positive residue numbers and an insertion code end to end (X42). The CLI is W3b's.
"""
import io
import logging
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyarrow.parquet as pq
import torch
from biotite.structure.io.pdb import PDBFile
from biotite.structure.io.pdbx import CIFCategory, CIFFile, get_structure
from huggingface_hub import constants as hf_constants

from foldmatch.errors import InternalError, PairScoringError, RefusalError
from foldmatch.search import code_alignment
from foldmatch.search.residue_shards import ASSEMBLY_STRUCTURE_RECORD
from foldmatch.search.scoring_system import BundleUnavailableError
from foldmatch.structural import mapper, stepone
from foldmatch.structural import system as S
from foldmatch.structural.assembly import AssemblyRecord, align_assemblies, score_assemblies
from foldmatch.structural.search import AssemblyStructureHit, StructureQueryComputer, rerank_assemblies
from foldmatch.structural.store import GRANULARITY_ASSEMBLY, StructureStore, iter_structure_records
from foldmatch.types.api_types import Accelerator, Granularity, SrcLocation, StructureFormat
from structure_assembly_cases import python_stages
from structure_fakes import MaskedMeanAggregator, assembly_build_patches, fake_residue_embedding, query_patches
from test_assembly_structures import _OPERATORS, _RESOURCES, _no_assemblies, _two_copies

SYSTEM = S.get(S.DEFAULT_STRUCTURE_CODES)
MIN_RES = 100
FIELDS = ["query", "target", "embscore", "tm", "qtm", "ttm", "n_aligned", "n_chain_pairs", "status"]
ENTRIES = ["1acb-1", "1acb_allnoca-0", "1acb_noasm-0", "1acb_noca-0"]


def _bundle_files():
    try:
        return S.get_bundle(SYSTEM)
    except BundleUnavailableError as e:
        if hf_constants.HF_HUB_OFFLINE:
            raise unittest.SkipTest(f"offline and the esm-codes-s8 bundle is not cached: {e}")
        raise


def _without_ca(folder: Path, name: str, chains) -> Path:
    """1acb without assemblies and without the CA atoms of ``chains``."""
    path = _no_assemblies(folder, name)
    cif = CIFFile.read(str(path))
    site = cif.block["atom_site"]
    keep = ~(np.isin(site["label_asym_id"].as_array(str), list(chains))
             & (site["label_atom_id"].as_array(str) == "CA"))
    cif.block["atom_site"] = CIFCategory({k: site[k].as_array(str)[keep] for k in site.keys()})
    cif.write(str(path))
    return path


def _negative_pdb(folder: Path) -> Path:
    """The two-copy assembly of 1acb in PDB format (as test_assembly_structures._two_copies_pdb: chains E and I,
    REMARK 350 applying _OPERATORS) with E's residues renumbered from -49 (numbers <= 0) and I's fifth residue given
    its predecessor's number with insertion code A."""
    atoms = get_structure(CIFFile.read(str(_RESOURCES / "pdb" / "1acb.cif")), model=1, use_author_fields=True)
    e = (atoms.chain_id == "E") & ~atoms.hetero
    atoms.res_id[e] -= 50
    i = (atoms.chain_id == "I") & ~atoms.hetero
    numbers = sorted(set(atoms.res_id[i].tolist()))
    fifth = i & (atoms.res_id == numbers[4])
    atoms.res_id[fifth] = numbers[3]
    atoms.ins_code[fifth] = "A"
    remarks = ["REMARK 300", "REMARK 300 BIOMOLECULE: 1", "REMARK 350", "REMARK 350 BIOMOLECULE: 1",
               "REMARK 350 APPLY THE FOLLOWING TO CHAINS: E, I"]
    for k, (rotation, translation) in enumerate(_OPERATORS):
        for r in range(3):
            row = "".join(f"{value:10.6f}" for value in rotation[r])
            remarks.append(f"REMARK 350   BIOMT{r + 1} {k + 1:3d}{row}{translation[r]:15.5f}")
    pdb = PDBFile()
    pdb.set_structure(atoms)
    text = io.StringIO()
    pdb.write(text)
    path = folder / "1acbneg.pdb"
    path.write_text("\n".join(remarks) + "\n" + text.getvalue())
    return path


def _entered(patches):
    stack = ExitStack()
    for p in patches:
        stack.enter_context(p)
    return stack


class _BlasSpy:
    """``code_alignment._limit_blas_threads`` stand-in: a BLAS of 8 threads that the limiter sets to 1 until its
    restore (threadpoolctl cannot see macOS's Accelerate, so the real pools cannot show it everywhere)."""

    def __init__(self):
        self.threads = 8

    def limit(self):
        spy = self
        spy.threads = 1

        class _Limiter:
            def restore_original_limits(self):
                spy.threads = 8
        return _Limiter()

    def patches(self):
        return [patch.object(code_alignment, "_limit_blas_threads", side_effect=self.limit)]


class _Fixture(unittest.TestCase):
    """The store, the query computer (min_res 100) and the queries of the store's files, built once."""

    @classmethod
    def setUpClass(cls):
        _bundle_files()
        cls.tmp = Path(tempfile.mkdtemp())
        cls.src = cls.tmp / "src"
        cls.src.mkdir()
        cls.paths = {"1acb": _two_copies(cls.src), "1acb_noasm": _no_assemblies(cls.src, "1acb_noasm"),
                     "1acb_noca": _without_ca(cls.src, "1acb_noca", ["B"]),
                     "1acb_allnoca": _without_ca(cls.src, "1acb_allnoca", ["A", "B"])}
        from foldmatch.search.embedding_computer import EmbeddingComputer
        with _entered(assembly_build_patches()):
            (cls.tmp / "emb").mkdir()
            computer = EmbeddingComputer(embedding_folder=cls.tmp / "emb")
            computer.compute_from_structures(structure_folder=cls.src, granularity=Granularity.assembly,
                                             min_res=MIN_RES, accelerator=Accelerator.cpu, structure_system=SYSTEM)
        shards = computer.shard_files()
        cls.stage1 = {}
        for p in shards:
            t = pq.read_table(p)
            cls.stage1.update(zip(t.column("id").to_pylist(), t.column("embedding").to_pylist()))
        cls.store = StructureStore(cls.tmp, "db")
        cls.store.create(iter_structure_records(shards, SYSTEM, kind=ASSEMBLY_STRUCTURE_RECORD), SYSTEM,
                         build={"min_res_n": MIN_RES}, granularity=GRANULARITY_ASSEMBLY)
        cls.store.validate(ENTRIES)
        cls.patches = _entered(query_patches())
        cls.computer = StructureQueryComputer(SYSTEM, min_res=MIN_RES, accelerator="cpu")
        cls.queries = {}
        for stem in ("1acb", "1acb_noasm", "1acb_noca"):
            ids, _, queries = cls.computer.assembly_queries(cls.paths[stem])
            cls.queries.update(queries)
        ids, _, queries = cls.computer.assembly_queries(cls.paths["1acb"], assembly_id="1")
        cls.queries.update(queries)

    @classmethod
    def tearDownClass(cls):
        cls.patches.close()
        cls.store.close()
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def results(self, qid, tids=ENTRIES):
        """Stage-1 results of ``qid``: every target, with distinct embedding scores."""
        return {qid: (list(tids), [0.9 - 0.1 * k for k in range(len(tids))])}

    def direct(self, qid, tids=ENTRIES, **kwargs):
        """score_assemblies on the store's records, one target at a time (no batching)."""
        records = self.store.get(list(tids))
        return {t: score_assemblies(self.queries[qid], [AssemblyRecord.from_records(t, records[t])], SYSTEM,
                                    **kwargs)[0] for t in tids}


class AssemblyQueriesTest(_Fixture):

    def test_ids(self):
        for stem, assembly_id, want in (("1acb", None, "1acb-0"), ("1acb", "1", "1acb-1"),
                                        ("1acb_noasm", None, "1acb_noasm-0")):
            with self.subTest(stem=stem, assembly_id=assembly_id):
                ids, vectors, queries = self.computer.assembly_queries(self.paths[stem], assembly_id=assembly_id)
                self.assertEqual(ids, [want])
                self.assertEqual(list(queries), [want])
                self.assertEqual((vectors.dtype, vectors.shape, vectors.flags.c_contiguous),
                                 (np.dtype(np.float32), (1, 1536), True))
                self.assertIsInstance(queries[want], AssemblyRecord)

    def test_chains_equal_the_store(self):
        for qid in ("1acb-1", "1acb_noasm-0", "1acb_noca-0"):
            query = self.queries[qid]
            (records,) = self.store.get([qid]).values()
            kept = [r for r in records if r.n_ca]
            with self.subTest(query=qid):
                self.assertEqual(query.chain_keys, tuple((r.name, r.copy) for r in kept))
                self.assertEqual(query.entity, tuple(r.entity for r in kept))
                self.assertEqual(query.eid, tuple(r.entity_seq_id for r in kept))
                for chain, rec in zip(query.chains, kept):
                    self.assertEqual(chain.vector.tobytes(), rec.vector.tobytes())
                    for field in ("row_ca", "ca", "res_id"):
                        np.testing.assert_array_equal(getattr(chain, field), getattr(rec, field))
                    self.assertEqual(chain.ins_code, rec.ins_code)
                    self.assertEqual(chain.q16.shape, (rec.n_rows, 64))
        self.assertEqual(self.queries["1acb-1"].chain_keys, (("A", 0), ("B", 0), ("A", 1), ("B", 1)))
        self.assertEqual(self.queries["1acb_noca-0"].chain_keys, (("A", 0),))

    def test_every_chain_is_embedded_for_the_stage_2(self):
        chains = self.computer.foldmatch.residue_embedding_by_assembly_with_geometry(self.paths["1acb_noca"])
        self.assertEqual([(info.geometry.name, info.copy, info.embedded, info.n_res) for _, info in chains],
                         [("A", 0, True, 241), ("B", 0, False, 63)])
        for rows, info in chains:
            self.assertEqual(tuple(rows.shape), (len(info.geometry) + 2, 1536))

    def test_stage1_vector_is_the_embedding_scorings(self):
        from foldmatch.search.embedding_computer import structure_file_embeddings
        for stem, assembly_id in (("1acb", None), ("1acb", "1"), ("1acb_noca", None)):
            with self.subTest(stem=stem, assembly_id=assembly_id):
                ids, vectors, _ = self.computer.assembly_queries(self.paths[stem], assembly_id=assembly_id)
                want_ids, want = structure_file_embeddings(self.computer.foldmatch, self.paths[stem],
                                                           granularity=Granularity.assembly, assembly_id=assembly_id)
                self.assertEqual(ids, want_ids)
                self.assertEqual(vectors.tobytes(), want.tobytes())
        # the build's Stage-1 vector too (same rows, same call)
        _, vectors, _ = self.computer.assembly_queries(self.paths["1acb"], assembly_id="1")
        self.assertEqual(vectors[0].tobytes(), np.asarray(self.stage1["1acb-1"], np.float32).tobytes())

    def test_max_res_n(self):
        """The query stops at the chain a build stops at, its Stage-1 vector the embedding scoring's (A alone is
        embedded, 243 rows a copy; B before the last chain is kept)."""
        from foldmatch.search.embedding_computer import structure_file_embeddings
        for max_res_n, kept in ((100, 1), (243, 3), (486, 4), (0, 4)):
            with self.subTest(max_res_n=max_res_n):
                ids, vectors, queries = self.computer.assembly_queries(self.paths["1acb"], assembly_id="1",
                                                                       max_res_n=max_res_n)
                self.assertEqual(queries["1acb-1"].chain_keys, (("A", 0), ("B", 0), ("A", 1), ("B", 1))[:kept])
                want_ids, want = structure_file_embeddings(
                    self.computer.foldmatch, self.paths["1acb"], granularity=Granularity.assembly, assembly_id="1",
                    max_res_n=max_res_n)
                self.assertEqual((ids, vectors.tobytes()), (want_ids, want.tobytes()))
        with self.assertRaisesRegex(ValueError, "assembly granularity"):
            structure_file_embeddings(self.computer.foldmatch, self.paths["1acb"], max_res_n=100)

    def test_no_embedded_chain(self):
        with patch.object(self.computer.foldmatch, "min_res", 1000):
            self.assertEqual(self.computer.assembly_queries(self.paths["1acb"])[0], [])
            ids, vectors, queries = self.computer.assembly_queries(self.paths["1acb"])
        self.assertEqual((ids, vectors.shape, queries), ([], (0, 0), {}))

    def test_no_regime_around_esm3_and_the_aggregator(self):
        seen = {"esm3": [], "aggregator": [], "record": []}

        def rows(model, protein):
            seen["esm3"].append(code_alignment._REGIME_USERS)
            return fake_residue_embedding(model, protein)

        class Aggregator(MaskedMeanAggregator):
            def __call__(self, x, x_mask=None):
                seen["aggregator"].append(code_alignment._REGIME_USERS)
                return super().__call__(x, x_mask)
        real = AssemblyRecord._build

        def build(record, *args):
            seen["record"].append(code_alignment._REGIME_USERS)
            return real(record, *args)
        computer = StructureQueryComputer(SYSTEM, min_res=MIN_RES, accelerator="cpu")
        with patch("foldmatch.foldmatch.per_residue_embedding", side_effect=rows), \
                patch.object(computer.foldmatch, "_FoldMatch__aggregator_embedding", Aggregator()), \
                patch.object(AssemblyRecord, "_build", autospec=True, side_effect=build):
            ids, _, _ = computer.assembly_queries(self.paths["1acb"], assembly_id="1")
        self.assertEqual(ids, ["1acb-1"])
        self.assertEqual(seen["esm3"], [0] * 4)
        self.assertEqual(seen["aggregator"], [0] * 5)          # the Stage-1 vector, then one per chain
        self.assertEqual(seen["record"], [1])

    def test_non_finite_query_encodings_are_refused(self):
        real = self.computer.head.encode_query

        def encoder(n):
            def encode(rows):
                q = real(rows)
                return torch.full_like(q, float("nan")) if len(rows) == n else q
            return encode
        with patch.object(self.computer.head, "encode_query", side_effect=encoder(63)):      # chain B
            with self.assertRaises(RefusalError) as cm:
                self.computer.assembly_queries(self.paths["1acb"], assembly_id="1")
        self.assertIn(str(self.paths["1acb"]), str(cm.exception))
        self.assertIn("chain B:", str(cm.exception))
        with patch.object(self.computer.head, "encode_query", side_effect=encoder(241)):     # chain A
            with self.assertRaises(RefusalError) as cm:
                self.computer.chain_queries(self.paths["1acb_noasm"])
        self.assertIn("chain A:", str(cm.exception))
        self.assertIsInstance(cm.exception, ValueError)          # query structures skips such a file

    def test_a_query_without_a_ca_atom_is_refused(self):
        with patch.object(self.computer.foldmatch, "min_res", 10):
            with self.assertRaisesRegex(RefusalError, "no protein chain of the structure has a CA atom"):
                self.computer.assembly_queries(self.paths["1acb_allnoca"])

    def test_max_res_message_is_unchanged(self):
        from foldmatch.foldmatch import FoldMatch
        for min_res, max_res, assembly_id in ((10, 607, "1"), (10, 303, None), (100, 240, "1"), (100, 240, None)):
            api = FoldMatch(min_res=min_res, max_res=max_res)
            with self.subTest(min_res=min_res, max_res=max_res, assembly_id=assembly_id):
                with self.assertRaises(ValueError) as want:
                    api.residue_embedding_by_assembly(str(self.paths["1acb"]), assembly_id=assembly_id)
                with patch("foldmatch.foldmatch.per_residue_embedding",
                           side_effect=AssertionError("ESM3 was run")), self.assertRaises(ValueError) as got:
                    api.residue_embedding_by_assembly_with_geometry(str(self.paths["1acb"]), assembly_id=assembly_id)
                self.assertEqual(str(got.exception), str(want.exception))
                self.assertTrue(str(got.exception).startswith("Protein too long for embedding: "))
        self.assertEqual(len(FoldMatch(min_res=100, max_res=482).residue_embedding_by_assembly_with_geometry(
            str(self.paths["1acb"]), assembly_id="1")), 4)       # A's two copies: 482 residues, B's not counted


class RerankAssembliesTest(_Fixture):

    def test_rows_equal_direct_scores(self):
        for qid in ("1acb-1", "1acb_noasm-0", "1acb_noca-0"):
            with self.subTest(query=qid):
                hits = rerank_assemblies(self.queries, self.results(qid), self.store, SYSTEM)[qid]
                want = self.direct(qid)
                self.assertEqual(sorted(h.target for h in hits), ENTRIES)
                for h in hits:
                    w = want[h.target]
                    self.assertEqual((h.qtm, h.ttm, h.n_aligned, h.n_chain_pairs, h.status, h.reason),
                                     (w.qtm, w.ttm, w.n_aligned, w.n_chain_pairs, w.status, w.reason))
                self.assertEqual(hits, sorted(hits, key=lambda h: (-h.tm, -h.embscore, h.target)))
                empty = next(h for h in hits if h.target == "1acb_allnoca-0")
                self.assertEqual((empty.status, empty.tm, empty.n_aligned, empty.n_chain_pairs), ("empty", 0.0, 0, 0))
                self.assertTrue(empty.reason)
        hits = rerank_assemblies(self.queries, self.results("1acb-1"), self.store, SYSTEM)["1acb-1"]
        self.assertEqual(hits[0].target, "1acb-1")
        self.assertGreater(hits[0].tm, 0.99)
        self.assertEqual(hits[0].n_chain_pairs, 4)

    def test_subset_and_min_tm(self):
        tids = ["1acb_noca-0", "1acb-1"]
        hits = rerank_assemblies(self.queries, self.results("1acb-1", tids), self.store, SYSTEM)["1acb-1"]
        self.assertEqual(sorted(h.target for h in hits), sorted(tids))
        all_hits = rerank_assemblies(self.queries, self.results("1acb-1"), self.store, SYSTEM)["1acb-1"]
        cut = sorted(h.tm for h in all_hits)[2]
        with self.assertLogs("foldmatch.structural.search", logging.INFO) as logs:
            kept = rerank_assemblies(self.queries, self.results("1acb-1"), self.store, SYSTEM,
                                     min_tm=cut)["1acb-1"]
        self.assertEqual(kept, [h for h in all_hits if h.tm >= cut])
        self.assertNotIn("1acb_allnoca-0", [h.target for h in kept])
        self.assertIn("1 pair(s) had no chain pair to align (status empty, scored 0)", "\n".join(logs.output))
        zero = rerank_assemblies(self.queries, self.results("1acb-1"), self.store, SYSTEM, min_tm=0.0)["1acb-1"]
        self.assertEqual(zero, all_hits)

    def _failing(self, stage: str, exc):
        """A patch of ``stage`` (stepone.step_one or mapper.map_chains) raising ``exc`` for target 1acb-1 alone."""
        if stage == "step 1":
            real = stepone.step_one

            def step(pq_, target, *args, **kwargs):
                if target.id == "1acb-1":
                    raise exc
                return real(pq_, target, *args, **kwargs)
            return patch.object(stepone, "step_one", side_effect=step)
        real = mapper.map_chains

        def map_chains(qside, tside, *args, **kwargs):
            if tside.n == 4:                                   # 1acb-1: the only target of 4 kept chains
                raise exc
            return real(qside, tside, *args, **kwargs)
        return patch.object(mapper, "map_chains", side_effect=map_chains)

    def test_on_error(self):
        qid = "1acb_noasm-0"
        good = rerank_assemblies(self.queries, self.results(qid), self.store, SYSTEM)[qid]
        for stage, chains in (("step 1", None), ("mapper", "A vs A,A:1; B vs B,B:1")):
            with self.subTest(stage=stage):
                # E1 raise: an InternalError naming the pair, the stage and the chains, the cause chained
                for exc in (RuntimeError("boom"), ValueError("bad value")):
                    with python_stages(), self._failing(stage, exc), \
                            self.assertRaises(PairScoringError) as cm:
                        rerank_assemblies(self.queries, self.results(qid), self.store, SYSTEM)
                    e = cm.exception
                    self.assertIsInstance(e, InternalError)
                    self.assertNotIsInstance(e, ValueError)
                    self.assertEqual((e.query, e.target, e.stage), (qid, "1acb-1", stage))
                    self.assertIs(e.__cause__, exc)
                    self.assertIn(f"pair {qid} / 1acb-1 failed in {stage}", str(e))
                self.assertEqual(e.chains, chains)
                # E2 warn: the pair scored 0 with status error, the others unchanged, one WARNING + the summary
                with python_stages(), self._failing(stage, RuntimeError("boom")), \
                        self.assertLogs("foldmatch.structural", logging.WARNING) as logs:
                    hits = rerank_assemblies(self.queries, self.results(qid), self.store, SYSTEM, on_error="warn")[qid]
                bad = next(h for h in hits if h.target == "1acb-1")
                self.assertEqual((bad.status, bad.qtm, bad.ttm, bad.n_aligned, bad.n_chain_pairs, bad.reason),
                                 ("error", 0.0, 0.0, 0, 0, "RuntimeError: boom"))
                self.assertEqual([h for h in hits if h.target != "1acb-1"],
                                 [h for h in good if h.target != "1acb-1"])
                pair = [line for line in logs.output if f"pair {qid} / 1acb-1 failed in {stage}" in line]
                self.assertEqual(len(pair), 1)
                if chains:
                    self.assertIn(f"(chains {chains})", pair[0])
                self.assertIn("RuntimeError: boom; scored 0 (status error)", pair[0])
                self.assertIn(f"1 of {len(ENTRIES)} pair(s) failed and were scored 0 (status error): {qid} / 1acb-1",
                              "\n".join(logs.output))
        self.assertEqual(code_alignment._REGIME_USERS, 0)

    def test_interrupts_propagate(self):
        for exc in (KeyboardInterrupt, SystemExit):
            for mode in ("raise", "warn"):
                with self.subTest(exc=exc.__name__, mode=mode), python_stages(), self._failing("mapper", exc()), \
                        self.assertRaises(exc):
                    rerank_assemblies(self.queries, self.results("1acb-1"), self.store, SYSTEM, on_error=mode)
        self.assertEqual(code_alignment._REGIME_USERS, 0)

    def test_memory_error_is_a_pair_failure(self):
        with python_stages(), self._failing("mapper", MemoryError()), \
                self.assertLogs("foldmatch.structural", logging.WARNING):
            hits = rerank_assemblies(self.queries, self.results("1acb-1"), self.store, SYSTEM, on_error="warn")
        self.assertEqual(next(h for h in hits["1acb-1"] if h.target == "1acb-1").status, "error")

    def test_on_error_is_checked_before_scoring(self):
        store = Mock(get=Mock(side_effect=AssertionError("store read")))
        with self.assertRaisesRegex(ValueError, "on_error"):
            rerank_assemblies(self.queries, self.results("1acb-1"), store, SYSTEM, on_error="ignore")

    def test_time_limit_is_checked_before_any_pair(self):
        # DESIGN §2.9: a bad time_limit is a ValueError before any pair, the store read and record builds included
        store = Mock(get=Mock(side_effect=AssertionError("store read")))
        for mode in ("raise", "warn"):
            for bad in (-1, float("nan"), "x"):
                with self.subTest(mode=mode, time_limit=bad), \
                        self.assertRaisesRegex(ValueError, "time_limit"):
                    rerank_assemblies(self.queries, self.results("1acb-1"), store, SYSTEM, on_error=mode,
                                      time_limit=bad)
        with self.assertRaisesRegex(ValueError, "time_limit"):
            rerank_assemblies({}, {}, store, SYSTEM, time_limit=-1)
        store.get.assert_not_called()

    def test_a_target_record_failure(self):
        import dataclasses
        real = self.store.get

        def get(ids):
            out = real(ids)
            out["1acb_noasm-0"] = tuple(dataclasses.replace(r, entity=None) for r in out["1acb_noasm-0"])
            return out
        store = Mock(get=Mock(side_effect=get))
        with self.assertRaises(PairScoringError) as cm:
            rerank_assemblies(self.queries, self.results("1acb-1"), store, SYSTEM)
        self.assertEqual((cm.exception.target, cm.exception.stage, cm.exception.chains),
                         ("1acb_noasm-0", "target record", None))
        self.assertIsInstance(cm.exception.__cause__, ValueError)
        with self.assertLogs("foldmatch.structural", logging.WARNING) as logs:
            hits = rerank_assemblies(self.queries, self.results("1acb-1"), store, SYSTEM, on_error="warn")["1acb-1"]
        bad = next(h for h in hits if h.target == "1acb_noasm-0")
        self.assertEqual((bad.status, bad.tm, bad.n_aligned, bad.n_chain_pairs), ("error", 0.0, 0, 0))
        self.assertIn("not an assembly structure record", bad.reason)
        self.assertIn("pair 1acb-1 / 1acb_noasm-0 failed in target record: ValueError", "\n".join(logs.output))
        self.assertEqual(store.get.call_count, 2)                # one store read per query and call

    def test_a_store_fault_raises(self):
        with self.assertRaises(KeyError):
            rerank_assemblies(self.queries, self.results("1acb-1", ["1acb-1", "nope-0"]), self.store, SYSTEM,
                              on_error="warn")
        real = self.store.get
        store = Mock(get=Mock(side_effect=lambda ids: {i: r for i, r in real(ids).items() if i != "1acb_noasm-0"}))
        with self.assertRaises(KeyError):                       # a store that leaves out an id: not a pair's
            rerank_assemblies(self.queries, self.results("1acb-1"), store, SYSTEM, on_error="warn")

    def test_time_limit_zero(self):
        with self.assertLogs("foldmatch.structural", logging.WARNING) as logs:
            hits = rerank_assemblies(self.queries, self.results("1acb-1"), self.store, SYSTEM, on_error="warn",
                                     time_limit=0.0)["1acb-1"]
        self.assertEqual([h.status for h in hits], ["timeout"] * len(ENTRIES))
        self.assertTrue(all(h.tm == 0.0 and h.n_aligned == 0 and h.n_chain_pairs == 0 for h in hits))
        self.assertEqual([h.target for h in hits], ENTRIES)        # all at tm 0: embedding score order
        self.assertIn(f"{len(ENTRIES)} pair(s) reached the per-pair time limit and were scored 0 (status timeout)",
                      "\n".join(logs.output))
        self.assertEqual(sum("timed out in pair start" in line for line in logs.output), len(ENTRIES))

    def test_kernel_skipped_chain_pairs_are_summarised(self):
        # 1acb's entities are identical across the fixture (no code alignment in step 1): the engine's counter is set
        import dataclasses
        from foldmatch.structural import assembly
        real = assembly.score_stored

        def score(*args, **kwargs):
            return [dataclasses.replace(r, counts=dataclasses.replace(r.counts, n_sw_skipped=2)) for r in
                    real(*args, **kwargs)]
        with patch.object(assembly, "score_stored", side_effect=score), \
                self.assertLogs("foldmatch.structural.search", logging.INFO) as logs:
            rerank_assemblies(self.queries, self.results("1acb-1"), self.store, SYSTEM)
        self.assertIn(f"{2 * len(ENTRIES)} chain pair(s) in {len(ENTRIES)} assembly pair(s) were too large for the "
                      f"code alignment kernel", "\n".join(logs.output))

    def test_blas_one_thread_inside_scoring_and_restored(self):
        spy, seen = _BlasSpy(), []
        real = stepone.step_one

        def step(*args, **kwargs):
            seen.append(spy.threads)
            return real(*args, **kwargs)
        with python_stages(), _entered(spy.patches()), patch.object(stepone, "step_one", side_effect=step):
            rerank_assemblies(self.queries, self.results("1acb-1"), self.store, SYSTEM)
        self.assertEqual(seen, [1] * len(ENTRIES))
        self.assertEqual(spy.threads, 8)
        self.assertEqual(code_alignment._REGIME_USERS, 0)


class AssemblyOutputTest(unittest.TestCase):

    def test_rows_per_status(self):
        from foldmatch.search.output import write_assembly_structure_results
        hits = {"q-0": [AssemblyStructureHit("a-1", 0.9, 0.81234, 0.7, 300, 2, "ok"),
                        AssemblyStructureHit("b-0", 0.8, 0.0, 0.0, 0, 0, "empty", "no chain pair"),
                        AssemblyStructureHit("c-0", 0.7, 0.0, 0.0, 0, 0, "timeout", "time limit 0 s"),
                        AssemblyStructureHit("d-0", 0.6, 0.0, 0.0, 0, 0, "error", "RuntimeError: boom")]}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hits.tsv"
            write_assembly_structure_results(hits, str(out), "tsv")
            lines = [line.split("\t") for line in out.read_text().splitlines()]
        self.assertEqual(lines[0], FIELDS)
        self.assertEqual(lines[1], ["q-0", "a-1", "0.900000", "0.8123", "0.8123", "0.7000", "300", "2", "ok"])
        for line, status in zip(lines[2:], ("empty", "timeout", "error")):
            self.assertEqual(line[3:], ["0.0000", "0.0000", "0.0000", "0", "0", status])
        self.assertEqual(len(lines), 5)


class NegativeNumbersPdbTest(unittest.TestCase):
    """X42: a PDB assembly whose residue numbers go below 1 and with an insertion code, end to end (build, query,
    rerank, alignment): the copies map residue by residue."""

    def test_end_to_end(self):
        _bundle_files()
        from foldmatch.inference.assembly_complete_inference import predict
        from foldmatch.types.api_types import OutFormat
        with tempfile.TemporaryDirectory() as tmp, _entered(query_patches()):
            tmp = Path(tmp)
            (tmp / "src").mkdir()
            path = _negative_pdb(tmp / "src")
            with _entered(assembly_build_patches()):
                predict([(path.stem, str(path), path.stem)], SrcLocation.stream,
                        structure_format=StructureFormat.pdb, out_folder=tmp, out_format=OutFormat.parquet,
                        out_name="emb_p", accelerator=Accelerator.cpu, return_predictions=False,
                        residue_output=ASSEMBLY_STRUCTURE_RECORD)
            store = StructureStore(tmp, "db")
            store.create(iter_structure_records([tmp / "emb_p-0.parquet"], SYSTEM, ASSEMBLY_STRUCTURE_RECORD),
                         SYSTEM, granularity=GRANULARITY_ASSEMBLY)
            store.validate(["1acbneg-1"])
            with store:
                computer = StructureQueryComputer(SYSTEM, accelerator="cpu")
                ids, _, queries = computer.assembly_queries(path, StructureFormat.pdb, assembly_id="1")
                self.assertEqual(ids, ["1acbneg-1"])
                hits = rerank_assemblies(queries, {ids[0]: (ids, [1.0])}, store, SYSTEM)[ids[0]]
                target = AssemblyRecord.from_records(ids[0], store.get(ids)[ids[0]])
        query = queries[ids[0]]
        self.assertEqual(query.chain_keys, (("E", 0), ("I", 0), ("E", 1), ("I", 1)))
        e = query.label_seq_id[0]
        self.assertLessEqual(int(e.min()), 0)
        self.assertIn("A", query.ca_ins_code[1])
        (hit,) = hits
        self.assertEqual(hit.status, "ok")
        self.assertGreater(hit.tm, 0.99)
        a = align_assemblies(query, target, SYSTEM)
        self.assertEqual(a.score.status, "ok")
        self.assertEqual(sorted(n for _, _, n in a.chain_pairs), sorted(int(n) for n in query.chain_len))
        for (qc, tc, _) in a.chain_pairs:
            self.assertEqual(qc[0], tc[0])                         # E to an E copy, I to an I copy
        self.assertEqual([k[2:] for k in a.query_keys], [k[2:] for k in a.target_keys])   # residue by residue
        self.assertTrue(any(k[3] == "A" for k in a.query_keys))
        self.assertTrue(any(k[2] <= 0 for k in a.query_keys))


if __name__ == "__main__":
    unittest.main()
