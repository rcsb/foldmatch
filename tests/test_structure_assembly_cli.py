"""P11 step 5 (W3): the command line of the structural Stage 2's assembly path, and --on-pair-error on both paths.

``fm-search build structures --granularity assembly --structure-store`` (accepted end to end), ``fm-search query
structure`` / ``query structures --granularity assembly --scoring structure`` (rows equal to
:func:`~foldmatch.structural.assembly.score_assemblies` on the store's records; ``query structures`` equal to one
``query structure`` per file), the refusals before ESM3 (a store of the other granularity, exit status 1;
``--chain-id`` with assemblies, ``--assembly-id`` with chains, ``--on-pair-error`` without ``--scoring structure``,
``--threshold``, exit status 2), the queries that cannot be prepared (non-finite query encodings, no CA atom, a chain
the structure parse refuses: refused by ``query structure``, skipped by ``query structures``) and ``--on-pair-error``
on both paths and both commands (``raise``: the :class:`~foldmatch.errors.PairScoringError` traceback, exit status 1,
no output file, no file reported skipped; ``warn``: status ``error``, tm ``0.0000``, a warning naming the pair, the
summary, exit status 0).

The library-level tests of the query side and the rerank are in tests/test_structure_assembly_search.py. Two small
databases are built on fake ESM3 rows and the fake aggregator (tests/structure_fakes.py) with the real esm-codes-s8 head
(skipped only offline without a cached bundle): an assembly database through the command line, from 1acb with one
assembly of two copies of its chains (``1acb-1``), 1acb without assemblies (``1acb_noasm-0``), the same without chain
B's CA atoms (``1acb_noca-0``) and 2uzi (``2uzi-1``); and a chain database of 1acb and 2uzi. The queries are the test
structures' whole files (``1acb-0``, ``2uzi-0``). The failures are injected by patching the stage the pair driver calls
(``stepone.step_one`` for assemblies, ``chain._score`` for chains) or the target-record constructors.
"""
import re
import shutil
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from biotite.structure.io.pdbx import CIFCategory, CIFFile
from huggingface_hub import constants as hf_constants
from typer.testing import CliRunner

from foldmatch.errors import PairScoringError, RefusalError
from foldmatch.search.scoring_system import BundleUnavailableError
from foldmatch.structural import system as S
from foldmatch.utils.esm.chain_parser import ChainParseError
from chain_parser_cases import FAR_REASON, far_file
from structure_assembly_cases import python_stages
from structure_fakes import fake_models
from test_assembly_structures import _asymmetric_unit, _no_assemblies, _two_copies

_PDB = Path(__file__).parent / "resources" / "pdb"
SYSTEM = S.get(S.DEFAULT_STRUCTURE_CODES)
ASSEMBLY_FIELDS = ["query", "target", "embscore", "tm", "qtm", "ttm", "n_aligned", "n_chain_pairs", "status"]
CHAIN_FIELDS = ["query", "target", "embscore", "tm", "qtm", "ttm", "n_aligned", "status"]
ENTRIES = ["1acb-1", "1acb_noasm-0", "1acb_noca-0", "2uzi-1"]


def _bundle_files():
    try:
        return S.get_bundle(SYSTEM)
    except BundleUnavailableError as e:
        if hf_constants.HF_HUB_OFFLINE:
            raise unittest.SkipTest(f"offline and the esm-codes-s8 bundle is not cached: {e}")
        raise


def _app():
    from foldmatch.cli.search import app
    return app


def _read(path):
    return [line.split("\t") for line in Path(path).read_text().splitlines()]


def _text(r) -> str:
    """The run's output (stdout and the log on stderr) on one line, rich's box drawing removed."""
    return " ".join(r.output.replace("│", " ").split())


def _without_ca(folder: Path, chains=None) -> Path:
    """1acb without assemblies and without the CA atoms of ``chains`` (all chains when None)."""
    path = _no_assemblies(folder, "1acb_noca" if chains else "1acb_nocaall")
    cif = CIFFile.read(str(path))
    site = cif.block["atom_site"]
    ca = site["label_atom_id"].as_array(str) == "CA"
    if chains:
        ca &= np.isin(site["label_asym_id"].as_array(str), list(chains))
    cif.block["atom_site"] = CIFCategory({k: site[k].as_array(str)[~ca] for k in site.keys()})
    cif.write(str(path))
    return path


def _lengths(path: Path) -> set:
    return {len(p.sequence) for p in _asymmetric_unit(path).values()}


class _Fixture:
    """The two databases and the query files (module docstring), built once for the module, the fake models patched
    until the module's tests end."""

    def __init__(self):
        _bundle_files()
        self.tmp = Path(tempfile.mkdtemp())
        self.stack = ExitStack()
        for p in fake_models():
            self.stack.enter_context(p)
        try:
            self._build()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.stack.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _build(self):
        src = self.tmp / "asm_src"
        src.mkdir()
        _two_copies(src)
        _no_assemblies(src, "1acb_noasm")
        _without_ca(src, chains=("B",))
        shutil.copy(_PDB / "2uzi.cif", src / "2uzi.cif")
        (self.tmp / "asm_emb").mkdir()
        self.asm_db = str(self.tmp / "asm" / "db")
        (self.tmp / "asm").mkdir()
        # F5: the assembly store build through the command line
        self.build = CliRunner().invoke(_app(), [
            "build", "structures", "--structure-folder", str(src), "--output-db", self.asm_db,
            "--tmp-embedding-folder", str(self.tmp / "asm_emb"), "--granularity", "assembly", "--structure-store",
            "--accelerator", "cpu", "--cleanup-embeddings"])
        if self.build.exit_code != 0:
            raise AssertionError(f"assembly build failed: {self.build.output}") from self.build.exception
        from foldmatch.cli.search import build_database_from_structures
        from foldmatch.types.api_types import Accelerator, Granularity, StructureFormat
        (self.tmp / "chain").mkdir()
        (self.tmp / "chain_emb").mkdir()
        self.chain_db = str(self.tmp / "chain" / "db")
        build_database_from_structures(structure_folder=_PDB, output_db=self.chain_db,
                                       tmp_embedding_folder=self.tmp / "chain_emb",
                                       structure_format=StructureFormat.mmcif, granularity=Granularity.chain,
                                       file_extension=".cif", min_res=10, accelerator=Accelerator.cpu,
                                       structure_store=True, cleanup_embeddings=True)
        # query files: the test structures' whole files, and 1acb without any CA atom
        self.queries = self.tmp / "queries"
        self.queries.mkdir()
        for name in ("1acb.cif", "2uzi.cif"):
            shutil.copy(_PDB / name, self.queries / name)
        nca = self.tmp / "nca"
        nca.mkdir()
        self.no_ca = _without_ca(nca)


_FIXTURE = []


def tearDownModule():
    while _FIXTURE:
        _FIXTURE.pop().close()


class _Databases(unittest.TestCase):
    """The module's databases (:class:`_Fixture`) as class attributes."""

    @classmethod
    def setUpClass(cls):
        if not _FIXTURE:
            _FIXTURE.append(_Fixture())
        f = _FIXTURE[0]
        cls.tmp, cls.build, cls.asm_db, cls.chain_db = f.tmp, f.build, f.asm_db, f.chain_db
        cls.queries, cls.no_ca = f.queries, f.no_ca

    def _out(self):
        n = len(list(self.tmp.glob("hits-*")))
        return self.tmp / f"hits-{n}-{self.id().rsplit('.', 1)[-1]}.tsv"

    def _query(self, command, db, granularity, *args, where=None):
        """``fm-search query structure`` (``where`` a file, default 1acb.cif) or ``query structures`` (``where`` a
        folder, default the query folder): ``(result, output path)``."""
        out = self._out()
        if command == "structure":
            src = ["--query-structure", str(where or self.queries / "1acb.cif")]
        else:
            src = ["--structure-folder", str(where or self.queries)]
        r = CliRunner().invoke(_app(), ["query", command, "--db-path", db, *src, "--output-file", str(out),
                                        "--granularity", granularity, "--accelerator", "cpu", "--format-mode", "tsv",
                                        *args])
        return r, out

    def _asm(self, command, *args, where=None):
        return self._query(command, self.asm_db, "assembly", "--scoring", "structure", *args, where=where)

    def _chain(self, command, *args, where=None):
        return self._query(command, self.chain_db, "chain", "--scoring", "structure", *args, where=where)


class AssemblyBuildCliTest(_Databases):

    def test_assembly_structure_store_build_is_accepted(self):
        from foldmatch.structural.store import StructureStore
        with StructureStore.from_db_path(self.asm_db) as store:
            self.assertEqual(store.granularity, "assembly")
            m = store.manifest()
            self.assertEqual(m["entries"], len(ENTRIES))
            self.assertEqual(m["faiss_entries"], len(ENTRIES))
            records = store.get(ENTRIES)
        self.assertEqual([(r.name, r.copy) for r in records["1acb-1"]], [("A", 0), ("B", 0), ("A", 1), ("B", 1)])
        self.assertEqual([r.n_ca > 0 for r in records["1acb_noca-0"]], [True, False])
        self.assertTrue(all(r.vector is not None for rs in records.values() for r in rs))
        self.assertIn("assembly entries", _text(self.build))

    def test_max_res_n(self):
        """build and query with one --max-res-n: 1acb-1 finds itself with the same chain, in the embedding (score 1)
        and in the structural Stage 2 (tm 1). Its rows are A 243, B 65, so 100 keeps A alone, whose vector is not that
        of A and B: both sides must be cut for a score of 1. The manifest names the limit, and a query that cuts
        elsewhere (another limit, none, or another --min-res) warns."""
        from foldmatch.structural.store import StructureStore
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("src", "emb", "db"):
            (folder / name).mkdir()
        query = _two_copies(folder / "src")
        db = str(folder / "db" / "db")
        r = CliRunner().invoke(_app(), [
            "build", "structures", "--structure-folder", str(folder / "src"), "--output-db", db,
            "--tmp-embedding-folder", str(folder / "emb"), "--granularity", "assembly", "--structure-store",
            "--accelerator", "cpu", "--max-res-n", "100"])
        self.assertEqual(r.exit_code, 0, r.output)
        with StructureStore.from_db_path(db) as store:
            self.assertEqual((store.max_res_n, store.manifest()["build"]["max_res_n"]), (100, 100))
            self.assertEqual([(rec.name, rec.copy) for rec in store.get(["1acb-1"])["1acb-1"]], [("A", 0)])
        with StructureStore.from_db_path(self.asm_db) as store:
            self.assertIsNone(store.max_res_n)
            self.assertNotIn("max_res_n", store.manifest()["build"])
        cut = ("--max-res-n", "100")
        warning = "The database was built with --max-res-n 100 and --min-res 10 and this query runs "
        # query structures: the whole file 1acb-0, one copy of A and B
        for command, where, one, qid in (("structure", query, ("--assembly-id", "1"), "1acb-1"),
                                         ("structures", folder / "src", (), "1acb-0")):
            for args, same, runs in ((cut, True, None), ((), False, "without --max-res-n"),
                                     (("--max-res-n", "310"), False, "with --max-res-n 310 and --min-res 10"),
                                     ((*cut, "--min-res", "64"), True, "with --max-res-n 100 and --min-res 64")):
                with self.subTest(command=command, args=args):
                    r, out = self._query(command, db, "assembly", "--scoring", "structure", *one, *args, where=where)
                    self.assertEqual(r.exit_code, 0, r.output)
                    (_, row) = _read(out)
                    self.assertEqual(row[:2], [qid, "1acb-1"])
                    if same:
                        self.assertEqual(row[2:], ["1.000000", "1.0000", "1.0000", "1.0000", "241", "1", "ok"])
                    else:
                        self.assertLess(float(row[2]), 0.99)
                        self.assertLess(float(row[4]), 0.9)                 # qtm: the query has more chains
                    self.assertEqual(warning in _text(r), runs is not None)
                    if runs is not None:
                        self.assertIn(warning + runs + ":", _text(r))
                    r, out = self._query(command, db, "assembly", "--threshold", "-1", *one, *args, where=where)
                    self.assertEqual(r.exit_code, 0, r.output)
                    self.assertEqual(_read(out)[1], row[:3])                # embedding scoring: the same Stage 1

    def test_max_res_n_refusals(self):
        """Exit status 2 before ESM3: chains, and values below 1, in the three commands."""
        with patch("foldmatch.foldmatch.get_residue_model", Mock(side_effect=AssertionError("ESM3 was loaded"))), \
                patch("foldmatch.search.embedding_computer.assembly_predict", Mock(side_effect=AssertionError("ran"))), \
                patch("foldmatch.search.embedding_computer.chain_predict", Mock(side_effect=AssertionError("ran"))):
            for granularity, value, words in (("chain", "300", "it needs --granularity assembly"),
                                              ("assembly", "0", "must be at least 1, got 0"),
                                              ("assembly", "-5", "must be at least 1, got -5")):
                db = self.chain_db if granularity == "chain" else self.asm_db
                runs = {c: (lambda c=c: self._query(c, db, granularity, "--max-res-n", value)[0])
                        for c in ("structure", "structures")}
                runs["build"] = lambda: CliRunner().invoke(_app(), [
                    "build", "structures", "--structure-folder", str(_PDB), "--output-db", str(self.tmp / "none"),
                    "--tmp-embedding-folder", str(self.tmp), "--granularity", granularity, "--max-res-n", value])
                for command, run in runs.items():
                    with self.subTest(command=command, granularity=granularity, value=value):
                        r = run()
                        self.assertEqual(r.exit_code, 2, r.output)
                        self.assertIn(words, _text(r))
                        self.assertIn("--max-res-n", _text(r))

    def test_store_and_granularity_must_agree(self):
        # exit status 1 before ESM3, naming the --granularity to use
        with patch("foldmatch.foldmatch.get_residue_model", Mock(side_effect=AssertionError("ESM3 was loaded"))):
            for db, granularity, right in ((self.asm_db, "chain", "assembly"), (self.chain_db, "assembly", "chain")):
                for command in ("structure", "structures"):
                    with self.subTest(db=granularity, command=command):
                        r, out = self._query(command, db, granularity, "--scoring", "structure")
                        self.assertEqual(r.exit_code, 1, r.output)
                        self.assertIsInstance(r.exception, RefusalError)
                        self.assertIn(f"query it with --granularity {right}", str(r.exception))
                        self.assertFalse(out.exists())


class AssemblyQueryCliTest(_Databases):

    def _direct(self, path: Path, assembly_id=None):
        """``(query id, {target: [tm, qtm, ttm, n_aligned, n_chain_pairs, status]})``: score_assemblies of the file's
        query against every store entry, from the records directly (``self.tm``: the unrounded tm by target)."""
        from foldmatch.structural.assembly import AssemblyRecord, score_assemblies
        from foldmatch.structural.search import StructureQueryComputer
        from foldmatch.structural.store import StructureStore
        computer = StructureQueryComputer(SYSTEM, min_res=10, accelerator="cpu")
        ids, _, queries = computer.assembly_queries(path, "mmcif", assembly_id=assembly_id)
        (qid,) = ids
        with StructureStore.from_db_path(self.asm_db) as store:
            records = store.get(ENTRIES)
        rows = score_assemblies(queries[qid], [AssemblyRecord.from_records(t, records[t]) for t in ENTRIES], SYSTEM)
        self.tm = {r.target: r.tm for r in rows}
        return qid, {r.target: [f"{r.tm:.4f}", f"{r.qtm:.4f}", f"{r.ttm:.4f}", str(r.n_aligned),
                                str(r.n_chain_pairs), r.status] for r in rows}

    def _check_rows(self, rows, qid, want):
        self.assertEqual(sorted(row[1] for row in rows), sorted(want))       # every entry is a candidate
        self.assertEqual({row[0] for row in rows}, {qid})
        for row in rows:
            self.assertEqual(row[3:], want[row[1]], row[1])
        tms = [self.tm[row[1]] for row in rows]
        self.assertEqual(tms, sorted(tms, reverse=True))

    def test_q1_rows_equal_score_assemblies_on_the_store_records(self):
        r, out = self._asm("structure")
        self.assertEqual(r.exit_code, 0, r.output)
        rows = _read(out)
        self.assertEqual(rows[0], ASSEMBLY_FIELDS)
        qid, want = self._direct(self.queries / "1acb.cif")
        self.assertEqual(qid, "1acb-0")
        self._check_rows(rows[1:], qid, want)
        self.assertIn("ok", {row[-1] for row in rows[1:]})
        # --assembly-id: that assembly's query
        r, out = self._asm("structure", "--assembly-id", "1")
        self.assertEqual(r.exit_code, 0, r.output)
        qid, want = self._direct(self.queries / "1acb.cif", assembly_id="1")
        self.assertEqual(qid, "1acb-1")
        self._check_rows(_read(out)[1:], qid, want)

    def test_q1_top_k_and_min_tm(self):
        r, out = self._asm("structure")
        self.assertEqual(r.exit_code, 0, r.output)
        emb = {row[1]: float(row[2]) for row in _read(out)[1:]}
        top3 = sorted(emb, key=lambda t: -emb[t])[:3]
        self.assertGreater(min(emb[t] for t in top3), max(v for t, v in emb.items() if t not in top3))
        r, out = self._asm("structure", "--top-k", "3")                     # the 3 best by embedding score
        self.assertEqual(r.exit_code, 0, r.output)
        self.assertEqual(sorted(row[1] for row in _read(out)[1:]), sorted(top3))
        r, out = self._asm("structure", "--top-k", "2")                     # 2 of them (they tie at the top)
        self.assertEqual(r.exit_code, 0, r.output)
        kept = [row[1] for row in _read(out)[1:]]
        self.assertEqual(len(kept), 2)
        self.assertLessEqual(set(kept), set(top3))
        self._direct(self.queries / "1acb.cif")
        cut = sorted(self.tm.values())[-2]
        r, out = self._asm("structure", "--min-tm", repr(cut))
        self.assertEqual(r.exit_code, 0, r.output)
        self.assertEqual(sorted(row[1] for row in _read(out)[1:]), sorted(t for t, v in self.tm.items() if v >= cut))

    def test_q2_query_structures_equals_one_query_structure_per_file(self):
        r, out = self._asm("structures")
        self.assertEqual(r.exit_code, 0, r.output)
        rows = _read(out)
        self.assertEqual(rows[0], ASSEMBLY_FIELDS)
        self.assertEqual({row[0] for row in rows[1:]}, {"1acb-0", "2uzi-0"})
        for name in ("1acb", "2uzi"):
            with self.subTest(file=name):
                r1, out1 = self._asm("structure", where=self.queries / f"{name}.cif")
                self.assertEqual(r1.exit_code, 0, r1.output)
                self.assertEqual([row for row in rows[1:] if row[0] == f"{name}-0"], _read(out1)[1:])

    def test_align_workers_change_no_row(self):
        from foldmatch.structural import assembly, chain
        real, seen = assembly.score_stored, []

        def score(*args, **kw):
            seen.append(kw["num_workers"])
            return real(*args, **kw)
        with patch("foldmatch.structural.assembly.score_stored", side_effect=score):
            for command in ("structure", "structures"):
                out = {}
                for args in ((), ("--align-workers", "0"), ("--align-workers", "3")):
                    del seen[:]
                    r, path = self._asm(command, *args)
                    self.assertEqual(r.exit_code, 0, r.output)
                    self.assertEqual(set(seen), {int(args[1]) or 1 if args else chain.worker_threads(None, assembly.MAX_DEFAULT_WORKERS)})
                    out[args] = path.read_bytes()
                self.assertEqual(len(set(out.values())), 1, command)

    def test_embedding_scoring_of_assemblies_is_unchanged(self):
        r, out = self._query("structure", self.asm_db, "assembly", "--threshold", "-1")
        self.assertEqual(r.exit_code, 0, r.output)
        rows = _read(out)
        self.assertEqual(rows[0], ["query", "target", "embscore"])
        self.assertEqual(sorted(row[1] for row in rows[1:]), sorted(ENTRIES))
        self.assertEqual({row[0] for row in rows[1:]}, {"1acb-0"})
        # the same Stage 1 as under --scoring structure (assembly_queries' vector is the embedding path's)
        r2, out2 = self._asm("structure")
        self.assertEqual(r2.exit_code, 0, r2.output)
        self.assertEqual({row[1]: row[2] for row in rows[1:]}, {row[1]: row[2] for row in _read(out2)[1:]})
        # query structures, embedding scoring: <stem>-0 queries
        r3, out3 = self._query("structures", self.asm_db, "assembly", "--threshold", "-1")
        self.assertEqual(r3.exit_code, 0, r3.output)
        self.assertEqual({row[0] for row in _read(out3)[1:]}, {"1acb-0", "2uzi-0"})

    def test_refusals_before_esm3(self):
        with patch("foldmatch.foldmatch.get_residue_model", Mock(side_effect=AssertionError("ESM3 was loaded"))):
            for db, granularity, args, hint in (
                    (self.asm_db, "assembly", ["--scoring", "structure", "--chain-id", "A"], "--chain-id"),
                    (self.chain_db, "chain", ["--scoring", "structure", "--assembly-id", "1"], "--assembly-id"),
                    (self.asm_db, "assembly", ["--on-pair-error", "warn"], "--on-pair-error"),
                    (self.chain_db, "chain", ["--on-pair-error", "raise"], "--on-pair-error"),
                    (self.asm_db, "assembly", ["--scoring", "structure", "--threshold", "0.5"], "--threshold"),
                    (self.asm_db, "assembly", ["--scoring", "structure", "--on-pair-error", "ignore"],
                     "--on-pair-error")):
                with self.subTest(args=args, granularity=granularity):
                    r, out = self._query("structure", db, granularity, *args)
                    self.assertEqual(r.exit_code, 2, r.output)
                    self.assertIn(hint, _text(r))
                    self.assertFalse(out.exists())
            # query structures: --on-pair-error without --scoring structure, --threshold
            for args, hint in ((["--on-pair-error", "warn"], "--on-pair-error"),
                               (["--scoring", "structure", "--threshold", "0.5"], "--threshold")):
                with self.subTest(command="structures", args=args):
                    r, out = self._query("structures", self.asm_db, "assembly", *args)
                    self.assertEqual(r.exit_code, 2, r.output)
                    self.assertIn(hint, _text(r))
                    self.assertFalse(out.exists())


class UnusableQueryCliTest(_Databases):
    """X21: a query that cannot be prepared is refused by query structure and skipped by query structures."""

    def _nan_encoder(self):
        """A head whose query encodings are NaN for 2uzi's chains (the lengths 1acb has not)."""
        from foldmatch.model.residue_code_encoder import ResidueCodeHead
        bad = _lengths(_PDB / "2uzi.cif") - _lengths(_PDB / "1acb.cif")
        self.assertTrue(bad)
        encode = ResidueCodeHead.encode_query

        def encode_query(head, x):
            out = encode(head, x)
            return torch.full_like(out, float("nan")) if x.shape[0] in bad else out
        return patch.object(ResidueCodeHead, "encode_query", encode_query)

    def test_e5b_non_finite_query_encodings(self):
        for granularity, run, kept in (("assembly", self._asm, {"1acb-0"}), ("chain", self._chain,
                                                                             {"1acb.A", "1acb.B"})):
            with self.subTest(granularity=granularity), self._nan_encoder():
                r, out = run("structures")
                self.assertEqual(r.exit_code, 0, r.output)
                self.assertEqual({row[0] for row in _read(out)[1:]}, kept)
                self.assertIn("2uzi.cif: skipped", _text(r))
                self.assertIn("1 of 2 structure file(s) were skipped", _text(r))
                r, out = run("structure", where=self.queries / "2uzi.cif")
                self.assertEqual(r.exit_code, 1, r.output)
                self.assertIsInstance(r.exception, RefusalError)
                self.assertFalse(out.exists())

    def test_x21_query_without_ca_atoms(self):
        r, out = self._asm("structure", where=self.no_ca)
        self.assertEqual(r.exit_code, 1, r.output)
        self.assertIsInstance(r.exception, RefusalError)
        self.assertIn(self.no_ca.stem, str(r.exception))
        self.assertFalse(out.exists())
        folder = self.tmp / "with_no_ca"
        folder.mkdir(exist_ok=True)
        shutil.copy(self.no_ca, folder / self.no_ca.name)
        shutil.copy(_PDB / "1acb.cif", folder / "1acb.cif")
        r, out = self._asm("structures", where=folder)
        self.assertEqual(r.exit_code, 0, r.output)
        self.assertEqual({row[0] for row in _read(out)[1:]}, {"1acb-0"})
        self.assertIn(f"{self.no_ca.name}: skipped", _text(r))


    def test_x21_chain_the_parse_refuses(self):
        # far.cif: 1acb with a coordinate of chain B beyond 1e5 Å: the parse's ChainParseError (assemblies: the
        # query's RefusalError naming it)
        folder = self.tmp / "with_far"
        folder.mkdir(exist_ok=True)
        far = far_file(folder)
        shutil.copy(_PDB / "1acb.cif", folder / "1acb.cif")
        reason = f"Protein chain B refused: {FAR_REASON}"
        for granularity, run, kept, error in (("assembly", self._asm, {"1acb-0"}, RefusalError),
                                              ("chain", self._chain, {"1acb.A", "1acb.B"}, ChainParseError)):
            with self.subTest(granularity=granularity):
                r, out = run("structure", where=far)
                self.assertEqual(r.exit_code, 1, r.output)
                self.assertIsInstance(r.exception, error)
                self.assertIn(reason, str(r.exception))
                self.assertFalse(out.exists())
                r, out = run("structures", where=folder)
                self.assertEqual(r.exit_code, 0, r.output)
                self.assertEqual({row[0] for row in _read(out)[1:]}, kept)
                self.assertIn("far.cif: skipped (", _text(r))
                self.assertIn("1 of 2 structure file(s) were skipped", _text(r))

    def test_x21_file_without_a_chain_to_embed_is_skipped_with_a_warning(self):
        # --min-res 200 keeps 1acb's chain A (241 residues) and no chain of 2uzi (104, 114, 166)
        for granularity, run, kept in (("assembly", self._asm, {"1acb-0"}), ("chain", self._chain, {"1acb.A"})):
            with self.subTest(granularity=granularity):
                r, out = run("structures", "--min-res", "200")
                self.assertEqual(r.exit_code, 0, r.output)
                self.assertEqual({row[0] for row in _read(out)[1:]}, kept)
                self.assertIn("2uzi.cif: skipped (No valid chains found in query structure)", _text(r))
                self.assertIn("1 of 2 structure file(s) were skipped", _text(r))


class OnPairErrorCliTest(_Databases):
    """--on-pair-error on both paths and both commands; the failing target is ``BAD[path]``."""

    BAD = {"assembly": "1acb_noasm-0", "chain": "1acb.B"}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # the chain path's failing target, 1acb.B, is told by its row count (chain._score sees the sides only)
        au = _asymmetric_unit(_PDB / "1acb.cif")
        cls.bad_rows = len(au["B"].sequence)
        others = [len(au["A"].sequence), *(len(p.sequence) for p in _asymmetric_unit(_PDB / "2uzi.cif").values())]
        assert cls.bad_rows not in others, (cls.bad_rows, others)

    def _fail(self, path, exc=None):
        """The patch making the pairs with ``BAD[path]`` fail (``exc``, default a RuntimeError)."""
        exc = exc or RuntimeError("injected")
        if path == "assembly":
            from foldmatch.structural import stepone
            step_one = stepone.step_one

            def failing(pq, target, *args, **kwargs):
                if target.id == self.BAD["assembly"]:
                    raise exc
                return step_one(pq, target, *args, **kwargs)
            stack = ExitStack()
            stack.enter_context(python_stages())
            stack.enter_context(patch.object(stepone, "step_one", failing))
            return stack
        from foldmatch.structural import chain
        score, score_pairs = chain._score, chain._score_pairs

        def failing(query, target, *args, **kwargs):
            if target.n_rows == self.bad_rows:
                raise exc
            return score(query, target, *args, **kwargs)

        def per_pair(query, sides, *args, **kwargs):      # the bad pairs go to the per-pair code (chain._score)
            qtm, ttm, n, code = score_pairs(query, sides, *args, **kwargs)
            code[[k for k, side in enumerate(sides) if side.n_rows == self.bad_rows]] = 1
            return qtm, ttm, n, code
        stack = ExitStack()
        stack.enter_context(patch.object(chain, "_score_pairs", per_pair))
        stack.enter_context(patch.object(chain, "_score", failing))
        return stack

    def _run(self, path, command, *args):
        return (self._asm if path == "assembly" else self._chain)(command, *args)

    def _cases(self):
        for path in ("assembly", "chain"):
            for command in ("structure", "structures"):
                yield path, command

    def test_raise_stops_the_run_with_the_pair_error(self):
        for path, command in self._cases():
            for args in ([], ["--on-pair-error", "raise"]):
                with self.subTest(path=path, command=command, args=args), self._fail(path):
                    r, out = self._run(path, command, *args)
                    self.assertEqual(r.exit_code, 1, r.output)
                    self.assertIsInstance(r.exception, PairScoringError)
                    self.assertNotIsInstance(r.exception, ValueError)
                    self.assertEqual(r.exception.target, self.BAD[path])
                    self.assertEqual(r.exception.stage, "step 1" if path == "assembly" else "TM-score")
                    self.assertIsInstance(r.exception.__cause__, RuntimeError)
                    self.assertIn(self.BAD[path], str(r.exception))
                    self.assertFalse(out.exists())
                    self.assertNotIn("skipped", _text(r))

    def test_warn_scores_the_pair_0_and_goes_on(self):
        for path, command in self._cases():
            with self.subTest(path=path, command=command):
                r0, out0 = self._run(path, command)
                self.assertEqual(r0.exit_code, 0, r0.output)
                with self._fail(path):
                    r, out = self._run(path, command, "--on-pair-error", "warn")
                self.assertEqual(r.exit_code, 0, r.output)
                rows, clean = _read(out), _read(out0)
                self.assertEqual(rows[0], ASSEMBLY_FIELDS if path == "assembly" else CHAIN_FIELDS)
                bad = [row for row in rows[1:] if row[1] == self.BAD[path]]
                self.assertTrue(bad)
                n_zero = 5 if path == "assembly" else 4
                for row in bad:
                    self.assertEqual(row[3:], ["0.0000"] * 3 + ["0"] * (n_zero - 3) + ["error"])
                # every other pair as in a run without the failure
                self.assertEqual(sorted(row for row in rows[1:] if row[1] != self.BAD[path]),
                                 sorted(row for row in clean[1:] if row[1] != self.BAD[path]))
                text = _text(r)
                for row in bad:
                    self.assertRegex(text, re.escape(f"structural Stage 2: pair {row[0]} / {self.BAD[path]} failed "
                                                     f"in {'step 1' if path == 'assembly' else 'TM-score'}"))
                self.assertIn("RuntimeError: injected; scored 0 (status error)", text)
                self.assertIn(f"{len(bad)} of {len(rows) - 1} pair(s) failed and were scored 0 (status error)",
                              text)

    def test_min_tm_drops_error_rows_the_summary_counts_them(self):
        for path in ("assembly", "chain"):
            with self.subTest(path=path), self._fail(path):
                r, out = self._run(path, "structure", "--on-pair-error", "warn", "--min-tm", "0.0001")
                self.assertEqual(r.exit_code, 0, r.output)
                rows = _read(out)[1:]
                self.assertNotIn(self.BAD[path], {row[1] for row in rows})
                self.assertRegex(_text(r), r"\d+ of \d+ pair\(s\) failed and were scored 0 \(status error\)")
                self.assertIn(self.BAD[path], _text(r))

    def test_keyboard_interrupt_is_not_scored_0(self):
        for path in ("assembly", "chain"):
            with self.subTest(path=path), self._fail(path, KeyboardInterrupt()):
                r, out = self._run(path, "structure", "--on-pair-error", "warn")
                self.assertNotEqual(r.exit_code, 0, r.output)
                self.assertFalse(out.exists())
                self.assertNotIn("status error", _text(r))

    def test_target_record_failure(self):
        from foldmatch.structural.assembly import AssemblyRecord
        from foldmatch.structural.chain import ChainTarget
        for path, cls in (("assembly", AssemblyRecord), ("chain", ChainTarget)):
            build = cls.from_records.__func__

            def failing(klass, id, records, *args, _build=build, _bad=self.BAD[path], **kwargs):
                if id == _bad:
                    raise ValueError("injected record")
                return _build(klass, id, records, *args, **kwargs)
            for mode in ("raise", "warn"):
                with self.subTest(path=path, mode=mode), python_stages(), \
                        patch.object(cls, "from_records", classmethod(failing)):
                    r, out = self._run(path, "structure", "--on-pair-error", mode)
                    if mode == "raise":
                        self.assertEqual(r.exit_code, 1, r.output)
                        self.assertIsInstance(r.exception, PairScoringError)
                        self.assertEqual((r.exception.target, r.exception.stage), (self.BAD[path], "target record"))
                        self.assertIsInstance(r.exception.__cause__, ValueError)
                        self.assertFalse(out.exists())
                    else:
                        self.assertEqual(r.exit_code, 0, r.output)
                        bad = [row for row in _read(out)[1:] if row[1] == self.BAD[path]]
                        self.assertTrue(bad)
                        self.assertTrue(all(row[-1] == "error" and row[3] == "0.0000" for row in bad))
                        self.assertIn("failed in target record: ValueError: injected record", _text(r))


if __name__ == "__main__":
    unittest.main()
