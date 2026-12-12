"""P12 C7: a command imports Lightning only to run a Lightning pass.

Every command of ``fm-search``, ``fm-embedding`` and ``inference`` runs in a fresh interpreter (the CLI module's
``main()``, as the console script runs it) on small inputs, with ESM3 and the aggregator replaced by the fakes of
tests/structure_fakes.py, and reports which packages it imported. A command that runs no pass (the searches, the
FAISS commands, ``build sequences-index``, ``build residue-codes``, the seal, ``--help``) imports neither Lightning
nor torchmetrics nor scikit-learn; a command that runs one imports Lightning first from
``foldmatch.cli.args_utils.import_lightning``, just before the pass, and at ``info`` (the default) shows none of
Lightning's INFO lines ('GPU available: ...'), as when ``set_log_level`` imported it. Before C7 ``set_log_level``
imported Lightning in every command but two (1.9 s on a Mac, minutes from a cold file system on a compute node).

torch comes before FAISS in every command that loads both, as it did while Lightning came first (on macOS each
brings its own libomp; ``import foldmatch`` sets ``KMP_DUPLICATE_LIB_OK``, which scikit-learn set before C7).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import esm_codes_bundle
from huggingface_hub import constants as hf_constants

from foldmatch.search.scoring_system import BundleUnavailableError
from foldmatch.structural import system as structure_system

_TESTS = Path(__file__).parent
_RESOURCES = _TESTS / "resources"

#: The packages whose first import the driver records.
_WATCHED = ("lightning", "pytorch_lightning", "lightning_fabric", "torchmetrics", "sklearn", "torch", "faiss")
#: Imported only for a Lightning pass.
_PASS_ONLY = ("lightning", "pytorch_lightning", "lightning_fabric", "torchmetrics", "sklearn")
#: Left out of the commands' environment: the macOS OpenMP settings (``import foldmatch`` sets them, as in a shell), the
#: launch variables, and the rendezvous state of an earlier in-process DDP pass of the suite (Lightning sets
#: MASTER_ADDR/MASTER_PORT): a command that inherited MASTER_PORT would find its port taken.
_CHILD_UNSET = ("KMP_DUPLICATE_LIB_OK", "KMP_INIT_AT_FORK", "OMP_NUM_THREADS", "FOLDMATCH_RUN_ID", "SLURM_JOB_ID",
                "SLURM_STEP_ID", "SLURM_RESTART_COUNT", "SLURM_PROCID", "SLURM_NTASKS", "SLURM_STEP_NUM_TASKS", "RANK",
                "LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK")
_CHILD_UNSET_PREFIXES = ("MASTER_", "PL_", "TORCHELASTIC_")

#: Runs ``CLI ARG...`` through the CLI module's main() and writes $DRIVER_OUT: the exit status, the watched packages
#: in the order of their first import, and the FoldMatch function that imported Lightning first. With $DRIVER_FAKES,
#: ESM3 and the aggregator are the fakes of structure_fakes.py, set right after foldmatch.utils.model and
#: foldmatch.utils.esm.loaders are first imported (by the command), so the driver imports nothing of its own before.
_DRIVER = r'''
import importlib, importlib.abc, importlib.util, json, os, sys

WATCHED = %(watched)r
ORDER, FIRST_FROM = [], {}


class _Watch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        top = name.partition(".")[0]
        if top in WATCHED and top not in ORDER:
            ORDER.append(top)
            frame = sys._getframe(1)
            while frame is not None and not frame.f_globals.get("__name__", "").startswith("foldmatch"):
                frame = frame.f_back
            FIRST_FROM[top] = f"{frame.f_globals['__name__']}.{frame.f_code.co_name}" if frame else None
        return None


def _fakes():
    sys.path.insert(0, os.environ["DRIVER_TESTS"])
    import structure_fakes
    return structure_fakes


def _patch_model(module):
    from unittest.mock import Mock
    module.get_residue_model = lambda *args, **kwargs: Mock()
    module.get_aggregator_model = lambda *args, **kwargs: _fakes().MaskedMeanAggregator()


def _patch_loaders(module):
    module.per_residue_embedding = lambda model, protein: _fakes().fake_residue_embedding(model, protein)


PATCHES = {}


class _AfterImport(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name not in PATCHES:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        hook, execute = PATCHES.pop(name), spec.loader.exec_module

        def exec_module(module):
            execute(module)
            hook(module)
        spec.loader.exec_module = exec_module
        return spec


def main():
    cli, args = sys.argv[1], sys.argv[2:]
    sys.meta_path.insert(0, _Watch())
    if os.environ.get("DRIVER_FAKES"):
        PATCHES.update({"foldmatch.utils.model": _patch_model, "foldmatch.utils.esm.loaders": _patch_loaders})
        sys.meta_path.insert(0, _AfterImport())
    module = importlib.import_module({"fm-search": "foldmatch.cli.search", "fm-embedding": "foldmatch.cli.embedding",
                                      "inference": "foldmatch.cli.inference"}[cli])
    sys.argv = [cli, *args]
    try:
        status = module.main()
    except SystemExit as exit_:
        status = exit_.code
    with open(os.environ["DRIVER_OUT"], "w") as out:
        json.dump({"status": status, "order": ORDER, "loaded": [m for m in WATCHED if m in sys.modules],
                   "first_from": FIRST_FROM}, out)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":  # the Stage-2 align workers (spawn) import this file as __mp_main__
    main()
''' % {"watched": _WATCHED}


def _structure_bundle():
    try:
        return structure_system.get_bundle(structure_system.get(structure_system.DEFAULT_STRUCTURE_CODES))
    except BundleUnavailableError as e:
        if hf_constants.HF_HUB_OFFLINE:
            raise unittest.SkipTest(f"offline and the esm-codes-s8 bundle is not cached: {e}")
        raise


class LightningImportTest(unittest.TestCase):
    """The commands, in an order where each finds the inputs the earlier ones built (module docstring)."""

    @classmethod
    def setUpClass(cls):
        # The bundles the builds and the structure query need, cached (fetched once if online); the commands then run
        # offline: ESM3 and the aggregator are fakes.
        esm_codes_bundle.registry_files()
        _structure_bundle()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.driver = cls.tmp / "driver.py"
        cls.driver.write_text(_DRIVER)
        cls.pdb = Path(shutil.copytree(_RESOURCES / "pdb", cls.tmp / "pdb"))
        cls.fasta = str(shutil.copyfile(_RESOURCES / "fasta" / "test_sequences.fasta", cls.tmp / "seqs.fasta"))
        (cls.tmp / "chain.csv").write_text(f"1acb,{cls.pdb}/1acb.cif,A,1acb.A\n2uzi,{cls.pdb}/2uzi.cif,A,2uzi.A\n")
        (cls.tmp / "assembly.csv").write_text(f"1acb,{cls.pdb}/1acb.cif,1,1acb-1\n2uzi,{cls.pdb}/2uzi.cif,1,2uzi-1\n")
        for folder in ("tmp_structures", "shards", "residue", "c_res", "c_chain", "c_asm", "tmp_seq", "tmp_q1",
                       "tmp_q2", "e_chain", "e_asm", "e_seq_res", "e_seq_chain", "i_res", "i_struct", "i_chain",
                       "i_asm"):
            (cls.tmp / folder).mkdir()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def path(self, name):
        return str(self.tmp / name)

    def run_command(self, cli, *args, fakes=False, run_id=None):
        """``cli args`` through the driver: its report (status, order, loaded, first_from) and the command's stderr;
        fails on a non-zero exit status, with the command's stderr."""
        out = self.tmp / "report.json"
        out.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items()
               if k not in _CHILD_UNSET and not k.startswith(_CHILD_UNSET_PREFIXES)}
        env.update(HF_HUB_OFFLINE="1", DRIVER_OUT=str(out), DRIVER_TESTS=str(_TESTS))
        if fakes:
            env["DRIVER_FAKES"] = "1"
        if run_id:
            env["FOLDMATCH_RUN_ID"] = run_id
        result = subprocess.run([sys.executable, str(self.driver), cli, *map(str, args)], cwd=self.tmp, env=env,
                                capture_output=True, text=True, timeout=900)
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        self.assertTrue(out.exists(), result.stderr[-3000:])
        report = json.loads(out.read_text())
        self.assertIn(report["status"], (0, None), result.stderr[-3000:])
        report["stderr"] = result.stderr
        return report

    def assert_torch_before_faiss(self, report):
        if "faiss" in report["order"]:
            self.assertIn("torch", report["order"])
            self.assertLess(report["order"].index("torch"), report["order"].index("faiss"), report)

    def assert_no_pass(self, cli, *args, fakes=False):
        report = self.run_command(cli, *args, fakes=fakes)
        self.assertEqual([m for m in _PASS_ONLY if m in report["loaded"]], [], report)
        self.assert_torch_before_faiss(report)
        return report

    def assert_pass(self, cli, *args, run_id=None):
        """A pass command at ``info``: Lightning first imported by ``import_lightning``, and none of its INFO lines
        shown (an import after ``set_log_level`` without it prints 'GPU available: ...' through Lightning's own
        handler, 'INFO: ...', and through FoldMatch's)."""
        report = self.run_command(cli, *args, fakes=True, run_id=run_id)
        self.assertIn("lightning", report["loaded"])
        self.assertEqual(report["first_from"]["lightning"], "foldmatch.cli.args_utils._import_lightning", report)
        self.assert_torch_before_faiss(report)
        lines = report["stderr"].splitlines()
        self.assertEqual([line for line in lines if "GPU available" in line or line.startswith("INFO: ")], [],
                         report["stderr"][-3000:])
        return report

    def test_every_command(self):
        cpu = ("--accelerator", "cpu")
        for cli in ("fm-search", "fm-embedding", "inference"):
            with self.subTest(command=f"{cli} --help"):
                self.assertEqual(self.assert_no_pass(cli, "--help")["loaded"], [])
        with self.subTest(command="fm-search --version"):
            self.assertEqual(self.assert_no_pass("fm-search", "--version")["loaded"], [])

        # The FAISS commands, on chain embeddings.
        emb_db = self.path("emb/db")
        no_pass = [
            ("build embeddings", ("--embedding-folder", _RESOURCES / "chain_embeddings", "--output-db", emb_db)),
            ("stats", ("--db-path", emb_db)),
            ("query embedding", ("--db-path", emb_db, "--embedding-folder", _RESOURCES / "chain_embeddings",
                                 "--output-file", self.path("qemb.tsv"))),
            ("cluster", ("--db-path", emb_db, "--output-file", self.path("clusters.tsv"))),
            ("similarity-graph", ("--db-path", emb_db, "--output-file", self.path("graph.graphml"))),
        ]
        for command, args in no_pass:
            with self.subTest(command=f"fm-search {command}"):
                self.assert_no_pass("fm-search", *command.split(), *args)

        # A structure database (a pass), then the structure queries, which run none: ESM3 and the aggregator in
        # process (FoldMatch), and the structural Stage 2.
        struct_db = self.path("struct/db")
        with self.subTest(command="fm-search build structures --structure-store"):
            self.assert_pass("fm-search", "build", "structures", "--structure-folder", self.pdb, "--output-db",
                             struct_db, "--tmp-embedding-folder", self.path("tmp_structures"), *cpu,
                             "--structure-store")
        queries = [
            ("query structure", ("--query-structure", self.pdb / "1acb.cif", "--output-file", self.path("q1.tsv"))),
            ("query structure --scoring structure", ("--query-structure", self.pdb / "1acb.cif", "--output-file",
                                                     self.path("q2.tsv"), "--scoring", "structure")),
            ("query structures", ("--structure-folder", self.pdb, "--output-file", self.path("q3.tsv"))),
        ]
        for command, args in queries:
            with self.subTest(command=f"fm-search {command}"):
                self.assert_no_pass("fm-search", *command.split()[:2], *args, "--db-path", struct_db, *cpu,
                                    fakes=True)

        # The split sequence build with residue codes: step 1 runs the pass; step 2, the residue-code rebuild, the
        # database search and the seal (of a copy of the shards without their record) run none.
        shards, unsealed, split_db = self.path("shards"), self.tmp / "unsealed", self.path("split/db")
        with self.subTest(command="fm-search build sequences-embed"):
            self.assert_pass("fm-search", "build", "sequences-embed", "--fasta-file", self.fasta, "--output-db",
                             split_db, "--shards-folder", shards, "--residue-codes", *cpu, run_id="c7run")
        shutil.copytree(shards, unsealed)
        for record in unsealed.glob("*.run.json"):
            record.unlink()
        no_pass = [
            ("build", "sequences-index", "--fasta-file", self.fasta, "--output-db", split_db, "--from-shards", shards,
             "--residue-codes", "--no-cleanup-embeddings"),
            ("build", "residue-codes", self.path("split"), "db", "--from-shards", shards, "--force"),
            ("query", "db", "--query-db-path", split_db, "--subject-db-path", split_db, "--output-file",
             self.path("qdb.tsv")),
            ("build", "sequences-seal", "--fasta-file", self.fasta, "--from-shards", unsealed, "--run-id", "c7run"),
        ]
        for args in no_pass:
            with self.subTest(command=f"fm-search {args[0]} {args[1]}"):
                self.assert_no_pass("fm-search", *args)

        # The other sequence passes: the one-step build without residue codes, and the queries under each scoring
        # (esm-codes against the split build's database, which has residue codes).
        seq_db = self.path("seq/db")
        passes = [
            ("build sequences", ("--fasta-file", self.fasta, "--output-db", seq_db, "--tmp-embedding-folder",
                                 self.path("tmp_seq"))),
            ("query sequences --scoring blosum62", ("--db-path", seq_db, "--fasta-file", self.fasta,
                                                    "--tmp-embedding-folder", self.path("tmp_q1"), "--output-file",
                                                    self.path("qs1.tsv"))),
            ("query sequences --scoring esm-codes", ("--db-path", split_db, "--fasta-file", self.fasta,
                                                     "--tmp-embedding-folder", self.path("tmp_q2"), "--output-file",
                                                     self.path("qs2.tsv"))),
        ]
        for command, args in passes:
            with self.subTest(command=f"fm-search {command}"):
                self.assert_pass("fm-search", *command.split(), *args, *cpu)

        # The other two command-line tools: every command of fm-embedding, every step of inference on its own, and
        # complete-embedding, which runs three passes.
        fm_embedding = [
            ("from-structures", "residue", "--src-folder", self.pdb, "--output-folder", self.path("residue")),
            ("from-structures", "chain", "--src-folder", self.pdb, "--output-folder", self.path("e_chain")),
            ("from-structures", "assembly", "--src-folder", self.pdb, "--output-folder", self.path("e_asm")),
            ("from-sequences", "residue", "--fasta-file", self.fasta, "--output-folder", self.path("e_seq_res")),
            ("from-sequences", "chain", "--fasta-file", self.fasta, "--output-folder", self.path("e_seq_chain")),
        ]
        for args in fm_embedding:
            with self.subTest(command=f"fm-embedding {args[0]} {args[1]}"):
                self.assert_pass("fm-embedding", *args, *cpu)
        inference = [
            ("residue-embedding", "--src-file", self.path("chain.csv"), "--output-folder", self.path("i_res")),
            ("structure-embedding", "--src-file", self.path("chain.csv"), "--output-folder", self.path("i_struct")),
            ("chain-embedding", "--src-file", self.path("chain.csv"), "--res-embedding-location", self.path("i_res"),
             "--output-folder", self.path("i_chain")),
            ("assembly-embedding", "--src-file", self.path("assembly.csv"), "--res-embedding-location",
             self.path("i_res"), "--output-folder", self.path("i_asm")),
            ("complete-embedding", "--src-chain-file", self.path("chain.csv"), "--src-assembly-file",
             self.path("assembly.csv"), "--output-res-path", self.path("c_res"), "--output-chain-path",
             self.path("c_chain"), "--output-assembly-path", self.path("c_asm")),
        ]
        for args in inference:
            with self.subTest(command=f"inference {args[0]}"):
                self.assert_pass("inference", *args, *cpu)


if __name__ == "__main__":
    unittest.main()
