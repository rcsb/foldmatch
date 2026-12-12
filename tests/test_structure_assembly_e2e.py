"""P11 step 5 (W6, T §2.8): the assembly path of the structural Stage 2 end to end, with ESM3 on the CPU.

``fm-search build structures --granularity assembly --structure-store`` over FoldMatch's own test structures
(tests/resources/pdb: ``1acb-1``, ``2uzi-1``, each file's one assembly), then ``fm-search query structure
--query-structure 2uzi.cif --granularity assembly --scoring structure`` (the whole file, ``2uzi-0``). The query and
the entry ``2uzi-1`` hold the same chains, embedded by the same ESM3 on the same CPU, so their chains have identical
sequences and are mapped residue by residue: the first hit is ``2uzi-1``, status ``ok``, three chain pairs and a
TM-score above 0.95. Real ESM3 weights and the esm-codes-s8 bundle (skipped only offline without a cached bundle).
"""
import tempfile
import unittest
from pathlib import Path

from huggingface_hub import constants as hf_constants
from typer.testing import CliRunner

from foldmatch.search.scoring_system import BundleUnavailableError
from foldmatch.structural import system as S

_PDB = Path(__file__).parent / "resources" / "pdb"
SYSTEM = S.get(S.DEFAULT_STRUCTURE_CODES)
FIELDS = ["query", "target", "embscore", "tm", "qtm", "ttm", "n_aligned", "n_chain_pairs", "status"]
ENTRIES = ["1acb-1", "2uzi-1"]
STATUSES = {"ok", "empty", "timeout", "error"}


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


class RealEsm3AssemblyTest(unittest.TestCase):
    """ESM3 on CPU: build an assembly database with --structure-store, then query structure --scoring structure."""

    def test_end_to_end(self):
        from foldmatch.structural.store import StructureStore
        _bundle_files()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            db = str(tmp / "db")
            (tmp / "emb").mkdir()
            r = CliRunner().invoke(_app(), ["build", "structures", "--structure-folder", str(_PDB), "--output-db", db,
                                            "--tmp-embedding-folder", str(tmp / "emb"), "--granularity", "assembly",
                                            "--structure-store", "--accelerator", "cpu", "--cleanup-embeddings"])
            self.assertEqual(r.exit_code, 0, r.output)
            with StructureStore.from_db_path(db) as store:
                self.assertEqual(store.granularity, "assembly")
                self.assertEqual(store.manifest()["entries"], len(ENTRIES))
                records = store.get(ENTRIES)
            self.assertEqual(len(records["1acb-1"]), 2)
            self.assertEqual(len(records["2uzi-1"]), 3)
            out = tmp / "hits.tsv"
            r = CliRunner().invoke(_app(), ["query", "structure", "--db-path", db, "--query-structure",
                                            str(_PDB / "2uzi.cif"), "--output-file", str(out), "--granularity",
                                            "assembly", "--scoring", "structure", "--accelerator", "cpu",
                                            "--format-mode", "tsv"])
            self.assertEqual(r.exit_code, 0, r.output)
            rows = _read(out)
        self.assertEqual(rows[0], FIELDS)
        hits = [dict(zip(FIELDS, row)) for row in rows[1:]]
        self.assertEqual({h["query"] for h in hits}, {"2uzi-0"})
        self.assertEqual(sorted(h["target"] for h in hits), ENTRIES)             # every entry is a candidate
        self.assertLessEqual({h["status"] for h in hits}, STATUSES)
        first = hits[0]
        self.assertEqual(first["target"], "2uzi-1")
        self.assertEqual(first["status"], "ok")
        self.assertEqual(first["n_chain_pairs"], "3")
        self.assertGreater(float(first["tm"]), 0.95)
        self.assertEqual(float(first["tm"]), max(float(first["qtm"]), float(first["ttm"])))
        self.assertGreater(int(first["n_aligned"]), 0)


if __name__ == "__main__":
    unittest.main()
