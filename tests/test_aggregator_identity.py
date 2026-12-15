"""P10 (FoldMatch 0.16.0, D2): vectors record the aggregator that computed them, and vectors of another aggregator (or
of FoldMatch 0.15.0 or earlier, which records none) are refused where they would be compared with this FoldMatch's.

Databases record it in their ``.metadata`` (every build; a subset copies its parent's); Parquet files of chain vectors
in their schema metadata (fm-embedding's output, a split build's shards). ``query``, ``cluster`` and
``similarity-graph`` refuse a database that does not record the pinned aggregator; ``stats`` shows it. Pre-computed
files that record none (.pt, .csv, older Parquet) are read as the pinned aggregator's, with one warning."""
import logging
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# As the commands run: foldmatch first (on macOS it sets KMP_DUPLICATE_LIB_OK: torch and FAISS each bring a libomp),
# then torch before FAISS.
import foldmatch  # noqa: F401
import torch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from typer.testing import CliRunner

from foldmatch import aggregator_identity
from foldmatch.cli import search
from foldmatch.search import split_run
from foldmatch.search.faiss_database import FaissEmbeddingDatabase
from foldmatch.search.residue_shards import BASE_FIELDS, shard_schema
from foldmatch.types.api_types import IndexType
from foldmatch.utils import model
from foldmatch.utils.data import stream_embeddings
from foldmatch.writer.batch_writer import ParquetBatchWriter

_OTHER = "0dc20e4fb5f5767bd1c30c9e67b011186c2c68d8eef596ffad121388c567b687"  # P, the aggregator of 0.15.0


def _vectors(n=6, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    return [f"c{i}.A" for i in range(n)], rng.standard_normal((n, dim)).astype(np.float32)


def _set_recorded(db: Path, value=None, *, drop=False):
    """Rewrite a database's .metadata as another aggregator's (``value``) or as 0.15.0's (``drop``: no key)."""
    path = Path(f"{db}.metadata")
    metadata = pickle.loads(path.read_bytes())
    if drop:
        metadata.pop(aggregator_identity.DB_KEY)
    else:
        metadata[aggregator_identity.DB_KEY] = value
    path.write_bytes(pickle.dumps(metadata))


class AggregatorIdentityTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(mock.patch.object(search, "set_log_level"))

    def build(self, name="db"):
        folder = self.root / name
        db = FaissEmbeddingDatabase(folder, "db")
        ids, vectors = _vectors()
        db.create_database([(ids, vectors)], index_type=IndexType.flat)
        return folder / "db"

    def embeddings(self, name="emb"):
        """A folder with fm-embedding's Parquet output of the chains of :func:`_vectors`."""
        folder = self.root / name
        folder.mkdir()
        ids, vectors = _vectors()
        writer = ParquetBatchWriter(str(folder), "inference")
        trainer = SimpleNamespace(global_rank=0)
        writer.write_on_batch_end(trainer, None, (list(torch.from_numpy(vectors)), ids), None, None, 0, 0)
        writer.on_predict_end(trainer, None)
        return folder

    def invoke(self, *args):
        return CliRunner().invoke(search.app, [str(a) for a in args])

    # ---------------------------------------------------------------------------------------------------------------
    def test_the_pin_is_po43(self):
        self.assertEqual(aggregator_identity.current(), model.AGGREGATOR_SHA256)
        self.assertEqual(model.FILE_NAME, "rcsb-embedding-model-po43.pt")

    def test_a_build_records_the_pinned_aggregator_and_loads(self):
        db = self.build()
        metadata = pickle.loads(Path(f"{db}.metadata").read_bytes())
        self.assertEqual(metadata[aggregator_identity.DB_KEY], model.AGGREGATOR_SHA256)
        loaded = FaissEmbeddingDatabase(db.parent, "db")
        loaded.load_database()
        self.assertEqual(loaded.aggregator_sha256, model.AGGREGATOR_SHA256)

    def test_a_database_of_0_15_or_of_another_aggregator_is_refused(self):
        for label, kwargs, words in (("old", {"drop": True}, "records no aggregator: it was built by FoldMatch 0.15.0"),
                                     ("other", {"value": _OTHER}, f"was built with aggregator {_OTHER[:12]}")):
            with self.subTest(label):
                db = self.build(label)
                _set_recorded(db, **kwargs)
                loaded = FaissEmbeddingDatabase(db.parent, "db")
                with self.assertRaises(aggregator_identity.AggregatorMismatchError) as cm:
                    loaded.load_database()
                self.assertIn(words, str(cm.exception))
                self.assertIn("rebuild it with this FoldMatch", str(cm.exception))
                self.assertIsNone(loaded.index)  # refused before the index is read
                loaded.load_database(check_aggregator=False)  # stats' load
                self.assertEqual(loaded.aggregator_sha256, kwargs.get("value"))

    def test_the_commands_refuse_an_old_database_and_stats_shows_it(self):
        db = self.build()
        _set_recorded(db, None, drop=True)
        queries = self.embeddings()
        out = self.root / "out"
        for args in (("query", "embedding", "--db-path", db, "--embedding-folder", queries, "--output-file",
                      out / "hits.tsv"),
                     ("query", "db", "--subject-db-path", self.build("subject"), "--query-db-path", db,
                      "--output-file", out / "hits2.tsv"),
                     ("cluster", "--db-path", db, "--output-file", out / "clusters.tsv"),
                     ("similarity-graph", "--db-path", db, "--output-file", out / "graph.tsv")):
            with self.subTest(args[:2]):
                result = self.invoke(*args)
                self.assertEqual(result.exit_code, 1, f"{args}: {result.output} {result.exception!r}")
                self.assertIsInstance(result.exception, aggregator_identity.AggregatorMismatchError)
        with self.assertLogs("root", "INFO") as logs:
            result = self.invoke("stats", "--db-path", db)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(any("Aggregator:       not recorded (built by FoldMatch 0.15.0 or earlier)  (not this "
                            "FoldMatch's: rebuild it)" in line for line in logs.output), logs.output)

    def test_a_subset_copies_the_parents_aggregator(self):
        db = self.build()
        parent = FaissEmbeddingDatabase(db.parent, "db")
        parent.load_database()
        subset = parent.subset(np.array([0, 2, 4]), self.root / "sub", "reps")
        self.assertEqual(subset.aggregator_sha256, model.AGGREGATOR_SHA256)
        metadata = pickle.loads((self.root / "sub" / "reps.metadata").read_bytes())
        self.assertEqual(metadata[aggregator_identity.DB_KEY], model.AGGREGATOR_SHA256)

    def test_parquet_vectors_record_the_aggregator(self):
        folder = self.embeddings()
        metadata = pq.read_schema(folder / "inference-0.parquet").metadata
        self.assertEqual(aggregator_identity.from_parquet_metadata(metadata), model.AGGREGATOR_SHA256)
        self.assertEqual(shard_schema(None).metadata, aggregator_identity.parquet_metadata())

    def test_embedding_files_of_another_aggregator_are_refused(self):
        folder = self.root / "other"
        folder.mkdir()
        ids, vectors = _vectors()
        table = pa.table({"id": ids, "embedding": [list(map(float, v)) for v in vectors]},
                         schema=pa.schema(list(BASE_FIELDS), metadata={aggregator_identity.META_AGGREGATOR:
                                                                       _OTHER.encode()}))
        pq.write_table(table, folder / "x.parquet")
        with self.assertRaises(aggregator_identity.AggregatorMismatchError) as cm:
            list(stream_embeddings(folder))
        self.assertIn(f"x.parquet was built with aggregator {_OTHER[:12]}", str(cm.exception))

    def test_files_without_a_record_are_read_with_one_warning(self):
        folder = self.root / "plain"
        folder.mkdir()
        ids, vectors = _vectors(3)
        for i, v in zip(ids, vectors):
            torch.save(torch.from_numpy(v), folder / f"{i}.pt")
        pq.write_table(pa.table({"id": ["old.A"], "embedding": [list(map(float, vectors[0]))]}), folder / "old.parquet")
        with self.assertLogs("foldmatch.utils.data", "WARNING") as logs:
            got = [i for batch_ids, _ in stream_embeddings(folder) for i in batch_ids]
        self.assertEqual(sorted(got), sorted(ids + ["old.A"]))
        self.assertEqual(len(logs.output), 1)
        self.assertIn("4 of the 4 embedding file(s) do not record the aggregator", logs.output[0])
        # fm-embedding's own Parquet output records it: no warning
        with self.assertNoLogs("foldmatch.utils.data", "WARNING"):
            list(stream_embeddings(self.embeddings("recorded")))

    def test_split_build_shards_of_0_15_are_refused(self):
        folder = self.root / "shards"
        folder.mkdir()
        ids, vectors = _vectors()
        rows = {"id": ids, "embedding": [list(map(float, v)) for v in vectors]}
        pq.write_table(pa.table(rows, schema=shard_schema(None)), folder / "emb_new-0.parquet")
        split_run.check_plain_footers([folder / "emb_new-0.parquet"])
        pq.write_table(pa.table(rows, schema=pa.schema(list(BASE_FIELDS))), folder / "emb_old-0.parquet")
        with self.assertRaises(aggregator_identity.AggregatorMismatchError) as cm:
            split_run.check_plain_footers([folder / "emb_old-0.parquet"])
        self.assertIn("emb_old-0.parquet records no aggregator", str(cm.exception))
        self.assertIn("embed the sequences again with this FoldMatch", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
