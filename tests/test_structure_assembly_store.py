"""P11 step 5 (W1): assembly structure records in the structure store (store v2) and their build.

The store tests use synthetic assembly payloads; the module and build tests run the real esm-codes-s8 head on fake
ESM3 rows and the fake masked-mean aggregator (tests/structure_fakes.py), through the library (the assembly inference
``predict`` and :class:`EmbeddingComputer`; the CLI build is W3's test). The bundle tests skip only offline without a
cached bundle.

Fixtures (tests/test_assembly_structures.py): 1acb with one assembly of two copies of its chains (mmCIF, PDB), and
1acb without assemblies (a whole-file entry ``<stem>-0``). 1acb's protein chains: A (241 residues, entity 1) and B (63
residues, entity 2), so ``min_res_n=100`` embeds A only while the store keeps both (A2).
"""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from biotite.structure.io.pdbx import CIFCategory, CIFFile
from huggingface_hub import constants as hf_constants

from foldmatch.search.residue_shards import (ASSEMBLY_STRUCTURE_RECORD, STRUCTURE_RECORD, ResidueShardError,
                                             large_binary_array, shard_schema)
from foldmatch.search.scoring_system import BundleUnavailableError
from foldmatch.structural import system as S
from foldmatch.structural.records import (AssemblyChainInfo, ChainGeometry, pack, pack_assembly, unpack,
                                          unpack_assembly)
from foldmatch.structural.store import (GRANULARITY_ASSEMBLY, GRANULARITY_CHAIN, IDX_FORMAT, MANIFEST_VERSION,
                                        IncompatibleStructureStoreError, StructureStore, StructureStoreError,
                                        iter_structure_records)
from foldmatch.types.api_types import Accelerator, Granularity, SrcLocation, StructureFormat
from foldmatch.utils.data import chain_vector, collate_seq_embeddings
from structure_fakes import MaskedMeanAggregator, assembly_build_patches, fake_rows
from test_assembly_structures import _no_assemblies, _two_copies, _two_copies_pdb

SYSTEM = S.get(S.DEFAULT_STRUCTURE_CODES)
DIM = 16


def _bundle_files():
    try:
        return S.get_bundle(SYSTEM)
    except BundleUnavailableError as e:
        if hf_constants.HF_HUB_OFFLINE:
            raise unittest.SkipTest(f"offline and the esm-codes-s8 bundle is not cached: {e}")
        raise


def _sha1(seq):
    return hashlib.sha1(seq.encode()).digest()


def _chain(name, copy, entity, n=6, missing=(1,), seed=0, dim=DIM):
    """One synthetic chain: (FMSR payload, info, vector, seq_sha1) as pack_assembly takes it."""
    rng = np.random.default_rng(seed)
    ca = rng.normal(size=(n, 3)).astype(np.float32) * 10
    ca[list(missing)] = np.nan
    geometry = ChainGeometry(name=name, res_id=np.arange(1, n + 1, dtype=np.int32),
                             ins_code=np.array([" "] * n, dtype="U1"), ca=ca)
    codes = rng.integers(0, 256, (n, 8), dtype=np.uint8)
    seq = ("ACDEFGHIKLMNPQRSTVWY" * 10)[seed:seed + n]
    info = AssemblyChainInfo(geometry=geometry, copy=copy, entity=entity, entity_seq_id="s" + seq[:12].lower(),
                             embedded=True, n_res=n)
    return pack(codes, geometry, seq), info, rng.normal(size=dim).astype(np.float32), _sha1(seq)


def _entry(seed=0, dim=DIM, zero_ca=False):
    """An entry of 2 chains x 2 copies (copy-major, as assembly_chains orders them); with zero_ca, B has no CA."""
    chains = []
    for copy in (0, 1):
        chains.append(_chain("A", copy, "1", n=7, missing=(2,), seed=seed, dim=dim))
        chains.append(_chain("B", copy, "2", n=4, missing=(0, 1, 2, 3) if zero_ca else (), seed=seed + 1, dim=dim))
    payload = pack_assembly(chains)
    return payload, chains, hashlib.sha1(b"".join(c[3] for c in chains)).digest()


class AssemblyStoreTest(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = StructureStore(self.tmp, "db")
        self.entries = {f"e{i}-1": _entry(seed=i, zero_ca=i == 2) for i in range(4)}

    def _batches(self, entries=None, split=3):
        items = list((entries or self.entries).items())
        for k in range(0, len(items), split):
            chunk = items[k:k + split]
            yield [i for i, _ in chunk], [e[0] for _, e in chunk], [e[2] for _, e in chunk]

    def _files(self):
        return sorted(p.name for p in self.tmp.iterdir())

    def _build(self, entries=None):
        self.store.create(self._batches(entries), SYSTEM, build={"run_id": "r1", "min_res_n": 10},
                          granularity=GRANULARITY_ASSEMBLY)
        return self.store.validate(list(entries or self.entries)[::-1])

    def test_round_trip(self):
        manifest = self._build()
        self.assertEqual(manifest["manifest_version"], MANIFEST_VERSION)
        self.assertEqual(manifest["granularity"], "assembly")
        self.assertEqual((manifest["entries"], manifest["chains"]), (4, 16))
        self.assertEqual(manifest["faiss_entries"], 4)
        self.assertEqual(manifest["vector_dim"], DIM)
        self.assertEqual(manifest["build"]["min_res_n"], 10)
        self.assertEqual((self.store.granularity, self.store.vector_dim), ("assembly", DIM))
        self.assertEqual(self.store.check_compatible(), SYSTEM)
        got = self.store.get(["e2-1", "e0-1"])
        for key in ("e2-1", "e0-1"):
            payload, chains, _ = self.entries[key]
            want = unpack_assembly(payload, 8)
            self.assertEqual([(r.name, r.copy) for r in got[key]], [("A", 0), ("B", 0), ("A", 1), ("B", 1)])
            for rec, (want_rec, _), (_, info, vector, _) in zip(got[key], want, chains):
                for field in ("codes", "row_ca", "ca", "res_id"):
                    np.testing.assert_array_equal(getattr(rec, field), getattr(want_rec, field))
                self.assertEqual((rec.name, rec.copy, rec.entity, rec.entity_seq_id, rec.sequence, rec.ins_code),
                                 (info.geometry.name, info.copy, info.entity, info.entity_seq_id, want_rec.sequence,
                                  want_rec.ins_code))
                self.assertEqual(rec.vector.dtype, np.float32)
                self.assertEqual(rec.vector.tobytes(), vector.tobytes())
        # the chain without a CA atom is stored (the engine drops it when it loads the entry)
        self.assertEqual([r.n_ca for r in got["e2-1"]], [6, 0, 6, 0])
        self.assertEqual(manifest["ca_residues"], sum(r.n_ca for e in self.store.get(list(self.entries)).values()
                                                      for r in e))
        self.store.close()

    def test_idx_schema(self):
        self._build()
        conn = sqlite3.connect(str(self.store.idx_path))
        try:
            columns = [r[1] for r in conn.execute("PRAGMA table_info(chains)")]
            ords = conn.execute("SELECT ord FROM chains WHERE entry = 'e1-1' ORDER BY ord").fetchall()
            meta = dict(conn.execute("SELECT key, value FROM meta"))
            unique = [[c[2] for c in conn.execute(f"PRAGMA index_info('{index[1]}')")]
                      for index in conn.execute("PRAGMA index_list(chains)") if index[2]]
            # a second row for an entry's (name, copy), at a new ord: the UNIQUE constraint refuses it
            row = conn.execute("SELECT * FROM chains WHERE entry = 'e1-1' AND ord = 0").fetchone()
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(f"INSERT INTO chains VALUES ({', '.join('?' * len(row))})", (row[0], 99) + row[2:])
        finally:
            conn.close()
        self.assertEqual(columns, ["entry", "ord", "name", "copy", "entity", "entity_seq_id", "offset", "n_rows",
                                   "n_ca", "sequence", "ins_code", "seq_sha1", "vector"])
        self.assertIn(["entry", "name", "copy"], unique)
        self.assertEqual([o for (o,) in ords], [0, 1, 2, 3])
        self.assertEqual(meta["store_format"], IDX_FORMAT)
        self.assertEqual(IDX_FORMAT, "foldmatch-structure-store-idx/2")

    def test_refusals_leave_no_store(self):
        payload, chains, digest = _entry(seed=9)
        other_dim = _entry(seed=10, dim=DIM + 1)
        chain_payload = _chain("A", 0, "1")[0]
        dup = pack_assembly(chains[:2])
        dup = dup[:8] + (4).to_bytes(4, "little") + dup[12:]  # n_chains 4, then the two chains twice
        dup = dup + dup[16:]
        cases = (
            ("empty", {**self.entries, "bad-1": (b"", None, digest)},
             "1 entry\\(ies\\) have no structure record.*bad-1"),
            ("digest", {**self.entries, "x-1": (payload, chains, b"\0" * 20)}, "x-1: its seq_sha1"),
            ("dimension", {**self.entries, "x-1": other_dim}, f"x-1: chain vectors of dimension {DIM + 1}"),
            ("chain payload", {"x-1": (chain_payload, None, digest)}, "x-1: not a version-1 assembly"),
            ("repeated chain", {"x-1": (dup, None, hashlib.sha1(b"".join(c[3] for c in chains[:2] * 2)).digest())},
             "chain A twice"),
        )
        for what, entries, words in cases:
            with self.subTest(what=what):
                with self.assertRaisesRegex(StructureStoreError, words):
                    self.store.create(self._batches(entries), SYSTEM, granularity=GRANULARITY_ASSEMBLY)
                self.assertEqual(self._files(), [])

        def twice():
            yield from self._batches()
            yield from self._batches()
        with self.assertRaisesRegex(StructureStoreError, "duplicate entry id"):
            self.store.create(twice(), SYSTEM, granularity=GRANULARITY_ASSEMBLY)
        self.assertEqual(self._files(), [])
        with self.assertRaisesRegex(StructureStoreError, "not a version-1 structure record"):
            self.store.create(self._batches(), SYSTEM)  # assembly payloads in a chain store
        self.assertEqual(self._files(), [])
        with self.assertRaisesRegex(ValueError, "unknown granularity"):
            self.store.create(self._batches(), SYSTEM, granularity="domain")

    def test_validation_counts_entries(self):
        self.store.create(self._batches(), SYSTEM, granularity=GRANULARITY_ASSEMBLY)
        with self.assertRaisesRegex(StructureStoreError, "without a FAISS id"):
            self.store.validate(list(self.entries)[:-1])
        self.assertEqual(self._files(), [])

    def test_earlier_and_unknown_stores_are_refused(self):
        self._build()
        original = self.store.manifest_path.read_text()
        for key, value, words in (("manifest_version", 1, "version-1 structure store.*rebuild the database"),
                                  ("manifest_version", 3, "not a version-2 structure store"),
                                  ("manifest_version", "2", "not a version-2 structure store"),
                                  ("granularity", "domain", "unknown granularity 'domain'"),
                                  ("kind", "other", "not a structure store")):
            with self.subTest(key=key, value=value):
                m = json.loads(original)
                m[key] = value
                self.store.manifest_path.write_text(json.dumps(m))
                with self.assertRaisesRegex(IncompatibleStructureStoreError, words):
                    StructureStore(self.tmp, "db").check_compatible()
                with self.assertRaisesRegex(IncompatibleStructureStoreError, words):
                    StructureStore(self.tmp, "db").get(["e0-1"])


class AssemblyShardTest(unittest.TestCase):

    def _shard(self, path, kind, payloads, digests=None):
        schema = shard_schema(kind, SYSTEM)
        ids = [f"s{i}-1" for i in range(len(payloads))]
        table = pa.table({"id": ids, "embedding": [[0.0] * 4] * len(ids), kind: large_binary_array(payloads),
                          "seq_sha1": digests or [b"\0" * 20] * len(ids)}, schema=schema)
        pq.write_table(table, path)
        return ids

    def test_assembly_shards_roundtrip_into_a_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            entries = [_entry(seed=i) for i in range(3)]
            ids = self._shard(tmp / "emb_r-0.parquet", ASSEMBLY_STRUCTURE_RECORD, [e[0] for e in entries],
                              [e[2] for e in entries])
            batches = list(iter_structure_records([tmp / "emb_r-0.parquet"], SYSTEM, ASSEMBLY_STRUCTURE_RECORD))
            self.assertEqual(batches[0].ids, ids)
            self.assertEqual([bytes(p) for p in batches[0].payloads], [e[0] for e in entries])
            store = StructureStore(tmp, "db")
            store.create(iter_structure_records([tmp / "emb_r-0.parquet"], SYSTEM, kind=ASSEMBLY_STRUCTURE_RECORD),
                         SYSTEM, granularity=GRANULARITY_ASSEMBLY)
            self.assertEqual(store.validate(ids)["chains"], 12)
            store.close()

    def test_kinds_are_not_mixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._shard(tmp / "emb_c-0.parquet", STRUCTURE_RECORD, [_chain("A", 0, "1")[0]])
            self._shard(tmp / "emb_a-0.parquet", ASSEMBLY_STRUCTURE_RECORD, [_entry()[0]])
            with self.assertRaisesRegex(ResidueShardError, "not assembly_structure_record"):
                list(iter_structure_records([tmp / "emb_c-0.parquet"], SYSTEM, ASSEMBLY_STRUCTURE_RECORD))
            with self.assertRaisesRegex(ResidueShardError, "not structure_record"):
                list(iter_structure_records([tmp / "emb_a-0.parquet"], SYSTEM))
            with self.assertRaisesRegex(ResidueShardError, "mixed embedding shards"):
                iter_structure_records([tmp / "emb_c-0.parquet", tmp / "emb_a-0.parquet"], SYSTEM)
            with self.assertRaisesRegex(ValueError, "unknown structure record kind"):
                iter_structure_records([tmp / "emb_a-0.parquet"], SYSTEM, "residue_codes")


class AssemblyModuleTest(unittest.TestCase):
    """AssemblyCompleteModule's record pass: the real S8 head on fake ESM3 rows, the fake aggregator."""

    @classmethod
    def setUpClass(cls):
        cls.head = S.load_head(SYSTEM, files=_bundle_files())
        cls.tmp = Path(tempfile.mkdtemp())
        cls.path = _two_copies(cls.tmp)

    def _items(self, records, min_res_n=100, **kwargs):
        from foldmatch.dataset.esm_assembly_from_structure import EsmAssemblyFromStructure
        return list(EsmAssemblyFromStructure([("1acb", str(self.path), "1acb")], SrcLocation.stream,
                                             min_res_n=min_res_n, records=records, **kwargs))

    def _module(self, **kwargs):
        from foldmatch.modules.assembly_complete_module import AssemblyCompleteModule
        return AssemblyCompleteModule(Mock(), MaskedMeanAggregator(), **kwargs)

    def _step(self, module, items, rows=None):
        rows = rows or (lambda _m, prot: fake_rows(prot.sequence))
        with patch("foldmatch.modules.assembly_complete_module.per_residue_embedding", side_effect=rows):
            return module.predict_step(items, 0)

    def test_records_match_the_plain_pass_and_the_head(self):
        plain = self._step(self._module(), self._items(False))
        items = self._items(True)
        module = self._module(residue_head=self.head, residue_output=ASSEMBLY_STRUCTURE_RECORD)
        emb, names, payloads, digests = self._step(module, items)
        self.assertEqual(names, plain[1])
        self.assertEqual(names, ("1acb-1",))
        self.assertEqual(emb.numpy().tobytes(), plain[0].numpy().tobytes())  # the Stage-1 vector, A's copies only
        (chains, _), = items
        records = unpack_assembly(payloads[0], 8)
        self.assertEqual([(r.name, r.copy, r.entity) for r, _ in records],
                         [("A", 0, "1"), ("B", 0, "2"), ("A", 1, "1"), ("B", 1, "2")])
        for (rec, digest), (protein, info) in zip(records, chains):
            rows = fake_rows(protein.sequence)
            np.testing.assert_array_equal(rec.codes, self.head.encode_target(rows[1:-1]).numpy())
            self.assertEqual(rec.vector.tobytes(), chain_vector(MaskedMeanAggregator(), rows).numpy().tobytes())
            self.assertEqual(rec.entity_seq_id, info.entity_seq_id)
            self.assertEqual(rec.sequence, protein.sequence)
            self.assertEqual(digest, _sha1(protein.sequence))
            np.testing.assert_array_equal(rec.ca, info.geometry.ca[np.isfinite(info.geometry.ca).all(1)])
        self.assertEqual(digests[0], hashlib.sha1(b"".join(d for _, d in records)).digest())
        self.assertEqual(module.residue_failures, 0)

    def test_a_chain_that_cannot_be_recorded_empties_its_entry(self):
        items = self._items(True)
        module = self._module(residue_head=self.head, residue_output=ASSEMBLY_STRUCTURE_RECORD)
        short = items[0][0][1][0].sequence  # chain B: its rows miss EOS

        def rows(_m, prot):
            out = fake_rows(prot.sequence)
            return out[:-1] if prot.sequence == short else out
        emb, names, payloads, digests = self._step(module, items, rows)
        self.assertEqual(payloads, (b"",))
        self.assertEqual(module.residue_failures, 1)
        self.assertEqual(module.residue_failed_ids, ["1acb-1"])
        self.assertEqual(len(digests[0]), 20)
        self.assertEqual(tuple(emb.shape), (1, 1536))

    def test_max_res_n(self):
        """The record and the embedding stop at the same chain, the embedding a plain pass gives; B (under min_res_n)
        is recorded where it comes before that chain, and never counted. The dataset and the module agree: a module
        given every chain stops where the dataset does. A has 243 rows."""
        everything = self._items(True)
        for max_res_n, kept in ((1, 1), (242, 1), (243, 3), (308, 3), (485, 3), (486, 4), (10 ** 9, 4)):
            with self.subTest(max_res_n=max_res_n):
                plain = self._step(self._module(max_res_n=max_res_n), self._items(False, max_res_n=max_res_n))
                items = self._items(True, max_res_n=max_res_n)
                self.assertEqual(len(items[0][0]), kept)
                module = self._module(max_res_n=max_res_n, residue_head=self.head,
                                      residue_output=ASSEMBLY_STRUCTURE_RECORD)
                got = [self._step(module, given) for given in (items, everything)]
                self.assertEqual(module.residue_failures, 0)
                for emb, names, payloads, digests in got:
                    self.assertEqual(emb.numpy().tobytes(), plain[0].numpy().tobytes())
                    records = unpack_assembly(payloads[0], 8)
                    self.assertEqual([(r.name, r.copy) for r, _ in records],
                                     [("A", 0), ("B", 0), ("A", 1), ("B", 1)][:kept])
                    self.assertEqual(digests[0], hashlib.sha1(b"".join(d for _, d in records)).digest())
                self.assertEqual(got[0][2:], got[1][2:])

    def test_record_pass_refusals(self):
        with self.assertRaisesRegex(ValueError, "go together"):
            self._module(residue_output=ASSEMBLY_STRUCTURE_RECORD)


def _patched():
    stack = ExitStack()
    for p in assembly_build_patches():
        stack.enter_context(p)
    return stack


def _no_ca_chain_b(folder: Path) -> Path:
    """1acb without assemblies and without chain B's CA atoms: B is stored with n_ca 0."""
    path = _no_assemblies(folder, "1acb_noca")
    cif = CIFFile.read(str(path))
    site = cif.block["atom_site"]
    keep = ~((site["label_asym_id"].as_array(str) == "B") & (site["label_atom_id"].as_array(str) == "CA"))
    cif.block["atom_site"] = CIFCategory({k: site[k].as_array(str)[keep] for k in site.keys()})
    cif.write(str(path))
    return path


class AssemblyBuildTest(unittest.TestCase):
    """A library-level assembly store build (EmbeddingComputer, fake rows, the real head) round-trips: the store holds
    every chain of every entry as the records pass made it; the shard embeddings are the plain pass's."""

    @classmethod
    def setUpClass(cls):
        _bundle_files()
        cls.tmp = Path(tempfile.mkdtemp())
        cls.src = cls.tmp / "src"
        cls.src.mkdir()
        _two_copies(cls.src)
        _no_assemblies(cls.src, "1acb_noasm")
        _no_ca_chain_b(cls.src)
        from foldmatch.search.embedding_computer import EmbeddingComputer
        with _patched():
            (cls.tmp / "emb").mkdir()
            cls.computer = EmbeddingComputer(embedding_folder=cls.tmp / "emb")
            cls.computer.compute_from_structures(structure_folder=cls.src, granularity=Granularity.assembly,
                                                 min_res=100, accelerator=Accelerator.cpu, structure_system=SYSTEM)
        cls.shards = cls.computer.shard_files()
        cls.table = pa.concat_tables([pq.read_table(p) for p in cls.shards])
        cls.store = StructureStore(cls.tmp, "db")
        cls.store.create(iter_structure_records(cls.shards, SYSTEM, kind=ASSEMBLY_STRUCTURE_RECORD), SYSTEM,
                         build={"min_res_n": 100}, granularity=GRANULARITY_ASSEMBLY)
        cls.manifest = cls.store.validate(cls.table.column("id").to_pylist())
        cls.head = S.load_head(SYSTEM, files=_bundle_files())

    @classmethod
    def tearDownClass(cls):
        cls.store.close()
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _dataset_chains(self, path, fmt=StructureFormat.mmcif):
        from foldmatch.dataset.esm_assembly_from_structure import EsmAssemblyFromStructure
        return {entry: chains for chains, entry in EsmAssemblyFromStructure(
            [(path.stem, str(path), path.stem)], SrcLocation.stream, structure_format=fmt, min_res_n=100,
            records=True)}

    def test_entries_and_counts(self):
        ids = sorted(self.table.column("id").to_pylist())
        self.assertEqual(ids, ["1acb-1", "1acb_noasm-0", "1acb_noca-0"])
        self.assertEqual((self.manifest["entries"], self.manifest["chains"]), (3, 8))
        self.assertEqual(self.manifest["granularity"], "assembly")
        self.assertEqual(self.manifest["vector_dim"], 1536)
        self.assertEqual(self.table.schema.field(ASSEMBLY_STRUCTURE_RECORD).type, pa.large_binary())

    def test_store_holds_what_the_dataset_made(self):
        records = self.store.get(["1acb-1", "1acb_noasm-0", "1acb_noca-0"])
        self.assertEqual([(r.name, r.copy) for r in records["1acb-1"]], [("A", 0), ("B", 0), ("A", 1), ("B", 1)])
        self.assertEqual([(r.name, r.copy) for r in records["1acb_noasm-0"]], [("A", 0), ("B", 0)])
        self.assertEqual([r.n_ca for r in records["1acb_noca-0"]], [241, 0])
        for stem, entry in (("1acb", "1acb-1"), ("1acb_noasm", "1acb_noasm-0"), ("1acb_noca", "1acb_noca-0")):
            chains = self._dataset_chains(self.src / f"{stem}.cif")[entry]
            self.assertEqual(len(chains), len(records[entry]))
            for rec, (protein, info) in zip(records[entry], chains):
                with self.subTest(entry=entry, chain=(rec.name, rec.copy)):
                    rows = fake_rows(protein.sequence)
                    want = unpack(pack(self.head.encode_target(rows[1:-1]).numpy(), info.geometry,
                                       protein.sequence), 8)
                    for field in ("codes", "row_ca", "ca", "res_id"):
                        np.testing.assert_array_equal(getattr(rec, field), getattr(want, field))
                    self.assertEqual((rec.name, rec.copy, rec.entity, rec.entity_seq_id, rec.sequence, rec.ins_code),
                                     (info.geometry.name, info.copy, info.entity, info.entity_seq_id,
                                      protein.sequence, want.ins_code))
                    self.assertEqual(rec.vector.tobytes(),
                                     chain_vector(MaskedMeanAggregator(), rows).numpy().tobytes())

    def test_stage1_vectors_are_the_embedded_chains_only(self):
        # min_res 100: A (241) is embedded, B (63) is not, though the store keeps it (A2)
        embeddings = dict(zip(self.table.column("id").to_pylist(), self.table.column("embedding").to_pylist()))
        for entry, stem in (("1acb-1", "1acb"), ("1acb_noasm-0", "1acb_noasm")):
            chains = self._dataset_chains(self.src / f"{stem}.cif")[entry]
            rows = torch.cat([fake_rows(p.sequence) for p, info in chains if info.embedded])
            want = MaskedMeanAggregator()(*collate_seq_embeddings([rows]))[0]
            np.testing.assert_array_equal(np.asarray(embeddings[entry], np.float32), want.numpy())

    def test_plain_pass_gives_the_same_embeddings(self):
        from foldmatch.inference.assembly_complete_inference import predict
        from foldmatch.types.api_types import OutFormat
        with tempfile.TemporaryDirectory() as out, _patched():
            predict([(p.stem, str(p), p.stem) for p in sorted(self.src.glob("*.cif"))], SrcLocation.stream,
                    min_res_n=100, out_folder=Path(out), out_format=OutFormat.parquet, out_name="plain",
                    accelerator=Accelerator.cpu, return_predictions=False)
            plain = pq.read_table(Path(out) / "plain-0.parquet")
        self.assertEqual(plain.column_names, ["id", "embedding"])
        got = dict(zip(self.table.column("id").to_pylist(), self.table.column("embedding").to_pylist()))
        want = dict(zip(plain.column("id").to_pylist(), plain.column("embedding").to_pylist()))
        self.assertEqual(got, want)

    def test_pdb_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "src").mkdir()
            path = _two_copies_pdb(tmp / "src")
            from foldmatch.inference.assembly_complete_inference import predict
            from foldmatch.types.api_types import OutFormat
            with _patched():
                predict([(path.stem, str(path), path.stem)], SrcLocation.stream,
                        structure_format=StructureFormat.pdb, out_folder=tmp, out_format=OutFormat.parquet,
                        out_name="emb_p", accelerator=Accelerator.cpu, return_predictions=False,
                        residue_output=ASSEMBLY_STRUCTURE_RECORD)
            store = StructureStore(tmp, "db")
            store.create(iter_structure_records([tmp / "emb_p-0.parquet"], SYSTEM, ASSEMBLY_STRUCTURE_RECORD),
                         SYSTEM, granularity=GRANULARITY_ASSEMBLY)
            store.validate(["1acb-1"])
            (records,) = store.get(["1acb-1"]).values()
            store.close()
        self.assertEqual([(r.name, r.copy) for r in records], [("E", 0), ("I", 0), ("E", 1), ("I", 1)])
        for rec in records:
            self.assertEqual(rec.entity, rec.entity_seq_id)  # PDB input: entity = entity_seq_id
            self.assertEqual(rec.entity_seq_id, "s" + hashlib.sha1(rec.sequence.encode()).hexdigest()[:12])


class AssemblyPredictRefusalTest(unittest.TestCase):
    """The assembly inference's record and code passes refuse before ESM3 loads."""

    def test_refusals_before_esm3(self):
        from foldmatch.inference.assembly_complete_inference import predict
        from foldmatch.types.api_types import OutFormat
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = _no_assemblies(tmp)
            src = [(path.stem, str(path), path.stem)]
            cases = (
                (dict(residue_output=STRUCTURE_RECORD, out_folder=tmp, out_format=OutFormat.parquet),
                 "records assembly_structure_record, not structure_record"),
                (dict(residue_output=ASSEMBLY_STRUCTURE_RECORD, out_folder=tmp, out_format=OutFormat.csv),
                 "assembly_structure_record is written to Parquet shards only"),
                (dict(scoring_system="esm-codes-s8", out_folder=tmp), "scoring_system is only used"),
                (dict(out_codes_folder=tmp / "c", out_codes_name="x", residue_output=ASSEMBLY_STRUCTURE_RECORD,
                      out_folder=tmp), "pass one or the other"),
                (dict(out_codes_ca=True, out_folder=tmp), "not given"),
            )
            for kwargs, words in cases:
                with self.subTest(words=words), patch(
                        "foldmatch.inference.assembly_complete_inference.get_residue_model",
                        Mock(side_effect=AssertionError("ESM3 was loaded"))):
                    with self.assertRaisesRegex(ValueError, words):
                        predict(src, SrcLocation.stream, accelerator=Accelerator.cpu, **kwargs)


if __name__ == "__main__":
    unittest.main()
