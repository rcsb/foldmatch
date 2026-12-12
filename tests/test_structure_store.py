"""P11 step 3: structure records, the structure store and ``fm-search build structures --structure-store``.

Chain stores of the store's version 2 (P11 step 5: ``copy`` 0, no entity, entity_seq_id or vector; assembly stores are
tested in test_structure_assembly_store.py).

Records and the store use synthetic payloads; the module test runs the real esm-codes-s8 head on fake ESM3 rows; the
end-to-end test runs ESM3 on CPU on tests/resources/pdb (as test_cli_search does) and recomputes every chain's codes
directly. The bundle tests skip only offline without a cached bundle.
"""
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import constants as hf_constants

from foldmatch import aggregator_identity
from foldmatch.search.residue_shards import (RESIDUE_CODES, STRUCTURE_RECORD, ResidueShardError, check_shards,
                                             large_binary_array, shard_schema)
from foldmatch.structural import system as S
from foldmatch.structural.records import (ChainGeometry, StructureRecordError, chain_geometry, check_record, pack,
                                          unpack)
from foldmatch.structural.store import (IncompatibleStructureStoreError, StructureStore, StructureStoreError,
                                        iter_structure_records)
from foldmatch.types.api_types import Accelerator, Granularity, StructureFormat
from foldmatch.search.scoring_system import BundleUnavailableError

_TEST_PATH = Path(__file__).parent
_PDB = _TEST_PATH / "resources" / "pdb"
SYSTEM = S.get(S.DEFAULT_STRUCTURE_CODES)


def _bundle_files():
    try:
        return S.get_bundle(SYSTEM)
    except BundleUnavailableError as e:
        if hf_constants.HF_HUB_OFFLINE:
            raise unittest.SkipTest(f"offline and the esm-codes-s8 bundle is not cached: {e}")
        raise


def _geometry(name="A", n=6, missing=(1,), seed=0):
    rng = np.random.default_rng(seed)
    ca = rng.normal(size=(n, 3)).astype(np.float32) * 10
    ca[list(missing)] = np.nan
    ins = np.array([" "] * n, dtype="U1")
    if n > 3:
        ins[3] = "A"
    return ChainGeometry(name=name, res_id=np.arange(10, 10 + n, dtype=np.int32), ins_code=ins, ca=ca)


def _payload(name="A", n=6, missing=(1,), seed=0):
    geometry = _geometry(name, n, missing, seed)
    codes = np.random.default_rng(seed + 1).integers(0, 256, (n, 8), dtype=np.uint8)
    seq = ("ACDEFGHIKLMNPQRSTVWY" * 10)[:n]
    return pack(codes, geometry, seq), codes, geometry, seq


def _sha1(seq):
    return hashlib.sha1(seq.encode()).digest()


class RecordsTest(unittest.TestCase):

    def test_roundtrip(self):
        payload, codes, geometry, seq = _payload(missing=(1, 4))
        rec = unpack(payload, 8)
        self.assertEqual(rec.name, "A")
        np.testing.assert_array_equal(rec.codes, codes)
        np.testing.assert_array_equal(rec.row_ca, [0, -1, 1, 2, -1, 3])
        has = np.isfinite(geometry.ca).all(1)
        np.testing.assert_array_equal(rec.ca, geometry.ca[has])
        np.testing.assert_array_equal(rec.res_id, [10, 11, 12, 13, 14, 15])
        self.assertEqual(rec.ins_code, "   A  ")
        self.assertEqual(rec.residue_keys(), [(10, ""), (12, ""), (13, "A"), (15, "")])
        self.assertEqual(rec.sequence, seq)

    def test_malformed_payloads_are_refused(self):
        payload = _payload()[0]
        for bad in (b"", payload[:10], payload[:-1], b"XXXX" + payload[4:]):
            with self.subTest(size=len(bad)), self.assertRaises(StructureRecordError):
                unpack(bad, 8)

    def test_inconsistent_record_is_refused(self):
        rec = unpack(_payload()[0], 8)
        broken = rec.__class__(**{**rec.__dict__, "row_ca": rec.row_ca[::-1].copy()})
        with self.assertRaises(StructureRecordError):
            check_record(broken, "x")

    def test_pack_refuses_length_mismatch(self):
        geometry = _geometry()
        with self.assertRaises(StructureRecordError):
            pack(np.zeros((5, 8), np.uint8), geometry, "ACDEFG")

    def test_chain_geometry_is_keyed_by_residue(self):
        from foldmatch.utils.esm.chain_parser import parse_chain
        from foldmatch.utils.structure_parser import (filter_residues, get_structure_from_src,
                                                      protein_chains_with_sizes)
        structure = get_structure_from_src(str(_PDB / "1acb.cif"), "mmcif")
        atom_ch = filter_residues(next(iter(protein_chains_with_sizes(structure, 0)))[0])
        pc, _ = parse_chain(atom_ch)
        geometry = chain_geometry(pc, "A")
        self.assertEqual(len(geometry), len(pc.sequence))
        ca = atom_ch[atom_ch.atom_name == "CA"]
        has = np.isfinite(geometry.ca).all(1)
        np.testing.assert_array_equal(geometry.ca[has], ca.coord)
        np.testing.assert_array_equal(geometry.res_id[has], ca.res_id)
        # The keys are the ProteinChain's own: residue numbers as they are, never by position
        shifted = Mock(residue_index=np.asarray(pc.residue_index) + 20000, insertion_code=pc.insertion_code,
                       atom37_positions=pc.atom37_positions)
        np.testing.assert_array_equal(chain_geometry(shifted, "A").res_id, geometry.res_id + 20000)
        spread = Mock(residue_index=np.asarray(pc.residue_index) * 10000, insertion_code=pc.insertion_code,
                      atom37_positions=pc.atom37_positions)
        with self.assertRaisesRegex(StructureRecordError, "^chain A: residue numbers from .* span more than"):
            chain_geometry(spread, "A")


class StoreTest(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = StructureStore(self.tmp, "db")
        self.entries = {f"e{i}.A": _payload(n=4 + i, missing=(i % 3,), seed=i) for i in range(5)}

    def _batches(self, entries=None, split=2):
        items = list((entries or self.entries).items())
        for k in range(0, len(items), split):
            chunk = items[k:k + split]
            yield [i for i, _ in chunk], [p[0] for _, p in chunk], [_sha1(p[3]) for _, p in chunk]

    def _files(self):
        return sorted(p.name for p in self.tmp.iterdir())

    def test_build_validate_and_read(self):
        self.store.create(self._batches(), SYSTEM, build={"run_id": "r1"})
        manifest = self.store.validate(list(self.entries)[::-1])
        self.assertEqual(self._files(), ["db.structures.bin", "db.structures.idx", "db.structures.json"])
        self.assertEqual(manifest["kind"], "foldmatch-structure-store")
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertEqual(manifest["granularity"], "chain")
        self.assertEqual((manifest["entries"], manifest["chains"]), (5, 5))
        self.assertIsNone(manifest["vector_dim"])
        self.assertEqual((self.store.granularity, self.store.vector_dim), ("chain", None))
        self.assertEqual(manifest["system_name"], "esm-codes-s8")
        self.assertEqual(manifest["system_digest"], SYSTEM.digest())
        self.assertEqual(manifest["aggregator_sha256"], aggregator_identity.current())
        self.assertEqual(manifest["entries"], 5)
        self.assertEqual(manifest["residues"], sum(len(p[3]) for p in self.entries.values()))
        data = self.store.bin_path.read_bytes()
        self.assertEqual(manifest["bin_bytes"], len(data))
        self.assertEqual(manifest["bin_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(manifest["build"]["run_id"], "r1")
        self.assertEqual(self.store.check_compatible(), SYSTEM)
        got = self.store.get(["e3.A", "e0.A"])
        for key in ("e3.A", "e0.A"):
            (rec,) = got[key]
            want = unpack(self.entries[key][0], 8)
            for field in ("codes", "row_ca", "ca", "res_id"):
                np.testing.assert_array_equal(getattr(rec, field), getattr(want, field))
            self.assertEqual((rec.name, rec.sequence, rec.ins_code), (want.name, want.sequence, want.ins_code))
            self.assertEqual((rec.copy, rec.entity, rec.entity_seq_id, rec.vector), (0, None, None, None))
        with self.assertRaises(KeyError):
            self.store.get(["nope"])
        self.store.close()

    def test_validation_refusals_leave_no_store(self):
        ids = list(self.entries)
        for faiss, words in ((ids[:-1], "without a FAISS id"), (ids + ["x.A"], "without a structure record")):
            with self.subTest(words=words):
                self.store.create(self._batches(), SYSTEM)
                with self.assertRaisesRegex(StructureStoreError, words):
                    self.store.validate(faiss)
                self.assertEqual(self._files(), [])

    def test_empty_payload_and_duplicates_are_refused(self):
        entries = dict(self.entries)
        entries["bad.A"] = (b"", None, None, "AC")
        with self.assertRaisesRegex(StructureStoreError, "bad.A"):
            self.store.create(self._batches(entries), SYSTEM)
        self.assertEqual(self._files(), [])

        def dup():
            yield from self._batches()
            yield from self._batches()
        with self.assertRaisesRegex(StructureStoreError, "duplicate"):
            self.store.create(dup(), SYSTEM)
        self.assertEqual(self._files(), [])

    def test_existing_files_are_refused(self):
        (self.tmp / "db.structures.idx").touch()
        with self.assertRaises(FileExistsError):
            self.store.create(self._batches(), SYSTEM)

    def test_incompatible_stores_are_refused(self):
        self.store.create(self._batches(), SYSTEM)
        self.store.validate(list(self.entries))
        original = self.store.manifest_path.read_text()
        for key, value, error in (("system_digest", "0" * 16, IncompatibleStructureStoreError),
                                  ("system_name", "esm-codes-zz", IncompatibleStructureStoreError),
                                  ("manifest_version", 1, IncompatibleStructureStoreError),
                                  ("manifest_version", 3, IncompatibleStructureStoreError),
                                  ("granularity", "domain", IncompatibleStructureStoreError),
                                  ("aggregator_sha256", "0" * 64, aggregator_identity.AggregatorMismatchError)):
            with self.subTest(key=key, value=value):
                m = json.loads(original)
                m[key] = value
                self.store.manifest_path.write_text(json.dumps(m))
                with self.assertRaises(error):
                    StructureStore(self.tmp, "db").check_compatible()
        m = json.loads(original)
        m["manifest_version"] = 1
        self.store.manifest_path.write_text(json.dumps(m))
        with self.assertRaisesRegex(IncompatibleStructureStoreError, "earlier FoldMatch development version: "
                                                                     "rebuild the database"):
            StructureStore(self.tmp, "db").check_compatible()
        self.store.manifest_path.unlink()
        with self.assertRaisesRegex(StructureStoreError, "--structure-store"):
            StructureStore(self.tmp, "db").check_compatible()


class ShardTest(unittest.TestCase):

    def _shard(self, path, kind, payloads):
        schema = shard_schema(kind, SYSTEM)
        ids = [f"s{i}.A" for i in range(len(payloads))]
        table = pa.table({"id": ids, "embedding": [[0.0] * 4] * len(ids), kind: large_binary_array(payloads),
                          "seq_sha1": [b"\0" * 20] * len(ids)}, schema=schema)
        pq.write_table(table, path)
        return ids

    def test_structure_record_shards_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            payloads = [_payload(seed=i)[0] for i in range(3)]
            ids = self._shard(Path(tmp) / "emb_r-0.parquet", STRUCTURE_RECORD, payloads)
            (batch,) = list(iter_structure_records([Path(tmp) / "emb_r-0.parquet"], SYSTEM))
            self.assertEqual(batch.ids, ids)
            self.assertEqual([bytes(p) for p in batch.payloads], payloads)

    def test_residue_code_shards_are_not_structure_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._shard(Path(tmp) / "emb_r-0.parquet", RESIDUE_CODES, [b"\0" * 8])
            with self.assertRaisesRegex(ResidueShardError, "not structure_record"):
                check_shards([Path(tmp) / "emb_r-0.parquet"], STRUCTURE_RECORD, SYSTEM)


class ModuleTest(unittest.TestCase):
    """ChainCompleteModule's structure-record payloads: the real S8 head on fake ESM3 rows."""

    @classmethod
    def setUpClass(cls):
        cls.head = S.load_head(SYSTEM, files=_bundle_files())

    def test_payloads_hold_the_heads_codes_and_the_geometry(self):
        from foldmatch.dataset.esm_prot_from_structure import EsmProtFromStructure
        from foldmatch.modules.chain_complete_module import ChainCompleteModule
        from foldmatch.types.api_types import SrcLocation
        items = list(EsmProtFromStructure([("1acb", str(_PDB / "1acb.cif"), "1acb")], SrcLocation.stream,
                                          geometry=True))
        self.assertEqual([len(i) for i in items], [3, 3])
        gen = torch.Generator().manual_seed(7)
        rows = {name: torch.randn(len(prot) + 2, 1536, generator=gen) for prot, name, _ in items}
        rows["1acb.B"] = rows["1acb.B"][:-1]  # a chain whose rows do not match its sequence
        module = ChainCompleteModule(Mock(), lambda x, m: x.mean(1), residue_head=self.head,
                                     residue_output=STRUCTURE_RECORD)
        with patch("foldmatch.modules.chain_complete_module.per_residue_embedding",
                   side_effect=lambda _m, prot: next(rows[n] for p, n, _ in items if p is prot)):
            _emb, names, payloads, digests = module.predict_step(items, 0)
        self.assertEqual(names, ("1acb.A", "1acb.B"))
        rec = unpack(payloads[0], 8)
        np.testing.assert_array_equal(rec.codes, self.head.encode_target(rows["1acb.A"][1:-1]).numpy())
        geometry = items[0][2]
        np.testing.assert_array_equal(rec.ca, geometry.ca[np.isfinite(geometry.ca).all(1)])
        self.assertEqual(rec.sequence, items[0][0].sequence)
        self.assertEqual(payloads[1], b"")
        self.assertEqual(module.residue_failures, 1)
        self.assertEqual(digests[0], _sha1(items[0][0].sequence))


def _esm3_spy():
    return patch("foldmatch.inference.chain_complete_inference.get_residue_model",
                 Mock(side_effect=AssertionError("ESM3 was loaded")))


class CliRefusalTest(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_existing_structure_store_files_are_refused_before_esm3(self):
        from foldmatch.cli.search import build_database_from_structures
        (self.tmp / "db.structures.json").touch()
        for store in (False, True):
            with self.subTest(store=store), _esm3_spy() as esm3, self.assertRaises(FileExistsError):
                build_database_from_structures(structure_folder=_PDB, output_db=str(self.tmp / "db"),
                                               tmp_embedding_folder=self.tmp, accelerator=Accelerator.cpu,
                                               structure_store=store)
            esm3.assert_not_called()


class BuildEndToEndTest(unittest.TestCase):
    """``build structures --structure-store`` with ESM3 on CPU; every chain's codes recomputed directly."""

    @classmethod
    def setUpClass(cls):
        _bundle_files()
        cls.tmp = Path(tempfile.mkdtemp())
        from foldmatch.cli.search import build_database_from_structures
        build_database_from_structures(structure_folder=_PDB, output_db=str(cls.tmp / "db"),
                                       tmp_embedding_folder=cls.tmp, structure_format=StructureFormat.mmcif,
                                       granularity=Granularity.chain, file_extension=".cif", min_res=10,
                                       accelerator=Accelerator.cpu, structure_store=True, cleanup_embeddings=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_store_matches_the_index_and_a_direct_computation(self):
        from foldmatch.search.embedding_database import EmbeddingDatabase
        from foldmatch.utils.esm.chain_parser import parse_chain
        from foldmatch.utils.esm.loaders import per_residue_embedding
        from foldmatch.utils.model import get_residue_model
        from foldmatch.utils.structure_parser import filter_residues, get_structure_from_src, protein_chain_iter
        self.assertEqual(list(self.tmp.glob("emb_*.parquet")), [])
        db = EmbeddingDatabase(str(self.tmp / "db"))
        db.load()
        store = StructureStore(self.tmp, "db")
        manifest = store.manifest()
        self.assertEqual(manifest["entries"], len(db.db.chain_ids))
        self.assertEqual(manifest["build"]["accelerator"], "cpu")
        records = store.get(db.db.chain_ids)
        head = S.load_head(SYSTEM, files=_bundle_files())
        esm = get_residue_model(torch.device("cpu"))
        for path in sorted(_PDB.glob("*.cif")):
            for atom_ch in protein_chain_iter(get_structure_from_src(str(path), "mmcif"), 10):
                key = f"{path.stem}.{atom_ch.chain_id[0]}"
                with self.subTest(chain=key):
                    (rec,) = records[key]
                    _, prot = parse_chain(atom_ch)
                    atom_ch = filter_residues(atom_ch)
                    with torch.inference_mode():
                        rows = per_residue_embedding(esm, prot)
                        codes = head.encode_target(rows[1:-1].float()).numpy()
                    np.testing.assert_array_equal(rec.codes, codes)
                    ca = atom_ch[atom_ch.atom_name == "CA"]
                    np.testing.assert_array_equal(rec.ca, ca.coord)
                    np.testing.assert_array_equal(rec.res_id[rec.row_ca >= 0], ca.res_id)
                    self.assertEqual(rec.sequence, prot.sequence)
                    self.assertEqual(rec.name, atom_ch.chain_id[0])
        store.close()


if __name__ == "__main__":
    unittest.main()
