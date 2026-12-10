"""P11 step 5 (W1): what an assembly entry records of its chains, before any store.

* EntityInfo (structure_parser.get_structure_from_src(..., entities=True)): the research record builder's entity
  rules (prep_embed.py:32-51, 142-144) read from the same read as the structure: struct_asym before atom_site's first
  label_entity_id, entity_poly's canonical column before the other, whitespace removed; DESIGN X41: a masked
  canonical sequence or entity id names nothing (own sequence; a chain no category names has entity = its
  entity_seq_id); PDB input: entity = entity_seq_id of the chain's own sequence.
* assembly_chains: every protein chain of an assembly, in protein_chains_with_sizes order, with its ESM3 input,
  geometry, copy, entity, entity_seq_id, embedded flag and residue count.
* utils.data.chain_vector: one chain alone in a batch of one with its mask.
* The FMSA v1 assembly payload (pack_assembly / unpack_assembly) and its refusals; the code tables with a copy column.

The fixtures are 1acb (tests/resources/pdb: struct_asym A->1, B->2, C,D->3; entity_poly with both sequence columns),
edited, and the two-copy assembly of tests/test_assembly_structures.py in mmCIF and PDB format. ESM3 is never loaded.
"""
import gzip
import hashlib
import io
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from biotite.structure.io import pdbx
from biotite.structure.io.pdbx import CIFCategory, CIFFile
from esm.utils.structure.protein_chain import ProteinChain

from foldmatch.structural import records
from foldmatch.structural.records import (ASSEMBLY_MAGIC, ASSEMBLY_VERSION, CA, CHAIN, COPY, INS_CODE, RES_ID,
                                          AssemblyChainInfo, ChainRecord, StructureRecordError, assembly_chains,
                                          assembly_code_table, chain_geometry, code_table, pack, pack_assembly,
                                          unpack, unpack_assembly)
from foldmatch.types.api_types import StructureFormat
from foldmatch.utils import structure_parser
from foldmatch.utils.data import chain_vector, collate_seq_embeddings
from foldmatch.utils.structure_parser import (UNKNOWN_ENTITY, WHOLE_FILE_ASSEMBLY_ID, EntityInfo, entity_seq_id,
                                              filter_residues, get_structure_from_src, protein_chain_iter,
                                              protein_chains_with_sizes, rename_atom_attr)
from structure_fakes import MaskedMeanAggregator, fake_rows
from test_assembly_structures import _two_copies, _two_copies_pdb

_CIF_PATH = Path(__file__).parent / "resources" / "pdb" / "1acb.cif"
_CODE_BYTES = 8
# entity_seq_id of 1acb's entity_poly canonical sequences (entities 1 and 2), hard-coded
_EID_1, _EID_2 = "s1233a5a44d12", "sc1652f6087d8"


def _sha1(text: str) -> str:
    return "s" + hashlib.sha1(text.encode()).hexdigest()[:12]


def _cif(edit=None) -> CIFFile:
    cif = CIFFile.read(str(_CIF_PATH))
    if edit is not None:
        edit(cif.block)
    return cif


def _text(cif: CIFFile) -> str:
    out = io.StringIO()
    cif.write(out)
    return out.getvalue()


def _replace_column(block, category: str, column: str, values):
    columns = {name: col.as_array(str) for name, col in block[category].items()}
    columns[column] = np.asarray(values, dtype=str)
    block[category] = CIFCategory(columns)


def _drop_column(block, category: str, column: str):
    block[category] = CIFCategory({name: col.as_array(str) for name, col in block[category].items()
                                   if name != column})


def _entities(edit=None) -> EntityInfo:
    return get_structure_from_src(io.StringIO(_text(_cif(edit))), "mmcif", entities=True)[1]


def _bcif_bytes(cif: CIFFile) -> bytes:
    """The CIF file as BinaryCIF, every category kept (masked values kept masked)."""
    block = pdbx.BinaryCIFBlock()
    for name, category in cif.block.items():
        block[name] = pdbx.BinaryCIFCategory({
            key: pdbx.BinaryCIFColumn(col.as_array(str), None if col.mask is None else col.mask.array)
            for key, col in category.items()})
    bcif = pdbx.BinaryCIFFile()
    bcif["1ACB"] = block
    out = io.BytesIO()
    bcif.write(out)
    return out.getvalue()


def _own_sequences(cif_text: str) -> dict:
    """The ESM3 input sequence of each protein chain of the whole file, by chain id."""
    structure = get_structure_from_src(io.StringIO(cif_text), "mmcif")
    return {str(atom_ch.chain_id[0]): ProteinChain.from_atomarray(rename_atom_attr(filter_residues(atom_ch))).sequence
            for atom_ch in protein_chain_iter(structure)}


class EntityInfoTest(unittest.TestCase):

    def test_1acb(self):
        cif = _cif()
        info = _entities()
        self.assertTrue(info.from_file)
        self.assertEqual(dict(info.asym_entity), {"A": "1", "B": "2", "C": "3", "D": "3"})
        poly = cif.block["entity_poly"]
        expected = {e: "".join(s.split()) for e, s in zip(poly["entity_id"].as_array(str).tolist(),
                                                          poly["pdbx_seq_one_letter_code_can"].as_array(str).tolist())}
        self.assertEqual(dict(info.entity_sequence), expected)
        self.assertEqual(info.chain_entity("A", "XXX"), ("1", _EID_1))
        self.assertEqual(info.chain_entity("B", "XXX"), ("2", _EID_2))
        self.assertEqual(_sha1(expected["1"]), _EID_1)
        self.assertEqual(entity_seq_id(expected["2"]), _EID_2)

    def test_struct_asym_before_atom_site(self):
        info = _entities(lambda b: _replace_column(b, "struct_asym", "entity_id", ["2", "2", "3", "3"]))
        self.assertEqual(info.asym_entity["A"], "2")  # atom_site says 1
        self.assertEqual(info.chain_entity("A", "XXX"), ("2", _EID_2))

    def test_atom_site_fallback(self):
        def edit(block):
            del block["struct_asym"]
        self.assertEqual(dict(_entities(edit).asym_entity), {"A": "1", "B": "2", "C": "3", "D": "3"})

    def test_struct_asym_naming_some_chains(self):
        def edit(block):
            block["struct_asym"] = CIFCategory({"id": ["B"], "entity_id": ["1"]})
        info = _entities(edit)
        self.assertEqual(dict(info.asym_entity), {"B": "1", "A": "1", "C": "3", "D": "3"})

    def test_non_canonical_column_when_no_canonical(self):
        def edit(block):
            _drop_column(block, "entity_poly", "pdbx_seq_one_letter_code_can")
            _replace_column(block, "entity_poly", "pdbx_seq_one_letter_code", ["AC DE", "FG\nHI"])
        info = _entities(edit)
        self.assertEqual(dict(info.entity_sequence), {"1": "ACDE", "2": "FGHI"})
        self.assertEqual(info.chain_entity("A", "XXX"), ("1", _sha1("ACDE")))

    def test_canonical_column_first(self):
        info = _entities(lambda b: _replace_column(b, "entity_poly", "pdbx_seq_one_letter_code", ["AAA", "CCC"]))
        self.assertEqual(info.chain_entity("A", "XXX"), ("1", _EID_1))

    def test_no_entity_poly(self):
        def edit(block):
            del block["entity_poly"]
        info = _entities(edit)
        self.assertEqual(dict(info.entity_sequence), {})
        self.assertEqual(info.chain_entity("A", "ACD"), ("1", _sha1("ACD")))

    def test_masked_canonical_sequences_are_absent(self):
        """X41: two entities whose canonical sequence is masked get their chains' own, different, entity_seq_ids
        (research: both sha1("?"), "identical")."""
        sequences = _own_sequences(_text(_cif()))
        for mask in ("?", "."):
            with self.subTest(mask=mask):
                text = _text(_cif(lambda b: _replace_column(b, "entity_poly", "pdbx_seq_one_letter_code_can",
                                                            [mask, mask])))
                info = get_structure_from_src(io.StringIO(text), "mmcif", entities=True)[1]
                self.assertEqual(dict(info.entity_sequence), {})
                a, b = (info.chain_entity(c, sequences[c]) for c in "AB")
                self.assertEqual(a, ("1", _sha1(sequences["A"])))
                self.assertEqual(b, ("2", _sha1(sequences["B"])))
                self.assertNotEqual(a[1], b[1])
                self.assertNotEqual(a[1], _sha1(mask))

    def test_a_chain_no_category_names(self):
        """X41: entity = entity_seq_id of its own sequence (research: "?", one orbit group for all such chains); a
        masked entity id names nothing."""
        self.assertEqual(UNKNOWN_ENTITY, "?")
        info = _entities()
        self.assertEqual(info.chain_entity("Z", "ACD"), (_sha1("ACD"), _sha1("ACD")))

        def edit(block):
            del block["struct_asym"]
            asym = block["atom_site"]["label_asym_id"].as_array(str)
            entity = block["atom_site"]["label_entity_id"].as_array(str).copy()
            entity[asym == "A"] = "?"
            _replace_column(block, "atom_site", "label_entity_id", entity)
        info = _entities(edit)
        self.assertNotIn("A", info.asym_entity)
        self.assertEqual(info.chain_entity("A", "ACD"), (_sha1("ACD"), _sha1("ACD")))
        self.assertEqual(_entities(lambda b: _replace_column(b, "struct_asym", "entity_id", ["?", "2", "3", "3"]))
                         .asym_entity["A"], "1")  # struct_asym's masked id: atom_site names it

    def test_every_source_gives_the_same_entities(self):
        """Path, stream, .gz path and BinaryCIF (whose masked values biotite reads as the same strings)."""
        text = _text(_cif(lambda b: _replace_column(b, "entity_poly", "pdbx_seq_one_letter_code_can", ["?", "."])))
        expected_structure, expected = get_structure_from_src(io.StringIO(text), "mmcif", entities=True)
        cif = CIFFile.read(io.StringIO(text))
        with tempfile.TemporaryDirectory() as tmp:
            plain, gz = Path(tmp) / "x.cif", Path(tmp) / "x.cif.gz"
            plain.write_text(text)
            with gzip.open(gz, "wt") as f:
                f.write(text)
            for name, src, fmt in (("path", str(plain), "mmcif"), ("gz", str(gz), "mmcif"),
                                   ("binarycif", io.BytesIO(_bcif_bytes(cif)), "binarycif")):
                with self.subTest(name):
                    structure, info = get_structure_from_src(src, fmt, entities=True)
                    self.assertEqual(info, expected)
                    self.assertEqual(structure.array_length(), expected_structure.array_length())
                    self.assertTrue(np.array_equal(structure.coord, expected_structure.coord))

    def test_one_read(self):
        """The entities come from the read that made the structure."""
        reads = []
        original = CIFFile.read

        def spy(*args, **kwargs):
            reads.append(1)
            return original(*args, **kwargs)
        with mock.patch.object(structure_parser.CIFFile, "read", side_effect=spy):
            structure, info = get_structure_from_src(str(_CIF_PATH), "mmcif", entities=True)
        self.assertEqual(len(reads), 1)
        self.assertTrue(np.array_equal(structure.coord, get_structure_from_src(str(_CIF_PATH), "mmcif").coord))
        self.assertEqual(info, _entities())

    def test_without_entities_unchanged(self):
        structure = get_structure_from_src(str(_CIF_PATH), "mmcif")
        self.assertEqual(type(structure).__name__, "AtomArray")

    def test_an_assembly_with_entities(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _two_copies(Path(tmp))
            structure, info = get_structure_from_src(str(path), "mmcif", assembly_id="1", entities=True)
        self.assertIn("sym_id", structure.get_annotation_categories())
        self.assertEqual(info, _entities())

    def test_pdb_input(self):
        """No entity categories: entity = entity_seq_id = entity_seq_id(the chain's own sequence)."""
        with tempfile.TemporaryDirectory() as tmp:
            path = _two_copies_pdb(Path(tmp))
            for assembly_id in (None, "1"):
                with self.subTest(assembly_id=assembly_id):
                    _, info = get_structure_from_src(str(path), "pdb", assembly_id=assembly_id, entities=True)
                    self.assertEqual(info, EntityInfo({}, {}, False))
                    self.assertEqual(info.chain_entity("E", "ACD"), (_sha1("ACD"), _sha1("ACD")))

    def test_picklable(self):
        import pickle
        info = _entities()
        self.assertEqual(pickle.loads(pickle.dumps(info)), info)


class AssemblyChainsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def chains(self, path, structure_format="mmcif", assembly_id="1", min_res_n=0):
        structure, info = get_structure_from_src(str(path), structure_format, assembly_id=assembly_id, entities=True)
        return structure, assembly_chains(structure, info, min_res_n)

    def test_two_copies_mmcif(self):
        structure, chains = self.chains(_two_copies(self.tmp), min_res_n=64)
        infos = [info for _, info in chains]
        self.assertEqual([(i.geometry.name, i.copy) for i in infos], [("A", 0), ("B", 0), ("A", 1), ("B", 1)])
        self.assertEqual([(i.entity, i.entity_seq_id) for i in infos], [("1", _EID_1), ("2", _EID_2)] * 2)
        self.assertEqual([i.n_res for i in infos], [n for _, n in protein_chains_with_sizes(structure, 0)])
        self.assertEqual([i.n_res for i in infos], [241, 63, 241, 63])
        # embedded = protein_chain_iter(structure, min_res_n)'s chains, in order
        self.assertEqual([i.embedded for i in infos], [True, False, True, False])
        kept = [(str(a.chain_id[0]), int(a.sym_id[0])) for a in protein_chain_iter(structure, 64)]
        self.assertEqual([(i.geometry.name, i.copy) for i in infos if i.embedded], kept)
        for k, ((protein, info), atom_ch) in enumerate(zip(chains, protein_chain_iter(structure, 0))):
            with self.subTest(chain=k):
                filtered = filter_residues(atom_ch)
                pc = ProteinChain.from_atomarray(rename_atom_attr(filtered))
                self.assertEqual(protein.sequence, pc.sequence)
                expected = chain_geometry(filtered, pc, info.geometry.name)
                self.assertTrue(np.array_equal(info.geometry.ca, expected.ca, equal_nan=True))
                self.assertTrue(np.array_equal(info.geometry.res_id, expected.res_id))
                self.assertEqual(len(info.geometry), len(protein))

    def test_two_copies_pdb(self):
        _, chains = self.chains(_two_copies_pdb(self.tmp), "pdb")
        infos = [info for _, info in chains]
        self.assertEqual([(i.geometry.name, i.copy) for i in infos], [("E", 0), ("I", 0), ("E", 1), ("I", 1)])
        for protein, info in chains:
            self.assertEqual(info.entity, info.entity_seq_id)
            self.assertEqual(info.entity_seq_id, _sha1(protein.sequence))
        self.assertEqual(len({i.entity for i in infos}), 2)

    def test_whole_file(self):
        """No sym_id: copy 0, name = label_asym_id."""
        _, chains = self.chains(_CIF_PATH, assembly_id=None)
        self.assertEqual([(i.geometry.name, i.copy, i.entity) for _, i in chains], [("A", 0, "1"), ("B", 0, "2")])
        self.assertEqual(WHOLE_FILE_ASSEMBLY_ID, "0")

    def test_no_protein_chain(self):
        structure = get_structure_from_src(str(_CIF_PATH), "mmcif")
        water = structure[structure.res_name == "HOH"]
        self.assertEqual(assembly_chains(water, _entities(), 0), [])

    def test_a_chain_whose_input_cannot_be_made(self):
        structure, info = get_structure_from_src(str(_two_copies(self.tmp)), "mmcif", assembly_id="1", entities=True)
        calls = []
        original = ProteinChain.from_atomarray

        def fail_on_third(*args, **kwargs):
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("boom")
            return original(*args, **kwargs)
        with mock.patch.object(ProteinChain, "from_atomarray", side_effect=fail_on_third):
            with self.assertRaisesRegex(StructureRecordError, r"^chain A:1: .*RuntimeError: boom") as refused:
                assembly_chains(structure, info, 0)
        self.assertIsInstance(refused.exception.__cause__, RuntimeError)
        with mock.patch.object(records, "chain_geometry", side_effect=StructureRecordError("chain A: keys differ")):
            with self.assertRaisesRegex(StructureRecordError, "^chain A: keys differ$"):
                assembly_chains(structure, info, 0)
        with mock.patch.object(ProteinChain, "from_atomarray", side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                assembly_chains(structure, info, 0)


class ChainVectorTest(unittest.TestCase):

    def test_masked_mean(self):
        rows = fake_rows("ACDEFGHIK")
        vector = chain_vector(MaskedMeanAggregator(), rows)
        self.assertEqual(vector.dtype, torch.float32)
        self.assertTrue(torch.equal(vector, rows.mean(0)))

    def test_one_chain_alone_in_a_batch_of_one(self):
        rows = fake_rows("ACDEFGHIK").half()
        seen = {}

        def aggregator(x, x_mask):
            seen.update(shape=tuple(x.shape), dtype=x.dtype, mask=x_mask.clone(),
                        inference=torch.is_inference_mode_enabled())
            return x.sum(1)
        out = chain_vector(aggregator, rows)
        self.assertEqual(seen["shape"], (1, rows.shape[0], rows.shape[1]))
        self.assertEqual(seen["dtype"], torch.float32)
        self.assertFalse(seen["mask"].any())
        self.assertTrue(seen["inference"])
        self.assertEqual(tuple(out.shape), (rows.shape[1],))

    def test_independent_of_batch_mates(self):
        """The same bits as the chain's row of a padded batch with a longer chain (for an aggregator that reduces
        each item over its own rows)."""
        rows, longer = fake_rows("ACDEFGHIK"), fake_rows("ACDEFGHIKLMNPQ")
        x, mask = collate_seq_embeddings([rows, longer])
        self.assertTrue(torch.equal(chain_vector(MaskedMeanAggregator(), rows), MaskedMeanAggregator()(x, mask)[0]))

    def test_refuses_a_batch(self):
        with self.assertRaises(ValueError):
            chain_vector(MaskedMeanAggregator(), fake_rows("ACD")[None])


def _assembly_parts(path=None, structure_format="mmcif", assembly_id="1", dim=16, seed=0):
    """The (FMSR record, info, vector, seq_sha1) of every chain of the two-copy assembly, with random codes and
    vectors."""
    rng = np.random.default_rng(seed)
    structure, info = get_structure_from_src(str(path), structure_format, assembly_id=assembly_id, entities=True)
    parts = []
    for protein, chain in assembly_chains(structure, info, 0):
        codes = rng.integers(0, 256, (len(chain.geometry), _CODE_BYTES), dtype=np.uint8)
        parts.append((pack(codes, chain.geometry, protein.sequence), chain,
                      rng.standard_normal(dim).astype(np.float32), hashlib.sha1(protein.sequence.encode()).digest()))
    return parts


def _chain_bytes(copy, entity: bytes, eid: bytes, digest: bytes, vector: np.ndarray, record: bytes) -> bytes:
    return struct.pack("<IIII", copy, len(entity), len(eid), len(record)) + entity + eid + digest + \
        np.asarray(vector, "<f4").tobytes() + record


def _payload(chains, n_chains=None, dim=None, magic=ASSEMBLY_MAGIC, version=ASSEMBLY_VERSION) -> bytes:
    dim = len(chains[0][4]) if dim is None else dim
    return struct.pack("<4sIII", magic, version, len(chains) if n_chains is None else n_chains, dim) + \
        b"".join(_chain_bytes(*c) for c in chains)


class AssemblyPayloadTest(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.parts = _assembly_parts(_two_copies(self.tmp))
        record, info, vector, digest = self.parts[0]
        self.good = (0, b"1", info.entity_seq_id.encode(), digest, vector, record)

    def test_round_trip(self):
        out = unpack_assembly(pack_assembly(self.parts), _CODE_BYTES)
        self.assertEqual(len(out), 4)
        for (record, info, vector, digest), (chain, sha1) in zip(self.parts, out):
            with self.subTest(chain=(info.geometry.name, info.copy)):
                plain = unpack(record, _CODE_BYTES)
                self.assertIsInstance(chain, ChainRecord)
                self.assertEqual((chain.name, chain.copy, chain.entity, chain.entity_seq_id),
                                 (info.geometry.name, info.copy, info.entity, info.entity_seq_id))
                self.assertEqual(sha1, digest)
                self.assertEqual(chain.vector.dtype, np.float32)
                self.assertEqual(chain.vector.tobytes(), vector.tobytes())
                for field in ("codes", "row_ca", "ca", "res_id"):
                    self.assertTrue(np.array_equal(getattr(chain, field), getattr(plain, field)), field)
                self.assertEqual((chain.ins_code, chain.sequence), (plain.ins_code, plain.sequence))
        self.assertTrue(out[0][0].vector.flags.writeable)  # a copy

    def test_pdb_round_trip(self):
        parts = _assembly_parts(_two_copies_pdb(self.tmp), "pdb")
        out = unpack_assembly(pack_assembly(parts), _CODE_BYTES)
        self.assertEqual([(c.name, c.copy, c.entity == c.entity_seq_id) for c, _ in out],
                         [("E", 0, True), ("I", 0, True), ("E", 1, True), ("I", 1, True)])

    def test_a_label_asym_id_like_a_copy_label(self):
        """(A-2, 0) and (A, 2) are different chains."""
        (record, info, vector, digest), other = self.parts[0], self.parts[1]
        geometry = info.geometry
        renamed = type(geometry)(name="A-2", res_id=geometry.res_id, ins_code=geometry.ins_code, ca=geometry.ca)
        sequence = unpack(record, _CODE_BYTES).sequence
        codes = unpack(record, _CODE_BYTES).codes
        a2 = AssemblyChainInfo(renamed, 0, info.entity, info.entity_seq_id, True, info.n_res)
        a_copy2 = AssemblyChainInfo(geometry, 2, info.entity, info.entity_seq_id, True, info.n_res)
        out = unpack_assembly(pack_assembly([(pack(codes, renamed, sequence), a2, vector, digest),
                                             (record, a_copy2, vector, digest)]), _CODE_BYTES)
        self.assertEqual([(c.name, c.copy) for c, _ in out], [("A-2", 0), ("A", 2)])

    def test_unpack_refusals(self):
        record, info, vector, digest = self.parts[0]
        eid = info.entity_seq_id.encode()
        good = _payload([self.good])
        self.assertEqual(len(unpack_assembly(good, _CODE_BYTES)), 1)
        broken_record = b"XXXX" + record[4:]
        cases = {
            "empty": b"",
            "magic": _payload([self.good], magic=b"FMSR"),
            "version": _payload([self.good], version=2),
            "no chain": struct.pack("<4sIII", ASSEMBLY_MAGIC, ASSEMBLY_VERSION, 0, len(vector)),
            "zero vector dimension": struct.pack("<4sIII", ASSEMBLY_MAGIC, ASSEMBLY_VERSION, 1, 0),
            "one byte more": good + b"\0",
            "one byte less": good[:-1],
            "more chains announced": _payload([self.good], n_chains=2),
            "a chain record refused": _payload([(0, b"1", eid, digest, vector, broken_record)]),
            "an empty entity": _payload([(0, b"", eid, digest, vector, record)]),
            "an empty entity_seq_id": _payload([(0, b"1", b"", digest, vector, record)]),
            "an entity_seq_id not ASCII": _payload([(0, b"1", "sé".encode(), digest, vector, record)]),
            "a non-finite vector": _payload([(0, b"1", eid, digest, np.where(np.arange(len(vector)) == 3, np.nan,
                                                                              vector), record)]),
            "a chain twice": _payload([self.good, self.good]),
        }
        for name, payload in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(StructureRecordError, "^entry X"):
                    unpack_assembly(payload, _CODE_BYTES, where="entry X")
        # the same chain as another copy is not a repeat
        self.assertEqual(len(unpack_assembly(_payload([self.good, (1,) + self.good[1:]]), _CODE_BYTES)), 2)

    def test_pack_refusals(self):
        record, info, vector, digest = self.parts[0]
        other = self.parts[1]
        cases = {
            "no chain": [],
            "dimensions differ": [self.parts[0], (other[0], other[1], other[2][:8], other[3])],
            "float64 vector": [(record, info, vector.astype(np.float64), digest)],
            "empty vector": [(record, info, np.zeros(0, np.float32), digest)],
            "non-finite vector": [(record, info, np.full_like(vector, np.inf), digest)],
            "short seq_sha1": [(record, info, vector, digest[:19])],
            "empty entity": [(record, AssemblyChainInfo(info.geometry, 0, "", info.entity_seq_id, True, 1), vector,
                              digest)],
            "negative copy": [(record, AssemblyChainInfo(info.geometry, -1, "1", info.entity_seq_id, True, 1), vector,
                               digest)],
            "a chain twice": [self.parts[0], self.parts[0]],
        }
        for name, chains in cases.items():
            with self.subTest(name):
                with self.assertRaises(StructureRecordError):
                    pack_assembly(chains)


class CodeTableTest(unittest.TestCase):

    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.parts = _assembly_parts(_two_copies(tmp))
        self.records = [c for c, _ in unpack_assembly(pack_assembly(self.parts), _CODE_BYTES)]

    def test_chain_table_unchanged_without_copy(self):
        for include_ca in (False, True):
            table = code_table(self.records[2], _CODE_BYTES, include_ca)
            self.assertEqual(list(table), ["codes", CHAIN, RES_ID, INS_CODE] + ([CA] if include_ca else []))
            self.assertEqual(list(code_table(None, _CODE_BYTES, include_ca)), list(table))

    def test_copy_column(self):
        record = self.records[2]  # A, copy 1
        table = code_table(record, _CODE_BYTES, True, copy=True)
        self.assertEqual(list(table), ["codes", CHAIN, COPY, RES_ID, INS_CODE, CA])
        self.assertEqual(table[COPY].dtype, np.int32)
        self.assertTrue(np.array_equal(table[COPY], np.full(record.n_rows, 1, np.int32)))
        empty = code_table(None, _CODE_BYTES, False, copy=True)
        self.assertEqual(empty[COPY].dtype, np.int32)
        self.assertEqual(len(empty[COPY]), 0)

    def test_assembly_table(self):
        for include_ca in (False, True):
            with self.subTest(include_ca=include_ca):
                table = assembly_code_table(self.records, _CODE_BYTES, include_ca)
                chains = [code_table(r, _CODE_BYTES, include_ca, copy=True) for r in self.records]
                self.assertEqual(list(table), list(chains[0]))
                n = sum(r.n_rows for r in self.records)
                self.assertEqual(table["codes"].shape, (n, _CODE_BYTES))
                self.assertEqual(table[CHAIN], sum(([r.name] * r.n_rows for r in self.records), []))
                self.assertTrue(np.array_equal(table[COPY], np.concatenate(
                    [np.full(r.n_rows, r.copy, np.int32) for r in self.records])))
                self.assertTrue(np.array_equal(table[RES_ID], np.concatenate([c[RES_ID] for c in chains])))
                self.assertEqual(table[INS_CODE], sum((c[INS_CODE] for c in chains), []))
                if include_ca:
                    self.assertTrue(np.array_equal(table[CA], np.concatenate([c[CA] for c in chains]),
                                                   equal_nan=True))
                for value in table.values():
                    self.assertEqual(len(value), n)
        for records_ in (None, ()):
            empty = assembly_code_table(records_, _CODE_BYTES, True)
            self.assertEqual(list(empty), ["codes", CHAIN, COPY, RES_ID, INS_CODE, CA])
            self.assertEqual(empty["codes"].shape, (0, _CODE_BYTES))


class ImportTest(unittest.TestCase):

    def test_records_imports_numpy_only(self):
        code = ("import sys, foldmatch.structural.records; "
                "print(sorted(m for m in ('torch', 'biotite', 'esm', 'scipy', 'pyarrow') if m in sys.modules))")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
