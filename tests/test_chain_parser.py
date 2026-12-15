"""P12 C1: FoldMatch's structure parse of a protein chain (foldmatch.utils.esm.chain_parser.parse_chain), checked
against esm 3.2.3's (``ProteinChain.from_atomarray`` of FoldMatch 0.17.0's renamed chain, a PDB text round trip),
frozen as goldens in ``tests/resources/esm323_parse`` (README there; esm 3.2.3 is not needed to run these tests).

* Every chain esm 3.2.3 parsed: the same ProteinChain, field for field and bit for bit, and its ESMProtein as esm 3.5.1
  makes it (esm 3.2.3's, with plddt set); residue numbers of 10,000 and more are the one designed difference (true
  numbers; esm 3.2.3 wrapped them).
* Every chain esm 3.2.3 refused: refused too (ChainParseError naming the chain and the reason), or parsed where only
  the PDB columns refused it (coordinates in (-1e5, -999.9995] and [10000, 1e5), NaN coordinates, residue numbers of
  -1,000 and less), with the expected result: the base chain's golden with the probe changed, the golden of the chain
  without the NaN atoms, or an independent reference checked on every plain golden first.
* The structure records: true residue numbers, the residue-number span bound, the off-grid assembly fixture end to
  end; the datasets' refusal of a chain beyond 1e5 Å.
* Every chain-level path (the build, with structure records too, the chain lookup, the query and the API) gives ESM3
  the parse's coordinates on the 0.001 Å grid for a file off it (the assembly paths: the off-grid assembly here and in
  tests/test_chain_pieces.py); FoldMatch refuses a query chain the parse refuses with its ChainParseError (the command
  line: tests/test_structure_assembly_cli.py).
"""
import dataclasses
import gzip
import json
import re
import tempfile
import unittest
from pathlib import Path

import attr
import numpy as np
import torch
from biotite.structure import get_residue_starts
from esm.sdk.api import ESMProtein
from esm.utils import residue_constants
from esm.utils.structure.protein_chain import ProteinChain

import chain_parser_cases as C
from foldmatch import FoldMatch
from foldmatch.dataset.esm_prot_from_structure import EsmProtFromStructure
from foldmatch.errors import RefusalError
from foldmatch.search.embedding_computer import compute_from_structure_file
from foldmatch.structural.records import (MAX_RESIDUE_SPAN, NO_INS_CODE, StructureRecordError, assembly_chains,
                                          chain_geometry)
from foldmatch.utils.esm.chain_parser import MAX_ABS_COORDINATE, ChainParseError, parse_chain
from foldmatch.types.api_types import Accelerator, Granularity, SrcLocation, StructureFormat
from foldmatch.utils.structure_parser import get_structure_from_src, protein_chain_iter
from test_chain_pieces import _Paths

_PDB = C.RESOURCES / "pdb"
_MMCIF = StructureFormat.mmcif
_CA = residue_constants.atom_order["CA"]

# The chains esm 3.2.3 refused that FoldMatch refuses too: the message, after "Protein chain <name> refused: "
REFUSED = {
    "limit_p1e5": r"the x coordinate of atom 'CA' of residue \w+ \d+ is 100000\.0 Å \(coordinates must be within "
                  r"±100000 Å\)$",
    "limit_m1e5": r"the x coordinate .* is -100000\.0 Å",
    "limit_pinf": r"the x coordinate .* is inf Å",
    "limit_minf": r"the x coordinate .* is -inf Å",
    "nan_all": r"no atom has finite coordinates$",
    "name_5": r"the name of atom '  CA ' of residue \w+ \d+ is longer than 4 characters$",
    "ins_ab": r"the insertion code 'AB' of residue \w+ \d+ is longer than 1 character$",
    "ins_space_a": r"the insertion code ' A' of residue \w+ \d+ is longer than 1 character$",
    "nonascii_name": r"the atom name 'ÇA' of atom 'ÇA' of residue .* is not ASCII text without line breaks$",
    "nonascii_ins": r"the insertion code 'é' of atom 'N' of residue ARG 22 'é' is not ASCII text without line "
                    r"breaks$",
    "newline_name": r"the atom name 'C\\nA' of atom .* is not ASCII text without line breaks$",
    "newline_ins": r"the insertion code '\\n' of atom 'N' of residue ARG 22 '\\n' is not ASCII text without line "
                   r"breaks$",
}
# The chains esm 3.2.3 refused for its PDB columns alone, which FoldMatch parses: how the result is checked
#   probe: the base golden, the probe atom's slot holding its coordinates rounded to the 0.001 Å grid;
#   ref: the golden of the case "ref" (the chain without its NaN atoms);
#   renumbered: the base golden with the input's residue numbers;
#   reference: the independent reference (_reference), checked on every plain golden first.
NEWLY_PARSED = {
    "limit_m999_9995": "probe", "limit_m999_9996": "probe", "limit_p9999_9996": "probe", "limit_p10000": "probe",
    "limit_p99999_99": "probe", "limit_m99999_99": "probe",
    "nan_atom": "ref", "nan_partial": "ref", "nan_residue": "ref",
    "resnum_m1000": "renumbered",
    "offgrid_assembly_A_2": "reference", "offgrid_assembly_B_2": "reference", "3hqv_A_0": "reference",
}
# The ESMProtein of esm 3.5.1's from_protein_chain (FoldMatch's pinned esm): the sequence, the coordinates and the
# plddt it sets (the chain's confidence, which is 1 for every residue of a parse; esm 3.2.3 left plddt unset, and
# ESM3.encode reads neither version's), and these fields unset, the ones 3.5.1 added among them
UNSET = {"secondary_structure": None, "sasa": None, "function_annotations": None, "ptm": None, "pae": None,
         "crmsd": None, "globularity": None, "interface_annotations": None, "interface_ptm": None,
         "pair_chains_iptm": None, "output_embedding_sequence": None, "output_embedding_pair_pooled": None,
         "residue_index": None, "entity_id": None, "chains": None, "chain_plddt": None, "residue_metrics": None,
         "potential_sequence_of_concern": False}
# The ProteinChain fields the goldens do not hold (C.FIELDS are esm 3.2.3's but mmcif; esm 3.5.1 added
# atom37_confidence, per-atom confidences): unset in every parse
CHAIN_UNSET = {"mmcif": None, "atom37_confidence": None}
# The chains esm 3.2.3 parsed whose residue numbers it wrapped (the PDB column holds 4 digits): FoldMatch keeps the
# true numbers; every other field is the golden's (resnum_10000), or the base chain's (resnum_merge: esm 3.2.3 merged
# two residues whose wrapped numbers were equal)
RENUMBERED = {"resnum_10000": None, "resnum_merge": "base"}


def _round(x):
    """The 0.001 Å grid of esm 3.2.3's %8.3f write and float32 read."""
    return (np.rint(np.asarray(x, np.float64) * 1000.0) / 1000.0).astype(np.float32)


class Goldens:
    """The goldens' cases: index, inputs (AtomArrays) and outputs (fields or digests)."""

    def __init__(self, path=C.GOLDENS):
        with np.load(path, allow_pickle=False) as z:
            self.arrays = {k: z[k] for k in z.files}
        index = json.loads(self.arrays["index"].tobytes())
        self.provenance = index["provenance"]
        self.cases = {c["id"]: c for c in index["cases"]}

    def inputs(self, case_id):
        case = self.cases[case_id]
        arrays = self.inputs(case["base"]) if case.get("inherited") else {}
        arrays = {k: v for k, v in arrays.items() if k in case.get("inherited", ())}
        prefix = f"in__{case_id}__"
        arrays.update({k[len(prefix):]: v for k, v in self.arrays.items() if k.startswith(prefix)})
        return arrays

    def atoms(self, case_id):
        return C.from_arrays(self.inputs(case_id))

    def fields(self, case_id):
        prefix = f"out__{case_id}__"
        return {k[len(prefix):]: v for k, v in self.arrays.items() if k.startswith(prefix)}

    def digests(self, case_id):
        prefix = f"digest__{case_id}__"
        return {k[len(prefix):]: str(v) for k, v in self.arrays.items() if k.startswith(prefix)}

    def chain(self, case_id):
        f = self.fields(case_id)
        return ProteinChain(id=str(f["id"]), sequence=str(f["sequence"]), chain_id=str(f["chain_id"]),
                            entity_id=int(f["entity_id"]), residue_index=f["residue_index"],
                            insertion_code=f["insertion_code"], atom37_positions=f["atom37_positions"],
                            atom37_mask=f["atom37_mask"], confidence=f["confidence"], mmcif=None)


_GOLDENS = None


def _goldens():
    global _GOLDENS
    if _GOLDENS is None:
        _GOLDENS = Goldens()
    return _GOLDENS


def _reference(atoms):
    """An independent reading of a plain chain (no duplicate atom names in a residue, no MSE, text already stripped):
    the atoms with finite coordinates, residues by biotite, atom37 slots by atom name, coordinates on the 0.001 Å grid.
    {field: array} of the fields that depend on the chain."""
    atoms = atoms[np.isfinite(atoms.coord).all(axis=-1)]
    starts = get_residue_starts(atoms)
    residue = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, atoms.array_length())))
    positions = np.full((len(starts), residue_constants.atom_type_num, 3), np.nan, np.float32)
    mask = np.zeros(positions.shape[:2], bool)
    for k in range(atoms.array_length()):
        slot = residue_constants.atom_order.get(str(atoms.atom_name[k]))
        if slot is not None:
            positions[residue[k], slot] = _round(atoms.coord[k])
            mask[residue[k], slot] = True
    return {"sequence": np.asarray("".join(residue_constants.restype_3to1.get(str(r), "X")
                                           for r in atoms.res_name[starts])),
            "residue_index": atoms.res_id[starts].astype(np.int64),
            "insertion_code": atoms.ins_code[starts].astype("<U4"), "atom37_positions": positions,
            "atom37_mask": mask}


def _plain(atoms):
    """Whether :func:`_reference` reads a chain as esm 3.2.3 did."""
    starts = get_residue_starts(atoms)
    residue = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, atoms.array_length())))
    keys = list(zip(residue.tolist(), atoms.atom_name.tolist()))
    text = [atoms.atom_name, atoms.res_name, atoms.ins_code]
    return (len(set(keys)) == len(keys) and "MSE" not in set(atoms.res_name.tolist())
            and all(np.array_equal(np.char.strip(t), t) for t in text)
            and all(len(r) <= 3 for r in set(atoms.res_name.tolist()))
            and -1000 < atoms.res_id.min() and atoms.res_id.max() < 10000)


class GoldensTest(unittest.TestCase):
    """parse_chain against esm 3.2.3's goldens."""

    @classmethod
    def setUpClass(cls):
        cls.g = _goldens()

    def assertFieldsEqual(self, chain, expected, skip=()):
        got = C.chain_fields(chain)
        for name, value in expected.items():
            if name in skip:
                continue
            with self.subTest(field=name):
                self.assertEqual((got[name].dtype, got[name].shape), (value.dtype, value.shape))
                self.assertEqual(got[name].tobytes(), value.tobytes())

    def assertProtein(self, protein, expected):
        """The ESMProtein esm 3.5.1 makes of a chain whose ProteinChain fields are ``expected``
        (``from_protein_chain``): the sequence, the atom37 positions as a float32 tensor, plddt all ones, every other
        field unset (:data:`UNSET`)."""
        self.assertEqual(protein.sequence, str(expected["sequence"]))
        positions = expected["atom37_positions"]
        self.assertEqual((protein.coordinates.dtype, tuple(protein.coordinates.shape)),
                         (torch.float32, positions.shape))
        self.assertEqual(protein.coordinates.numpy().tobytes(), positions.tobytes())
        self.assertUnset(protein)

    def assertChainUnset(self, chain):
        """The ProteinChain's fields are :data:`C.FIELDS` (the goldens') and :data:`CHAIN_UNSET`, the latter unset."""
        self.assertEqual({f.name for f in dataclasses.fields(ProteinChain)}, set(C.FIELDS) | set(CHAIN_UNSET))
        for name, value in CHAIN_UNSET.items():
            self.assertIs(getattr(chain, name), value, name)

    def assertUnset(self, protein):
        """The ESMProtein's fields besides the sequence and the coordinates: plddt a float32 tensor of ones, one per
        residue, and the others unset (:data:`UNSET`)."""
        self.assertEqual({f.name for f in attr.fields(ESMProtein)}, {"sequence", "coordinates", "plddt"} | set(UNSET))
        n = len(protein.sequence)
        self.assertEqual((protein.plddt.dtype, tuple(protein.plddt.shape)), (torch.float32, (n,)))
        self.assertTrue(torch.equal(protein.plddt, torch.ones(n)))
        for name, value in UNSET.items():
            self.assertIs(getattr(protein, name), value, name)

    def test_provenance(self):
        self.assertEqual(self.g.provenance["esm"], "3.2.3")
        self.assertEqual(self.g.provenance["biotite"], "1.7.1")
        self.assertLess(C.GOLDENS.stat().st_size, 2 * 1024 ** 2)

    def test_the_fixed_chain_set(self):
        """The fixed chain set of the parity check (tests/resources/esm323_parse/fixed_chains.py): at least 8,000
        sampled chains parsed by esm 3.2.3, a digest for each chain esm 3.2.3 parsed."""
        with gzip.open(C.RESOURCES / "esm323_parse" / "fixed_chains.tsv.gz", "rt") as f:
            lines = [line.rstrip("\n").split("\t") for line in f if not line.startswith("#")]
        rows = [dict(zip(lines[0], line)) for line in lines[1:]]
        self.assertEqual(lines[0], ["set", "file", "assembly", "chain", "copy", "n_atoms", "n_res", "esm323", "digest"])
        self.assertGreaterEqual(sum(r["set"] == "sample" and r["esm323"] == "parsed" for r in rows), 8000)
        self.assertTrue(all(re.fullmatch("[0-9a-f]{32}", r["digest"]) for r in rows if r["esm323"] == "parsed"))

    def test_every_refused_case_is_classified(self):
        refused = {i for i, c in self.g.cases.items() if c["esm323"] != "parsed"}
        self.assertEqual(refused, set(REFUSED) | set(NEWLY_PARSED))
        self.assertTrue(set(RENUMBERED) <= {i for i, c in self.g.cases.items() if c["esm323"] == "parsed"})

    def test_parsed_by_esm323(self):
        n = 0
        for case_id, case in self.g.cases.items():
            if case["esm323"] != "parsed":
                continue
            with self.subTest(case=case_id):
                atoms = self.g.atoms(case_id)
                before = C.to_arrays(atoms)
                chain, protein = parse_chain(atoms)
                after = C.to_arrays(atoms)
                self.assertTrue(all(np.array_equal(before[k], after[k], equal_nan=True) for k in before))
                self.assertChainUnset(chain)
                if case["mode"] == "digest":
                    got = {k: C.field_digest(v) for k, v in C.chain_fields(chain).items()}
                    digests = self.g.digests(case_id)
                    self.assertEqual(got, digests)
                    self.assertEqual(C.field_digest(np.asarray(protein.sequence)), digests["sequence"])
                    self.assertEqual(C.field_digest(protein.coordinates.numpy()), digests["atom37_positions"])
                    self.assertUnset(protein)
                    n += 1
                    continue
                expected = self.g.fields(case_id)
                if case_id in RENUMBERED:
                    wrapped = expected["residue_index"]
                    if RENUMBERED[case_id] == "base":
                        expected = self.g.fields(case["base"])
                        self.assertEqual(len(wrapped), len(expected["residue_index"]) - 1)
                    self.assertFieldsEqual(chain, expected, skip=("residue_index",))
                    np.testing.assert_array_equal(chain.residue_index, atoms.res_id[get_residue_starts(atoms)])
                    self.assertGreaterEqual(int(chain.residue_index.max()), 10_000)
                    self.assertLess(int(wrapped.max()), 10_000)
                else:
                    self.assertFieldsEqual(chain, expected)
                self.assertProtein(protein, expected)
                n += 1
        self.assertEqual(n, sum(c["esm323"] == "parsed" for c in self.g.cases.values()))

    def test_refused_by_both(self):
        for case_id, pattern in REFUSED.items():
            with self.subTest(case=case_id):
                atoms = self.g.atoms(case_id)
                with self.assertRaises(ChainParseError) as cm:
                    parse_chain(atoms)
                message = str(cm.exception)
                self.assertRegex(message, r"^Protein chain B refused: " + pattern)

    def test_the_reference_reads_every_plain_golden(self):
        n = 0
        for case_id, case in self.g.cases.items():
            if case["esm323"] != "parsed" or case["mode"] != "full" or case_id in RENUMBERED:
                continue
            atoms = self.g.atoms(case_id)
            from foldmatch.utils.structure_parser import filter_residues
            atoms = filter_residues(atoms)
            if not _plain(atoms):
                continue
            with self.subTest(case=case_id):
                expected = self.g.fields(case_id)
                for name, value in _reference(atoms).items():
                    self.assertEqual(value.tobytes(), expected[name].tobytes(), name)
                n += 1
        self.assertGreaterEqual(n, 30)

    def test_newly_parsed(self):
        for case_id, how in NEWLY_PARSED.items():
            case = self.g.cases[case_id]
            with self.subTest(case=case_id, how=how):
                atoms = self.g.atoms(case_id)
                chain, protein = parse_chain(atoms)
                self.assertChainUnset(chain)
                if how == "probe":
                    expected = self.g.fields(case["base"])
                    probe = case["probe"]
                    base = self.g.atoms(case["base"])
                    starts = get_residue_starts(base, add_exclusive_stop=True)
                    residue = int(np.searchsorted(starts, probe, side="right")) - 1
                    self.assertEqual(str(base.atom_name[probe]), "CA")
                    positions = expected["atom37_positions"].copy()
                    positions[residue, _CA] = _round(atoms.coord[probe])
                    self.assertFalse(np.array_equal(positions, expected["atom37_positions"], equal_nan=True))
                    expected = {**expected, "atom37_positions": positions}
                    self.assertFieldsEqual(chain, expected)
                elif how == "ref":
                    expected = self.g.fields(case["ref"])
                    self.assertFieldsEqual(chain, expected)
                elif how == "renumbered":
                    expected = self.g.fields(case["base"])
                    self.assertFieldsEqual(chain, expected, skip=("residue_index",))
                    np.testing.assert_array_equal(chain.residue_index, expected["residue_index"] - 1100)
                    self.assertLessEqual(int(chain.residue_index.min()), -1000)
                else:
                    self.assertTrue(_plain(atoms))
                    self.assertGreaterEqual(float(np.abs(atoms.coord).max()), 1000.0)
                    got = C.chain_fields(chain)
                    expected = _reference(atoms)
                    for name, value in expected.items():
                        self.assertEqual(got[name].tobytes(), value.tobytes(), name)
                    n = len(chain.sequence)
                    self.assertEqual((str(chain.id), str(chain.chain_id), chain.entity_id), ("null", "A", 1))
                    np.testing.assert_array_equal(chain.confidence, np.ones(n, np.float32))
                self.assertProtein(protein, expected)

    def test_the_off_grid_fixture_is_the_goldens(self):
        """The fixture made now is the one the goldens were made from."""
        with tempfile.TemporaryDirectory() as tmp:
            s = get_structure_from_src(str(C.off_grid_assembly(Path(tmp))), "mmcif", assembly_id="1")
            chains = list(protein_chain_iter(s))
        self.assertEqual(len(chains), 6)
        for atoms in chains:
            case_id = f"offgrid_assembly_{atoms.chain_id[0]}_{int(atoms.sym_id[0])}"
            with self.subTest(case=case_id):
                stored = self.g.inputs(case_id)
                got = C.to_arrays(atoms)
                self.assertEqual(set(got), set(stored))
                for k in got:
                    self.assertEqual(got[k].tobytes(), stored[k].tobytes(), k)
                off = _round(atoms.coord) != atoms.coord
                self.assertEqual(bool(off.any()), int(atoms.sym_id[0]) > 0)


class ParseChainTest(unittest.TestCase):
    """The parse's contract beyond the goldens."""

    def setUp(self):
        s = get_structure_from_src(str(_PDB / "1acb.cif"), "mmcif")
        self.chain = next(c for c in protein_chain_iter(s) if str(c.chain_id[0]) == "B")

    def test_the_refusal_is_a_refusal_error(self):
        self.assertTrue(issubclass(ChainParseError, RefusalError))
        self.assertTrue(issubclass(ChainParseError, ValueError))

    def test_the_refusal_names_the_chain(self):
        atoms = self.chain.copy()
        atoms.coord[3, 2] = 1e5
        with self.assertRaisesRegex(ChainParseError, r"^Protein chain B refused: the z coordinate of atom "):
            parse_chain(atoms)
        with self.assertRaisesRegex(ChainParseError, r"^Protein chain B:2 refused: "):
            parse_chain(atoms, "B:2")
        atoms.add_annotation("sym_id", int)
        atoms.sym_id[:] = 3
        with self.assertRaisesRegex(ChainParseError, r"^Protein chain B:3 refused: "):
            parse_chain(atoms)

    def test_a_chain_without_amino_acids_is_refused(self):
        atoms = self.chain.copy()
        atoms.res_name[:] = "HOH"
        with self.assertRaisesRegex(ChainParseError, r"^Protein chain B refused: it has no amino-acid atoms$"):
            parse_chain(atoms)

    def test_the_coordinate_bound(self):
        self.assertEqual(MAX_ABS_COORDINATE, 1e5)
        for x, ok in ((np.float32(99999.99), True), (np.float32(-99999.99), True), (1e5, False), (-1e5, False),
                      (np.inf, False), (-np.inf, False), (np.nan, True)):
            with self.subTest(x=x):
                atoms = self.chain.copy()
                atoms.coord[7, 1] = x
                if ok:
                    chain, _ = parse_chain(atoms)
                    self.assertEqual(len(chain.sequence), 63)
                else:
                    with self.assertRaisesRegex(ChainParseError, r"the y coordinate"):
                        parse_chain(atoms)

    def test_a_nan_atom_is_an_absent_atom(self):
        atoms = self.chain.copy()
        k = np.flatnonzero(atoms.atom_name == "CB")[4]
        atoms.coord[k, 2] = np.nan
        keep = np.ones(atoms.array_length(), bool)
        keep[k] = False
        got = C.chain_fields(parse_chain(atoms)[0])
        expected = C.chain_fields(parse_chain(self.chain[keep])[0])
        for name in got:
            self.assertEqual(got[name].tobytes(), expected[name].tobytes(), name)

    def test_the_rounding_is_the_grid(self):
        atoms = self.chain.copy()
        rng = np.random.default_rng(7)
        atoms.coord = (atoms.coord.astype(np.float64) + rng.uniform(-3000, 3000, 3)).astype(np.float32)
        chain, protein = parse_chain(atoms)
        np.testing.assert_array_equal(chain.atom37_positions[:, _CA], _round(atoms.coord[atoms.atom_name == "CA"]))
        np.testing.assert_array_equal(protein.coordinates[:, _CA].numpy(), chain.atom37_positions[:, _CA])


class RecordsTest(unittest.TestCase):
    """The structure records read the parse's ProteinChain: true residue numbers, the span bound, the off-grid
    assembly end to end."""

    def setUp(self):
        s = get_structure_from_src(str(_PDB / "1acb.cif"), "mmcif")
        self.chain = next(c for c in protein_chain_iter(s) if str(c.chain_id[0]) == "B")

    def test_residue_numbers_are_true(self):
        atoms = self.chain.copy()
        atoms.res_id += 20_000
        geometry = chain_geometry(parse_chain(atoms)[0], "B")
        np.testing.assert_array_equal(geometry.res_id, atoms.res_id[get_residue_starts(atoms)])

    def test_the_residue_number_span(self):
        self.assertEqual(MAX_RESIDUE_SPAN, 1_000_000)
        starts = get_residue_starts(self.chain, add_exclusive_stop=True)
        for span, ok in ((MAX_RESIDUE_SPAN, True), (MAX_RESIDUE_SPAN + 1, False)):
            with self.subTest(span=span):
                atoms = self.chain.copy()
                first = int(atoms.res_id[0])
                atoms.res_id[starts[-2]:] = first + span
                chain, _ = parse_chain(atoms)        # the parse itself takes any span
                if ok:
                    self.assertEqual(int(np.ptp(chain_geometry(chain, "B").res_id)), span)
                else:
                    with self.assertRaisesRegex(StructureRecordError,
                                                rf"^chain B: residue numbers from {first} to {first + span} span "
                                                r"more than 1,000,000$"):
                        chain_geometry(chain, "B")

    def test_the_off_grid_assembly(self):
        """Every copy is recorded, the one beyond -1000 Å included; each row's CA is its residue's CA on the grid."""
        with tempfile.TemporaryDirectory() as tmp:
            structure, entities = get_structure_from_src(str(C.off_grid_assembly(Path(tmp))), "mmcif",
                                                         assembly_id="1", entities=True)
        chains = assembly_chains(structure, entities, 0)
        self.assertEqual([(i.geometry.name, i.copy) for _, i in chains],
                         [("A", 0), ("B", 0), ("A", 1), ("B", 1), ("A", 2), ("B", 2)])
        atoms_by_copy = {(str(c.chain_id[0]), int(c.sym_id[0])): c for c in protein_chain_iter(structure)}
        for protein, info in chains:
            with self.subTest(chain=info.geometry.name, copy=info.copy):
                atoms = atoms_by_copy[(info.geometry.name, info.copy)]
                ca = atoms[atoms.atom_name == "CA"]
                keys = list(zip(info.geometry.res_id.tolist(), info.geometry.ins_code.tolist()))
                has = np.isfinite(info.geometry.ca).all(axis=1)
                by_key = {(int(r), str(c) or NO_INS_CODE): _round(x)
                          for r, c, x in zip(ca.res_id, ca.ins_code, ca.coord)}
                for k, key in enumerate(keys):
                    if has[k]:
                        np.testing.assert_array_equal(info.geometry.ca[k], by_key[key])
                self.assertEqual(int(has.sum()), len(by_key))
                np.testing.assert_array_equal(protein.coordinates[:, _CA].numpy(), info.geometry.ca)


class DatasetRefusalTest(unittest.TestCase):
    """A chain the parse refuses stops a dataset pass as any chain that cannot be read did: an IOError naming the
    chain and the reason."""

    def test_a_coordinate_beyond_the_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = C.far_file(Path(tmp))
            dataset = EsmProtFromStructure(src_stream=[("far", str(path), "far")], src_location=SrcLocation.stream,
                                           structure_format=_MMCIF)
            expected = f"Error while creating ESMProtein from structure chain far.B: Protein chain B refused: " \
                       f"{C.FAR_REASON}"
            with self.assertRaisesRegex(IOError, "^" + re.escape(expected) + "$"):
                list(dataset)


class OffGridPathsTest(_Paths):
    """Every chain-level path gives ESM3 the parse's ESMProtein, its coordinates on the 0.001 Å grid, for a file whose
    coordinates are all off it (chain_parser_cases.off_grid_file); ESM3 and the aggregator stubbed."""

    def setUp(self):
        super().setUp()
        self.path = C.off_grid_file(self.tmp)
        structure = get_structure_from_src(str(self.path), "mmcif")
        self.expected = {}
        for atoms in protein_chain_iter(structure):
            protein = parse_chain(atoms)[1]
            ca = atoms[atoms.atom_name == "CA"]
            self.assertTrue((_round(ca.coord) != ca.coord).all(axis=1).all())
            self.assertEqual(len(ca), len(protein))
            np.testing.assert_array_equal(protein.coordinates[:, _CA].numpy(), _round(ca.coord))
            self.expected[str(atoms.chain_id[0])] = protein
        self.assertEqual(list(self.expected), ["A", "B"])

    def test_the_build_the_chain_lookup_the_query_and_the_api(self):
        self.assert_paths(self.path, _MMCIF, self.expected)

    def test_the_build_and_the_query_with_structure_records(self):
        built = list(EsmProtFromStructure(src_stream=[("x", str(self.path), "x")], src_location=SrcLocation.stream,
                                          structure_format=_MMCIF, geometry=True))
        self.esm3.proteins.clear()
        queried = FoldMatch().residue_embedding_by_chain_with_geometry(str(self.path), _MMCIF)
        self.assertEqual([name for _, name, _ in built], ["x.A", "x.B"])
        self.assertEqual(list(queried), ["A", "B"])
        for (protein, _, geometry), (chain, (_, query_geometry)), query_protein in zip(built, queried.items(),
                                                                                       self.esm3.proteins):
            with self.subTest(chain=chain):
                expected = self.expected[chain]
                self.assert_same(protein, expected)
                self.assert_same(query_protein, expected)
                np.testing.assert_array_equal(geometry.ca, expected.coordinates[:, _CA].numpy())
                np.testing.assert_array_equal(query_geometry.ca, geometry.ca)


class RefusedQueryChainTest(_Paths):
    """A query chain the parse refuses (chain_parser_cases.far_file, chain B): FoldMatch raises its ChainParseError
    (a ValueError: fm-search query structure refuses the file, query structures skips it); ESM3 stubbed."""

    def test_the_api_refuses_it(self):
        path = str(C.far_file(self.tmp))
        foldmatch = FoldMatch()
        calls = {
            "residue_embedding_by_chain": lambda: foldmatch.residue_embedding_by_chain(path, _MMCIF),
            "residue_embedding_by_chain B": lambda: foldmatch.residue_embedding_by_chain(path, _MMCIF, "B"),
            "residue_embedding_by_chain_with_geometry":
                lambda: foldmatch.residue_embedding_by_chain_with_geometry(path, _MMCIF),
            "residue_embedding": lambda: foldmatch.residue_embedding(path, _MMCIF),
            "compute_from_structure_file": lambda: list(compute_from_structure_file(
                Path(path), _MMCIF, Granularity.chain, accelerator=Accelerator.cpu)),
        }
        for name, call in calls.items():
            with self.subTest(call=name):
                with self.assertRaises(ChainParseError) as refused:
                    call()
                self.assertEqual(str(refused.exception), f"Protein chain B refused: {C.FAR_REASON}")
        # chain A alone is embedded
        self.esm3.proteins.clear()
        self.assertEqual(list(foldmatch.residue_embedding_by_chain(path, _MMCIF, "A")), ["A"])


if __name__ == "__main__":
    unittest.main()
