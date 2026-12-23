"""get_assembly_chains lists the chains of an assembly exactly as get_protein_chains lists those of the assembly biotite
builds, and get_protein_chains_from_src makes the same chains, bit for bit; both refuse what get_structure_from_src
refuses, without building the assembly."""
import io
import pickle
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from biotite.structure import concatenate
from biotite.structure.io.pdbx import BinaryCIFBlock, BinaryCIFCategory, BinaryCIFFile, CIFCategory, \
    CIFFile, compress, get_structure, set_structure
from biotite.structure.io.pdbx.convert import _get_transformations

from foldmatch.dataset.residue_assembly_embedding_from_tensor_file import ResidueAssemblyEmbeddingFromTensorFile
from foldmatch.errors import RefusalError
from foldmatch.types.api_types import SrcLocation
from foldmatch.utils import structure_parser, structure_provider
from foldmatch.utils.structure_parser import get_assembly_chains, get_protein_chains, \
    get_protein_chains_from_src, get_structure_from_src, protein_chains_with_sizes
from foldmatch.utils.structure_provider import StructureProvider

_RESOURCES = Path(__file__).parent / "resources"
_1ACB = get_structure(CIFFile.read(str(_RESOURCES / "pdb" / "1acb.cif")), model=1, use_author_fields=False)
_SIZES = (0, 5, 10, 30, 60, 64, 300)


def _atoms(chain, first, last, name=None, hetero=False):
    """Residues first to last of chain A (241 residues) or B (63) of 1acb, as chain ``name``."""
    atoms = _1ACB[(_1ACB.chain_id == chain) & (_1ACB.res_id >= first) & (_1ACB.res_id <= last)].copy()
    atoms.chain_id[:] = name or chain
    atoms.hetero[:] = hetero
    return atoms


def _pieces():
    """Chains in pieces that others separate: A before and after B, C (of 1acb's B) around D; E, free amino acids of
    HETATM records before and after its ATOM records; F, HETATM alone; and the waters."""
    water = _1ACB[_1ACB.res_name == "HOH"].copy()
    water.chain_id[:] = "W"
    return concatenate([
        _atoms("A", 1, 60), _atoms("B", 5, 5, "E", hetero=True), _atoms("B", 1, 40),
        _atoms("A", 61, 120), _atoms("B", 8, 30, "C"), _atoms("B", 8, 36, "E"), _atoms("A", 150, 220, "D"),
        _atoms("B", 31, 60, "C"), _atoms("B", 50, 51, "E", hetero=True), _atoms("B", 20, 34, "F", hetero=True), water])


def _rotation(k):
    """0.7 k radians about z, then 0.3 k about x."""
    (c, s), (d, t) = ((np.cos(a * k), np.sin(a * k)) for a in (0.7, 0.3))
    return np.array([[1, 0, 0], [0, d, -t], [0, t, d]]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _file(generators, atoms=None, operators=12):
    """A CIF file of ``atoms`` (_pieces) whose assemblies are the rows (assembly ID, operators, chains). Each operator
    is a rotation and a translation of its own; the first is the identity."""
    cif = CIFFile()
    set_structure(cif, _pieces() if atoms is None else atoms, data_block="x")
    ids = [*map(str, range(1, operators + 1)), "P", "X0"]
    columns = {"id": ids}
    for i in range(3):
        for j in range(3):
            columns[f"matrix[{i + 1}][{j + 1}]"] = [f"{_rotation(k)[i, j]:.10f}" for k in range(len(ids))]
        columns[f"vector[{i + 1}]"] = [f"{(17.31 + i) * k:.5f}" for k in range(len(ids))]
    cif.block["pdbx_struct_oper_list"] = CIFCategory(columns)
    cif.block["pdbx_struct_assembly_gen"] = CIFCategory(dict(zip(
        ("assembly_id", "oper_expression", "asym_id_list"), map(list, zip(*generators)))))
    return cif


def _text(cif):
    out = io.StringIO()
    cif.write(out)
    return out.getvalue()


def _same_chains(test, chains, expected):
    """The (AtomArray, size) pairs are the expected ones: the same atoms, annotations and coordinates, bit for bit."""
    chains, expected = list(chains), list(expected)
    test.assertEqual([size for _, size in chains], [size for _, size in expected])
    for (atoms, _), (built, _) in zip(chains, expected):
        names = built.get_annotation_categories()
        test.assertEqual(sorted(atoms.get_annotation_categories()), sorted(names))
        for name in names:
            test.assertEqual(atoms.get_annotation(name).dtype, built.get_annotation(name).dtype, name)
            test.assertTrue(np.array_equal(atoms.get_annotation(name), built.get_annotation(name)), name)
        test.assertEqual(atoms.coord.dtype, built.coord.dtype)
        test.assertEqual(atoms.coord.tobytes(), built.coord.tobytes())


def _outcome(call):
    try:
        return call()
    except RefusalError as e:
        return type(e), str(e), type(e.__cause__)


class AssemblyChainsTest(unittest.TestCase):

    def check(self, cif, assembly_id="1", built=False, sizes=_SIZES):
        """Equal to the built assembly's, at every size; ``built``: whether biotite is left to build it."""
        text = _text(cif)
        assembly = _outcome(lambda: get_structure_from_src(io.StringIO(text), assembly_id=assembly_id))
        for min_res_n in sizes:
            expected = assembly if isinstance(assembly, tuple) else get_protein_chains(assembly, min_res_n)
            with mock.patch.object(structure_parser, "get_assembly", wraps=structure_parser.get_assembly) as build:
                chains = _outcome(lambda: get_assembly_chains(
                    io.StringIO(text), assembly_id=assembly_id, min_res_n=min_res_n))
                made = _outcome(lambda: get_protein_chains_from_src(
                    io.StringIO(text), assembly_id=assembly_id, min_res_n=min_res_n))
            self.assertEqual(chains, expected)
            self.assertEqual(build.called, built)
            if isinstance(assembly, tuple):
                self.assertEqual(made, expected)
                continue
            self.assertEqual((made.names, len(made)), (expected, len(expected)))
            for _ in range(2):  # they can be made again
                _same_chains(self, made, protein_chains_with_sizes(assembly, min_res_n))
            self.assertEqual(made.sizes, tuple(size for _, size in made))
        return assembly if isinstance(assembly, tuple) else get_protein_chains(assembly)

    def test_records(self):
        everything = "A,B,C,D,E,F,W"
        for name, rows, chains in (
                ("one copy", [("1", "1", everything)], "ABCEDF"),
                ("copies", [("1", "1,2,3", everything)], "ABCEDF" * 3),
                ("a range and an ID", [("1", "(1-3,P)", "B,A")], "AB" * 4),
                ("a product", [("1", "(X0,P)(1-3)", "B")], "B" * 6),
                ("rows of other chains", [("1", "1,2", "B"), ("1", "1,2", "A")], "BABA"),
                ("rows of unequal copies", [("1", "1", "B"), ("1", "1-3", "A,D")], "BADADAD"),
                ("a chain in two rows", [("1", "1,2", "B"), ("1", "3", "A,B,D")], "BADBB"),
                ("copies numbered apart in one row", [("1", "1", "B"), ("1", "2,3", "A,B")], "BABAB"),
                ("other assemblies between", [("2", "1-4", "A"), ("1", "1", "A"), ("3", "2", "B"), ("1", "2", "A")],
                 "AA"),
                ("chains the file does not have", [("1", "1,2", "Z,A,Y")], "AA"),
                ("no protein", [("1", "1,2", "W")], "")):
            with self.subTest(records=name):
                self.assertEqual("".join(self.check(_file(rows))), chains)

    def test_pieces_joined_where_the_chain_between_is_absent(self):
        """A's two pieces follow each other where B is absent: what min_res_n counts is then read from one piece."""
        tail = [_atoms("A", 1, 5), _atoms("B", 1, 63), _atoms("A", 6, 6)]
        for rows in ([("1", "1", "A")], [("1", "1", "A,B")], [("1", "1", "A"), ("1", "2,3", "A,B"), ("1", "4", "B")]):
            cif = _file(rows, concatenate(tail))
            for min_res_n in (5, 6):
                with self.subTest(rows=rows, min_res_n=min_res_n):
                    text = _text(cif)
                    self.assertEqual(
                        get_assembly_chains(io.StringIO(text), assembly_id="1", min_res_n=min_res_n),
                        get_protein_chains(get_structure_from_src(io.StringIO(text), assembly_id="1"), min_res_n))
        one, both = ([("1", "1", chains)] for chains in ("A", "A,B"))
        sizes = [get_assembly_chains(io.StringIO(_text(_file(rows, concatenate(tail)))), assembly_id="1", min_res_n=6)
                 for rows in (one, both)]
        self.assertEqual(sizes, [("A",), ("B",)])  # the piece of one residue is no polymer

    def test_random_records(self):
        draw = random.Random(7)
        atoms = _pieces()
        expressions = ("1", "2", "1,2", "1-3", "(1-4)", "(1,3-5)", "P", "(X0)(1-3)", "(1-2)(3-4)", "(P,1)(2-3)")
        for k in range(60):
            rows = [(draw.choice("112"), draw.choice(expressions),
                     ",".join(draw.sample("ABCDEFWZ", draw.randint(1, 8)))) for _ in range(draw.randint(1, 6))]
            rows.append(("1", "1", "A"))
            with self.subTest(k=k, rows=rows):
                self.check(_file(rows, atoms), sizes=(0, 30))

    def test_one_chain_id(self):
        """The copies of one chain ID: A and E are in pieces, W is water and Z is not in the file."""
        text = _text(_file([("1", "1", "B,E"), ("1", "(X0)(2-3)", "A,B,E,W"), ("1", "4", "A")]))
        assembly = get_structure_from_src(io.StringIO(text), assembly_id="1")
        for chain_id, copies in (("A", 3), ("B", 3), ("E", 3), ("W", 0), ("Z", 0)):
            for min_res_n in (0, 30):
                with self.subTest(chain_id=chain_id, min_res_n=min_res_n):
                    chains = get_protein_chains_from_src(io.StringIO(text), assembly_id="1", min_res_n=min_res_n,
                                                         chain_id=chain_id)
                    _same_chains(self, chains, protein_chains_with_sizes(assembly, min_res_n, chain_id))
                    if not min_res_n:
                        self.assertEqual(chains.names, (chain_id,) * copies)

    def test_a_whole_file(self):
        """The chains of the structure as it is, without a copy number; and the file's entities."""
        path = _RESOURCES / "pdb" / "1acb.cif"
        chains = get_protein_chains_from_src(path, entities=True)
        structure, entities = get_structure_from_src(path, entities=True)
        _same_chains(self, chains, protein_chains_with_sizes(structure))
        self.assertEqual(chains.entities, entities)
        self.assertIsNone(get_protein_chains_from_src(path, assembly_id="1").entities)
        self.assertEqual(get_protein_chains_from_src(path, assembly_id="1", entities=True).entities, entities)
        # Also where the assembly is left to biotite: a chain twice in a row
        twice = _text(_file([("1", "1,2", "A,B,A")]))
        chains = get_protein_chains_from_src(io.StringIO(twice), assembly_id="1", entities=True)
        self.assertEqual(chains.entities,
                         get_structure_from_src(io.StringIO(twice), assembly_id="1", entities=True)[1])
        self.assertIsNotNone(chains.entities)

    def test_the_operations_are_biotites(self):
        """_transformations, which reads each column once, gives biotite's numbers, bit for bit."""
        category = _file([("1", "1", "A")], _atoms("B", 5, 8)).block["pdbx_struct_oper_list"]
        ours, theirs = structure_parser._transformations(category), _get_transformations(category)
        self.assertEqual(list(ours), list(theirs))
        self.assertEqual(len(ours), 14)
        for name, transformation in theirs.items():
            for part in ("center_translation", "rotation", "target_translation"):
                a, b = getattr(ours[name], part), getattr(transformation, part)
                self.assertEqual((a.dtype, a.shape, a.tobytes()), (b.dtype, b.shape, b.tobytes()), (name, part))

    def test_records_left_to_biotite(self):
        """Refused with biotite's own reason, or a chain twice in a row, whose copies biotite can number alike."""
        def without(category):
            cif = _file([("1", "1", "A")])
            del cif.block[category]
            return cif
        for name, cif, assembly_id in (
                ("an unknown assembly", _file([("1", "1", "A")]), "7"),
                ("an unknown operator", _file([("1", "1,99", "A")]), "1"),
                ("operators that do not parse", _file([("1", "1-x", "A")]), "1"),
                ("none of its chains in the file", _file([("1", "1", "Y,Z")]), "1"),
                ("no generators", without("pdbx_struct_assembly_gen"), "1"),
                ("no operators", without("pdbx_struct_oper_list"), "1"),
                ("a chain twice in a row", _file([("1", "1,2", "A,B,A"), ("1", "1-3", "A,A"), ("1", "2", "A")]), "1")):
            with self.subTest(records=name):
                outcome = self.check(cif, assembly_id, built=True)
                self.assertEqual(outcome[0] is RefusalError, "twice" not in name)

    def test_formats(self):
        rows = [("1", "1,2", "B"), ("1", "3", "A,B,D")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.bcif"
            compress(BinaryCIFFile({"x": BinaryCIFBlock({
                name: BinaryCIFCategory({key: column.as_array(str) for key, column in category.items()})
                for name, category in _file(rows).block.items()})})).write(str(path))
            with mock.patch.object(structure_parser, "get_assembly", side_effect=AssertionError):
                self.assertEqual(get_assembly_chains(path, "binarycif", assembly_id="1"), tuple("BADBB"))
        whole = _RESOURCES / "pdb" / "1acb.cif"
        self.assertEqual(get_assembly_chains(whole, assembly_id=None), ("A", "B"))


    def test_first_model_alone(self):
        """A file whose second model has a chain that the first does not have."""
        cif = _file([("1", "1,2", "A,B")], concatenate([_atoms("A", 1, 60), _atoms("B", 1, 60)]))
        site = {name: column.as_array(str) for name, column in cif.block["atom_site"].items()}
        site["pdbx_PDB_model_num"] = np.where(site["label_asym_id"] == "B", "2", "1")
        cif.block["atom_site"] = CIFCategory(site)
        self.assertEqual(self.check(cif), ("A", "A"))

    def test_the_callers_mistakes(self):
        path = str(_RESOURCES / "pdb" / "1acb.cif")
        for source, structure_format, assembly_id in (
                (path, "mmcif", 1), (b"data_x", "mmcif", "1"), (io.BytesIO(b"data_x"), "mmcif", "1"),
                (io.StringIO("data_x"), "binarycif", "1"), ("data_x\nloop_\n", "mmcif", "1")):
            with self.subTest(source=source, assembly_id=assembly_id):
                with self.assertRaises(TypeError) as expected:
                    get_structure_from_src(source, structure_format, assembly_id=assembly_id)
                with self.assertRaises(TypeError) as raised:
                    get_assembly_chains(source, structure_format, assembly_id=assembly_id)
                self.assertEqual(str(raised.exception), str(expected.exception))


class ProviderTest(unittest.TestCase):

    def test_entries_and_copies_of_the_provider(self):
        """The same assembly ID of two entries is two requests, and a pickled provider keeps nothing."""
        provider = StructureProvider()
        sources = {name: str(_RESOURCES / "pdb" / f"{name}.cif") for name in ("1acb", "2uzi")}
        chains = {name: get_assembly_chains(path, assembly_id="1") for name, path in sources.items()}
        self.assertNotEqual(chains["1acb"], chains["2uzi"])
        for name in ("1acb", "2uzi", "1acb"):
            self.assertEqual(provider.get_assembly_chains(name, sources[name], assembly_id="1"), chains[name])
        read = mock.Mock(return_value=sources["1acb"])
        pickle.loads(pickle.dumps(provider)).get_assembly_chains("1acb", read, assembly_id="1")
        read.assert_called_once()

    def test_read_once_and_never_built(self):
        provider = StructureProvider()
        path = str(_RESOURCES / "pdb" / "1acb.cif")
        with mock.patch.object(structure_provider, "get_assembly_chains", wraps=get_assembly_chains) as read, \
                mock.patch.object(structure_parser, "get_assembly", side_effect=AssertionError("assembly built")):
            for _ in range(2):
                self.assertEqual(provider.get_assembly_chains("1acb", path, assembly_id="1"), ("A", "B"))
            self.assertEqual(read.call_count, 1)
            self.assertEqual(provider.get_assembly_chains("1acb", path, assembly_id="1", min_res_n=64), ("A",))
            dataset = ResidueAssemblyEmbeddingFromTensorFile(
                src_stream=[("1acb", path, "1", "1acb-1")], src_location=SrcLocation.stream,
                res_embedding_location=_RESOURCES / "embeddings")
            self.assertEqual(dataset[0][1], "1acb-1")


if __name__ == "__main__":
    unittest.main()
