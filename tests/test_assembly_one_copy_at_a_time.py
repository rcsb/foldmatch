"""The assembly paths of the three commands do not build an mmCIF file's assembly: its chains are listed first, and the
atoms of each copy are made when its turn comes.

FoldMatch's assembly methods (fm-search query) refuse an assembly over max_res from the list alone, before any copy is
made; EsmAssemblyFromStructure (fm-search build structures and fm-embedding from-structures, assembly) stops making
copies where AssemblyCompleteModule stops embedding them (max_res_n); inference assembly-embedding needs the list alone
(test_assembly_chains.py). The atoms are those of the built assembly (test_assembly_chains.py). The fixture is 1acb with
an assembly of twelve copies of its chains, A (241 residues) and B (63)."""
import gc
import pickle
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from biotite.structure.io.pdbx import CIFCategory, CIFFile
from biotite.structure.transform import AffineTransformation

from foldmatch import FoldMatch
from foldmatch.dataset.esm_assembly_from_structure import EsmAssemblyFromStructure
from foldmatch.inference import assembly_complete_inference
from foldmatch.modules import assembly_complete_module
from foldmatch.modules.assembly_complete_module import AssemblyCompleteModule
from foldmatch.types.api_types import SrcLocation
from foldmatch.utils import structure_parser, structure_provider
from foldmatch.utils.esm.chain_parser import parse_chain
from foldmatch.utils.structure_parser import get_protein_chains_from_src, get_structure_from_src, protein_chain_iter
from foldmatch.utils.structure_provider import StructureProvider

_CIF = Path(__file__).parent / "resources" / "pdb" / "1acb.cif"
_COPIES = 12


def _many_copies(folder: Path) -> Path:
    """1acb with one assembly of _COPIES copies of A, B, C and D: turns about z, each 10 Å further along it."""
    cif = CIFFile.read(str(_CIF))
    ids = [str(k + 1) for k in range(_COPIES)]
    cif.block["pdbx_struct_assembly_gen"] = CIFCategory({
        "assembly_id": ["1"], "oper_expression": [f"1-{_COPIES}"], "asym_id_list": ["A,B,C,D"]})
    columns = {"id": ids}
    for i in range(3):
        for j in range(3):
            columns[f"matrix[{i + 1}][{j + 1}]"] = [f"{_turn(k)[i, j]:.10f}" for k in range(_COPIES)]
        columns[f"vector[{i + 1}]"] = [f"{10.0 * k * (i == 2):.5f}" for k in range(_COPIES)]
    cif.block["pdbx_struct_oper_list"] = CIFCategory(columns)
    path = folder / "many.cif"
    cif.write(str(path))
    return path


def _turn(k):
    c, s = np.cos(2 * np.pi * k / _COPIES), np.sin(2 * np.pi * k / _COPIES)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class _Case(unittest.TestCase):

    def setUp(self):
        self.path = _many_copies(Path(self.enterContext(tempfile.TemporaryDirectory())))
        built = get_structure_from_src(self.path, assembly_id="1")
        self.expected = [parse_chain(atom_ch)[1] for atom_ch in protein_chain_iter(built, 10)]
        self.assertEqual(len(self.expected), 2 * _COPIES)
        # From here on, no assembly is built; what is done, in order: a copy moved, a chain embedded
        self.enterContext(mock.patch.object(structure_parser, "get_assembly", side_effect=AssertionError("built")))
        self.done = []
        apply = AffineTransformation.apply

        def moved(transformation, atoms):
            self.done.append("copy")
            return apply(transformation, atoms)
        self.enterContext(mock.patch.object(AffineTransformation, "apply", moved))

    def esm3(self, _, protein):
        self.done.append(protein)
        return torch.full((len(protein) + 2, 4), float(len(self.done)))

    def assert_proteins(self, proteins, expected):
        self.assertEqual([p.sequence for p in proteins], [p.sequence for p in expected])
        for protein, same in zip(proteins, expected):
            self.assertTrue(np.array_equal(protein.coordinates.numpy(), same.coordinates.numpy(), equal_nan=True))


class FoldMatchTest(_Case):

    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch("foldmatch.foldmatch._load_res_model", return_value="ESM3"))
        self.enterContext(mock.patch("foldmatch.foldmatch._load_model", return_value=lambda x: x.mean(dim=0)))
        self.enterContext(mock.patch("foldmatch.foldmatch.per_residue_embedding", self.esm3))

    def test_each_copy_is_made_when_its_turn_comes(self):
        api = FoldMatch()
        for call in (api.residue_embedding_by_assembly,
                     lambda path, assembly_id: api.residue_embedding(path, assembly_id=assembly_id)):
            self.done.clear()
            call(self.path, assembly_id="1")
            self.assertEqual(["copy" if step == "copy" else "chain" for step in self.done],
                             ["copy", "chain", "chain"] * _COPIES)
            self.assert_proteins([step for step in self.done if step != "copy"], self.expected)

    def test_one_chain_of_each_copy(self):
        FoldMatch().residue_embedding(self.path, chain_id="B", assembly_id="1")
        self.assertEqual(self.done.count("copy"), _COPIES)
        self.assert_proteins([step for step in self.done if step != "copy"], self.expected[1::2])

    def test_with_geometry(self):
        chains = FoldMatch(min_res=100).residue_embedding_by_assembly_with_geometry(self.path, assembly_id="1")
        self.assert_proteins([step for step in self.done if step != "copy"], self.expected)
        self.assertEqual([(i.geometry.name, i.copy, i.n_res, i.embedded, i.entity) for _, i in chains],
                         [chain for k in range(_COPIES) for chain in (("A", k, 241, True, "1"),
                                                                      ("B", k, 63, False, "2"))])

    def test_too_long_is_refused_before_any_copy_is_made(self):
        total = 304 * _COPIES
        api = FoldMatch(max_res=total - 1)
        message = (f"Protein too long for embedding: the {2 * _COPIES} protein chains of assembly 1 have {total} "
                   f"residues \\(max {total - 1} residues\\)")
        for call in (api.residue_embedding_by_assembly, api.residue_embedding_by_assembly_with_geometry,
                     lambda path, assembly_id: api.residue_embedding(path, assembly_id=assembly_id)):
            with self.assertRaisesRegex(ValueError, message):
                call(self.path, assembly_id="1")
        with self.assertRaisesRegex(ValueError, f"the {_COPIES} copies of protein chain B in assembly 1 have"):
            FoldMatch(max_res=100).residue_embedding(self.path, chain_id="B", assembly_id="1")
        self.assertEqual(self.done, [])
        # max_res_n 0 is no limit: the same refusal, from the list alone
        with self.assertRaisesRegex(ValueError, message):
            api.residue_embedding_by_assembly(self.path, assembly_id="1", max_res_n=0)
        self.assertEqual(self.done, [])
        self.assertEqual(len(FoldMatch(max_res=total).residue_embedding_by_assembly(self.path, assembly_id="1")), 1)


    def test_max_res_n(self):
        """The chains a build with that max_res_n embeds (BuildTest.test_max_res_n), and no copy made after them."""
        api = FoldMatch()
        for max_res_n, chains in ((1, 1), (242, 1), (243, 2), (307, 2), (308, 3), (550, 3), (551, 4),
                                  (10 ** 9, 2 * _COPIES)):
            for call in (api.residue_embedding_by_assembly, api.residue_embedding_by_assembly_with_geometry):
                with self.subTest(max_res_n=max_res_n, method=call.__name__):
                    self.done.clear()
                    result = call(self.path, assembly_id="1", max_res_n=max_res_n)
                    self.assert_proteins([step for step in self.done if step != "copy"], self.expected[:chains])
                    self.assertEqual(self.done.count("copy"), (chains + 1) // 2)
                    rows = len(result["1"]) if isinstance(result, dict) else sum(len(r) for r, _ in result)
                    self.assertEqual(rows, sum(len(p) + 2 for p in self.expected[:chains]))

    def test_max_res_counts_the_chains_that_max_res_n_keeps(self):
        # max_res_n 308 keeps A, B and the second A: 241 + 63 + 241 residues
        for name in ("residue_embedding_by_assembly", "residue_embedding_by_assembly_with_geometry"):
            with self.subTest(method=name):
                self.done.clear()
                self.assertTrue(getattr(FoldMatch(max_res=545), name)(self.path, assembly_id="1", max_res_n=308))
                self.done.clear()
                with self.assertRaisesRegex(ValueError, r"the first 3 protein chains of assembly 1 \(up to max_res_n "
                                                        r"308\) have 545 residues \(max 544 residues\)"):
                    getattr(FoldMatch(max_res=544), name)(self.path, assembly_id="1", max_res_n=308)
                self.assertEqual(self.done, ["copy"] * 2)  # before any ESM3 pass


class BuildTest(_Case):

    def items(self, **kwargs):
        (item,) = EsmAssemblyFromStructure(src_stream=[("x", str(self.path), "x")], src_location=SrcLocation.stream,
                                           min_res_n=10, **kwargs)
        self.assertEqual(item[1], "x-1")
        return item[0]

    def test_the_esm3_inputs(self):
        self.assert_proteins(self.items(), self.expected)
        self.assertEqual(self.done, ["copy"] * _COPIES)
        self.assert_proteins([protein for protein, _ in self.items(records=True)], self.expected)

    def test_max_res_n(self):
        """No copy is made that AssemblyCompleteModule would not embed: the same vector with all of them, at every
        limit around the rows of the first chains (243, 65)."""
        self.enterContext(mock.patch.object(assembly_complete_module, "per_residue_embedding", self.esm3))
        everything = self.items()
        self.assertEqual(len(self.items(max_res_n=10 ** 9)), 2 * _COPIES)
        for max_res_n, chains in ((1, 1), (242, 1), (243, 2), (307, 2), (308, 3), (550, 3), (551, 4), (615, 4),
                                  (616, 5)):
            with self.subTest(max_res_n=max_res_n):
                self.done.clear()
                proteins = self.items(max_res_n=max_res_n)
                self.assertEqual(len(proteins), chains)
                self.assertEqual(self.done, ["copy"] * ((chains + 1) // 2))
                self.assert_proteins(proteins, self.expected[:chains])
                module = AssemblyCompleteModule("ESM3", lambda rows, mask: (rows.shape, mask.sum()), max_res_n)
                steps = []
                for given in (proteins, everything):
                    self.done.clear()
                    (shape, n), names = module.predict_step([(given, "x-1")], 0)
                    steps.append((shape, int(n), names, len(self.done)))
                self.assertEqual(steps[0], steps[1])
                self.assertEqual(steps[0][3], chains)

    def test_max_res_n_with_records(self):
        """A record pass stops where the plain pass stops, and makes no copy after it."""
        for max_res_n in (1, 242, 243, 307, 308, 550, 551, 615, 616, 10 ** 9):
            with self.subTest(max_res_n=max_res_n):
                self.done.clear()
                plain = self.items(max_res_n=max_res_n)
                copies = self.done[:]
                self.done.clear()
                self.assert_proteins([protein for protein, _ in self.items(records=True, max_res_n=max_res_n)], plain)
                self.assertEqual(self.done, copies)

    def test_the_provider_reads_once(self):
        provider = StructureProvider()
        with mock.patch.object(structure_provider, "get_protein_chains_from_src",
                               wraps=get_protein_chains_from_src) as read:
            first = provider.get_protein_chains("x", str(self.path), assembly_id="1")
            self.assertIs(provider.get_protein_chains("x", str(self.path), assembly_id="1"), first)
            self.assertEqual(read.call_count, 1)
            # A DataLoader worker's copy keeps nothing
            pickled = pickle.dumps(provider)
            self.assertLess(len(pickled), 1000)
            pickle.loads(pickled).get_protein_chains("x", str(self.path), assembly_id="1")
            self.assertEqual(read.call_count, 2)
            self.assertEqual(provider.get_protein_chains("x", str(self.path), assembly_id="1", min_res_n=64).names,
                             ("A",) * _COPIES)
            self.assertIsNotNone(provider.get_protein_chains("x", str(self.path), assembly_id="1", min_res_n=64,
                                                             entities=True).entities)
            self.assertEqual(read.call_count, 4)

    def test_one_structure_at_a_time(self):
        """The file's atoms of one item are let go before the next file is read."""
        read, alive = [], []

        def reading(*args, **kwargs):
            gc.collect()
            alive.append(sum(chains() is not None for chains in read))
            chains = get_protein_chains_from_src(*args, **kwargs)
            read.append(weakref.ref(chains))
            return chains
        rows = [(name, str(self.path), name) for name in "xyz"]
        with mock.patch.object(structure_provider, "get_protein_chains_from_src", reading):
            for records in (False, True):
                read.clear()
                list(EsmAssemblyFromStructure(src_stream=rows, src_location=SrcLocation.stream, records=records))
        self.assertEqual(alive, [0] * 6)

    def test_memory_errors_are_not_the_chains(self):
        """No memory for a copy: the MemoryError itself, in both modes."""
        with mock.patch.object(AffineTransformation, "apply", side_effect=MemoryError("no memory")):
            for records in (False, True):
                with self.subTest(records=records), self.assertRaises(MemoryError):
                    self.items(records=records)

    def test_the_pass_gives_the_dataset_its_limit(self):
        """fm-embedding from-structures assembly --max-res-n (assembly_complete_inference.predict)."""
        class Stop(Exception):
            pass
        with mock.patch.object(assembly_complete_inference, "EsmAssemblyFromStructure", side_effect=Stop) as dataset:
            for max_res_n in (0, 243):
                with self.assertRaises(Stop):
                    assembly_complete_inference.predict([("x", str(self.path), "x")], SrcLocation.stream,
                                                        max_res_n=max_res_n)
                self.assertEqual(dataset.call_args.kwargs["max_res_n"], max_res_n)


if __name__ == "__main__":
    unittest.main()
