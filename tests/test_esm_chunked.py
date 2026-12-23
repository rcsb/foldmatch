"""P12 C5: query-chunked geometric attention (ESM3 trunk) and chunked k-NN graph (VQ-VAE structure encoder) for
chains over 2,000 residues, or over the model's own limit, installed per model instance (foldmatch.utils.esm.chunked).

No weights: esm's modules with random weights (small sizes) and a tiny ESM3 built by ``esm_open`` from a tiny weights
file (as in ``test_esm_lean_load.py``), whose structure encoder, built by ``loaders.structure_encoder``, is a tiny one
loaded from a tiny weights file. The threshold and the pair budget are lowered through the module's private constants
to force splits on short chains, or the model gets its own limit (``OwnLimitTest``). The real model,
split against unsplit, and chains over 2,000 residues are checked by the P12 C5 evidence (verify/c5).
"""
import contextlib
import copy
import functools
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from esm.layers.geom_attention import GeometricReasoningOriginalImpl
from esm.models import esm3 as esm3_module
from esm.models import vqvae
from esm.models.vqvae import StructureTokenEncoder
from esm.utils import misc
from esm.utils.constants import esm3 as C
from esm.utils.structure.affine3d import build_affine3d_from_coordinates

from foldmatch import foldmatch as api
from foldmatch.foldmatch import FoldMatch
from foldmatch.utils.esm import chunked, loaders
from foldmatch.utils.esm.chain_parser import parse_chain
from foldmatch.utils.structure_parser import get_structure_from_src, protein_chain_iter

# esm's own objects, as they are before any FoldMatch model is built
_GEOM_FORWARD = GeometricReasoningOriginalImpl.forward
_FIND_KNN_EDGES = StructureTokenEncoder.__dict__["find_knn_edges"]
_KNN_GRAPH = misc.knn_graph
_ESM3 = esm3_module.ESM3
_ENCODER = StructureTokenEncoder
_TINY = {"d_model": 64, "n_heads": 4, "v_heads": 4, "n_layers": 3}
_2UZI = f"{os.path.dirname(__file__)}/resources/pdb/2uzi.cif"
_MPS = torch.backends.mps.is_available()
# the split rule holds on every device (D4 (a)); "meta" needs no data, so the dispatch is checked off the CPU everywhere
_DEVICES = ["cpu", "meta"] + (["mps"] if _MPS else [])
_ESM_MESSAGE = "Coordinate pairwise distances exceed max supported distance (1000000.0). "


def _backbone(L, g, nan_frac=0.1):
    """N, CA, C of a random chain; about ``nan_frac`` of the residues without coordinates (NaN)."""
    ca = torch.cumsum(torch.randn(L, 3, generator=g) * 2.2, 0)
    x = torch.stack([ca + torch.randn(L, 3, generator=g) * 0.8, ca, ca + torch.randn(L, 3, generator=g) * 0.8], 1)
    x[torch.rand(L, generator=g) < nan_frac] = float("nan")
    return x


def _geom_inputs(L, device, g, c_s=48, sequence_ids=True, dtype=torch.float32):
    """A geometric attention's inputs for a batch of 2: residues without frames, two chains, the second protein
    padded over its last fifth (no frames; sequence_id 1 there when ``sequence_ids``, else ``None``)."""
    coords = torch.stack([_backbone(L, g), _backbone(L, g)]).to(device)
    coords[1, L - L // 5:] = float("nan")
    affine, affine_mask = build_affine3d_from_coordinates(coords)
    s = (torch.randn(2, L, c_s, generator=g) * 3).to(device, dtype)
    chain_id = torch.zeros(2, L, dtype=torch.long, device=device)
    chain_id[:, L // 2:] = 1
    sequence_id = None
    if sequence_ids:
        sequence_id = torch.zeros(2, L, dtype=torch.long, device=device)
        sequence_id[1, L - L // 5:] = 1
    return s, affine, affine_mask, sequence_id, chain_id


def _geom_module(device="cpu", c_s=48, v_heads=4, **kwargs):
    """esm's GeometricReasoningOriginalImpl, random weights and non-zero head scales (esm initialises them at 0)."""
    torch.manual_seed(0)
    m = GeometricReasoningOriginalImpl(c_s, v_heads, **kwargs).eval()
    with torch.no_grad():
        m.distance_scale_per_head.normal_()
        m.rotation_scale_per_head.normal_()
    return m.to(device)


def _in_trunk(*modules):
    """A stand-in ESM3 whose trunk (``transformer``) holds ``modules``."""
    holder = torch.nn.Module()
    holder.transformer = torch.nn.ModuleList(modules)
    return holder


def _knn_inputs(L, device, g, padded=True, no_coordinates=False):
    """knn_graph's inputs for a batch of 2: CA traces with residues without coordinates (zeroed, as find_knn_edges
    does; every residue with ``no_coordinates``), the second protein padded over its last fifth when ``padded``, and
    sequence ids: none, all zero, two sequences."""
    coords = torch.stack([_backbone(L, g, 0.2), _backbone(L, g, 0.2)]).to(device)
    coord_mask = torch.isfinite(coords).all(-1).all(-1)
    if no_coordinates:
        coord_mask[:] = False
    coords[~coord_mask] = 0
    padding = torch.zeros(2, L, dtype=torch.bool, device=device)
    if padded:
        padding[1, L - L // 5:] = True
    two = torch.zeros(2, L, dtype=torch.long, device=device)
    two[:, L // 3:] = 1
    sequence_ids = {"none": None, "zeros": torch.zeros(2, L, dtype=torch.long, device=device), "two": two}
    return coords[..., 1, :], coord_mask, padding, sequence_ids


def _encoder_coords(L, g, device="cpu"):
    """StructureTokenEncoder.encode's coordinates (1, L, 3, 3): N, CA, C, some residues without coordinates."""
    return _backbone(L, g)[None].to(device)


def _tiny_esm3(**kwargs):
    """esm's ESM3 with ``_TINY``'s sizes, whatever sizes the caller passes (esm_open passes the real ones)."""
    return _ESM3(**{**kwargs, **_TINY})


def _tiny_encoder(*args, **kwargs):
    """esm's StructureTokenEncoder with small sizes, whatever sizes the caller passes (loaders.structure_encoder
    passes the real ones)."""
    return _ENCODER(d_model=32, n_heads=1, v_heads=4, n_layers=1, d_out=8, n_codes=4096)


def _structure_protein(path=_2UZI):
    atoms = next(iter(protein_chain_iter(get_structure_from_src(path, "mmcif"))))
    return parse_chain(atoms)[1]


@contextlib.contextmanager
def _limits(max_unsplit, pair_budget=None):
    """The threshold (and the pair budget) lowered for the block."""
    with mock.patch.object(chunked, "_MAX_UNSPLIT_RESIDUES", max_unsplit), \
            mock.patch.object(chunked, "_PAIR_BUDGET", chunked._PAIR_BUDGET if pair_budget is None else pair_budget):
        yield


@contextlib.contextmanager
def _spies():
    """Spies on esm's geometric attention forward and k-NN graph and on the chunked ones (each still runs)."""
    with mock.patch.object(GeometricReasoningOriginalImpl, "forward", autospec=True,
                           side_effect=_GEOM_FORWARD) as esm_geom, \
            mock.patch.object(vqvae, "knn_graph", wraps=_KNN_GRAPH) as esm_knn, \
            mock.patch.object(chunked, "_geom_attention_chunked", wraps=chunked._geom_attention_chunked) as geom, \
            mock.patch.object(chunked, "_knn_graph_chunked", wraps=chunked._knn_graph_chunked) as knn:
        yield {"esm_geom": esm_geom, "esm_knn": esm_knn, "geom": geom, "knn": knn}


def _calls_on(spy, module):
    """Calls of a spy on esm's geometric attention forward made for ``module`` (the VQ-VAE's own geometric blocks
    call it too)."""
    return sum(1 for call in spy.call_args_list if call.args[0] is module)


def _relative_difference(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max())


class GeomAttentionChunkedTest(unittest.TestCase):
    """_geom_attention_chunked against esm's GeometricReasoningOriginalImpl.forward."""
    device = "cpu"

    def test_one_block_is_bit_identical(self):
        g = torch.Generator().manual_seed(0)
        for config in ({}, {"bias": True}, {"mask_and_zero_frameless": False}, {"num_vector_messages": 2}):
            m = _geom_module(self.device, **config)
            for L in (1, 9, 64):
                for sequence_ids in (False, True):
                    with self.subTest(config=config, L=L, sequence_ids=sequence_ids):
                        args = _geom_inputs(L, self.device, g, sequence_ids=sequence_ids)
                        with torch.no_grad():
                            expected = _GEOM_FORWARD(m, *args)
                            got = chunked._geom_attention_chunked(m, *args, rows_per_block=L)
                        self.assertEqual(got.dtype, expected.dtype)
                        self.assertTrue(torch.equal(got, expected))

    def test_split_rows_are_close(self):
        g = torch.Generator().manual_seed(1)
        m = _geom_module(self.device)
        for L in (9, 64):
            for sequence_ids in (False, True):
                args = _geom_inputs(L, self.device, g, sequence_ids=sequence_ids)
                with torch.no_grad():
                    expected = _GEOM_FORWARD(m, *args)
                    for rows in (1, 7, L - 1):
                        with self.subTest(L=L, sequence_ids=sequence_ids, rows_per_block=rows):
                            got = chunked._geom_attention_chunked(m, *args, rows_per_block=rows)
                            self.assertEqual(got.shape, expected.shape)
                            self.assertLess(_relative_difference(got, expected), 1e-5)


@unittest.skipUnless(_MPS, "MPS only")
class MpsGeomAttentionChunkedTest(GeomAttentionChunkedTest):
    device = "mps"

    def test_bfloat16_autocast_keeps_esm_s_dtypes(self):
        """Under a bfloat16 autocast (MPS's mirrors CUDA's, where ESM3 runs it): one block gives esm's bits and dtype;
        split blocks stay close."""
        g = torch.Generator().manual_seed(2)
        m = _geom_module(self.device).to(torch.bfloat16)
        args = _geom_inputs(40, self.device, g, dtype=torch.bfloat16)
        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16):
            expected = _GEOM_FORWARD(m, *args)
            one = chunked._geom_attention_chunked(m, *args, rows_per_block=40)
            split = chunked._geom_attention_chunked(m, *args, rows_per_block=7)
        self.assertEqual(expected.dtype, torch.bfloat16)
        self.assertEqual(one.dtype, expected.dtype)
        self.assertTrue(torch.equal(one, expected))
        self.assertEqual(split.dtype, expected.dtype)
        self.assertLess(_relative_difference(split, expected), 1e-2)


class KnnChunkedTest(unittest.TestCase):
    """_knn_graph_chunked against esm's misc.knn_graph."""
    device = "cpu"

    def test_edges_and_mask_equal_esm_s(self):
        g = torch.Generator().manual_seed(3)
        cases = [(5, False, False), (5, True, False), (40, True, False), (40, True, True), (200, True, False)]
        for L, padded, no_coordinates in cases:
            ca, coord_mask, padding, sequence_ids = _knn_inputs(L, self.device, g, padded, no_coordinates)
            for name, sequence_id in sequence_ids.items():
                for no_knn in (16, 3):
                    expected = _KNN_GRAPH(ca, coord_mask, padding, sequence_id, no_knn=no_knn)
                    for rows in sorted({1, 7, L}):
                        with self.subTest(L=L, padded=padded, no_coordinates=no_coordinates, sequence_id=name,
                                          no_knn=no_knn, rows_per_block=rows):
                            edges, mask = chunked._knn_graph_chunked(ca, coord_mask, padding, sequence_id,
                                                                     no_knn=no_knn, rows_per_block=rows)
                            self.assertEqual(edges.shape, (2, L, min(no_knn, L)))
                            self.assertTrue(torch.equal(edges, expected[0]))
                            self.assertTrue(torch.equal(mask, expected[1]))

    def test_out_of_range_distance_raises_esm_s_error(self):
        def inputs(x, coord_mask):
            ca = torch.zeros(1, 4, 3, device=self.device)
            ca[0, 3, 0] = x
            return (ca, torch.tensor([coord_mask], device=self.device),
                    torch.zeros(1, 4, dtype=torch.bool, device=self.device), None)
        # every residue with coordinates: the far pair is in the first block; the first two without: the far pair
        # (2, 3) is only in a later block, so every block is checked, not the first alone
        cases = (([True] * 4, (1, 3, 4)), ([False, False, True, True], (1, 2)))
        for x in (2e6, 1e6, -2e6, float("inf")):
            for coord_mask, rows_options in cases:
                for rows in rows_options:
                    with self.subTest(x=x, coord_mask=coord_mask, rows_per_block=rows):
                        with self.assertRaises(ValueError) as esm_error:
                            _KNN_GRAPH(*inputs(x, coord_mask), no_knn=16)
                        with self.assertRaises(ValueError) as error:
                            chunked._knn_graph_chunked(*inputs(x, coord_mask), no_knn=16, rows_per_block=rows)
                        self.assertEqual(str(error.exception), str(esm_error.exception))
                        self.assertEqual(str(error.exception), _ESM_MESSAGE)

    def test_blocks_hold_only_their_edges(self):
        """The blocks concatenated hold B x L x k edges and mask bytes, not each block's whole (B, rows, L) sort."""
        g = torch.Generator().manual_seed(9)
        L, k = 200, 16
        ca, coord_mask, padding, sequence_ids = _knn_inputs(L, self.device, g)
        cat = torch.cat
        inputs = []

        def spy(tensors, *args, **kwargs):
            inputs.append(list(tensors))
            return cat(tensors, *args, **kwargs)
        with mock.patch.object(chunked.torch, "cat", side_effect=spy):
            edges, mask = chunked._knn_graph_chunked(ca, coord_mask, padding, sequence_ids["two"], no_knn=k,
                                                     rows_per_block=7)
        self.assertEqual(len(inputs), 2)
        for name, blocks, out in (("edges", inputs[0], edges), ("mask", inputs[1], mask)):
            with self.subTest(name):
                self.assertEqual(len(blocks), -(-L // 7))
                for block in blocks:
                    self.assertEqual(block.untyped_storage().nbytes(), block.numel() * block.element_size())
                self.assertEqual(sum(block.untyped_storage().nbytes() for block in blocks),
                                 2 * L * k * out.element_size())

    def test_far_residue_without_coordinates_is_not_checked(self):
        ca, coord_mask, padding, _ = (torch.zeros(1, 4, 3, device=self.device), None, None, None)
        ca[0, 3, 0] = 2e6
        coord_mask = torch.tensor([[True, True, True, False]], device=self.device)
        padding = torch.zeros(1, 4, dtype=torch.bool, device=self.device)
        expected = _KNN_GRAPH(ca, coord_mask, padding, None, no_knn=16)
        got = chunked._knn_graph_chunked(ca, coord_mask, padding, None, no_knn=16, rows_per_block=1)
        self.assertTrue(torch.equal(got[0], expected[0]))
        self.assertTrue(torch.equal(got[1], expected[1]))


@unittest.skipUnless(_MPS, "MPS only")
class MpsKnnChunkedTest(KnnChunkedTest):
    device = "mps"


class ThresholdTest(unittest.TestCase):
    """At or below the threshold esm's own function runs; above it, the chunked one."""

    def test_shipped_constants(self):
        self.assertEqual(chunked._MAX_UNSPLIT_RESIDUES, 2000)
        self.assertEqual(chunked._PAIR_BUDGET, 1 << 18)
        self.assertEqual(chunked._TRUNK_SPECIAL_TOKENS, 2)

    def test_rows_per_block(self):
        with _limits(10, 30):
            self.assertEqual([chunked._rows_per_block(n) for n in (1, 5, 13, 30, 31, 1000)], [1, 5, 2, 1, 1, 1])
        self.assertEqual(chunked._rows_per_block(2003), (1 << 18) // 2003)

    def test_geometric_attention_counts_residues_without_bos_and_eos(self):
        g = torch.Generator().manual_seed(4)
        m = _geom_module()
        chunked.install_chunked_geometric_attention(_in_trunk(m))
        for positions, split in ((11, False), (12, False), (13, True), (40, True)):
            args = _geom_inputs(positions, "cpu", g)
            with self.subTest(positions=positions), _limits(10, 30), _spies() as spy, torch.no_grad():
                got = m(*args)
                self.assertEqual(spy["esm_geom"].call_count, 0 if split else 1)
                self.assertEqual(spy["geom"].call_count, 1 if split else 0)
                if split:
                    self.assertEqual(spy["geom"].call_args.kwargs, {"rows_per_block": 30 // positions or 1})
                    self.assertLess(_relative_difference(got, _GEOM_FORWARD(m, *args)), 1e-5)
                else:
                    self.assertIs(spy["esm_geom"].call_args.args[0], m)
                    self.assertTrue(torch.equal(got, _GEOM_FORWARD(m, *args)))

    def test_shipped_threshold_on_the_trunk(self):
        """2,000 residues + BOS + EOS: esm's forward; 2,001: chunked (the chunked call itself is stubbed); on every
        device."""
        for device in _DEVICES:
            m = _geom_module(device)
            chunked.install_chunked_geometric_attention(_in_trunk(m))
            for positions, split in ((2002, False), (2003, True)):
                s = torch.zeros(1, positions, 48, device=device)
                with self.subTest(device=device, positions=positions), \
                        mock.patch.object(GeometricReasoningOriginalImpl, "forward", autospec=True) as esm_geom, \
                        mock.patch.object(chunked, "_geom_attention_chunked") as geom:
                    m(s, None, None, None, None)
                    self.assertEqual(esm_geom.call_count, 0 if split else 1)
                    self.assertEqual(geom.call_count, 1 if split else 0)
                    if split:
                        self.assertEqual(geom.call_args.kwargs, {"rows_per_block": (1 << 18) // 2003})

    def test_knn_counts_residues(self):
        g = torch.Generator().manual_seed(5)
        encoder = chunked.install_chunked_knn(_tiny_encoder())
        for residues, split in ((10, False), (11, True), (40, True)):
            coords = _encoder_coords(residues, g)
            affine_mask = build_affine3d_from_coordinates(coords)[1]
            padding = torch.zeros(1, residues, dtype=torch.bool)
            with self.subTest(residues=residues), _limits(10, 30), _spies() as spy:
                got = encoder.find_knn_edges(coords, padding, coord_mask=affine_mask,
                                             sequence_id=torch.zeros(1, residues, dtype=torch.long), knn=16)
                self.assertEqual(spy["esm_knn"].call_count, 0 if split else 1)
                self.assertEqual(spy["knn"].call_count, 1 if split else 0)
                if split:
                    self.assertEqual(spy["knn"].call_args.kwargs["rows_per_block"], max(1, 30 // residues))
            expected = _FIND_KNN_EDGES.__func__(coords, padding, coord_mask=affine_mask,
                                                sequence_id=torch.zeros(1, residues, dtype=torch.long), knn=16)
            self.assertTrue(torch.equal(got[0], expected[0]))
            self.assertTrue(torch.equal(got[1], expected[1]))

    def test_shipped_threshold_on_the_knn(self):
        """2,000 residues: esm's k-NN; 2,001: chunked (both stubbed); on every device."""
        for device in _DEVICES:
            encoder = chunked.install_chunked_knn(_tiny_encoder().to(device))
            for residues, split in ((2000, False), (2001, True)):
                coords = torch.zeros(1, residues, 3, 3, device=device)
                mask = torch.ones(1, residues, dtype=torch.bool, device=device)
                with self.subTest(device=device, residues=residues), \
                        mock.patch.object(vqvae, "knn_graph", return_value=(None, None)) as esm_knn, \
                        mock.patch.object(chunked, "_knn_graph_chunked", return_value=(None, None)) as knn:
                    encoder.find_knn_edges(coords, ~mask, coord_mask=mask, sequence_id=None, knn=16)
                    self.assertEqual(esm_knn.call_count, 0 if split else 1)
                    self.assertEqual(knn.call_count, 1 if split else 0)

    def test_split_encoder_gives_esm_s_tokens(self):
        g = torch.Generator().manual_seed(6)
        torch.manual_seed(0)
        plain = _tiny_encoder().eval()
        hooked = chunked.install_chunked_knn(copy.deepcopy(plain))
        coords = _encoder_coords(60, g)
        with torch.inference_mode(), _limits(10, 100), _spies() as spy:
            expected = plain.encode(coords)[1]
            got = hooked.encode(coords)[1]
        self.assertEqual(spy["knn"].call_count, 1)
        self.assertEqual(spy["esm_knn"].call_count, 1)  # the plain encoder's
        self.assertTrue(torch.equal(got, expected))

    def test_split_encoder_raises_esm_s_error(self):
        g = torch.Generator().manual_seed(7)
        torch.manual_seed(0)
        plain = _tiny_encoder().eval()
        hooked = chunked.install_chunked_knn(copy.deepcopy(plain))
        coords = _encoder_coords(30, g)
        last = int(torch.isfinite(coords[0]).all(-1).all(-1).nonzero()[-1])
        coords[0, last] -= 2e6   # a residue with a frame (esm's mask is one-sided: x < 1e6), 2e6 A away
        for encoder in (plain, hooked):
            with self.subTest(hooked=encoder is hooked), _limits(10, 100), torch.inference_mode():
                with self.assertRaises(ValueError) as error:
                    encoder.encode(coords)
                self.assertEqual(str(error.exception), _ESM_MESSAGE)

    def test_inference_mode_no_grad_and_grad(self):
        g = torch.Generator().manual_seed(8)
        m = _geom_module()
        hooked = copy.deepcopy(m)
        chunked.install_chunked_geometric_attention(_in_trunk(hooked))
        encoder = chunked.install_chunked_knn(_tiny_encoder())
        args = _geom_inputs(30, "cpu", g)
        coords = _encoder_coords(30, g)
        affine_mask = build_affine3d_from_coordinates(coords)[1]
        knn_args = (coords, torch.zeros(1, 30, dtype=torch.bool))
        knn_kwargs = {"coord_mask": affine_mask, "sequence_id": torch.zeros(1, 30, dtype=torch.long), "knn": 16}
        expected_edges = _FIND_KNN_EDGES.__func__(*knn_args, **knn_kwargs)
        for name, mode in (("inference_mode", torch.inference_mode), ("no_grad", torch.no_grad),
                           ("grad", contextlib.nullcontext)):
            with self.subTest(name), _limits(10, 100), _spies() as spy:
                with mode():
                    got = hooked(*args)
                    expected = _GEOM_FORWARD(m, *args)
                    edges = encoder.find_knn_edges(*knn_args, **knn_kwargs)
                self.assertEqual(spy["geom"].call_count, 1)
                self.assertEqual(spy["knn"].call_count, 1)
                self.assertLess(_relative_difference(got.detach(), expected.detach()), 1e-5)
                self.assertTrue(torch.equal(edges[0], expected_edges[0]))
                self.assertTrue(torch.equal(edges[1], expected_edges[1]))
                if name == "grad":
                    got.square().sum().backward()
                    expected.square().sum().backward()
                    for (k, a), (_, b) in zip(hooked.named_parameters(), m.named_parameters()):
                        self.assertLess(_relative_difference(a.grad, b.grad), 1e-4, k)


class _TinyWeights(unittest.TestCase):
    """A data root with the residue-annotation CSV, a tiny ESM3's weights at ``ESM_WEIGHTS_FILE`` and a tiny structure
    encoder's at ``loaders.structure_encoder``'s file; esm's ESM3 and StructureTokenEncoder take the tiny sizes."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / C.RESID_CSV).parent.mkdir(parents=True, exist_ok=True)
        (self.root / C.RESID_CSV).write_text("label,label_clean,count\na,A,3\nb,B,2\n")
        weights = self.root / loaders.ESM_WEIGHTS_FILE
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(0)
        with mock.patch.object(loaders, "data_root", return_value=self.root):
            source = _tiny_esm3(structure_encoder_fn=None, structure_decoder_fn=None, function_decoder_fn=None,
                                tokenizers=loaders.get_model_tokenizers())
        torch.save({k: v.to(torch.bfloat16) for k, v in source.state_dict().items()}, weights)
        torch.manual_seed(1)
        torch.save(_tiny_encoder().state_dict(), weights.parent / "esm3_structure_encoder_v0.pth")
        for patcher in (mock.patch.object(loaders, "data_root", return_value=self.root),
                        mock.patch.object(esm3_module, "ESM3", _tiny_esm3),
                        mock.patch.object(vqvae, "StructureTokenEncoder", _tiny_encoder)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def assertHooked(self, model):
        geom = model.transformer.blocks[0].geom_attn
        forward = vars(geom)["forward"]
        self.assertIsInstance(forward, functools.partial)
        self.assertIs(forward.func, chunked._geom_attention_forward)
        self.assertEqual(forward.args, (geom,))
        self.assertEqual([name for name, m in model.transformer.named_modules() if "forward" in vars(m)],
                         ["blocks.0.geom_attn"])

    def assertKnnHooked(self, encoder):
        self.assertIs(vars(encoder)["find_knn_edges"], chunked._find_knn_edges)
        self.assertFalse([name for name, m in encoder.named_modules() if "forward" in vars(m)])


@contextlib.contextmanager
def _without_hooks(model):
    """``model`` with esm's code for the block: the trunk's installed forward and the built encoder's k-NN removed."""
    geom = model.transformer.blocks[0].geom_attn
    encoder = model._structure_encoder
    forward = vars(geom).pop("forward")
    knn = vars(encoder).pop("find_knn_edges") if encoder is not None else None
    try:
        yield
    finally:
        geom.forward = forward
        if knn is not None:
            encoder.find_knn_edges = knn


class InstallTest(_TinyWeights):

    def test_esm_open_installs_on_the_trunk_s_geometric_attention(self):
        self.assertHooked(loaders.esm_open("cpu"))

    def test_the_encoder_esm3_builds_has_the_chunked_knn(self):
        model = loaders.esm_open("cpu")
        encoder = model.get_structure_encoder()
        self.assertIsInstance(encoder, StructureTokenEncoder)
        self.assertKnnHooked(encoder)
        self.assertKnnHooked(loaders.structure_encoder("cpu"))

    def test_hooks_survive_esm_to_device_and_a_rebuilt_encoder_has_its_own(self):
        model = loaders.esm_open("cpu")
        encoder = model.get_structure_encoder()
        devices = ["cpu", "mps"] if _MPS else ["cpu"]
        for device in devices:
            with self.subTest(device=device):
                self.assertIs(loaders.esm_to_device(model, device), model)
                self.assertIsNone(model._structure_encoder)
                self.assertHooked(model)
                rebuilt = model.get_structure_encoder()
                self.assertIsNot(rebuilt, encoder)
                self.assertEqual(next(rebuilt.parameters()).device.type, device)
                self.assertKnnHooked(rebuilt)
                encoder = rebuilt
        model.to("cpu", torch.bfloat16)   # the cast esm_to_device makes on CUDA
        self.assertHooked(model)

    def test_per_residue_embedding_runs_esm_s_code_at_the_shipped_threshold(self):
        model = loaders.esm_open("cpu")
        protein = _structure_protein()
        with _spies() as spy:
            rows = loaders.per_residue_embedding(model, protein)
        self.assertEqual((spy["geom"].call_count, spy["knn"].call_count), (0, 0))
        trunk = model.transformer.blocks[0].geom_attn
        self.assertEqual((_calls_on(spy["esm_geom"], trunk), spy["esm_knn"].call_count), (1, 1))
        with _without_hooks(model):
            expected = loaders.per_residue_embedding(model, protein)
        self.assertTrue(torch.equal(rows, expected))

    def test_per_residue_embedding_split(self):
        """114 residues, split at 50 into blocks of 7 rows (trunk: 116 positions; k-NN: 114 residues): rows close to
        esm's, structure tokens equal."""
        model = loaders.esm_open("cpu")
        protein = _structure_protein()
        self.assertEqual(len(protein), 114)
        with _limits(50, 7 * 116), _spies() as spy:
            rows = loaders.per_residue_embedding(model, protein)
            with torch.inference_mode():
                tokens = model.encode(protein).structure
        self.assertEqual(spy["geom"].call_args.kwargs, {"rows_per_block": 7})
        self.assertEqual(spy["knn"].call_args.kwargs["rows_per_block"], 7 * 116 // 114)
        # 7 * 116 // 114 is also 7: the shapes show that the trunk sees N + 2 positions and the k-NN N residues.
        self.assertEqual(spy["geom"].call_args.args[1].shape[-2], len(protein) + 2)
        self.assertEqual(spy["knn"].call_args.args[0].shape[-2], len(protein))
        trunk = model.transformer.blocks[0].geom_attn
        self.assertEqual((_calls_on(spy["esm_geom"], trunk), spy["esm_knn"].call_count), (0, 0))
        with _without_hooks(model):
            expected = loaders.per_residue_embedding(model, protein)
            with torch.inference_mode():
                expected_tokens = model.encode(protein).structure
        self.assertTrue(torch.equal(tokens, expected_tokens))
        self.assertLess(_relative_difference(rows, expected), 1e-5)


class OwnLimitTest(_TinyWeights):
    """A model built with its own limit (``esm_open(max_unsplit=)``, ``FoldMatch(max_unsplit_res=)``)."""

    def _calls(self, model, protein):
        """The calls of the trunk's and the k-NN's chunked code in one pass, and its rows."""
        with _spies() as spy:
            rows = loaders.per_residue_embedding(model, protein)
        return (spy["geom"].call_count, spy["knn"].call_count), rows

    def test_the_limit_is_the_longest_chain_not_split(self):
        """114 residues: split with a limit of 113, not with 114; the rows are close to esm's, or esm's."""
        protein = _structure_protein()
        expected = self._calls(loaders.esm_open("cpu"), protein)[1]
        for limit, calls in ((113, (1, 1)), (114, (0, 0)), (None, (0, 0))):
            with self.subTest(limit=limit), mock.patch.object(chunked, "_PAIR_BUDGET", 7 * 116):
                got, rows = self._calls(loaders.esm_open("cpu", max_unsplit=limit), protein)
                self.assertEqual(got, calls)
                self.assertLess(_relative_difference(rows, expected), 1e-5)
                if calls == (0, 0):
                    self.assertTrue(torch.equal(rows, expected))

    def test_the_limit_belongs_to_the_model(self):
        """Other models keep the default, and the model's own limit holds over the default, in both directions."""
        protein = _structure_protein()
        low, high, default = (loaders.esm_open("cpu", max_unsplit=n) for n in (50, 5000, None))
        for model, calls in ((low, (1, 1)), (high, (0, 0)), (default, (0, 0)), (low, (1, 1))):
            self.assertEqual(self._calls(model, protein)[0], calls)
        with _limits(50):
            for model, calls in ((low, (1, 1)), (high, (0, 0)), (default, (1, 1))):
                self.assertEqual(self._calls(model, protein)[0], calls)

    def test_a_rebuilt_encoder_and_a_copy_keep_the_limit(self):
        protein = _structure_protein()
        model = loaders.esm_open("cpu", max_unsplit=50)
        self.assertEqual(self._calls(model, protein)[0], (1, 1))
        loaders.esm_to_device(model, "cpu")
        self.assertIsNone(model._structure_encoder)
        self.assertEqual(self._calls(model, protein)[0], (1, 1))
        self.assertEqual(self._calls(copy.deepcopy(model), protein)[0], (1, 1))
        with mock.patch.object(vqvae, "StructureTokenEncoder", _ENCODER):   # pickle names esm's class
            encoder = pickle.loads(pickle.dumps(model._structure_encoder))
        self.assertEqual(vars(encoder)["find_knn_edges"].keywords, {"max_unsplit": 50})

    def test_installing_again_replaces_the_limit(self):
        m, encoder = _geom_module(), _tiny_encoder()
        for limit, keywords in ((50, {"max_unsplit": 50}), (70, {"max_unsplit": 70}), (None, {})):
            chunked.install_chunked_geometric_attention(_in_trunk(m), limit)
            self.assertEqual(vars(m)["forward"].keywords, keywords)
            chunked.install_chunked_knn(encoder, limit)
            self.assertEqual(getattr(vars(encoder)["find_knn_edges"], "keywords", {}), keywords)
        self.assertIs(vars(encoder)["find_knn_edges"], chunked._find_knn_edges)

    def test_foldmatch_passes_its_limit_to_esm3(self):
        for kwargs, split in (({}, 0), ({"max_unsplit_res": 5000}, 0), ({"max_unsplit_res": 50}, 1)):
            with self.subTest(**kwargs):
                model = FoldMatch(**kwargs)
                model.load_residue_embedding(torch.device("cpu"))
                with _spies() as spy:
                    model.residue_embedding(_2UZI, chain_id="A")
                self.assertEqual((spy["geom"].call_count, spy["knn"].call_count), (split, split))

    def test_a_bad_limit_is_refused_before_the_load(self):
        self.assertEqual([loaders.check_max_unsplit(n) for n in (None, 1)], [None, 1])
        with mock.patch.object(loaders, "_meta_build", side_effect=AssertionError("ESM3 was built")), \
                mock.patch.object(api, "_load_res_model", side_effect=AssertionError("ESM3 was loaded")):
            for bad in (0, -1, True, 500.0, "500"):
                for call in (lambda: loaders.esm_open("cpu", max_unsplit=bad),
                             lambda: FoldMatch(max_unsplit_res=bad)):
                    with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "integer of at least 1"):
                        call()


class IsolationTest(_TinyWeights):
    """Per instance: esm's classes and module globals, and models built without FoldMatch's loaders, keep esm's
    code."""

    def test_esm_s_globals_are_untouched(self):
        model = loaders.esm_open("cpu")
        loaders.per_residue_embedding(model, _structure_protein())
        self.assertIs(GeometricReasoningOriginalImpl.forward, _GEOM_FORWARD)
        self.assertIs(StructureTokenEncoder.__dict__["find_knn_edges"], _FIND_KNN_EDGES)
        self.assertIs(vqvae.knn_graph, _KNN_GRAPH)
        self.assertIs(misc.knn_graph, _KNN_GRAPH)

    def test_other_instances_keep_esm_s_code(self):
        hooked = loaders.esm_open("cpu")
        hooked.get_structure_encoder()
        torch.manual_seed(0)
        other = _tiny_esm3(structure_encoder_fn=lambda device: _tiny_encoder().to(device).eval(),
                           structure_decoder_fn=None, function_decoder_fn=None,
                           tokenizers=hooked.tokenizers).eval()
        self.assertFalse([name for name, m in other.named_modules() if "forward" in vars(m)])
        other_encoder = other.get_structure_encoder()
        self.assertNotIn("find_knn_edges", vars(other_encoder))
        protein = _structure_protein()
        with _limits(50, 7 * 116), _spies() as spy:
            loaders.per_residue_embedding(other, protein)
        self.assertEqual((spy["geom"].call_count, spy["knn"].call_count), (0, 0))
        trunk = other.transformer.blocks[0].geom_attn
        self.assertEqual((_calls_on(spy["esm_geom"], trunk), spy["esm_knn"].call_count), (1, 1))

    def test_copies_carry_their_own_hooks(self):
        model = loaders.esm_open("cpu")
        model.get_structure_encoder()
        clone = copy.deepcopy(model)
        self.assertHooked(clone)
        self.assertKnnHooked(clone._structure_encoder)
        geom = model.transformer.blocks[0].geom_attn
        encoder = model._structure_encoder
        with mock.patch.object(vqvae, "StructureTokenEncoder", _ENCODER):   # pickle names esm's class
            copies = {"geom": pickle.loads(pickle.dumps(_in_trunk(geom))),
                      "encoder": pickle.loads(pickle.dumps(encoder))}
        for name, restored in copies.items():
            with self.subTest(name):
                if name == "geom":
                    forward = vars(restored.transformer[0])["forward"]
                    self.assertIs(forward.func, chunked._geom_attention_forward)
                    self.assertIs(forward.args[0], restored.transformer[0])
                else:
                    self.assertKnnHooked(restored)

    def test_stand_ins_are_returned_unchanged(self):
        for stand_in in ("ESM3", None, object()):
            self.assertIs(chunked.install_chunked_geometric_attention(stand_in), stand_in)
            self.assertIs(chunked.install_chunked_knn(stand_in), stand_in)


if __name__ == "__main__":
    unittest.main()
