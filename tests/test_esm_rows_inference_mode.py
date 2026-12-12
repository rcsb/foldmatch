"""P12 C3: ESM3's rows from a forward that stops after the last block, run under inference mode and returned as a copy
made after it; the aggregator without autograd, its vector returned as such a copy.

No weights: a tiny randomly initialised ESM3 (FoldMatch's tokenizers; residue-annotation labels from a placeholder
CSV, never read for an input without annotations) and a tiny aggregator. The real model's rows are compared with
esm's own ``forward_and_sample`` in ``test_esm_geom_attn.py`` (GeomAttnOffTest) and by the P12 parity runs.
"""
import contextlib
import functools
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from esm.models.esm3 import ESM3
from esm.models.vqvae import StructureTokenEncoder
from esm.sdk.api import ESMProtein, SamplingConfig
from esm.utils.constants import esm3 as C

from foldmatch.foldmatch import FoldMatch, _load_model
from foldmatch.model.residue_embedding_aggregator import ResidueEmbeddingAggregator
from foldmatch.utils.esm import loaders
from foldmatch.utils.esm.chain_parser import parse_chain
from foldmatch.utils.structure_parser import get_structure_from_src, protein_chain_iter

_TEST_PATH = os.path.dirname(__file__)
_1ACB = f"{_TEST_PATH}/resources/pdb/1acb.cif"
_2UZI = f"{_TEST_PATH}/resources/pdb/2uzi.cif"
D_MODEL = 64
N_LAYERS = 3
INFERENCE_ERROR = "Inference tensors cannot be saved for backward"


def _tiny_structure_encoder(device):
    torch.manual_seed(1)
    with torch.device(device):
        return StructureTokenEncoder(d_model=32, n_heads=1, v_heads=4, n_layers=1, d_out=8, n_codes=4096).eval()


def _tiny_esm3(tmp: Path):
    """An ESM3 of ``D_MODEL`` and ``N_LAYERS`` blocks (block 0 with geometric attention, as in ESM3), random weights."""
    (tmp / C.RESID_CSV).parent.mkdir(parents=True, exist_ok=True)
    (tmp / C.RESID_CSV).write_text("label,label_clean,count\na,A,3\nb,B,2\n")
    with mock.patch.object(loaders, "data_root", return_value=tmp):
        tokenizers = loaders.get_model_tokenizers()
    torch.manual_seed(0)
    return ESM3(d_model=D_MODEL, n_heads=4, v_heads=4, n_layers=N_LAYERS,
                structure_encoder_fn=_tiny_structure_encoder, structure_decoder_fn=lambda x: x,
                function_decoder_fn=lambda x: x, tokenizers=tokenizers).eval()


def _tiny_aggregator():
    """A ResidueEmbeddingAggregator of ``D_MODEL`` features, random weights (parameters require grad, as built)."""
    torch.manual_seed(2)
    return ResidueEmbeddingAggregator(input_features=D_MODEL, dim_feedforward=2 * D_MODEL, hidden_layer=D_MODEL,
                                      nhead=4, num_layers=1, res_block_layers=1)


def _structure_protein(path=_2UZI):
    atoms = next(iter(protein_chain_iter(get_structure_from_src(path, "mmcif"))))
    return parse_chain(atoms)[1]


def _reference_rows(model, protein):
    """per_residue_embedding before P12 C3: esm's forward_and_sample (every head, all hidden states, sampling)."""
    with torch.inference_mode(), loaders.geometric_attention_off(model, off=protein.coordinates is None):
        return model.forward_and_sample(
            model.encode(protein), SamplingConfig(return_per_residue_embeddings=True)).per_residue_embedding


class TinyModelTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model = _tiny_esm3(Path(cls.tmp.name))
        cls.proteins = {"sequence": ESMProtein(sequence="MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"),
                        "structure": _structure_protein()}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class RowsOnlyForwardTest(TinyModelTest):

    def test_rows_equal_the_full_forward_before_the_final_norm(self):
        for name, protein in self.proteins.items():
            with self.subTest(name):
                rows = loaders.per_residue_embedding(self.model, protein)
                expected = _reference_rows(self.model, protein)
                self.assertEqual(rows.dtype, torch.float32)
                self.assertEqual(tuple(rows.shape), (len(protein) + 2, D_MODEL))
                self.assertTrue(torch.equal(rows, expected))
                # the pre-norm stream, not the final norm's output that feeds the heads
                with torch.no_grad():
                    self.assertFalse(torch.equal(rows, self.model.transformer.norm(expected)))

    def test_rows_equal_the_last_hidden_state_of_the_stack(self):
        hidden = {}
        stack = self.model.transformer

        def spy(*args, **kwargs):
            out = type(stack).forward(stack, *args, **kwargs)
            hidden["last"] = out[2][-1]
            return out
        protein = self.proteins["structure"]
        with mock.patch.object(stack, "forward", side_effect=spy):
            _reference_rows(self.model, protein)
        self.assertEqual(len(stack.blocks), N_LAYERS)
        self.assertTrue(torch.equal(loaders.per_residue_embedding(self.model, protein), hidden["last"][0]))

    def test_no_final_norm_no_heads_no_stack_call(self):
        model = self.model
        modules = {"stack": model.transformer, "norm": model.transformer.norm, "heads": model.output_heads,
                   "last block": model.transformer.blocks[-1]}
        for name, protein in self.proteins.items():
            with self.subTest(name), contextlib.ExitStack() as stack:
                forward_and_sample = stack.enter_context(mock.patch.object(model, "forward_and_sample"))
                logits = stack.enter_context(mock.patch.object(model, "logits"))
                spies = {key: stack.enter_context(mock.patch.object(module, "forward", wraps=module.forward))
                         for key, module in modules.items()}
                loaders.per_residue_embedding(model, protein)
                self.assertEqual({key: spy.call_count for key, spy in spies.items()},
                                 {"stack": 0, "norm": 0, "heads": 0, "last block": 1})
                forward_and_sample.assert_not_called()
                logits.assert_not_called()

    def test_encode_and_forward_run_in_inference_mode(self):
        seen = []
        model = self.model
        block = model.transformer.blocks[-1]
        encode, forward = model.encode, block.forward
        self.assertTrue(torch.is_grad_enabled())
        self.assertFalse(torch.is_inference_mode_enabled())
        for protein in self.proteins.values():
            with mock.patch.object(model, "encode", side_effect=lambda p: seen.append(
                    ("encode", torch.is_inference_mode_enabled())) or encode(p)), \
                    mock.patch.object(block, "forward", side_effect=lambda *a, **k: seen.append(
                        ("block", torch.is_inference_mode_enabled())) or forward(*a, **k)):
                loaders.per_residue_embedding(model, protein)
        self.assertEqual(seen, [("encode", True), ("block", True)] * 2)

    def test_geometric_attention_switch_unchanged(self):
        geom_attn = self.model.transformer.blocks[0].geom_attn
        for name, calls in (("sequence", 0), ("structure", 1)):
            with self.subTest(name), mock.patch.object(geom_attn, "forward", wraps=geom_attn.forward) as spy:
                loaders.per_residue_embedding(self.model, self.proteins[name])
                self.assertEqual(spy.call_count, calls)
        self.assertTrue(self.model.transformer.blocks[0].use_geom_attn)


class RowsCopyTest(TinyModelTest):

    def test_rows_are_a_normal_tensor_outside_inference_mode(self):
        for name, protein in self.proteins.items():
            with self.subTest(name):
                rows = loaders.per_residue_embedding(self.model, protein)
                self.assertFalse(rows.is_inference())
                self.assertFalse(rows.requires_grad)
                self.assertIsNone(rows.grad_fn)
                self.assertTrue(rows.is_contiguous())
                self.assertEqual(rows.untyped_storage().nbytes(), rows.numel() * rows.element_size())
                expected = rows.clone()
                rows /= rows.norm(dim=-1, keepdim=True)          # in place: refused on an inference tensor
                torch.nn.functional.normalize(expected, dim=-1, out=expected)
                self.assertTrue(torch.allclose(rows, expected))

    def test_rows_are_an_inference_tensor_inside_inference_mode(self):
        # as in a Lightning pass: the copy is made inside the enclosing inference mode
        with torch.inference_mode():
            rows = loaders.per_residue_embedding(self.model, self.proteins["sequence"])
        self.assertTrue(rows.is_inference())

    def test_backward_through_a_fresh_module_on_rows(self):
        for name, protein in self.proteins.items():
            with self.subTest(name):
                rows = loaders.per_residue_embedding(self.model, protein).requires_grad_(True)
                head = torch.nn.Linear(D_MODEL, 3)
                head(rows).square().sum().backward()
                self.assertEqual(tuple(rows.grad.shape), tuple(rows.shape))
                self.assertIsNotNone(head.weight.grad)
                # an inference tensor in the same computation is refused: the copy is what makes this work
                with torch.inference_mode():
                    raw = loaders._forward_rows(self.model, self.model.encode(protein))
                with self.assertRaisesRegex(RuntimeError, INFERENCE_ERROR):
                    torch.nn.Linear(D_MODEL, 3)(raw.float())

    def test_structure_encoder_built_inside_inference_mode(self):
        # The docstring's caveat: ESM3 builds its structure encoder lazily; built inside inference mode, an encode of
        # coordinates by the same model with autograd recording fails. Without autograd it works.
        model = _tiny_esm3(Path(self.tmp.name))
        protein = self.proteins["structure"]
        loaders.per_residue_embedding(model, protein)
        self.assertTrue(all(p.is_inference() for p in model._structure_encoder.parameters()))
        loaders.per_residue_embedding(model, protein)
        with torch.no_grad():
            model.encode(protein)
        with self.assertRaisesRegex(RuntimeError, INFERENCE_ERROR):
            model.encode(protein)


class RowsDtypeTest(unittest.TestCase):

    def test_bfloat16_stream_returned_as_a_float32_copy(self):
        # On CUDA the forward runs under bfloat16 autocast and esm's logits returned float32 rows; the copy made after
        # inference mode is that cast. Pinned on the CPU with a bfloat16 stream from a stand-in forward.
        stream = {}

        def forward_rows(model, protein_tensor):
            self.assertTrue(torch.is_inference_mode_enabled())
            stream["x"] = torch.randn(5, 8).to(torch.bfloat16)
            return stream["x"]
        model = SimpleNamespace(transformer=SimpleNamespace(blocks=[]), encode=lambda protein: protein)
        with mock.patch.object(loaders, "_forward_rows", forward_rows):
            rows = loaders.per_residue_embedding(model, SimpleNamespace(coordinates=None))
        self.assertEqual(rows.dtype, torch.float32)
        self.assertFalse(rows.is_inference())
        self.assertTrue(torch.equal(rows, stream["x"].float()))


class _FakeHead:
    """The S8 head's stand-in for a structural chain query: float16 [L, 64] query encodings, without autograd."""

    def encode_query(self, x):
        with torch.no_grad():
            return x[:, :64].to(torch.float16)


class AggregatorTest(TinyModelTest):

    def setUp(self):
        self.enterContext(mock.patch("foldmatch.foldmatch._load_res_model", return_value=self.model))
        self.enterContext(mock.patch("foldmatch.foldmatch.get_aggregator_model", side_effect=lambda **_: _tiny_aggregator()))

    def _foldmatch(self):
        from foldmatch.search.embedding_computer import load_foldmatch
        return load_foldmatch(accelerator="cpu")

    def test_load_model_turns_autograd_off(self):
        fresh = _tiny_aggregator()
        self.assertTrue(all(p.requires_grad for p in fresh.parameters()))
        with mock.patch("foldmatch.foldmatch.get_aggregator_model", return_value=fresh):
            aggregator = _load_model(torch.device("cpu"))
        self.assertIs(aggregator, fresh)
        self.assertFalse(aggregator.training)
        self.assertFalse(any(p.requires_grad for p in aggregator.parameters()))

    def test_get_aggregator_model_turns_autograd_off(self):
        from foldmatch.utils import model as model_utils
        saved = _tiny_aggregator()
        tiny = functools.partial(ResidueEmbeddingAggregator, input_features=D_MODEL, dim_feedforward=2 * D_MODEL,
                                 hidden_layer=D_MODEL, nhead=4, num_layers=1, res_block_layers=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aggregator.pt"
            torch.save(saved.state_dict(), path)
            with mock.patch.object(model_utils, "_aggregator_file", return_value=path), \
                    mock.patch("foldmatch.model.residue_embedding_aggregator.ResidueEmbeddingAggregator", tiny):
                aggregator = model_utils.get_aggregator_model(torch.device("cpu"))
        self.assertFalse(any(p.requires_grad for p in aggregator.parameters()))
        state = aggregator.state_dict()
        self.assertTrue(all(torch.equal(v, state[k]) for k, v in saved.state_dict().items()))

    def test_aggregator_embedding_runs_in_inference_mode_and_returns_a_normal_copy(self):
        fm = self._foldmatch()
        aggregator = fm._FoldMatch__aggregator_embedding
        rows = fm.sequence_embedding(self.proteins["sequence"].sequence)
        seen = []
        forward = aggregator.forward
        with mock.patch.object(aggregator, "forward", side_effect=lambda *a, **k: seen.append(
                torch.is_inference_mode_enabled()) or forward(*a, **k)):
            vector = fm.aggregator_embedding(rows)
        self.assertEqual(seen, [True])
        self.assertFalse(vector.is_inference())
        self.assertFalse(vector.requires_grad)
        self.assertIsNone(vector.grad_fn)
        with torch.no_grad():
            expected = aggregator(rows)
        self.assertTrue(torch.equal(vector, expected))         # same values as without inference mode
        vector /= vector.norm()                                 # in place: refused on an inference tensor
        self.assertTrue(torch.allclose(vector, expected / expected.norm()))
        with torch.inference_mode():
            self.assertTrue(fm.aggregator_embedding(rows).is_inference())

    def test_chain_vector_returns_a_normal_copy(self):
        fm = self._foldmatch()
        rows = fm.sequence_embedding(self.proteins["sequence"].sequence)
        vector = fm.chain_vector(rows)
        self.assertFalse(vector.is_inference())
        self.assertIsNone(vector.grad_fn)
        from foldmatch.utils.data import chain_vector
        expected = chain_vector(fm._FoldMatch__aggregator_embedding, rows)
        self.assertTrue(expected.is_inference())                # the Lightning helper itself is unchanged
        self.assertTrue(torch.equal(vector, expected))
        vector /= vector.norm()                                 # in place: refused on an inference tensor
        self.assertTrue(torch.allclose(vector, expected / expected.norm()))

    def test_chain_granularity_structure_query_with_grad_enabled(self):
        from foldmatch.search.embedding_computer import structure_file_embeddings
        fm = self._foldmatch()
        self.assertTrue(torch.is_grad_enabled())
        ids, vectors = structure_file_embeddings(fm, Path(_1ACB), granularity="chain")
        self.assertEqual(ids, ["1acb.A", "1acb.B"])
        self.assertEqual(vectors.shape, (2, D_MODEL))
        self.assertTrue(np.isfinite(vectors).all())
        # the per-chain rows the query aggregates are normal tensors: a module that records autograd takes them
        for rows in fm.residue_embedding_by_chain(_1ACB).values():
            self.assertFalse(rows.is_inference())
            _tiny_aggregator()(rows).sum().backward()

    def test_structural_chain_query_with_grad_enabled(self):
        from foldmatch.structural.search import StructureQueryComputer
        computer = object.__new__(StructureQueryComputer)
        computer.foldmatch, computer.head = self._foldmatch(), _FakeHead()
        self.assertTrue(torch.is_grad_enabled())
        ids, vectors, queries = computer.chain_queries(_1ACB)
        self.assertEqual(ids, ["1acb.A", "1acb.B"])
        self.assertEqual(vectors.shape, (2, D_MODEL))
        self.assertTrue(np.isfinite(vectors).all())
        self.assertEqual(sorted(queries), ids)
        # the per-chain rows the query aggregates are normal tensors: a module that records autograd takes them
        for rows, _geometry in computer.foldmatch.residue_embedding_by_chain_with_geometry(_1ACB).values():
            self.assertFalse(rows.is_inference())
            _tiny_aggregator()(rows).sum().backward()


if __name__ == "__main__":
    unittest.main()
