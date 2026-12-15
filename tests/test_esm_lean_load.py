"""P12 C4: esm_open's lean load. ESM3 is built on the meta device without initialisation and the tensors of the
weights file are assigned (the file memory-mapped on the CPU and MPS, read onto the device on CUDA); the model's state
is the eager build's (59fab9a's esm_open: a randomly initialised float32 ESM3 on the device, the weights copied in,
esm_to_device), every parameter and buffer, bit for bit.

Weight-free tests use a tiny ESM3 (esm's class with small sizes, FoldMatch's tokenizers) whose weights are saved, like
the real file, as bfloat16 tensors of its persistent state; ``esm.models.esm3.ESM3`` is replaced by that size for the
call. One test loads the real weights and compares every parameter with the file. The real model's state before and
after C4 (CPU, MPS, the CUDA cast order simulated on the CPU) is compared by the P12 C4 evidence (verify/c4/state).
"""
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from importlib.metadata import version
from pathlib import Path
from unittest import mock

import torch
from esm.layers.rotary import RotaryEmbedding
from esm.models import esm3 as esm3_module
from esm.utils.constants import esm3 as C

from foldmatch.errors import RefusalError
from foldmatch.utils.esm import loaders

_ESM3 = esm3_module.ESM3
_TINY = {"d_model": 64, "n_heads": 4, "v_heads": 4, "n_layers": 3}


def _tiny(**kwargs):
    """esm's ESM3 with ``_TINY``'s sizes, whatever sizes the caller passes (esm_open passes the real ones)."""
    return _ESM3(**{**kwargs, **_TINY})


def _entries(model):
    """Every entry of every module's ``_parameters`` and ``_buffers`` (``None`` ones and non-persistent buffers
    included) and every tensor attribute, by name: (kind, persistent, type, dtype, device type, shape,
    requires_grad, is_inference) and the tensor."""
    out = {}
    for prefix, m in model.named_modules():
        entries = [("parameter", k, v, True) for k, v in m._parameters.items()]
        entries += [("buffer", k, v, k not in m._non_persistent_buffers_set) for k, v in m._buffers.items()]
        entries += [("attribute", k, v, None) for k, v in vars(m).items() if isinstance(v, torch.Tensor)]
        for kind, k, v, persistent in entries:
            meta = None if v is None else (type(v).__name__, v.dtype, v.device.type, tuple(v.shape), v.requires_grad,
                                           v.is_inference())
            out[f"{prefix}.{k}".lstrip(".")] = ((kind, persistent, meta), v)
    return out


def _bits(t):
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


class _TinyWeights(unittest.TestCase):
    """A data root with the residue-annotation CSV and a tiny ESM3's weights at ``ESM_WEIGHTS_FILE``."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / C.RESID_CSV).parent.mkdir(parents=True, exist_ok=True)
        (self.root / C.RESID_CSV).write_text("label,label_clean,count\na,A,3\nb,B,2\n")
        self.weights = self.root / loaders.ESM_WEIGHTS_FILE
        self.weights.parent.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(0)
        with mock.patch.object(loaders, "data_root", return_value=self.root):
            source = _tiny(structure_encoder_fn=loaders.structure_encoder, structure_decoder_fn=lambda x: x,
                           function_decoder_fn=lambda x: x, tokenizers=loaders.get_model_tokenizers())
        # as the real file: the persistent state, every tensor bfloat16
        torch.save({k: v.to(torch.bfloat16) for k, v in source.state_dict().items()}, self.weights)
        for patcher in (mock.patch.object(loaders, "data_root", return_value=self.root),
                        mock.patch.object(esm3_module, "ESM3", _tiny)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def eager_open(self, device):
        """esm_open before C4 (59fab9a), with the tiny ESM3."""
        with torch.device(device):
            model = _tiny(structure_encoder_fn=loaders.structure_encoder, structure_decoder_fn=lambda x: x,
                          function_decoder_fn=lambda x: x, tokenizers=loaders.get_model_tokenizers()).eval()
        model.load_state_dict(torch.load(self.root / loaders.ESM_WEIGHTS_FILE, map_location=device,
                                         weights_only=True))
        return loaders.esm_to_device(model, device)

    def assertSameState(self, lean, eager):
        a, b = _entries(lean), _entries(eager)
        self.assertEqual(list(a), list(b))
        for name in a:
            (desc_a, ta), (desc_b, tb) = a[name], b[name]
            self.assertEqual(desc_a, desc_b, name)
            if ta is not None:
                self.assertTrue(torch.equal(_bits(ta), _bits(tb)), name)
        self.assertEqual([m.training for m in lean.modules()], [m.training for m in eager.modules()])
        rotary = lambda m: [(r.device, r._seq_len_cached, r._cos_cached) for r in m.modules()  # noqa: E731
                            if isinstance(r, RotaryEmbedding)]
        self.assertEqual(rotary(lean), rotary(eager))
        self.assertIsNone(lean._structure_encoder)


class LeanStateTest(_TinyWeights):

    def test_cpu_state_equals_the_eager_build(self):
        lean = loaders.esm_open("cpu")
        self.assertSameState(lean, self.eager_open("cpu"))
        self.assertEqual({p.dtype for p in lean.parameters()}, {torch.float32})
        self.assertEqual(sum(isinstance(m, RotaryEmbedding) for m in lean.modules()), _TINY["n_layers"])

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS only")
    def test_mps_state_equals_the_eager_build(self):
        lean = loaders.esm_open("mps")
        self.assertSameState(lean, self.eager_open("mps"))
        self.assertEqual({p.device.type for p in lean.parameters()}, {"mps"})

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA only")
    def test_cuda_state_equals_the_eager_build(self):
        lean = loaders.esm_open("cuda")
        self.assertSameState(lean, self.eager_open("cuda"))
        self.assertEqual({p.dtype for p in lean.parameters()}, {torch.bfloat16})

    def test_cuda_cast_order_gives_the_same_bits(self):
        """On CUDA the lean load keeps the file's bfloat16 tensors and esm_to_device's bfloat16 cast leaves them as
        they are; the eager build copied them into float32 and cast back. The same bits (on the CPU here)."""
        with loaders._meta_build():
            lean = _tiny(structure_encoder_fn=None, structure_decoder_fn=None, function_decoder_fn=None,
                         tokenizers=None)
        loaders._assign_weights(lean, self.weights, torch.device("cpu"))
        eager = self.eager_open("cpu")
        for (name, a), (_, b) in zip(lean.named_parameters(), eager.to(torch.bfloat16).named_parameters()):
            self.assertEqual(a.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(_bits(a), _bits(b)), name)


class LeanLoadTest(_TinyWeights):

    def _loads(self):
        """A spy on torch.load that keeps what each call returned."""
        real, calls = torch.load, []

        def load(*args, **kwargs):
            calls.append((args, kwargs, real(*args, **kwargs)))
            return calls[-1][2]
        return mock.patch.object(torch, "load", side_effect=load), calls

    def test_weights_are_memory_mapped_and_assigned_without_a_copy(self):
        """Off CUDA (the CPU and MPS: the device is only passed along, nothing touches it) the file is memory-mapped
        and its tensors themselves become the parameters."""
        for device in ("cpu", "mps"):
            with self.subTest(device):
                with loaders._meta_build():
                    model = _tiny(structure_encoder_fn=None, structure_decoder_fn=None, function_decoder_fn=None,
                                  tokenizers=None)
                self.assertEqual({p.device.type for p in model.parameters()}, {"meta"})
                spy, calls = self._loads()
                with spy:
                    loaders._assign_weights(model, self.weights, torch.device(device))
                (args, kwargs, state_dict), = calls
                self.assertEqual((args, kwargs), ((self.weights,), {"map_location": "cpu", "mmap": True,
                                                                    "weights_only": True}))
                self.assertEqual(set(state_dict), {n for n, _ in model.named_parameters()})
                for name, p in model.named_parameters():   # the file's tensors themselves: no second copy
                    self.assertIsInstance(p, torch.nn.Parameter)
                    self.assertTrue(p.requires_grad)
                    self.assertEqual(p.data_ptr(), state_dict[name].data_ptr(), name)
                    self.assertEqual(p.dtype, torch.bfloat16)

    def test_cuda_reads_the_file_onto_the_device(self):
        """On CUDA, esm_open reads the weights file onto the device without a memory map (``torch.load(...,
        map_location=device)``, as the eager build did) and hands esm_to_device the file's bfloat16 tensors
        themselves: no float32 copy and no mapped file pages. The device is touched first (torch's own error if it is
        missing). Any machine: the touch, torch.load (reading onto the CPU) and esm_to_device are replaced by recorders,
        so nothing touches CUDA."""
        real = torch.load
        for device in ("cuda", "cuda:1"):
            with self.subTest(device):
                calls, seen = [], {}

                def load(*args, **kwargs):
                    calls.append(("load", args, kwargs))
                    seen["state_dict"] = real(*args, map_location="cpu", weights_only=True)
                    return seen["state_dict"]

                def record(model, device):
                    seen["device"] = torch.device(device)
                    seen["parameters"] = dict(model.named_parameters())
                    return model
                with mock.patch.object(torch, "load", side_effect=load), \
                        mock.patch.object(loaders, "_touch_cuda", side_effect=lambda d: calls.append(("touch", d))), \
                        mock.patch.object(loaders, "esm_to_device", side_effect=record):
                    loaders.esm_open(device)
                self.assertEqual(calls, [("touch", torch.device(device)),
                                         ("load", (self.weights,), {"map_location": torch.device(device),
                                                                    "weights_only": True})])
                self.assertEqual(seen["device"], torch.device(device))
                self.assertEqual(set(seen["parameters"]), set(seen["state_dict"]))
                for name, p in seen["parameters"].items():
                    self.assertIsInstance(p, torch.nn.Parameter)
                    self.assertEqual(p.dtype, torch.bfloat16, name)
                    self.assertEqual(p.data_ptr(), seen["state_dict"][name].data_ptr(), name)

    @unittest.skipIf(torch.cuda.is_available(), "a machine without CUDA")
    def test_cuda_without_cuda_fails_as_before(self):
        """Without CUDA, esm_open('cuda') fails with torch's own CUDA error, the eager build's, before reading the
        weights file (torch.load's device check would advise another map_location instead)."""
        for device in ("cuda", "cuda:1"):
            with self.subTest(device):
                spy, calls = self._loads()
                with spy, self.assertRaises(Exception) as lean:
                    loaders.esm_open(device)
                with self.assertRaises(Exception) as eager:
                    self.eager_open(device)
                self.assertEqual((type(lean.exception), str(lean.exception)),
                                 (type(eager.exception), str(eager.exception)))
                self.assertEqual(calls, [])
                self.assertNotIn("map_location", str(lean.exception))

    def test_no_meta_tensor_and_no_mapped_tensor_is_left(self):
        spy, calls = self._loads()
        with spy:
            model = loaders.esm_open("cpu")
        mapped = calls[0][2].values()
        lo = min(t.untyped_storage().data_ptr() for t in mapped)
        hi = max(t.untyped_storage().data_ptr() + t.untyped_storage().nbytes() for t in mapped)
        for name, (_, t) in _entries(model).items():
            if t is not None:
                self.assertFalse(t.is_meta, name)
                self.assertFalse(lo <= t.untyped_storage().data_ptr() < hi, name)

    def test_a_tensor_left_on_the_meta_device_is_refused(self):
        def with_extra(**kwargs):
            model = _tiny(**kwargs)    # built under _meta_build: these are meta tensors nothing loads or computes
            model.encoder.register_buffer("extra", torch.empty(2), persistent=False)
            model.output_heads.table = torch.empty(3)
            return model
        installed = version("esm")
        self.assertEqual(loaders._required_esm(), installed)     # the pinned esm: the message blames no esm
        messages = {}
        for case, required in (("pinned esm", installed), ("another esm", "0.0.1")):
            with self.subTest(case), mock.patch.object(esm3_module, "ESM3", with_extra), \
                    mock.patch.object(loaders, "_required_esm", return_value=required), \
                    self.assertRaises(RefusalError) as refused:
                loaders.esm_open("cpu")
            message = messages[case] = str(refused.exception)
            self.assertNotIn("\n", message)
            self.assertIn("2 tensor(s) on the meta device", message)
            self.assertIn("encoder.extra, output_heads.table", message)
            self.assertIn(str(self.weights), message)
        self.assertTrue(messages["pinned esm"].endswith(
            f"; FoldMatch's lean ESM3 load does not support esm {installed} with torch {torch.__version__}"))
        self.assertTrue(messages["another esm"].endswith(
            f"; esm {installed} is installed but FoldMatch requires esm 0.0.1: reinstall FoldMatch's pinned esm"))

    def test_missing_or_damaged_weights_fail_as_before(self):
        good = self.weights.read_bytes()
        state = torch.load(self.weights, weights_only=True)
        name = next(iter(state))
        cases = {
            "missing": None,
            "empty": b"",
            "not a zip archive": os.urandom(4096),
            "truncated": good[: len(good) // 2],
            "a missing key": {k: v for k, v in state.items() if k != name},
            "an unexpected key": {**state, "extra.weight": torch.zeros(2, dtype=torch.bfloat16)},
            "a wrong shape": {**state, name: torch.zeros(3, 5, dtype=torch.bfloat16)},
        }
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for case, content in cases.items():
            for device in devices:
                with self.subTest(case, device=device):
                    self.weights.unlink(missing_ok=True)
                    if isinstance(content, bytes):
                        self.weights.write_bytes(content)
                    elif content is not None:
                        torch.save(content, self.weights)
                    errors = []
                    for open_model in (loaders.esm_open, self.eager_open):
                        with self.assertRaises(Exception) as failed:
                            open_model(device)
                        errors.append((type(failed.exception), str(failed.exception)))
                    self.assertEqual(errors[0], errors[1])
                    self.assertNotIn("mmap", errors[0][1])


class MetaBuildTest(unittest.TestCase):

    def test_values_are_skipped_on_meta_tensors_only(self):
        cpu = torch.zeros(4, device="cpu")
        with loaders._meta_build():
            weight = torch.nn.Parameter(torch.empty(3, 2))
            self.assertIs(torch.nn.init.normal_(weight), weight)
            self.assertIs(weight.fill_(1.0), weight)
            weight.requires_grad_(False)                  # not an initialiser: applied
            torch.nn.init.normal_(cpu)                    # a CPU tensor is initialised
            positions = torch.arange(0, 8, 2, dtype=torch.float32)
            zeros = torch.zeros(2)
        self.assertTrue(weight.is_meta)
        self.assertFalse(weight.requires_grad)
        self.assertFalse(torch.equal(cpu, torch.zeros(4)))
        self.assertEqual(positions.device.type, "cpu")
        self.assertTrue(torch.equal(positions, torch.tensor([0.0, 2.0, 4.0, 6.0])))
        self.assertTrue(zeros.is_meta)
        self.assertFalse(torch.empty(1).is_meta)          # left when the block ends

    def test_other_threads_build_as_usual(self):
        built = {}

        def other():
            torch.manual_seed(3)
            built["other"] = torch.nn.Embedding(5, 4)
        with loaders._meta_build():
            mine = torch.nn.Embedding(5, 4)
            thread = threading.Thread(target=other)
            thread.start()
            thread.join()
        self.assertTrue(mine.weight.is_meta)
        torch.manual_seed(3)
        self.assertEqual(built["other"].weight.device.type, "cpu")
        self.assertTrue(torch.equal(built["other"].weight, torch.nn.Embedding(5, 4).weight))

    def test_building_esm3_imports_neither_sympy_nor_dynamo(self):
        """Building ESM3 (FoldMatch's sizes) under _meta_build imports neither sympy, torch._dynamo nor
        torch._inductor; under a plain torch.device("meta") it imports all three (initialising the embeddings and
        computing the rotary frequencies on the meta device), so the check can see them. Fresh interpreters."""
        code = (
            "import sys, torch\n"
            "from esm.models.esm3 import ESM3\n"
            "from foldmatch.utils.esm import loaders\n"
            "build = loaders._meta_build() if sys.argv[1] == 'lean' else torch.device('meta')\n"
            "with build:\n"
            "    m = ESM3(d_model=1536, n_heads=24, v_heads=256, n_layers=48, structure_encoder_fn=None,\n"
            "             structure_decoder_fn=None, function_decoder_fn=None, tokenizers=None)\n"
            "assert {p.device.type for p in m.parameters()} == {'meta'}\n"
            "print(sorted(k for k in ('sympy', 'torch._dynamo', 'torch._inductor') if k in sys.modules))\n")
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        found = {}
        for build in ("lean", "plain"):
            run = subprocess.run([sys.executable, "-c", code, build], capture_output=True, text=True, env=env,
                                 timeout=300)
            self.assertEqual(run.returncode, 0, run.stderr[-2000:])
            found[build] = run.stdout.strip().splitlines()[-1]
        self.assertEqual(found, {"lean": "[]", "plain": "['sympy', 'torch._dynamo', 'torch._inductor']"})


class RealWeightsTest(unittest.TestCase):
    """The pinned ESM3 on the CPU: every parameter is the file's tensor in float32, the rotary frequencies the CPU's,
    nothing on the meta device."""

    def test_every_parameter_is_the_file_s_tensor(self):
        model = loaders.esm_open("cpu")
        weights = torch.load(loaders.data_root() / loaders.ESM_WEIGHTS_FILE, map_location="cpu", mmap=True,
                             weights_only=True)
        parameters = dict(model.named_parameters())
        self.assertEqual(set(parameters), set(weights))
        for name, p in parameters.items():
            self.assertEqual(p.dtype, torch.float32, name)
            self.assertTrue(torch.equal(_bits(p), _bits(weights[name].to(torch.float32))), name)
        rotary = [m for m in model.modules() if isinstance(m, RotaryEmbedding)]
        self.assertEqual(len(rotary), 48)
        for m in rotary:
            self.assertTrue(torch.equal(m.inv_freq, m._compute_inv_freq("cpu")))
        self.assertFalse(any(t.is_meta for _, (_, t) in _entries(model).items() if t is not None))


if __name__ == "__main__":
    unittest.main()
