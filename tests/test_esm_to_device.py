"""esm_to_device: ESM3 in the state of the rows FoldMatch's models were trained on (curated-esm3, S8's store).

CPU tests use a small module with ESM3's rotary layer (no weights needed). The CUDA test (skipped without CUDA) checks
that the two ways FoldMatch builds ESM3 - on the device (the FoldMatch class) and on the CPU then moved (the Lightning
commands) - give the same model and the same rows. Bit equality with the stored training rows themselves needs the
NERSC files: work/p11/esmload/check_paths.py and lightning_e2e.sh (60/60 and 40/40 domains equal, 2026-12-09).
"""
import unittest

import torch
from esm.layers.rotary import RotaryEmbedding

from foldmatch.utils.esm.loaders import esm_to_device


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.blocks = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
        for b in self.blocks:
            b.rotary = RotaryEmbedding(64)
        self._structure_encoder = None


class CpuTest(unittest.TestCase):
    def test_cpu_stays_float32_with_cpu_frequencies(self):
        m = _Tiny()
        ref = RotaryEmbedding(64)._compute_inv_freq("cpu")
        for b in m.blocks:                                     # stale values, as from another device
            b.rotary.inv_freq = ref + 1
            b.rotary._seq_len_cached = 7
        self.assertIs(esm_to_device(m, "cpu"), m)
        self.assertEqual({p.dtype for p in m.parameters()}, {torch.float32})
        for b in m.blocks:
            self.assertTrue(torch.equal(b.rotary.inv_freq, ref))
            self.assertEqual(b.rotary.inv_freq.dtype, torch.float32)
            self.assertEqual(b.rotary._seq_len_cached, 0)
            self.assertIsNone(b.rotary._cos_cached)

    def test_a_built_structure_encoder_is_dropped(self):
        m = _Tiny()
        m._structure_encoder = torch.nn.Linear(2, 2)
        esm_to_device(m, "cpu")
        self.assertIsNone(m._structure_encoder)

    def test_a_stand_in_is_returned_unchanged(self):
        for stand_in in ("ESM3", None, object()):
            self.assertIs(esm_to_device(stand_in, "cpu"), stand_in)


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS only")
class MpsTest(unittest.TestCase):
    def test_mps_stays_float32_with_cpu_frequencies(self):
        m = esm_to_device(_Tiny(), "mps")
        self.assertEqual({p.dtype for p in m.parameters()}, {torch.float32})
        ref = RotaryEmbedding(64)._compute_inv_freq("cpu")
        for b in m.blocks:
            self.assertEqual(b.rotary.inv_freq.device.type, "mps")
            self.assertTrue(torch.equal(b.rotary.inv_freq.cpu(), ref))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA only")
class CudaTest(unittest.TestCase):
    def test_bfloat16_and_device_frequencies(self):
        m = esm_to_device(_Tiny(), "cuda")
        self.assertEqual({p.dtype for p in m.parameters()}, {torch.bfloat16})
        ref = RotaryEmbedding(64, device="cuda").inv_freq.to(torch.bfloat16)
        for b in m.blocks:
            self.assertTrue(torch.equal(b.rotary.inv_freq, ref))

    def test_built_on_cpu_and_moved_equals_built_on_cuda(self):
        from esm.sdk.api import ESMProtein
        from foldmatch.utils.esm.loaders import esm_open, per_residue_embedding
        a = esm_open("cuda")
        b = esm_to_device(esm_open("cpu"), "cuda")
        for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertEqual(ka, kb)
            self.assertTrue(torch.equal(va, vb), ka)
        for (ka, va), (kb, vb) in zip(a.named_buffers(), b.named_buffers()):
            self.assertTrue(torch.equal(va, vb), ka)
        prot = ESMProtein(sequence="MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWUAQ"
                                    .replace("U", "S"))
        with torch.inference_mode():
            ra, rb = per_residue_embedding(a, prot), per_residue_embedding(b, prot)
        self.assertEqual(ra.dtype, torch.float32)
        self.assertTrue(torch.equal(ra, rb))


if __name__ == "__main__":
    unittest.main()
