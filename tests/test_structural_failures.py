"""P11 step 5 W0: the shared contracts of the structural Stage 2's assembly path.

``foldmatch.structural.failures`` (``on_error``, chain and pair labels, :func:`pair_failed`), the
:class:`~foldmatch.errors.PairScoringError` it raises, ``ChainRecord``'s ``entity`` and ``copy`` fields, and the test
fakes of ``structure_fakes`` (the fake aggregator's call shapes, the patch lists).
"""
import logging
import subprocess
import sys
import unittest
from enum import Enum
from pathlib import Path

import numpy as np
import torch

import structure_fakes as F
from foldmatch.errors import InternalError, PairScoringError
from foldmatch.structural import failures
from foldmatch.structural.failures import ON_ERROR, chain_label, check_on_error, pair_failed, pair_label
from foldmatch.structural.records import ChainGeometry, ChainRecord, pack, unpack

_SRC = Path(__file__).resolve().parents[1] / "src"


class _Mode(str, Enum):
    raise_ = "raise"
    warn = "warn"


class _Plain(Enum):
    warn = "warn"


def _failed(exc, on_error, **kw):
    """``pair_failed`` called from an ``except`` block, as the scorers call it."""
    args = dict(query="q1-0", target="t2-0", stage="mapper", chains="A vs B,C:1")
    args.update(kw)
    try:
        raise exc
    except Exception as e:
        return pair_failed(e, on_error, **args)


class OnErrorTest(unittest.TestCase):

    def test_values(self):
        self.assertEqual(ON_ERROR, ("raise", "warn"))
        for value in ("raise", "warn"):
            self.assertEqual(check_on_error(value), value)
            self.assertIs(type(check_on_error(value)), str)
        self.assertEqual(check_on_error(_Mode.raise_), "raise")
        self.assertEqual(check_on_error(_Mode.warn), "warn")
        self.assertIs(type(check_on_error(_Mode.warn)), str)
        self.assertEqual(check_on_error(_Plain.warn), "warn")

    def test_refusals(self):
        for value in (None, "", "RAISE", "ignore", "warn ", 1, True, ("raise",)):
            with self.subTest(value=value), self.assertRaises(ValueError) as cm:
                check_on_error(value)
            self.assertIn("on_error must be one of 'raise', 'warn'", str(cm.exception))


class LabelTest(unittest.TestCase):

    def test_chain_label(self):
        self.assertEqual(chain_label("A", 0), "A")
        self.assertEqual(chain_label("A", 2), "A:2")
        self.assertEqual(chain_label("A-2", 0), "A-2")     # a label_asym_id never collides with (A, 2)

    def test_pair_label(self):
        self.assertEqual(pair_label([("A", ["B", "C:1"])]), "A vs B,C:1")
        self.assertEqual(pair_label([("A", ["B"]), ("C", ["D"])]), "A vs B; C vs D")
        self.assertEqual(pair_label([("A", ("B",))]), "A vs B")
        self.assertEqual(pair_label([]), "")


class PairFailedRaiseTest(unittest.TestCase):

    def test_raises_pair_scoring_error_from_the_original(self):
        original = ZeroDivisionError("division by zero")
        with self.assertRaises(PairScoringError) as cm:
            _failed(original, "raise")
        e = cm.exception
        self.assertIsInstance(e, InternalError)
        self.assertIsInstance(e, RuntimeError)
        self.assertNotIsInstance(e, ValueError)          # not a one-line refusal in the CLIs
        self.assertIs(e.__cause__, original)
        self.assertEqual((e.query, e.target, e.stage, e.chains), ("q1-0", "t2-0", "mapper", "A vs B,C:1"))
        self.assertEqual(str(e), "structural Stage 2: pair q1-0 / t2-0 failed in mapper (chains A vs B,C:1): "
                                 "ZeroDivisionError: division by zero")

    def test_message_without_stage_or_chains(self):
        with self.assertRaises(PairScoringError) as cm:
            _failed(KeyError("x"), _Mode.raise_, stage=None, chains=None)
        self.assertEqual(str(cm.exception), "structural Stage 2: pair q1-0 / t2-0 failed: KeyError: 'x'")
        self.assertEqual((cm.exception.stage, cm.exception.chains), (None, None))

    def test_value_error_and_memory_error_become_pair_scoring_errors(self):
        for exc in (ValueError("bad"), MemoryError("big"), FloatingPointError("nan")):
            with self.subTest(exc=type(exc).__name__), self.assertRaises(PairScoringError) as cm:
                _failed(exc, "raise")
            self.assertIs(cm.exception.__cause__, exc)

    def test_a_pair_scoring_error_is_re_raised_unchanged(self):
        inner = PairScoringError("inner", query="a", target="b", stage="step 1", chains="A vs B")
        with self.assertRaises(PairScoringError) as cm:
            _failed(inner, "raise")
        self.assertIs(cm.exception, inner)
        self.assertEqual((inner.query, inner.target, inner.stage), ("a", "b", "step 1"))

    def test_no_warning_when_raising(self):
        with self.assertNoLogs("foldmatch.structural", logging.DEBUG), self.assertRaises(PairScoringError):
            _failed(ValueError("bad"), "raise")

    def test_bad_on_error_is_a_value_error(self):
        with self.assertRaises(ValueError):
            _failed(ValueError("bad"), "ignore")

    def test_defaults_of_the_error(self):
        e = PairScoringError("m")
        self.assertEqual((e.query, e.target, e.stage, e.chains), (None, None, None, None))
        self.assertEqual(str(e), "m")


class PairFailedWarnTest(unittest.TestCase):

    def test_one_warning_and_the_reason(self):
        with self.assertLogs("foldmatch.structural", logging.WARNING) as logs:
            reason = _failed(ValueError("no CA atoms"), "warn")
        self.assertEqual(reason, "ValueError: no CA atoms")
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelno, logging.WARNING)
        self.assertEqual(logs.records[0].getMessage(),
                         "structural Stage 2: pair q1-0 / t2-0 failed in mapper (chains A vs B,C:1): "
                         "ValueError: no CA atoms; scored 0 (status error)")

    def test_traceback_at_debug(self):
        with self.assertLogs("foldmatch.structural", logging.DEBUG) as logs:
            _failed(ValueError("no CA atoms"), _Mode.warn, stage=None, chains=None)
        self.assertEqual([r.levelno for r in logs.records], [logging.WARNING, logging.DEBUG])
        self.assertEqual(logs.records[0].getMessage(), "structural Stage 2: pair q1-0 / t2-0 failed: "
                                                       "ValueError: no CA atoms; scored 0 (status error)")
        exc_info = logs.records[1].exc_info
        self.assertIs(exc_info[0], ValueError)
        self.assertIsNotNone(exc_info[2])
        self.assertIn("Traceback", logs.output[1])

    def test_a_pair_scoring_error_is_warned_like_any_failure(self):
        with self.assertLogs("foldmatch.structural", logging.WARNING):
            reason = _failed(PairScoringError("inner"), "warn")
        self.assertEqual(reason, "PairScoringError: inner")


class ImportTest(unittest.TestCase):

    def test_failures_imports_no_numpy(self):
        code = ("import sys; import foldmatch.structural.failures; "
                "print(sorted(m for m in sys.modules if m.split('.')[0] in ('numpy', 'torch', 'biotite')))")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                             env={"PYTHONPATH": str(_SRC), "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(out.stdout.strip(), "[]")
        self.assertEqual(failures.logger.name, "foldmatch.structural")


class ChainRecordFieldsTest(unittest.TestCase):

    def _arrays(self):
        return dict(codes=np.zeros((2, 8), np.uint8), row_ca=np.array([0, 1], np.int32),
                    ca=np.zeros((2, 3), np.float32), res_id=np.array([1, 2], np.int32))

    def test_positional_construction_unchanged(self):
        a = self._arrays()
        r = ChainRecord("A", a["codes"], a["row_ca"], a["ca"], a["res_id"], "  ", "GA")
        self.assertEqual((r.name, r.ins_code, r.sequence), ("A", "  ", "GA"))
        self.assertEqual((r.entity_seq_id, r.vector, r.entity, r.copy), (None, None, None, 0))
        r = ChainRecord("A", a["codes"], a["row_ca"], a["ca"], a["res_id"], "  ", "GA", "s0123", None)
        self.assertEqual((r.entity_seq_id, r.entity, r.copy), ("s0123", None, 0))

    def test_entity_and_copy(self):
        r = ChainRecord(name="A", ins_code="  ", sequence="GA", entity="1", copy=2, **self._arrays())
        self.assertEqual((r.entity, r.copy), ("1", 2))
        self.assertEqual(chain_label(r.name, r.copy), "A:2")
        fields = list(ChainRecord.__dataclass_fields__)
        self.assertEqual(fields[-4:], ["entity_seq_id", "vector", "entity", "copy"])

    def test_pack_unpack_unchanged(self):
        geo = ChainGeometry(name="B", res_id=np.array([1, 2, 3], np.int32), ins_code=np.array([" ", "A", " "], "U1"),
                            ca=np.array([[0, 0, 0], [np.nan] * 3, [1, 2, 3]], np.float32))
        r = unpack(pack(np.arange(24, dtype=np.uint8).reshape(3, 8), geo, "GAV"), 8)
        self.assertEqual((r.name, r.sequence, r.ins_code), ("B", "GAV", " A "))
        np.testing.assert_array_equal(r.row_ca, [0, -1, 1])
        self.assertEqual((r.entity_seq_id, r.vector, r.entity, r.copy), (None, None, None, 0))


class FakesTest(unittest.TestCase):

    def test_rows_depend_on_the_sequence_alone(self):
        a, b = F.fake_rows("MKTAYIAK"), F.fake_rows("MKTAYIAK")
        self.assertEqual(tuple(a.shape), (10, F.ROW_DIM))
        self.assertEqual(a.dtype, torch.float32)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(F.fake_rows("MKTAYIAR")[:2], a[:2]))

    def test_the_two_call_shapes_agree_bitwise(self):
        from foldmatch.utils.data import collate_seq_embeddings
        agg = F.MaskedMeanAggregator()
        self.assertIs(agg.to("cpu").eval(), agg)
        chains = [F.fake_rows(s) for s in ("MKTAYIAKQRQISFVKSHFSRQ", "GAVLIM", "ACDEFGHIKLMNPQRSTVWY" * 3)]
        for rows in chains:
            x, m = collate_seq_embeddings([rows.float()])              # chain_vector's batch of one
            batched = agg(x, m)
            self.assertEqual(tuple(batched.shape), (1, F.ROW_DIM))
            self.assertTrue(torch.equal(batched[0], agg(rows)))
            self.assertTrue(torch.allclose(agg(rows), rows.double().mean(0).float(), atol=1e-6))  # BOS, EOS in
        x, m = collate_seq_embeddings(chains)                          # a build batch, with padding
        batched = agg(x, m)
        for k, rows in enumerate(chains):
            self.assertTrue(torch.equal(batched[k], agg(rows)))
        whole = torch.cat(chains)                                      # an assembly: its chains' rows together
        x, m = collate_seq_embeddings([whole, chains[1]])
        self.assertTrue(torch.equal(agg(x, m)[0], agg(whole)))
        self.assertTrue(torch.equal(agg(x[:1])[0], agg(whole)))         # no mask, no padding
        with self.assertRaises(ValueError):
            agg(whole, torch.zeros(len(whole), dtype=torch.bool))

    def test_patch_lists_apply(self):
        from esm.sdk.api import ESMProtein
        lists = (F.chain_build_patches(), F.assembly_build_patches(), F.query_patches())
        self.assertEqual([len(p) for p in lists], [3, 3, 3])
        self.assertEqual(len(F.fake_models()), 9)
        import foldmatch.foldmatch as fm
        import foldmatch.inference.assembly_complete_inference as aci
        import foldmatch.inference.chain_complete_inference as cci
        import foldmatch.modules.assembly_complete_module as acm
        import foldmatch.modules.chain_complete_module as ccm
        patches = F.fake_models()
        for p in patches:
            p.start()
        try:
            for inference, module in ((cci, ccm), (aci, acm), (fm, fm)):
                self.assertIsInstance(inference.get_aggregator_model(device="cpu"), F.MaskedMeanAggregator)
                rows = module.per_residue_embedding(inference.get_residue_model(device="cpu"),
                                                    ESMProtein(sequence="GAVLIM"))
                self.assertTrue(torch.equal(rows, F.fake_rows("GAVLIM")))
        finally:
            for p in patches:
                p.stop()


if __name__ == "__main__":
    unittest.main()
