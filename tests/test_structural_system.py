"""P11 step 1: the structure-code system registry (``esm-codes-s8``) and its encoder bundle.

The golden digests freeze the registry entry: any edit of a value fails here (a change is a new system name). The
bundle tests use the published files (Hugging Face, pinned revision; skipped only offline and not cached).
"""
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from huggingface_hub import constants as hf_constants

from foldmatch.search.scoring_system import BundleMismatchError, BundleUnavailableError, UnknownScoringSystemError
from foldmatch.structural import system as S

FROZEN_DIGEST = "2d36a673bc594848"             # esm-codes-s8, frozen 2026-12-10 (retrained head)
FROZEN_ENCODING_DIGEST = "c945bd30b49de164"


def _bundle_files():
    system = S.get(S.DEFAULT_STRUCTURE_CODES)
    try:
        return S.get_bundle(system)
    except BundleUnavailableError as e:
        if hf_constants.HF_HUB_OFFLINE:
            raise unittest.SkipTest(f"offline and the esm-codes-s8 bundle is not cached: {e}")
        raise


class RegistryTest(unittest.TestCase):

    def test_known_and_default(self):
        self.assertEqual(S.known_names(), ("esm-codes-s8",))
        self.assertEqual(S.DEFAULT_STRUCTURE_CODES, "esm-codes-s8")
        s = S.get("esm-codes-s8")
        self.assertEqual((s.setting_chain.offset, s.setting_chain.gap_open, s.setting_chain.gap_extend),
                         (0.25, 5.0, 0.5))
        self.assertEqual((s.setting_corr.offset, s.setting_corr.gap_open, s.setting_corr.gap_extend),
                         (1.0, 5.0, 0.5))
        self.assertEqual(s.input, "structure_chain_v1")
        self.assertEqual(s.bundle_revision, "9983625e1fd16a7c1dedc86d25947405298b8b46")

    def test_golden(self):
        s = S.get("esm-codes-s8")
        self.assertEqual(s.digest(), FROZEN_DIGEST)
        self.assertEqual(s.encoding_digest(), FROZEN_ENCODING_DIGEST)

    def test_unknown_name(self):
        with self.assertRaisesRegex(UnknownScoringSystemError, "unknown structure-code system 'nope'.*esm-codes-s8"):
            S.get("nope")

    def test_registered_refuses_any_changed_value(self):
        s = S.get("esm-codes-s8")
        self.assertIs(S.registered(s), s)
        other = dataclasses.replace(s, setting_chain=S.DPSetting(1.0, 5.0, 0.5))
        with self.assertRaisesRegex(UnknownScoringSystemError, "setting_chain"):
            S.registered(other)
        with self.assertRaises(TypeError):
            S.registered("esm-codes-s8")

    def test_construction_refusals(self):
        s = S.get("esm-codes-s8")
        with self.assertRaisesRegex(ValueError, "40-hex commit"):
            dataclasses.replace(s, bundle_revision="main")
        with self.assertRaisesRegex(ValueError, "not among the bundle files"):
            dataclasses.replace(s, encoders_file="x.pt")
        with self.assertRaisesRegex(ValueError, "code_bits"):
            dataclasses.replace(s, code_bits=63)

    def test_encoding_digest_ignores_alignment_fields(self):
        s = S.get("esm-codes-s8")
        t = S.StructureCodesSystem(**{**{f.name: getattr(s, f.name) for f in dataclasses.fields(s)},
                                      "setting_corr": S.DPSetting(2.0, 5.0, 0.5)})
        self.assertEqual(t.encoding_digest(), s.encoding_digest())
        self.assertNotEqual(t.digest(), s.digest())

    def test_import_loads_neither_torch_nor_numpy(self):
        import subprocess
        import sys
        code = ("import sys; sys.modules['torch'] = None; sys.modules['numpy'] = None; "
                "from foldmatch.structural import system; print(system.known_names())")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


class BundleTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.files = _bundle_files()
        cls.system = S.get(S.DEFAULT_STRUCTURE_CODES)

    def test_every_pinned_file(self):
        self.assertEqual(sorted(self.files), sorted(n for n, _ in self.system.bundle_files))

    def test_head_loads_and_matches_the_registry(self):
        head = S.load_head(self.system, files=self.files)
        self.assertEqual(head.meta["system"], "esm-codes-s8")
        self.assertEqual(head.content_digests()["target_encoder_sha256"], self.system.target_encoder_sha256)

    def test_bundle_json_mismatches_are_refused(self):
        doc = json.loads(Path(self.files[self.system.bundle_json]).read_text())
        for path, value in ((("system",), "esm-codes-v1"),
                            (("content_digests", "query_encoder_sha256"), "0" * 64),
                            (("files", self.system.encoders_file, "sha256"), "1" * 64),
                            (("bundle_format",), "other/1")):
            bad = json.loads(json.dumps(doc))
            d = bad
            for k in path[:-1]:
                d = d[k]
            d[path[-1]] = value
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "bundle.json"
                p.write_text(json.dumps(bad))
                with self.assertRaises(BundleMismatchError):
                    S.check_bundle_json(self.system, p)

    def test_other_files_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "enc.pt"
            fake.write_bytes(b"not the encoders")
            files = dict(self.files)
            files[self.system.encoders_file] = fake
            with self.assertRaisesRegex(BundleMismatchError, "sha256"):
                S.load_head(self.system, files=files)


if __name__ == "__main__":
    unittest.main()
