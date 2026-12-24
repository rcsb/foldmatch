"""P11 step 3b: ``fm-embedding from-structures chain --output-codes-folder [--include-ca]`` (structure codes); P11
step 5: ``from-structures assembly --output-codes-folder`` (one table per assembly, every chain, a ``copy`` column).

The format tests run the CLI with fake ESM3 rows (one fixed table per sequence) and the real esm-codes-s8 head, and
compare every file with the head applied to those rows and with the parse; one test runs ESM3 on CPU (as
test_cli_search does) and compares with a direct computation. The bundle tests skip only offline without a cached
bundle.
"""
import contextlib
import gzip
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import constants as hf_constants
from typer.testing import CliRunner

from foldmatch.search.residue_shards import META_RESIDUE_OUTPUT, META_SYSTEM, RESIDUE_CODE_TABLE
from foldmatch.search.scoring_system import BundleUnavailableError
from foldmatch.structural import system as S
from foldmatch.utils import file_kinds

_PDB = Path(__file__).parent / "resources" / "pdb"
SYSTEM = S.get(S.DEFAULT_STRUCTURE_CODES)


def _bundle_files():
    try:
        return S.get_bundle(SYSTEM)
    except BundleUnavailableError as e:
        if hf_constants.HF_HUB_OFFLINE:
            raise unittest.SkipTest(f"offline and the esm-codes-s8 bundle is not cached: {e}")
        raise


def _fake_rows(sequence, short=False):
    seed = int.from_bytes(hashlib.sha256(sequence.encode()).digest()[:4], "little")
    rows = torch.randn(len(sequence) + 2, 1536, generator=torch.Generator().manual_seed(seed))
    return rows[:-1] if short else rows


def _chains():
    """{id: (sequence, res_id, ins_code, ca float32 [L, 3] NaN for none)} of the test structures, from the parse."""
    from foldmatch.utils.esm.chain_parser import parse_chain
    from foldmatch.utils.structure_parser import get_structure_from_src, protein_chain_iter
    out = {}
    for path in sorted(_PDB.glob("*.cif")):
        for atom_ch in protein_chain_iter(get_structure_from_src(str(path), "mmcif"), 0):
            pc, _ = parse_chain(atom_ch)
            out[f"{path.stem}.{atom_ch.chain_id[0]}"] = (
                pc.sequence, np.asarray(pc.residue_index, np.int32), [str(c) for c in pc.insertion_code],
                np.asarray(pc.atom37_positions[:, 1], np.float32))
    return out


def _app():
    from foldmatch.cli.embedding import app
    return app


class FormatsTest(unittest.TestCase):
    """Every format, fake ESM3 rows, the real head."""

    @classmethod
    def setUpClass(cls):
        cls.head = S.load_head(SYSTEM, files=_bundle_files())
        cls.chains = _chains()

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.tmp / "emb").mkdir()
        (self.tmp / "codes").mkdir()

    def _run(self, fmt, *extra, short=()):
        def rows(_model, prot):
            return _fake_rows(prot.sequence, short=prot.sequence in short)
        with patch("foldmatch.inference.chain_complete_inference.get_residue_model", Mock()), \
                patch("foldmatch.inference.chain_complete_inference.get_aggregator_model",
                      Mock(return_value=lambda x, m: x.mean(1))), \
                patch("foldmatch.modules.chain_complete_module.per_residue_embedding", side_effect=rows):
            return CliRunner().invoke(_app(), [
                "from-structures", "chain", "--src-folder", str(_PDB), "--output-folder", str(self.tmp / "emb"),
                "--output-format", fmt, "--output-codes-folder", str(self.tmp / "codes"), "--accelerator", "cpu",
                *extra])

    def _want(self, key):
        seq, res_id, ins, ca = self.chains[key]
        codes = self.head.encode_target(_fake_rows(seq)[1:-1]).numpy()
        return codes, res_id, ins, ca

    def test_csv_with_ca(self):
        r = self._run("csv", "--include-ca")
        self.assertEqual(r.exit_code, 0, r.output)
        self.assertEqual(sorted(p.stem for p in (self.tmp / "codes").glob("*.csv")), sorted(self.chains))
        for key in self.chains:
            path = self.tmp / "codes" / f"{key}.csv"
            self.assertEqual(file_kinds.file_kind(path), file_kinds.RESIDUE_CODES)
            frame = pd.read_csv(path, dtype={"ins_code": str, "chain": str}, keep_default_na=False,
                                na_values={"ca_x": [""],
                                "ca_y": [""], "ca_z": [""]})
            self.assertEqual(list(frame.columns), ["chain", "res_id", "ins_code"] + [f"code_{k}" for k in range(8)]
                             + ["ca_x", "ca_y", "ca_z"])
            self.assertEqual(set(frame["chain"]), {key.split(".")[-1]})
            codes, res_id, ins, ca = self._want(key)
            np.testing.assert_array_equal(frame[[f"code_{k}" for k in range(8)]].to_numpy(), codes)
            np.testing.assert_array_equal(frame["res_id"].to_numpy(), res_id)
            self.assertEqual(list(frame["ins_code"]), ins)
            np.testing.assert_array_equal(frame[["ca_x", "ca_y", "ca_z"]].to_numpy(np.float32), ca)

    def test_pt_without_ca(self):
        r = self._run("pt")
        self.assertEqual(r.exit_code, 0, r.output)
        for key in self.chains:
            path = self.tmp / "codes" / f"{key}.pt"
            self.assertEqual(file_kinds.file_kind(path), file_kinds.RESIDUE_CODES)
            obj = torch.load(path, weights_only=True)
            self.assertEqual(set(obj), {"codes", "chain", "res_id", "ins_code"})
            self.assertEqual(obj["chain"], [key.split(".")[-1]] * len(obj["res_id"]))
            codes, res_id, ins, _ = self._want(key)
            np.testing.assert_array_equal(obj["codes"].numpy(), codes)
            np.testing.assert_array_equal(obj["res_id"].numpy(), res_id)
            self.assertEqual(obj["ins_code"], ins)
        # the embeddings are those of a run without codes: floats, one file per chain
        self.assertEqual(file_kinds.file_kind(self.tmp / "emb" / f"{next(iter(self.chains))}.pt"),
                         file_kinds.EMBEDDINGS)

    def test_parquet_with_ca(self):
        r = self._run("parquet", "--include-ca", "--output-codes-name", "s8")
        self.assertEqual(r.exit_code, 0, r.output)
        path = self.tmp / "codes" / "s8-0.parquet"
        self.assertEqual(file_kinds.file_kind(path), file_kinds.RESIDUE_CODES)
        table = pq.read_table(path)
        meta = table.schema.metadata
        self.assertEqual(meta[META_RESIDUE_OUTPUT], RESIDUE_CODE_TABLE.encode())
        self.assertEqual(meta[META_SYSTEM], b"esm-codes-s8")
        self.assertEqual(table.column_names, ["id", "residue_codes", "seq_sha1", "chain", "res_id", "ins_code", "ca"])
        rows = table.to_pylist()
        self.assertEqual(sorted(r["id"] for r in rows), sorted(self.chains))
        for row in rows:
            codes, res_id, ins, ca = self._want(row["id"])
            np.testing.assert_array_equal(np.array(row["residue_codes"], np.uint8), codes)
            np.testing.assert_array_equal(row["res_id"], res_id)
            self.assertEqual(row["chain"], [row["id"].split(".")[-1]] * len(res_id))
            self.assertEqual(row["ins_code"], ins)
            np.testing.assert_array_equal(np.array(row["ca"], np.float32), ca)
            self.assertEqual(row["seq_sha1"], hashlib.sha1(self.chains[row["id"]][0].encode()).digest())

    def test_json_with_ca(self):
        r = self._run("json", "--include-ca")
        self.assertEqual(r.exit_code, 0, r.output)
        path = self.tmp / "codes" / "inference-codes-0.json.gz"
        self.assertEqual(file_kinds.file_kind(path), file_kinds.RESIDUE_CODES)
        records = json.loads(gzip.open(path).read())
        self.assertEqual(sorted(r["id"] for r in records), sorted(self.chains))
        for rec in records:
            self.assertEqual(list(rec), ["id", "residue_codes", "chain", "res_id", "ins_code", "ca"])
            self.assertEqual(rec["chain"], [rec["id"].split(".")[-1]] * len(rec["res_id"]))
            codes, res_id, ins, ca = self._want(rec["id"])
            np.testing.assert_array_equal(np.array(rec["residue_codes"], np.uint8), codes)
            np.testing.assert_array_equal(rec["res_id"], res_id)
            ca_json = np.array([[np.nan if v is None else v for v in xyz] for xyz in rec["ca"]], np.float32)
            np.testing.assert_allclose(ca_json, ca, rtol=0, atol=1e-4)  # JSON's text floats

    def test_a_chain_without_codes_gets_an_empty_table_and_exit_status_1(self):
        bad = self.chains["1acb.B"][0]
        r = self._run("csv", short=(bad,))
        self.assertEqual(r.exit_code, 1, r.output)
        self.assertIn("1 chain(s) got no residue codes", " ".join(str(r.exception).split()))
        self.assertEqual((self.tmp / "codes" / "1acb.B.csv").read_text().splitlines(),
                         ["chain,res_id,ins_code," + ",".join(f"code_{k}" for k in range(8))])
        self.assertTrue((self.tmp / "codes" / "1acb.A.csv").exists())


class RefusalTest(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def _invoke(self, *args):
        with patch("foldmatch.inference.chain_complete_inference.get_residue_model",
                   Mock(side_effect=AssertionError("ESM3 was loaded"))) as esm3:
            r = CliRunner().invoke(_app(), ["from-structures", *args, "--src-folder", str(_PDB), "--output-folder",
                                            str(self.tmp), "--accelerator", "cpu"])
        esm3.assert_not_called()
        return r, " ".join(r.output.replace("│", " ").split())

    def test_include_ca_needs_a_codes_folder(self):
        r, out = self._invoke("chain", "--include-ca")
        self.assertEqual(r.exit_code, 2, r.output)
        self.assertIn("--output-codes-folder", out)

    def test_codes_folder_is_not_the_output_folder(self):
        r, _ = self._invoke("chain", "--output-codes-folder", str(self.tmp))
        self.assertEqual(r.exit_code, 2, r.output)

    def test_residue_has_no_codes_option(self):
        r, _ = self._invoke("residue", "--output-codes-folder", str(self.tmp / "x"))
        self.assertEqual(r.exit_code, 2, r.output)

    def test_assembly_codes_refusals_before_esm3(self):
        (self.tmp / "codes").mkdir()
        for args, words in ((("--include-ca",), "--output-codes-folder"),
                            (("--output-codes-name", "x"), "--output-codes-folder"),
                            (("--output-codes-folder", str(self.tmp)), "--output-codes-folder")):
            with self.subTest(args=args), patch("foldmatch.inference.assembly_complete_inference.get_residue_model",
                                                Mock(side_effect=AssertionError("ESM3 was loaded"))) as esm3:
                r, out = self._invoke("assembly", *args)
                self.assertEqual(r.exit_code, 2, r.output)
                self.assertIn(words, out)
                esm3.assert_not_called()

    def test_embeddings_in_the_codes_folder_are_refused(self):
        codes = self.tmp / "codes"
        codes.mkdir()
        torch.save(torch.zeros(4), codes / "1acb.A.pt")
        (self.tmp / "emb").mkdir()
        with patch("foldmatch.inference.chain_complete_inference.get_residue_model",
                   Mock(side_effect=AssertionError("ESM3 was loaded"))):
            r = CliRunner().invoke(_app(), ["from-structures", "chain", "--src-folder", str(_PDB), "--output-folder",
                                            str(self.tmp / "emb"), "--output-format", "pt", "--output-codes-folder",
                                            str(codes), "--accelerator", "cpu"])
        self.assertEqual(r.exit_code, 1, r.output)
        self.assertIn("1acb.A.pt", str(r.exception))


def _assembly_tables(folder: Path) -> dict:
    """{entry: [(ESMProtein, AssemblyChainInfo), ...]} of the assembly records pass over ``folder`` (every chain)."""
    from foldmatch.dataset.esm_assembly_from_structure import EsmAssemblyFromStructure
    from foldmatch.types.api_types import SrcLocation
    return {entry: chains for chains, entry in EsmAssemblyFromStructure(
        [(p.stem, str(p), p.stem) for p in sorted(folder.glob("*.cif"))], SrcLocation.stream, min_res_n=100,
        records=True)}


class AssemblyFormatsTest(unittest.TestCase):
    """``from-structures assembly --output-codes-folder``: every format, fake ESM3 rows, the real head. Folder: 1acb
    with one assembly of two copies (1acb-1) and 1acb without assemblies (1acb_noasm-0); --min-res-n 100 embeds A
    only, the tables hold every chain."""

    @classmethod
    def setUpClass(cls):
        from test_assembly_structures import _no_assemblies, _two_copies
        cls.head = S.load_head(SYSTEM, files=_bundle_files())
        cls.src = Path(tempfile.mkdtemp())
        _two_copies(cls.src)
        _no_assemblies(cls.src, "1acb_noasm")
        cls.entries = _assembly_tables(cls.src)

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.tmp / "emb").mkdir()
        (self.tmp / "codes").mkdir()

    def _run(self, fmt, *extra, short=()):
        from structure_fakes import assembly_build_patches, fake_rows

        def rows(_model, prot):
            out = fake_rows(prot.sequence)
            return out[:-1] if prot.sequence in short else out
        patches = assembly_build_patches()
        patches[-1] = patch("foldmatch.modules.assembly_complete_module.per_residue_embedding", side_effect=rows)
        with patches[0], patches[1], patches[2]:
            return CliRunner().invoke(_app(), [
                "from-structures", "assembly", "--src-folder", str(self.src), "--output-folder", str(self.tmp / "emb"),
                "--output-format", fmt, "--output-codes-folder", str(self.tmp / "codes"), "--accelerator", "cpu",
                "--min-res-n", "100", *extra])

    def _want(self, entry, kept=None):
        """(codes, chain, copy, res_id, ins_code, ca) of an entry's table: its (first ``kept``) chains' rows in entry
        order."""
        from structure_fakes import fake_rows
        parts = []
        for protein, info in self.entries[entry][:kept]:
            g = info.geometry
            parts.append((self.head.encode_target(fake_rows(protein.sequence)[1:-1]).numpy(), [g.name] * len(g),
                          [info.copy] * len(g), g.res_id, ["" if c == " " else c for c in g.ins_code.tolist()],
                          g.ca))
        return (np.concatenate([p[0] for p in parts]), sum((p[1] for p in parts), []),
                np.concatenate([p[2] for p in parts]).astype(np.int32), np.concatenate([p[3] for p in parts]),
                sum((p[4] for p in parts), []), np.concatenate([p[5] for p in parts]))

    def test_entries(self):
        self.assertEqual(sorted(self.entries), ["1acb-1", "1acb_noasm-0"])
        self.assertEqual([(i.geometry.name, i.copy, i.embedded) for _, i in self.entries["1acb-1"]],
                         [("A", 0, True), ("B", 0, False), ("A", 1, True), ("B", 1, False)])

    def test_csv_with_ca(self):
        r = self._run("csv", "--include-ca")
        self.assertEqual(r.exit_code, 0, r.output)
        self.assertEqual(sorted(p.stem for p in (self.tmp / "codes").glob("*.csv")), sorted(self.entries))
        for entry in self.entries:
            path = self.tmp / "codes" / f"{entry}.csv"
            self.assertEqual(file_kinds.file_kind(path), file_kinds.RESIDUE_CODES)
            frame = pd.read_csv(path, dtype={"ins_code": str, "chain": str}, keep_default_na=False,
                                na_values={"ca_x": [""], "ca_y": [""], "ca_z": [""]})
            self.assertEqual(list(frame.columns), ["chain", "copy", "res_id", "ins_code"]
                             + [f"code_{k}" for k in range(8)] + ["ca_x", "ca_y", "ca_z"])
            codes, chain, copy, res_id, ins, ca = self._want(entry)
            np.testing.assert_array_equal(frame[[f"code_{k}" for k in range(8)]].to_numpy(), codes)
            self.assertEqual(list(frame["chain"]), chain)
            np.testing.assert_array_equal(frame["copy"].to_numpy(), copy)
            np.testing.assert_array_equal(frame["res_id"].to_numpy(), res_id)
            self.assertEqual(list(frame["ins_code"]), ins)
            np.testing.assert_array_equal(frame[["ca_x", "ca_y", "ca_z"]].to_numpy(np.float32), ca)

    def test_pt(self):
        r = self._run("pt")
        self.assertEqual(r.exit_code, 0, r.output)
        for entry in self.entries:
            path = self.tmp / "codes" / f"{entry}.pt"
            self.assertEqual(file_kinds.file_kind(path), file_kinds.RESIDUE_CODES)
            obj = torch.load(path, weights_only=True)
            self.assertEqual(list(obj), ["codes", "chain", "copy", "res_id", "ins_code"])
            codes, chain, copy, res_id, ins, _ = self._want(entry)
            np.testing.assert_array_equal(obj["codes"].numpy(), codes)
            self.assertEqual(obj["chain"], chain)
            self.assertEqual(obj["copy"].dtype, torch.int32)
            np.testing.assert_array_equal(obj["copy"].numpy(), copy)
            np.testing.assert_array_equal(obj["res_id"].numpy(), res_id)
            self.assertEqual(obj["ins_code"], ins)
        self.assertEqual(file_kinds.file_kind(self.tmp / "emb" / "1acb-1.pt"), file_kinds.EMBEDDINGS)

    def test_parquet_with_ca(self):
        r = self._run("parquet", "--include-ca", "--output-codes-name", "s8")
        self.assertEqual(r.exit_code, 0, r.output)
        path = self.tmp / "codes" / "s8-0.parquet"
        self.assertEqual(file_kinds.file_kind(path), file_kinds.RESIDUE_CODES)
        table = pq.read_table(path)
        self.assertEqual(table.schema.metadata[META_RESIDUE_OUTPUT], RESIDUE_CODE_TABLE.encode())
        self.assertEqual(table.column_names, ["id", "residue_codes", "seq_sha1", "chain", "copy", "res_id",
                                              "ins_code", "ca"])
        rows = {row["id"]: row for row in table.to_pylist()}
        self.assertEqual(sorted(rows), sorted(self.entries))
        for entry, row in rows.items():
            codes, chain, copy, res_id, ins, ca = self._want(entry)
            np.testing.assert_array_equal(np.array(row["residue_codes"], np.uint8), codes)
            self.assertEqual(row["chain"], chain)
            self.assertEqual(row["copy"], copy.tolist())
            np.testing.assert_array_equal(row["res_id"], res_id)
            self.assertEqual(row["ins_code"], ins)
            np.testing.assert_array_equal(np.array(row["ca"], np.float32), ca)
            digests = b"".join(hashlib.sha1(p.sequence.encode()).digest() for p, _ in self.entries[entry])
            self.assertEqual(row["seq_sha1"], hashlib.sha1(digests).digest())

    def test_json(self):
        r = self._run("json")
        self.assertEqual(r.exit_code, 0, r.output)
        path = self.tmp / "codes" / "inference-codes-0.json.gz"
        self.assertEqual(file_kinds.file_kind(path), file_kinds.RESIDUE_CODES)
        records = json.loads(gzip.open(path).read())
        self.assertEqual(sorted(r["id"] for r in records), sorted(self.entries))
        for rec in records:
            self.assertEqual(list(rec), ["id", "residue_codes", "chain", "copy", "res_id", "ins_code"])
            codes, chain, copy, res_id, ins, _ = self._want(rec["id"])
            np.testing.assert_array_equal(np.array(rec["residue_codes"], np.uint8), codes)
            self.assertEqual((rec["chain"], rec["copy"], rec["ins_code"]), (chain, copy.tolist(), ins))
            np.testing.assert_array_equal(rec["res_id"], res_id)

    def test_max_res_n(self):
        """--max-res-n: the tables hold the chains up to the last embedded one, and the embeddings are those of the
        run without codes; the parquet metadata names the limit only when there is one."""
        from structure_fakes import assembly_build_patches
        # 243 rows of A, not over 243: the second A is the last chain, B (not embedded) before it is kept
        for limit, kept in (("100", {"1acb-1": 1, "1acb_noasm-0": 1}), ("243", {"1acb-1": 3, "1acb_noasm-0": 2}),
                            (None, {"1acb-1": 4, "1acb_noasm-0": 2})):
            extra = () if limit is None else ("--max-res-n", limit)
            with self.subTest(limit=limit):
                for name in ("emb", "codes", "plain"):
                    shutil.rmtree(self.tmp / name, ignore_errors=True)
                    (self.tmp / name).mkdir()
                r = self._run("parquet", *extra)
                self.assertEqual(r.exit_code, 0, r.output)
                table = pq.read_table(self.tmp / "codes" / "inference-codes-0.parquet")
                record = json.loads(table.schema.metadata[b"foldmatch.pass"])
                self.assertEqual(record.get("max_res_n"), None if limit is None else int(limit))
                self.assertEqual("max_res_n" in record, limit is not None)
                rows = {row["id"]: row for row in table.to_pylist()}
                self.assertEqual(sorted(rows), sorted(kept))
                for entry, row in rows.items():
                    codes, chain, copy, *_ = self._want(entry, kept[entry])
                    np.testing.assert_array_equal(np.array(row["residue_codes"], np.uint8), codes)
                    self.assertEqual((row["chain"], row["copy"]), (chain, copy.tolist()))
                with contextlib.ExitStack() as stack:
                    for p in assembly_build_patches():
                        stack.enter_context(p)
                    r = CliRunner().invoke(_app(), [
                        "from-structures", "assembly", "--src-folder", str(self.src), "--output-folder",
                        str(self.tmp / "plain"), "--output-format", "parquet", "--accelerator", "cpu",
                        "--min-res-n", "100", *extra])
                self.assertEqual(r.exit_code, 0, r.output)
                self.assertTrue(pq.read_table(self.tmp / "plain" / "inference-0.parquet").equals(
                    pq.read_table(self.tmp / "emb" / "inference-0.parquet")))

    def test_an_assembly_with_a_chain_without_codes_gets_an_empty_table_and_exit_status_1(self):
        bad = self.entries["1acb-1"][1][0].sequence  # chain B, in both entries
        r = self._run("csv", short=(bad,))
        self.assertEqual(r.exit_code, 1, r.output)
        self.assertIn("2 assembly(s) got no residue codes", " ".join(str(r.exception).split()))
        self.assertIn("Check those assemblies", " ".join(str(r.exception).split()))
        self.assertEqual((self.tmp / "codes" / "1acb-1.csv").read_text().splitlines(),
                         ["chain,copy,res_id,ins_code," + ",".join(f"code_{k}" for k in range(8))])
        self.assertEqual(file_kinds.file_kind(self.tmp / "codes" / "1acb-1.csv"), file_kinds.RESIDUE_CODES)


class RealEsm3Test(unittest.TestCase):
    """ESM3 on CPU: the parquet codes equal the head applied to ESM3's rows computed directly."""

    def test_parquet_codes_match_a_direct_computation(self):
        from foldmatch.utils.esm.chain_parser import parse_chain
        from foldmatch.utils.esm.loaders import per_residue_embedding
        from foldmatch.utils.model import get_residue_model
        from foldmatch.utils.structure_parser import get_structure_from_src, protein_chain_iter
        head = S.load_head(SYSTEM, files=_bundle_files())
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "emb").mkdir()
            (tmp / "codes").mkdir()
            r = CliRunner().invoke(_app(), [
                "from-structures", "chain", "--src-folder", str(_PDB), "--output-folder", str(tmp / "emb"),
                "--output-format", "parquet", "--output-codes-folder", str(tmp / "codes"), "--include-ca",
                "--accelerator", "cpu"])
            self.assertEqual(r.exit_code, 0, r.output)
            rows = {row["id"]: row for row in pq.read_table(tmp / "codes" / "inference-codes-0.parquet").to_pylist()}
        esm = get_residue_model(torch.device("cpu"))
        for path in sorted(_PDB.glob("*.cif")):
            for atom_ch in protein_chain_iter(get_structure_from_src(str(path), "mmcif"), 0):
                key = f"{path.stem}.{atom_ch.chain_id[0]}"
                with self.subTest(chain=key):
                    pc, protein = parse_chain(atom_ch)
                    with torch.inference_mode():
                        codes = head.encode_target(per_residue_embedding(esm, protein)[1:-1].float()).numpy()
                    np.testing.assert_array_equal(np.array(rows[key]["residue_codes"], np.uint8), codes)
                    np.testing.assert_array_equal(np.array(rows[key]["ca"], np.float32),
                                                  np.asarray(pc.atom37_positions[:, 1], np.float32))


if __name__ == "__main__":
    unittest.main()
