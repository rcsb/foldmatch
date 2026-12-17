"""The passes on a chain list (inference residue-embedding and structure-embedding) deal its chains to the DataLoader
workers in contiguous blocks, so that an entry with many chains is read, and kept in memory, by few workers instead of
all (foldmatch.utils.worker_blocks)."""
import collections
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq
from torch.utils.data import BatchSampler

import foldmatch
from foldmatch.utils.worker_blocks import worker_block_sampler

_SRC = str(Path(foldmatch.__file__).resolve().parent.parent)

_RANKS, _WORKERS, _BATCH = 3, 4, 2
_GIANT, _GIANT_CHAINS = "5GNT", 48

#: The predict of esm_inference or structure_inference on a chain list under DDP on the CPU, with everything real but
#: the models and the structure files: an item is the id of the worker that made it (-1 without workers), which the
#: output holds as its embedding. The classes are at module level and the run is guarded, for DataLoader workers that
#: are spawned (macOS).
_CHILD = r"""
import json, sys
from unittest import mock

import torch
from torch.utils.data import get_worker_info

from foldmatch.dataset.esm_prot_from_chain import EsmProtFromChain
from foldmatch.inference import esm_inference, structure_inference
from foldmatch.modules import chain_complete_module, esm_module
from foldmatch.types.api_types import Accelerator, OutFormat, Strategy


class WorkerIds(EsmProtFromChain):
    def __getitem__(self, idx):
        info = get_worker_info()
        return -1 if info is None else info.id, self.data.iloc[idx]["item_name"]


class FirstRow(torch.nn.Module):
    def forward(self, rows, mask):
        return rows[:, 0]


if __name__ == "__main__":
    stage, chain_list, out_folder, options = *sys.argv[1:4], json.loads(sys.argv[4])
    inference, module = {"residue": (esm_inference, esm_module),
                         "structure": (structure_inference, chain_complete_module)}[stage]
    if stage == "residue":
        options["out_format"] = OutFormat.parquet
    with mock.patch.object(inference, "EsmProtFromChain", WorkerIds), \
            mock.patch.object(inference, "get_residue_model", lambda device: torch.nn.Linear(1, 1)), \
            mock.patch.object(inference, "get_aggregator_model", lambda device: FirstRow(), create=True), \
            mock.patch.object(module, "esm_to_device", lambda model, device: None), \
            mock.patch.object(module, "per_residue_embedding", lambda model, worker: torch.full((1, 1), float(worker))):
        inference.predict(src_stream=chain_list, accelerator=Accelerator.cpu, strategy=Strategy.ddp, out_name="res",
                          out_folder=out_folder, return_predictions=False, **options)
"""

# The launch and rendezvous state of this process or of an earlier in-process DDP pass, which the run must not inherit
_LAUNCH_ENV = ("RANK", "LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK")
_LAUNCH_ENV_PREFIXES = ("MASTER_", "PL_", "TORCHELASTIC_", "SLURM_")


def _order(n, workers, batch_size=1):
    return list(worker_block_sampler(range(n), batch_size, workers))


class WorkerBlockSamplerTest(unittest.TestCase):

    def test_each_worker_gets_one_block(self):
        """Batch i goes to worker i % workers: every batch once, worker after worker in the order of the sampler, and
        blocks whose sizes differ by 1 at most."""
        for workers in range(1, 9):
            for n in range(0, 40):
                with self.subTest(workers=workers, n=n):
                    batches = [b for b, in _order(n, workers)]
                    blocks = [batches[w::workers] for w in range(workers)]
                    self.assertEqual([b for block in blocks for b in block], list(range(n)))
                    sizes = [len(block) for block in blocks]
                    self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_batches_are_those_of_the_batch_sampler(self):
        for workers in (0, 1, 4):
            with self.subTest(workers=workers):
                batches, plain = _order(23, workers, 4), list(BatchSampler(range(23), 4, False))
                self.assertEqual(sorted(batches), plain)  # the short last one too
                if workers < 2:
                    self.assertEqual(batches, plain)  # nothing to deal: the order of the sampler
        self.assertEqual(len(worker_block_sampler(range(23), 4, 3)), 6)

    def test_rebuilt_as_lightning_does(self):
        """Lightning makes the batch sampler again from its class, with the sampler of the rank."""
        sampler = worker_block_sampler(range(40), 2, 4)
        rebuilt = type(sampler)(range(1, 40, 3), batch_size=sampler.batch_size, drop_last=False)
        self.assertEqual(list(rebuilt), list(worker_block_sampler(range(1, 40, 3), 2, 4)))
        self.assertNotEqual(list(rebuilt), list(BatchSampler(range(1, 40, 3), 2, False)))

    def test_pickled(self):
        """As Lightning's ddp_spawn strategy sends it to the process of each rank; the copy can be rebuilt too."""
        sampler = worker_block_sampler(range(40), 2, 4)
        copy = pickle.loads(pickle.dumps(sampler))
        self.assertEqual(list(copy), list(sampler))
        self.assertEqual(list(type(copy)(range(30), batch_size=3, drop_last=False)), _order(30, 4, 3))


class ChainListDDPTest(unittest.TestCase):
    """A pass on a chain list in _RANKS processes (gloo): small entries around one of _GIANT_CHAINS chains."""

    @classmethod
    def setUpClass(cls):
        entries = [(f"{i}SML", 1 + i % 3) for i in range(1000, 1060)]
        entries += [(_GIANT, _GIANT_CHAINS)] + [(f"{i}SML", 1 + i % 3) for i in range(6000, 6060)]
        cls.names = [f"{entry}.C{c}" for entry, chains in entries for c in range(chains)]
        cls.rows = [f"{name.split('.')[0]},/no/{name.split('.')[0]}.cif,{name.split('.')[1]},{name}\n"
                    for name in cls.names]

    def run_stage(self, stage, num_workers):
        """{rank: [(chain name, worker id), ...]}, in the order of the rank's output file."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / "out"
            out.mkdir()
            (tmp / "child.py").write_text(_CHILD)
            (tmp / "chains.csv").write_text("".join(self.rows))
            env = {k: v for k, v in os.environ.items()
                   if k not in _LAUNCH_ENV and not k.startswith(_LAUNCH_ENV_PREFIXES)}
            env["PYTHONPATH"] = os.pathsep.join([_SRC] + [p for p in [os.environ.get("PYTHONPATH")] if p])
            options = dict(devices=_RANKS, num_workers=num_workers, batch_size=_BATCH)
            run = subprocess.run(
                [sys.executable, str(tmp / "child.py"), stage, str(tmp / "chains.csv"), str(out), json.dumps(options)],
                env=env, capture_output=True, text=True, timeout=900)
            self.assertEqual(run.returncode, 0, run.stderr[-4000:])
            tables = {rank: pq.read_table(out / f"res-{rank}.parquet").to_pydict() for rank in range(_RANKS)}
            self.assertEqual(len(list(out.iterdir())), _RANKS)
        # The embedding is [[worker]] (rows of residues) or [worker] (one vector)
        return {rank: [(name, int(embedding[0][0] if stage == "residue" else embedding[0]))
                       for name, embedding in zip(t["id"], t["embedding"])] for rank, t in tables.items()}

    def check_every_row_once(self, ranks):
        written = [name for rows in ranks.values() for name, _ in rows]
        self.assertEqual(sorted(written), sorted(self.names))
        sizes = [len(rows) for rows in ranks.values()]
        self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_residue_embedding(self):
        self.check_a_giant_entry_reaches_few_workers("residue")

    def test_structure_embedding(self):
        self.check_a_giant_entry_reaches_few_workers("structure")

    def check_a_giant_entry_reaches_few_workers(self, stage):
        ranks = self.run_stage(stage, _WORKERS)
        self.check_every_row_once(ranks)
        batches = _GIANT_CHAINS // _RANKS // _BATCH
        self.assertGreaterEqual(batches, 2 * _WORKERS)  # dealt in turn, they reach every worker
        for rank, rows in ranks.items():
            with self.subTest(rank=rank):
                self.assertEqual({w for _, w in rows}, set(range(_WORKERS)))  # all of them work
                entries = collections.defaultdict(set)
                for name, worker in rows:
                    entries[name.split(".")[0]].add(worker)
                # The giant is shorter than a block: at most the 2 workers of one boundary
                self.assertLess(batches, len(rows) // _BATCH // _WORKERS)
                self.assertLessEqual(len(entries[_GIANT]), 2)
                # Each boundary between blocks adds one reader at most, to one entry
                self.assertLessEqual(sum(len(workers) - 1 for workers in entries.values()), _WORKERS - 1)

    def test_without_workers(self):
        ranks = self.run_stage("residue", 0)
        self.check_every_row_once(ranks)
        self.assertEqual({w for rows in ranks.values() for _, w in rows}, {-1})
        entries = [name.split(".")[0] for name, _ in ranks[0]]
        self.assertEqual(entries, sorted(entries))  # the order of the list


if __name__ == "__main__":
    unittest.main()
