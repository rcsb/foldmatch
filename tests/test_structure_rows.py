"""A list of structures is split evenly among the ranks and their DataLoader workers, each structure read by one process,
also by workers that are not forked (foldmatch.dataset.structure_rows)."""
import copy
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pyarrow.parquet as pq

import foldmatch
from foldmatch.dataset import structure_rows
from foldmatch.dataset.esm_assembly_from_structure import EsmAssemblyFromStructure
from foldmatch.dataset.esm_prot_from_structure import EsmProtFromStructure
from foldmatch.types.api_types import SrcLocation

_SRC = str(Path(foldmatch.__file__).resolve().parent.parent)
_PDB = Path(__file__).parent / "resources" / "pdb"
_DATASETS = {"chain": EsmProtFromStructure, "assembly": EsmAssemblyFromStructure}


def _structures(n):
    return [(f"s{i:04d}", str(_PDB / ("1acb.cif" if i % 2 else "2uzi.cif")), f"s{i:04d}") for i in range(n)]


def _dataset(granularity, n):
    return _DATASETS[granularity](src_stream=_structures(n), src_location=SrcLocation.stream)


def _process(rank=0, world_size=1, worker=None, num_workers=0, group=True):
    """This process as ``worker`` (None: no worker) of ``rank``, with the process group or, as a worker that was not
    forked, without one."""
    info = None if worker is None else SimpleNamespace(id=worker, num_workers=num_workers)
    return mock.patch.multiple(structure_rows, get_worker_info=lambda: info,
                               _process_group=lambda: (rank, world_size) if group else (0, 1))


def _sent(dataset):
    """``dataset`` as a process that this one starts by spawn or forkserver gets it."""
    with mock.patch.object(structure_rows, "get_spawning_popen", return_value=object()):
        return pickle.loads(pickle.dumps(dataset))


class SplitTest(unittest.TestCase):

    def shares(self, dataset, ranks, workers):
        """The structures of each process, rank after rank and worker after worker."""
        out = []
        for rank in range(ranks):
            for worker in range(workers) or (None,):
                with _process(rank, ranks, worker, workers):
                    out.append(list(dataset._rows().stream_name))
        return out

    def test_even_contiguous_shares(self):
        for granularity in _DATASETS:
            for n in (1, 3, 5, 7, 15, 60, 63, 255):
                dataset = _dataset(granularity, n)
                names = list(dataset.data.stream_name)
                for ranks, workers in ((1, 0), (1, 1), (1, 8), (2, 0), (4, 0), (4, 1), (4, 16)):
                    with self.subTest(granularity=granularity, n=n, ranks=ranks, workers=workers):
                        shares = self.shares(dataset, ranks, workers)
                        self.assertEqual([name for share in shares for name in share], names)
                        sizes = [list(map(len, shares[i:i + max(workers, 1)]))
                                 for i in range(0, len(shares), max(workers, 1))]
                        for parts in (list(map(sum, sizes)), *sizes):
                            self.assertLessEqual(max(parts) - min(parts), 1)

    def test_worker_without_the_process_group(self):
        """A worker that was not forked has the rank of the process that started it."""
        dataset = _dataset("chain", 7)
        with _process(1, 2):
            received = _sent(dataset)
        for worker, names in enumerate((["s0004", "s0005"], ["s0006"])):
            with _process(worker=worker, num_workers=2, group=False):
                self.assertEqual(list(received._rows().stream_name), names)
                self.assertEqual(list(copy.copy(received)._rows().stream_name), names)

    def test_ranks_started_by_spawn(self):
        """ddp_spawn sends the dataset to each rank before the process group exists; the rank sends it to its workers."""
        with _process(group=False):
            at_rank = _sent(_dataset("chain", 7))
        with _process(1, 2):
            self.assertEqual(len(at_rank._rows()), 3)
            at_worker = _sent(at_rank)
        with _process(worker=0, num_workers=1, group=False):
            self.assertEqual(list(at_worker._rows().stream_name), ["s0004", "s0005", "s0006"])

    def test_copy_made_in_a_rank(self):
        """A dataset saved or copied in a rank is the whole list for a later run without ranks, forked workers too."""
        with _process(1, 2):
            dataset = _dataset("chain", 7)
            copies = [pickle.loads(pickle.dumps(dataset)), copy.deepcopy(dataset)]
        for dataset in copies:
            with _process(group=False):
                self.assertEqual(len(dataset._rows()), 7)
            with _process(worker=0, num_workers=1, group=False):
                self.assertEqual(len(dataset._rows()), 7)


#: A pass on a structure list in several processes on the CPU (gloo), with everything real but the models. The fakes are
#: set at module level, for the ranks that ddp_spawn starts; the workers are started as argv says.
_CHILD = r"""
import json, sys

import torch

from foldmatch.inference import assembly_complete_inference, chain_complete_inference
from foldmatch.modules import assembly_complete_module, chain_complete_module
from foldmatch.types.api_types import Accelerator, OutFormat, SrcLocation


class Mean(torch.nn.Module):
    def forward(self, rows, mask):
        return (rows * ~mask[..., None]).sum(1) / (~mask).sum(1, keepdim=True)


def rows_of(model, protein):
    return torch.full((len(protein.sequence) + 2, 4), float(len(protein.sequence)))


for inference, module in ((chain_complete_inference, chain_complete_module),
                          (assembly_complete_inference, assembly_complete_module)):
    inference.get_residue_model = lambda device: torch.nn.Linear(1, 1)
    inference.get_aggregator_model = lambda device: Mean()
    module.esm_to_device = lambda model, device: None
    module.per_residue_embedding = rows_of

if __name__ == "__main__":
    granularity, start_method, structures, out_folder, options = sys.argv[1:]
    torch.multiprocessing.set_start_method(start_method)
    inference = {"chain": chain_complete_inference, "assembly": assembly_complete_inference}[granularity]
    inference.predict(src_stream=[tuple(row) for row in json.loads(structures)], src_location=SrcLocation.stream,
                      accelerator=Accelerator.cpu, out_format=OutFormat.parquet, out_name="res", out_folder=out_folder,
                      return_predictions=False, **json.loads(options))
"""

# The launch and rendezvous state of this process or of an earlier in-process DDP pass, which the run must not inherit
_LAUNCH_ENV = ("RANK", "LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK")
_LAUNCH_ENV_PREFIXES = ("MASTER_", "PL_", "TORCHELASTIC_", "SLURM_")


class MultiRankTest(unittest.TestCase):
    """A pass in 2 processes writes each structure once, however its workers are started."""

    STRUCTURES, RANKS = 5, 2

    def check(self, granularity, start_method, strategy="ddp", num_workers=2):
        expected = [name for _, name in _dataset(granularity, self.STRUCTURES)]
        with tempfile.TemporaryDirectory() as tmp:
            script, out = Path(tmp) / "child.py", Path(tmp) / "out"
            script.write_text(_CHILD)
            out.mkdir()
            env = {k: v for k, v in os.environ.items()
                   if k not in _LAUNCH_ENV and not k.startswith(_LAUNCH_ENV_PREFIXES)}
            env["PYTHONPATH"] = os.pathsep.join([_SRC] + [p for p in [os.environ.get("PYTHONPATH")] if p])
            options = dict(devices=self.RANKS, strategy=strategy, num_workers=num_workers, batch_size=2)
            run = subprocess.run([sys.executable, str(script), granularity, start_method,
                                  json.dumps(_structures(self.STRUCTURES)), str(out), json.dumps(options)],
                                 env=env, capture_output=True, text=True, timeout=900)
            self.assertEqual(run.returncode, 0, run.stderr[-4000:])
            ranks = [pq.read_table(out / f"res-{rank}.parquet")["id"].to_pylist() for rank in range(self.RANKS)]
        self.assertEqual(sorted(ranks[0] + ranks[1]), sorted(expected))
        structures = [{name[:5] for name in ids} for ids in ranks]
        self.assertEqual(list(map(len, structures)), [3, 2])
        if num_workers < 2:
            self.assertEqual(ranks[0] + ranks[1], expected)  # the order of the list

    def test_chains_spawned_workers(self):
        self.check("chain", "spawn")

    def test_assemblies_spawned_workers(self):
        self.check("assembly", "spawn")

    def test_chains_forkserver_worker(self):
        self.check("chain", "forkserver", num_workers=1)

    def test_chains_spawned_ranks_and_workers(self):
        self.check("chain", "spawn", strategy="ddp_spawn")

    def test_chains_without_workers(self):
        self.check("chain", "spawn", num_workers=0)


if __name__ == "__main__":
    unittest.main()
