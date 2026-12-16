"""Batches dealt to DataLoader workers in contiguous blocks, so that few workers read one structure.

A DataLoader deals its batches to its workers in turn. Over a list sorted by structure, whose dataset keeps the last
structure read in each worker (:class:`~foldmatch.utils.structure_provider.StructureProvider`), the batches of an entry
with many chains reach every worker, and each reads and keeps a copy of its own: 64 copies with 16 workers on each of
4 GPUs, more host memory than the node has when the entry is large.
"""
from torch.utils.data import BatchSampler


class WorkerBlockBatchSampler(BatchSampler):
    """The batches of :class:`~torch.utils.data.BatchSampler`, reordered so that each DataLoader worker gets one
    contiguous block of them: the same batches, each once. Make it with :func:`worker_block_sampler`.

    The order relies on the DataLoader dealing batch i to worker i % num_workers, which it does with ``in_order=True``
    (the default). The number of workers belongs to the class, not to the instance: Lightning replaces the sampler (by
    the rank's, under DDP) and makes the batch sampler again as ``type(s)(sampler, batch_size=, drop_last=)``, which
    would lose an instance's silently. Under DDP each rank orders its own batches, so an entry is read by few workers
    of each rank, not of one."""

    num_workers = 1

    def __iter__(self):
        batches = list(super().__iter__())
        workers = max(1, self.num_workers)
        size, extra = divmod(len(batches), workers)  # the first `extra` workers get one batch more
        for i in range(len(batches)):
            step, worker = divmod(i, workers)
            yield batches[worker * size + min(worker, extra) + step]

    def __reduce__(self):
        # The class is made for its number of workers, so pickle cannot find it by name: Lightning's ddp_spawn strategy
        # pickles the DataLoader
        return worker_block_sampler, (self.sampler, self.batch_size, self.num_workers)


def worker_block_sampler(sampler, batch_size: int, num_workers: int) -> WorkerBlockBatchSampler:
    """The batches of ``sampler``, every one of its items kept, in the order that gives each of the ``num_workers``
    workers of the DataLoader a contiguous block (with 0 or 1, the order of ``sampler``)."""
    cls = type("WorkerBlockBatchSampler", (WorkerBlockBatchSampler,), {"num_workers": num_workers})
    return cls(sampler, batch_size=batch_size, drop_last=False)
