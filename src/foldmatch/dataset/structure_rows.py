"""How a list of structures is split among the ranks of a run and the DataLoader workers of each."""
import logging
from multiprocessing.context import get_spawning_popen

import pandas as pd
import torch
from torch.utils.data import IterableDataset, get_worker_info

logger = logging.getLogger(__name__)


def even_range(n: int, parts: int, part: int) -> tuple[int, int]:
    """The (start, stop) of ``part`` when ``n`` rows are cut into ``parts`` contiguous ranges whose sizes differ by 1 at
    most, the longer ones first."""
    size, extra = divmod(n, parts)
    start = part * size + min(part, extra)
    return start, start + size + (part < extra)


def _process_group() -> tuple[int, int]:
    """(rank, world size) of this process's process group, (0, 1) without one."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


class StructureRowsDataset(IterableDataset):
    """An iterable dataset over the rows of ``data``, one structure each: :meth:`_rows` are those this process reads.

    Each rank has one contiguous range of the list, and each of its workers one contiguous range of that, so every
    structure is read by one process, and the ranks' rows, one rank after the other, are in the order of the list.

    The rank is the process group's, which exists once Lightning has started the run, after the dataset is made. A
    worker that is forked inherits the group; one that is not (spawn, the default on macOS; forkserver, Linux's from
    Python 3.14) has none, and would take the whole list on every rank. It gets the dataset by pickle, from its rank's
    process as the pass starts, so the dataset pickled for a new process carries the rank; any other copy does not."""

    data: pd.DataFrame
    _started_by = (0, 1)

    def __getstate__(self):
        state = self.__dict__.copy()
        if get_spawning_popen() is not None:
            state["_started_by"] = _process_group()
        return state

    def _rows(self) -> pd.DataFrame:
        worker = get_worker_info()
        rank, world_size = _process_group()
        if worker is not None and world_size == 1:
            rank, world_size = self._started_by
        start, stop = even_range(len(self.data), world_size, rank)
        if worker is not None:
            first, last = even_range(stop - start, worker.num_workers, worker.id)
            start, stop = start + first, start + last
        logger.debug(f"Rank {rank}/{world_size} worker {'-' if worker is None else worker.id}: structures "
                     f"{start}:{stop}")
        return self.data.iloc[start:stop]
