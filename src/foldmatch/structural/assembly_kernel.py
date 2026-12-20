"""The assembly path's pairs in C: one call of fmstruct's ``fmstruct_assembly_score`` per target (``assembly.c``).

:class:`AssemblyKernel` holds one query on the C side; :meth:`AssemblyKernel.score` scores a target given as its chains
(an assembly structure store's records or an :class:`~foldmatch.structural.assembly.AssemblyRecord`'s chains): the
target's own data (centroids, radii, orbits), step 1, the correspondences, the mapper, the polish and the final score.
Its values are those of the Python stages (:mod:`.stepone`, :mod:`.cells`, :mod:`.mapper`, :mod:`.polish`) bit for bit.

The Python stages stay the reference, and they take every pair the kernel does not: it makes no error message, it
returns a code, and the caller scores the pair with them, so that a failure is theirs, with its stage, chains and
exception. The kernel reads the time limit's clock and the cancel flag before every alignment and search. A pair that
reaches its limit while chains are aligned names the one chain pair it was on (the Python stages name all those of a
batch), and its counters are those reached by then.

The call runs without Python's global lock, so a thread that waits for one can still take Ctrl-C (and then
:meth:`AssemblyKernel.cancel` ends it at its next kernel call). numpy only at import.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from foldmatch.structural import mapper, native
from foldmatch.structural.failures import logger

#: Codes of ``fmstruct_assembly_score``; every other one leaves the pair to the Python stages.
OK, EMPTY, TIMEOUT, CANCELLED = 0, 1, 2, 3
#: Two of those are the pair's own fault, and the Python stages raise its error: it needs a query chain whose encodings
#: the Smith-Waterman kernel refused, or a target chain is malformed.
NO_TABLE, BAD_CHAIN = 4, -2
#: ``pair_out.stage``, as :class:`~foldmatch.structural.outcome.Where` names them.
STAGES = ("pair start", "step 1", "correspondences", "mapper", "polish", "final score")
#: A query chain's table address when it has none: it aligns with nothing, or its encodings were refused.
_NO_HIT, _REFUSED = 0, 1
#: The functions of the Smith-Waterman library the kernel calls (``sw_api``, in its order).
_SW_FUNCTIONS = ("fmsw_sim_fill", "fmsw_align", "fmsw_ws_floats", "fmsw_flag_bytes", "fmsw_sim_fill_ints")
#: Bytes of a residue's target codes the Smith-Waterman kernel takes.
_CODE_BYTES = 8


@dataclass(frozen=True)
class KernelPair:
    """One call's answer: its ``code``, the fields of ``out`` (:class:`~foldmatch.structural.native.AssemblyOut`) and
    ``where``, the chain pairs ``(i, j)`` the kernel was working on when it stopped. For an alignment ``residues`` int64
    ``[n_aligned, 2]`` (CA indices of the two assemblies, in the final score's order), ``within_d8`` bool
    ``[n_aligned]`` and ``mapping`` ``(i, j, residue pairs)``."""
    code: int
    out: native.AssemblyOut
    where: Tuple[Tuple[int, int], ...]
    residues: Optional[np.ndarray] = None
    within_d8: Optional[np.ndarray] = None
    mapping: Tuple[Tuple[int, int, int], ...] = ()

    @property
    def transform(self):
        """The superposition ``(R, t)`` of ``max(qtm, ttm)``, or None."""
        if not self.out.has_transform:
            return None
        return np.array(self.out.R[:]).reshape(3, 3), np.array(self.out.t[:])


def supported(kernel, library) -> bool:
    """Whether the pairs can run in C with these libraries (not with a stand-in for one of them)."""
    from foldmatch.search import swkern
    return type(library) is native.Library and type(kernel) is swkern.Kernel


def _address(a: np.ndarray) -> int:
    return a.__array_interface__["data"][0]


def chain_table(chains: Sequence, dim: int, sequences: Dict[str, int], *, codes: bool = True
                ) -> Optional[Tuple[np.ndarray, list]]:
    """The kernel's description of an assembly (``assembly.c``, ``CODES`` ... ``ENTITY``), int64 ``[chains, 9]``, and
    the arrays whose addresses it holds. ``chains``: objects with the fields of
    :class:`~foldmatch.structural.records.ChainRecord`; ``dim``: the length of the chain vectors (0: not read);
    ``sequences``: the query's number of each ``entity_seq_id``. None for chains that
    :class:`~foldmatch.structural.assembly.AssemblyRecord` refuses or whose arrays do not have the shapes the kernel
    reads (it checks their contents)."""
    table, keep, entities, others, names = [], [], {}, {}, set()
    for c in chains:
        name, entity, entity_seq_id = (str(c.name), int(c.copy)), str(c.entity), str(c.entity_seq_id)
        if name in names:
            return None
        names.add(name)
        row_ca, n_rows = np.asarray(c.row_ca), len(c.row_ca)
        if row_ca.dtype.kind not in "iu" or row_ca.ndim != 1 or len(c.ins_code) != n_rows:
            return None
        row_ca = np.ascontiguousarray(row_ca, np.int32)
        ca = np.ascontiguousarray(c.ca, np.float64)
        res_id = np.ascontiguousarray(c.res_id, np.int32)
        if ca.ndim != 2 or ca.shape[1] != 3 or res_id.shape != (n_rows,):
            return None
        keep += (row_ca, ca, res_id)
        code_address = vector_address = 0
        if codes:
            k = c.codes
            if k is None or k.dtype != np.uint8 or k.shape != (n_rows, _CODE_BYTES):
                return None
            k = np.ascontiguousarray(k)
            keep.append(k)
            code_address = _address(k)
        if c.vector is not None and np.ndim(c.vector) != 1:
            return None
        if dim:
            if c.vector is None or len(c.vector) != dim:
                return None
            v = np.ascontiguousarray(c.vector, np.float64)
            keep.append(v)
            vector_address = _address(v)
        sequence = sequences.get(entity_seq_id)
        if sequence is None:
            sequence = others.setdefault(entity_seq_id, len(sequences) + len(others))
        table.append((code_address, _address(row_ca), n_rows, _address(ca), len(ca), _address(res_id),
                      vector_address, sequence, entities.setdefault(entity, len(entities))))
    return np.array(table, np.int64).reshape(-1, 9), keep


def _nearest(side: mapper.MapperSide) -> Tuple[np.ndarray, np.ndarray]:
    """Each query chain's nearest chains as the mapper's prescore takes them, int64 ``[n, K_NB]`` and their numbers.
    numpy's default argsort orders equal distances its own way, so they are made here and not in C."""
    near, count = np.zeros((side.n, mapper.K_NB), np.int64), np.zeros(side.n, np.int32)
    for a in range(side.n):
        nb = mapper.nearest_chains(side, a)
        near[a, :len(nb)] = nb
        count[a] = len(nb)
    return near, count


class AssemblyKernel:
    """One query of the assembly path on the C side (module docstring). ``pq``: the query and its Smith-Waterman tables
    (:class:`~foldmatch.structural.stepone.PreparedQuery`), all made here. Several threads may call :meth:`score` at
    once. :meth:`close` once no call runs."""

    def __init__(self, pq, kappa: Optional[float], params_s14, params_d, library: native.Library):
        from foldmatch.search import swkern
        query = pq.record
        self.library = library
        self.n_chains, self.L = query.n_chains, query.L
        self.dim = 0 if kappa is None or not query.n_chains else len(query.vec[0])
        self.sequences = {s: k for k, s in enumerate(query.ent_seq)}
        self.max_cells = swkern.DEFAULT_MAX_PAIR_CELLS
        self._cancel = C.c_int32(0)
        self._pq = pq                                          # the tables' owner
        table, self._keep = chain_table(query.chains, self.dim, self.sequences, codes=False)
        tables = np.array([self._table(i) for i in range(query.n_chains)], np.int64)
        near, n_near = _nearest(query.side)
        orbits = np.array(query.side.orbits, np.int32)
        functions = np.array([C.cast(getattr(pq.kernel.lib, f), C.c_void_p).value for f in _SW_FUNCTIONS], np.int64)
        s14, corr = (np.array([p.offset, p.gap_open, p.gap_extend], np.float32) for p in (params_s14, params_d))
        self._handle = library.fmstruct_assembly_query(
            table.ctypes.data, len(table), self.dim, orbits.ctypes.data, near.ctypes.data, n_near.ctypes.data,
            tables.ctypes.data, functions.ctypes.data, 0.0 if kappa is None else kappa, mapper.d0_of(query.L),
            self.max_cells, s14.ctypes.data, corr.ctypes.data)
        if not self._handle:
            raise MemoryError("no memory for the query of the assembly kernel")

    def _table(self, i: int) -> int:
        q16 = np.ascontiguousarray(self._pq.record.q16[i])
        if len(q16) < 2 or np.all(q16.view(np.uint16) == q16.view(np.uint16)[0]):         # stepone.sw_many's rule
            return _NO_HIT
        try:
            return _address(self._pq.table(i).tab)
        except Exception:  # noqa: BLE001 -- the failure of the pairs that need this chain: the Python stages raise it
            return _REFUSED

    def score(self, target: str, chains: Sequence, limit: float, *, alignment: bool = False) -> Optional[KernelPair]:
        """The pair of the query and ``chains`` (the assembly ``target``, named in messages) under a time limit of
        ``limit`` seconds, with the alignment's lists if asked. None: the Python stages must score it."""
        try:
            if any(c.entity is None or c.entity_seq_id is None for c in chains):        # not an assembly's record
                return None
            got = chain_table(chains, self.dim, self.sequences)
            if got is None:
                return None
            table, _keep = got
            where = np.empty((max(1, self.n_chains * len(table)), 2), np.int32)
            lists = native.AssemblyLists(where=where.ctypes.data)
            if alignment:
                most = min(self.L, int(table[:, 4].sum()))
                residues, within = np.empty((most, 2), np.int64), np.empty(most, np.uint8)
                mapping = np.empty((min(self.n_chains, len(table)), 3), np.int64)
                lists.residues, lists.mapping, lists.within_d8 = (a.ctypes.data for a in (residues, mapping, within))
            out = native.AssemblyOut()
            code = self.library.fmstruct_assembly_score(self._handle, table.ctypes.data, len(table), limit,
                                                        C.byref(self._cancel), C.byref(out), C.byref(lists))
        except Exception:  # noqa: BLE001 -- the Python stages say what is wrong with the pair
            logger.debug(f"structural Stage 2: assembly kernel, target {target}", exc_info=True)
            return None
        if code not in (OK, EMPTY, TIMEOUT, CANCELLED):
            if code not in (NO_TABLE, BAD_CHAIN):
                logger.warning(f"structural Stage 2: the assembly kernel failed on target {target} (code {code}, in "
                               f"{STAGES[out.stage]}); the pair is scored in Python")
            return None
        at = tuple((i, j) for i, j in where[:out.n_where].tolist()) if code == TIMEOUT else ()
        if not alignment or code != OK:
            return KernelPair(code, out, at)
        n = out.n_aligned
        return KernelPair(code, out, at, residues[:n], within[:n].astype(bool),
                          tuple((i, j, k) for i, j, k in mapping[:out.n_chain_pairs].tolist()))

    def cancel(self) -> None:
        """End the calls that run at their next kernel call, and every later one, with :data:`CANCELLED`."""
        self._cancel.value = 1

    def close(self) -> None:
        self.library.fmstruct_assembly_query_free(self._handle)
        self._handle = None


def orbits(chains: Sequence, library: Optional[native.Library] = None) -> List[int]:
    """The orbits the kernel finds for an assembly's chains with a CA (:attr:`.mapper.MapperSide.orbits`)."""
    table, _keep = chain_table(chains, 0, {}, codes=False)
    out, n = np.zeros(max(1, len(table)), np.int32), C.c_int()
    code = (library or native.load()).fmstruct_assembly_orbits(table.ctypes.data, len(table), out.ctypes.data,
                                                               C.byref(n))
    if code != OK:
        raise native.FmstructError(f"fmstruct_assembly_orbits status {code}")
    return out[:n.value].tolist()
