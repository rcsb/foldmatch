"""Per-chain structure records: what the structural Stage 2 needs of a chain, and their byte layout in a build's shards.

A chain's ESM3 pass with coordinates gives ``L + 2`` rows; rows ``1..L`` are its residues in the order of the
:class:`~esm.utils.structure.protein_chain.ProteinChain` FoldMatch builds from the chain's AtomArray (one residue per
biotite residue of the filtered chain, CA or not). A record keeps, per chain:

* ``codes``: the structure-code system's target codes of rows ``1..L``, ``uint8 [L, code_bytes]``;
* ``row_ca``: for every row, the index of its residue among the residues WITH a CA atom, ``-1`` for a residue without
  one, ``int32 [L]``. Built by residue key (residue number, insertion code), never by position: the keys of the ESM3
  input are compared with the AtomArray's before anything is recorded (:func:`chain_geometry`);
* ``ca``: the CA coordinates of the residues with one, ``float32 [n_ca, 3]`` (biotite parses float32: exact);
* ``res_id``: every row's residue number (``label_seq_id`` for mmCIF and BinaryCIF input, the author residue number
  for PDB input), ``int32 [L]``, and ``ins_code``: every row's insertion code, one character each (``" "`` = none);
* ``sequence``: the one-letter sequence of the ``L`` rows (ESM3's input sequence);
* ``name``: the chain's name in its structure (FoldMatch's chain id, ``label_asym_id`` for mmCIF).

Shard payload (``structure_record`` column, :mod:`foldmatch.search.residue_shards`), little-endian:
``"FMSR" | u32 version (1) | u32 L | u32 n_ca | u32 name bytes`` then ``name`` (UTF-8), ``codes``, ``row_ca``,
``ca``, ``res_id``, ``ins_code`` (``L`` ASCII bytes), ``sequence`` (``L`` ASCII bytes). An empty payload marks a
chain the pass could not record (the pass never raises; the store refuses it after the pass).

numpy only (no torch, no biotite at import).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional

import numpy as np

MAGIC = b"FMSR"
VERSION = 1
_HEADER = struct.Struct("<4sIIII")
NO_INS_CODE = " "


class StructureRecordError(ValueError):
    """A chain whose structure record cannot be made or read."""


@dataclass
class ChainGeometry:
    """What a chain's record takes from its parse, row by row (``L`` rows, every residue of the ESM3 input):
    ``res_id`` int32 ``[L]``, ``ins_code`` one-character strings ``[L]`` (``" "`` = none), ``ca`` float32 ``[L, 3]``
    (NaN for a residue without a CA atom) and the chain ``name``. Small and picklable (made in DataLoader workers);
    not frozen, because Lightning's batch transfer rebuilds the dataclasses of a batch (it leaves numpy arrays as
    they are)."""
    name: str
    res_id: np.ndarray
    ins_code: np.ndarray
    ca: np.ndarray

    def __len__(self) -> int:
        return len(self.res_id)


@dataclass(frozen=True)
class ChainRecord:
    """A chain's structure record (module docstring). ``entity_seq_id``, ``vector`` (the chain vector) and ``entity``
    (the chain's entity, which groups the copies of a molecule: ``label_entity_id`` for mmCIF and BinaryCIF input,
    ``entity_seq_id`` for PDB input) are only recorded for assembly entries (``None`` otherwise); ``copy`` is the
    chain's copy in its assembly (biotite's ``sym_id``, 0 when absent). A chain is named by ``(name, copy)``."""
    name: str
    codes: np.ndarray
    row_ca: np.ndarray
    ca: np.ndarray
    res_id: np.ndarray
    ins_code: str
    sequence: str
    entity_seq_id: Optional[str] = None
    vector: Optional[np.ndarray] = None
    entity: Optional[str] = None
    copy: int = 0

    @property
    def n_rows(self) -> int:
        return len(self.row_ca)

    @property
    def n_ca(self) -> int:
        return len(self.ca)

    def row_keys(self):
        """``(res_id, ins_code)`` of every row (``""`` = no insertion code)."""
        return [(int(r), "" if c == NO_INS_CODE else c) for r, c in zip(self.res_id.tolist(), self.ins_code)]

    def residue_keys(self):
        """``(res_id, ins_code)`` of each residue with a CA, in CA order (the keys of the alignment API)."""
        keys = self.row_keys()
        return [keys[i] for i in np.flatnonzero(self.row_ca >= 0).tolist()]


def chain_geometry(atom_array, protein_chain, name: str) -> ChainGeometry:
    """The geometry of a chain, from the filtered AtomArray ESM3's ProteinChain was built from and that ProteinChain.

    The ProteinChain's residue keys (``residue_index``, ``insertion_code``) must be the AtomArray's
    (``res_id``, ``ins_code`` at each residue start), in the same order: rows are mapped to residues by key, and a
    chain whose keys differ is refused (:class:`StructureRecordError`)."""
    from biotite.structure import get_residue_starts
    starts = get_residue_starts(atom_array)
    keys = list(zip(np.asarray(atom_array.res_id[starts]).tolist(), [str(c) for c in atom_array.ins_code[starts]]))
    pc_keys = list(zip(np.asarray(protein_chain.residue_index).tolist(),
                       [str(c) for c in protein_chain.insertion_code]))
    if keys != pc_keys:
        raise StructureRecordError(f"chain {name}: the residue keys of the ESM3 input differ from the structure's "
                                   f"({len(pc_keys)} vs {len(keys)} residues)")
    res_id = np.asarray(protein_chain.residue_index)
    if res_id.size and (res_id.min() < np.iinfo(np.int32).min or res_id.max() > np.iinfo(np.int32).max):
        raise StructureRecordError(f"chain {name}: residue numbers outside int32")
    ins = [c if c else NO_INS_CODE for c in (str(c) for c in protein_chain.insertion_code)]
    if any(len(c) != 1 or not c.isascii() for c in ins):
        raise StructureRecordError(f"chain {name}: an insertion code is not one ASCII character")
    ca64 = np.asarray(protein_chain.atom37_positions)[:, 1]
    ca = ca64.astype(np.float32)
    if not np.array_equal(ca.astype(ca64.dtype), ca64, equal_nan=True):
        raise StructureRecordError(f"chain {name}: CA coordinates are not exact in float32")
    return ChainGeometry(name=str(name), res_id=res_id.astype(np.int32), ins_code=np.array(ins, dtype="U1"),
                         ca=np.ascontiguousarray(ca))


def pack(codes: np.ndarray, geometry: ChainGeometry, sequence: str) -> bytes:
    """A chain's shard payload (module docstring) from its target codes, geometry and ESM3 input sequence."""
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    n = len(geometry)
    if codes.ndim != 2 or codes.shape[0] != n or len(sequence) != n:
        raise StructureRecordError(f"chain {geometry.name}: {codes.shape} codes and {len(sequence)} residues for "
                                   f"{n} rows")
    if not sequence.isascii():
        raise StructureRecordError(f"chain {geometry.name}: the sequence is not ASCII")
    has = np.isfinite(geometry.ca).all(axis=1)
    n_ca = int(has.sum())
    row_ca = np.full(n, -1, dtype="<i4")
    row_ca[has] = np.arange(n_ca, dtype="<i4")
    name = geometry.name.encode("utf-8")
    return b"".join((
        _HEADER.pack(MAGIC, VERSION, n, n_ca, len(name)), name, codes.tobytes(), row_ca.tobytes(),
        np.ascontiguousarray(geometry.ca[has], dtype="<f4").tobytes(),
        np.ascontiguousarray(geometry.res_id, dtype="<i4").tobytes(),
        "".join(geometry.ins_code.tolist()).encode("ascii"), sequence.encode("ascii"),
    ))


def unpack(payload, code_bytes: int, where: str = "structure record") -> ChainRecord:
    """The :class:`ChainRecord` of a shard payload (copies; refuses a malformed or empty one)."""
    buf = memoryview(payload).cast("B")
    if len(buf) < _HEADER.size:
        raise StructureRecordError(f"{where}: empty or truncated structure record ({len(buf)} bytes)")
    magic, version, n, n_ca, name_len = _HEADER.unpack_from(buf, 0)
    if magic != MAGIC or version != VERSION:
        raise StructureRecordError(f"{where}: not a version-{VERSION} structure record")
    sizes = (name_len, n * code_bytes, 4 * n, 12 * n_ca, 4 * n, n, n)
    if len(buf) != _HEADER.size + sum(sizes):
        raise StructureRecordError(f"{where}: {len(buf)} bytes, expected {_HEADER.size + sum(sizes)}")
    parts, at = [], _HEADER.size
    for size in sizes:
        parts.append(bytes(buf[at:at + size]))
        at += size
    name, codes, row_ca, ca, res_id, ins, seq = parts
    record = ChainRecord(
        name=name.decode("utf-8"), codes=np.frombuffer(codes, np.uint8).reshape(n, code_bytes),
        row_ca=np.frombuffer(row_ca, "<i4").astype(np.int32), ca=np.frombuffer(ca, "<f4").astype(np.float32)
        .reshape(n_ca, 3), res_id=np.frombuffer(res_id, "<i4").astype(np.int32), ins_code=ins.decode("ascii"),
        sequence=seq.decode("ascii"))
    check_record(record, where)
    return record


def check_record(record: ChainRecord, where: str) -> None:
    """Refuse a record that is not internally consistent: at least one row; codes, ``res_id``, ``ins_code`` and
    ``sequence`` of ``L`` rows; ``row_ca`` is ``-1`` or the next CA index, row by row, ending at ``n_ca``; finite
    coordinates."""
    n, n_ca = record.n_rows, record.n_ca
    if n == 0:
        raise StructureRecordError(f"{where}: no residues")
    if record.codes.shape[0] != n or len(record.sequence) != n or len(record.ins_code) != n \
            or len(record.res_id) != n:
        raise StructureRecordError(f"{where}: inconsistent lengths")
    has = record.row_ca >= 0
    if int(has.sum()) != n_ca or not np.array_equal(record.row_ca[has], np.arange(n_ca)) \
            or bool((record.row_ca[~has] != -1).any()):
        raise StructureRecordError(f"{where}: the row -> CA map is not a residue-ordered map onto {n_ca} CA atoms")
    if record.ca.shape != (n_ca, 3) or not np.isfinite(record.ca).all():
        raise StructureRecordError(f"{where}: CA coordinates are not {n_ca} finite triples")


#: The columns of a structure code table beside the codes (fm-embedding from-structures chain --output-codes-folder).
CHAIN, RES_ID, INS_CODE, CA = "chain", "res_id", "ins_code", "ca"


def code_table(record: Optional[ChainRecord], code_bytes: int, include_ca: bool) -> dict:
    """The structure code table of a chain, row by row (row ``i`` = residue ``i`` of the ESM3 input): ``codes``
    ``uint8 [L, code_bytes]``, ``chain`` (``L`` strings, the chain's name), ``res_id`` ``int32 [L]``, ``ins_code``
    (``L`` strings, ``""`` = none) and, with ``include_ca``, ``ca`` ``float32 [L, 3]`` (NaN for a residue without a CA
    atom). ``record`` ``None`` (a chain the pass could not record) gives an empty table."""
    if record is None:
        table = {"codes": np.zeros((0, code_bytes), np.uint8), CHAIN: [], RES_ID: np.zeros(0, np.int32),
                 INS_CODE: []}
        if include_ca:
            table[CA] = np.zeros((0, 3), np.float32)
        return table
    table = {"codes": np.array(record.codes, dtype=np.uint8), CHAIN: [record.name] * record.n_rows,
             RES_ID: np.array(record.res_id, dtype=np.int32),
             INS_CODE: ["" if c == NO_INS_CODE else c for c in record.ins_code]}
    if include_ca:
        ca = np.full((record.n_rows, 3), np.nan, dtype=np.float32)
        has = record.row_ca >= 0
        ca[has] = record.ca[record.row_ca[has]]
        table[CA] = ca
    return table
