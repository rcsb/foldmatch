"""Per-chain structure records: what the structural Stage 2 needs of a chain, and their byte layout in a build's shards.

A chain's ESM3 pass with coordinates gives ``L + 2`` rows; rows ``1..L`` are its residues in the order of the
:class:`~esm.utils.structure.protein_chain.ProteinChain` FoldMatch builds from the chain's AtomArray
(:func:`foldmatch.utils.esm.chain_parser.parse_chain`: one residue per biotite residue of the filtered chain with an
atom of finite coordinates, CA or not). A record keeps, per chain:

* ``codes``: the structure-code system's target codes of rows ``1..L``, ``uint8 [L, code_bytes]``;
* ``row_ca``: for every row, the index of its residue among the residues WITH a CA atom, ``-1`` for a residue without
  one, ``int32 [L]``. Built by residue key (residue number, insertion code), never by position: every row carries the
  key its residue has in the structure, as the parse read it (:func:`chain_geometry`);
* ``ca``: the CA coordinates of the residues with one, as ESM3 reads them (the parse's, on the 0.001 Å grid),
  ``float32 [n_ca, 3]``;
* ``res_id``: every row's residue number (``label_seq_id`` for mmCIF and BinaryCIF input, the author residue number
  for PDB input), ``int32 [L]``, and ``ins_code``: every row's insertion code, one character each (``" "`` = none);
* ``sequence``: the one-letter sequence of the ``L`` rows (ESM3's input sequence);
* ``name``: the chain's name in its structure (FoldMatch's chain id, ``label_asym_id`` for mmCIF).

Shard payload (``structure_record`` column, :mod:`foldmatch.search.residue_shards`), little-endian:
``"FMSR" | u32 version (1) | u32 L | u32 n_ca | u32 name bytes`` then ``name`` (UTF-8), ``codes``, ``row_ca``,
``ca``, ``res_id``, ``ins_code`` (``L`` ASCII bytes), ``sequence`` (``L`` ASCII bytes). An empty payload marks a
chain the pass could not record (the pass never raises; the store refuses it after the pass).

Assembly entries (``assembly_structure_record`` column): one payload per entry holding every protein chain of the
assembly (:func:`assembly_chains`: all of them, whatever ``min_res_n``, which only selects the chains of the entry's
embedding; in a pass with ``max_res_n``, up to the last chain of that embedding), in entry order, little-endian:
``"FMSA" | u32 version (1) | u32 n_chains (>= 1) | u32 vector_dim (>= 1)``, then per chain
``u32 copy | u32 entity bytes | u32 entity_seq_id bytes | u32 record bytes`` followed by ``entity`` (UTF-8),
``entity_seq_id`` (ASCII), the chain's ``seq_sha1`` (20 bytes), its chain vector (``vector_dim`` ``<f4``) and its
``FMSR`` v1 record (:func:`pack`). An empty payload marks an entry the pass could not record.

numpy only (no torch, no biotite at import).
"""
from __future__ import annotations

import dataclasses
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:  # imported lazily where used: numpy only at import
    from esm.sdk.api import ESMProtein

    from foldmatch.utils.structure_parser import EntityInfo

MAGIC = b"FMSR"
VERSION = 1
_HEADER = struct.Struct("<4sIIII")
NO_INS_CODE = " "
ASSEMBLY_MAGIC = b"FMSA"
ASSEMBLY_VERSION = 1
_ASSEMBLY_HEADER = struct.Struct("<4sIII")
_ASSEMBLY_CHAIN = struct.Struct("<IIII")
_SHA1_BYTES = 20
_U32_MAX = 2 ** 32 - 1
#: The largest residue-number span (max - min) of a chain with a structure record: the structural Stage 2 maps residue
#: numbers through a table of max - min + 1 entries per chain (structural.mapper._pos2idx)
MAX_RESIDUE_SPAN = 1_000_000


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


@dataclass
class AssemblyChainInfo:
    """What an assembly entry records of one of its protein chains beside its ESM3 input (:func:`assembly_chains`).
    Not frozen, as :class:`ChainGeometry`: Lightning's batch transfer rebuilds the dataclasses of a batch.

    * ``geometry``: the chain's :class:`ChainGeometry`; its ``name`` is the chain id (``label_asym_id`` for mmCIF and
      BinaryCIF input, the author chain id for PDB input);
    * ``copy``: the chain's copy in the assembly (biotite's ``sym_id``; 0 without one, as in a whole-file read);
    * ``entity``, ``entity_seq_id``: :meth:`foldmatch.utils.structure_parser.EntityInfo.chain_entity` (orbit grouping;
      which chains hold the same molecule);
    * ``embedded``: ``n_res >= min_res_n``: the chain is one of those whose rows make the entry's embedding;
    * ``n_res``: the chain's polymer amino-acid residues, counted as ``min_res_n`` counts them
      (:func:`foldmatch.utils.structure_parser.protein_chains_with_sizes`)."""
    geometry: ChainGeometry
    copy: int
    entity: str
    entity_seq_id: str
    embedded: bool
    n_res: int


def assembly_chains(structure, entities: "EntityInfo", min_res_n: int, max_res_n: int = 0
                    ) -> List[Tuple["ESMProtein", AssemblyChainInfo]]:
    """Every protein chain of an assembly's structure (an AtomArray of get_structure_from_src, the whole file or one
    assembly), in ``protein_chains_with_sizes(structure, 0)`` order, each with its ESM3 input and its
    :class:`AssemblyChainInfo`: the one enumeration of the chains of an assembly entry, for its build and its query.
    ``entities`` is the EntityInfo read with the structure (get_structure_from_src(..., entities=True)). ``structure``
    may also be the entry's ProteinChains (get_protein_chains_from_src with ``min_res_n`` 0), whose copies are then
    made one at a time.

    With ``max_res_n`` > 0, the chains stop after the ``embedded`` one whose ESM3 rows (its residues, BOS and EOS) take
    those of the embedded chains over it, where a plain pass with that ``max_res_n`` stops
    (:class:`foldmatch.dataset.esm_assembly_from_structure.EsmAssemblyFromStructure`), so the embedded chains are that
    pass's. The chains under ``min_res_n`` that come before it are kept and never counted; nothing is made after it.

    Per chain: :func:`~foldmatch.utils.esm.chain_parser.parse_chain` (the ProteinChain and the ESMProtein), then
    :func:`chain_geometry`; entity and entity_seq_id from ``entities.chain_entity(chain id, sequence)``. The chains
    with ``embedded`` are, in order, protein_chain_iter(structure, min_res_n)'s. A chain whose ESM3 input or geometry
    cannot be made (the parse refuses it, or its geometry is refused) is refused: :class:`StructureRecordError` naming
    the chain (``name`` or ``name:copy``), the cause chained; a MemoryError propagates unchanged."""
    from foldmatch.utils.esm import chain_parser
    from foldmatch.utils.structure_parser import ProteinChains, protein_chains_with_sizes

    chains = structure if isinstance(structure, ProteinChains) else protein_chains_with_sizes(structure, 0)
    out = []
    rows = 0
    for atom_ch, n_res in chains:
        name = str(atom_ch.chain_id[0])
        copy = int(atom_ch.sym_id[0]) if "sym_id" in atom_ch.get_annotation_categories() else 0
        label = name if copy == 0 else f"{name}:{copy}"
        try:
            protein_chain, protein = chain_parser.parse_chain(atom_ch, label)
            geometry = chain_geometry(protein_chain, name)
        except (StructureRecordError, MemoryError):
            raise
        except Exception as e:
            raise StructureRecordError(f"chain {label}: its ESM3 input could not be made: {type(e).__name__}: {e}"
                                       ) from e
        entity, eid = entities.chain_entity(name, protein_chain.sequence)
        out.append((protein, AssemblyChainInfo(geometry=geometry, copy=copy, entity=entity, entity_seq_id=eid,
                                               embedded=n_res >= min_res_n, n_res=int(n_res))))
        if n_res >= min_res_n:
            rows += len(protein) + 2
            if 0 < max_res_n < rows:
                break
    return out


def chain_geometry(protein_chain, name: str) -> ChainGeometry:
    """The geometry of a chain, from the ProteinChain of its ESM3 input
    (:func:`~foldmatch.utils.esm.chain_parser.parse_chain`): row by row, the residue's key in the structure
    (``residue_index``: its true residue number; ``insertion_code``) and its CA (atom37 slot 1, NaN without one). Rows
    are mapped to residues by these keys, never by position.

    Refused (:class:`StructureRecordError`, naming the chain): residue numbers outside int32, or spanning more than
    ``MAX_RESIDUE_SPAN`` (the structural Stage 2 allocates a table of max - min + 1 entries per chain); an insertion
    code that is not one ASCII character."""
    res_id = np.asarray(protein_chain.residue_index)
    if res_id.size and (res_id.min() < np.iinfo(np.int32).min or res_id.max() > np.iinfo(np.int32).max):
        raise StructureRecordError(f"chain {name}: residue numbers outside int32")
    if res_id.size and int(res_id.max()) - int(res_id.min()) > MAX_RESIDUE_SPAN:
        raise StructureRecordError(f"chain {name}: residue numbers from {int(res_id.min())} to {int(res_id.max())} "
                                   f"span more than {MAX_RESIDUE_SPAN:,}")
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


def pack_assembly(chains: Sequence[Tuple[bytes, AssemblyChainInfo, np.ndarray, bytes]]) -> bytes:
    """An assembly entry's shard payload (module docstring) from its chains in entry order, each
    ``(FMSR record, info, chain vector, seq_sha1)``: the chain's :func:`pack` payload, its
    :class:`AssemblyChainInfo`, its chain vector (float32 ``[d]``, the same ``d`` for every chain) and the SHA-1 of
    its sequence (20 bytes). Refuses (:class:`StructureRecordError`) what :func:`unpack_assembly` would refuse."""
    if not chains:
        raise StructureRecordError("an assembly structure record holds at least one chain")
    dims, parts, keys = set(), [], set()
    for record, info, vector, digest in chains:
        label = info.geometry.name if info.copy == 0 else f"{info.geometry.name}:{info.copy}"
        vector = np.asarray(vector)
        if vector.dtype != np.float32 or vector.ndim != 1 or vector.size == 0:
            raise StructureRecordError(f"chain {label}: the chain vector is not a non-empty float32 [d] array "
                                       f"({vector.dtype} {vector.shape})")
        if not np.isfinite(vector).all():
            raise StructureRecordError(f"chain {label}: the chain vector is not finite")
        dims.add(vector.size)
        digest = bytes(digest)
        if len(digest) != _SHA1_BYTES:
            raise StructureRecordError(f"chain {label}: seq_sha1 must be {_SHA1_BYTES} bytes")
        if not 0 <= int(info.copy) <= _U32_MAX:
            raise StructureRecordError(f"chain {label}: copy {info.copy} is not a u32")
        entity, eid = info.entity.encode("utf-8"), info.entity_seq_id.encode("utf-8")
        if not entity or not eid or not info.entity_seq_id.isascii():
            raise StructureRecordError(f"chain {label}: an empty entity, or an entity_seq_id that is empty or not "
                                       f"ASCII")
        key = (info.geometry.name, int(info.copy))
        if key in keys:
            raise StructureRecordError(f"chain {label} twice in one assembly entry")
        keys.add(key)
        record = bytes(record)
        parts.append(b"".join((_ASSEMBLY_CHAIN.pack(int(info.copy), len(entity), len(eid), len(record)), entity, eid,
                               digest, np.ascontiguousarray(vector, dtype="<f4").tobytes(), record)))
    if len(dims) != 1:
        raise StructureRecordError(f"chain vectors of different dimensions in one assembly entry: {sorted(dims)}")
    return _ASSEMBLY_HEADER.pack(ASSEMBLY_MAGIC, ASSEMBLY_VERSION, len(parts), dims.pop()) + b"".join(parts)


def unpack_assembly(payload, code_bytes: int, where: str = "assembly structure record"
                    ) -> Tuple[Tuple[ChainRecord, bytes], ...]:
    """The chains of an assembly entry's shard payload, in entry order: ``(ChainRecord, seq_sha1)`` each, the record
    with ``copy``, ``entity``, ``entity_seq_id`` and ``vector`` (a float32 copy) set. Refuses
    (:class:`StructureRecordError`, naming ``where``) a wrong magic or version, no chain, a zero vector dimension, a
    size that is not exactly the layout's, a chain record :func:`unpack` refuses, an empty entity or entity_seq_id, a
    non-finite vector and a chain ``(name, copy)`` given twice."""
    buf = memoryview(payload).cast("B")
    if len(buf) < _ASSEMBLY_HEADER.size:
        raise StructureRecordError(f"{where}: empty or truncated assembly structure record ({len(buf)} bytes)")
    magic, version, n_chains, dim = _ASSEMBLY_HEADER.unpack_from(buf, 0)
    if magic != ASSEMBLY_MAGIC or version != ASSEMBLY_VERSION:
        raise StructureRecordError(f"{where}: not a version-{ASSEMBLY_VERSION} assembly structure record")
    if n_chains == 0 or dim == 0:
        raise StructureRecordError(f"{where}: {n_chains} chains of vector dimension {dim}")
    at, out, keys = _ASSEMBLY_HEADER.size, [], set()
    for k in range(n_chains):
        if len(buf) < at + _ASSEMBLY_CHAIN.size:
            raise StructureRecordError(f"{where}: truncated at chain {k} ({len(buf)} bytes)")
        copy, n_entity, n_eid, n_record = _ASSEMBLY_CHAIN.unpack_from(buf, at)
        at += _ASSEMBLY_CHAIN.size
        sizes = (n_entity, n_eid, _SHA1_BYTES, 4 * dim, n_record)
        if len(buf) < at + sum(sizes):
            raise StructureRecordError(f"{where}: truncated at chain {k} ({len(buf)} bytes)")
        parts = []
        for size in sizes:
            parts.append(bytes(buf[at:at + size]))
            at += size
        entity, eid, digest, vector, record = parts
        try:
            entity, eid = entity.decode("utf-8"), eid.decode("ascii")
        except UnicodeDecodeError as e:
            raise StructureRecordError(f"{where}: chain {k}: entity or entity_seq_id not decodable: {e}") from e
        if not entity or not eid:
            raise StructureRecordError(f"{where}: chain {k}: an empty entity or entity_seq_id")
        vector = np.frombuffer(vector, "<f4").astype(np.float32)
        if not np.isfinite(vector).all():
            raise StructureRecordError(f"{where}: chain {k}: the chain vector is not finite")
        chain = unpack(record, code_bytes, where=f"{where}: chain {k}")
        if (chain.name, copy) in keys:
            raise StructureRecordError(f"{where}: chain {chain.name if copy == 0 else f'{chain.name}:{copy}'} "
                                       f"twice")
        keys.add((chain.name, copy))
        out.append((dataclasses.replace(chain, copy=int(copy), entity=entity, entity_seq_id=eid, vector=vector),
                    digest))
    if at != len(buf):
        raise StructureRecordError(f"{where}: {len(buf)} bytes, expected {at}")
    return tuple(out)


#: The columns of a structure code table beside the codes (fm-embedding from-structures chain|assembly
#: --output-codes-folder); COPY in assembly tables only.
CHAIN, COPY, RES_ID, INS_CODE, CA = "chain", "copy", "res_id", "ins_code", "ca"


def code_table(record: Optional[ChainRecord], code_bytes: int, include_ca: bool, *, copy: bool = False) -> dict:
    """The structure code table of a chain, row by row (row ``i`` = residue ``i`` of the ESM3 input): ``codes``
    ``uint8 [L, code_bytes]``, ``chain`` (``L`` strings, the chain's name), with ``copy`` the chain's copy ``int32
    [L]`` (assembly tables), ``res_id`` ``int32 [L]``, ``ins_code`` (``L`` strings, ``""`` = none) and, with
    ``include_ca``, ``ca`` ``float32 [L, 3]`` (NaN for a residue without a CA atom). ``record`` ``None`` (a chain the
    pass could not record) gives an empty table."""
    if record is None:
        table = {"codes": np.zeros((0, code_bytes), np.uint8), CHAIN: []}
        if copy:
            table[COPY] = np.zeros(0, np.int32)
        table.update({RES_ID: np.zeros(0, np.int32), INS_CODE: []})
        if include_ca:
            table[CA] = np.zeros((0, 3), np.float32)
        return table
    table = {"codes": np.array(record.codes, dtype=np.uint8), CHAIN: [record.name] * record.n_rows}
    if copy:
        table[COPY] = np.full(record.n_rows, record.copy, dtype=np.int32)
    table.update({RES_ID: np.array(record.res_id, dtype=np.int32),
                  INS_CODE: ["" if c == NO_INS_CODE else c for c in record.ins_code]})
    if include_ca:
        ca = np.full((record.n_rows, 3), np.nan, dtype=np.float32)
        has = record.row_ca >= 0
        ca[has] = record.ca[record.row_ca[has]]
        table[CA] = ca
    return table


def assembly_code_table(records: Optional[Sequence[ChainRecord]], code_bytes: int, include_ca: bool) -> dict:
    """The structure code table of an assembly entry: its chains' :func:`code_table` (with ``copy``) concatenated in
    entry order (every protein chain of the assembly, or those up to the pass's ``max_res_n``). ``records``
    ``None`` (an entry the pass could not record) gives an empty table."""
    tables = [code_table(record, code_bytes, include_ca, copy=True) for record in (records or ())]
    if not tables:
        return code_table(None, code_bytes, include_ca, copy=True)
    out = {}
    for key in tables[0]:
        if key in (CHAIN, INS_CODE):
            out[key] = [value for table in tables for value in table[key]]
        else:
            out[key] = np.concatenate([table[key] for table in tables])
    return out
