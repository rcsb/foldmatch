"""Parquet embedding shards with a residue column: the schema contract between the ESM3 pass and its readers.

A pass with a residue output (plan P5) writes, next to each chain embedding, one per-residue payload and the SHA-1
of the sequence it was computed from:

* builds, ``residue_codes``: the S4 target codes, ``uint8[L, 8]`` as ``L * 8`` bytes;
* queries, ``query_encoding``: the S5 query encodings, ``float16[L, 64]`` little-endian as ``L * 128`` bytes;
* structure databases with a structure store, ``structure_record`` (one chain per row) or
  ``assembly_structure_record`` (one assembly entry per row, every protein chain of it, up to the pass's ``max_res_n``;
  ``seq_sha1`` is then the SHA-1 of its chains' ``seq_sha1`` concatenated in entry order): :mod:`foldmatch.structural.records`.

Columns ``id: string | embedding: list<float32> | <residue_output>: large_binary | seq_sha1: fixed_size_binary(20)``.
``large_binary`` has 64-bit offsets, so a row group may hold more than 2 GiB of payloads. ``seq_sha1`` is
``sha1(normalize_sequence(sequence))`` (S15). A row whose payload could not be computed (the ESM3 rows did not match
the sequence length) has an empty payload; the readers pass it on as length 0 and the code-store validation refuses
it after the pass (the ESM3 pass itself never raises, P5.1).

Schema metadata, fixed when the writer is constructed:

* ``foldmatch.residue_output``: ``residue_codes`` or ``query_encoding``;
* ``foldmatch.system``: the scoring system's name;
* ``foldmatch.encoding_digest``: :meth:`EsmCodesSystem.encoding_digest`, the fields the target codes depend on;
* ``foldmatch.system_digest``: :meth:`EsmCodesSystem.digest`. The query encodings also depend on the query encoder,
  which only the full digest covers;
* ``foldmatch.pass``: how the pass computed the payloads (:func:`pass_record`, JSON): its ``min_res_n``, the device
  type and precision ESM3 ran on, the number of ranks, the ESM3 revision and the software versions. The writer
  completes it at the start of the pass, once the device is known, before any row is written. The code store's
  manifest takes its ``build`` block from it, also when the store is rebuilt from the shards later.

The readers (:func:`check_shards`, :func:`iter_residue_codes`, ``foldmatch.search.query_encodings``) read every
shard's footer before any data and refuse shards without the column, mixed shards (different kinds, systems or
digests) and stale shards (another system's encoding): residue codes need the system's ``encoding_digest`` (a system
that differs only in its statistics may reuse them), query encodings its ``digest`` too.

A plain pass (no residue output) keeps the legacy columns ``id | embedding``; its only metadata records the aggregator
(:mod:`foldmatch.aggregator_identity`, since 0.16.0).

A run's shards are ``emb_<run id>-<rank>.parquet`` (:func:`run_shard_files`, :func:`shard_run_ids`; also imported
from ``foldmatch.search.embedding_computer``).

``fm-embedding from-sequences residue|chain --output-codes-folder`` writes the same residue codes to Parquet files of
another kind, which are not shards (:func:`code_table_schema`): one ``uint8 [L, 8]`` table per sequence, columns
``id: string | residue_codes: list<fixed_size_list<uint8, 8>> | seq_sha1: fixed_size_binary(20)``, with the metadata
of a shard but ``foldmatch.residue_output`` = ``residue_code_table`` (:data:`RESIDUE_CODE_TABLE`), so every shard
reader refuses such a file (it holds neither ``residue_codes`` nor ``query_encoding``).

pyarrow and numpy only: no torch, so Stage-2 code (and ``foldmatch.search.split_run``) can import it.
"""
from __future__ import annotations

import glob
import json
import logging
import platform
import re
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from foldmatch import aggregator_identity
from foldmatch.utils.dist import is_run_id

RESIDUE_CODES = "residue_codes"
QUERY_ENCODING = "query_encoding"
#: Builds of structure databases with a structure store (``build structures --structure-store``): one structure
#: record per chain (:mod:`foldmatch.structural.records`: the structure-code system's target codes, the row -> CA map,
#: the CA coordinates and residue ids), from ESM3 rows computed WITH coordinates. Structure input only.
STRUCTURE_RECORD = "structure_record"
#: Builds of assembly structure databases with a structure store (``build structures --granularity assembly
#: --structure-store``): one payload per assembly entry holding every protein chain of the assembly,
#: up to the pass's ``max_res_n`` (:func:`foldmatch.structural.records.pack_assembly`: per chain its copy, entity, entity_seq_id,
#: seq_sha1, chain vector and ``structure_record``). The row's ``id`` is the entry id, its ``embedding`` the entry's embedding and its
#: ``seq_sha1`` the SHA-1 of the chains' ``seq_sha1`` concatenated in entry order. Structure input only.
ASSEMBLY_STRUCTURE_RECORD = "assembly_structure_record"
#: The structure-record kinds, chain and assembly: payloads of no fixed size per residue.
STRUCTURE_RECORDS = (STRUCTURE_RECORD, ASSEMBLY_STRUCTURE_RECORD)
#: The esm-codes payloads of a sequence pass.
RESIDUE_OUTPUTS = (RESIDUE_CODES, QUERY_ENCODING)
#: Every payload kind a shard may hold.
SHARD_OUTPUTS = RESIDUE_OUTPUTS + STRUCTURE_RECORDS
#: The kind (``foldmatch.residue_output``) of fm-embedding's residue-code Parquet files: one ``[L, 8]`` table per
#: sequence, not a payload column beside an embedding. Not a residue output of a shard: the shard readers refuse it.
RESIDUE_CODE_TABLE = "residue_code_table"

ID = "id"
EMBEDDING = "embedding"
SEQ_SHA1 = "seq_sha1"
SEQ_SHA1_BYTES = 20

META_RESIDUE_OUTPUT = b"foldmatch.residue_output"
META_SYSTEM = b"foldmatch.system"
META_ENCODING_DIGEST = b"foldmatch.encoding_digest"
META_SYSTEM_DIGEST = b"foldmatch.system_digest"
META_KEYS = (META_RESIDUE_OUTPUT, META_SYSTEM, META_ENCODING_DIGEST, META_SYSTEM_DIGEST)
META_PASS = b"foldmatch.pass"

#: The fields of a ``foldmatch.pass`` record (:func:`pass_record`).
PASS_KEYS = ("min_res_n", "accelerator", "world_size", "esm_precision", "encoder_precision", "esm_revision",
             "foldmatch_version", "torch", "esm", "platform")
#: The residue-code encoders always run in fp32, without TF32 or autocast (method spec S3).
ENCODER_PRECISION = "fp32-no-tf32"

logger = logging.getLogger(__name__)

#: The legacy shard columns (``id | embedding``), unchanged for plain passes (whose metadata records the aggregator).
BASE_FIELDS = ((ID, pa.string()), (EMBEDDING, pa.list_(pa.float32())))
PAYLOAD_TYPE = pa.large_binary()
SEQ_SHA1_TYPE = pa.binary(SEQ_SHA1_BYTES)

#: Payload byte order: little-endian, the native order of every supported platform.
QUERY_ENCODING_DTYPE = np.dtype("<f2")


class ResidueShardError(ValueError):
    """Embedding shards that cannot feed this residue channel: no residue column, mixed or stale shards, or a
    malformed payload."""


def check_residue_output(value) -> Optional[str]:
    """``None``, ``"residue_codes"``, ``"query_encoding"``, ``"structure_record"`` or ``"assembly_structure_record"``;
    anything else raises ``ValueError``."""
    if value is None:
        return None
    value = getattr(value, "value", value)
    if value not in SHARD_OUTPUTS:
        raise ValueError(f"unknown residue output {value!r}; expected None or one of {list(SHARD_OUTPUTS)}")
    return value


def residue_width(residue_output: str, system) -> int:
    """Payload values per residue: the code bytes (8) or the query encoding's dimensions (64; both encoders map
    to ``code_bits`` outputs)."""
    _refuse_structure_record(residue_output)
    return system.code_bytes if check_residue_output(residue_output) == RESIDUE_CODES else system.code_bits


def payload_row_bytes(residue_output: str, system) -> int:
    """Payload bytes per residue: 8 for residue codes, 128 for query encodings (64 x float16)."""
    _refuse_structure_record(residue_output)
    if check_residue_output(residue_output) == RESIDUE_CODES:
        return system.code_bytes
    if np.dtype(system.query_dtype) != np.dtype(np.float16):
        raise ResidueShardError(f"{system.name}: query_dtype {system.query_dtype!r} is not implemented (float16)")
    return system.code_bits * QUERY_ENCODING_DTYPE.itemsize


def _refuse_structure_record(residue_output) -> None:
    residue_output = check_residue_output(residue_output)
    if residue_output in STRUCTURE_RECORDS:
        raise ValueError(f"{residue_output} payloads have no fixed size per residue")


def shard_metadata(residue_output: str, system) -> dict:
    return _system_metadata(check_residue_output(residue_output), system)


def _system_metadata(kind: str, system) -> dict:
    return {
        META_RESIDUE_OUTPUT: kind.encode("ascii"),
        META_SYSTEM: system.name.encode("ascii"),
        META_ENCODING_DIGEST: system.encoding_digest().encode("ascii"),
        META_SYSTEM_DIGEST: system.digest().encode("ascii"),
    }


def esm_precision(device_type: Optional[str]) -> Optional[str]:
    """How ESM3 computes on ``device_type``: ``"bf16-autocast"`` on CUDA (esm runs ``ESM3.logits`` under bf16 autocast
    there, and only there, in 3.2.3 as in 3.5.1), ``"fp32"`` elsewhere (CPU, Apple MPS); ``None`` for an unknown
    device."""
    if device_type is None:
        return None
    return "bf16-autocast" if device_type == "cuda" else "fp32"


def _dist_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def pass_record(*, min_res_n: Optional[int] = None, esm_revision: Optional[str] = None,
                accelerator: Optional[str] = None, world_size: Optional[int] = None,
                max_res_n: Optional[int] = None) -> Dict[str, Any]:
    """The ``foldmatch.pass`` record of a residue pass (``PASS_KEYS``): ``min_res_n``, ``accelerator`` (the device
    type the module ran on: ``cpu``, ``cuda``, ``mps``), ``world_size`` (the pass's ranks), the ESM3 and encoder
    precision, the ESM3 revision, and the versions of FoldMatch, torch and esm and the platform of this process.
    ``None`` where unknown. ``max_res_n``, the limit of an assembly pass that stops adding chains, is a key of the
    record only when it is given."""
    from foldmatch import __version__
    return {
        "min_res_n": min_res_n,
        "accelerator": accelerator,
        "world_size": world_size,
        "esm_precision": esm_precision(accelerator),
        "encoder_precision": ENCODER_PRECISION,
        "esm_revision": esm_revision,
        "foldmatch_version": __version__,
        "torch": _dist_version("torch"),
        "esm": _dist_version("esm"),
        "platform": f"{platform.system()}-{platform.machine()}",
        **({} if max_res_n is None else {"max_res_n": max_res_n}),
    }


def pass_metadata(record: Dict[str, Any]) -> dict:
    """The schema metadata entry that holds a :func:`pass_record` (compact, sorted JSON)."""
    return {META_PASS: json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")}


def shard_schema(residue_output: Optional[str] = None, system=None, record: Optional[Dict[str, Any]] = None
                 ) -> pa.Schema:
    """The shard schema: the legacy columns ``id | embedding`` without a residue output, else with the residue
    column, ``seq_sha1`` and the metadata of ``system`` (required then) and of the pass ``record``
    (:func:`pass_record`; one with every field unknown by default). Every shard's metadata records the aggregator of
    its embeddings (:data:`~foldmatch.aggregator_identity.META_AGGREGATOR`, this FoldMatch's)."""
    residue_output = check_residue_output(residue_output)
    if residue_output is None:
        if record is not None:
            raise ValueError("a pass record is only kept in a shard with a residue output")
        return pa.schema(list(BASE_FIELDS), metadata=aggregator_identity.parquet_metadata())
    if system is None:
        raise ValueError(f"a {residue_output} shard schema needs the scoring system")
    metadata = shard_metadata(residue_output, system)
    metadata.update(aggregator_identity.parquet_metadata())
    metadata.update(pass_metadata(pass_record() if record is None else record))
    return pa.schema(list(BASE_FIELDS) + [(residue_output, PAYLOAD_TYPE), (SEQ_SHA1, SEQ_SHA1_TYPE)],
                     metadata=metadata)


def code_table_type(system) -> pa.DataType:
    """The ``residue_codes`` column of a residue-code file: one list of ``code_bytes`` (8) values per residue."""
    return pa.list_(pa.list_(pa.uint8(), system.code_bytes))


def code_table_schema(system, record: Optional[Dict[str, Any]] = None) -> pa.Schema:
    """The schema of fm-embedding's residue-code Parquet files (``--output-codes-folder``): ``id | residue_codes |
    seq_sha1``, ``residue_codes`` a ``uint8 [L, 8]`` table per sequence (:func:`code_table_type`), with the metadata of
    a shard of ``system`` (its name and digests) and the pass ``record`` (:func:`pass_record`), but the kind
    :data:`RESIDUE_CODE_TABLE`, which no shard reader takes."""
    if system is None:
        raise ValueError("a residue-code table schema needs the scoring system")
    metadata = _system_metadata(RESIDUE_CODE_TABLE, system)
    metadata.update(pass_metadata(pass_record() if record is None else record))
    return pa.schema([(ID, pa.string()), (RESIDUE_CODES, code_table_type(system)), (SEQ_SHA1, SEQ_SHA1_TYPE)],
                     metadata=metadata)


def structure_code_table_schema(system, record: Optional[Dict[str, Any]] = None, *, include_ca: bool = False,
                                copy: bool = False) -> pa.Schema:
    """The schema of fm-embedding's structure-code Parquet files (``from-structures chain|assembly
    --output-codes-folder``): :func:`code_table_schema`'s ``id | residue_codes | seq_sha1`` (same kind and metadata,
    the structure-code system's) then each row's chain, with ``copy`` (assembly tables) its chain's copy in the
    assembly, its residue number and insertion code, ``chain: list<string> [| copy: list<int32>] | res_id:
    list<int32> | ins_code: list<string>``, and with ``include_ca`` its CA coordinates, ``ca:
    list<fixed_size_list<float32, 3>>`` (NaN for a residue without a CA)."""
    base = code_table_schema(system, record)
    fields = list(base) + [pa.field("chain", pa.list_(pa.string()))]
    if copy:
        fields.append(pa.field("copy", pa.list_(pa.int32())))
    fields += [pa.field("res_id", pa.list_(pa.int32())), pa.field("ins_code", pa.list_(pa.string()))]
    if include_ca:
        fields.append(pa.field("ca", pa.list_(pa.list_(pa.float32(), 3))))
    return pa.schema(fields, metadata=base.metadata)


def _concat_payloads(payloads: Sequence[bytes], total: int):
    """One contiguous buffer holding ``payloads`` back to back (``total`` bytes)."""
    return b"".join(payloads)


def large_binary_array(payloads: Sequence[bytes]) -> pa.LargeBinaryArray:
    """A ``large_binary`` array of ``payloads`` with explicit 64-bit offsets (no 2 GiB limit per chunk)."""
    n = len(payloads)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.fromiter((len(p) for p in payloads), dtype=np.int64, count=n), out=offsets[1:])
    data = _concat_payloads(payloads, int(offsets[-1]))
    return pa.LargeBinaryArray.from_buffers(PAYLOAD_TYPE, n, [None, pa.py_buffer(offsets), pa.py_buffer(data)])


# =====================================================================================================================
# shard files
# =====================================================================================================================
# A run's shards are {folder}/emb_{run id}-{rank}.parquet. Run ids may contain '-' (utils.dist), so the rank is the
# last '-'-separated field.
_SHARD_PREFIX = "emb_"
_ANY_SHARD = re.compile(rf"{_SHARD_PREFIX}(?P<run_id>.+)-\d+\.parquet")


def run_shard_files(folder: Path, run_id: str) -> list[Path]:
    """The shards of run ``run_id`` in ``folder``, in the order rank 0 reads them (sorted by path).

    The glob is narrowed by an exact match, so a run whose id merely starts
    with this one (``abc`` vs ``abc-1``) is never picked up. The id is
    escaped in the glob: run ids hold no glob metacharacters
    (:func:`foldmatch.utils.dist.run_id`), but a name found in a folder may.
    """
    out_name = f"{_SHARD_PREFIX}{run_id}"
    shard_name = re.compile(rf"{re.escape(out_name)}-\d+\.parquet")
    return sorted(
        path for path in Path(folder).glob(f"{glob.escape(out_name)}-*.parquet")
        if shard_name.fullmatch(path.name)
    )


def shard_run_ids(folder: Path) -> list[str]:
    """The run ids of every shard in ``folder``, sorted. Read-only, file names only.

    Only well-formed run ids (:func:`foldmatch.utils.dist.is_run_id`) count:
    a file such as ``emb_copy[1]-0.parquet`` is not a shard of any run.
    """
    names = (path.name for path in Path(folder).glob(f"{_SHARD_PREFIX}*.parquet"))
    return sorted({match["run_id"] for match in map(_ANY_SHARD.fullmatch, names)
                   if match and is_run_id(match["run_id"])})


# =====================================================================================================================
# readers
# =====================================================================================================================
@dataclass(frozen=True)
class ShardInfo:
    """What a shard's footer says (read with ``pq.read_schema``: no data). ``pass_record`` is its parsed
    ``foldmatch.pass`` metadata (:func:`pass_record`), ``None`` if it has none; it describes the pass, so it is not
    part of :attr:`key` (the ranks of one run may be told apart by it in principle; :func:`shards_pass_record`)."""
    path: Path
    residue_output: Optional[str]
    system: Optional[str]
    encoding_digest: Optional[str]
    system_digest: Optional[str]
    column_types: tuple
    pass_record: Optional[Dict[str, Any]] = field(default=None, compare=False)
    #: The aggregator of the shard's embeddings (None: none recorded, FoldMatch 0.15.0 or earlier).
    aggregator_sha256: Optional[str] = field(default=None, compare=False)

    @property
    def key(self) -> tuple:
        return self.residue_output, self.system, self.encoding_digest, self.system_digest, self.column_types

    def describe(self) -> str:
        if self.residue_output is None:
            return "no residue column (a plain pass)"
        if self.residue_output == RESIDUE_CODE_TABLE:
            return (f"the residue-code tables of 'fm-embedding ... --output-codes-folder' ({self.system}), not an "
                    f"embedding shard")
        return (f"{self.residue_output} of {self.system} (encoding_digest {self.encoding_digest}, system_digest "
                f"{self.system_digest})")


def _type_name(t: pa.DataType) -> str:
    # Parquet names a list's item field "element" where Arrow says "item": compare the value types only.
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        return f"{'large_' if pa.types.is_large_list(t) else ''}list<{_type_name(t.value_type)}>"
    return str(t)


def _column_types(schema: pa.Schema) -> tuple:
    return tuple((f.name, _type_name(f.type)) for f in schema)


def read_shard_info(path) -> ShardInfo:
    """The footer of the shard at ``path``; a file that is not a readable Parquet shard (empty, truncated, missing)
    is a :class:`ResidueShardError` naming it."""
    try:
        schema = pq.read_schema(path)
    except (pa.ArrowException, OSError) as e:
        raise ResidueShardError(f"{path}: not a readable Parquet embedding shard ({e})") from e
    meta = schema.metadata or {}

    def text(key):
        value = meta.get(key)
        return value.decode("utf-8", "replace") if value is not None else None

    record = None
    if META_PASS in meta:
        try:
            record = json.loads(meta[META_PASS].decode("utf-8"))
        except ValueError:
            record = None
        if not isinstance(record, dict):
            raise ResidueShardError(f"{path}: its {META_PASS.decode()} metadata is not a JSON object")
    return ShardInfo(path=Path(path), residue_output=text(META_RESIDUE_OUTPUT), system=text(META_SYSTEM),
                     encoding_digest=text(META_ENCODING_DIGEST), system_digest=text(META_SYSTEM_DIGEST),
                     column_types=_column_types(schema), pass_record=record,
                     aggregator_sha256=aggregator_identity.from_parquet_metadata(meta))


def shards_pass_record(infos: Sequence[ShardInfo]) -> Dict[str, Any]:
    """The pass record of one run's shards (``PASS_KEYS``, every field ``None`` when they hold none): the first
    shard's, which is rank 0's in path order. The ranks of a run share their settings, so a field on which the
    shards disagree, or a shard without a record, is only logged."""
    out: Dict[str, Any] = dict.fromkeys(PASS_KEYS)
    records = [info.pass_record for info in infos if info.pass_record is not None]
    if not records:
        return out
    first = records[0]
    out.update({key: first.get(key) for key in PASS_KEYS})
    differing = sorted({key for record in records[1:] for key in PASS_KEYS if record.get(key) != first.get(key)})
    if differing or len(records) != len(infos):
        logger.warning(f"{len(infos)} shard(s) ({infos[0].path.name}, ...): {len(records)} record their pass"
                       + (f", and they differ in {', '.join(differing)}" if differing else "")
                       + f"; using {infos[0].path.name}'s")
    return out


def check_shard_aggregators(infos: Sequence[ShardInfo]) -> None:
    """Refuse (:class:`~foldmatch.aggregator_identity.AggregatorMismatchError`) unless every shard records this
    FoldMatch's aggregator: shards embedded by FoldMatch 0.15.0 or earlier record none."""
    bad = [info for info in infos if info.aggregator_sha256 != aggregator_identity.current()]
    if bad:
        more = f" (and {len(bad) - 1} more of the {len(infos)} shards)" if len(bad) > 1 else ""
        aggregator_identity.check(bad[0].aggregator_sha256, f"The embedding shard {bad[0].path}{more}",
                                  remedy="embed the sequences again with this FoldMatch")


def check_shards(paths: Iterable, residue_output: str, system) -> List[ShardInfo]:
    """Refuse (:class:`ResidueShardError`) unless every shard in ``paths`` holds ``residue_output`` computed with
    ``system``'s encoding. Reads the footers only, all of them before any data.

    Mixed shards (different kinds, systems, digests or column types between them) are refused naming each group;
    then the common metadata must be ``system``'s: the ``encoding_digest`` for residue codes, and also the
    ``system_digest`` for query encodings. The columns must be exactly :func:`shard_schema`'s.
    """
    residue_output = check_residue_output(residue_output)
    if residue_output is None:
        raise ValueError("check_shards needs a residue output")
    infos = [read_shard_info(p) for p in paths]
    if not infos:
        return infos
    groups: dict = {}
    for info in infos:
        groups.setdefault(info.key, []).append(info)
    if len(groups) > 1:
        shown = "; ".join(f"{len(g)} shard(s) with {g[0].describe()} (e.g. {g[0].path.name})"
                          for g in groups.values())
        raise ResidueShardError(f"mixed embedding shards: {shown}. Shards of one run must come from one pass; remove "
                                "the shards of other runs or use another folder.")
    info = infos[0]
    where = f"{len(infos)} shard(s) ({info.path.name}, ...)"
    if info.residue_output == RESIDUE_CODE_TABLE:
        raise ResidueShardError(f"{where} hold {info.describe()}: a build's {residue_output} are read from the "
                                f"embedding shards of its own pass (emb_<run id>-<rank>.parquet), not from these files")
    if info.residue_output != residue_output:
        raise ResidueShardError(f"{where} hold {info.describe()}, not {residue_output}: they were written by a pass "
                                f"without --residue-codes or for another purpose")
    want_types = _column_types(shard_schema(residue_output, system))
    if info.column_types != want_types:
        raise ResidueShardError(f"{where} have columns {list(info.column_types)}, expected {list(want_types)}")
    stale = []
    if info.encoding_digest != system.encoding_digest():
        stale.append(f"encoding_digest {info.encoding_digest}, {system.name} has {system.encoding_digest()}")
    if residue_output == QUERY_ENCODING and info.system_digest != system.digest():
        stale.append(f"system_digest {info.system_digest}, {system.name} has {system.digest()}")
    if stale:
        raise ResidueShardError(f"stale embedding shards: {where} hold {info.describe()}, which is not the encoding "
                                f"of {system.name} ({'; '.join(stale)}). Rebuild them with this FoldMatch.")
    check_shard_aggregators(infos)
    return infos


class PayloadBatch(NamedTuple):
    """One record batch of a residue shard: ``offsets`` (int64 ``[n + 1]``, in bytes, starting at 0) delimit each
    row's payload in ``data`` (uint8)."""
    ids: List[str]
    offsets: np.ndarray
    data: np.ndarray
    seq_sha1s: List[bytes]


def _payload_buffers(column: pa.Array, where: str):
    if column.null_count:
        raise ResidueShardError(f"{where}: {column.null_count} null payload(s)")
    if not isinstance(column, pa.LargeBinaryArray):
        raise ResidueShardError(f"{where}: payload column is {column.type}, expected large_binary")
    _, offsets_buf, data_buf = column.buffers()
    n = len(column)
    offsets = np.frombuffer(offsets_buf, dtype=np.int64, count=column.offset + n + 1)[column.offset:]
    start, stop = int(offsets[0]), int(offsets[-1])
    data = (np.frombuffer(data_buf, dtype=np.uint8, count=stop)[start:stop] if stop
            else np.empty(0, dtype=np.uint8))
    return offsets - start, data


def iter_payload_batches(path, residue_output: str, batch_size: int = 32768) -> Iterator[PayloadBatch]:
    """Stream one shard's ``id``, payload and ``seq_sha1`` columns (column projection: the embeddings are not
    read). Opens the shard when iteration starts and closes it when the shard is done."""
    residue_output = check_residue_output(residue_output)
    where = f"{Path(path).name}"
    try:
        with pq.ParquetFile(path) as pf:
            for record in pf.iter_batches(batch_size=batch_size, columns=[ID, residue_output, SEQ_SHA1]):
                offsets, data = _payload_buffers(record.column(residue_output), where)
                sha1 = record.column(SEQ_SHA1)
                if sha1.null_count:
                    raise ResidueShardError(f"{where}: {sha1.null_count} null seq_sha1 value(s)")
                yield PayloadBatch(record.column(ID).to_pylist(), offsets, data, sha1.to_pylist())
    except (pa.ArrowException, OSError) as e:
        # A shard damaged after its footer was checked (truncated data pages, a vanished file).
        raise ResidueShardError(f"{path}: the shard could not be read ({e})") from e


class ResidueCodeBatch(NamedTuple):
    """Residue codes of consecutive entries, in shard order, as the code store's ``create()`` takes them: a
    3-tuple ``(ids, codes, seq_sha1s)`` with one uint8 ``[L, 8]`` array per entry in ``codes`` (``[0, 8]`` for an
    empty payload). The arrays are read-only, C-contiguous views of the batch's Arrow buffer, consecutive in it, so
    ``codes[k].tobytes()`` is entry ``k``'s byte layout in the store."""
    ids: List[str]
    codes: List[np.ndarray]
    seq_sha1s: List[bytes]

    @property
    def lengths(self) -> np.ndarray:
        """Residues per entry (int64)."""
        return np.fromiter((len(c) for c in self.codes), dtype=np.int64, count=len(self.codes))


def iter_residue_codes(paths: Sequence, system, load_batch_size: int = 32768) -> Iterator[ResidueCodeBatch]:
    """:func:`check_shards` on every shard (before anything is yielded), then the residue codes one shard at a
    time, in the given order, ``load_batch_size`` entries per batch."""
    paths = [Path(p) for p in paths]
    check_shards(paths, RESIDUE_CODES, system)
    return _residue_code_batches(paths, system.code_bytes, load_batch_size)


def _residue_code_batches(paths, code_bytes: int, load_batch_size: int) -> Iterator[ResidueCodeBatch]:
    for path in paths:
        for batch in iter_payload_batches(path, RESIDUE_CODES, load_batch_size):
            sizes = np.diff(batch.offsets)
            bad = np.flatnonzero(sizes % code_bytes)
            if bad.size:
                raise ResidueShardError(f"{path.name}: {bad.size} residue-code payload(s) are not a multiple of "
                                        f"{code_bytes} bytes (e.g. {batch.ids[int(bad[0])]!r}, "
                                        f"{int(sizes[bad[0]])} bytes)")
            codes = batch.data.reshape(-1, code_bytes)
            bounds = batch.offsets[1:-1] // code_bytes
            yield ResidueCodeBatch(batch.ids, np.split(codes, bounds) if len(batch.ids) else [], batch.seq_sha1s)
