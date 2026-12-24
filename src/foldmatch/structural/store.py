"""Structure store: the structure records of a structure database (``build structures --structure-store``, P11 §4).

Three files sit next to a FAISS database ``P`` = ``{db_folder}/{index_name}``:

* ``P.structures.bin``: per chain, back to back in the order :meth:`StructureStore.create` received them, one block
  ``codes uint8 [L, code_bytes] | row_ca int32 [L] | ca float32 [n_ca, 3] | res_id int32 [L]`` (little-endian),
  padded to a multiple of 8 bytes (:mod:`foldmatch.structural.records` says what each array is).
* ``P.structures.idx``: SQLite, ``chains(entry, ord, name, copy, entity, entity_seq_id, offset, n_rows, n_ca,
  sequence, ins_code, seq_sha1, vector)`` keyed by ``(entry, ord)`` (``WITHOUT ROWID``), ``(entry, name, copy)``
  unique: ``entry`` is the FAISS id, ``ord`` the chain's place in the entry, ``offset`` the block's byte offset in
  the ``.bin``. A chain database (granularity ``chain``) has one chain per entry, ``ord`` 0, ``copy`` 0, and
  ``entity``, ``entity_seq_id`` and ``vector`` NULL. An assembly database (granularity ``assembly``, from
  ``assembly_structure_record`` shards) has every protein chain of each assembly entry, in entry order, whatever the
  build's ``min_res_n`` (which only chooses the chains of the entry's embedding; chains without a CA atom included)
  and, for a build with ``--max-res-n`` (the manifest's ``build.max_res_n``), up to the last chain of that embedding,
  each with its copy, entity, entity_seq_id and chain vector (``vector_dim`` float32, little-endian). A ``meta``
  table holds the build's totals; create() writes it last.
* ``P.structures.json``: the manifest, the commit point, written last by :meth:`StructureStore.validate` once every
  check passed (temporary file, fsync, rename). Without it the store is partial and nothing reads it.

Lifecycle (rank 0, after the ESM3 pass and the FAISS build)::

    store.create(batches, system, build=...)   # P.structures.{bin,idx}.tmp, fsynced
    store.validate(faiss_ids)                  # one entry per FAISS id and nothing else; then the swap, manifest last

A query calls :meth:`StructureStore.check_compatible` (read-only) before ESM3, then reads records with
:meth:`StructureStore.get`. The manifest records the granularity, the structure-code system (its registry entry and
digests), the bundle, the ESM3 pin, the aggregator of the database's embeddings (which also made the chain vectors),
``entries`` (FAISS ids) and ``chains`` (rows), and ``vector_dim`` (None for a chain store); a store of another
system or aggregator is refused, and so is a store of an earlier format (manifest version 1: rebuild it).

No torch: workers can open it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from foldmatch import aggregator_identity
from foldmatch.search.db_path import parse_db_path
from foldmatch.search.residue_code_store import _build_info, _connect_ro, _fsync_dir, _fsync_file, _write_synced
from foldmatch.search.residue_shards import ASSEMBLY_STRUCTURE_RECORD, STRUCTURE_RECORD, check_shards, \
    iter_payload_batches
from foldmatch.search.sequence_store import _INSERT_BATCH, _SQLITE_VAR_CHUNK
from foldmatch.structural import system as _system
from foldmatch.structural.records import ChainRecord, StructureRecordError, unpack, unpack_assembly

logger = logging.getLogger(__name__)

STRUCTURES_BIN_SUFFIX = ".structures.bin"
STRUCTURES_IDX_SUFFIX = ".structures.idx"
STRUCTURES_MANIFEST_SUFFIX = ".structures.json"
STRUCTURES_SUFFIXES = (STRUCTURES_BIN_SUFFIX, STRUCTURES_IDX_SUFFIX, STRUCTURES_MANIFEST_SUFFIX)
STRUCTURE_STORE_GLOB = ".structures.*"
_TMP_SUFFIX = ".tmp"
_SQLITE_SIDECARS = ("-journal", "-wal", "-shm")

MANIFEST_VERSION = 2
MANIFEST_KIND = "foldmatch-structure-store"
IDX_FORMAT = "foldmatch-structure-store-idx/2"
ENTRIES_DIGEST_TAG = b"foldmatch-structure-store-entries/1\n"
GRANULARITY_CHAIN = "chain"
GRANULARITY_ASSEMBLY = "assembly"
GRANULARITIES = (GRANULARITY_CHAIN, GRANULARITY_ASSEMBLY)
#: The shard kind of each granularity's structure records.
RECORD_KINDS = {GRANULARITY_CHAIN: STRUCTURE_RECORD, GRANULARITY_ASSEMBLY: ASSEMBLY_STRUCTURE_RECORD}
_ALIGN = 8
_EXAMPLE_IDS = 10
_PENDING_KEYS = ("store_format", "system_name", "system_digest", "granularity", "build_json", "entries", "chains",
                 "residues", "ca_residues", "bin_bytes", "bin_sha256", "entries_digest", "vector_dim")
_COLUMNS = ("entry", "ord", "name", "copy", "entity", "entity_seq_id", "offset", "n_rows", "n_ca", "sequence",
            "ins_code", "seq_sha1", "vector")


class StructureStoreError(ValueError):
    """A structure store that cannot be built, validated or read."""


class IncompatibleStructureStoreError(StructureStoreError):
    """A complete store that this FoldMatch cannot use: another system, aggregator or format."""


class StructureRecordBatch(NamedTuple):
    """Structure-record payloads of consecutive entries, in shard order (``payloads`` are bytes-like, empty for an
    entry the pass could not record)."""
    ids: List[str]
    payloads: List[memoryview]
    seq_sha1s: List[bytes]


def iter_structure_records(paths: Sequence, system, kind: str = STRUCTURE_RECORD, load_batch_size: int = 4096
                           ) -> Iterator[StructureRecordBatch]:
    """Every shard's footer checked first (``kind``, ``structure_record`` or ``assembly_structure_record``, of
    ``system``'s encoding, this FoldMatch's aggregator; :func:`~foldmatch.search.residue_shards.check_shards`, which
    refuses shards of the other kind), then the records one shard at a time."""
    if kind not in RECORD_KINDS.values():
        raise ValueError(f"unknown structure record kind {kind!r}; expected one of {list(RECORD_KINDS.values())}")
    paths = [Path(p) for p in paths]
    check_shards(paths, kind, system)

    def batches():
        for path in paths:
            for batch in iter_payload_batches(path, kind, load_batch_size):
                data = memoryview(batch.data)
                offsets = batch.offsets.tolist()
                yield StructureRecordBatch(batch.ids, [data[a:b] for a, b in zip(offsets[:-1], offsets[1:])],
                                           batch.seq_sha1s)
    return batches()


def entries_digest(rows: Iterable[Tuple[str, bytes]]) -> str:
    """sha256 over the tag and, per chain in ``(entry, ord)`` order, the uint32 length of the UTF-8 entry id, the id
    and the chain's 20-byte ``seq_sha1``."""
    h = hashlib.sha256(ENTRIES_DIGEST_TAG)
    for entry_id, sha1 in rows:
        raw = entry_id.encode("utf-8")
        h.update(len(raw).to_bytes(4, "little"))
        h.update(raw)
        h.update(bytes(sha1))
    return h.hexdigest()


def _block(record: ChainRecord) -> bytes:
    data = b"".join((np.ascontiguousarray(record.codes, np.uint8).tobytes(), record.row_ca.astype("<i4").tobytes(),
                     record.ca.astype("<f4").tobytes(), record.res_id.astype("<i4").tobytes()))
    return data + b"\0" * (-len(data) % _ALIGN)


class StructureStore:
    """The ``P.structures.{bin,idx,json}`` store of a structure database (module docstring)."""

    def __init__(self, db_folder: Path, index_name: str):
        self.db_folder = Path(db_folder)
        self.index_name = index_name
        self.base = self.db_folder / index_name
        self.bin_path = Path(f"{self.base}{STRUCTURES_BIN_SUFFIX}")
        self.idx_path = Path(f"{self.base}{STRUCTURES_IDX_SUFFIX}")
        self.manifest_path = Path(f"{self.base}{STRUCTURES_MANIFEST_SUFFIX}")
        self.tmp_bin_path = Path(f"{self.bin_path}{_TMP_SUFFIX}")
        self.tmp_idx_path = Path(f"{self.idx_path}{_TMP_SUFFIX}")
        self.tmp_manifest_path = Path(f"{self.manifest_path}{_TMP_SUFFIX}")
        self._manifest: Optional[Dict[str, Any]] = None
        self._bin: Optional[np.memmap] = None
        self._conn: Optional[sqlite3.Connection] = None

    @classmethod
    def from_db_path(cls, db_path: str) -> "StructureStore":
        db_folder, index_name, _ = parse_db_path(db_path)
        return cls(db_folder, index_name)

    # -----------------------------------------------------------------------------------------------------------------
    # state
    # -----------------------------------------------------------------------------------------------------------------
    def _pending_paths(self) -> Tuple[Path, ...]:
        return (self.tmp_manifest_path, self.tmp_bin_path, self.tmp_idx_path,
                *(Path(f"{self.tmp_idx_path}{s}") for s in _SQLITE_SIDECARS))

    def _all_paths(self) -> Tuple[Path, ...]:
        return (self.manifest_path, self.bin_path, self.idx_path,
                *(Path(f"{self.idx_path}{s}") for s in _SQLITE_SIDECARS), *self._pending_paths())

    def exists(self) -> bool:
        """A complete store: its manifest, written last, is there."""
        return self.manifest_path.exists()

    def remove(self) -> List[Path]:
        """Delete every file of the store (the manifest first) and any pending build."""
        self.close()
        removed = []
        for path in self._all_paths():
            try:
                os.unlink(path)
            except FileNotFoundError:
                continue
            removed.append(path)
        if removed:
            _fsync_dir(self.db_folder)
        return removed

    # -----------------------------------------------------------------------------------------------------------------
    # build
    # -----------------------------------------------------------------------------------------------------------------
    def create(self, batches: Iterable, system, *, build: Optional[Mapping[str, Any]] = None,
               granularity: str = GRANULARITY_CHAIN) -> Dict[str, Any]:
        """Write the pending ``.bin`` and ``.idx`` from ``batches`` of ``(ids, payloads, seq_sha1s)`` (shard order);
        :meth:`validate` then checks them against the FAISS ids and writes the manifest.

        ``granularity`` ``"chain"``: one ``structure_record`` payload per entry, one chain. ``"assembly"``: one
        ``assembly_structure_record`` payload per entry (:func:`~foldmatch.structural.records.unpack_assembly`), its
        chains stored in payload order (``ord`` 0, 1, ...) with their copy, entity, entity_seq_id and chain vector;
        the entry's ``seq_sha1`` must be the SHA-1 of its chains' ``seq_sha1`` concatenated, and every entry's chain
        vectors of one dimension.

        Refuses an existing store, complete or partial (a build never replaces one; ``build structures`` refuses
        existing outputs before ESM3), a malformed payload, a duplicate id or chain ``(name, copy)`` of an entry, and
        entries the pass could not record (empty payloads), naming them; any failure removes what was written."""
        if granularity not in GRANULARITIES:
            raise ValueError(f"unknown granularity {granularity!r}; expected one of {list(GRANULARITIES)}")
        assembly = granularity == GRANULARITY_ASSEMBLY
        system = _system.registered(system)
        if any(path.exists() for path in self._all_paths()):
            raise FileExistsError(f"structure store files already exist at {self.base}{STRUCTURE_STORE_GLOB}: "
                                  f"choose another database path, or remove them")
        build_json = json.dumps(_build_info(build), sort_keys=True, allow_nan=False)
        self.db_folder.mkdir(parents=True, exist_ok=True)
        bin_hash = hashlib.sha256()
        totals = dict(entries=0, chains=0, residues=0, ca_residues=0, bin_bytes=0)
        vector_dim: Optional[int] = None
        failed: List[str] = []
        conn = None
        try:
            with open(self.tmp_bin_path, "xb") as out:
                conn = sqlite3.connect(str(self.tmp_idx_path))
                conn.execute("PRAGMA journal_mode = MEMORY")
                conn.execute("PRAGMA synchronous = OFF")
                conn.execute("CREATE TABLE chains (entry TEXT NOT NULL, ord INTEGER NOT NULL, name TEXT NOT NULL, "
                             "copy INTEGER NOT NULL, entity TEXT, entity_seq_id TEXT, offset INTEGER NOT NULL, "
                             "n_rows INTEGER NOT NULL, n_ca INTEGER NOT NULL, sequence TEXT NOT NULL, ins_code TEXT, "
                             "seq_sha1 BLOB NOT NULL, vector BLOB, PRIMARY KEY (entry, ord), "
                             "UNIQUE (entry, name, copy)) WITHOUT ROWID")
                conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value)")
                rows: list = []
                for ids, payloads, sha1s in batches:
                    chunks = []
                    for entry_id, payload, sha1 in zip(ids, payloads, sha1s):
                        if not isinstance(entry_id, str):
                            raise StructureStoreError(f"entry ids must be str, got {entry_id!r}")
                        if len(payload) == 0:
                            failed.append(entry_id)
                            continue
                        try:
                            if assembly:
                                chains = unpack_assembly(payload, system.code_bytes, where=entry_id)
                            else:
                                chains = ((unpack(payload, system.code_bytes, where=entry_id), bytes(sha1)),)
                        except StructureRecordError as e:
                            raise StructureStoreError(str(e)) from e
                        if assembly:
                            if hashlib.sha1(b"".join(d for _, d in chains)).digest() != bytes(sha1):
                                raise StructureStoreError(
                                    f"{entry_id}: its seq_sha1 is not the SHA-1 of its chains' seq_sha1 (the shard "
                                    f"row and its assembly structure record do not belong together)")
                            dim = len(chains[0][0].vector)
                            if vector_dim is None:
                                vector_dim = dim
                            elif dim != vector_dim:
                                raise StructureStoreError(f"{entry_id}: chain vectors of dimension {dim}, the "
                                                          f"earlier entries' have {vector_dim}")
                        for ord_, (record, chain_sha1) in enumerate(chains):
                            block = _block(record)
                            rows.append(_row(entry_id, ord_, record, totals["bin_bytes"], chain_sha1, assembly))
                            chunks.append(block)
                            totals["bin_bytes"] += len(block)
                            totals["residues"] += record.n_rows
                            totals["ca_residues"] += record.n_ca
                        totals["entries"] += 1
                        if len(rows) >= _INSERT_BATCH:
                            self._insert(conn, rows)
                            totals["chains"] += len(rows)
                            rows = []
                    data = b"".join(chunks)
                    out.write(data)
                    bin_hash.update(data)
                if rows:
                    self._insert(conn, rows)
                    totals["chains"] += len(rows)
                out.flush()
                os.fsync(out.fileno())
            if failed:
                raise StructureStoreError(
                    f"{len(failed)} {'entry(ies)' if assembly else 'chain(s)'} have no structure record (the ESM3 "
                    f"pass could not record them; its log names the reason): {', '.join(failed[:_EXAMPLE_IDS])}"
                    f"{' ...' if len(failed) > _EXAMPLE_IDS else ''}")
            digest = entries_digest(conn.execute("SELECT entry, seq_sha1 FROM chains ORDER BY entry, ord"))
            pending = dict(store_format=IDX_FORMAT, system_name=system.name, system_digest=system.digest(),
                           granularity=granularity, build_json=build_json, bin_sha256=bin_hash.hexdigest(),
                           entries_digest=digest, vector_dim=vector_dim, **totals)
            conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", [(k, pending[k]) for k in _PENDING_KEYS])
            conn.commit()
            conn.close()
            conn = None
            _fsync_file(self.tmp_idx_path)
            _fsync_dir(self.db_folder)
        except BaseException:
            if conn is not None:
                conn.close()
            self._discard_pending()
            raise
        logger.info(f"Structure records written to {self.tmp_bin_path} ({totals['entries']} entries, "
                    f"{totals['chains']} chains, {totals['residues']} residues); validation pending")
        return {k: pending[k] for k in ("entries", "chains", "residues", "ca_residues", "bin_bytes", "bin_sha256")}

    @staticmethod
    def _insert(conn, rows) -> None:
        try:
            conn.executemany(f"INSERT INTO chains ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(_COLUMNS))})",
                             rows)
        except sqlite3.IntegrityError as e:
            raise StructureStoreError(f"duplicate entry id, or one chain (name, copy) twice in an entry, among the "
                                      f"structure records ({e})") from e
        conn.commit()

    def _discard_pending(self) -> None:
        for path in self._pending_paths():
            path.unlink(missing_ok=True)
        _fsync_dir(self.db_folder)

    def _read_pending(self) -> Dict[str, Any]:
        if not self.tmp_idx_path.exists():
            raise StructureStoreError(f"no pending structure-store build at {self.tmp_idx_path} (create() first)")
        conn = _connect_ro(self.tmp_idx_path)
        try:
            pending = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        except sqlite3.DatabaseError as e:
            raise StructureStoreError(f"{self.tmp_idx_path}: not a structure-store index ({e})") from e
        finally:
            conn.close()
        if pending.get("store_format") != IDX_FORMAT or any(k not in pending for k in _PENDING_KEYS):
            raise StructureStoreError(f"{self.tmp_idx_path}: incomplete structure-store index (its build stopped)")
        return pending

    def validate(self, faiss_ids: Sequence[str]) -> Dict[str, Any]:
        """Check the pending build against the database's FAISS ids, then swap it in and write the manifest (the
        commit point). Returns the manifest.

        Checks: every FAISS id has a record, no record lacks a FAISS id, the counts agree (``entries`` is the number
        of FAISS ids; an assembly store has at least one chain per entry), the ``.bin`` has the size create()
        recorded. Any failure discards the pending build and raises :class:`StructureStoreError` (the FAISS
        database is untouched)."""
        try:
            pending = self._read_pending()
            system = _system.get(pending["system_name"])
            if system.digest() != pending["system_digest"]:
                raise StructureStoreError(f"the pending build's {system.name} is not this FoldMatch's")
            faiss = list(faiss_ids)
            problems = []
            if len(set(faiss)) != len(faiss):
                problems.append("the FAISS ids are not unique")
            conn = _connect_ro(self.tmp_idx_path)
            try:
                conn.execute("CREATE TEMP TABLE faiss (id TEXT PRIMARY KEY) WITHOUT ROWID")
                conn.executemany("INSERT OR IGNORE INTO faiss (id) VALUES (?)", ((i,) for i in faiss))
                missing = [r[0] for r in conn.execute(
                    "SELECT id FROM faiss WHERE id NOT IN (SELECT entry FROM chains) ORDER BY id")]
                extra = [r[0] for r in conn.execute(
                    "SELECT DISTINCT entry FROM chains WHERE entry NOT IN (SELECT id FROM faiss) ORDER BY entry")]
            finally:
                conn.close()
            for what, ids in (("FAISS id(s) without a structure record", missing),
                              ("structure record(s) without a FAISS id", extra)):
                if ids:
                    problems.append(f"{len(ids)} {what}: {', '.join(ids[:_EXAMPLE_IDS])}"
                                    f"{' ...' if len(ids) > _EXAMPLE_IDS else ''}")
            if int(pending["entries"]) != len(faiss) and not (missing or extra):
                problems.append(f"{pending['entries']} entries, FAISS has {len(faiss)}")
            if int(pending["chains"]) < int(pending["entries"]):
                problems.append(f"{pending['chains']} chains for {pending['entries']} entries")
            size = self.tmp_bin_path.stat().st_size
            if size != int(pending["bin_bytes"]):
                problems.append(f"{self.tmp_bin_path} has {size} bytes, the index records {pending['bin_bytes']}")
            if problems:
                raise StructureStoreError(f"structure store {self.base}: " + "; ".join(problems))
            manifest = _manifest(system, pending, len(faiss))
            _write_synced(self.tmp_manifest_path, json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)
                          + "\n")
        except BaseException:
            self._discard_pending()
            raise
        try:
            os.replace(self.tmp_bin_path, self.bin_path)
            os.replace(self.tmp_idx_path, self.idx_path)
            _fsync_dir(self.db_folder)
            os.replace(self.tmp_manifest_path, self.manifest_path)
            _fsync_dir(self.db_folder)
        except BaseException:
            self.remove()
            raise
        logger.info(f"Structure store {self.manifest_path} validated ({manifest['granularity']}: "
                    f"{manifest['entries']} entries, {manifest['chains']} chains, {manifest['residues']} residues, "
                    f"{manifest['bin_bytes']} bytes)")
        return manifest

    # -----------------------------------------------------------------------------------------------------------------
    # read
    # -----------------------------------------------------------------------------------------------------------------
    def manifest(self) -> Dict[str, Any]:
        if self._manifest is None:
            if not self.exists():
                raise StructureStoreError(
                    f"{self.base} has no structure store ({self.manifest_path} not found): build the database with "
                    f"'fm-search build structures --structure-store'")
            try:
                self._manifest = json.loads(self.manifest_path.read_text())
            except ValueError as e:
                raise StructureStoreError(f"{self.manifest_path}: not a JSON manifest ({e})") from e
        return self._manifest

    def check_compatible(self, system=None) -> "_system.StructureCodesSystem":
        """The store's structure-code system (registry entry), refused (:class:`IncompatibleStructureStoreError`) if
        the store is not a version-2 structure store (a store of an earlier FoldMatch development version is refused
        with "rebuild the database"), has an unknown granularity, names a system this FoldMatch does not know or
        knows differently, another system than ``system`` (when given), or embeddings of another aggregator.
        Whether its granularity is the query's is the caller's check (:attr:`granularity`). Read-only."""
        m = self.manifest()
        where = str(self.manifest_path)
        version = m.get("manifest_version")
        if m.get("kind") != MANIFEST_KIND:
            raise IncompatibleStructureStoreError(f"{where}: not a structure store manifest")
        if isinstance(version, int) and not isinstance(version, bool) and version < MANIFEST_VERSION:
            raise IncompatibleStructureStoreError(
                f"{where}: a version-{version} structure store, built by an earlier FoldMatch development version: "
                f"rebuild the database with this FoldMatch ('fm-search build structures --structure-store')")
        if version != MANIFEST_VERSION:
            raise IncompatibleStructureStoreError(f"{where}: not a version-{MANIFEST_VERSION} structure store "
                                                  f"(manifest version {version!r})")
        if m.get("granularity") not in GRANULARITIES:
            raise IncompatibleStructureStoreError(f"{where}: unknown granularity {m.get('granularity')!r}")
        try:
            store_system = _system.get(m.get("system_name"))
        except Exception as e:  # noqa: BLE001  (an unknown name)
            raise IncompatibleStructureStoreError(f"{where}: {e}") from e
        if m.get("system_digest") != store_system.digest():
            raise IncompatibleStructureStoreError(
                f"{where}: built with another {store_system.name} (digest {m.get('system_digest')}, this FoldMatch "
                f"has {store_system.digest()}): rebuild the database with this FoldMatch")
        if system is not None and _system.registered(system).name != store_system.name:
            raise IncompatibleStructureStoreError(f"{where}: holds {store_system.name} codes, not {system.name}")
        aggregator_identity.check(m.get("aggregator_sha256"), f"The structure store {where}")
        return store_system

    @property
    def granularity(self) -> str:
        """``"chain"`` or ``"assembly"`` (the manifest's)."""
        return self.manifest()["granularity"]

    @property
    def max_res_n(self) -> Optional[int]:
        """The build's ``--max-res-n``, past which an assembly entry has no more chains; None for a build without
        it."""
        return self.manifest().get("build", {}).get("max_res_n")

    @property
    def vector_dim(self) -> Optional[int]:
        """The dimension of the chain vectors of an assembly store; None for a chain store."""
        return self.manifest().get("vector_dim")

    def _open(self):
        if self._conn is None:
            self.check_compatible()
            self._conn = _connect_ro(self.idx_path)
            size = self.bin_path.stat().st_size
            if size != int(self.manifest()["bin_bytes"]):
                raise StructureStoreError(f"{self.bin_path} has {size} bytes, its manifest records "
                                          f"{self.manifest()['bin_bytes']}")
            self._bin = np.memmap(self.bin_path, dtype=np.uint8, mode="r") if size else np.empty(0, np.uint8)
        return self._conn, self._bin

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
        self._conn = None
        self._bin = None

    def get(self, ids: Iterable[str]) -> Dict[str, Tuple[ChainRecord, ...]]:
        """``{id: (chain records in order)}`` for ``ids``; an id without a record is refused (KeyError naming it). A
        chain entry has one record; an assembly entry every protein chain in entry order, chains without a CA atom
        included, each with its ``copy``, ``entity``, ``entity_seq_id`` and ``vector`` (float32, as built)."""
        conn, data = self._open()
        code_bytes = int(self.manifest()["system"]["code_bytes"])
        unique = list(dict.fromkeys(ids))
        out: Dict[str, List[ChainRecord]] = {}
        for start in range(0, len(unique), _SQLITE_VAR_CHUNK):
            chunk = unique[start:start + _SQLITE_VAR_CHUNK]
            marks = ",".join("?" * len(chunk))
            for entry, _ord, name, copy, entity, offset, n, n_ca, seq, ins, eid, vec in conn.execute(
                    f"SELECT entry, ord, name, copy, entity, offset, n_rows, n_ca, sequence, ins_code, entity_seq_id, "
                    f"vector FROM chains WHERE entry IN ({marks}) ORDER BY entry, ord", chunk):
                out.setdefault(entry, []).append(_record(data, offset, n, n_ca, code_bytes, name, seq, ins, eid, vec,
                                                         copy, entity))
        missing = [i for i in unique if i not in out]
        if missing:
            raise KeyError(f"{len(missing)} id(s) have no structure record in {self.base}: "
                           f"{', '.join(missing[:_EXAMPLE_IDS])}")
        return {k: tuple(v) for k, v in out.items()}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _row(entry_id: str, ord_: int, record: ChainRecord, offset: int, sha1: bytes, assembly: bool) -> tuple:
    """A ``chains`` row (``_COLUMNS``) of ``record``: chain entries leave entity, entity_seq_id and vector NULL."""
    ins = None if record.ins_code.strip() == "" else record.ins_code
    vector = np.ascontiguousarray(record.vector, "<f4").tobytes() if assembly else None
    return (entry_id, ord_, record.name, int(record.copy), record.entity if assembly else None,
            record.entity_seq_id if assembly else None, offset, record.n_rows, record.n_ca, record.sequence, ins,
            bytes(sha1), vector)


def _record(data, offset, n, n_ca, code_bytes, name, seq, ins, eid, vector, copy, entity) -> ChainRecord:
    at = int(offset)

    def take(size, dtype, shape):
        nonlocal at
        arr = np.frombuffer(data[at:at + size].tobytes(), dtype=dtype).reshape(shape)
        at += size
        return arr

    codes = take(n * code_bytes, np.uint8, (n, code_bytes))
    row_ca = take(4 * n, "<i4", (n,)).astype(np.int32)
    ca = take(12 * n_ca, "<f4", (n_ca, 3)).astype(np.float32)
    res_id = take(4 * n, "<i4", (n,)).astype(np.int32)
    return ChainRecord(name=name, codes=codes, row_ca=row_ca, ca=ca, res_id=res_id,
                       ins_code=" " * n if ins is None else ins, sequence=seq, entity_seq_id=eid,
                       vector=None if vector is None else np.frombuffer(vector, "<f4").astype(np.float32),
                       entity=entity, copy=int(copy))


def _manifest(system, pending: Mapping[str, Any], faiss_entries: int) -> Dict[str, Any]:
    from foldmatch.utils.esm.loaders import ESM_REVISION
    build = json.loads(pending["build_json"])
    return {
        "manifest_version": MANIFEST_VERSION,
        "kind": MANIFEST_KIND,
        "granularity": pending["granularity"],
        "system_name": system.name,
        "system_digest": system.digest(),
        "encoding_digest": system.encoding_digest(),
        "system": system.to_dict(),
        "bundle": {"repo": system.bundle_repo, "revision": system.bundle_revision,
                   "files": {name: sha for name, sha in system.bundle_files}},
        "esm": {"repo": system.esm_repo, "revision": build.get("esm_revision") or ESM_REVISION,
                "weights_sha256": system.esm_weights_sha256},
        "aggregator_sha256": aggregator_identity.current(),
        "entries": int(pending["entries"]),
        "chains": int(pending["chains"]),
        "residues": int(pending["residues"]),
        "ca_residues": int(pending["ca_residues"]),
        "bin_bytes": int(pending["bin_bytes"]),
        "bin_sha256": pending["bin_sha256"],
        "entries_digest": pending["entries_digest"],
        "faiss_entries": int(faiss_entries),
        "vector_dim": None if pending["vector_dim"] is None else int(pending["vector_dim"]),
        "build": build,
    }
