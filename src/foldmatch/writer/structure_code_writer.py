"""Writers of fm-embedding's structure codes (``from-structures chain|assembly --output-codes-folder``).

Each chain's table (:func:`foldmatch.structural.records.code_table`) holds, row by row (row ``i`` = residue ``i`` of
the ESM3 input, row ``i + 1`` of ``from-structures residue``'s embeddings): the structure-code system's 8 code bytes,
the chain, the residue number and insertion code and, with ``--include-ca``, the CA coordinates (float32, as ESM3
reads them: rounded to 0.001 Å; missing for a residue without a CA atom). A chain whose codes could not be computed
gets an empty table.

An assembly's table (``from-structures assembly``, record kind ``assembly_structure_record``;
:func:`foldmatch.structural.records.assembly_code_table`) is its chains' tables one after the other, in entry order
(every protein chain of the assembly, whatever ``--min-res-n``; with ``--max-res-n``, up to the last chain of the
assembly embedding), with a ``copy`` column after ``chain``: the chain's
copy in the assembly (0 in a whole-file entry ``<stem>-0``). An assembly with a chain whose codes could not be computed
gets an empty table. Formats (``[copy]``: assembly tables only):

* csv, ``<codes folder>/<id>.csv``: a header ``chain,[copy,]res_id,ins_code,code_0,...,code_7[,ca_x,ca_y,ca_z]`` then
  one line per residue (an empty field for no insertion code or no CA);
* pt, ``<codes folder>/<id>.pt``: a dict ``{"codes": uint8 [L, 8], "chain": [L str], ["copy": int32 [L],] "res_id":
  int32 [L], "ins_code": [L str], "ca": float32 [L, 3]}`` (``ca`` with ``--include-ca``; NaN for no CA);
* json, ``<codes name>-<rank>.json.gz``: one record ``{"id", "residue_codes", "chain", ["copy",] "res_id",
  "ins_code"[, "ca"]}`` per chain or assembly (orient records; null for no CA);
* parquet, ``<codes name>-<rank>.parquet``: :func:`foldmatch.search.residue_shards.structure_code_table_schema`.
"""
from collections import deque

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from lightning.pytorch.callbacks import BasePredictionWriter

from foldmatch.search.residue_shards import (ASSEMBLY_STRUCTURE_RECORD, ID, RESIDUE_CODES, SEQ_SHA1, SEQ_SHA1_BYTES,
                                             SEQ_SHA1_TYPE, STRUCTURE_RECORD, STRUCTURE_RECORDS, code_table_type,
                                             pass_record, structure_code_table_schema)
from foldmatch.structural.records import CA, CHAIN, COPY, INS_CODE, RES_ID, StructureRecordError, \
    assembly_code_table, code_table, unpack, unpack_assembly
from foldmatch.writer.batch_writer import DEFAULT_BYTE_BUDGET, CoreBatchWriter


def _check_kind(kind) -> str:
    if kind not in STRUCTURE_RECORDS:
        raise ValueError(f"unknown structure record kind {kind!r}; expected one of {list(STRUCTURE_RECORDS)}")
    return kind


def structure_code_tables(prediction, code_bytes: int, include_ca: bool, kind: str = STRUCTURE_RECORD):
    """``(ids, tables, seq_sha1s)`` of a prediction ``(embeddings, ids, payloads, seq_sha1s)`` of a module with the
    ``kind`` output: one :func:`~foldmatch.structural.records.code_table` per id for ``structure_record``, one
    :func:`~foldmatch.structural.records.assembly_code_table` (with ``copy``) for ``assembly_structure_record``
    (empty for an empty payload). ValueError for a prediction without payloads or a malformed record."""
    assembly = _check_kind(kind) == ASSEMBLY_STRUCTURE_RECORD
    if prediction is None or len(prediction) < 4:
        raise ValueError(f"a structure-code writer needs predictions (embeddings, ids, payloads, seq_sha1s), got "
                         f"{'none' if prediction is None else f'a {len(prediction)}-tuple'}")
    ids, payloads, digests = tuple(prediction[1]), prediction[2], prediction[3]
    if len(payloads) != len(ids) or len(digests) != len(ids):
        raise ValueError(f"{len(ids)} ids but {len(payloads)} structure records and {len(digests)} seq_sha1s")
    tables = []
    for dom_id, payload in zip(ids, payloads):
        try:
            if assembly:
                records = [r for r, _ in unpack_assembly(payload, code_bytes, where=dom_id)] if len(payload) else None
                tables.append(assembly_code_table(records, code_bytes, include_ca))
            else:
                record = unpack(payload, code_bytes, where=dom_id) if len(payload) else None
                tables.append(code_table(record, code_bytes, include_ca))
        except StructureRecordError as e:
            raise ValueError(str(e)) from e
    digests = [bytes(d) for d in digests]
    if any(len(d) != SEQ_SHA1_BYTES for d in digests):
        raise ValueError(f"seq_sha1 must be {SEQ_SHA1_BYTES} bytes")
    return ids, tables, digests


def _check_module(pl_module, kind=STRUCTURE_RECORD):
    produced = getattr(pl_module, "residue_output", None)
    if produced != kind:
        raise ValueError(f"this writer stores the structure codes of {kind}, but the module produces "
                         f"{produced or 'no residue output'}")


def _csv_text(table) -> str:
    codes = table["codes"]
    header = ["chain"] + (["copy"] if COPY in table else []) + ["res_id", "ins_code"] + \
        [f"code_{k}" for k in range(codes.shape[1])]
    if CA in table:
        header += ["ca_x", "ca_y", "ca_z"]
    lines = [",".join(header)]
    for i in range(len(codes)):
        fields = [table[CHAIN][i]] + ([str(int(table[COPY][i]))] if COPY in table else []) + \
            [str(int(table[RES_ID][i])), table[INS_CODE][i]] + [str(int(v)) for v in codes[i]]
        if CA in table:
            fields += ["" if np.isnan(v) else str(v) for v in table[CA][i]]  # str(np.float32): exact round trip
        lines.append(",".join(fields))
    return "\n".join(lines) + "\n"


class _ItemWriter(CoreBatchWriter):
    """``<codes folder>/<id>.<csv|pt>``, one file per chain or assembly (file names checked as the embedding writers
    check them)."""

    _ITEM = "structure-code table"
    _ITEMS = "structure codes"

    def __init__(self, output_path, postfix, code_bytes, include_ca, write_interval="batch", kind=STRUCTURE_RECORD):
        super().__init__(output_path, postfix, write_interval)
        self.code_bytes = code_bytes
        self.include_ca = bool(include_ca)
        self.kind = _check_kind(kind)

    def _what(self, dom_id) -> str:
        return f"The structure codes of {dom_id!r}"

    def on_predict_start(self, trainer, pl_module):
        _check_module(pl_module, self.kind)

    def write_on_batch_end(self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx):
        if prediction is None:
            return
        ids, tables, _ = structure_code_tables(prediction, self.code_bytes, self.include_ca, self.kind)
        deque(map(self._write_embedding, tables, ids))


class CsvStructureCodeWriter(_ItemWriter):
    def __init__(self, output_path, code_bytes=8, include_ca=False, kind=STRUCTURE_RECORD):
        super().__init__(output_path, "csv", code_bytes, include_ca, kind=kind)

    def _write_embedding(self, table, dom_id):
        with open(self.claim_file(dom_id), "w", newline="") as f:
            f.write(_csv_text(table))


class TensorStructureCodeWriter(_ItemWriter):
    def __init__(self, output_path, code_bytes=8, include_ca=False, kind=STRUCTURE_RECORD):
        super().__init__(output_path, "pt", code_bytes, include_ca, kind=kind)

    def _write_embedding(self, table, dom_id):
        obj = {"codes": torch.from_numpy(table["codes"]), CHAIN: list(table[CHAIN])}
        if COPY in table:
            obj[COPY] = torch.from_numpy(table[COPY])
        obj.update({RES_ID: torch.from_numpy(table[RES_ID]), INS_CODE: list(table[INS_CODE])})
        if CA in table:
            obj[CA] = torch.from_numpy(table[CA])
        torch.save(obj, self.claim_file(dom_id))


class JsonStructureCodeStorage(BasePredictionWriter):
    """``<codes folder>/<codes name>-<rank>.json.gz``, written at the end of the pass (orient records, gzip)."""

    def __init__(self, output_path, codes_name, code_bytes=8, include_ca=False, write_interval="batch",
                 kind=STRUCTURE_RECORD):
        super().__init__(write_interval)
        self.out_path = output_path
        self.codes_name = codes_name
        self.code_bytes = code_bytes
        self.include_ca = bool(include_ca)
        self.kind = _check_kind(kind)
        self._ids, self._tables = [], []

    def on_predict_start(self, trainer, pl_module):
        _check_module(pl_module, self.kind)

    def write_on_batch_end(self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx):
        if prediction is None:
            return
        ids, tables, _ = structure_code_tables(prediction, self.code_bytes, self.include_ca, self.kind)
        self._ids.extend(ids)
        self._tables.extend(tables)

    def on_predict_end(self, trainer, pl_module):
        def column(key):
            out = np.empty(len(self._tables), dtype=object)
            for k, table in enumerate(self._tables):
                out[k] = list(table[key]) if key in (CHAIN, INS_CODE) else table[key]
            return out
        frame = {"id": pd.Series(self._ids, dtype=object), RESIDUE_CODES: column("codes"), CHAIN: column(CHAIN)}
        if self.kind == ASSEMBLY_STRUCTURE_RECORD:
            frame[COPY] = column(COPY)
        frame.update({RES_ID: column(RES_ID), INS_CODE: column(INS_CODE)})
        if self.include_ca:
            frame[CA] = column(CA)
        pd.DataFrame(frame).to_json(f"{self.out_path}/{self.codes_name}-{trainer.global_rank}.json.gz",
                                    orient="records", compression="gzip")


class ParquetStructureCodeWriter(BasePredictionWriter):
    """Per-rank ``<codes folder>/<codes name>-<rank>.parquet`` (``structure_code_table_schema``), in row groups of at
    most ``buffer_size`` rows or ``byte_budget`` bytes; the pass record completed at the start of the pass. No file for
    a rank without rows."""

    def __init__(self, output_path, codes_name, system, *, include_ca=False, min_res_n=None, esm_revision=None,
                 write_interval="batch", buffer_size=16384, byte_budget=DEFAULT_BYTE_BUDGET, kind=STRUCTURE_RECORD,
                 max_res_n=None):
        super().__init__(write_interval)
        self.out_path = output_path
        self.codes_name = codes_name
        self.system = system
        self.include_ca = bool(include_ca)
        self.kind = _check_kind(kind)
        self.copy = self.kind == ASSEMBLY_STRUCTURE_RECORD
        self.buffer_size = buffer_size
        self.byte_budget = int(byte_budget)
        self._pass = {"min_res_n": min_res_n, "esm_revision": esm_revision, "max_res_n": max_res_n}
        self._schema = structure_code_table_schema(system, pass_record(**self._pass), include_ca=self.include_ca,
                                                   copy=self.copy)
        self._writer = None
        self._ids, self._tables, self._digests = [], [], []
        self._buffered = 0

    @property
    def schema(self):
        return self._schema

    def on_predict_start(self, trainer, pl_module):
        _check_module(pl_module, self.kind)
        if self._writer is None:
            device = getattr(getattr(pl_module, "device", None), "type", None)
            world_size = getattr(trainer, "world_size", None)
            self._schema = structure_code_table_schema(self.system, pass_record(
                **self._pass, accelerator=device, world_size=None if world_size is None else int(world_size)),
                include_ca=self.include_ca, copy=self.copy)

    def write_on_batch_end(self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx):
        if prediction is None:
            return
        ids, tables, digests = structure_code_tables(prediction, self.system.code_bytes, self.include_ca, self.kind)
        self._ids.extend(ids)
        self._tables.extend(tables)
        self._digests.extend(digests)
        self._buffered += sum(t["codes"].nbytes + 4 * len(t[RES_ID]) + (t[CA].nbytes if CA in t else 0)
                              for t in tables)
        if len(self._ids) >= self.buffer_size or self._buffered >= self.byte_budget:
            self._flush(trainer.global_rank)

    def _flush(self, rank):
        if not self._ids:
            return
        lengths = [len(t[RES_ID]) for t in self._tables]
        offsets = pa.array(np.concatenate(([0], np.cumsum(lengths))).astype(np.int32), type=pa.int32())

        def nested(key, width, kind):
            values = np.concatenate([t[key].reshape(-1) for t in self._tables])
            inner = pa.FixedSizeListArray.from_arrays(pa.array(values, type=kind), width)
            return pa.ListArray.from_arrays(offsets, inner)

        columns = {
            ID: pa.array(self._ids, type=pa.string()),
            RESIDUE_CODES: nested("codes", self.system.code_bytes, pa.uint8()).cast(code_table_type(self.system)),
            SEQ_SHA1: pa.array(self._digests, type=SEQ_SHA1_TYPE),
            CHAIN: pa.array([list(t[CHAIN]) for t in self._tables], type=pa.list_(pa.string())),
            **({COPY: pa.ListArray.from_arrays(offsets, pa.array(np.concatenate([t[COPY] for t in self._tables]),
                                                                 type=pa.int32()))} if self.copy else {}),
            RES_ID: pa.ListArray.from_arrays(offsets, pa.array(np.concatenate([t[RES_ID] for t in self._tables]),
                                                               type=pa.int32())),
            INS_CODE: pa.array([list(t[INS_CODE]) for t in self._tables], type=pa.list_(pa.string())),
        }
        if self.include_ca:
            columns[CA] = nested(CA, 3, pa.float32()).cast(pa.list_(pa.list_(pa.float32(), 3)))
        table = pa.table(columns, schema=self._schema)
        if self._writer is None:
            self._writer = pq.ParquetWriter(f"{self.out_path}/{self.codes_name}-{rank}.parquet", self._schema,
                                            compression="snappy")
        self._writer.write_table(table)
        self._ids.clear()
        self._tables.clear()
        self._digests.clear()
        self._buffered = 0

    def on_predict_end(self, trainer, pl_module):
        self._flush(trainer.global_rank)
        if self._writer is not None:
            self._writer.close()


def structure_code_writer(out_format, codes_folder, codes_name, system, *, include_ca=False, min_res_n=None,
                          esm_revision=None, kind=STRUCTURE_RECORD, max_res_n=None):
    """The writer of an fm-embedding pass's structure codes in ``out_format`` (module docstring), of chains
    (``kind`` ``structure_record``) or assemblies (``assembly_structure_record``; ``max_res_n`` their pass's limit,
    kept in the Parquet pass record)."""
    fmt = getattr(out_format, "value", out_format)
    if fmt == "parquet":
        return ParquetStructureCodeWriter(codes_folder, codes_name, system, include_ca=include_ca,
                                          min_res_n=min_res_n, esm_revision=esm_revision, kind=kind,
                                          max_res_n=max_res_n)
    if fmt == "json":
        return JsonStructureCodeStorage(codes_folder, codes_name, system.code_bytes, include_ca, kind=kind)
    cls = TensorStructureCodeWriter if fmt == "pt" else CsvStructureCodeWriter
    return cls(codes_folder, system.code_bytes, include_ca, kind=kind)
