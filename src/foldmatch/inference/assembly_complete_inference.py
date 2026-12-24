import dataclasses
import logging
import sys
from datetime import timedelta
from pathlib import Path
from typing import Optional

import torch
from lightning.pytorch.strategies import DDPStrategy
from torch.utils.data import DataLoader
from lightning import Trainer

from foldmatch.dataset.esm_assembly_from_structure import EsmAssemblyFromStructure
from foldmatch.dataset.utils import list_source, row_labels
from foldmatch.inference.chain_complete_inference import bundle_fetch_allowed, check_structure_record_pass, \
    residue_shard_writer, structure_codes_pass
from foldmatch.inference.utils import is_distributed, list_inputs
from foldmatch.modules.assembly_complete_module import AssemblyCompleteModule
from foldmatch.search.residue_shards import ASSEMBLY_STRUCTURE_RECORD, check_residue_output
from foldmatch.structural import system as _structure_system
from foldmatch.types.api_types import StructureFormat, Accelerator, Devices, Strategy, \
    FileOrStreamTuple, SrcLocation, OutFormat
from foldmatch.utils.data import identity_collate
from foldmatch.utils.model import get_residue_model, get_aggregator_model
from foldmatch.utils.output_files import check_code_outputs, check_outputs
from foldmatch.writer.batch_writer import ParquetBatchWriter, JsonStorage, TensorBatchWriter, CsvBatchWriter


def predict(
        src_stream: FileOrStreamTuple,
        src_location: SrcLocation = SrcLocation.file,
        structure_format: StructureFormat = StructureFormat.mmcif,
        min_res_n: int = 0,
        max_res_n: int = 0,
        batch_size: int = 1,
        num_workers: int = 0,
        num_nodes: int = 1,
        accelerator: Accelerator = Accelerator.auto,
        devices: Devices = 'auto',
        strategy: Strategy = Strategy.auto,
        out_format: OutFormat = OutFormat.csv,
        out_name: str = 'inference',
        out_folder: Path = None,
        return_predictions: bool = True,
        residue_output: Optional[str] = None,
        scoring_system=None,
        out_codes_folder: Optional[Path] = None,
        out_codes_name: Optional[str] = None,
        out_codes_ca: bool = False,
):
    """Assembly embeddings of structures (ESM3 + the residue aggregator): one per assembly a file lists,
    ``<name>-<assembly ID>``, or ``<name>-0`` for the whole file of one that lists none; the rows of its protein
    chains of at least ``min_res_n`` residues, in order, make it (with ``max_res_n`` > 0, chains stop being added once
    the rows exceed it).

    ``residue_output="assembly_structure_record"`` (``build structures --granularity assembly --structure-store``)
    also records every protein chain of each assembly, whatever ``min_res_n`` (P11 step 5, A2; up to ``max_res_n``, see
    below): structure input,
    ``scoring_system`` a structure-code system (:mod:`foldmatch.structural.system`; ``None`` = ``esm-codes-s8``), and
    each payload the entry's assembly structure record (:func:`foldmatch.structural.records.pack_assembly`: per chain
    the system's target codes of the ESM3 rows computed with coordinates, the geometry, entity, entity_seq_id, copy
    and chain vector). Parquet shards only
    (:func:`~foldmatch.inference.chain_complete_inference.check_structure_record_pass`).
    Each prediction is then ``(assembly_embeddings, ids, payloads, seq_sha1s)``.

    ``out_codes_folder`` (fm-embedding ``from-structures assembly --output-codes-folder``) writes each assembly's
    structure codes to that folder instead (:mod:`foldmatch.writer.structure_code_writer`: one table per assembly,
    every protein chain's rows in entry order, with ``chain`` and ``copy`` columns and, with ``out_codes_ca``, the CA
    coordinates), in ``out_format``, as ``from-structures chain`` does for chains
    (:func:`~foldmatch.inference.chain_complete_inference.predict`): an assembly with a chain whose codes cannot be
    computed gets an empty table and the call raises :class:`~foldmatch.errors.MissingResidueCodesError` at the end.

    With ``max_res_n`` > 0, ``residue_output`` and ``out_codes_folder`` record the chains up to the last one of the
    assembly embedding, the shorter ones between them included (:func:`foldmatch.structural.records.assembly_chains`);
    ESM3 runs on no other chain, and the embedding is that of a pass without them. The code files in Parquet name the
    limit in their pass record. Every refusal comes before ESM3 loads. Without them nothing changes: same module, same writer, same outputs
    byte for byte, same predictions ``(assembly_embeddings, ids)``."""
    logger = logging.getLogger(__name__)

    residue_output = check_residue_output(residue_output)
    if residue_output is not None and residue_output != ASSEMBLY_STRUCTURE_RECORD:
        raise ValueError(f"an assembly pass records {ASSEMBLY_STRUCTURE_RECORD}, not {residue_output}")
    if out_codes_folder is not None and residue_output is not None:
        raise ValueError(f"out_codes_folder writes the structure codes to files of their own, and residue_output "
                         f"({residue_output}) to the shards of a build: pass one or the other")
    if out_codes_folder is None and (out_codes_ca or out_codes_name is not None):
        raise ValueError("out_codes_name and out_codes_ca are for the structure codes of out_codes_folder, which is "
                         "not given")
    records = residue_output is not None or out_codes_folder is not None
    if scoring_system is not None and not records:
        raise ValueError("scoring_system is only used with residue_output or out_codes_folder, and neither is given")
    residue_head = None
    shard_system = None
    codes = None
    if out_codes_folder is not None:
        codes = structure_codes_pass(out_codes_folder, out_folder=out_folder, out_name=out_name,
                                     out_codes_name=out_codes_name, scoring_system=scoring_system,
                                     min_res_n=min_res_n, include_ca=out_codes_ca, kind=ASSEMBLY_STRUCTURE_RECORD,
                                     max_res_n=max_res_n if 0 < max_res_n < sys.maxsize else None)
    elif residue_output is not None:
        shard_system = check_structure_record_pass(scoring_system, kind=ASSEMBLY_STRUCTURE_RECORD,
                                                  out_folder=out_folder, out_format=out_format)
        logger.info(f"{residue_output} with {shard_system.name}: loading the structure-code head")
        residue_head = _structure_system.load_head(shard_system, device=torch.device("cpu"),
                                                   local_files_only=not bundle_fetch_allowed(num_nodes))

    inference_set = EsmAssemblyFromStructure(
        src_stream=src_stream,
        src_location=src_location,
        structure_format=structure_format,
        min_res_n=min_res_n,
        records=records,
        max_res_n=max_res_n,
    )

    # Before the models: each structure's outputs, <embedding name>-<assembly ID>, name files of their own in
    # out_folder, and none an input (P9.N)
    data = inference_set.data.sort_index()  # in input order
    source = list_source(src_stream, src_location, "structure list")
    inputs = list_inputs(data, src_stream, src_location, list_name="structure list")
    outputs = check_outputs(out_folder, out_format, out_name, prefixes=list(data.item_name), separator="-",
                            labels=row_labels(data), source=source, inputs=inputs)
    if codes is not None:
        # The code files <embedding name>-<assembly ID> in the codes folder, as the embeddings'; then the head
        check_code_outputs(out_codes_folder, out_format, codes.out_codes_name, out_folder=out_folder,
                           prefixes=list(data.item_name), separator="-", labels=row_labels(data), source=source,
                           inputs=inputs, outputs=outputs)
        logger.info(f"structure codes of {codes.system.name}: loading the structure-code head")
        codes = dataclasses.replace(codes, head=_structure_system.load_head(
            codes.system, device=torch.device("cpu"), local_files_only=not bundle_fetch_allowed(num_nodes)))
    logger.info("assembly-inference set running as iterator")

    inference_dataloader = DataLoader(
        dataset=inference_set,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=identity_collate
    )

    logger.info("Loading rcsb-esm + rcsb-aggregator module")
    res_model = get_residue_model(
        device=torch.device("cpu")
    )
    aggregator_model = get_aggregator_model(
        device=torch.device("cpu")
    )
    if codes is not None:
        module = AssemblyCompleteModule(
            res_model=res_model,
            aggregator_model=aggregator_model,
            max_res_n=max_res_n,
            residue_head=codes.head,
            residue_output=codes.residue_output,
            code_files=True,
        )
    else:
        module = AssemblyCompleteModule(
            res_model=res_model,
            aggregator_model=aggregator_model,
            max_res_n=max_res_n
        ) if residue_output is None else AssemblyCompleteModule(
            res_model=res_model,
            aggregator_model=aggregator_model,
            max_res_n=max_res_n,
            residue_head=residue_head,
            residue_output=residue_output,
        )
    logger.info("rcsb-esm + rcsb-aggregator module ready")

    if out_folder is not None:
        if out_format == OutFormat.parquet:
            inference_writer = ParquetBatchWriter(out_folder, out_name) if residue_output is None else \
                residue_shard_writer(out_folder, out_name, residue_output, shard_system, min_res_n=min_res_n)
        elif out_format == OutFormat.json:
            inference_writer = JsonStorage(out_folder, out_name)
        elif out_format == OutFormat.pt:
            inference_writer = TensorBatchWriter(out_folder)
        else:
            inference_writer = CsvBatchWriter(out_folder)
    else:
        inference_writer = None
    callbacks = [inference_writer] if inference_writer is not None else []
    if codes is not None:
        callbacks.append(codes.writer(out_format))
    if strategy == Strategy.auto and is_distributed(devices, num_nodes):
        strategy = DDPStrategy(timeout=timedelta(days=1))
    trainer = Trainer(
        callbacks=callbacks or None,
        num_nodes=num_nodes,
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        logger=False
    )

    logger.info("assembly-inference starts")
    if codes is not None:
        return codes.run(trainer, module, inference_dataloader, out_format, return_predictions)
    prediction = trainer.predict(
        module,
        inference_dataloader,
        return_predictions=return_predictions,
    )

    return prediction
