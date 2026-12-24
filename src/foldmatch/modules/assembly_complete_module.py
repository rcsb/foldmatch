import logging

from lightning import LightningModule
from torch import cat

from foldmatch.modules.residue_payloads import ResiduePayloads
from foldmatch.utils.data import collate_seq_embeddings
from foldmatch.utils.esm.loaders import esm_to_device, per_residue_embedding
from foldmatch.utils.model import release_mps_cache

logger = logging.getLogger(__name__)


class AssemblyCompleteModule(ResiduePayloads, LightningModule):
    """ESM3 per-residue embeddings of an assembly's protein chains -> the assembly's embedding, optionally with its
    structure record (``assembly_structure_record``, P11 step 5).

    Plain (no ``residue_output``): a batch item is ``(ESMProteins of the chains of at least min_res_n residues,
    name)``; their ESM3 rows are concatenated in order (with ``max_res_n`` > 0, chains stop being added once the rows
    exceed it) and the batch goes through the aggregator. The step returns ``(assembly_embeddings, names)``.

    With ``residue_output="assembly_structure_record"`` and the structure-code system's ``residue_head``, a batch item
    is ``([(ESMProtein, AssemblyChainInfo), ...], name)`` for EVERY protein chain of the assembly
    (:func:`foldmatch.structural.records.assembly_chains`): ESM3 runs on each of them; the rows of the ``embedded``
    chains (those of at least min_res_n residues), in order, make the assembly embedding exactly as a plain pass
    makes it, and every chain is recorded (:meth:`ResiduePayloads._assembly_payload`: target codes, geometry, chain
    vector). The step then returns ``(assembly_embeddings, names, payloads, seq_sha1s)``. ``code_files``: the records
    go to fm-embedding's code files (``--output-codes-folder``) instead of a build's shards. With ``max_res_n`` > 0 the
    chains stop, for the embedding and the record alike, after the ``embedded`` one that takes the rows of the
    ``embedded`` chains over it, where a plain pass stops: the assembly embedding is the plain pass's.
    """

    def __init__(
            self,
            res_model,
            aggregator_model,
            max_res_n=0,
            residue_head=None,
            residue_output=None,
            code_files=False,
    ):
        super().__init__()
        self.esm3 = res_model
        self.aggregator =  aggregator_model
        self.max_res_n = max_res_n
        self._init_residue_payloads(residue_head, residue_output, code_files)

    def on_predict_start(self):
        esm_to_device(self.esm3, self.device)  # the training state (esm_to_device); Lightning built it on the CPU
        logger.info(f"ESM + Aggregator device: {self.device} | {self.trainer.global_rank + 1}/{self.trainer.world_size}")

    def predict_step(self, prot_batch, batch_idx):
        if self.residue_output is not None:
            return self._record_step(prot_batch)
        assembly_embeddings = []
        assembly_names = []
        for esm_chains, name in prot_batch:
            prot_embeddings = []
            assembly_n_res = 0
            for esm_prot in esm_chains:
                embeddings = per_residue_embedding(self.esm3, esm_prot)
                prot_embeddings.append(embeddings)
                assembly_n_res += embeddings.shape[0]
                if 0 < self.max_res_n < assembly_n_res:
                    break
            assembly_embeddings.append(cat(prot_embeddings, dim=0))
            assembly_names.append(name)
        res_batch_embedding, res_batch_mask = collate_seq_embeddings(assembly_embeddings)
        assembly_batch_embedding = self.aggregator(res_batch_embedding, res_batch_mask)
        release_mps_cache(self.device)
        return assembly_batch_embedding, tuple(assembly_names)

    def _record_step(self, prot_batch):
        assembly_embeddings = []
        assembly_names = []
        payloads = []
        digests = []
        for chains, name in prot_batch:
            rows = []
            assembly_n_res = 0
            for protein, info in chains:
                rows.append(per_residue_embedding(self.esm3, protein))
                if info.embedded:
                    assembly_n_res += rows[-1].shape[0]
                    if 0 < self.max_res_n < assembly_n_res:
                        break
            chains = chains[:len(rows)]
            assembly_embeddings.append(cat([r for r, (_, info) in zip(rows, chains) if info.embedded], dim=0))
            assembly_names.append(name)
            payload, digest = self._assembly_payload(name, chains, rows)
            payloads.append(payload)
            digests.append(digest)
        res_batch_embedding, res_batch_mask = collate_seq_embeddings(assembly_embeddings)
        assembly_batch_embedding = self.aggregator(res_batch_embedding, res_batch_mask)
        release_mps_cache(self.device)
        return assembly_batch_embedding, tuple(assembly_names), tuple(payloads), tuple(digests)
