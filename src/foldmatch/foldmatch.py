import torch
from esm.sdk.api import ESMProtein

from foldmatch.types.api_types import StreamSrc, StructureFormat
from foldmatch.utils.esm.chain_parser import parse_chain
from foldmatch.utils.esm.loaders import check_max_unsplit, per_residue_embedding
from foldmatch.utils.model import get_aggregator_model, get_residue_model
from foldmatch.utils.sequence import normalize_sequence
from foldmatch.utils.structure_parser import get_structure_from_src, protein_chains_with_sizes, \
    WHOLE_FILE_ASSEMBLY_ID


class FoldMatch:

    def __init__(self, min_res = 10, max_res = None, max_unsplit_res = None):
        """``max_unsplit_res``: with structure input, ESM3 runs chains of more residues than this in blocks, which
        need far less memory (``None``: 2,000). The rows of a chain run in blocks can differ in their last float32
        bits from those of esm's own code (README, Long chains). It takes effect when the ESM3 model is loaded."""
        check_max_unsplit(max_unsplit_res)
        self.__residue_embedding = None
        self.__aggregator_embedding = None
        self.min_res = min_res
        self.max_res = max_res
        self.max_unsplit_res = max_unsplit_res

    def load_models(
            self,
            device: torch.device = None
    ):
        self.load_residue_embedding(device)
        self.load_aggregator_embedding(device)

    def load_residue_embedding(
            self,
            device: torch.device = None
    ):
        if not device:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.__residue_embedding = _load_res_model(device, self.max_unsplit_res)

    def load_aggregator_embedding(
            self,
            device: torch.device = None
    ):
        if not device:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.__aggregator_embedding = _load_model(device)

    def structure_embedding(
            self,
            src_structure: StreamSrc,
            structure_format: StructureFormat = StructureFormat.mmcif,
            chain_id: str = None,
            assembly_id: str = None
    ):
        res_embedding = self.residue_embedding(src_structure, structure_format, chain_id, assembly_id)
        return self.aggregator_embedding(res_embedding)

    def residue_embedding(
            self,
            src_structure: StreamSrc,
            structure_format: StructureFormat = StructureFormat.mmcif,
            chain_id: str = None,
            assembly_id: str = None
    ):
        self.__check_residue_embedding()
        structure = get_structure_from_src(src_structure, structure_format, assembly_id=assembly_id)

        # The protein chains of the whole structure, or those with chain_id (in an assembly, one per copy)
        embedding_ch = [self.__chain_embedding(atom_ch)
                        for atom_ch in self.__protein_chains(structure, chain_id, assembly_id)]
        if not embedding_ch:
            chain = "protein chain" if chain_id is None else f"protein chain {chain_id}"
            raise ValueError(f"No {chain} of at least {self.min_res} residues found in the structure")
        return torch.cat(
            embedding_ch,
            dim=0
        )

    def residue_embedding_by_chain(
            self,
            src_structure: StreamSrc,
            structure_format: StructureFormat = StructureFormat.mmcif,
            chain_id: str = None
    ):
        self.__check_residue_embedding()
        structure = get_structure_from_src(src_structure, structure_format)

        # Each protein chain once, or the one with chain_id
        return {atom_ch.chain_id[0]: self.__chain_embedding(atom_ch)
                for atom_ch in self.__protein_chains(structure, chain_id)}

    def residue_embedding_by_chain_with_geometry(
            self,
            src_structure: StreamSrc,
            structure_format: StructureFormat = StructureFormat.mmcif,
            chain_id: str = None
    ):
        """``{chain id: (ESM3 rows [L + 2, 1536], ChainGeometry)}``: :meth:`residue_embedding_by_chain`'s rows, with
        each chain's residue keys and CA coordinates (:func:`foldmatch.structural.records.chain_geometry`, keyed by
        residue as the build's structure records are)."""
        self.__check_residue_embedding()
        structure = get_structure_from_src(src_structure, structure_format)
        out = {}
        for atom_ch in self.__protein_chains(structure, chain_id):
            name = str(atom_ch.chain_id[0])
            out[name] = self.__chain_embedding(atom_ch, geometry=True)
        return out

    def residue_embedding_by_assembly(
            self,
            src_structure: StreamSrc,
            structure_format: StructureFormat = StructureFormat.mmcif,
            assembly_id: str = None
    ):
        self.__check_residue_embedding()
        self.__check_aggregator_embedding()
        structure = get_structure_from_src(src_structure, structure_format, assembly_id=assembly_id)

        # Each protein chain of the assembly, one per copy; none, an empty dict (as residue_embedding_by_chain gives)
        embedding_ch = [self.__chain_embedding(atom_ch)
                        for atom_ch in self.__protein_chains(structure, assembly_id=assembly_id)]
        if not embedding_ch:
            return {}
        assembly_id_value = assembly_id if assembly_id is not None else WHOLE_FILE_ASSEMBLY_ID
        return {assembly_id_value: torch.cat(embedding_ch, dim=0)}

    def residue_embedding_by_assembly_with_geometry(
            self,
            src_structure: StreamSrc,
            structure_format: StructureFormat = StructureFormat.mmcif,
            assembly_id: str = None
    ):
        """``[(ESM3 rows [L + 2, 1536], AssemblyChainInfo)]`` of EVERY protein chain of the assembly ``assembly_id``
        (the whole file without it), one per copy, in the order of
        :func:`foldmatch.structural.records.assembly_chains` (the one enumeration of an assembly entry's chains, its
        build's and its query's): each chain's geometry, copy, entity, entity_seq_id, and ``embedded`` for the chains
        :meth:`residue_embedding_by_assembly` embeds (at least ``min_res`` residues). One ESM3 pass per chain.

        ``max_res`` refuses the embedded chains' residues together (``n_res``, counted as ``min_res`` counts them), with
        :meth:`residue_embedding_by_assembly`'s message, before any ESM3 pass; never a truncation. A chain whose ESM3
        input cannot be made is refused (:class:`~foldmatch.structural.records.StructureRecordError`, a ValueError,
        naming the chain)."""
        from foldmatch.structural.records import assembly_chains
        self.__check_residue_embedding()
        self.__check_aggregator_embedding()
        structure, entities = get_structure_from_src(src_structure, structure_format, assembly_id=assembly_id,
                                                     entities=True)
        chains = assembly_chains(structure, entities, self.min_res)
        embedded = [info.n_res for _, info in chains if info.embedded]
        self.__refuse_too_long(len(embedded), sum(embedded), None, assembly_id)
        return [(per_residue_embedding(self.__residue_embedding, protein), info) for protein, info in chains]

    def sequence_embedding(
            self,
            sequence: str
    ):
        self.__check_residue_embedding()

        if sequence.startswith(">"):
            sequence = "".join(line.strip() for line in sequence.splitlines() if not line.startswith(">"))
        # The string the FASTA paths embed (S15): lowercase letters and whitespace
        # would otherwise reach ESM3 as unknown residues.
        sequence = normalize_sequence(sequence, allow_non_ascii=True)

        if len(sequence) < self.min_res:
            raise ValueError(f"Sequence too short for embedding (min {self.min_res} residues)")

        if self.max_res is not None and len(sequence) > self.max_res:
            raise ValueError(f"Sequence too long for embedding (max {self.max_res} residues)")

        protein = ESMProtein(sequence=sequence)
        return per_residue_embedding(self.__residue_embedding, protein)

    def aggregator_embedding(
            self,
            residue_embedding: torch.Tensor
    ):
        """The aggregator's vector of ESM3 rows (one chain's ``[L + 2, 1536]``, or several chains' concatenated): the
        aggregator runs under ``torch.inference_mode()`` (its parameters never require grad), and the vector returned
        is a copy made after leaving inference mode, so outside it the vector is a normal tensor that can be changed in
        place (inside an enclosing inference mode the copy is an inference tensor)."""
        self.__check_aggregator_embedding()
        with torch.inference_mode():
            vector = self.__aggregator_embedding(residue_embedding)
        return vector.clone()

    def chain_vector(
            self,
            rows: torch.Tensor
    ):
        """The chain vector of ONE chain's ESM3 rows ``[L + 2, 1536]`` (float32 ``[d]``): the aggregator on that chain
        alone, as an assembly build records it (:func:`foldmatch.utils.data.chain_vector`; the structural Stage 2's
        per-chain gate). As :meth:`aggregator_embedding`, the vector returned is a copy made after leaving inference
        mode, so outside it the vector is a normal tensor that can be changed in place."""
        from foldmatch.utils.data import chain_vector
        self.__check_aggregator_embedding()
        return chain_vector(self.__aggregator_embedding, rows).clone()

    def __protein_chains(self, structure, chain_id=None, assembly_id=None):
        # The protein chains to embed (protein_chain_iter's), refused before any ESM3 pass when they have more than
        # max_res residues together, counted as min_res counts them; none is never refused (each method then does what
        # it does without max_res)
        chains = list(protein_chains_with_sizes(structure, self.min_res, chain_id))
        self.__refuse_too_long(len(chains), sum(size for _, size in chains), chain_id, assembly_id)
        return [atom_ch for atom_ch, _ in chains]

    def __refuse_too_long(self, n, n_res, chain_id=None, assembly_id=None):
        # max_res: n chains (one per copy) of n_res residues together; none is never refused
        if self.max_res is not None and n and n_res > self.max_res:
            if chain_id is None:
                where = "the structure" if assembly_id is None else f"assembly {assembly_id}"
                counted = f"the {n} protein chain{'s' if n > 1 else ''} of {where}"
            elif assembly_id is None:
                counted = f"protein chain {chain_id}"
            else:
                counted = f"the {n} cop{'ies' if n > 1 else 'y'} of protein chain {chain_id} in assembly {assembly_id}"
            raise ValueError(f"Protein too long for embedding: {counted} {'have' if n > 1 else 'has'} {n_res} "
                             f"residues (max {self.max_res} residues)")

    def __chain_embedding(self, atom_ch, geometry: bool = False):
        # One protein chain, read as the build reads it (parse_chain: EsmProtFromStructure, EsmAssemblyFromStructure);
        # with geometry, (rows, ChainGeometry) as the build's structure records take it. A chain the parse refuses is
        # refused before ESM3 (ChainParseError, a ValueError naming the chain and the reason)
        name = str(atom_ch.chain_id[0])
        protein_chain, protein = parse_chain(atom_ch)
        geo = None
        if geometry:
            from foldmatch.structural.records import chain_geometry
            geo = chain_geometry(protein_chain, name)          # refused before ESM3 (records mode)
        rows = per_residue_embedding(self.__residue_embedding, protein)
        return (rows, geo) if geometry else rows

    def __check_residue_embedding(self):
        if self.__residue_embedding is None:
            self.load_residue_embedding()

    def __check_aggregator_embedding(self):
        if self.__aggregator_embedding is None:
            self.load_aggregator_embedding()


def _load_model(device=None):
    if not device:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aggregator_model = get_aggregator_model(device=device)
    aggregator_model.to(device)
    aggregator_model.eval()
    aggregator_model.requires_grad_(False)  # inference only: autograd never records the aggregator's work
    return aggregator_model


def _load_res_model(device=None, max_unsplit=None):
    if not device:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return get_residue_model(device, max_unsplit)
