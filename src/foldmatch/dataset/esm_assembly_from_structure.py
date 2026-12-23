import logging

import pandas as pd

from foldmatch.dataset.structure_rows import StructureRowsDataset
from foldmatch.dataset.utils import STRUCTURE_LIST_DEFAULT_NAME, get_structure_location, list_source, \
    read_structure_list, refuse_repeated_names, refuse_shared_names
from foldmatch.types.api_types import StructureLocation, StructureFormat, SrcLocation, FileOrStreamTuple
from foldmatch.structural.failures import chain_label
from foldmatch.structural.records import assembly_chains
from foldmatch.utils.data import stringio_from_url
from foldmatch.utils.esm.chain_parser import parse_chain
from foldmatch.utils.structure_parser import WHOLE_FILE_ASSEMBLY_ID, assembly_ids
from foldmatch.utils.structure_provider import StructureProvider

logger = logging.getLogger(__name__)

class EsmAssemblyFromStructure(StructureRowsDataset):
    """The ESM3 inputs of each assembly of each structure: one item per assembly the file lists, <name>-<assembly ID>,
    or, for a file that lists none, one item for the whole file, <name>-0 (WHOLE_FILE_ASSEMBLY_ID, the id a query of
    the whole file gets).

    Plain (records False): (the ESMProteins of the assembly's protein chains of at least min_res_n residues, in
    order, item name). With max_res_n > 0, only the chains that AssemblyCompleteModule embeds with that max_res_n:
    none is made after the one whose ESM3 rows (its residues, BOS and EOS) take the assembly over it.

    With records (an assembly structure-record or code-file pass): (every protein chain of the assembly as
    (ESMProtein, AssemblyChainInfo) — foldmatch.structural.records.assembly_chains, whose embedded flag marks the
    chains of at least min_res_n residues, those of the plain item —, item name); max_res_n must be 0.

    An assembly without such a chain is skipped with a warning in both modes; a chain whose ESM3 input cannot be made
    stops the pass (IOError naming the item and the chain).

    The copies of an assembly are made one at a time, not the whole assembly (get_protein_chains_from_src, which says
    when it is built)."""

    STREAM_NAME_ATTR = 'stream_name'
    STREAM_ATTR = 'stream'
    ITEM_NAME_ATTR = 'item_name'

    COLUMNS = [STREAM_NAME_ATTR, STREAM_ATTR, ITEM_NAME_ATTR]

    def __init__(
            self,
            src_stream: FileOrStreamTuple,
            src_location: SrcLocation = SrcLocation.file,
            structure_format: StructureFormat = StructureFormat.mmcif,
            min_res_n: int = 0,
            structure_provider: StructureProvider = None,
            records: bool = False,
            max_res_n: int = 0
    ):
        super().__init__()
        if records and max_res_n != 0:
            raise ValueError("an assembly record pass keeps every chain: max_res_n must be 0 (no truncation)")
        self.min_res_n = min_res_n
        self.max_res_n = max_res_n
        # Every protein chain with its record info (assembly_chains), for structure records and code files
        self.records = bool(records)
        self.src_location = src_location
        self.structure_format = structure_format
        self.__structure_provider = structure_provider if structure_provider is not None else StructureProvider()
        self.data = pd.DataFrame()
        self.__load_stream(src_stream)

    def __load_stream(self, src_stream):
        # The structure list, whose columns are COLUMNS: a row of more than 3 fields is refused, a missing or empty
        # embedding name is the structure name, and an embedding name given to more than one row is refused
        self.data = read_structure_list(src_stream, self.src_location)
        refuse_shared_names(self.data, EsmAssemblyFromStructure.STREAM_NAME_ATTR, EsmAssemblyFromStructure.STREAM_ATTR)
        refuse_repeated_names(self.data, list_source(src_stream, self.src_location, "structure list"),
                              STRUCTURE_LIST_DEFAULT_NAME)

    def __iter__(self):
        # This rank's and this worker's structures
        for idx, row in self._rows().iterrows():
            src_name = row[EsmAssemblyFromStructure.STREAM_NAME_ATTR]
            src_structure = row[EsmAssemblyFromStructure.STREAM_ATTR]
            item_name = row[EsmAssemblyFromStructure.ITEM_NAME_ATTR]

            src = stringio_from_url(src_structure, self.structure_format) if get_structure_location(src_structure) == StructureLocation.remote else src_structure
            # The assemblies the file lists; a file that lists none is one whole-file assembly (A1)
            for assembly_id in (assembly_ids(structure=src, structure_format=self.structure_format) or (None,)):
                entry = f"{item_name}-{WHOLE_FILE_ASSEMBLY_ID if assembly_id is None else assembly_id}"
                protein_chains = self.__structure_provider.get_protein_chains(
                    src_name=src_name,
                    src_structure=src,
                    structure_format=self.structure_format,
                    assembly_id=assembly_id,
                    min_res_n=0 if self.records else self.min_res_n,  # a record pass keeps every chain
                    entities=self.records
                )
                chains = self.__record_chains(protein_chains, src_name, entry) if self.records \
                    else self.__chains(protein_chains, src_name)
                del protein_chains  # so that the provider can let it go before the next one is read
                if not chains:
                    logger.warning(f"Assembly {entry} has no protein chain of at least "
                                   f"{self.min_res_n} residues: skipped")
                    continue
                yield chains, entry

    def __chains(self, protein_chains, src_name):
        protein_chain_list = []
        rows = 0
        # Each protein chain of the assembly, from its own atoms: the copies of a chain share its chain ID
        for atom_ch, _ in protein_chains:
            chain_id = atom_ch.chain_id[0]
            try:
                _, protein_chain = parse_chain(atom_ch)
            except Exception as e:
                raise IOError(f"Error while creating ESMProtein from structure chain {src_name}.{chain_id}: {e}")

            if len(protein_chain) == 0:
                raise IOError(f"No atoms were found in structure chain {src_name}.{chain_id}")
            protein_chain_list.append(protein_chain)
            rows += len(protein_chain) + 2
            if 0 < self.max_res_n < rows:
                break  # AssemblyCompleteModule stops here too
        return protein_chain_list

    def __record_chains(self, protein_chains, src_name, entry):
        # Every protein chain (A2), [] if none reaches min_res_n (the entry would have no embedding)
        try:
            chains = assembly_chains(protein_chains, protein_chains.entities, self.min_res_n)
        except MemoryError:
            raise
        except Exception as e:
            # assembly_chains names the chain
            raise IOError(f"Error while creating the ESM3 input of {entry}: {e}") from e
        for protein, info in chains:
            if len(protein) == 0:
                raise IOError(f"No atoms were found in structure chain "
                              f"{src_name}.{chain_label(info.geometry.name, info.copy)} of {entry}")
        return chains if any(info.embedded for _, info in chains) else []
