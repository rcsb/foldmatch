import logging

import pandas as pd

from foldmatch.dataset.structure_rows import StructureRowsDataset
from foldmatch.dataset.utils import STRUCTURE_LIST_DEFAULT_NAME, get_structure_location, list_source, \
    read_structure_list, refuse_repeated_names, refuse_shared_names
from foldmatch.types.api_types import StructureLocation, StructureFormat, SrcLocation, FileOrStreamTuple
from foldmatch.utils.data import stringio_from_url
from foldmatch.structural.records import chain_geometry
from foldmatch.utils.esm.chain_parser import parse_chain
from foldmatch.utils.structure_parser import protein_chain_iter
from foldmatch.utils.structure_provider import StructureProvider

logger = logging.getLogger(__name__)

class EsmProtFromStructure(StructureRowsDataset):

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
            geometry: bool = False,
    ):
        super().__init__()
        self.min_res_n = min_res_n
        # Also yield each chain's geometry (foldmatch.structural.records.ChainGeometry), for structure records.
        self.geometry = bool(geometry)
        self.src_location = src_location
        self.structure_format = structure_format
        self.__structure_provider = structure_provider if structure_provider is not None else StructureProvider()
        self.data = pd.DataFrame()
        self.__load_stream(src_stream)

    def __load_stream(self, src_stream):
        # The structure list, whose columns are COLUMNS: a row of more than 3 fields is refused, a missing or empty
        # embedding name is the structure name, and an embedding name given to more than one row is refused
        self.data = read_structure_list(src_stream, self.src_location)
        refuse_shared_names(self.data, EsmProtFromStructure.STREAM_NAME_ATTR, EsmProtFromStructure.STREAM_ATTR)
        refuse_repeated_names(self.data, list_source(src_stream, self.src_location, "structure list"),
                              STRUCTURE_LIST_DEFAULT_NAME)

    def __iter__(self):
        # This rank's and this worker's structures
        for idx, row in self._rows().iterrows():
            src_name = row[EsmProtFromStructure.STREAM_NAME_ATTR]
            src_structure = row[EsmProtFromStructure.STREAM_ATTR]
            item_name = row[EsmProtFromStructure.ITEM_NAME_ATTR]

            # Load structure once
            structure = self.__structure_provider.get_structure(
                src_name=src_name,
                src_structure=stringio_from_url(src_structure, self.structure_format) if get_structure_location(src_structure) == StructureLocation.remote else src_structure,
                structure_format=self.structure_format
            )

            # Each protein chain of the structure once, its pieces joined
            for atom_ch in protein_chain_iter(structure, self.min_res_n):
                chain_id = atom_ch.chain_id[0]
                geometry = None
                try:
                    chain, protein_chain = parse_chain(atom_ch)
                    if self.geometry:
                        # Keyed by residue: each row's residue number and insertion code, from the parse
                        geometry = chain_geometry(chain, str(chain_id))
                except Exception as e:
                    raise IOError(f"Error while creating ESMProtein from structure chain {src_name}.{chain_id}: {e}")

                if len(protein_chain) == 0:
                    raise IOError(f"No atoms were found in structure chain {src_name}.{chain_id}")

                if self.geometry:
                    yield protein_chain, f"{item_name}.{chain_id}", geometry
                else:
                    yield protein_chain, f"{item_name}.{chain_id}"
