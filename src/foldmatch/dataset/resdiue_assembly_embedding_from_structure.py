import sys
from pathlib import Path

from tqdm import tqdm

from foldmatch.dataset.residue_assembly_embedding_from_tensor_file import ResidueAssemblyEmbeddingFromTensorFile
from foldmatch.dataset.utils import STRUCTURE_LIST_DEFAULT_NAME, get_structure_location, list_source, \
    read_structure_list, refuse_repeated_names, refuse_shared_names
from foldmatch.types.api_types import SrcLocation, StructureLocation, StructureFormat, ResEmbeddingFormat, \
    FileOrStreamTuple
from foldmatch.utils.data import stringio_from_url
from foldmatch.utils.structure_parser import WHOLE_FILE_ASSEMBLY_ID, assembly_ids
from foldmatch.utils.structure_provider import StructureProvider


class ResidueAssemblyDatasetFromStructure(ResidueAssemblyEmbeddingFromTensorFile):
    """The assembly embeddings of each assembly of each structure, from its chains' stored residue embeddings: one item
    per assembly the file lists, <name>-<assembly ID>, or, for a file that lists none, one item for the whole file,
    <name>-0 (WHOLE_FILE_ASSEMBLY_ID), read without an assembly."""

    STREAM_NAME_ATTR = 'stream_name'
    STREAM_ATTR = 'stream'
    ITEM_NAME_ATTR = 'item_name'

    COLUMNS = [STREAM_NAME_ATTR, STREAM_ATTR, ITEM_NAME_ATTR]

    def __init__(
            self,
            src_stream: FileOrStreamTuple,
            res_embedding_location: Path,
            src_location: SrcLocation = SrcLocation.file,
            structure_format: StructureFormat = StructureFormat.mmcif,
            min_res_n: int = 0,
            max_res_n: int = sys.maxsize,
            res_embedding_format: ResEmbeddingFormat = ResEmbeddingFormat.pt,
            structure_provider: StructureProvider = None
    ):
        self.src_location = src_location
        self.structure_format = structure_format
        self.min_res_n = min_res_n
        self.max_res_n = max_res_n
        # One provider for the listing of the assemblies and the reading of each: the last file downloaded to list its
        # assemblies is not downloaded again to read them
        structure_provider = structure_provider if structure_provider is not None else StructureProvider()
        # The item names of the whole-file rows: their assembly ID column holds WHOLE_FILE_ASSEMBLY_ID, and they are
        # read without an assembly (an assembly list row "0" still means assembly "0")
        self.__whole_file = set()
        super().__init__(
            src_stream=self.__get_assemblies(src_stream, structure_provider),
            res_embedding_location=res_embedding_location,
            src_location=SrcLocation.stream,
            structure_format=structure_format,
            min_res_n=min_res_n,
            max_res_n=max_res_n,
            res_embedding_format=res_embedding_format,
            structure_provider=structure_provider
        )

    def __get_assemblies(self, src_stream, structure_provider):
        assemblies = []
        # The structure list, whose columns are COLUMNS: a row of more than 3 fields is refused, a missing or empty
        # embedding name is the structure name, and an embedding name given to more than one row is refused
        data = read_structure_list(src_stream, self.src_location)
        data = data.sort_values(by=data.columns[0])
        refuse_shared_names(data, ResidueAssemblyDatasetFromStructure.STREAM_NAME_ATTR,
                            ResidueAssemblyDatasetFromStructure.STREAM_ATTR)
        refuse_repeated_names(data, list_source(src_stream, self.src_location, "structure list"),
                              STRUCTURE_LIST_DEFAULT_NAME)
        progress = tqdm(data.iterrows(), total=len(data), desc="Loading structures")
        for idx, row in progress:
            src_name = row[ResidueAssemblyDatasetFromStructure.STREAM_NAME_ATTR]
            src_structure = row[ResidueAssemblyDatasetFromStructure.STREAM_ATTR]
            progress.set_postfix_str(src_structure)
            structure = structure_provider.get_source(
                src_name,
                (lambda: stringio_from_url(src_structure, self.structure_format)) if get_structure_location(src_structure) == StructureLocation.remote else src_structure,
                self.structure_format
            )
            item_name = row[ResidueAssemblyDatasetFromStructure.ITEM_NAME_ATTR]
            ids = assembly_ids(structure=structure, structure_format=self.structure_format)
            if not ids:
                self.__whole_file.add(f"{item_name}-{WHOLE_FILE_ASSEMBLY_ID}")
            for assembly_id in (ids or (WHOLE_FILE_ASSEMBLY_ID,)):
                assemblies.append((src_name, src_structure, str(assembly_id), f"{item_name}-{assembly_id}"))

        return tuple(assemblies)

    def _assembly_id(self, assembly_id, item_name):
        # A whole-file row is read without an assembly
        return None if item_name in self.__whole_file else assembly_id
