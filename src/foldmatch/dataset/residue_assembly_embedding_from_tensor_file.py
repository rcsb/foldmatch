import argparse
import sys
from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset, DataLoader

from foldmatch.dataset.utils import ASSEMBLY_LIST_DEFAULT_NAME, get_structure_location, list_source, \
    read_assembly_list, refuse_repeated_names, refuse_shared_names
from foldmatch.types.api_types import StructureLocation, StructureFormat, SrcLocation, ResEmbeddingFormat, \
    FileOrStreamTuple
from foldmatch.utils.data import stringio_from_url, concatenate_tensors
from foldmatch.utils.structure_parser import WHOLE_FILE_ASSEMBLY_ID, get_protein_chains
from foldmatch.utils.structure_provider import StructureProvider


class ResidueAssemblyEmbeddingFromTensorFile(Dataset):

    STREAM_NAME_ATTR = 'stream_name'
    STREAM_ATTR = 'stream'
    ASSEMBLY_ATTR = 'assembly_id'
    ITEM_NAME_ATTR = 'item_name'

    COLUMNS = [STREAM_NAME_ATTR, STREAM_ATTR, ASSEMBLY_ATTR, ITEM_NAME_ATTR]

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
        super().__init__()
        self.res_embedding_location = res_embedding_location
        self.src_location = src_location
        self.structure_format = structure_format
        self.min_res_n = min_res_n
        self.max_res_n = max_res_n
        self.res_embedding_format = res_embedding_format
        self.data = pd.DataFrame()
        self.__load_stream(src_stream)
        self.__structure_provider = structure_provider if structure_provider is not None else StructureProvider()

    def __load_stream(self, src_stream):
        # The assembly list, whose columns are COLUMNS: a row of more than 4 fields is refused, a missing or empty
        # embedding name is <structure name>-<assembly ID>, and an embedding name given to more than one row is refused
        self.data = read_assembly_list(src_stream, self.src_location)
        self.data = self.data.sort_values(by=self.data.columns[0])
        refuse_shared_names(self.data, ResidueAssemblyEmbeddingFromTensorFile.STREAM_NAME_ATTR,
                            ResidueAssemblyEmbeddingFromTensorFile.STREAM_ATTR)
        refuse_repeated_names(self.data, list_source(src_stream, self.src_location, "assembly list"),
                              ASSEMBLY_LIST_DEFAULT_NAME)

    def __source(self, src_structure):
        # A URL is given lazily: the provider downloads it only if it holds neither its structure nor its file, so that
        # the chains or the assemblies of an entry, read one after the other, share one download
        if get_structure_location(src_structure) == StructureLocation.remote:
            return lambda: stringio_from_url(src_structure, self.structure_format)
        return src_structure

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src_name = self.data.iloc[idx][ResidueAssemblyEmbeddingFromTensorFile.STREAM_NAME_ATTR]
        src_structure = self.data.iloc[idx][ResidueAssemblyEmbeddingFromTensorFile.STREAM_ATTR]
        item_name = self.data.iloc[idx][ResidueAssemblyEmbeddingFromTensorFile.ITEM_NAME_ATTR]
        assembly_id = self._assembly_id(self.data.iloc[idx][ResidueAssemblyEmbeddingFromTensorFile.ASSEMBLY_ATTR],
                                        item_name)
        structure = self.__structure_provider.get_structure(
            src_name=src_name,
            src_structure=self.__source(src_structure),
            structure_format=self.structure_format,
            assembly_id=assembly_id
        )
        residue_embedding_files = [
            f"{self.res_embedding_location}/{src_name}.{ch}.{self.res_embedding_format.value}" for ch in get_protein_chains(structure, self.min_res_n)
        ]
        if len(residue_embedding_files) == 0:
            key = WHOLE_FILE_ASSEMBLY_ID if assembly_id is None else assembly_id
            raise ValueError(f"No chains found for {src_name}-{key} in structure {src_structure}.")
        return concatenate_tensors(residue_embedding_files, self.max_res_n, res_embedding_format=self.res_embedding_format), item_name

    def _assembly_id(self, assembly_id, item_name):
        """The assembly a row reads: its assembly ID as listed (None = the whole file, for a subclass's rows only)."""
        return assembly_id


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--file_list', type=argparse.FileType('r'), required=True)
    parser.add_argument('--res_embeddings_path', required=True)
    args = parser.parse_args()

    dataset = ResidueAssemblyEmbeddingFromTensorFile(
        src_stream=args.file_list,
        res_embedding_location=args.res_embeddings_path,
        src_location=SrcLocation.file,
        structure_format=StructureFormat.bciff
    )

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        collate_fn=lambda _: _
    )

    for _batch in dataloader:
        print(_batch)
