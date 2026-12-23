from foldmatch.utils.structure_parser import get_assembly_chains, get_protein_chains_from_src, get_structure_from_src


class StructureProvider:
    """The last structure read, kept so that consecutive requests for it (one per chain of an entry) read the file
    once. It is keyed by the source name, the format, the assembly and whether the file's entities were read too
    (get_structure_from_src's entities: then what is kept is the pair (AtomArray, EntityInfo), from one read): two
    assemblies of one entry are two structures. The last ProteinChains of get_protein_chains and the last chain IDs of
    get_assembly_chains are kept apart, in the same way: they are read without building an assembly.

    A source may be given lazily, as a callable that takes no argument and returns the path or stream to read (a
    download): it is called only when what is asked for is not kept, and the stream it returned is kept too, keyed
    by the source name and the format, so that the other assemblies of that entry are read from it rather than
    downloaded again. Only the last of each is kept.

    What is kept is dropped when the provider is pickled (sent to a DataLoader worker): each copy keeps its own, and a
    stream need not be pickled."""

    def __init__(self):
        self.__cached = None
        self.__proteins = None
        self.__chains = None
        self.__source = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_StructureProvider__cached"] = None
        state["_StructureProvider__proteins"] = None
        state["_StructureProvider__source"] = None
        state["_StructureProvider__chains"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def get_structure(
        self,
        src_name,
        src_structure,
        structure_format="mmcif",
        *,
        assembly_id=None,
        entities=False
    ):
        """get_structure_from_src(src_structure, structure_format, assembly_id=assembly_id, entities=entities) of
        src_name: the AtomArray, or with entities the pair (AtomArray, EntityInfo); read once for consecutive equal
        requests."""
        key = (src_name, structure_format, assembly_id, bool(entities))
        cached = self.__cached
        if cached is None or cached[0] != key:
            cached = (key, get_structure_from_src(
                src_structure=self.get_source(src_name, src_structure, structure_format),
                structure_format=structure_format,
                assembly_id=assembly_id,
                entities=bool(entities)
            ))
            self.__cached = cached
        return cached[1]

    def get_protein_chains(self, src_name, src_structure, structure_format="mmcif", *, assembly_id=None, min_res_n=0,
                           entities=False):
        """get_protein_chains_from_src(src_structure, structure_format, assembly_id=assembly_id, min_res_n=min_res_n,
        entities=entities) of src_name: the ProteinChains, which make an assembly's copies one at a time; read once
        for consecutive equal requests."""
        key = (src_name, structure_format, assembly_id, min_res_n, bool(entities))
        if self.__proteins is None or self.__proteins[0] != key:
            self.__proteins = None  # the previous structure is let go before the next one
            self.__proteins = (key, get_protein_chains_from_src(
                self.get_source(src_name, src_structure, structure_format),
                structure_format,
                assembly_id=assembly_id,
                min_res_n=min_res_n,
                entities=bool(entities)
            ))
        return self.__proteins[1]

    def get_assembly_chains(self, src_name, src_structure, structure_format="mmcif", *, assembly_id, min_res_n=0):
        """get_assembly_chains(src_structure, structure_format, assembly_id=assembly_id, min_res_n=min_res_n) of
        src_name: the chain IDs alone, which need neither the assembly nor the structure kept here; read once for
        consecutive equal requests."""
        key = (src_name, structure_format, assembly_id, min_res_n)
        if self.__chains is None or self.__chains[0] != key:
            self.__chains = (key, get_assembly_chains(
                self.get_source(src_name, src_structure, structure_format),
                structure_format,
                assembly_id=assembly_id,
                min_res_n=min_res_n
            ))
        return self.__chains[1]

    def get_source(self, src_name, src_structure, structure_format="mmcif"):
        """The path or stream to read src_name from: src_structure itself, unless it is a callable, whose result is
        kept for the next request for src_name in this format (the structure reader reads a stream from its start)."""
        if not callable(src_structure):
            return src_structure
        key = (src_name, structure_format)
        if self.__source is None or self.__source[0] != key:
            self.__source = None  # the previous download is let go before the next one
            self.__source = (key, src_structure())
        return self.__source[1]
