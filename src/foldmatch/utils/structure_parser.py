import gzip
import hashlib
import os
import zlib
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Tuple

import numpy as np
from biotite import DeserializationError, InvalidFileError
from biotite.file import is_binary, is_text
from biotite.structure import filter_amino_acids, filter_polymer, get_chain_starts, get_residue_count, \
    filter_peptide_backbone, residue_iter, BadStructureError
from biotite.structure.io.pdb import PDBFile, get_structure as get_pdb_structure, get_assembly as get_pdb_assembly, list_assemblies as list_pdb_assemblies
from biotite.structure.io.pdbx import CIFFile, get_structure, get_assembly, BinaryCIFFile, list_assemblies
# biotite's own reading of an assembly's generator records (biotite is pinned), for get_protein_chains_from_src
from biotite.structure.io.pdbx.convert import _parse_operation_expression
from biotite.structure.transform import AffineTransformation

from foldmatch.errors import InternalError, RefusalError

STRUCTURE_FORMATS = ("mmcif", "pdb", "binarycif")

#: The assembly ID of a whole-file entry: a file that lists no assemblies is one assembly entry, <stem>-0, in every
#: assembly build, as a query of a whole file is (fm-search query structure without --assembly-id).
WHOLE_FILE_ASSEMBLY_ID = "0"
#: The entity id the research record builder gave a chain no entity category names (prep_embed.py:142). FoldMatch
#: gives such a chain its entity_seq_id instead (EntityInfo.chain_entity); an entity id or a canonical sequence that
#: is a masked value is read as absent.
UNKNOWN_ENTITY = "?"
# The values biotite reads for a masked mmCIF/BinaryCIF field ('.' inapplicable, '?' missing), and an empty one: none
# of them names an entity or a sequence
_MASKED = (".", UNKNOWN_ENTITY, "")


def entity_seq_id(sequence: str) -> str:
    """The id of a sequence: "s" + the first 12 hex digits of the SHA-1 of its UTF-8 bytes (prep_embed.py:144)."""
    return "s" + hashlib.sha1(sequence.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class EntityInfo:
    """A structure file's entity categories, read as the research record builder read them (prep_embed.py:32-51), from
    the same read as the structure (get_structure_from_src(..., entities=True)):

    * asym_entity: label_asym_id -> entity id, from struct_asym (a repeated id keeps its last row), then, for the
      label_asym_ids it does not name, atom_site's first named label_entity_id over all its rows;
    * entity_sequence: entity id -> entity_poly's canonical one-letter sequence (pdbx_seq_one_letter_code_can, else
      pdbx_seq_one_letter_code), whitespace removed;
    * from_file: False for PDB input, which has no entity categories (both maps empty).

    A masked value ('.', '?') or an empty one names no entity and no sequence: it is left out of both maps (DESIGN
    X41; research read them as names). This covers entity ids too (a W1 extension of X41's sequence rule): a masked
    struct_asym entity_id leaves the chain to atom_site, and masked atom_site label_entity_id rows are skipped, so the
    first named one wins; a chain only masked values name is unnamed (entity = entity_seq_id). Plain dicts: picklable."""
    asym_entity: Mapping[str, str]
    entity_sequence: Mapping[str, str]
    from_file: bool

    def chain_entity(self, chain_id: str, sequence: str) -> Tuple[str, str]:
        """(entity, entity_seq_id) of the protein chain chain_id whose ESM3 input sequence is sequence: entity groups
        the copies of a molecule (orbits), entity_seq_id says which chains hold the same molecule (step 1, identity).

        mmCIF/BinaryCIF: entity = the chain's entity id, entity_seq_id = entity_seq_id(the entity's canonical
        sequence), or entity_seq_id(sequence) for an entity entity_poly gives none (prep_embed.py:142-144). A chain no
        category names, and every chain of a PDB file: entity = entity_seq_id = entity_seq_id(sequence)."""
        entity = self.asym_entity.get(chain_id) if self.from_file else None
        if entity is None:
            eid = entity_seq_id(sequence)
            return eid, eid
        return entity, entity_seq_id(self.entity_sequence.get(entity) or sequence)


_NO_ENTITIES = EntityInfo({}, {}, False)

# What reading a file that is not a valid structure file of its format raises, in the calls made under _refusing alone
# (biotite's readers and the decompression and decoding below them). Measured on biotite 1.7.1 with truncated,
# byte-flipped and line-edited mmCIF, PDB and BinaryCIF files, and with damaged assembly records: biotite's own errors;
# ValueError (a number or hybrid-36 string that does not parse, no data block, invalid UTF-8, msgpack's unpack errors,
# all ValueErrors); OverflowError (an integer too large for its column); KeyError (a missing column, an unknown
# assembly ID); IndexError (an incomplete REMARK 300 in a PDB file); and, for .gz files, gzip's, zlib's and EOFError.
# Anything else (TypeError, AttributeError, MemoryError, an OSError other than a bad gzip stream) is not taken as the
# file's fault: it propagates unchanged.
_MALFORMED = (
    InvalidFileError, DeserializationError, BadStructureError,
    ValueError, LookupError, OverflowError,
    gzip.BadGzipFile, zlib.error, EOFError,
)
# A BinaryCIF file is msgpack, which biotite indexes without checking what it unpacked to: a file that unpacks to a
# value of another shape (a single byte unpacks to a number; a list; a map without its data blocks) raises TypeError
# or AttributeError. For binarycif these are the file's fault too: the stream's mode, the other source of a TypeError,
# is checked before the read (_check_source).
_MALFORMED_BINARYCIF = _MALFORMED + (TypeError, AttributeError)


def get_structure_from_src(
        src_structure,
        structure_format="mmcif",
        *,
        assembly_id=None,
        entities=False
):
    """The structure (its first model) of a file, or of its assembly assembly_id: an AtomArray, in an assembly with
    each copy of a chain numbered by its sym_id. With entities, (AtomArray, EntityInfo): the file's entity categories,
    from the same read of the source (PDB input: an EntityInfo without entities, from_file False).

    src_structure is a path (a str or a PathLike, decompressed if it ends in .gz) or an open stream, text for mmcif and
    pdb, binary for binarycif; a seekable stream is read from its start. assembly_id is a str.

    A file that is not a valid structure file of that format (malformed, truncated, of another format, without that
    assembly) is refused: RefusalError (a ValueError), with biotite's error as its __cause__. Everything else
    propagates unchanged, so that it is not mistaken for the input's fault: ValueError for an unknown
    structure_format; TypeError for a stream of the wrong mode, bytes, a str holding a file's content or an
    assembly_id that is not a str; OSError from opening a path (FileNotFoundError, PermissionError); MemoryError;
    InternalError for a failure in FoldMatch's own processing."""
    structure_format = _check_format(structure_format)
    _check_source(src_structure, structure_format)
    _check_assembly_id(assembly_id)
    with _opened(src_structure, structure_format) as src, _refusing("structure", src_structure, structure_format):
        # biotite's calls alone: only what they raise can be the file's fault
        if structure_format == "pdb":
            if assembly_id is None:
                structure = get_pdb_structure(PDBFile.read(src), model=1)
            else:
                structure = get_pdb_assembly(_IndexedPDBFile.read(src), assembly_id=assembly_id, model=1)
        else:
            cif_file = (CIFFile if structure_format == "mmcif" else BinaryCIFFile).read(src)
            if assembly_id is None:
                structure = get_structure(cif_file, model=1, use_author_fields=False)
            else:
                structure = get_assembly(cif_file, assembly_id=assembly_id, model=1, use_author_fields=False)
            # A malformed entity category is the file's fault too
            info = _entity_info(cif_file.block) if entities else None

    if structure_format == "pdb" and assembly_id is not None:
        structure = _number_pdb_copies(structure)
    if not entities:
        return structure
    return structure, (_NO_ENTITIES if structure_format == "pdb" else info)


def protein_chain_iter(structure, min_res_n=0, chain_id=None):
    """Each protein chain of the structure, in order, as one AtomArray. A protein chain is the amino-acid atoms of the
    chain_iter pieces with one chain ID (in an assembly, of one copy: one sym_id), joined in file order, without the
    pieces whose amino acids are all HETATM records if it has amino acids in ATOM records; it counts if they hold
    polymer amino-acid residues, at least min_res_n of them. With chain_id, the protein chains of that chain ID alone,
    reading only its pieces."""
    return (atom_ch for atom_ch, _ in protein_chains_with_sizes(structure, min_res_n, chain_id))


def protein_chains_with_sizes(structure, min_res_n=0, chain_id=None):
    """protein_chain_iter's protein chains, each with its size: (AtomArray, the number of polymer amino-acid residues
    that min_res_n is tested against, counted piece by piece and summed over the pieces kept)."""
    return ((structure[atoms], size) for atoms, size in _protein_chain_atoms(structure, min_res_n, chain_id))


def get_protein_chains(structure, min_res_n=0):
    """The chain ID of each protein chain of the structure (protein_chain_iter): in an assembly, once per copy."""
    return tuple(str(atom_ch.chain_id[0]) for atom_ch in protein_chain_iter(structure, min_res_n))


class ProteinChains:
    """The protein chains (protein_chain_iter) of a structure file, or of one of its assemblies with one per copy, as
    get_protein_chains_from_src reads them: how many there are and their sizes are known before the atoms of any copy
    are made. (Where it leaves the assembly to biotite, PDB input for one, the structure held is the built assembly.)

    * names, sizes: each chain's ID and its number of residues (protein_chains_with_sizes), in order;
    * iterating gives protein_chains_with_sizes's pairs (AtomArray, size), any number of times. The atoms of a copy
      are made when it is reached, and not kept: the memory is that of the file's own atoms, whatever the number of
      copies;
    * entities: the file's EntityInfo, if it was asked for."""

    def __init__(self, structure, runs, entities=None):
        # runs: (copy number, the operation to apply, the atoms it is applied to, [(name, size, atoms)]) of each run of
        # chains that one operation makes, in order; atoms are indices in structure. Without an operation (None), the
        # chains are structure's own, whose sym_id, if any, is there already
        self.__structure = structure
        self.__runs = [run for run in runs if run[3]]
        self.names = tuple(name for *_, chains in self.__runs for name, _, _ in chains)
        self.sizes = tuple(size for *_, chains in self.__runs for _, size, _ in chains)
        self.entities = entities

    def __len__(self):
        return len(self.names)

    def __iter__(self):
        for copy, operation, moved, chains in self.__runs:
            if operation is not None:
                # On all the atoms that biotite's get_assembly applies it to at once, step by step: the same numbers
                coord = self.__structure.coord[moved]
                for transformation in operation:
                    coord = transformation.apply(coord)
                placed = np.empty_like(self.__structure.coord)
                placed[moved] = coord
            for _, size, atoms in chains:
                atom_ch = self.__structure[atoms]
                if operation is not None:
                    atom_ch.coord = placed[atoms]
                    atom_ch.set_annotation("sym_id", np.full(len(atoms), copy))
                yield atom_ch, size


def get_protein_chains_from_src(src_structure, structure_format="mmcif", *, assembly_id=None, min_res_n=0,
                                chain_id=None, entities=False):
    """The ProteinChains of get_structure_from_src(src_structure, structure_format, assembly_id=assembly_id): what
    protein_chains_with_sizes(structure, min_res_n, chain_id) gives, the same atoms bit for bit in the same order, and
    the same errors, without building the assembly, whose copies of a capsid can be 60 times its file's atoms.

    mmCIF/BinaryCIF: the chains are read from the file's own atoms, and listed once per copy as the assembly's records
    say (_assembly_runs). The assembly is built for PDB input and for records that _assembly_runs leaves to biotite.
    assembly_id None is the whole file. With entities, the file's EntityInfo is read too (ProteinChains.entities)."""
    structure_format = _check_format(structure_format)
    runs = info = None
    if structure_format == "pdb" or assembly_id is None:
        structure = get_structure_from_src(src_structure, structure_format, assembly_id=assembly_id, entities=entities)
        if entities:
            structure, info = structure
    else:
        _check_source(src_structure, structure_format)
        _check_assembly_id(assembly_id)
        with _opened(src_structure, structure_format) as src, _refusing("structure", src_structure, structure_format):
            cif_file = (CIFFile if structure_format == "mmcif" else BinaryCIFFile).read(src)
            runs = _assembly_runs(cif_file.block, assembly_id)
            if runs is not None:
                # As biotite's get_assembly reads it
                structure = get_structure(cif_file, model=1, extra_fields=["label_asym_id"], use_author_fields=False)
                if not (np.array_equal(structure.chain_id, structure.label_asym_id)
                        and np.isin(structure.chain_id, list(frozenset().union(*(run[3] for run in runs)))).any()):
                    runs = None
            if runs is None:
                structure = get_assembly(cif_file, assembly_id=assembly_id, model=1, use_author_fields=False)
            else:
                structure.del_annotation("label_asym_id")
            info = _entity_info(cif_file.block) if entities else None
    if runs is None:
        return ProteinChains(structure, [(None, None, None, _named_chains(structure, min_res_n, chain_id))], info)

    atoms_of = {}
    chains_of = {}
    for _, _, row, together in runs:
        for asym_ids in (row, together):
            if asym_ids not in atoms_of:
                atoms_of[asym_ids] = np.flatnonzero(np.isin(structure.chain_id, list(asym_ids)))
        if together not in chains_of:
            # Their atoms alone, as in the assembly: pieces of a chain that another chain's atoms separate in the file
            # are one piece where that chain is not
            atoms = atoms_of[together]
            chains_of[together] = [(name, size, atoms[chain]) for name, size, chain in _named_chains(
                structure[atoms], min_res_n, chain_id)] if len(atoms) else []
    return ProteinChains(structure, [(copy, operation, atoms_of[row], chains_of[together])
                                     for copy, operation, row, together in runs], info)


def get_assembly_chains(src_structure, structure_format="mmcif", *, assembly_id, min_res_n=0):
    """get_protein_chains of get_structure_from_src(src_structure, structure_format, assembly_id=assembly_id): the same
    chain IDs in the same order, and the same errors, without building the assembly (get_protein_chains_from_src, which
    says when it is built)."""
    return get_protein_chains_from_src(src_structure, structure_format, assembly_id=assembly_id,
                                       min_res_n=min_res_n).names


def get_assemblies(structure, structure_format="mmcif"):
    """The assembly IDs of a file (a path or a stream, as get_structure_from_src reads it), in file order. A file that
    is not a valid structure file of that format, or lists no assemblies, is refused (RefusalError); other errors
    propagate unchanged, as get_structure_from_src's do."""
    structure_format = _check_format(structure_format)
    _check_source(structure, structure_format)
    with _opened(structure, structure_format) as src, _refusing("assemblies", structure, structure_format):
        if structure_format == "pdb":
            return tuple(list_pdb_assemblies(PDBFile.read(src)))
        cif_file = (CIFFile if structure_format == "mmcif" else BinaryCIFFile).read(src)
        return tuple(list_assemblies(cif_file).keys())


def assembly_ids(structure, structure_format="mmcif"):
    """The assembly IDs a file (a path or a stream, as get_structure_from_src reads it) lists, in file order; () for a
    valid file that lists none (mmCIF/BinaryCIF: no pdbx_struct_assembly category; PDB: no REMARK 300). A file that is
    not a valid structure file of that format is refused as get_assemblies refuses it."""
    structure_format = _check_format(structure_format)
    _check_source(structure, structure_format)
    with _opened(structure, structure_format) as src, _refusing("assemblies", structure, structure_format):
        if structure_format == "pdb":
            pdb_file = PDBFile.read(src)
            if pdb_file.get_remark(300) is None:
                return ()
            return tuple(list_pdb_assemblies(pdb_file))
        cif_file = (CIFFile if structure_format == "mmcif" else BinaryCIFFile).read(src)
        if "pdbx_struct_assembly" not in cif_file.block:
            return ()
        return tuple(list_assemblies(cif_file).keys())


def filter_residues(atom_ch):
    """The amino-acid atoms of a chain (a new AtomArray). The ESM3 input of a protein chain is made by
    :func:`foldmatch.utils.esm.chain_parser.parse_chain`."""
    return atom_ch[filter_amino_acids(atom_ch)]


def get_backbone_atoms(atom_ch):
    return np.array([(lambda x: [a.coord for a in x])(r) for r in  residue_iter(atom_ch[filter_peptide_backbone(atom_ch)])])


def _named_chains(structure, min_res_n, chain_id):
    # [(chain ID, size, atoms)] of protein_chains_with_sizes, without making any chain
    return [(str(structure.chain_id[atoms[0]]), size, atoms)
            for atoms, size in _protein_chain_atoms(structure, min_res_n, chain_id)]


def _protein_chain_atoms(structure, min_res_n=0, chain_id=None):
    # The atoms (their indices in structure) and the size of each protein chain of protein_chains_with_sizes
    starts = get_chain_starts(structure, add_exclusive_stop=True)
    if chain_id is None:
        yield from __chain_atoms(structure, starts, min_res_n)
        return
    # The atoms with that chain ID, cut where its pieces end (a selection alone would join pieces that other
    # chains' records separate): a few milliseconds on the largest structures
    selected = np.flatnonzero(structure.chain_id == chain_id)
    piece_start = np.zeros(structure.array_length() + 1, dtype=bool)
    piece_start[starts] = True
    for atoms, size in __chain_atoms(structure[selected], np.append(np.flatnonzero(piece_start[selected]),
                                                                    len(selected)), min_res_n):
        yield selected[atoms], size


def __chain_atoms(structure, starts, min_res_n):
    # _protein_chain_atoms of the structure whose chain_iter pieces start at starts (exclusive stop)
    aa = filter_amino_acids(structure)
    # The amino-acid atoms, and those of ATOM records, of every piece at once: the thousands of water and ligand pieces
    # of a large structure cost no Python loop
    n_aa = np.diff(np.concatenate(([0], np.cumsum(aa)))[starts])
    n_atom = np.diff(np.concatenate(([0], np.cumsum(aa & ~structure.hetero)))[starts])
    pieces = np.flatnonzero(n_aa > 0)
    keys = structure.chain_id[starts[pieces]].tolist()
    if "sym_id" in structure.get_annotation_categories():
        # In an assembly, each copy of a chain is a chain of its own: one sym_id (get_structure_from_src gives each copy
        # of a chain its own, in PDB files too)
        keys = list(zip(keys, structure.sym_id[starts[pieces]].tolist()))
    chains = {}
    for key, k in zip(keys, pieces.tolist()):
        chains.setdefault(key, []).append(k)
    # A piece whose amino acids are all HETATM records (a free amino-acid ligand) is left out if the chain has amino
    # acids in ATOM records, and a chain made only of HETATM amino acids keeps them all; the chains come in the order
    # of their first piece kept
    for kept in sorted(([k for k in ch if n_atom[k] > 0] or ch for ch in chains.values()), key=lambda kept: kept[0]):
        # Polymer amino-acid residues counted piece by piece, as each piece was counted before
        n_pol = 0
        for k in kept:
            piece = structure[starts[k]:starts[k + 1]]
            piece = piece[filter_polymer(piece)]
            n_pol += get_residue_count(piece[filter_amino_acids(piece)])
        if n_pol > 0 and n_pol >= min_res_n:
            yield np.concatenate([starts[k] + np.flatnonzero(aa[starts[k]:starts[k + 1]]) for k in kept]), n_pol


def _transformations(category):
    # biotite's _get_transformations, which reads every column again for each operation (seconds for 1,000)
    ids = category["id"].as_array(str)
    rotation = np.stack([np.stack([category[f"matrix[{i}][{j}]"].as_array(float) for j in (1, 2, 3)], axis=-1)
                         for i in (1, 2, 3)], axis=-2)
    translation = np.stack([category[f"vector[{i}]"].as_array(float) for i in (1, 2, 3)], axis=-1)
    return {name: AffineTransformation(np.zeros(3), rotation[k], translation[k]) for k, name in enumerate(ids)}


def _assembly_runs(block, assembly_id):
    """Each run of atoms of the assembly, in its order, as biotite's get_assembly makes it: (copy number, operation,
    row, chains), the operation as the AffineTransformations to apply one after another, row and chains the
    label_asym_ids (frozensets) of the generator row and of this run.

    Every generator row (pdbx_struct_assembly_gen) gives each of its chains one copy per operation, numbered (sym_id)
    from the copies that earlier rows gave that chain; then the atoms are sorted by copy number, those of one number by
    row, then by operation. None for records that are better left to biotite: those it refuses, so that it says why,
    and a chain listed twice in one row, whose copies it can number alike."""
    try:
        transformations = _transformations(block["pdbx_struct_oper_list"])
        generators = block["pdbx_struct_assembly_gen"]
        rows = [(asym_ids.split(","), _parse_operation_expression(operations)) for row_id, operations, asym_ids in zip(
            *(generators[column].as_array(str) for column in ("assembly_id", "oper_expression", "asym_id_list")))
            if row_id == assembly_id]
    except Exception:  # noqa: BLE001  (whatever it is, biotite's get_assembly meets it too)
        return None
    if not rows or any(len(set(asym_ids)) < len(asym_ids) for asym_ids, _ in rows) or any(
            step not in transformations for _, operations in rows for operation in operations for step in operation):
        return None
    runs = {}
    numbered = Counter()
    for asym_ids, operations in rows:
        # The chains that have as many copies so far get the same numbers in this row
        together = {}
        for asym_id in asym_ids:
            together.setdefault(numbered[asym_id], []).append(asym_id)
        numbered.update(dict.fromkeys(asym_ids, len(operations)))
        row = frozenset(asym_ids)
        together = [(first, frozenset(chains)) for first, chains in together.items()]
        for k, operation in enumerate(operations):
            operation = tuple(transformations[step] for step in operation)
            for first, chains in together:
                runs.setdefault(first + k, []).append((first + k, operation, row, chains))
    return [run for copy in sorted(runs) for run in runs[copy]]


def _entity_info(block) -> EntityInfo:
    # prep_embed.py:32-51 on the block the structure was read from, tolerant of absent pieces (where research raised a
    # KeyError, that source is skipped: equal results wherever research succeeded), masked values left out (X41)
    asym_entity = {}
    if "struct_asym" in block:
        category = block["struct_asym"]
        if "id" in category and "entity_id" in category:
            for asym, entity in zip(category["id"].as_array(str).tolist(),
                                    category["entity_id"].as_array(str).tolist()):
                if entity in _MASKED:
                    asym_entity.pop(asym, None)  # a later row of an id replaces an earlier one
                else:
                    asym_entity[asym] = entity
    if "atom_site" in block:
        category = block["atom_site"]
        if "label_asym_id" in category and "label_entity_id" in category:
            # The first named entity of each label_asym_id over all the rows (all models): research's setdefault loop,
            # without a Python loop over every atom
            asym = category["label_asym_id"].as_array(str)
            entity = category["label_entity_id"].as_array(str)
            named = ~np.isin(entity, _MASKED)
            asym, entity = asym[named], entity[named]
            _, first = np.unique(asym, return_index=True)
            for k in np.sort(first).tolist():
                asym_entity.setdefault(str(asym[k]), str(entity[k]))
    entity_sequence = {}
    if "entity_poly" in block:
        category = block["entity_poly"]
        column = next((c for c in ("pdbx_seq_one_letter_code_can", "pdbx_seq_one_letter_code") if c in category),
                      None)
        if "entity_id" in category and column is not None:
            for entity, sequence in zip(category["entity_id"].as_array(str).tolist(),
                                        category[column].as_array(str).tolist()):
                sequence = "".join(sequence.split())
                if sequence in _MASKED:
                    entity_sequence.pop(entity, None)
                else:
                    entity_sequence[entity] = sequence
    return EntityInfo(asym_entity, entity_sequence, True)


class _IndexedPDBFile(PDBFile):
    """A PDB file read for an assembly: its structure holds each atom's index in the asymmetric unit (au_index), which
    biotite's get_assembly keeps, as it builds the assembly from get_structure: the atoms of each REMARK 350 list, in
    file order, once for each of its operators."""

    def get_structure(self, *args, **kwargs):
        # biotite's reading, whose errors can be the file's fault (get_structure_from_src refuses them); then FoldMatch's
        # own step, which biotite's get_assembly runs from inside: a failure there is FoldMatch's, never the file's
        structure = super().get_structure(*args, **kwargs)
        with _internal("indexing the atoms of a PDB file's asymmetric unit"):
            structure.set_annotation("au_index", np.arange(structure.array_length()))
        return structure


def _number_pdb_copies(assembly):
    # biotite numbers the copies (sym_id) of each REMARK 350 list ('APPLY THE FOLLOWING TO CHAINS') from 0, so a chain
    # in two lists has two copies with one sym_id. The index in the asymmetric unit (_IndexedPDBFile) rises within a
    # copy, and two copies of a chain repeat its atoms, so it stops rising between them: counting where it stops gives
    # each copy of a chain a sym_id of its own (biotite's, in an assembly of one list)
    with _internal("numbering the copies of a PDB assembly"):
        starts = np.concatenate(([0], np.flatnonzero(np.diff(assembly.au_index) <= 0) + 1, [assembly.array_length()]))
        assembly.set_annotation("sym_id", np.repeat(np.arange(len(starts) - 1), np.diff(starts)))
        assembly.del_annotation("au_index")
    return assembly


def _check_format(structure_format):
    # A format FoldMatch does not read is the caller's error, not the file's: a plain ValueError, never a refusal
    value = getattr(structure_format, "value", structure_format)  # a StructureFormat, or its value
    if value not in STRUCTURE_FORMATS:
        raise ValueError(f"Unknown structure format {value!r}: expected one of {', '.join(STRUCTURE_FORMATS)}")
    return value


def _check_source(src, structure_format):
    # The caller's mistakes in the source, before any reading: so that a TypeError biotite raises while reading never
    # means one of them. bytes would reach biotite, which opens them as a path inside _refusing (BinaryCIF content
    # would be refused as "embedded null byte"); a str with line breaks that names no file is a file's content passed
    # by mistake, which open() would reject with the whole content in its message
    if isinstance(src, (bytes, bytearray, memoryview)):
        raise TypeError("A structure source is a path (a str or a PathLike) or an open stream, not bytes: wrap a "
                        "file's content in io.BytesIO or io.StringIO")
    if isinstance(src, str):
        if ("\n" in src or "\r" in src) and not os.path.exists(src):
            raise TypeError("A structure file's content was given where a path or an open stream is expected")
        return
    if isinstance(src, os.PathLike):
        return
    # A stream, of the mode its format is read in (biotite's own test, made here rather than during the read)
    if structure_format == "binarycif":
        if not is_binary(src):
            raise TypeError("A file opened in 'binary' mode is required for binarycif")
    elif not is_text(src):
        raise TypeError(f"A file opened in 'text' mode is required for {structure_format}")


def _check_assembly_id(assembly_id):
    # An assembly ID of another type would be refused as one the file does not have ('1' is not 1)
    if assembly_id is not None and not isinstance(assembly_id, str):
        raise TypeError(f"assembly_id must be a str, not {type(assembly_id).__name__}")


@contextmanager
def _opened(src, structure_format):
    # The stream to read: a path opened here (decompressed if it ends in .gz, whatever its case) and closed after the
    # read, or the caller's stream, rewound and left open. Opening a path is not reading the file: its OSError
    # (FileNotFoundError, PermissionError, IsADirectoryError) propagates unchanged, outside _refusing
    mode = "rb" if structure_format == "binarycif" else "rt"
    if isinstance(src, (str, os.PathLike)):
        path = os.fspath(src)
        opener = gzip.open if Path(path).suffix.lower() == ".gz" else open
        with opener(path, mode) as f:
            yield f
    else:
        _rewind(src)
        yield src


@contextmanager
def _refusing(action, src, structure_format):
    # What the file's reading raises because the file is not a valid structure file, as a refusal naming the source
    malformed = _MALFORMED_BINARYCIF if structure_format == "binarycif" else _MALFORMED
    try:
        yield
    except RefusalError:
        raise
    except DeserializationError as e:
        # biotite parses a block, a category or a column when it is first used, and wraps whatever that raises in a
        # DeserializationError, without a cause: the error underneath says whether the file is at fault
        underneath = _underneath(e)
        if isinstance(underneath, MemoryError):
            raise underneath
        if underneath is not None and not isinstance(underneath, malformed):
            raise
        raise _refusal(action, src, e) from e
    except malformed as e:
        raise _refusal(action, src, e) from e
    except BaseException as e:
        # biotite's PDB reader is Rust: a non-ASCII character across one of its fixed columns makes it panic, which
        # pyo3 raises as a PanicException, a BaseException that no "except Exception" catches
        if type(e).__name__ == "PanicException" and type(e).__module__ == "pyo3_runtime":
            raise _refusal(action, src, e) from e
        raise


def _refusal(action, src, error):
    return RefusalError(f"Error reading {action} from {_describe(src)}: {str(error) or type(error).__name__}")


def _underneath(error):
    # The first error under a chain of biotite's DeserializationErrors, or None if one of them is the first
    seen = set()
    while isinstance(error, DeserializationError) and id(error) not in seen:
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return error


@contextmanager
def _internal(step):
    # A failure in FoldMatch's own processing of a structure that biotite read: an InternalError (a RuntimeError), so
    # that it is neither refused as the file's fault nor reported as a one-line error without its traceback. A
    # MemoryError is the machine's, not a FoldMatch bug: it propagates unchanged
    try:
        yield
    except (InternalError, MemoryError):
        raise
    except Exception as e:
        raise InternalError(f"FoldMatch failed {step}: {type(e).__name__}: {e}") from e


def _describe(src):
    # The source as a message names it: the path, the stream's file name, or the kind of stream (never its repr, which
    # holds a memory address, nor its content)
    if isinstance(src, (str, os.PathLike)):
        return str(os.fspath(src))
    try:
        name = getattr(src, "name", None)
    except Exception:  # noqa: BLE001  (a stream whose name cannot be read is named by its kind)
        name = None
    if isinstance(name, str) and name:
        return name
    return f"a {type(src).__name__} stream"


def _rewind(src):
    # A stream (a downloaded file) may be read more than once: its assemblies, then each assembly.
    seekable = getattr(src, "seekable", None)
    if seekable is not None and seekable():
        src.seek(0)