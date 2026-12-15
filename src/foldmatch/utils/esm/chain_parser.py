"""The structure parse of a protein chain for ESM3: FoldMatch's one path from a protein chain of a structure (an
AtomArray of :func:`foldmatch.utils.structure_parser.protein_chain_iter`) to esm's ``ProteinChain`` and
``ESMProtein`` (:func:`parse_chain`).

It gives every chain that esm 3.2.3's ``ProteinChain.from_atomarray`` accepted the ProteinChain that call gave, field
for field (``from_atomarray`` wrote the chain as PDB text with biotite 1.7.1 and read it back with ``from_pdb``),
without writing text:

1. ``filter_residues``, then FoldMatch's renaming: chain ID ``"A"``, ``hetero`` False, residue names over 3 characters
   ``UNK``;
2. the text fields stripped of what the PDB reader trimmed: ASCII whitespace (``" \\t\\n\\v\\f\\r"``) at either end
   (mmCIF can quote ``' CA'``; other control characters stay);
3. every coordinate rounded as the ``%8.3f`` write and the float32 read rounded it:
   ``float32(rint(float64(x) * 1000) / 1000)`` (ties half to even), bit for bit;
4. the residues of :func:`biotite.structure.get_residue_starts`, then ``from_pdb``'s residue loop, vectorised: the
   sequence letter of the residue name of each residue's first atom (``restype_3to1``, others ``X``), its residue
   number and insertion code, the atom37 positions and mask of its atoms (MSE's ``SE`` in the ``SD`` slot; of two
   atoms with one name, the last), confidence 1; ``id`` ``"null"``, ``entity_id`` 1.

Residue numbers are the structure's own: esm 3.2.3 wrapped numbers past 9,999 (the PDB column), FoldMatch keeps them
(residue numbers are not an ESM3 input; structure records key rows by them).

Refused (:class:`ChainParseError`, a :class:`~foldmatch.errors.RefusalError`, naming the chain and the reason), as
esm 3.2.3 refused them too:

* a coordinate that is not NaN and is not within ``(-1e5, 1e5)`` Å (``MAX_ABS_COORDINATE``), ±inf included: ESM3
  requires every pairwise CA distance to be below 1e6 Å, and its validity mask is one-sided (``coords < 1e6``);
* a chain with no atom whose coordinates are all finite;
* an atom name over 4 characters, an insertion code over 1 character (as read, before stripping), a non-ASCII
  character or a line break in an atom name, a residue name or an insertion code.

Accepted where esm 3.2.3 refused (its PDB columns, not the data): coordinates within ±1e5 Å that round to -1000 Å
or less, or to 10000 Å or more, on the 0.001 Å grid; residue numbers of -1000 and less; atoms with a NaN coordinate.
An atom with a NaN coordinate is an absent atom: the chain's ProteinChain is the one of the chain without it, so a
residue whose atoms all have one is dropped, as an unmodelled residue is absent from a file. The element is not read.
Chains with finite atoms but no complete N/CA/C backbone (CA-only chains) are parsed as they always were.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from biotite.structure import filter_amino_acids, get_residue_starts
from esm.sdk.api import ESMProtein
from esm.utils import residue_constants
from esm.utils.structure.protein_chain import ProteinChain

from foldmatch.errors import RefusalError
from foldmatch.utils.structure_parser import filter_residues

#: Coordinates at or beyond this magnitude (Å), ±inf included, are refused: with ``|x| < 1e5`` every distance is below
#: ``2·√3·1e5 < 1e6``, the largest ESM3 supports.
MAX_ABS_COORDINATE = 1e5
# What biotite 1.7.1's PDB reader trimmed from both ends of a field (Rust's str::trim on ASCII text)
_WHITESPACE = " \t\n\x0b\x0c\r"
_MAX_ATOM_NAME = 4
_MAX_INS_CODE = 1
_NEWLINE = ord("\n")


class ChainParseError(RefusalError):
    """A protein chain whose ESM3 input FoldMatch refuses to make (:func:`parse_chain`): the message names the chain
    and the reason. A :class:`~foldmatch.errors.RefusalError` (a ``ValueError``)."""


def parse_chain(atom_ch, name: Optional[str] = None) -> Tuple[ProteinChain, ESMProtein]:
    """``(ProteinChain, ESMProtein)``: the ESM3 input of one protein chain (an AtomArray of
    :func:`~foldmatch.utils.structure_parser.protein_chain_iter`; it is not changed), as the module docstring
    describes. ``name`` names the chain in a refusal (default: its chain ID, ``:copy`` for a copy other than 0).
    Refuses with :class:`ChainParseError`."""
    label = _label(atom_ch) if name is None else str(name)
    atoms = filter_residues(atom_ch)              # a new AtomArray (boolean selection): changed in place below
    if atoms.array_length() == 0:
        raise ChainParseError(f"Protein chain {label} refused: it has no amino-acid atoms")
    _check_text(atoms, label)
    _check_coordinates(atoms, label)
    finite = np.isfinite(atoms.coord).all(axis=-1)
    if not finite.any():
        raise ChainParseError(f"Protein chain {label} refused: no atom has finite coordinates")
    atoms.bonds = None
    atoms.box = None
    if not finite.all():
        atoms = atoms[finite]                     # an atom with a NaN coordinate is an absent atom

    # 1-2: FoldMatch's renaming, and the text as the PDB reader gave it back
    atoms.chain_id[:] = "A"
    atoms.hetero[:] = False
    res_name = atoms.res_name
    res_name = np.where(np.char.str_len(res_name) > 3, "UNK", res_name)
    atoms.res_name = np.char.strip(res_name, _WHITESPACE)
    atoms.atom_name = np.char.strip(atoms.atom_name, _WHITESPACE)
    atoms.ins_code = np.char.strip(atoms.ins_code, _WHITESPACE)
    keep = filter_amino_acids(atoms)              # from_pdb's own filter (no atom of a filtered chain fails it)
    if not keep.all():
        atoms = atoms[keep]
    # 3: the rounding of the %8.3f write and the float32 read
    coord = (np.rint(atoms.coord.astype(np.float64) * 1000.0) / 1000.0).astype(np.float32)
    # 4: from_pdb's residue loop
    chain = _protein_chain(atoms, coord)
    return chain, ESMProtein.from_protein_chain(chain)


def _protein_chain(atoms, coord) -> ProteinChain:
    n_atoms = atoms.array_length()
    starts = get_residue_starts(atoms) if n_atoms else np.zeros(0, dtype=np.int64)
    num_res = len(starts)
    sequence = "".join(residue_constants.restype_3to1.get(r, "X") for r in atoms.res_name[starts].tolist())
    n_slots = residue_constants.atom_type_num
    positions = np.full([num_res, n_slots, 3], np.nan, dtype=np.float32)
    mask = np.zeros([num_res, n_slots], dtype=bool)
    residue_index = np.full([num_res], -1, dtype=np.int64)
    insertion_code = np.full([num_res], "", dtype="<U4")
    confidence = np.ones([num_res], dtype=np.float32)
    if num_res:
        residue_index[:] = atoms.res_id[starts]
        insertion_code[:] = atoms.ins_code[starts]
        residue = np.repeat(np.arange(num_res), np.diff(np.append(starts, n_atoms)))
        names = np.where((atoms.atom_name == "SE") & (atoms.res_name == "MSE"), "SD", atoms.atom_name)
        unique_names, inverse = np.unique(names, return_inverse=True)
        slot = np.array([residue_constants.atom_order.get(u, -1) for u in unique_names.tolist()],
                        dtype=np.int64)[inverse.reshape(-1)]
        atom = np.flatnonzero(slot >= 0)
        key = residue[atom] * n_slots + slot[atom]
        # Of the atoms of one residue with one slot, the last in file order (from_pdb's loop overwrote the slot)
        _, first_from_end = np.unique(key[::-1], return_index=True)
        last = atom[len(atom) - 1 - first_from_end]
        positions[residue[last], slot[last]] = coord[last]
        mask[residue[last], slot[last]] = True
    return ProteinChain(id="null", sequence=sequence, chain_id=atoms.chain_id[0] if n_atoms else "A", entity_id=1,
                        atom37_positions=positions, atom37_mask=mask, residue_index=residue_index,
                        insertion_code=insertion_code, confidence=confidence, mmcif=None)


def _check_text(atoms, label):
    # The text fields esm 3.2.3's PDB columns could not hold (it refused these chains too)
    too_long = np.char.str_len(atoms.atom_name) > _MAX_ATOM_NAME
    if too_long.any():
        k = int(np.flatnonzero(too_long)[0])
        raise ChainParseError(f"Protein chain {label} refused: the name of atom {str(atoms.atom_name[k])!r} of "
                              f"residue {_residue(atoms, k)} is longer than {_MAX_ATOM_NAME} characters")
    too_long = np.char.str_len(atoms.ins_code) > _MAX_INS_CODE
    if too_long.any():
        k = int(np.flatnonzero(too_long)[0])
        raise ChainParseError(f"Protein chain {label} refused: the insertion code {str(atoms.ins_code[k])!r} of "
                              f"residue {atoms.res_name[k]} {atoms.res_id[k]} is longer than {_MAX_INS_CODE} character")
    for field in ("atom_name", "res_name", "ins_code"):
        bad = _malformed(getattr(atoms, field))
        if bad.any():
            k = int(np.flatnonzero(bad)[0])
            what = {"atom_name": "atom name", "res_name": "residue name", "ins_code": "insertion code"}[field]
            raise ChainParseError(f"Protein chain {label} refused: the {what} {str(getattr(atoms, field)[k])!r} of "
                                  f"atom {str(atoms.atom_name[k])!r} of residue {_residue(atoms, k)} is not ASCII text "
                                  f"without line breaks")


def _malformed(values):
    # Per value: a character outside ASCII, or a line break (the PDB line ended there)
    values = np.ascontiguousarray(values)
    if values.dtype.kind != "U":
        values = values.astype(str)
    codes = values.view(np.uint32).reshape(len(values), -1)
    return ((codes > 127) | (codes == _NEWLINE)).any(axis=1)


def _check_coordinates(atoms, label):
    coord = atoms.coord
    out = ~(np.abs(coord) < MAX_ABS_COORDINATE) & ~np.isnan(coord)
    if out.any():
        k, axis = (int(v) for v in np.argwhere(out)[0])
        raise ChainParseError(f"Protein chain {label} refused: the {'xyz'[axis]} coordinate of atom "
                              f"{str(atoms.atom_name[k])!r} of residue {_residue(atoms, k)} is "
                              f"{float(coord[k, axis])!r} Å (coordinates must be within ±{MAX_ABS_COORDINATE:g} Å)")


def _residue(atoms, k):
    # A residue in messages: name, number and insertion code (text that is not printable ASCII as a Python literal)
    res_name, ins = str(atoms.res_name[k]), str(atoms.ins_code[k])
    res_name = res_name if _printable(res_name) else repr(res_name)
    ins = ins if _printable(ins) else f" {ins!r}"
    return f"{res_name} {atoms.res_id[k]}{ins}"


def _printable(text):
    return text.isascii() and text.isprintable() and text.strip() == text


def _label(atom_ch):
    # A chain's name in messages: its chain ID, followed by :copy for a copy other than 0 (structural.failures)
    if atom_ch.array_length() == 0:
        return "?"
    name = str(atom_ch.chain_id[0])
    if "sym_id" in atom_ch.get_annotation_categories():
        copy = int(atom_ch.sym_id[0])
        if copy:
            name = f"{name}:{copy}"
    return name
