"""Inputs and outputs of the structure-parse goldens (``tests/resources/esm323_parse``), shared by the goldens'
generator (``make_goldens.py`` there) and ``test_chain_parser.py``:

* :func:`to_arrays` / :func:`from_arrays`: an AtomArray's annotations and coordinates as plain arrays (npz, no
  pickles) and back;
* :func:`off_grid_assembly`: 1acb with three operators (the identity, an arbitrary rotation with a fractional
  translation, the same moved by -2500 Å along x), so that its copies are off the 0.001 Å grid and the third is
  beyond esm 3.2.3's PDB columns; :func:`off_grid_file`: 1acb with every coordinate off the grid; :func:`far_file`:
  1acb with one atom beyond the parse's bound;
* :func:`chain_fields` / :func:`field_digest`: a ProteinChain's fields as arrays, and the SHA-256 of one.

numpy and biotite only.
"""
import hashlib
from pathlib import Path

import numpy as np
from biotite.structure import AtomArray
from biotite.structure.io.pdbx import CIFCategory, CIFFile, get_structure, set_structure

RESOURCES = Path(__file__).parent / "resources"
GOLDENS = RESOURCES / "esm323_parse" / "goldens.npz"
#: The AtomArray annotations FoldMatch's structure reads give a chain (sym_id in assemblies)
ANNOTATIONS = ("chain_id", "res_id", "ins_code", "res_name", "hetero", "atom_name", "element")
#: The ProteinChain fields the goldens hold
FIELDS = ("id", "sequence", "chain_id", "entity_id", "residue_index", "insertion_code", "atom37_positions",
          "atom37_mask", "confidence")

# 1acb's three operators: rotation (row-major, 10 decimals) and translation (Å). The second is an arbitrary rotation
# (about the axis (1, 2, 3), 37 degrees) with a fractional translation; the third adds -2500 Å along x.
_ROTATION = (
    "0.8130186879", "-0.4537591358", "0.3648331945",
    "0.5112918472", "0.8561682215", "-0.0745427634",
    "-0.2785341274", "0.2471408976", "0.9280841107",
)
OFF_GRID_OPERATORS = (
    (("1", "0", "0", "0", "1", "0", "0", "0", "1"), ("0", "0", "0")),
    (_ROTATION, ("12.3456789", "-7.6543211", "3.1415926")),
    (_ROTATION, ("-2487.6543211", "-7.6543211", "3.1415926")),
)


def off_grid_assembly(folder: Path) -> Path:
    """1acb (``tests/resources/pdb/1acb.cif``) with one assembly, ``"1"``: :data:`OFF_GRID_OPERATORS` applied to its
    chains A, B, C and D (three copies of each; protein chains A and B)."""
    cif = CIFFile.read(str(RESOURCES / "pdb" / "1acb.cif"))
    operators = {"id": ["1", "2", "3"], "type": ["identity operation"] + ["point symmetry operation"] * 2}
    for i in range(3):
        for j in range(3):
            operators[f"matrix[{i + 1}][{j + 1}]"] = [rotation[3 * i + j] for rotation, _ in OFF_GRID_OPERATORS]
        operators[f"vector[{i + 1}]"] = [translation[i] for _, translation in OFF_GRID_OPERATORS]
    cif.block["pdbx_struct_oper_list"] = CIFCategory(operators)
    cif.block["pdbx_struct_assembly_gen"] = CIFCategory(
        {"assembly_id": ["1"], "oper_expression": ["1,2,3"], "asym_id_list": ["A,B,C,D"]})
    path = Path(folder) / "1acb_off_grid.cif"
    cif.write(str(path))
    return path


def off_grid_file(folder: Path) -> Path:
    """1acb with every coordinate moved by 0.00037 Å and written with 5 decimals (its other categories, assemblies
    included, unchanged): every atom off the 0.001 Å grid."""
    cif = CIFFile.read(str(RESOURCES / "pdb" / "1acb.cif"))
    site = cif.block["atom_site"]
    columns = {k: site[k].as_array(str) for k in site.keys()}
    for axis in "xyz":
        columns[f"Cartn_{axis}"] = np.char.mod("%.5f", site[f"Cartn_{axis}"].as_array(np.float64) + 0.00037)
    cif.block["atom_site"] = CIFCategory(columns)
    path = Path(folder) / "1acb_off_grid_file.cif"
    cif.write(str(path))
    return path


#: The refusal of :func:`far_file`'s chain B, after "Protein chain B refused: "
FAR_REASON = "the x coordinate of atom 'CA' of residue PHE 10 is 123456.0 Å (coordinates must be within ±100000 Å)"


def far_file(folder: Path) -> Path:
    """1acb (label fields, written by biotite) with the third CA atom of chain B at x = 123456 Å (``far.cif``)."""
    structure = get_structure(CIFFile.read(str(RESOURCES / "pdb" / "1acb.cif")), model=1, use_author_fields=False)
    k = int(np.flatnonzero((structure.chain_id == "B") & (structure.atom_name == "CA"))[2])
    structure.coord[k, 0] = 123456.0
    out = CIFFile()
    set_structure(out, structure)
    path = Path(folder) / "far.cif"
    out.write(str(path))
    return path


def to_arrays(atoms) -> dict:
    """An AtomArray's coordinates and annotations (:data:`ANNOTATIONS`, and ``sym_id`` when it has one)."""
    out = {"coord": np.ascontiguousarray(atoms.coord, dtype=np.float32)}
    for name in ANNOTATIONS + (("sym_id",) if "sym_id" in atoms.get_annotation_categories() else ()):
        out[name] = np.asarray(getattr(atoms, name))
    return out


def from_arrays(arrays: dict) -> AtomArray:
    """The AtomArray of :func:`to_arrays`' arrays."""
    atoms = AtomArray(len(arrays["coord"]))
    atoms.coord = np.asarray(arrays["coord"], dtype=np.float32)
    for name in ANNOTATIONS + (("sym_id",) if "sym_id" in arrays else ()):
        atoms.set_annotation(name, np.asarray(arrays[name]))
    return atoms


def chain_fields(chain) -> dict:
    """A ProteinChain's :data:`FIELDS` as arrays (scalars and strings as 0-d arrays)."""
    return {f: np.asarray(getattr(chain, f)) for f in FIELDS}


def field_digest(value) -> str:
    """SHA-256 of an array: its dtype, shape and bytes."""
    value = np.ascontiguousarray(np.asarray(value))
    h = hashlib.sha256(f"{value.dtype.str}|{value.shape}|".encode())
    h.update(value.tobytes())
    return h.hexdigest()
