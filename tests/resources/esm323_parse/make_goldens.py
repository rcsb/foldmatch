"""Freeze esm 3.2.3's structure parse as goldens for FoldMatch's own parser (``tests/test_chain_parser.py``).

Each case is one protein chain: its input (an AtomArray's annotations and coordinates, ``chain_parser_cases.to_arrays``)
and what esm 3.2.3 made of it with FoldMatch 0.17.0's path,
``ProteinChain.from_atomarray(rename_atom_attr(filter_residues(chain)))`` (biotite 1.7.1's PDB text round trip): the
ProteinChain's fields, or the refusal (exception type and message). Under esm 3.5.1 ``from_atomarray`` no longer
writes text (it stops rounding coordinates), so the goldens can only be made with esm 3.2.3.

Run with esm==3.2.3 and biotite==1.7.1 (FoldMatch 0.17.0's pins), from the repository root:

    python tests/resources/esm323_parse/make_goldens.py --pdb DIR --extra 29UM=PATH

``--pdb``: a folder of PDB mmCIF files ``<ID>.cif.gz`` (4S36, 3HQV, 2FTC, 2QFH, 2ZJP, 2VZ8); ``--extra``: other files
by ID (29UM, whose coordinates have 5 decimals). Writes ``goldens.npz`` beside this script.

The cases (``index`` of the npz, one dict each: ``id``, ``description``, ``source``, ``esm323`` ("parsed" or
"refused: <type>: <message>"), ``mode`` ("full": the fields; "digest": their SHA-256), and for derived cases ``base``
(the case it was made from; ``inherited``: its input arrays that equal the base's, which are not stored again),
``probe`` (the atom changed) and ``ref`` (the case whose parse it must equal)):

* the test fixtures' chains (1acb A and B, 2uzi A, B and C, whole files), and every chain of the off-grid assembly
  fixture (``chain_parser_cases.off_grid_assembly``: copies rotated and moved by fractional translations; the third
  copy beyond -1000 Å);
* real entries, cut to their first 80 residues: 4S36 and 3HQV assembly-1 copies (off-grid; 3HQV's beyond -1000 Å),
  29UM (5-decimal coordinates), the CA-only chains of 2FTC, 2QFH and 2ZJP, and 2VZ8 B whole (15,304 atoms; digests);
* chains made from 1acb B (63 residues): off-grid copies, exact rounding ties, coordinates at each limit of the PDB
  columns and of FoldMatch's bound, NaN atoms and residues, residue numbers >= 10,000 and <= -1,000, whitespace,
  control characters, 4- and 5-character atom names, insertion codes, non-ASCII text and line breaks, MSE, duplicate
  atoms, microheterogeneity, a CA-only chain, a long residue name, hetero flags, odd elements.
"""
import argparse
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS = HERE.parents[1]
sys.path.insert(0, str(TESTS))

from biotite.structure import array as bs_array, get_residue_starts  # noqa: E402
from esm.utils.structure.protein_chain import ProteinChain  # noqa: E402

import chain_parser_cases as C  # noqa: E402
from foldmatch.utils.structure_parser import (assembly_ids, filter_residues, get_structure_from_src,  # noqa: E402
                                              protein_chain_iter)

TRUNCATE = 80
LIMIT_CASES = (  # id suffix, x of the probe atom
    ("m999_9994", -999.9994), ("m999_9995", -999.9995), ("m999_9996", -999.9996), ("p9999_999", 9999.999),
    ("p9999_9994", 9999.9994), ("p9999_9996", 9999.9996), ("p10000", 10000.0), ("p99999_99", 99999.99),
    ("m99999_99", -99999.99), ("p1e5", 1e5), ("m1e5", -1e5), ("pinf", np.inf), ("minf", -np.inf),
)


def rename_atom_attr(atom_ch):
    """foldmatch.utils.structure_parser.rename_atom_attr of FoldMatch 0.17.0, verbatim."""
    def rename(atom):
        atom.chain_id = "A"
        atom.hetero = False
        if len(atom.res_name) > 3:
            atom.res_name = 'UNK'
        return atom
    return bs_array([rename(a) for a in atom_ch])


def esm323(atoms):
    """FoldMatch 0.17.0's parse of a protein chain, under esm 3.2.3: (ProteinChain, None) or (None, refusal)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ProteinChain.from_atomarray(rename_atom_attr(filter_residues(atoms))), None
        except BaseException as e:  # noqa: BLE001  (pyo3's PanicException is a BaseException)
            if isinstance(e, (KeyboardInterrupt, SystemExit, MemoryError)):
                raise
            return None, f"refused: {type(e).__module__}.{type(e).__name__}: {e}"


def residues(atoms, first, count=1):
    """Mask of the atoms of residues first .. first + count - 1 (biotite residues)."""
    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    mask = np.zeros(atoms.array_length(), bool)
    mask[starts[first]:starts[first + count]] = True
    return mask


def truncate(atoms, n=TRUNCATE):
    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    return atoms[:starts[min(n, len(starts) - 1)]]


def set_text(atoms, field, index, value):
    values = getattr(atoms, field).astype(object)
    values[index] = value
    atoms.set_annotation(field, values.astype(str))


def derived(base):
    """(id, description, AtomArray, meta) of the cases made from 1acb B."""
    out = []
    ca = np.flatnonzero(base.atom_name == "CA")
    probe = int(ca[5])                                   # CA of the 6th residue
    rng = np.random.default_rng(20261211)
    from scipy.spatial.transform import Rotation
    for k in range(3):
        a = base.copy()
        rotation = Rotation.random(random_state=int(rng.integers(1 << 31))).as_matrix()
        a.coord = (a.coord.astype(np.float64) @ rotation.T + rng.uniform(-500, 500, 3)).astype(np.float32)
        out.append((f"offgrid_{k}", "1acb B rotated, fractional translation", a, {"base": "base"}))
    a = base.copy()
    tie = (rng.integers(-1600, 1600, (40, 3)) * 2 + 1).astype(np.float64) / 16.0        # odd multiples of 1/16
    a.coord[100:140] = tie.astype(np.float32)
    a.coord[140] = np.float32([-0.0004, 0.0004, -0.0])
    a.coord[141] = np.float32([0.0005, -0.0005, 0.0015])
    out.append(("ties", "exact rounding ties (odd multiples of 1/16), -0.0004, +-0.0005", a, {"base": "base"}))
    for suffix, x in LIMIT_CASES:
        a = base.copy()
        a.coord[probe, 0] = np.float32(x)
        out.append((f"limit_{suffix}", f"x of one CA = float32({x})", a, {"base": "base", "probe": probe}))
    a = base.copy()
    a.coord[probe] = np.nan
    out.append(("nan_atom", "one CA with NaN coordinates", a, {"base": "base", "probe": probe, "ref": "nan_atom_ref"}))
    a = base.copy()
    a.coord[probe, 0] = np.nan
    out.append(("nan_partial", "one CA with a NaN x", a, {"base": "base", "probe": probe, "ref": "nan_atom_ref"}))
    keep = np.ones(base.array_length(), bool)
    keep[probe] = False
    out.append(("nan_atom_ref", "1acb B without that CA", base[keep], {"base": "base"}))
    a = base.copy()
    r = residues(a, 10)
    a.coord[r] = np.nan
    out.append(("nan_residue", "every atom of residue 11 NaN", a, {"base": "base", "ref": "nan_residue_ref"}))
    out.append(("nan_residue_ref", "1acb B without residue 11", base[~r], {"base": "base"}))
    a = base.copy()
    a.coord[:] = np.nan
    out.append(("nan_all", "every coordinate NaN", a, {"base": "base"}))
    a = base.copy()
    a.res_id += 9990
    out.append(("resnum_10000", "residue numbers 9998-10060 (esm 3.2.3 wrapped them)", a, {"base": "base"}))
    a = base.copy()
    r = residues(a, 20)
    a.res_id[r] = a.res_id[residues(a, 19)][0] + 9999
    out.append(("resnum_merge", "residue 21 numbered residue 20's number + 9999 (esm 3.2.3 merged them)", a,
                {"base": "base"}))
    a = base.copy()
    a.res_id -= 1100
    out.append(("resnum_m1000", "residue numbers -1092 to -1030", a, {"base": "base"}))
    a = base.copy()
    r = residues(a, 5)
    idx = np.flatnonzero(r)
    names = [str(n) for n in a.atom_name[idx]]
    for k, (old, new) in enumerate(zip(names, (" N", "CA ", "\tC", " O  ", "\x0bCB", "CG\r", "\x0cCD"))):
        set_text(a, "atom_name", idx[k], new)
    r2 = residues(a, 7)
    a.ins_code = a.ins_code.astype("<U1")
    set_text(a, "ins_code", np.flatnonzero(r2), " ")
    r3 = np.flatnonzero(residues(a, 9))
    set_text(a, "ins_code", r3[len(r3) // 2:], " ")
    out.append(("whitespace", "atom names with whitespace at either end (space, tab, VT, FF, CR); insertion codes ' ' "
                "(residue 8; second half of residue 10)", a, {"base": "base"}))
    a = base.copy()
    set_text(a, "atom_name", probe, "\x1cCA")
    set_text(a, "atom_name", probe + 1, "C A")
    set_text(a, "atom_name", probe + 2, "")
    set_text(a, "atom_name", probe + 3, "ca")
    set_text(a, "ins_code", np.flatnonzero(residues(a, 12)), "\x1c")
    out.append(("control_chars", "atom names '\\x1cCA', 'C A', '', 'ca'; insertion code '\\x1c' (kept as read)", a,
                {"base": "base"}))
    a = base.copy()
    r = np.flatnonzero(residues(a, 3))
    for k, name in zip(r, ("HD21", " CA ", "OXT ", "1HB2")):
        set_text(a, "atom_name", k, name)
    out.append(("names_4", "4-character atom names", a, {"base": "base"}))
    a = base.copy()
    set_text(a, "atom_name", probe, "  CA ")
    out.append(("name_5", "a 5-character atom name", a, {"base": "base", "probe": probe}))
    a = base.copy()
    r = residues(a, 14)
    a.res_id[r] = a.res_id[residues(a, 13)][0]
    set_text(a, "ins_code", np.flatnonzero(r), "A")
    out.append(("ins_a", "residue 15 numbered as residue 14 with insertion code A", a, {"base": "base"}))
    for suffix, code in (("ab", "AB"), ("space_a", " A")):
        a = base.copy()
        set_text(a, "ins_code", np.flatnonzero(residues(a, 14)), code)
        out.append((f"ins_{suffix}", f"insertion code {code!r}", a, {"base": "base"}))
    a = base.copy()
    set_text(a, "atom_name", probe, "ÇA")
    out.append(("nonascii_name", "atom name 'ÇA'", a, {"base": "base", "probe": probe}))
    a = base.copy()
    set_text(a, "ins_code", np.flatnonzero(residues(a, 14)), "é")
    out.append(("nonascii_ins", "insertion code 'é'", a, {"base": "base"}))
    a = base.copy()
    set_text(a, "atom_name", probe, "C\nA")
    out.append(("newline_name", "atom name 'C\\nA'", a, {"base": "base", "probe": probe}))
    a = base.copy()
    set_text(a, "ins_code", np.flatnonzero(residues(a, 14)), "\n")
    out.append(("newline_ins", "insertion code '\\n'", a, {"base": "base"}))
    a = base.copy()
    for k, el in zip(range(probe, probe + 3), ("XYZ", "\x1c", "")):
        set_text(a, "element", k, el)
    out.append(("elements", "elements 'XYZ', '\\x1c', '' (not read)", a, {"base": "base"}))
    a = base.copy()
    r = np.flatnonzero(residues(a, 16))
    set_text(a, "res_name", r, "MSE")
    set_text(a, "atom_name", r[-1], "SE")
    r = np.flatnonzero(residues(a, 17))
    set_text(a, "res_name", r, "MSE")
    set_text(a, "atom_name", r[-2], "SE")
    set_text(a, "atom_name", r[-1], "SD")
    r = np.flatnonzero(residues(a, 18))
    set_text(a, "res_name", r, "MSE")
    set_text(a, "atom_name", r[-2], "SD")
    set_text(a, "atom_name", r[-1], "SE")
    out.append(("mse", "MSE residues: SE alone; SE then SD; SD then SE", a, {"base": "base"}))
    a = base.copy()
    r = np.flatnonzero(residues(a, 22))
    ca_k = int(r[a.atom_name[r] == "CA"][0])
    dup = a[[ca_k]]
    dup.coord = dup.coord + np.float32(1.25)
    a = a[:r[-1] + 1] + dup + a[r[-1] + 1:]
    out.append(("duplicate_atom", "residue 23 with a second CA after its atoms (the last wins)", a, {"base": "base"}))
    a = base.copy()
    r = np.flatnonzero(residues(a, 24))
    set_text(a, "res_name", r[len(r) // 2:], "CYS")
    set_text(a, "atom_name", r[-1], "SG")
    r = np.flatnonzero(residues(a, 26))
    set_text(a, "res_name", r[:1], "TRP")
    out.append(("microheterogeneity", "two residue names in one residue (residue 25: second half CYS with SG; "
                "residue 27: first atom TRP)", a, {"base": "base"}))
    out.append(("ca_only", "the CA atoms of 1acb B", base[base.atom_name == "CA"], {"base": "base"}))
    a = base.copy()
    set_text(a, "res_name", np.flatnonzero(residues(a, 28)), "A1A2I")
    out.append(("long_res_name", "residue name A1A2I (a CCD amino acid over 3 characters: UNK)", a, {"base": "base"}))
    a = base.copy()
    a.hetero[residues(a, 29)] = True
    out.append(("hetero", "residue 30 as HETATM records", a, {"base": "base"}))
    return out


def real(pdb, extra):
    """(id, description, AtomArray, meta) of the cases cut from real entries."""
    out = []

    def path_of(entry):
        if entry in extra:
            return extra[entry]
        return str(Path(pdb) / f"{entry}.cif.gz")

    def first_assembly(entry):
        p = path_of(entry)
        ids = assembly_ids(p, "mmcif")
        return ids[0] if ids else None, get_structure_from_src(p, "mmcif", assembly_id=ids[0] if ids else None)

    aid, s = first_assembly("4S36")
    chains = list(protein_chain_iter(s))
    first = str(chains[0].chain_id[0])
    copies = [c for c in chains if str(c.chain_id[0]) == first][:2]
    for c in copies:
        out.append((f"4s36_{first}_{int(c.sym_id[0])}", f"4S36 assembly {aid} chain {first} copy {int(c.sym_id[0])}, "
                    f"first {TRUNCATE} residues", truncate(c), {"source": "4S36"}))
    aid, s = first_assembly("3HQV")
    c = next(protein_chain_iter(s))
    out.append((f"3hqv_{c.chain_id[0]}_{int(c.sym_id[0])}", f"3HQV assembly {aid} chain {c.chain_id[0]} copy "
                f"{int(c.sym_id[0])} (x near -2,700 Å), first {TRUNCATE} residues", truncate(c), {"source": "3HQV"}))
    s = get_structure_from_src(path_of("29UM"), "mmcif")
    c = next(protein_chain_iter(s))
    out.append(("29um_" + str(c.chain_id[0]), f"29UM chain {c.chain_id[0]} (5-decimal coordinates), first "
                f"{TRUNCATE} residues", truncate(c), {"source": "29UM"}))
    for entry in ("2FTC", "2QFH", "2ZJP"):
        s = get_structure_from_src(path_of(entry), "mmcif")
        c = next(protein_chain_iter(s))
        out.append((f"{entry.lower()}_{c.chain_id[0]}", f"{entry} chain {c.chain_id[0]} (CA only), first "
                    f"{TRUNCATE} residues", truncate(c), {"source": entry}))
    aid, s = first_assembly("2VZ8")
    c = next(c for c in protein_chain_iter(s) if str(c.chain_id[0]) == "B")
    out.append(("2vz8_B", f"2VZ8 assembly {aid} chain B, whole ({filter_residues(c).array_length()} atoms)", c,
                {"source": "2VZ8", "mode": "digest"}))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pdb", required=True, help="folder of <ID>.cif.gz files")
    ap.add_argument("--extra", action="append", default=[], help="ID=PATH of another mmCIF file")
    ap.add_argument("--out", default=str(HERE / "goldens.npz"))
    args = ap.parse_args()
    extra = dict(item.split("=", 1) for item in args.extra)
    import biotite
    import esm
    from importlib.metadata import version
    if version("esm") != "3.2.3" or biotite.__version__ != "1.7.1":
        sys.exit(f"esm 3.2.3 and biotite 1.7.1 are needed, not esm {version('esm')}, biotite {biotite.__version__}")
    del esm

    cases = []
    for f in ("1acb", "2uzi"):
        s = get_structure_from_src(str(C.RESOURCES / "pdb" / f"{f}.cif"), "mmcif")
        for c in protein_chain_iter(s):
            cases.append((f"{f}_{c.chain_id[0]}", f"tests/resources/pdb/{f}.cif chain {c.chain_id[0]} (whole file)",
                          c, {"source": f"{f}.cif"}))
    with tempfile.TemporaryDirectory() as tmp:
        s = get_structure_from_src(str(C.off_grid_assembly(Path(tmp))), "mmcif", assembly_id="1")
        for c in protein_chain_iter(s):
            cases.append((f"offgrid_assembly_{c.chain_id[0]}_{int(c.sym_id[0])}",
                          f"off-grid assembly fixture chain {c.chain_id[0]} copy {int(c.sym_id[0])}", c,
                          {"source": "chain_parser_cases.off_grid_assembly"}))
    base = next(c for c in protein_chain_iter(get_structure_from_src(str(C.RESOURCES / "pdb" / "1acb.cif"), "mmcif"))
                if str(c.chain_id[0]) == "B")
    cases.append(("base", "1acb B (the base of the derived cases)", base, {"source": "1acb.cif"}))
    cases += derived(base)
    cases += real(args.pdb, extra)

    arrays, index, inputs = {}, [], {}
    for case_id, description, atoms, meta in cases:
        chain, refusal = esm323(atoms)
        entry = {"id": case_id, "description": description, "esm323": "parsed" if chain is not None else refusal,
                 "mode": meta.pop("mode", "full"), **meta}
        inputs[case_id] = C.to_arrays(atoms)
        inherited = []
        for name, value in inputs[case_id].items():
            # an input array equal to its base case's (dtype, shape and bytes) is not stored again
            same = inputs.get(meta.get("base"), {}).get(name)
            if same is not None and same.dtype == value.dtype and same.shape == value.shape and \
                    same.tobytes() == value.tobytes():
                inherited.append(name)
            else:
                arrays[f"in__{case_id}__{name}"] = value
        if inherited:
            entry["inherited"] = inherited
        if chain is not None:
            for name, value in C.chain_fields(chain).items():
                if entry["mode"] == "full":
                    arrays[f"out__{case_id}__{name}"] = value
                else:
                    arrays[f"digest__{case_id}__{name}"] = np.array(C.field_digest(value))
        index.append(entry)
        print(f"{case_id:28s} {entry['esm323'][:100]}")
    import biotite
    provenance = {"esm": "3.2.3", "biotite": biotite.__version__, "numpy": np.__version__,
                  "made_by": "tests/resources/esm323_parse/make_goldens.py"}
    arrays["index"] = np.frombuffer(json.dumps({"provenance": provenance, "cases": index}).encode(), np.uint8)
    np.savez_compressed(args.out, **arrays)
    print(f"{len(index)} cases -> {args.out} ({os.path.getsize(args.out):,} bytes)")


if __name__ == "__main__":
    main()
