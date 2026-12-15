"""The fixed chain set of the structure-parse parity check: FoldMatch's parse
(``foldmatch.utils.esm.chain_parser.parse_chain``) against esm 3.2.3's (FoldMatch 0.17.0's
``ProteinChain.from_atomarray(rename_atom_attr(filter_residues(chain)))``, as ``make_goldens.py`` makes it) on real
PDB chains, frozen in ``fixed_chains.tsv.gz`` beside this script.

* ``write`` (esm 3.2.3 and biotite 1.7.1 only): walks the chain set, parses every chain both ways, compares every
  ProteinChain field (type, dtype, shape and bytes) and the ESMProtein, and writes the list.
* ``check`` (any esm): parses every chain the list names with ``parse_chain`` and compares it with the list's digest,
  so that a later esm is checked against esm 3.2.3's parse without esm 3.2.3.

The chain set:

* ``sample``: the files of ``--pdb`` (``<ID>.cif.gz``) sorted by name and shuffled with ``random.Random(11)``; each
  entry's first assembly (the whole file when it lists none), at most 8 protein chains (``protein_chain_iter`` order),
  none skipped for its size, until the 8,000th chain esm 3.2.3 parsed has been compared;
* ``named-assembly`` and ``named-file``: 4S36, 3HQV, 2FTC, 2QFH, 2ZJP and 29UM, first assembly and whole file, at most
  64 chains each;
* ``long``: chains over 15,000 atoms (first assembly): 3VKG A and B, 5LUQ A, 2VZ8 B, 7TZC I.

The list (gzip, tab-separated; a ``#`` provenance line, then a header): ``set``, ``file`` (a file of ``--pdb``, or an
ID given with ``--extra``), ``assembly`` (empty: the whole file), ``chain``, ``copy``, ``n_atoms`` (after
``filter_residues``), ``n_res`` (its residues), ``esm323`` (``parsed`` or ``refused``) and ``digest``: :func:`digest`
of esm 3.2.3's ProteinChain, or where esm 3.2.3 refused the chain, of ``parse_chain``'s (empty: ``parse_chain``
refused it too).

From the repository root, no model weights loaded:

    python tests/resources/esm323_parse/fixed_chains.py write --pdb DIR --extra 29UM=PATH
    python tests/resources/esm323_parse/fixed_chains.py check --pdb DIR --extra 29UM=PATH
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import chain_parser_cases as C  # noqa: E402
from foldmatch.utils.esm.chain_parser import ChainParseError, parse_chain  # noqa: E402
from foldmatch.utils.structure_parser import (assembly_ids, filter_residues, get_structure_from_src,  # noqa: E402
                                              protein_chain_iter)

LIST = HERE / "fixed_chains.tsv.gz"
COLUMNS = ("set", "file", "assembly", "chain", "copy", "n_atoms", "n_res", "esm323", "digest")
SEED, TARGET, PER_ENTRY, PER_NAMED = 11, 8000, 8, 64
NAMED = ("4S36", "3HQV", "2FTC", "2QFH", "2ZJP", "29UM")
LONG = {"3VKG": (("A", 0), ("B", 0)), "5LUQ": (("A", 0),), "2VZ8": (("B", 0),), "7TZC": (("I", 0),)}


def digest(chain) -> str:
    """The first 32 hex digits of SHA-256 over ``"<field>=<field digest>\\n"`` of every ProteinChain field
    (``chain_parser_cases.FIELDS`` in order, ``chain_parser_cases.field_digest``)."""
    h = hashlib.sha256()
    for name, value in C.chain_fields(chain).items():
        h.update(f"{name}={C.field_digest(value)}\n".encode())
    return h.hexdigest()[:32]


def _copy(atoms) -> int:
    return int(atoms.sym_id[0]) if "sym_id" in atoms.get_annotation_categories() else 0


def _differences(a, b) -> list:
    # The ProteinChain fields (mmcif included) that differ: arrays by dtype, shape and bytes, others by type and value
    out = []
    for name in C.FIELDS + ("mmcif",):
        x, y = getattr(a, name), getattr(b, name)
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            same = (isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and x.dtype == y.dtype
                    and x.shape == y.shape and x.tobytes() == y.tobytes())
        else:
            same = type(x) is type(y) and x == y
        if not same:
            out.append(name)
    return out


def _protein_differences(a, b) -> list:
    # The ESMProtein fields that differ: tensors by dtype, shape and bytes
    import attr
    import torch
    out = []
    for field in attr.fields(type(a)):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
            same = (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and x.dtype == y.dtype
                    and x.shape == y.shape and x.numpy().tobytes() == y.numpy().tobytes())
        else:
            same = type(x) is type(y) and x == y
        if not same:
            out.append(field.name)
    return out


def _first_assembly(path):
    ids = assembly_ids(path, "mmcif")
    aid = ids[0] if ids else None
    return aid, get_structure_from_src(path, "mmcif", assembly_id=aid)


def write(pdb: Path, extra: dict, out: Path):
    import biotite
    from importlib.metadata import version
    if version("esm") != "3.2.3" or biotite.__version__ != "1.7.1":
        sys.exit(f"esm 3.2.3 and biotite 1.7.1 are needed, not esm {version('esm')}, biotite {biotite.__version__}")
    from biotite.structure import get_residue_count
    from esm.sdk.api import ESMProtein
    from make_goldens import esm323

    rows, counts, problems = [], defaultdict(Counter), []
    started = time.time()

    def run(set_name, file, aid, atoms):
        f = filter_residues(atoms)
        chain_323, _ = esm323(atoms)
        try:
            chain, protein = parse_chain(atoms)
        except ChainParseError:
            chain = protein = None
        row = {"set": set_name, "file": file, "assembly": aid or "", "chain": str(atoms.chain_id[0]),
               "copy": _copy(atoms), "n_atoms": f.array_length(), "n_res": get_residue_count(f),
               "esm323": "parsed" if chain_323 is not None else "refused"}
        c = counts[set_name]
        c["chains"] += 1
        grid = (np.rint(f.coord.astype(np.float64) * 1000.0) / 1000.0).astype(np.float32)
        c["offgrid"] += bool((grid != f.coord)[np.isfinite(f.coord)].any())
        if chain_323 is not None:
            c["parsed_by_esm323"] += 1
            row["digest"] = digest(chain_323)
            diff = ["refused"] if chain is None else (
                _differences(chain_323, chain) + _protein_differences(ESMProtein.from_protein_chain(chain_323),
                                                                      protein))
            c["identical" if not diff else "different"] += 1
            if diff:
                problems.append({**row, "differences": diff})
        else:
            c["refused_by_esm323, parse_chain " + ("parsed" if chain is not None else "refused")] += 1
            row["digest"] = digest(chain) if chain is not None else ""
        rows.append(row)
        return row

    def path_of(entry):
        return extra.get(entry) or str(pdb / f"{entry}.cif.gz")

    def file_of(entry):
        return entry if entry in extra else f"{entry}.cif.gz"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for entry in NAMED:
            for which in ("assembly", "file"):
                aid, s = _first_assembly(path_of(entry)) if which == "assembly" else \
                    (None, get_structure_from_src(path_of(entry), "mmcif"))
                for k, atoms in enumerate(protein_chain_iter(s)):
                    if k >= PER_NAMED:
                        break
                    run(f"named-{which}", file_of(entry), aid, atoms)
        for entry, wanted in LONG.items():
            aid, s = _first_assembly(path_of(entry))
            for atoms in protein_chain_iter(s):
                if (str(atoms.chain_id[0]), _copy(atoms)) in wanted:
                    run("long", file_of(entry), aid, atoms)
        files = sorted(os.listdir(pdb))
        random.Random(SEED).shuffle(files)
        sample = counts["sample"]
        for name in files:
            if sample["parsed_by_esm323"] >= TARGET:
                break
            try:
                aid, s = _first_assembly(str(pdb / name))
            except Exception:  # noqa: BLE001  (an unreadable file is counted, not listed)
                sample["unreadable_entries"] += 1
                continue
            sample["entries"] += 1
            for k, atoms in enumerate(protein_chain_iter(s)):
                if k >= PER_ENTRY or sample["parsed_by_esm323"] >= TARGET:
                    break
                run("sample", name, aid, atoms)
            if sample["entries"] % 500 == 0:
                print(f"sample: {dict(sample)} {time.time() - started:.0f} s", flush=True)

    provenance = (f"# esm 3.2.3, biotite {biotite.__version__}, numpy {np.__version__}; fixed_chains.py write; "
                  f"--pdb: {len(files)} files")
    text = "\n".join([provenance, "\t".join(COLUMNS)] + ["\t".join(str(r[c]) for c in COLUMNS) for r in rows]) + "\n"
    with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(text.encode())
    summary = {"sets": {k: dict(v) for k, v in counts.items()}, "problems": problems[:20],
               "n_problems": len(problems), "elapsed_s": round(time.time() - started), "list": str(out),
               "bytes": out.stat().st_size, "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    print(json.dumps(summary, indent=1))
    return 1 if problems else 0


def read_list(path: Path = LIST) -> list:
    """The list's rows, as dicts of :data:`COLUMNS` (strings)."""
    with gzip.open(path, "rt") as f:
        lines = [line.rstrip("\n") for line in f if not line.startswith("#")]
    header = tuple(lines[0].split("\t"))
    if header != COLUMNS:
        raise ValueError(f"{path}: columns {header}, expected {COLUMNS}")
    return [dict(zip(COLUMNS, line.split("\t"))) for line in lines[1:]]


def check(pdb: Path, extra: dict, path: Path = LIST):
    rows = read_list(path)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["file"], row["assembly"])].append(row)
    counts, problems = defaultdict(Counter), []
    started = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for (file, aid), items in groups.items():
            s = get_structure_from_src(extra.get(file) or str(pdb / file), "mmcif", assembly_id=aid or None)
            chains = {(str(a.chain_id[0]), _copy(a)): a for a in protein_chain_iter(s)}
            for row in items:
                c = counts[row["set"]]
                c["chains"] += 1
                atoms = chains.get((row["chain"], int(row["copy"])))
                if atoms is None or filter_residues(atoms).array_length() != int(row["n_atoms"]):
                    c["input differs"] += 1
                    problems.append({**row, "problem": "input differs"})
                    continue
                try:
                    got = digest(parse_chain(atoms)[0])
                except ChainParseError:
                    got = ""
                c[f"esm323 {row['esm323']}, " + ("equal" if got == row["digest"] else "different")] += 1
                if got != row["digest"]:
                    problems.append({**row, "problem": f"digest {got or 'refused'}"})
    print(json.dumps({"sets": {k: dict(v) for k, v in counts.items()}, "problems": problems[:20],
                      "n_problems": len(problems), "elapsed_s": round(time.time() - started)}, indent=1))
    return 1 if problems else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("write", "check"))
    ap.add_argument("--pdb", required=True, help="folder of PDB mmCIF files <ID>.cif.gz")
    ap.add_argument("--extra", action="append", default=[], help="ID=PATH of an mmCIF file not in --pdb (29UM)")
    ap.add_argument("--list", default=str(LIST))
    args = ap.parse_args()
    extra = dict(item.split("=", 1) for item in args.extra)
    if args.mode == "write":
        return write(Path(args.pdb), extra, Path(args.list))
    return check(Path(args.pdb), extra, Path(args.list))


if __name__ == "__main__":
    sys.exit(main())
