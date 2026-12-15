# esm 3.2.3 structure-parse goldens

`goldens.npz` freezes what FoldMatch 0.17.0 made of a protein chain under esm 3.2.3 and biotite 1.7.1:
`ProteinChain.from_atomarray(rename_atom_attr(filter_residues(chain)))`, a round trip through PDB text
(`%8.3f` coordinates, 4-digit residue numbers). `tests/test_chain_parser.py` checks FoldMatch's own parse
(`foldmatch.utils.esm.chain_parser.parse_chain`) against it. esm 3.2.3 is not needed to run the tests.

Contents (numpy `savez_compressed`, no pickles; load with `allow_pickle=False`):

* `index`: UTF-8 JSON as `uint8`: `provenance` (esm, biotite and numpy versions) and `cases`, one per chain:
  `id`, `description`, `source`, `esm323` (`"parsed"`, or `"refused: <exception type>: <message>"`),
  `mode` (`"full"`: the fields are stored; `"digest"`: their SHA-256), and for cases made from another
  `base`, `inherited` (input arrays equal to the base's, not stored again), `probe` (the atom changed) and
  `ref` (the case whose parse it must equal).
* `in__<id>__<name>`: the input chain, `tests/chain_parser_cases.py` `to_arrays` (coordinates and the
  annotations FoldMatch's structure reads give a chain).
* `out__<id>__<field>`: the ProteinChain's fields (`chain_parser_cases.FIELDS`); `digest__<id>__<field>`:
  SHA-256 of each field's dtype, shape and bytes (`chain_parser_cases.field_digest`).

The 64 cases: the chains of `tests/resources/pdb/1acb.cif` and `2uzi.cif`; the off-grid assembly fixture
(`chain_parser_cases.off_grid_assembly`); 1acb chain B with one thing changed (coordinate limits, rounding
ties, NaN atoms and residues, residue numbers, text fields, MSE, duplicate atoms, microheterogeneity, CA only,
long residue names, hetero flags, elements); and real entries cut to 80 residues (4S36 and 3HQV assembly 1,
29UM with 5-decimal coordinates, the CA-only chains of 2FTC, 2QFH and 2ZJP) plus 2VZ8 chain B whole (digests).
`make_goldens.py` lists them.

Made 2026-12-11 with esm 3.2.3, biotite 1.7.1 and numpy 2.4.4 (FoldMatch 0.17.0's pins). To make them again,
in an environment with those versions and FoldMatch installed, from the repository root:

    python tests/resources/esm323_parse/make_goldens.py --pdb DIR --extra 29UM=PATH

where `DIR` holds the PDB archive's `4S36.cif.gz`, `3HQV.cif.gz`, `2FTC.cif.gz`, `2QFH.cif.gz`, `2ZJP.cif.gz`
and `2VZ8.cif.gz`, and `PATH` is 29UM's mmCIF file. The script refuses other esm or biotite versions; with the
same inputs it writes the same file, byte for byte. Under esm 3.5.1 `from_atomarray` no longer writes text, so
these goldens cannot be made with it.

## The fixed chain set

`fixed_chains.tsv.gz` is the chain set of the parity check on real PDB chains: FoldMatch's parse against
esm 3.2.3's, every ProteinChain field (type, dtype, shape and bytes) and the ESMProtein. `fixed_chains.py`
gives the rule and the columns:

* `sample`: the PDB archive's mmCIF files (`<ID>.cif.gz`) sorted by name and shuffled with `random.Random(11)`,
  each entry's first assembly (the whole file when it lists none), at most 8 protein chains per entry, until
  8,000 chains parsed by esm 3.2.3 have been compared;
* `named-assembly` and `named-file`: 4S36, 3HQV, 2FTC, 2QFH, 2ZJP and 29UM, first assembly and whole file;
* `long`: five chains over 15,000 atoms (3VKG A and B, 5LUQ A, 2VZ8 B, 7TZC I).

A row names a chain (file, assembly, chain ID, copy), its size, esm 3.2.3's outcome and a 128-bit digest of
esm 3.2.3's ProteinChain fields (`fixed_chains.digest`), or of FoldMatch's parse where esm 3.2.3 refused the
chain. Written 2026-12-11 with esm 3.2.3, biotite 1.7.1 and numpy 2.4.4, from a folder of 32,953 PDB files:
8,153 chains; the 8,136 esm 3.2.3 parsed (8,000 sampled, 1,001 of them off the 0.001 Å grid) are identical;
the 17 it refused (3HQV assembly-1 copies beyond its PDB columns) are parsed now.

    python tests/resources/esm323_parse/fixed_chains.py write --pdb DIR --extra 29UM=PATH   # esm 3.2.3 only
    python tests/resources/esm323_parse/fixed_chains.py check --pdb DIR --extra 29UM=PATH   # any esm

`check` reads every chain the list names, parses it with `parse_chain` and compares the digests (and the
chain's atom count, so that a different input is told from a different parse): a later esm is checked against
esm 3.2.3's parse without esm 3.2.3. `write` samples the folder's own file list, so another snapshot of the
archive gives another sample.
