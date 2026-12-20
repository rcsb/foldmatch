"""Deterministic assemblies for the engine goldens of the structural Stage 2 (assembly path, P11 step 5).

:func:`build_cases` turns the frozen parse of the two fixture files (``tests/resources/pdb/1acb.cif``, ``2uzi.cif``;
the ``parse`` block of ``tests/data/structure_assembly_goldens.npz``, read by :func:`parse_from_npz`) into ten small
assemblies G1-G10 (:data:`CASES`); :data:`PAIRS` are all 100 ordered pairs, self pairs included. Every chain is a dict
of the research database fields of one chain (``prep_embed.py``) plus its FoldMatch key:

* ``name``: the chain's name in the research record (unique within the assembly; copies are ``A-2``, ``A-3``, ...),
  ``chain`` and ``copy``: its FoldMatch key ``(chain id, copy)``;
* ``entity`` (mmCIF entity id: orbit grouping), ``entity_seq_id`` (tiers);
* ``ca`` float64 ``[n_ca, 3]`` (float32-exact), ``label_seq_id`` int32 ``[n_ca]``, ``row_ca`` int32 ``[n_rows]``
  (``-1`` = no CA), ``seq`` (the ``n_rows`` one-letter ESM3 input sequence);
* ``q16`` float16 ``[n_rows, 64]`` (query encodings), ``codes`` uint8 ``[n_rows, 8]`` (target codes), ``vector``
  float32 ``[1536]`` (the raw chain vector).

The synthetic model outputs are integer draws only (``numpy.random.Generator.integers`` from fixed seed sequences),
elementwise arithmetic and ``packbits``: the same bytes on every platform.

* q16: per sequence group a table ``Q`` in ``[-127, 127]^{rows x 64}``, ``q16 = Q / 64`` (float16-exact). 1acb B's
  encodings are degenerate (every row equal to its first): as a query its step-1 SW is ``no_hit`` (research guard),
  and so is every setting-D SW call of the correspondences: G10 (1acb B alone) against an assembly without 1acb B
  has mapper-input chain pairs but no correspondence (the ``empty`` row full_e produces: "no codes+id correspondence
  on the N mapper-input chain pairs"; G8's empty rows are "no mapper-input pair").
* codes: ``packbits((Q > 0) XOR flips)``, 5 % independent flips per chain; the mutant of G9 has its own table, 1acb A's
  table plus integer noise, so mutant and 1acb A align along the diagonal.
* chain vectors (``/ 64``, float32-exact): 1acb A and the mutant share a base (cosine about 0.9), 1acb B and 2uzi A a
  weaker one (about 0.5: past the gate, SW and TMc decide), every other pair is independent (cosine about 0, gated).
  Every cosine is at least 0.1 from the gate's 0.25, so the gate decision does not depend on the platform.

Coordinates: the chains taken as they are keep the parsed CA atoms. Every moved chain (all chains of G3, G4 and G7,
copy 0 included, and G6's chain C) is first put on a 2^-10 grid (``round(x * 1024) / 1024``), then moved by
sign/permutation matrices and integer translations: every value stays float32-exact, no rounding happens, and copies
are exact images of each other (G4's four copies are 90-degree rotations about the z axis through the origin, so their
centroid distances tie exactly).

numpy only; no foldmatch import (``work/p11/step5/goldens/make_assembly_goldens.py`` builds the goldens on NERSC
from this module and the research engine).
"""
import hashlib
import json

import numpy as np

SEED = 20261210
VEC_DIM = 1536
Q_DIM = 64
CODE_BYTES = 8
GRID = 1024.0                   # 2^10: coordinates of moved chains are multiples of 2^-10
FLIP_PER_MILLE = 50             # code bits flipped per chain, per mille
FIXTURES = ("1acb", "2uzi")

#: case id -> short description (the case's content and what it exercises)
CASES = {
    "G1": "1ACB: whole file A, B (2 entities, identity bypass on self pairs)",
    "G2": "2UZI: whole file A, B, C (3 entities)",
    "G3": "1ACBx2: G1 and its copy by a 2-fold about z (orbits of size 2)",
    "G4": "1ACBc4: 1acb A x 4 by 90-degree rotations about z (exact centroid-distance ties, an orbit of 4)",
    "G5": "2UZIs: 2uzi A, B cut to 20 rows (< Lmin 30: undetermined), Z without a CA atom (dropped); L < 200",
    "G6": "1ACBdup: A, a translated A with another mmCIF entity and the same entity_seq_id, B",
    "G7": "2UZIx6: 2uzi x 6 (18 chains) by translations along z and a 2-fold",
    "G8": "NOCA: one chain without a CA atom (0 kept chains: empty)",
    "G9": "1ACBmut: 1acb A as a mutant (other entity_seq_id, 3 rows without CA) and 2uzi C",
    "G10": "1ACB-B: 1acb B alone (degenerate q16: empty rows with mapper-input pairs but no correspondence)",
}
CASE_IDS = tuple(CASES)
PAIRS = tuple((q, t) for q in CASE_IDS for t in CASE_IDS)

PARSE_FIELDS = ("name", "entity", "eid", "ca", "lsi", "row_ca", "seq")
_MUTANT_EID = "s" + hashlib.sha1(b"structure_assembly_cases G9 mutant of 1acb A").hexdigest()[:12]


# =====================================================================================================================
# the parse block
# =====================================================================================================================
def python_stages():
    """A patch under which the assembly path scores every pair with its Python stages (stepone, cells, mapper, polish),
    the reference of the C kernel (assembly_kernel)."""
    from unittest import mock

    from foldmatch.structural import assembly_kernel
    return mock.patch.object(assembly_kernel, "supported", return_value=False)


def parse_to_arrays(parse):
    """The parse block as flat npz arrays: ``parse_index`` (uint8 JSON: file -> chain names in order) and
    ``parse__<file>__<chain>__<field>`` for :data:`PARSE_FIELDS` (strings as 0-d unicode arrays: no pickles)."""
    out = {"parse_index": np.frombuffer(json.dumps({f: [c["name"] for c in parse[f]] for f in parse},
                                                   sort_keys=True).encode(), dtype=np.uint8).copy()}
    for f, chains in parse.items():
        for c in chains:
            p = f"parse__{f}__{c['name']}__"
            out[p + "name"] = np.array(c["name"])
            out[p + "entity"] = np.array(c["entity"])
            out[p + "eid"] = np.array(c["eid"])
            out[p + "seq"] = np.array(c["seq"])
            out[p + "ca"] = np.ascontiguousarray(c["ca"], dtype=np.float64)
            out[p + "lsi"] = np.ascontiguousarray(c["lsi"], dtype=np.int32)
            out[p + "row_ca"] = np.ascontiguousarray(c["row_ca"], dtype=np.int32)
    return out


def parse_from_npz(z):
    """``{file: [chain dict]}`` of the parse block of an npz (or a dict of arrays) written by
    :func:`parse_to_arrays`."""
    index = json.loads(bytes(np.asarray(z["parse_index"], dtype=np.uint8)).decode())
    parse = {}
    for f in sorted(index):
        chains = []
        for name in index[f]:
            p = f"parse__{f}__{name}__"
            chains.append(dict(name=str(z[p + "name"]), entity=str(z[p + "entity"]), eid=str(z[p + "eid"]),
                               seq=str(z[p + "seq"]), ca=np.asarray(z[p + "ca"], dtype=np.float64),
                               lsi=np.asarray(z[p + "lsi"], dtype=np.int32),
                               row_ca=np.asarray(z[p + "row_ca"], dtype=np.int32)))
        parse[f] = chains
    return parse


def check_parse(parse):
    """The parse block's own invariants (what the cases rely on)."""
    assert sorted(parse) == sorted(FIXTURES), sorted(parse)
    for f, chains in parse.items():
        for c in chains:
            n_rows, n_ca = len(c["row_ca"]), len(c["ca"])
            assert len(c["seq"]) == n_rows and len(c["lsi"]) == n_ca, (f, c["name"])
            assert np.array_equal(c["row_ca"][c["row_ca"] >= 0], np.arange(n_ca)), (f, c["name"])
            assert np.array_equal(c["ca"].astype(np.float32).astype(np.float64), c["ca"]), (f, c["name"])


# =====================================================================================================================
# synthetic model outputs
# =====================================================================================================================
def _rng(*key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, *key])))


def _q_table(key, n_rows):
    return _rng(1, *key).integers(-127, 128, size=(n_rows, Q_DIM)).astype(np.int64)


def _codes(Q, key):
    flips = _rng(2, *key).integers(0, 1000, size=Q.shape) < FLIP_PER_MILLE
    return np.ascontiguousarray(np.packbits((Q > 0) ^ flips, axis=1))


def _vectors():
    """entity_seq_id group -> raw chain vector (integers / 64, float32)."""
    def draw(key, lo, hi):
        return _rng(3, *key).integers(lo, hi + 1, size=VEC_DIM).astype(np.int64)
    related = draw((0,), -60, 60)            # 1acb A ~ mutant: noise 20 / base 60 -> cos ~ 0.9
    weak = draw((1,), -45, 45)               # 1acb B ~ 2uzi A: noise 45 / base 45 -> cos ~ 0.5
    v = {
        "1acb.A": related + draw((10,), -20, 20),
        "mutant": related + draw((11,), -20, 20),
        "1acb.B": weak + draw((12,), -45, 45),
        "2uzi.A": weak + draw((13,), -45, 45),
        "2uzi.B": draw((14,), -64, 64),
        "2uzi.C": draw((15,), -64, 64),
        "Z": draw((16,), -64, 64),
    }
    return {k: (x / 64.0).astype(np.float32) for k, x in v.items()}


def entity_seq_id(sequence):
    """prep_embed.py's entity_seq_id of a sequence."""
    return "s" + hashlib.sha1(sequence.encode()).hexdigest()[:12]


# =====================================================================================================================
# chains
# =====================================================================================================================
def _chain(base, *, name, chain=None, copy=0, entity=None, eid=None, group, qkey, rows=None, ca=None, drop_ca=()):
    """A case chain from a parse chain ``base``: its rows ``rows`` (default all), CA atoms removed at rows ``drop_ca``
    (indices into ``rows``), coordinates replaced by ``ca`` (one per remaining CA), encodings from the table of
    sequence group ``qkey[0]`` and the vector of group ``group`` (:func:`_add_outputs`)."""
    n_all = len(base["row_ca"])
    rows = np.arange(n_all) if rows is None else np.asarray(rows)
    has = base["row_ca"][rows] >= 0
    src = base["row_ca"][rows][has]                       # CA indices of the base chain kept, in row order
    if drop_ca:
        drop = np.zeros(len(rows), bool)
        drop[list(drop_ca)] = True
        keep_ca = ~drop[has]
        src, has = src[keep_ca], has & ~drop
    row_ca = np.full(len(rows), -1, dtype=np.int32)
    row_ca[has] = np.arange(int(has.sum()), dtype=np.int32)
    xyz = base["ca"][src] if ca is None else ca
    c = dict(name=name, chain=chain or name, copy=copy, entity=entity or base["entity"],
             entity_seq_id=eid or base["eid"], ca=np.ascontiguousarray(xyz, dtype=np.float64),
             label_seq_id=np.ascontiguousarray(base["lsi"][src], dtype=np.int32), row_ca=row_ca,
             seq="".join(np.array(list(base["seq"]))[rows].tolist()), _rows=rows, _group=group, _qkey=qkey)
    assert len(c["ca"]) == len(c["label_seq_id"]) == int(has.sum())
    return c


def _grid(ca):
    return np.round(np.asarray(ca, dtype=np.float64) * GRID) / GRID


def _move(ca, perm=(0, 1, 2), sign=(1, 1, 1), shift=(0, 0, 0)):
    """``x'_k = sign_k x_{perm_k} + shift_k`` on grid coordinates (exact; asserted float32-exact)."""
    out = np.stack([sign[k] * ca[:, perm[k]] + float(shift[k]) for k in range(3)], axis=1)
    assert np.array_equal(out.astype(np.float32).astype(np.float64), out)
    return out


def _rot_z(ca, k):
    """``k`` quarter turns about the z axis through the origin: (x, y) -> (-y, x)."""
    for _ in range(k % 4):
        ca = _move(ca, perm=(1, 0, 2), sign=(-1, 1, 1))
    return ca


def _two_fold_z(ca):
    return _move(ca, sign=(-1, -1, 1))


def _research_name(chain, copy):
    return chain if copy == 0 else f"{chain}-{copy + 1}"


def build_cases(parse):
    """``{case id: [chain dict]}`` (module docstring), in :data:`CASE_IDS` order."""
    check_parse(parse)
    P = {(f, c["name"]): c for f in parse for c in parse[f]}
    a1, b1 = P[("1acb", "A")], P[("1acb", "B")]
    a2, b2, c2 = P[("2uzi", "A")], P[("2uzi", "B")], P[("2uzi", "C")]

    def whole(base, f, **kw):
        return _chain(base, name=base["name"], group=f"{f}.{base['name']}", qkey=(f"{f}.{base['name']}",), **kw)

    def moved(base, f, ca, chain, copy, **kw):
        return _chain(base, name=_research_name(chain, copy), chain=chain, copy=copy, ca=ca,
                      group=f"{f}.{base['name']}", qkey=(f"{f}.{base['name']}",), **kw)

    cases = {}
    cases["G1"] = [whole(a1, "1acb"), whole(b1, "1acb")]
    cases["G2"] = [whole(a2, "2uzi"), whole(b2, "2uzi"), whole(c2, "2uzi")]

    # G3: 1acb (shifted +45 x) and its 2-fold image about z (the copies do not overlap)
    g3 = []
    base3 = [(a1, _move(_grid(a1["ca"]), shift=(45, 0, 0))), (b1, _move(_grid(b1["ca"]), shift=(45, 0, 0)))]
    for copy in (0, 1):
        for base, xyz in base3:
            g3.append(moved(base, "1acb", xyz if copy == 0 else _two_fold_z(xyz), base["name"], copy))
    cases["G3"] = g3

    # G4: 1acb A shifted +40 x, then 4 quarter turns about z through the origin
    xyz4 = _move(_grid(a1["ca"]), shift=(40, 0, 0))
    cases["G4"] = [moved(a1, "1acb", _rot_z(xyz4, k), "A", k) for k in range(4)]

    # G5: 2uzi A, B's first 20 rows, Z = 12 rows of 2uzi C without any CA atom (own entity and entity_seq_id)
    z_rows = np.arange(12)
    z_seq = "".join(np.array(list(c2["seq"]))[z_rows].tolist())
    cases["G5"] = [whole(a2, "2uzi"), whole(b2, "2uzi", rows=np.arange(20)),
                   _chain(c2, name="Z", entity="9", eid=entity_seq_id(z_seq), group="Z", qkey=("Z",), rows=z_rows,
                          drop_ca=tuple(range(12)))]

    # G6: A, A shifted +60 y as chain C of another mmCIF entity (same entity_seq_id), B
    cases["G6"] = [whole(a1, "1acb"),
                   moved(a1, "1acb", _move(_grid(a1["ca"]), shift=(0, 60, 0)), "C", 0, entity="3"),
                   whole(b1, "1acb")]

    # G7: 2uzi shifted +40 x; layer m (0..2) shifted +80 m z; odd copies: the 2-fold about z of the even ones
    g7 = []
    for copy in range(6):
        for base in (a2, b2, c2):
            xyz = _move(_grid(base["ca"]), shift=(40, 0, 80 * (copy // 2)))
            g7.append(moved(base, "2uzi", _two_fold_z(xyz) if copy % 2 else xyz, base["name"], copy))
    cases["G7"] = g7

    # G8: 1acb B without any CA atom
    cases["G8"] = [_chain(b1, name="A", entity="1", group="1acb.B", qkey=("1acb.B",),
                          drop_ca=tuple(range(len(b1["row_ca"]))))]

    # G9: the mutant (1acb A's structure, own entity_seq_id and encodings, CA atoms removed at rows 100-102), 2uzi C
    cases["G9"] = [_chain(a1, name="A", entity="1", eid=_MUTANT_EID, group="mutant", qkey=("mutant",),
                          drop_ca=(100, 101, 102)),
                   _chain(c2, name="B", entity="2", group="2uzi.C", qkey=("2uzi.C",))]

    # G10: 1acb B alone (its degenerate q16 kept: no SW hit as a query, so no correspondence off the identity map)
    cases["G10"] = [whole(b1, "1acb")]

    _add_outputs(cases, P)
    for cid, chains in cases.items():
        names = [c["name"] for c in chains]
        keys = [(c["chain"], c["copy"]) for c in chains]
        assert len(set(names)) == len(names) and len(set(keys)) == len(keys), cid
    return cases


def _add_outputs(cases, P):
    """q16, codes and the chain vector of every chain (module docstring)."""
    vec = _vectors()
    bases = {"1acb.A": P[("1acb", "A")], "1acb.B": P[("1acb", "B")], "2uzi.A": P[("2uzi", "A")],
             "2uzi.B": P[("2uzi", "B")], "2uzi.C": P[("2uzi", "C")]}
    tables = {k: _q_table((i,), len(b["row_ca"])) for i, (k, b) in enumerate(sorted(bases.items()))}
    noise = _rng(4).integers(-48, 49, size=tables["1acb.A"].shape)
    tables["mutant"] = np.clip(tables["1acb.A"] + noise, -127, 127)
    tables["Z"] = _q_table((99,), 12)
    for ci, cid in enumerate(CASE_IDS):
        for k, c in enumerate(cases[cid]):
            Q = tables[c["_qkey"][0]][c.pop("_rows")]
            q = np.tile(Q[:1], (len(Q), 1)) if c["_qkey"][0] == "1acb.B" else Q
            c["q16"] = np.ascontiguousarray((q / 64.0).astype(np.float16))
            assert np.array_equal(c["q16"].astype(np.float64) * 64.0, q.astype(np.float64))
            c["codes"] = _codes(Q, (ci, k))
            c["vector"] = vec[c.pop("_group")].copy()
            c.pop("_qkey")


# =====================================================================================================================
# helpers for the generator and the tests
# =====================================================================================================================
def gate_cosines(cases):
    """``{(eid_q, eid_t): cosine}`` of every pair of distinct entity_seq_ids (float64, the record's normalisation
    order: ``v / norm(v)``, then a dot product): the margin check of the module docstring."""
    v = {}
    for chains in cases.values():
        for c in chains:
            x = c["vector"].astype(np.float64)
            v[c["entity_seq_id"]] = x / np.sqrt(np.sum(x * x))
    return {(a, b): float(np.sum(v[a] * v[b])) for a in sorted(v) for b in sorted(v) if a != b}


def case_digest(cases):
    """sha256 over every array and string of the cases (determinism and the golden's meta)."""
    h = hashlib.sha256()
    for cid in CASE_IDS:
        for c in cases[cid]:
            for k in sorted(c):
                v = c[k]
                h.update(k.encode())
                if isinstance(v, np.ndarray):
                    h.update(str(v.dtype).encode() + str(v.shape).encode() + np.ascontiguousarray(v).tobytes())
                else:
                    h.update(repr(v).encode())
    return h.hexdigest()
