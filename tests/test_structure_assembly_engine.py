"""P11 step 5: the engine of the assembly path of the structural Stage 2 (the port of research algorithm C).

* Goldens: the ten assemblies of ``tests/structure_assembly_cases.py`` (100 ordered pairs), scored by the RESEARCH
  engine (``assembly/allvsall/code_e`` under the full_e configuration, traced with the dual harness hooks) on NERSC
  and stored in ``tests/data/structure_assembly_goldens.npz`` (``work/p11/step5/goldens/make_assembly_goldens.py``):
  every row field, Stage A of every record, and the staged outputs (chain tiers, TMc and gate matrices, the
  correspondences' hash, mapper pairs / transform / score, K3 rounds, polish final pairs, d8 count and seed
  transform), read from the port through its private ``_trace`` sink. Bit for bit when :func:`golden_regime` holds
  (Linux x86-64 with the golden's numpy, scipy, numpy BLAS build and numpy SIMD extensions); elsewhere discrete
  fields exactly and floats to a tolerance for the pairs a Mac probe of the research engine marked ``portable``.
* Cross-checks without research code (X1-X11): batching and order invariance, self pairs, rigid motion, the gate
  switched off (``kappa=None``), counter invariants, identity maps, the D8 alignment API, scoring in a thread, Stage A
  owned by the record, chains without a CA atom.
* S8: FoldMatch's own parse of the fixtures (``records.assembly_chains``) equals the golden's research parse.

numpy and pytest only at import (no torch, no biotite; threadpoolctl when the regime is checked): the kernel CI jobs
run this file.
"""
import dataclasses
import hashlib
import importlib
import json
import sys
import threading
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from unittest import mock

import numpy as np
import pytest

import structure_assembly_cases as C
from foldmatch import _native
from foldmatch.structural import system as S

GOLDENS = Path(__file__).parent / "data" / "structure_assembly_goldens.npz"
GOLDENS_SHA256 = "9bd948337cf10b4fb7d7542abbd04a504da1e4b7ac8e6598a22fd799c707e56c"
PDB = Path(__file__).parent / "resources" / "pdb"
SYSTEM = S.get(S.DEFAULT_STRUCTURE_CODES)
EVENTS = ("sw", "step1", "cell", "mapper", "start", "iterate", "polish", "pair")
ROW_INT = ("n_pairs", "n_map", "qL", "tL", "qn", "tn", "n_ident", "n_und", "n_gated", "n_sw_tiers", "n_tmc",
           "n_related_ep", "n_sw_corr")
RECORD_FIELDS = ("qL", "tL", "qn", "tn")
#: tolerance mode (off the golden regime): relative / absolute tolerance per float family
TOL = {"row__qtm": (1e-9, 1e-12), "row__ttm": (1e-9, 1e-12), "tmc": (1e-9, 1e-12), "s": (1e-9, 1e-12),
       "gate": (1e-12, 1e-15), "T": (1e-6, 1e-9), "given": (1e-6, 1e-9), "cen": (1e-12, 1e-12),
       "rmax_c": (1e-12, 1e-12), "rmax": (1e-12, 1e-12)}
_ENGINE_MODULE = "foldmatch.structural.assembly"


# =====================================================================================================================
# the engine (W2) and the golden file
# =====================================================================================================================
def _engine():
    """The engine modules, or a skip while the engine is not part of this checkout (any other import error fails)."""
    try:
        assembly = importlib.import_module(_ENGINE_MODULE)
    except ModuleNotFoundError as e:
        if e.name == _ENGINE_MODULE:
            pytest.skip(f"{_ENGINE_MODULE} is not in this checkout (the engine package W2 is not merged yet)")
        raise
    from foldmatch.structural import cells, mapper
    return assembly, cells, mapper


@pytest.fixture(scope="module")
def engine(fmsw_libs):
    return _engine()


@pytest.fixture(scope="module")
def gold():
    return dict(np.load(GOLDENS, allow_pickle=False))


def golden_meta(gold) -> dict:
    return json.loads(bytes(np.asarray(gold["meta_json"], dtype=np.uint8)).decode())


def numpy_blas() -> Optional[dict]:
    """numpy's own BLAS (the threadpoolctl entry under numpy's package or ``.libs`` folder): internal_api, version,
    architecture; None when it cannot be told."""
    try:
        import threadpoolctl
    except ImportError:
        return None
    root = str(Path(np.__file__).resolve().parent)
    for d in threadpoolctl.threadpool_info():
        fp = str(Path(d.get("filepath", "")).resolve())
        if d.get("user_api") == "blas" and (fp.startswith(root + "/") or fp.startswith(root + ".libs/")):
            return {k: d.get(k) for k in ("internal_api", "version", "architecture")}
    return None


def _version(dist: str) -> Optional[str]:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def numpy_simd() -> List[str]:
    """numpy's own enabled x86 SIMD extensions that pick its argsort / ufunc paths (AVX512*, AVX2, FMA3; sorted)."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as feats
    except ImportError:                                     # numpy < 2
        from numpy.core._multiarray_umath import __cpu_features__ as feats
    return sorted(k for k, v in feats.items() if v and (k.startswith("AVX512") or k in ("AVX2", "FMA3")))


def golden_regime(meta) -> Tuple[bool, str]:
    """(exact, why): Linux x86-64, numpy and scipy versions, numpy's own BLAS (internal_api, version, architecture)
    and numpy's enabled SIMD extensions (:func:`numpy_simd`) equal to the golden's. Besides the C kernels, the
    engine's numpy parts (Stage A's SVD and products, the chain vectors' norms and dot products, argsort, cbrt) follow
    the wheel, the BLAS kernel chosen for the CPU and numpy's own CPU dispatch; threads are not part of the guard
    (scoring runs with BLAS at one thread)."""
    want = meta["regime"]
    machine = _native.normalized_machine()
    if not (sys.platform.startswith("linux") and machine == "x86_64"):
        return False, f"exact goldens need Linux x86-64 (this is {sys.platform} {machine})"
    have = {"numpy": np.__version__, "scipy": _version("scipy"), "numpy_blas": numpy_blas(),
            "numpy_simd": numpy_simd()}
    for key in ("numpy", "scipy", "numpy_blas", "numpy_simd"):
        if have[key] != want.get(key):
            return False, f"{key} {have[key]} differs from the goldens' {want.get(key)}"
    return True, (f"golden regime: numpy {want['numpy']}, scipy {want['scipy']}, numpy BLAS {want['numpy_blas']}, "
                  f"numpy SIMD {want['numpy_simd']}")


# =====================================================================================================================
# the port on the cases
# =====================================================================================================================
def assembly_chain(assembly, c, *, codes=True, q16=True):
    """The engine's chain of a case chain (the research npz -> AssemblyChain map of DESIGN §2.4.8; key = FoldMatch's
    (chain id, copy))."""
    n = len(c["row_ca"])
    res_id = np.zeros(n, dtype=np.int32)
    res_id[c["row_ca"] >= 0] = c["label_seq_id"]
    return assembly.AssemblyChain(name=c["chain"], copy=c["copy"], entity=c["entity"],
                                  entity_seq_id=c["entity_seq_id"], vector=c["vector"], row_ca=c["row_ca"],
                                  ca=c["ca"], res_id=res_id, ins_code=" " * n,
                                  codes=c["codes"] if codes else None, q16=c["q16"] if q16 else None)


def build_records(assembly, cases, ids=C.CASE_IDS) -> Dict[str, object]:
    """One record per case (both roles: codes and q16), built in one outer BLAS regime (DESIGN X14)."""
    from foldmatch.search import code_alignment
    with code_alignment._in_process_regime():
        return {cid: assembly.AssemblyRecord(cid, [assembly_chain(assembly, c) for c in cases[cid]]) for cid in ids}


class TraceSink:
    """The ``_trace`` sink: the events of each pair (references; converted after the call), closed by ``"pair"``."""

    def __init__(self):
        self.pairs: List[dict] = []
        self._cur = {"sw": []}

    def __call__(self, event, payload):
        assert event in EVENTS, event
        if event == "sw":
            self._cur["sw"].append(payload)
            return
        assert event not in self._cur, f"{event} twice in one pair"
        self._cur[event] = payload
        if event == "pair":
            self.pairs.append(self._cur)
            self._cur = {"sw": []}


def run_port(assembly, records, queries=C.CASE_IDS, targets=C.CASE_IDS, **kw):
    """``{(q, t): (AssemblyPairScore, events)}``: one ``score_assemblies`` call per query with all its targets (X19)."""
    out = {}
    for q in queries:
        sink = TraceSink()
        rows = assembly.score_assemblies(records[q], [records[t] for t in targets], SYSTEM, _trace=sink, **kw)
        assert len(rows) == len(targets) == len(sink.pairs)
        for t, row, ev in zip(targets, rows, sink.pairs):
            assert (row.query, row.target) == (q, t) and ev["pair"] is row
            out[(q, t)] = (row, ev)
    return out


def _tf12(T):
    if T is None:
        return np.zeros(0, np.float64)
    return np.concatenate([np.asarray(T[0], np.float64).ravel(), np.asarray(T[1], np.float64).ravel()])


def corr_sha(items):
    """make_assembly_goldens.corr_sha: sha256 of [(i, j, int32 (n, 2))] in insertion order."""
    h = hashlib.sha256()
    for i, j, arr in items:
        arr = np.ascontiguousarray(np.asarray(arr).reshape(-1, 2), dtype=np.int32)
        h.update(np.array([i, j, len(arr)], np.int64).tobytes())
        h.update(arr.tobytes())
    return h.hexdigest()


def _kept(cases, cid, rec):
    keys = [(c["chain"], c["copy"]) for c in cases[cid]]
    return np.array([keys.index(tuple(k)) for k in rec.chain_keys], np.int64)


def flatten_port(cases, records, results) -> Dict[str, np.ndarray]:
    """The port's outputs in the golden's layout (make_assembly_goldens.flatten)."""
    out = {}
    for cid in C.CASE_IDS:
        r = records[cid]
        p = f"rec__{cid}__"
        out[p + "kept"] = _kept(cases, cid, r)
        out[p + "L"] = np.array(r.L, np.int64)
        out[p + "rep"] = np.asarray(r.rep, np.int64)
        out[p + "chain_ent"] = np.asarray(r.chain_ent, np.int64)
        out[p + "cen"] = np.asarray(r.side.cen, np.float64).reshape(-1, 3)
        out[p + "rmax_c"] = np.asarray(r.side.rmax_c, np.float64)
        out[p + "rmax"] = np.array(r.side.rmax, np.float64)
        out[p + "orbits"] = np.asarray(r.side.orbits, np.int64)
    rows = {k: [] for k in ("status", "reason", "qtm", "ttm") + ROW_INT}
    for k, (q, t) in enumerate(C.PAIRS):
        s, ev = results[(q, t)]
        rows["status"].append(s.status)
        rows["reason"].append(s.reason if s.status == "empty" else "")
        rows["qtm"].append(float(s.qtm))
        rows["ttm"].append(float(s.ttm))
        vals = dict(n_pairs=s.n_aligned, n_map=s.n_chain_pairs, qL=s.qL, tL=s.tL, qn=s.qn, tn=s.tn,
                    **dataclasses.asdict(s.counts))
        for f in ROW_INT:
            rows[f].append(int(vals[f]))
        nq, nt = records[q].n_chains, records[t].n_chains
        s1 = ev.get("step1")
        if s1 is not None:
            out[f"s1__{k}__tiers"] = np.asarray(s1.codes, np.int8).reshape(nq, nt)
            out[f"s1__{k}__tmc"] = np.asarray(s1.R, np.float64)
            out[f"s1__{k}__gate"] = np.asarray(s1.gate_cos, np.float64)
        cell = ev.get("cell")
        if cell is not None:
            out[f"cell__{k}__corr_sha"] = np.array(corr_sha(cell.corr))
            out[f"cell__{k}__mi"] = np.array(sorted(tuple(x) for x in cell.mi), np.int64).reshape(-1, 2)
            out[f"cell__{k}__fallback"] = np.array(bool(cell.fallback))
        mp = ev.get("mapper")
        if mp is not None:
            out[f"map__{k}__pairs"] = np.array([tuple(x) for x in mp.pairs], np.int64).reshape(-1, 2)
            out[f"map__{k}__T"] = _tf12(mp.transform)
            out[f"map__{k}__s"] = np.array(mp.detail.s, np.float64)
        it = ev.get("iterate")
        if it is not None:
            for f in ("rounds", "rounds_adopted", "max_iter"):
                out[f"it__{k}__{f}"] = np.array(int(getattr(it, f)), np.int64)
        pol = ev.get("polish")
        if pol is not None:
            out[f"pol__{k}__n_within_d8"] = np.array(int(pol.score.n_within_d8), np.int64)
            fp = pol.final_pairs
            out[f"pol__{k}__units"] = np.array([(i, j, len(qi)) for i, j, qi, _ti in fp], np.int64).reshape(-1, 3)
            out[f"pol__{k}__qi"] = np.ascontiguousarray(
                np.concatenate([np.asarray(x[2]) for x in fp]) if fp else np.zeros(0), dtype=np.int32)
            out[f"pol__{k}__ti"] = np.ascontiguousarray(
                np.concatenate([np.asarray(x[3]) for x in fp]) if fp else np.zeros(0), dtype=np.int32)
            out[f"pol__{k}__given"] = _tf12(pol.given)
    out["row__status"] = np.array(rows["status"])
    out["row__reason"] = np.array(rows["reason"])
    out["row__qtm"] = np.array(rows["qtm"], np.float64)
    out["row__ttm"] = np.array(rows["ttm"], np.float64)
    for f in ROW_INT:
        out[f"row__{f}"] = np.array(rows[f], np.int64)
    return out


def port_outputs(cases):
    """The port on every golden pair, flattened (also make_assembly_goldens.py compare)."""
    assembly, _, _ = _engine()
    records = build_records(assembly, cases)
    return flatten_port(cases, records, run_port(assembly, records))


def _family(key):
    return key if key.startswith("row__") else key.split("__")[-1]


def _discrete(key):
    return _family(key) not in TOL


def differences(gold, got, *, exact: bool, portable=None) -> List[str]:
    """Every difference between the golden's research outputs and the port's: bit for bit when ``exact``; otherwise
    record fields and discrete pair fields exactly, floats to :data:`TOL`, pair fields only for ``portable`` pairs
    (status and record-derived row fields for every pair)."""
    n = len(C.PAIRS)
    portable = np.ones(n, bool) if portable is None else np.asarray(portable, bool)
    keys = sorted(set(got) | {k for k in gold if k.startswith(("rec__", "row__", "s1__", "cell__", "map__", "it__",
                                                                "pol__"))})
    bad = []
    for key in keys:
        if key not in gold or key not in got:
            if key.startswith("rec__") or portable[int(key.split("__")[1])]:
                bad.append(f"{key}: only in the {'port' if key in got else 'golden'}")
            continue
        want, have = np.asarray(gold[key]), np.asarray(got[key])
        if key.startswith("row__"):
            for k in range(n):
                if not (portable[k] or exact or key in ("row__status",) + tuple(f"row__{f}" for f in RECORD_FIELDS)):
                    continue
                if not _same(key, want[k], have[k], exact):
                    bad.append(f"{key} {C.PAIRS[k][0]}/{C.PAIRS[k][1]}: golden {_show(want[k])}, port {_show(have[k])}")
            continue
        if not key.startswith("rec__") and not exact and not portable[int(key.split("__")[1])]:
            continue
        if not _same(key, want, have, exact):
            bad.append(f"{key}: golden {_show(want)}, port {_show(have)}")
    return bad


def _show(a):
    """A value for a difference message: floats as float.hex (the bits), large arrays by shape and dtype."""
    a = np.asarray(a)
    if a.size > 12:
        return f"{a.dtype}{list(a.shape)}"
    if a.dtype.kind == "f":
        return f"{[float(x).hex() for x in a.ravel()]}"
    return repr(a.tolist())


def _same(key, want, have, exact):
    want, have = np.asarray(want), np.asarray(have)
    if want.shape != have.shape:
        return False
    if exact or _discrete(key):
        return want.dtype == have.dtype and want.tobytes() == have.tobytes()
    rtol, atol = TOL[_family(key)]
    want, have = want.astype(np.float64), have.astype(np.float64)
    return bool(np.allclose(have, want, rtol=rtol, atol=atol, equal_nan=True)
                and np.array_equal(np.isfinite(want), np.isfinite(have)))


@pytest.fixture(scope="module")
def cases(gold):
    return C.build_cases(C.parse_from_npz(gold))


@pytest.fixture(scope="module")
def records(engine, cases):
    return build_records(engine[0], cases)


@pytest.fixture(scope="module")
def port(engine, records):
    return run_port(engine[0], records)


def _row(s, ids=True):
    """Every field of a pair score except the timers, floats as float.hex."""
    head = (s.query, s.target) if ids else ()
    return head + (s.status, float(s.qtm).hex(), float(s.ttm).hex(), s.n_aligned, s.n_chain_pairs, s.qL, s.tL, s.qn,
                   s.tn, dataclasses.astuple(s.counts), s.reason, s.stage, s.chains)


# =====================================================================================================================
# goldens
# =====================================================================================================================
def test_goldens_file():
    assert hashlib.sha256(GOLDENS.read_bytes()).hexdigest() == GOLDENS_SHA256


def test_goldens_cover_the_pairs_and_the_coverage_gate(gold):
    meta = golden_meta(gold)
    assert [tuple(p) for p in meta["pairs"]] == list(C.PAIRS)
    assert gold["portable"].shape == (len(C.PAIRS),) and gold["portable"].dtype == bool
    assert all(v > 0 for k, v in meta["coverage"].items() if k != "error_or_timeout"), meta["coverage"]
    assert meta["coverage"]["error_or_timeout"] == 0
    assert set(gold["row__status"].tolist()) == {"ok", "empty"}


def test_cases_are_deterministic_and_make_the_goldens_inputs(gold):
    parse = C.parse_from_npz(gold)
    a, b = C.build_cases(parse), C.build_cases(parse)
    assert C.case_digest(a) == C.case_digest(b) == golden_meta(gold)["case_digest"]
    margins = [abs(c - 0.25) for c in C.gate_cosines(a).values()]
    assert min(margins) >= 0.1


def test_engine_reproduces_the_research_engine_exactly(gold, cases, records, port):
    exact, why = golden_regime(golden_meta(gold))
    if not exact:
        pytest.skip(why)
    bad = differences(gold, flatten_port(cases, records, port), exact=True)
    assert not bad, f"{len(bad)} differences from the research engine, first: {bad[:20]}"


def test_engine_within_tolerance(gold, cases, records, port):
    bad = differences(gold, flatten_port(cases, records, port), exact=False, portable=gold["portable"])
    assert not bad, f"{len(bad)} differences from the research engine, first: {bad[:20]}"


# =====================================================================================================================
# cross-checks (no research code)
# =====================================================================================================================
def test_x1_batching_does_not_change_a_pair(engine, records, port):
    assembly = engine[0]
    for q in C.CASE_IDS:
        one = [assembly.score_assemblies(records[q], [records[t]], SYSTEM)[0] for t in C.CASE_IDS]
        chunked = [s for k in range(0, len(C.CASE_IDS), 4)
                   for s in assembly.score_assemblies(records[q], [records[t] for t in C.CASE_IDS[k:k + 4]], SYSTEM)]
        want = [_row(port[(q, t)][0]) for t in C.CASE_IDS]
        assert [_row(s) for s in one] == want
        assert [_row(s) for s in chunked] == want


def test_x2_target_order_does_not_change_a_pair(engine, records, port):
    assembly = engine[0]
    order = list(reversed(C.CASE_IDS[1::2])) + list(C.CASE_IDS[0::2])
    for q in ("G1", "G7", "G9"):
        got = assembly.score_assemblies(records[q], [records[t] for t in order], SYSTEM)
        assert [_row(s) for s in got] == [_row(port[(q, t)][0]) for t in order]


def test_x3_self_pairs(records, port):
    for cid, rec in records.items():
        s = port[(cid, cid)][0]
        if rec.n_chains == 0:
            assert s.status == "empty"
            continue
        assert s.status == "ok", cid
        assert s.counts.n_ident == len(rec.ent_seq), cid
        assert s.tm >= 1 - 1e-12, (cid, s.qtm, s.ttm)


def _row_without_tm(s):
    r = _row(s, ids=False)
    return r[:1] + r[3:]


def _moved(chains):
    """The case moved by a proper rotation that permutes the axes ((x, y, z) -> (y, z, x)) and an integer shift."""
    out = []
    for c in chains:
        c = dict(c)
        c["ca"] = np.stack([c["ca"][:, 1] + 7.0, c["ca"][:, 2] - 3.0, c["ca"][:, 0] + 11.0], axis=1)
        out.append(c)
    return out


def test_x4_rigid_motion_of_the_target(engine, cases, records, port):
    assembly = engine[0]
    ids = ("G1", "G2", "G9")
    moved = {cid: assembly.AssemblyRecord(cid + "m", [assembly_chain(assembly, c) for c in _moved(cases[cid])])
             for cid in ids}
    for q in ids:
        got = assembly.score_assemblies(records[q], [moved[t] for t in ids], SYSTEM)
        for t, s in zip(ids, got):
            ref = port[(q, t)][0]
            assert _row_without_tm(s) == _row_without_tm(ref), (q, t)
            np.testing.assert_allclose([s.qtm, s.ttm], [ref.qtm, ref.ttm], rtol=1e-9, atol=1e-12, err_msg=f"{q}/{t}")


def test_x5_no_gate(engine, records, port):
    assembly = engine[0]
    nogate = run_port(assembly, records, kappa=None)
    changed = 0
    for pair, (s, _) in nogate.items():
        assert s.counts.n_gated == 0, pair
        ref = port[pair][0]
        if ref.counts.n_gated == 0:
            assert _row(s) == _row(ref), pair
        else:
            changed += 1
    assert changed > 0


def test_x6_counter_invariants(records, port):
    for (q, t), (s, ev) in port.items():
        c = s.counts
        assert c.n_ident + c.n_und + c.n_gated + c.n_sw_tiers == len(records[q].ent_seq) * len(records[t].ent_seq)
        assert c.n_tmc <= c.n_sw_tiers
        cell = ev.get("cell")
        assert (s.status == "empty") == (cell is not None and cell.empty_reason is not None), (q, t)
        if cell is not None:
            assert bool(cell.fallback) == (c.n_related_ep == 0), (q, t)
            if s.status == "empty":
                assert s.reason == cell.empty_reason
        if s.status != "ok":
            assert (s.qtm, s.ttm, s.n_aligned, s.n_chain_pairs) == (0.0, 0.0, 0, 0)


def test_x7_identity_map_is_intersect1d_value_order(engine):
    cells = engine[1]
    a = np.array([1, 2, 3, 7, 8, 9, 15, 16], np.int32)            # gaps
    b = np.array([16, 3, 9, 1, 2, 40, 8, 5, 15], np.int32)        # a permuted chain with extra and missing positions
    _, ia, ib = np.intersect1d(a.astype(np.int64), b.astype(np.int64), assume_unique=True, return_indices=True)
    got = cells.identity_map(a, b)
    assert np.array_equal(np.asarray(got).reshape(-1, 2), np.stack([ia, ib], axis=1))
    assert cells.identity_map(np.array([1, 2, 2], np.int32), b) is None          # repeated positions: no map


def _residue_keys(cases, cid, rec):
    """Global CA index (kept chains concatenated) -> AssemblyResidueKey."""
    keys = []
    by_key = {(c["chain"], c["copy"]): c for c in cases[cid]}
    for k in rec.chain_keys:
        c = by_key[tuple(k)]
        keys += [(c["chain"], c["copy"], int(r), "") for r in c["label_seq_id"].tolist()]
    return keys


def test_x8_alignment_api_gives_the_scores(engine, cases, records, port):
    from foldmatch.structural import polish, tmscore
    assembly = engine[0]
    for (q, t), (s, ev) in port.items():
        if t not in ("G1", "G3", "G5", "G8", "G9", "G10"):
            continue
        aln = assembly.align_assemblies(records[q], records[t], SYSTEM)
        assert _row(aln.score) == _row(s), (q, t)
        assert sum(n for _, _, n in aln.chain_pairs) == s.n_aligned == len(aln.query_keys) == len(aln.target_keys)
        assert len(aln.chain_pairs) == s.n_chain_pairs, (q, t)
        if s.status != "ok":
            _assert_non_ok_alignment(aln)
            continue
        pol = ev["polish"]
        assert (float(pol.qtm), float(pol.ttm)) == (s.qtm, s.ttm)
        qk, tk = _residue_keys(cases, q, records[q]), _residue_keys(cases, t, records[t])
        assert list(aln.query_keys) == [qk[i] for i in np.asarray(pol.q_global).tolist()], (q, t)
        assert list(aln.target_keys) == [tk[i] for i in np.asarray(pol.t_global).tolist()], (q, t)
        assert aln.within_d8.dtype == bool and aln.within_d8.shape == (s.n_aligned,)
        if s.n_aligned == 0:                    # an empty mapper answer: scored 0 by the min-pairs rule
            assert aln.transform is None
            continue
        # the final scorer re-run on the final pairs with the seed `given` gives (qtm, ttm) bit for bit (T X8)
        X = np.asarray(records[q].ca_all, np.float64)[np.asarray(pol.q_global)]
        Y = np.asarray(records[t].ca_all, np.float64)[np.asarray(pol.t_global)]
        again = tmscore.apply_min_pairs_rule(tmscore.tm_score_bounded(X, Y, records[q].L, records[t].L,
                                                                      seeds=[pol.given], n_it=polish.N_IT))
        assert (float(again.qtm).hex(), float(again.ttm).hex()) == (float(s.qtm).hex(), float(s.ttm).hex()), (q, t)
        assert np.array_equal(aln.within_d8, np.asarray(pol.score.mask_d8, bool))
        assert int(aln.within_d8.sum()) == pol.score.n_within_d8
        want = pol.score.transform_q if s.qtm >= s.ttm else pol.score.transform_t
        if want is None:
            assert aln.transform is None
        else:
            assert _tf12(aln.transform).tobytes() == _tf12(want).tobytes(), (q, t)


def _assert_non_ok_alignment(aln):
    assert aln.chain_pairs == () and aln.query_keys == () and aln.target_keys == ()
    assert aln.within_d8.dtype == bool and aln.within_d8.shape == (0,)
    assert aln.transform is None


def test_x8_non_ok_alignments_are_empty(engine, records):
    assembly = engine[0]
    empty = assembly.align_assemblies(records["G1"], records["G8"], SYSTEM)
    assert empty.score.status == "empty"
    _assert_non_ok_alignment(empty)
    timeout = assembly.align_assemblies(records["G1"], records["G9"], SYSTEM, time_limit=0.0)
    assert timeout.score.status == "timeout" and timeout.score.tm == 0.0
    _assert_non_ok_alignment(timeout)


def test_x9_scoring_in_a_thread(engine, records, port):
    assembly = engine[0]
    got = {}

    def work():
        got["rows"] = assembly.score_assemblies(records["G9"], [records[t] for t in C.CASE_IDS], SYSTEM)

    th = threading.Thread(target=work)
    th.start()
    th.join()
    assert [_row(s) for s in got["rows"]] == [_row(port[("G9", t)][0]) for t in C.CASE_IDS]


def test_x10_stage_a_is_built_once_per_record(engine, cases, records, port):
    assembly, _, mapper = engine
    build = mapper.MapperSide.build
    with mock.patch.object(mapper.MapperSide, "build", side_effect=build) as spy:
        own = build_records(assembly, cases, ids=("G3", "G4", "G9"))
        assert spy.call_count == 3
        for _ in range(2):
            rows = assembly.score_assemblies(own["G4"], [own["G3"], own["G4"], own["G9"]], SYSTEM)
        assert spy.call_count == 3
    assert [_row(s) for s in rows] == [_row(port[("G4", t)][0]) for t in ("G3", "G4", "G9")]


def _chain_record(c):
    from foldmatch.structural.records import ChainRecord
    n = len(c["row_ca"])
    res_id = np.zeros(n, dtype=np.int32)
    res_id[c["row_ca"] >= 0] = c["label_seq_id"]
    return ChainRecord(name=c["chain"], codes=c["codes"], row_ca=c["row_ca"], ca=c["ca"].astype(np.float32),
                       res_id=res_id, ins_code=" " * n, sequence=c["seq"], entity_seq_id=c["entity_seq_id"],
                       vector=c["vector"], entity=c["entity"], copy=c["copy"])


def test_x10_record_from_store_records_equals_record_from_chains(engine, cases, records, port):
    assembly = engine[0]
    for cid in ("G3", "G5", "G9"):
        rec = assembly.AssemblyRecord.from_records(cid, [_chain_record(c) for c in cases[cid]],
                                                   q16=[c["q16"] for c in cases[cid]])
        ref = records[cid]
        assert rec.chain_keys == ref.chain_keys and rec.L == ref.L
        for name in ("cen", "rmax_c", "rmax", "orbits"):
            assert np.asarray(getattr(rec.side, name)).tobytes() == np.asarray(getattr(ref.side, name)).tobytes()
        rows = assembly.score_assemblies(rec, [records[t] for t in C.CASE_IDS], SYSTEM)
        assert [_row(s) for s in rows] == [_row(port[(cid, t)][0]) for t in C.CASE_IDS]


def test_x11_a_chain_without_ca_is_dropped(engine, cases, records, port):
    assembly = engine[0]
    assert any(len(c["ca"]) == 0 for c in cases["G5"])
    without = assembly.AssemblyRecord("G5", [assembly_chain(assembly, c) for c in cases["G5"] if len(c["ca"])])
    ref = records["G5"]
    assert without.chain_keys == ref.chain_keys and without.L == ref.L and without.n_chains == ref.n_chains
    rows = assembly.score_assemblies(without, [records[t] for t in C.CASE_IDS], SYSTEM)
    assert [_row(s) for s in rows] == [_row(port[("G5", t)][0]) for t in C.CASE_IDS]
    for q in C.CASE_IDS:
        s = assembly.score_assemblies(records[q], [without], SYSTEM)[0]
        assert _row(s) == _row(port[(q, "G5")][0]), q


# =====================================================================================================================
# S8: FoldMatch's parse of the fixtures = the goldens' research parse
# =====================================================================================================================
def test_s8_foldmatch_parse_equals_the_golden_parse(gold):
    pytest.importorskip("biotite", reason="the parse needs biotite (not installed in the kernel CI jobs)")
    pytest.importorskip("esm", reason="the parse needs esm (not installed in the kernel CI jobs)")
    from foldmatch.structural import records as R
    if not hasattr(R, "assembly_chains"):
        pytest.skip("records.assembly_chains is not in this checkout (the store/build package W1 is not merged yet)")
    from foldmatch.utils.structure_parser import get_structure_from_src
    parse = C.parse_from_npz(gold)
    for f in C.FIXTURES:
        structure, entities = get_structure_from_src(str(PDB / f"{f}.cif"), "mmcif", entities=True)
        got = R.assembly_chains(structure, entities, 0)
        want = parse[f]
        assert [info.geometry.name for _, info in got] == [c["name"] for c in want], f
        for (protein, info), c in zip(got, want):
            g = info.geometry
            has = np.isfinite(np.asarray(g.ca)).all(axis=1)
            row_ca = np.full(len(has), -1, np.int32)
            row_ca[has] = np.arange(int(has.sum()), dtype=np.int32)
            where = f"{f} {c['name']}"
            assert (info.copy, info.entity, info.entity_seq_id) == (0, c["entity"], c["eid"]), where
            assert protein.sequence == c["seq"], where
            assert np.array_equal(row_ca, c["row_ca"]), where
            assert np.asarray(g.ca)[has].astype(np.float64).tobytes() == c["ca"].tobytes(), where
            assert np.array_equal(np.asarray(g.res_id)[has].astype(np.int32), c["lsi"]), where
