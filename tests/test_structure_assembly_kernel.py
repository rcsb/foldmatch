"""The assembly path's C kernel (``foldmatch.structural.assembly_kernel``, ``_native/fmstruct/assembly.c``) against the
Python stages it replaces: every value bit for bit, on this machine.

* the pairs of tests/structure_assembly_cases.py and of random assemblies (repeated chains on and off a symmetry,
  repeated and shuffled residue numbers, rows without a CA, short, constant and CA-less chains, noisy copies): rows with
  their counters, alignments, orbits, through ``score_assemblies``, ``score_stored`` and ``align_assemblies``;
* the constants of assembly.c against the Python ones;
* what is the kernel's own: the time limit, cancelling, Ctrl-C, pairs left to Python, several threads on one query.
"""
import ctypes
import dataclasses
import itertools
import logging
import math
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import structure_assembly_cases as C
from foldmatch import _native
from foldmatch.errors import PairScoringError
from foldmatch.structural import assembly, assembly_kernel, chain, mapper, native, polish, stepone, tmscore
from foldmatch.structural import system as structure_system
from foldmatch.structural.assembly import (AssemblyChain, AssemblyRecord, align_assemblies, score_assemblies,
                                            score_stored)
from foldmatch.structural.records import ChainRecord

GOLDENS = Path(__file__).resolve().parent / "data" / "structure_assembly_goldens.npz"
_SRC = Path(__file__).resolve().parents[1] / "src"
LOGGER = "foldmatch.structural"
N_RANDOM = 60


@pytest.fixture(scope="module")
def system(fmsw_libs):
    return structure_system.get(structure_system.DEFAULT_STRUCTURE_CODES)


# =====================================================================================================================
# assemblies
# =====================================================================================================================
@pytest.fixture(scope="module")
def case_records(system):
    def chain(c):
        res_id = np.zeros(len(c["row_ca"]), np.int32)
        res_id[c["row_ca"] >= 0] = c["label_seq_id"]
        return AssemblyChain(name=c["chain"], copy=c["copy"], entity=c["entity"], entity_seq_id=c["entity_seq_id"],
                             vector=c["vector"], row_ca=c["row_ca"], ca=c["ca"], res_id=res_id,
                             ins_code=" " * len(res_id), codes=c["codes"], q16=c["q16"])
    with np.load(GOLDENS, allow_pickle=False) as z:
        cases = C.build_cases(C.parse_from_npz(z))
    return {cid: AssemblyRecord(cid, [chain(c) for c in cases[cid]]) for cid in C.CASE_IDS}


_FAMILIES = 5


def _family(k):
    """A protein family: 64-column encodings and a compact CA trace of 90 residues."""
    rng = np.random.default_rng([77, k])
    step = rng.normal(size=(90, 3))
    walk = np.cumsum(3.8 * step / np.linalg.norm(step, axis=1, keepdims=True), axis=0)
    return rng.normal(size=(90, 64)), (walk - walk.mean(0)) * 0.6, rng.normal(size=32)


def _rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def random_assembly(seed: int) -> AssemblyRecord:
    """1 to 7 chains of up to three families, some of them copies placed by a cyclic symmetry."""
    rng = np.random.default_rng([4242, seed])
    chains = []
    cyclic, total = bool(rng.integers(2)), int(rng.integers(1, 8))
    families = rng.choice(_FAMILIES, size=int(rng.integers(1, 4)), replace=False)
    noise = float(rng.choice([0.0, 0.3, 1.5]))
    while len(chains) < total:
        m = int(rng.choice(families))
        rows, ca, vector = _family(m)
        a, b = (0, 90) if rng.random() < 0.6 else (int(rng.integers(0, 30)), int(rng.integers(45, 91)))
        if rng.random() < 0.1:
            b = a + int(rng.integers(1, 29))                                    # under LMIN
        variant = int(rng.integers(3))                                          # entities of a family: its variants
        q = np.random.default_rng([5, m, variant]).normal(size=(90, 64)) * (0, 0.3, 1.2)[variant] + rows
        q, x = q[a:b], ca[a:b] + rng.normal(size=(b - a, 3)) * noise
        n = len(q)
        has = rng.random(n) > 0.05
        if rng.random() < 0.05:
            has[:] = False                                                      # no CA at all
        if rng.random() < 0.05:
            q = np.repeat(q[:1], n, axis=0)                                     # constant encodings: no alignment
        number = np.arange(a, b, dtype=np.int32) - (20 if rng.random() < 0.2 else 0)
        kind = rng.random()
        if kind < 0.08 and n > 4:
            number[2] = number[1]                                               # no identity map
        elif kind < 0.16:
            number = rng.permutation(number)
        copies = int(rng.integers(1, 5)) if len(chains) + 1 < total else 1
        R, shift = _rotation(rng), rng.normal(size=3) * 12 + [18, 0, 0]
        for k in range(min(copies, total - len(chains))):
            angle = 2 * math.pi * k / copies
            Z = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
            y = (x @ R.T + shift) @ Z.T if cyclic else x @ _rotation(rng).T + rng.normal(size=3) * 25
            row_ca = np.where(has, np.cumsum(has) - 1, -1)
            chains.append(AssemblyChain(
                name="ABCDEFGH"[len(chains)], copy=k, entity=f"e{m}.{variant}.{a}.{b}",
                entity_seq_id=f"s{m}.{variant}.{a}.{b}", row_ca=row_ca, ca=y[has].astype(np.float32),
                vector=(vector + rng.normal(size=32) * 0.5).astype(np.float32), res_id=number, ins_code=" " * n,
                codes=np.packbits(q > 0, axis=1), q16=q.astype(np.float16)))
    return AssemblyRecord(f"R{seed}", chains)


@pytest.fixture(scope="module")
def random_records(system):
    return [random_assembly(seed) for seed in range(N_RANDOM)]


def stored(rec: AssemblyRecord):
    """The chains of ``rec`` as an assembly structure store gives them."""
    return tuple(ChainRecord(name=c.name, codes=c.codes, row_ca=np.asarray(c.row_ca, np.int32),
                             ca=np.asarray(c.ca, np.float32), res_id=c.res_id, ins_code=c.ins_code,
                             sequence="A" * len(c.row_ca), entity_seq_id=c.entity_seq_id, vector=c.vector,
                             entity=c.entity, copy=c.copy) for c in rec.chains)


# =====================================================================================================================
# equal to the Python stages
# =====================================================================================================================
def bits(row):
    """Every field of a row but the timers, floats by their bits."""
    return tuple(v.hex() if isinstance(v, float) else v for f, v in
                 ((f.name, getattr(row, f.name)) for f in dataclasses.fields(row)) if f != "times")


def alignment_bits(a):
    transform = None if a.transform is None else tuple(np.asarray(x, np.float64).tobytes() for x in a.transform)
    return (bits(a.score), a.chain_pairs, a.query_keys, a.target_keys, a.within_d8.dtype, a.within_d8.tobytes(),
            transform)


def _no_fallback():
    """Fails if a pair goes to the Python stages after all."""
    return mock.patch.object(assembly, "_python_pair", side_effect=AssertionError("scored in Python"))


def _python(fn, *args, **kwargs):
    with C.python_stages():
        return fn(*args, **kwargs)


def test_the_golden_cases_pairs(case_records, system):
    targets = list(case_records.values())
    for q in targets:
        for kappa in (assembly.KAPPA, None):
            with _no_fallback():
                got = score_assemblies(q, targets, system, kappa=kappa)
            want = _python(score_assemblies, q, targets, system, kappa=kappa)
            assert [bits(r) for r in got] == [bits(r) for r in want], q.id


def test_random_pairs(random_records, system):
    seen = {}
    for q in random_records[::4]:
        with _no_fallback():
            got = score_assemblies(q, random_records, system)
            from_store = score_stored(q, [(t.id, stored(t)) for t in random_records], system)
        want = _python(score_assemblies, q, random_records, system)
        assert [bits(r) for r in got] == [bits(r) for r in want], q.id
        assert [bits(r) for r in from_store] == [bits(r) for r in want], q.id
        for r in want:
            seen[r.status] = seen.get(r.status, 0) + 1
            for f in dataclasses.fields(r.counts):
                seen[f.name] = seen.get(f.name, 0) + getattr(r.counts, f.name)
            seen["zero"] = seen.get("zero", 0) + (r.status == "ok" and r.tm == 0.0)
    # the pairs reach every branch the counters tell
    assert all(seen[k] for k in ("ok", "empty", "n_ident", "n_und", "n_gated", "n_sw_tiers", "n_tmc", "n_related_ep",
                                 "n_sw_corr")), seen


def test_alignments(random_records, case_records, system):
    cases = list(case_records.values())                        # their chain vectors have another length
    n_ok = 0
    for q, t in itertools.chain(itertools.product(random_records[:16:2], random_records[:24]),
                                itertools.product(cases, cases)):
        with _no_fallback():
            got = align_assemblies(q, t, system)
        assert alignment_bits(got) == alignment_bits(_python(align_assemblies, q, t, system)), (q.id, t.id)
        assert bits(got.score) == bits(score_assemblies(q, [t], system)[0])
        n_ok += got.score.status == "ok"
    assert n_ok > 100


def test_orbits(random_records, case_records):
    sizes = set()
    for rec in random_records + list(case_records.values()):
        assert assembly_kernel.orbits(rec.chains) == list(rec.side.orbits), rec.id
        sizes.add(rec.n_chains - len(set(rec.side.orbits)))
    assert len(sizes) > 2                                                       # with symmetries and without


def test_empty_assemblies(system, random_records):
    bare = random_records[0].chains[0]
    none = AssemblyRecord("none", [dataclasses.replace(bare, row_ca=np.full(len(bare.row_ca), -1),
                                                       ca=np.zeros((0, 3), np.float32))])
    q = random_records[0]
    for a, b in ((q, none), (none, q), (none, none)):
        assert bits(score_assemblies(a, [b], system)[0]) == bits(_python(score_assemblies, a, [b], system)[0])
    assert score_assemblies(q, [], system) == [] and score_stored(q, [], system) == []


def test_constants_are_the_python_ones():
    source = (_native.FMSTRUCT_DIR / "assembly.c").read_text()
    defines = dict(re.findall(r"^#define ([A-Z][A-Z0-9_]*) (\(?-?[0-9][0-9.e-]*)(?: /\*.*)?$", source, re.M))
    own = {"ALIGN", "TABLE_NO_HIT", "TABLE_REFUSED"}
    elsewhere = {"TMC_STEPS": tmscore.TMC_STEPS[0], "MIN_PAIRS_SCORE": tmscore.MIN_PAIRS_SCORE,
                 "ORBIT_MIN_COMMON": 10, "REFINE_STARTS": 12}                   # literals of _detect_orbits, _superpose
    names = set(defines) - own
    assert len(names) > 30
    for name in sorted(names):
        values = [elsewhere[name]] if name in elsewhere else [getattr(m, name) for m in (stepone, mapper, polish)
                                                              if hasattr(m, name)]
        assert values and all(float(defines[name]) == float(v) for v in values), name
    assert len(set(tmscore.TMC_STEPS)) == 1 and polish.STOP_START == 0.0 and polish.PRUNE is True
    assert mapper.COMPAT_MIN_PAIRS == 1 and tuple(stepone.F2N) == (stepone.CONSISTENT, stepone.ORPHAN)
    stages = re.search(r"enum \{ (PAIR_START.*?) \};", source).group(1).split(", ")
    assert [s.lower().replace("_", " ") for s in stages] == list(assembly_kernel.STAGES)
    counts = re.search(r"enum \{ (N_IDENT.*?), N_COUNTS \};", source).group(1).split(", ")
    assert [c.lower() for c in counts] == list(assembly._COUNT_FIELDS)
    columns = re.search(r"enum \{ (CODES.*?), COLUMNS \};", source).group(1).split(", ")
    assert len(columns) == assembly_kernel.chain_table((), 0, {})[0].shape[1]


# =====================================================================================================================
# the time limit, cancelling, Ctrl-C
# =====================================================================================================================
def test_time_limit(random_records, system, caplog):
    q = random_records[0]
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        rows = score_assemblies(q, random_records[:3], system, time_limit=0)
        n_warnings = sum("timed out in pair start" in r.getMessage() for r in caplog.records)
    assert [bits(r) for r in rows] == [bits(r) for r in _python(score_assemblies, q, random_records[:3], system,
                                                                time_limit=0)]
    assert {(r.status, r.stage, r.chains, r.reason) for r in rows} == {
        ("timeout", "pair start", None, "time limit 0 s")}
    assert n_warnings == 3


def _engine(q, system, kappa=assembly.KAPPA):
    from foldmatch.search import swkern
    return assembly_kernel.AssemblyKernel(stepone.PreparedQuery(q, swkern.load()), kappa,
                                          system.setting_chain.params(), system.setting_corr.params(), native.load())


def test_a_limit_passed_at_any_check_names_its_stage_and_chains(case_records, system):
    """Shorter and shorter limits, until the pair stops everywhere it checks the clock."""
    q = max(case_records.values(), key=lambda r: r.L)
    engine = _engine(q, system)
    seen = {}
    try:
        full = engine.score(q.id, q.chains, math.inf)
        for k in range(400):
            p = engine.score(q.id, q.chains, full.out.times[5] * k / 350)
            if p.code == assembly_kernel.TIMEOUT:
                assert p.out.qtm == p.out.ttm == 0.0 and p.out.n_aligned == p.out.n_chain_pairs == 0
                assert all(0 <= i < q.n_chains and 0 <= j < q.n_chains for i, j in p.where)
                seen.setdefault(assembly_kernel.STAGES[p.out.stage], set()).add(p.where)
    finally:
        engine.close()
    assert {"pair start", "mapper", "polish"} <= set(seen)
    assert seen["pair start"] == {()} and all(seen["mapper"]) and len(seen["mapper"]) == 1
    target = assembly._Target(q.id, q.chains)
    run = mock.Mock(pq=mock.Mock(record=q))
    out = native.AssemblyOut()
    out.stage = 3
    row = assembly._kernel_row(run, target, assembly_kernel.KernelPair(assembly_kernel.TIMEOUT, out, ((0, 0), (0, 1))),
                               2.5)
    a, b, c = (assembly.chain_label(*q.chain_keys[i]) for i in (0, 0, 1))
    assert (row.status, row.stage, row.chains, row.reason) == ("timeout", "mapper", f"{a} vs {b},{c}",
                                                               "time limit 2.5 s")


def test_cancel(random_records, system):
    engine = _engine(random_records[0], system)
    try:
        t = random_records[4]
        assert engine.score(t.id, t.chains, math.inf).code in (assembly_kernel.OK, assembly_kernel.EMPTY)
        engine.cancel()
        assert engine.score(t.id, t.chains, math.inf).code == assembly_kernel.CANCELLED
    finally:
        engine.close()


_INTERRUPTED = """
import os, signal, sys, threading, time
sys.path.insert(0, {tests!r})
import test_structure_assembly_kernel as T
from foldmatch.structural import assembly_kernel, native, system as S
from foldmatch.structural.assembly import score_assemblies
q = T.random_assembly(0)
system = S.get(S.DEFAULT_STRUCTURE_CODES)
lib = native.load().lib
real, started = lib.fmstruct_assembly_score, threading.Event()

def long_call(*args):                                # a pair that only ends when it is cancelled
    while True:
        code = real(*args)
        started.set()
        if code == assembly_kernel.CANCELLED:
            return code

lib.fmstruct_assembly_score = long_call
def interrupt():
    started.wait()
    time.sleep(0.3)
    os.kill(os.getpid(), signal.SIGINT)
threading.Thread(target=interrupt, daemon=True).start()
try:
    score_assemblies(q, [q] * 6, system, num_workers={workers})
except KeyboardInterrupt:
    print("interrupted", threading.active_count())
"""


def _run_script(script):
    run = subprocess.run([sys.executable, "-c", script], env=dict(os.environ, PYTHONPATH=str(_SRC)),
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-2000:]
    return run.stdout.split()


@pytest.mark.skipif(os.name != "posix", reason="sends a POSIX signal")
@pytest.mark.parametrize("workers", [1, 3])
def test_ctrl_c_ends_the_running_pairs(system, workers):
    """Every running pair ends (it would run forever) and no scoring thread is left: the main one and the
    interrupter's (which may have ended), nothing else."""
    out = _run_script(_INTERRUPTED.format(tests=str(Path(__file__).parent), workers=workers))
    assert out[0] == "interrupted" and int(out[1]) <= 2


_AFTER_MAIN = """
import sys, threading
sys.path.insert(0, {tests!r})
import test_structure_assembly_kernel as T
from foldmatch.structural import system as S
from foldmatch.structural.assembly import score_assemblies
q = T.random_assembly(0)
system = S.get(S.DEFAULT_STRUCTURE_CODES)

def work():
    threading.main_thread().join()
    print(score_assemblies(q, [q], system)[0].status, *{{r.status for r in score_assemblies(q, [q] * 4, system,
                                                                                         num_workers=2)}})
threading.Thread(target=work).start()
"""


def test_a_thread_that_outlives_the_main_one_can_score(system):
    assert _run_script(_AFTER_MAIN.format(tests=str(Path(__file__).parent))) == ["ok", "ok"]


# =====================================================================================================================
# the pairs left to Python
# =====================================================================================================================
def test_query_encodings_the_kernel_refuses(random_records, system, caplog):
    """The pairs that need the chain fail as in Python; the others are scored."""
    base = next(r for r in random_records if r.n_chains > 2 and min(r.chain_len) >= stepone.LMIN)
    q16 = np.array(base.chains[0].q16)
    q16[3, 5] = np.nan
    q = AssemblyRecord(base.id, (dataclasses.replace(base.chains[0], q16=q16), *base.chains[1:]))
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        got = score_assemblies(q, random_records, system, on_error="warn")
        n_warnings = len(caplog.records)
    want = _python(score_assemblies, q, random_records, system, on_error="warn")
    assert [bits(r) for r in got] == [bits(r) for r in want]
    failed = [r for r in got if r.status == "error"]
    assert 0 < len(failed) < len(got) and n_warnings == len(failed)
    assert all(r.reason.startswith("ValueError: query encoding contains NaN") and r.chains for r in failed)


def _bad_records(t):
    good = stored(t)
    c = good[0]
    ca = np.array(c.ca)
    ca[2, 1] = np.nan
    row_ca = np.array(c.row_ca)
    row_ca[np.flatnonzero(row_ca >= 0)[:2]] = 1, 0
    for name, bad in (("no entity", dict(entity=None)), ("non-finite CA", dict(ca=ca)),
                      ("CA numbering", dict(row_ca=row_ca)),
                      ("row_ca below -1", dict(row_ca=np.where(c.row_ca == 3, -2, c.row_ca))),
                      ("fewer codes", dict(codes=c.codes[1:])), ("fewer numbers", dict(res_id=c.res_id[1:])),
                      ("insertion codes", dict(ins_code=c.ins_code[1:])), ("CA shape", dict(ca=c.ca[:, :2])),
                      ("fewer CAs", dict(ca=c.ca[1:])), ("zero CAs", dict(ca=c.ca[:0])),
                      ("zero CAs, row_ca below -1", dict(ca=c.ca[:0], row_ca=np.full(len(c.row_ca), -7))),
                      ("vector shape", dict(vector=c.vector[None]))):
        yield name, (dataclasses.replace(c, **bad), *good[1:])
    yield "repeated chain", (*good, c)


def test_malformed_targets_fail_as_records(random_records, system, caplog):
    q, t = random_records[0], random_records[4]
    for name, records in _bad_records(t):
        with pytest.raises(ValueError) as refused:
            AssemblyRecord.from_records("bad", records)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            rows = score_stored(q, [("bad", records), (t.id, stored(t))], system, on_error="warn")
        assert (rows[0].status, rows[0].stage, rows[0].reason) == ("error", "target record",
                                                                   f"ValueError: {refused.value}"), name
        assert bits(rows[1]) == bits(score_assemblies(q, [t], system)[0])
        assert len(caplog.records) == 1, name                     # the pair's own warning
        with pytest.raises(PairScoringError) as e:
            score_stored(q, [("bad", records)], system)
        assert e.value.stage == "target record"


def test_targets_the_query_cannot_be_scored_with(random_records, system):
    q, good = random_records[0], stored(random_records[2])
    for bad in (dict(vector=good[0].vector[:-1]), dict(vector=None),
                dict(codes=np.zeros((len(good[0].row_ca), 4), np.uint8))):
        with pytest.raises(ValueError, match="dimensional|no chain vector|4-byte codes"):
            score_stored(q, [("bad", (dataclasses.replace(good[0], **bad), *good[1:]))], system, on_error="warn")


def test_chains_made_by_hand(random_records, system):
    """The types AssemblyRecord accepts beyond those of its own constructors."""
    q, t = random_records[0], random_records[4]

    def with_ids(rec, first):
        ids = {s: first + k for k, s in enumerate(dict.fromkeys(c.entity_seq_id for c in rec.chains))}
        return AssemblyRecord(rec.id, [dataclasses.replace(c, entity_seq_id=ids[c.entity_seq_id]) for c in rec.chains])
    assert score_assemblies(with_ids(q, 0), [with_ids(t, 50)], system)[0].counts.n_ident == 0
    whole = next(r for r in random_records if r.n_chains == 1 and r.L == len(r.chains[0].row_ca))
    chain = dataclasses.replace(whole.chains[0], row_ca=np.arange(whole.L, dtype=np.uint32), entity=None)
    other = AssemblyRecord("uint", [chain])
    for a, b in ((with_ids(q, 0), with_ids(t, 50)), (other, q), (q, other)):
        assert bits(score_assemblies(a, [b], system)[0]) == bits(_python(score_assemblies, a, [b], system)[0])


def _signature(chains):
    """The rows and CAs of each chain with a CA, which tell this test's targets apart."""
    return tuple((len(c.row_ca), len(c.ca)) for c in chains if len(c.ca))


def _called_with(args):
    """:func:`_signature` of the target of a ``fmstruct_assembly_score`` call, read from its chain table."""
    table = np.ctypeslib.as_array(ctypes.cast(args[1], ctypes.POINTER(ctypes.c_int64)), (args[2], 9))
    return tuple((int(n_rows), int(n_ca)) for n_rows, n_ca in table[:, [2, 4]] if n_ca)


def test_a_failure_of_the_kernel_is_scored_in_python(random_records, system, caplog):
    q, targets = random_records[0], random_records[:6]
    want = [bits(r) for r in score_assemblies(q, targets, system)]
    lib = native.load()
    real = lib.lib.fmstruct_assembly_score
    signatures = [_signature(t.chains) for t in targets]
    assert len(set(signatures)) == len(signatures)

    def failing(*args):
        code = real(*args)
        return -7 if _called_with(args) == signatures[2] else code
    with mock.patch.object(lib.lib, "fmstruct_assembly_score", failing), \
            caplog.at_level(logging.WARNING, logger=LOGGER):
        got = [bits(r) for r in score_assemblies(q, targets, system)]
    assert got == want
    assert len(caplog.records) == 1
    assert f"the assembly kernel failed on target {targets[2].id} (code -7, in " in caplog.records[0].getMessage()


def test_chain_pairs_too_large_are_skipped_and_counted(random_records, system):
    from foldmatch.search import swkern
    q = random_records[0]
    before = swkern.skipped_pair_count()
    real = swkern.align
    with mock.patch.object(swkern, "DEFAULT_MAX_PAIR_CELLS", 2500):
        got = score_assemblies(q, random_records, system)
        skipped = swkern.skipped_pair_count() - before
        with mock.patch.object(swkern, "align", lambda *a, **k: real(*a, max_pair_cells=2500, **k)):
            want = _python(score_assemblies, q, random_records, system)
    assert [bits(r) for r in got] == [bits(r) for r in want]
    assert skipped == sum(r.counts.n_sw_skipped for r in got) > 0


# =====================================================================================================================
# threads
# =====================================================================================================================
def test_threads_share_a_query(random_records, system):
    q = random_records[0]
    engine = _engine(q, system)

    def row(t):
        p = engine.score(t.id, t.chains, math.inf)
        return p.code, p.out.qtm.hex(), p.out.ttm.hex(), p.out.n_aligned, p.out.counts[:]
    try:
        one = [row(t) for t in random_records]
        with ThreadPoolExecutor(8) as ex:
            assert list(ex.map(row, random_records * 5)) == one * 5
    finally:
        engine.close()


def _scoring_threads():
    return [t for t in threading.enumerate() if t.name.startswith("foldmatch-assembly")]


def _with_nan_encodings(base):
    """``base`` with a NaN in its first chain's query encodings: the pairs that need that chain fail in Python."""
    q16 = np.array(base.chains[0].q16)
    q16[3, 5] = np.nan
    return AssemblyRecord(base.id, (dataclasses.replace(base.chains[0], q16=q16), *base.chains[1:]))


def test_threads_give_the_same_rows(random_records, system, caplog):
    """Any number of threads: the rows of one thread, bit for bit, with pairs left to Python, failed, timed out and
    empty among them, through every public function; one WARNING per failed pair; no thread is left."""
    q = random_records[1]
    targets = random_records * 2
    want = [bits(r) for r in score_assemblies(q, targets, system)]
    assert {r[2] for r in want} >= {"ok", "empty"}
    entries = [(t.id, stored(t)) for t in targets]
    bad = _with_nan_encodings(next(r for r in random_records if r.n_chains > 2 and min(r.chain_len) >= stepone.LMIN))
    want_bad = [bits(r) for r in score_assemblies(bad, targets, system, on_error="warn")]
    assert 0 < sum(r[2] == "error" for r in want_bad) < len(want_bad)
    want_timeout = [bits(r) for r in score_assemblies(q, targets[:8], system, time_limit=0)]
    for workers in (0, 2, 3, 8, 100, None):
        assert [bits(r) for r in score_assemblies(q, targets, system, num_workers=workers)] == want, workers
        assert [bits(r) for r in score_stored(q, entries, system, num_workers=workers)] == want, workers
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            got = [bits(r) for r in score_assemblies(bad, targets, system, on_error="warn", num_workers=workers)]
        assert got == want_bad, workers
        assert len(caplog.records) == sum(r[2] == "error" for r in want_bad)
        assert [bits(r) for r in score_assemblies(q, targets[:8], system, time_limit=0,
                                                  num_workers=workers)] == want_timeout
        assert not _scoring_threads()


def test_threads_run_at_the_same_time(random_records, system):
    """Two pairs inside the kernel together (each waits for the other), on the scoring threads."""
    lib = native.load()
    real, both, names = lib.lib.fmstruct_assembly_score, threading.Barrier(2, timeout=30), set()

    def score(*args):
        names.add(threading.current_thread().name)
        both.wait()
        return real(*args)
    with mock.patch.object(lib.lib, "fmstruct_assembly_score", score):
        rows = score_assemblies(random_records[0], random_records[:2], system, num_workers=2)
    assert len(names) == 2 and all(n.startswith("foldmatch-assembly") for n in names)
    assert [bits(r) for r in rows] == [bits(r) for r in score_assemblies(random_records[0], random_records[:2],
                                                                        system)]


def test_the_largest_targets_go_first(random_records, system):
    """Fewer idle threads at the end: the C calls start with the most CA atoms, ties in the order given."""
    lib = native.load()
    real, calls = lib.lib.fmstruct_assembly_score, []

    def score(*args):
        calls.append(_called_with(args))
        return real(*args)
    targets = random_records[:20]
    with mock.patch.object(lib.lib, "fmstruct_assembly_score", score):
        score_assemblies(random_records[0], targets, system)
    order = sorted(range(len(targets)), key=lambda k: -targets[k].L)
    assert calls == [_signature(targets[k].chains) for k in order]
    assert [targets[k].L for k in order] != [t.L for t in targets]


def test_threads_raise_the_first_failing_pair(random_records, system):
    """``on_error="raise"``: the error of the first failing pair in the order of the targets, whichever thread
    finishes first; the pairs still running end and no thread is left."""
    bad = _with_nan_encodings(next(r for r in random_records if r.n_chains > 2 and min(r.chain_len) >= stepone.LMIN))
    rows = score_assemblies(bad, random_records, system, on_error="warn")
    first = next(r for r in rows if r.status == "error")
    for workers in (1, 4):
        with pytest.raises(PairScoringError) as e:
            score_assemblies(bad, random_records, system, num_workers=workers)
        assert (e.value.target, e.value.stage) == (first.target, first.stage)
        assert not _scoring_threads()


def test_the_calling_thread_waits_on_a_queue_not_on_futures(random_records, system):
    """A future's lock that Ctrl-C leaves held would leave its worker waiting for ever: no future is waited on."""
    from concurrent.futures import Future
    q = random_records[0]
    want = [bits(r) for r in score_assemblies(q, random_records[:12], system)]
    with mock.patch.object(Future, "result", side_effect=AssertionError("waited on a future")):
        for workers in (1, 4):
            assert [bits(r) for r in score_assemblies(q, random_records[:12], system, num_workers=workers)] == want


def test_a_pool_that_takes_no_more_work_scores_on_the_calling_thread(random_records, system):
    """Once the interpreter shuts down, a pool refuses new work before the main thread ends: the pairs are then
    scored on the calling thread, with the same rows."""
    real = assembly.ThreadPoolExecutor

    class Closed(real):
        def submit(self, *args, **kwargs):
            raise RuntimeError("cannot schedule new futures after interpreter shutdown")
    q = random_records[0]
    want = [bits(r) for r in score_assemblies(q, random_records[:12], system)]
    with mock.patch.object(assembly, "ThreadPoolExecutor", Closed):
        assert [bits(r) for r in score_assemblies(q, random_records[:12], system, num_workers=4)] == want
    assert not _scoring_threads()


def test_the_number_of_threads(random_records, system):
    from foldmatch.search import code_alignment
    from foldmatch.structural.search import rerank_assemblies
    q = random_records[0]
    for bad in (-1, True, 2.0, "2"):
        with pytest.raises(ValueError, match="num_workers"):
            score_assemblies(q, random_records[:2], system, num_workers=bad)
        with pytest.raises(ValueError, match="num_workers"):
            score_stored(q, [], system, num_workers=bad)
        store = mock.Mock()
        with pytest.raises(ValueError, match="num_workers"):
            rerank_assemblies({"q": q}, {"q": (["x"], [0.5])}, store, system, num_workers=bad)
        store.get.assert_not_called()
    with mock.patch.object(code_alignment, "_physical_cpus", return_value=64):
        made = []
        real = assembly.ThreadPoolExecutor

        def executor(n, **kw):
            made.append(n)
            return real(n, **kw)
        with mock.patch.object(assembly, "ThreadPoolExecutor", executor):
            for workers in (None, 0, 1, 2, 64):
                score_assemblies(q, random_records[:20], system, num_workers=workers)
        assert made == [16, 1, 1, 2, 20]                         # the default at most 16; at most one per target
    with mock.patch.object(code_alignment, "_physical_cpus", return_value=64):
        assert (assembly.MAX_DEFAULT_WORKERS, chain.worker_threads(None),
                chain.worker_threads(None, assembly.MAX_DEFAULT_WORKERS)) == (16, 8, 16)


def test_the_fmstruct_library_exports_the_sizes(system):
    lib = native.load()
    assert lib.fmstruct_assembly_out_size() == ctypes.sizeof(native.AssemblyOut)
    assert lib.fmstruct_assembly_tm_out_size() == ctypes.sizeof(native.TmOut)
