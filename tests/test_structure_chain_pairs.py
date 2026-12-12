"""P13: the chain path's native per-pair stage (``chain._score_pairs``: fmstruct's ``fmstruct_chain_pairs``).

After each code-alignment chunk, :func:`~foldmatch.structural.chain.score_chains` maps every pair's path to CA pairs
and scores them in one native call instead of the per-pair Python code (``chain._pairs``, the CA gathers and
:func:`~foldmatch.structural.tmscore.tm_score_bounded`). These tests compare the two on synthetic sides and paths
that cover the cases of that code: gaps, rows without a CA, repeated CA indices, fewer than ``MIN_PAIRS`` pairs, empty
paths, the self pair, kernel-skipped pairs, sides outside the documented layout, and the inputs the per-pair code
refuses (rows or CA indices outside a side, non-finite coordinates). Per pair, the native stage either gives the
per-pair code's values bit for bit or leaves the pair to that code; :func:`score_chains` with the native stage equals
:func:`score_chains` with every pair left to the per-pair code (0.17.0's loop) in every output, status, reason,
WARNING and raised error.
"""
import logging
import math
from unittest.mock import patch

import numpy as np
import pytest

from foldmatch.errors import PairScoringError
from foldmatch.search import swkern
from foldmatch.structural import chain, native
from foldmatch.structural import system as S
from foldmatch.structural.chain import ChainQuery, ChainSide, ChainTarget, score_chains

SYSTEM = S.get(S.DEFAULT_STRUCTURE_CODES)


@pytest.fixture(scope="module")
def lib(fmsw_libs):
    return native.load()


# =====================================================================================================================
# synthetic sides and paths
# =====================================================================================================================
def _side(rng, L, p_noca=0.1, ca=None, name="A"):
    """A side of ``L`` rows, a fraction ``p_noca`` without a CA; CAs a 3.8 A random walk unless given."""
    has = rng.random(L) >= p_noca
    row_ca = np.full(L, -1, np.int64)
    row_ca[has] = np.arange(int(has.sum()))
    if ca is None:
        steps = rng.normal(size=(int(has.sum()), 3))
        steps *= 3.8 / np.linalg.norm(steps, axis=1, keepdims=True)
        ca = np.cumsum(steps, axis=0)
    return ChainSide(row_ca=row_ca, ca=np.ascontiguousarray(ca, np.float64),
                     keys=tuple((name, i + 1, "") for i in range(L)))


def _moved(rng, side, noise):
    """``side`` rigidly moved plus noise (the same rows and CA map)."""
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    ca = side.ca @ q.T + rng.normal(scale=20.0, size=3) + rng.normal(scale=noise, size=side.ca.shape)
    return ChainSide(row_ca=side.row_ca.copy(), ca=np.ascontiguousarray(ca), keys=side.keys)


def _path(rng, Lq, Lt, p_match=0.8, start=None):
    """A forward path of (query row, target row) steps, -1 = gap, as the kernel writes them."""
    i, j = start if start is not None else (int(rng.integers(0, max(1, Lq // 3))), int(rng.integers(0, max(1, Lt // 3))))
    steps = []
    while i < Lq and j < Lt:
        u = rng.random()
        if u < p_match:
            steps.append((i, j))
            i, j = i + 1, j + 1
        elif u < (1 + p_match) / 2:
            steps.append((i, -1))
            i += 1
        else:
            steps.append((-1, j))
            j += 1
    return np.array(steps, np.int32).reshape(-1, 2)


def _result(paths, skipped=None):
    """A :class:`swkern.AlignResult` of ``paths`` (a skipped pair has no path and a NaN score)."""
    K = len(paths)
    skipped = np.zeros(K, bool) if skipped is None else np.asarray(skipped, bool)
    counts = np.array([0 if s else len(p) for p, s in zip(paths, skipped)], np.int64)
    off = np.zeros(K + 1, np.int64)
    np.cumsum(counts, out=off[1:])
    parts = [p for p, s in zip(paths, skipped) if not s]
    path = np.ascontiguousarray(np.concatenate(parts) if parts else np.zeros((0, 2), np.int32), np.int32)
    scores = np.where(skipped, np.nan, np.arange(1, K + 1, dtype=np.float32) * 1.5).astype(np.float32)
    return swkern.AlignResult(scores, np.zeros((K, 2), np.int32), path, off, skipped)


def _per_pair(query, side, path, lib):
    """The per-pair code (0.17.0): ``(qtm, ttm, n)`` or the exception it raises."""
    try:
        n, res, _ = chain._score(query, side, path, lib)
    except Exception as e:  # noqa: BLE001
        return e
    return (0.0, 0.0, n) if res is None else (res.qtm, res.ttm, n)


def _bits(x):
    return np.float64(x).tobytes()


def _check(query, sides, r, lib):
    """``_score_pairs`` against the per-pair code on every pair; returns the codes."""
    qtm, ttm, n, code = chain._score_pairs(query, sides, r, lib)
    for k, side in enumerate(sides):
        if r.skipped[k]:
            assert code[k] == 1, k
            continue
        want = _per_pair(query, side, r.path_of(k), lib)
        if code[k] == 0:
            assert not isinstance(want, Exception), (k, want)
            assert (_bits(qtm[k]), _bits(ttm[k]), int(n[k])) == (_bits(want[0]), _bits(want[1]), want[2]), k
    return code


# =====================================================================================================================
# _score_pairs against the per-pair code
# =====================================================================================================================
def test_random_pairs_equal_the_per_pair_code(lib):
    rng = np.random.default_rng(13)
    for trial in range(6):
        query = _side(rng, int(rng.integers(30, 400)), p_noca=0.08 * (trial % 3))
        sides, paths = [], []
        for k in range(40):
            if k % 3 == 0:
                side = _moved(rng, query, noise=float(rng.choice([0.3, 1.5, 4.0])))
                start = (int(rng.integers(0, 10)),) * 2
            else:
                side = _side(rng, int(rng.integers(20, 500)), p_noca=float(rng.choice([0.0, 0.05, 0.3])))
                start = None
            sides.append(side)
            paths.append(_path(rng, query.n_rows, side.n_rows, p_match=float(rng.choice([0.5, 0.8, 0.97])),
                               start=start))
        code = _check(query, sides, _result(paths), lib)
        assert (code == 0).all(), code


def test_edge_cases_equal_the_per_pair_code(lib):
    rng = np.random.default_rng(7)
    query = _side(rng, 60, p_noca=0.2)
    t = _side(rng, 50, p_noca=0.2)
    qca = np.flatnonzero(query.row_ca >= 0)                                   # rows with a CA
    tca = np.flatnonzero(t.row_ca >= 0)
    dup = ChainSide(row_ca=np.where(t.row_ca >= 0, t.row_ca // 2, -1), ca=t.ca, keys=t.keys)  # repeated CA indices
    noca = ChainSide(row_ca=np.full(50, -1, np.int64), ca=np.zeros((0, 3)), keys=t.keys)
    cases = {
        "empty path": (t, np.zeros((0, 2), np.int32)),
        "gaps only": (t, np.array([[0, -1], [1, -1], [-1, 0], [-1, 1]], np.int32)),
        "one pair": (t, np.array([[qca[0], tca[0]]], np.int32)),
        "two pairs and gaps": (t, np.array([[qca[0], tca[0]], [-1, tca[1]], [qca[1], tca[2]]], np.int32)),
        "three pairs": (t, np.stack([qca[:3], tca[:3]], 1).astype(np.int32)),
        "rows without a CA": (t, np.stack([np.arange(40), np.arange(40)], 1).astype(np.int32)),
        "repeated CA indices": (dup, np.stack([np.arange(45), np.arange(45)], 1).astype(np.int32)),
        "no CA on a side": (noca, np.stack([np.arange(30), np.arange(30)], 1).astype(np.int32)),
        "self pair": (query, np.stack([np.arange(60), np.arange(60)], 1).astype(np.int32)),
        "self pair, shifted": (query, np.stack([np.arange(55), np.arange(5, 60)], 1).astype(np.int32)),
        "a gap of -2": (t, np.array([[qca[0], -2], [qca[1], tca[1]], [qca[2], tca[2]], [qca[3], tca[3]]], np.int32)),
    }
    sides, paths = zip(*cases.values())
    code = _check(query, list(sides), _result(list(paths)), lib)
    assert (code == 0).all(), dict(zip(cases, code.tolist()))
    qtm, ttm, n, _ = chain._score_pairs(query, list(sides), _result(list(paths)), lib)
    got = dict(zip(cases, zip(qtm.tolist(), ttm.tolist(), n.tolist())))
    assert got["empty path"] == got["gaps only"] == got["no CA on a side"] == (0.0, 0.0, 0)
    assert got["one pair"] == (0.0, 0.0, 1) and got["two pairs and gaps"] == (0.0, 0.0, 2)
    assert got["three pairs"][2] == 3 and got["three pairs"][0] > 0
    assert got["self pair"] == (1.0, 1.0, len(qca))


def test_skipped_pairs_and_sides_outside_the_layout_are_left_to_the_caller(lib):
    rng = np.random.default_rng(3)
    query = _side(rng, 80)
    good = _side(rng, 70)
    p = _path(rng, 80, 70, start=(0, 0))
    odd = {
        "row_ca int32": ChainSide(good.row_ca.astype(np.int32), good.ca, good.keys),
        "ca float32": ChainSide(good.row_ca, good.ca.astype(np.float32), good.keys),
        "ca Fortran order": ChainSide(good.row_ca, np.asfortranarray(good.ca), good.keys),
        "ca (n, 4)": ChainSide(good.row_ca, np.ascontiguousarray(np.c_[good.ca, good.ca[:, :1]]), good.keys),
        "row_ca a list": ChainSide(good.row_ca.tolist(), good.ca, good.keys),
    }
    sides = [good, good, *odd.values()]
    r = _result([p] * len(sides), skipped=[False, True] + [False] * len(odd))
    code = _check(query, sides, r, lib)
    assert code.tolist() == [0] + [1] * (1 + len(odd))
    # a query outside the layout: every pair is the caller's
    for q in (ChainSide(query.row_ca.astype(np.int32), query.ca, query.keys),
              ChainSide(query.row_ca, query.ca.astype(np.float32), query.keys)):
        assert (chain._score_pairs(q, [good] * 3, _result([p] * 3), lib)[3] == 1).all()
    # an AlignResult outside the kernel's layout: every pair is the caller's
    r = _result([p] * 2)
    for bad in (dict(path=r.path.astype(np.int64)), dict(path_off=r.path_off.astype(np.int32)),
                dict(path=np.asfortranarray(r.path))):
        rb = swkern.AlignResult(**{**r.__dict__, **bad})
        assert (chain._score_pairs(query, [good] * 2, rb, lib)[3] == 1).all()


def test_inputs_the_per_pair_code_refuses_are_left_to_it(lib):
    rng = np.random.default_rng(5)
    query = _side(rng, 40, p_noca=0.0)
    t = _side(rng, 40, p_noca=0.0)
    diag = np.stack([np.arange(40), np.arange(40)], 1).astype(np.int32)
    nan_t = ChainSide(t.row_ca, t.ca.copy(), t.keys)
    nan_t.ca[7, 1] = np.nan
    inf_q_side = ChainSide(query.row_ca, query.ca.copy(), query.keys)
    nan_unaligned = ChainSide(t.row_ca, t.ca.copy(), t.keys)
    nan_unaligned.ca[39] = np.nan
    short_ca = ChainSide(t.row_ca, np.ascontiguousarray(t.ca[:20]), t.keys)    # row_ca reaches past the CAs
    cases = {
        "query row past the rows": (t, np.r_[diag[:10], [[45, 12]]].astype(np.int32), IndexError),
        "target row past the rows": (t, np.r_[diag[:10], [[12, 41]]].astype(np.int32), IndexError),
        "a bad row after gaps only": (t, np.array([[0, -1], [50, 3]], np.int32), IndexError),
        "CA index past the CAs, n >= 3": (short_ca, diag, IndexError),
        "CA index past the CAs, n < 3": (short_ca, np.array([[30, 30], [31, 31]], np.int32), None),
        "non-finite target CA": (nan_t, diag, ValueError),
        "non-finite CA not aligned": (nan_unaligned, diag[:30], None),
    }
    sides, paths, errors = zip(*cases.values())
    r = _result(list(paths))
    code = _check(query, list(sides), r, lib)
    for k, (name, err) in enumerate(zip(cases, errors)):
        want = _per_pair(query, sides[k], r.path_of(k), lib)
        if err is None:
            assert code[k] == 0 and not isinstance(want, Exception), name
        else:
            assert code[k] not in (0, 1) and isinstance(want, err), (name, code[k], want)
    assert code[list(cases).index("non-finite target CA")] == -1                  # e1b_tm_score's own status
    inf_q_side.ca[3, 0] = np.inf
    code = _check(inf_q_side, [t], _result([diag]), lib)
    assert code.tolist() == [-1]
    assert isinstance(_per_pair(inf_q_side, t, diag, lib), ValueError)
    # path offsets outside the path (the kernel never writes them): the pair is the caller's
    r = _result([diag, diag])
    off = r.path_off.copy()
    off[1] = len(r.path) + 5
    code = chain._score_pairs(query, [t, t], swkern.AlignResult(**{**r.__dict__, "path_off": off}), lib)[3]
    assert code.tolist() == [-101, -101]


def test_the_batch_entry_refuses_bad_arguments(lib):
    D, I64, I32, UC = native._D, native._I64, native._I32, native._UC
    z = np.zeros(4)
    zi = np.zeros(4, np.int64)
    rc = lib.fmstruct_chain_pairs(np.zeros(2, np.int32).ctypes.data_as(I32), 1, zi.ctypes.data_as(I64), 1,
                                  np.zeros(1, np.uint8).ctypes.data_as(UC), zi.ctypes.data_as(I64), 1,
                                  z.ctypes.data_as(D), 1, zi.ctypes.data_as(I64), 0, 20, 1, z.ctypes.data_as(D),
                                  z.ctypes.data_as(D), np.zeros(4, np.uint8).ctypes.data_as(UC), 1,
                                  z.ctypes.data_as(D), z.ctypes.data_as(D), zi.ctypes.data_as(I64),
                                  np.zeros(1, np.int32).ctypes.data_as(I32))
    assert rc == -3                                                               # min_pairs 0


# =====================================================================================================================
# score_chains: native stage vs every pair per pair (0.17.0's loop)
# =====================================================================================================================
def _all_per_pair():
    """Patch: the native stage leaves every pair to the per-pair code, i.e. 0.17.0's loop."""
    def score_pairs(query, sides, r, library):
        K = len(sides)
        return np.zeros(K), np.zeros(K), np.zeros(K, np.int64), np.ones(K, np.int32)
    return patch.object(chain, "_score_pairs", score_pairs)


def _fake_align(paths_by_target, starts, skipped_targets=()):
    """``swkern.align`` stand-in returning the given path of each target of the chunk."""
    where = {int(s): k for k, s in enumerate(starts)}

    def align(qp, codes, st, params, **kw):
        ks = [where[int(s)] for s in np.asarray(st).tolist()]
        return _result([paths_by_target[k] for k in ks], skipped=[k in skipped_targets for k in ks])
    return patch("foldmatch.search.swkern.align", side_effect=align)


def _problem(rng):
    """A query and targets covering the cases above, with their paths; targets 3 and 4 fail in the per-pair code."""
    qs = _side(rng, 90, p_noca=0.1, name="Q")
    query = ChainQuery("q", rng.normal(size=(90, 64)).astype(np.float16), qs)
    sides = [_moved(rng, qs, 1.0), _side(rng, 120), qs, None, None, _side(rng, 60, p_noca=0.5), _side(rng, 200),
             _side(rng, 30)]
    sides[3] = ChainSide(sides[1].row_ca, sides[1].ca.copy(), sides[1].keys)
    sides[3].ca[np.arange(len(sides[3].ca))] = np.nan                           # non-finite: ValueError
    sides[4] = ChainSide(sides[1].row_ca, np.ascontiguousarray(sides[1].ca[:5]), sides[1].keys)   # IndexError
    sides.append(ChainSide(sides[6].row_ca.astype(np.int32), sides[6].ca, sides[6].keys))         # outside layout
    paths = [_path(rng, 90, s.n_rows, start=(0, 0) if k in (0, 2) else None) for k, s in enumerate(sides)]
    paths[7] = np.zeros((0, 2), np.int32)                                        # empty path
    paths[2] = np.stack([np.arange(90), np.arange(90)], 1).astype(np.int32)      # self pair
    targets = [ChainTarget(f"t{k}", np.zeros((s.n_rows, 8), np.uint8), s) for k, s in enumerate(sides)]
    starts = np.cumsum([0] + [t.side.n_rows for t in targets])[:-1]
    return query, targets, paths, starts


def _fields(s):
    return [s.qtm.tobytes(), s.ttm.tobytes(), s.n_aligned.tobytes(), s.sw_score.tobytes(), s.status.tolist(),
            s.reason]


@pytest.mark.parametrize("chunk", [1, 3, 2000])
def test_score_chains_equals_the_per_pair_loop(lib, chunk, caplog):
    rng = np.random.default_rng(11)
    query, targets, paths, starts = _problem(rng)
    out = {}
    for name, ctx in (("native", None), ("per pair", _all_per_pair)):
        caplog.clear()
        with _fake_align(paths, starts, skipped_targets={5}), caplog.at_level(logging.WARNING, "foldmatch"):
            if ctx is None:
                s = score_chains(query, targets, SYSTEM, chunk=chunk, on_error="warn")
            else:
                with ctx():
                    s = score_chains(query, targets, SYSTEM, chunk=chunk, on_error="warn")
        out[name] = (_fields(s), [rec.getMessage() for rec in caplog.records])
    assert out["native"] == out["per pair"]
    fields, logs = out["native"]
    assert fields[4] == ["ok", "ok", "ok", "error", "error", "skipped", "ok", "ok", "ok"]
    assert fields[5][3] == "ValueError: Y has non-finite coordinates" and fields[5][4].startswith("IndexError")
    assert len(logs) == 2 and all("in TM-score" in m for m in logs)
    s_tm = np.frombuffer(fields[0], np.float64)
    assert s_tm[2] == 1.0 and math.isnan(s_tm[5])


@pytest.mark.parametrize("chunk", [1, 2000])
def test_score_chains_raises_as_the_per_pair_loop(lib, chunk):
    rng = np.random.default_rng(11)
    query, targets, paths, starts = _problem(rng)
    got = {}
    for name in ("native", "per pair"):
        with _fake_align(paths, starts), pytest.raises(PairScoringError) as ei:
            if name == "native":
                score_chains(query, targets, SYSTEM, chunk=chunk)
            else:
                with _all_per_pair():
                    score_chains(query, targets, SYSTEM, chunk=chunk)
        e = ei.value
        got[name] = (str(e), e.query, e.target, e.stage, type(e.__cause__), str(e.__cause__))
    assert got["native"] == got["per pair"]
    assert got["native"][2:5] == ("t3", "TM-score", ValueError)
