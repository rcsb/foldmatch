"""Deterministic inputs for every exported function of the structural kernel library, and the outputs they give.

:func:`run_cases(lib)` builds the inputs from a fixed seed (protein-like CA traces: a persistent 3.8 A random walk;
targets are rotated, translated, perturbed copies with insertions and deletions) and returns
``{case name: numpy array}`` of every output (return codes, scores, transforms, masks, paths, counters). ``lib`` is
any object whose attributes are the kernel functions with the argtypes of
:data:`foldmatch.structural.native.SIGNATURES`: FoldMatch's ``_fmstruct`` library, or the research libraries
(``work/p11/kernels/make_goldens.py`` builds the goldens ``tests/data/fmstruct_goldens.npz`` from those on NERSC).

The parameter values are the pipeline's (bounded scorer: n_it 20, fragment steps 0; TMc variant f: steps 40/40 and
b1: 1/1; polish: se gap 0, K1 gap -0.6, prune margin 1e-6; mapper: n_iter 6/10, max_starts 12) plus edge cases
(fewer than 3 pairs, one pair, empty units). numpy only; no foldmatch import.

The inputs are the same bytes on every platform: only integer draws of ``numpy.random.Generator`` (its normal and
uniform samplers are not portable: libm in rejection steps, FMA contraction on arm64), elementwise arithmetic,
``sqrt`` and short sums (no BLAS product, no LAPACK, no ``pow``). Kernel outputs are compared bit for bit on Linux x86-64; elsewhere the kernels' own
libm calls (``pow``, ``atan2``, ``cos``, ``sin``) may round differently.
"""
import ctypes as C

import numpy as np

SEED = 20261209
_D = C.POINTER(C.c_double)
_I = C.POINTER(C.c_int)
_LL = C.POINTER(C.c_longlong)
_I64 = C.POINTER(C.c_int64)
_U8 = C.POINTER(C.c_uint8)


def _p(a, t=_D):
    return a.ctypes.data_as(t)


def _f64(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def _i32(a):
    return np.ascontiguousarray(a, dtype=np.int32)


def _i64(a):
    return np.ascontiguousarray(a, dtype=np.int64)


def _unif(rng, lo, hi, size=None):
    """Uniform on [lo, hi) from 2^20-step integers: the same bytes on every platform (``Generator.uniform`` is not:
    numpy's C code is compiled with FMA contraction on arm64)."""
    k = rng.integers(0, 1 << 20, size=size)
    v = np.asarray(k, dtype=np.float64) / float(1 << 20)
    v = v * (hi - lo)
    v = v + lo
    return v if size is not None else float(v)


def _u(rng, scale, size=None):
    """Uniform on [-scale, scale)."""
    return _unif(rng, -scale, scale, size)


def _norm(v):
    return np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _rot(rng):
    """A rotation from a uniform quaternion (elementwise arithmetic only)."""
    q = _u(rng, 1.0, 4)
    q = q / np.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    a, b, c, d = q
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


def _apply(R, t, x):
    """``x @ R.T + t`` without BLAS: per coordinate ((x0 r0 + x1 r1) + x2 r2) + t."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 3)
    return np.stack([((x[:, 0] * R[k, 0] + x[:, 1] * R[k, 1]) + x[:, 2] * R[k, 2]) + t[k] for k in range(3)], axis=1)


def _chain(rng, n):
    """A persistent random walk with 3.8 A steps (a CA trace stand-in)."""
    steps = np.empty((n, 3))
    v = _u(rng, 1.0, 3)
    for i in range(n):
        w = 0.7 * v / _norm(v) + _u(rng, 0.9, 3)
        v = w
        steps[i] = 3.8 * w / _norm(w)
    return np.cumsum(steps, axis=0) + _u(rng, 30.0, 3)


def _pair(rng, lq, noise):
    """(x, y, Lq, Lt, qi, ti): a query chain, a perturbed copy with indels, and the aligned pairs in target order."""
    q = _chain(rng, lq)
    keep = np.sort(rng.choice(lq, size=max(1, int(lq * _unif(rng, 0.6, 1.0))), replace=False))
    R, t = _rot(rng), _u(rng, 60.0, 3)
    tgt = _apply(R, t, q[keep]) + _u(rng, noise, (len(keep), 3))
    extra = rng.integers(0, 15)
    lt = len(keep) + int(extra)
    tca = np.concatenate([tgt, _chain(rng, int(extra)) if extra else np.zeros((0, 3))])
    qi, ti = keep, np.arange(len(keep))
    return _f64(q), _f64(tca), lq, lt, qi, ti, R, t


def _near_seed(rng, R, t, jitter):
    """A seed transform: the true one with its rotation re-orthonormalised after a uniform jitter of the quaternion
    (elementwise only), translation jittered."""
    if jitter == 0:
        return _f64(R), _f64(t)
    J = _rot(rng)
    a = jitter
    M = (1 - a) * R + a * J
    # Gram-Schmidt on rows
    r0 = M[0] / _norm(M[0])
    r1 = M[1] - (r0[0] * M[1][0] + r0[1] * M[1][1] + r0[2] * M[1][2]) * r0
    r1 = r1 / _norm(r1)
    r2 = np.array([r0[1] * r1[2] - r0[2] * r1[1], r0[2] * r1[0] - r0[0] * r1[2], r0[0] * r1[1] - r0[1] * r1[0]])
    return _f64(np.stack([r0, r1, r2])), _f64(t + _u(rng, 5.0 * a, 3))


def _ref(fn, index, obj):
    """``obj`` (a ctypes Structure of this module) as the pointer type ``fn`` declares for argument ``index`` (the
    loader's own Structure class): same layout, cast."""
    return C.cast(C.pointer(obj), fn.argtypes[index])


class _TmOut(C.Structure):
    _fields_ = [("tm", C.c_double * 4), ("u", (C.c_double * 9) * 4), ("t", (C.c_double * 3) * 4),
                ("rmsd", C.c_double * 2), ("detailed_score", C.c_double), ("d0_q", C.c_double),
                ("d0_t", C.c_double), ("d0s_q", C.c_double), ("d0s_t", C.c_double), ("search_Lnorm", C.c_double),
                ("search_d0", C.c_double), ("search_d0_search", C.c_double), ("score_d8", C.c_double),
                ("n_evals", C.c_longlong), ("n_pairs", C.c_int), ("n_within_d8", C.c_int), ("status", C.c_int)]


class _Ctx(C.Structure):
    _fields_ = [("nq", C.c_int64), ("nt", C.c_int64), ("K", C.c_int64),
                ("qcen", _D), ("qrmax", _D), ("tcen", _D),
                ("trmax", C.c_double), ("near_extra", C.c_double), ("d0", C.c_double), ("d8sq", C.c_double),
                ("pi", _I64), ("pj", _I64), ("off", _I64), ("istart", _I64), ("X", _D), ("Y", _D)]


def _out_vec(o):
    """Every field of an e0_tm_out as one float64 vector (ints converted exactly). When no pair survives the d8 cut
    (n_within_d8 == 0), the bounded kernels' US-slot transforms (slots 0 and 1) are copies of uninitialised locals
    (the US scores are 0): those slots are reported as 0."""
    u, t = np.array(o.u), np.array(o.t)
    if o.n_within_d8 == 0:
        u[:2], t[:2] = 0.0, 0.0
    return np.concatenate([np.array(o.tm), u.ravel(), t.ravel(), np.array(o.rmsd),
                           [o.detailed_score, o.d0_q, o.d0_t, o.d0s_q, o.d0s_t, o.search_Lnorm, o.search_d0,
                            o.search_d0_search, o.score_d8, float(o.n_evals), float(o.n_pairs), float(o.n_within_d8),
                            float(o.status)]])


def _pairs(rng, count, sizes, noises):
    out = []
    for _ in range(count):
        q, t, lq, lt, qi, ti, R, tr = _pair(rng, int(rng.choice(sizes)), float(rng.choice(noises)))
        out.append((_f64(q[qi]), _f64(t[ti]), lq, lt, R, tr))
    return out


def run_cases(lib):
    rng = np.random.default_rng(SEED)
    res = {}
    sizes = [3, 5, 12, 30, 60, 120, 250]
    noises = [0.3, 1.5, 4.0, 9.0]
    pairs = _pairs(rng, 40, sizes, noises)
    eye, zero = np.eye(3), np.zeros(3)
    pairs += [(_f64(_u(rng, 2.0, (2, 3))), _f64(_u(rng, 2.0, (2, 3))), 10, 12, eye, zero),
              (_f64(_u(rng, 2.0, (1, 3))), _f64(_u(rng, 2.0, (1, 3))), 1, 1, eye, zero)]

    # ---- versions
    res["versions"] = np.array([lib.e0_tm_kernel_version(), lib.e1b_version(), lib.e1p_version(),
                                lib.e1b_tmc_version(), lib.d1s_kernel_version(), lib.d1x_version(),
                                lib.e0_tm_out_size(), lib.e1b_out_size()], dtype=np.int64)

    # ---- e0 parameters
    rows = []
    for L in list(range(1, 40)) + [50, 77, 100, 150, 333, 1000, 5000]:
        a = [C.c_double() for _ in range(2)]
        lib.e0_params_final(float(L), C.byref(a[0]), C.byref(a[1]))
        b = [C.c_double() for _ in range(4)]
        lib.e0_params_search(L, L + 7, *[C.byref(v) for v in b])
        rows.append([v.value for v in a + b])
    res["e0_params"] = np.array(rows)

    # ---- e0_kabsch, e0_tm_score, e0_tmscore8_search
    kab, tms, masks, srch = [], [], [], []
    for k, (x, y, lq, lt, R0, t0) in enumerate(pairs):
        n = len(x)
        rms, t, u = C.c_double(), np.zeros(3), np.zeros(9)
        rc = lib.e0_kabsch(_p(x), _p(y), n, 2, C.byref(rms), _p(t), _p(u))
        kab.append(np.concatenate([[rc, rms.value], t, u]))
        for want, dstep, flags in ((1, 1, 0), (3, 40, 0), (1, 40, 1 if n <= 60 else 0)):
            o = _TmOut()
            mask = np.zeros(max(n, 1), np.uint8)
            rc = lib.e0_tm_score(_p(x), _p(y), n, lq, lt, want, dstep, 1, flags, _ref(lib.e0_tm_score, 9, o), _p(mask, C.POINTER(C.c_ubyte)))
            tms.append(np.concatenate([[rc], _out_vec(o)]))
            masks.append(mask[:n])
        if n >= 3:
            Ln, d0, d0s, d8 = (C.c_double() for _ in range(4))
            lib.e0_params_search(lq, lt, C.byref(Ln), C.byref(d0), C.byref(d0s), C.byref(d8))
            for step, method, standard in ((1, 8, 1), (40, 0, 0)):
                sc, t, u, ne = C.c_double(), np.zeros(3), np.zeros(9), C.c_longlong()
                rc = lib.e0_tmscore8_search(_p(x), _p(y), n, step, method, d0s.value, Ln.value, d8.value, d0.value,
                                            standard, 0, C.byref(sc), _p(t), _p(u), C.byref(ne))
                srch.append(np.concatenate([[rc, sc.value, float(ne.value)], t, u]))
    res["e0_kabsch"] = np.array(kab)
    res["e0_tm_score"] = np.array(tms)
    res["e0_tm_score_mask"] = np.concatenate(masks)
    res["e0_tmscore8_search"] = np.array(srch)

    # ---- E1 bounded: e1b_tm_score (production: n_it 20, fragment steps 0), e1_tm_score_bounded, e1b_search
    bnd, bmask, v4, bs = [], [], [], []
    for k, (x, y, lq, lt, R0, t0) in enumerate(pairs):
        n = len(x)
        seeds = []
        if n >= 3:
            seeds.append(_near_seed(rng, R0, t0, 0.15))
            seeds.append((_f64(_rot(rng)), _f64(_u(rng, 10.0, 3))))
        su = _f64(np.array([s[0].ravel() for s in seeds]).reshape(-1)) if seeds else np.zeros(9)
        st = _f64(np.array([s[1] for s in seeds]).reshape(-1)) if seeds else np.zeros(3)
        for ns, n_it, fd, ff, want in ((len(seeds), 20, 0, 0, 1), (len(seeds), 20, 0, 0, 3), (0, 5, 4, 4, 1)):
            o = _TmOut()
            mask = np.zeros(max(n, 1), np.uint8)
            rc = lib.e1b_tm_score(_p(x), _p(y), n, lq, lt, _p(su), _p(st), ns, n_it, fd, ff, want,
                                  _ref(lib.e1b_tm_score, 12, o),
                                  _p(mask, C.POINTER(C.c_ubyte)))
            bnd.append(np.concatenate([[rc], _out_vec(o)]))
            bmask.append(mask[:n])
        o = _TmOut()
        rc = lib.e1_tm_score_bounded(_p(x), _p(y), n, lq, lt, _p(su), _p(st), len(seeds), 20, 0, 0,
                                     _ref(lib.e1_tm_score_bounded, 11, o), None)
        v4.append(np.concatenate([[rc], _out_vec(o)]))
        if n >= 3:
            Ln, d0, d0s, d8 = (C.c_double() for _ in range(4))
            lib.e0_params_search(lq, lt, C.byref(Ln), C.byref(d0), C.byref(d0s), C.byref(d8))
            sc, t, u, ne = C.c_double(), np.zeros(3), np.zeros(9), C.c_longlong()
            rc = lib.e1b_search(_p(x), _p(y), n, _p(su), _p(st), len(seeds), 1, 20, 8, d0s.value, Ln.value, d8.value,
                                d0.value, 1, C.byref(sc), _p(t), _p(u), C.byref(ne))
            bs.append(np.concatenate([[rc, sc.value, float(ne.value)], t, u]))
    res["e1b_tm_score"] = np.array(bnd)
    res["e1b_tm_score_mask"] = np.concatenate(bmask)
    res["e1_tm_score_bounded"] = np.array(v4)
    res["e1b_search"] = np.array(bs)

    # ---- E1b TMc: e1b_tmc_short and e1b_tmc_batch, variants f (40/40) and b1 (1/1)
    X = _f64(np.concatenate([p[0] for p in pairs]))
    Y = _f64(np.concatenate([p[1] for p in pairs]))
    off = np.zeros(len(pairs) + 1, np.longlong)
    off[1:] = np.cumsum([len(p[0]) for p in pairs])
    Lq = _i32([p[2] for p in pairs])
    Lt = _i32([p[3] for p in pairs])
    tmc = []
    for d, f in ((40, 40), (1, 1)):
        tm, nd8, rcs = np.zeros(len(pairs)), np.zeros(len(pairs), np.int32), np.zeros(len(pairs), np.int32)
        nbad = lib.e1b_tmc_batch(_p(X), _p(Y), _p(off, _LL), len(pairs), _p(Lq, _I), _p(Lt, _I), d, f, 0, _p(tm),
                                 _p(nd8, _I), _p(rcs, _I))
        tmc.append(np.concatenate([[nbad], tm, nd8, rcs]))
        for k, (x, y, lq, lt, R0, t0) in enumerate(pairs[:10]):
            v, nd = C.c_double(), C.c_int()
            rc = lib.e1b_tmc_short(_p(x), _p(y), len(x), lq, lt, d, f, 0, C.byref(v), C.byref(nd))
            tmc.append(np.array([rc, v.value, nd.value]))
    res["e1b_tmc"] = np.concatenate(tmc)

    # ---- d1_seed: d1s_kabsch, d1s_tm_superpose (seed: frag, n_iter 6, 12 starts; refine: init, no frag, n_iter 10)
    d1 = []
    for k, (x, y, lq, lt, R0, t0) in enumerate(pairs):
        n = len(x)
        R, t = np.zeros(9), np.zeros(3)
        rc = lib.d1s_kabsch(_p(x), _p(y), n, _p(R), _p(t))
        d1.append(np.concatenate([[rc], R, t]))
        Ln, d0, d0s, d8 = (C.c_double() for _ in range(4))
        lib.e0_params_search(lq, lt, C.byref(Ln), C.byref(d0), C.byref(d0s), C.byref(d8))
        init = _near_seed(rng, R0, t0, 0.1) if n >= 3 else None
        d8sq_v = d8.value * d8.value
        for frag, n_iter, ms, use_init, d8sq in ((1, 6, 12, False, d8sq_v), (0, 10, 12, True, -1.0),
                                                 (1, 10, 12, True, d8sq_v)):
            s, R, t, ops = C.c_double(), np.zeros(9), np.zeros(3), np.zeros(3, np.longlong)
            iR, it = (init if (use_init and init is not None) else (None, None))
            rc = lib.d1s_tm_superpose(_p(x), _p(y), n, d0.value, d8sq, None if iR is None else _p(iR),
                                      None if it is None else _p(it), frag, n_iter, ms, C.byref(s), _p(R), _p(t),
                                      _p(ops, _LL))
            d1.append(np.concatenate([[rc, s.value], R, t, ops.astype(float)]))
    res["d1s"] = np.concatenate(d1)

    # ---- d1x: terms, sum, apply, near (pinned against numpy in the research test; here against the goldens)
    dx = []
    for k in range(60):
        n = int(rng.choice([1, 2, 3, 7, 16, 17, 64, 129, 500]))
        x = _f64(_u(rng, 50.0, (n, 3)) + _u(rng, 100.0, 3))
        R, t = _f64(_rot(rng).ravel()), _f64(_u(rng, 80.0, 3))
        y = _f64(_apply(R.reshape(3, 3), t, x) + _u(rng, float(rng.choice([0.5, 3, 10])), (n, 3)))
        d0, d8sq = float(_unif(rng, 0.5, 9)), float(_unif(rng, 20, 120))
        for cut in (-1.0, d8sq):
            sc, d2 = np.zeros(n), np.zeros(n)
            lib.d1x_terms(_p(x), _p(y), n, _p(R), _p(t), d0, cut, _p(sc), _p(d2))
            dx.append(np.concatenate([sc, d2, [lib.d1x_sum(_p(sc), n)]]))
        o = np.zeros(3)
        lib.d1x_apply(_p(R), _p(t), _p(_f64(x[0])), _p(o))
        dx.append(o)
        m = int(rng.integers(1, 120))
        cen = _f64(_u(rng, 100.0, (m, 3)))
        qp = _f64(_u(rng, 100.0, 3))
        r = float(np.sqrt(((cen - qp) ** 2).sum(1))[int(rng.integers(m))])
        for rr in (r, float(np.nextafter(r, -np.inf)), float(np.nextafter(r, np.inf))):
            fl = np.zeros(m, np.uint8)
            lib.d1x_near(_p(cen), m, _p(qp), rr, _p(fl, _U8))
            dx.append(fl.astype(float))
    res["d1x_terms"] = np.concatenate(dx)

    # ---- d1x_extend / d1x_prescore on synthetic assembly candidates
    ext = []
    for k in range(12):
        nq, nt = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        qch = [_chain(rng, int(rng.integers(8, 80))) for _ in range(nq)]
        R0, t0 = _rot(rng), _u(rng, 50.0, 3)
        tch = [(_apply(R0, t0, qch[j % nq]) + _u(rng, float(rng.choice([0.5, 2.0, 6.0])), qch[j % nq].shape))
               for j in range(nt)]
        entries = [(i, j) for i in range(nq) for j in range(nt) if (i - j) % max(nq, 1) == 0 or rng.random() < 0.3]
        if not entries:
            entries = [(0, 0)]
        entries.sort()
        Xs, Ys, offs, pi, pj = [], [], [0], [], []
        for i, j in entries:
            L = min(len(qch[i]), len(tch[j]))
            m = int(rng.integers(1, L + 1)) if rng.random() < 0.2 else L
            sel = np.sort(rng.choice(L, size=m, replace=False))
            Xs.append(qch[i][sel])
            Ys.append(tch[j][sel])
            offs.append(offs[-1] + m)
            pi.append(i)
            pj.append(j)
        Xa, Ya = _f64(np.concatenate(Xs)), _f64(np.concatenate(Ys))
        istart = np.zeros(nq + 1, np.int64)
        for i in pi:
            istart[i + 1] += 1
        istart = _i64(np.cumsum(istart))
        qcen = _f64(np.array([c.mean(0) for c in qch]))
        qrmax = _f64(np.array([np.sqrt(((c - c.mean(0)) ** 2).sum(1)).max() for c in qch]))
        tcen = _f64(np.array([c.mean(0) for c in tch]))
        trmax = float(max(np.sqrt(((c - c.mean(0)) ** 2).sum(1)).max() for c in tch))
        pi_a, pj_a, off_a = _i64(pi), _i64(pj), _i64(offs)
        d0 = float(_unif(rng, 2, 7))
        ctx = _Ctx(nq, nt, len(entries), _p(qcen), _p(qrmax), _p(tcen), trmax, float(rng.choice([0.0, 5.0])), d0,
                   float(rng.choice([-1.0, (d0 + 2) * (d0 + 2) * 4])), _p(pi_a, _I64), _p(pj_a, _I64), _p(off_a, _I64),
                   _p(istart, _I64), _p(Xa), _p(Ya))
        maxlen = int(np.diff(off_a).max())
        R, t = _f64(R0.ravel()), _f64(t0)
        for Rt in ((R, t), (_f64(_rot(rng).ravel()), _f64(_u(rng, 50.0, 3)))):
            cs, ck = np.zeros(len(entries)), np.zeros(len(entries), np.int64)
            kidx, koff = np.zeros(len(Xa), np.int64), np.zeros(len(entries) + 1, np.int64)
            scratch, flag, ev = np.zeros(3 * maxlen + 3), np.zeros(nt, np.uint8), np.zeros(1, np.int64)
            nc = lib.d1x_extend(_ref(lib.d1x_extend, 0, ctx), _p(Rt[0]), _p(Rt[1]), float(rng.choice([9.0, 25.0, 64.0])),
                                int(rng.choice([1, 3, 5])), float(rng.choice([0.0, 0.2, 0.5])), _p(cs), _p(ck, _I64),
                                _p(kidx, _I64), _p(koff, _I64), _p(scratch), _p(flag, _U8), _p(ev, _I64))
            ext.append(np.concatenate([[nc, ev[0]], cs[:nc], ck[:nc], koff[: nc + 1], kidx[: koff[nc]]]))
            nb = _i64(rng.choice(nq, size=int(rng.integers(1, nq + 1)), replace=False))
            ev[0] = 0
            pre = lib.d1x_prescore(_ref(lib.d1x_prescore, 0, ctx), _p(Rt[0]), _p(Rt[1]), float(_unif(rng, 0, 30)), _p(nb, _I64),
                                   len(nb), _p(scratch), _p(flag, _U8), _p(ev, _I64))
            ext.append(np.array([pre, ev[0]]))
    res["d1x_extend_prescore"] = np.concatenate(ext).astype(np.float64)

    # ---- E1 polish: nwdp, chain_bounds, band_window, se_units, band_units
    pol = []
    for k in range(10):
        q, tca, lq, lt, qi, ti, R, t = _pair(rng, int(rng.choice([10, 40, 90])), float(rng.choice([0.5, 3.0])))
        xr = _f64(_apply(R, t, q))
        j2i = np.zeros(lt + 1, np.int32)
        for gap in (0.0, -0.6):
            rc = lib.e1p_nwdp(_p(xr), _p(tca), lq, lt, float(_unif(rng, 4, 30)), gap, _p(j2i, _I))
            pol.append(np.concatenate([[rc], j2i[:lt]]))
        # chain bounds over 3 chains of the query
        cuts = _i32([0, lq // 3, 2 * lq // 3, lq])
        cen, rad = np.zeros(9), np.zeros(3)
        rc = lib.e1p_chain_bounds(_p(q), 3, _p(cuts, _I), _p(cen), _p(rad))
        pol.append(np.concatenate([[rc], cen, rad]))
        # band window on the current path (qi, ti)
        np_ = len(qi)
        cq, ct = _i32(qi), _i32(ti)
        cen_i, lo, hi = np.zeros(lq, np.int32), np.zeros(lq, np.int32), np.zeros(lq, np.int32)
        rc = lib.e1p_band_window(lq, lt, _p(cq, _I), _p(ct, _I), np_, 3, _p(cen_i, _I), _p(lo, _I), _p(hi, _I))
        pol.append(np.concatenate([[rc], cen_i, lo, hi]))
        # units: whole rectangle and a sub-rectangle; one unit with an empty query side
        Lq_t, Lt_t = lq, lt
        units4 = _i32([[0, lq, 0, lt], [lq // 4, lq // 2, lt // 4, max(1, lt // 2)], [0, 0, 0, lt]])
        u9, t3 = _f64(R.ravel()), _f64(t)
        d0v, d0sv = C.c_double(), C.c_double()
        lib.e0_params_final(float(min(lq, lt)), C.byref(d0v), C.byref(d0sv))
        d0 = d0v.value
        # band units: current path of each unit relative to its rectangle (unit 2 has no rows: give one pair anyway)
        cur = []
        for (qa, ql, ta, tl) in units4:
            pp = [(a - qa, b - ta) for a, b in zip(qi, ti) if qa <= a < qa + ql and ta <= b < ta + tl]
            if not pp:
                pp = [(0, 0)]
            cur.append(pp)
        cur_off = _i32(np.concatenate([[0], np.cumsum([len(c) for c in cur])]))
        cqa = _i32([a for c in cur for a, _ in c])
        cta = _i32([b for c in cur for _, b in c])
        cap = int(sum(min(u[1], u[3]) for u in units4)) + 4
        oo, oq, ot = np.zeros(4, np.int32), np.zeros(cap, np.int32), np.zeros(cap, np.int32)
        osc, cells = np.zeros(3), C.c_longlong()
        units_b = _i32(units4[:2])
        rc = lib.e1p_band_units(_p(q), Lq_t, _p(tca), Lt_t, 2, _p(units_b, _I), _p(cur_off, _I), _p(cqa, _I),
                                _p(cta, _I), 4, _p(t3), _p(u9), d0 * d0, -0.6, _p(oo, _I), cap, _p(oq, _I),
                                _p(ot, _I), _p(osc), C.byref(cells))
        pol.append(np.concatenate([[rc, cells.value], oo[:3], oq[: oo[2]], ot[: oo[2]], osc[:2]]))
        # se units (6 ints: + chain indices), with and without pruning
        units6 = _i32([[0, lq // 3, 0, lt, 0, 0], [lq // 3, lq - lq // 3, 0, lt, 1, 0], [0, 0, 0, lt, 2, 0]])
        qcen3, qrad3 = _f64(cen.reshape(3, 3)), _f64(rad)
        tc = _f64(tca.mean(0))
        tr = _f64([np.sqrt(((tca - tc) ** 2).sum(1)).max()])
        for prune in (0, 1):
            oo, oq, ot = np.zeros(4, np.int32), np.zeros(cap * 2, np.int32), np.zeros(cap * 2, np.int32)
            cr, pr = np.zeros(3), np.zeros(3, np.uint8)
            rc = lib.e1p_se_units(_p(q), Lq_t, _p(tca), Lt_t, 3, _p(units6, _I), _p(qcen3), _p(qrad3), 3, _p(tc),
                                  _p(tr), 1, _p(t3), _p(u9), (d0 + 0.8) * (d0 + 0.8), 0.0, float(_unif(rng, 3, 8)), d0,
                                  prune, 1e-6, _p(oo, _I), cap * 2, _p(oq, _I), _p(ot, _I), _p(cr),
                                  _p(pr, C.POINTER(C.c_ubyte)), C.byref(cells))
            pol.append(np.concatenate([[rc, cells.value], oo, oq[: oo[3]], ot[: oo[3]], cr, pr]))
    res["e1p"] = np.concatenate(pol).astype(np.float64)
    return res
