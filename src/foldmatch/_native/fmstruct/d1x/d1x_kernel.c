/* d1x_kernel.c: Stage B of the all-vs-all runtime work.  C versions of the two hot loops of the d1_seed mapper
 * (e0/mappers/d1_seed.py): the candidate scan of _extend and the kNN prescore of _search.  Every floating-point
 * operation reproduces the numpy expression it replaces, in the same order, so that the mapper's decisions (and
 * therefore every row of the benchmark) are bit-identical:
 *   X @ R.T + t           : the matrix product as numpy 2.5 / OpenBLAS 0.3.34 computes it on Zen 3 (pinned by
 *                           d1x_test.py / mmdiag.py): >= 2 rows (gemm) fma(x2,r2, fma(x1,r1, x0*r0)); ONE row
 *                           (gemv path: apply(T, cen[i][None]), one-pair correspondences) fma(x2,r2, fma(x0,r0, x1*r1))
 *   ((.)**2).sum(1)       : SUM3 variant
 *   1/(1 + d2/(d0*d0))    : elementwise, same order
 *   arr.sum()             : numpy's pairwise summation (RED variant)
 *   cKDTree.query_ball_point(p, r): squared distance accumulated as scipy does, compared with r*r
 * Build: gcc -O2 -std=c99 -fPIC -ffp-contract=off -fno-fast-math -shared (no FMA contraction except where a
 * variant calls fma() explicitly). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef MM
#define MM 1
#endif
#ifndef SUM3
#define SUM3 0
#endif
#ifndef RED
#define RED 0
#endif
#ifndef NEAR
#define NEAR 0
#endif

int d1x_version(void) { return 1000 + 100 * MM + 10 * SUM3 + RED + 10000 * NEAR; }

/* numpy/_core/src/umath/loops_utils.h.src: @TYPE@_pairwise_sum (PW_BLOCKSIZE 128) */
static double pw(const double *a, int64_t n) {
    if (n < 8) {
        double res = 0.;
        for (int64_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        int64_t i;
        for (int k = 0; k < 8; k++) r[k] = a[k];
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        int64_t n2 = n / 2;
        n2 -= n2 % 8;
        return pw(a, n2) + pw(a + n2, n - n2);
    }
}

static double np_sum(const double *a, int64_t n) {
#if RED == 0
    return 0. + pw(a, n);
#else
    if (n == 0) return 0.;
    return a[0] + pw(a + 1, n - 1);
#endif
}

/* o = x @ R.T + t  (R row-major 3x3) */
static inline void xform(const double *R, const double *t, const double *x, double *o) {
    for (int m = 0; m < 3; m++) {
        const double *r = R + 3 * m;
        double acc;
#if MM == 0
        acc = 0.;
        acc += x[0] * r[0];
        acc += x[1] * r[1];
        acc += x[2] * r[2];
#elif MM == 1
        acc = x[0] * r[0];
        acc = fma(x[1], r[1], acc);
        acc = fma(x[2], r[2], acc);
#elif MM == 2
        acc = x[2] * r[2];
        acc = fma(x[1], r[1], acc);
        acc = fma(x[0], r[0], acc);
#else
        acc = (x[0] * r[0] + x[1] * r[1]) + x[2] * r[2];
#endif
        o[m] = acc + t[m];
    }
}

/* one-row product (numpy's gemv path) */
static inline void xform1(const double *R, const double *t, const double *x, double *o) {
    for (int m = 0; m < 3; m++) {
        const double *r = R + 3 * m;
        double acc = x[1] * r[1];
        acc = fma(x[0], r[0], acc);
        acc = fma(x[2], r[2], acc);
        o[m] = acc + t[m];
    }
}

static inline double sq3(const double *o, const double *y) {
    double a = o[0] - y[0], b = o[1] - y[1], c = o[2] - y[2];
    a *= a; b *= b; c *= c;
#if SUM3 == 0
    return (a + b) + c;
#else
    return a + (b + c);
#endif
}

/* scipy cKDTree sqeuclidean (m = 3: the 4-way unrolled loop does not run, s = 0 then += d*d) */
static inline double near_d2(const double *p, const double *c) {
#if NEAR == 0
    double s = 0.;
    for (int k = 0; k < 3; k++) { double d = p[k] - c[k]; s += d * d; }
    return s;
#else
    double s = 0. + 0. + 0. + 0.;
    for (int k = 0; k < 3; k++) { double d = c[k] - p[k]; s += d * d; }
    return s;
#endif
}

/* --- test entry points --------------------------------------------------------------------------------------- */
void d1x_terms(const double *X, const double *Y, int64_t n, const double *R, const double *t, double d0,
               double d8sq, double *sc, double *d2) {
    double dd = d0 * d0;
    for (int64_t k = 0; k < n; k++) {
        double o[3];
        if (n == 1) xform1(R, t, X + 3 * k, o); else xform(R, t, X + 3 * k, o);
        double e = sq3(o, Y + 3 * k);
        double s = 1.0 / (1.0 + e / dd);
        if (d8sq >= 0 && !(e <= d8sq)) s = 0.0;
        d2[k] = e;
        sc[k] = s;
    }
}

double d1x_sum(const double *a, int64_t n) { return np_sum(a, n); }

void d1x_apply(const double *R, const double *t, const double *x, double *o) { xform1(R, t, x, o); }

/* near flags of every target centroid within r of p (cKDTree.query_ball_point membership) */
void d1x_near(const double *cen, int64_t n, const double *p, double r, uint8_t *flag) {
    double r2 = r * r;
    for (int64_t j = 0; j < n; j++) flag[j] = near_d2(p, cen + 3 * j) <= r2;
}

/* --- the two loops ------------------------------------------------------------------------------------------- */
/* Packed correspondences of one candidate (Q, T): K entries in (i, j) order; entry k = chain pair (pi[k], pj[k]),
 * pairs off[k] .. off[k+1] of X (query CA) and Y (target CA), gathered once per candidate. */
typedef struct {
    int64_t nq, nt, K;
    const double *qcen, *qrmax, *tcen;
    double trmax, near_extra, d0, d8sq;   /* d8sq < 0: no d8 cut */
    const int64_t *pi, *pj, *off, *istart;  /* istart[i] .. istart[i+1]: entries of query chain i */
    const double *X, *Y;
} d1x_ctx;

/* terms of entry k under (R, t): d2 into d2buf, sc into scbuf; returns n */
static int64_t entry_terms(const d1x_ctx *c, int64_t k, const double *R, const double *t, double *scbuf,
                           double *d2buf) {
    int64_t a = c->off[k], n = c->off[k + 1] - a;
    double dd = c->d0 * c->d0;
    for (int64_t m = 0; m < n; m++) {
        double o[3];
        if (n == 1) xform1(R, t, c->X + 3 * (a + m), o); else xform(R, t, c->X + 3 * (a + m), o);
        double e = sq3(o, c->Y + 3 * (a + m));
        double s = 1.0 / (1.0 + e / dd);
        if (c->d8sq >= 0 && !(e <= c->d8sq)) s = 0.0;
        d2buf[m] = e;
        scbuf[m] = s;
    }
    return n;
}

/* _extend's candidate scan.  For every query chain i with entries, p = apply(T, qcen[i]); entries whose target
 * chain is within qrmax[i] + trmax + near_extra of p are scored: keep = d2 < dk2, s = sc[keep].sum(); candidate if
 * keep.sum() >= min_claim and s >= min_mean * n.  Outputs, in scan order: cs[c] = s, ck[c] = entry, kept indices
 * kidx[koff[c] .. koff[c+1]].  scratch: 2 x max entry length doubles.  Returns the number of candidates; *evals
 * += pairs scored (ops["pair_evals"]). */
int64_t d1x_extend(const d1x_ctx *c, const double *R, const double *t, double dk2, int64_t min_claim,
                   double min_mean, double *cs, int64_t *ck, int64_t *kidx, int64_t *koff, double *scratch,
                   uint8_t *flag, int64_t *evals) {
    int64_t nc = 0, nk = 0;
    koff[0] = 0;
    int64_t maxlen = 0;
    for (int64_t k = 0; k < c->K; k++) {
        int64_t L = c->off[k + 1] - c->off[k];
        if (L > maxlen) maxlen = L;
    }
    double *sc = scratch, *d2 = scratch + maxlen, *kept = scratch + 2 * maxlen;
    for (int64_t i = 0; i < c->nq; i++) {
        if (c->istart[i] == c->istart[i + 1]) continue;
        double p[3];
        xform1(R, t, c->qcen + 3 * i, p);
        d1x_near(c->tcen, c->nt, p, (c->qrmax[i] + c->trmax) + c->near_extra, flag);
        for (int64_t k = c->istart[i]; k < c->istart[i + 1]; k++) {
            if (!flag[c->pj[k]]) continue;
            int64_t n = entry_terms(c, k, R, t, sc, d2);
            *evals += n;
            int64_t nkeep = 0;
            for (int64_t m = 0; m < n; m++) {
                if (d2[m] < dk2) { kept[nkeep] = sc[m]; kidx[nk + nkeep] = m; nkeep++; }
            }
            double s = np_sum(kept, nkeep);
            if (nkeep >= min_claim && s >= min_mean * (double)n) {
                cs[nc] = s;
                ck[nc] = k;
                nk += nkeep;
                koff[nc + 1] = nk;
                nc++;
            }
        }
    }
    return nc;
}

/* _search's prescore of one seed: pre = s0 + sum over the neighbour chains nb[] of the best entry sum (full sc
 * sum, d8 cut applied) among the entries (i, jj) with jj near apply(T, qcen[i]).  scratch as above. */
double d1x_prescore(const d1x_ctx *c, const double *R, const double *t, double s0, const int64_t *nb, int64_t nnb,
                    double *scratch, uint8_t *flag, int64_t *evals) {
    int64_t maxlen = 0;
    for (int64_t k = 0; k < c->K; k++) {
        int64_t L = c->off[k + 1] - c->off[k];
        if (L > maxlen) maxlen = L;
    }
    double *sc = scratch, *d2 = scratch + maxlen;
    double pre = s0;
    for (int64_t u = 0; u < nnb; u++) {
        int64_t i = nb[u];
        double p[3];
        xform1(R, t, c->qcen + 3 * i, p);
        d1x_near(c->tcen, c->nt, p, (c->qrmax[i] + c->trmax) + c->near_extra, flag);
        double best = 0.0;
        for (int64_t k = c->istart[i]; k < c->istart[i + 1]; k++) {
            if (!flag[c->pj[k]]) continue;
            int64_t n = entry_terms(c, k, R, t, sc, d2);
            *evals += n;
            double s = np_sum(sc, n);
            if (s > best) best = s;
        }
        pre += best;
    }
    return pre;
}
