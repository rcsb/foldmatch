/*
 * e1polish.c -- E1 stage 8 (polish): the C kernels of the correction levels K1-K4 (PROTOCOL.md §4.4).
 * Loaded by e1/polish.py (ctypes) from code/e1/_build/<system>-<machine>/libe1polish.so (built by code/build.sh
 * with E0's strict flags: -O2 -ffp-contract=off -fno-fast-math).  No threads, no globals, no randomness, no clock.
 *
 *   e1p_se_units   K2-K4's se-DP on a batch of chain-pair rectangles ("units") under ONE superposition (t, u):
 *                  US-align's MMalign_search inner loop (MMalign.h:1295-1393) -> se_main (se.h:8-150) with
 *                  u_opt 2: rotate the query rectangle (basic_fun.h transform/do_rotation), NWDP_SE
 *                  (NW.h:186-260) with d02 = (d0(Lmin) + 0.8)^2 and gap_open 0, keep the aligned pairs with
 *                  d <= score_d8(Lmin) (se.h:122), credit = sum over the kept pairs of 1/(1 + (d/d0u)^2) with
 *                  d0u = d0(Lmin) (se.h:134; the credit is the sum itself, without se.h's /Lnorm and
 *                  MMalign.h:1366's *Lnorm round trip).  Optional exact pruning (PROTOCOL §4.4): a unit is skipped
 *                  (no pairs, credit 0) when |S c_i - c_j| > rho_i + rho_j + d8 + margin, c the chain centroid and
 *                  rho the largest CA distance from it; then every CA pair is beyond d8 and the unpruned DP keeps
 *                  no pair either.
 *   e1p_nwdp       the plain NWDP_SE / NWDP_TM recurrence on pre-rotated x (the scout's e1_nwdp; test hook).
 *   e1p_band_units K1's banded local DP (D2's P8, designs/D2_contact_first.md P8, as PROTOCOL §4.4 defines it, with
 *                  the band of PROTOCOL Deviation D1): per unit, band centre c_i = clip(rint(j0_i), 0, m-1), j0 the
 *                  current path interpolated over the unit's query residues exactly as numpy.interp does (the
 *                  path's own target index at an aligned row, the linear interpolation across query insertions,
 *                  constant beyond the ends); row i covers [c_i - w, max(c_i, c_{i+1} - 1) + w] clipped to the
 *                  target (the last row: [c_{n-1} - w, c_{n-1} + w]), a ragged band stored with per-row lo/hi, which
 *                  holds the path's horizontal run and the diagonal step into the next row, so a monotone current
 *                  path is always feasible; score 1/(1 + d^2/d02) with d02 = d0(L_Q)^2 under (t, u); TM-align's gap
 *                  convention (NWDP_TM: gap_open added to a gap step that leaves a match cell, no extension
 *                  cost); local start (an in-band cell whose diagonal predecessor is outside the band, or in row 0,
 *                  starts a new alignment with its own score); the traceback starts at the best cell of the last
 *                  row (ties: smallest j) and stops after a start cell.  Optional out_score: the DP value at the
 *                  traceback's end cell.
 *   e1p_band_window K1's band of one unit (centres and per-row lo/hi), the same function the DP uses (test hook).
 *
 * Determinism: the NWDP recurrence keeps US-align's tie order (diagonal if d >= h and d >= v, else v if v >= h);
 * the traceback replays the forward decisions stored per cell, which equals NW.h's recomputation of h and v (the
 * same values in the same operations).  Sums run in index order.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define E1P_VERSION 2 /* 2: K1's ragged band (PROTOCOL Deviation D1), e1p_band_window, out_score */

int e1p_version(void) { return E1P_VERSION; }

/* ------------------------------------------------------------------ basic_fun.h:795-822 (as e0/tm_kernel.c) */
static double dist(const double *x, const double *y)
{
    double d1 = x[0] - y[0];
    double d2 = x[1] - y[1];
    double d3 = x[2] - y[2];
    return (d1 * d1 + d2 * d2 + d3 * d3);
}

static double dot(const double *a, const double *b)
{
    return (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
}

/* x1 = u . x + t, u row-major (3, 3) */
static void transform(const double t[3], const double u[9], const double *x, double *x1)
{
    x1[0] = t[0] + dot(&u[0], x);
    x1[1] = t[1] + dot(&u[3], x);
    x1[2] = t[2] + dot(&u[6], x);
}

static int all_finite(const double *a, long n)
{
    for (long i = 0; i < n; i++)
        if (!isfinite(a[i]))
            return 0;
    return 1;
}

/* ------------------------------------------------------------------ NWDP_SE, two value rows + decision matrix */
enum { DIR_NONE = 0, DIR_DIAG = 1, DIR_LEFT = 2, DIR_UP = 3, DIR_START = 4 };

/* NW.h:186-260 on x (len1, 3, already superposed) and y (len2, 3): j2i[len2] (aligned x index or -1).
 * Buffers: vrow (2 * (len2 + 1) doubles), prow (2 * (len2 + 1) bytes), dir ((len1 + 1) * (len2 + 1) bytes). */
static void nwdp_se(const double *x, const double *y, int len1, int len2, double d02, double gap_open, int *j2i,
                    double *vrow, unsigned char *prow, unsigned char *dir)
{
    int i, j;
    double h, v, d, dij;
    size_t W = (size_t)len2 + 1;
    double *vp = vrow, *vc = vrow + W;           /* val[i-1][.], val[i][.] */
    unsigned char *pp = prow, *pc = prow + W;    /* path[i-1][.], path[i][.] (1 = from diagonal) */

    for (j = 0; j <= len2; j++)
    {
        vp[j] = 0;
        pp[j] = 0;
        if (j < len2)
            j2i[j] = -1;
    }
    for (i = 1; i <= len1; i++)
    {
        const double *xi = x + 3 * (i - 1);
        unsigned char *drow = dir + (size_t)i * W;
        vc[0] = 0;
        pc[0] = 0;
        for (j = 1; j <= len2; j++)
        {
            dij = dist(xi, y + 3 * (j - 1));
            d = vp[j - 1] + 1.0 / (1 + dij / d02);
            h = vp[j];
            if (pp[j])
                h += gap_open;
            v = vc[j - 1];
            if (pc[j - 1])
                v += gap_open;
            if (d >= h && d >= v)
            {
                pc[j] = 1;
                vc[j] = d;
                drow[j] = DIR_DIAG;
            }
            else
            {
                pc[j] = 0;
                if (v >= h)
                {
                    vc[j] = v;
                    drow[j] = DIR_LEFT;
                }
                else
                {
                    vc[j] = h;
                    drow[j] = DIR_UP;
                }
            }
        }
        double *tv = vp;
        vp = vc;
        vc = tv;
        unsigned char *tp = pp;
        pp = pc;
        pc = tp;
    }
    i = len1;
    j = len2;
    while (i > 0 && j > 0)
    {
        unsigned char k = dir[(size_t)i * W + j];
        if (k == DIR_DIAG)
        {
            j2i[j - 1] = i - 1;
            i--;
            j--;
        }
        else if (k == DIR_LEFT)
            j--;
        else
            i--;
    }
}

/* The scout's e1_nwdp interface (harness_scout/kernel/e1_tm_scout.c): x already superposed.  0, or -2 on
 * allocation failure. */
int e1p_nwdp(const double *x, const double *y, int len1, int len2, double d02, double gap_open, int *j2i)
{
    if (len1 < 0 || len2 < 0)
        return -3;
    size_t W = (size_t)len2 + 1;
    double *vrow = (double *)malloc(sizeof(double) * 2 * W);
    unsigned char *prow = (unsigned char *)malloc(2 * W);
    unsigned char *dir = (unsigned char *)malloc(((size_t)len1 + 1) * W);
    if (!vrow || !prow || !dir)
    {
        free(vrow);
        free(prow);
        free(dir);
        return -2;
    }
    nwdp_se(x, y, len1, len2, d02, gap_open, j2i, vrow, prow, dir);
    free(vrow);
    free(prow);
    free(dir);
    return 0;
}

/* ------------------------------------------------------------------ K2-K4: se-DP on a batch of units */
/* units: (n_units, 6) ints: q_off, q_len, t_off, t_len (global residue offsets / lengths of the rectangle in xq /
 * yt), q_chain, t_chain (indices into qcen/qrad and tcen/trad).  For unit k the kept pairs (relative to the
 * rectangle starts, target-ascending) go to out_qi/out_ti[out_off[k] .. out_off[k+1]); out_off is written by the
 * kernel (out_off[0] = 0).  out_credit[k], out_pruned[k] (1 = skipped by the bound).  *out_cells = DP cells
 * computed.  Returns 0; -1 non-finite input; -2 allocation failure; -3 bad arguments; -4 out_cap too small. */
int e1p_se_units(const double *xq, int Lq_total, const double *yt, int Lt_total, int n_units, const int *units,
                 const double *qcen, const double *qrad, int nqc, const double *tcen, const double *trad, int ntc,
                 const double *t, const double *u, double d02, double gap_open, double d8, double d0u, int prune,
                 double prune_margin, int *out_off, int out_cap, int *out_qi, int *out_ti, double *out_credit,
                 unsigned char *out_pruned, long long *out_cells)
{
    int k, max_q = 0, max_t = 0;
    size_t max_dir = 0;
    if (n_units < 0 || Lq_total < 0 || Lt_total < 0 || !(d02 > 0) || !(d0u > 0))
        return -3;
    if (!all_finite(t, 3) || !all_finite(u, 9) || !isfinite(d8) || !isfinite(prune_margin))
        return -1;
    for (k = 0; k < n_units; k++)
    {
        const int *un = units + 6 * k;
        if (un[1] < 0 || un[3] < 0 || un[0] < 0 || un[2] < 0 || un[0] + un[1] > Lq_total ||
            un[2] + un[3] > Lt_total || un[4] < 0 || un[4] >= nqc || un[5] < 0 || un[5] >= ntc)
            return -3;
        if (!all_finite(xq + 3 * (size_t)un[0], 3L * un[1]) || !all_finite(yt + 3 * (size_t)un[2], 3L * un[3]))
            return -1;
        if (un[1] > max_q)
            max_q = un[1];
        if (un[3] > max_t)
            max_t = un[3];
        size_t cells = ((size_t)un[1] + 1) * ((size_t)un[3] + 1);
        if (cells > max_dir)
            max_dir = cells;
    }
    *out_cells = 0;
    out_off[0] = 0;
    if (n_units == 0)
        return 0;
    double *xr = (double *)malloc(sizeof(double) * 3 * ((size_t)max_q + 1));
    int *j2i = (int *)malloc(sizeof(int) * ((size_t)max_t + 1));
    double *vrow = (double *)malloc(sizeof(double) * 2 * ((size_t)max_t + 1));
    unsigned char *prow = (unsigned char *)malloc(2 * ((size_t)max_t + 1));
    unsigned char *dir = (unsigned char *)malloc(max_dir > 0 ? max_dir : 1);
    if (!xr || !j2i || !vrow || !prow || !dir)
    {
        free(xr);
        free(j2i);
        free(vrow);
        free(prow);
        free(dir);
        return -2;
    }
    int pos = 0, rc = 0;
    long long cells = 0;
    for (k = 0; k < n_units; k++)
    {
        const int *un = units + 6 * k;
        int qo = un[0], ql = un[1], to = un[2], tl = un[3], qc = un[4], tc = un[5];
        out_credit[k] = 0.0;
        out_pruned[k] = 0;
        if (prune)
        {
            double sc[3];
            transform(t, u, qcen + 3 * qc, sc);
            double dc = sqrt(dist(sc, tcen + 3 * tc));
            if (dc > qrad[qc] + trad[tc] + d8 + prune_margin)
            {
                out_pruned[k] = 1;
                out_off[k + 1] = pos;
                continue;
            }
        }
        if (ql == 0 || tl == 0)
        {
            out_off[k + 1] = pos;
            continue;
        }
        if (pos + (ql < tl ? ql : tl) > out_cap)
        {
            rc = -4;
            break;
        }
        for (int i = 0; i < ql; i++)
            transform(t, u, xq + 3 * ((size_t)qo + i), xr + 3 * i);
        nwdp_se(xr, yt + 3 * (size_t)to, ql, tl, d02, gap_open, j2i, vrow, prow, dir);
        cells += (long long)ql * (long long)tl;
        double credit = 0;
        for (int j = 0; j < tl; j++)
        {
            int i = j2i[j];
            if (i < 0)
                continue;
            double d = sqrt(dist(xr + 3 * i, yt + 3 * ((size_t)to + j)));
            if (d <= d8)
            {
                out_qi[pos] = i;
                out_ti[pos] = j;
                pos++;
                credit += 1 / (1 + (d / d0u) * (d / d0u));
            }
        }
        out_credit[k] = credit;
        out_off[k + 1] = pos;
    }
    *out_cells = cells;
    free(xr);
    free(j2i);
    free(vrow);
    free(prow);
    free(dir);
    return rc;
}

/* Centroid and largest CA distance from it, per chain: x (L_total, 3), chain offsets off (n + 1). */
int e1p_chain_bounds(const double *x, int n, const int *off, double *cen, double *rad)
{
    for (int c = 0; c < n; c++)
    {
        int a = off[c], b = off[c + 1];
        double s0 = 0, s1 = 0, s2 = 0, r = 0;
        if (b < a)
            return -3;
        for (int i = a; i < b; i++)
        {
            s0 += x[3 * (size_t)i + 0];
            s1 += x[3 * (size_t)i + 1];
            s2 += x[3 * (size_t)i + 2];
        }
        if (b > a)
        {
            s0 /= (b - a);
            s1 /= (b - a);
            s2 /= (b - a);
        }
        cen[3 * c + 0] = s0;
        cen[3 * c + 1] = s1;
        cen[3 * c + 2] = s2;
        for (int i = a; i < b; i++)
        {
            double d = sqrt(dist(x + 3 * (size_t)i, cen + 3 * c));
            if (d > r)
                r = d;
        }
        rad[c] = r;
    }
    return 0;
}

/* ------------------------------------------------------------------ K1: banded local DP (D2 P8, band of D1) */
/* numpy.interp (compiled_base.c arr_interp) at the integer abscissa x over the sorted unique xp[0..np) with fp. */
static double interp_at(int x, const int *xp, const int *fp, int np, int *guess)
{
    int j = *guess;
    if (x < xp[0])
        return (double)fp[0];
    if (x >= xp[np - 1])
        return (double)fp[np - 1];
    if (j < 0)
        j = 0;
    while (j + 1 < np && xp[j + 1] <= x)
        j++;
    while (j > 0 && xp[j] > x)
        j--;
    *guess = j;
    if (xp[j] == x)
        return (double)fp[j];
    double slope = ((double)fp[j + 1] - (double)fp[j]) / ((double)xp[j + 1] - (double)xp[j]);
    return slope * ((double)x - (double)xp[j]) + (double)fp[j];
}

/* K1's band (PROTOCOL Deviation D1) for a unit of n query rows and m target columns around the current path
 * xp/fp[0..np) (relative indices, xp strictly increasing, np >= 1).  Centre c_i = clip(rint(j0_i), 0, m - 1) with
 * j0 = numpy.interp(i, xp, fp): the path's own target index at an aligned row, the linear interpolation across
 * query insertions, the nearest end's value beyond the path's ends.  Row i covers [lo_i, hi_i] =
 * [c_i - w, max(c_i, c_{i+1} - 1) + w] clipped to [0, m - 1]; the last row has no successor (c_n = c_{n-1}, the end
 * value), so it covers [c_{n-1} - w, c_{n-1} + w].  A row's window therefore holds the path's horizontal run in that
 * row (c_i .. c_{i+1} - 1) and the diagonal step into (i + 1, c_{i+1}); lo_i <= c_i <= hi_i always. */
static void band_window(int n, int m, const int *xp, const int *fp, int np, int w, int *cen, int *lo, int *hi)
{
    int guess = 0;
    for (int i = 0; i < n; i++)
    {
        double r = rint(interp_at(i, xp, fp, np, &guess));
        if (r < 0)
            cen[i] = 0;
        else if (r > m - 1)
            cen[i] = m - 1;
        else
            cen[i] = (int)r;
    }
    for (int i = 0; i < n; i++)
    {
        long top = cen[i];
        if (i + 1 < n && (long)cen[i + 1] - 1 > top)
            top = (long)cen[i + 1] - 1;
        long a = (long)cen[i] - w, b = top + w;
        lo[i] = a < 0 ? 0 : (int)a;
        hi[i] = b > (long)m - 1 ? m - 1 : (int)b;
    }
}

/* The band of one unit (test and documentation hook; e1p_band_units uses the same band_window).  cur_qi/cur_ti:
 * the current path relative to the unit, query indices strictly increasing, np >= 1.  cen, lo, hi: n ints each.
 * Returns 0; -3 bad arguments. */
int e1p_band_window(int n, int m, const int *cur_qi, const int *cur_ti, int np, int w, int *cen, int *lo, int *hi)
{
    if (n < 1 || m < 1 || np < 1 || w < 0)
        return -3;
    for (int p = 0; p < np; p++)
    {
        if (cur_qi[p] < 0 || cur_qi[p] >= n || cur_ti[p] < 0 || cur_ti[p] >= m)
            return -3;
        if (p > 0 && cur_qi[p] <= cur_qi[p - 1])
            return -3;
    }
    band_window(n, m, cur_qi, cur_ti, np, w, cen, lo, hi);
    return 0;
}

/* units: (n_units, 4) ints q_off, q_len, t_off, t_len.  Current path of unit k: cur_qi/cur_ti[cur_off[k] ..
 * cur_off[k+1]) relative to the rectangle, sorted by query index, unique query indices, at least 1 pair (the
 * caller applies the >= 3-pair rule).  Output as e1p_se_units (pairs relative to the rectangle, ascending).
 * out_score (n_units doubles, or NULL): the DP value at the traceback's end cell (0 for a unit without rows,
 * columns or path).  Cells live in one array, row i at roff[i] .. roff[i] + hi[i] - lo[i]; a predecessor exists
 * when its column lies in its own row's [lo, hi].
 * Returns 0; -1 non-finite; -2 allocation; -3 bad arguments; -4 out_cap too small. */
int e1p_band_units(const double *xq, int Lq_total, const double *yt, int Lt_total, int n_units, const int *units,
                   const int *cur_off, const int *cur_qi, const int *cur_ti, int w, const double *t, const double *u,
                   double d02, double gap_open, int *out_off, int out_cap, int *out_qi, int *out_ti,
                   double *out_score, long long *out_cells)
{
    int k, max_q = 0;
    if (n_units < 0 || w < 0 || !(d02 > 0) || !isfinite(gap_open))
        return -3;
    if (!all_finite(t, 3) || !all_finite(u, 9))
        return -1;
    for (k = 0; k < n_units; k++)
    {
        const int *un = units + 4 * k;
        if (un[0] < 0 || un[1] < 0 || un[2] < 0 || un[3] < 0 || un[0] + un[1] > Lq_total ||
            un[2] + un[3] > Lt_total || cur_off[k + 1] < cur_off[k])
            return -3;
        if (!all_finite(xq + 3 * (size_t)un[0], 3L * un[1]) || !all_finite(yt + 3 * (size_t)un[2], 3L * un[3]))
            return -1;
        for (int p = cur_off[k]; p < cur_off[k + 1]; p++)
        {
            if (cur_qi[p] < 0 || cur_qi[p] >= un[1] || cur_ti[p] < 0 || cur_ti[p] >= un[3])
                return -3;
            if (p > cur_off[k] && cur_qi[p] <= cur_qi[p - 1])
                return -3;
        }
        if (un[1] > max_q)
            max_q = un[1];
    }
    *out_cells = 0;
    out_off[0] = 0;
    if (n_units == 0)
        return 0;
    size_t nq1 = (size_t)max_q + 1;
    double *xr = (double *)malloc(sizeof(double) * 3 * nq1);
    int *cen = (int *)malloc(sizeof(int) * nq1);
    int *lo = (int *)malloc(sizeof(int) * nq1);
    int *hi = (int *)malloc(sizeof(int) * nq1);
    size_t *roff = (size_t *)malloc(sizeof(size_t) * nq1);
    int *tmp_q = (int *)malloc(sizeof(int) * nq1);
    int *tmp_t = (int *)malloc(sizeof(int) * nq1);
    double *V = NULL;
    unsigned char *M = NULL, *D = NULL;
    size_t cap_cells = 0;
    int pos = 0, rc = 0;
    long long cells = 0;
    if (!xr || !cen || !lo || !hi || !roff || !tmp_q || !tmp_t)
        rc = -2;
    for (k = 0; rc == 0 && k < n_units; k++)
    {
        const int *un = units + 4 * k;
        int qo = un[0], n = un[1], to = un[2], m = un[3];
        int np = cur_off[k + 1] - cur_off[k];
        const int *xp = cur_qi + cur_off[k], *fp = cur_ti + cur_off[k];
        if (out_score)
            out_score[k] = 0.0;
        if (n == 0 || m == 0 || np == 0)
        {
            out_off[k + 1] = pos;
            continue;
        }
        band_window(n, m, xp, fp, np, w, cen, lo, hi);
        size_t tot = 0;
        for (int i = 0; i < n; i++)
        {
            roff[i] = tot;
            tot += (size_t)(hi[i] - lo[i]) + 1;
        }
        if (tot > cap_cells)
        {
            free(V);
            free(M);
            free(D);
            V = (double *)malloc(sizeof(double) * tot);
            M = (unsigned char *)malloc(tot);
            D = (unsigned char *)malloc(tot);
            cap_cells = tot;
            if (!V || !M || !D)
            {
                rc = -2;
                break;
            }
        }
        for (int i = 0; i < n; i++)
            transform(t, u, xq + 3 * ((size_t)qo + i), xr + 3 * i);
        const double *y = yt + 3 * (size_t)to;
        for (int i = 0; i < n; i++)
        {
            int l = lo[i], r = hi[i];
            double *Vi = V + roff[i];
            unsigned char *Mi = M + roff[i], *Di = D + roff[i];
            int pl = 0, ph = -1; /* the previous row's window (empty for row 0) */
            const double *Vp = NULL;
            const unsigned char *Mp = NULL;
            if (i > 0)
            {
                pl = lo[i - 1];
                ph = hi[i - 1];
                Vp = V + roff[i - 1];
                Mp = M + roff[i - 1];
            }
            for (int j = l; j <= r; j++)
            {
                int kk = j - l;
                double s = 1.0 / (1 + dist(xr + 3 * i, y + 3 * (size_t)j) / d02);
                cells++;
                double mval = s;
                unsigned char mdir = DIR_START;
                int have_h = 0, have_v = 0;
                double h = 0, v = 0;
                if (j - 1 >= pl && j - 1 <= ph) /* (i-1, j-1) */
                {
                    mval = Vp[j - 1 - pl] + s;
                    mdir = DIR_DIAG;
                }
                if (j >= pl && j <= ph) /* (i-1, j) */
                {
                    h = Vp[j - pl];
                    if (Mp[j - pl])
                        h += gap_open;
                    have_h = 1;
                }
                if (kk > 0) /* (i, j-1) */
                {
                    v = Vi[kk - 1];
                    if (Mi[kk - 1])
                        v += gap_open;
                    have_v = 1;
                }
                if ((!have_h || mval >= h) && (!have_v || mval >= v))
                {
                    Vi[kk] = mval;
                    Mi[kk] = 1;
                    Di[kk] = mdir;
                }
                else if (have_v && (!have_h || v >= h))
                {
                    Vi[kk] = v;
                    Mi[kk] = 0;
                    Di[kk] = DIR_LEFT;
                }
                else
                {
                    Vi[kk] = h;
                    Mi[kk] = 0;
                    Di[kk] = DIR_UP;
                }
            }
        }
        /* end: best cell of the last row, smallest j on ties */
        int i = n - 1, jb = lo[i];
        {
            const double *Vl = V + roff[i];
            for (int j = lo[i] + 1; j <= hi[i]; j++)
                if (Vl[j - lo[i]] > Vl[jb - lo[i]])
                    jb = j;
            if (out_score)
                out_score[k] = Vl[jb - lo[i]];
        }
        int npair = 0, j = jb;
        while (i >= 0 && j >= lo[i] && j <= hi[i])
        {
            unsigned char d = D[roff[i] + (size_t)(j - lo[i])];
            if (d == DIR_DIAG || d == DIR_START)
            {
                tmp_q[npair] = i;
                tmp_t[npair] = j;
                npair++;
                if (d == DIR_START)
                    break;
                i--;
                j--;
            }
            else if (d == DIR_LEFT)
                j--;
            else if (d == DIR_UP)
                i--;
            else
                break;
        }
        if (pos + npair > out_cap)
        {
            rc = -4;
            break;
        }
        for (int p = npair - 1; p >= 0; p--)
        {
            out_qi[pos] = tmp_q[p];
            out_ti[pos] = tmp_t[p];
            pos++;
        }
        out_off[k + 1] = pos;
    }
    *out_cells = cells;
    free(xr);
    free(cen);
    free(lo);
    free(hi);
    free(roff);
    free(tmp_q);
    free(tmp_t);
    free(V);
    free(M);
    free(D);
    return rc;
}
