/*
 * tm_kernel.c -- E0 harness (harness-core): TM-score superposition search at FIXED residue
 * correspondences.  A line-by-line port of the US-align code that TM-align/MM-align run on a
 * given alignment.  Source: US-align version 20260911, git fcb0f9d
 * (/Users/joan/app/usalign-src, read-only).  Ported functions and their lines:
 *
 *   basic_fun.h:795-822   dist, dot, transform, do_rotation
 *   Kabsch.h:14-357       Kabsch (rotation / translation / rms of a weighted-free superposition)
 *   param_set.h:9-32      parameter_set4search   (search d0 = d0(min L) + 0.8, d0_search, score_d8)
 *   param_set.h:60-83     parameter_set4final    (protein branch: final d0, d0_search)
 *   TMalign.h:13-57       score_fun8             (TM sum / Lnorm, pairs below d collected)
 *   TMalign.h:59-104      score_fun8_standard    (same, normalised by n_ali)
 *   TMalign.h:106-262     TMscore8_search        (fragment-seed search: L, L/2, ..., 4; step; 20 iters)
 *   TMalign.h:264-427     TMscore8_search_standard
 *   TMalign.h:463-499     detailed_search_standard
 *   TMalign.h:3839-3920   final stage of TMalign_main: detailed search (score_sum_method 8, search
 *                         parameters of min(xlen, ylen)) -> keep pairs with d <= score_d8 under that
 *                         superposition (all pairs when i_opt == 3, i.e. "-I") -> one TMscore8_search per
 *                         normalisation (score_sum_method 0, simplify_step 1, d0 of that length).
 *                         MMalign.h:2750-2830 (TMalign_dimer_main) has the same final stage.
 *
 * Conventions in this port:  x = structure 1 = the QUERY (superposed onto y); y = structure 2 = the TARGET.
 * US-align's TM1 is normalised by ylen (target) and TM2 by xlen (query), so qTM = TM2 and tTM = TM1.
 * Coordinates are passed as contiguous row-major (n, 3) double arrays of the n aligned pairs, IN THE ORDER
 * US-align would list them (its invmap loop over structure-2 positions); the caller (mapping.py) orders them.
 *
 * Numerics: plain IEEE double, no -ffast-math, built with -ffp-contract=off (build.sh); no threads, no
 * globals, no randomness, so a call is deterministic.  The only deviation from the US-align source is a
 * guard against non-finite input (score_fun8's threshold-relaxation loop would never end on NaN).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define E0_TM_KERNEL_VERSION 4

int e0_tm_kernel_version(void) { return E0_TM_KERNEL_VERSION; }

/* ------------------------------------------------------------------ basic_fun.h:795-822 */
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

static void transform(const double t[3], double u[3][3], const double *x, double *x1)
{
    x1[0] = t[0] + dot(&u[0][0], x);
    x1[1] = t[1] + dot(&u[1][0], x);
    x1[2] = t[2] + dot(&u[2][0], x);
}

/* x, x1: row-major (len, 3) */
static void do_rotation(const double *x, double *x1, int len, const double t[3], double u[3][3])
{
    for (int i = 0; i < len; i++)
        transform(t, u, x + 3 * i, x1 + 3 * i);
}

/* ------------------------------------------------------------------ Kabsch.h:14-357 */
/* x, y: row-major (n, 3).  mode 0: rms only; 1: u, t only; 2: rms, u, t. */
static int kabsch(const double *x, const double *y, int n, int mode, double *rms,
                  double t[3], double u[3][3])
{
    int i, j, m, m1, l, k;
    double e0, rms1, d, h, g;
    double cth, sth, sqrth, p, det, sigma;
    double xc[3], yc[3];
    double a[3][3], b[3][3], r[3][3], e[3], rr[6], ss[6];
    double sqrt3 = 1.73205080756888, tol = 0.01;
    int ip[] = {0, 1, 3, 1, 2, 4, 3, 4, 5};
    int ip2312[] = {1, 2, 0, 1};

    int a_failed = 0, b_failed = 0;
    double epsilon = 0.00000001;

    /* initialization */
    *rms = 0;
    rms1 = 0;
    e0 = 0;
    double c1[3], c2[3];
    double s1[3], s2[3];
    double sx[3], sy[3], sz[3];
    for (i = 0; i < 3; i++)
    {
        s1[i] = 0.0;
        s2[i] = 0.0;

        sx[i] = 0.0;
        sy[i] = 0.0;
        sz[i] = 0.0;
    }

    for (i = 0; i < 3; i++)
    {
        xc[i] = 0.0;
        yc[i] = 0.0;
        t[i] = 0.0;
        for (j = 0; j < 3; j++)
        {
            u[i][j] = 0.0;
            r[i][j] = 0.0;
            a[i][j] = 0.0;
            if (i == j)
            {
                u[i][j] = 1.0;
                a[i][j] = 1.0;
            }
        }
    }

    if (n < 1)
        return 0;

    /* compute centers for vector sets x, y */
    for (i = 0; i < n; i++)
    {
        for (j = 0; j < 3; j++)
        {
            c1[j] = x[3 * i + j];
            c2[j] = y[3 * i + j];

            s1[j] += c1[j];
            s2[j] += c2[j];
        }

        for (j = 0; j < 3; j++)
        {
            sx[j] += c1[0] * c2[j];
            sy[j] += c1[1] * c2[j];
            sz[j] += c1[2] * c2[j];
        }
    }
    for (i = 0; i < 3; i++)
    {
        xc[i] = s1[i] / n;
        yc[i] = s2[i] / n;
    }
    if (mode == 2 || mode == 0)
        for (int mm = 0; mm < n; mm++)
            for (int nn = 0; nn < 3; nn++)
                e0 += (x[3 * mm + nn] - xc[nn]) * (x[3 * mm + nn] - xc[nn]) +
                      (y[3 * mm + nn] - yc[nn]) * (y[3 * mm + nn] - yc[nn]);
    for (j = 0; j < 3; j++)
    {
        r[j][0] = sx[j] - s1[0] * s2[j] / n;
        r[j][1] = sy[j] - s1[1] * s2[j] / n;
        r[j][2] = sz[j] - s1[2] * s2[j] / n;
    }

    /* compute determinant of matrix r */
    det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0]) + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    sigma = det;

    /* compute tras(r)*r */
    m = 0;
    for (j = 0; j < 3; j++)
    {
        for (i = 0; i <= j; i++)
        {
            rr[m] = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
            m++;
        }
    }

    double spur = (rr[0] + rr[2] + rr[5]) / 3.0;
    double cof = (((((rr[2] * rr[5] - rr[4] * rr[4]) + rr[0] * rr[5]) - rr[3] * rr[3]) + rr[0] * rr[2]) - rr[1] * rr[1]) / 3.0;
    det = det * det;

    for (i = 0; i < 3; i++)
        e[i] = spur;

    j = 0; /* (US-align leaves j to the loops below; initialised here only to silence the compiler) */
    if (spur > 0)
    {
        d = spur * spur;
        h = d - cof;
        g = (spur * cof - det) / 2.0 - spur * h;

        if (h > 0)
        {
            sqrth = sqrt(h);
            d = h * h * h - g * g;
            if (d < 0.0)
                d = 0.0;
            d = atan2(sqrt(d), -g) / 3.0;
            cth = sqrth * cos(d);
            sth = sqrth * sqrt3 * sin(d);
            e[0] = (spur + cth) + cth;
            e[1] = (spur - cth) + sth;
            e[2] = (spur - cth) - sth;

            if (mode != 0)
            { /* compute a */
                for (l = 0; l < 3; l = l + 2)
                {
                    d = e[l];
                    ss[0] = (d - rr[2]) * (d - rr[5]) - rr[4] * rr[4];
                    ss[1] = (d - rr[5]) * rr[1] + rr[3] * rr[4];
                    ss[2] = (d - rr[0]) * (d - rr[5]) - rr[3] * rr[3];
                    ss[3] = (d - rr[2]) * rr[3] + rr[1] * rr[4];
                    ss[4] = (d - rr[0]) * rr[4] + rr[1] * rr[3];
                    ss[5] = (d - rr[0]) * (d - rr[2]) - rr[1] * rr[1];

                    if (fabs(ss[0]) <= epsilon)
                        ss[0] = 0.0;
                    if (fabs(ss[1]) <= epsilon)
                        ss[1] = 0.0;
                    if (fabs(ss[2]) <= epsilon)
                        ss[2] = 0.0;
                    if (fabs(ss[3]) <= epsilon)
                        ss[3] = 0.0;
                    if (fabs(ss[4]) <= epsilon)
                        ss[4] = 0.0;
                    if (fabs(ss[5]) <= epsilon)
                        ss[5] = 0.0;

                    if (fabs(ss[0]) >= fabs(ss[2]))
                    {
                        j = 0;
                        if (fabs(ss[0]) < fabs(ss[5]))
                            j = 2;
                    }
                    else if (fabs(ss[2]) >= fabs(ss[5]))
                        j = 1;
                    else
                        j = 2;

                    d = 0.0;
                    j = 3 * j;
                    for (i = 0; i < 3; i++)
                    {
                        k = ip[i + j];
                        a[i][l] = ss[k];
                        d = d + ss[k] * ss[k];
                    }

                    /* if( d > 0.0 ) d = 1.0 / sqrt(d); */
                    if (d > epsilon)
                        d = 1.0 / sqrt(d);
                    else
                        d = 0.0;
                    for (i = 0; i < 3; i++)
                        a[i][l] = a[i][l] * d;
                } /* for l */

                d = a[0][0] * a[0][2] + a[1][0] * a[1][2] + a[2][0] * a[2][2];
                if ((e[0] - e[1]) > (e[1] - e[2]))
                {
                    m1 = 2;
                    m = 0;
                }
                else
                {
                    m1 = 0;
                    m = 2;
                }
                p = 0;
                for (i = 0; i < 3; i++)
                {
                    a[i][m1] = a[i][m1] - d * a[i][m];
                    p = p + a[i][m1] * a[i][m1];
                }
                if (p <= tol)
                {
                    p = 1.0;
                    for (i = 0; i < 3; i++)
                    {
                        if (p < fabs(a[i][m]))
                            continue;
                        p = fabs(a[i][m]);
                        j = i;
                    }
                    k = ip2312[j];
                    l = ip2312[j + 1];
                    p = sqrt(a[k][m] * a[k][m] + a[l][m] * a[l][m]);
                    if (p > tol)
                    {
                        a[j][m1] = 0.0;
                        a[k][m1] = -a[l][m] / p;
                        a[l][m1] = a[k][m] / p;
                    }
                    else
                        a_failed = 1;
                } /* if p<=tol */
                else
                {
                    p = 1.0 / sqrt(p);
                    for (i = 0; i < 3; i++)
                        a[i][m1] = a[i][m1] * p;
                } /* else p<=tol */
                if (a_failed != 1)
                {
                    a[0][1] = a[1][2] * a[2][0] - a[1][0] * a[2][2];
                    a[1][1] = a[2][2] * a[0][0] - a[2][0] * a[0][2];
                    a[2][1] = a[0][2] * a[1][0] - a[0][0] * a[1][2];
                }
            } /* if(mode!=0) */
        } /* h>0 */

        /* compute b anyway */
        if (mode != 0 && a_failed != 1) /* a is computed correctly */
        {
            /* compute b */
            for (l = 0; l < 2; l++)
            {
                d = 0.0;
                for (i = 0; i < 3; i++)
                {
                    b[i][l] = r[i][0] * a[0][l] +
                              r[i][1] * a[1][l] + r[i][2] * a[2][l];
                    d = d + b[i][l] * b[i][l];
                }
                /* if( d > 0 ) d = 1.0 / sqrt(d); */
                if (d > epsilon)
                    d = 1.0 / sqrt(d);
                else
                    d = 0.0;
                for (i = 0; i < 3; i++)
                    b[i][l] = b[i][l] * d;
            }
            d = b[0][0] * b[0][1] + b[1][0] * b[1][1] + b[2][0] * b[2][1];
            p = 0.0;

            for (i = 0; i < 3; i++)
            {
                b[i][1] = b[i][1] - d * b[i][0];
                p += b[i][1] * b[i][1];
            }

            if (p <= tol)
            {
                p = 1.0;
                for (i = 0; i < 3; i++)
                {
                    if (p < fabs(b[i][0]))
                        continue;
                    p = fabs(b[i][0]);
                    j = i;
                }
                k = ip2312[j];
                l = ip2312[j + 1];
                p = sqrt(b[k][0] * b[k][0] + b[l][0] * b[l][0]);
                if (p > tol)
                {
                    b[j][1] = 0.0;
                    b[k][1] = -b[l][0] / p;
                    b[l][1] = b[k][0] / p;
                }
                else
                    b_failed = 1;
            } /* if( p <= tol ) */
            else
            {
                p = 1.0 / sqrt(p);
                for (i = 0; i < 3; i++)
                    b[i][1] = b[i][1] * p;
            }
            if (b_failed != 1)
            {
                b[0][2] = b[1][0] * b[2][1] - b[1][1] * b[2][0];
                b[1][2] = b[2][0] * b[0][1] - b[2][1] * b[0][0];
                b[2][2] = b[0][0] * b[1][1] - b[0][1] * b[1][0];
                /* compute u */
                for (i = 0; i < 3; i++)
                    for (j = 0; j < 3; j++)
                        u[i][j] = b[i][0] * a[j][0] +
                                  b[i][1] * a[j][1] + b[i][2] * a[j][2];
            }

            /* compute t */
            for (i = 0; i < 3; i++)
                t[i] = ((yc[i] - u[i][0] * xc[0]) - u[i][1] * xc[1]) -
                       u[i][2] * xc[2];
        } /* if(mode!=0 && a_failed!=1) */
    } /* spur>0 */
    else /* just compute t and errors */
    {
        /* compute t */
        for (i = 0; i < 3; i++)
            t[i] = ((yc[i] - u[i][0] * xc[0]) - u[i][1] * xc[1]) -
                   u[i][2] * xc[2];
    } /* else spur>0 */

    /* compute rms */
    for (i = 0; i < 3; i++)
    {
        if (e[i] < 0)
            e[i] = 0;
        e[i] = sqrt(e[i]);
    }
    d = e[2];
    if (sigma < 0.0)
        d = -d;
    d = (d + e[1]) + e[0];

    if (mode == 2 || mode == 0)
    {
        rms1 = (e0 - d) - d;
        if (rms1 < 0.0)
            rms1 = 0.0;
    }

    *rms = rms1;
    return 1;
}

/* ------------------------------------------------------------------ param_set.h:9-32, 60-83 */
static void parameter_set4search(const int xlen, const int ylen,
                                 double *D0_MIN, double *Lnorm,
                                 double *score_d8, double *d0, double *d0_search, double *dcu0)
{
    *D0_MIN = 0.5;
    *dcu0 = 4.25;

    *Lnorm = (xlen < ylen) ? xlen : ylen; /* getmin(xlen, ylen) */
    if (*Lnorm <= 19)
        *d0 = 0.168;
    else
        *d0 = (1.24 * pow((*Lnorm * 1.0 - 15), 1.0 / 3) - 1.8);
    *D0_MIN = *d0 + 0.8;
    *d0 = *D0_MIN;

    *d0_search = *d0;
    if (*d0_search > 8)
        *d0_search = 8;
    if (*d0_search < 4.5)
        *d0_search = 4.5;

    *score_d8 = 1.5 * pow(*Lnorm * 1.0, 0.3) + 3.5;
}

static void parameter_set4final(const double len, double *D0_MIN, double *Lnorm,
                                double *d0, double *d0_search)
{
    /* protein branch (mol_type <= 0); the RNA branch (parameter_set4final_C3prime) is not ported */
    *D0_MIN = 0.5;

    *Lnorm = len;
    if (*Lnorm <= 21)
        *d0 = 0.5;
    else
        *d0 = (1.24 * pow((*Lnorm * 1.0 - 15), 1.0 / 3) - 1.8);
    if (*d0 < *D0_MIN)
        *d0 = *D0_MIN;
    *d0_search = *d0;
    if (*d0_search > 8)
        *d0_search = 8;
    if (*d0_search < 4.5)
        *d0_search = 4.5;
}

/* ------------------------------------------------------------------ workspace */
typedef struct
{
    int cap;
    double *r1, *r2, *xt; /* (cap, 3) each */
    int *i_ali, *k_ali;   /* cap each */
    double *dbuf, *tbuf;  /* cap each: squared distances and TM terms of the fused evaluation */
    long long n_evals;    /* score evaluations (profiling) */
} ws_t;

static int ws_init(ws_t *ws, int n)
{
    int cap = n > 4 ? n : 4;
    memset(ws, 0, sizeof(*ws));
    ws->cap = cap;
    ws->r1 = (double *)malloc(sizeof(double) * 3 * (size_t)cap);
    ws->r2 = (double *)malloc(sizeof(double) * 3 * (size_t)cap);
    ws->xt = (double *)malloc(sizeof(double) * 3 * (size_t)cap);
    ws->i_ali = (int *)malloc(sizeof(int) * (size_t)cap);
    ws->k_ali = (int *)malloc(sizeof(int) * (size_t)cap);
    ws->dbuf = (double *)malloc(sizeof(double) * (size_t)cap);
    ws->tbuf = (double *)malloc(sizeof(double) * (size_t)cap);
    ws->n_evals = 0;
    if (!ws->r1 || !ws->r2 || !ws->xt || !ws->i_ali || !ws->k_ali || !ws->dbuf || !ws->tbuf)
        return 0;
    return 1;
}

static void ws_free(ws_t *ws)
{
    free(ws->r1);
    free(ws->r2);
    free(ws->xt);
    free(ws->i_ali);
    free(ws->k_ali);
    free(ws->dbuf);
    free(ws->tbuf);
    memset(ws, 0, sizeof(*ws));
}

/* ------------------------------------------------------------------ TMalign.h:13-57 and 59-104 */
/* standard == 0: score_fun8 (normalised by Lnorm); standard == 1: score_fun8_standard (by n_ali). */
static int score_fun8(const double *xa, const double *ya, int n_ali, double d, int *i_ali,
                      double *score1, int score_sum_method, double Lnorm,
                      double score_d8, double d0, int standard)
{
    double score_sum = 0, di;
    double d_tmp = d * d;
    double d02 = d0 * d0;
    double score_d8_cut = score_d8 * score_d8;

    int i, n_cut, inc = 0;

    while (1)
    {
        n_cut = 0;
        score_sum = 0;
        for (i = 0; i < n_ali; i++)
        {
            di = dist(xa + 3 * i, ya + 3 * i);
            if (di < d_tmp)
            {
                i_ali[n_cut] = i;
                n_cut++;
            }
            if (score_sum_method == 8)
            {
                if (di <= score_d8_cut)
                    score_sum += 1 / (1 + di / d02);
            }
            else
                score_sum += 1 / (1 + di / d02);
        }
        /* there are not enough feasible pairs, relieve the threshold */
        if (n_cut < 3 && n_ali > 3)
        {
            inc++;
            double dinc = (d + inc * 0.5);
            d_tmp = dinc * dinc;
        }
        else
            break;
    }

    if (standard)
        *score1 = score_sum / n_ali;
    else
        *score1 = score_sum / Lnorm;
    return n_cut;
}

/* ------------------------------------------------------------------ TMalign.h:106-262 and 264-427 */
/* xtm, ytm: the Lali aligned pairs (row-major).  Writes the best (t0, u0).  standard selects
 * TMscore8_search_standard (score_fun8_standard).  Returns score_max.  This is the literal port; the
 * default path is tmscore8_search_fast below, which returns bit-identical results. */
static double tmscore8_search_literal(const double *xtm, const double *ytm, int Lali,
                              double t0[3], double u0[3][3], int simplify_step,
                              int score_sum_method, double local_d0_search, double Lnorm,
                              double score_d8, double d0, int standard, ws_t *ws)
{
    int i, m;
    double score_max, score, rmsd;
    int *k_ali = ws->k_ali, ka, k;
    double t[3];
    double u[3][3];
    double d;
    double *r1 = ws->r1, *r2 = ws->r2, *xt = ws->xt;

    /* iterative parameters */
    int n_it = 20;          /* maximum number of iterations */
    int n_init_max = 6;     /* maximum number of different fragment length */
    int L_ini[6];           /* fragment lengths, Lali, Lali/2, Lali/4 ... 4 */
    int L_ini_min = 4;
    if (Lali < L_ini_min)
        L_ini_min = Lali;

    int n_init = 0, i_init;
    for (i = 0; i < n_init_max - 1; i++)
    {
        n_init++;
        L_ini[i] = (int)(Lali / pow(2.0, (double)i));
        if (L_ini[i] <= L_ini_min)
        {
            L_ini[i] = L_ini_min;
            break;
        }
    }
    if (i == n_init_max - 1)
    {
        n_init++;
        L_ini[i] = L_ini_min;
    }

    /* (t0, u0) are only written on improvement; give them a defined value */
    for (k = 0; k < 3; k++)
    {
        t0[k] = 0.0;
        u0[k][0] = u0[k][1] = u0[k][2] = 0.0;
        u0[k][k] = 1.0;
    }

    score_max = -1;
    /* find the maximum score starting from local structures superposition */
    int *i_ali = ws->i_ali, n_cut;
    int L_frag; /* fragment length */
    int iL_max; /* maximum starting position for the fragment */

    for (i_init = 0; i_init < n_init; i_init++)
    {
        L_frag = L_ini[i_init];
        iL_max = Lali - L_frag;

        i = 0;
        while (1)
        {
            /* extract the fragment starting from position i */
            ka = 0;
            for (k = 0; k < L_frag; k++)
            {
                int kk = k + i;
                r1[3 * k + 0] = xtm[3 * kk + 0];
                r1[3 * k + 1] = xtm[3 * kk + 1];
                r1[3 * k + 2] = xtm[3 * kk + 2];

                r2[3 * k + 0] = ytm[3 * kk + 0];
                r2[3 * k + 1] = ytm[3 * kk + 1];
                r2[3 * k + 2] = ytm[3 * kk + 2];

                k_ali[ka] = kk;
                ka++;
            }

            /* extract rotation matrix based on the fragment */
            kabsch(r1, r2, L_frag, 1, &rmsd, t, u);
            do_rotation(xtm, xt, Lali, t, u);

            /* get subsegment of this fragment */
            d = local_d0_search - 1;
            n_cut = score_fun8(xt, ytm, Lali, d, i_ali, &score,
                               score_sum_method, Lnorm, score_d8, d0, standard);
            ws->n_evals++;
            if (score > score_max)
            {
                score_max = score;

                /* save the rotation matrix */
                for (k = 0; k < 3; k++)
                {
                    t0[k] = t[k];
                    u0[k][0] = u[k][0];
                    u0[k][1] = u[k][1];
                    u0[k][2] = u[k][2];
                }
            }

            /* try to extend the alignment iteratively */
            d = local_d0_search + 1;
            for (int it = 0; it < n_it; it++)
            {
                ka = 0;
                for (k = 0; k < n_cut; k++)
                {
                    m = i_ali[k];
                    r1[3 * k + 0] = xtm[3 * m + 0];
                    r1[3 * k + 1] = xtm[3 * m + 1];
                    r1[3 * k + 2] = xtm[3 * m + 2];

                    r2[3 * k + 0] = ytm[3 * m + 0];
                    r2[3 * k + 1] = ytm[3 * m + 1];
                    r2[3 * k + 2] = ytm[3 * m + 2];

                    k_ali[ka] = m;
                    ka++;
                }
                /* extract rotation matrix based on the fragment */
                kabsch(r1, r2, n_cut, 1, &rmsd, t, u);
                do_rotation(xtm, xt, Lali, t, u);
                n_cut = score_fun8(xt, ytm, Lali, d, i_ali, &score,
                                   score_sum_method, Lnorm, score_d8, d0, standard);
                ws->n_evals++;
                if (score > score_max)
                {
                    score_max = score;

                    /* save the rotation matrix */
                    for (k = 0; k < 3; k++)
                    {
                        t0[k] = t[k];
                        u0[k][0] = u[k][0];
                        u0[k][1] = u[k][1];
                        u0[k][2] = u[k][2];
                    }
                }

                /* check if it converges */
                if (n_cut == ka)
                {
                    for (k = 0; k < n_cut; k++)
                    {
                        if (i_ali[k] != k_ali[k])
                            break;
                    }
                    if (k == n_cut)
                        break;
                }
            } /* for iteration */

            if (i < iL_max)
            {
                i = i + simplify_step; /* shift the fragment */
                if (i > iL_max)
                    i = iL_max; /* do this to use the last missed fragment */
            }
            else if (i >= iL_max)
                break;
        } /* while(1) */
        /* end of one fragment */
    } /* for(i_init */
    return score_max;
}

/* ------------------------------------------------------------------ exact fast path */
/* eval8: do_rotation + score_fun8 fused, with the SAME floating-point operations in the same order:
 *   - the squared distance of pair i is transform() then dist() exactly as above;
 *   - the TM sum is accumulated sequentially in index order (excluded pairs of score_sum_method 8 add
 *     +0.0, which leaves a non-negative sum unchanged bit for bit);
 *   - score_fun8's threshold-relaxation rounds recompute only the selection: the sum does not depend on
 *     the threshold, so recomputing it (as US-align does) gives the identical value.
 * Returns n_cut and fills i_ali / *score1 exactly as score_fun8 would. */
static int eval8(const double *xtm, const double *ytm, int n_ali, const double t[3], double u[3][3],
                 double d, int *i_ali, double *score1, int score_sum_method, double Lnorm,
                 double score_d8, double d0, int standard, double *dbuf, double *tbuf)
{
    double d_tmp = d * d;
    double d02 = d0 * d0;
    double score_d8_cut = score_d8 * score_d8;
    const double t0 = t[0], t1 = t[1], t2 = t[2];
    const double u00 = u[0][0], u01 = u[0][1], u02 = u[0][2];
    const double u10 = u[1][0], u11 = u[1][1], u12 = u[1][2];
    const double u20 = u[2][0], u21 = u[2][1], u22 = u[2][2];
    int i, n_cut, inc = 0;

    for (i = 0; i < n_ali; i++)
    {
        const double *x = xtm + 3 * i;
        const double *y = ytm + 3 * i;
        double xr0 = t0 + (u00 * x[0] + u01 * x[1] + u02 * x[2]);
        double xr1 = t1 + (u10 * x[0] + u11 * x[1] + u12 * x[2]);
        double xr2 = t2 + (u20 * x[0] + u21 * x[1] + u22 * x[2]);
        double d1 = xr0 - y[0];
        double d2 = xr1 - y[1];
        double d3 = xr2 - y[2];
        dbuf[i] = (d1 * d1 + d2 * d2 + d3 * d3);
    }
    if (score_sum_method == 8)
    {
        for (i = 0; i < n_ali; i++)
            tbuf[i] = (dbuf[i] <= score_d8_cut) ? 1 / (1 + dbuf[i] / d02) : 0.0;
    }
    else
    {
        for (i = 0; i < n_ali; i++)
            tbuf[i] = 1 / (1 + dbuf[i] / d02);
    }
    double score_sum = 0;
    for (i = 0; i < n_ali; i++)
        score_sum += tbuf[i];

    while (1)
    {
        n_cut = 0;
        for (i = 0; i < n_ali; i++)
        {
            /* branch-free compaction: same i_ali / n_cut as the if-version */
            i_ali[n_cut] = i;
            n_cut += (dbuf[i] < d_tmp);
        }
        if (n_cut < 3 && n_ali > 3)
        {
            inc++;
            double dinc = (d + inc * 0.5);
            d_tmp = dinc * dinc;
        }
        else
            break;
    }

    if (standard)
        *score1 = score_sum / n_ali;
    else
        *score1 = score_sum / Lnorm;
    return n_cut;
}

/* Memo of explored search states.  In TMscore8_search the continuation of an iteration is a deterministic
 * function of the selected pair list i_ali (Kabsch on those pairs, then the evaluation at
 * local_d0_search + 1) and of the iterations left.  If a state was already reached with at least as many
 * iterations left, everything that follows was already evaluated and compared against score_max (which
 * only grows, and is only replaced on a strict increase), so stopping changes neither score_max nor
 * (t0, u0).  States are keyed by two independent 64-bit hashes of (n_cut, i_ali); a false match needs a
 * simultaneous 128-bit collision.  Disable with flag E0_LITERAL to run the literal port. */
typedef struct
{
    uint64_t h1, h2;
    int budget; /* iterations left when reached; 0 = empty slot */
} memo_entry;

typedef struct
{
    memo_entry *tab;
    size_t cap, count;
} memo_t;

static uint64_t mix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void state_hash(const int *idx, int n, uint64_t *h1, uint64_t *h2)
{
    uint64_t a = 0xCBF29CE484222325ULL ^ (uint64_t)(uint32_t)n; /* FNV-1a over the indices */
    uint64_t b = mix64((uint64_t)(uint32_t)n + 0x632BE59BD9B4E019ULL);
    for (int k = 0; k < n; k++)
    {
        uint64_t v = (uint64_t)(uint32_t)idx[k];
        a ^= v;
        a *= 0x100000001B3ULL;
        b = mix64(b ^ (v + 0xD6E8FEB86659FD93ULL * (uint64_t)(k + 1)));
    }
    *h1 = mix64(a);
    *h2 = b;
}

static int memo_init(memo_t *m, size_t cap)
{
    size_t c = 64;
    while (c < cap)
        c <<= 1;
    m->tab = (memo_entry *)calloc(c, sizeof(memo_entry));
    m->cap = c;
    m->count = 0;
    return m->tab != NULL;
}

static void memo_free(memo_t *m)
{
    free(m->tab);
    m->tab = NULL;
    m->cap = m->count = 0;
}

static int memo_grow(memo_t *m)
{
    memo_t n2;
    if (!memo_init(&n2, m->cap * 2))
        return 0;
    for (size_t i = 0; i < m->cap; i++)
    {
        memo_entry *e = &m->tab[i];
        if (!e->budget)
            continue;
        size_t j = (size_t)(e->h1 & (n2.cap - 1));
        while (n2.tab[j].budget)
            j = (j + 1) & (n2.cap - 1);
        n2.tab[j] = *e;
        n2.count++;
    }
    free(m->tab);
    *m = n2;
    return 1;
}

/* Returns 1 if the state was seen with budget >= `budget` (skip); otherwise records it and returns 0.
 * On allocation failure the memo is switched off (returns 0 forever), which only costs time. */
static int memo_seen(memo_t *m, const int *idx, int n, int budget)
{
    uint64_t h1, h2;
    if (!m->tab)
        return 0;
    state_hash(idx, n, &h1, &h2);
    size_t j = (size_t)(h1 & (m->cap - 1));
    while (m->tab[j].budget)
    {
        if (m->tab[j].h1 == h1 && m->tab[j].h2 == h2)
        {
            if (m->tab[j].budget >= budget)
                return 1;
            m->tab[j].budget = budget;
            return 0;
        }
        j = (j + 1) & (m->cap - 1);
    }
    m->tab[j].h1 = h1;
    m->tab[j].h2 = h2;
    m->tab[j].budget = budget;
    m->count++;
    if (m->count * 2 > m->cap && !memo_grow(m))
        memo_free(m);
    return 0;
}

/* Same contract and results as tmscore8_search_literal. */
static double tmscore8_search_fast(const double *xtm, const double *ytm, int Lali,
                                   double t0[3], double u0[3][3], int simplify_step,
                                   int score_sum_method, double local_d0_search, double Lnorm,
                                   double score_d8, double d0, int standard, ws_t *ws)
{
    int i, m;
    double score_max, score, rmsd;
    int *k_ali = ws->k_ali, ka, k;
    double t[3];
    double u[3][3];
    double d;
    double *r1 = ws->r1, *r2 = ws->r2;
    memo_t memo;

    int n_it = 20;
    int n_init_max = 6;
    int L_ini[6];
    int L_ini_min = 4;
    if (Lali < L_ini_min)
        L_ini_min = Lali;

    int n_init = 0, i_init;
    for (i = 0; i < n_init_max - 1; i++)
    {
        n_init++;
        L_ini[i] = (int)(Lali / pow(2.0, (double)i));
        if (L_ini[i] <= L_ini_min)
        {
            L_ini[i] = L_ini_min;
            break;
        }
    }
    if (i == n_init_max - 1)
    {
        n_init++;
        L_ini[i] = L_ini_min;
    }

    for (k = 0; k < 3; k++)
    {
        t0[k] = 0.0;
        u0[k][0] = u0[k][1] = u0[k][2] = 0.0;
        u0[k][k] = 1.0;
    }
    if (!memo_init(&memo, (size_t)(8 * (Lali + 16))))
        memo.tab = NULL;

    score_max = -1;
    int *i_ali = ws->i_ali, n_cut;
    int L_frag;
    int iL_max;

    for (i_init = 0; i_init < n_init; i_init++)
    {
        L_frag = L_ini[i_init];
        iL_max = Lali - L_frag;

        i = 0;
        while (1)
        {
            ka = 0;
            for (k = 0; k < L_frag; k++)
            {
                int kk = k + i;
                r1[3 * k + 0] = xtm[3 * kk + 0];
                r1[3 * k + 1] = xtm[3 * kk + 1];
                r1[3 * k + 2] = xtm[3 * kk + 2];

                r2[3 * k + 0] = ytm[3 * kk + 0];
                r2[3 * k + 1] = ytm[3 * kk + 1];
                r2[3 * k + 2] = ytm[3 * kk + 2];

                k_ali[ka] = kk;
                ka++;
            }

            kabsch(r1, r2, L_frag, 1, &rmsd, t, u);

            d = local_d0_search - 1;
            n_cut = eval8(xtm, ytm, Lali, t, u, d, i_ali, &score, score_sum_method, Lnorm, score_d8, d0,
                          standard, ws->dbuf, ws->tbuf);
            ws->n_evals++;
            if (score > score_max)
            {
                score_max = score;
                for (k = 0; k < 3; k++)
                {
                    t0[k] = t[k];
                    u0[k][0] = u[k][0];
                    u0[k][1] = u[k][1];
                    u0[k][2] = u[k][2];
                }
            }

            d = local_d0_search + 1;
            /* state before iteration 0: i_ali with n_it iterations left */
            if (!memo_seen(&memo, i_ali, n_cut, n_it))
            {
                for (int it = 0; it < n_it; it++)
                {
                    ka = 0;
                    for (k = 0; k < n_cut; k++)
                    {
                        m = i_ali[k];
                        r1[3 * k + 0] = xtm[3 * m + 0];
                        r1[3 * k + 1] = xtm[3 * m + 1];
                        r1[3 * k + 2] = xtm[3 * m + 2];

                        r2[3 * k + 0] = ytm[3 * m + 0];
                        r2[3 * k + 1] = ytm[3 * m + 1];
                        r2[3 * k + 2] = ytm[3 * m + 2];

                        k_ali[ka] = m;
                        ka++;
                    }
                    kabsch(r1, r2, n_cut, 1, &rmsd, t, u);
                    n_cut = eval8(xtm, ytm, Lali, t, u, d, i_ali, &score, score_sum_method, Lnorm, score_d8,
                                  d0, standard, ws->dbuf, ws->tbuf);
                    ws->n_evals++;
                    if (score > score_max)
                    {
                        score_max = score;
                        for (k = 0; k < 3; k++)
                        {
                            t0[k] = t[k];
                            u0[k][0] = u[k][0];
                            u0[k][1] = u[k][1];
                            u0[k][2] = u[k][2];
                        }
                    }

                    if (n_cut == ka)
                    {
                        for (k = 0; k < n_cut; k++)
                        {
                            if (i_ali[k] != k_ali[k])
                                break;
                        }
                        if (k == n_cut)
                            break;
                    }
                    /* new state with n_it - it - 1 iterations left */
                    if (it + 1 < n_it && memo_seen(&memo, i_ali, n_cut, n_it - it - 1))
                        break;
                }
            }

            if (i < iL_max)
            {
                i = i + simplify_step;
                if (i > iL_max)
                    i = iL_max;
            }
            else if (i >= iL_max)
                break;
        }
    }
    memo_free(&memo);
    return score_max;
}

#define E0_LITERAL 1

static double tmscore8_search(const double *xtm, const double *ytm, int Lali,
                              double t0[3], double u0[3][3], int simplify_step,
                              int score_sum_method, double local_d0_search, double Lnorm,
                              double score_d8, double d0, int standard, ws_t *ws, int flags)
{
    if (flags & E0_LITERAL)
        return tmscore8_search_literal(xtm, ytm, Lali, t0, u0, simplify_step, score_sum_method,
                                       local_d0_search, Lnorm, score_d8, d0, standard, ws);
    return tmscore8_search_fast(xtm, ytm, Lali, t0, u0, simplify_step, score_sum_method,
                                local_d0_search, Lnorm, score_d8, d0, standard, ws);
}

static int all_finite(const double *a, int n3)
{
    for (int i = 0; i < n3; i++)
        if (!isfinite(a[i]))
            return 0;
    return 1;
}

/* ------------------------------------------------------------------ exported: low level */

/* US-align Kabsch on row-major (n, 3) arrays.  u_out: 9 doubles row-major, t_out: 3.  Returns 1 on
 * success, 0 when n < 1 (t = 0, u = I), -1 on non-finite input. */
int e0_kabsch(const double *x, const double *y, int n, int mode, double *rms, double *t_out, double *u_out)
{
    double t[3], u[3][3];
    if (!all_finite(x, 3 * n) || !all_finite(y, 3 * n))
        return -1;
    int ok = kabsch(x, y, n, mode, rms, t, u);
    for (int i = 0; i < 3; i++)
    {
        t_out[i] = t[i];
        for (int j = 0; j < 3; j++)
            u_out[3 * i + j] = u[i][j];
    }
    return ok;
}

/* TMscore8_search (standard = 0) or TMscore8_search_standard (standard = 1) on n fixed pairs.
 * Returns 0 on success, -1 on non-finite input, -2 on allocation failure. */
int e0_tmscore8_search(const double *x, const double *y, int n, int simplify_step, int score_sum_method,
                       double local_d0_search, double Lnorm, double score_d8, double d0, int standard,
                       int flags, double *score_out, double *t_out, double *u_out, long long *n_evals)
{
    ws_t ws;
    double t0[3], u0[3][3];
    if (!all_finite(x, 3 * n) || !all_finite(y, 3 * n))
        return -1;
    if (simplify_step < 1)
        simplify_step = 1;
    if (!ws_init(&ws, n))
    {
        ws_free(&ws);
        return -2;
    }
    *score_out = tmscore8_search(x, y, n, t0, u0, simplify_step, score_sum_method, local_d0_search, Lnorm,
                                 score_d8, d0, standard, &ws, flags);
    if (n_evals)
        *n_evals = ws.n_evals;
    for (int i = 0; i < 3; i++)
    {
        t_out[i] = t0[i];
        for (int j = 0; j < 3; j++)
            u_out[3 * i + j] = u0[i][j];
    }
    ws_free(&ws);
    return 0;
}

/* d0 / d0_search of parameter_set4final (protein) and the search parameters of parameter_set4search. */
void e0_params_final(double len, double *d0, double *d0_search)
{
    double D0_MIN, Lnorm;
    parameter_set4final(len, &D0_MIN, &Lnorm, d0, d0_search);
}

void e0_params_search(int xlen, int ylen, double *Lnorm, double *d0, double *d0_search, double *score_d8)
{
    double D0_MIN, dcu0;
    parameter_set4search(xlen, ylen, &D0_MIN, Lnorm, score_d8, d0, d0_search, &dcu0);
}

/* ------------------------------------------------------------------ exported: the common TM search */

/* Output record (mirrored by a ctypes.Structure in tm.py; keep the layout in sync). Index c of tm/u/t:
 * 0 = qTM US, 1 = tTM US, 2 = qTM all, 3 = tTM all. */
typedef struct
{
    double tm[4];
    double u[4][9];   /* rotation, row-major: x_target = u . x_query + t */
    double t[4][3];
    double rmsd[2];   /* 0: over the pairs kept by the d8 cut; 1: over all pairs */
    double detailed_score; /* score of the detailed search (score_fun8_standard, i.e. / n_pairs) */
    double d0_q, d0_t;               /* parameter_set4final d0 of L_q and L_t */
    double d0s_q, d0s_t;             /* their d0_search */
    double search_Lnorm, search_d0, search_d0_search, score_d8;  /* parameter_set4search(L_q, L_t) */
    long long n_evals;  /* score evaluations over all searches of the call (profiling) */
    int n_pairs;
    int n_within_d8;
    int status;
} e0_tm_out;

int e0_tm_out_size(void) { return (int)sizeof(e0_tm_out); }

/* x, y: (n, 3) row-major, the aligned pairs in US-align order; Lq = xlen (query length), Lt = ylen.
 * want: bit 0 = US convention, bit 1 = all-pairs convention.
 * detailed_step: simplify_step of the detailed search before the d8 cut (US-align: 1, or 40 with -fast).
 * final_step:    simplify_step of the per-normalisation searches (US-align: always 1).
 * flags: bit 0 (E0_LITERAL) runs the literal port of TMscore8_search instead of the exact fast path.
 * mask (optional, n bytes): 1 where the pair survives the d8 cut.
 * Returns 0 on success, -1 on non-finite input, -2 on allocation failure, -3 on bad lengths. */
int e0_tm_score(const double *x, const double *y, int n, int Lq, int Lt, int want,
                int detailed_step, int final_step, int flags, e0_tm_out *out, unsigned char *mask)
{
    ws_t ws;
    double D0_MIN, Lnorm, score_d8, d0, d0_search, dcu0;
    double t[3], u[3][3];
    double *xtm = NULL, *ytm = NULL;
    int i, k, c;

    memset(out, 0, sizeof(*out));
    for (c = 0; c < 4; c++)
    {
        out->tm[c] = 0.0;
        out->u[c][0] = out->u[c][4] = out->u[c][8] = 1.0;
    }
    out->n_pairs = n;
    if (n < 0 || Lq <= 0 || Lt <= 0)
    {
        out->status = -3;
        return -3;
    }
    if (!all_finite(x, 3 * n) || !all_finite(y, 3 * n))
    {
        out->status = -1;
        return -1;
    }
    if (detailed_step < 1)
        detailed_step = 1;
    if (final_step < 1)
        final_step = 1;
    if (!ws_init(&ws, n))
    {
        ws_free(&ws);
        out->status = -2;
        return -2;
    }
    xtm = (double *)calloc(3 * (size_t)(n > 0 ? n : 1), sizeof(double));
    ytm = (double *)calloc(3 * (size_t)(n > 0 ? n : 1), sizeof(double));
    if (!xtm || !ytm)
    {
        free(xtm);
        free(ytm);
        ws_free(&ws);
        out->status = -2;
        return -2;
    }

    /* TMalign.h:3439 parameter_set4search(xlen, ylen, ...); 3454 local_d0_search = d0_search */
    parameter_set4search(Lq, Lt, &D0_MIN, &Lnorm, &score_d8, &d0, &d0_search, &dcu0);
    out->search_Lnorm = Lnorm;
    out->search_d0 = d0;
    out->search_d0_search = d0_search;
    out->score_d8 = score_d8;
    {
        double dm, dl;
        parameter_set4final(Lq + 0.0, &dm, &dl, &out->d0_q, &out->d0s_q);
        parameter_set4final(Lt + 0.0, &dm, &dl, &out->d0_t, &out->d0s_t);
    }

    for (int conv = 0; conv < 2; conv++)
    {
        int n_ali8;
        if (!(want & (1 << conv)))
            continue;
        if (conv == 0)
        {
            /* TMalign.h:3844-3850: detailed_search_standard(..., simplify_step, 8, local_d0_search,
             * false, Lnorm, score_d8, d0) on all aligned pairs -> (t, u) */
            out->detailed_score = tmscore8_search(x, y, n, t, u, detailed_step, 8, d0_search, Lnorm,
                                                  score_d8, d0, 1, &ws, flags);
            /* TMalign.h:3852-3891: keep pairs with d <= score_d8 under (t, u), in order */
            do_rotation(x, ws.xt, n, t, u);
            k = 0;
            for (i = 0; i < n; i++)
            {
                double dd = sqrt(dist(ws.xt + 3 * i, y + 3 * i));
                int keep = (dd <= score_d8);
                if (mask)
                    mask[i] = (unsigned char)keep;
                if (keep)
                {
                    memcpy(xtm + 3 * k, x + 3 * i, 3 * sizeof(double));
                    memcpy(ytm + 3 * k, y + 3 * i, 3 * sizeof(double));
                    k++;
                }
            }
            n_ali8 = k;
            out->n_within_d8 = n_ali8;
            if (!(want & 2) || n_ali8 < n)
            {
                /* RMSD over the kept pairs (TMalign.h:3893, Kabsch mode 0 on the rotated pairs; the
                 * optimal RMSD does not depend on that prior rotation) */
                double rms;
                kabsch(xtm, ytm, n_ali8, 0, &rms, t, u);
                out->rmsd[0] = n_ali8 > 0 ? sqrt(rms / n_ali8) : 0.0;
            }
        }
        else
        {
            /* i_opt == 3 branch of TMalign.h:3867: every aligned pair is kept */
            memcpy(xtm, x, 3 * sizeof(double) * (size_t)n);
            memcpy(ytm, y, 3 * sizeof(double) * (size_t)n);
            n_ali8 = n;
            {
                double rms;
                kabsch(xtm, ytm, n_ali8, 0, &rms, t, u);
                out->rmsd[1] = n_ali8 > 0 ? sqrt(rms / n_ali8) : 0.0;
            }
            if ((want & 1) && out->n_within_d8 == n)
            {
                /* the d8 cut removed nothing: the US searches ran on the identical pair list, so the
                 * results are identical (deterministic); reuse them */
                out->tm[2] = out->tm[0];
                out->tm[3] = out->tm[1];
                memcpy(out->u[2], out->u[0], sizeof(out->u[0]));
                memcpy(out->u[3], out->u[1], sizeof(out->u[1]));
                memcpy(out->t[2], out->t[0], sizeof(out->t[0]));
                memcpy(out->t[3], out->t[1], sizeof(out->t[1]));
                continue;
            }
        }
        /* TMalign.h:3895-3920: one search per normalisation, score_sum_method 0, simplify_step 1 */
        {
            double D0m, Ln_t, d0_t, d0s_t, Ln_q, d0_q, d0s_q;
            double tt[3], ut[3][3], tq[3], uq[3][3];
            /* normalised by length of structure 2 (ylen = Lt): US-align TM1 = tTM */
            parameter_set4final(Lt + 0.0, &D0m, &Ln_t, &d0_t, &d0s_t);
            double TM1 = tmscore8_search(xtm, ytm, n_ali8, tt, ut, final_step, 0, d0s_t, Ln_t,
                                         score_d8, d0_t, 0, &ws, flags);
            double TM2;
            if (Lq == Lt)
            {
                /* identical parameters and pair list: identical search */
                TM2 = TM1;
                memcpy(tq, tt, sizeof(tt));
                memcpy(uq, ut, sizeof(ut));
            }
            else
            {
                /* normalised by length of structure 1 (xlen = Lq): US-align TM2 = qTM */
                parameter_set4final(Lq + 0.0, &D0m, &Ln_q, &d0_q, &d0s_q);
                TM2 = tmscore8_search(xtm, ytm, n_ali8, tq, uq, final_step, 0, d0s_q, Ln_q,
                                      score_d8, d0_q, 0, &ws, flags);
            }
            int cq = 2 * conv, ct = 2 * conv + 1;
            out->tm[cq] = TM2;
            out->tm[ct] = TM1;
            for (i = 0; i < 3; i++)
            {
                out->t[cq][i] = tq[i];
                out->t[ct][i] = tt[i];
                for (int j = 0; j < 3; j++)
                {
                    out->u[cq][3 * i + j] = uq[i][j];
                    out->u[ct][3 * i + j] = ut[i][j];
                }
            }
        }
    }
    /* when the d8 cut removed nothing, rmsd[0] (skipped above) equals rmsd[1] */
    if ((want & 1) && (want & 2) && out->n_within_d8 == n)
        out->rmsd[0] = out->rmsd[1];
    if (!(want & 1))
        out->n_within_d8 = -1;

    out->n_evals = ws.n_evals;
    free(xtm);
    free(ytm);
    ws_free(&ws);
    out->status = 0;
    return 0;
}
