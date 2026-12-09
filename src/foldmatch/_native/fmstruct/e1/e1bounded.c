/*
 * e1bounded.c -- E1 stage 8 (polish): the bounded TM scorer of PROTOCOL.md §4.5 (the scout's V4, SH §2.3) and
 * the bounded single searches that K0b-K4b use for every superposition (§4.4).  Loaded by e1/bounded.py (ctypes)
 * from code/e1/_build/<system>-<machine>/libe1bounded.so, built by code/build.sh with E0's strict flags
 * (-O2 -ffp-contract=off -fno-fast-math).  No threads, no globals, no randomness, no clock.
 *
 * Layout of this translation unit (the scout's own layout, harness_scout/kernel/e1_tm_scout.c):
 *   1. E0's tm_kernel.c, #included unchanged from code/e0 (a byte-identical, manifest-checked copy of E0's
 *      kernel, sha256 911c11451fef60e3...), so eval8, kabsch, the parameter functions and the workspace are
 *      E0's own;
 *   2. the scout's bounded-scorer block, VERBATIM (e1_tm_scout.c lines 1362-1619, sha256 ccca182bb403d95b...):
 *      e1_refine_from, e1_search_bounded, E1_MAX_STARTS, e1_tm_score_bounded (V4, US convention only);
 *   3. E1's additions (below the second banner): e1b_version, e1b_search (one seeded bounded search with given
 *      parameters: K1b's qTM refits and K2b-K4b's superpositions S_b), e1b_tm_score (V4's three US stages,
 *      statement for statement as e1_tm_score_bounded, plus the "all" convention: the same two final searches run
 *      on every pair, seeded like V4's finals from the detailed transform and the given seeds; when the d8 cut
 *      removed nothing the US finals are reused, as e0_tm_score does).
 * Transforms follow E0: x_target = u . x_query + t, u row-major.
 */
#include "../e0/tm_kernel.c"

/* ======================================================================================================
 * The scout's bounded scorer, verbatim (assembly-e1 workflow, stage scout-harness, 2026-11-01;
 * dev/harness_scout/kernel/e1_tm_scout.c lines 1362-1619).
 * ====================================================================================================== */

/* One start of TMscore8_search's inner loop (TMalign.h:174-247): evaluate under (ts, us) selecting pairs with
 * d < local_d0_search - 1 (relaxed by 0.5 A while fewer than 3), then up to n_it rounds of Kabsch on the
 * selection + evaluation with re-selection at local_d0_search + 1, stopping when the selection repeats.
 * (score_max, t0, u0) are updated on a strict improvement, as for a fragment start in TMscore8_search. */
static void e1_refine_from(const double *xtm, const double *ytm, int Lali, const double ts[3], double us[3][3],
                           int n_it, double *score_max, double t0[3], double u0[3][3], int score_sum_method,
                           double local_d0_search, double Lnorm, double score_d8, double d0, int standard,
                           ws_t *ws)
{
    double t[3], u[3][3], score, rmsd, d;
    int *i_ali = ws->i_ali, *k_ali = ws->k_ali, n_cut, ka, k, m;
    double *r1 = ws->r1, *r2 = ws->r2;
    for (k = 0; k < 3; k++)
    {
        t[k] = ts[k];
        u[k][0] = us[k][0];
        u[k][1] = us[k][1];
        u[k][2] = us[k][2];
    }
    d = local_d0_search - 1;
    n_cut = eval8(xtm, ytm, Lali, t, u, d, i_ali, &score, score_sum_method, Lnorm, score_d8, d0, standard,
                  ws->dbuf, ws->tbuf);
    ws->n_evals++;
    if (score > *score_max)
    {
        *score_max = score;
        for (k = 0; k < 3; k++)
        {
            t0[k] = t[k];
            u0[k][0] = u[k][0];
            u0[k][1] = u[k][1];
            u0[k][2] = u[k][2];
        }
    }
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
        kabsch(r1, r2, n_cut, 1, &rmsd, t, u);
        n_cut = eval8(xtm, ytm, Lali, t, u, d, i_ali, &score, score_sum_method, Lnorm, score_d8, d0, standard,
                      ws->dbuf, ws->tbuf);
        ws->n_evals++;
        if (score > *score_max)
        {
            *score_max = score;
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
                if (i_ali[k] != k_ali[k])
                    break;
            if (k == n_cut)
                break;
        }
    }
}

/* Best of: the fragment scan of TMscore8_search with simplify_step frag_step (0 = no scan), then
 * e1_refine_from every start (st: n_starts x 3, su: n_starts x 9 row-major). */
static double e1_search_bounded(const double *xtm, const double *ytm, int Lali, const double *st, const double *su,
                                int n_starts, int n_it, int frag_step, double t0[3], double u0[3][3],
                                int score_sum_method, double local_d0_search, double Lnorm, double score_d8,
                                double d0, int standard, ws_t *ws)
{
    double score_max = -1;
    int k;
    for (k = 0; k < 3; k++)
    {
        t0[k] = 0.0;
        u0[k][0] = u0[k][1] = u0[k][2] = 0.0;
        u0[k][k] = 1.0;
    }
    if (frag_step > 0)
        score_max = tmscore8_search_fast(xtm, ytm, Lali, t0, u0, frag_step, score_sum_method, local_d0_search,
                                         Lnorm, score_d8, d0, standard, ws);
    for (int s = 0; s < n_starts; s++)
    {
        double ts[3], us[3][3];
        for (k = 0; k < 3; k++)
        {
            ts[k] = st[3 * s + k];
            us[k][0] = su[9 * s + 3 * k + 0];
            us[k][1] = su[9 * s + 3 * k + 1];
            us[k][2] = su[9 * s + 3 * k + 2];
        }
        e1_refine_from(xtm, ytm, Lali, ts, us, n_it, &score_max, t0, u0, score_sum_method, local_d0_search, Lnorm,
                       score_d8, d0, standard, ws);
    }
    return score_max;
}

#define E1_MAX_STARTS 16

/* US convention, bounded.  x, y: (n, 3) in US-align order; start_u (n_starts x 9), start_t (n_starts x 3): seed
 * transforms in e0's convention (x_target = u . x_query + t), e.g. the mapper's.  Kabsch on all pairs is added as
 * a start.  Steps (cf. e0_tm_score, TMalign.h:3839-3920):
 *   1. detailed: e1_search_bounded(score_sum_method 8, standard, search parameters of min(Lq, Lt), frag_step_d);
 *   2. keep pairs with d <= score_d8 under it;
 *   3. tTM: e1_search_bounded(method 0, d0/d0_search of Lt, Lnorm Lt, frag_step_f) from {detailed transform,
 *      seeds}; qTM likewise with Lq (reused when Lq == Lt).
 * out: tm[0] qTM, tm[1] tTM, u/t[0..1], n_within_d8, n_evals, score_d8 etc.  Returns 0, or < 0 on error. */
int e1_tm_score_bounded(const double *x, const double *y, int n, int Lq, int Lt, const double *start_u,
                        const double *start_t, int n_starts, int n_it, int frag_step_d, int frag_step_f,
                        e0_tm_out *out, unsigned char *mask)
{
    ws_t ws;
    double D0_MIN, Lnorm, score_d8, d0, d0_search, dcu0, rms;
    double t[3], u[3][3];
    double st[3 * E1_MAX_STARTS], su[9 * E1_MAX_STARTS];
    double *xtm = NULL, *ytm = NULL;
    int i, k, ns = 0;

    memset(out, 0, sizeof(*out));
    for (int c = 0; c < 4; c++)
        out->u[c][0] = out->u[c][4] = out->u[c][8] = 1.0;
    out->n_pairs = n;
    if (n < 0 || Lq <= 0 || Lt <= 0 || n_starts < 0 || n_starts > E1_MAX_STARTS - 2)
        return -3;
    if (!all_finite(x, 3 * n) || !all_finite(y, 3 * n))
        return -1;
    if (n == 0)
        return 0;
    if (!ws_init(&ws, n))
    {
        ws_free(&ws);
        return -2;
    }
    xtm = (double *)calloc(3 * (size_t)n, sizeof(double));
    ytm = (double *)calloc(3 * (size_t)n, sizeof(double));
    if (!xtm || !ytm)
    {
        free(xtm);
        free(ytm);
        ws_free(&ws);
        return -2;
    }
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
    /* starts of the detailed search: the given seeds, then Kabsch on all pairs */
    for (int s = 0; s < n_starts; s++)
    {
        memcpy(st + 3 * ns, start_t + 3 * s, 3 * sizeof(double));
        memcpy(su + 9 * ns, start_u + 9 * s, 9 * sizeof(double));
        ns++;
    }
    kabsch(x, y, n, 1, &rms, t, u);
    for (k = 0; k < 3; k++)
    {
        st[3 * ns + k] = t[k];
        su[9 * ns + 3 * k + 0] = u[k][0];
        su[9 * ns + 3 * k + 1] = u[k][1];
        su[9 * ns + 3 * k + 2] = u[k][2];
    }
    ns++;
    /* 1. detailed search (score_fun8_standard: / n) */
    out->detailed_score = e1_search_bounded(x, y, n, st, su, ns, n_it, frag_step_d, t, u, 8, d0_search, Lnorm,
                                            score_d8, d0, 1, &ws);
    /* 2. d8 cut */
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
    int n8 = k;
    out->n_within_d8 = n8;
    /* 3. finals, seeded from the detailed transform and the given seeds */
    {
        double st2[3 * E1_MAX_STARTS], su2[9 * E1_MAX_STARTS];
        int ns2 = 0;
        for (k = 0; k < 3; k++)
        {
            st2[k] = t[k];
            su2[3 * k + 0] = u[k][0];
            su2[3 * k + 1] = u[k][1];
            su2[3 * k + 2] = u[k][2];
        }
        ns2 = 1;
        for (int s = 0; s < n_starts; s++)
        {
            memcpy(st2 + 3 * ns2, start_t + 3 * s, 3 * sizeof(double));
            memcpy(su2 + 9 * ns2, start_u + 9 * s, 9 * sizeof(double));
            ns2++;
        }
        double D0m, Ln_t, d0_t, d0s_t, Ln_q, d0_q, d0s_q;
        double tt[3], ut[3][3], tq[3], uq[3][3];
        parameter_set4final(Lt + 0.0, &D0m, &Ln_t, &d0_t, &d0s_t);
        double TM1 = (n8 > 0) ? e1_search_bounded(xtm, ytm, n8, st2, su2, ns2, n_it, frag_step_f, tt, ut, 0, d0s_t,
                                                  Ln_t, score_d8, d0_t, 0, &ws) : 0.0;
        double TM2;
        if (Lq == Lt)
        {
            TM2 = TM1;
            memcpy(tq, tt, sizeof(tt));
            memcpy(uq, ut, sizeof(ut));
        }
        else
        {
            parameter_set4final(Lq + 0.0, &D0m, &Ln_q, &d0_q, &d0s_q);
            TM2 = (n8 > 0) ? e1_search_bounded(xtm, ytm, n8, st2, su2, ns2, n_it, frag_step_f, tq, uq, 0, d0s_q, Ln_q,
                                               score_d8, d0_q, 0, &ws) : 0.0;
        }
        out->tm[0] = TM2;
        out->tm[1] = TM1;
        for (i = 0; i < 3; i++)
        {
            out->t[0][i] = tq[i];
            out->t[1][i] = tt[i];
            for (int j = 0; j < 3; j++)
            {
                out->u[0][3 * i + j] = uq[i][j];
                out->u[1][3 * i + j] = ut[i][j];
            }
        }
    }
    out->n_evals = ws.n_evals;
    free(xtm);
    free(ytm);
    ws_free(&ws);
    out->status = 0;
    return 0;
}

/* ======================================================================================================
 * E1 additions (stage 8, polish, 2026-11-05).
 * ====================================================================================================== */

#define E1B_VERSION 1

int e1b_version(void) { return E1B_VERSION; }

int e1b_out_size(void) { return (int)sizeof(e0_tm_out); }

/* One bounded search on n fixed pairs: the starts (n_starts given seeds, then Kabsch on all pairs when
 * add_kabsch), each refined by TMscore8_search's inner loop for at most n_it rounds (e1_search_bounded, no
 * fragment scan); the first strict maximum is kept.  start_u (n_starts x 9), start_t (n_starts x 3).
 * Returns 0; -1 non-finite input; -2 allocation failure; -3 bad arguments (n < 1 or no start). */
int e1b_search(const double *x, const double *y, int n, const double *start_u, const double *start_t,
               int n_starts, int add_kabsch, int n_it, int score_sum_method, double local_d0_search,
               double Lnorm, double score_d8, double d0, int standard, double *score_out, double *t_out,
               double *u_out, long long *n_evals)
{
    ws_t ws;
    double t[3], u[3][3], rms;
    double st[3 * E1_MAX_STARTS], su[9 * E1_MAX_STARTS];
    int ns = 0;
    if (n < 1 || n_starts < 0 || n_starts > E1_MAX_STARTS - 1 || (n_starts == 0 && !add_kabsch) || n_it < 0)
        return -3;
    if (!all_finite(x, 3 * n) || !all_finite(y, 3 * n))
        return -1;
    if (n_starts > 0 && (!all_finite(start_u, 9 * n_starts) || !all_finite(start_t, 3 * n_starts)))
        return -1;
    if (!ws_init(&ws, n))
    {
        ws_free(&ws);
        return -2;
    }
    for (int s = 0; s < n_starts; s++)
    {
        memcpy(st + 3 * ns, start_t + 3 * s, 3 * sizeof(double));
        memcpy(su + 9 * ns, start_u + 9 * s, 9 * sizeof(double));
        ns++;
    }
    if (add_kabsch)
    {
        kabsch(x, y, n, 1, &rms, t, u);
        for (int k = 0; k < 3; k++)
        {
            st[3 * ns + k] = t[k];
            su[9 * ns + 3 * k + 0] = u[k][0];
            su[9 * ns + 3 * k + 1] = u[k][1];
            su[9 * ns + 3 * k + 2] = u[k][2];
        }
        ns++;
    }
    *score_out = e1_search_bounded(x, y, n, st, su, ns, n_it, 0, t, u, score_sum_method, local_d0_search, Lnorm,
                                   score_d8, d0, standard, &ws);
    for (int i = 0; i < 3; i++)
    {
        t_out[i] = t[i];
        for (int j = 0; j < 3; j++)
            u_out[3 * i + j] = u[i][j];
    }
    if (n_evals)
        *n_evals = ws.n_evals;
    ws_free(&ws);
    return 0;
}

/* V4 (e1_tm_score_bounded) plus the "all" convention.  want: bit 0 = US (always computed), bit 1 = all.
 * out: tm[0] qTM US, tm[1] tTM US, tm[2] qTM all, tm[3] tTM all; u/t per slot as e0_tm_out; rmsd unused (0);
 * detailed_score, d0_q/d0_t/d0s_q/d0s_t, search_*, score_d8, n_evals, n_pairs, n_within_d8 as V4.  mask (n
 * bytes, optional): 1 where the pair survives the d8 cut.  The US part repeats e1_tm_score_bounded statement for
 * statement (same starts, same order, same parameters), so its outputs are bit-identical to V4's.
 * Returns 0; -1 non-finite; -2 allocation; -3 bad arguments. */
int e1b_tm_score(const double *x, const double *y, int n, int Lq, int Lt, const double *start_u,
                 const double *start_t, int n_starts, int n_it, int frag_step_d, int frag_step_f, int want,
                 e0_tm_out *out, unsigned char *mask)
{
    ws_t ws;
    double D0_MIN, Lnorm, score_d8, d0, d0_search, dcu0, rms;
    double t[3], u[3][3];
    double st[3 * E1_MAX_STARTS], su[9 * E1_MAX_STARTS];
    double *xtm = NULL, *ytm = NULL;
    int i, k, ns = 0;

    memset(out, 0, sizeof(*out));
    for (int c = 0; c < 4; c++)
        out->u[c][0] = out->u[c][4] = out->u[c][8] = 1.0;
    out->n_pairs = n;
    if (n < 0 || Lq <= 0 || Lt <= 0 || n_starts < 0 || n_starts > E1_MAX_STARTS - 2)
        return -3;
    if (!all_finite(x, 3 * n) || !all_finite(y, 3 * n))
        return -1;
    if (n_starts > 0 && (!all_finite(start_u, 9 * n_starts) || !all_finite(start_t, 3 * n_starts)))
        return -1;
    if (n == 0)
        return 0;
    if (!ws_init(&ws, n))
    {
        ws_free(&ws);
        return -2;
    }
    xtm = (double *)calloc(3 * (size_t)n, sizeof(double));
    ytm = (double *)calloc(3 * (size_t)n, sizeof(double));
    if (!xtm || !ytm)
    {
        free(xtm);
        free(ytm);
        ws_free(&ws);
        return -2;
    }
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
    /* starts of the detailed search: the given seeds, then Kabsch on all pairs (V4) */
    for (int s = 0; s < n_starts; s++)
    {
        memcpy(st + 3 * ns, start_t + 3 * s, 3 * sizeof(double));
        memcpy(su + 9 * ns, start_u + 9 * s, 9 * sizeof(double));
        ns++;
    }
    kabsch(x, y, n, 1, &rms, t, u);
    for (k = 0; k < 3; k++)
    {
        st[3 * ns + k] = t[k];
        su[9 * ns + 3 * k + 0] = u[k][0];
        su[9 * ns + 3 * k + 1] = u[k][1];
        su[9 * ns + 3 * k + 2] = u[k][2];
    }
    ns++;
    /* 1. detailed search (score_fun8_standard: / n) */
    out->detailed_score = e1_search_bounded(x, y, n, st, su, ns, n_it, frag_step_d, t, u, 8, d0_search, Lnorm,
                                            score_d8, d0, 1, &ws);
    /* 2. d8 cut */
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
    int n8 = k;
    out->n_within_d8 = n8;
    /* 3. finals, seeded from the detailed transform and the given seeds (V4); then the "all" convention */
    {
        double st2[3 * E1_MAX_STARTS], su2[9 * E1_MAX_STARTS];
        int ns2 = 0;
        for (k = 0; k < 3; k++)
        {
            st2[k] = t[k];
            su2[3 * k + 0] = u[k][0];
            su2[3 * k + 1] = u[k][1];
            su2[3 * k + 2] = u[k][2];
        }
        ns2 = 1;
        for (int s = 0; s < n_starts; s++)
        {
            memcpy(st2 + 3 * ns2, start_t + 3 * s, 3 * sizeof(double));
            memcpy(su2 + 9 * ns2, start_u + 9 * s, 9 * sizeof(double));
            ns2++;
        }
        double D0m, Ln_t, d0_t, d0s_t, Ln_q, d0_q, d0s_q;
        double tt[3], ut[3][3], tq[3], uq[3][3];
        parameter_set4final(Lt + 0.0, &D0m, &Ln_t, &d0_t, &d0s_t);
        double TM1 = (n8 > 0) ? e1_search_bounded(xtm, ytm, n8, st2, su2, ns2, n_it, frag_step_f, tt, ut, 0, d0s_t,
                                                  Ln_t, score_d8, d0_t, 0, &ws) : 0.0;
        double TM2;
        if (Lq == Lt)
        {
            TM2 = TM1;
            memcpy(tq, tt, sizeof(tt));
            memcpy(uq, ut, sizeof(ut));
        }
        else
        {
            parameter_set4final(Lq + 0.0, &D0m, &Ln_q, &d0_q, &d0s_q);
            TM2 = (n8 > 0) ? e1_search_bounded(xtm, ytm, n8, st2, su2, ns2, n_it, frag_step_f, tq, uq, 0, d0s_q, Ln_q,
                                               score_d8, d0_q, 0, &ws) : 0.0;
        }
        out->tm[0] = TM2;
        out->tm[1] = TM1;
        for (i = 0; i < 3; i++)
        {
            out->t[0][i] = tq[i];
            out->t[1][i] = tt[i];
            for (int j = 0; j < 3; j++)
            {
                out->u[0][3 * i + j] = uq[i][j];
                out->u[1][3 * i + j] = ut[i][j];
            }
        }
        if (want & 2)
        {
            double TM3, TM4, ta[3], ua[3][3], tb[3], ub[3][3];
            if (n8 == n)
            {
                /* nothing was cut: the same searches on the same pairs (e0_tm_score reuses them too) */
                TM3 = TM1;
                TM4 = TM2;
                memcpy(ta, tt, sizeof(tt));
                memcpy(ua, ut, sizeof(ut));
                memcpy(tb, tq, sizeof(tq));
                memcpy(ub, uq, sizeof(uq));
            }
            else
            {
                TM3 = e1_search_bounded(x, y, n, st2, su2, ns2, n_it, frag_step_f, ta, ua, 0, d0s_t, Ln_t, score_d8,
                                        d0_t, 0, &ws);
                if (Lq == Lt)
                {
                    TM4 = TM3;
                    memcpy(tb, ta, sizeof(ta));
                    memcpy(ub, ua, sizeof(ua));
                }
                else
                    TM4 = e1_search_bounded(x, y, n, st2, su2, ns2, n_it, frag_step_f, tb, ub, 0, d0s_q, Ln_q,
                                            score_d8, d0_q, 0, &ws);
            }
            out->tm[2] = TM4;
            out->tm[3] = TM3;
            for (i = 0; i < 3; i++)
            {
                out->t[2][i] = tb[i];
                out->t[3][i] = ta[i];
                for (int j = 0; j < 3; j++)
                {
                    out->u[2][3 * i + j] = ub[i][j];
                    out->u[3][3 * i + j] = ua[i][j];
                }
            }
        }
    }
    out->n_evals = ws.n_evals;
    free(xtm);
    free(ytm);
    ws_free(&ws);
    out->status = 0;
    return 0;
}
