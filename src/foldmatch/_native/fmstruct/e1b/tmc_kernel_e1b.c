/* E1b's TMc kernel: the shorter-chain TM-score of a FIXED residue-pair list, US convention (protocol §4.3, §2.1
 * item 5, U6). Compiled together with E1b's byte copy of E0's tm_kernel.c (vendor/e0/, VENDORED.md), with E0's strict
 * flags (build_e1b.sh), so every arithmetic step is E0's / US-align's own port.
 *
 *   e1b_tmc_short(x, y, n, Lq, Lt, detailed_step, final_step, flags, &tm, &n_d8)
 *     The conv-0 ("US") branch of e0_tm_score (tm_kernel.c:1181-1352) restricted to the shorter chain:
 *       1. parameter_set4search(Lq, Lt)                                   (tm_kernel.c:1238)
 *       2. the detailed tmscore8_search(detailed_step, score_sum 8, standard) on all n pairs (:1254-1255)
 *       3. the d8 cut: keep the pairs with d <= score_d8 under that superposition, in order (:1257-1273)
 *       4. ONE final tmscore8_search(final_step, score_sum 0) on the kept pairs with parameter_set4final(Ls),
 *          Ls = Lq when Lq <= Lt (e0's TM2 = qTM; when Lq == Lt e0 copies TM1, the same search), else Lt
 *          (e0's TM1 = tTM) (:1293-1312).
 *     e0_tm_score runs both final searches; chain_tm_short keeps only the shorter chain's value. Each search allocates
 *     its own memo (tm_kernel.c:950, 1063) and the ws_t buffers are scratch, so skipping the other search leaves the
 *     kept value bit-identical (checked by tests/test_tmc_e1b.py against chain_tm_short and E0's tm_score).
 *     When fewer than 3 pairs survive the d8 cut the final search is skipped and tm = 0: chain_tm_short and the f
 *     rule (E3 bench values.py fast_us) both replace that case's value by 0 (analysis_core.MIN_PAIRS = 3).
 *     variant b1: detailed_step = final_step = 1 (US-align's steps); variant f: 40 / 40 (an approximation).
 *     Returns 0, -1 (non-finite input), -2 (allocation), -3 (bad lengths, n < 0).
 *
 *   e1b_tmc_batch(X, Y, off, k, Lq, Lt, detailed_step, final_step, flags, tm, n_d8, rc)
 *     e1b_tmc_short on k pair lists: pair p's coordinates are X[off[p]:off[p+1]], Y[...] (rows of 3 doubles).
 *     Removes the per-call ctypes overhead. Returns the number of pairs whose rc != 0.
 */
#include "vendor/e0/tm_kernel.c"

#define E1B_TMC_VERSION 1

int e1b_tmc_version(void) { return E1B_TMC_VERSION; }

int e1b_tmc_short(const double *x, const double *y, int n, int Lq, int Lt, int detailed_step, int final_step,
                  int flags, double *tm_out, int *n_d8_out)
{
    ws_t ws;
    double D0_MIN, Lnorm, score_d8, d0, d0_search, dcu0;
    double t[3], u[3][3];
    double *xtm = NULL, *ytm = NULL;
    int i, k;

    *tm_out = 0.0;
    *n_d8_out = 0;
    if (n < 0 || Lq <= 0 || Lt <= 0)
        return -3;
    if (!all_finite(x, 3 * n) || !all_finite(y, 3 * n))
        return -1;
    if (detailed_step < 1)
        detailed_step = 1;
    if (final_step < 1)
        final_step = 1;
    if (!ws_init(&ws, n))
    {
        ws_free(&ws);
        return -2;
    }
    xtm = (double *)calloc(3 * (size_t)(n > 0 ? n : 1), sizeof(double));
    ytm = (double *)calloc(3 * (size_t)(n > 0 ? n : 1), sizeof(double));
    if (!xtm || !ytm)
    {
        free(xtm);
        free(ytm);
        ws_free(&ws);
        return -2;
    }

    /* e0_tm_score :1238 */
    parameter_set4search(Lq, Lt, &D0_MIN, &Lnorm, &score_d8, &d0, &d0_search, &dcu0);
    /* e0_tm_score :1254-1255 (conv 0) */
    (void)tmscore8_search(x, y, n, t, u, detailed_step, 8, d0_search, Lnorm, score_d8, d0, 1, &ws, flags);
    /* e0_tm_score :1257-1273 */
    do_rotation(x, ws.xt, n, t, u);
    k = 0;
    for (i = 0; i < n; i++)
    {
        double dd = sqrt(dist(ws.xt + 3 * i, y + 3 * i));
        if (dd <= score_d8)
        {
            memcpy(xtm + 3 * k, x + 3 * i, 3 * sizeof(double));
            memcpy(ytm + 3 * k, y + 3 * i, 3 * sizeof(double));
            k++;
        }
    }
    *n_d8_out = k;
    if (k >= 3)
    {
        /* e0_tm_score :1293-1312, only the shorter chain's normalisation */
        double D0m, Ln_s, d0_s, d0s_s, ts[3], us[3][3];
        int Ls = (Lq <= Lt) ? Lq : Lt;
        parameter_set4final(Ls + 0.0, &D0m, &Ln_s, &d0_s, &d0s_s);
        *tm_out = tmscore8_search(xtm, ytm, k, ts, us, final_step, 0, d0s_s, Ln_s, score_d8, d0_s, 0, &ws, flags);
    }
    free(xtm);
    free(ytm);
    ws_free(&ws);
    return 0;
}

int e1b_tmc_batch(const double *X, const double *Y, const long long *off, int k, const int *Lq, const int *Lt,
                  int detailed_step, int final_step, int flags, double *tm, int *n_d8, int *rc)
{
    int p, bad = 0;
    for (p = 0; p < k; p++)
    {
        long long a = off[p], b = off[p + 1];
        rc[p] = e1b_tmc_short(X + 3 * a, Y + 3 * a, (int)(b - a), Lq[p], Lt[p], detailed_step, final_step, flags,
                              &tm[p], &n_d8[p]);
        if (rc[p] != 0)
            bad++;
    }
    return bad;
}
