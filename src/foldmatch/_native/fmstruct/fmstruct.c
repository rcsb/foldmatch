/* fmstruct.c -- FoldMatch's own unit of the structural kernel library (_fmstruct).
 *
 * assembly.c is FoldMatch's own too (the assembly path's whole pair); the other units are the research kernels, copied
 * byte for byte (VENDORED.md). This one identifies the build:
 *   fmstruct_abi()            the ABI of the library as foldmatch.structural.native declares it (bumped on any change
 *                             of an exported signature, of a kernel version or of the unit list)
 *   fmstruct_source_sha256()  the sha256 of every source file (foldmatch._native.fmstruct_source_sha256), injected by
 *                             the build as FMSTRUCT_SOURCE_SHA256; the loader refuses a library built from other source
 *   fmstruct_compiler()       the compiler that built it
 *   fmstruct_tm_out_size()    sizeof of this unit's copy of e0_tm_out (the loader checks it against e1b_out_size())
 * and holds the chain path's per-pair loop after the code alignment (fmstruct_chain_pairs, below), which calls the
 * bounded unit's e1b_tm_score exactly as foldmatch.structural.tmscore.tm_score_bounded calls it.
 */
#ifndef FMSTRUCT_SOURCE_SHA256
#error "FMSTRUCT_SOURCE_SHA256 must be defined by the build (python -m foldmatch._native.build)"
#endif

#include <limits.h>
#include <stdint.h>
#include <string.h>

#define FMSTRUCT_ABI 3

int fmstruct_abi(void) { return FMSTRUCT_ABI; }

const char *fmstruct_source_sha256(void) { return FMSTRUCT_SOURCE_SHA256; }

const char *fmstruct_compiler(void)
{
#if defined(__clang__)
    return "clang " __clang_version__;
#elif defined(__GNUC__)
    return "gcc " __VERSION__;
#else
    return "unknown";
#endif
}

/* e0_tm_out of e0/tm_kernel.c, member for member (an untagged struct with the same members is the same type across
 * translation units, C99 6.2.7); foldmatch.structural.native checks fmstruct_tm_out_size() == e1b_out_size(). */
typedef struct
{
    double tm[4];
    double u[4][9];
    double t[4][3];
    double rmsd[2];
    double detailed_score;
    double d0_q, d0_t;
    double d0s_q, d0s_t;
    double search_Lnorm, search_d0, search_d0_search, score_d8;
    long long n_evals;
    int n_pairs;
    int n_within_d8;
    int status;
} e0_tm_out;

int fmstruct_tm_out_size(void) { return (int)sizeof(e0_tm_out); }

/* e1/e1bounded.c (the bounded unit of this library) */
int e1b_tm_score(const double *x, const double *y, int n, int Lq, int Lt, const double *start_u,
                 const double *start_t, int n_starts, int n_it, int frag_step_d, int frag_step_f, int want,
                 e0_tm_out *out, unsigned char *mask);

/* Per-pair codes of fmstruct_chain_pairs (status[k]); any other nonzero code is e1b_tm_score's own status. */
#define FMSTRUCT_CHAIN_UNSCORED 1   /* todo[k] == 0: left to the caller */
#define FMSTRUCT_CHAIN_BAD_PATH -101 /* path_off[k], path_off[k + 1] not 0 <= a <= b <= path_len */
#define FMSTRUCT_CHAIN_BAD_ROW -102  /* a matched step's row outside its side's rows */
#define FMSTRUCT_CHAIN_BAD_CA -103   /* n >= min_pairs and a CA index outside its side's CAs */
#define FMSTRUCT_CHAIN_TOO_BIG -104  /* more pairs than the workspace, or a count beyond int */

/* The chain path's per-pair work after one fmsw_align chunk (foldmatch.structural.chain), for its K pairs.
 *
 * Pair k's path is path[path_off[k] .. path_off[k + 1]) (int32 (query row, target row) steps, negative = gap). Its
 * steps with both rows >= 0, in path order, are mapped to CA indices through the sides' row_ca; those with both CA
 * indices >= 0 are the n aligned pairs (chain._pairs). n < min_pairs: qtm = ttm = 0. Otherwise the pairs' CA
 * coordinates are gathered into x / y and scored by e1b_tm_score with tm_score_bounded's arguments: no seeds,
 * n_it refinements, fragment steps 0, want, L_q / L_t the two sides' CA counts; qtm / ttm = out.tm[0] / out.tm[1].
 *
 * q_*: the query side (row_ca int64 [q_rows], ca float64 [q_nca, 3]). tab: int64 [K, 4], target k's
 * (row_ca address, rows, ca address, CA count), the same layouts. todo[k] == 0: pair k is not looked at
 * (status FMSTRUCT_CHAIN_UNSCORED). x, y: float64 [cap, 3] and mask uint8 [cap] workspace (cap >= every todo
 * pair's path length). Out, per pair: qtm, ttm, n_aligned, status (0 = scored; otherwise the pair's outputs are
 * not set and the caller scores it its own way: a row or CA index the numpy indexing of chain._pairs would refuse,
 * or an e1b_tm_score status, e.g. -1 for non-finite coordinates).
 *
 * No allocation of its own (e1b_tm_score allocates per call, as it does for tm_score_bounded), no globals: as
 * thread-safe as e1b_tm_score. Returns 0; -3 bad arguments. */
int fmstruct_chain_pairs(const int32_t *path, int64_t path_len, const int64_t *path_off, int64_t K,
                         const unsigned char *todo, const int64_t *q_row_ca, int64_t q_rows, const double *q_ca,
                         int64_t q_nca, const int64_t *tab, int64_t min_pairs, int n_it, int want, double *x,
                         double *y, unsigned char *mask, int64_t cap, double *qtm, double *ttm, int64_t *n_aligned,
                         int32_t *status)
{
    const double start_u[9] = {0}, start_t[3] = {0}; /* tm_score_bounded's empty seed arrays */
    e0_tm_out out;

    if (K < 0 || path_len < 0 || cap < 0 || q_rows < 0 || q_nca < 0 || min_pairs < 1)
        return -3;
    for (int64_t k = 0; k < K; k++)
    {
        qtm[k] = ttm[k] = 0.0;
        n_aligned[k] = 0;
        status[k] = FMSTRUCT_CHAIN_UNSCORED;
        if (!todo[k])
            continue;
        const int64_t a = path_off[k], b = path_off[k + 1];
        if (a < 0 || b < a || b > path_len)
        {
            status[k] = FMSTRUCT_CHAIN_BAD_PATH;
            continue;
        }
        const int64_t *t_row_ca = (const int64_t *)(uintptr_t)tab[4 * k];
        const int64_t t_rows = tab[4 * k + 1];
        const double *t_ca = (const double *)(uintptr_t)tab[4 * k + 2];
        const int64_t t_nca = tab[4 * k + 3];
        int64_t n = 0;
        int bad_row = 0, bad_ca = 0;
        for (int64_t s = a; s < b; s++)
        {
            const int64_t i = path[2 * s], j = path[2 * s + 1];
            if (i < 0 || j < 0)
                continue;
            if (i >= q_rows || j >= t_rows)
            {
                bad_row = 1;
                break;
            }
            const int64_t qi = q_row_ca[i], ti = t_row_ca[j];
            if (qi < 0 || ti < 0)
                continue;
            if (qi >= q_nca || ti >= t_nca)
                bad_ca = 1;
            else if (n < cap)
            {
                memcpy(x + 3 * n, q_ca + 3 * qi, 3 * sizeof(double));
                memcpy(y + 3 * n, t_ca + 3 * ti, 3 * sizeof(double));
            }
            n++;
        }
        if (bad_row)
        {
            status[k] = FMSTRUCT_CHAIN_BAD_ROW;
            continue;
        }
        if (n < min_pairs)
        {
            n_aligned[k] = n;
            status[k] = 0;
            continue;
        }
        if (bad_ca)
        {
            status[k] = FMSTRUCT_CHAIN_BAD_CA;
            continue;
        }
        if (n > cap || n > INT_MAX || q_nca > INT_MAX || t_nca > INT_MAX)
        {
            status[k] = FMSTRUCT_CHAIN_TOO_BIG;
            continue;
        }
        int rc = e1b_tm_score(x, y, (int)n, (int)q_nca, (int)t_nca, start_u, start_t, 0, n_it, 0, 0, want, &out,
                              mask);
        if (rc != 0)
        {
            status[k] = rc;
            continue;
        }
        qtm[k] = out.tm[0];
        ttm[k] = out.tm[1];
        n_aligned[k] = n;
        status[k] = 0;
    }
    return 0;
}
