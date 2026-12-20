/* assembly.c -- FoldMatch's own unit: the assembly path's whole pair in one call (fmstruct_assembly_score).
 *
 * It is the C twin of the Python stages of foldmatch.structural (stepone, cells, mapper, polish), which stay the
 * reference: same steps, same order, same kernels called with the same arguments, so the same bits. Change both or
 * neither; tests/test_structure_assembly_kernel.py compares them bit for bit. The constants carry their Python names.
 *
 * Any number of threads may score against one query: it is read only, and each call owns its memory. There are no
 * globals. Nothing here writes messages: every code but OK, EMPTY, TIMEOUT and CANCELLED leaves the pair to the Python
 * stages, whose result or exception is then the pair's.
 *
 * Smith-Waterman lives in another library, one per instruction set (fmsw). Python hands over its functions.
 */
#define _POSIX_C_SOURCE 200809L

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ================================================================================================================ *
 * the kernels called
 * ================================================================================================================ */
/* e0_tm_out of e0/tm_kernel.c, member for member (as in fmstruct.c) */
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

/* d1x_ctx of d1x/d1x_kernel.c, member for member */
typedef struct
{
    int64_t nq, nt, K;
    const double *qcen, *qrmax, *tcen;
    double trmax, near_extra, d0, d8sq;
    const int64_t *pi, *pj, *off, *istart;
    const double *X, *Y;
} d1x_ctx;

void e0_params_final(double len, double *d0, double *d0_search);
void e0_params_search(int xlen, int ylen, double *Lnorm, double *d0, double *d0_search, double *score_d8);
int e1b_search(const double *x, const double *y, int n, const double *su, const double *st, int n_starts, int kabsch,
               int n_it, int sum_method, double d0_search, double Lnorm, double score_d8, double d0, int standard,
               double *score, double *t, double *u, long long *n_evals);
int e1b_tm_score(const double *x, const double *y, int n, int Lq, int Lt, const double *start_u,
                 const double *start_t, int n_starts, int n_it, int frag_step_d, int frag_step_f, int want,
                 e0_tm_out *out, unsigned char *mask);
int e1b_tmc_short(const double *x, const double *y, int n, int Lq, int Lt, int step_d, int step_f, int flags,
                  double *tm, int *n_d8);
int e1p_chain_bounds(const double *x, int n, const int *off, double *cen, double *rad);
int e1p_se_units(const double *x, int nx, const double *y, int ny, int K, const int *units, const double *qcen,
                 const double *qrad, int nq, const double *tcen, const double *trad, int nt, const double *t,
                 const double *u, double d02, double gap_open, double d8, double d0u, int prune, double margin,
                 int *off, int cap, int *oq, int *ot, double *credit, unsigned char *pruned, long long *cells);
int d1s_kabsch(const double *X, const double *Y, int n, double *R, double *t);
int d1s_tm_superpose(const double *X, const double *Y, int n, double d0, double d8sq, const double *R0,
                     const double *t0, int frag, int n_iter, int max_starts, double *s, double *R, double *t,
                     long long *ops);
int64_t d1x_extend(const d1x_ctx *c, const double *R, const double *t, double dk2, int64_t min_claim,
                   double min_mean, double *cs, int64_t *ck, int64_t *kidx, int64_t *koff, double *scratch,
                   uint8_t *flag, int64_t *evals);
double d1x_prescore(const d1x_ctx *c, const double *R, const double *t, double s0, const int64_t *nb, int64_t nnb,
                    double *scratch, uint8_t *flag, int64_t *evals);

/* fmsw.h: the functions of the library of this CPU, in the order Python passes them */
typedef struct
{
    int (*sim_fill)(const float *tab, int n, const uint8_t *codes, int64_t rows, const int64_t *starts,
                    const int32_t *m, int K, float *sim, const int64_t *pair_off, int32_t *ows, size_t ows_len);
    int (*align)(const float *sim, int n, const int64_t *pair_off, const int32_t *m, int K, float offset, float go,
                 float ge, int traceback, float *scores, int32_t *ends, int32_t *path, size_t path_cap,
                 int64_t *path_off, float *ws, size_t ws_len, uint8_t *flags, size_t flags_len);
    size_t (*ws_floats)(int n, int64_t mmax);
    size_t (*flag_bytes)(int n, int64_t mmax);
    size_t (*sim_fill_ints)(int64_t mmax);
} sw_api;

/* ================================================================================================================ *
 * constants (Python names)
 * ================================================================================================================ */
/* stepone */
#define CONSISTENT 0
#define PARALOG 1
#define ORPHAN 2
#define PARTNERED 3
#define TAU 0.35
#define TOL 1.0
#define LMIN 30
#define TMC_MIN_PAIRS 3
#define TMC_STEPS 40 /* tmscore */
/* mapper */
#define ORBIT_TOL 3.0
#define ORBIT_MIN_COMMON 10
#define A_MAX 8
#define ANCHOR_MIN_PAIRS 3
#define S_MAX 4096
#define SEED_ITER 6
#define SEED_STARTS 6
#define K_NB 6
#define NEAR_EXTRA 4.0
#define S_FULL 3
#define TIE_TOL 1e-9
#define EARLY 0.97
#define MIN_MEAN 0.2
#define D_KEEP 8.0
#define MIN_CLAIM 10
#define COMPLETE_MIN 0.0
#define COMPLETE_D_KEEP 1e9
#define REFINE_ITER 10
#define REFINE_STARTS 12
#define FINAL_STARTS 6
/* polish */
#define MIN_PAIRS_S 3
#define STOP_SLACK 1e-12
#define PRUNE_MARGIN 1e-6
#define SE_GAP_OPEN 0.0
#define N_IT 20
#define MIN_CHAIN_CA 3
#define MIN_PAIRS_SCORE 3 /* tmscore */

/* what a call returns (foldmatch.structural.assembly_kernel); a vendored kernel's own failure is SUPERPOSE .. BOUNDS */
enum
{
    OK = 0,
    EMPTY = 1,
    TIMEOUT = 2,
    CANCELLED = 3,
    NO_TABLE = 4, /* the pair needs a query chain whose encodings fmsw refused */
    NO_MEMORY = -1,
    BAD_CHAIN = -2, /* row_ca does not number the residues with a CA, or a coordinate is not finite */
    BAD_PATH = -3,  /* an alignment path leaves its chains or does not ascend */
    TOO_BIG = -4,   /* more residues or residue pairs than the kernels' int */
    NO_SUPERPOSITION = -5,
    BAD_START = -6, /* a mapped chain pair that step 1 does not admit */
    SW_FILL = -7,
    SW_ALIGN = -8,
    TMC = -9,
    SUPERPOSE = -10,
    SEARCH = -11,
    SE_UNITS = -12,
    TM_SCORE = -13,
    BOUNDS = -14
};

enum { PAIR_START, STEP_1, CORRESPONDENCES, MAPPER, POLISH, FINAL_SCORE };
enum { N_IDENT, N_UND, N_GATED, N_SW_TIERS, N_TMC, N_RELATED_EP, N_SW_CORR, N_SW_SKIPPED, N_COUNTS };
enum { T_STEP1, T_CORR, T_MAP, T_REFINE, T_SCORE, T_TOTAL, T_CPU, N_TIMES };

/* the two states of a query chain without a table */
#define TABLE_NO_HIT 0  /* under 2 rows, or every row equal: aligns with nothing */
#define TABLE_REFUSED 1 /* fmsw refused its encodings: a pair that needs it is Python's */

/* ================================================================================================================ *
 * memory: blocks freed together; NEW(T, n) is at least one element, and NULL only when memory runs out
 * ================================================================================================================ */
typedef struct block
{
    struct block *next;
    size_t cap, used;
} block;

typedef struct
{
    block *head;
    int failed;
} arena;

#define ALIGN 64
#define BLOCK ((size_t)1 << 18)

static void *take(arena *A, size_t count, size_t size)
{
    if (count == 0)
        count = 1;
    if (count > (SIZE_MAX / 2) / size)
    {
        A->failed = 1;
        return NULL;
    }
    size_t bytes = (count * size + ALIGN - 1) & ~(size_t)(ALIGN - 1);
    block *b = A->head;
    if (!b || bytes > b->cap - b->used)
    {
        size_t cap = bytes > BLOCK ? bytes : BLOCK;
        void *p;
        if (posix_memalign(&p, ALIGN, ALIGN + cap))
        {
            A->failed = 1;
            return NULL;
        }
        b = p;
        b->next = A->head;
        b->cap = cap;
        b->used = 0;
        A->head = b;
    }
    void *r = (char *)b + ALIGN + b->used;
    b->used += bytes;
    return r;
}

static void drop(arena *A)
{
    while (A->head)
    {
        block *b = A->head;
        A->head = b->next;
        free(b);
    }
}

#define NEW(T, n) ((T *)take(A, (size_t)(n), sizeof(T)))
#define CHECK_MEMORY() \
    do \
    { \
        if (A->failed) \
            return NO_MEMORY; \
    } while (0)
#define TRY(call) \
    do \
    { \
        int rc_ = (call); \
        if (rc_ != OK) \
            return rc_; \
    } while (0)

/* ================================================================================================================ *
 * one assembly (mapper.MapperSide and the fields of assembly.AssemblyRecord the stages read)
 * ================================================================================================================ */
typedef struct
{
    int n, n_ent;                    /* kept chains (with a CA), entities */
    int64_t L;                       /* CAs */
    const int64_t *off;              /* [n + 1] first CA of each chain */
    const int64_t *rows;             /* [n] residues, CA or not */
    const double *ca;                /* [L, 3] */
    const int32_t *number;           /* [L] residue numbers */
    const int32_t *const *row_ca;    /* [n] row -> CA index, -1 for none */
    const uint8_t *const *codes;     /* [n] target: [rows, 8] */
    const float *const *table;       /* [n] query: fmsw table, NULL with no_table[i] set */
    const uint8_t *no_table;         /* [n] query: TABLE_NO_HIT, TABLE_REFUSED */
    const double *vec;               /* [n, dim] normalised, NULL without the gate */
    const int32_t *seq, *entity;     /* [n] ids: identical sequences, copies of a molecule */
    const int32_t *ent_seq, *ent_of, *rep; /* entities by sequence: id, each chain's, the longest chain */
    const double *cen, *rad;         /* [n, 3], [n] centroid and radius */
    double rmax;
    const int32_t *orbit;            /* [n] ids in order of first appearance */
    const int64_t *near;             /* [n, K_NB] query: nearest chains */
    const int32_t *n_near;           /* [n] */
} side;

static int64_t len(const side *s, int i) { return s->off[i + 1] - s->off[i]; }
static const double *chain_ca(const side *s, int i) { return s->ca + 3 * s->off[i]; }

static void put(double *to, int64_t k, const double *from, int64_t r)
{
    memcpy(to + 3 * k, from + 3 * r, 3 * sizeof(double));
}

/* assembly.AssemblyRecord: entities in order of first appearance, each with its longest chain (the first one) */
static int entities(arena *A, side *s)
{
    int32_t *ent_seq = NEW(int32_t, s->n), *ent_of = NEW(int32_t, s->n), *rep = NEW(int32_t, s->n);
    CHECK_MEMORY();
    s->n_ent = 0;
    for (int i = 0; i < s->n; i++)
    {
        int e = 0;
        while (e < s->n_ent && ent_seq[e] != s->seq[i])
            e++;
        if (e == s->n_ent)
        {
            ent_seq[e] = s->seq[i];
            rep[e] = i;
            s->n_ent++;
        }
        else if (len(s, i) > len(s, rep[e]))
            rep[e] = i;
        ent_of[i] = e;
    }
    s->ent_seq = ent_seq;
    s->ent_of = ent_of;
    s->rep = rep;
    return OK;
}

/* A chain's residue numbers in ascending order, each with its residue; a repeated number keeps its last residue. */
typedef struct
{
    int32_t v, k;
} number;

typedef struct
{
    number *p; /* NULL: not made yet */
    int n, unique;
} numbers;

static int by_number(const void *a, const void *b)
{
    const number *x = a, *y = b;
    if (x->v != y->v)
        return x->v < y->v ? -1 : 1;
    return (x->k > y->k) - (x->k < y->k);
}

static int numbers_of(arena *A, const side *s, int i, numbers *o)
{
    if (o->p)
        return OK;
    const int n = (int)len(s, i);
    const int32_t *v = s->number + s->off[i];
    number *p = NEW(number, n);
    CHECK_MEMORY();
    int ascending = 1, m = 0;
    for (int k = 0; k < n; k++)
    {
        p[k].v = v[k];
        p[k].k = k;
        if (k && v[k] <= v[k - 1])
            ascending = 0;
    }
    if (ascending)
        m = n;
    else
    {
        qsort(p, (size_t)n, sizeof *p, by_number);
        for (int k = 0; k < n; k++)
        {
            if (m && p[m - 1].v == p[k].v)
                m--;
            p[m++] = p[k];
        }
    }
    o->p = p;
    o->n = m;
    o->unique = m == n;
    return OK;
}

/* The residues of two chains with the same number, in the order of the numbers. qi, ti may be NULL (count only). */
static int common(const numbers *q, const numbers *t, int32_t *qi, int32_t *ti)
{
    int n = 0;
    for (int a = 0, b = 0; a < q->n && b < t->n;)
    {
        if (q->p[a].v < t->p[b].v)
            a++;
        else if (q->p[a].v > t->p[b].v)
            b++;
        else
        {
            if (qi)
            {
                qi[n] = q->p[a].k;
                ti[n] = t->p[b].k;
            }
            n++;
            a++;
            b++;
        }
    }
    return n;
}

/* mapper._detect_orbits. Two things differ from it and only feed yes / no decisions: the superposition is d1s_kabsch's
 * instead of numpy's SVD, and the centroids within ORBIT_TOL are found by a scan instead of a k-d tree. */
static int root(int32_t *parent, int i)
{
    while (parent[i] != i)
    {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

static void move(const double *R, const double *t, const double *x, double *o)
{
    for (int m = 0; m < 3; m++)
        o[m] = R[3 * m] * x[0] + R[3 * m + 1] * x[1] + R[3 * m + 2] * x[2] + t[m];
}

static double dist2(const double *a, const double *b)
{
    const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return x * x + y * y + z * z;
}

/* Whether chain i moved by (R, t) lies on chain d: three of their common residues within ORBIT_TOL + 1 */
static int same_place(const side *s, int i, int d, const double *R, const double *t, const int32_t *qi,
                      const int32_t *ti, int n)
{
    const int marker[3] = {0, n / 2, n - 1};
    for (int k = 0; k < 3; k++)
    {
        double p[3];
        move(R, t, chain_ca(s, i) + 3 * (int64_t)qi[marker[k]], p);
        if (!(sqrt(dist2(p, chain_ca(s, d) + 3 * (int64_t)ti[marker[k]])) < ORBIT_TOL + 1))
            return 0;
    }
    return 1;
}

static int orbits(arena *A, side *s)
{
    const int n = s->n;
    int64_t longest = 0;
    for (int i = 0; i < n; i++)
        if (len(s, i) > longest)
            longest = len(s, i);
    int32_t *parent = NEW(int32_t, n), *image = NEW(int32_t, n), *orbit = NEW(int32_t, n), *id = NEW(int32_t, n);
    int32_t *qi = NEW(int32_t, longest), *ti = NEW(int32_t, longest);
    uint8_t *taken = NEW(uint8_t, n);
    double *X = NEW(double, 3 * longest), *Y = NEW(double, 3 * longest);
    numbers *num = NEW(numbers, n);
    CHECK_MEMORY();
    for (int i = 0; i < n; i++)
    {
        parent[i] = i;
        num[i].p = NULL;
    }
    for (int i0 = 0; i0 < n; i0++)
    {
        int first = 1; /* the entity's first copy */
        for (int k = 0; k < i0 && first; k++)
            first = s->entity[k] != s->entity[i0];
        for (int k = i0 + 1; k < n && first; k++)
        {
            if (s->entity[k] != s->entity[i0] || root(parent, k) == root(parent, i0))
                continue;
            TRY(numbers_of(A, s, i0, num + i0));
            TRY(numbers_of(A, s, k, num + k));
            int m = common(num + i0, num + k, qi, ti);
            if (m < ORBIT_MIN_COMMON)
                continue;
            for (int r = 0; r < m; r++)
            {
                put(X, r, chain_ca(s, i0), qi[r]);
                put(Y, r, chain_ca(s, k), ti[r]);
            }
            double R[9], t[3];
            if (d1s_kabsch(X, Y, m, R, t))
                return SUPERPOSE;
            int maps = 1; /* every chain onto another chain of its entity */
            memset(taken, 0, (size_t)n);
            for (int i = 0; i < n && maps; i++)
            {
                double p[3];
                int to = -1;
                move(R, t, s->cen + 3 * i, p);
                for (int d = 0; d < n && to < 0; d++)
                {
                    if (s->entity[d] != s->entity[i] || dist2(p, s->cen + 3 * d) > ORBIT_TOL * ORBIT_TOL)
                        continue;
                    TRY(numbers_of(A, s, i, num + i));
                    TRY(numbers_of(A, s, d, num + d));
                    m = common(num + i, num + d, qi, ti);
                    if (m >= 3 && same_place(s, i, d, R, t, qi, ti, m))
                        to = d;
                }
                maps = to >= 0 && !taken[to];
                if (maps)
                {
                    image[i] = to;
                    taken[to] = 1;
                }
            }
            for (int i = 0; i < n && maps; i++)
                parent[root(parent, i)] = root(parent, image[i]);
        }
    }
    int n_id = 0;
    for (int i = 0; i < n; i++)
    {
        const int r = root(parent, i);
        int k = 0;
        while (k < n_id && id[k] != r)
            k++;
        if (k == n_id)
            id[n_id++] = r;
        orbit[i] = k;
    }
    s->orbit = orbit;
    return OK;
}

/* Columns of the int64 table that describes an assembly, one row per chain. Addresses: CODES uint8 [rows, 8] (0 for a
 * query), ROW_CA and RES_ID int32 [rows], CA float64 [n_ca, 3], VECTOR float64 [dim] as the aggregator gave it.
 * SEQUENCE and ENTITY: ids, equal where entity_seq_id and entity are (query and targets number sequences together). */
enum { CODES, ROW_CA, ROWS, CA, N_CA, RES_ID, VECTOR, SEQUENCE, ENTITY, COLUMNS };

static const void *at(const int64_t *chain, int column) { return (const void *)(uintptr_t)chain[column]; }

/* The assembly of the table's chains with a CA. Without orbit (0: the query's come from Python) none are sought. */
static int assemble(arena *A, side *s, const int64_t *tab, int n_tab, int dim, int find_orbits)
{
    const int64_t **from = NEW(const int64_t *, n_tab);
    int64_t *off = NEW(int64_t, n_tab + 1), *rows = NEW(int64_t, n_tab);
    int32_t *seq = NEW(int32_t, n_tab), *entity = NEW(int32_t, n_tab);
    const int32_t **row_ca = NEW(const int32_t *, n_tab);
    const uint8_t **codes = NEW(const uint8_t *, n_tab);
    int *int_off = NEW(int, n_tab + 1);
    CHECK_MEMORY();
    memset(s, 0, sizeof *s);
    int n = 0;
    off[0] = 0;
    int_off[0] = 0;
    for (int c = 0; c < n_tab; c++)
    {
        const int64_t *T = tab + COLUMNS * c;
        if (!T[N_CA])
        {
            const int32_t *none = at(T, ROW_CA);
            for (int64_t r = 0; r < T[ROWS]; r++)
                if (none[r] != -1)
                    return BAD_CHAIN;
            continue;
        }
        if (T[N_CA] > INT_MAX / 3 - off[n] || T[ROWS] > INT_MAX)
            return TOO_BIG;
        from[n] = T;
        rows[n] = T[ROWS];
        row_ca[n] = at(T, ROW_CA);
        codes[n] = at(T, CODES);
        seq[n] = (int32_t)T[SEQUENCE];
        entity[n] = (int32_t)T[ENTITY];
        off[n + 1] = off[n] + T[N_CA];
        int_off[n + 1] = (int)off[n + 1];
        n++;
    }
    const int64_t L = off[n];
    double *ca = NEW(double, 3 * L), *cen = NEW(double, 3 * n), *rad = NEW(double, n);
    double *vec = dim ? NEW(double, (size_t)n * dim) : NULL;
    int32_t *num = NEW(int32_t, L);
    CHECK_MEMORY();
    for (int c = 0; c < n; c++)
    {
        const int32_t *res_id = at(from[c], RES_ID);
        const double *x = at(from[c], CA);
        const int64_t n_ca = from[c][N_CA];
        int64_t k = 0;
        for (int64_t r = 0; r < rows[c]; r++)
        {
            if (row_ca[c][r] == -1)
                continue;
            if (row_ca[c][r] != k || k == n_ca)
                return BAD_CHAIN;
            num[off[c] + k++] = res_id[r];
        }
        if (k != n_ca)
            return BAD_CHAIN;
        for (int64_t k3 = 0; k3 < 3 * n_ca; k3++)
        {
            if (!isfinite(x[k3]))
                return BAD_CHAIN;
            ca[3 * off[c] + k3] = x[k3];
        }
        if (vec)
        {
            const double *v = at(from[c], VECTOR);
            double norm = 0.0;
            for (int d = 0; d < dim; d++)
                norm += v[d] * v[d];
            norm = sqrt(norm);
            for (int d = 0; d < dim; d++)
                vec[(size_t)c * dim + d] = v[d] / norm;
        }
    }
    if (e1p_chain_bounds(ca, n, int_off, cen, rad))
        return BOUNDS;
    s->n = n;
    s->L = L;
    s->off = off;
    s->rows = rows;
    s->ca = ca;
    s->number = num;
    s->row_ca = row_ca;
    s->codes = codes;
    s->vec = vec;
    s->seq = seq;
    s->entity = entity;
    s->cen = cen;
    s->rad = rad;
    for (int c = 0; c < n; c++)
        if (rad[c] > s->rmax)
            s->rmax = rad[c];
    TRY(entities(A, s));
    return find_orbits ? orbits(A, s) : OK;
}

/* ================================================================================================================ *
 * the query and one pair's run
 * ================================================================================================================ */
typedef struct
{
    arena A;
    side s;
    sw_api sw;
    int dim;                 /* of the chain vectors; 0 without the gate */
    double kappa, d0;        /* the gate; mapper.d0_of(L) */
    int64_t max_cells;       /* swkern's largest pair */
    float s14[3], corr[3];   /* offset, gap_open, gap_extend of the two settings */
} query;

/* What a call reports; foldmatch.structural.assembly_kernel.PairOut, member for member */
typedef struct
{
    double qtm, ttm;
    double R[9], t[3];      /* the superposition of max(qtm, ttm), with has_transform */
    double times[N_TIMES];  /* assembly.StageTimes, seconds */
    int64_t counts[N_COUNTS];
    int64_t L, n;           /* the target's CAs and kept chains */
    int64_t n_aligned, n_chain_pairs;
    int64_t n_input;        /* chain pairs given to the mapper (the empty reason) */
    int64_t skipped_rows;   /* rows of the query chain of the first pair too large for fmsw */
    int64_t n_where;        /* chain pairs in where */
    int32_t stage, has_transform;
} pair_out;

/* Where a call writes lists, all of the caller's: where int32 [chains of both sides multiplied, 2]; and for an
 * alignment (all NULL for a score) residues int64 [min(L), 2] and within_d8 uint8 [min(L)], the final score's pairs as
 * CA indices of the assemblies, and mapping int64 [min(n), 3], the chain pairs with their number of residue pairs */
typedef struct
{
    int32_t *where;
    int64_t *residues, *mapping;
    uint8_t *within_d8;
} pair_lists;

typedef struct
{
    arena A;
    const query *query;
    const side *q, *t;
    double start, end;             /* seconds; end: the time limit */
    const volatile int32_t *cancel;
    pair_out *out;
    const pair_lists *lists;
    void *sw_mem[5];               /* sw's buffers, kept for the pair */
    size_t sw_cap[5];
} run;

static double seconds(clockid_t clock)
{
    struct timespec t;
    clock_gettime(clock, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* outcome.Where: the stage, and the chain pairs it is working on */
static void enter(run *r, int stage)
{
    r->out->stage = stage;
    r->out->n_where = 0;
}

static void where_add(run *r, int i, int j)
{
    int32_t *w = r->lists->where + 2 * r->out->n_where++;
    w[0] = i;
    w[1] = j;
}

static void where_one(run *r, int i, int j)
{
    r->out->n_where = 0;
    where_add(r, i, j);
}

/* outcome.Deadline.check, before each kernel call */
static int check(const run *r)
{
    if (*r->cancel)
        return CANCELLED;
    return seconds(CLOCK_MONOTONIC) >= r->end ? TIMEOUT : OK;
}

static double lap(double *from)
{
    const double now = seconds(CLOCK_MONOTONIC), s = now - *from;
    *from = now;
    return s;
}

/* ================================================================================================================ *
 * Smith-Waterman of one chain pair (stepone.sw_many)
 * ================================================================================================================ */
/* Aligned residue pairs: CA indices within the two chains */
typedef struct
{
    const int32_t *q, *t;
    int n;
} hits;

static void *sw_buffer(run *r, int k, size_t bytes)
{
    if (bytes > r->sw_cap[k])
    {
        free(r->sw_mem[k]);
        r->sw_mem[k] = NULL;
        r->sw_cap[k] = 0;
        if (posix_memalign(&r->sw_mem[k], ALIGN, bytes))
        {
            r->sw_mem[k] = NULL;
            r->A.failed = 1;
            return NULL;
        }
        r->sw_cap[k] = bytes;
    }
    return r->sw_mem[k];
}

/* No hit, or a pair too large for fmsw (counted): h->n = 0. */
static int sw(run *r, int i, int j, const float *setting, hits *h)
{
    arena *A = &r->A;
    const sw_api *api = &r->query->sw;
    const int64_t n = r->q->rows[i], m = r->t->rows[j], zero = 0;
    h->q = h->t = NULL;
    h->n = 0;
    where_one(r, i, j);
    TRY(check(r));
    if (!r->q->table[i])
        return r->q->no_table[i] == TABLE_NO_HIT ? OK : NO_TABLE;
    if (n * m > r->query->max_cells)
    {
        if (!r->out->counts[N_SW_SKIPPED]++)
            r->out->skipped_rows = n;
        return OK;
    }
    const size_t n_ws = api->ws_floats((int)n, m), n_flags = api->flag_bytes((int)n, m);
    const size_t n_ints = api->sim_fill_ints(m);
    float *sim = sw_buffer(r, 0, (size_t)(n * m) * sizeof(float));
    float *ws = sw_buffer(r, 1, n_ws * sizeof(float));
    uint8_t *flags = sw_buffer(r, 2, n_flags);
    int32_t *ints = sw_buffer(r, 3, n_ints * sizeof(int32_t));
    int32_t *path = sw_buffer(r, 4, 2 * (size_t)(n + m) * sizeof(int32_t));
    CHECK_MEMORY();
    const int32_t m32 = (int32_t)m;
    int32_t ends[2];
    int64_t path_off[2];
    float score;
    if (api->sim_fill(r->q->table[i], (int)n, r->t->codes[j], m, &zero, &m32, 1, sim, &zero, ints, n_ints))
        return SW_FILL;
    if (api->align(sim, (int)n, &zero, &m32, 1, setting[0], setting[1], setting[2], 1, &score, ends, path,
                   (size_t)(n + m), path_off, ws, n_ws, flags, n_flags))
        return SW_ALIGN;
    int32_t *qi = NEW(int32_t, path_off[1]), *ti = NEW(int32_t, path_off[1]);
    CHECK_MEMORY();
    int32_t last_a = -1, last_b = -1;
    for (int64_t k = 0; k < path_off[1]; k++)
    {
        const int32_t a = path[2 * k], b = path[2 * k + 1];
        if (a < 0 || b < 0)
            continue;
        if (a >= n || b >= m || a <= last_a || b <= last_b)
            return BAD_PATH;
        last_a = a;
        last_b = b;
        if (r->q->row_ca[i][a] < 0 || r->t->row_ca[j][b] < 0)
            continue;
        qi[h->n] = r->q->row_ca[i][a];
        ti[h->n++] = r->t->row_ca[j][b];
    }
    h->q = qi;
    h->t = ti;
    return OK;
}

/* ================================================================================================================ *
 * step 1 (stepone.step_one): tier [n_q, n_t], one code per chain pair
 * ================================================================================================================ */
static int step_one(run *r, int8_t *tier)
{
    arena *A = &r->A;
    const side *q = r->q, *t = r->t;
    const int nq = q->n_ent, nt = t->n_ent, dim = r->query->dim;
    const size_t cells = (size_t)nq * nt;
    int64_t *counts = r->out->counts;
    double *R = NEW(double, cells);
    uint8_t *identical = NEW(uint8_t, cells), *und = NEW(uint8_t, cells);
    int8_t *ent_tier = NEW(int8_t, cells);
    const int64_t shorter = q->L < t->L ? q->L : t->L;
    double *X = NEW(double, 3 * shorter), *Y = NEW(double, 3 * shorter);
    CHECK_MEMORY();
    enter(r, STEP_1);
    for (int e = 0; e < nq; e++)
        for (int f = 0; f < nt; f++)
        {
            const size_t x = (size_t)e * nt + f;
            const int i = q->rep[e], j = t->rep[f];
            R[x] = -INFINITY;
            identical[x] = und[x] = 0;
            if (q->ent_seq[e] == t->ent_seq[f])
            {
                identical[x] = 1;
                R[x] = 1.0;
                counts[N_IDENT]++;
                continue;
            }
            if (len(q, i) < LMIN || len(t, j) < LMIN)
            {
                und[x] = 1;
                counts[N_UND]++;
                continue;
            }
            if (dim)
            {
                /* Python's is a BLAS product: its last bit can differ, the side of kappa it falls on does not */
                const double *a = q->vec + (size_t)i * dim, *b = t->vec + (size_t)j * dim;
                double cosine = 0.0;
                for (int d = 0; d < dim; d++)
                    cosine += a[d] * b[d];
                if (cosine < r->query->kappa)
                {
                    counts[N_GATED]++;
                    continue;
                }
            }
            hits h;
            TRY(sw(r, i, j, r->query->s14, &h));
            counts[N_SW_TIERS]++;
            if (h.n < TMC_MIN_PAIRS)
                continue;
            for (int k = 0; k < h.n; k++)
            {
                put(X, k, chain_ca(q, i), h.q[k]);
                put(Y, k, chain_ca(t, j), h.t[k]);
            }
            int n_d8;
            TRY(check(r));
            if (e1b_tmc_short(X, Y, h.n, (int)len(q, i), (int)len(t, j), TMC_STEPS, TMC_STEPS, 0, &R[x], &n_d8))
                return TMC;
            counts[N_TMC]++;
        }
    for (int e = 0; e < nq; e++) /* entity_tiers, then the undetermined pairs */
    {
        const double *row = R + (size_t)e * nt;
        double max = -INFINITY;
        int any = 0;
        for (int f = 0; f < nt; f++)
            if (row[f] >= TAU)
            {
                any = 1;
                counts[N_RELATED_EP]++;
                if (row[f] > max)
                    max = row[f];
            }
        for (int f = 0; f < nt; f++)
        {
            const size_t x = (size_t)e * nt + f;
            const int related = row[f] >= TAU;
            if (und[x])
                ent_tier[x] = ORPHAN;
            else if ((related && row[f] >= max - TOL) || identical[x])
                ent_tier[x] = CONSISTENT;
            else
                ent_tier[x] = related ? PARALOG : any ? PARTNERED : ORPHAN;
        }
    }
    for (int i = 0; i < q->n; i++)
        for (int j = 0; j < t->n; j++)
            tier[(size_t)i * t->n + j] = ent_tier[(size_t)q->ent_of[i] * nt + t->ent_of[j]];
    return OK;
}

static int admissible(int8_t tier) { return tier == CONSISTENT || tier == ORPHAN; }

/* mapper_input: the consistent chain pairs, or every admissible one when there is none */
static int is_input(int8_t tier, int consistent) { return consistent ? tier == CONSISTENT : admissible(tier); }

/* ================================================================================================================ *
 * the correspondences (cells.correspondences)
 * ================================================================================================================ */
/* A chain pair of the mapper input with its correspondences, the first one at row `first` of the packed pairs */
typedef struct
{
    int i, j;
    hits h;
    int64_t first;
} entry;

static int correspondences(run *r, const int8_t *tier, int consistent, entry **entries, int *n_entries)
{
    arena *A = &r->A;
    const side *q = r->q, *t = r->t;
    const size_t cells = (size_t)q->n * t->n;
    int64_t *counts = r->out->counts, first = 0;
    int n = 0;
    enter(r, CORRESPONDENCES);
    for (size_t x = 0; x < cells; x++)
        r->out->n_input += is_input(tier[x], consistent);
    entry *en = NEW(entry, r->out->n_input);
    numbers *qn = NEW(numbers, q->n), *tn = NEW(numbers, t->n);
    CHECK_MEMORY();
    for (int i = 0; i < q->n; i++)
        qn[i].p = NULL;
    for (int j = 0; j < t->n; j++)
        tn[j].p = NULL;
    for (int i = 0; i < q->n; i++)
        for (int j = 0; j < t->n; j++)
        {
            if (!is_input(tier[(size_t)i * t->n + j], consistent))
                continue;
            hits h = {NULL, NULL, 0};
            int mapped = 0;
            if (q->seq[i] == t->seq[j]) /* identity_map */
            {
                TRY(numbers_of(A, q, i, qn + i));
                TRY(numbers_of(A, t, j, tn + j));
                if (qn[i].unique && tn[j].unique)
                {
                    const int most = qn[i].n < tn[j].n ? qn[i].n : tn[j].n;
                    int32_t *qi = NEW(int32_t, most), *ti = NEW(int32_t, most);
                    CHECK_MEMORY();
                    h.n = common(qn + i, tn + j, qi, ti);
                    h.q = qi;
                    h.t = ti;
                    mapped = 1;
                }
            }
            if (!mapped)
            {
                TRY(sw(r, i, j, r->query->corr, &h));
                counts[N_SW_CORR]++;
            }
            if (h.n)
            {
                const entry e = {i, j, h, first};
                en[n++] = e;
                first += h.n;
            }
        }
    if (first > INT_MAX / 3)
        return TOO_BIG;
    *entries = en;
    *n_entries = n;
    return OK;
}

/* ================================================================================================================ *
 * the mapper (mapper.map_chains)
 * ================================================================================================================ */
typedef struct
{
    double R[9], t[3];
} transform;

/* Claimed chain pairs (entries), in claim order */
typedef struct
{
    int *k, n;
} claims;

/* d1x_extend's candidate: entry k with TM sum s, its kept pairs at kidx[a .. b) */
typedef struct
{
    double s;
    int k;
    int64_t a, b;
} candidate;

typedef struct
{
    run *r;
    const entry *en;
    d1x_ctx c;
    double *scratch, *cs;   /* the kernels' buffers */
    uint8_t *flag;
    int64_t *ck, *kidx, *koff;
    candidate *found;
    uint8_t *used_q, *used_t;
    double *X, *Y;          /* the claimed pairs */
} search;

static int superpose(const search *S, const double *X, const double *Y, int n, const transform *init, int frag,
                     int n_iter, int max_starts, double *s, transform *T)
{
    long long ops[3] = {0, 0, 0};
    return d1s_tm_superpose(X, Y, n, S->c.d0, S->c.d8sq, init ? init->R : NULL, init ? init->t : NULL, frag, n_iter,
                            max_starts, s, T->R, T->t, ops);
}

/* _extend and _stack: the claims under T (those of `keep` first, with all their pairs) and their pairs in S->X, S->Y */
static int extend(search *S, const transform *T, double min_mean, double d_keep, const claims *keep, claims *acc,
                  int *n_pairs)
{
    const side *q = S->r->q, *t = S->r->t;
    const int n_keep = keep ? keep->n : 0;
    int64_t evals = 0;
    const int64_t nc = d1x_extend(&S->c, T->R, T->t, d_keep * d_keep, MIN_CLAIM, min_mean, S->cs, S->ck, S->kidx,
                                  S->koff, S->scratch, S->flag, &evals);
    for (int64_t c = 0; c < nc; c++) /* largest TM sum first, ties as found */
    {
        const candidate x = {S->cs[c], (int)S->ck[c], S->koff[c], S->koff[c + 1]};
        int64_t p = c;
        for (; p > 0 && S->found[p - 1].s < x.s; p--)
            S->found[p] = S->found[p - 1];
        S->found[p] = x;
    }
    memset(S->used_q, 0, (size_t)q->n);
    memset(S->used_t, 0, (size_t)t->n);
    acc->n = 0;
    int n = 0;
    for (int64_t c = -(int64_t)n_keep; c < nc; c++)
    {
        const candidate *f = c < 0 ? NULL : S->found + c;
        const int k = f ? f->k : keep->k[n_keep + c];
        const entry *e = S->en + k;
        if (S->used_q[e->i] || S->used_t[e->j])
            continue;
        S->used_q[e->i] = S->used_t[e->j] = 1;
        acc->k[acc->n++] = k;
        const int64_t m = f ? f->b - f->a : e->h.n;
        for (int64_t p = 0; p < m; p++)
        {
            const int64_t row = e->first + (f ? S->kidx[f->a + p] : p);
            put(S->X, n, S->c.X, row);
            put(S->Y, n++, S->c.Y, row);
        }
    }
    *n_pairs = n;
    return OK;
}

/* _extend_seed: *s is -1 where Python has no result */
static int extend_seed(search *S, const transform *seed, claims *acc, claims *work, double *s, transform *T)
{
    run *r = S->r;
    transform T1, T2;
    int n, rc;
    *s = -1.0;
    TRY(extend(S, seed, MIN_MEAN, D_KEEP, NULL, work, &n));
    if (n < 3)
        return OK;
    TRY(check(r));
    rc = superpose(S, S->X, S->Y, n, seed, 0, REFINE_ITER, REFINE_STARTS, s, &T1);
    if (rc)
        return rc < 0 ? SUPERPOSE : NO_SUPERPOSITION;
    TRY(extend(S, &T1, MIN_MEAN, D_KEEP, NULL, work, &n));
    TRY(check(r));
    rc = superpose(S, S->X, S->Y, n, &T1, 0, REFINE_ITER, REFINE_STARTS, s, &T2);
    if (rc)
        return rc < 0 ? SUPERPOSE : NO_SUPERPOSITION;
    TRY(extend(S, &T2, COMPLETE_MIN, COMPLETE_D_KEEP, work, acc, &n));
    TRY(check(r));
    rc = superpose(S, S->X, S->Y, n, &T2, 1, REFINE_ITER, FINAL_STARTS, s, T);
    if (rc == 1)
        *s = -1.0;
    return rc < 0 ? SUPERPOSE : OK;
}

/* Python's round(x, 6): the decimal nearest to x, which rint(x * 1e6) / 1e6 is not always */
static double round6(double x)
{
    char text[400];
    snprintf(text, sizeof text, "%.6f", x);
    return strtod(text, NULL);
}

static int search_buffers(search *S, int K)
{
    arena *A = &S->r->A;
    const side *q = S->r->q, *t = S->r->t;
    int64_t N = 0, longest = 0;
    for (int k = 0; k < K; k++)
    {
        N += S->en[k].h.n;
        if (S->en[k].h.n > longest)
            longest = S->en[k].h.n;
    }
    double *X = NEW(double, 3 * N), *Y = NEW(double, 3 * N);
    int64_t *pi = NEW(int64_t, K), *pj = NEW(int64_t, K), *off = NEW(int64_t, K + 1);
    int64_t *istart = NEW(int64_t, q->n + 1);
    S->scratch = NEW(double, 3 * longest + 1);
    S->flag = NEW(uint8_t, t->n);
    S->cs = NEW(double, K + 1);
    S->ck = NEW(int64_t, K + 1);
    S->kidx = NEW(int64_t, N + longest + 1);
    S->koff = NEW(int64_t, K + 2);
    S->found = NEW(candidate, K);
    S->used_q = NEW(uint8_t, q->n);
    S->used_t = NEW(uint8_t, t->n);
    S->X = NEW(double, 3 * N);
    S->Y = NEW(double, 3 * N);
    CHECK_MEMORY();
    for (int k = 0; k < K; k++)
    {
        const entry *e = S->en + k;
        pi[k] = e->i;
        pj[k] = e->j;
        off[k] = e->first;
        for (int p = 0; p < e->h.n; p++)
        {
            put(X, e->first + p, chain_ca(q, e->i), e->h.q[p]);
            put(Y, e->first + p, chain_ca(t, e->j), e->h.t[p]);
        }
    }
    off[K] = N;
    for (int i = 0, k = 0; i <= q->n; i++)
    {
        while (k < K && pi[k] < i)
            k++;
        istart[i] = k;
    }
    const double d8 = 1.5 * pow((double)(q->L < t->L ? q->L : t->L), 0.3) + 3.5; /* score_d8 */
    const d1x_ctx c = {q->n, t->n, K, q->cen, q->rad, t->cen, t->rmax, NEAR_EXTRA, S->r->query->d0, d8 * d8,
                       pi, pj, off, istart, X, Y};
    S->c = c;
    return OK;
}

/* One anchor chain per query orbit with enough correspondences: small orbits first, then long chains */
static int anchors(const search *S, int *anchor, int *n_anchors)
{
    arena *A = &S->r->A;
    const side *q = S->r->q;
    int *size = NEW(int, q->n), *rep = NEW(int, q->n), n = 0;
    CHECK_MEMORY();
    memset(size, 0, (size_t)q->n * sizeof(int));
    for (int i = 0; i < q->n; i++)
        size[q->orbit[i]]++;
    for (int o = 0; o < q->n && size[o]; o++)
    {
        int found = -1;
        for (int i = 0; i < q->n && found < 0; i++)
            for (int64_t k = S->c.istart[i]; q->orbit[i] == o && k < S->c.istart[i + 1] && found < 0; k++)
                if (S->en[k].h.n >= ANCHOR_MIN_PAIRS)
                    found = i;
        if (found < 0)
            continue;
        int p = n++;
        for (; p > 0; p--)
        {
            const int before = size[q->orbit[rep[p - 1]]];
            if (before < size[o] || (before == size[o] && len(q, rep[p - 1]) >= len(q, found)))
                break;
            rep[p] = rep[p - 1];
        }
        rep[p] = found;
    }
    *n_anchors = n < A_MAX ? n : A_MAX;
    memcpy(anchor, rep, (size_t)*n_anchors * sizeof(int));
    return OK;
}

/* The chain mapping: best->k, entries in claim order (none: *have 0), and its superposition */
static int map_chains(run *r, const entry *en, int K, claims *best, int *have, transform *T)
{
    arena *A = &r->A;
    const side *q = r->q, *t = r->t;
    search S;
    memset(&S, 0, sizeof S);
    S.r = r;
    S.en = en;
    TRY(check(r));
    TRY(search_buffers(&S, K));
    const int most = q->n < t->n ? q->n : t->n;
    claims acc = {NEW(int, most), 0}, work = {NEW(int, most), 0};
    best->k = NEW(int, most);
    best->n = 0;
    *have = 0;
    uint8_t *covered = NEW(uint8_t, q->L);
    int *t_rep = NEW(int, t->n), n_orbits = 0, anchor[A_MAX], n_anchors;
    CHECK_MEMORY();
    memset(covered, 0, (size_t)q->L);
    for (int k = 0; k < K; k++)
        for (int p = 0; p < en[k].h.n; p++)
            covered[q->off[en[k].i] + en[k].h.q[p]] = 1;
    int64_t coverable = 0;
    for (int64_t x = 0; x < q->L; x++)
        coverable += covered[x];
    TRY(anchors(&S, anchor, &n_anchors));
    for (int j = 0; j < t->n; j++) /* the first chain of every target orbit */
        if (t->orbit[j] == n_orbits)
            t_rep[n_orbits++] = j;

    struct
    {
        double prescore;
        transform T;
    } top[S_FULL]; /* the best seeds, ties in seed order */
    int n_top = 0, n_seeds = 0;
    for (int a = 0; a < n_anchors; a++)
        for (int o = 0; o < n_orbits && n_seeds < S_MAX; o++)
        {
            const int i = anchor[a];
            int64_t k = S.c.istart[i];
            while (k < S.c.istart[i + 1] && en[k].j != t_rep[o])
                k++;
            if (k == S.c.istart[i + 1])
                continue;
            n_seeds++;
            TRY(check(r));
            transform Ts;
            double s0;
            const int rc = superpose(&S, S.c.X + 3 * en[k].first, S.c.Y + 3 * en[k].first, en[k].h.n, NULL, 1,
                                     SEED_ITER, SEED_STARTS, &s0, &Ts);
            if (rc < 0)
                return SUPERPOSE;
            if (rc == 1)
                continue;
            int64_t evals = 0;
            const double pre = round6(d1x_prescore(&S.c, Ts.R, Ts.t, s0, q->near + K_NB * i, q->n_near[i], S.scratch,
                                                   S.flag, &evals));
            int p = n_top;
            while (p > 0 && top[p - 1].prescore < pre)
                p--;
            if (p == S_FULL)
                continue;
            if (n_top < S_FULL)
                n_top++;
            memmove(top + p + 1, top + p, (size_t)(n_top - 1 - p) * sizeof top[0]);
            top[p].prescore = pre;
            top[p].T = Ts;
        }
    double best_s = -1.0;
    for (int k = 0; k < n_top; k++)
    {
        double s;
        transform Tk;
        TRY(check(r));
        TRY(extend_seed(&S, &top[k].T, &acc, &work, &s, &Tk));
        if (s > best_s + TIE_TOL * (fabs(best_s) > 1.0 ? fabs(best_s) : 1.0))
        {
            const claims swap = *best;
            *best = acc;
            acc = swap;
            best_s = s;
            *T = Tk;
            *have = 1;
        }
        if (best_s >= EARLY * (double)coverable)
            break;
    }
    return OK;
}

/* ================================================================================================================ *
 * the polish and the final score (polish.refine_and_score)
 * ================================================================================================================ */
/* A chain pair with its residue pairs and the credit of the round that made it */
typedef struct
{
    int i, j;
    hits h;
    double credit;
} unit;

/* Lmin's parameters (_PolishCtx) */
typedef struct
{
    int64_t Lmin;
    double d0_dp, d8, d0u, d0s_u;
    int max_iter;
} params;

static void polish_params(const side *q, const side *t, params *P)
{
    double Lnorm, d0_search;
    P->Lmin = q->L < t->L ? q->L : t->L;
    e0_params_search((int)P->Lmin, (int)P->Lmin, &Lnorm, &P->d0_dp, &d0_search, &P->d8);
    e0_params_final((double)P->Lmin, &P->d0u, &P->d0s_u);
    P->max_iter = 5 - (int)(P->Lmin / 200);
    if (P->max_iter < 2)
        P->max_iter = 2;
}

/* _global_pairs: the units' residue pairs, units by query chain, within a unit by target residue (ties as they are).
 * global may be NULL: the pairs as CA indices of the assemblies. order: the units in that order, [n]. */
static int gather(arena *A, const side *q, const side *t, const unit *u, int n, int *order, double *X, double *Y,
                  int64_t *global, int *n_pairs)
{
    for (int k = 0; k < n; k++)
    {
        int p = k;
        for (; p > 0 && u[order[p - 1]].i > u[k].i; p--)
            order[p] = order[p - 1];
        order[p] = k;
    }
    int m = 0;
    for (int k = 0; k < n; k++)
    {
        const unit *v = u + order[k];
        const hits *h = &v->h;
        number *by = NULL;
        for (int p = 1; p < h->n && !by; p++)
            if (h->t[p] < h->t[p - 1])
            {
                by = NEW(number, h->n);
                CHECK_MEMORY();
                for (int x = 0; x < h->n; x++)
                {
                    by[x].v = h->t[x];
                    by[x].k = x;
                }
                qsort(by, (size_t)h->n, sizeof *by, by_number);
            }
        for (int p = 0; p < h->n; p++, m++)
        {
            const int x = by ? by[p].k : p;
            put(X, m, chain_ca(q, v->i), h->q[x]);
            put(Y, m, chain_ca(t, v->j), h->t[x]);
            if (global)
            {
                global[2 * m] = q->off[v->i] + h->q[x];
                global[2 * m + 1] = t->off[v->j] + h->t[x];
            }
        }
    }
    *n_pairs = m;
    return OK;
}

/* _se_units: the se-DP of every unit's chains under S; sets its residue pairs and credit */
static int se_units(arena *A, const side *q, const side *t, unit *u, int n, const transform *S, const params *P)
{
    if (n == 0)
        return OK;
    int64_t cap = 0;
    int *arr = NEW(int, 6 * (size_t)n), *off = NEW(int, (size_t)n + 1);
    CHECK_MEMORY();
    for (int k = 0; k < n; k++)
    {
        const int ql = (int)len(q, u[k].i), tl = (int)len(t, u[k].j);
        const int row[6] = {(int)q->off[u[k].i], ql, (int)t->off[u[k].j], tl, u[k].i, u[k].j};
        memcpy(arr + 6 * (size_t)k, row, sizeof row);
        cap += ql < tl ? ql : tl;
    }
    if (cap > INT_MAX)
        return TOO_BIG;
    int32_t *oq = NEW(int32_t, cap), *ot = NEW(int32_t, cap);
    double *credit = NEW(double, n);
    unsigned char *pruned = NEW(unsigned char, n);
    long long cells;
    CHECK_MEMORY();
    if (e1p_se_units(q->ca, (int)q->L, t->ca, (int)t->L, n, arr, q->cen, q->rad, q->n, t->cen, t->rad, t->n, S->t,
                     S->R, P->d0_dp * P->d0_dp, SE_GAP_OPEN, P->d8, P->d0u, 1, PRUNE_MARGIN, off, (int)cap, oq, ot,
                     credit, pruned, &cells))
        return SE_UNITS;
    for (int k = 0; k < n; k++)
    {
        u[k].h.q = oq + off[k];
        u[k].h.t = ot + off[k];
        u[k].h.n = off[k + 1] - off[k];
        u[k].credit = credit[k];
    }
    return OK;
}

static int by_credit(const void *a, const void *b)
{
    const unit *x = a, *y = b;
    if (x->credit != y->credit)
        return x->credit > y->credit ? -1 : 1;
    return x->i != y->i ? x->i - y->i : x->j - y->j;
}

/* One round of _iterate_k3: the mapped units again under the superposition S of all the pairs, then units added on
 * the chains left free. next: the round's units, mapped ones first. */
static int k3_round(run *r, arena *A, const params *P, const int8_t *tier, const unit *cur, int n_mapped,
                    const transform *S, unit *next, int *n_next, double *total)
{
    const side *q = r->q, *t = r->t;
    uint8_t *used_q = NEW(uint8_t, q->n), *used_t = NEW(uint8_t, t->n);
    CHECK_MEMORY();
    memset(used_q, 0, (size_t)q->n);
    memset(used_t, 0, (size_t)t->n);
    r->out->n_where = 0;
    for (int k = 0; k < n_mapped; k++)
    {
        next[k] = cur[k];
        used_q[cur[k].i] = used_t[cur[k].j] = 1;
        where_add(r, cur[k].i, cur[k].j);
    }
    TRY(check(r));
    TRY(se_units(A, q, t, next, n_mapped, S, P));
    *total = 0.0;
    for (int k = 0; k < n_mapped; k++)
        *total += next[k].credit;

    size_t n_free = 0;
    unit *cand = NULL;
    r->out->n_where = 0;
    for (int fill = 0; fill < 2; fill++) /* count, then list */
    {
        if (fill)
        {
            cand = NEW(unit, n_free);
            CHECK_MEMORY();
            n_free = 0;
        }
        for (int i = 0; i < q->n; i++)
            for (int j = 0; j < t->n && !used_q[i] && len(q, i) >= MIN_CHAIN_CA; j++)
            {
                if (used_t[j] || len(t, j) < MIN_CHAIN_CA || !admissible(tier[(size_t)i * t->n + j]))
                    continue;
                if (fill)
                {
                    const unit u = {i, j, {NULL, NULL, 0}, 0.0};
                    cand[n_free] = u;
                    where_add(r, i, j);
                }
                n_free++;
            }
        if (n_free > INT_MAX / 6)
            return TOO_BIG;
    }
    TRY(check(r));
    TRY(se_units(A, q, t, cand, (int)n_free, S, P));
    qsort(cand, n_free, sizeof *cand, by_credit);
    *n_next = n_mapped;
    for (size_t k = 0; k < n_free && cand[k].credit > 0; k++)
    {
        if (used_q[cand[k].i] || used_t[cand[k].j])
            continue;
        used_q[cand[k].i] = used_t[cand[k].j] = 1;
        next[(*n_next)++] = cand[k];
        *total += cand[k].credit;
    }
    return OK;
}

/* _iterate_k3. cur: the start units, and then those of the last round adopted, whose S is *given (have: it is set).
 * Each round has its own memory, in kept[], so that a round not adopted, and one replaced, are freed. */
static int iterate_k3(run *r, const params *P, const int8_t *tier, unit *cur, int n_mapped, int *n_cur, int *order,
                      double *X, double *Y, transform *given, int *have, arena kept[2])
{
    const int most = r->q->n < r->t->n ? r->q->n : r->t->n;
    double best = 0.0; /* STOP_START */
    for (int it = 0; it < P->max_iter; it++)
    {
        arena *A = &kept[1];
        int n, n_next;
        double score, total;
        long long evals;
        transform S;
        drop(A);
        unit *next = NEW(unit, most);
        CHECK_MEMORY();
        TRY(gather(A, r->q, r->t, cur, *n_cur, order, X, Y, NULL, &n));
        if (n < MIN_PAIRS_S)
            break;
        r->out->n_where = 0;
        for (int k = 0; k < *n_cur; k++)
            where_add(r, cur[k].i, cur[k].j);
        TRY(check(r));
        if (e1b_search(X, Y, n, given->R, given->t, *have, 1, N_IT, 0, P->d0s_u, (double)P->Lmin, P->d8, P->d0u, 0,
                       &score, S.t, S.R, &evals))
            return SEARCH;
        TRY(k3_round(r, A, P, tier, cur, n_mapped, &S, next, &n_next, &total));
        if (total <= best + STOP_SLACK)
            break;
        best = total;
        memcpy(cur, next, (size_t)n_next * sizeof *cur);
        *n_cur = n_next;
        *given = S;
        *have = 1;
        const arena swap = kept[0];
        kept[0] = kept[1];
        kept[1] = swap;
    }
    return OK;
}

static int final_score(run *r, const unit *u, int n_units, int *order, double *X, double *Y, const transform *given,
                       int have)
{
    arena *A = &r->A;
    const side *q = r->q, *t = r->t;
    pair_out *o = r->out;
    const pair_lists *lists = r->lists;
    e0_tm_out tm;
    int n;
    TRY(gather(A, q, t, u, n_units, order, X, Y, lists->residues, &n));
    enter(r, FINAL_SCORE);
    for (int k = 0; k < n_units; k++)
        where_add(r, u[order[k]].i, u[order[k]].j);
    TRY(check(r));
    unsigned char *mask = NEW(unsigned char, n);
    CHECK_MEMORY();
    memset(mask, 1, (size_t)(n ? n : 1));
    const double from = seconds(CLOCK_MONOTONIC);
    const int rc = e1b_tm_score(X, Y, n, (int)q->L, (int)t->L, given->R, given->t, have, N_IT, 0, 0, 1, &tm, mask);
    o->times[T_SCORE] = seconds(CLOCK_MONOTONIC) - from;
    if (rc)
        return TM_SCORE;
    o->n_aligned = n;
    o->n_chain_pairs = n_units;
    if (n >= MIN_PAIRS_SCORE && tm.n_within_d8 >= MIN_PAIRS_SCORE) /* apply_min_pairs_rule */
    {
        const int slot = tm.tm[0] >= tm.tm[1] ? 0 : 1;
        o->qtm = tm.tm[0];
        o->ttm = tm.tm[1];
        memcpy(o->R, tm.u[slot], sizeof o->R);
        memcpy(o->t, tm.t[slot], sizeof o->t);
        o->has_transform = 1;
    }
    if (lists->residues)
    {
        for (int k = 0; k < n; k++)
            lists->within_d8[k] = mask[k] != 0;
        for (int k = 0; k < n_units; k++)
        {
            const unit *v = u + order[k];
            const int64_t row[3] = {v->i, v->j, v->h.n};
            memcpy(lists->mapping + 3 * k, row, sizeof row);
        }
    }
    return OK;
}

static int refine_and_score(run *r, const entry *en, const int8_t *tier, const claims *map, int have, transform *given)
{
    arena *A = &r->A;
    const side *q = r->q, *t = r->t;
    const int most = q->n < t->n ? q->n : t->n;
    params P;
    enter(r, POLISH);
    polish_params(q, t, &P);
    unit *cur = NEW(unit, most);
    int *order = NEW(int, most), n = map->n;
    double *X = NEW(double, 3 * P.Lmin), *Y = NEW(double, 3 * P.Lmin);
    CHECK_MEMORY();
    for (int k = 0; k < n; k++) /* start_units: by query chain */
    {
        const entry *e = en + map->k[k];
        const unit u = {e->i, e->j, e->h, 0.0};
        int p = k;
        if (!admissible(tier[(size_t)u.i * t->n + u.j]))
            return BAD_START;
        for (; p > 0 && cur[p - 1].i > u.i; p--)
            cur[p] = cur[p - 1];
        cur[p] = u;
    }
    arena kept[2] = {{NULL, 0}, {NULL, 0}};
    int rc = iterate_k3(r, &P, tier, cur, map->n, &n, order, X, Y, given, &have, kept);
    if (rc == OK)
        rc = final_score(r, cur, n, order, X, Y, given, have);
    drop(&kept[0]);
    drop(&kept[1]);
    return rc;
}

/* ================================================================================================================ *
 * the pair (assembly._run_pair)
 * ================================================================================================================ */
static int run_pair(run *r)
{
    arena *A = &r->A;
    double *times = r->out->times, from = r->start;
    entry *en = NULL;
    int K = 0, have = 0, consistent = 0;
    claims map;
    transform T;
    memset(&T, 0, sizeof T);
    enter(r, PAIR_START);
    TRY(check(r));
    if (!r->q->n || !r->t->n)
        return EMPTY;
    const size_t cells = (size_t)r->q->n * r->t->n;
    int8_t *tier = NEW(int8_t, cells);
    CHECK_MEMORY();
    TRY(step_one(r, tier));
    for (size_t x = 0; x < cells && !consistent; x++)
        consistent = tier[x] == CONSISTENT;
    times[T_STEP1] = lap(&from);
    TRY(correspondences(r, tier, consistent, &en, &K));
    times[T_CORR] = lap(&from);
    if (!K)
        return EMPTY;
    enter(r, MAPPER);
    for (size_t x = 0; x < cells; x++)
        if (is_input(tier[x], consistent))
            where_add(r, (int)(x / r->t->n), (int)(x % r->t->n));
    TRY(map_chains(r, en, K, &map, &have, &T));
    times[T_MAP] = lap(&from);
    TRY(refine_and_score(r, en, tier, &map, have, &T));
    times[T_REFINE] = lap(&from) - times[T_SCORE];
    return OK;
}

/* ================================================================================================================ *
 * entry points (foldmatch.structural.assembly_kernel)
 * ================================================================================================================ */
/* A query for fmstruct_assembly_score, NULL when memory runs out or a chain is malformed. tab: its n_tab chains (every
 * array but the fmsw tables is copied or read here only; row_ca too must outlive the query). dim: the length of the
 * chain vectors, 0 without the gate. Per chain WITH a CA: orbit, its nearest chains near [K_NB] and n_near (Python's:
 * numpy's argsort decides their ties), and table, the address of its fmsw table, TABLE_NO_HIT or TABLE_REFUSED. sw:
 * the functions of sw_api. d0: mapper.d0_of. s14, corr: offset, gap_open, gap_extend. */
void *fmstruct_assembly_query(const int64_t *tab, int n_tab, int dim, const int32_t *orbit, const int64_t *near,
                              const int32_t *n_near, const int64_t *table, const int64_t *sw_functions, double kappa,
                              double d0, int64_t max_cells, const float *s14, const float *corr)
{
    query *q = calloc(1, sizeof *q);
    if (!q)
        return NULL;
    arena *A = &q->A;
    side *s = &q->s;
    if (assemble(A, s, tab, n_tab, dim, 0) == OK)
    {
        int32_t *own_orbit = NEW(int32_t, s->n), *own_n_near = NEW(int32_t, s->n);
        int64_t *own_near = NEW(int64_t, K_NB * (size_t)s->n);
        const float **own_table = NEW(const float *, s->n);
        uint8_t *no_table = NEW(uint8_t, s->n);
        if (!A->failed)
        {
            memcpy(own_orbit, orbit, (size_t)s->n * sizeof *orbit);
            memcpy(own_n_near, n_near, (size_t)s->n * sizeof *n_near);
            memcpy(own_near, near, K_NB * (size_t)s->n * sizeof *near);
            for (int i = 0; i < s->n; i++)
            {
                const int none = table[i] == TABLE_NO_HIT || table[i] == TABLE_REFUSED;
                own_table[i] = none ? NULL : (const float *)(uintptr_t)table[i];
                no_table[i] = none ? (uint8_t)table[i] : 0;
            }
            s->orbit = own_orbit;
            s->near = own_near;
            s->n_near = own_n_near;
            s->table = own_table;
            s->no_table = no_table;
            memcpy(&q->sw, sw_functions, sizeof q->sw);
            q->dim = dim;
            q->kappa = kappa;
            q->d0 = d0;
            q->max_cells = max_cells;
            memcpy(q->s14, s14, sizeof q->s14);
            memcpy(q->corr, corr, sizeof q->corr);
            return q;
        }
    }
    drop(A);
    free(q);
    return NULL;
}

void fmstruct_assembly_query_free(void *handle)
{
    query *q = handle;
    if (!q)
        return;
    drop(&q->A);
    free(q);
}

/* sizeof of this unit's e0_tm_out and of pair_out: foldmatch.structural.native checks them */
int fmstruct_assembly_tm_out_size(void) { return (int)sizeof(e0_tm_out); }
int fmstruct_assembly_out_size(void) { return (int)sizeof(pair_out); }

/* One pair: the query against the target of tab (n_tab chains). limit: seconds (INFINITY: none), counted after the
 * target is built. *cancel not 0 stops the pair at its next kernel call. Returns a code of the first enum; out and
 * lists hold the pair's values after OK, and the counts, stage and where in any case but a failure's. */
int fmstruct_assembly_score(const void *handle, const int64_t *tab, int n_tab, double limit,
                            const volatile int32_t *cancel, pair_out *out, const pair_lists *lists)
{
    const query *q = handle;
    side target;
    run r;
    memset(&r, 0, sizeof r);
    memset(out, 0, sizeof *out);
    r.query = q;
    r.q = &q->s;
    r.t = &target;
    r.cancel = cancel;
    r.out = out;
    r.lists = lists;
    int rc = assemble(&r.A, &target, tab, n_tab, q->dim, 1);
    if (rc == OK)
    {
        out->L = target.L;
        out->n = target.n;
        const double cpu = seconds(CLOCK_THREAD_CPUTIME_ID);
        r.start = seconds(CLOCK_MONOTONIC);
        r.end = r.start + limit;
        rc = run_pair(&r);
        out->times[T_TOTAL] = seconds(CLOCK_MONOTONIC) - r.start;
        out->times[T_CPU] = seconds(CLOCK_THREAD_CPUTIME_ID) - cpu;
    }
    for (int k = 0; k < 5; k++)
        free(r.sw_mem[k]);
    drop(&r.A);
    return rc;
}

/* The orbits of the assembly's chains with a CA (orbit int32 [n_tab], their number in *n): the tests compare them with
 * mapper.MapperSide.build's */
int fmstruct_assembly_orbits(const int64_t *tab, int n_tab, int32_t *orbit, int *n)
{
    arena A = {NULL, 0};
    side s;
    const int rc = assemble(&A, &s, tab, n_tab, 0, 1);
    if (rc == OK)
    {
        *n = s.n;
        memcpy(orbit, s.orbit, (size_t)s.n * sizeof *orbit);
    }
    drop(&A);
    return rc;
}
