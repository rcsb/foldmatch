/*
 * fmsw.c -- FoldMatch native Smith-Waterman kernel (ABI 3, DP id fmsw/1). API, semantics and build: fmsw.h.
 *
 * Provenance. Derived from the research kernel embcomp/throughput/build/swkern.c (md5 438d5a9811153f61e66cee845f1ed037)
 * and its R = 2 driver embcomp/evalue/score/swmulti.c (md5 b12fbc2c03638659440b12282a4d8670), through the P0.4 spike
 * rcsb-embedding-search src/scripts/esm_codes/spike/fmsw_spike.c. Kept from the research kernel: the rowcol
 * coefficient two-pass structure, the anti-diagonal strip DP (interleave_strip, ad_core, ad_score, ad_tb), traceback()
 * and the workspace sizing. Removed: the research-only sw_tb_f64_exact, sw_tb_f32, sw_score_f32, rowcol_z_fast_f32,
 * rowcol_z_f32 and swz_batch_f32, and the spike's fixed-order production similarity and block drivers.
 * Changes (PLAN section 7, P3.1):
 *   1. rowcol reductions use a fixed 4-lane order on every ISA (AVX2 builds use the same 4-lane reductions);
 *   2. query_prep in C in a fixed order (S5); the similarity is the caller's per-pair BLAS GEMM (S6, D2) into
 *      per-pair contiguous matrices at 64-byte-aligned offsets, read forward and through a row-reversed view;
 *      fmsw_sim_ref is the fixed-order test reference only;
 *   3. S7 degenerate rule (std < 1e-6 -> the row / column contributes exactly 0);
 *   4. generic vector-extension path (-DFMSW_GENERIC, and the #else of the ISA selection), vmax = a > b ? a : b;
 *   5. int64 pair offsets, int32 lengths, size_t workspace sizes;
 *   6. every entry point returns a status (0 ok, 1 workspace too small, 2 bad arguments);
 *   7. ABI and provenance exports (the source sha256 is injected by the build);
 *   8. (P7.2) the vector arrays of the workspace (cb, cd, Sv, P) start on 64-byte boundaries: a layout change only,
 *      the values and the DP golden hash are unchanged.
 *   9. (P13) speed only, every value, flag and path bit-identical: on x86 the traceback flags of a DP step are packed
 *      with pack instructions (flags_store16) instead of __builtin_convertvector, which GCC 14 scalarises; on AVX2,
 *      rowcol_coef4 and interleave_strip move 8 columns / steps per instruction where elements are independent and
 *      feed the 4-lane row accumulators in the 4-lane order, and the staged rows are transposed step-major.
 *  10. (P13, ABI 2) S6 is computed here: n16, a per-query table of nibble sums (fmsw_sim_table) and a fixed-order sum
 *      of 16 table entries per cell (fmsw_sim_fill), replacing the caller's per-pair BLAS GEMM of item 2, whose bits
 *      depended on the BLAS build and its thread count. fmsw_sim_ref evaluates the same definition without the table.
 *      The AVX2 fill is the p13 prototype's (work/p13/n16/simtab.c, kind 4, table mode 0).
 * -0 results are canonicalised to +0 (S8).
 */
#define _POSIX_C_SOURCE 200112L     /* posix_memalign under -std=c11 (swi_alloc) */

#include "fmsw.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define F_HY 1   /* H[i,j] = Y[i,j]            */
#define F_VX 2   /* V[i,j] = X[i,j]            */
#define F_XE 4   /* X[i,j] extends X[i-1,j]    */
#define F_YE 8   /* Y[i,j] extends Y[i,j-1]    */
#define F_ST 16  /* V[i,j] <= 0: start here    */
#define WS 16    /* rows per anti-diagonal strip */

#ifndef FMSW_SOURCE_SHA256
#define FMSW_SOURCE_SHA256 "unknown"
#endif

#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ < 12)
#error "fmsw needs GCC >= 12 or Clang >= 14 (__builtin_shufflevector on vector extensions)"
#endif

/* ------------------------------------------------------------------------------------------------ */
/* ISA selection (the DP vector width; the rowcol reductions always accumulate in 4-lane f4 order)     */
/* ------------------------------------------------------------------------------------------------ */
#if !defined(FMSW_GENERIC) && defined(__ARM_NEON)
#include <arm_neon.h>
#define VL 4
#define ISA_NAME "neon"
typedef float vf __attribute__((vector_size(16)));
typedef int32_t vi __attribute__((vector_size(16)));
typedef uint8_t vb __attribute__((vector_size(4)));
static inline vf vmax(vf a, vf b) { return (vf)vmaxq_f32((float32x4_t)a, (float32x4_t)b); }
#define SHIFTIN(p, c) __builtin_shufflevector((p), (c), 3, 4, 5, 6)          /* (p3, c0, c1, c2) */
#define LANES {0, 1, 2, 3}
#elif !defined(FMSW_GENERIC) && defined(__AVX2__)
#include <immintrin.h>
#define VL 8
#define ISA_NAME "avx2"
typedef float vf __attribute__((vector_size(32)));
typedef int32_t vi __attribute__((vector_size(32)));
typedef uint8_t vb __attribute__((vector_size(8)));
static inline vf vmax(vf a, vf b) { return (vf)_mm256_max_ps((__m256)a, (__m256)b); }
#define SHIFTIN(p, c) __builtin_shufflevector((p), (c), 7, 8, 9, 10, 11, 12, 13, 14)
#define LANES {0, 1, 2, 3, 4, 5, 6, 7}
/* the 16 flag bytes of one DP step (lanes 0..7 of f[0], then of f[1]; every value is 0..31, so the saturating packs
   are exact): packs -> int16 [f0 0-3, f1 0-3 | f0 4-7, f1 4-7], packus of the halves -> bytes in that order, pshufd
   puts f0 4-7 before f1 0-3. GCC scalarises __builtin_convertvector(vi -> 8 bytes) on AVX2. */
#define FLAGS16 1
static inline void flags_store16(uint8_t *p, const vi *f)
{
    const __m256i w = _mm256_packs_epi32((__m256i)f[0], (__m256i)f[1]);
    const __m128i b = _mm_packus_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
    _mm_storeu_si128((__m128i *)p, _mm_shuffle_epi32(b, _MM_SHUFFLE(3, 1, 2, 0)));
}
#elif !defined(FMSW_GENERIC) && (defined(__SSE2__) || defined(__x86_64__))
#include <immintrin.h>
#define VL 4
#define ISA_NAME "sse2"
typedef float vf __attribute__((vector_size(16)));
typedef int32_t vi __attribute__((vector_size(16)));
typedef uint8_t vb __attribute__((vector_size(4)));
static inline vf vmax(vf a, vf b) { return (vf)_mm_max_ps((__m128)a, (__m128)b); }
#define SHIFTIN(p, c) __builtin_shufflevector((p), (c), 3, 4, 5, 6)
#define LANES {0, 1, 2, 3}
/* the 16 flag bytes of one DP step from f[0..3] (values 0..31: the saturating packs are exact) */
#define FLAGS16 1
static inline void flags_store16(uint8_t *p, const vi *f)
{
    const __m128i lo = _mm_packs_epi32((__m128i)f[0], (__m128i)f[1]);
    const __m128i hi = _mm_packs_epi32((__m128i)f[2], (__m128i)f[3]);
    _mm_storeu_si128((__m128i *)p, _mm_packus_epi16(lo, hi));
}
#else                                           /* -DFMSW_GENERIC, or no known vector ISA: vector extensions only */
#define VL 4
#define ISA_NAME "generic"
typedef float vf __attribute__((vector_size(16)));
typedef int32_t vi __attribute__((vector_size(16)));
typedef uint8_t vb __attribute__((vector_size(4)));
/* (a > b) ? a : b per lane: the operand order of _mm_max_ps(a, b) */
static inline vf vmax(vf a, vf b) { vi m = (vi)(a > b); return (vf)(((vi)a & m) | ((vi)b & ~m)); }
#define SHIFTIN(p, c) __builtin_shufflevector((p), (c), 3, 4, 5, 6)
#define LANES {0, 1, 2, 3}
#endif
#define NVEC (WS / VL)
#ifndef FLAGS16
#define FLAGS16 0
#endif

typedef float f4 __attribute__((vector_size(16)));
static inline vf vload(const float *p) { vf v; memcpy(&v, p, sizeof(vf)); return v; }
static inline vf vbc(float x) { vf z = {0}; return z + x; }
static inline vi vsel_i(vi mask, vi a, vi b) { return (a & mask) | (b & ~mask); }
static inline f4 ld4(const float *p) { f4 v; memcpy(&v, p, 16); return v; }
static inline void st4(float *p, f4 v) { memcpy(p, &v, 16); }
static inline f4 bc4(float x) { f4 z = {0, 0, 0, 0}; return z + x; }
static inline float hsum4(f4 v) { float s = 0.0f; s += v[0]; s += v[1]; s += v[2]; s += v[3]; return s; }
#if VL == 8
/* AVX2: rowcol_coef4 and interleave_strip move 8 columns (steps) per instruction where every element is independent
   (column sums, the z map, the transposes) and feed the 4-lane row accumulators the low then the high half, in the
   order of the 4-lane loop: every float operation, and so every bit, is the 4-lane code's */
typedef float f8 __attribute__((vector_size(32)));
static inline f8 ld8(const float *p) { f8 v; memcpy(&v, p, 32); return v; }
static inline void st8(float *p, f8 v) { memcpy(p, &v, 32); }
static inline f8 bc8(float x) { f8 z = {0}; return z + x; }
static inline f4 lo4(f8 v) { return __builtin_shufflevector(v, v, 0, 1, 2, 3); }
static inline f4 hi4(f8 v) { return __builtin_shufflevector(v, v, 4, 5, 6, 7); }
#endif

/* ------------------------------------------------------------------------------------------------ */
/* provenance and dispatch                                                                           */
/* ------------------------------------------------------------------------------------------------ */
FMSW_API int fmsw_abi_version(void) { return FMSW_ABI_VERSION; }
FMSW_API const char *fmsw_dp_id(void) { return FMSW_DP_ID; }
FMSW_API const char *fmsw_isa(void) { return ISA_NAME; }
FMSW_API const char *fmsw_source_sha256(void) { return FMSW_SOURCE_SHA256; }
FMSW_API const char *fmsw_compiler(void)
{
#if defined(__clang__)
    return "clang " __clang_version__;
#elif defined(__GNUC__)
    return "gcc " __VERSION__;
#else
    return "unknown";
#endif
}

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
static unsigned int fmsw_xcr0_low(void)
{
    unsigned int eax, edx;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));    /* xgetbv(0) */
    (void)edx;
    return eax;
}
FMSW_API int fmsw_cpu_has_avx2(void)
{
    unsigned int a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    if (!((c >> 27) & 1u) || !((c >> 28) & 1u)) return 0;        /* OSXSAVE, AVX */
    if ((fmsw_xcr0_low() & 6u) != 6u) return 0;                  /* OS saves XMM and YMM state */
    if (__get_cpuid_max(0, NULL) < 7u) return 0;
    __cpuid_count(7, 0, a, b, c, d);
    return (int)((b >> 5) & 1u);                                  /* AVX2 */
}
#else
FMSW_API int fmsw_cpu_has_avx2(void) { return 0; }
#endif

/* ------------------------------------------------------------------------------------------------ */
/* S5 query_prep                                                                                     */
/* ------------------------------------------------------------------------------------------------ */
FMSW_API int fmsw_query_prep(const float *q, int n, float *qp)
{
    if (n < 0 || n > FMSW_MAX_LEN || (n > 0 && (!q || !qp))) return FMSW_ERR_ARGS;
    for (int i = 0; i < n; i++) {
        const float *r = q + (size_t)i * 64;
        float *o = qp + (size_t)i * 64;
        double ss = 0.0;
        for (int k = 0; k < 64; k++) {
            const double x = (double)r[k];
            if (!isfinite(x)) return FMSW_ERR_ARGS;
            ss += x * x;                        /* exact product (24 x 24 bits), one rounding per add, k ascending */
        }
        const double nrm = sqrt(ss);
        if (nrm < 1e-12) { memset(o, 0, 64 * sizeof(float)); continue; }
        const double den = 8.0 * nrm;
        for (int k = 0; k < 64; k++) o[k] = (float)((double)r[k] / den);
    }
    return FMSW_OK;
}

/* ------------------------------------------------------------------------------------------------ */
/* S6 similarity, n16 (definition: fmsw.h). Nibble p of residue j's code: byte p / 2, high half for  */
/* even p, low half for odd p; it covers qp columns 4p..4p+3 (bit 3 - t of the nibble: column 4p + t). */
/* ------------------------------------------------------------------------------------------------ */
#define SIM_R 16                                     /* query rows per table slice */
#define SIM_SLICE (16 * 16 * SIM_R)                  /* floats per slice: [16 positions][16 values][16 rows] */

static inline int nib(const uint8_t *code, int p) { return (p & 1) ? (code[p >> 1] & 15) : (code[p >> 1] >> 4); }

/* the reference: per cell a = t_0, then a += t_p for p = 1..15, with t_p the float32 sum from +0 of the 4 signed qp
   terms of nibble p (t ascending), evaluated from qp and the code bytes; p runs outside j so that independent cells
   can share vector lanes, each cell's own sequence of additions is the one above */
FMSW_API int fmsw_sim_ref(const float *qp, int n, const uint8_t *codes, int m, float *sim)
{
    if (n < 0 || m < 0 || n > FMSW_MAX_LEN || m > FMSW_MAX_LEN) return FMSW_ERR_ARGS;
    if (n == 0 || m == 0) return FMSW_OK;
    if (!qp || !codes || !sim) return FMSW_ERR_ARGS;
    for (int i = 0; i < n; i++) {
        const float *qr = qp + (size_t)i * 64;
        float *s = sim + (size_t)i * (size_t)m;
        for (int p = 0; p < 16; p++) {
            const float *q = qr + 4 * p;
            for (int j = 0; j < m; j++) {
                const int v = nib(codes + (size_t)j * 8, p);
                float t = 0.0f;
                for (int u = 0; u < 4; u++) t += ((v >> (3 - u)) & 1) ? q[u] : -q[u];
                s[j] = p ? s[j] + t : t;
            }
        }
    }
    return FMSW_OK;
}

FMSW_API size_t fmsw_sim_table_floats(int n)
{
    if (n < 1 || n > FMSW_MAX_LEN) return 0;
    return (size_t)((n + SIM_R - 1) / SIM_R) * SIM_SLICE;
}

FMSW_API int fmsw_sim_table(const float *qp, int n, float *tab, size_t tab_len)
{
    if (n < 1 || n > FMSW_MAX_LEN || !qp || !tab || ((uintptr_t)tab & 63u) != 0) return FMSW_ERR_ARGS;
    if (tab_len < fmsw_sim_table_floats(n)) return FMSW_ERR_WORKSPACE;
    /* rows are the inner loop, so the compiler can give the 16 rows of a slice vector lanes: entry (p, v) of row r
       is +0, then + (bit 3 - t of v set ? +qp[r][4p + t] : -qp[r][4p + t]) for t = 0..3, the same additions in the
       same order for every row; rows past n read +0 and are then written as +0 */
    const int ns = (n + SIM_R - 1) / SIM_R;
    float pos[4][SIM_R], neg[4][SIM_R];
    for (int s = 0; s < ns; s++) {
        const int rn = n - s * SIM_R < SIM_R ? n - s * SIM_R : SIM_R;
        for (int p = 0; p < 16; p++) {
            for (int r = 0; r < SIM_R; r++)
                for (int t = 0; t < 4; t++) {
                    const float x = r < rn ? qp[((size_t)s * SIM_R + (size_t)r) * 64 + 4 * (size_t)p + (size_t)t]
                                           : 0.0f;
                    pos[t][r] = x;
                    neg[t][r] = -x;
                }
            for (int v = 0; v < 16; v++) {
                const float *a0 = (v & 8) ? pos[0] : neg[0], *a1 = (v & 4) ? pos[1] : neg[1];
                const float *a2 = (v & 2) ? pos[2] : neg[2], *a3 = (v & 1) ? pos[3] : neg[3];
                float *e = tab + (((size_t)s * 16 + (size_t)p) * 16 + (size_t)v) * SIM_R;
                for (int r = 0; r < SIM_R; r++) {
                    float acc = 0.0f;
                    acc += a0[r];
                    acc += a1[r];
                    acc += a2[r];
                    acc += a3[r];
                    e[r] = acc;
                }
                for (int r = rn; r < SIM_R; r++) e[r] = 0.0f;
            }
        }
    }
    return FMSW_OK;
}

FMSW_API size_t fmsw_sim_fill_ints(int64_t mmax) { return mmax > 0 ? (size_t)16 * (size_t)mmax : 0; }

/* one pair: sim S [n, m] row-major (row stride ld); off: int32 [16 m], the byte offset in a slice of column j's
   entry at nibble position p, off[16 j + p] = ((16 p + nib_p) * 16 floats) * 4, computed once per pair */
static inline void sim_offsets(const uint8_t *codes, int m, int32_t *off)
{
    for (int j = 0; j < m; j++)
        for (int b = 0; b < 8; b++) {
            off[16 * (size_t)j + 2 * b] = ((2 * b) * 16 + (codes[8 * (size_t)j + b] >> 4)) * 64;
            off[16 * (size_t)j + 2 * b + 1] = ((2 * b + 1) * 16 + (codes[8 * (size_t)j + b] & 15)) * 64;
        }
}

#if VL == 8
/* AVX2 (the prototype's fill): 16 rows x 8 columns per step as two 8-row vectors per column, then two 8 x 8
   transposes into row-major stores */
static inline void sim_tr8(__m256 *c)
{
    __m256 t0 = _mm256_unpacklo_ps(c[0], c[1]), t1 = _mm256_unpackhi_ps(c[0], c[1]);
    __m256 t2 = _mm256_unpacklo_ps(c[2], c[3]), t3 = _mm256_unpackhi_ps(c[2], c[3]);
    __m256 t4 = _mm256_unpacklo_ps(c[4], c[5]), t5 = _mm256_unpackhi_ps(c[4], c[5]);
    __m256 t6 = _mm256_unpacklo_ps(c[6], c[7]), t7 = _mm256_unpackhi_ps(c[6], c[7]);
    __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    c[0] = _mm256_permute2f128_ps(u0, u4, 0x20); c[1] = _mm256_permute2f128_ps(u1, u5, 0x20);
    c[2] = _mm256_permute2f128_ps(u2, u6, 0x20); c[3] = _mm256_permute2f128_ps(u3, u7, 0x20);
    c[4] = _mm256_permute2f128_ps(u0, u4, 0x31); c[5] = _mm256_permute2f128_ps(u1, u5, 0x31);
    c[6] = _mm256_permute2f128_ps(u2, u6, 0x31); c[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
}

static inline void sim_store8(float *S, int64_t ld, const __m256 *rows, int nrow, int ncol)
{
    if (ncol == 8) {
        for (int r = 0; r < nrow; r++) _mm256_storeu_ps(S + (int64_t)r * ld, rows[r]);
    } else {
        float tmp[8] __attribute__((aligned(32)));
        for (int r = 0; r < nrow; r++) {
            _mm256_store_ps(tmp, rows[r]);
            for (int x = 0; x < ncol; x++) S[(int64_t)r * ld + x] = tmp[x];
        }
    }
}

static void sim_pair(const float *tab, int n, const uint8_t *codes, int m, float *S, int64_t ld, int32_t *off)
{
    sim_offsets(codes, m, off);
    const int ns = (n + SIM_R - 1) / SIM_R;
    for (int s = 0; s < ns; s++) {
        const char *T = (const char *)(tab + (size_t)s * SIM_SLICE);
        const int nrow = n - 16 * s < 16 ? n - 16 * s : 16;
        float *Ss = S + (int64_t)(16 * s) * ld;
        for (int j0 = 0; j0 < m; j0 += 8) {
            const int ncol = m - j0 < 8 ? m - j0 : 8;
            __m256 lo[8], hi[8];
            for (int x = 0; x < 8; x++) {
                const int32_t *o = off + 16 * (size_t)(j0 + (x < ncol ? x : 0));
                __m256 a = _mm256_load_ps((const float *)(T + o[0]));
                __m256 b = _mm256_load_ps((const float *)(T + o[0] + 32));
                for (int p = 1; p < 16; p++) {
                    a = _mm256_add_ps(a, _mm256_load_ps((const float *)(T + o[p])));
                    b = _mm256_add_ps(b, _mm256_load_ps((const float *)(T + o[p] + 32)));
                }
                lo[x] = a; hi[x] = b;
            }
            sim_tr8(lo);
            sim_store8(Ss + j0, ld, lo, nrow < 8 ? nrow : 8, ncol);
            if (nrow > 8) { sim_tr8(hi); sim_store8(Ss + 8 * ld + j0, ld, hi, nrow - 8, ncol); }
        }
    }
}
#else
/* sse2, neon, generic: 16 rows x 4 columns per step as four 4-row vectors per column, then four 4 x 4 transposes */
static inline void sim_tr4(f4 *c)
{
    const f4 t0 = __builtin_shufflevector(c[0], c[1], 0, 4, 1, 5), t1 = __builtin_shufflevector(c[0], c[1], 2, 6, 3, 7);
    const f4 t2 = __builtin_shufflevector(c[2], c[3], 0, 4, 1, 5), t3 = __builtin_shufflevector(c[2], c[3], 2, 6, 3, 7);
    c[0] = __builtin_shufflevector(t0, t2, 0, 1, 4, 5); c[1] = __builtin_shufflevector(t0, t2, 2, 3, 6, 7);
    c[2] = __builtin_shufflevector(t1, t3, 0, 1, 4, 5); c[3] = __builtin_shufflevector(t1, t3, 2, 3, 6, 7);
}

static void sim_pair(const float *tab, int n, const uint8_t *codes, int m, float *S, int64_t ld, int32_t *off)
{
    sim_offsets(codes, m, off);
    const int ns = (n + SIM_R - 1) / SIM_R;
    for (int s = 0; s < ns; s++) {
        const char *T = (const char *)(tab + (size_t)s * SIM_SLICE);
        const int nrow = n - 16 * s < 16 ? n - 16 * s : 16;
        float *Ss = S + (int64_t)(16 * s) * ld;
        for (int j0 = 0; j0 < m; j0 += 4) {
            const int ncol = m - j0 < 4 ? m - j0 : 4;
            f4 c[4][4];                              /* c[g][x]: rows 4g..4g+3 of column j0 + x */
            for (int x = 0; x < 4; x++) {
                const int32_t *o = off + 16 * (size_t)(j0 + (x < ncol ? x : 0));
                const float *e = (const float *)(T + o[0]);
                f4 a0 = ld4(e), a1 = ld4(e + 4), a2 = ld4(e + 8), a3 = ld4(e + 12);
                for (int p = 1; p < 16; p++) {
                    e = (const float *)(T + o[p]);
                    a0 += ld4(e); a1 += ld4(e + 4); a2 += ld4(e + 8); a3 += ld4(e + 12);
                }
                c[0][x] = a0; c[1][x] = a1; c[2][x] = a2; c[3][x] = a3;
            }
            for (int g = 0; g < 4 && 4 * g < nrow; g++) {
                sim_tr4(c[g]);                       /* c[g][r]: row 4g + r, columns j0..j0+3 */
                const int nr = nrow - 4 * g < 4 ? nrow - 4 * g : 4;
                float *Sg = Ss + (int64_t)(4 * g) * ld + j0;
                if (ncol == 4) {
                    for (int r = 0; r < nr; r++) st4(Sg + (int64_t)r * ld, c[g][r]);
                } else {
                    for (int r = 0; r < nr; r++)
                        for (int x = 0; x < ncol; x++) Sg[(int64_t)r * ld + x] = c[g][r][x];
                }
            }
        }
    }
}
#endif

FMSW_API int fmsw_sim_fill(const float *tab, int n, const uint8_t *codes, int64_t rows, const int64_t *starts,
                           const int32_t *m, int K, float *sim, const int64_t *pair_off, int32_t *ows,
                           size_t ows_len)
{
    if (n < 1 || n > FMSW_MAX_LEN || K < 0 || rows < 0) return FMSW_ERR_ARGS;
    if (K == 0) return FMSW_OK;
    if (!tab || !codes || !starts || !m || !sim || !pair_off || ((uintptr_t)tab & 63u) != 0) return FMSW_ERR_ARGS;
    int64_t mmax = 0;
    for (int k = 0; k < K; k++) {
        if (m[k] < 0 || m[k] > FMSW_MAX_LEN || starts[k] < 0 || starts[k] > rows - m[k] || pair_off[k] < 0)
            return FMSW_ERR_ARGS;
        if (m[k] > 0 && ((uintptr_t)(sim + pair_off[k]) & 63u) != 0) return FMSW_ERR_ARGS;
        if (m[k] > mmax) mmax = m[k];
    }
    if (mmax > 0 && (!ows || ows_len < fmsw_sim_fill_ints(mmax))) return FMSW_ERR_WORKSPACE;
    for (int k = 0; k < K; k++)
        if (m[k] > 0)
            sim_pair(tab, n, codes + (size_t)starts[k] * 8, m[k], sim + pair_off[k], m[k], ows);
    return FMSW_OK;
}

/* ------------------------------------------------------------------------------------------------ */
/* S7 rowcol z coefficients: research rowcol_coef_f32 with the 4-lane order on every ISA, int64       */
/* strides (negative = reversed view) and the degenerate rule.                                        */
/*   on return ra = a_i, rc = c_i, cb = b_j, cd = d_j with z_ij - offset = s_ij (a_i + b_j) - (c_i + d_j) */
/* ------------------------------------------------------------------------------------------------ */
#define DEGEN_SD 1e-6
static void rowcol_coef4(const float *sim, int n, int m, int64_t ld, float offset,
                         float *ra, float *rc, float *cb, float *cd)
{
    /* pass 1: means (ra <- row mean, cb <- column sum); 4 rows per sweep */
    for (int j = 0; j < m; j++) cb[j] = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float *s0 = sim + (ptrdiff_t)i * ld, *s1 = s0 + ld, *s2 = s1 + ld, *s3 = s2 + ld;
        f4 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
        int j = 0;
#if VL == 8
        for (; j + 8 <= m; j += 8) {
            const f8 v0 = ld8(s0 + j), v1 = ld8(s1 + j), v2 = ld8(s2 + j), v3 = ld8(s3 + j);
            a0 += lo4(v0); a1 += lo4(v1); a2 += lo4(v2); a3 += lo4(v3);
            a0 += hi4(v0); a1 += hi4(v1); a2 += hi4(v2); a3 += hi4(v3);
            st8(cb + j, ld8(cb + j) + ((v0 + v1) + (v2 + v3)));
        }
#endif
        for (; j + 4 <= m; j += 4) {
            f4 v0 = ld4(s0 + j), v1 = ld4(s1 + j), v2 = ld4(s2 + j), v3 = ld4(s3 + j);
            a0 += v0; a1 += v1; a2 += v2; a3 += v3;
            st4(cb + j, ld4(cb + j) + ((v0 + v1) + (v2 + v3)));
        }
        float r0 = hsum4(a0), r1 = hsum4(a1), r2 = hsum4(a2), r3 = hsum4(a3);
        for (; j < m; j++) { r0 += s0[j]; r1 += s1[j]; r2 += s2[j]; r3 += s3[j]; cb[j] += (s0[j] + s1[j]) + (s2[j] + s3[j]); }
        ra[i] = (float)((double)r0 / m); ra[i + 1] = (float)((double)r1 / m);
        ra[i + 2] = (float)((double)r2 / m); ra[i + 3] = (float)((double)r3 / m);
    }
    for (; i < n; i++) {
        const float *s = sim + (ptrdiff_t)i * ld;
        f4 acc = {0};
        int j = 0;
#if VL == 8
        for (; j + 8 <= m; j += 8) {
            const f8 v = ld8(s + j);
            acc += lo4(v); acc += hi4(v);
            st8(cb + j, ld8(cb + j) + v);
        }
#endif
        for (; j + 4 <= m; j += 4) { f4 v = ld4(s + j); acc += v; st4(cb + j, ld4(cb + j) + v); }
        float r = hsum4(acc);
        for (; j < m; j++) { r += s[j]; cb[j] += s[j]; }
        ra[i] = (float)((double)r / m);
    }
    const float inv_n = (float)(1.0 / n);
    for (int j = 0; j < m; j++) cb[j] *= inv_n;
    /* pass 2: squared deviations (rc <- row sum, cd <- column sum) */
    for (int j = 0; j < m; j++) cd[j] = 0.0f;
    i = 0;
    for (; i + 4 <= n; i += 4) {
        const float *s0 = sim + (ptrdiff_t)i * ld, *s1 = s0 + ld, *s2 = s1 + ld, *s3 = s2 + ld;
        const f4 m0 = bc4(ra[i]), m1 = bc4(ra[i + 1]), m2 = bc4(ra[i + 2]), m3 = bc4(ra[i + 3]);
        f4 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
        int j = 0;
#if VL == 8
        const f8 w0 = bc8(ra[i]), w1 = bc8(ra[i + 1]), w2 = bc8(ra[i + 2]), w3 = bc8(ra[i + 3]);
        for (; j + 8 <= m; j += 8) {
            const f8 v0 = ld8(s0 + j), v1 = ld8(s1 + j), v2 = ld8(s2 + j), v3 = ld8(s3 + j);
            const f8 d0 = v0 - w0, d1 = v1 - w1, d2 = v2 - w2, d3 = v3 - w3;
            const f8 q0 = d0 * d0, q1 = d1 * d1, q2 = d2 * d2, q3 = d3 * d3;
            a0 += lo4(q0); a1 += lo4(q1); a2 += lo4(q2); a3 += lo4(q3);
            a0 += hi4(q0); a1 += hi4(q1); a2 += hi4(q2); a3 += hi4(q3);
            const f8 mc = ld8(cb + j);
            const f8 e0 = v0 - mc, e1 = v1 - mc, e2 = v2 - mc, e3 = v3 - mc;
            st8(cd + j, ld8(cd + j) + ((e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3)));
        }
#endif
        for (; j + 4 <= m; j += 4) {
            f4 v0 = ld4(s0 + j), v1 = ld4(s1 + j), v2 = ld4(s2 + j), v3 = ld4(s3 + j);
            f4 d0 = v0 - m0, d1 = v1 - m1, d2 = v2 - m2, d3 = v3 - m3;
            a0 += d0 * d0; a1 += d1 * d1; a2 += d2 * d2; a3 += d3 * d3;
            f4 mc = ld4(cb + j);
            f4 e0 = v0 - mc, e1 = v1 - mc, e2 = v2 - mc, e3 = v3 - mc;
            st4(cd + j, ld4(cd + j) + ((e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3)));
        }
        float r0 = hsum4(a0), r1 = hsum4(a1), r2 = hsum4(a2), r3 = hsum4(a3);
        for (; j < m; j++) {
            float d0 = s0[j] - ra[i], d1 = s1[j] - ra[i + 1], d2 = s2[j] - ra[i + 2], d3 = s3[j] - ra[i + 3];
            r0 += d0 * d0; r1 += d1 * d1; r2 += d2 * d2; r3 += d3 * d3;
            float e0 = s0[j] - cb[j], e1 = s1[j] - cb[j], e2 = s2[j] - cb[j], e3 = s3[j] - cb[j];
            cd[j] += (e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3);
        }
        rc[i] = r0; rc[i + 1] = r1; rc[i + 2] = r2; rc[i + 3] = r3;
    }
    for (; i < n; i++) {
        const float *s = sim + (ptrdiff_t)i * ld;
        const float mr = ra[i];
        const f4 vmr = bc4(mr);
        f4 acc = {0};
        int j = 0;
#if VL == 8
        const f8 wmr = bc8(mr);
        for (; j + 8 <= m; j += 8) {
            const f8 v = ld8(s + j);
            const f8 dr = v - wmr, dc = v - ld8(cb + j), q = dr * dr;
            acc += lo4(q); acc += hi4(q);
            st8(cd + j, ld8(cd + j) + dc * dc);
        }
#endif
        for (; j + 4 <= m; j += 4) {
            f4 v = ld4(s + j);
            f4 dr = v - vmr, dc = v - ld4(cb + j);
            acc += dr * dr;
            st4(cd + j, ld4(cd + j) + dc * dc);
        }
        float r = hsum4(acc);
        for (; j < m; j++) { float dr = s[j] - mr, dc = s[j] - cb[j]; r += dr * dr; cd[j] += dc * dc; }
        rc[i] = r;
    }
    /* coefficients; S7: a degenerate row (column) contributes exactly 0 */
    for (int k = 0; k < n; k++) {
        const double sd = sqrt((double)rc[k] / m);
        if (sd < DEGEN_SD) { ra[k] = 0.0f; rc[k] = 0.0f; continue; }
        const double a = 0.5 / (sd + 1e-8);
        rc[k] = (float)(a * ra[k]);
        ra[k] = (float)a;
    }
    for (int j = 0; j < m; j++) {
        const double sd = sqrt((double)cd[j] / n);
        if (sd < DEGEN_SD) { cb[j] = 0.0f; cd[j] = offset; continue; }
        const double b = 0.5 / (sd + 1e-8);
        cd[j] = (float)(b * cb[j] + offset);
        cb[j] = (float)b;
    }
}

/* ------------------------------------------------------------------------------------------------ */
/* traceback over the strip-major flag layout (research, unchanged): writes the path in FORWARD order */
/* ------------------------------------------------------------------------------------------------ */
static inline uint8_t flag_strip(const uint8_t *fl, int m, int i, int j)
{
    if (i <= 0 || j <= 0) return F_ST;          /* row 0 / column 0: H -> V -> start */
    const int T = m + WS;
    const int s = (i - 1) / WS, r = (i - 1) % WS;
    return fl[((size_t)s * T + (size_t)(j + r)) * WS + r];
}

static int traceback(const uint8_t *fl, int m, int bi, int bj, int32_t *path)
{
    int i = bi, j = bj, k = 0;
    int state = 0; /* 0 H, 1 V, 2 M, 3 X, 4 Y */
    for (;;) {
        uint8_t f = flag_strip(fl, m, i, j);
        if (state == 0) {
            state = (f & F_HY) ? 4 : 1;
        } else if (state == 1) {
            if (f & F_ST) break;
            state = (f & F_VX) ? 3 : 2;
        } else if (state == 2) {
            path[2 * k] = i - 1; path[2 * k + 1] = j - 1; k++;
            i--; j--; state = 0;
        } else if (state == 3) {
            path[2 * k] = i - 1; path[2 * k + 1] = -1; k++;
            state = (f & F_XE) ? 3 : 0;
            i--;
        } else {
            path[2 * k] = -1; path[2 * k + 1] = j - 1; k++;
            state = (f & F_YE) ? 4 : 1;
            j--;
        }
    }
    for (int a = 0, b = k - 1; a < b; a++, b--) {   /* built end -> start; reversed here, once */
        int32_t t0 = path[2 * a], t1 = path[2 * a + 1];
        path[2 * a] = path[2 * b]; path[2 * a + 1] = path[2 * b + 1];
        path[2 * b] = t0; path[2 * b + 1] = t1;
    }
    return k;
}

/* ------------------------------------------------------------------------------------------------ */
/* anti-diagonal strip DP (research; row stride int64, may be negative)                              */
/*   strip s covers rows i0 = 1 + 16 s .. i0 + 15; lane r (vector r / VL, element r % VL) of step t  */
/*   holds cell (i0 + r, t - r). up = lane r-1 of step t-1 (lane 0: row i0-1, Hrow/Xrow), diag =     */
/*   lane r-1 of step t-2 (= the previous step's 'up' vector), left = lane r of step t-1.             */
/*   No masks: virtual cells left of column 1 reproduce the boundary (H = V = 0); virtual cells right */
/*   of column m / below row n score BIG_NEG and can never beat the strict running best.              */
/*   Workspace (floats): Hrow, Xrow [m + WS + 1] each, Sv [(m + WS + 4) WS], P [WS PADW(m)]; Sv and P */
/*   start on 64-byte boundaries (align64f).                                                         */
/*   Flags (traceback): strip-major [nstrips][m + WS][WS] bytes.                                     */
/* ------------------------------------------------------------------------------------------------ */
#define BIG_NEG (-1e30f)
#define PADW(m) ((m) + 48)
#define ALIGN_SLACK 16   /* floats: up to 15 skipped to start an array on a 64-byte boundary */

/* the first 64-byte boundary at or after p: the vector arrays of the workspace (Sv, P, cb, cd) start there, whatever
   n, m and the caller's buffer address, so their 16- and 32-byte vectors never straddle a cache line (layout only:
   no value depends on where the workspace arrays are) */
static inline float *align64f(float *p) { return (float *)(((uintptr_t)p + 63u) & ~(uintptr_t)63u); }

static size_t ad_ws_floats(int64_t m)
{
    const size_t mm = (size_t)m;
    return 2 * (mm + WS + 1) + (mm + WS + 4) * WS + (size_t)WS * (mm + 48) + 64 + 2 * ALIGN_SLACK;
}

FMSW_API size_t fmsw_ws_floats(int n, int64_t mmax)
{
    if (n < 0) n = 0;
    if (mmax < 0) mmax = 0;
    return 2 * ((size_t)n + (size_t)mmax) + 3 * ALIGN_SLACK + ad_ws_floats(mmax);
}

/* the pair drivers' workspace: ra, rc [n] at ws, then cb, cd [mmax] and the DP workspace, each from a 64-byte
   boundary (fmsw_ws_floats counts the slack) */
static void ws_layout(float *ws, int n, int64_t mmax, float **ra, float **rc, float **cb, float **cd, float **dws)
{
    *ra = ws;
    *rc = ws + n;
    *cb = align64f(ws + 2 * (size_t)n);
    *cd = align64f(*cb + (size_t)mmax);
    *dws = align64f(*cd + (size_t)mmax);
}

FMSW_API size_t fmsw_flag_bytes(int n, int64_t mmax)
{
    if (n < 0) n = 0;
    if (mmax < 0) mmax = 0;
    return (size_t)((n + WS - 1) / WS) * ((size_t)mmax + WS) * WS;
}

/* Sv[t WS + r] = score of cell (i0 + r, t - r), t = 0 .. T + 3 (T = m + WS): 0 for columns <= 0, BIG_NEG for
   columns > m or rows > n. Rows are staged with the z transform into padded buffers, then 4 rows x 4 steps are moved
   per 4x4 register transpose: row r's values for steps t0..t0+3 are the contiguous P[r][15 + t0 - r .. 18 + t0 - r]. */
static void interleave_strip(const float *S, int n, int m, int64_t ld, int i0,
                             const float *ra, const float *rc, const float *cb, const float *cd,
                             float *P, float *Sv)
{
    const int PW = PADW(m);
    const int T = m + WS;
    const f4 z4 = {0, 0, 0, 0};
    for (int r = 0; r < WS; r++) {
        float *pr = P + (size_t)r * PW;
        const int i = i0 + r;
        st4(pr, z4); st4(pr + 4, z4); st4(pr + 8, z4); st4(pr + 12, z4);
        float *d = pr + 16;
        int c = 0;
        if (i <= n) {
            const float *s = S + (ptrdiff_t)(i - 1) * ld;
            const float a = ra[i - 1], cc = rc[i - 1];
            const f4 a4 = {a, a, a, a}, c4 = {cc, cc, cc, cc};
#if VL == 8
            const f8 a8 = bc8(a), c8 = bc8(cc);
            for (; c + 8 <= m; c += 8) st8(d + c, ld8(s + c) * (a8 + ld8(cb + c)) - (c8 + ld8(cd + c)));
#endif
            for (; c + 4 <= m; c += 4) st4(d + c, ld4(s + c) * (a4 + ld4(cb + c)) - (c4 + ld4(cd + c)));
            for (; c < m; c++) d[c] = s[c] * (a + cb[c]) - (cc + cd[c]);
        }
        for (; c < PW - 16; c++) d[c] = BIG_NEG;
    }
    int t1 = 0;                                     /* the first step of the 4-step loop below */
#if VL == 8
    /* steps outer and the four 4-row groups inner, so that each step's 64-byte row of Sv is written whole at once;
       two 4 x 4 transposes per instruction (steps t1..t1+3 in the low halves, t1+4..t1+7 in the high halves). The
       same steps as the 4-step loop (t < T rounded up to 4), the same values. */
    for (; t1 + 4 < T; t1 += 8) {
        for (int g = 0; g < WS / 4; g++) {
            const float *p0 = P + (size_t)(4 * g) * PW + 15 - 4 * g + t1;
            const float *p1 = p0 + PW - 1, *p2 = p1 + PW - 1, *p3 = p2 + PW - 1;
            float *out = Sv + (size_t)t1 * WS + 4 * g;
            const f8 R0 = ld8(p0), R1 = ld8(p1), R2 = ld8(p2), R3 = ld8(p3);
            const f8 a0 = __builtin_shufflevector(R0, R1, 0, 8, 1, 9, 4, 12, 5, 13);
            const f8 a1 = __builtin_shufflevector(R0, R1, 2, 10, 3, 11, 6, 14, 7, 15);
            const f8 a2 = __builtin_shufflevector(R2, R3, 0, 8, 1, 9, 4, 12, 5, 13);
            const f8 a3 = __builtin_shufflevector(R2, R3, 2, 10, 3, 11, 6, 14, 7, 15);
            const f8 o0 = __builtin_shufflevector(a0, a2, 0, 1, 8, 9, 4, 5, 12, 13);
            const f8 o1 = __builtin_shufflevector(a0, a2, 2, 3, 10, 11, 6, 7, 14, 15);
            const f8 o2 = __builtin_shufflevector(a1, a3, 0, 1, 8, 9, 4, 5, 12, 13);
            const f8 o3 = __builtin_shufflevector(a1, a3, 2, 3, 10, 11, 6, 7, 14, 15);
            st4(out + 0 * WS, lo4(o0)); st4(out + 4 * WS, hi4(o0));
            st4(out + 1 * WS, lo4(o1)); st4(out + 5 * WS, hi4(o1));
            st4(out + 2 * WS, lo4(o2)); st4(out + 6 * WS, hi4(o2));
            st4(out + 3 * WS, lo4(o3)); st4(out + 7 * WS, hi4(o3));
        }
    }
#endif
    for (int g = 0; g < WS / 4; g++) {
        const float *p0 = P + (size_t)(4 * g + 0) * PW + 15 - (4 * g + 0);
        const float *p1 = P + (size_t)(4 * g + 1) * PW + 15 - (4 * g + 1);
        const float *p2 = P + (size_t)(4 * g + 2) * PW + 15 - (4 * g + 2);
        const float *p3 = P + (size_t)(4 * g + 3) * PW + 15 - (4 * g + 3);
        float *out = Sv + 4 * g;
        for (int t0 = t1; t0 < T; t0 += 4) {
            const f4 R0 = ld4(p0 + t0), R1 = ld4(p1 + t0), R2 = ld4(p2 + t0), R3 = ld4(p3 + t0);
            const f4 a0 = __builtin_shufflevector(R0, R1, 0, 4, 1, 5), a1 = __builtin_shufflevector(R0, R1, 2, 6, 3, 7);
            const f4 a2 = __builtin_shufflevector(R2, R3, 0, 4, 1, 5), a3 = __builtin_shufflevector(R2, R3, 2, 6, 3, 7);
            st4(out + (size_t)(t0 + 0) * WS, __builtin_shufflevector(a0, a2, 0, 1, 4, 5));
            st4(out + (size_t)(t0 + 1) * WS, __builtin_shufflevector(a0, a2, 2, 3, 6, 7));
            st4(out + (size_t)(t0 + 2) * WS, __builtin_shufflevector(a1, a3, 0, 1, 4, 5));
            st4(out + (size_t)(t0 + 3) * WS, __builtin_shufflevector(a1, a3, 2, 3, 6, 7));
        }
    }
}

static inline __attribute__((always_inline))
float ad_core(const float *S, int n, int m, int64_t ld,
              const float *ra, const float *rc, const float *cb, const float *cd,
              float go, float ge, float *ws, uint8_t *fl, const int tb, int *bi_out, int *bj_out)
{
    const float NINF = -INFINITY;
    const int T = m + WS;                                   /* steps t = 0 .. T - 1 per strip (0 unused) */
    float *Hrow = ws, *Xrow = ws + (m + WS + 1);
    float *Sv = align64f(ws + 2 * ((size_t)m + WS + 1));
    float *P = align64f(Sv + ((size_t)m + WS + 4) * WS);
    for (int j = 0; j <= m + WS; j++) { Hrow[j] = 0.0f; Xrow[j] = NINF; }
    float best = 0.0f;
    int bi = 0, bj = 0;
    const vf vgo = vbc(go), vge = vbc(ge), zero = {0}, ninf = vbc(NINF);
    const vi lanes = LANES;
    const int nstrip = (n + WS - 1) / WS;
    for (int st = 0; st < nstrip; st++) {
        const int i0 = 1 + st * WS;
        interleave_strip(S, n, m, ld, i0, ra, rc, cb, cd, P, Sv);
        vf H1[NVEC], X1[NVEC], V1[NVEC], Y1[NVEC], HU[NVEC], lbest[NVEC];
        vi lbj[NVEC], tj[NVEC];
        for (int k = 0; k < NVEC; k++) {
            H1[k] = zero; X1[k] = ninf; V1[k] = zero; Y1[k] = ninf; HU[k] = zero;
            lbest[k] = vbc(best);
            lbj[k] = (vi){0} - 1;
            tj[k] = ((vi){0} + (1 - VL * k)) - lanes;          /* column of each lane at t = 1 */
        }
        uint8_t *fs = tb ? fl + (size_t)st * T * WS : NULL;
        for (int t = 1; t < T; t++) {
            const float *sv = Sv + (size_t)t * WS;
            const vf hu0 = vbc(Hrow[t]), xu0 = vbc(Xrow[t]);
#if FLAGS16
            vi fk[NVEC];                                    /* this step's flags, stored at once below */
#endif
            for (int k = NVEC - 1; k >= 0; k--) {
                const vf hup = SHIFTIN(k ? H1[k - 1] : hu0, H1[k]);
                const vf xup = SHIFTIN(k ? X1[k - 1] : xu0, X1[k]);
                const vf hdg = HU[k];
                HU[k] = hup;
                const vf xo = hup - vgo, xe = xup - vge;
                const vf x = vmax(xo, xe);
                const vf mm = hdg + vload(sv + VL * k);
                const vf v0 = vmax(x, mm);
                const vf v = vmax(v0, zero);
                const vf yo = V1[k] - vgo, ye = Y1[k] - vge;
                const vf y = vmax(yo, ye);
                const vf h = vmax(v, y);
                if (tb) {
                    vi f = ((xe > xo) & F_XE) | ((x > mm) & F_VX) | ((v0 <= zero) & F_ST) | ((ye > yo) & F_YE)
                           | ((y > v) & F_HY);
#if FLAGS16
                    fk[k] = f;
#else
                    vb fb = __builtin_convertvector(f, vb);
                    memcpy(fs + (size_t)t * WS + VL * k, &fb, VL);
#endif
                }
                const vi gt = h > lbest[k];
                lbest[k] = vmax(lbest[k], h);
                lbj[k] = vsel_i(gt, tj[k], lbj[k]);
                tj[k] += 1;
                H1[k] = h; X1[k] = x; V1[k] = v; Y1[k] = y;
            }
#if FLAGS16
            if (tb) flags_store16(fs + (size_t)t * WS, fk);
#endif
            /* bottom row of the strip -> row above the next strip (index 0 is a dump slot) */
            int jl = t - (WS - 1);
            jl = jl > 0 ? jl : 0;
            Hrow[jl] = H1[NVEC - 1][VL - 1];
            Xrow[jl] = X1[NVEC - 1][VL - 1];
        }
        for (int r = 0; r < WS && i0 + r <= n; r++) {   /* rows in order; a later row needs a strictly larger H */
            const int k = r / VL, l = r % VL;
            if (lbj[k][l] >= 1 && lbest[k][l] > best) { best = lbest[k][l]; bi = i0 + r; bj = lbj[k][l]; }
        }
    }
    *bi_out = bi; *bj_out = bj;
    return best + 0.0f;                         /* -0 -> +0 (S8) */
}

static float ad_score(const float *S, int n, int m, int64_t ld, const float *ra, const float *rc, const float *cb,
                      const float *cd, float go, float ge, float *ws, int *bi, int *bj)
{
    return ad_core(S, n, m, ld, ra, rc, cb, cd, go, ge, ws, NULL, 0, bi, bj);
}

static float ad_tb(const float *S, int n, int m, int64_t ld, const float *ra, const float *rc, const float *cb,
                   const float *cd, float go, float ge, float *ws, uint8_t *fl, int *bi, int *bj)
{
    return ad_core(S, n, m, ld, ra, rc, cb, cd, go, ge, ws, fl, 1, bi, bj);
}

/* ------------------------------------------------------------------------------------------------ */
/* argument checks shared by the pair drivers                                                        */
/* ------------------------------------------------------------------------------------------------ */
static int check_pairs(const float *sim, int n, const int64_t *pair_off, const int32_t *m, int K, float offset,
                       float go, float ge, int64_t *mmax_out)
{
    if (n < 1 || n > FMSW_MAX_LEN || K < 0) return FMSW_ERR_ARGS;
    if (!isfinite(offset) || !isfinite(go) || !isfinite(ge) || !(go >= ge && ge >= 0.0f)) return FMSW_ERR_ARGS;
    if (K > 0 && (!sim || !pair_off || !m)) return FMSW_ERR_ARGS;
    int64_t mmax = 0;
    for (int k = 0; k < K; k++) {
        if (m[k] < 0 || m[k] > FMSW_MAX_LEN || pair_off[k] < 0) return FMSW_ERR_ARGS;
        if (m[k] > 0 && ((uintptr_t)(sim + pair_off[k]) & 63u) != 0) return FMSW_ERR_ARGS;
        if (m[k] > mmax) mmax = m[k];
    }
    *mmax_out = mmax;
    return FMSW_OK;
}

/* ------------------------------------------------------------------------------------------------ */
/* S9 score-only S_f and S_r; S_r reads the row-reversed view of the same per-pair matrix            */
/* ------------------------------------------------------------------------------------------------ */
FMSW_API int fmsw_score_fwd_rev(const float *sim, int n, const int64_t *pair_off, const int32_t *m, int K,
                                float offset, float go, float ge, float *s_fwd, float *s_rev, float *ws,
                                size_t ws_len)
{
    int64_t mmax = 0;
    int st = check_pairs(sim, n, pair_off, m, K, offset, go, ge, &mmax);
    if (st) return st;
    if (K > 0 && (!s_fwd || !s_rev || !ws)) return FMSW_ERR_ARGS;
    if (K > 0 && ws_len < fmsw_ws_floats(n, mmax)) return FMSW_ERR_WORKSPACE;
    float *ra, *rc, *cb, *cd, *dws;
    ws_layout(ws, n, mmax, &ra, &rc, &cb, &cd, &dws);
    for (int k = 0; k < K; k++) {
        const int mk = m[k];
        int bi, bj;
        if (mk == 0) { s_fwd[k] = s_rev[k] = 0.0f; continue; }
        const float *fwd = sim + pair_off[k];
        const float *rev = fwd + (ptrdiff_t)(n - 1) * mk;          /* last row; stride -m */
        rowcol_coef4(fwd, n, mk, mk, offset, ra, rc, cb, cd);
        s_fwd[k] = ad_score(fwd, n, mk, mk, ra, rc, cb, cd, go, ge, dws, &bi, &bj);
        rowcol_coef4(rev, n, mk, -(int64_t)mk, offset, ra, rc, cb, cd);
        s_rev[k] = ad_score(rev, n, mk, -(int64_t)mk, ra, rc, cb, cd, go, ge, dws, &bi, &bj);
    }
    return FMSW_OK;
}

/* ------------------------------------------------------------------------------------------------ */
/* forward DP, optional traceback (research swz_ad_batch_f32 with per-pair matrices)                 */
/* ------------------------------------------------------------------------------------------------ */
FMSW_API int fmsw_align(const float *sim, int n, const int64_t *pair_off, const int32_t *m, int K, float offset,
                        float go, float ge, int traceback_on, float *scores, int32_t *ends, int32_t *path_buf,
                        size_t path_cap, int64_t *path_off, float *ws, size_t ws_len, uint8_t *flags,
                        size_t flags_len)
{
    int64_t mmax = 0;
    int st = check_pairs(sim, n, pair_off, m, K, offset, go, ge, &mmax);
    if (st) return st;
    if (K > 0 && (!scores || !ends || !ws)) return FMSW_ERR_ARGS;
    if (traceback_on && (!path_off || (K > 0 && (!path_buf || !flags)))) return FMSW_ERR_ARGS;
    if (K > 0 && ws_len < fmsw_ws_floats(n, mmax)) return FMSW_ERR_WORKSPACE;
    if (traceback_on && K > 0 && flags_len < fmsw_flag_bytes(n, mmax)) return FMSW_ERR_WORKSPACE;
    float *ra, *rc, *cb, *cd, *dws;
    ws_layout(ws, n, mmax, &ra, &rc, &cb, &cd, &dws);
    int64_t po = 0;
    if (path_off) path_off[0] = 0;
    for (int k = 0; k < K; k++) {
        const int mk = m[k];
        int bi = 0, bj = 0, plen = 0;
        float sc = 0.0f;
        if (mk > 0) {
            const float *fwd = sim + pair_off[k];
            if (traceback_on && (size_t)po + (size_t)n + (size_t)mk > path_cap) return FMSW_ERR_WORKSPACE;
            rowcol_coef4(fwd, n, mk, mk, offset, ra, rc, cb, cd);
            if (traceback_on) {
                sc = ad_tb(fwd, n, mk, mk, ra, rc, cb, cd, go, ge, dws, flags, &bi, &bj);
                plen = traceback(flags, mk, bi, bj, path_buf + 2 * po);
            } else {
                sc = ad_score(fwd, n, mk, mk, ra, rc, cb, cd, go, ge, dws, &bi, &bj);
            }
        }
        scores[k] = sc;
        ends[2 * k] = bi; ends[2 * k + 1] = bj;
        po += plen;
        if (path_off) path_off[k + 1] = po;
    }
    return FMSW_OK;
}

/* Block b's pairs: *k0 the first, *K how many; status 2 for a range that is none. */
static int block_pairs(const int64_t *blocks, int b, int64_t *k0, int *K)
{
    const int64_t count = blocks[2 * b + 1] - blocks[2 * b];
    if (blocks[2 * b] < 0 || count < 0 || count > INT32_MAX) return FMSW_ERR_ARGS;
    *k0 = blocks[2 * b];
    *K = (int)count;
    return FMSW_OK;
}

FMSW_API int fmsw_score_blocks(const float *tab, int n, const uint8_t *codes, int64_t rows, const int64_t *starts,
                               const int32_t *m, const int64_t *pair_off, const int64_t *blocks, int B, float offset,
                               float go, float ge, float *sim, int32_t *ows, size_t ows_len, float *ws, size_t ws_len,
                               float *s_fwd, float *s_rev)
{
    if (B < 0 || (B > 0 && (!starts || !m || !pair_off || !blocks || !s_fwd || !s_rev))) return FMSW_ERR_ARGS;
    for (int b = 0; b < B; b++) {
        int64_t k0;
        int K, st = block_pairs(blocks, b, &k0, &K);
        if (!st) st = fmsw_sim_fill(tab, n, codes, rows, starts + k0, m + k0, K, sim, pair_off + k0, ows, ows_len);
        if (!st) st = fmsw_score_fwd_rev(sim, n, pair_off + k0, m + k0, K, offset, go, ge, s_fwd + k0, s_rev + k0, ws,
                                         ws_len);
        if (st) return st;
    }
    return FMSW_OK;
}

FMSW_API int fmsw_align_blocks(const float *tab, int n, const uint8_t *codes, int64_t rows, const int64_t *starts,
                               const int32_t *m, const int64_t *pair_off, const int64_t *blocks, int B, float offset,
                               float go, float ge, int traceback_on, float *sim, int32_t *ows, size_t ows_len,
                               float *ws, size_t ws_len, uint8_t *flags, size_t flags_len, float *scores, int32_t *ends,
                               int32_t *path_buf, size_t path_cap, int64_t *path_off, int64_t *counts)
{
    if (B < 0 || (B > 0 && (!starts || !m || !pair_off || !blocks || !scores || !ends))) return FMSW_ERR_ARGS;
    if (B > 0 && traceback_on && (!path_buf || !path_off || !counts)) return FMSW_ERR_ARGS;
    size_t used = 0;                                            /* path entries written so far */
    for (int b = 0; b < B; b++) {
        int64_t k0;
        int K, st = block_pairs(blocks, b, &k0, &K);
        if (!st) st = fmsw_sim_fill(tab, n, codes, rows, starts + k0, m + k0, K, sim, pair_off + k0, ows, ows_len);
        if (!st) st = fmsw_align(sim, n, pair_off + k0, m + k0, K, offset, go, ge, traceback_on, scores + k0,
                                 ends + 2 * k0, traceback_on ? path_buf + 2 * used : NULL, path_cap - used,
                                 traceback_on ? path_off : NULL, ws, ws_len, flags, flags_len);
        if (st) return st;
        if (traceback_on) {
            for (int k = 0; k < K; k++) counts[k0 + k] = path_off[k + 1] - path_off[k];
            used += (size_t)path_off[K];
        }
    }
    return FMSW_OK;
}

/* ================================================================================================================ */
/* Integer local Smith-Waterman for the BLOSUM62 Stage 2 (DP id fmswi/1): output-equivalent to biotite 1.7.1        */
/* align_optimal(local=True, max_number=1) with affine gaps (the same score, end cell and path; its own tables, not */
/* biotite's). Model, layout and limits: fmsw.h. From a standalone prototype (Farrar striped query profile, lazy F, */
/* 16-bit lanes with a 32-bit redo) validated against biotite; here with a position-specific profile (composition   */
/* bias), a batch entry point, the lazy-F clamp and the two-pass traceback.                                         */
/* ================================================================================================================ */
#if !defined(FMSW_GENERIC) && defined(__ARM_NEON)
#define SWI_VBYTES 16
typedef int16_t swi_v16 __attribute__((vector_size(SWI_VBYTES)));
typedef int32_t swi_v32 __attribute__((vector_size(SWI_VBYTES)));
static inline swi_v16 swi_max16(swi_v16 a, swi_v16 b) { return (swi_v16)vmaxq_s16((int16x8_t)a, (int16x8_t)b); }
static inline swi_v32 swi_max32(swi_v32 a, swi_v32 b) { return (swi_v32)vmaxq_s32((int32x4_t)a, (int32x4_t)b); }
static inline int swi_any16(swi_v16 m) { return vmaxvq_u16((uint16x8_t)m) != 0; }
static inline int swi_any32(swi_v32 m) { return vmaxvq_u32((uint32x4_t)m) != 0; }
#elif !defined(FMSW_GENERIC) && defined(__AVX2__)
#define SWI_VBYTES 32
typedef int16_t swi_v16 __attribute__((vector_size(SWI_VBYTES)));
typedef int32_t swi_v32 __attribute__((vector_size(SWI_VBYTES)));
static inline swi_v16 swi_max16(swi_v16 a, swi_v16 b) { return (swi_v16)_mm256_max_epi16((__m256i)a, (__m256i)b); }
static inline swi_v32 swi_max32(swi_v32 a, swi_v32 b) { return (swi_v32)_mm256_max_epi32((__m256i)a, (__m256i)b); }
static inline int swi_any16(swi_v16 m) { return _mm256_movemask_epi8((__m256i)m) != 0; }
static inline int swi_any32(swi_v32 m) { return _mm256_movemask_epi8((__m256i)m) != 0; }
#elif !defined(FMSW_GENERIC) && (defined(__SSE2__) || defined(__x86_64__))
#define SWI_VBYTES 16
typedef int16_t swi_v16 __attribute__((vector_size(SWI_VBYTES)));
typedef int32_t swi_v32 __attribute__((vector_size(SWI_VBYTES)));
static inline swi_v16 swi_max16(swi_v16 a, swi_v16 b) { return (swi_v16)_mm_max_epi16((__m128i)a, (__m128i)b); }
static inline swi_v32 swi_max32(swi_v32 a, swi_v32 b) { swi_v32 m = (swi_v32)(a > b); return (a & m) | (b & ~m); }
static inline int swi_any16(swi_v16 m) { return _mm_movemask_epi8((__m128i)m) != 0; }
static inline int swi_any32(swi_v32 m) { return _mm_movemask_epi8((__m128i)m) != 0; }
#else
#define SWI_VBYTES 16
typedef int16_t swi_v16 __attribute__((vector_size(SWI_VBYTES)));
typedef int32_t swi_v32 __attribute__((vector_size(SWI_VBYTES)));
static inline swi_v16 swi_max16(swi_v16 a, swi_v16 b) { swi_v16 m = (swi_v16)(a > b); return (a & m) | (b & ~m); }
static inline swi_v32 swi_max32(swi_v32 a, swi_v32 b) { swi_v32 m = (swi_v32)(a > b); return (a & m) | (b & ~m); }
static inline int swi_any16(swi_v16 m) { for (int l = 0; l < SWI_VBYTES / 2; l++) if (m[l]) return 1; return 0; }
static inline int swi_any32(swi_v32 m) { for (int l = 0; l < SWI_VBYTES / 4; l++) if (m[l]) return 1; return 0; }
#endif
#define SWI_L16 (SWI_VBYTES / 2)
#define SWI_L32 (SWI_VBYTES / 4)
typedef uint8_t swi_b16 __attribute__((vector_size(SWI_L16)));
typedef uint8_t swi_b32 __attribute__((vector_size(SWI_L32)));

/* shift by one lane toward higher lanes, x into lane 0 */
#if SWI_L16 == 16
#define SWI_SH16(v, x) __builtin_shufflevector((swi_v16){0} + (int16_t)(x), (v), 0, 16, 17, 18, 19, 20, 21, 22, 23, \
                                               24, 25, 26, 27, 28, 29, 30)
#define SWI_SH32(v, x) __builtin_shufflevector((swi_v32){0} + (int32_t)(x), (v), 0, 8, 9, 10, 11, 12, 13, 14)
#else
#define SWI_SH16(v, x) __builtin_shufflevector((swi_v16){0} + (int16_t)(x), (v), 0, 8, 9, 10, 11, 12, 13, 14)
#define SWI_SH32(v, x) __builtin_shufflevector((swi_v32){0} + (int32_t)(x), (v), 0, 4, 5, 6)
#endif

/* flag bits of one cell */
#define SWI_SRC_G1 1    /* M's predecessor (diagonal) is in state G1 */
#define SWI_SRC_G2 2    /* M's predecessor (diagonal) is in state G2 */
#define SWI_DEAD 4      /* M <= 0 before the clip: a path never passes through this M */
#define SWI_G1X 8       /* G1 extends G1[i, j-1] (else opens from M[i, j-1]) */
#define SWI_G2X 16      /* G2 extends G2[i-1, j] (else opens from M[i-1, j]) */

#define SWI_T int16_t
#define SWI_V swi_v16
#define SWI_L SWI_L16
#define SWI_VB swi_b16
#define SWI_TMIN INT16_MIN
#define SWI_MAX(a, b) swi_max16((a), (b))
#define SWI_ANY(m) swi_any16((SWI_V)(m))
#define SWI_SH1(v, x) SWI_SH16((v), (x))
#define SWI_FN(x) x##_16
#include "fmswi_body.h"
#undef SWI_T
#undef SWI_V
#undef SWI_L
#undef SWI_VB
#undef SWI_TMIN
#undef SWI_MAX
#undef SWI_ANY
#undef SWI_SH1
#undef SWI_FN

#define SWI_T int32_t
#define SWI_V swi_v32
#define SWI_L SWI_L32
#define SWI_VB swi_b32
#define SWI_TMIN INT32_MIN
#define SWI_MAX(a, b) swi_max32((a), (b))
#define SWI_ANY(m) swi_any32((SWI_V)(m))
#define SWI_SH1(v, x) SWI_SH32((v), (x))
#define SWI_FN(x) x##_32
#include "fmswi_body.h"
#undef SWI_T
#undef SWI_V
#undef SWI_L
#undef SWI_VB
#undef SWI_TMIN
#undef SWI_MAX
#undef SWI_ANY
#undef SWI_SH1
#undef SWI_FN

FMSW_API const char *fmswi_dp_id(void) { return FMSWI_DP_ID; }

/* scalar traceback over the striped flags (biotite rules); fills the alignment fields of o and, when ops is given,
   the path as 'M' / 'D' / 'I' in forward order. Returns the alignment length. */
static int swi_traceback(const uint8_t *fl, int seg, int lanes, const uint8_t *q, const uint8_t *t, int bi, int bj,
                         int32_t *o, char *ops)
{
    int i = bi, j = bj, st = 0, k = 0, nid = 0, gaps = 0, prev = 0, nd = 0, ni = 0;   /* st: 0 M, 1 G1, 2 G2 */
    int si = bi, sj = bj;
    while (i > 0 && j > 0) {
        const uint8_t f = fl[((size_t)(j - 1) * (size_t)seg + (size_t)((i - 1) % seg)) * (size_t)lanes
                             + (size_t)((i - 1) / seg)];
        if (st == 0) {
            if (f & SWI_DEAD) break;
            if (ops) ops[k] = 'M';
            nid += q[i - 1] == t[j - 1];
            si = i; sj = j;
            st = f & (SWI_SRC_G1 | SWI_SRC_G2);
            i--; j--;
            prev = 0;
        } else if (st == 1) {                       /* G1: target residue against a gap in the query */
            if (ops) ops[k] = 'D';
            nd++;
            if (prev != 1) gaps++;
            prev = 1;
            st = (f & SWI_G1X) ? 1 : 0;
            j--;
        } else {                                    /* G2: query residue against a gap in the target */
            if (ops) ops[k] = 'I';
            ni++;
            if (prev != 2) gaps++;
            prev = 2;
            st = (f & SWI_G2X) ? 2 : 0;
            i--;
        }
        k++;
    }
    if (ops)
        for (int a = 0, b = k - 1; a < b; a++, b--) { const char x = ops[a]; ops[a] = ops[b]; ops[b] = x; }
    o[FMSWI_QSTART] = si; o[FMSWI_TSTART] = sj;
    o[FMSWI_ALNLEN] = k; o[FMSWI_NIDENT] = nid; o[FMSWI_GAPOPEN] = gaps; o[FMSWI_NQGAP] = nd; o[FMSWI_NTGAP] = ni;
    return k;
}

/* 64-byte aligned, freed with free(). posix_memalign rather than C11 aligned_alloc, which macOS has only from 10.15
   (an x86_64 wheel may target older releases). */
static void *swi_alloc(size_t bytes)
{
    void *p = NULL;
    return posix_memalign(&p, 64, bytes ? bytes : 1) ? NULL : p;
}

FMSW_API int fmswi_align(const uint8_t *q, const int32_t *qprof, int n, int A, const uint8_t *t,
                         const int64_t *t_off, const int32_t *m, int K, int gap_open, int gap_extend, int traceback_on,
                         int32_t *out, char *ops, size_t ops_cap, int64_t *ops_off)
{
    if (n < 0 || n > FMSW_MAX_LEN || A < 1 || A > 255 || K < 0 || traceback_on < 0 || traceback_on > 2)
        return FMSW_ERR_ARGS;
    if (gap_open < 1 || gap_open > FMSWI_MAX_GAP || gap_extend < 0 || gap_extend > FMSWI_MAX_GAP)
        return FMSW_ERR_ARGS;
    if (K > 0 && (!out || !m || !t_off)) return FMSW_ERR_ARGS;
    if (n > 0 && (!q || !qprof)) return FMSW_ERR_ARGS;
    int smax = 0, smin = 0;
    for (int i = 0; i < n; i++) {
        if (q[i] >= A) return FMSW_ERR_ARGS;
        for (int a = 0; a < A; a++) {
            const int32_t s = qprof[(size_t)i * (size_t)A + (size_t)a];
            if (s > FMSWI_MAX_SCORE || s < -FMSWI_MAX_SCORE) return FMSW_ERR_ARGS;
            smax = s > smax ? s : smax;
            smin = s < smin ? s : smin;
        }
    }
    int64_t mmax = 0;
    for (int k = 0; k < K; k++) {
        if (m[k] < 0 || m[k] > FMSW_MAX_LEN || t_off[k] < 0) return FMSW_ERR_ARGS;
        if (m[k] > 0 && !t) return FMSW_ERR_ARGS;
        const uint8_t *tk = t + t_off[k];
        for (int j = 0; j < m[k]; j++)
            if (tk[j] >= A) return FMSW_ERR_ARGS;
        mmax = m[k] > mmax ? m[k] : mmax;
    }
    const int use16 = smin >= -16384 && smax <= 16383 && gap_open + gap_extend <= 16384;
    const int seg16 = (n + SWI_L16 - 1) / SWI_L16, seg32 = (n + SWI_L32 - 1) / SWI_L32;
    const size_t lanes_rows = (size_t)seg16 * SWI_L16 > (size_t)seg32 * SWI_L32 ? (size_t)seg16 * SWI_L16
                                                                                 : (size_t)seg32 * SWI_L32;
    const size_t segmax = (size_t)(seg16 > seg32 ? seg16 : seg32);
    swi_v16 *P16 = NULL, *Pp16 = NULL;
    swi_v32 *P32 = NULL, *Pp32 = NULL;
    void *ws = NULL;
    uint8_t *fl = NULL;
    int status = FMSW_OK;
    if (n > 0 && K > 0) {
        ws = swi_alloc(4 * segmax * SWI_VBYTES);
        fl = traceback_on ? swi_alloc(lanes_rows * (size_t)(mmax > 0 ? mmax : 1)) : NULL;
        if (use16) {
            P16 = swi_alloc((size_t)A * (size_t)seg16 * sizeof(swi_v16));
            if (P16) swi_profile_16(P16, qprof, n, A, seg16);
        }
        if (!ws || (traceback_on && !fl) || (use16 && !P16)) { status = FMSW_ERR_WORKSPACE; goto done; }
    }
    int64_t po = 0;
    if (ops_off) ops_off[0] = 0;
    for (int k = 0; k < K; k++) {
        int32_t *o = out + (size_t)k * FMSWI_NOUT;
        for (int f = 0; f < FMSWI_NOUT; f++) o[f] = 0;
        const int mk = m[k];
        if (n > 0 && mk > 0) {
            const uint8_t *tk = t + t_off[k];
            if (traceback_on && ops && (size_t)po + (size_t)n + (size_t)mk > ops_cap) {
                status = FMSW_ERR_WORKSPACE;
                goto done;
            }
            /* traceback 1: one pass with flags; 2: a score-only pass, then flags for rows 1..bi x columns 1..bj only
               (their DP values depend on no other cell, so the second pass meets the same end cell first) */
            const int one = traceback_on == 1;
            int of = 1, bi = 0, bj = 0, best = 0, wide = 0;
            if (use16)
                best = swi_sw_16(P16, seg16, tk, mk, (int16_t)-gap_open, (int16_t)-gap_extend, one, (swi_v16 *)ws, fl,
                                 32767 - smax, &of, &bi, &bj);
            if (of) {
                if (!P32) {
                    P32 = swi_alloc((size_t)A * (size_t)seg32 * sizeof(swi_v32));
                    if (!P32) { status = FMSW_ERR_WORKSPACE; goto done; }
                    swi_profile_32(P32, qprof, n, A, seg32);
                }
                best = swi_sw_32(P32, seg32, tk, mk, -gap_open, -gap_extend, one, (swi_v32 *)ws, fl, INT32_MAX - smax,
                                 &of, &bi, &bj);
                if (of) { status = FMSW_ERR_ARGS; goto done; }        /* a score beyond int32 */
                wide = 1;
                o[FMSWI_WIDE] = 1;
            }
            o[FMSWI_SCORE] = best;
            o[FMSWI_QEND] = bi; o[FMSWI_TEND] = bj;
            if (best > 0 && traceback_on) {
                int seg = wide ? seg32 : seg16;
                const int lanes = wide ? SWI_L32 : SWI_L16;
                if (!one) {
                    int b2, i2 = 0, j2 = 0, of2 = 0;
                    if (!wide) {
                        const swi_v16 *P = P16;
                        if (bi < n) {
                            if (!Pp16 && !(Pp16 = swi_alloc((size_t)A * (size_t)seg16 * sizeof(swi_v16)))) {
                                status = FMSW_ERR_WORKSPACE;
                                goto done;
                            }
                            seg = (bi + SWI_L16 - 1) / SWI_L16;
                            swi_profile_16(Pp16, qprof, bi, A, seg);
                            P = Pp16;
                        }
                        b2 = swi_sw_16(P, seg, tk, bj, (int16_t)-gap_open, (int16_t)-gap_extend, 1, (swi_v16 *)ws, fl,
                                       32767 - smax, &of2, &i2, &j2);
                    } else {
                        const swi_v32 *P = P32;
                        if (bi < n) {
                            if (!Pp32 && !(Pp32 = swi_alloc((size_t)A * (size_t)seg32 * sizeof(swi_v32)))) {
                                status = FMSW_ERR_WORKSPACE;
                                goto done;
                            }
                            seg = (bi + SWI_L32 - 1) / SWI_L32;
                            swi_profile_32(Pp32, qprof, bi, A, seg);
                            P = Pp32;
                        }
                        b2 = swi_sw_32(P, seg, tk, bj, -gap_open, -gap_extend, 1, (swi_v32 *)ws, fl, INT32_MAX - smax,
                                       &of2, &i2, &j2);
                    }
                    if (b2 != best || i2 != bi || j2 != bj || of2) { status = FMSWI_ERR_INTERNAL; goto done; }
                }
                po += swi_traceback(fl, seg, lanes, q, tk, bi, bj, o, ops ? ops + po : NULL);
            }
        }
        if (ops_off) ops_off[k + 1] = po;
    }
done:
    free(P16); free(P32); free(Pp16); free(Pp32); free(ws); free(fl);
    return status;
}
