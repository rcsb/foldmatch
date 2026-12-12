/* d1_seed_kernel.c: the D1 prototype's TM superposition at fixed pairs, in C, for e0/mappers/d1_seed.py
 * (backend "c").  Stage port-d1, 2026-10-30.
 *
 * d1s_tm_superpose follows designs/D1_microexp/d1_proto.py:152-191 (tm_superpose) statement by statement:
 *   starts = [init] + [Kabsch(all pairs) if n >= 3] + [Kabsch of fragment windows N/2, N/4, max(N/8, 6), step
 *   max(window, N/4)] truncated to max_starts; per start up to n_iter rounds of: TM terms, keep the best sum (strictly
 *   larger), select d < d_cut = clip(d0, 4.5, 8) (relaxed by 1 A while fewer than 3 pairs and the cut < 30 A), stop
 *   when fewer than 3 pairs or the selection repeats, Kabsch on the selection; then one final evaluation.
 * With d8sq >= 0 a pair contributes to the sum only when d^2 <= d8sq (US-align's score_sum_method 8).
 *
 * Differences from the numpy code (floating point only): the rotation comes from Horn's quaternion method
 * (largest eigenvector of the 4x4 matrix N by cyclic Jacobi, as in designs/D1_microexp/d1_kernels.c:kabsch_rot) on
 * the centred cross-covariance, instead of numpy's SVD with the determinant correction (both give the optimal proper
 * rotation); sums are sequential in double instead of numpy's pairwise sums.  Results agree to ~1e-12.
 * Operation counters (pair evaluations, Kabsch calls, Kabsch pairs) are counted exactly as the prototype counts them
 * (the fragment-window Kabsch calls beyond max_starts are counted but not computed: their results are discarded).
 *
 * Build (done by d1_seed.py on first use, under a lock): cc -O2 -std=c99 -fPIC -ffp-contract=off -fno-fast-math
 *   -shared (-dynamiclib on macOS) -o libd1seed.so d1_seed_kernel.c -lm
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define D1S_KERNEL_VERSION 1

int d1s_kernel_version(void) { return D1S_KERNEL_VERSION; }

typedef struct {
    double R[9];
    double t[3];
} xform;

/* Horn's quaternion rotation for centred cross-covariance H (H[3a+b] = sum (x_a - mx_a)(y_b - my_b)), R x ~ y */
static void horn_rotation(const double H[9], double R[9]) {
    const double Sxx = H[0], Sxy = H[1], Sxz = H[2], Syx = H[3], Syy = H[4], Syz = H[5], Szx = H[6], Szy = H[7],
                 Szz = H[8];
    double N[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
                      {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
                      {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
                      {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}};
    double V[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    double scale = 0.0;
    for (int p = 0; p < 4; p++)
        for (int q = 0; q < 4; q++) scale += N[p][q] * N[p][q];
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0.0;
        for (int p = 0; p < 4; p++)
            for (int q = p + 1; q < 4; q++) off += N[p][q] * N[p][q];
        if (off <= 1e-32 * scale || off == 0.0) break;
        for (int p = 0; p < 4; p++)
            for (int q = p + 1; q < 4; q++) {
                if (N[p][q] == 0.0) continue;
                const double th = (N[q][q] - N[p][p]) / (2.0 * N[p][q]);
                const double tt = (th >= 0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1.0));
                const double c = 1.0 / sqrt(tt * tt + 1.0), s = tt * c;
                for (int k = 0; k < 4; k++) {
                    const double a = N[k][p], b = N[k][q];
                    N[k][p] = c * a - s * b;
                    N[k][q] = s * a + c * b;
                }
                for (int k = 0; k < 4; k++) {
                    const double a = N[p][k], b = N[q][k];
                    N[p][k] = c * a - s * b;
                    N[q][k] = s * a + c * b;
                }
                for (int k = 0; k < 4; k++) {
                    const double a = V[k][p], b = V[k][q];
                    V[k][p] = c * a - s * b;
                    V[k][q] = s * a + c * b;
                }
            }
    }
    int best = 0;
    for (int k = 1; k < 4; k++)
        if (N[k][k] > N[best][best]) best = k;
    double q0 = V[0][best], q1 = V[1][best], q2 = V[2][best], q3 = V[3][best];
    const double nrm = sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    q0 /= nrm; q1 /= nrm; q2 /= nrm; q3 /= nrm;
    R[0] = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3; R[1] = 2 * (q1 * q2 - q0 * q3); R[2] = 2 * (q1 * q3 + q0 * q2);
    R[3] = 2 * (q1 * q2 + q0 * q3); R[4] = q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3; R[5] = 2 * (q2 * q3 - q0 * q1);
    R[6] = 2 * (q1 * q3 - q0 * q2); R[7] = 2 * (q2 * q3 + q0 * q1); R[8] = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
}

/* Kabsch on the pairs idx[0..m) (idx NULL: rows lo..lo+m), two-pass centred sums; ops[1] += 1, ops[2] += m */
static void kabsch_rows(const double *X, const double *Y, const int *idx, int lo, int m, xform *out,
                        long long *ops) {
    double mx[3] = {0, 0, 0}, my[3] = {0, 0, 0}, H[9] = {0};
    ops[1] += 1;
    ops[2] += m;
    for (int k = 0; k < m; k++) {
        const int r = idx ? idx[k] : lo + k;
        for (int a = 0; a < 3; a++) {
            mx[a] += X[3 * r + a];
            my[a] += Y[3 * r + a];
        }
    }
    for (int a = 0; a < 3; a++) {
        mx[a] /= m;
        my[a] /= m;
    }
    for (int k = 0; k < m; k++) {
        const int r = idx ? idx[k] : lo + k;
        const double x0 = X[3 * r] - mx[0], x1 = X[3 * r + 1] - mx[1], x2 = X[3 * r + 2] - mx[2];
        const double y0 = Y[3 * r] - my[0], y1 = Y[3 * r + 1] - my[1], y2 = Y[3 * r + 2] - my[2];
        H[0] += x0 * y0; H[1] += x0 * y1; H[2] += x0 * y2;
        H[3] += x1 * y0; H[4] += x1 * y1; H[5] += x1 * y2;
        H[6] += x2 * y0; H[7] += x2 * y1; H[8] += x2 * y2;
    }
    horn_rotation(H, out->R);
    for (int a = 0; a < 3; a++)
        out->t[a] = my[a] - (out->R[3 * a] * mx[0] + out->R[3 * a + 1] * mx[1] + out->R[3 * a + 2] * mx[2]);
}

/* sum of TM terms under T (pairs with d^2 > d8sq contribute 0 when d8sq >= 0); d2 out; ops[0] += n */
static double tm_terms(const double *X, const double *Y, int n, const xform *T, double d0, double d8sq,
                       double *d2, long long *ops) {
    const double *R = T->R, *t = T->t;
    const double inv = 1.0 / (d0 * d0);
    double s = 0.0;
    ops[0] += n;
    for (int k = 0; k < n; k++) {
        const double a = X[3 * k], b = X[3 * k + 1], c = X[3 * k + 2];
        const double dx = R[0] * a + R[1] * b + R[2] * c + t[0] - Y[3 * k];
        const double dy = R[3] * a + R[4] * b + R[5] * c + t[1] - Y[3 * k + 1];
        const double dz = R[6] * a + R[7] * b + R[8] * c + t[2] - Y[3 * k + 2];
        const double q = dx * dx + dy * dy + dz * dz;
        d2[k] = q;
        if (d8sq < 0 || q <= d8sq) s += 1.0 / (1.0 + q * inv);
    }
    return s;
}

/* Returns 0 with a transform, 1 when there is no start (fewer than 3 pairs and no init), -1 on allocation failure.
 * ops: [pair_evals, kabsch_calls, kabsch_pairs], incremented. */
int d1s_tm_superpose(const double *X, const double *Y, int n, double d0, double d8sq, const double *initR,
                     const double *initt, int frag, int n_iter, int max_starts, double *out_s, double *outR,
                     double *outt, long long *ops) {
    int cap = 2 + 64, ns = 0;
    xform *starts = (xform *)malloc(sizeof(xform) * (size_t)cap);
    double *d2 = (double *)malloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    unsigned char *sel = (unsigned char *)malloc((size_t)(n > 0 ? n : 1));
    unsigned char *prev = (unsigned char *)malloc((size_t)(n > 0 ? n : 1));
    int *idx = (int *)malloc(sizeof(int) * (size_t)(n > 0 ? n : 1));
    if (!starts || !d2 || !sel || !prev || !idx) {
        free(starts); free(d2); free(sel); free(prev); free(idx);
        return -1;
    }
    if (initR && initt) {
        memcpy(starts[ns].R, initR, sizeof(double) * 9);
        memcpy(starts[ns].t, initt, sizeof(double) * 3);
        ns++;
    }
    if (n >= 3) {
        kabsch_rows(X, Y, NULL, 0, n, &starts[ns], ops);
        ns++;
    }
    if (frag && n >= 12) {
        const int lens[3] = {n / 2, n / 4, (n / 8 > 6 ? n / 8 : 6)};
        for (int li = 0; li < 3; li++) {
            const int Lf = lens[li];
            const int step = Lf > n / 4 ? Lf : n / 4;
            for (int s = 0; s <= n - Lf; s += step) {
                if (ns < max_starts && ns < cap) {
                    kabsch_rows(X, Y, NULL, s, Lf, &starts[ns], ops);
                    ns++;
                } else {          /* computed and discarded by the prototype: count only */
                    ops[1] += 1;
                    ops[2] += Lf;
                }
            }
        }
        if (ns > max_starts) ns = max_starts;
    }
    double best_s = -1.0;
    xform best;
    int have = 0;
    const double dcut = d0 < 4.5 ? 4.5 : (d0 > 8.0 ? 8.0 : d0);
    for (int si = 0; si < ns; si++) {
        xform T = starts[si];
        int have_prev = 0;
        for (int it = 0; it < n_iter; it++) {
            const double s = tm_terms(X, Y, n, &T, d0, d8sq, d2, ops);
            if (s > best_s) {
                best_s = s;
                best = T;
                have = 1;
            }
            double k = dcut;
            int m = 0;
            for (int r = 0; r < n; r++) {
                sel[r] = d2[r] < dcut * dcut;
                m += sel[r];
            }
            while (m < 3 && k < 30) {
                k += 1.0;
                m = 0;
                for (int r = 0; r < n; r++) {
                    sel[r] = d2[r] < k * k;
                    m += sel[r];
                }
            }
            if (m < 3) break;
            if (have_prev && memcmp(sel, prev, (size_t)n) == 0) break;
            memcpy(prev, sel, (size_t)n);
            have_prev = 1;
            int c = 0;
            for (int r = 0; r < n; r++)
                if (sel[r]) idx[c++] = r;
            kabsch_rows(X, Y, idx, 0, m, &T, ops);
        }
        const double s = tm_terms(X, Y, n, &T, d0, d8sq, d2, ops);
        if (s > best_s) {
            best_s = s;
            best = T;
            have = 1;
        }
    }
    free(starts); free(d2); free(sel); free(prev); free(idx);
    if (!have) {
        *out_s = -1.0;
        return 1;
    }
    *out_s = best_s;
    memcpy(outR, best.R, sizeof(double) * 9);
    memcpy(outt, best.t, sizeof(double) * 3);
    return 0;
}

/* Kabsch alone (for tests): R, t with Y ~ R X + t over all n pairs */
int d1s_kabsch(const double *X, const double *Y, int n, double *outR, double *outt) {
    long long ops[3] = {0, 0, 0};
    xform T;
    if (n < 1) return 1;
    kabsch_rows(X, Y, NULL, 0, n, &T, ops);
    memcpy(outR, T.R, sizeof(double) * 9);
    memcpy(outt, T.t, sizeof(double) * 3);
    return 0;
}
