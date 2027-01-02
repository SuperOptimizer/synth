/* blocks.c: the test of src/blocks.h (tests/blocks.sh).
     blocks test                                            what the head of blocks.h promises
     blocks bench 2|3 H W BATCH AXIAL STRIP [GB [STEPS]]     a U-net as src/ink2d.c has it (2) or as src/sheet.c has it, 24 layers deep (3), a whole step of teaching: milliseconds, memory. AXIAL, STRIP: 0, or 1: the branch after each block of the two coarsest levels. GB: the memory it may use */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nt.h"
static struct { nt p[1024]; char nm[1024][24]; int n, k; int64_t count; uint64_t seed; } NP;
static nt par(const char *what, int rank, const int64_t *sh, double std)
{
    if (NP.k < NP.n) return NP.p[NP.k++];
    char *nm = NP.nm[NP.n]; snprintf(nm, 24, "%s%d", what, NP.n); nt p = nt_param(nm, rank, sh); if (std > 0) nt_init_normal(p, std, ++NP.seed);
    int64_t n = 1; for (int i = 0; i < rank; i++) n *= sh[i]; NP.count += n, NP.k++; return NP.p[NP.n++] = p;
}
#include "../src/blocks.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static float *noise(int64_t n, uint64_t s) { float *f = malloc((size_t)n * 4); if (!f) exit(1); for (int64_t i = 0; i < n; i++) { s = s * 6364136223846793005u + 1442695040888963407u; const double a = ((double)(s >> 33) + .5) * 0x1p-31; s = s * 6364136223846793005u + 1442695040888963407u; f[i] = (float)(sqrt(-2 * log(a)) * cos(6.283185307 * (double)(s >> 33) * 0x1p-31)); } return f; }
static int BAD; static void ok(const char *n, int good, double v) { printf("%s %s: %.3g\n", good ? "ok  " : "FAIL", n, v), BAD += !good; }
/* the block as the painters had it, by their own words */
static nt oconv(nt x, int64_t co, int k, double gain) { const int n = nt_rank(x) - 2; const int64_t ci = nt_dim(x, 1), sh[5] = {co, ci, k, k, k}; nt w = par("w", 2 + n, sh, gain / sqrt((double)(n == 3 ? ci * k * k * k : ci * k * k))), b = par("b", 1, &co, 0); const int st[3] = {1, 1, 1}, pd[3] = {(k - 1) / 2, (k - 1) / 2, (k - 1) / 2}; return nt_add(nt_conv(x, w, st, pd, nullptr, 1), nt_reshape(b, 2 + n, (int64_t[]){1, co, 1, 1, 1})); }
static nt onorm(nt x) { return nt_mul(x, nt_rsqrt(nt_adds(nt_mean(nt_square(x), 2, 1), 1e-4))); }
static nt olin(nt x, int64_t out, double gain) { const int64_t in = nt_dim(x, -1); return nt_add(nt_matmul(x, par("l", 2, (int64_t[]){in, out}, gain / sqrt((double)in))), par("lb", 1, &out, 0)); }
static nt oblock(nt x, int64_t co, nt e)
{
    const int64_t B = nt_dim(x, 0), sh[5] = {B, co, 1, 1, 1}; const int r = nt_rank(x); nt h = oconv(nt_silu(onorm(x)), co, 3, 1), f = olin(e, 2 * co, .1), g = nt_reshape(nt_slice(f, (int64_t[]){0, 0}, (int64_t[]){B, co}), r, sh), o = nt_reshape(nt_slice(f, (int64_t[]){0, co}, (int64_t[]){B, 2 * co}), r, sh);
    h = nt_add(nt_mul(onorm(h), nt_adds(g, 1)), o), h = oconv(nt_silu(h), co, 3, 1e-3); return nt_add(nt_dim(x, 1) == co ? x : oconv(x, co, 1, 1), h);
}
static double far(const float *a, const float *b, int64_t n) { double m = 0; for (int64_t i = 0; i < n; i++) m = fmax(m, fabs((double)a[i] - b[i])); return m; }
static void fresh(void) { NP.n = NP.k = 0, NP.count = 0; }
static int test(void)
{
    for (int d = 2; d <= 3; d++) {
        const int64_t s[5] = {2, 32, d == 3 ? 6 : 12, d == 3 ? 12 : 20, 20}, n = d == 3 ? 2 * 64 * 6 * 12 * 20 : 2 * 64 * 12 * 20; float *x = noise(n / 2, 3), *e = noise(2 * 48, 4), *o[3]; fresh(); NP.seed = 100 * (uint64_t)d; snprintf(NP.nm[0], 24, "-");
        for (int k = 0; k < 3; k++) { o[k] = malloc((size_t)n * 4); nt_step_begin(); NP.k = 0; nt X = nt_input(NT_F32, 2 + d, s, x), E = nt_input(NT_F32, 2, (int64_t[]){2, 48}, e), y = k ? bl_res(X, 64, E) : oblock(X, 64, E); if (k == 2) y = bl_strip(bl_axial(y, 7, nullptr), 7); nt_out(y, o[k]); nt_step_end(); }
        double a = 0; for (int64_t i = 0; i < n; i++) a = fmax(a, fabs(o[0][i])); ok(d == 2 ? "2D: the block is the old one" : "3D: the block is the old one", far(o[0], o[1], n) <= 1e-6 * a, far(o[0], o[1], n)), ok("new branches change nothing before they are taught", !memcmp(o[1], o[2], (size_t)n * 4), far(o[1], o[2], n));
        int nw = 0; for (int i = 0; i < NP.n; i++) nw += bl_new(NP.nm[i]); ok("their parameters can be told from the old ones", nw == (d == 2 ? 2 : 3) * 4 + 3, nw);
        for (int i = 0; i < NP.n; i++) if (bl_new(NP.nm[i])) { const int64_t m = nt_numel(NP.p[i]); float *v = noise(m, (uint64_t)i); for (int64_t j = 0; j < m; j++) v[j] *= .1f; nt_param_set(NP.p[i], v), free(v); }
        const int first = NP.n; for (int ax = 0; ax < d; ax++) for (int k = 0; k < 2; k++) { nt_step_begin(); NP.k = first + 4 * ax; nt y = bl_axis_at(nt_input(NT_F32, 2 + d, s, x), ax, 0, 0); nt_out(y, o[k]); nt_step_end(); if (!k) for (int i = first + 4 * ax; i < NP.n; i++) { const int64_t m = nt_numel(NP.p[i]); float *v = noise(m, (uint64_t)i); for (int64_t j = 0; j < m; j++) v[j] *= .1f; nt_param_set(NP.p[i], v), free(v); } if (k) { nt_step_begin(); NP.k = first + 4 * ax; nt_out(bl_axis_at(nt_input(NT_F32, 2 + d, s, x), ax, 0, 0), o[0]); NP.k = first + 4 * ax; nt_out(bl_axis_at(nt_input(NT_F32, 2 + d, s, x), ax, 0, 37), o[1]); nt_step_end(); ok("where a place stands does not count, only how far from the others", far(o[0], o[1], n / 2) < 1e-3 && far(o[0], x, n / 2) > 1e-2, far(o[0], o[1], n / 2)); } }
        for (int i = 0; i < 3; i++) free(o[i]);
        free(x), free(e);
    }
    { const int64_t s[4] = {2, 3, 8, 12}; float *x = noise(576, 1), y[576], z[576]; nt_step_begin(); nt w = bl_windows(nt_input(NT_F32, 4, s, x), 4, 6); nt_out(w, z), nt_out(bl_windows_back(w, 8, 12), y); nt_step_end(); double e = 0; for (int i = 0; i < 24; i++) e = fmax(e, fabs(z[(1 * 72 + 2 * 24) + i] - x[(2 * 8 + i / 6) * 12 + 6 + i % 6])); ok("windows are cut and laid back", far(x, y, 576) == 0 && e == 0, e); free(x); }
    { double m[3] = {0}; for (int i = 0; i < 20000; i++) for (int k = 0; k < 3; k++) m[k] += bl_weight((i + .5) / 20000 * 1.5707963, k) / 20000; ok("loss weights mean 1", fabs(m[1] - 1) < .01 && fabs(m[2] - 1) < .01 && fabs(m[0] - 1) < 1e-9, m[2]); ok("no shift is today's noise", bl_angle(.3, 1) == .3 * 3.14159265358979323846 / 2 && fabs(tan(bl_angle(.3, 2)) - 2 * tan(bl_angle(.3, 1))) < 1e-12, bl_shift(512, 512)); }
    /* each row bears a mark in its first column; every place of the row is asked for it. Taught on 24 columns; read on 48, where the first 24 still see the mark */
    for (int ax = 0; ax < 2; ax++) {
        fresh(); NP.seed = 7000 + 100 * (uint64_t)ax; nt_opt o; double first = 0, l48 = 0, last = 0; const int N = 240;
        for (int t = 0; t <= N; t++) {
            const int64_t W = t == N ? 48 : 24, s[4] = {8, 2, 8, W}, s1[4] = {8, 1, 8, W}; float *x = noise(8 * 2 * 8 * W, (uint64_t)t + 99), *y = malloc((size_t)(64 * W) * 4), l = 0; for (int b = 0; b < 8; b++) for (int r = 0; r < 8; r++) { const float v = x[(b * 2 * 8 + r) * W]; for (int c = 0; c < W; c++) x[((b * 2 + 1) * 8 + r) * W + c] = c ? 0 : 3, x[(b * 2 * 8 + r) * W + c] = c ? 0 : v, y[(b * 8 + r) * W + c] = v; }
            nt_step_begin(); NP.k = 0; nt h = bl_conv(nt_input(NT_F32, 4, s, x), 32, 3, nullptr, 1); h = bl_res(h, 32, nullptr); if (ax) h = bl_axial(h, BL_2ROWS, (int[]){24, 24}); h = bl_conv(bl_res(h, 32, nullptr), 1, 1, nullptr, 1); nt L = nt_mean_all(nt_square(nt_slice(nt_sub(h, nt_input(NT_F32, 4, s1, y)), (int64_t[]){0, 0, 0, 0}, (int64_t[]){8, 1, 8, 24}))); nt_out(L, &l);
            if (t < N) { if (!t) nt_opt_init(&o, NT_ADAMW, NP.n, NP.p), o.lr = 3e-3; nt g[64]; nt_grad(L, NP.n, NP.p, g), nt_opt_step(&o, g); } nt_step_end(); if (!t) first = l; if (t == N - 1) last = l; if (t == N) l48 = l; free(x), free(y);
        }
        printf("     %s: loss %.2f, after teaching %.2f, on twice the width %.2f\n", ax ? "attention along the row" : "without", first, last, l48); ok(ax ? "attention along a row carries a mark to its far end, and on a wider window than it was taught on" : "a net without it cannot", ax ? last < .1 && l48 < .2 : last > .5, l48);
    }
    return BAD > 0;
}
static nt unet(nt in, nt e, int d, int64_t W, int axial, int strip)
{
    const int64_t w[4] = {W, 2 * W, 3 * W, 4 * W}; const int fold[3] = {2, 2, 2}, dz[4] = {1, 2, 2, 1}; nt sk[4], h = bl_conv(nt_pixel_unshuffle(in, fold), W, 3, nullptr, 1); e = nt_silu(bl_lin(nt_silu(bl_lin(e, 4 * W, 1)), 4 * W, 1));
#define MORE(i) do { if (i >= 2 && axial) h = bl_axial(h, d == 2 ? 3 : 6, nullptr); if (i >= 2 && strip) h = bl_strip(h, 31); } while (0)
    for (int i = 0; i < 4; i++) { if (i) h = bl_conv(h, w[i], 3, d == 2 ? (int[]){2, 2} : (int[]){dz[i], 2, 2}, 1); for (int k = 0; k < 2; k++) { h = bl_res(h, w[i], e); MORE(i); } sk[i] = h; }
    for (int i = 2; i >= 0; i--) { h = bl_conv(nt_upsample_nearest(h, d == 2 ? (int[]){2, 2} : (int[]){dz[i + 1], 2, 2}), w[i], 3, nullptr, 1); h = nt_concat(2, (nt[]){h, sk[i]}, 1); for (int k = 0; k < 2; k++) { h = bl_res(h, w[i], e); MORE(i); } }
    h = nt_pixel_shuffle(bl_conv(nt_silu(bl_norm(h)), 64, 3, nullptr, 1), fold); h = bl_conv(nt_concat(2, (nt[]){h, in}, 1), 16, 3, nullptr, 1); return bl_conv(nt_silu(h), 1, 3, nullptr, 1e-3);
}
int main(int c, char **v)
{
    if (c > 1 && !strcmp(v[1], "test")) return test();
    if (c < 8 || strcmp(v[1], "bench")) { fprintf(stderr, "blocks test | bench 2|3 H W BATCH AXIAL STRIP [GB [STEPS]]\n"); return 1; }
    const int d = atoi(v[2]), ax = atoi(v[6]), st = atoi(v[7]), N = c > 9 ? atoi(v[9]) : 12; const int64_t H = atoll(v[3]), W = atoll(v[4]), B = atoll(v[5]), C = d == 2 ? 6 : 5, s[5] = {B, C, d == 2 ? H : 24, d == 2 ? W : H, W}, n = B * (d == 2 ? 1 : 24) * H * W; int64_t s1[5]; memcpy(s1, s, sizeof s), s1[1] = 1; if (c > 8 && atof(v[8]) > 0) nt_set_vram((int64_t)(atof(v[8]) * 1e9));
    float *x = noise(n * C, 5), *y = noise(n, 6), *e = noise(B * 32, 7); nt_opt o; double t[64], t0 = 0;
    for (int k = 0; k < N && k < 64; k++) { float l; t0 = now(); nt_step_begin(); NP.k = 0; nt L = nt_mean_all(nt_square(nt_sub(unet(nt_input_ref(NT_F32, 2 + d, s, x), nt_input(NT_F32, 2, (int64_t[]){B, 32}, e), d, 64, ax, st), nt_input_ref(NT_F32, 2 + d, s1, y)))); if (!k) nt_opt_init(&o, NT_ADAMW, NP.n, NP.p), o.lr = 1e-5; static nt g[1024]; nt_grad(L, NP.n, NP.p, g), nt_opt_step(&o, g), nt_out(L, &l), nt_step_end(); t[k] = now() - t0; if (!(l < 1e9f)) return 2; }
    double b = 1e9; for (int k = 2; k < N; k++) b = fmin(b, t[k]); const nt_mem_info m = nt_mem_last();
    printf("%dD\t%lld x %lld\t%lld\t%s%s\t%.1f M\t%.0f ms\t%.1f GB\t%.2f GB\t%d\t%d\n", d, (long long)H, (long long)W, (long long)B, ax ? "axial" : "", st ? "strip" : ax ? "" : "-", (double)NP.count / 1e6, b * 1e3, (double)m.arena / 1e9, (double)m.params / 1e9, m.recompute, m.offload); return 0;
}
