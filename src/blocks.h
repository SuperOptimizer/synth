/* blocks.h: what the three painters' nets are built of (src/ink2d.c flat ink, src/sheet.c flat CT, src/paint.c boxes), in 2D and in 3D. Plain C over nwc's nt. Test: tests/blocks.sh, with a table of memory and time.

   A program gives, before it includes this:    static nt par(const char *what, int rank, const int64_t *shape, double std);    makes the net's next parameter at the first build and hands out the same ones, in the same order, after that.
   x is [B][C][spatial ..], two or three spatial axes, counted from 0 here: 2D rows 0, columns 1; 3D depth 0, rows 1, columns 2.

   bl_conv bl_lin bl_norm bl_res    what the three had each for themselves: the same numbers in the same order, so their old files fit
   bl_axial(x, axes, far)           attention along each axis of the mask, one after the other, BL_ROWS: along the rows, and so on. What a place is told of another is how far away it is, never where either stands. A distance the net never met it does not know either (the test shows it: nonsense), so `far`, cells per axis, is to be the taught window's size: then it runs at any larger one, and every place sees as far as it was taught to. null: no bound
   bl_strip(x, len)                 the cheap one: every channel by itself through 1 x len and len x 1 (in 3D in the plane only), then mixed
   bl_windows / bl_windows_back     x cut into windows of h x w cells, for an attention that was learnt on a window of that size and sees no further
   New branches (bl_axial, bl_strip) end in zeros: an old net they are put into gives the very same answer until it is taught. Their parameters' names begin with BL_NEW, so that a program can write them after the old ones and load an old file without them (bl_new).

   bl_angle(u, shift)               the noise of a step: u 0..1 to the angle p, tan p = noise over picture. shift > 1 for windows larger than what was taught at 1: the same noise hides less of a larger picture, since neighbours average it away; twice the side wants about 2
   bl_shift(h, w)                   that shift for a window of h x w against 256 x 256: the root of the areas' ratio
   bl_weight(p, kind)               a step's weight in the loss of v: BL_FLAT 1, as now; BL_MID sin 2p x pi/2, the middle of the noise; BL_SNR min(snr, 5) / (snr + 1) x 3.09, the nearly clean end counts for less. Each means about 1 over p
   bl_mean(at, most)                how much of the running mean of the weights stays at step at: min(most, (1 + at) / (10 + at))
   bl_precision("bf16"|"f32"|..)    before the first call of nt: what matrix products run in. Parameters stay f32. What does not fit into the card's memory nwc makes anew by itself (nt_set_vram, bytes): that is the recompute option */
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nt.h"
#define BL_NEW "x."
enum { BL_2ROWS = 2, BL_2COLS = 1, BL_3DEPTH = 1, BL_3ROWS = 4, BL_3COLS = 2, BL_HEAD = 32 };   /* ROWS: along a row, which is the last axis */
enum { BL_FLAT, BL_MID, BL_SNR };
[[maybe_unused]] static int bl_new(const char *name) { return !strncmp(name, BL_NEW, sizeof BL_NEW - 1); }

/* ---- the nets' old parts */
[[maybe_unused]] static nt bl_conv(nt x, int64_t co, int k, const int *stride, double gain)   /* stride per axis, null: 1 */
{
    const int n = nt_rank(x) - 2; const int64_t ci = nt_dim(x, 1); int64_t sh[5] = {co, ci, k, k, k}, bs[5] = {1, co, 1, 1, 1}; const int pd[3] = {(k - 1) / 2, (k - 1) / 2, (k - 1) / 2}, one[3] = {1, 1, 1};
    nt w = par("w", 2 + n, sh, gain / sqrt((double)ci * pow(k, n))), b = par("b", 1, &co, 0);
    return nt_add(nt_conv(x, w, stride ? stride : one, pd, nullptr, 1), nt_reshape(b, 2 + n, bs));
}
static nt bl_lin_(nt x, int64_t out, double std, const char *w, const char *b) { const int64_t in = nt_dim(x, -1); return nt_add(nt_matmul(x, par(w, 2, (int64_t[]){in, out}, std)), par(b, 1, &out, 0)); }
[[maybe_unused]] static nt bl_lin(nt x, int64_t out, double gain) { return bl_lin_(x, out, gain / sqrt((double)nt_dim(x, -1)), "l", "lb"); }
[[maybe_unused]] static nt bl_norm(nt x) { return nt_mul(x, nt_rsqrt(nt_adds(nt_mean(nt_square(x), 2, 1), 1e-4))); }   /* each place's channels to unit mean square: nothing is taken over a window, so its answer does not hang on how it was cut */
[[maybe_unused]] static nt bl_res(nt x, int64_t co, nt e)   /* e [B][E]: what the whole window is told, or none */
{
    const int64_t B = nt_dim(x, 0), sh[5] = {B, co, 1, 1, 1}; const int r = nt_rank(x);
    nt h = bl_norm(bl_conv(nt_silu(bl_norm(x)), co, 3, nullptr, 1));
    if (e) { nt f = bl_lin(e, 2 * co, .1); h = nt_add(nt_mul(h, nt_adds(nt_reshape(nt_slice(f, (int64_t[]){0, 0}, (int64_t[]){B, co}), r, sh), 1)), nt_reshape(nt_slice(f, (int64_t[]){0, co}, (int64_t[]){B, 2 * co}), r, sh)); }
    h = bl_conv(nt_silu(h), co, 3, nullptr, 1e-3);
    return nt_add(nt_dim(x, 1) == co ? x : bl_conv(x, co, 1, nullptr, 1), h);
}

/* ---- attention along an axis. Positions turn q and k (rotary): wave lengths from 4 to 512 cells. far: nobody looks at a place that many cells away or more, 0 no bound */
static nt bl_axis_at(nt x, int ax, int far, int64_t from)   /* from: the first cell's place; the answer does not depend on it (tests/blocks.c) */
{
    const int r = nt_rank(x); const int64_t C = nt_dim(x, 1), S = nt_dim(x, 2 + ax), H = C / BL_HEAD > 0 ? C / BL_HEAD : 1, D = C / H, h2 = D / 2; int pm[5], back[5], n = 0; int64_t sh[5], O = 1;
    if (D % 2 || H * D != C) { fprintf(stderr, "blocks.h: %lld channels are no whole heads\n", (long long)C); exit(1); }
    for (int i = 0; i < r; i++) if (i != 1 && i != 2 + ax) pm[n++] = i;   /* all else, then the axis, then the channels */
    pm[n++] = 2 + ax, pm[n] = 1; for (int i = 0; i < r; i++) sh[i] = nt_dim(x, pm[i]), back[pm[i]] = i; for (int i = 0; i < r - 2; i++) O *= sh[i];
    nt y = nt_reshape(nt_permute(bl_norm(x), pm), 3, (int64_t[]){O, S, C}), t = bl_lin_(y, 3 * C, 1 / sqrt((double)C), BL_NEW "l", BL_NEW "lb"), q[3];
    for (int i = 0; i < 3; i++) q[i] = nt_transpose(nt_reshape(nt_slice(t, (int64_t[]){0, 0, i * C}, (int64_t[]){O, S, (i + 1) * C}), 4, (int64_t[]){O, S, H, D}), 1, 2);
    float *sn = malloc((size_t)(S * D) * 4), *cs = malloc((size_t)(S * D) * 4); if (!sn || !cs) exit(1);
    for (int64_t s = 0; s < S; s++) for (int64_t d = 0; d < D; d++) { const int64_t i = d % h2; const double a = 2 * 3.14159265358979323846 * (double)(s + from) / (4 * pow(128, h2 > 1 ? (double)i / (double)(h2 - 1) : 0)); sn[s * D + d] = (float)sin(a), cs[s * D + d] = (float)cos(a); }
    nt si = nt_input(NT_F32, 2, (int64_t[]){S, D}, sn), co = nt_input(NT_F32, 2, (int64_t[]){S, D}, cs); free(sn), free(cs);
    for (int i = 0; i < 2; i++) q[i] = nt_rope_apply(nt_mul(q[i], nt_rsqrt(nt_adds(nt_mean(nt_square(q[i]), 8, 1), 1e-4))), si, co, 0);
    nt m = nullptr; if (far > 0 && far < S) { float *f = calloc((size_t)(S * S), 4); if (!f) exit(1); for (int64_t i = 0; i < S; i++) for (int64_t j = 0; j < S; j++) if (i - j >= far || j - i >= far) f[i * S + j] = -1e9f; m = nt_input(NT_F32, 2, (int64_t[]){S, S}, f), free(f); }
    nt a = nt_reshape(nt_transpose(nt_attention(q[0], q[1], q[2], m), 1, 2), 3, (int64_t[]){O, S, C});
    return nt_add(x, nt_permute(nt_reshape(bl_lin_(a, C, 0, BL_NEW "l", BL_NEW "lb"), r, sh), back));
}
[[maybe_unused]] static nt bl_axial(nt x, int axes, const int *far) { for (int a = nt_rank(x) - 3, k = 0; a >= 0; a--, k++) { const int bit = nt_rank(x) == 4 ? (a ? BL_2ROWS : BL_2COLS) : a == 2 ? BL_3ROWS : a == 1 ? BL_3COLS : BL_3DEPTH; if (axes & bit) x = bl_axis_at(x, a, far ? far[a] : 0, 0); } return x; }
[[maybe_unused]] static nt bl_strip(nt x, int len)
{
    const int r = nt_rank(x), n = r - 2; const int64_t C = nt_dim(x, 1); nt y = bl_norm(x), s = nullptr; const int one[3] = {1, 1, 1};
    for (int a = n - 2; a < n; a++) { int64_t sh[5] = {C, 1, 1, 1, 1}; int pd[3] = {0}; sh[2 + a] = len, pd[a] = (len - 1) / 2; nt h = nt_conv(y, par(BL_NEW "w", r, sh, 1 / sqrt((double)len)), one, pd, nullptr, (int)C); s = s ? nt_add(s, h) : h; }
    int64_t sh[5] = {C, C, 1, 1, 1}; const int no[3] = {0}; return nt_add(x, nt_conv(nt_silu(s), par(BL_NEW "w", r, sh, 0), one, no, nullptr, 1));
}
/* [B][C][H][W] to [B n][C][h][w], the windows row by row, and back */
[[maybe_unused]] static nt bl_windows(nt x, int64_t h, int64_t w)
{
    const int64_t B = nt_dim(x, 0), C = nt_dim(x, 1), m = nt_dim(x, 2) / h, n = nt_dim(x, 3) / w; if (m * h != nt_dim(x, 2) || n * w != nt_dim(x, 3)) { fprintf(stderr, "blocks.h: no whole windows\n"); exit(1); }
    if (m * n == 1) return x;
    return nt_reshape(nt_permute(nt_reshape(x, 6, (int64_t[]){B, C, m, h, n, w}), (int[]){0, 2, 4, 1, 3, 5}), 4, (int64_t[]){B * m * n, C, h, w});
}
[[maybe_unused]] static nt bl_windows_back(nt x, int64_t H, int64_t W)
{
    const int64_t C = nt_dim(x, 1), h = nt_dim(x, 2), w = nt_dim(x, 3), m = H / h, n = W / w, B = nt_dim(x, 0) / (m * n); if (m * n == 1) return x;
    return nt_reshape(nt_permute(nt_reshape(x, 6, (int64_t[]){B, m, n, C, h, w}), (int[]){0, 3, 1, 4, 2, 5}), 4, (int64_t[]){B, C, H, W});
}

/* ---- teaching */
[[maybe_unused]] static double bl_angle(double u, double shift) { return shift == 1 ? u * 3.14159265358979323846 / 2 : atan(shift * tan(u * 3.14159265358979323846 / 2)); }
[[maybe_unused]] static double bl_shift(double h, double w) { return sqrt(h * w) / 256; }
[[maybe_unused]] static double bl_weight(double p, int kind) { const double c = cos(p), s = sin(p); return kind == BL_MID ? 3.14159265358979323846 * s * c : kind == BL_SNR ? 3.09 * fmin(c * c, 5 * s * s) : 1; }   /* snr = c2 / s2 and c2 + s2 = 1 */
[[maybe_unused]] static double bl_mean(double at, double most) { return fmin(most, (1 + at) / (10 + at)); }
[[maybe_unused]] static void bl_precision(const char *s) { if (s && *s && setenv("NWC_GEMM", s, 1)) exit(1); }
