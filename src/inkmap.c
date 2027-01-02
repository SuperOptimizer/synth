/* inkmap.c: ink maps of real strips, 37.448 um a pixel, 0 not read, else 1 + 254 p: mended, cut into places worth learning from, and measured without reading a letter. tools/text/prep.sh and measure.sh go through a table of scrolls with it (docs/text.md).

     inkmap unseam IN.u8 H W OUT.u8                                     a map's own hairline seams taken out
     inkmap open MAP.png PREFIX LAST.png OUT.u8                         the map with its closed ground as if never read
     inkmap piece MAP.png DIR NAME HAND USE [--up 180] [--least S] [--loose 1] [--mend 0] [--free PREFIX --last LAST.png]      a piece of a set for src/ink2d.c: NAME.u8, NAME.win; prints its line of pieces.tsv
     inkmap made MAP.png HOLES.u8 H W DIR NAME HAND USE                 a made map as a piece, with the holes of a real one: where nothing could be read is not what a judge is to look at
     inkmap place SET NAME NY NX OUTDIR                                the plainest 1024 x 1536 of a piece, as a piece; prints its size
     inkmap holes MAP.u8 REAL.u8                                        the holes of a real place in a map of the same size, in place
     inkmap side SET HAND STRIP OUT.png                                 a real place of HAND beside a made strip (STRIP.ink, .txt, .letters), each with a line that says which it is
     inkmap aim MEASURED.tsv SCROLL HISTORY [--first 14 --more 8 --share .4 --scribe NAME]      a hand's dials, by drawing pages: tools/text/fit.sh
     inkmap smaller SET OUTDIR K                                        a set K times smaller, for a critic that sees K times as wide
     inkmap hold SET                                                    does the writing hold together: how alike strength and breadth of the ink are 2.4 to 19 mm apart
     inkmap grain SET [HAND]                                            greys, and roughness 1 to 8 pixels off
     inkmap jumps REAL.u8 H W MAP.u8.. [--jump .04]                     what the unwrap did and no ink: taken out of the maps
     inkmap measure NAME [--up 180] [--free PREFIX] MAP.png..           one line of measures; --head 1: the two lines above them. The MAPs end in -KKK.png and come in order, the scroll's last one last

   Closed ground (--free PREFIX): PREFIX.npy, u8, cells of 1.2 mm of the whole strip, 1 where it may be learnt from, PREFIX.cell the size of a cell in pixels; the rest of a map is as if it had not been read. A picture begins every 50 cm; the strip's own columns run from the core out.
   A window's weight is how plainly writing stands there: even lines, clean ground, strong strokes, and strokes that run upright as well as level (fibres run one way only).
   Lines: windows of 24 x 8 mm; how alike the share of marked papyrus is to itself so many mm further down. The plainest fifth of the windows speak for the scroll, in two ways: the distance most of them agree on within 6 %, and the likeness of all of them taken together. Where the two are alike within
   8 %, or one is twice the other, it is a measure; else `-`. Height: the same share laid over itself line by line, width of its hump at half height. Slant: mean lean of stroke edges within 30 degrees of upright, stretched as pages of ours of known slant ask for. Stroke: four times the mean distance
   of a marked place from the stroke's edge. Columns: the likeness of the marked share along the strip with itself moved on gives the step, its straight fall the gap. marked_plain, marked: share of read papyrus that is marked, in the windows that agree and in all with lines. blob: half of all marked
   ground lies in blobs of this size (mm2) or larger. bare_run, ink_run: along the lines, the middle length of bare places and the mean length of marks (mm). patchy: spread by mean of the marked share over the windows. tall: nine tenths of the marks are lower than this (mm). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>
#include "png8.h"
#define PI 3.14159265358979323846
enum { C = 640, P = 256, HT = 640, WD = 216, NLAG = 300 };
static const double U = .037448;

static int AC; static char **AV;
static const char *opt(const char *k, const char *d) { for (int i = 1; i + 1 < AC; i++) if (!strcmp(AV[i], k)) return AV[i + 1]; return d; }
static double optd(const char *k, double d) { const char *s = opt(k, nullptr); return s ? atof(s) : d; }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", nullptr); return p; }
static uint8_t *slurp(const char *f, size_t n) { uint8_t *p = xm(n); FILE *q = fopen(f, "rb"); if (!q || fread(p, 1, n, q) != n) die("cannot read", f); fclose(q); return p; }
static void spit(const char *f, const void *p, size_t n) { FILE *q = fopen(f, "wb"); if (!q || fwrite(p, 1, n, q) != n || fclose(q)) die("cannot write", f); }
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double quant(const double *v, int64_t n, double q) { double *t = xm((size_t)n * 8); memcpy(t, v, (size_t)n * 8), qsort(t, (size_t)n, 8, cmpd); const double a = q * (double)(n - 1); const int64_t i = (int64_t)a; const double r = t[i] + (a - (double)i) * (t[i + 1 < n ? i + 1 : i] - t[i]); free(t); return r; }
static int64_t mir(int64_t i, int64_t n) { for (;;) { if (i < 0) i = -1 - i; else if (i >= n) i = 2 * n - 1 - i; else return i; } }   /* beyond the edge as in a mirror */
typedef struct { double *v; int64_t n, r; } vec;
static void push(vec *a, double x) { if (a->n == a->r && !(a->v = realloc(a->v, (size_t)(a->r = 2 * a->r + 256) * 8))) die("no memory", nullptr); a->v[a->n++] = x; }
static void gauss1(const double *f, double *o, int64_t n, double s) { const int r = (int)(4 * s + .5); double *k = xm((size_t)(r + 1) * 8), z = 0; for (int i = 0; i <= r; i++) k[i] = exp(-.5 * i * i / s / s), z += i ? 2 * k[i] : k[i]; for (int64_t i = 0; i < n; i++) { double a = k[0] * f[i]; for (int q = 1; q <= r; q++) a += k[q] * (f[mir(i - q, n)] + f[mir(i + q, n)]); o[i] = a / z; } free(k); }

/* ---- hairlines: one pixel wide, dead straight along a row or a column over 2.4 mm, where the blocks a map was made of meet. No stroke and no fibre is that */
static void box1(const float *f, float *o, int64_t n, int size) { const int r = size / 2; double t = 0; for (int i = -r; i <= r; i++) t += f[mir(i, n)]; o[0] = (float)(t / size); for (int64_t i = 1; i < n; i++) t += (double)f[mir(i + r, n)] - (double)f[mir(i - 1 - r, n)], o[i] = (float)(t / size); }
static void unseam_cols(float *a, int64_t h, int64_t w)   /* lines that run down a column */
{
    const int run = 65; const size_t N = (size_t)(h * w); float *d = xm(N * 4), *z = xm(N * 4), *t = xm((size_t)h * 4), *o = xm((size_t)h * 4); uint8_t *s = xm(N), *g = xm(N);
    for (int64_t y = 0; y < h; y++) for (int64_t x = 2; x < w - 2; x++) { const float *q = a + y * w + x; if (q[0] > 0 && q[-1] > 0 && q[1] > 0 && q[-2] > 0 && q[2] > 0) { const float n1 = (q[-1] + q[1]) / 2, n2 = (q[-2] + q[2]) / 2; d[y * w + x] = q[0] - n1 - (n1 - n2) / 3; } }   /* a smooth bend gives 0 */
    for (int64_t x = 0; x < w; x++) {
        for (int64_t y = 0; y < h; y++) t[y] = d[y * w + x];
        box1(t, o, h, run); for (int64_t y = 0; y < h; y++) z[y * w + x] = fabsf(o[y]);
        box1(t, o, h, 9); for (int64_t y = 0; y < h; y++) g[y * w + x] = fabsf(o[y]) > 1;
        for (int64_t y = 0; y < h; y++) t[y] = fabsf(t[y]) > 1 ? copysignf(1, t[y]) : 0;
        box1(t, o, h, run); for (int64_t y = 0; y < h; y++) s[y * w + x] = fabsf(o[y]) > .7f;
    }
    for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < w; x++) { uint8_t *q = s + y * w + x; if (!*q) continue; float m = 0; for (int k = -2; k <= 2; k++) m = fmaxf(m, z[y * w + mir(x + k, w)]); *q = z[y * w + x] > 2.5f && z[y * w + x] >= m; }   /* the line itself: its neighbours bend too, the other way */
    for (int64_t x = 1; x < w - 1; x++) { int64_t last = -1000, nx = 0; for (int64_t y = 0; y < h; y++) { while (nx < h && nx <= y + run / 2) { if (s[nx * w + x]) last = nx; nx++; } t[y] = 0; if (last >= y - run / 2) t[y] = 1; } for (int64_t y = 0; y < h; y++) g[y * w + x] = g[y * w + x] && t[y] > 0 && a[y * w + x] > 0; }
    for (int64_t y = 0; y < h; y++) { float p = a[y * w]; for (int64_t x = 1; x < w - 1; x++) { const float c = a[y * w + x]; if (g[y * w + x] && p > 0 && a[y * w + x + 1] > 0) a[y * w + x] = (p + a[y * w + x + 1]) / 2; p = c; } }
    free(d), free(z), free(t), free(o), free(s), free(g);
}
static void unseam(uint8_t *u, int64_t h, int64_t w)
{
    float *a = xm((size_t)(h * w) * 4), *b = xm((size_t)(h * w) * 4); for (int64_t i = 0; i < h * w; i++) a[i] = u[i];
    unseam_cols(a, h, w); for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < w; x++) b[x * h + y] = a[y * w + x];
    unseam_cols(b, w, h); for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < w; x++) if (u[y * w + x]) u[y * w + x] = (uint8_t)fmaxf(1, rintf(b[x * h + y]));
    free(a), free(b);
}
static int number(const char *f) { const size_t n = strlen(f); int k; if (n < 8 || sscanf(f + n - 8, "-%3d.png", &k) != 1) die("a map's name has to end in -KKK.png", f); return k; }
static void closed(uint8_t *u, int64_t h, int64_t w, const char *f, const char *pre, int last, int64_t lastw)
{
    char p[1200]; snprintf(p, sizeof p, "%s.cell", pre); FILE *q = fopen(p, "rb"); double c = 0; if (!q || fscanf(q, "%lf", &c) != 1 || c <= 0) die("no list of closed ground", p);
    fclose(q), snprintf(p, sizeof p, "%s.npy", pre); if (!(q = fopen(p, "rb"))) die("no list of closed ground", p);
    uint8_t b[10]; char hd[4096] = ""; if (fread(b, 1, 10, q) != 10 || memcmp(b, "\x93NUMPY\1", 7)) die("not an array", p);
    const size_t n = b[8] | (size_t)b[9] << 8; long long R = 0, K = 0; if (n >= sizeof hd || fread(hd, 1, n, q) != n || !(strstr(hd, "|u1") || strstr(hd, "|b1")) || strstr(hd, "True") || sscanf(strstr(hd, "shape") ? strstr(hd, "shape") : "", "shape': (%lld, %lld", &R, &K) != 2) die("not an array of bytes by rows", p);
    uint8_t *F = xm((size_t)(R * K)); if (fread(F, 1, (size_t)(R * K), q) != (size_t)(R * K)) die("too short", p);
    fclose(q); const int64_t W0 = 13352, N = W0 * last + lastw - 15, k = number(f);
    for (int64_t y = 0; y < h; y++) { int64_t i = (int64_t)((double)y / c); if (i >= R) i = R - 1; for (int64_t x = 0; x < w; x++) { double j = ((double)N - .5 - (double)x - (double)(k * W0)) / c; j = j < 0 ? 0 : j > (double)(K - 1) ? (double)(K - 1) : j; if (!F[i * K + (int64_t)j]) u[y * w + x] = 0; } }
    free(F);
}
static void turn(uint8_t *u, int64_t n) { for (int64_t i = 0; i < n / 2; i++) { const uint8_t t = u[i]; u[i] = u[n - 1 - i], u[n - 1 - i] = t; } }

/* ---- plain places */
typedef struct { float *s, *t; int ny, nx, step; } grid_t;
static grid_t plain(const uint8_t *u, int64_t h, int64_t w, int step, double cover)
{
    grid_t G = {.step = step}; for (int64_t y = 0; y < (h - C + 1 > 1 ? h - C + 1 : 1); y += step) G.ny++;
    for (int64_t x = 0; x < (w - C + 1 > 1 ? w - C + 1 : 1); x += step) G.nx++;
    G.s = xm((size_t)(G.ny * G.nx) * 4), G.t = xm((size_t)(G.ny * G.nx) * 4); if (h < C || w < C) return G;
    const size_t N = (size_t)(h * w); float *p = xm(N * 4), *q = xm(N * 4);
    for (size_t i = 0; i < N; i++) p[i] = u[i] ? (float)(u[i] - 1) / 254 : .22f;
    for (int64_t y = 0; y < h; y++) { const float *a = p + mir(y - 1, h) * w, *b = p + y * w, *c = p + mir(y + 1, h) * w; for (int64_t x = 0; x < w; x++) q[y * w + x] = (float)(((double)a[x] + b[x] + c[x]) / 3); }
    for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < w; x++) { const float *a = q + y * w; p[y * w + x] = (float)(((double)a[mir(x - 1, w)] + a[x] + a[mir(x + 1, w)]) / 3); }
    double (*r)[8] = xm(C * sizeof *r), a[C], b[C];
    for (int i = 0; i < G.ny; i++) for (int j = 0; j < G.nx; j++) {
        const int64_t y = i * step, x = j * step; int64_t k = 0, ink = 0, cl = 0, st = 0, mid = 0; double gx = 0, gy = 0; memset(r, 0, C * sizeof *r);
        for (int64_t Y = y; Y < y + C; Y++) for (int64_t X = x; X < x + C; X++) {
            const float v = p[Y * w + X]; const int kk = u[Y * w + X] > 0; k += kk, cl += kk && v < .36f, st += v > .75f, mid += v > .45f; if (v > .6f) ink++, r[Y - y][(X - x) / 80] += 1 / 80.;
            gx += fabsf(v - (X ? p[Y * w + X - 1] : .22f)), gy += fabsf(v - (Y ? p[(Y - 1) * w + X] : .22f));
        }
        if ((double)k / C / C < cover) continue;
        const double d = (double)ink / (double)k; if (!(.012 < d && d < .22)) continue;
        double v = 1e-6, best = -9; int at = 0; for (int c = 0; c < 8; c++) { double m = 0, s = 0; for (int Y = 0; Y < C; Y++) a[Y] = r[Y][c]; gauss1(a, b, C, 4); for (int Y = 0; Y < C; Y++) m += b[Y] / C; for (int Y = 0; Y < C; Y++) r[Y][c] = b[Y] - m, s += (b[Y] - m) * (b[Y] - m) / C; v += s / 8; }
        for (int L = 90; L < 220; L += 3) { double s = 0; for (int Y = L; Y < C; Y++) for (int c = 0; c < 8; c++) s += r[Y][c] * r[Y - L][c]; s /= 8. * (C - L) * v; if (s > best) best = s, at = L; }
        const double clean = (double)cl / (double)k, iso = fmin(gx / (gy + 1e-6 * C * C), 1.1); G.s[i * G.nx + j] = (float)(fmax(0, best) * clean * clean * ((double)st / (double)(mid > 1 ? mid : 1)) * fmax(0, iso - .6)), G.t[i * G.nx + j] = (float)(at * U);
    }
    free(p), free(q), free(r); return G;
}
typedef struct { int64_t y, x; double s; } win;
static win *windows(const uint8_t *u, int64_t h, int64_t w, grid_t G, double least, double cover, int every, int *n)
{
    const int64_t W = w + 1; uint32_t *I[3]; for (int k = 0; k < 3; k++) I[k] = xm((size_t)((h + 1) * W) * 4);
    for (int64_t y = 0; y < h; y++) { uint32_t s[3] = {0}; for (int64_t x = 0; x < w; x++) { const int v = u[y * w + x]; const float p = (float)(v - 1) / 254; s[0] += v > 0, s[1] += v && p > .6f, s[2] += v && p > .42f; for (int k = 0; k < 3; k++) I[k][(y + 1) * W + x + 1] = I[k][y * W + x + 1] + s[k]; } }
    win *o = nullptr; int r = 0; *n = 0;
    for (int64_t y = 0; y < h - P; y += every) for (int64_t x = 0; x < w - P; x += every) {
        double b[3]; for (int k = 0; k < 3; k++) b[k] = (double)(int32_t)(I[k][(y + P) * W + x + P] - I[k][y * W + x + P] - I[k][(y + P) * W + x] + I[k][y * W + x]) / P / P;
        if (b[0] < cover) continue;
        /* the grid is 160 apart in the old sets, whatever step it was made with: kept, so that sets come out as they did */
        long i = lrint((double)(y + P / 2 - C / 2) / 160), j = lrint((double)(x + P / 2 - C / 2) / 160); i = i < 0 ? 0 : i >= G.ny ? G.ny - 1 : i, j = j < 0 ? 0 : j >= G.nx ? G.nx - 1 : j; const double s = G.s[i * G.nx + j];
        if (s < least || !(.015 < b[1] && b[1] < .22) || b[2] > .34) continue;
        if (*n == r && !(o = realloc(o, (size_t)(r = 2 * r + 256) * sizeof *o))) die("no memory", nullptr);
        o[(*n)++] = (win){y, x, fmin(s, .2)};
    }
    for (int k = 0; k < 3; k++) free(I[k]);
    return o;
}
static void wins_write(const char *dir, const char *nm, const win *W, int n, int64_t y0, int64_t x0) { char p[1200]; snprintf(p, sizeof p, "%s/%s.win", dir, nm); FILE *f = fopen(p, "wb"); if (!f) die("cannot open", p); for (int i = 0; i < n; i++) fprintf(f, "%lld %lld %.4f\n", (long long)(W[i].y - y0), (long long)(W[i].x - x0), W[i].s); if (fclose(f)) die("cannot write", p); }
static void even(uint8_t *u, int64_t *h, int64_t *w) { const int64_t W = *w / 2 * 2; if (W < *w) for (int64_t y = 1; y < *h; y++) memmove(u + y * W, u + y * *w, (size_t)W); *w = W, *h = *h / 2 * 2; }
static int cmd_piece(void)
{
    const char *f = AV[2], *dir = AV[3], *nm = AV[4], *fr = opt("--free", nullptr), *la = opt("--last", nullptr); const int loose = (int)optd("--loose", 0); const double least = optd("--least", .004);
    int64_t h, w, a, b; uint8_t *u = png_read(f, &w, &h); if (fr) { if (!la) die("--free needs --last", nullptr); free(png_read(la, &a, &b)), closed(u, h, w, f, fr, number(la), a); }
    if (optd("--mend", 1) > 0) unseam(u, h, w);
    if (optd("--up", 0) > 0) turn(u, h * w);
    even(u, &h, &w); grid_t G = plain(u, h, w, loose ? 80 : 160, loose ? .3 : .55); int n; win *W = windows(u, h, w, G, least, loose ? .6 : .85, loose ? 32 : 64, &n); if (n < 12) return 0;
    int64_t y0 = h, y1 = 0, x0 = w, x1 = 0; double s = 0; for (int i = 0; i < n; i++) { if (W[i].y < y0) y0 = W[i].y; if (W[i].y > y1) y1 = W[i].y; if (W[i].x < x0) x0 = W[i].x; if (W[i].x > x1) x1 = W[i].x; s += W[i].s; }
#define AT(v, n) ((v) < 0 ? 0 : (v) > (n) ? (n) : (v))
    y0 = AT(y0 - 320, h) / 2 * 2, x0 = AT(x0 - 320, w) / 2 * 2, y1 = AT(y1 + P + 320, h) / 2 * 2, x1 = AT(x1 + P + 320, w) / 2 * 2;
    for (int64_t y = y0; y < y1; y++) memmove(u + (y - y0) * (x1 - x0), u + y * w + x0, (size_t)(x1 - x0));
    char p[1200]; snprintf(p, sizeof p, "%s/%s.u8", dir, nm), spit(p, u, (size_t)((y1 - y0) * (x1 - x0))), wins_write(dir, nm, W, n, y0, x0);
    vec T = {0}; for (int i = 0; i < G.ny * G.nx; i++) if (G.s[i] > least) push(&T, G.t[i]);
    printf("%s\t%s\t%lld\t%lld\t%s\t%d\t%.2f\t%lld\t%lld\t%.3f\n", nm, AV[5], (long long)(y1 - y0), (long long)(x1 - x0), AV[6], n, s, (long long)y0, (long long)x0, T.n ? quant(T.v, T.n, .5) : 0); return 0;
}
static int cmd_made(void)
{
    int64_t h, w; uint8_t *u = png_read(AV[2], &w, &h); const int64_t hh = atoll(AV[4]), hw = atoll(AV[5]); uint8_t *k = slurp(AV[3], (size_t)(hh * hw)); for (int64_t y = 0; y < h; y++) for (int64_t x = 0; x < w; x++) if (!k[y % hh * hw + x % hw]) u[y * w + x] = 0;
    even(u, &h, &w); grid_t G = plain(u, h, w, 160, .55); int n; win *W = windows(u, h, w, G, .004, .85, 64, &n); if (n < 8) { fprintf(stderr, "%s: too little to see on it\n", AV[7]); return 0; }
    char p[1200]; snprintf(p, sizeof p, "%s/%s.u8", AV[6], AV[7]), spit(p, u, (size_t)(h * w)), memset(u, 0, (size_t)(h * w)), snprintf(p, sizeof p, "%s/%s.ln", AV[6], AV[7]), spit(p, u, (size_t)(h * w)), wins_write(AV[6], AV[7], W, n, 0, 0);
    printf("%s\t%s\t%lld\t%lld\t%s\n", AV[7], AV[8], (long long)h, (long long)w, AV[9]); return 0;
}

/* ---- measures */
static void along(const double *d, const uint8_t *k, int n, int lags, double *A, double *B)   /* d against itself moved on, where both are known: the sums, and what they would be at most */
{
    double m = 0, c = 0, *e = xm((size_t)n * 8); for (int i = 0; i < n; i++) if (k[i]) m += d[i], c++;
    for (int i = 0; i < n; i++) e[i] = k[i] ? d[i] - m / c : 0;
    for (int L = 0; L < lags; L++) { double s = 0, p = 0, q = 0; for (int i = 0; i + L < n; i++) s += e[i] * e[i + L], p += e[i] * e[i] * k[i + L], q += e[i + L] * e[i + L] * k[i]; A[L] = s, B[L] = sqrt(fmax(p * q, 1e-9)); }
    free(e);
}
static double top(const double *z, int p, int n) { if (p <= 0 || p >= n - 1) return p; const double q = z[p - 1] - 2 * z[p] + z[p + 1]; return p + (q != 0 ? .5 * (z[p - 1] - z[p + 1]) / q : 0); }
static int first(const double *z)   /* every second line is as good a likeness as every line: the first peak that is nearly as high as the highest */
{
    double m = 0; int any = 0; for (int p = 0; p < 2; p++) for (int j = 75; j < 290; j++) if (z[j] >= z[j - 1] && z[j] > z[j + 1]) { if (p) { if (z[j] >= .75 * m) return j; } else if (!any || z[j] > m) m = z[j], any = 1; } else if (p && m <= 0) return 0;
    return 0;
}
typedef struct { double s, L, H; int n; int64_t y, x; double *A, *B; } row;
typedef struct { uint8_t *u; int64_t h, w; } map_t;
static inline float pv(int v) { return v ? (float)(v - 1) / 254 : .22f; }
static int window(const map_t *m, int64_t y0, int64_t x0, row *o)
{
    double r0[HT], r[HT], z[NLAG]; uint8_t K[HT]; int nk = 0;
    for (int y = 0; y < HT; y++) { double s = 0; int n = 0; const uint8_t *q = m->u + (y0 + y) * m->w + x0; for (int x = 0; x < WD; x++) if (q[x]) { const double v = ((double)pv(q[x]) - .4) / .3; n++, s += v < 0 ? 0 : v > 1 ? 1 : v; } r0[y] = s / (n > 1 ? n : 1), K[y] = n > WD / 3, nk += K[y]; }
    if (nk < HT * .8) return 0;
    gauss1(r0, r, HT, 3); o->A = xm(NLAG * 8), o->B = xm(NLAG * 8), along(r, K, HT, NLAG, o->A, o->B); for (int i = 0; i < NLAG; i++) z[i] = o->A[i] / o->B[i];
    const int i = first(z); double lo = 9; for (int j = 20; j < i; j++) lo = fmin(lo, z[j]);
    if (!i || i == 75 || i == 289 || z[i] - lo < .35) { free(o->A), free(o->B); return 0; }
    o->s = z[i] - lo; const double L = o->L = top(z, i, NLAG); double h[40] = {0}, c[40] = {0}, g[40], t[40], cs = 0, sn = 0; for (int y = 0; y < HT; y++) if (K[y]) { const int b = (int)(fmod(y / L, 1) * 40); h[b] += r[y], c[b]++; }
    for (int b = 0; b < 40; b++) h[b] /= fmax(c[b], 1), cs += h[b] * cos(2 * PI * b / 40), sn += h[b] * sin(2 * PI * b / 40);
    const int sh = 20 - (int)(atan2(sn, cs) / 2 / PI * 40); for (int b = 0; b < 40; b++) g[((b + sh) % 40 + 40) % 40] = h[b];
    memcpy(t, g, sizeof t), qsort(t, 40, 8, cmpd); double a = 0, e = 0; for (int b = 0; b < 8; b++) a += t[b] / 8, e += t[39 - b] / 8;
    const double mid = (a + e) / 2; int p = 20, q = 20; while (p > 0 && g[p - 1] > mid) p--;
    while (q < 39 && g[q + 1] > mid) q++;
    o->H = (q - p + 1) / 40. * L; return 1;
}
static void edge(const map_t *m, int64_t y0, int64_t x0, double *sl, double *sw, double *ar, double *es)   /* lean of the strokes' edges; how far marked places lie from the edge */
{
    static double p[HT][WD], g[HT][WD], d[HT][WD]; double a[HT], b[HT];
    for (int y = 0; y < HT; y++) for (int x = 0; x < WD; x++) p[y][x] = pv(m->u[(y0 + y) * m->w + x0 + x]);
    for (int x = 0; x < WD; x++) { for (int y = 0; y < HT; y++) a[y] = p[y][x]; gauss1(a, b, HT, 1.5); for (int y = 0; y < HT; y++) g[y][x] = b[y]; }
    for (int y = 0; y < HT; y++) { memcpy(a, g[y], sizeof g[y]), gauss1(a, g[y], WD, 1.5); }
    for (int y = 0; y < HT; y++) for (int x = 0; x < WD; x++) {
        const double gy = y && y < HT - 1 ? (g[y + 1][x] - g[y - 1][x]) / 2 : y ? g[y][x] - g[y - 1][x] : g[1][x] - g[0][x], gx = x && x < WD - 1 ? (g[y][x + 1] - g[y][x - 1]) / 2 : x ? g[y][x] - g[y][x - 1] : g[y][1] - g[y][0], e = hypot(gx, gy), t = atan2(gy * ((gx > 0) - (gx < 0)), fabs(gx)) * 180 / PI;
        if (fabs(t) < 30 && e > .04) *sl += t * e, *sw += e;
    }
    for (int x = 0; x < WD; x++) { double c = 1e6; for (int y = 0; y < HT; y++) c = p[y][x] > .5 ? c + 1 : 0, d[y][x] = c; c = 1e6; for (int y = HT - 1; y >= 0; y--) c = p[y][x] > .5 ? c + 1 : 0, d[y][x] = fmin(d[y][x], c); }
    for (int y = 0; y < HT; y++) for (int x = 0; x < WD; x++) if (p[y][x] > .5) { double c = d[y][x] * d[y][x]; for (int k = 1; (double)k * k < c; k++) { if (x >= k) c = fmin(c, (double)k * k + d[y][x - k] * d[y][x - k]); if (x + k < WD) c = fmin(c, (double)k * k + d[y][x + k] * d[y][x + k]); } *ar += 1, *es += sqrt(c); }
}
static int32_t root(int32_t *p, int32_t i) { while (p[i] != i) i = p[i] = p[p[i]]; return i; }
static void blobs(const map_t *m, double ln, vec *bl, vec *tl)
{
    const int64_t w = m->w, N = m->h * w; if (N > INT32_MAX) die("too large a map", nullptr);
    int32_t *p = xm((size_t)N * 4); for (int64_t i = 0; i < N; i++) { p[i] = (int32_t)i; if (!(pv(m->u[i]) > .5f)) { p[i] = -1; continue; } if (i % w && p[i - 1] >= 0) p[i] = root(p, (int32_t)i - 1); if (i >= w && p[i - w] >= 0) { const int32_t a = root(p, (int32_t)(i - w)), b = root(p, p[i]); if (a < b) p[b] = a; else p[a] = b; } }
    int32_t *c = xm((size_t)N * 4), *lo = xm((size_t)N * 4); for (int64_t i = 0; i < N; i++) if (p[i] >= 0) { const int32_t r = root(p, (int32_t)i); p[i] = r, c[r]++; lo[r] = (int32_t)(i / w); }   /* lo: the last row; the root is the first place, in the first row */
    for (int64_t i = 0; i < N; i++) if (c[i]) { const double z = c[i] * U * U; if (z > .15) { push(bl, z); const int t = lo[i] - (int32_t)(i / w) + 1; if (t < 1.1 * ln) push(tl, t); } }
    free(p), free(c), free(lo);
}
static double share(const map_t *M, const row *r) { const map_t *m = M + r->n; double a = 0, k = 0; for (int y = 0; y < HT; y++) for (int x = 0; x < WD; x++) { const int v = m->u[(r->y + y) * m->w + r->x + x]; k += v > 0, a += v && pv(v) > .5f; } return a / fmax(k, 1); }
static int cmd_measure(void)
{
    const char *fr = opt("--free", nullptr); if (optd("--head", 0) > 0) printf("# lengths in mm, slant in degrees to the right; made by src/inkmap.c from our ink maps\n# scroll\twindows\tstands_out\tline\tline_pooled\tline_share\theight\tslant\tstroke\tstep\tstep_stands_out\tcgap\twritten\tmarked_plain\tmarked\tblob\tbare_run\tink_run\tpatchy\ttall\n");
    int at = 3; while (at + 1 < AC && !strncmp(AV[at], "--", 2)) at += 2;
    const int nm = AC - at; if (nm < 1) die("no maps of", AV[2]);
    map_t *M = xm((size_t)nm * sizeof *M); row *R = nullptr; int n = 0, rr = 0;
    for (int i = nm - 1; i >= 0; i--) M[i].u = png_read(AV[at + i], &M[i].w, &M[i].h);
    for (int i = 0; i < nm; i++) { if (fr) closed(M[i].u, M[i].h, M[i].w, AV[at + i], fr, number(AV[AC - 1]), M[nm - 1].w); }
    for (int i = 0; i < nm; i++) {
        map_t *m = M + i; if (optd("--up", 0) > 0) turn(m->u, m->h * m->w);
        for (int64_t y = 0; y + HT <= m->h; y += 160) for (int64_t x = 0; x + WD <= m->w; x += WD) {
            int k = 0, d = 0; for (int Y = 0; Y < HT; Y++) for (int X = 0; X < WD; X++) { const int v = m->u[(y + Y) * m->w + x + X]; k += v > 0, d += v && pv(v) > .6f; }
            if (k < .6 * HT * WD || d < .012 * HT * WD) continue;
            row q = {.n = i, .y = y, .x = x}; if (!window(m, y, x, &q)) continue;
            if (n == rr && !(R = realloc(R, (size_t)(rr = 2 * rr + 256) * sizeof *R))) die("no memory", nullptr);
            R[n++] = q;
        }
    }
    if (n < 8) { fprintf(stderr, "%s: too few plain lines, %d\n", AV[2], n); return 0; }
    vec s = {0}, L = {0}, t = {0}, H = {0}, St = {0}; for (int i = 0; i < n; i++) push(&s, R[i].s);
    const double cut = quant(s.v, n, .8); int *B = xm((size_t)n * 4), nb = 0, *G = xm((size_t)n * 4), ng = 0; double zA[NLAG] = {0}, zB[NLAG] = {0}, z[NLAG], best = -1; int bi = 0;
    for (int i = 0; i < n; i++) if (R[i].s >= cut) { B[nb++] = i, push(&L, R[i].L); for (int k = 0; k < NLAG; k++) zA[k] += R[i].A[k], zB[k] += R[i].B[k]; }
    for (int i = 0; i < nb; i++) { double c = 0; for (int j = 0; j < nb; j++) c += fabs(L.v[j] / L.v[i] - 1) < .06; if (c / nb > best) best = c / nb, bi = i; }
    for (int j = 0; j < nb; j++) if (fabs(L.v[j] / L.v[bi] - 1) < .06) push(&t, L.v[j]);
    const double ln = quant(t.v, t.n, .5); for (int k = 0; k < NLAG; k++) z[k] = zA[k] / zB[k];
    const int f = first(z); const double two = f ? top(z, f, NLAG) : 0, sure = two > 0 && fabs(ln / two - 1) < .08 ? ln : two > 0 && fabs(ln / two / 2 - 1) < .08 ? two : 0;
    double sl = 0, sw = 0, ar = 0, es = 0, mp = 0, ma = 0, mr = 0, mn = 0; vec gp = {0}, bl = {0}, tl = {0};
    for (int i = 0; i < nb; i++) if (fabs(L.v[i] / ln - 1) < .06) G[ng++] = B[i];
    for (int i = 0; i < ng; i++) {
        const row *r = R + G[i]; const map_t *m = M + r->n; push(&H, r->H), push(&St, r->s), edge(m, r->y, r->x, &sl, &sw, &ar, &es), mp += share(M, r) / ng;
        double v[HT], g[HT], q[HT], lo = 0, hi = 0; int kn[HT]; for (int y = 0; y < HT; y++) { v[y] = 0, kn[y] = 0; for (int x = 0; x < WD; x++) { const int c = m->u[(r->y + y) * m->w + r->x + x]; v[y] += c && pv(c) > .5f, kn[y] += c > 0; } }
        gauss1(v, g, HT, 3), memcpy(q, g, sizeof q), qsort(q, HT, 8, cmpd); for (int k = 0; k < HT / 5; k++) lo += q[k] / (HT / 5), hi += q[HT - 1 - k] / (HT / 5);
        int c4 = 0; for (int y = 0; y < HT; y++) if (g[y] > (lo + hi) / 2 && kn[y] > .95 * WD && c4++ % 4 == 0) { int b = -1, e = -1; for (int x = 0; x <= WD; x++) { const int c = x < WD ? m->u[(r->y + y) * m->w + r->x + x] : 0, a = c && pv(c) > .5f; if (a && b < 0) { b = x; if (e >= 0) push(&gp, x - e); } if (!a && b >= 0) { if (b > 0 && x < WD) mr += x - b, mn++; b = -1, e = x; } } }
    }
    vec sh = {0}; for (int i = 0; i < n; i++) push(&sh, share(M, R + i)), ma += sh.v[i] / n;
    double sd = 0; for (int i = 0; i < n; i++) sd += (sh.v[i] - ma) * (sh.v[i] - ma) / n;
    for (int k = 0; k < nm; k++) { int has = 0; for (int i = 0; i < ng; i++) has |= R[G[i]].n == k; if (has) blobs(M + k, ln, &bl, &tl); }
    double half = 0, sum = 0, a = 0; if (bl.n) { qsort(bl.v, (size_t)bl.n, 8, cmpd); for (int64_t i = 0; i < bl.n; i++) sum += bl.v[i]; for (int64_t i = 0; i < bl.n && !(half > 0); i++) if ((a += bl.v[i]) >= sum / 2) half = bl.v[i]; }
    /* columns: the share marked, over the height where lines were found */
    vec wr = {0}; double num[460] = {0}, den[460] = {0}; int any = 0;
    for (int k = 0; k < nm; k++) {
        vec yy = {0}; for (int i = 0; i < n; i++) if (R[i].n == k) push(&yy, (double)R[i].y);
        if (yy.n < 8) continue;
        const int64_t y0 = (int64_t)quant(yy.v, yy.n, .05), y1 = (int64_t)quant(yy.v, yy.n, .95) + HT; push(&wr, (double)(y1 - y0) * U); const int c = (int)(M[k].w / 8); double *q = xm((size_t)c * 8), *d = xm((size_t)c * 8), *e = xm((size_t)c * 8), dm = 0; uint8_t *K = xm((size_t)c); int nk = 0;
        for (int x = 0; x < c; x++) { double v = 0, kk = 0; for (int64_t y = y0; y < y1; y++) for (int b = 0; b < 8; b++) { const int p = M[k].u[y * M[k].w + 8 * x + b]; kk += p > 0, v += p && pv(p) > .5f; } q[x] = v / fmax(kk, 1), K[x] = kk > 4. * (double)(y1 - y0), nk += K[x]; }
        if (nk < 300) continue;
        gauss1(q, d, c, 3); for (int x = 0; x < c; x++) if (K[x]) dm += d[x] / nk;
        for (int x = 0; x < c; x++) e[x] = K[x] ? d[x] : dm;
        gauss1(e, q, c, 250); for (int x = 0; x < c; x++) d[x] -= q[x];
        double A[460] = {0}, E[460] = {0}; along(d, K, c, c - 50 < 460 ? c - 50 : 460, A, E); for (int x = 0; x < 460; x++) num[x] += A[x], den[x] += E[x]; any = 1;
    }
    char cs[3][24] = {"-", "-", "-"};
    if (any) {
        double v[460], lo = 9; int i = 110; for (int x = 0; x < 460; x++) v[x] = num[x] / fmax(den[x], 1e-9); for (int x = 110; x < 430; x++) if (v[x] > v[i]) i = x;
        for (int x = 20; x < i; x++) lo = fmin(lo, v[x]);
        snprintf(cs[1], 24, "%.2f", v[i] - lo);
        if (v[i] - lo >= .25 && v[i] >= .08 && i != 110 && i != 429) { double b = 9; for (int x = 4; x < i / 2; x++) b = fmin(b, v[x]); int j = 4; while (j < i / 2 && !(v[j] < b + .1 * (v[4] - b))) j++; snprintf(cs[0], 24, "%.0f", top(v, i, 460) * 8 * U), snprintf(cs[2], 24, "%.0f", j * 8 * U); }   /* a box wave's likeness falls in a straight line until it is moved by the narrower of gap and column */
    }
    char ls[24] = "-"; if (sure > 0) snprintf(ls, 24, "%.2f", sure * U);
    printf("%s\t%d\t%.2f\t%s\t%.2f\t%.2f\t%.2f\t%.1f\t%.2f\t%s\t%s\t%s\t%.0f\t%.3f\t%.3f\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f\n", AV[2], n, quant(St.v, St.n, .5), ls, two * U, best, quant(H.v, H.n, .5) * U, 2.4 * (.7 + sl / fmax(sw, 1e-9)), 4 * es / fmax(ar, 1) * U, cs[0], cs[1], cs[2], wr.n ? quant(wr.v, wr.n, .5) : 0, mp, ma, half, gp.n ? quant(gp.v, gp.n, .5) * U : 0, mn > 0 ? mr / mn * U : 0, sqrt(sd) / ma, tl.n ? quant(tl.v, tl.n, .9) * U : 0);
    return 0;
}
/* ---- pages and places for the judges */
static int cmd_place(void)   /* the plainest H x W of a piece */
{
    const char *S = AV[2], *nm = AV[3], *out = AV[6]; const int64_t h = atoll(AV[4]), w = atoll(AV[5]), H = (h < 1024 ? h : 1024) / 8 * 8, W = (w < 1536 ? w : 1536) / 8 * 8; char p[1200]; static win V[1 << 18]; int n = 0;
    snprintf(p, sizeof p, "%s/%s.win", S, nm); FILE *f = fopen(p, "rb"); if (!f) die("cannot open", p);
    for (long long a, b; n < 1 << 18 && fscanf(f, "%lld %lld %lf", &a, &b, &V[n].s) == 3; n++) V[n].y = a, V[n].x = b;
    fclose(f); double best = 0; int64_t by = 0, bx = 0;
#define IN(v) ((v).y >= y && (v).y <= y + H - P && (v).x >= x && (v).x <= x + W - P)
    for (int64_t y = 0; y + H <= h; y += 256) for (int64_t x = 0; x + W <= w; x += 256) { double s = 0; for (int i = 0; i < n; i++) if (IN(V[i])) s += V[i].s; if (s > best) best = s, by = y, bx = x; }
    if (best <= 0) return 0;
    for (int e = 0; e < 2; e++) { snprintf(p, sizeof p, "%s/%s.%s", S, nm, e ? "ln" : "u8"); uint8_t *u = slurp(p, (size_t)(h * w)); for (int64_t y = 0; y < H; y++) memmove(u + y * W, u + (by + y) * w + bx, (size_t)W); snprintf(p, sizeof p, "%s/%s.%s", out, nm, e ? "ln" : "u8"), spit(p, u, (size_t)(H * W)), free(u); }
    const int64_t y = by, x = bx; int k = 0; for (int i = 0; i < n; i++) if (IN(V[i])) V[k++] = V[i];
    wins_write(out, nm, V, k, y, x); printf("%lld %lld\n", (long long)H, (long long)W); return 0;
}
static int cmd_holes(void) { struct { uint8_t *p; size_t n; } v[2]; for (int i = 0; i < 2; i++) { FILE *f = fopen(AV[2 + i], "rb"); if (!f || fseek(f, 0, SEEK_END)) die("cannot open", AV[2 + i]); v[i].n = (size_t)ftell(f), fclose(f), v[i].p = slurp(AV[2 + i], v[i].n); } if (v[0].n != v[1].n) die("not of one size", AV[2]); for (size_t i = 0; i < v[0].n; i++) if (!v[1].p[i]) v[0].p[i] = 0; spit(AV[2], v[0].p, v[0].n); return 0; }
static int cmd_side(void)
{
    enum { H = 1000, W = 1300, T = 30 }; const char *S = AV[2], *hd = AV[3], *m = AV[4]; char p[1200], nm[256], h2[256], bn[256] = "", l[4096], note[700]; double best = 0; int64_t bh = 0, bw = 0, by = 0, bx = 0; static win V[1 << 18]; static uint8_t o[(H + T) * (2 * W + 12)];
    snprintf(p, sizeof p, "%s/pieces.tsv", S); FILE *f = fopen(p, "rb"); if (!f) die("cannot open", p);
    while (fgets(l, sizeof l, f)) {
        long long h, w; if (*l == '#' || sscanf(l, "%255s %255s %lld %lld", nm, h2, &h, &w) != 4 || strcmp(h2, hd) || h < H || w < W) continue;
        snprintf(p, sizeof p, "%s/%s.win", S, nm); FILE *g = fopen(p, "rb"); int n = 0; if (!g) continue;
        for (long long a, b; n < 1 << 18 && fscanf(g, "%lld %lld %lf", &a, &b, &V[n].s) == 3; n++) V[n].y = a, V[n].x = b;
        fclose(g), snprintf(p, sizeof p, "%s/%s.u8", S, nm); uint8_t *u = slurp(p, (size_t)(h * w));
        for (int64_t y = 0; y + H <= h; y += 200) for (int64_t x = 0; x + W <= w; x += 200) { double s = 0; int k = 0, z = 0; for (int i = 0; i < n; i++) if (V[i].y >= y && V[i].y < y + H - P && V[i].x >= x && V[i].x < x + W - P) s += V[i].s; if (s <= 0) continue; for (int Y = 0; Y < H; Y += 8) for (int X = 0; X < W; X += 8) z++, k += u[(y + Y) * w + x + X] > 0; s *= (double)k / z * k / z; if (s > best) best = s, by = y, bx = x, bh = h, bw = w, strcpy(bn, nm); }
        free(u);
    }
    fclose(f); if (best <= 0) die("no place large enough of", hd);
    memset(o, 255, sizeof o); const int64_t ow = 2 * W + 12; snprintf(p, sizeof p, "%s/%s.u8", S, bn); uint8_t *u = slurp(p, (size_t)(bh * bw)); for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { const int v = u[(by + y) * bw + bx + x]; o[(y + T) * ow + x] = (uint8_t)(255 - (v ? v : 1)); }
    long long mh = 0, mw = 0; snprintf(p, sizeof p, "%s.txt", m); if (!(f = fopen(p, "rb"))) die("cannot open", p);
    while (fgets(l, sizeof l, f)) sscanf(l, "n %lld %lld", &mh, &mw); fclose(f); if (mh < 2 || mw < 2) die("no size in", p);
    snprintf(p, sizeof p, "%s.letters", m); if (!(f = fopen(p, "rb"))) die("cannot open", p);
    double y0 = 1e9, x0 = 1e9; while (fgets(l, sizeof l, f)) { const char *q = l; for (int i = 0; i < 7 && q; i++) q = strchr(q + 1, '\t'); double a, b; if (q && *l >= '0' && *l <= '9' && sscanf(q, "%lf %lf", &a, &b) == 2) x0 = fmin(x0, a), y0 = fmin(y0, b); }
    fclose(f), snprintf(p, sizeof p, "%s.ink", m), u = slurp(p, (size_t)(mh * mw)); const int64_t sy = (int64_t)fmax(0, y0 / 2 - 120), sx = (int64_t)fmax(0, x0 / 2 - 120); for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if (2 * (sy + y) < mh && 2 * (sx + x) < mw) o[(y + T) * ow + W + 12 + x] = (uint8_t)(255 - u[2 * (sy + y) * mw + 2 * (sx + x)]);
    snprintf(note, sizeof note, "REAL: ink map of PHerc%s", hd), png_text(o, ow, H + T, 6, 7, 2, note), snprintf(note, sizeof note, "MADE UP, no real scroll says this: in the style of %s", hd), png_text(o, ow, H + T, W + 18, 7, 2, note), png_write(AV[5], o, ow, H + T); return 0;
}

/* ---- the dials of a hand: letter width, gap, wear and its grain by drawing pages until they measure like the scroll. HISTORY: a page a line, its row of the table and, after a tab, its line of measures (or nothing: no lines were seen on it). Prints the row to draw next, or `done` and the row to keep.
   Line, slant, column and gap are the scroll's own where they are measures at all; the height is a share of the line distance, a rule and no measurement (docs/text.md) */
enum { ND = 5, NS = 8 };
static const double WT[NS] = {1, .7, .35, 1, 1, .5, 2, .5}; static const int SC[NS] = {13, 14, 15, 16, 17, 18, 19, 6};   /* marked_plain marked blob bare_run ink_run patchy tall height */
static double far(const double *y, const double *want) { double a = 0, b = 0; for (int i = 0; i < NS; i++) a += pow((y[i] - want[i]) * WT[i], 2), b += WT[i] * WT[i]; return sqrt(a / b); }
static int fields(char *l, char **v, int m) { int n = 0; l[strcspn(l, "\r\n")] = 0; for (char *p = l; n < m;) { v[n++] = p; if (!(p = strchr(p, '\t'))) break; *p++ = 0; } return n; }
static int cmd_aim(void)
{
    static const char *D[ND] = {"height", "width", "gap", "wear", "grain"}; static const int DC[ND] = {1, 2, 3, 19, 20}; const int n1 = (int)optd("--first", 14), n2 = (int)optd("--more", 8); const double share = optd("--share", .4); const char *sb = opt("--scribe", "-");
    double lo[ND] = {1.1, .7, .1, .03, .1}, hi[ND] = {2.7, 1.7, 1.1, .75, .98}, want[NS], X[256][ND], Y[256][NS]; char l[8192], *v[64], no[64] = "", mm[20][64]; int ok = 0, t = 0, n = 0;
    FILE *f = fopen(AV[2], "rb"); if (!f) die("cannot open", AV[2]);
    while (!ok && fgets(l, sizeof l, f)) if (*l != '#' && fields(l, v, 64) >= 20 && !strcmp(v[0], AV[3])) { for (int i = 0; i < 20; i++) snprintf(mm[i], 64, "%s", v[i]); ok = 1; }
    fclose(f); if (!ok) die("no measures of", AV[3]);
    for (int i = 0; i < NS; i++) want[i] = log(fmax(1e-3, atof(mm[SC[i]])));
    double line = 5; if (!strcmp(mm[3], "-")) strcat(no, "line,"); else if ((line = atof(mm[3])) > 4 * atof(mm[6])) line /= 2, strcat(no, "line:half,");   /* line by height of the hump is 2.3 to 3.6 in six scrolls and 4.6 to 5.8 in five, none between: those are every second line */
    double col = 55, cg = 10; if (!strcmp(mm[9], "-")) strcat(no, "col,"); else cg = atof(mm[11]), col = atof(mm[9]) - cg;
    if (*no) no[strlen(no) - 1] = 0; else strcpy(no, "-");
    if (share > 0) lo[0] = share * line, hi[0] = lo[0] + .02;
    if ((f = fopen(AV[4], "rb"))) { while (n < 256 && fgets(l, sizeof l, f)) { const int k = fields(l, v, 64); t++; if (k < 24 + 20) continue; for (int i = 0; i < ND; i++) X[n][i] = (atof(v[DC[i]]) - lo[i]) / (hi[i] - lo[i]); for (int i = 0; i < NS; i++) Y[n][i] = log(fmax(1e-3, atof(v[24 + SC[i]]))); n++; } fclose(f); }
    int bi = 0; for (int i = 1; i < n; i++) if (far(Y[i], want) < far(Y[bi], want)) bi = i;
    double x[ND] = {0}, miss = -1; const int done = t >= n1 + n2; if (done && n < 8) die("too few pages showed lines:", AV[3]);
    if (done) { for (int i = 0; i < ND; i++) x[i] = X[bi][i]; miss = 100 * (exp(far(Y[bi], want)) - 1); }
    else if (t < n1 || n < 8) { double g = 1; for (int i = 0; i < ND; i++) g /= 1.13472413840, x[i] = fmod(.5 + (t + 1) * g, 1); }   /* evenly spread */
    else {   /* straight lines through what was drawn, the nearer pages counting for more; the best place on them within the ranges, not too far from the best page */
        double A[ND + 1][ND + 1 + NS] = {0}; for (int p = 0; p < n; p++) { const double w = exp(-6 * far(Y[p], want)); double r[ND + 1] = {1}; for (int i = 0; i < ND; i++) r[i + 1] = X[p][i]; for (int i = 0; i <= ND; i++) { for (int j = 0; j <= ND; j++) A[i][j] += w * r[i] * r[j]; for (int j = 0; j < NS; j++) A[i][ND + 1 + j] += w * r[i] * Y[p][j]; } }
        for (int i = 1; i <= ND; i++) A[i][i] += .02;
        for (int i = 0; i <= ND; i++) { int b = i; for (int j = i; j <= ND; j++) if (fabs(A[j][i]) > fabs(A[b][i])) b = j; for (int k = 0; k < ND + 1 + NS; k++) { const double q = A[i][k]; A[i][k] = A[b][k], A[b][k] = q; } for (int j = 0; j <= ND; j++) if (j != i) { const double q = A[j][i] / A[i][i]; for (int k = i; k < ND + 1 + NS; k++) A[j][k] -= q * A[i][k]; } }
        double best = 1e9; uint64_t s = (uint64_t)t * 0x9e3779b97f4a7c15u + 1; for (int k = 0; k < 60000; k++) { double z[ND], e = 0; for (int i = 0; i < ND; i++) { s ^= s << 13, s ^= s >> 7, s ^= s << 17; z[i] = (double)(s >> 11) * 0x1p-53; e += .15 * pow(z[i] - X[bi][i], 2); } for (int j = 0; j < NS; j++) { double q = A[0][ND + 1 + j] / A[0][0]; for (int i = 0; i < ND; i++) q += z[i] * A[i + 1][ND + 1 + j] / A[i + 1][i + 1]; e += pow((q - want[j]) * WT[j], 2); } if (e < best) best = e, memcpy(x, z, sizeof z); }
    }
    for (int i = 0; i < ND; i++) x[i] = lo[i] + x[i] * (hi[i] - lo[i]);
    const int own = strcmp(sb, "-") != 0;
    if (done) { fprintf(stderr, "%s:", AV[3]); for (int i = 0; i < ND; i++) fprintf(stderr, " %s %.2f", D[i], x[i]); fprintf(stderr, "; miss %.0f %%\n", miss); }
    printf("%s%s\t%.3f\t%.3f\t%.3f\t%.2f\t%.0f\t%.0f\t34\t%.1f\t1.5\t.34\t.25\t35\t%s\t%s\t.05\t0\t11\t0\t%.3f\t%.3f\t%s\t", done ? "done " : "", AV[3], x[0], x[1], x[2], line, col, cg, atof(mm[7]), own ? ".01" : ".035", own ? ".01" : ".02", x[3], x[4], sb); if (done) printf("%.0f\t%s\n", miss, no); else printf("-\t%s\n", no);
    return 0;
}
static int cmd_open(void) { int64_t h, w, a, b; uint8_t *u = png_read(AV[2], &w, &h); free(png_read(AV[4], &a, &b)), closed(u, h, w, AV[2], AV[3], number(AV[4]), a), spit(AV[5], u, (size_t)(h * w)); return 0; }
static int cmd_unseam(void) { const int64_t h = atoll(AV[3]), w = atoll(AV[4]); uint8_t *u = slurp(AV[2], (size_t)(h * w)); unseam(u, h, w), spit(AV[5], u, (size_t)(h * w)); return 0; }
/* a set made smaller K times, for a critic that sees K times as wide (src/judge2d.h): SET OUT K. Windows: wherever most of 256 x 256 was read */
static int cmd_smaller(void)
{
    const int k = atoi(AV[4]); char a[1200], l[512], nm[64], hd[32], use[16]; long long h, w; if (k < 1) die("how many times smaller?", AV[4]);
    snprintf(a, sizeof a, "%s/pieces.tsv", AV[2]); FILE *f = fopen(a, "rb"), *o; snprintf(a, sizeof a, "%s/pieces.tsv", AV[3]); o = fopen(a, "wb"); if (!f || !o) die("cannot open", a);
    while (fgets(l, sizeof l, f)) if (*l != '#' && sscanf(l, "%63s %31s %lld %lld %15s", nm, hd, &h, &w, use) == 5) {
        const int64_t H = h / k, W = w / k; if (H < P || W < P) continue;
        snprintf(a, sizeof a, "%s/%s.u8", AV[2], nm); uint8_t *u = slurp(a, (size_t)(h * w)), *v = xm((size_t)(H * W));
        for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < W; x++) { int s = 0, n = 0; for (int i = 0; i < k * k; i++) { const int q = u[(y * k + i / k) * w + x * k + i % k]; s += q, n += q > 0; } v[y * W + x] = (uint8_t)(2 * n >= k * k ? (s + n / 2) / n : 0); }
        snprintf(a, sizeof a, "%s/%s.win", AV[3], nm); FILE *g = fopen(a, "wb"); if (!g) die("cannot write", a);
        int nw = 0; for (int64_t y = 0; y + P <= H; y += 32) for (int64_t x = 0; x + P <= W; x += 32) { int n = 0; for (int i = 0; i < P * P; i += 7) n += v[(y + i / P) * W + x + i % P] > 0; if (7 * n > P * P / 2) fprintf(g, "%lld %lld 1\n", (long long)y, (long long)x), nw++; }
        fclose(g); snprintf(a, sizeof a, "%s/%s.u8", AV[3], nm), spit(a, v, (size_t)(H * W)); memset(v, 0, (size_t)(H * W)); snprintf(a, sizeof a, "%s/%s.ln", AV[3], nm), spit(a, v, (size_t)(H * W)); free(u), free(v);
        if (nw) fprintf(o, "%s\t%s\t%lld\t%lld\t%s\n", nm, hd, (long long)H, (long long)W, use);
    }
    fclose(f), fclose(o); return 0;
}
/* does the writing hold together? SET: over cells of 1.2 mm, how strong the ink stands along the bare lines (mean grey there) and how broad it is (marked pixels for each of a line), each less its mean over the piece; its spread, and how alike two cells are
   2.4, 4.8, 9.6 and 19 mm apart along the lines of writing and across them. Pieces with the same lines may be held against one another */
static int cmd_hold(void)
{
    enum { K = 32, NL = 4 }; static const int lag[NL] = {2, 4, 8, 16}; char a[1200], l[512], nm[64], hd[32], use[16]; long long h, w; double c[2][2][NL] = {0}, n[2][2][NL] = {0}, v[2] = {0}, vn[2] = {0}, mean[2] = {0};
    snprintf(a, sizeof a, "%s/pieces.tsv", AV[2]); FILE *f = fopen(a, "rb"); if (!f) die("cannot open", a);
    while (fgets(l, sizeof l, f)) if (*l != '#' && sscanf(l, "%63s %31s %lld %lld %15s", nm, hd, &h, &w, use) == 5) {
        const int64_t H = h / K, W = w / K; double *s[2] = {xm((size_t)(H * W) * 8), xm((size_t)(H * W) * 8)}; snprintf(a, sizeof a, "%s/%s.u8", AV[2], nm); uint8_t *u = slurp(a, (size_t)(h * w)); snprintf(a, sizeof a, "%s/%s.ln", AV[2], nm); uint8_t *ln = slurp(a, (size_t)(h * w));
        for (int64_t i = 0; i < H * W; i++) { double g = 0, m = 0, b = 0, r = 0; for (int j = 0; j < K * K; j++) { const int64_t q = (i / W * K + j / K) * w + i % W * K + j % K; if (!u[q]) continue; r++, b += u[q] > 140; if (ln[q] > 178) g += (u[q] - 1) / 254., m++; } if (r < K * K / 2 || m < 24) s[0][i] = s[1][i] = NAN; else s[0][i] = g / m, s[1][i] = b / m; }
        for (int q = 0; q < 2; q++) {
            double t = 0, k = 0; for (int64_t i = 0; i < H * W; i++) if (!isnan(s[q][i])) t += s[q][i], k++;
            if (k < 50) continue;
            t /= k, mean[q] += t * k; for (int64_t i = 0; i < H * W; i++) s[q][i] -= t, v[q] += isnan(s[q][i]) ? 0 : s[q][i] * s[q][i]; vn[q] += k;
            for (int d = 0; d < 2; d++) for (int j = 0; j < NL; j++) for (int64_t y = 0; y + (d ? lag[j] : 0) < H; y++) for (int64_t x = 0; x + (d ? 0 : lag[j]) < W; x++) { const double p = s[q][y * W + x], z = s[q][(y + (d ? lag[j] : 0)) * W + x + (d ? 0 : lag[j])]; if (!isnan(p) && !isnan(z)) c[q][d][j] += p * z, n[q][d][j]++; }
        }
        free(u), free(ln), free(s[0]), free(s[1]);
    }
    fclose(f); for (int q = 0; q < 2; q++) { printf("%s\tmean %.3f\tspread %.3f", q ? "breadth" : "strength", mean[q] / vn[q], sqrt(v[q] / vn[q])); for (int d = 0; d < 2; d++) for (int j = 0; j < NL; j++) printf("%s%.3f", j ? " " : d ? "\tacross " : "\talong ", c[q][d][j] / fmax(1, n[q][d][j]) / (v[q] / vn[q])); printf("\n"); }
    return 0;
}
/* what a critic may see at once: SET: shares of greys in 16 steps; then the mean square difference of a pixel from its second neighbours' mean (D2) 1, 2, 4, 8 pixels off, along and across, x 1e4, over everything read; the same away from the lines */
static int cmd_grain(void)
{
    char a[1200], l[512], nm[64], hd[32], use[16]; long long h, w; double g[16] = {0}, gn = 0, d[2][2][4] = {0}, n[2][2][4] = {0};
    snprintf(a, sizeof a, "%s/pieces.tsv", AV[2]); FILE *f = fopen(a, "rb"); if (!f) die("cannot open", a);
    while (fgets(l, sizeof l, f)) if (*l != '#' && sscanf(l, "%63s %31s %lld %lld %15s", nm, hd, &h, &w, use) == 5 && (AC < 4 || !strcmp(hd, AV[3]))) {
        snprintf(a, sizeof a, "%s/%s.u8", AV[2], nm); uint8_t *u = slurp(a, (size_t)(h * w)); snprintf(a, sizeof a, "%s/%s.ln", AV[2], nm); uint8_t *ln = slurp(a, (size_t)(h * w));
        for (int64_t y = 8; y < h - 8; y++) for (int64_t x = 8; x < w - 8; x++) { const int64_t i = y * w + x; if (!u[i]) continue; g[(u[i] - 1) / 16]++, gn++; for (int q = 0; q < 2; q++) for (int k = 0; k < 4; k++) { const int64_t o = (q ? w : 1) * (1 << k); if (u[i - o] && u[i + o]) { const double e = (u[i] - .5 * (u[i - o] + u[i + o])) / 254; d[0][q][k] += e * e, n[0][q][k]++; if (!ln[i]) d[1][q][k] += e * e, n[1][q][k]++; } } }
        free(u), free(ln);
    }
    fclose(f); printf("greys"); for (int i = 0; i < 16; i++) printf(" %.4f", g[i] / gn); printf("\n"); for (int p = 0; p < 2; p++) { printf("%s", p ? "ground" : "all"); for (int q = 0; q < 2; q++) { printf(q ? "  across" : "  along"); for (int k = 0; k < 4; k++) printf(" %.3f", 1e4 * d[p][q][k] / n[p][q][k]); } printf("\n"); }
    return 0;
}
/* jumps from one pixel to the next that no ink makes: seams of the unwrap, crumbs beside holes. REAL.u8 H W MAP.u8..: where REAL has one (a pixel more than --jump off the mean of its two neighbours, .04), two pixels around it count as not read, in every MAP given (REAL too, if it is named). Prints the share of read pixels that went */
static int cmd_jumps(void)
{
    const int64_t h = atoll(AV[3]), w = atoll(AV[4]); const int R = 2, t = (int)(optd("--jump", .04) * 508); uint8_t *u = slurp(AV[2], (size_t)(h * w)), *m = xm((size_t)(h * w)); int64_t n = 0, k = 0;
    for (int64_t y = 1; y + 1 < h; y++) for (int64_t x = 1; x + 1 < w; x++) { const int64_t i = y * w + x; if (!u[i]) continue; int hit = 0; for (int q = 0; q < 2; q++) { const int64_t o = q ? w : 1; if (u[i - o] && u[i + o] && abs(2 * u[i] - u[i - o] - u[i + o]) > t) hit = 1; }
        if (hit) for (int64_t a = y - R; a <= y + R; a++) for (int64_t b = x - R; b <= x + R; b++) if (a >= 0 && b >= 0 && a < h && b < w) m[a * w + b] = 1; }
    for (int64_t i = 0; i < h * w; i++) n += u[i] > 0, k += u[i] && m[i];
    for (int f = 5; f < AC && strncmp(AV[f], "--", 2); f++) { uint8_t *v = slurp(AV[f], (size_t)(h * w)); for (int64_t i = 0; i < h * w; i++) if (m[i]) v[i] = 0; spit(AV[f], v, (size_t)(h * w)), free(v); }
    printf("%.4f\n", (double)k / fmax(1, (double)n)); return 0;
}
int main(int argc, char **argv)
{
    AC = argc, AV = argv; static const struct { const char *n; int least; int (*f)(void); } T[] = {{"unseam", 6, cmd_unseam}, {"open", 6, cmd_open}, {"piece", 7, cmd_piece}, {"made", 10, cmd_made}, {"place", 7, cmd_place}, {"holes", 4, cmd_holes}, {"side", 6, cmd_side}, {"aim", 5, cmd_aim}, {"measure", 4, cmd_measure}, {"smaller", 5, cmd_smaller}, {"hold", 3, cmd_hold}, {"grain", 3, cmd_grain}, {"jumps", 5, cmd_jumps}};
    for (size_t i = 0; argc > 1 && i < sizeof T / sizeof *T; i++) if (!strcmp(argv[1], T[i].n)) { if (argc < T[i].least) die("too few words for", argv[1]); return T[i].f(); }
    die("unseam | open | piece | made | place | holes | side | aim | measure (see the head of src/inkmap.c)", nullptr);
}
