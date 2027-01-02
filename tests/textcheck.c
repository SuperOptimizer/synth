/* textcheck.c: what tests/text.sh asks about files. Each prints a note and ends with 0 when it is as it should be.
     said SAID LETTERS.tsv START | part WHOLE H W PART OY OX h w [LEAVE] | boxes WHOLE H W LETTERS.tsv | fewer A B SHARE | sine OUT H W | sined FINE H W | seam OUT TRUE | seamed GOT TRUE | ground DIR | closed A.u8 B.u8 | tone PEN H W SEED OUT.u8 | wins H W OUT | lines MAP.u8 LINES.ln H W */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>
#include "../src/png8.h"
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", nullptr); return p; }
static uint8_t *rd(const char *f, size_t *n) { FILE *q = fopen(f, "rb"); if (!q) die("cannot open", f); size_t r = 1 << 20, k = 0; uint8_t *p = xm(r + 1); for (size_t g; (g = fread(p + k, 1, r - k, q)) > 0;) if ((k += g) == r && !(p = realloc(p, (r *= 2) + 1))) die("no memory", nullptr); p[k] = 0, *n = k; fclose(q); return p; }
static void wr(const char *f, const void *p, size_t n) { FILE *q = fopen(f, "wb"); if (!q || fwrite(p, 1, n, q) != n || fclose(q)) die("cannot write", f); }
static uint64_t sd; static double rnd(void) { sd += 0x9e3779b97f4a7c15u; uint64_t x = sd; x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu, x ^= x >> 31; return ((double)(x >> 11) + .5) * 0x1p-53; }
static double nrm(void) { const double a = rnd(), b = rnd(); return sqrt(-2 * log(a)) * cos(6.283185307179586 * b); }
static void blur(double *f, int h, int w, double s)
{
    const int r = (int)(4 * s + .5); double *t = xm((size_t)(h > w ? h : w) * 8), z = 0; for (int i = -r; i <= r; i++) z += exp(-.5 * i * i / s / s);
    for (int a = 0; a < 2; a++) { const int n = a ? w : h, m = a ? h : w, st = a ? 1 : w, go = a ? w : 1; for (int k = 0; k < m; k++) { double *q = f + k * go; for (int i = 0; i < n; i++) t[i] = q[i * st]; for (int i = 0; i < n; i++) { double v = 0; for (int j = -r; j <= r; j++) { int p = i + j; p = p < 0 ? -1 - p : p >= n ? 2 * n - 1 - p : p; v += t[p] * exp(-.5 * j * j / s / s); } q[i * st] = v / z; } } }
    free(t);
}
static void edt(const uint8_t *m, int h, int w, double *d)   /* how far to the nearest 0 */
{
    double *g = xm((size_t)(h * w) * 8); for (int x = 0; x < w; x++) { double c = 1e6; for (int y = 0; y < h; y++) g[y * w + x] = c = m[y * w + x] ? c + 1 : 0; c = 1e6; for (int y = h - 1; y >= 0; y--) c = m[y * w + x] ? c + 1 : 0, g[y * w + x] = fmin(g[y * w + x], c); }
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { double c = g[y * w + x] * g[y * w + x]; for (int k = 1; (double)k * k < c && k < w; k++) { if (x >= k) c = fmin(c, k * k + pow(g[y * w + x - k], 2)); if (x + k < w) c = fmin(c, k * k + pow(g[y * w + x + k], 2)); } d[y * w + x] = sqrt(c); }
    free(g);
}
int main(int c, char **v)
{
    if (c < 3) die("see the head of tests/textcheck.c", nullptr);
#define IS(s, n) (!strcmp(v[1], s) && (c >= (n) + 2 || (die("too few words for", s), 0)))
#define I(k) atoi(v[k])
    size_t n, m;
    if (IS("said", 3)) {
        char *s = (char *)rd(v[2], &n), *t = (char *)rd(v[3], &m), *o = xm(n + 1), *l = xm(m + 1); size_t a = 0, b = 0;
        for (size_t i = 0; i + 1 < n; i++) if (((uint8_t)s[i] == 0xce && (uint8_t)s[i + 1] >= 0x91 && (uint8_t)s[i + 1] <= 0xa9) || ((uint8_t)s[i] == 0xcf && (uint8_t)s[i + 1] == 0xb9)) o[a++] = s[i], o[a++] = s[i + 1], i++;
        for (char *p = strchr(t, '\n'); p && p[1]; p = strchr(p + 1, '\n')) { const char *q = strchr(p + 1, '\t'); if (!q) break; l[b++] = q[1], l[b++] = q[2]; }
        printf("%zu letters", a / 2); return strncmp(o, v[4], strlen(v[4])) || strcmp(o, l) || a < 100;
    }
    if (IS("part", 8)) { const uint8_t *a = rd(v[2], &n), *b = rd(v[5], &m); const int H = I(3), W = I(4), oy = I(6), ox = I(7), h = I(8), w = I(9), lv = c > 10 ? I(10) : 0; int e = 0, l = 255, t = 0; if (n != (size_t)(H * W) || m != (size_t)(h * w) || oy + h > H || ox + w > W) return 2; for (int y = 0; y < h; y++) for (int x = lv; x < w; x++) { const int q = b[y * w + x], d = abs(q - a[(y + oy) * W + x + ox]); if (d > e) e = d; if (q < l) l = q; if (q > t) t = q; } printf("largest difference %d, greys %d to %d", e, l, t); return e > (lv ? 2 : 0) || t - l < 20; }
    if (IS("boxes", 4)) {
        const uint8_t *a = rd(v[2], &n); const int H = I(3), W = I(4); char *t = (char *)rd(v[5], &m); int k = 0; double least = 1;
        for (char *p = strchr(t, '\n'); p && p[1]; p = strchr(p + 1, '\n')) { double b[4]; const char *q = p; for (int i = 0; i < 7 && q; i++) q = strchr(q + 1, '\t'); if (!q || sscanf(q, "%lf %lf %lf %lf", b, b + 1, b + 2, b + 3) != 4) die("a broken table", v[5]); for (int i = 0; i < 4; i++) b[i] /= .037448; if (b[3] >= H - 2 || b[2] >= W - 2) continue; int s = 0, z = 0; for (int y = (int)b[1]; y < b[3] + 1; y++) for (int x = (int)b[0]; x < b[2] + 1; x++) z++, s += a[y * W + x] > 128; least = fmin(least, (double)s / z), k++; }
        printf("%d boxes, least share of ink %.2f", k, least); return k < 50 || least < .05;
    }
    if (IS("fewer", 3)) { const uint8_t *a = rd(v[2], &n), *b = rd(v[3], &m); size_t x = 0, y = 0; for (size_t i = 0; i < n; i++) x += a[i] > 128; for (size_t i = 0; i < m; i++) y += b[i] > 128; printf("marked %zu, %zu", x, y); return n != m || !((double)x < atof(v[4]) * (double)y); }
    if (IS("sine", 3)) { const int H = I(3), W = I(4); uint8_t *a = xm((size_t)(H * W)); for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) a[y * W + x] = (uint8_t)lrint(128 + 100 * sin((x + .5) * .5) * cos((y + .5) * .4)); wr(v[2], a, (size_t)(H * W)); return 0; }
    if (IS("sined", 3)) { const int H = I(3), W = I(4); const uint8_t *a = rd(v[2], &n); double e = 0; if (n != (size_t)(H * W)) return 2; for (int y = 16; y < H - 16; y++) for (int x = 16; x < W - 16; x++) e = fmax(e, fabs(a[y * W + x] - (128 + 100 * sin((x + .5) * .25) * cos((y + .5) * .2)))); printf("%.1f greys off at most", e); return e > 3; }
    if (IS("seam", 2)) { enum { H = 600, W = 700 }; static double u[H * W], s[H * W]; static uint8_t o[H * W]; sd = 1; for (int i = 0; i < H * W; i++) u[i] = nrm(); blur(u, H, W, 3); for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) s[y * W + x] = x >= 300 && x < 314 ? 90 : y >= 200 && y < 216 && x >= 100 && x < 500 ? 120 : 0; blur(s, H, W, 2); for (int i = 0; i < H * W; i++) u[i] = 60 + 60 * u[i] + s[i]; for (int i = 0; i < H * W; i++) s[i] = u[i] + (i % W == 410 ? 30 : 0) - (i / W == 333 ? 9 : 0), o[i] = (uint8_t)fmin(255, fmax(1, s[i])); wr(v[2], o, sizeof o); for (int i = 0; i < H * W; i++) o[i] = (uint8_t)fmin(255, fmax(1, u[i])); wr(v[3], o, sizeof o); return 0; }
    if (IS("seamed", 2)) { enum { H = 600, W = 700 }; const uint8_t *a = rd(v[2], &n), *b = rd(v[3], &m); double w = 0, all = 0; if (n != H * W || m != n) return 2; for (int i = 0; i < H * W; i++) all += abs(a[i] - b[i]) / (double)(H * W); for (int x = 405; x < 416; x++) { double e = 0; for (int y = 20; y < H - 20; y++) e += abs(a[y * W + x] - b[y * W + x]) / (H - 40.); w = fmax(w, e); } for (int y = 328; y < 339; y++) { double e = 0; for (int x = 20; x < W - 20; x++) e += abs(a[y * W + x] - b[y * W + x]) / (W - 40.); w = fmax(w, e); } printf("worst line %.1f greys off, all %.2f", w, all); return w > 2 || all > .2; }
    if (IS("ground", 1)) {   /* pictures begin every 13352 pixels and the list's columns run the other way, from the strip's far end */
        enum { W = 13352, K = (W + 2000 + 99) / 100 }; char p[900], h[128]; static uint8_t F[4 * K], a[400 * (W + 300)]; for (int y = 0; y < 4; y++) for (int x = 0; x < K; x++) F[y * K + x] = x < 25 && y != 1; memset(a, 200, sizeof a);
        snprintf(h, sizeof h, "{'descr': '|u1', 'fortran_order': False, 'shape': (4, %d), }", K); memset(h + strlen(h), ' ', 117 - strlen(h)), h[117] = '\n'; snprintf(p, sizeof p, "%s/x.npy", v[2]); FILE *f = fopen(p, "wb"); if (!f) die("cannot open", p); fwrite("\x93NUMPY\1\0\x76\0", 1, 10, f), fwrite(h, 1, 118, f), fwrite(F, 1, sizeof F, f), fclose(f);
        snprintf(p, sizeof p, "%s/x.cell", v[2]), wr(p, "100", 3), snprintf(p, sizeof p, "%s/x-000.png", v[2]), png_write(p, a, W + 300, 400), snprintf(p, sizeof p, "%s/x-001.png", v[2]), png_write(p, a, 2015, 400); return 0;
    }
    if (IS("closed", 2)) { enum { W = 13352, A = W + 300, B = 2015 }; const uint8_t *a = rd(v[2], &n), *b = rd(v[3], &m); int bad = n != 400 * A || m != 400 * B; if (bad) return 2; for (int y = 0; y < 400; y++) { const int shut = y >= 100 && y < 200; for (int x = 0; x < 2000; x++) bad += (b[y * B + x] > 0) == shut; for (int x = 0; x < W - 501; x++) bad += a[y * A + x] > 0; for (int x = W - 499; x < W; x++) bad += (a[y * A + x] > 0) == shut; } printf("%d pixels wrong", bad); return bad; }
    if (IS("tone", 5)) { const int H = I(3), W = I(4); const uint8_t *a = rd(v[2], &n); if (n != (size_t)(H * W)) return 2; double *u = xm(n * 8), *g = xm(n * 8); uint8_t *o = xm(n); sd = (uint64_t)I(5) + 77; for (size_t i = 0; i < n; i++) u[i] = a[i] / 255., g[i] = nrm(); blur(u, H, W, 1), blur(g, H, W, 3); for (size_t i = 0; i < n; i++) o[i] = (uint8_t)(1 + lrint(254 * fmin(.9, fmax(.1, .22 + .6 * u[i] + .18 * g[i])))); wr(v[6], o, n); return 0; }
    if (IS("wins", 3)) { FILE *f = fopen(v[4], "wb"); if (!f) die("cannot open", v[4]); for (int y = 0; y < I(2) - 255; y += 64) for (int x = 0; x < I(3) - 255; x += 64) fprintf(f, "%d %d .1\n", y, x); return fclose(f) != 0; }
    if (IS("lines", 4)) {   /* soft edged; above .7 is what src/ink2d.c takes for a line */
        const int H = I(4), W = I(5); uint8_t *a = rd(v[2], &n), *l = rd(v[3], &m); if (n != (size_t)(H * W) || m != n) return 2; double *d = xm(n * 8), *e = xm(n * 8); int k = 0, on = 0, out = 0, thick = 0; for (size_t i = 0; i < n; i++) a[i] = a[i] > 128, l[i] = l[i] > 178; edt(a, H, W, d), edt(l, H, W, e);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if (l[y * W + x]) { double r = 0; for (int i = -3; i <= 3; i++) for (int j = -3; j <= 3; j++) if (y + i >= 0 && y + i < H && x + j >= 0 && x + j < W) r = fmax(r, d[(y + i) * W + x + j]); k++, on += d[y * W + x] > .6 * r, out += !(d[y * W + x] > 0), thick += e[y * W + x] > 1.5; }
        printf("%d pixels, %.2f of them on the ridge, %d beside a stroke, %d thick", k, (double)on / k, out, thick); return k < 500 || out || on < .85 * k || thick > 1e-4 * H * W;
    }
    die("no such question", v[1]);
}
