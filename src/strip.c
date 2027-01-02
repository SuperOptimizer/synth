/* strip.c: what stands between a text's pen strokes (src/script.c) and its ink (src/ink2d.c), and what looks at the result. tools/text/strip.sh puts the steps together (docs/text.md).

     strip hand TABLE FOLDER|- STYLE OUT        a style's letters (a blend: the forms of all its hands side by side, as many as its weight asks for) into OUT; prints: letters(0|1) wear grain loose
     strip plan LAY [--cols A,B]                the strip, or these columns of it: prints H W (pixels of 37.448 um, even) OX (its first column) X0 MM (mm)
     strip pen FILE                             0..255 to 1 + 254 p, in place
     strip wear LINES H W STRENGTH [--wear W --grain G --seed N --level L --plain PEN,INK]      lines worn in place, and how strong the ink stands along them
     strip cut IN H W A B OUT                   columns A to B
     strip place PART H W L R INK HI WI AT      columns L to R of a part, twice as fine, into the strip from column AT on
     strip letters LAY X0 MM OUT                which letter stands where, in pixels of the strip
     strip map INK H W OUT.png                 the strip as our maps of real scrolls come: every second pixel, 37.448 um
     strip page LAYER H W LETTERS OUT.u8 OUT.let [--soft 1 --win OUT.win]      a strip's .pen or .ink as a piece for ink2d reader
     strip kept INK PEN                        the share of the strokes that the ink still marks
     strip look RAW H W OUT.png [--scale 1/N] [--box X,Y,W,H] [--note TEXT]
     strip beside REAL.png.. -- OUT.png         pictures side by side
     strip joins INK H W [--chunk 8192 --lap 1024]      are the joins between parts to be seen?
     strip score SET [--use judge]              letters read (NAME.got) against letters written (NAME.let)

   Wear: a smooth chance field of three grains (.5 mm, 3 to 5 mm, 12 to 21 mm), longer along the lines than across, as fibres run; where it lies under the --wear quantile the stroke is gone, and next to that it is weak. --grain: 0 whole words and areas go, 1 crumbs of half a millimetre.
   It is drawn apart from the writing: the same seed and another wear has the same letters. A cell's chance belongs to the seed and its place in the strip that is drawn. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <zlib.h>
#define U .037448
#define PI 3.14159265358979323846
#include "png8.h"

static int AC; static char **AV;
static const char *opt(const char *k, const char *d) { for (int i = 1; i + 1 < AC; i++) if (!strcmp(AV[i], k)) return AV[i + 1]; return d; }
static double optd(const char *k, double d) { const char *s = opt(k, nullptr); return s ? atof(s) : d; }
static void *xm(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory", nullptr); return p; }
static FILE *op(const char *f, const char *m) { FILE *q = fopen(f, m); if (!q) die("cannot open", f); return q; }
static uint8_t *slurp(const char *f, size_t n) { uint8_t *p = xm(n); FILE *q = op(f, "rb"); if (fread(p, 1, n, q) != n) die("too short", f); fclose(q); return p; }
static void spit(const char *f, const void *p, size_t n) { FILE *q = op(f, "wb"); if (fwrite(p, 1, n, q) != n || fclose(q)) die("cannot write", f); }
static char *text(const char *f) { FILE *q = op(f, "rb"); size_t n = 0, r = 1 << 16; char *p = xm(r); for (size_t g; (g = fread(p + n, 1, r - n - 1, q)) > 0;) if ((n += g) + 1 >= r && !(p = realloc(p, r *= 2))) die("no memory", nullptr); p[n] = 0; fclose(q); return p; }
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static int split(char *l, char **v, int m) { int n = 0; l[strcspn(l, "\r\n")] = 0; for (char *p = l; n < m;) { v[n++] = p; if (!(p = strchr(p, '\t'))) break; *p++ = 0; } return n; }

/* ---- a style's letters and dials */
typedef struct { char nm[64]; double w, wear, grain, loose; char *let; } hand_t;
static int cmd_hand(void)
{
    if (AC < 6) die("hand TABLE FOLDER|- STYLE OUT", nullptr);
    hand_t H[16] = {0}; int n = 0; double wt = 0;
    char *s = strdup(AV[4]);
    for (char *p = strtok(s, ","); p && n < 16; p = strtok(nullptr, ",")) { char *c = strchr(p, ':'); if (c) *c = 0; snprintf(H[n].nm, 64, "%s", p); H[n].w = c ? atof(c + 1) : 1, H[n].grain = .5, wt += H[n].w, n++; }
    char *t = text(AV[2]), *hd[64] = {nullptr}; int nh = 0; const int fold = strcmp(AV[3], "-") != 0;
    for (char *l = t, *e; *l; l = e) {
        e = l + strcspn(l, "\n"); if (*e) *e++ = 0;
        if (*l == '#' || !*l) continue;
        char *v[64]; const int k = split(l, v, 64);
        if (!nh) { nh = k; for (int i = 0; i < k; i++) hd[i] = v[i]; continue; }
        for (int q = 0; q < n; q++) if (!strcmp(v[0], H[q].nm)) for (int i = 0; i < k && i < nh; i++) {
            if (*v[i] && !strcmp(hd[i], "wear")) H[q].wear = atof(v[i]);
            if (*v[i] && !strcmp(hd[i], "grain")) H[q].grain = atof(v[i]);
            if (*v[i] && !strcmp(hd[i], "loose")) H[q].loose = atof(v[i]);
            if (fold && !strcmp(hd[i], "letters") && strcmp(v[i], "-")) { char f[1200]; struct stat z; snprintf(f, sizeof f, "%s/%s.txt", AV[3], v[i]); if (!stat(f, &z)) H[q].let = text(f); else die("the table names letters that the folder has not", f); }
        }
    }
    double wear = 0, grain = 0, loose = 0, lw = 0;
    for (int q = 0; q < n; q++) {
        char f[1200]; struct stat z; snprintf(f, sizeof f, "%s/%s.txt", AV[3], H[q].nm);
        if (fold && !H[q].let && !stat(f, &z)) H[q].let = text(f);
        H[q].w /= wt, wear += H[q].w * H[q].wear, grain += H[q].w * H[q].grain, loose += H[q].w * H[q].loose; if (H[q].let) lw += H[q].w;
    }
    if (lw > 0) {   /* letter by letter (two bytes each in UTF-8), hand after hand */
        FILE *o = op(AV[5], "wb"); char seen[256][3]; int ns = 0;
        for (int q = 0; q < n; q++) for (const char *l = H[q].let; l && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : l + strlen(l)) { if (*l == '#' || *l == '\n') continue; int i = 0; while (i < ns && memcmp(seen[i], l, 2)) i++; if (i == ns && ns < 256) memcpy(seen[ns], l, 2), seen[ns++][2] = 0; }
        for (int i = 0; i < ns; i++) {
            int k = 0;
            for (int q = 0; q < n; q++) {
                long m = lrint(24 * H[q].w / lw); if (m < 1) m = 1;
                for (const char *l = H[q].let; l && *l && m; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : l + strlen(l)) {
                    if (*l == '#' || *l == '\n' || memcmp(l, seen[i], 2)) continue;
                    const char *a = strchr(l, ' '), *b = a ? strchr(a + 1, ' ') : nullptr; if (!b) die("a letter's line without its parts in the letters of", H[q].nm);
                    fprintf(o, "%s %d %.*s\n", seen[i], ++k, (int)strcspn(b + 1, "\r\n"), b + 1), m--;
                }
            }
        }
        if (fclose(o)) die("cannot write", AV[5]);
    }
    printf("%d %g %g %g\n", lw > 0, wear, grain, loose);
    return 0;
}

/* ---- where the strip, or a part of it, lies */
static int cmd_plan(void)
{
    char f[1200]; double hh = 0, ww = 0, x0 = 0; snprintf(f, sizeof f, "%s/strip.txt", AV[2]);
    char *t = text(f); for (char *l = t; l; l = strchr(l, '\n'), l = l ? l + 1 : l) if (sscanf(l, "mm %lf %lf", &hh, &ww) == 2) break;
    if (hh <= 0 || ww <= 0) die("no size in", f);
    const char *c = opt("--cols", nullptr);
    if (c) {
        int A = 1, B = 1, last = 0; if (sscanf(c, "%d,%d", &A, &B) != 2) die("--cols A,B", nullptr);
        snprintf(f, sizeof f, "%s/letters.tsv", AV[2]); char *q = text(f); double a = 1e9, b = 0;
        for (int pass = 0; pass < 2; pass++) {
            if (pass && B > last) B = last;
            for (char *l = strchr(q, '\n'); l && l[1]; l = strchr(l + 1, '\n')) { int n, cc; double x, y, X, Y; char g[4][32]; if (sscanf(l + 1, "%d\t%31[^\t]\t%31[^\t]\t%31[^\t]\t%d\t%*[^\t]\t%*[^\t]\t%lf\t%lf\t%lf\t%lf", &n, g[0], g[1], g[2], &cc, &x, &y, &X, &Y) < 9) continue; if (cc > last) last = cc; if (pass && cc == A && x < a) a = x; if (pass && cc == B && X > b) b = X; }
        }
        if (a > 1e8) die("no such column", c);
        x0 = fmax(0, a - 8), ww = fmin(ww, b + 8) - x0;
    }
    printf("%lld %lld %lld %.6f %.6f\n", (long long)(hh / U) / 2 * 2, (long long)(ww / U) / 2 * 2, (long long)(x0 / U) / 2 * 2, x0, ww);
    return 0;
}
static int cmd_pen(void)
{
    FILE *f = op(AV[2], "r+b"); enum { N = 1 << 20 }; static uint8_t b[N]; uint8_t m[256]; for (int i = 0; i < 256; i++) m[i] = (uint8_t)(1 + lrint(i * 254 / 255.));
    for (long long at = 0;;) { const size_t n = fread(b, 1, N, f); if (!n) break; for (size_t i = 0; i < n; i++) b[i] = m[b[i]]; if (fseeko(f, at, SEEK_SET) || fwrite(b, 1, n, f) != n || fseeko(f, at += (long long)n, SEEK_SET)) die("cannot write", AV[2]); }
    return fclose(f) != 0;
}

/* ---- wear */
static uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu; return x ^ x >> 31; }
static float nrm(uint64_t s, int64_t i) { const uint64_t a = mix(mix(s + 0x9e3779b97f4a7c15u) + (uint64_t)i * 0x9e3779b97f4a7c15u), b = mix(a + 0x1234567); return (float)(sqrt(-2 * log(((double)(a >> 11) + .5) * 0x1p-53)) * cos(2 * PI * ((double)(b >> 11) + .5) * 0x1p-53)); }
static void blur1(float *f, int64_t n, int64_t step, double s, float *t, float *k)
{
    const int r = (int)(3 * s + .5); double z = 0; for (int i = -r; i <= r; i++) z += exp(-.5 * i * i / s / s); for (int i = -r; i <= r; i++) k[i + r] = (float)(exp(-.5 * i * i / s / s) / z);
    for (int64_t i = 0; i < n; i++) t[i] = f[i * step];
    for (int64_t i = 0; i < n; i++) { float a = 0; for (int q = -r; q <= r; q++) a += k[q + r] * t[((i + q) % n + n) % n]; f[i * step] = a; }
}
static float *field(int64_t h, int64_t w, double sy, double sx, uint64_t seed)   /* mean 0, spread 1; round the edges as on a ring */
{
    float *f = xm((size_t)(h * w) * 4), *t = xm((size_t)(h > w ? h : w) * 4), *k = xm(4096 * 4); double a = 0, b = 0;
    for (int64_t i = 0; i < h * w; i++) f[i] = nrm(seed, i);
    for (int64_t x = 0; x < w; x++) blur1(f + x, h, w, sy, t, k);
    for (int64_t y = 0; y < h; y++) blur1(f + y * w, w, 1, sx, t, k);
    for (int64_t i = 0; i < h * w; i++) a += f[i], b += (double)f[i] * f[i];
    const double n = (double)(h * w), s = sqrt(fmax(b / n - a / n * a / n, 1e-20)); for (int64_t i = 0; i < h * w; i++) f[i] = (float)((f[i] - a / n) / s);
    free(t), free(k); return f;
}
static float fine(const float *c, int64_t ch, int64_t cw, int64_t y, int64_t x)   /* cells of 8 pixels, straight between their middles */
{
    double a = (y + .5) / 8 - .5, b = (x + .5) / 8 - .5; a = a < 0 ? 0 : a > ch - 1 ? ch - 1 : a, b = b < 0 ? 0 : b > cw - 1 ? cw - 1 : b;
    const int64_t i = (int64_t)a, j = (int64_t)b, I = i + 1 < ch ? i + 1 : i, J = j + 1 < cw ? j + 1 : j; const float p = (float)(a - i), q = (float)(b - j);
    return (c[i * cw + j] * (1 - q) + c[i * cw + J] * q) * (1 - p) + (c[I * cw + j] * (1 - q) + c[I * cw + J] * q) * p;
}
static int cmd_wear(void)
{
    const int64_t h = atoll(AV[3]), w = atoll(AV[4]), ch = (h + 7) / 8, cw = (w + 7) / 8, n = ch * cw; const double wear = optd("--wear", 0), g = optd("--grain", .5), b = 2 * (1 - g), lev = optd("--level", .86); const uint64_t s = strtoull(opt("--seed", "1"), nullptr, 10) * 10;
    uint8_t *ln = slurp(AV[2], (size_t)(h * w)); float *f = field(ch, cw, 1.6, 2.6, s + 1), *f2 = field(ch, cw, 9, 16, s + 2), *f3 = field(ch, cw, 40, 70, s + 3), *e = field(ch, cw, 2, 2, s + 4); double a = 0, v = 0;
    for (int64_t i = 0; i < n; i++) f[i] = (float)(1.5 * g * f[i] + .55 * b * f2[i] + .35 * b * f3[i]), a += f[i], v += (double)f[i] * f[i];
    const double sd = sqrt(v / n - a / n * a / n); for (int64_t i = 0; i < n; i++) f2[i] = f[i] = (float)(f[i] / sd);
    qsort(f2, (size_t)n, 4, cmpf); const double at = wear * (n - 1), t = wear > 0 ? f2[(int64_t)at] + (at - floor(at)) * (f2[(int64_t)fmin(at + 1, n - 1)] - f2[(int64_t)at]) : f2[0] - 9;
    for (int64_t i = 0; i < n; i++) { f[i] = (float)(f[i] - t); e[i] = (float)fmin(.92, fmax(.3, lev - .25 * exp(-fmax(f[i], 0) * 1.6) + .05 * e[i])); }
    const char *pl = opt("--plain", nullptr); FILE *P = nullptr, *I = nullptr; uint8_t *r = nullptr;
    if (pl) { char q[2400]; snprintf(q, sizeof q, "%s", pl); char *c = strrchr(q, ','); if (!c) die("--plain PEN,INK", nullptr); *c = 0; P = op(q, "rb"), I = op(c + 1, "wb"), r = xm((size_t)w * 2); }
    FILE *o = op(AV[5], "wb"); uint8_t *u = xm((size_t)w); float *kp = xm((size_t)w * 4);
    for (int64_t y = 0; y < h; y++) {
        for (int64_t x = 0; x < w; x++) { const float k = fine(f, ch, cw, y, x) * 6 + .5f; kp[x] = k < 0 ? 0 : k > 1 ? 1 : k; ln[y * w + x] = (uint8_t)((float)ln[y * w + x] * kp[x]); u[x] = (uint8_t)(255 * fine(e, ch, cw, y, x)); }
        if (fwrite(u, 1, (size_t)w, o) != (size_t)w) die("cannot write", AV[5]);
        if (pl) for (int q = 0; q < 2; q++) { if (fread(r, 1, (size_t)w * 2, P) != (size_t)w * 2) die("too short", pl); for (int64_t x = 0; x < 2 * w; x++) r[x] = (uint8_t)(1 + lrint(254 * (.24 + (u[x / 2] / 255. - .24) * kp[x / 2] * (r[x] - 1.) / 254))); if (fwrite(r, 1, (size_t)w * 2, I) != (size_t)w * 2) die("cannot write", pl); }
    }
    if (fclose(o) || (I && fclose(I))) die("cannot write", AV[5]);
    spit(AV[2], ln, (size_t)(h * w)); return 0;
}
static int cmd_cut(void)
{
    const int64_t h = atoll(AV[3]), w = atoll(AV[4]), a = atoll(AV[5]), b = atoll(AV[6]); if (a < 0 || b > w || a >= b) die("no such columns", nullptr);
    FILE *f = op(AV[2], "rb"), *o = op(AV[7], "wb"); uint8_t *r = xm((size_t)(b - a)); for (int64_t y = 0; y < h; y++) if (fseeko(f, y * w + a, SEEK_SET) || fread(r, 1, (size_t)(b - a), f) != (size_t)(b - a) || fwrite(r, 1, (size_t)(b - a), o) != (size_t)(b - a)) die("cannot cut", AV[2]);
    return fclose(o) != 0;
}

/* ---- twice as fine: a cubic B-spline through the pixels (they are its values, not its weights), read a quarter of a pixel to each side of every middle; beyond the edge as in a mirror */
static void spline(float *c, int64_t n, int64_t st)
{
    const double z = sqrt(3.) - 2; if (n < 2) return;
    double s = 0, p = z; for (int64_t i = 0; i < n && i < 40; i++) s += p * c[i * st], p *= z;   /* c[-1-i] = c[i] */
    double a = s / z; for (int64_t i = 0; i < n; i++) a = c[i * st] + z * a, c[i * st] = (float)a;
    a = a * z / (z - 1); c[(n - 1) * st] = (float)a; for (int64_t i = n - 2; i >= 0; i--) a = z * (a - c[i * st]), c[i * st] = (float)a;
    for (int64_t i = 0; i < n; i++) c[i * st] *= 6;
}
static const double W4[2][4] = {{1 / 384., 121 / 384., 235 / 384., 27 / 384.}, {27 / 384., 235 / 384., 121 / 384., 1 / 384.}};   /* at i - 1/4 on i-2 .. i+1; at i + 1/4 on i-1 .. i+2 */
static int cmd_place(void)
{
    const int64_t h = atoll(AV[3]), w = atoll(AV[4]), L = atoll(AV[5]), R = atoll(AV[6]), H = atoll(AV[8]), W = atoll(AV[9]), at = atoll(AV[10]); if (H != 2 * h || at + 2 * (R - L) > W || L < 0 || R > w) die("the part does not fit", AV[2]);
    uint8_t *u = slurp(AV[2], (size_t)(h * w)); float *f = xm((size_t)(h * w) * 4); for (int64_t i = 0; i < h * w; i++) f[i] = (float)(u[i] - 1) / 254;
    for (int64_t y = 0; y < h; y++) spline(f + y * w, w, 1);
    for (int64_t x = 0; x < w; x++) spline(f + x, h, w);
    FILE *o = fopen(AV[7], "r+b"); if (!o) o = op(AV[7], "w+b");
    float *t = xm((size_t)w * 4); uint8_t *r = xm((size_t)(2 * (R - L)));
#define MI(i, n) ((i) < 0 ? -1 - (i) : (i) >= (n) ? 2 * (n) - 1 - (i) : (i))
    for (int64_t Y = 0; Y < H; Y++) {
        const int q = Y & 1; for (int64_t x = 0; x < w; x++) { double a = 0; for (int k = 0; k < 4; k++) { const int64_t i = Y / 2 - 2 + q + k; a += W4[q][k] * f[MI(i, h) * w + x]; } t[x] = (float)a; }
        for (int64_t X = 2 * L; X < 2 * R; X++) { const int p = X & 1; double a = 0; for (int k = 0; k < 4; k++) { const int64_t i = X / 2 - 2 + p + k; a += W4[p][k] * t[MI(i, w)]; } r[X - 2 * L] = (uint8_t)(1 + lrint(254 * (a < 0 ? 0 : a > 1 ? 1 : a))); }
        if (fseeko(o, Y * W + at, SEEK_SET) || fwrite(r, 1, (size_t)(2 * (R - L)), o) != (size_t)(2 * (R - L))) die("cannot write", AV[7]);
    }
    return fclose(o) != 0;
}
static int cmd_letters(void)
{
    char f[1200]; snprintf(f, sizeof f, "%s/letters.tsv", AV[2]); const double x0 = atof(AV[3]), mm = atof(AV[4]); char *t = text(f); FILE *o = op(AV[5], "wb"); int n = 0;
    fputs("# which letter stands where; x and y in pixels of the strip, 18.724 um\n", o);
    for (char *l = t, *e; *l; l = e, n++) {
        e = l + strcspn(l, "\n"); if (*e) *e++ = 0;
        char *v[32]; const int k = split(l, v, 32); if (k < 11) die("a short line in", f);
        if (n && !(atof(v[7]) >= x0 && atof(v[9]) <= x0 + mm)) continue;
        for (int i = 0; i < k; i++) { if (i) fputc('\t', o); if (n && i >= 7 && i < 11) fprintf(o, "%.1f", (atof(v[i]) - (i & 1 ? x0 : 0)) / U * 2); else fputs(v[i], o); }
        fputc('\n', o);
    }
    return fclose(o) != 0;
}

/* ---- looking */
static int cmd_look(void)
{
    const int64_t h = atoll(AV[3]), w = atoll(AV[4]); long long X = 0, Y = 0, BW = w, BH = h; const char *b = opt("--box", nullptr), *sc = opt("--scale", "1"); if (b && sscanf(b, "%lld,%lld,%lld,%lld", &X, &Y, &BW, &BH) != 4) die("--box X,Y,W,H", nullptr);
    if (X + BW > w) BW = w - X;
    if (Y + BH > h) BH = h - Y;
    const int n = !strncmp(sc, "1/", 2) ? atoi(sc + 2) : 1; if (n < 1 || X < 0 || Y < 0 || BW < n || BH < n) die("nothing to show", nullptr);
    const int64_t ow = BW / n, oh = BH / n, pad = 34; FILE *f = op(AV[2], "rb"); uint8_t *r = xm((size_t)BW), *o = xm((size_t)(ow * (oh + pad))); uint32_t *s = xm((size_t)ow * 4); memset(o, 255, (size_t)(ow * (oh + pad)));
    for (int64_t y = 0; y < oh; y++) { memset(s, 0, (size_t)ow * 4); for (int q = 0; q < n; q++) { if (fseeko(f, (Y + y * n + q) * w + X, SEEK_SET) || fread(r, 1, (size_t)BW, f) != (size_t)BW) die("too short", AV[2]); for (int64_t x = 0; x < ow * n; x++) s[x / n] += r[x]; } for (int64_t x = 0; x < ow; x++) o[y * ow + x] = (uint8_t)lrint(232 - (double)s[x] / n / n * 212 / 255); }
    png_text(o, ow, oh + pad, 8, oh + 8, 2, opt("--note", "Made-up writing. No real scroll says this.")); png_write(AV[5], o, ow, oh + pad); return 0;
}
static int cmd_map(void)
{
    const int64_t h = atoll(AV[3]), w = atoll(AV[4]), a = h / 2, b = w / 2; FILE *f = op(AV[2], "rb"); uint8_t *r = xm((size_t)w), *o = xm((size_t)(a * b));
    for (int64_t y = 0; y < a; y++) { if (fseeko(f, 2 * y * w, SEEK_SET) || fread(r, 1, (size_t)w, f) != (size_t)w) die("too short", AV[2]); for (int64_t x = 0; x < b; x++) o[y * b + x] = r[2 * x]; }
    png_write(AV[5], o, b, a); return 0;
}
/* a strip's layer as a piece for ink2d reader: every second pixel, and the letters that stand on it (class y0 x0 y1 x1 sure). --soft 1: whole strokes in the greys of an ink map. --win: windows of 9.6 mm with six letters or more */
static int cmd_page(void)
{
    static const char *B = "ABGDEZHQIKLMNCOPRSTUFXYW"; const int64_t h = atoll(AV[3]), w = atoll(AV[4]), a = h / 2, b = w / 2; const char *wn = opt("--win", nullptr); uint8_t *u = slurp(AV[2], (size_t)(h * w)), *o = xm((size_t)(a * b)); int n = 0; static double C[1 << 16][2];
    for (int64_t y = 0; y < a; y++) for (int64_t x = 0; x < b; x++) o[y * b + x] = u[2 * y * w + 2 * x];
    if (optd("--soft", 0) > 0) { const double g = exp(-.5), g2 = exp(-2.), g3 = exp(-4.5), k[4] = {1, g, g2, g3}, z = 1 + 2 * (g + g2 + g3); float *f = xm((size_t)(a * b) * 4); for (int64_t y = 0; y < a; y++) for (int64_t x = 0; x < b; x++) { double s = 0; for (int q = -3; q <= 3; q++) { const int64_t i = x + q < 0 ? 0 : x + q >= b ? b - 1 : x + q; s += k[abs(q)] * (o[y * b + i] - 1.) / 254; } f[y * b + x] = (float)(s / z); } for (int64_t y = 0; y < a; y++) for (int64_t x = 0; x < b; x++) { double s = 0; for (int q = -3; q <= 3; q++) { const int64_t i = y + q < 0 ? 0 : y + q >= a ? a - 1 : y + q; s += k[abs(q)] * f[i * b + x]; } o[y * b + x] = (uint8_t)(1 + lrint(254 * (.2 + .6 * s / z))); } free(f); }
    spit(AV[6], o, (size_t)(a * b)); char *t = text(AV[5]); FILE *q = op(AV[7], "wb");
    for (char *l = t, *e; *l; l = e) { e = l + strcspn(l, "\n"); if (*e) *e++ = 0; char *v[32]; if (split(l, v, 32) < 11 || *v[0] < '0' || *v[0] > '9' || !v[2][0] || v[2][1] || !strchr(B, v[2][0])) continue; double p[4]; for (int i = 0; i < 4; i++) p[i] = atof(v[7 + i]) / 2; if (p[2] >= (double)b) continue; fprintf(q, "%d %.1f %.1f %.1f %.1f 1\n", (int)(strchr(B, v[2][0]) - B), p[1], p[0], p[3], p[2]); if (n < 1 << 16) C[n][0] = (p[1] + p[3]) / 2, C[n++][1] = (p[0] + p[2]) / 2; }
    if (fclose(q)) die("cannot write", AV[7]);
    if (wn) { q = op(wn, "wb"); for (int64_t y = 0; y < a - 256; y += 48) for (int64_t x = 0; x < b - 256; x += 48) { int k = 0; for (int i = 0; i < n; i++) k += fabs(C[i][0] - (double)y - 128) < 110 && fabs(C[i][1] - (double)x - 128) < 110; if (k >= 6) fprintf(q, "%lld %lld 1\n", (long long)y, (long long)x); } if (fclose(q)) die("cannot write", wn); }
    printf("%lld %lld\n", (long long)a, (long long)b); return 0;
}
static int cmd_kept(void)   /* of the strokes, how much the ink still marks */
{
    FILE *a = op(AV[2], "rb"), *b = op(AV[3], "rb"); static uint8_t p[1 << 20], q[1 << 20]; double k = 0, n = 0;
    for (size_t g; (g = fread(q, 1, sizeof q, b)) > 0;) { if (fread(p, 1, g, a) != g) die("not of one size", AV[2]); for (size_t i = 0; i < g; i++) n += q[i] > 128, k += q[i] > 128 && p[i] > 128; }
    printf("%.3f\n", k / fmax(n, 1)); return 0;
}
static int cmd_beside(void)
{
    int64_t W = 0, H = 0, x = 0; int n = 0; while (n + 2 < AC && strcmp(AV[n + 2], "--")) n++;
    if (n < 1 || n + 3 >= AC || n > 64) die("beside A.png.. -- OUT.png", nullptr);
    uint8_t *p[64]; int64_t w[64], h[64]; for (int i = 0; i < n; i++) { p[i] = png_read(AV[i + 2], &w[i], &h[i]); W += w[i] + 12; if (h[i] > H) H = h[i]; }
    uint8_t *o = xm((size_t)((W -= 12) * H)); memset(o, 255, (size_t)(W * H)); for (int i = 0; i < n; i++) { for (int64_t y = 0; y < h[i]; y++) memcpy(o + y * W + x, p[i] + y * w[i], (size_t)w[i]); x += w[i] + 12; }
    png_write(AV[n + 3], o, W, H); return 0;
}

/* the step in grey from one column to the next at every join, against the same at the 60 columns on either side: they cross the same lines of writing. Joins are even columns, and the two kinds differ a little (the picture is drawn up two to one), so only even ones are compared */
static int cmd_joins(void)
{
    const int64_t h = atoll(AV[3]), w = atoll(AV[4]), W = (int64_t)optd("--chunk", 8192), V = (int64_t)optd("--lap", 1024); uint8_t *u = slurp(AV[2], (size_t)(h * w)); double S = 0, B = 0; int n = 0;
    for (int64_t i = W - V; i < w / 2 - V; i += W - V) {
        const int64_t x = 2 * (i + V / 2); double s = 0, b = 0, big = 0; int m = 0, more = 0;
        for (int d = -1; d <= 60; d++) for (int sg = -1; sg <= 1; sg += 2) { if (d > 0 && d & 1) continue; if (d < 1 && (d || sg < 0)) continue; const int64_t c = x + sg * d; if (c < 1 || c >= w) continue; double a = 0; for (int64_t y = 0; y < h; y++) a += abs(u[y * w + c] - u[y * w + c - 1]); a /= (double)h; if (!d) { s = a; continue; } b += a, m++, more += a > s; if (a > big) big = a; }
        printf("join at column %lld: step %.3f greys; beside it %.3f, largest %.3f, %.2f of them larger than the join\n", (long long)x, s, b / m, big, (double)more / m), S += s, B += b / m, n++;
    }
    if (!n) die("one part only: no join", nullptr);
    printf("%d joins: %.3f greys, beside them %.3f\n", n, S / n, B / n); return 0;
}

/* a find counts for the letter whose middle lies nearest, within half a letter; class y0 x0 y1 x1 sure */
typedef struct { double c, v[4], s; int used; } box_t;
static box_t *boxes(const char *f, int *n) { char *t = text(f); box_t *b = nullptr; int k = 0, r = 0; for (char *l = t; l && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : nullptr) { box_t q = {0}; if (sscanf(l, "%lf %lf %lf %lf %lf %lf", &q.c, q.v, q.v + 1, q.v + 2, q.v + 3, &q.s) != 6) continue; if (k == r && !(b = realloc(b, (size_t)(r = 2 * r + 64) * sizeof *b))) die("no memory", nullptr); b[k++] = q; } free(t); *n = k; return b; }
static int cmd_score(void)
{
    static const char *L[24] = {"Α", "Β", "Γ", "Δ", "Ε", "Ζ", "Η", "Θ", "Ι", "Κ", "Λ", "Μ", "Ν", "Ξ", "Ο", "Π", "Ρ", "Ϲ", "Τ", "Υ", "Φ", "Χ", "Ψ", "Ω"}; static int M[24][24]; char f[1200]; double A[4] = {0}; const char *use = opt("--use", "judge");
    snprintf(f, sizeof f, "%s/pieces.tsv", AV[2]); char *t = text(f);
    for (char *l = t, *e; *l; l = e) {
        e = l + strcspn(l, "\n"); if (*e) *e++ = 0;
        char nm[256], hd[256], us[64]; struct stat z; if (*l == '#' || sscanf(l, "%255s %255s %*s %*s %63s", nm, hd, us) != 3 || strcmp(us, use)) continue;
        snprintf(f, sizeof f, "%s/%s.got", AV[2], nm); if (stat(f, &z)) continue;
        int ng, nt, found = 0, right = 0, no = 0; box_t *g = boxes(f, &ng); snprintf(f, sizeof f, "%s/%s.let", AV[2], nm); box_t *a = boxes(f, &nt); if (!nt) continue;
        float *hh = xm((size_t)nt * 4); for (int i = 0; i < nt; i++) hh[i] = (float)(a[i].v[2] - a[i].v[0]); qsort(hh, (size_t)nt, 4, cmpf); const double lim = .5 * (hh[nt / 2] + hh[(nt - 1) / 2]) / 2;
        for (int i = 0; i < nt; i++) { double b = 1e9; int j = -1; for (int q = 0; q < ng; q++) if (!g[q].used && g[q].s >= .3) { const double d = hypot((g[q].v[0] + g[q].v[2] - a[i].v[0] - a[i].v[2]) / 2, (g[q].v[1] + g[q].v[3] - a[i].v[1] - a[i].v[3]) / 2); if (d < b) b = d, j = q; } if (j < 0 || b > lim) continue; g[j].used = 1, found++; if ((int)g[j].c == (int)a[i].c) right++; else M[(int)a[i].c][(int)g[j].c]++; }
        for (int q = 0; q < ng; q++) no += g[q].s >= .3 && !g[q].used;
        printf("%s %s letters %d, found %.3f, right %.3f, false %.3f\n", nm, hd, nt, (double)found / nt, (double)right / nt, (double)no / nt), A[0] += nt, A[1] += found, A[2] += right, A[3] += no; free(g), free(a), free(hh);
    }
    if (A[0] < 1) die("nothing to score in", AV[2]);
    printf("all: %.0f letters, found %.3f, right %.3f, false %.3f |", A[0], A[1] / A[0], A[2] / A[0], A[3] / A[0]); for (int k = 0; k < 14; k++) { int b = 0, p = 0, q = 0; for (int i = 0; i < 24; i++) for (int j = 0; j < 24; j++) if (M[i][j] > b) b = M[i][j], p = i, q = j; if (!b) break; printf(" %s>%s %d", L[p], L[q], b), M[p][q] = 0; }
    printf("\n"); return 0;
}
int main(int argc, char **argv)
{
    AC = argc, AV = argv; static const struct { const char *n; int least; int (*f)(void); } T[] = {{"hand", 6, cmd_hand}, {"plan", 3, cmd_plan}, {"pen", 3, cmd_pen}, {"wear", 6, cmd_wear}, {"cut", 8, cmd_cut}, {"place", 11, cmd_place}, {"letters", 6, cmd_letters}, {"map", 6, cmd_map}, {"kept", 4, cmd_kept}, {"page", 8, cmd_page}, {"look", 6, cmd_look}, {"beside", 5, cmd_beside}, {"joins", 5, cmd_joins}, {"score", 3, cmd_score}};
    for (size_t i = 0; argc > 1 && i < sizeof T / sizeof *T; i++) if (!strcmp(argv[1], T[i].n)) { if (argc < T[i].least) die("too few words for", argv[1]); return T[i].f(); }
    die("hand | plan | pen | wear | cut | place | letters | map | page | look | beside | joins | score (see the head of src/strip.c)", nullptr);
}
