/* rollink: stages 3 and 4 of "From a text to a scroll" (docs/next.md): an ink strip laid on the written face of a roll, as a volume beside the winding volume.

     rollink STRIP ROLL.scr LIST [--of pen] [--depth 30] [--top MM] [--out MM] [--into GREYS [--layer 22]] [--threads 8]
        STRIP   NAME of NAME.txt and NAME.pen (--of ink: NAME.ink), docs/interfaces.md: row 0 the upper edge, column 0 the outer end
        LIST    boxes of this roll, drawn by `render` with labels: a folder a line (a second word is left alone). Written into each: ink.u8, and the line `ink NAME DEPTH_UM` of its box.txt
        --into  lays the ink into the pictures too: a line of LIST is then LABELS PICTURE, and the folder PICTURE.ink gets ct.u8 and box.txt: GREYS brighter where the strip is black, in a layer of so many um under the written face, its edge a
                voxel wide. In real scans ink is a layer some 4 voxels thick there, 5 to 14 greys brighter (docs/sheet.md); blank ground (p .24) changes nothing. A first way, without a net: what ink does to the grain is not in it
        --depth the ink's depth under the written face, um        --top, --out   mm of bare papyrus over the strip's upper edge (left out: as much above as below), and outside its outer end (0)
   ink.u8, on the labels' cells: in the ink's depth what the strip says there (1 + 254 p, 0 not known); 1 in air and deeper in the papyrus; 0 in the depth where the strip does not reach, and in loose flakes, whose place on the sheet nobody knows.

   Which way is up: a reader at the roll's middle who looks outwards at the written face sees the sheet run on to one side. Text runs from the outer end to the inner one, so the outer end has to lie at the reader's left. Winding hand +1
   (seen along +z, from +x towards +y going outwards): then +z, the way v grows, is up; hand -1: down. Turned round here and nowhere else. */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "scroll.h"
#ifdef _WIN32
#define mkdir(p, m) mkdir(p)
#endif
static _Noreturn void die(const char *m, const char *a) { fprintf(stderr, "rollink: %s %s\n", m, a ? a : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("no memory", nullptr); return p; }
static FILE *op(const char *d, const char *f, const char *how) { char p[900]; if (snprintf(p, sizeof p, "%s%s", d, f) >= (int)sizeof p) die("too long a name", d); FILE *o = fopen(p, how); if (!o) die("cannot open", p); return o; }
static void *whole(const char *d, const char *f, size_t n) { FILE *i = op(d, f, "rb"); void *b = xm(n); if (fread(b, 1, n, i) != n || fgetc(i) != EOF) die("not of the size that its text says:", d); fclose(i); return b; }

static scr S; static uint8_t *P; static int64_t H, W; static double UM, DEPTH = 30, TOP = NAN, LEFT; static char (*DIRS)[400], (*PICS)[400]; static double INTO, LAYER = 22; static int ND, MD; static const char *NAME; static _Atomic int NEXT; static _Atomic int64_t IN, INK, OFF;
static uint8_t at(double u, double v)   /* the strip at a place of the flat sheet, mm; 0: it does not reach there. Between four pixels by distance, if all four are known */
{
    const double L = (double)(S.h.nu - 1) * S.h.step, V = (double)(S.h.nv - 1) * S.h.step, c = (L - u - LEFT) * 1e3 / UM - .5, r = ((S.h.hand > 0 ? V - v : v) - TOP) * 1e3 / UM - .5;
    if (!(c >= -.5 && r >= -.5 && c <= (double)W - .5 && r <= (double)H - .5)) return 0;
    const double cc = fmin(fmax(c, 0), (double)(W - 1)), rr = fmin(fmax(r, 0), (double)(H - 1)); const int64_t i = (int64_t)rr, j = (int64_t)cc, i1 = i + 1 < H ? i + 1 : i, j1 = j + 1 < W ? j + 1 : j;
    const double a = rr - (double)i, b = cc - (double)j; const uint8_t p = P[i * W + j], q = P[i * W + j1], s = P[i1 * W + j], t = P[i1 * W + j1];
    if (!p || !q || !s || !t) return P[(a < .5 ? i : i1) * W + (b < .5 ? j : j1)];
    return (uint8_t)lrint((1 - a) * ((1 - b) * p + b * q) + a * ((1 - b) * s + b * t));
}
static void into(const char *d, const char *pic, const long long *n, int cell, const float *uv, const float *w, const uint8_t *m, const char *keep, size_t nk)
{
    double um = 0; char l[460];
    for (const char *c = keep; c < keep + nk; c = strchr(c, '\n') + 1) { if (sscanf(c, "um %lf", &um) == 1) break; if (!strchr(c, '\n')) break; }
    if (!(um > 0)) die("no um in the box.txt of", d);
    const int64_t Y = n[1] / cell, X = n[2] / cell; const size_t V = (size_t)(n[0] * n[1] * n[2]), N = V / (size_t)(cell * cell * cell);
    uint8_t *ct = whole(pic, "/ct.u8", V); int8_t *nn = whole(d, "/n.i8", 3 * N);
    for (int64_t z = 0; z < n[0]; z++) for (int64_t y = 0; y < n[1]; y++) for (int64_t x = 0; x < n[2]; x++) {
        const size_t i = (size_t)((z / cell * Y + y / cell) * X + x / cell), v = (size_t)((z * n[1] + y) * n[2] + x);
        if (!ct[v] || !(m[i] & 1) || (m[i] & 64) || !isfinite(w[i]) || !isfinite(uv[2 * i])) continue;
        const int64_t a = (int64_t)fmin(fmax((double)uv[2 * i] / S.h.step + .5, 0), (double)(S.h.nu - 1)), b = (int64_t)fmin(fmax((double)uv[2 * i + 1] / S.h.step + .5, 0), (double)(S.h.nv - 1));
        const double h = .5 * (cell - 1), o = ((double)(z % cell) - h) * nn[3 * i] + ((double)(y % cell) - h) * nn[3 * i + 1] + ((double)(x % cell) - h) * nn[3 * i + 2], t = ((double)w[i] + .5) * S.t[a * S.h.nv + b] * 1e3 + o * um / 127;   /* um under the written face */
        if (t > LAYER + um) continue;
        const uint8_t q = at((double)uv[2 * i], (double)uv[2 * i + 1]);
        const double p = ((double)q - 62) / 192, e = fmin(1, (LAYER - t) / um + .5);
        if (!q || p <= 0 || e <= 0) continue;
        const double g = ct[v] + INTO * p * e; ct[v] = (uint8_t)(g > 255 ? 255 : g < 1 ? 1 : lrint(g));
    }
    snprintf(l, sizeof l, "%s.ink", pic), mkdir(l, 0777);
    FILE *f = op(l, "/ct.u8", "wb"); if (fwrite(ct, 1, V, f) != V || fclose(f)) die("cannot write in", l);
    f = op(l, "/box.txt", "w"); if (fwrite(keep, 1, nk, f) != nk || fprintf(f, "inked %s %g %g\n", NAME, INTO, LAYER) < 0 || fclose(f)) die("cannot write in", l);
    free(ct), free(nn);
}
static void *work(void *)
{
    for (int k; (k = atomic_fetch_add(&NEXT, 1)) < ND;) {
        const char *d = DIRS[k]; char l[400], *keep = xm(1 << 16); size_t nk = 0; long long n[3] = {}; int cell = 2;
        FILE *f = op(d, "/box.txt", "r");
        while (fgets(l, sizeof l, f)) { sscanf(l, "n %lld %lld %lld", n, n + 1, n + 2), sscanf(l, "cell %d", &cell); if (!strncmp(l, "ink ", 4)) continue; const size_t a = strlen(l); if (nk + a >= 1 << 16) die("too long a box.txt in", d); memcpy(keep + nk, l, a), nk += a; }
        fclose(f); if (n[0] <= 0 || n[1] <= 0 || n[2] <= 0) die("no sides in the box.txt of", d);
        const size_t N = (size_t)(n[0] / cell * (n[1] / cell) * (n[2] / cell));
        float *uv = whole(d, "/uv.f32", 8 * N), *w = whole(d, "/w.f32", 4 * N); uint8_t *m = whole(d, "/m.u8", N), *o = xm(N); int64_t in = 0, ink = 0, off = 0;
        for (size_t i = 0; i < N; i++) {
            o[i] = 1;
            if (!(m[i] & 1) || !isfinite(w[i]) || !isfinite(uv[2 * i])) continue;
            const double u = uv[2 * i], v = uv[2 * i + 1]; const int64_t a = (int64_t)fmin(fmax(u / S.h.step + .5, 0), (double)(S.h.nu - 1)), b = (int64_t)fmin(fmax(v / S.h.step + .5, 0), (double)(S.h.nv - 1));
            if (((double)w[i] + .5) * S.t[a * S.h.nv + b] * 1e3 > DEPTH) continue;
            o[i] = m[i] & 64 ? 0 : at(u, v), in++, off += !o[i], ink += o[i] > 128;
        }
        if (INTO != 0) into(d, PICS[k], n, cell, uv, w, m, keep, nk);
        f = op(d, "/ink.u8", "wb"); if (fwrite(o, 1, N, f) != N || fclose(f)) die("cannot write in", d);
        f = op(d, "/box.txt", "w"); if (fwrite(keep, 1, nk, f) != nk || fprintf(f, "ink %s %g\n", NAME, DEPTH) < 0 || fclose(f)) die("cannot write in", d);
        atomic_fetch_add(&IN, in), atomic_fetch_add(&INK, ink), atomic_fetch_add(&OFF, off); free(uv), free(w), free(m), free(o), free(keep);
    }
    return nullptr;
}
int main(int argc, char **argv)
{
    const char *pos[3], *of = "pen"; int np = 0, nt = 8;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--", 2)) { if (np == 3) die("too many words:", argv[i]); pos[np++] = argv[i]; continue; }
        if (i + 1 >= argc) die("a value is wanted after", argv[i]);
        const char *k = argv[i], *v = argv[++i];
        if (!strcmp(k, "--of")) of = v; else if (!strcmp(k, "--depth")) DEPTH = atof(v); else if (!strcmp(k, "--top")) TOP = atof(v); else if (!strcmp(k, "--out")) LEFT = atof(v); else if (!strcmp(k, "--into")) INTO = atof(v); else if (!strcmp(k, "--layer")) LAYER = atof(v); else if (!strcmp(k, "--threads")) nt = atoi(v); else die("not known:", k);
    }
    if (np != 3 || (strcmp(of, "pen") && strcmp(of, "ink"))) die("STRIP ROLL.scr LIST [--of pen|ink] (see the head of src/rollink.c)", nullptr);
    char l[900], e[8]; long long h = 0, w = 0; FILE *f = op(pos[0], ".txt", "r");
    while (fgets(l, sizeof l, f)) sscanf(l, "um %lf", &UM), sscanf(l, "n %lld %lld", &h, &w);
    fclose(f); if (!(UM > 0) || h <= 0 || w <= 0) die("um and n H W are wanted in the .txt of", pos[0]);
    H = h, W = w, snprintf(e, sizeof e, ".%s", of), P = whole(pos[0], e, (size_t)(H * W)); NAME = pos[0]; for (const char *c = pos[0]; *c; c++) if (*c == '/' || *c == '\\') NAME = c + 1;
    if (scr_load(pos[1], &S)) die("not a roll:", pos[1]);
    const double L = (double)(S.h.nu - 1) * S.h.step, V = (double)(S.h.nv - 1) * S.h.step, hh = (double)H * UM / 1e3, ww = (double)W * UM / 1e3;
    if (isnan(TOP)) TOP = (V - hh) / 2;
    f = fopen(pos[2], "r"); if (!f) die("cannot open", pos[2]);
    while (fgets(l, sizeof l, f)) { if (ND == MD) { MD = 2 * MD + 64, DIRS = realloc(DIRS, sizeof *DIRS * (size_t)MD), PICS = realloc(PICS, sizeof *PICS * (size_t)MD); if (!DIRS || !PICS) die("no memory", nullptr); } const int c = sscanf(l, "%399s %399s", DIRS[ND], PICS[ND]); if (c == 1) strcpy(PICS[ND], DIRS[ND]); if (c >= 1) ND++; }
    fclose(f); if (!ND) die("no box in", pos[2]);
    printf("%s: %.1f mm of text, %.1f high, on a sheet %.1f mm long and %.1f high, hand %+.0f: the strip's upper edge at v = %.2f mm%s%s\n", NAME, ww, hh, L, V, S.h.hand, S.h.hand > 0 ? V - TOP : TOP, ww + LEFT > L ? "; its end does not fit on the sheet" : "", TOP < 0 || TOP + hh > V ? "; it is higher than the sheet" : "");
    pthread_t t[64]; nt = nt < 1 ? 1 : nt > 64 ? 64 : nt;
    for (int i = 0; i < nt; i++) pthread_create(&t[i], nullptr, work, nullptr);
    for (int i = 0; i < nt; i++) pthread_join(t[i], nullptr);
    printf("%d boxes: %lld cells within %g um of the written face, %lld of them inked, %lld where the strip says nothing\n", ND, (long long)IN, DEPTH, (long long)INK, (long long)OFF);
}
