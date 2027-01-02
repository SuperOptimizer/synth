// windcount: a winding net's count on a made roll against the roll's true turns (docs/next.md, step 4).
//   windcount place VOLUME DRAWN     where the net looks: crops of 512^3 in a row from the roll's middle line outwards, a half over one another, those that hold papyrus over six tenths of their length. VOLUME/ct/.zarray says how large it is; DRAWN holds S.scr and the boxes' list.txt. Writes VOLUME/at.txt and VOLUME/way: axis, step, crops
//   windcount count NAME DIR AXIS STEP N OUT.tsv     DIR: crop-K.f32 (the true turns, 128^3 of 38.4 um), crop-K.w8 (100: asked; 0: nothing known) and answer-K.f32 (the net's). One line: turns counted along every straight way from the innermost to the outermost papyrus, net over truth; then the same ratio (least squares)
//                                    for steps of .61 mm along the three axes, by the true distance of turns round there (from how the turn rises over some .7 mm, so that no single step is picked by its own error), each with its share of the steps
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { Q = 128, C3 = Q * Q * Q, R = 32, NB = 6, KMAX = 64 };
static const double BIN[NB + 1] = {0, 90, 120, 150, 190, 240, 1e9};
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "windcount: %s %s\n", a, b); exit(1); }
static void *mem(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no", "memory"); return p; }
static void rd(const char *f, void *p, size_t n) { FILE *h = fopen(f, "rb"); if (!h || fread(p, 1, n, h) != n) die("cannot read", f); fclose(h); }
static int byd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static int byf(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static double part(const double *v, size_t n, double p) { double h = p * (double)(n - 1); size_t i = (size_t)h; return v[i] + (h - (double)i) * (v[i + 1 < n ? i + 1 : i] - v[i]); }   // of a sorted row
static void smooth(float *a) {   // a Gaussian of 8 cells, cut at 4 of them, mirrored at the sides
    static double w[R + 1]; if (!w[0]) { double s = 0; for (int i = -R; i <= R; i++) s += exp(-.5 * i * i / 64.); for (int i = 0; i <= R; i++) w[i] = exp(-.5 * i * i / 64.) / s; }
    static const int st[3] = {Q * Q, Q, 1}; float l[Q + 2 * R];
    for (int c = 0; c < 3; c++) for (int i = 0; i < C3; i++) { if (i / st[c] % Q) continue;
        for (int k = -R; k < Q + R; k++) l[k + R] = a[i + st[c] * (k < 0 ? -1 - k : k >= Q ? 2 * Q - 1 - k : k)];
        for (int k = 0; k < Q; k++) { double s = w[0] * l[k + R]; for (int j = 1; j <= R; j++) s += w[j] * ((double)l[k + R - j] + l[k + R + j]); a[i + st[c] * k] = (float)s; } }
}
static int place(const char *v, const char *d) {
    char f[4096], b[4096]; int s[3]; double org[3] = {1e9, 1e9, 1e9}, x[3]; const double um = 9.6e-3; size_t n;
    snprintf(f, sizeof f, "%s/ct/.zarray", v); FILE *h = fopen(f, "rb"); if (!h) die("cannot open", f); n = fread(b, 1, sizeof b - 1, h); b[n] = 0; fclose(h); char *p = strstr(b, "\"shape\""); if (!p || !(p = strchr(p, '[')) || sscanf(p, "[ %d , %d , %d", s, s + 1, s + 2) != 3) die("no shape in", f);
    snprintf(f, sizeof f, "%s/list.txt", d); if (!(h = fopen(f, "r"))) die("cannot open", f); while (fgets(b, sizeof b, h)) if (sscanf(b, "%*s %lf,%lf,%lf", x, x + 1, x + 2) == 3) for (int i = 0; i < 3; i++) org[i] = fmin(org[i], x[i]); fclose(h);
    int ax = s[1] > s[2] ? 1 : 2, o2 = 3 - ax, c = (s[o2] - 512) / 2, np = 0; int64_t m[2]; snprintf(f, sizeof f, "%s/S.scr", d); if (!(h = fopen(f, "rb")) || fseek(h, 16, SEEK_SET) || fread(m, 8, 2, h) != 2 || fseek(h, 256, SEEK_SET)) die("cannot read", f);
    size_t k = (size_t)(m[0] * m[1]), g = 0; float *X = mem(12 * k); double *w = mem(8 * k); if (fread(X, 12, k, h) != k) die("cannot read", f); fclose(h);
    for (size_t i = 0; i < k; i++) { for (int j = 0; j < 3; j++) x[j] = (X[3 * i + (size_t)j] - org[j]) / um; if (x[0] > 0 && x[0] < s[0] && x[o2] > c && x[o2] < c + 512 && x[ax] > 0 && x[ax] < s[ax]) w[g++] = x[ax]; }
    if (!g) die("no papyrus in", v); qsort(w, g, 8, byd); double lo = part(w, g, .005), hi = part(w, g, .995);
    snprintf(f, sizeof f, "%s/at.txt", v); if (!(h = fopen(f, "wb"))) die("cannot write", f);
    for (int q = 0; q < s[ax] - 511; q += 256) if (fmin(hi, q + 512) - fmax(lo, q) > 307) { int o[3] = {(s[0] - 512) / 2, 0, 0}; o[o2] = c; o[ax] = q; fprintf(h, "%d %d %d\n", o[0], o[1], o[2]); np++; }
    fclose(h); snprintf(f, sizeof f, "%s/way", v); if (!(h = fopen(f, "wb"))) die("cannot write", f); fprintf(h, "%d 256 %d\n", ax, np); return fclose(h);
}
static int count(const char *name, const char *d, int ax, int step, int n, const char *out) {
    if ((ax != 1 && ax != 2) || n < 1 || n > KMAX || step % 4 || step < 4 || step > 512) die("count:", "AXIS 1 or 2, STEP in fours, N up to 64");
    static const int st[3] = {Q * Q, Q, 1}; int so = step / 4, L = Q + so * (n - 1); float *U[KMAX], *F[KMAX], *k1 = mem(4 * C3), *G = mem(4 * C3), *hh = mem(4 * C3), *vv = mem(4 * C3); uint8_t *W[KMAX]; double A[NB][3] = {0}, T[3] = {0}; char f[4096];
    for (int k = 0; k < n; k++) {
        U[k] = mem(4 * C3), F[k] = mem(4 * C3), W[k] = mem(C3); snprintf(f, sizeof f, "%s/crop-%d.f32", d, k); rd(f, F[k], 4 * C3); snprintf(f, sizeof f, "%s/crop-%d.w8", d, k); rd(f, W[k], C3); snprintf(f, sizeof f, "%s/answer-%d.f32", d, k); rd(f, U[k], 4 * C3); memset(G, 0, 4 * C3);
        for (int c = 0; c < 3; c++) {
            memset(hh, 0, 4 * C3); memset(vv, 0, 4 * C3);
            for (int i = 0; i < C3; i++) if (i / st[c] % Q < Q - 1) { float e = F[k][i + st[c]] - F[k][i]; if (W[k][i] && W[k][i + st[c]] && fabsf(e) < 1) hh[i] = e, vv[i] = 1; }
            smooth(hh); smooth(vv); for (int i = 0; i < C3; i++) { float e = hh[i] / fmaxf(vv[i], 1e-3f); G[i] += e * e; }
        }
        for (int c = 0; c < 3; c++) for (int i = 0; i < C3; i++) { int y = i + 16 * st[c]; if (i / st[c] % Q >= Q - 16 || W[k][i] != 100 || W[k][y] != 100) continue;
                double df = F[k][y] - F[k][i], du = U[k][y] - U[k][i], sp = 38.4 / fmax(sqrt(G[i + 8 * st[c]]), 1e-3); int j = 0; while (j < NB - 1 && sp >= BIN[j + 1]) j++; A[j][0]++; A[j][1] += du * df; A[j][2] += df * df; }
    }
    // the crops joined: each answer shifted so that it agrees with the last one where they lie over one another; further on the later crop holds
    float *m = mem(4 * C3);
    for (int z = 0; z < 2; z++) { float **X = z ? F : U; for (int k = 1; k < n; k++) { size_t g = 0; for (int i = 0; i < C3; i++) { int p = i / st[ax] % Q; if (p < Q - so && W[k][i] == 100 && W[k - 1][i + so * st[ax]] == 100) m[g++] = X[k - 1][i + so * st[ax]] - X[k][i]; }
            float add = NAN; if (g > 50) { qsort(m, g, 4, byf); add = g % 2 ? m[g / 2] : (m[g / 2 - 1] + m[g / 2]) / 2; if (!isfinite(m[0]) || !isfinite(m[g - 1])) add = NAN; } for (int i = 0; i < C3; i++) X[k][i] += add; } }
    int nr = 0; double *t = mem(8 * Q * Q), *e = mem(8 * Q * Q), st0 = 0, su = 0;
    for (int r = 0; r < Q * Q; r++) {
        int base = ax == 2 ? r * Q : r / Q * Q * Q + r % Q, on = 0; float lo = INFINITY, hi = -INFINITY, ul = 0, uh = 0;
        for (int p = 0; p < L; p++) { int k = p < Q ? 0 : n - 1; for (k = n - 1; k > 0 && p < k * so + (Q - so) / 2; k--) {} int i = base + (p - k * so) * st[ax]; if (p - k * so >= Q || W[k][i] != 100 || !isfinite(F[k][i]) || !isfinite(U[k][i])) continue; on++; if (F[k][i] < lo) lo = F[k][i], ul = U[k][i]; if (F[k][i] > hi) hi = F[k][i], uh = U[k][i]; }
        if (on < 40 || hi - lo <= 5) continue;
        t[nr] = hi - lo; e[nr] = (uh - ul) / t[nr]; st0 += t[nr]; su += uh - ul; nr++;
    }
    if (!nr) die(name, ": no ways"); qsort(t, (size_t)nr, 8, byd); qsort(e, (size_t)nr, 8, byd); for (int j = 0; j < NB; j++) for (int i = 0; i < 3; i++) T[i] += A[j][i];
    FILE *o = fopen(out, "ab"); if (!o) die("cannot write", out); fseek(o, 0, SEEK_END);
    if (!ftell(o)) { fprintf(o, "roll\tways\tturns on a way\tcounted over true\t10 %%\t90 %%\tsteps of .61 mm"); for (int j = 0; j < NB; j++) if (j < NB - 1) fprintf(o, "\t%.0f-%.0f um", BIN[j], BIN[j + 1]); else fprintf(o, "\tover %.0f", BIN[j]); fprintf(o, "\n"); }
    for (int z = 0; z < 2; z++) { FILE *w = z ? stdout : o; fprintf(w, "%s\t%d\t%.1f\t%.3f\t%.3f\t%.3f\t%.3f", name, nr, part(t, (size_t)nr, .5), su / st0, part(e, (size_t)nr, .1), part(e, (size_t)nr, .9), T[1] / T[2]); for (int j = 0; j < NB; j++) if (A[j][0] > 500) fprintf(w, "\t%.3f (%.2f)", A[j][1] / A[j][2], A[j][0] / T[0]); else fprintf(w, "\t-"); fprintf(w, "\n"); }
    return fclose(o);
}
int main(int c, char **v) {
    if (c == 4 && !strcmp(v[1], "place")) return place(v[2], v[3]);
    if (c == 8 && !strcmp(v[1], "count")) return count(v[2], v[3], atoi(v[4]), atoi(v[5]), atoi(v[6]), v[7]);
    fprintf(stderr, "windcount place VOLUME DRAWN | count NAME DIR AXIS STEP N OUT.tsv\n"); return 2;
}
