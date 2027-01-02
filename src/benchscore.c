// benchscore: the two marks of docs/next.md on a bench of unseen scrolls.
//   benchscore SLABS UNIT[,UNIT..] ARM=DIR[,DIR..] .. [--novote UNIT]
// SLABS holds for every unit UNIT.lab (u8 n x 256 x 256: 1 the written face's blank, 2 drawn ink) and the readers' maps UNIT.v3.map, UNIT.v4.map, UNIT.st.map (0 unknown). DIR: `flat2d read`'s folder (UNIT.map), one a seed; or v3, v4, st themselves
// A: all pixels of the middle 128 x 128 of every slab, drawn ink against blank, AUC a scroll. B: squares of 16 px whose mean over the three readers stays under the cut that marks a tenth of the blank squares; ink and blank both from these alone; AUC of the arm's mean over the square
// Last lines: each further arm less the first, by scroll, over the seeds' means, with its error over the scrolls
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { W = 256, C = 128, S = 16, K = C / S, UMAX = 32, AMAX = 16, SMAX = 8 };
typedef struct { const char *name; size_t n; uint8_t *l, *ok, *wi, *wz; } Unit;   // n slabs; l, ok: n C C; wi, wz: n K K, the weak squares of ink and of blank
typedef struct { double v; int ink; } Val;
static int byv(const void *a, const void *b) { double x = ((const Val *)a)->v, y = ((const Val *)b)->v; return (x > y) - (x < y); }
static int byd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static void *mem(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) { fprintf(stderr, "no memory\n"); exit(1); } return p; }
static uint8_t *rd(const char *f, size_t *n) {   // the middles of a file of slabs
    FILE *h = fopen(f, "rb"); if (!h) { perror(f); exit(1); }
    fseek(h, 0, SEEK_END); long b = ftell(h); rewind(h);
    if (b <= 0 || b % (W * W)) { fprintf(stderr, "%s: %ld bytes are no slabs of %d x %d\n", f, b, W, W); exit(1); }
    *n = (size_t)b / (W * W); uint8_t *o = mem(*n * C * C), *s = mem(W * W);
    for (size_t i = 0; i < *n; i++) { if (fread(s, 1, W * W, h) != W * W) { fprintf(stderr, "%s: short\n", f); exit(1); }
        for (int y = 0; y < C; y++) memcpy(o + (i * C + (size_t)y) * C, s + (y + (W - C) / 2) * W + (W - C) / 2, C); }
    free(s); fclose(h); return o;
}
static double auc(Val *v, size_t n) {   // ties count half
    qsort(v, n, sizeof *v, byv); double r = 0, ni = 0;
    for (size_t i = 0; i < n;) { size_t j = i; double k = 0; while (j < n && v[j].v == v[i].v) k += v[j++].ink; r += k * ((double)(i + j + 1) / 2); ni += k; i = j; }
    return (r - ni * (ni + 1) / 2) / (ni * ((double)n - ni));
}
static double square(const float *x, const uint8_t *ok, size_t i, int a, int b) {
    double s = 0; int n = 0;
    for (int y = a * S; y < a * S + S; y++) for (int z = b * S; z < b * S + S; z++) { size_t p = (i * C + (size_t)y) * C + (size_t)z; if (ok[p]) s += x[p], n++; }
    return n ? s / n : 0;
}
int main(int c, char **v) {
    const char *novote = "", *arm[AMAX]; int na = 0, nu = 0; Unit u[UMAX]; static double R[AMAX][2][UMAX]; char f[4096], list[1024];
    if (c < 4) { fprintf(stderr, "benchscore SLABS UNIT[,UNIT..] ARM=DIR[,DIR..] .. [--novote UNIT]\n"); return 2; }
    for (int i = 3; i < c; i++) if (!strcmp(v[i], "--novote") && i + 1 < c) novote = v[++i]; else if (na < AMAX) arm[na++] = v[i];
    snprintf(list, sizeof list, "%s", v[2]);
    for (char *t = strtok(list, ","); t && nu < UMAX; t = strtok(NULL, ",")) {
        Unit *q = &u[nu++]; q->name = t; snprintf(f, sizeof f, "%s/%s.lab", v[1], t); q->l = rd(f, &q->n); size_t n = q->n * C * C, m; q->ok = mem(n); memset(q->ok, 1, n); float *a = mem(n * sizeof *a);
        for (int k = 0; k < 3; k++) { snprintf(f, sizeof f, "%s/%s.%s.map", v[1], t, (const char *[]){"v3", "v4", "st"}[k]); uint8_t *b = rd(f, &m); if (m != q->n) { fprintf(stderr, "%s: %zu slabs, not %zu\n", f, m, q->n); return 1; }
            for (size_t i = 0; i < n; i++) q->ok[i] &= b[i] > 0, a[i] += b[i]; free(b); }
        for (size_t i = 0; i < n; i++) a[i] /= 3;
        size_t ns = q->n * K * K, nz = 0; q->wi = mem(ns); q->wz = mem(ns); double *g = mem(ns * sizeof *g), *z = mem(ns * sizeof *z);
        for (size_t s = 0; s < ns; s++) { size_t i = s / (K * K); int y = (int)(s / K % K), x = (int)(s % K), ni = 0, nb = 0;
            for (int r = y * S; r < y * S + S; r++) for (int o = x * S; o < x * S + S; o++) { size_t p = (i * C + (size_t)r) * C + (size_t)o; ni += q->ok[p] && q->l[p] == 2; nb += q->ok[p] && q->l[p] == 1; }
            g[s] = square(a, q->ok, i, y, x); q->wi[s] = ni >= .5 * S * S; q->wz[s] = nb >= .9 * S * S; if (q->wz[s]) z[nz++] = g[s]; }
        if (!nz) { fprintf(stderr, "%s: no blank squares\n", t); return 1; }
        qsort(z, nz, sizeof *z, byd); double h = .9 * (double)(nz - 1); size_t lo = (size_t)h; double cut = z[lo] + (h - (double)lo) * (z[lo + 1 < nz ? lo + 1 : lo] - z[lo]);
        for (size_t s = 0; s < ns; s++) q->wi[s] &= g[s] < cut, q->wz[s] &= g[s] < cut;
        free(a); free(g); free(z);
    }
    printf("arm\tseed\tmark"); for (int i = 0; i < nu; i++) printf("\t%s", u[i].name); printf("\tmean of %d\tof those that vote\n", nu);
    for (int a = 0; a < na; a++) {
        char w[4096]; snprintf(w, sizeof w, "%s", arm[a]); char *e = strchr(w, '='), *d = e ? e + 1 : w; if (e) *e = 0; static char nm[AMAX][64]; snprintf(nm[a], 64, "%s", w); arm[a] = nm[a]; int ns = 0;
        for (char *t = strtok(d, ","); t; t = strtok(NULL, ","), ns++) {
            double o[2][UMAX];
            for (int i = 0; i < nu; i++) {
                Unit *q = &u[i]; size_t m, n = q->n * C * C, k = 0; if (!strcmp(t, "v3") || !strcmp(t, "v4") || !strcmp(t, "st")) snprintf(f, sizeof f, "%s/%s.%s.map", v[1], q->name, t); else snprintf(f, sizeof f, "%s/%s.map", t, q->name);
                uint8_t *b = rd(f, &m); if (m != q->n) { fprintf(stderr, "%s: %zu slabs, not %zu\n", f, m, q->n); return 1; }
                Val *p = mem(n * sizeof *p); float *x = mem(n * sizeof *x);
                for (size_t s = 0; s < n; s++) { x[s] = b[s]; if (q->ok[s] && (q->l[s] == 1 || q->l[s] == 2)) p[k++] = (Val){b[s], q->l[s] == 2}; }
                o[0][i] = auc(p, k); k = 0;
                for (size_t s = 0; s < q->n * K * K; s++) if (q->wi[s] || q->wz[s]) p[k++] = (Val){square(x, q->ok, s / (K * K), (int)(s / K % K), (int)(s % K)), q->wi[s]};
                o[1][i] = auc(p, k); free(p); free(x); free(b);
            }
            for (int k = 0; k < 2; k++) { double all = 0, vote = 0; int nv = 0; printf("%s\t%d\t%c", arm[a], ns + 1, "AB"[k]);
                for (int i = 0; i < nu; i++) { R[a][k][i] += o[k][i]; all += o[k][i]; if (strcmp(u[i].name, novote)) vote += o[k][i], nv++; printf("\t%.3f", o[k][i]); } printf("\t%.3f\t%.3f\n", all / nu, vote / nv); }
        }
        for (int k = 0; k < 2; k++) for (int i = 0; i < nu; i++) R[a][k][i] /= ns;
    }
    for (int a = 1; a < na; a++) for (int k = 0; k < 2; k++) {
        double m = 0, s = 0; int n = 0, up = 0; printf("%s less %s\t\t%c", arm[a], arm[0], "AB"[k]);
        for (int i = 0; i < nu; i++) { double d = R[a][k][i] - R[0][k][i]; printf("\t%+.3f", d); if (!k || strcmp(u[i].name, novote)) m += d, n++, up += d > 0; }
        m /= n; for (int i = 0; i < nu; i++) if (!k || strcmp(u[i].name, novote)) { double d = R[a][k][i] - R[0][k][i] - m; s += d * d; }
        printf("\tmean %+.4f +- %.4f, up on %d of %d\n", m, sqrt(s / (n - 1) / n), up, n);
    }
    return 0;
}
