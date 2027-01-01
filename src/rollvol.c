/* rollvol: a made roll as the winding net reads a scroll (src/wind96.c of SuperOptimizer/max): one picture and one winding volume, out of boxes that `render` drew side by side.

     rollvol ROLL.scr OUT LIST [--name NAME] [--threads 8]     LIST: a line a box, LABELS [PICTURE]: the folder with T.f32, ph.f32, m.u8 and box.txt, and the one whose ct.u8 is taken (painted; left out: the same)
     rollvol grid ROLL.scr UM SIDE [--from MM --high MM]       the boxes that cover a roll, for `render --list`: lines "zZZ-yYY-xXX Z,Y,X N,N,N", SIDE a multiple of 128; those that the roll does not reach are left out

   OUT/ct (zarr v2, u1, chunks of 128^3, zstd), OUT/wind.d/zNNNNN (layers of 64 cells of 2 voxels, as max's `uw dense` writes them), OUT/line.txt (the roll's middle, z y x in voxels, a line a mm) and OUT/list.txt: the line `wind96` wants.
   The picture's voxel (0, 0, 0) is the lowest corner of the boxes. W = turns from the middle line outwards: whole + HAND angle / 2 pi on a sheet's middle, the angle being that of the place itself, not of the material: crushing turns papyrus
   about the middle by some degrees, and a net can only see the place. Between sheets W rises as ph does. Kinds: 1 papyrus whose turn is known, 2 air between, 3 flakes and crumbs (a turn stands there, but it is not theirs), 5 outside, in the core or beyond the ends. */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <zstd.h>
#include "scroll.h"
#ifdef _WIN32
#define mkdir(p, m) mkdir(p)
#endif
#define PI 3.14159265358979323846
enum { C = 128, S = 64, M = S * S * S };
static _Noreturn void die(const char *m, const char *a) { fprintf(stderr, "rollvol: %s %s\n", m, a ? a : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("no memory", nullptr); return p; }
typedef struct { char lab[400], pic[400]; double um, org[3]; int64_t n[3], at[3]; double air, pap; } box;   /* at: its corner in voxels of the whole */
static box *B; static int NB, MB;
static int64_t N[3]; static double UM, LO[3]; static const char *OUT; static double HAND;
static double (*MID)[2]; static int NMID; static double MID0;   /* the middle at MID0 + i mm */
static float *RIM[2]; static int64_t RN[2]; static double R0[2]; enum { RW = 5 };   /* how low and how high the papyrus reaches, mm, on squares of 1 / RW mm across the roll */
static int64_t **END; static _Atomic int64_t KNOWN, HIGH, FAR;
static FILE *op(const char *d, const char *f, const char *how) { char p[900]; if (snprintf(p, sizeof p, "%s/%s", d, f) >= (int)sizeof p) die("too long a name", d); FILE *o = fopen(p, how); if (!o) die("cannot open", p); return o; }
static void *whole(const char *d, const char *f, size_t n) { FILE *i = op(d, f, "rb"); void *b = xm(n); if (fread(b, 1, n, i) != n || fgetc(i) != EOF) die("not of the size that box.txt says:", d); fclose(i); return b; }
static void mid(double z, double *y, double *x)   /* z in mm */
{
    double t = fmin(fmax(z - MID0, 0), NMID - 1); const int i = t >= NMID - 1 ? (NMID > 1 ? NMID - 2 : 0) : (int)t; t -= i;
    const int j = i + 1 < NMID ? i + 1 : i;
    *y = MID[i][0] + t * (MID[j][0] - MID[i][0]), *x = MID[i][1] + t * (MID[j][1] - MID[i][1]);
}
static void middle(const scr *s)   /* the mean of the innermost turn that is there, in slices of 1 mm, each column of the sheet's grid weighed alike; then smoothed over 3 mm */
{
    MID0 = s->h.lo[0], NMID = (int)ceil(s->h.hi[0] - s->h.lo[0]) + 1, MID = xm(sizeof *MID * (size_t)NMID);
    const int64_t nu = s->h.nu, nv = s->h.nv; const int K = 24;
    double (*a)[3] = calloc((size_t)(NMID * K), sizeof *a), *t0 = xm(8 * (size_t)NMID), (*m)[2] = xm(sizeof *m * (size_t)NMID);
    if (!a) die("no memory", nullptr);
    for (int i = 0; i < NMID; i++) t0[i] = 1e30;
    #define BIN(k) (int)fmin(fmax(s->x[3 * (k)] - MID0 + .5, 0), NMID - 1)
    for (int64_t k = 0; k < nu * nv; k++) if (!(s->q[k] & (SQ_MISSING | SQ_FLAKE))) { const int i = BIN(k); if (s->T[k] < t0[i]) t0[i] = s->T[k]; }
    for (int64_t k = 0; k < nu * nv; k++) if (!(s->q[k] & (SQ_MISSING | SQ_FLAKE))) {
        const int i = BIN(k); const double u = s->T[k] - t0[i];
        if (u < 1) { double *c = a[i * K + (int)(u * K)]; c[0]++, c[1] += s->x[3 * k + 1], c[2] += s->x[3 * k + 2]; }
    }
    for (int i = 0; i < NMID; i++) { double y = 0, x = 0, n = 0; for (int j = 0; j < K; j++) if (a[i * K + j][0] > 0) y += a[i * K + j][1] / a[i * K + j][0], x += a[i * K + j][2] / a[i * K + j][0], n++; m[i][0] = n > K / 2 ? y / n : NAN, m[i][1] = x / fmax(n, 1); }
    for (int i = 0; i < NMID; i++) {
        double y = 0, x = 0, n = 0;
        for (int r = 1; n == 0 && r < NMID + 2; r++) for (int j = i - r; j <= i + r; j++) if (j >= 0 && j < NMID && !isnan(m[j][0])) y += m[j][0], x += m[j][1], n++;
        if (n == 0) die("no innermost turn anywhere", nullptr);
        MID[i][0] = y / n, MID[i][1] = x / n;
    }
    free(a), free(t0), free(m);
}
static void zchunk(const uint8_t *v, int64_t z, int64_t y, int64_t x, ZSTD_CCtx *zc, uint8_t *o, size_t cap)
{
    char p[900];
    const size_t n = ZSTD_compressCCtx(zc, o, cap, v, C * C * C, 3);
    if (ZSTD_isError(n)) die("zstd", nullptr);
    snprintf(p, sizeof p, "%s/ct/%lld.%lld.%lld", OUT, (long long)z, (long long)y, (long long)x);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(o, 1, n, f) != n || fclose(f)) die("cannot write", p);
}
/* where the sheets end, below and above: of every column of the grid its first and last point that is there, the outermost of a square's; a square without one takes its nearest neighbours' */
static void rims(const scr *s)
{
    const int64_t nu = s->h.nu, nv = s->h.nv;
    for (int d = 0; d < 2; d++) R0[d] = s->h.lo[d + 1] - 1, RN[d] = (int64_t)ceil((s->h.hi[d + 1] - s->h.lo[d + 1] + 2) * RW) + 1;
    const int64_t n = RN[0] * RN[1];
    for (int e = 0; e < 2; e++) { RIM[e] = xm(4 * (size_t)n); for (int64_t i = 0; i < n; i++) RIM[e][i] = NAN; }
    for (int64_t u = 0; u < nu; u++) for (int e = 0; e < 2; e++) for (int64_t j = 0; j < nv; j++) {
        const int64_t v = e ? nv - 1 - j : j, k = u * nv + v, q = (u < nu - 1 ? u : nu - 2) * nv + (v < nv - 1 ? v : nv - 2);   /* (the last row and column of marks are unused) */
        if (s->q[q] & (SQ_MISSING | SQ_FLAKE)) continue;
        const float *x = s->x + 3 * k; float *r = &RIM[e][(int64_t)((x[1] - R0[0]) * RW) * RN[1] + (int64_t)((x[2] - R0[1]) * RW)];
        *r = isnan(*r) ? x[0] : e ? fmaxf(*r, x[0]) : fminf(*r, x[0]); break;
    }
    float *o = xm(4 * (size_t)n);
    for (int e = 0; e < 2; e++) for (int left = 1; left;) {
        memcpy(o, RIM[e], 4 * (size_t)n), left = 0; int got = 0;
        for (int64_t y = 0; y < RN[0]; y++) for (int64_t x = 0; x < RN[1]; x++) if (isnan(o[y * RN[1] + x])) {
            double a = 0; int c = 0;
            for (int64_t i = y ? y - 1 : 0; i <= y + 1 && i < RN[0]; i++) for (int64_t j = x ? x - 1 : 0; j <= x + 1 && j < RN[1]; j++) if (!isnan(o[i * RN[1] + j])) a += o[i * RN[1] + j], c++;
            if (c) RIM[e][y * RN[1] + x] = (float)(a / c), got = 1; else left = 1;
        }
        if (left && !got) die("no papyrus in the roll", nullptr);
    }
    free(o);
}
static int ends(double z, double y, double x)   /* beyond the sheets' ends */
{
    const int64_t i = (int64_t)fmin(fmax((y - R0[0]) * RW, 0), (double)(RN[0] - 1)), j = (int64_t)fmin(fmax((x - R0[1]) * RW, 0), (double)(RN[1] - 1)), k = i * RN[1] + j;
    return z < RIM[0][k] || z > RIM[1][k];
}
static _Atomic int NEXT;
static void *work(void *)
{
    ZSTD_CCtx *zc = ZSTD_createCCtx();
    const size_t cap = ZSTD_compressBound(C * C * C) + ZSTD_compressBound(3 * M + 4);
    uint8_t *o = xm(cap), *v = xm(C * C * C), *e = xm(3 * M + 4), *kd = xm(M); int32_t *w = xm(4 * M);
    for (int b; (b = atomic_fetch_add(&NEXT, 1)) < NB;) {
        const box *q = &B[b];
        const int64_t A = q->n[1] * q->n[2], h[3] = {q->n[0] / 2, q->n[1] / 2, q->n[2] / 2}, V = h[0] * h[1] * h[2];
        uint8_t *ct = whole(q->pic, "ct.u8", (size_t)(q->n[0] * A)), *m = whole(q->lab, "m.u8", (size_t)V);
        float *T = whole(q->lab, "T.f32", 4 * (size_t)V), *ph = whole(q->lab, "ph.f32", 4 * (size_t)V);
        for (int64_t cz = 0; cz < q->n[0] / C; cz++) for (int64_t cy = 0; cy < q->n[1] / C; cy++) for (int64_t cx = 0; cx < q->n[2] / C; cx++) {
            int any = 0;
            for (int64_t z = 0; z < C; z++) for (int64_t y = 0; y < C; y++) memcpy(v + (z * C + y) * C, ct + (cz * C + z) * A + (cy * C + y) * q->n[2] + cx * C, C);
            for (int64_t i = 0; i < C * C * C && !any; i++) any = v[i];
            if (any) zchunk(v, q->at[0] / C + cz, q->at[1] / C + cy, q->at[2] / C + cx, zc, o, cap);
            /* the winding: 64^3 cells */
            int64_t known = 0, far = 0; int32_t last = 0;
            for (int64_t z = 0; z < S; z++) {
                double my, mx;
                mid(LO[0] + (double)(q->at[0] + cz * C + 2 * z + 1) * UM / 1e3, &my, &mx);
                for (int64_t y = 0; y < S; y++) for (int64_t x = 0; x < S; x++) {
                    const int64_t i = ((cz * S + z) * h[1] + cy * S + y) * h[2] + cx * S + x, j = (z * S + y) * S + x;
                    const double Z = LO[0] + (double)(q->at[0] + cz * C + 2 * z + 1) * UM / 1e3, Y = LO[1] + (double)(q->at[1] + cy * C + 2 * y + 1) * UM / 1e3, X = LO[2] + (double)(q->at[2] + cx * C + 2 * x + 1) * UM / 1e3;
                    if (!isfinite(T[i]) || !isfinite(ph[i]) || (!(m[i] & 1) && ends(Z, Y, X))) { kd[j] = 5, w[j] = last; continue; }
                    const double a = HAND * atan2(Y - my, X - mx) / (2 * PI), f = (double)ph[i] + a, t = f + round((double)T[i] - f);
                    kd[j] = m[i] & 96 ? 3 : (m[i] & 129) == 1 ? 1 : 2, w[j] = last = (int32_t)lrint(t * 256), known += kd[j] == 1, far += fabs(t - (double)T[i]) > .35;
                }
            }
            const int64_t L = (q->at[0] / C + cz), c = (q->at[1] / C + cy) * (N[2] / C) + q->at[2] / C + cx;
            int in = 0; for (int i = 0; i < M; i++) in |= kd[i] != 5;
            if (!in) continue;
            atomic_fetch_add(&KNOWN, known), atomic_fetch_add(&HIGH, 1), atomic_fetch_add(&FAR, far);
            memcpy(e, w, 4);
            for (int i = 0; i < M; i++) { int32_t d = i ? w[i] - (i % S ? w[i - 1] : i / S % S ? w[i - S] : w[i - S * S]) : 0; if (d != (int16_t)d) die("a step of over 128 turns between two cells in", q->lab); e[4 + i] = (uint8_t)d, e[4 + M + i] = (uint8_t)(d >> 8); }
            memcpy(e + 4 + 2 * M, kd, M);
            const size_t n = ZSTD_compressCCtx(zc, o, cap, e, 3 * M + 4, 6);
            char p[900]; snprintf(p, sizeof p, "%s/wind.d/part-%lld-%lld", OUT, (long long)L, (long long)c);
            FILE *f = fopen(p, "wb"); if (ZSTD_isError(n) || !f || fwrite(o, 1, n, f) != n || fclose(f)) die("cannot write", p);
            END[L][c] = (int64_t)n;
        }
        free(ct), free(m), free(T), free(ph);
    }
    ZSTD_freeCCtx(zc), free(o), free(v), free(e), free(kd), free(w);
    return nullptr;
}
static void boxread(box *b)
{
    char l[1200]; FILE *f = op(b->lab, "box.txt", "r"); int got = 0, cell = 2;
    while (fgets(l, sizeof l, f)) got += sscanf(l, "um %lf", &b->um) == 1, got += sscanf(l, "org %lf %lf %lf", b->org, b->org + 1, b->org + 2) == 3, got += sscanf(l, "grey %lf %lf", &b->air, &b->pap) == 2, sscanf(l, "cell %d", &cell);
    rewind(f);
    long long n[3]; while (fgets(l, sizeof l, f)) if (sscanf(l, "n %lld %lld %lld", n, n + 1, n + 2) == 3) got++, b->n[0] = n[0], b->n[1] = n[1], b->n[2] = n[2];
    fclose(f);
    if (got != 4 || cell != 2) die("um, org, n and grey are wanted, and cells of 2, in the box.txt of", b->lab);
    for (int d = 0; d < 3; d++) if (b->n[d] % C || b->n[d] <= 0) die("its sides are no multiples of 128:", b->lab);
}
static int grid(const char *roll, double um, int64_t side, double from, double high)
{
    scr s;
    if (scr_load(roll, &s)) die("not a roll:", roll);
    if (side % C || side <= 0) die("SIDE: a multiple of 128", nullptr);
    const double w = (double)side * um / 1e3, e = .1; double lo[3], hi[3]; int64_t n[3];
    for (int d = 0; d < 3; d++) lo[d] = s.h.lo[d] - e, hi[d] = s.h.hi[d] + e;
    if (from >= 0) lo[0] = s.h.lo[0] + from, hi[0] = fmin(hi[0], lo[0] + high - 1e-6);
    for (int d = 0; d < 3; d++) lo[d] = floor(lo[d] / (2 * um / 1e3)) * (2 * um / 1e3), n[d] = (int64_t)ceil((hi[d] - lo[d]) / w);
    uint8_t *hit = calloc((size_t)(n[0] * n[1] * n[2]), 1); if (!hit) die("no memory", nullptr);
    for (int64_t k = 0; k < scr_n(&s); k++) for (int c = 0; c < 8; c++) {   /* (a point and a mm round it) */
        int64_t i[3]; int in = 1; for (int d = 0; d < 3; d++) i[d] = (int64_t)floor(((double)s.x[3 * k + d] + (c >> d & 1 ? .5 : -.5) - lo[d]) / w), in &= i[d] >= 0 && i[d] < n[d];
        if (in) hit[(i[0] * n[1] + i[1]) * n[2] + i[2]] = 1;
    }
    for (int64_t z = 0; z < n[0]; z++) for (int64_t y = 0; y < n[1]; y++) for (int64_t x = 0; x < n[2]; x++) if (hit[(z * n[1] + y) * n[2] + x])
        printf("z%02lld-y%02lld-x%02lld %.6f,%.6f,%.6f %lld,%lld,%lld\n", (long long)z, (long long)y, (long long)x, lo[0] + (double)z * w, lo[1] + (double)y * w, lo[2] + (double)x * w, (long long)side, (long long)side, (long long)side);
    return 0;
}
int main(int argc, char **argv)
{
    const char *name = "made-roll"; int nt = 8; double from = -1, high = 1e9; const char *pos[4]; int np = 0;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--", 2)) { if (i + 1 >= argc) die("a value is wanted after", argv[i]); const char *k = argv[i], *v = argv[++i]; if (!strcmp(k, "--name")) name = v; else if (!strcmp(k, "--threads")) nt = atoi(v); else if (!strcmp(k, "--from")) from = atof(v); else if (!strcmp(k, "--high")) high = atof(v); else die("what is", k); }
        else if (np < 4) pos[np++] = argv[i]; else die("too many words:", argv[i]);
    }
    if (np == 4 && !strcmp(pos[0], "grid")) return grid(pos[1], atof(pos[2]), atoll(pos[3]), from, high);
    if (np != 3) die("ROLL.scr OUT LIST, or grid (see the head of src/rollvol.c)", nullptr);
    scr s;
    if (scr_load(pos[0], &s)) die("not a roll:", pos[0]);
    HAND = s.h.hand, OUT = pos[1], middle(&s), rims(&s), scr_free(&s);
    FILE *f = fopen(pos[2], "r"); char l[900];
    if (!f) die("cannot open", pos[2]);
    while (fgets(l, sizeof l, f)) { if (NB == MB) { MB = 2 * MB + 64, B = realloc(B, sizeof *B * (size_t)MB); if (!B) die("no memory", nullptr); } box *b = &B[NB]; *b = (box){}; const int k = sscanf(l, "%399s %399s", b->lab, b->pic); if (k < 1) continue; if (k < 2) strcpy(b->pic, b->lab); boxread(b), NB++; }
    fclose(f); if (!NB) die("no box in", pos[2]);
    UM = B[0].um;
    for (int d = 0; d < 3; d++) { LO[d] = 1e30; for (int b = 0; b < NB; b++) LO[d] = fmin(LO[d], B[b].org[d]); }
    for (int b = 0; b < NB; b++) for (int d = 0; d < 3; d++) {
        const double v = (B[b].org[d] - LO[d]) * 1e3 / UM; B[b].at[d] = llrint(v);
        if (B[b].um != UM || fabs(v - (double)B[b].at[d]) > .05 || B[b].at[d] % C) die("the boxes do not lie side by side on blocks of 128 voxels:", B[b].lab);
        if (B[b].at[d] + B[b].n[d] > N[d]) N[d] = B[b].at[d] + B[b].n[d];
    }
    char p[900]; mkdir(OUT, 0777), snprintf(p, sizeof p, "%s/ct", OUT), mkdir(p, 0777), snprintf(p, sizeof p, "%s/wind.d", OUT), mkdir(p, 0777);
    const int64_t nl = N[0] / C, nc = N[1] / C * (N[2] / C); END = xm(sizeof *END * (size_t)nl); for (int64_t i = 0; i < nl; i++) if (!(END[i] = calloc((size_t)nc, 8))) die("no memory", nullptr);
    pthread_t t[64]; nt = nt < 1 ? 1 : nt > 64 ? 64 : nt;
    for (int i = 0; i < nt; i++) pthread_create(&t[i], nullptr, work, nullptr);
    for (int i = 0; i < nt; i++) pthread_join(t[i], nullptr);
    for (int64_t i = 0; i < nl; i++) {   /* the parts of a layer into one file */
        snprintf(p, sizeof p, "wind.d/z%05lld", (long long)(i * S)); f = op(OUT, p, "wb");
        int64_t h[8] = {i * S, S, N[1] / 2, N[2] / 2, S, 256, 0, 0}, *e = xm(8 * (size_t)nc), a = 0; for (int64_t c = 0; c < nc; c++) e[c] = a += END[i][c];
        int bad = fwrite(h, 8, 8, f) != 8 || fwrite(e, 8, (size_t)nc, f) != (size_t)nc;
        for (int64_t c = 0; c < nc; c++) if (END[i][c]) { snprintf(p, sizeof p, "%s/wind.d/part-%lld-%lld", OUT, (long long)i, (long long)c); FILE *g = fopen(p, "rb"); uint8_t *b = xm((size_t)END[i][c]); bad |= !g || fread(b, 1, (size_t)END[i][c], g) != (size_t)END[i][c] || fwrite(b, 1, (size_t)END[i][c], f) != (size_t)END[i][c]; if (g) fclose(g); remove(p), free(b); }
        if (fclose(f) || bad) die("cannot write a layer in", OUT);
        free(e);
    }
    f = op(OUT, "ct/.zarray", "w"), fprintf(f, "{\"zarr_format\":2,\"shape\":[%lld,%lld,%lld],\"chunks\":[128,128,128],\"dtype\":\"|u1\",\"compressor\":{\"id\":\"zstd\",\"level\":3},\"fill_value\":0,\"order\":\"C\",\"filters\":null,\"dimension_separator\":\".\"}\n", (long long)N[0], (long long)N[1], (long long)N[2]), fclose(f);
    f = op(OUT, "line.txt", "w"); for (int i = 0; i < NMID; i++) { const double z = (MID0 + i - LO[0]) * 1e3 / UM; fprintf(f, "%.2f %.2f %.2f\n", z, (MID[i][0] - LO[1]) * 1e3 / UM, (MID[i][1] - LO[2]) * 1e3 / UM); } fclose(f);
    double g = 0; for (int b = 0; b < NB; b++) g += (B[b].air + B[b].pap) / 2 / NB;
    f = op(OUT, "list.txt", "w"), fprintf(f, "%s %s/ct %s/wind %s/line.txt %+d %.0f 1 -\n", name, OUT, OUT, OUT, (int)HAND, g), fclose(f);
    printf("%s: %lld x %lld x %lld voxels of %g um from %d boxes; %.1f million cells of papyrus with a turn in %lld chunks; W over .35 of a turn off the material's own count in %.4f of the cells\n", OUT, (long long)N[0], (long long)N[1], (long long)N[2], UM, NB, (double)KNOWN / 1e6, (long long)HIGH, (double)FAR / fmax((double)HIGH * M, 1));
    return 0;
}
