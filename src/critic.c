/* critic.c: a small 3D net that says of every place of a CT box whether it is real papyrus or one of our drawings (docs/critic.md).

     critic train LIST --out DIR --fold K [--view ct|shape|grain|gap|body|coarse] [--levels 3] [--half 0] [--um 9.6] [--patch 64] [--batch 32] [--steps 4000] [--width 16] [--lr 1e-3] [--wd .02] [--seed 1]
                  [--guard 1] [--plant WHAT,..] [--tests 24] [--threads 8] [--from NET] [--stop N, --seconds S: save all and end at step N or after S seconds; the same call again goes on]
     critic train LIST --ask seam ..                                                  another question, of our drawings alone: does a place lie at the seam between two sheets (1) or at the joint inside one (0)? LIST: KIND 1, BOXDIR with its labels (ph.f32)
     critic score LIST --net DIR/critic.net --out FILE [--fold K] [--tests 24]        the same places' answers by a net that is there; no --fold: every box of the list
     critic map BOX OUT --net DIR/critic.net [--draws 2] [--grey AIR,PAP]              OUT.f32: an answer (a logit, over 0: ours) every few voxels, then the share of papyrus at each; OUT.txt: how many, where, how far apart
     critic maps LIST DIR --net DIR/critic.net [--fold K]                              the same for every box of the fold
     critic view LIST OUT --n N [..]                                                  the first N windows as the net gets them, raw u8, for the eye
     critic depth LIST PIECES OUT.tsv --net DIR/critic.net [--fold K] [--solid .95] [--changes 5]   where in the sheet a drawn place gives itself away: the picture changed at one depth at a time (docs/critic.md)
     critic at LIST POINTS OUT.tsv --net DIR/critic.net                               the answer at given places. LIST: KIND FOLD SCAN BOXDIR; POINTS: BOXDIR Z Y X (voxels) and anything more; OUT: its lines with the answer and the share of papyrus behind them. --grey box: air and papyrus from the boxes' `grey` lines; --greys FILE: from a line a scan, SCAN AIR PAPYRUS (every command)
     critic levels LIST OUT.tsv                                                       the real scans' two levels, SCAN AIR PAPYRUS: for --greys, where ours have the look of a scan that is not among the real boxes
     critic selftest                                                                  its own checks, no files

   LIST: a line a box, by tabs: KIND FOLD SCAN BOXDIR. KIND 0: real, 1: ours. Trained on the lines whose fold is not K, tested on those whose fold is: tools/critic.py deals the folds, whole scrolls and whole rolls.

   What a place's answer hangs on is a cube of `reach` voxels round it and nothing else: no layer takes a figure over a tile, and only places whose whole cube lies in the box and off masked ground count.
   A place counts from --least .1 on, that share of its cube being papyrus: emptier ones say nothing of papyrus.
   Guards, the same for both kinds: every box is cut at a random place, turned and mirrored, read at a random size round --um (trilinear), brought to air 0 and papyrus 1 by its scan's two levels (ours by those of the real scan whose look they have), and then its grey is
   stretched, shifted and bent, blurred and given noise at random. Places are weighed so that at every share of papyrus in the cube both kinds count alike.
   Views: ct: the picture. shape: where papyrus is and where not, cut hard from the picture smoothed by 1.5 voxels. grain: the picture less its smoothed self, only where the whole cube is papyrus.
   gap: whole sheets (all that a cube of 5 voxels of 9.6 um fits into, and one voxel more) painted over with one grey, so that only the gaps are seen, with what hangs in them. coarse: what the painter is given, its R (docs/painter.md) at s 1.5, k 3, noise .05. body: just those painted places, to compare gap with.
   --plant, to test the guards: marks put on kind 1: grey (another gain and offset), noise (4 greys), blur (half a voxel), codec (steps between cubes of 16^3), vcQ (coded by volcomp at step Q and decoded, as the server's copies are), share (windows with much papyrus, kind 0's with little).
             And two that must be found, to show that a critic can learn from this many boxes: holesN (N small dark holes a cubic mm), smearN (the mean of N voxels, odd, along x). With --ask seam: lineN, a line at every seam, N hundredths of papyrus less air darker. */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "nt.h"
#include "../third_party/volcomp/volcomp.h"   /* nwc's */

#define PI 3.14159265358979323846
enum { V_CT, V_SHAPE, V_GRAIN, V_GAP, V_BODY, V_COARSE, NVIEW, NBIN = 23, REC = 8 };
static const char *const VIEWS[NVIEW] = {"ct", "shape", "grain", "gap", "body", "coarse"};
[[noreturn]] static void die(const char *a, const char *b) { fprintf(stderr, "critic: %s%s%s\n", a, b ? ": " : "", b ? b : ""); exit(1); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("no memory", nullptr); return p; }

static int AC; static char **AV;
static const char *opt(const char *k, const char *d) { for (int i = 1; i + 1 < AC; i++) if (!strcmp(AV[i], k)) return AV[i + 1]; return d; }
static double optd(const char *k, double d) { const char *s = opt(k, nullptr); return s ? atof(s) : d; }

static int NTH = 8;
typedef struct { void (*fn)(void *, int64_t); void *c; int64_t n; _Atomic int64_t at; } job;
static void *pwork(void *a) { job *j = a; for (int64_t i; (i = j->at++) < j->n;) j->fn(j->c, i); return nullptr; }
static void pfor(int64_t n, void (*fn)(void *, int64_t), void *c)
{
    job j = {fn, c, n, 0};
    pthread_t t[64];
    const int k = (int)(n < NTH ? n : NTH);
    for (int i = 1; i < k; i++) pthread_create(&t[i], nullptr, pwork, &j);
    pwork(&j);
    for (int i = 1; i < k; i++) pthread_join(t[i], nullptr);
}

/* ---- random numbers ---- */
static inline uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu; return x ^ x >> 31; }
typedef struct { uint64_t s; } rng;
static inline uint64_t ri(rng *r) { r->s += 0x9e3779b97f4a7c15u; return mix(r->s); }
static double ru(rng *r) { return (double)(ri(r) >> 11) * 0x1p-53; }
static float QT[4097];   /* the normal's quantiles */
static void qt_init(void)
{
    double x = -4;
    for (int i = 0; i <= 4096; i++) {
        const double p = (i + .5) / 4097;
        for (int k = 0; k < 30; k++) { const double e = .5 * erfc(-x / sqrt(2)) - p, d = exp(-.5 * x * x) / sqrt(2 * PI); double s = e / d; s = s > .5 ? .5 : s < -.5 ? -.5 : s; x -= s; if (fabs(s) < 1e-12) break; }
        QT[i] = (float)x;
    }
}
static inline float qg(uint64_t b) { const int i = (int)(b & 4095); return QT[i] + (QT[i + 1] - QT[i]) * (float)(b >> 12 & 511) * (1.f / 512); }
static double rg(rng *r) { return qg(ri(r)); }

/* ---- cubes of side Q: smoothing, least and greatest of a neighbourhood, sums ---- */
/* o = k[0] c + the sum over d = 1 .. r of k[d] (lo[d] + hi[d]), n long */
static void taps(float *restrict o, const float *c, const float *const *lo, const float *const *hi, const float *k, int r, int64_t n)
{
    for (int64_t b = 0; b < n; b += 1024) {   /* in pieces that stay in the nearest cache */
        const int64_t e = b + 1024 < n ? b + 1024 : n;
        int d = 1;
        if (r & 1) { const float *p = lo[1], *q = hi[1]; const float k0 = k[0], k1 = k[1]; for (int64_t i = b; i < e; i++) o[i] = k0 * c[i] + k1 * (p[i] + q[i]); d = 2; }
        else { const float k0 = k[0]; for (int64_t i = b; i < e; i++) o[i] = k0 * c[i]; }
        for (; d < r; d += 2) { const float *p = lo[d], *q = hi[d], *u = lo[d + 1], *v = hi[d + 1]; const float g = k[d], h = k[d + 1]; for (int64_t i = b; i < e; i++) o[i] += g * (p[i] + q[i]) + h * (u[i] + v[i]); }
    }
}
static void smooth(float *a, float *t, int Q, double s)   /* a becomes a smoothed by s voxels, edges repeated; t: as much room. Plane by plane, all three ways at once: a plane is written back when no later one asks for it, so the cube passes through memory once */
{
    if (s < .05) return;
    float k[32];
    const int r = (int)ceil(3 * s);
    double w = 1;
    if (r > 31) die("smoothing too wide", nullptr);
    if (Q < r + 3) die("smoothing too wide for the cube", nullptr);
    for (int i = 1; i <= r; i++) w += 2 * exp(-.5 * i * i / (s * s));
    for (int i = 0; i <= r; i++) k[i] = (float)(exp(-.5 * i * i / (s * s)) / w);
    const int64_t P = (int64_t)Q * Q;
    float *u = t, *v = t + P, *ring = t + 2 * P, row[512 + 64];
    const float *lo[32], *hi[32];
    for (int z = 0; z < Q; z++) {
        for (int d = 1; d <= r; d++) lo[d] = a + (z - d < 0 ? 0 : z - d) * P, hi[d] = a + (z + d >= Q ? Q - 1 : z + d) * P;
        taps(u, a + z * P, lo, hi, k, r, P);
        for (int y = 0; y < Q; y++) {
            for (int d = 1; d <= r; d++) lo[d] = u + (y - d < 0 ? 0 : y - d) * Q, hi[d] = u + (y + d >= Q ? Q - 1 : y + d) * Q;
            taps(v, u + y * Q, lo, hi, k, r, Q);
            for (int x = 0; x < r; x++) row[x] = v[0], row[r + Q + x] = v[Q - 1];
            memcpy(row + r, v, (size_t)Q * 4);
            for (int d = 1; d <= r; d++) lo[d] = row + r - d, hi[d] = row + r + d;
            taps(ring + (z % (r + 1)) * P + y * Q, row + r, lo, hi, k, r, Q);
        }
        if (z >= r) memcpy(a + (z - r) * P, ring + ((z - r) % (r + 1)) * P, (size_t)P * 4);
    }
    for (int z = Q - r < 0 ? 0 : Q - r; z < Q; z++) memcpy(a + z * P, ring + (z % (r + 1)) * P, (size_t)P * 4);
}
typedef struct { int Q; int32_t *s; } sums;   /* s: (Q + 1)^3, sums of all before */
static void sums_of(sums *S, const uint8_t *a)
{
    const int Q = S->Q, R = Q + 1;
    const int64_t P = (int64_t)R * R;
    memset(S->s, 0, (size_t)P * 4);
    for (int z = 0; z < Q; z++) {
        int32_t *o = S->s + (z + 1) * P, *b = o - P;
        memset(o, 0, (size_t)R * 4);
        for (int y = 0; y < Q; y++) {
            int32_t l = 0;
            const uint8_t *f = a + ((int64_t)z * Q + y) * Q;
            int32_t *e = o + (y + 1) * R;
            const int32_t *u = o + y * R, *bb = b + (y + 1) * R, *bu = b + y * R;
            e[0] = 0;
            for (int x = 0; x < Q; x++) l += f[x], e[x + 1] = l + u[x + 1] + bb[x + 1] - bu[x + 1];
        }
    }
}
static int32_t sum_in(const sums *S, const int lo[3], int k)   /* over the cube of side k from lo */
{
    const int64_t R = S->Q + 1, P = R * R;
    int32_t t = 0;
    for (int c = 0; c < 8; c++) { const int32_t v = S->s[(lo[0] + (c & 4 ? k : 0)) * P + (lo[1] + (c & 2 ? k : 0)) * R + lo[2] + (c & 1 ? k : 0)]; t += (__builtin_popcount((unsigned)c) & 1) ? v : -v; }
    return t;
}
static void reach8(uint8_t *a, sums *S, int r, int most)   /* of 0 and 1: each voxel the least (most: the greatest) of the cube of 2 r + 1 round it, cut at the edges */
{
    const int Q = S->Q;
    const int64_t R = Q + 1, P = R * R;
    sums_of(S, a);
    for (int z = 0; z < Q; z++) for (int y = 0; y < Q; y++) {
        const int z0 = z < r ? 0 : z - r, z1 = z + r + 1 > Q ? Q : z + r + 1, y0 = y < r ? 0 : y - r, y1 = y + r + 1 > Q ? Q : y + r + 1;
        const int32_t *p = S->s + z1 * P + y1 * R, *q = S->s + z1 * P + y0 * R, *u = S->s + z0 * P + y1 * R, *v = S->s + z0 * P + y0 * R;
        uint8_t *o = a + ((int64_t)z * Q + y) * Q;
        for (int x = 0; x < Q; x++) {
            const int x0 = x < r ? 0 : x - r, x1 = x + r + 1 > Q ? Q : x + r + 1;
            const int32_t n = p[x1] - p[x0] - q[x1] + q[x0] - u[x1] + u[x0] + v[x1] - v[x0];
            o[x] = most ? n > 0 : n == (z1 - z0) * (y1 - y0) * (x1 - x0);
        }
    }
}

/* how deep in the sheet a place lies, 0 .. 1 of a turn, 0 the sheet's middle and .5 the seam: cos and sin of the labels' cells (2 voxels wide) round it, by distance; NAN where one of them has no turn */
static float depth_at(const float *ph, const int64_t n[3], const double at[3])
{
    double co = 0, si = 0;
    int64_t e[3]; double t[3];
    for (int d = 0; d < 3; d++) { const double q = (at[d] - .5) / 2, m = (double)n[d] - 1.001; t[d] = q < 0 ? 0 : q > m ? m : q, e[d] = (int64_t)t[d], t[d] -= (double)e[d]; }
    for (int k = 0; k < 8; k++) {
        const int a = k >> 2, b = k >> 1 & 1, c = k & 1;
        const float p = ph[((e[0] + a) * n[1] + e[1] + b) * n[2] + e[2] + c];
        if (!isfinite(p)) return NAN;
        const double g = (a ? t[0] : 1 - t[0]) * (b ? t[1] : 1 - t[1]) * (c ? t[2] : 1 - t[2]), f = 2 * PI * (double)(p - floorf(p));
        co += g * cos(f), si += g * sin(f);
    }
    if (co * co + si * si < .04) return NAN;
    const double f = atan2(si, co) / (2 * PI);
    return (float)(f < 0 ? f + 1 : f);
}

/* ---- boxes ---- */
typedef struct { char path[512], scan[96]; int kind, fold, sc; int64_t n[3], m[3]; double um; uint8_t *u, *z; float air, pap, *ph; } boxt;   /* z: a cell of 4^3 is masked, or beside one that is */
static struct { boxt *b; int n; } DB;
static struct { char nm[96]; int kind, fold, n, *b; int64_t h[256]; float air, pap; } SC[512];   /* a scan (or our boxes in its look): its boxes, its levels */
static int NSC;
static struct { int B, P, L, H, J, M, thick, view, half, guard, W, ask; double um, sm, least; uint64_t seed; char plant[64]; } TR = {.B = 32, .P = 64, .L = 3, .guard = 1, .W = 16, .um = 9.6, .seed = 1};
static int planted(const char *w) { return strstr(TR.plant, w) != nullptr; }
static float BW[2][NBIN];   /* what a place counts, by kind and share of papyrus */
static void geometry(void)   /* reach H to every side, J voxels from answer to answer */
{
    int r = 3, j = 1;
    r += 4;
    if (TR.L == 1) r += 4;
    for (int l = 1; l < TR.L; l++) r += 2 * j, j *= 2, r += 4 * j;
    if (TR.L > 1) r += 2 * j;
    TR.H = (r - 1) / 2, TR.J = j, TR.sm = 1.5 * 9.6 / TR.um, TR.sm = TR.sm > 1.5 ? 1.5 : TR.sm, TR.M = (int)ceil(3 * TR.sm) + 4;
    TR.thick = (int)lrint(2 * 9.6 / TR.um), TR.thick = TR.thick < 1 ? 1 : TR.thick;   /* whole sheets: 5 voxels of 9.6 um and thicker */
    if ((TR.view == V_GAP || TR.view == V_BODY) && TR.M < 5 * TR.thick / 2 + 1) TR.M = 5 * TR.thick / 2 + 1;
    if (TR.P % j || TR.P < 2 * TR.H + 1) die("--patch: a multiple of the net's step, and wider than its reach", nullptr);
    if (TR.P + 2 * TR.M > 512) die("--patch too large", nullptr);
}
static int cells_lo(void) { return (TR.H + TR.J - 1) / TR.J; }
static int cells_n(void) { return (TR.P - 1 - TR.H) / TR.J - cells_lo() + 1; }
static void box_load(void *c, int64_t i)
{
    (void)c;
    boxt *b = &DB.b[i];
    char p[600], l[256];
    snprintf(p, sizeof p, "%s/box.txt", b->path);
    FILE *f = fopen(p, "r");
    if (!f) die("no box", p);
    b->n[0] = 0;
    while (fgets(l, sizeof l, f)) { long long x, y, z; if (sscanf(l, "n %lld %lld %lld", &x, &y, &z) == 3) b->n[0] = x, b->n[1] = y, b->n[2] = z; sscanf(l, "um %lf", &b->um), sscanf(l, "grey %f %f", &b->air, &b->pap); if (strstr(l, "PHerc0332")) die("PHerc0332 is the test scroll", p); }
    fclose(f);
    if (b->n[0] < 1 || b->um <= 0) die("box.txt lacks n or um", p);
    if (TR.ask) {   /* its labels, a cell 2 voxels wide; its air and papyrus as the renderer had them: a solid piece has no air to tell them from */
        const size_t K = (size_t)(b->n[0] / 2 * (b->n[1] / 2) * (b->n[2] / 2));
        if (!b->kind || TR.half || !(b->pap > b->air)) die("--ask seam: drawn boxes with a line `grey AIR PAPYRUS`, no --half", b->path);
        snprintf(p, sizeof p, "%s/ph.f32", b->path), f = fopen(p, "rb"), b->ph = xm(4 * K);
        if (!f || fread(b->ph, 4, K, f) != K) die("cannot read, or too short", p);
        fclose(f);
    }
    size_t N = (size_t)(b->n[0] * b->n[1] * b->n[2]);
    snprintf(p, sizeof p, "%s/ct.u8", b->path);
    f = fopen(p, "rb");
    b->u = xm(N);
    if (!f || fread(b->u, 1, N, f) != N) die("cannot read, or too short", p);
    fclose(f);
    if (b->kind && TR.plant[0]) {   /* a mark, before anything else is done */
        rng r = {mix(77 + (uint64_t)i)};
        if (planted("blur")) {
            const int64_t X = b->n[2], P = b->n[1] * X;
            uint8_t *o = xm(N);
            for (size_t j = 0; j < N; j++) {
                const int64_t z = (int64_t)j / P, y = (int64_t)j / X % b->n[1], x = (int64_t)j % X;
                if (!z || !y || !x || z == b->n[0] - 1 || y == b->n[1] - 1 || x == X - 1 || !b->u[j]) { o[j] = b->u[j]; continue; }
                const uint8_t *u = b->u + j;
                o[j] = (uint8_t)((6 * u[0] + u[1] + u[-1] + u[X] + u[-X] + u[P] + u[-P] + 6) / 12);
            }
            free(b->u), b->u = o;
        }
        const char *vc = strstr(TR.plant, "vc");
        if (vc) {   /* coded and decoded as the server's copies are, in chunks of 128^3 */
            const float q = (float)atof(vc + 2);
            if (b->n[0] % 128 || b->n[1] % 128 || b->n[2] % 128 || !(q >= 1)) die("--plant vcQ: Q 1 and more, boxes of whole chunks of 128^3", b->path);
            uint8_t *v = xm(128 * 128 * 128), *o = xm(VOLCOMP_ENCODE_BOUND);
            for (int64_t z = 0; z < b->n[0]; z += 128) for (int64_t y = 0; y < b->n[1]; y += 128) for (int64_t x = 0; x < b->n[2]; x += 128) {
                size_t k = 0;
                for (int e = 0; e < 128 * 128; e++) memcpy(v + e * 128, b->u + ((z + e / 128) * b->n[1] + y + e % 128) * b->n[2] + x, 128);
                if (volcomp_encode(v, q, o, VOLCOMP_ENCODE_BOUND, &k) != VOLCOMP_OK || volcomp_decode(o, k, v, 128 * 128 * 128) != VOLCOMP_OK) die("volcomp", b->path);
                for (int e = 0; e < 128 * 128; e++) memcpy(b->u + ((z + e / 128) * b->n[1] + y + e % 128) * b->n[2] + x, v + e * 128, 128);
            }
            free(v), free(o);
        }
        const char *li = strstr(TR.plant, "line");
        if (li && b->ph) {   /* asked for seams: a line at every seam, darker by so many hundredths of papyrus less air, .14 of a turn wide */
            const int64_t X = b->n[2], P = b->n[1] * X, c[3] = {b->n[0] / 2, b->n[1] / 2, X / 2};
            const float by = (float)atof(li + 4) / 100 * (b->pap - b->air);
            for (size_t j = 0; j < N; j++) if (b->u[j] && fabsf(depth_at(b->ph, c, (double[]){(double)((int64_t)j / P), (double)((int64_t)j / X % b->n[1]), (double)((int64_t)j % X)}) - .5f) < .07f) { const float v = b->u[j] - by; b->u[j] = (uint8_t)(v < 1 ? 1 : v + .5f); }
        }
        const char *ho = strstr(TR.plant, "holes");
        if (ho) {   /* a change of shape, which no guard may hide: small dark holes, two thirds of the way down to 45, 14 um the sd of each */
            const double vx = 9.6 / b->um * 1.5; const int k = (int)ceil(3 * vx);
            const int64_t X = b->n[2], P = b->n[1] * X, n = (int64_t)(atof(ho + 5) * (double)N * pow(b->um / 1e3, 3));
            if (n < 1) die("--plant holesN: N a cubic mm", nullptr);
            for (int64_t h = 0; h < n; h++) {
                const int64_t c[3] = {(int64_t)(ru(&r) * (double)b->n[0]), (int64_t)(ru(&r) * (double)b->n[1]), (int64_t)(ru(&r) * (double)b->n[2])};
                for (int64_t z = c[0] - k; z <= c[0] + k; z++) for (int64_t y = c[1] - k; y <= c[1] + k; y++) for (int64_t x = c[2] - k; x <= c[2] + k; x++) {
                    if (z < 0 || y < 0 || x < 0 || z >= b->n[0] || y >= b->n[1] || x >= X) continue;
                    uint8_t *u = b->u + z * P + y * X + x;
                    const double d = (double)((z - c[0]) * (z - c[0]) + (y - c[1]) * (y - c[1]) + (x - c[2]) * (x - c[2]));
                    if (*u > 45) *u = (uint8_t)(*u - (*u - 45) * .67 * exp(-d / (2 * vx * vx)) + .5);
                }
            }
        }
        const char *sm = strstr(TR.plant, "smear");
        if (sm) {   /* another change of shape: lines that run further one way, the mean of N voxels along x */
            const int k = atoi(sm + 5) / 2;
            uint8_t *row = xm((size_t)b->n[2]);
            for (size_t j = 0; j < N; j += (size_t)b->n[2]) {
                memcpy(row, b->u + j, (size_t)b->n[2]);
                for (int64_t x = k; x < b->n[2] - k; x++) { int t = 0, z = 0; for (int64_t e = x - k; e <= x + k; e++) t += row[e], z |= !row[e]; if (!z) b->u[j + (size_t)x] = (uint8_t)((2 * t + 2 * k + 1) / (2 * (2 * k + 1))); }
            }
            free(row);
        }
        float cu[4096];
        for (int j = 0; j < 4096; j++) cu[j] = (float)(1.5 * rg(&r));
        for (size_t j = 0; j < N; j++) {
            if (!b->u[j]) continue;
            float v = b->u[j];
            if (planted("grey")) v = .8f * v + 22;
            if (planted("noise")) v += 4 * qg(ri(&r));
            if (planted("codec")) { const int64_t z = (int64_t)j / (b->n[1] * b->n[2]), y = (int64_t)j / b->n[2] % b->n[1], x = (int64_t)j % b->n[2]; v += cu[mix((uint64_t)(((z >> 4) * 1000 + (y >> 4)) * 1000 + (x >> 4))) & 4095] + .5f; }
            b->u[j] = (uint8_t)(v < 1 ? 1 : v > 255 ? 255 : v + .5f);
        }
    }
    for (int h = 0; h < TR.half; h++) {   /* 2^3 voxels made one; masked where one of them is part of a masked cell is found below, on zeros */
        const int64_t m[3] = {b->n[0] / 2, b->n[1] / 2, b->n[2] / 2}, X = b->n[2], P = b->n[1] * X;
        uint8_t *o = xm((size_t)(m[0] * m[1] * m[2]));
        for (int64_t z = 0, j = 0; z < m[0]; z++) for (int64_t y = 0; y < m[1]; y++) for (int64_t x = 0; x < m[2]; x++, j++) {
            const uint8_t *u = b->u + 2 * z * P + 2 * y * X + 2 * x;
            o[j] = (uint8_t)((u[0] + u[1] + u[X] + u[X + 1] + u[P] + u[P + 1] + u[P + X] + u[P + X + 1] + 4) >> 3);
        }
        free(b->u), b->u = o, b->um *= 2, memcpy(b->n, m, sizeof m);
    }
    /* masked ground is 0 over whole cells; a dark voxel here and there is not */
    for (int d = 0; d < 3; d++) b->m[d] = (b->n[d] + 3) / 4;
    const size_t K = (size_t)(b->m[0] * b->m[1] * b->m[2]);
    uint8_t *q = xm(K);
    memset(q, 1, K);
    for (int64_t z = 0, j = 0; z < b->n[0]; z++) for (int64_t y = 0; y < b->n[1]; y++) for (int64_t x = 0; x < b->n[2]; x++, j++) if (b->u[j]) q[((z >> 2) * b->m[1] + (y >> 2)) * b->m[2] + (x >> 2)] = 0;
    b->z = xm(K), memset(b->z, 0, K);
    for (int64_t z = 0, j = 0; z < b->m[0]; z++) for (int64_t y = 0; y < b->m[1]; y++) for (int64_t x = 0; x < b->m[2]; x++, j++) if (q[j])
        for (int64_t e = z > 0 ? z - 1 : 0; e <= z + 1 && e < b->m[0]; e++) for (int64_t g = y > 0 ? y - 1 : 0; g <= y + 1 && g < b->m[1]; g++) for (int64_t h = x > 0 ? x - 1 : 0; h <= x + 1 && h < b->m[2]; h++) b->z[(e * b->m[1] + g) * b->m[2] + h] = 1;
    free(q);
}
/* the greys of air and papyrus of a scan, from all its boxes together: Otsu's cut of the smoothed picture, the middles above and below it */
static void hist(void *c, int64_t i)
{
    int64_t (*H)[256] = c;
    const boxt *b = &DB.b[i];
    enum { Q = 56 };
    float *a = xm(sizeof(float) * Q * Q * Q), *t = xm(sizeof(float) * Q * Q * Q);
    rng r = {mix(1234 + (uint64_t)i)};
    for (int k = 0; k < 16; k++) {
        int64_t o[3];
        for (int d = 0; d < 3; d++) o[d] = (int64_t)(ru(&r) * (double)(b->n[d] - Q + 1));
        for (int z = 0, j = 0; z < Q; z++) for (int y = 0; y < Q; y++) for (int x = 0; x < Q; x++, j++) a[j] = b->u[((z + o[0]) * b->n[1] + y + o[1]) * b->n[2] + x + o[2]];
        smooth(a, t, Q, 1.5 * 9.6 / b->um > 1.5 ? 1.5 : 1.5 * 9.6 / b->um);
        for (int z = 6; z < Q - 6; z++) for (int y = 6; y < Q - 6; y++) for (int x = 6; x < Q - 6; x++) {
            const int64_t e[3] = {z + o[0], y + o[1], x + o[2]};
            if (!b->z[((e[0] >> 2) * b->m[1] + (e[1] >> 2)) * b->m[2] + (e[2] >> 2)]) H[i][(int)(a[(z * Q + y) * Q + x] + .5f)]++;
        }
    }
    free(a), free(t);
}
static void levels(const int64_t h[256], float *air, float *pap)
{
    double w = 0, m = 0, W = 0, M = 0, best = -1;
    int t = 128;
    for (int i = 0; i < 256; i++) W += (double)h[i], M += (double)h[i] * i;
    if (W < 1) { *air = 60, *pap = 130; return; }
    for (int i = 0; i < 256; i++) {
        w += (double)h[i], m += (double)h[i] * i;
        if (w <= 0 || w >= W) continue;
        const double d = M / W * w - m, v = d * d / (w * (W - w));
        if (v > best) best = v, t = i;
    }
    double lo = 0, hi = 0, c = 0;
    for (int i = 0; i < 256; i++) if (i <= t) lo += (double)h[i]; else hi += (double)h[i];
    *air = 0, *pap = 255;
    for (int i = 0; i <= t; i++) if ((c += (double)h[i]) * 2 >= lo) { *air = (float)i; break; }
    c = 0;
    for (int i = t + 1; i < 256; i++) if ((c += (double)h[i]) * 2 >= hi) { *pap = (float)i; break; }
    if (*pap < *air + 8) *pap = *air + 8;
}
static void list_load(const char *path, int fold)   /* every box of the list; scans numbered by kind and name */
{
    FILE *f = fopen(path, "r");
    char l[1024], sc[96], p[512];
    int k, d;
    if (!f) die("no list", path);
    while (fgets(l, sizeof l, f)) {
        if (l[0] == '#' || l[0] == '\n') continue;
        if (sscanf(l, "%d %d %95s %511s", &k, &d, sc, p) != 4 || k < 0 || k > 1) die("a line of the list is not KIND FOLD SCAN BOXDIR", l);
        (void)fold;
        DB.b = realloc(DB.b, (size_t)(DB.n + 1) * sizeof *DB.b);
        boxt *b = &DB.b[DB.n];
        *b = (boxt){.kind = k, .fold = d};
        strcpy(b->path, p), strcpy(b->scan, sc);
        int s = 0;
        while (s < NSC && (SC[s].kind != k || strcmp(SC[s].nm, sc))) s++;
        if (s == NSC) { if (NSC == 512) die("too many scans", nullptr); strcpy(SC[s].nm, sc), SC[s].kind = k, SC[s].fold = d, NSC++; }
        if (SC[s].fold != d) die("a scan's boxes lie in two folds", sc);
        SC[s].b = realloc(SC[s].b, (size_t)(SC[s].n + 1) * sizeof(int)), SC[s].b[SC[s].n++] = DB.n, b->sc = s, DB.n++;
    }
    fclose(f);
    if (!DB.n) die("an empty list", path);
    const double t = now();
    pfor(DB.n, box_load, nullptr);
    int64_t (*H)[256] = calloc((size_t)DB.n, sizeof *H);
    pfor(DB.n, hist, H);
    for (int i = 0; i < DB.n; i++) for (int j = 0; j < 256; j++) SC[DB.b[i].sc].h[j] += H[i][j];
    const bool own = TR.ask || !strcmp(opt("--grey", ""), "box");   /* as the boxes' `grey` lines say: a solid piece has no air to find them by */
    for (int s = 0; s < NSC; s++) if (own && !(DB.b[SC[s].b[0]].pap > DB.b[SC[s].b[0]].air)) die("no line `grey AIR PAPYRUS` in box.txt", DB.b[SC[s].b[0]].path); else if (own) SC[s].air = DB.b[SC[s].b[0]].air, SC[s].pap = DB.b[SC[s].b[0]].pap; else levels(SC[s].h, &SC[s].air, &SC[s].pap);
    const char *gf = opt("--greys", nullptr);
    if (gf) {   /* a line a scan: SCAN AIR PAPYRUS */
        char l[256], nm[96]; float a, p;
        bool has[512] = {0};
        FILE *g = fopen(gf, "r");
        if (!g) die("no file", gf);
        while (fgets(l, sizeof l, g)) if (sscanf(l, "%95s %f %f", nm, &a, &p) == 3 && p > a) for (int s = 0; s < NSC; s++) if (!strcmp(SC[s].nm, nm)) SC[s].air = a, SC[s].pap = p, has[s] = true;
        fclose(g);
        for (int s = 0; s < NSC; s++) if (SC[s].kind && !has[s]) {   /* not in it: as the real scan of that name; (a real scan: its own levels) */
            for (int q = 0; q < NSC; q++) if (!SC[q].kind && !strcmp(SC[s].nm, SC[q].nm)) SC[s].air = SC[q].air, SC[s].pap = SC[q].pap, has[s] = true;
            if (!has[s]) die("--greys: a look of ours that is neither in it nor among the real scans", SC[s].nm);
        }
    }
    /* ours in a scan's look is read by that scan's own two levels: found in our boxes they hang on how solid those are, and the contrast would tell the kinds apart */
    for (int s = 0; s < NSC; s++) for (int q = 0; q < NSC; q++) if (!own && !gf && SC[s].kind && !SC[q].kind && !strcmp(SC[s].nm, SC[q].nm)) SC[s].air = SC[q].air, SC[s].pap = SC[q].pap;
    for (int i = 0; i < DB.n; i++) DB.b[i].air = SC[DB.b[i].sc].air, DB.b[i].pap = SC[DB.b[i].sc].pap;
    if (!TR.guard) for (int i = 0; i < DB.n; i++) DB.b[i].air = 60, DB.b[i].pap = 130;
    free(H);
    printf("%d boxes of %d scans loaded in %.0f s\n", DB.n, NSC, now() - t);
}

/* ---- a window as the net gets it ---- */
typedef struct room { float *a, *s, *t, *n, *x2, *x, *ok, *sh; uint8_t *p, *q, *bad; sums S, B; struct room *next; } room;
static room *ROOMS;
static pthread_mutex_t RMU = PTHREAD_MUTEX_INITIALIZER;
static room *room_take(void)   /* room for one window at work: threads come and go every step, these are handed on */
{
    pthread_mutex_lock(&RMU);
    room *r = ROOMS;
    if (r) ROOMS = r->next;
    pthread_mutex_unlock(&RMU);
    if (r) return r;
    const size_t Q = (size_t)(TR.P + 2 * TR.M), N = Q * Q * Q, P = (size_t)TR.P, C = (size_t)cells_n(), C3 = C * C * C;
    r = xm(sizeof *r);
    *r = (room){xm(4 * N), xm(4 * N), xm(4 * N), xm(4 * N), xm(4 * N), xm(4 * P * P * P), xm(4 * C3), xm(4 * C3), xm(N), xm(N), xm(N), {(int)Q, xm(4 * (Q + 1) * (Q + 1) * (Q + 1))}, {(int)Q, xm(4 * (Q + 1) * (Q + 1) * (Q + 1))}, nullptr};
    return r;
}
static void room_give(room *r) { pthread_mutex_lock(&RMU), r->next = ROOMS, ROOMS = r, pthread_mutex_unlock(&RMU); }
typedef struct { double o[3], st[3]; int ax[3]; } place;   /* window axis a runs along the box's axis ax[a]: o[a] + i st[a], i in the net's voxels */
/* x: P^3 for the net. For each of the C^3 answers: ok (1: it counts), the share of papyrus in its cube. aug 0: as it lies, size 1, noise at its middle strength; 1: all of it at random */
static void window(room *R, const boxt *b, rng *r, int aug, const double *at, float *x, float *ok, float *share, place *pl)
{
    const int P = TR.P, M = TR.M, Q = P + 2 * M, H = TR.H;
    const int64_t N = (int64_t)Q * Q * Q, bs[3] = {b->n[1] * b->n[2], b->n[2], 1};
    const double st = TR.um / b->um * (aug ? exp(.1 * (2 * ru(r) - 1)) : 1);
    const int sw = aug && ru(r) < .5;
    pl->ax[0] = 0, pl->ax[1] = sw ? 2 : 1, pl->ax[2] = sw ? 1 : 2;
    int32_t *ix[3]; float *fx[3];
    for (int a = 0; a < 3; a++) {
        const int d = pl->ax[a];
        const double e = (double)(P - 1) * st, sp = (double)(b->n[d] - 1) - e;
        const double o = at ? at[d] : sp > 0 ? ru(r) * sp : sp / 2;
        const int fl = aug && ru(r) < .5;
        pl->o[a] = fl ? o + e : o, pl->st[a] = fl ? -st : st;
        ix[a] = xm((size_t)Q * 4), fx[a] = xm((size_t)Q * 4);
        for (int i = 0; i < Q; i++) {
            double p = pl->o[a] + (double)(i - M) * pl->st[a];
            if (p < 0 || p > (double)(b->n[d] - 1)) ix[a][i] = -1, p = p < 0 ? 0 : (double)(b->n[d] - 1); else ix[a][i] = 0;
            const int64_t q = (int64_t)p > b->n[d] - 2 ? b->n[d] - 2 : (int64_t)p;
            fx[a][i] = (float)(p - (double)q), ix[a][i] = ix[a][i] < 0 ? -1 - (int32_t)q : (int32_t)q;
        }
    }
#define IX(a, i) (ix[a][i] < 0 ? -1 - ix[a][i] : ix[a][i])
    const float k = 1 / (b->pap - b->air), air = b->air;
    const int A = sw ? 2 : 1, B = sw ? 1 : 2;   /* the window's axes that run along the box's y and x: read by the box's rows, whichever way the window lies, and turn the plane afterwards */
    int x0 = INT32_MAX, x1 = 0, nbad = 0;
    for (int i = 0; i < Q; i++) { const int q = IX(B, i); x0 = q < x0 ? q : x0, x1 = q > x1 ? q : x1; }
    float *line = R->x2, *pf = R->x2 + (x1 - x0 + 2);
    uint8_t *pb = R->q;
    if ((int64_t)(x1 - x0 + 2) + (int64_t)Q * Q > N) die("a window too wide to read", nullptr);
    for (int z = 0; z < Q; z++) {
        const float fz = fx[0][z];
        float *oz = R->a + (int64_t)z * Q * Q, *op = sw ? pf : oz;
        uint8_t *mz = R->bad + (int64_t)z * Q * Q, *mp = sw ? pb : mz;
        const uint8_t *c = b->z + (IX(0, z) >> 2) * b->m[1] * b->m[2];
        for (int j = 0; j < Q; j++) {
            const uint8_t *u = b->u + IX(0, z) * bs[0] + IX(A, j) * bs[1] + x0, *uy = u + bs[1], *uz = u + bs[0], *ud = uz + bs[1], *cj = c + (IX(A, j) >> 2) * b->m[2];
            const float fy = fx[A][j], w0 = (1 - fz) * (1 - fy), w1 = (1 - fz) * fy, w2 = fz * (1 - fy), w3 = fz * fy;
            for (int i = 0; i < x1 - x0 + 2; i++) line[i] = w0 * u[i] + w1 * uy[i] + w2 * uz[i] + w3 * ud[i];
            float *o = op + (int64_t)j * Q;
            uint8_t *m = mp + (int64_t)j * Q;
            const bool off = ix[0][z] < 0 || ix[A][j] < 0;
            for (int i = 0; i < Q; i++) { const int q = IX(B, i); const float l = line[q - x0]; o[i] = (l + (line[q - x0 + 1] - l) * fx[B][i] - air) * k, m[i] = off || ix[B][i] < 0 || cj[q >> 2], nbad += m[i]; }
        }
        if (sw) for (int y = 0; y < Q; y++) for (int i = 0; i < Q; i++) oz[y * Q + i] = pf[i * Q + y], mz[y * Q + i] = pb[i * Q + y];
    }
    const int g = TR.guard;
    if (g) smooth(R->a, R->t, Q, aug ? ru(r) * TR.sm / 1.5 : .5 * TR.sm / 1.5);   /* blur, up to 1 voxel of 9.6 um */
    memcpy(R->s, R->a, (size_t)N * 4), smooth(R->s, R->t, Q, TR.sm);
    int64_t np = 0;
    for (int64_t i = 0; i < N; i++) R->p[i] = R->s[i] > .5f, np += R->p[i];
    /* the picture's guards */
    if (TR.view == V_CT || TR.view == V_GRAIN || TR.view == V_GAP) {
        const float gn = g ? (float)exp(aug ? .15 * rg(r) : 0) : 1, of = g && aug ? (float)(.08 * rg(r)) : 0, bend = g && aug ? (float)(.25 * (2 * ru(r) - 1)) : 0, ns = g ? (float)(aug ? .03 + .12 * ru(r) : .08) : 0,
                    mx = g && aug ? (float)ru(r) : .5f;
        if (g) {
            uint64_t s = ri(r);
            for (int64_t i = 0; i < N; i++) s += 0x9e3779b97f4a7c15u, R->t[i] = qg(mix(s));
            memcpy(R->n, R->t, (size_t)N * 4), smooth(R->n, R->x2, Q, .8);   /* a part of the noise is itself blurred, as a scanner's is */
            for (int64_t i = 0; i < N; i++) {
                float v = R->a[i];
                const float c = v < 0 ? 0 : v > 1 ? 1 : v;
                v += bend * 4 * c * (1 - c) * .25f;
                R->a[i] = v * gn + of + ns * ((1 - mx) * R->t[i] + mx * 4.f * R->n[i]);   /* (a blur of .8 leaves about a quarter of white noise) */
            }
        }
    }
    if (TR.view == V_COARSE) {   /* the painter's R (paint.c: coarse), s 1.5, k 3, noise .05 */
        const float of = g && aug ? (float)(.05 * (2 * ru(r) - 1)) : 0, q = .5f / tanhf(1.5f);
        for (int64_t i = 0; i < N; i++) { const float v = R->a[i] + of; R->a[i] = v < -.3f ? -.3f : v > 1.5f ? 1.5f : v; }
        smooth(R->a, R->t, Q, .8 * 9.6 / TR.um);
        for (int64_t i = 0; i < N; i++) R->a[i] = .5f + q * tanhf(3 * (R->a[i] - .5f));
        smooth(R->a, R->t, Q, 1.5 * 9.6 / TR.um);
        uint64_t s = ri(r);
        for (int64_t i = 0; i < N; i++) s += 0x9e3779b97f4a7c15u, R->a[i] += .05f * qg(mix(s));
    }
    if (TR.view == V_GAP || TR.view == V_BODY) {
        memcpy(R->q, R->p, (size_t)N);
        reach8(R->q, &R->S, TR.thick, 0), reach8(R->q, &R->S, TR.thick * 3 / 2, 1);
    }
    const float th = g && aug && TR.view == V_SHAPE ? (float)(.07 * (2 * ru(r) - 1)) : 0;
    for (int z = 0; z < P; z++) for (int y = 0; y < P; y++) {
        const int64_t j = ((int64_t)(z + M) * Q + y + M) * Q + M;
        float *o = x + ((int64_t)z * P + y) * P;
        const float *a = R->a + j, *s = R->s + j;
        const uint8_t *q = R->q + j;
        switch (TR.view) {
        case V_CT: for (int i = 0; i < P; i++) o[i] = (a[i] - .6f) * 2; break;
        case V_SHAPE: for (int i = 0; i < P; i++) { const float v = (s[i] - .5f - th) * 3 + .5f; o[i] = 2 * (v < 0 ? 0 : v > 1 ? 1 : v) - 1; } break;
        case V_GRAIN: for (int i = 0; i < P; i++) o[i] = (a[i] - s[i]) * 4; break;
        case V_COARSE: for (int i = 0; i < P; i++) o[i] = (a[i] - .6f) * 2; break;
        case V_GAP: for (int i = 0; i < P; i++) o[i] = q[i] ? 1.5f : (a[i] - .6f) * 2; break;
        default: for (int i = 0; i < P; i++) o[i] = q[i] ? 1 : -1;
        }
    }
    sums_of(&R->S, R->p);
    if (nbad) sums_of(&R->B, R->bad);
    if (TR.view == V_GRAIN) { for (int64_t i = 0; i < N; i++) R->q[i] = R->s[i] > .7f && !R->bad[i]; sums_of(&R->B, R->q); }
    const int lo = cells_lo(), C = cells_n(), K = 2 * H + 1;
    for (int z = 0, j = 0; z < C; z++) for (int y = 0; y < C; y++) for (int i = 0; i < C; i++, j++) {
        const int c[3] = {(z + lo) * TR.J - H + M, (y + lo) * TR.J - H + M, (i + lo) * TR.J - H + M};
        share[j] = (float)sum_in(&R->S, c, K) / ((float)K * (float)K * (float)K);
        ok[j] = share[j] < (float)TR.least ? 0 : TR.view == V_GRAIN ? sum_in(&R->B, c, K) == K * K * K : !nbad || !sum_in(&R->B, c, K);
    }
    for (int a = 0; a < 3; a++) free(ix[a]), free(fx[a]);
}

/* ---- batches ---- */
typedef struct { float *x, *y, *w, *ok, *sh; /* x: the windows; the others: a figure an answer */ int *box; place *pl; int64_t step; int test, *from; uint64_t seed; int fold; } batch;
static int bin_of(float s) { return s < .95f ? s <= 0 ? 0 : (int)(s * 20) : s < .97f ? 19 : s < .99f ? 20 : s < .999f ? 21 : 22; }   /* in steps of .05; near whole papyrus finer: drawings have more places without any hole */
static int pick(rng *r, int kind, int fold)   /* a scan of that kind not in the fold, evenly; one of its boxes, evenly */
{
    int s[512], n = 0;
    for (int i = 0; i < NSC; i++) if (SC[i].kind == kind && SC[i].fold != fold) s[n++] = i;
    if (!n) die("no boxes to train on of kind", kind ? "1" : "0");
    const int q = s[ri(r) % (uint64_t)n];
    return SC[q].b[ri(r) % (uint64_t)SC[q].n];
}
static void sample(void *cx, int64_t i)
{
    batch *b = cx;
    const int C = cells_n(), C3 = C * C * C;
    const int64_t P3 = (int64_t)TR.P * TR.P * TR.P;
    rng r = {mix(b->seed ^ mix((uint64_t)b->step * 1000003u + (uint64_t)i + 1))};
    const int kind = b->from ? DB.b[b->from[i]].kind : (int)(i & 1);
    int tries = planted("share") && !b->from ? 4 : 1;
    float best = -1;
    room *R = room_take();
    float *x2 = R->x, *o2 = R->ok, *s2 = R->sh;
    for (int t = 0, got = 0; t < 200 && (t < tries || !got); t++) {   /* a window with nothing that counts is drawn again */
        const int q = b->from ? b->from[i] : pick(&r, TR.ask ? 1 : kind, b->fold);
        place p;
        float *x = tries > 1 ? x2 : b->x + i * P3, *o = tries > 1 ? o2 : b->ok + i * C3, *s = tries > 1 ? s2 : b->sh + i * C3;
        window(R, &DB.b[q], &r, 1, nullptr, x, o, s, &p);
        float m = 0, n = 0;
        for (int j = 0; j < C3; j++) b->y[i * C3 + j] = kind ? 1 : -1;
        if (TR.ask) for (int j = 0, lo = cells_lo(); j < C3; j++) {   /* a place counts within .08 of a turn of a seam or of a joint */
            if (o[j] <= 0) continue;
            const int c[3] = {j / (C * C), j / C % C, j % C};
            const boxt *B = &DB.b[q];
            double at[3];
            for (int d = 0; d < 3; d++) at[p.ax[d]] = p.o[d] + (double)((c[d] + lo) * TR.J) * p.st[d];
            const float f = depth_at(B->ph, (int64_t[]){B->n[0] / 2, B->n[1] / 2, B->n[2] / 2}, at);
            if (fabsf(f - .5f) < .08f) b->y[i * C3 + j] = 1; else if (f < .08f || f > .92f) b->y[i * C3 + j] = -1; else o[j] = 0;
        }
        for (int j = 0; j < C3; j++) n += o[j], m += o[j] * s[j];
        if (n == 0) { if (b->from && t > 20) { b->box[i] = q, b->pl[i] = p; break; } continue; }
        m = kind ? m / n : 1 - m / n;
        if (tries > 1) { if (m > best) best = m, memcpy(b->x + i * P3, x2, (size_t)P3 * 4), memcpy(b->ok + i * C3, o2, (size_t)C3 * 4), memcpy(b->sh + i * C3, s2, (size_t)C3 * 4), b->box[i] = q, b->pl[i] = p; }
        else b->box[i] = q, b->pl[i] = p;
        got = 1;
    }
    room_give(R);
    for (int64_t j = i * C3; j < (i + 1) * C3; j++) b->w[j] = b->ok[j] * BW[b->y[j] > 0][bin_of(b->sh[j])];
}
static void *fill(void *a) { pfor(TR.B, sample, a); return nullptr; }
static batch batch_new(void)
{
    const size_t C = (size_t)cells_n(), B = (size_t)TR.B, c = B * C * C * C;
    return (batch){.x = nt_host_alloc(B * (size_t)TR.P * (size_t)TR.P * (size_t)TR.P * 4), .y = xm(c * 4), .w = xm(c * 4), .ok = xm(c * 4), .sh = xm(c * 4), .box = xm(B * sizeof(int)), .pl = xm(B * sizeof(place)), .fold = -1};
}
/* at every share of papyrus both kinds are to count alike: from what `n` batches hold, the lesser of the two over each. Bins that only one kind has count nothing */
static void balance(batch *b, int n)
{
    double h[2][NBIN] = {0}, t = 0;
    const int C = cells_n(), C3 = C * C * C;
    for (int k = 0; k < NBIN; k++) BW[0][k] = BW[1][k] = 1;
    for (int s = 0; s < n; s++) { b->step = -1 - s, fill(b); for (int i = 0; i < TR.B; i++) for (int j = 0; j < C3; j++) h[b->y[i * C3 + j] > 0][bin_of(b->sh[i * C3 + j])] += b->ok[i * C3 + j]; }
    double a[2] = {0};
    for (int k = 0; k < NBIN; k++) a[0] += h[0][k], a[1] += h[1][k];
    if (a[0] < 1 || a[1] < 1) die("no places that count", nullptr);
    printf("share of papyrus, places of kind 0 and 1, %%:");
    for (int k = 0; k < NBIN; k++) h[0][k] /= a[0], h[1][k] /= a[1], printf(" %.0f/%.0f", 100 * h[0][k], 100 * h[1][k]), t += fmin(h[0][k], h[1][k]);
    printf("; shared %.2f\n", t);
    for (int q = 0; q < 2; q++) for (int k = 0; k < NBIN; k++) BW[q][k] = TR.guard ? (h[q][k] > 2e-4 ? (float)(fmin(h[0][k], h[1][k]) / h[q][k] / t) : 0) : 1;
}

/* ---- the net ---- */
static struct { nt p[256]; char nm[256][24]; int n, k; int64_t count; uint64_t seed; } NP;
static nt par(const char *what, int rank, const int64_t *sh, double std)
{
    if (NP.k < NP.n) return NP.p[NP.k++];
    if (NP.n == 256) die("too many parameters", nullptr);
    snprintf(NP.nm[NP.n], 24, "%s%d", what, NP.n);
    nt p = nt_param(NP.nm[NP.n], rank, sh);
    if (std > 0) nt_init_normal(p, std, NP.seed * 1000 + (uint64_t)NP.n + 1);
    int64_t n = 1;
    for (int i = 0; i < rank; i++) n *= sh[i];
    NP.count += n, NP.k++;
    return NP.p[NP.n++] = p;
}
static nt conv(nt x, int64_t co, int k, int s, double gain)
{
    const int64_t ci = nt_dim(x, 1), sh[5] = {co, ci, k, k, k};
    nt w = par("w", 5, sh, gain / sqrt((double)(ci * k * k * k))), b = par("b", 1, &co, 0);
    const int st[3] = {s, s, s}, pd[3] = {(k - 1) / 2, (k - 1) / 2, (k - 1) / 2};
    return nt_add(nt_conv(x, w, st, pd, nullptr, 1), nt_reshape(b, 5, (int64_t[]){1, co, 1, 1, 1}));
}
/* each voxel's channels to unit mean square: nothing is taken over a tile, so an answer hangs on its cube alone. In front of every layer, so that none is starved (docs/bignet.md, "The way up died") */
static nt norm(nt x) { return nt_mul(x, nt_rsqrt(nt_adds(nt_mean(nt_square(x), 2, 1), 1e-4))); }
static nt block(nt x) { const int64_t c = nt_dim(x, 1); return nt_add(x, conv(nt_silu(norm(conv(nt_silu(norm(x)), c, 3, 1, 1.4))), c, 3, 1, .3)); }
static nt net(nt x)   /* [B][1][P^3] -> [B][1][(P / J)^3]: the logit of ours */
{
    NP.k = 0;
    nt h = block(conv(x, TR.W, 3, 1, 1));
    if (TR.L == 1) h = block(h);
    for (int l = 1; l < TR.L; l++) h = block(conv(nt_silu(norm(h)), (int64_t)TR.W << l, 3, 2, 1.4));
    if (TR.L > 1) h = conv(nt_silu(norm(h)), nt_dim(h, 1), 3, 1, 1.4);
    h = conv(nt_silu(norm(h)), nt_dim(h, 1), 1, 1, 1.4);
    return conv(nt_silu(norm(h)), 1, 1, 1, 1);
}
static void build_params(void)
{
    const int64_t s[5] = {1, 1, 16, 16, 16};
    nt_step_begin(), (void)net(nt_full(NT_F32, 5, s, 0)), nt_step_end();
}
static nt inner(nt h)   /* the answers whose cube lies in the window */
{
    const int64_t lo = cells_lo(), hi = lo + cells_n(), a[5] = {0, 0, lo, lo, lo}, b[5] = {nt_dim(h, 0), 1, hi, hi, hi};
    return nt_slice(h, a, b);
}
static void net_save(const char *path, const nt *p, int64_t step)
{
    char tmp[1200];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) die("cannot write", tmp);
    fprintf(f, "critic 1\nview %s\nlevels %d\nwidth %d\nhalf %d\num %g\nguard %d\nstep %lld\n", VIEWS[TR.view], TR.L, TR.W, TR.half, TR.um, TR.guard, (long long)step);
    for (int k = 0; k < NBIN; k++) fprintf(f, "bin %d %g %g\n", k, BW[0][k], BW[1][k]);
    fprintf(f, "\n");
    int ok = 1;
    for (int i = 0; i < NP.n; i++) { const size_t n = (size_t)nt_numel(p[i]); float *b = xm(n * 4); nt_param_get(p[i], b), ok &= fwrite(b, 4, n, f) == n, free(b); }
    ok &= !fclose(f);
    remove(path);
    if (!ok || rename(tmp, path)) die("cannot write", path);
}
static int view_of(const char *s) { for (int i = 0; i < NVIEW; i++) if (!strcmp(s, VIEWS[i])) return i; die("no such view", s); }
static void net_load(const char *path)
{
    FILE *f = fopen(path, "rb");
    char l[256], a[64];
    if (!f || !fgets(l, sizeof l, f) || strncmp(l, "critic 1", 8)) die("not a critic's net", path);
    while (fgets(l, sizeof l, f) && l[0] != '\n') {
        int k; float x, y;
        if (sscanf(l, "view %63s", a) == 1) TR.view = view_of(a);
        sscanf(l, "levels %d", &TR.L), sscanf(l, "width %d", &TR.W), sscanf(l, "half %d", &TR.half), sscanf(l, "um %lf", &TR.um), sscanf(l, "guard %d", &TR.guard);
        if (sscanf(l, "bin %d %g %g", &k, &x, &y) == 3 && k >= 0 && k < NBIN) BW[0][k] = x, BW[1][k] = y;
    }
    build_params();
    for (int i = 0; i < NP.n; i++) { const size_t n = (size_t)nt_numel(NP.p[i]); float *b = xm(n * 4); if (fread(b, 4, n, f) != n) die("short file", path); nt_param_set(NP.p[i], b), free(b); }
    fclose(f);
}

/* ---- scores ---- */
typedef struct { float s, w; int y; } sw;
static int by_s(const void *a, const void *b) { const float x = ((const sw *)a)->s, y = ((const sw *)b)->s; return (x > y) - (x < y); }
static double auc(sw *v, size_t n)   /* how often a place of kind 1 stands above one of kind 0, by weight, ties half */
{
    double n0 = 0, n1 = 0, t = 0;
    qsort(v, n, sizeof *v, by_s);
    for (size_t i = 0; i < n;) {
        size_t j = i;
        double a = 0, b = 0;
        for (; j < n && v[j].s == v[i].s; j++) if (v[j].y) b += v[j].w; else a += v[j].w;
        t += b * (n0 + a / 2), n0 += a, n1 += b, i = j;
    }
    return n0 > 0 && n1 > 0 ? t / n0 / n1 : .5;
}
/* `per` windows of every box of the fold (in 1) or of the others: the answers of net p to a file, REC floats a place: box's line in the list, z y x (um from the box's corner), logit, share of papyrus, weight, kind */
static double score(const nt *p, int fold, int in, int per, uint64_t seed, const char *path)
{
    const int C = cells_n(), C3 = C * C * C, lo = cells_lo();
    int *q = xm((size_t)DB.n * (size_t)per * sizeof(int)), n = 0;
    for (int i = 0; i < DB.n; i++) if (fold < 0 || (DB.b[i].fold == fold) == in) for (int k = 0; k < per; k++) q[n++] = i;
    if (!n) { free(q); return NAN; }
    nt keep[256];
    if (p) for (int i = 0; i < NP.n; i++) keep[i] = NP.p[i], NP.p[i] = p[i];
    batch b = batch_new();
    b.seed = seed, b.from = xm((size_t)TR.B * sizeof(int));
    float *y = xm((size_t)(TR.B * C3) * 4);
    sw *v = xm((size_t)n * (size_t)C3 * sizeof *v);
    size_t m = 0;
    FILE *f = path ? fopen(path, "wb") : nullptr;
    if (path && !f) die("cannot write", path);
    for (int s = 0; s * TR.B < n; s++) {
        for (int i = 0; i < TR.B; i++) b.from[i] = q[(s * TR.B + i) % n];
        b.step = s, fill(&b);
        nt_step_begin();
        nt_out(inner(net(nt_input_ref(NT_F32, 5, (int64_t[]){TR.B, 1, TR.P, TR.P, TR.P}, b.x))), y);
        nt_step_end();
        for (int i = 0; i < TR.B && s * TR.B + i < n; i++) for (int j = 0; j < C3; j++) {
            if (b.w[i * C3 + j] <= 0) continue;
            const boxt *bx = &DB.b[b.box[i]];
            const int c[3] = {j / (C * C), j / C % C, j % C};
            float r[REC] = {(float)b.box[i]};
            for (int a = 0; a < 3; a++) r[1 + b.pl[i].ax[a]] = (float)((b.pl[i].o[a] + (double)((c[a] + lo) * TR.J) * b.pl[i].st[a]) * bx->um);
            r[4] = y[i * C3 + j], r[5] = b.sh[i * C3 + j], r[6] = b.w[i * C3 + j], r[7] = b.y[i * C3 + j] > 0;
            v[m++] = (sw){r[4], r[6], r[7] > 0};
            if (f) fwrite(r, 4, REC, f);
        }
    }
    if (f && fclose(f)) die("cannot write", path);
    const double a = auc(v, m);
    if (p) for (int i = 0; i < NP.n; i++) NP.p[i] = keep[i];
    nt_host_free(b.x), free(b.y), free(b.w), free(b.ok), free(b.sh), free(b.box), free(b.pl), free(b.from), free(y), free(v), free(q);
    return a;
}
static void shares_dead(const nt_opt *o, FILE *L)   /* of each weight tensor: the share whose gradient (the root of Adam's second mean) lies under 1e-7 and 1e-8 of what the others have */
{
    double t = 0, d = 0, worst = 0; int wi = 0;
    for (int i = 0; i < NP.n; i++) {
        if (NP.nm[i][0] != 'w') continue;
        const size_t n = (size_t)nt_numel(NP.p[i]);
        float *b = xm(n * 4);
        nt_param_get(o->v[i], b);
        size_t k = 0;
        for (size_t j = 0; j < n; j++) k += b[j] < 1e-14f;
        t += (double)n, d += (double)k;
        if ((double)k / (double)n > worst) worst = (double)k / (double)n, wi = i;
        free(b);
    }
    printf("weights with a gradient under 1e-7: %.2f %%, worst layer %s %.1f %%\n", 100 * d / t, NP.nm[wi], 100 * worst);
    if (L) fprintf(L, "# dead %.4f worst %s %.4f\n", d / t, NP.nm[wi], worst);
}
static int cmd_train(const char *list)
{
    const char *out = opt("--out", nullptr);
    if (!out) die("train needs --out", nullptr);
    mkdir(out, 0755);
    const int fold = (int)optd("--fold", 0), per = (int)optd("--tests", 24);
    const int64_t steps = (int64_t)optd("--steps", 4000), warm = steps / 10 < 200 ? steps / 10 + 1 : 200;
    const double lr = optd("--lr", 1e-3), t0 = now();
    geometry();
    list_load(list, fold);
    for (int s = 0; s < NSC; s++) printf("%s %s fold %d: %d boxes, air %.0f papyrus %.0f\n", SC[s].kind ? "ours" : "real", SC[s].nm, SC[s].fold, SC[s].n, SC[s].air, SC[s].pap);
    NP.seed = TR.seed;
    const char *from = opt("--from", nullptr);
    if (from) {   /* only the weights: what is seen, how, and the matching of the shares stay this run's own */
        const __typeof__(TR) t = TR; float bw[2][NBIN];
        memcpy(bw, BW, sizeof bw), net_load(from);
        if (t.L != TR.L || t.W != TR.W) die("--from: another --levels or --width", from);
        TR = t, memcpy(BW, bw, sizeof bw), printf("starts from %s\n", from);
    } else build_params();
    printf("view %s, %.2f M parameters; an answer sees %d voxels of %g um (%.2f mm), one every %d; %d of them a window\n", VIEWS[TR.view], (double)NP.count / 1e6, 2 * TR.H + 1, TR.um, (2 * TR.H + 1) * TR.um / 1e3, TR.J, cells_n() * cells_n() * cells_n());
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, NP.n, NP.p);
    o.beta2 = .99, o.wd = optd("--wd", .02), o.eps = 1e-15;
    nt ema[256], g[256];
    for (int i = 0; i < NP.n; i++) { char nm[40]; int64_t s[8]; for (int d = 0; d < nt_rank(NP.p[i]); d++) s[d] = nt_dim(NP.p[i], d); snprintf(nm, sizeof nm, "ema.%s", NP.nm[i]), ema[i] = nt_state(nm, nt_rank(NP.p[i]), s); }
    const int C = cells_n(), C3 = C * C * C;
    batch b[2] = {batch_new(), batch_new()};
    b[0].seed = b[1].seed = mix(TR.seed * 7919 + 13), b[0].fold = b[1].fold = fold;
    balance(&b[0], 2000 / TR.B + 1);
    char nf[1200], lg[1200];
    snprintf(nf, sizeof nf, "%s/critic.net", out), snprintf(lg, sizeof lg, "%s/loss.tsv", out);
    /* a run in pieces: with --stop N it saves all of its state at step N and ends, with --seconds S at the first step after S seconds (exit 3); the same call goes on from there. A step's windows are drawn from the seed and the step alone */
    char st[1200], tm[1210];
    struct stat sb;
    int64_t at0 = 0;
    const int64_t stop = (int64_t)optd("--stop", 0);
    const double secs = optd("--seconds", 0);
    snprintf(st, sizeof st, "%s/state.nwc", out), snprintf(tm, sizeof tm, "%s.tmp", st);
    if (!stat(st, &sb)) { if (nt_load_opt(st, &o)) die("cannot read", st); at0 = o.t, printf("goes on from step %lld\n", (long long)at0); }
    if (at0 >= steps) die("already at its last step", st);
    FILE *L = fopen(lg, at0 ? "a" : "w");
    if (!L) die("cannot write", lg);
    float *yo = xm((size_t)(TR.B * C3) * 4);
    enum { KEEP = 200000 };
    sw *run = xm(KEEP * sizeof *run); size_t nr = 0;
    double sl = 0, tl = now(), wait = 0; int nl = 0;
    b[at0 & 1].step = at0, fill(&b[at0 & 1]);
    const int say = (int)optd("--say", 250);
    const int64_t s5[5] = {TR.B, 1, TR.P, TR.P, TR.P}, sc[5] = {TR.B, 1, C, C, C};
    for (int64_t at = at0; at < steps; at++) {
        batch *q = &b[at & 1], *nx = &b[(at + 1) & 1];
        pthread_t th;
        nx->step = at + 1, pthread_create(&th, nullptr, fill, nx);
        const double f = at < warm ? (double)(at + 1) / (double)warm : .5 + .5 * cos(PI * (double)(at - warm) / (double)(steps - warm + 1));
        o.lr = lr * (f > .01 ? f : .01);
        const float dec = (float)fmin(.998, (1 + (double)at) / (10 + (double)at));
        float l = 0, gn = 0;
        nt_step_begin();
        nt z = inner(net(nt_input_ref(NT_F32, 5, s5, q->x))), w = nt_input(NT_F32, 5, sc, q->w), m = nt_mul(z, nt_input(NT_F32, 5, sc, q->y));
        /* log(1 + e^-m), sound at either end */
        nt li = nt_add(nt_relu(nt_neg(m)), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(m))), 1)));
        nt loss = nt_div(nt_sum_all(nt_mul(li, w)), nt_adds(nt_sum_all(w), 1));
        nt_grad(loss, NP.n, NP.p, g);
        nt G = nt_const(0);
        for (int i = 0; i < NP.n; i++) G = nt_add(G, nt_sum_all(nt_square(g[i])));
        G = nt_sqrt(G);
        nt cl = nt_min(nt_const(1), nt_recip(nt_adds(G, 1e-9)));
        for (int i = 0; i < NP.n; i++) g[i] = nt_mul(g[i], cl);
        nt_opt_step(&o, g);
        nt dc = nt_input(NT_F32, 0, nullptr, &dec);
        for (int i = 0; i < NP.n; i++) nt_assign(ema[i], nt_add(ema[i], nt_mul(nt_sub(NP.p[i], ema[i]), nt_sub(nt_const(1), dc))));
        nt_out(loss, &l), nt_out(G, &gn), nt_out(z, yo);
        nt_step_end();
        const double tw = now();
        pthread_join(th, nullptr), wait += now() - tw;
        if (!(l < 1e4f)) die("the loss blew up", nullptr);
        for (int i = 0; i < TR.B; i++) for (int j = (int)(at % 7); j < C3; j += 7) if (q->w[i * C3 + j] > 0 && nr < KEEP) run[nr++] = (sw){yo[i * C3 + j], q->w[i * C3 + j], q->y[i * C3 + j] > 0};
        sl += l, nl++;
        if ((at + 1) % say == 0 || at + 1 == steps) {
            char t[256];
            snprintf(t, sizeof t, "%lld\t%.4f\t%.4f\t%.3f\t%.1f\t%.1f", (long long)at + 1, sl / nl, auc(run, nr), gn, (now() - tl) * 1e3 / nl, wait * 1e3 / nl);
            printf("%s\n", t), fprintf(L, "%s\n", t), fflush(L), fflush(stdout);
            sl = wait = 0, nl = 0, nr = 0, tl = now();
        }
        if ((at + 1) % (steps / 4) == 0 && at + 1 < steps) { const double a = score(ema, fold, 1, 6, 99, nullptr); printf("  not seen: %.4f\n", a), fprintf(L, "# %lld unseen %.4f\n", (long long)at + 1, a), fflush(stdout), tl = now(); }
        if (at + 1 < steps && (at + 1 == stop || (secs > 0 && now() - t0 > secs))) {
            if (nt_save_opt(tm, &o)) die("cannot write", tm);
            remove(st);
            if (rename(tm, st)) die("cannot write", st);
            printf("stopped at step %lld, state saved\n", (long long)at + 1), fclose(L);
            return at + 1 == stop ? 0 : 3;
        }
    }
    net_save(nf, ema, steps), remove(st);
    char p[1300];
    snprintf(p, sizeof p, "%s/unseen.f32", out);
    const double a = score(ema, fold, 1, per, 4711, p);
    snprintf(p, sizeof p, "%s/seen.f32", out);
    const double s = score(ema, fold, 0, per / 6 > 0 ? per / 6 : 1, 4712, p);
    shares_dead(&o, L);
    const nt_mem_info mi = nt_mem_last();
    printf("AUC: unseen %.4f, seen %.4f; %.0f s; device memory of the last program %.2f GB\n", a, s, now() - t0, (double)(mi.arena + mi.params) / 1e9);
    fprintf(L, "# unseen %.4f seen %.4f seconds %.0f\n", a, s, now() - t0), fclose(L);
    return 0;
}
static int cmd_score(const char *list)
{
    const char *nf = opt("--net", nullptr), *out = opt("--out", nullptr);
    if (!nf || !out) die("score needs --net and --out", nullptr);
    const int fold = (int)optd("--fold", -1);
    net_load(nf), geometry(), list_load(list, fold);
    printf("AUC %.4f\n", score(nullptr, fold, 1, (int)optd("--tests", 24), (uint64_t)optd("--draw", 4711), out));
    return 0;
}
typedef struct { const boxt *b; const int *t; int64_t first; float *x, *ok, *sh; double st; } mapj;
static void map_window(void *v, int64_t i)
{
    const mapj *j = v;
    const int C = cells_n(), lo = cells_lo();
    const int64_t P3 = (int64_t)TR.P * TR.P * TR.P, C3 = (int64_t)C * C * C, w = j->first + i;
    const int c[3] = {(int)(w / j->t[2] / j->t[1] % j->t[0]) * C, (int)(w / j->t[2] % j->t[1]) * C, (int)(w % j->t[2]) * C};
    double at[3];
    for (int d = 0; d < 3; d++) at[d] = ((double)TR.H + (double)(c[d] - lo) * TR.J) * j->st;   /* answer 0 of the box lies H voxels in */
    rng r = {mix(mix((uint64_t)optd("--seed", 5)) + (uint64_t)w)};
    place pl;
    room *R = room_take();
    window(R, j->b, &r, 0, at, j->x + i * P3, j->ok + i * C3, j->sh + i * C3, &pl), room_give(R);
}
/* every place of a box: windows laid side by side, each answer that lies whole in one of them once; the mean over --draws noises */
static void map_box(const boxt *b, const char *out)
{
    const int C = cells_n(), C3 = C * C * C, K = (int)optd("--draws", 2);
    const double st = TR.um / b->um;
    int n[3], t[3];
    for (int d = 0; d < 3; d++) n[d] = ((int)((double)(b->n[d] - 1) / st) - 2 * TR.H) / TR.J + 1, t[d] = (n[d] + C - 1) / C;
    if (n[0] < 1 || n[1] < 1 || n[2] < 1) die("the box is smaller than what an answer sees", b->path);
    const size_t N = (size_t)n[0] * (size_t)n[1] * (size_t)n[2];
    const int64_t P3 = (int64_t)TR.P * TR.P * TR.P, W = (int64_t)K * t[0] * t[1] * t[2];
    enum { AT = 16 };
    float *M = xm(N * 4), *y = xm((size_t)C3 * 4), *S = xm(N * 4);
    mapj J = {.b = b, .t = t, .st = st, .x = nt_host_alloc((size_t)(AT * P3) * 4), .ok = xm((size_t)(AT * C3) * 4), .sh = xm((size_t)(AT * C3) * 4)};
    for (size_t i = 0; i < N; i++) M[i] = S[i] = NAN;
    for (; J.first < W; J.first += AT) {
        const int64_t m = W - J.first < AT ? W - J.first : AT;
        pfor(m, map_window, &J);
        for (int64_t i = 0; i < m; i++) {
            const int64_t w = J.first + i;
            const int c[3] = {(int)(w / t[2] / t[1] % t[0]) * C, (int)(w / t[2] % t[1]) * C, (int)(w % t[2]) * C};
            const float *ok = J.ok + i * C3, *sh = J.sh + i * C3;
            int any = 0;
            for (int j = 0; j < C3; j++) any |= ok[j] > 0;
            if (!any) continue;
            nt_step_begin(), nt_out(inner(net(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, TR.P, TR.P, TR.P}, J.x + i * P3))), y), nt_step_end();
            for (int j = 0; j < C3; j++) {
                const int q[3] = {c[0] + j / (C * C), c[1] + j / C % C, c[2] + j % C};
                if (q[0] >= n[0] || q[1] >= n[1] || q[2] >= n[2] || ok[j] <= 0) continue;
                const size_t e = ((size_t)q[0] * (size_t)n[1] + (size_t)q[1]) * (size_t)n[2] + (size_t)q[2];
                M[e] = (isnan(M[e]) ? 0 : M[e]) + y[j] / (float)K, S[e] = sh[j];
            }
        }
    }
    char p[1300];
    snprintf(p, sizeof p, "%s.f32", out);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(M, 4, N, f) != N || fwrite(S, 4, N, f) != N || fclose(f)) die("cannot write", p);
    snprintf(p, sizeof p, "%s.txt", out), f = fopen(p, "w");
    if (!f) die("cannot write", p);
    fprintf(f, "n %d %d %d\nstep_um %g\nfirst_um %g\nsees_um %g\nview %s\ngrey %g %g\nkind %d\nbox %s\n", n[0], n[1], n[2], TR.J * TR.um, TR.H * TR.um, (2 * TR.H + 1) * TR.um, VIEWS[TR.view], b->air, b->pap, b->kind, b->path), fclose(f);
    double s = 0; size_t m = 0, o = 0;
    for (size_t i = 0; i < N; i++) if (!isnan(M[i])) s += M[i], m++, o += M[i] > 0;
    printf("%s: %zu places, mean logit %.2f, taken for ours %.1f %%\n", b->path, m, s / (double)m, 100. * (double)o / (double)m), fflush(stdout);
    nt_host_free(J.x), free(M), free(S), free(y), free(J.ok), free(J.sh);
}
static void map_net(void)
{
    const char *nf = opt("--net", nullptr);
    if (!nf) die("map and maps need --net", nullptr);
    net_load(nf), TR.P = (int)optd("--patch", 128), TR.B = 1, geometry();
}
static int cmd_map(const char *path, const char *out)
{
    const char *gr = opt("--grey", nullptr);
    map_net();
    DB.b = calloc(1, sizeof *DB.b), DB.n = 1;
    boxt *b = DB.b;
    snprintf(b->path, sizeof b->path, "%s", path);
    box_load(nullptr, 0);
    int64_t H[1][256] = {0};
    hist(H, 0), levels(H[0], &b->air, &b->pap);
    if (gr && sscanf(gr, "%f,%f", &b->air, &b->pap) != 2) die("--grey AIR,PAPYRUS", nullptr);
    if (!TR.guard) b->air = 60, b->pap = 130;
    map_box(b, out);
    return 0;
}
static int cmd_maps(const char *list, const char *dir)
{
    const int fold = (int)optd("--fold", -1);
    map_net(), list_load(list, fold), mkdir(dir, 0755);
    for (int i = 0; i < DB.n; i++) if (fold < 0 || DB.b[i].fold == fold) {
        char p[1200]; const char *n = strrchr(DB.b[i].path, '/');
        snprintf(p, sizeof p, "%s/%s", dir, n ? n + 1 : DB.b[i].path), map_box(&DB.b[i], p);
    }
    return 0;
}
/* The answer when the picture is changed at one depth of the sheet. PIECES: a line a piece, by tabs: BOXDIR (of the list), Z,Y,X (its corner in the box, voxels, multiples of 4), LABELDIR (its labels: ph.f32 and n.i8, a cell 2 voxels).
   Eight bands of an eighth of a turn, one fading into the next, that sum to 1: 0 the sheet's middle, 4 the seam. m1: the picture smoothed in the sheet's plane (sd 56 um), m2: all ways (sd 112 um).
   grain: v + w (m1 - v); shade: v + w (m2 - m1); both: v + w (m2 - v); up, down: v +- w (papyrus - air) / 10. The places that count are those over --solid papyrus in the unchanged picture, the same for all; so is the noise. With --ask seam the answer is the mean at seams less the mean at joints.
   OUT.tsv: a line a piece, change and band (8: all at once; 9: 3 to 5, round the seam; 10: 7, 0 and 1, round the joint): box, change, band, places, answer unchanged, answer changed, grey changed (rms over the piece's middle, of papyrus less air), mean grey and rms of the fine part there */
enum { DQ = 192, DC = DQ / 2, NB = 11, DV = 1 + 5 * NB };
static const char *const CHANGES[5] = {"grain", "shade", "both", "up", "down"};
typedef struct { const float *v, *n; const float *ph; float *m1, *w; double sd; } sheetj;
static float at3(const float *v, float z, float y, float x)
{
    const float m = DQ - 1.001f;
    z = z < 0 ? 0 : z > m ? m : z, y = y < 0 ? 0 : y > m ? m : y, x = x < 0 ? 0 : x > m ? m : x;
    const int a = (int)z, b = (int)y, c = (int)x;
    const float f = z - (float)a, g = y - (float)b, h = x - (float)c, *u = v + ((int64_t)a * DQ + b) * DQ + c;
    enum { X = DQ, P = DQ * DQ };
    const float p = (u[0] + (u[1] - u[0]) * h) * (1 - g) + (u[X] + (u[X + 1] - u[X]) * h) * g, q = (u[P] + (u[P + 1] - u[P]) * h) * (1 - g) + (u[P + X] + (u[P + X + 1] - u[P + X]) * h) * g;
    return p + (q - p) * f;
}
static void sheet_slice(void *c, int64_t z)   /* of one slice: the picture smoothed within the sheet, and each band's weight */
{
    const sheetj *j = c;
    const int r = (int)(2.2 * j->sd / 2);
    for (int y = 0; y < DQ; y++) for (int x = 0; x < DQ; x++) {
        const size_t i = ((size_t)z * DQ + (size_t)y) * DQ + (size_t)x;
        const float *n = j->n + 3 * (((size_t)(z / 2) * DC + (size_t)(y / 2)) * DC + (size_t)(x / 2));
        float *w = j->w + 8 * i;
        memset(w, 0, 32), j->m1[i] = j->v[i];
        const float l = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]), f = 8 * depth_at(j->ph, (int64_t[]){DC, DC, DC}, (double[]){(double)z, y, x});
        if (l < .5f || isnan(f)) continue;
        const int b = (int)f & 7;
        w[b] = 1 - (f - floorf(f)), w[(b + 1) & 7] += f - floorf(f);
        float e[3] = {0, 0, 0}, s[3], t[3];
        e[fabsf(n[0]) < .7f * l ? 0 : 1] = 1;
        s[0] = n[1] * e[2] - n[2] * e[1], s[1] = n[2] * e[0] - n[0] * e[2], s[2] = n[0] * e[1] - n[1] * e[0];
        const float ls = sqrtf(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
        for (int d = 0; d < 3; d++) s[d] /= ls;
        t[0] = (n[1] * s[2] - n[2] * s[1]) / l, t[1] = (n[2] * s[0] - n[0] * s[2]) / l, t[2] = (n[0] * s[1] - n[1] * s[0]) / l;
        float o = 0, W = 0;
        for (int a = -r; a <= r; a++) for (int c2 = -r; c2 <= r; c2++) {
            if (a * a + c2 * c2 > r * r) continue;
            const float A = 2.f * (float)a, B = 2.f * (float)c2, g = expf(-(A * A + B * B) / (float)(2 * j->sd * j->sd));
            o += g * at3(j->v, (float)z + A * s[0] + B * t[0], (float)y + A * s[1] + B * t[1], (float)x + A * s[2] + B * t[2]), W += g;
        }
        j->m1[i] = o / W;
    }
}
static inline float band_of(const float *q, int b) { return b < 8 ? q[b] : b == 9 ? q[3] + q[4] + q[5] : b == 10 ? q[7] + q[0] + q[1] : q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + q[6] + q[7]; }
static void change(const float *v, const float *m1, const float *m2, const float *w, int op, int band, float tenth, uint8_t *o)
{
    for (size_t i = 0; i < (size_t)DQ * DQ * DQ; i++) {
        const float g = band_of(w + 8 * i, band);
        float f = v[i];
        if (g > 0) f += g * (op == 0 ? m1[i] - f : op == 1 ? m2[i] - m1[i] : op == 2 ? m2[i] - f : op == 3 ? tenth : -tenth);
        f = v[i] < 1 ? 0 : f < 1 ? 1 : f > 255 ? 255 : f;
        o[i] = (uint8_t)(f + .5f);
    }
}
typedef struct { boxt *b; float *x, *ok, *sh; int at; const float *v, *m1, *m2, *w; uint8_t **u; double unit, (*say)[3]; } depthj;
static void depth_window(void *c, int64_t i)
{
    const depthj *j = c;
    const int64_t P3 = (int64_t)TR.P * TR.P * TR.P, C = cells_n(), C3 = C * C * C;
    const boxt *b = &j->b[i];
    const int e = j->at + (int)i - 1;   /* -1: unchanged */
    if (e < 0) for (size_t k = 0; k < (size_t)DQ * DQ * DQ; k++) j->u[i][k] = (uint8_t)j->v[k];
    else {
        change(j->v, j->m1, j->m2, j->w, e / NB, e % NB, (float)j->unit / 10, j->u[i]);
        /* what was changed, and what the band looks like, over the piece's middle */
        double q2 = 0, W = 0, gm = 0, fi = 0; int64_t nv = 0;
        for (int z = DQ / 6; z < DQ * 5 / 6; z++) for (int q = DQ / 6; q < DQ * 5 / 6; q++) for (int x = DQ / 6; x < DQ * 5 / 6; x++) {
            const size_t k = ((size_t)z * DQ + (size_t)q) * DQ + (size_t)x;
            const double h = band_of(j->w + 8 * k, e % NB), d = (double)j->u[i][k] - j->v[k], fn = j->v[k] - j->m1[k];
            q2 += d * d, nv++, W += h, gm += h * (j->m1[k] - b->air), fi += h * fn * fn;
        }
        j->say[i][0] = sqrt(q2 / (double)nv) / j->unit, j->say[i][1] = gm / W / j->unit, j->say[i][2] = sqrt(fi / W) / j->unit;
    }
    double at[3];
    for (int d = 0; d < 3; d++) at[d] = ((double)(DQ - 1) - (double)(TR.P - 1) * TR.um / b->um) / 2;
    rng r = {mix((uint64_t)optd("--seed", 5))};   /* the same noise for every change */
    place pl;
    room *R = room_take();
    window(R, b, &r, 0, at, j->x + i * P3, j->ok + i * C3, j->sh + i * C3, &pl), room_give(R);
}
static int cmd_depth(const char *list, const char *pieces, const char *out)
{
    enum { AT = 12 };
    const int DN = 1 + NB * (int)optd("--changes", 5);
    if (DN < 1 + NB || DN > DV) die("--changes 1 .. 5: the first so many of grain, shade, both, up, down", nullptr);
    const int fold = (int)optd("--fold", -1);
    const float solid = (float)optd("--solid", .95);
    map_net(), list_load(list, fold);
    FILE *f = fopen(pieces, "r"), *g = fopen(out, "w");
    if (!f || !g) die("cannot open", f ? out : pieces);
    const size_t N = (size_t)DQ * DQ * DQ, K = (size_t)DC * DC * DC;
    const int C = cells_n(), C3 = C * C * C;
    const int64_t P3 = (int64_t)TR.P * TR.P * TR.P;
    float *v = xm(4 * N), *m1 = xm(4 * N), *m2 = xm(4 * N), *t = xm(4 * N), *w = xm(32 * N), *ph = xm(4 * K), *nn = xm(12 * K), *y = xm(4 * (size_t)C3), *sel = xm(4 * (size_t)C3);
    int8_t *ni = xm(3 * K);
    boxt B[AT];
    depthj J = {.b = B, .x = nt_host_alloc((size_t)(AT * P3) * 4), .ok = xm((size_t)AT * (size_t)C3 * 4), .sh = xm((size_t)AT * (size_t)C3 * 4)};
    uint8_t *u[AT];
    for (int i = 0; i < AT; i++) u[i] = xm(N);
    char l[2048], bd[512], ld[512], p[600];
    fprintf(g, "box\tchange\tband\tplaces\tanswer\tchanged\tgrey\tmean\tfine\n");
    while (fgets(l, sizeof l, f)) {
        int o[3], k = 0;
        if (sscanf(l, "%511s %d,%d,%d %511s", bd, &o[0], &o[1], &o[2], ld) != 5) die("a line of the pieces is not BOXDIR Z,Y,X LABELDIR", l);
        while (k < DB.n && strcmp(DB.b[k].path, bd)) k++;
        if (k == DB.n || (fold >= 0 && DB.b[k].fold != fold)) continue;
        const boxt *b = &DB.b[k];
        for (int d = 0; d < 3; d++) if (o[d] % 4 || o[d] < 0 || o[d] + DQ > b->n[d]) die("a piece: 192^3 in the box, its corner a multiple of 4", l);
        if ((double)TR.P * TR.um / b->um + 2 * TR.M * TR.um / b->um > DQ) die("the piece is too small for --patch", bd);
        snprintf(p, sizeof p, "%s/ph.f32", ld);
        FILE *e = fopen(p, "rb");
        if (!e || fread(ph, 4, K, e) != K) die("cannot read, or too short", p);
        fclose(e), snprintf(p, sizeof p, "%s/n.i8", ld), e = fopen(p, "rb");
        if (!e || fread(ni, 1, 3 * K, e) != 3 * K) die("cannot read, or too short", p);
        fclose(e);
        for (size_t i = 0; i < 3 * K; i++) nn[i] = (float)ni[i] / 127;
        for (int z = 0; z < DQ; z++) for (int q = 0; q < DQ; q++) for (int x = 0; x < DQ; x++) v[((size_t)z * DQ + (size_t)q) * DQ + (size_t)x] = b->u[((z + o[0]) * b->n[1] + q + o[1]) * b->n[2] + x + o[2]];
        sheetj S = {v, nn, ph, m1, w, 56 / b->um};
        pfor(DQ, sheet_slice, &S);
        memcpy(m2, v, 4 * N);
        for (int i = 0; i < 6; i++) smooth(m2, t, DQ, 112 / b->um / sqrt(6));
        boxt one = *b;
        for (int d = 0; d < 3; d++) one.n[d] = DQ, one.m[d] = DQ / 4;
        one.z = xm((size_t)(DQ / 4) * (DQ / 4) * (DQ / 4));
        for (int z = 0, i = 0; z < DQ / 4; z++) for (int q = 0; q < DQ / 4; q++) for (int x = 0; x < DQ / 4; x++, i++) one.z[i] = b->z[((z + o[0] / 4) * b->m[1] + q + o[1] / 4) * b->m[2] + x + o[2] / 4];
        const float unit = b->pap - b->air;
        double base = 0; int ns = 0;
        double sy[AT][3];
        J.v = v, J.m1 = m1, J.m2 = m2, J.w = w, J.u = u, J.unit = unit, J.say = sy;
        for (int at = 0; at < DN; at += AT) {
            const int m = DN - at < AT ? DN - at : AT;
            for (int i = 0; i < m; i++) B[i] = one, B[i].u = u[i];
            J.at = at, pfor(m, depth_window, &J);
            for (int i = 0; i < m; i++) {
                const int c = at + i - 1;
                if (c < 0) {   /* what each place counts: its share of the mean; asked for seams: of the mean at seams less the mean at joints */
                    int q[2] = {0};
                    const double st = TR.um / b->um, a0 = ((double)(DQ - 1) - (double)(TR.P - 1) * st) / 2;
                    for (int j = 0; j < C3; j++) {
                        sel[j] = J.ok[j] > 0 && J.sh[j] > solid;
                        if (TR.ask && sel[j] > 0) { const int lo = cells_lo(); const float h = depth_at(ph, (int64_t[]){DC, DC, DC}, (double[]){a0 + (j / (C * C) + lo) * TR.J * st, a0 + (j / C % C + lo) * TR.J * st, a0 + (j % C + lo) * TR.J * st}); sel[j] = fabsf(h - .5f) < .08f ? 1 : h < .08f || h > .92f ? -1 : 0; }
                        q[0] += sel[j] < 0, q[1] += sel[j] > 0;
                    }
                    ns = TR.ask && (!q[0] || !q[1]) ? 0 : q[0] + q[1];
                    for (int j = 0; j < C3 && ns; j++) sel[j] = sel[j] > 0 ? 1.f / (float)q[1] : sel[j] < 0 ? -1.f / (float)q[0] : 0;
                }
                if (!ns) break;
                nt_step_begin(), nt_out(inner(net(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, TR.P, TR.P, TR.P}, J.x + i * P3))), y), nt_step_end();
                double a = 0;
                for (int j = 0; j < C3; j++) if (sel[j] != 0) a += (double)sel[j] * y[j];
                if (c < 0) { base = a; continue; }
                fprintf(g, "%s\t%s\t%d\t%d\t%.5f\t%.5f\t%.5f\t%.4f\t%.4f\n", strrchr(bd, '/') ? strrchr(bd, '/') + 1 : bd, CHANGES[c / NB], c % NB, ns, base, a, sy[i][0], sy[i][1], sy[i][2]);
            }
            if (!ns) break;
        }
        printf("%s: %d solid places, answer %.2f\n", bd, ns, base), fflush(stdout), free(one.z);
    }
    fclose(f), fclose(g);
    return 0;
}
typedef struct { const boxt **b; double (*at)[3]; float *x, *ok, *sh; int first; } atj;
static void at_window(void *c, int64_t i)   /* a window whose middle answer lies at the place */
{
    const atj *j = c;
    const int64_t P3 = (int64_t)TR.P * TR.P * TR.P, C = cells_n(), C3 = C * C * C;
    const boxt *b = j->b[i];
    double at[3];
    for (int d = 0; d < 3; d++) at[d] = j->at[i][d] - (double)((C / 2 + cells_lo()) * TR.J) * TR.um / b->um;
    rng r = {mix(mix((uint64_t)optd("--seed", 5)) + (uint64_t)(j->first + i))};
    place pl;
    room *R = room_take();
    window(R, b, &r, 0, at, j->x + i * P3, j->ok + i * C3, j->sh + i * C3, &pl), room_give(R);
}
static int cmd_at(const char *list, const char *points, const char *out)
{
    const char *nf = opt("--net", nullptr);
    if (!nf) die("at needs --net", nullptr);
    net_load(nf), geometry(), list_load(list, -1);
    FILE *f = fopen(points, "r"), *g = fopen(out, "w");
    if (!f || !g) die("cannot open", f ? out : points);
    const int B = TR.B, C = cells_n(), C3 = C * C * C, M = ((C / 2) * C + C / 2) * C + C / 2;
    const int64_t P3 = (int64_t)TR.P * TR.P * TR.P;
    const boxt *bx[256];
    double at[256][3];
    if (B > 256) die("--batch: 256 at most", nullptr);
    char (*l)[1024] = xm((size_t)B * 1024), bd[512];
    float *y = xm((size_t)(B * C3) * 4);
    atj J = {bx, at, nt_host_alloc((size_t)(B * P3) * 4), xm((size_t)(B * C3) * 4), xm((size_t)(B * C3) * 4), 0};
    long n = 0, bad = 0;
    for (int m = B; m == B; J.first += B) {
        for (m = 0; m < B && fgets(l[m], 1024, f); m++) {
            int k = 0;
            if (sscanf(l[m], "%511s %lf %lf %lf", bd, &at[m][0], &at[m][1], &at[m][2]) != 4) die("a line of the points is not BOXDIR Z Y X", l[m]);
            while (k < DB.n && strcmp(DB.b[k].path, bd)) k++;
            if (k == DB.n) die("a point in no box of the list", bd);
            bx[m] = &DB.b[k], l[m][strcspn(l[m], "\r\n")] = 0;
        }
        if (!m) break;
        for (int i = m; i < B; i++) bx[i] = bx[0], memcpy(at[i], at[0], sizeof at[0]);
        pfor(B, at_window, &J);
        nt_step_begin(), nt_out(inner(net(nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, TR.P, TR.P, TR.P}, J.x))), y), nt_step_end();
        for (int i = 0; i < m; i++) { const float o = J.ok[i * C3 + M] > 0 ? y[i * C3 + M] : NAN; fprintf(g, "%s\t%.5f\t%.4f\n", l[i], o, J.sh[i * C3 + M]), n++, bad += isnan(o); }
    }
    fclose(f), fclose(g), printf("%ld places, %ld of them without an answer (at the rim, on masked ground, or too little papyrus)\n", n, bad);
    return 0;
}
static int cmd_levels(const char *list, const char *out)   /* the real scans' two levels, for --greys */
{
    list_load(list, -1);
    FILE *f = fopen(out, "w");
    if (!f) die("cannot write", out);
    fprintf(f, "# SCAN AIR PAPYRUS: the two levels by which critic.c reads a scan, from its boxes of a list (critic levels)\n");
    for (int s = 0; s < NSC; s++) if (!SC[s].kind) fprintf(f, "%s\t%.0f\t%.0f\n", SC[s].nm, SC[s].air, SC[s].pap);
    return fclose(f) ? 1 : 0;
}
static int cmd_view(const char *list, const char *out)
{
    const int n = (int)optd("--n", 16);
    TR.B = n + (n & 1), geometry(), list_load(list, -1);
    batch b = batch_new();
    b.seed = TR.seed;
    balance(&b, 200 / TR.B + 1);
    b.step = 0, fill(&b);
    FILE *f = fopen(out, "wb");
    if (!f) die("cannot write", out);
    const size_t N = (size_t)TR.B * (size_t)TR.P * (size_t)TR.P * (size_t)TR.P;
    for (size_t i = 0; i < N; i++) { const float v = 100 + 60 * b.x[i]; fputc(v < 0 ? 0 : v > 255 ? 255 : (int)v, f); }
    fclose(f);
    for (int i = 0; i < TR.B; i++) printf("%d\t%s\t%s\n", i, DB.b[b.box[i]].kind ? "ours" : "real", DB.b[b.box[i]].path);
    return 0;
}
/* the pieces against slow ones, and the reach the geometry claims against the net itself */
static int cmd_selftest(void)
{
    enum { Q = 20 };
    uint8_t *a = xm(Q * Q * Q), *c = xm(Q * Q * Q);
    rng r = {3};
    int bad = 0;
    for (int i = 0; i < Q * Q * Q; i++) a[i] = ru(&r) < .6;
    sums S = {Q, xm(4 * (Q + 1) * (Q + 1) * (Q + 1))};
    sums_of(&S, a);
    for (int k = 0; k < 200; k++) {
        const int s = 1 + (int)(ri(&r) % 9), lo[3] = {(int)(ri(&r) % (uint64_t)(Q - s + 1)), (int)(ri(&r) % (uint64_t)(Q - s + 1)), (int)(ri(&r) % (uint64_t)(Q - s + 1))};
        int32_t w = 0;
        for (int z = 0; z < s; z++) for (int y = 0; y < s; y++) for (int x = 0; x < s; x++) w += a[((lo[0] + z) * Q + lo[1] + y) * Q + lo[2] + x];
        bad += w != sum_in(&S, lo, s);
    }
    printf("%s sums over cubes\n", bad ? "FAIL" : "ok"); int all = bad; bad = 0;
    for (int most = 0; most < 2; most++) {
        memcpy(c, a, Q * Q * Q), reach8(c, &S, 2, most);
        for (int z = 0; z < Q; z++) for (int y = 0; y < Q; y++) for (int x = 0; x < Q; x++) {
            int v = !most;
            for (int d = -2; d <= 2; d++) for (int e = -2; e <= 2; e++) for (int f = -2; f <= 2; f++) {
                const int q[3] = {z + d, y + e, x + f};
                if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] >= Q || q[1] >= Q || q[2] >= Q) continue;
                const int w = a[(q[0] * Q + q[1]) * Q + q[2]];
                v = most ? v | w : v & w;
            }
            bad += c[(z * Q + y) * Q + x] != v;
        }
    }
    printf("%s least and greatest of a neighbourhood\n", bad ? "FAIL" : "ok"), all += bad, bad = 0;
    sw v[400]; double w1 = 0, w2 = 0;
    for (int i = 0; i < 400; i++) v[i] = (sw){(float)(ri(&r) % 50), (float)ru(&r), (int)(ri(&r) & 1)};
    for (int i = 0; i < 400; i++) for (int j = 0; j < 400; j++) if (v[i].y && !v[j].y) { const double w = (double)v[i].w * v[j].w; w2 += w, w1 += w * (v[i].s > v[j].s ? 1 : v[i].s == v[j].s ? .5 : 0); }
    bad = fabs(auc(v, 400) - w1 / w2) > 1e-6;
    printf("%s area under the curve, with weights and ties\n", bad ? "FAIL" : "ok"), all += bad;
    /* the middle answer's gradient by the input is 0 beyond the reach, and is not at it */
    TR.L = (int)optd("--levels", 3), TR.W = 8, TR.P = 2 * ((TR.L == 1 ? 11 : TR.L == 2 ? 21 : TR.L == 3 ? 45 : 93) / 2 + 9), TR.P = (TR.P + 7) / 8 * 8, geometry(), NP.seed = 1, build_params();
    const int P = TR.P, m = P / 2 / TR.J * TR.J, M = P / TR.J;
    const int64_t s5[5] = {1, 1, P, P, P};
    const size_t N = (size_t)P * (size_t)P * (size_t)P;
    float *x = xm(N * 4), *y = xm((size_t)M * (size_t)M * (size_t)M * 4), y0 = 0, far = 0, rim = 0;
    for (int k = 0; k < 7; k++) {   /* 0: as it is; 1 .. 6: all beyond one face of the cube changed, then only the layer at it */
        rng q = {9};
        for (size_t i = 0; i < N; i++) {
            const int c3[3] = {(int)(i / (size_t)(P * P)), (int)(i / (size_t)P) % P, (int)(i % (size_t)P)};
            x[i] = (float)rg(&q);
            if (k && k < 4 && c3[k - 1] > m + TR.H) x[i] = 5;
            if (k == 4 && (c3[0] < m - TR.H || c3[1] < m - TR.H || c3[2] < m - TR.H)) x[i] = -5;
            if (k == 5 && c3[2] == m + TR.H) x[i] += 5;
            if (k == 6 && c3[0] == m - TR.H) x[i] += 5;
        }
        nt_step_begin(), nt_out(net(nt_input(NT_F32, 5, s5, x)), y), nt_step_end();
        const float o = y[((m / TR.J) * M + m / TR.J) * M + m / TR.J];
        if (!k) y0 = o; else if (k < 5) far = fmaxf(far, fabsf(o - y0)); else rim = k == 5 ? fabsf(o - y0) : fminf(rim, fabsf(o - y0));
    }
    bad = !(far < 1e-6f && rim > 0);
    printf("%s an answer sees %d voxels: moved %.1e by what lies beyond, %.1e by the outermost layer\n", bad ? "FAIL" : "ok", 2 * TR.H + 1, far, rim), all += bad;
    return all != 0;
}
int main(int argc, char **argv)
{
    AC = argc, AV = argv, NTH = (int)optd("--threads", 8), NTH = NTH < 1 ? 1 : NTH > 64 ? 64 : NTH;
    if (argc < 2) die("train | score | map | maps | view | depth | at | selftest (see the head of src/critic.c)", nullptr);
    setenv("NWC_TUNE", "0", 0), setenv("NWC_SEARCH", "0", 0), setenv("NWC_GEMM", "bf16", 0), setenv("NWC_PREC", "off", 0);
    qt_init();
    TR.view = view_of(opt("--view", "ct")), TR.L = (int)optd("--levels", TR.view == V_GRAIN ? 1 : 3), TR.half = (int)optd("--half", 0), TR.um = optd("--um", 9.6), TR.guard = optd("--guard", 1) != 0, TR.least = optd("--least", .1), TR.W = (int)optd("--width", 16);
    TR.P = (int)optd("--patch", TR.L == 1 ? 32 : TR.L == 4 ? 128 : 64), TR.B = (int)optd("--batch", TR.L == 4 ? 8 : 32), TR.seed = (uint64_t)optd("--seed", 1);
    if (TR.L < 1 || TR.L > 5 || TR.W < 4) die("--levels 1 .. 5, --width 4 and more", nullptr);
    if (TR.B < 2 || TR.B & 1) die("--batch: an even number", nullptr);
    if ((TR.ask = !strcmp(opt("--ask", "kind"), "seam")) == 0 && strcmp(opt("--ask", "kind"), "kind")) die("--ask kind | seam", nullptr);
    snprintf(TR.plant, sizeof TR.plant, "%s", opt("--plant", ""));
    if (!strcmp(argv[1], "selftest")) return cmd_selftest();
    if (argc < 3) die("too few words", nullptr);
    if (!strcmp(argv[1], "train")) return cmd_train(argv[2]);
    if (!strcmp(argv[1], "score")) return cmd_score(argv[2]);
    if (argc < 4) die("too few words", nullptr);
    if (!strcmp(argv[1], "map")) return cmd_map(argv[2], argv[3]);
    if (!strcmp(argv[1], "maps")) return cmd_maps(argv[2], argv[3]);
    if (!strcmp(argv[1], "view")) return cmd_view(argv[2], argv[3]);
    if (!strcmp(argv[1], "levels")) return cmd_levels(argv[2], argv[3]);
    if (!strcmp(argv[1], "at") && argc > 4) return cmd_at(argv[2], argv[3], argv[4]);
    if (!strcmp(argv[1], "depth") && argc > 4) return cmd_depth(argv[2], argv[3], argv[4]);
    die("no such command", argv[1]);
}
