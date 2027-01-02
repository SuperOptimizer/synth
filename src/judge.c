/* judge.c: is this window of a flattened sheet real, or has our painter drawn it? (docs/judge.md)

     judge ask WINDOWS.tsv FORBIDDEN.tsv LIST.win..      may a painter's critic learn from these windows (BANK@WINDOW a line)? Each is asked anew of the table of forbidden ground, `paint`, a cube round its middle that holds it whatever its tilt. cm2 by scroll
     judge simple LIST [--data DIR --win 640 --n 99 --deal SEED --seed 1 --out FILE --show 24]
                                                         the simple judge: some 190 numbers a window, a linear fit taught on all scrolls but one and asked on that one, each scroll in turn.
         LIST: a line a scroll, SCROLL REAL MADE: two banks whose windows belong together, a window of the one and the same window drawn. MADE may be a fault planted on the real one, coded and decoded once more, as the real one then is too:
         +smooth:S (a blur of S pixels), +phase:W (all that is narrower than W pixels with lost phases, the same spectrum), +shift:Z (layer Z takes the next one's place), +ink (the mean profile of ink pasted on by another window's map), +grey:G (G greys brighter),
         +pack (nothing but the coding, on one side only), +none (nothing, coded on both sides; with --deal the two sides are dealt by lot)

   Banks as in sheet.c (flat2d pack of SuperOptimizer/max). Both kinds must have gone through `sheet make` (the real ones with FROM 0), so that layers, masks, holes and coding are the same. */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zstd.h>
#include "nt.h"
#include "nt_data.h"
#include "../third_party/volcomp/volcomp.h"   /* nwc's */
#include "forbid.h"
#include <zlib.h>
#include "png8.h"

#define PI 3.14159265358979323846
enum { NL = 32, SQ = 128, CH = 5, V3 = 0, V4, ST3, MASK, L0 = 4, LD = 24, MAXF = 400, MAXS = 64 };
static const int64_t MAGIC = 0x3230443254414c46;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("no memory", nullptr); return p; }
static void *xz(size_t n) { void *p = calloc(1, n ? n : 1); if (!p) die("no memory", nullptr); return p; }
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
static inline uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu; return x ^ x >> 31; }
typedef struct { uint64_t s; } rng;
static double ru(rng *r) { r->s += 0x9e3779b97f4a7c15u; return (double)(mix(r->s) >> 11) * 0x1p-53; }
static double rn(rng *r) { return sqrt(-2 * log(1 - ru(r))) * cos(2 * PI * ru(r)); }

/* ---- banks ---- */
typedef struct { char name[512]; int64_t H, W, n, ns, *av, *am; FILE *fv, *fm; pthread_mutex_t mu; int more; char chain[16]; } bank;   /* more: 1 coded once more when read (NAME+pack), 2 the same on another grid (NAME+off) */
static FILE *op(const char *b, const char *e)
{
    char p[1200];
    snprintf(p, sizeof p, "%s.%s", b, e);
    FILE *f = fopen(p, "rb");
    if (!f) die("cannot open", p);
    return f;
}
static bank *bank_open(const char *dir, const char *nm)
{
    bank *b = xz(sizeof *b);
    snprintf(b->name, sizeof b->name, "%s/%s", dir, nm);
    { char *e = strrchr(b->name, '+'); if (e && !strcmp(e, "+pack")) b->more = 1, *e = 0; else if (e && !strcmp(e, "+off")) b->more = 2, *e = 0; else if (e && e[1] == 'c') snprintf(b->chain, sizeof b->chain, "%s", e + 2), *e = 0; }
    FILE *x = op(b->name, "idx");
    int64_t h[6];
    if (fread(h, 8, 6, x) != 6 || h[0] != MAGIC) die("not a bank", b->name);
    b->H = h[1], b->W = h[2], b->n = h[3], b->ns = b->H * b->W / (SQ * SQ), b->av = xm(8 * (size_t)(h[4] + 1)), b->am = xm(8 * (size_t)(h[5] + 1));
    if (fread(b->av, 8, (size_t)h[4] + 1, x) != (size_t)h[4] + 1 || fread(b->am, 8, (size_t)h[5] + 1, x) != (size_t)h[5] + 1) die("not whole", b->name);
    fclose(x), b->fv = op(b->name, "vc"), b->fm = op(b->name, "mz"), pthread_mutex_init(&b->mu, nullptr);
    return b;
}
static void take(bank *b, FILE *f, int64_t at, int64_t n, uint8_t *o)
{
    pthread_mutex_lock(&b->mu);
    const int bad = fseeko(f, at, SEEK_SET) || fread(o, 1, (size_t)n, f) != (size_t)n;
    pthread_mutex_unlock(&b->mu);
    if (bad) die("cannot read", b->name);
}
/* Real windows have been coded twice (the painter's bank, then the pack after `sheet make`), drawn ones once. So a drawn bank is named NAME+pack, and a list that forgets it is refused */
static void same_chain(const char *made) { if (*made == '+' || *made == '.' || !strncmp(made, "real", 4) || strstr(made, "+pack")) return; die("drawn windows are coded once, real ones twice: write NAME+pack for", made); }
static uint8_t *maps_of(bank *b, int64_t i)   /* [CH][H][W] */
{
    uint8_t *m = xm((size_t)(b->H * b->W * CH)), *t = xm(2 * CH * SQ * SQ), *q = xm(CH * SQ * SQ);
    for (int64_t s = 0; s < b->ns; s++) {
        const int64_t k = i * b->ns + s, y0 = s / (b->W / SQ) * SQ, x0 = s % (b->W / SQ) * SQ, n = b->am[k + 1] - b->am[k];
        take(b, b->fm, b->am[k], n, t);
        if (ZSTD_decompress(q, CH * SQ * SQ, t, (size_t)n) != CH * SQ * SQ) die("a square of maps is broken", b->name);
        for (int64_t h = 0; h < CH; h++) for (int64_t y = 0; y < SQ; y++) memcpy(m + (h * b->H + y0 + y) * b->W + x0, q + (h * SQ + y) * SQ, SQ);
    }
    free(t), free(q);
    return m;
}
static void recode(uint8_t *, int64_t, int64_t);
static uint8_t *layers_of(bank *b, int64_t i)   /* [H][W][NL] */
{
    uint8_t *v = xm((size_t)(b->H * b->W * NL)), *t = xm(VOLCOMP_ENCODE_BOUND), *c = xm(128 * 128 * 128);
    int64_t have = -1;
    for (int64_t s = 0; s < b->ns; s++) {
        const int64_t k = i * b->ns + s, q = k / 4, y0 = s / (b->W / SQ) * SQ, x0 = s % (b->W / SQ) * SQ;
        if (q != have) {
            const int64_t n = b->av[q + 1] - b->av[q];
            take(b, b->fv, b->av[q], n, t);
            if (volcomp_decode(t, (size_t)n, c, 128 * 128 * 128)) die("a chunk is broken", b->name);
            have = q;
        }
        for (int64_t y = 0; y < SQ; y++) for (int64_t x = 0; x < SQ; x++) memcpy(v + ((y0 + y) * b->W + x0 + x) * NL, c + (y * 128 + x) * 128 + k % 4 * NL, NL);
    }
    free(t), free(c);
    for (const char *k = b->chain; *k; k++) {   /* NAME+cfz: coded once with all layers, then once with the outer ones empty, as `sheet make` leaves them */
        if (*k == 'z') for (int64_t i = 0; i < b->H * b->W; i++) memset(v + i * NL, 0, L0), memset(v + i * NL + L0 + LD, 0, NL - L0 - LD);
        recode(v, b->H, b->W);
    }
    if (b->more == 1) recode(v, b->H, b->W);
    if (b->more == 2) {   /* the window moved round by 5 pixels each way, coded, moved back */
        const int64_t H = b->H, W = b->W; uint8_t *u = xm((size_t)(H * W * NL));
        for (int way = 0; way < 2; way++) { for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < W; x++) { uint8_t *p = v + (y * W + x) * NL, *q = u + ((y + 5) % H * W + (x + 5) % W) * NL; if (way) memcpy(p, q, NL); else memcpy(q, p, NL); } if (!way) recode(u, H, W); }
        free(u);
    }
    return v;
}
static void recode(uint8_t *v, int64_t H, int64_t W)   /* coded and decoded as `flat2d pack` does it, four squares a chunk, step 1 */
{
    uint8_t *c = xz(128 * 128 * 128), *e = xm(VOLCOMP_ENCODE_BOUND);
    const int64_t ns = H * W / (SQ * SQ);
    for (int64_t s = 0; s < ns; s += 4) {
        memset(c, 0, 128 * 128 * 128);
        for (int way = 0; way < 2; way++) {
            for (int64_t k = s; k < s + 4 && k < ns; k++) for (int64_t y = 0; y < SQ; y++) for (int64_t x = 0; x < SQ; x++) {
                uint8_t *a = v + ((k / (W / SQ) * SQ + y) * W + k % (W / SQ) * SQ + x) * NL, *b = c + (y * 128 + x) * 128 + (k - s) * NL;
                if (way) memcpy(a, b, NL); else memcpy(b, a, NL);
            }
            size_t n;
            if (!way && (volcomp_encode(c, 1, e, VOLCOMP_ENCODE_BOUND, &n) || volcomp_decode(e, n, c, 128 * 128 * 128))) die("volcomp", nullptr);
        }
    }
    free(c), free(e);
}
static inline float mean3(const uint8_t *m, int64_t P, int64_t i) { return ((float)m[V3 * P + i] + (float)m[V4 * P + i] + (float)m[ST3 * P + i] - 3) / 762; }

/* ---- may it be learnt from? ---- */
typedef struct { char key[96], scroll[48], scan[40]; double um, f, at[3], cm2, ink; } place;
static int by_key(const void *a, const void *b) { return strcmp(((const place *)a)->key, ((const place *)b)->key); }
static int cmd_ask(int n, char **v)
{
    FILE *f = fopen(v[0], "r");
    const char *e = fb_load(v[1]);
    char l[2048];
    if (!f) die("cannot open", v[0]);
    if (e) die(e, v[1]);
    place *P = nullptr;
    int64_t np = 0, cap = 0;
    while (fgets(l, sizeof l, f)) {
        char *w[24]; int k = 0;
        l[strcspn(l, "\r\n")] = 0;
        for (char *p = l; p && k < 24; k++) { w[k] = p; if ((p = strchr(p, '\t'))) *p++ = 0; }
        if (k < 20 || !strcmp(w[0], "bank")) continue;
        if (np == cap && !(P = realloc(P, sizeof *P * (size_t)(cap = cap ? 2 * cap : 4096)))) die("no memory", nullptr);
        place *q = &P[np++];
        char *sl = strrchr(w[6], '/');
        snprintf(q->key, sizeof q->key, "%s@%s", w[0], w[1]), snprintf(q->scroll, sizeof q->scroll, "%s", w[2]), snprintf(q->scan, sizeof q->scan, "%.14s", w[6]);
        q->um = atof(w[7]), q->f = sl ? exp2(atoi(sl + 1)) : 1, q->cm2 = atof(w[18]), q->ink = atof(w[19]);
        for (int d = 0; d < 3; d++) q->at[d] = atof(w[15 + d]) * q->f;
    }
    fclose(f), qsort(P, (size_t)np, sizeof *P, by_key);
    printf("list\twindows\tfree\trefused\tcm2 free\tcm2 ink\twhy\n");
    int bad = 0;
    for (int i = 2; i < n && strncmp(v[i], "--", 2); i++) {
        if (!(f = fopen(v[i], "r"))) die("cannot open", v[i]);
        int nw = 0, no = 0; double cm = 0, ink = 0; const char *why = "";
        while (fscanf(f, " %95s", l) == 1) {
            place k, *q;
            snprintf(k.key, sizeof k.key, "%.95s", l), nw++;
            if (!(q = bsearch(&k, P, (size_t)np, sizeof *P, by_key))) { no++, why = "a window the table of windows does not name"; continue; }
            const double h = 320 * 9.362 / q->um * q->f + 20, lo[3] = {q->at[0] - h, q->at[1] - h, q->at[2] - h}, hi[3] = {q->at[0] + h, q->at[1] + h, q->at[2] + h};
            const char *a = fb_ask("paint", q->scroll, q->scan, lo, hi);
            if (a) no++, why = a; else cm += q->cm2, ink += q->cm2 * q->ink;
        }
        fclose(f), bad += no;
        printf("%s\t%d\t%d\t%d\t%.1f\t%.2f\t%s\n", v[i], nw, nw - no, no, cm, ink, why);
    }
    return bad ? 3 : 0;
}

/* ---- faults planted on purpose ---- */
static void fft(double *a, int64_t n, int64_t st, double *t, int sgn)   /* complex, in place; n = 5 x 2^k */
{
    if (n % 2) {
        double o[2 * 8];
        for (int64_t k = 0; k < n; k++) { double re = 0, im = 0; for (int64_t j = 0; j < n; j++) { const double w = sgn * 2 * PI * (double)(j * k % n) / (double)n, c = cos(w), s = sin(w); re += a[2 * j * st] * c - a[2 * j * st + 1] * s, im += a[2 * j * st] * s + a[2 * j * st + 1] * c; } o[2 * k] = re, o[2 * k + 1] = im; }
        for (int64_t k = 0; k < n; k++) a[2 * k * st] = o[2 * k], a[2 * k * st + 1] = o[2 * k + 1];
        return;
    }
    const int64_t h = n / 2;
    fft(a, h, 2 * st, t, sgn), fft(a + 2 * st, h, 2 * st, t, sgn);
    const double wr = cos(sgn * 2 * PI / (double)n), wi = sin(sgn * 2 * PI / (double)n);
    double c = 1, s = 0;
    for (int64_t k = 0; k < h; k++) {
        const double *e = a + 4 * k * st, *o = e + 2 * st, re = o[0] * c - o[1] * s, im = o[0] * s + o[1] * c, q = c * wr - s * wi;
        t[2 * k] = e[0] + re, t[2 * k + 1] = e[1] + im, t[2 * (k + h)] = e[0] - re, t[2 * (k + h) + 1] = e[1] - im, s = c * wi + s * wr, c = q;
    }
    for (int64_t k = 0; k < n; k++) a[2 * k * st] = t[2 * k], a[2 * k * st + 1] = t[2 * k + 1];
}
static void fft2(double *a, int64_t N, int sgn)
{
    double *t = xm(16 * (size_t)N), *c = xm(16 * (size_t)N);
    for (int64_t y = 0; y < N; y++) fft(a + 2 * y * N, N, 1, t, sgn);
    for (int64_t x = 0; x < N; x++) { for (int64_t y = 0; y < N; y++) c[2 * y] = a[2 * (y * N + x)], c[2 * y + 1] = a[2 * (y * N + x) + 1]; fft(c, N, 1, t, sgn); for (int64_t y = 0; y < N; y++) a[2 * (y * N + x)] = c[2 * y], a[2 * (y * N + x) + 1] = c[2 * y + 1]; }
    free(t), free(c);
}
static uint8_t put(double g) { return (uint8_t)(g < 1 ? 1 : g > 255 ? 255 : lrint(g)); }
static void plant(uint8_t *v, const uint8_t *m, int64_t H, int64_t W, const char *what, uint64_t seed)
{
    char k[32]; double a = 0;
    const int64_t P = H * W;
    if (sscanf(what, "+%31[a-z]:%lf", k, &a) < 1) die("what fault is that?", what);
    rng r = {mix(seed * 7919 + 5)};
    if (!strcmp(k, "pack") || !strcmp(k, "none")) return;
    if (!strcmp(k, "cut")) {   /* threads along rows are broken every `a` pixels or so: the piece is moved up or down by 8 to 24, over 12 pixels one piece passes into the other with the spread kept */
        uint8_t *o = xm((size_t)(P * NL)); memcpy(o, v, (size_t)(P * NL));
        const int64_t L = (int64_t)a, at = (int64_t)(ru(&r) * a); int dy[256]; for (int i = 0; i < 256; i++) dy[i] = (ru(&r) < .5 ? -1 : 1) * (8 + (int)(ru(&r) * 17));
        for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < W; x++) {
            const int64_t q = (x + at) / L, e = (x + at) % L; const double t = e < 12 && q ? (e + .5) / 12 : 1, c1 = sin(t * PI / 2), c0 = cos(t * PI / 2);
            int64_t ya = y + dy[q & 255], yb = y + dy[(q - 1) & 255]; ya = ya < 0 ? -ya : ya >= H ? 2 * H - 2 - ya : ya, yb = yb < 0 ? -yb : yb >= H ? 2 * H - 2 - yb : yb;
            for (int z = 0; z < NL; z++) { const int64_t i = (y * W + x) * NL + z; const int A = o[(ya * W + x) * NL + z], B = o[(yb * W + x) * NL + z]; if (v[i]) v[i] = t >= 1 || !A || !B ? (uint8_t)(A ? A : B ? B : v[i]) : put(115 + c1 * (A - 115) + c0 * (B - 115)); }
        }
        free(o); return;
    }
    if (!strcmp(k, "grey")) { for (int64_t i = 0; i < P * NL; i++) if (v[i]) v[i] = put(v[i] + a); return; }
    if (!strcmp(k, "shift")) { const int z = (int)a; for (int64_t i = 0; i < P; i++) if (v[i * NL + z] && v[i * NL + z + 1]) v[i * NL + z] = v[i * NL + z + 1]; return; }
    if (!strcmp(k, "ink")) {   /* what ink adds to the grey in the mean: some four layers at the written face, 7 to 9 greys; darker just below and above */
        static const double g[NL] = {[10] = -1, [11] = -2, [12] = 1, [13] = 6, [14] = 8, [15] = 8, [16] = 5, [17] = -1, [18] = -2};
        for (int64_t i = 0; i < P; i++) if (m[MASK * P + i] && m[i] && mean3(m, P, i) > .5f) for (int z = 10; z < 19; z++) if (v[i * NL + z]) v[i * NL + z] = put(v[i * NL + z] + g[z]);
        return;
    }
    if (!strcmp(k, "smooth")) {
        float w[9], t = 0; for (int i = -4; i <= 4; i++) t += w[i + 4] = (float)exp(-.5 * i * i / (a * a));
        float *b = xm(4 * (size_t)P), *c = xm(4 * (size_t)P);
        for (int z = L0; z < L0 + LD; z++) {
            for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < W; x++) { float q = 0; for (int i = -4; i <= 4; i++) { const int64_t j = x + i < 0 ? 0 : x + i >= W ? W - 1 : x + i; const uint8_t g = v[(y * W + j) * NL + z]; q += w[i + 4] * (g ? g : v[(y * W + x) * NL + z]); } b[y * W + x] = q / t; }
            for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < W; x++) { float q = 0; for (int i = -4; i <= 4; i++) { const int64_t j = y + i < 0 ? 0 : y + i >= H ? H - 1 : y + i; const float g = b[j * W + x]; q += w[i + 4] * (g > 0 ? g : b[y * W + x]); } c[y * W + x] = q / t; }
            for (int64_t i = 0; i < P; i++) if (v[i * NL + z]) v[i * NL + z] = put(c[i]);
        }
        free(b), free(c);
        return;
    }
    if (!strcmp(k, "phase")) {   /* the picture is mirrored at its edges, so that they add nothing; one set of phases for all layers, so that the layers go together as before */
        const int64_t N = 2 * H;
        if (H != W) die("phase: square windows", nullptr);
        double *f = xm(16 * (size_t)(N * N)), *e = xm(16 * (size_t)(N * N));
        for (int64_t i = 0; i < N * N; i++) e[2 * i] = rn(&r), e[2 * i + 1] = 0;
        fft2(e, N, -1);
        for (int64_t i = 0; i < N * N; i++) { const double q = hypot(e[2 * i], e[2 * i + 1]) + 1e-30; e[2 * i] /= q, e[2 * i + 1] /= q; }
        for (int z = L0; z < L0 + LD; z++) {
            double s = 0, n = 1e-9;
            for (int64_t i = 0; i < P; i++) if (v[i * NL + z]) s += v[i * NL + z], n++;
            for (int64_t y = 0; y < N; y++) for (int64_t x = 0; x < N; x++) { const uint8_t g = v[((y < H ? y : N - 1 - y) * W + (x < W ? x : N - 1 - x)) * NL + z]; f[2 * (y * N + x)] = g ? g : s / n, f[2 * (y * N + x) + 1] = 0; }
            fft2(f, N, -1);
            for (int64_t y = 0; y < N; y++) for (int64_t x = 0; x < N; x++) {
                const double ky = (double)(y < H ? y : N - y) / (double)N, kx = (double)(x < W ? x : N - x) / (double)N;
                if (hypot(ky, kx) * a < 1) continue;
                double *q = f + 2 * (y * N + x), *w = e + 2 * (y * N + x);
                const double re = q[0] * w[0] - q[1] * w[1]; q[1] = q[0] * w[1] + q[1] * w[0], q[0] = re;
            }
            fft2(f, N, 1);
            for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < W; x++) if (v[(y * W + x) * NL + z]) v[(y * W + x) * NL + z] = put(f[2 * (y * N + x)] / (double)(N * N));
        }
        free(f), free(e);
        return;
    }
    die("what fault is that?", what);
}

/* ---- the numbers of a window ---- */
static char FN[MAXF][64], FG[MAXF][12];
static int NF;
typedef struct { float *a; uint8_t *k; int64_t H, W; } pic;   /* a picture and where it is known */
#define SAY(g_, x_, ...) do { char q_[64]; snprintf(q_, sizeof q_, __VA_ARGS__); if (nf == MAXF) die("too many numbers", nullptr); if (names) snprintf(FN[nf], 64, "%s", q_), snprintf(FG[nf], 12, "%s", g_); o[nf++] = (float)(x_); } while (0)
static pic slab(const uint8_t *v, int64_t S, int64_t T, int64_t y0, int64_t x0, int a, int b)   /* mean of layers a .. b */
{
    pic p = {xm(4 * (size_t)(T * T)), xm((size_t)(T * T)), T, T};
    for (int64_t y = 0; y < T; y++) for (int64_t x = 0; x < T; x++) { int s = 0, k = 1; for (int z = a; z <= b; z++) { const int g = v[((y0 + y) * S + x0 + x) * NL + z]; s += g, k &= g > 0; } p.a[y * T + x] = (float)s / (float)(b - a + 1), p.k[y * T + x] = (uint8_t)k; }
    return p;
}
static pic box(const pic *p, int64_t ny, int64_t nx)   /* means over ny x nx cells, the cell beginning at the pixel; known if nine tenths of it is */
{
    const int64_t H = p->H, W = p->W;
    double *s = xz(8 * (size_t)((H + 1) * (W + 1))); int32_t *n = xz(4 * (size_t)((H + 1) * (W + 1)));
    for (int64_t y = 0; y < H; y++) { double a = 0; int32_t c = 0; for (int64_t x = 0; x < W; x++) { if (p->k[y * W + x]) a += p->a[y * W + x], c++; s[(y + 1) * (W + 1) + x + 1] = s[y * (W + 1) + x + 1] + a, n[(y + 1) * (W + 1) + x + 1] = n[y * (W + 1) + x + 1] + c; } }
    pic q = {xz(4 * (size_t)(H * W)), xz((size_t)(H * W)), H, W};
    for (int64_t y = 0; y + ny <= H; y++) for (int64_t x = 0; x + nx <= W; x++) {
        const int64_t i = y * (W + 1) + x, j = (y + ny) * (W + 1) + x;
        const int32_t c = n[j + nx] - n[i + nx] - n[j] + n[i];
        if (10 * c >= 9 * ny * nx) q.k[y * W + x] = 1, q.a[y * W + x] = (float)((s[j + nx] - s[i + nx] - s[j] + s[i]) / c);
    }
    free(s), free(n);
    return q;
}
static void drop(pic p) { free(p.a), free(p.k); }
static double moments(const pic *p, double *sk, double *ku)
{
    double n = 0, m = 0, a = 0, b = 0, c = 0;
    for (int64_t i = 0; i < p->H * p->W; i++) if (p->k[i]) n++, m += p->a[i];
    m /= n + 1e-9;
    for (int64_t i = 0; i < p->H * p->W; i++) if (p->k[i]) { const double d = p->a[i] - m; a += d * d, b += d * d * d, c += d * d * d * d; }
    a /= n + 1e-9, b /= n + 1e-9, c /= n + 1e-9, a += 1e-6;
    if (sk) *sk = b / pow(a, 1.5);
    if (ku) *ku = c / (a * a);
    return a;
}
static pic diff(const pic *p, int64_t dy, int64_t dx)   /* a(x) - a(x + d) */
{
    pic q = {xz(4 * (size_t)(p->H * p->W)), xz((size_t)(p->H * p->W)), p->H, p->W};
    for (int64_t y = 0; y + dy < p->H; y++) for (int64_t x = 0; x + dx < p->W; x++) { const int64_t i = y * p->W + x, j = i + dy * p->W + dx; if (p->k[i] && p->k[j]) q.k[i] = 1, q.a[i] = p->a[i] - p->a[j]; }
    return q;
}
static pic fine(const pic *p, int64_t w)   /* less all that is wider than w */
{
    pic b = box(p, w, w), q = {xz(4 * (size_t)(p->H * p->W)), xz((size_t)(p->H * p->W)), p->H, p->W};
    const int64_t h = w / 2;
    for (int64_t y = 0; y + w <= p->H; y++) for (int64_t x = 0; x + w <= p->W; x++) { const int64_t i = (y + h) * p->W + x + h, j = y * p->W + x; if (p->k[i] && b.k[j]) q.k[i] = 1, q.a[i] = p->a[i] - b.a[j]; }
    drop(b);
    return q;
}
static double like(const pic *p, const pic *q, int64_t dy, int64_t dx)   /* correlation of p with q moved on */
{
    double n = 1e-9, a = 0, b = 0, aa = 1e-6, bb = 1e-6, ab = 0;
    for (int64_t y = 0; y + dy < p->H; y++) for (int64_t x = 0; x + dx < p->W; x++) { const int64_t i = y * p->W + x, j = i + dy * p->W + dx; if (p->k[i] && q->k[j]) n++, a += p->a[i], b += q->a[j], aa += (double)p->a[i] * p->a[i], bb += (double)q->a[j] * q->a[j], ab += (double)p->a[i] * q->a[j]; }
    return (ab - a * b / n) / sqrt((aa - a * a / n + 1e-6) * (bb - b * b / n + 1e-6));
}
/* lines: threads that the eye follows drift sideways, so the same row further on is the wrong place to look. g: detail narrower than 17 pixels, averaged over 24 along the thread.
   kept: the profile across (48 pixels) against the one L further on, at the best shift of up to 3 + L / 16; less what the best shift finds in a place 100 pixels aside, where no thread is shared.
   followed: from a ridge (light or dark, over one spread) step by step, one pixel aside at most a step of 8, until it is weaker than a quarter of a spread */
static double best(const pic *g, int w, int64_t y, int64_t x, int64_t y2, int64_t x2, int S)
{
    const int64_t W = g->W; double top = -2;
    for (int s = -S; s <= S; s++) {
        double a = 0, b = 0, aa = 1e-6, bb = 1e-6, ab = 0;
        for (int k = 0; k < 48; k++) { const int64_t i = w ? x * W + y + k : (y + k) * W + x, j = w ? x2 * W + y2 + s + k : (y2 + s + k) * W + x2; if (!g->k[i] || !g->k[j]) return -2; const double p = g->a[i], q = g->a[j]; a += p, b += q, aa += p * p, bb += q * q, ab += p * q; }
        const double c = (ab - a * b / 48) / sqrt((aa - a * a / 48) * (bb - b * b / 48)); if (c > top) top = c;
    }
    return top;
}
static double kept(const pic *g, int w, int64_t L)
{
    const int S = 3 + (int)(L / 16); const int64_t T = g->H; double s = 0, n = 0;
    for (int64_t y = S; y + 48 + S <= T; y += 24) for (int64_t x = 0; x + L < T; x += 32) {
        const int64_t o = y + 100 + 48 + S <= T ? y + 100 : y - 100; if (o < S) continue;
        const double a = best(g, w, y, x, y, x + L, S), b = best(g, w, y, x, o, x + L, S); if (a > -2 && b > -2) s += a - b, n++;
    }
    return n ? s / n : 0;
}
static void followed(const pic *g, int w, double *mean, double *far)
{
    const int64_t T = g->H, W = g->W; const double sd = sqrt(moments(g, nullptr, nullptr)); double n = 0, s = 0, f = 0;
    #define G_(y_, x_) (w ? (g->k[(x_) * W + (y_)] ? g->a[(x_) * W + (y_)] : 0) : g->k[(y_) * W + (x_)] ? g->a[(y_) * W + (x_)] : 0)
    for (int64_t x0 = 0; x0 <= T / 2; x0 += 64) for (int64_t y0 = 1; y0 + 1 < T; y0++) for (int u = -1; u < 2; u += 2) {
        const double v = u * G_(y0, x0); if (v < sd || v <= u * G_(y0 - 1, x0) || v < u * G_(y0 + 1, x0)) continue;
        int64_t y = y0, x = x0;
        while (x + 8 < T) { int64_t at = y; double m = -1e9; for (int64_t k = y - 1; k <= y + 1; k++) if (k >= 0 && k < T && u * G_(k, x + 8) > m) m = u * G_(k, x + 8), at = k; if (m < .25 * sd) break; y = at, x += 8; }
        n++, s += (double)(x - x0), f += x - x0 >= T / 4;
    }
    #undef G_
    *mean = n ? s / n : 0, *far = n ? f / n : 0;
}
/* strong: what the eye does: the mean of the detail along straight lines of L pixels, at the best of 13 slopes (up to 12 pixels aside over the line), over the spread of the detail; the line that one place in Q reaches */
static int by_f(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static void strong(const pic *h, int w, int64_t L, double *q90, double *q99)
{
    pic m = w ? box(h, 4, 1) : box(h, 1, 4); const int64_t T = h->H, W = h->W, K = L / 4; const double sd = sqrt(moments(h, nullptr, nullptr));
    float *o = xm(4 * (size_t)(T * (T / 32 + 1))); int64_t n = 0;
    for (int64_t x = 0; x + L + 4 <= T; x += 32) for (int64_t y = 12; y + 12 < T; y++) {
        double top = 0; int whole = 1;
        for (int s = -12; s <= 12 && whole; s += 2) {
            double a = 0;
            for (int64_t k = 0; k < K; k++) { const int64_t yy = y + lrint((double)s * ((double)k / (double)(K - 1) - .5)), xx = x + 4 * k, i = w ? xx * W + yy : yy * W + xx; if (!m.k[i]) { whole = 0; break; } a += m.a[i]; }
            a = fabs(a) / (double)K / sd; if (a > top) top = a;
        }
        if (whole) o[n++] = (float)top;
    }
    drop(m);
    qsort(o, (size_t)n, 4, by_f);
    *q90 = n > 50 ? o[n * 9 / 10] : 0, *q99 = n > 50 ? o[n * 99 / 100] : 0;
    free(o);
}
static int numbers(const uint8_t *v, int64_t S, int64_t T, int64_t y0, int64_t x0, float *o, int names)
{
    int nf = 0;
    for (int z = L0; z < L0 + LD; z++) {   /* greys by layer */
        double n = 1e-9, a = 0, b = 0;
        for (int64_t y = y0; y < y0 + T; y++) for (int64_t x = x0; x < x0 + T; x++) { const double g = v[(y * S + x) * NL + z]; if (g > 0) n++, a += g, b += g * g; }
        a /= n;
        SAY("mean", a, "mean grey, layer %d", z); SAY("spread", sqrt(fmax(b / n - a * a, 0)), "spread of grey, layer %d", z);
    }
    for (int g = 0; g < 3; g++) {
        int64_t h[256] = {}, n = 0, c = 0; const int a = (const int[]){6, 12, 18}[g]; int q = 0;
        for (int64_t y = y0; y < y0 + T; y++) for (int64_t x = x0; x < x0 + T; x++) for (int z = a; z < a + 4; z++) { const uint8_t k = v[(y * S + x) * NL + z]; if (k) h[k]++, n++; }
        static const double Q[5] = {.01, .05, .5, .95, .99}; double p[5] = {};
        for (int k = 1; k < 256 && q < 5; k++) { c += h[k]; while (q < 5 && (double)c >= Q[q] * (double)n) p[q++] = k; }
        for (q = 0; q < 5; q++) if (q != 2) SAY("tails", p[q] - p[2], "grey at %g %% less the middle, layers %d-%d", 100 * Q[q], a, a + 3);
    }
    pic D[LD];
    for (int z = 0; z < LD; z++) { pic p = slab(v, S, T, y0, x0, L0 + z, L0 + z); D[z] = fine(&p, 13), drop(p); }
    for (int d = 1; d <= 4; d *= 2) for (int a = 6; a <= 18; a += 6) { double s = 0; for (int z = a; z < a + 4; z++) s += like(&D[z - L0], &D[z + d - L0], 0, 0) / 4; SAY("depth", s, "likeness of layers %d apart, %d-%d", d, a, a + 3); }
    for (int z = 0; z < LD; z++) drop(D[z]);
    static const int R[3][2] = {{6, 9}, {12, 15}, {17, 20}};
    for (int g = 0; g < 3; g++) {   /* three slabs: deep in the sheet, under the written face, just over it */
        pic p = slab(v, S, T, y0, x0, R[g][0], R[g][1]);
        const int a = R[g][0], b = R[g][1];
        for (int64_t s = 1; s <= 64 && 4 * s <= T; s *= 2) {   /* spectrum: differences of neighbouring means of s pixels */
            pic bx = box(&p, 1, s), by = box(&p, s, 1), dx = diff(&bx, 0, s), dy = diff(&by, s, 0);
            SAY("spectrum", log(moments(&dx, nullptr, nullptr)), "power along rows, %d px, layers %d-%d", (int)s, a, b); SAY("spectrum", log(moments(&dy, nullptr, nullptr)), "power along columns, %d px, layers %d-%d", (int)s, a, b);
            drop(bx), drop(by), drop(dx), drop(dy);
        }
        for (int64_t s = 1; s <= 16; s *= 2) {   /* shapes: how unlike chance */
            pic bs = box(&p, s, s), f = fine(&bs, 4 * s + 1); double sk, ku;
            moments(&f, &sk, &ku); SAY("shape", sk, "lean of detail, %d px, layers %d-%d", (int)s, a, b); SAY("shape", log(ku), "tails of detail, %d px, layers %d-%d", (int)s, a, b);
            drop(bs), drop(f);
        }
        pic f = fine(&p, 7);
        for (int k = 0; k < 4; k++) { const int64_t l = (const int[]){16, 48, 200, 500}[k]; if (l + 64 > T) break; SAY("reach", like(&f, &f, 0, l), "likeness %d px on along rows, layers %d-%d", (int)l, a, b); SAY("reach", like(&f, &f, l, 0), "likeness %d px on along columns, layers %d-%d", (int)l, a, b); }
        for (int w = 0; w < 2; w++) for (int k = 0; k < 4; k++) {   /* threads: what is left of a thin line's contrast when it is averaged along itself */
            const int64_t l = (const int[]){8, 32, 128, 400}[k];
            if (l + 64 > T) break;
            pic m = w ? box(&f, l, 1) : box(&f, 1, l);
            SAY("threads", log(moments(&m, nullptr, nullptr) / moments(&f, nullptr, nullptr) * (double)l), "threads along %s, %d px, layers %d-%d", w ? "columns" : "rows", (int)l, a, b);
            drop(m);
        }
        { pic h = fine(&p, 17);
          for (int w = 0; w < 2; w++) {
            pic m = w ? box(&h, 24, 1) : box(&h, 1, 24); const char *wh = w ? "columns" : "rows"; double me, fa;
            for (int k = 0; k < 4; k++) { const int64_t l = (const int[]){54, 107, 214, 428}[k]; if (l + 64 > T) break; SAY("lines", kept(&m, w, l), "threads kept along %s, %.1f mm on, layers %d-%d", wh, (double)l * 9.362e-3, a, b); }
            followed(&m, w, &me, &fa); SAY("lines", log(me + 8), "threads followed along %s, length (log px), layers %d-%d", wh, a, b); SAY("lines", fa, "threads followed along %s over a quarter window, layers %d-%d", wh, a, b);
            for (int k = 0; k < 3; k++) { const int64_t l = (const int[]){107, 214, 428}[k]; double p, q; if (l + 64 > T) break; strong(&h, w, l, &p, &q); SAY("strong", p, "line in 10, %.0f mm along %s, layers %d-%d", (double)l * 9.362e-3, wh, a, b); SAY("strong", q, "line in 100, %.0f mm along %s, layers %d-%d", (double)l * 9.362e-3, wh, a, b); }
            drop(m);
          }
          drop(h); }
        drop(f), drop(p);
    }
    for (int i = 0; i < nf; i++) if (!isfinite(o[i])) o[i] = 0;
    if (names) NF = nf;
    return nf;
}

static void matched(uint8_t *u, const uint8_t *v, int64_t P)   /* --match: layer by layer the made window gets the real one's greys: the same histogram, ranks as they were. What is told apart then is no matter of contrast */
{
    for (int z = L0; z < L0 + LD; z++) {
        int64_t a[256] = {}, b[256] = {}, na = 0, nb = 0; double lo[256], hi[256];
        for (int64_t i = 0; i < P; i++) { const uint8_t x = u[i * NL + z], y = v[i * NL + z]; if (x && y) a[x]++, b[y]++, na++, nb++; }
        if (!na) continue;
        int64_t c = 0; for (int g = 0; g < 256; g++) lo[g] = (double)c, c += a[g], hi[g] = (double)c;
        int64_t cb[257] = {}; for (int g = 0; g < 256; g++) cb[g + 1] = cb[g] + b[g];
        for (int64_t i = 0; i < P; i++) { const uint8_t x = u[i * NL + z]; if (!x) continue; const double r = lo[x] + (hi[x] - lo[x]) * (double)(mix((uint64_t)i * 64 + (uint64_t)z) >> 11) * 0x1p-53; int l = 0, h = 255; while (l < h) { const int m = (l + h) / 2; if ((double)cb[m + 1] > r) h = m; else l = m + 1; } u[i * NL + z] = (uint8_t)(l ? l : 1); }
    }
}

/* --sound X: only places that are whole papyrus on BOTH sides, the real and the made one: at most the share X of cells of 8 x 8 pixels and four layers (6 to 17) holds no papyrus, their mean nearer to the scan's air than to its papyrus. GREYS (--data's greys.tsv): SCROLL AIR PAPYRUS, as the painter measured them */
static double airy(const uint8_t *v, int64_t W, int64_t y0, int64_t x0, int64_t T, double mid)
{
    int64_t k = 0, m = 0;
    for (int64_t y = y0; y + 8 <= y0 + T; y += 8) for (int64_t x = x0; x + 8 <= x0 + T; x += 8) for (int z = 6; z < 18; z += 4) { int s = 0, q = 0; for (int i = 0; i < 64; i++) for (int l = z; l < z + 4; l++) { const uint8_t g = v[((y + i / 8) * W + x + i % 8) * NL + l]; s += g, q += g > 0; } m++, k += q < 200 || s < mid * q; }
    return (double)k / (double)(m + !m);
}
static double middle(const char *dir, const char *nm)
{
    char p[600], s[64]; double a, b; snprintf(p, sizeof p, "%s/greys.tsv", dir);
    FILE *f = fopen(p, "r"); if (!f) die("cannot open", p);
    while (fscanf(f, " %63s %lf %lf", s, &a, &b) == 3) if (!strcmp(s, nm)) { fclose(f); return (a + b) / 2; }
    die("no greys of", nm);
}

/* ---- the simple judge ---- */
typedef struct { int s, w, made; } row;
static struct { int ns, n; char nm[MAXS][48], made[MAXS][200]; bank *a[MAXS], *b[MAXS]; row *r; float *x; int64_t T; int nc, match; double sound, mid[MAXS]; float *air; } SM;
static uint8_t *square(const uint8_t *v, int64_t W, int64_t y0, int64_t x0, int64_t T) { uint8_t *k = xm((size_t)(T * T * NL)); for (int64_t y = 0; y < T; y++) memcpy(k + y * T * NL, v + ((y0 + y) * W + x0) * NL, (size_t)(T * NL)); return k; }
static void measure(void *c, int64_t j)   /* a pair: the window as it is and as it was made */
{
    (void)c;
    int s = 0; int64_t w = j;
    while (w >= SM.a[s]->n) w -= SM.a[s++]->n;
    bank *a = SM.a[s]; const char *md = SM.made[s]; const int pl = *md == '+';
    uint8_t *v = layers_of(a, w), *u;
    if (pl) {
        u = xm((size_t)(a->H * a->W * NL)), memcpy(u, v, (size_t)(a->H * a->W * NL));
        uint8_t *m = maps_of(a, (w + 7) % a->n);
        plant(u, m, a->H, a->W, md, (uint64_t)j * 31 + 7), recode(u, a->H, a->W), free(m);
        if (strcmp(md, "+pack")) recode(v, a->H, a->W);
    } else u = layers_of(SM.b[s], w);

    const int q = a->H >= 2 * SM.T ? 2 : 1;
    for (int k = 0; k < q * q; k++) {
        const int64_t y0 = q == 1 ? (a->H - SM.T) / 2 : k / 2 * (a->H - SM.T), x0 = q == 1 ? (a->W - SM.T) / 2 : k % 2 * (a->W - SM.T);
        for (int e = 0; e < 2; e++) SM.air[(j * q * q + k) * 2 + e] = (float)airy(e ? u : v, a->W, y0, x0, SM.T, SM.mid[s]);
        for (int e = 0; e < 2; e++) { const int64_t i = (j * q * q + k) * 2 + e; SM.r[i] = (row){s, (int)w, e}; uint8_t *p = square(e ? u : v, a->W, y0, x0, SM.T); if (SM.match && e) { uint8_t *o = square(v, a->W, y0, x0, SM.T); matched(p, o, SM.T * SM.T), free(o); } numbers(p, SM.T, SM.T, 0, 0, SM.x + i * MAXF, 0), free(p); }   /* --match: the greys of this very place, never of the window round it: a gap beside it would else put air into the made papyrus */
    }
    free(v), free(u);
}
typedef struct { float v; int y; } val;
static int by_val(const void *a, const void *b) { const float x = ((const val *)a)->v, y = ((const val *)b)->v; return (x > y) - (x < y); }
static double auc(val *q, int n)
{
    double r = 0, p = 0;
    qsort(q, (size_t)n, sizeof *q, by_val);
    for (int i = 0; i < n;) { int j = i, k = 0; while (j < n && q[j].v == q[i].v) k += q[j++].y; r += k * (i + j + 1) / 2., p += k, i = j; }
    return p > 0 && p < n ? (r - p * (p + 1) / 2) / (p * (n - p)) : NAN;
}
static void solve(double *A, double *b, int n)   /* Cholesky, in place */
{
    for (int j = 0; j < n; j++) {
        for (int k = 0; k < j; k++) { const double l = A[j * n + k]; for (int i = j; i < n; i++) A[i * n + j] -= l * A[i * n + k]; }
        const double d = sqrt(fmax(A[j * n + j], 1e-12));
        for (int i = j; i < n; i++) A[i * n + j] /= d;
    }
    for (int i = 0; i < n; i++) { for (int k = 0; k < i; k++) b[i] -= A[i * n + k] * b[k]; b[i] /= A[i * n + i]; }
    for (int i = n - 1; i >= 0; i--) { for (int k = i + 1; k < n; k++) b[i] -= A[k * n + i] * b[k]; b[i] /= A[i * n + i]; }
}
static double spread(const float *z, int N, int ns, double *mean, double *by)   /* mean over the scrolls of the AUC within a scroll; its error: scrolls drawn anew, and windows in them */
{
    val *q = xm(sizeof *q * (size_t)N); int *at = xm(4 * (size_t)N), b0[MAXS + 1] = {};
    for (int s = 0, k = 0; s < ns; s++) { b0[s] = k; for (int i = 0; i < N; i++) if (SM.r[i].s == s) at[k++] = i; b0[s + 1] = k; }
    double m = 0;
    for (int s = 0; s < ns; s++) { int n = 0; for (int i = b0[s]; i < b0[s + 1]; i++) q[n++] = (val){z[at[i]], SM.r[at[i]].made}; const double a = auc(q, n); if (by) by[s] = a; m += a / ns; }
    *mean = m;
    rng r = {mix(99)}; double a1 = 0, a2 = 0; const int U = 2 * SM.nc;   /* a window's rows stand together */
    for (int t = 0; t < 400; t++) {
        double x = 0;
        for (int k = 0; k < ns; k++) { const int s = (int)(ru(&r) * ns), w = (b0[s + 1] - b0[s]) / U; int n = 0; for (int i = 0; i < w; i++) { const int j = b0[s] + U * (int)(ru(&r) * w); for (int e = 0; e < U; e++) q[n++] = (val){z[at[j + e]], SM.r[at[j + e]].made}; } { const double a = auc(q, n); x += (isfinite(a) ? a : .5) / ns; } }
        a1 += x, a2 += x * x;
    }
    free(q), free(at);
    return sqrt(fmax(a2 / 400 - a1 * a1 / 160000, 0));
}
static void fit(const double *X, int N, int ns, const int *use, int d, float *z)   /* X: numbers less their scroll's mean, over their spread in scrolls */
{
    double *A = xm(8 * (size_t)(d * d)), *w = xm(8 * (size_t)d);
    for (int out = 0; out < ns; out++) {
        memset(A, 0, 8 * (size_t)(d * d)), memset(w, 0, 8 * (size_t)d);
        double n = 0, *m = xz(8 * (size_t)d);
        for (int i = 0; i < N; i++) if (SM.r[i].s != out) { const double y = SM.r[i].made ? 1 : -1, *x = X + (int64_t)i * NF; n++; for (int a = 0; a < d; a++) w[a] += y * x[use[a]]; }
        for (int a = 0; a < d; a++) m[a] = w[a] / n;   /* half the distance of the two kinds */
        for (int i = 0; i < N; i++) if (SM.r[i].s != out) { const double y = SM.r[i].made ? 1 : -1, *x = X + (int64_t)i * NF; double t[MAXF]; for (int a = 0; a < d; a++) t[a] = x[use[a]] - y * m[a]; for (int a = 0; a < d; a++) { const double q = t[a]; double *o = A + (int64_t)a * d; for (int b = 0; b <= a; b++) o[b] += q * t[b]; } }
        for (int a = 0; a < d; a++) { for (int b = 0; b <= a; b++) A[a * d + b] /= n; w[a] = m[a], A[a * d + a] += .05; }
        solve(A, w, d), free(m);
        for (int i = 0; i < N; i++) if (SM.r[i].s == out) { const double *x = X + (int64_t)i * NF; double t = 0; for (int a = 0; a < d; a++) t += w[a] * x[use[a]]; z[i] = (float)t; }
    }
    free(A), free(w);
}
static double paired(const float *z, int N, int ns)   /* the harder question: of one place as it is and as it was drawn, how often does the made one score higher? mean over the scrolls */
{
    double a[MAXS] = {}, n[MAXS] = {}, m = 0; const int U = 2 * SM.nc;
    for (int i = 0; i + U <= N; i += U) { double x[2] = {}; int k[2] = {}; for (int e = 0; e < U; e++) x[SM.r[i + e].made] += z[i + e], k[SM.r[i + e].made]++; if (k[0] != k[1]) return NAN; a[SM.r[i].s] += x[1] > x[0] ? 1 : x[1] < x[0] ? 0 : .5, n[SM.r[i].s]++; }
    for (int s = 0; s < ns; s++) m += a[s] / n[s] / ns;
    return m;
}
static void relot(int deal, int ns)   /* real against real: which window is called made is drawn by lot, just half of each scroll's; both its codings then stand on the same side */
{
    for (int s = 0, b = 0; s < ns; s++) {
        const int w = (int)SM.a[s]->n, u = 2 * SM.nc; int p[100]; rng r = {mix((uint64_t)deal * 1009 + (uint64_t)s * 7)};
        if (w > 100) die("--n 100 at most with --deal", nullptr);
        for (int i = 0; i < w; i++) p[i] = i;
        for (int i = w - 1; i > 0; i--) { const int j = (int)(ru(&r) * (i + 1)), t = p[i]; p[i] = p[j], p[j] = t; }
        for (int i = 0; i < w; i++) for (int e = 0; e < u; e++) SM.r[b + p[i] * u + e].made = i < w / 2;
        b += w * u;
    }
}
static int cmd_simple(const char *list)
{
    FILE *f = fopen(list, "r");
    char a[48], b[200], c[200];
    const char *dir = opt("--data", "."), *out = opt("--out", nullptr);
    const int cap = (int)optd("--n", 99), deal = (int)optd("--deal", 0), show = (int)optd("--show", 24);
    int64_t P = 0;
    if (!f) die("cannot open", list);
    SM.T = (int64_t)optd("--win", 640), SM.match = (int)optd("--match", 0); SM.sound = optd("--sound", 1);
    while (fscanf(f, " %47s %199s %199s", a, b, c) == 3) {
        if (SM.ns == MAXS) die("too many scrolls", nullptr);
        same_chain(c);
        const int s = SM.ns++;
        snprintf(SM.nm[s], sizeof SM.nm[s], "%s", a), snprintf(SM.made[s], sizeof SM.made[s], "%s", c), SM.a[s] = bank_open(dir, b), SM.b[s] = *c == '+' ? nullptr : bank_open(dir, c);
        if (SM.b[s] && (SM.b[s]->H != SM.a[s]->H || SM.b[s]->W != SM.a[s]->W)) die("windows of another size", c);
        if (SM.b[s] && SM.b[s]->n < SM.a[s]->n) SM.a[s]->n = SM.b[s]->n;
        if (SM.a[s]->n > cap) SM.a[s]->n = cap;
        SM.mid[s] = middle(dir, a), P += SM.a[s]->n;
    }
    fclose(f);
    if (SM.ns < 3) die("three scrolls at least", nullptr);
    SM.nc = SM.a[0]->H >= 2 * SM.T ? 4 : 1;
    int N = SM.n = (int)(P * 2 * SM.nc), ns = SM.ns;
    SM.air = xz(4 * (size_t)N), SM.r = xz(sizeof(row) * (size_t)N), SM.x = xz(4 * (size_t)N * MAXF);
    { uint8_t *v = layers_of(SM.a[0], 0); numbers(v, SM.a[0]->W, SM.T, 0, 0, SM.x, 1), free(v); }
    const double t0 = now();
    pfor(P, measure, nullptr);
    { double a[2] = {}; for (int i = 0; i < N; i++) a[i & 1] += SM.air[i] * 2 / N; printf("%s\nshare of cells without papyrus: real %.3f, made %.3f\n", list, a[0], a[1]); }
    if (SM.sound < 1) {   /* what is not sound on both sides goes, and a scroll with fewer than 10 places left */
        int cnt[MAXS] = {}, to[MAXS], k = 0, m = 0;
        for (int i = 0; i < N; i += 2) cnt[SM.r[i].s] += SM.air[i] <= SM.sound && SM.air[i + 1] <= SM.sound;
        for (int s = 0; s < ns; s++) if (cnt[s] >= 10) { to[s] = k; if (k != s) strcpy(SM.nm[k], SM.nm[s]); k++; } else to[s] = -1, printf("left out: %s, %d sound places\n", SM.nm[s], cnt[s]);
        for (int i = 0; i < N; i += 2) if (to[SM.r[i].s] >= 0 && SM.air[i] <= SM.sound && SM.air[i + 1] <= SM.sound) for (int e = 0; e < 2; e++, m++) { SM.r[m] = SM.r[i + e], SM.r[m].s = to[SM.r[m].s]; memmove(SM.x + (int64_t)m * MAXF, SM.x + (int64_t)(i + e) * MAXF, 4 * MAXF); }
        if (deal) die("--sound and --deal do not go together", nullptr);
        N = SM.n = m, ns = SM.ns = k, SM.nc = 1;
        printf("sound places on both sides, %lld px, at most %.2f without papyrus: %d pairs in %d scrolls\n", (long long)SM.T, SM.sound, m / 2, k);
        if (k < 3) die("too few sound places", nullptr);
    }
    { const double tol = optd("--tol", .3); for (int i = 0; i < N; i++) { rng r = {mix(0x5bd1e995u + (uint64_t)i * 977)}; for (int k = 0; k < NF; k++) { const double j = rn(&r); if (!strcmp(FG[k], "mean") || !strcmp(FG[k], "spread") || !strcmp(FG[k], "tails")) SM.x[(int64_t)i * MAXF + k] += (float)(tol * j); else SM.x[(int64_t)i * MAXF + k] += (float)(tol * j / (!strcmp(FG[k], "depth") || !strcmp(FG[k], "reach") ? 60 : 30)); } } }   /* likenesses by .005, logarithms by .01: some ten times what the coding moves them */   /* greys are blurred by a third of a grey: one coding more moves a mean by .1, and two dozen means together would show that */
    if (deal) relot(deal, ns);
    double *X = xm(8 * (size_t)N * (size_t)NF);
    for (int k = 0; k < NF; k++) {
        double m[MAXS] = {}, n[MAXS] = {}, v = 0;
        for (int i = 0; i < N; i++) m[SM.r[i].s] += SM.x[(int64_t)i * MAXF + k], n[SM.r[i].s]++;
        for (int s = 0; s < ns; s++) m[s] /= n[s];
        for (int i = 0; i < N; i++) { const double d = SM.x[(int64_t)i * MAXF + k] - m[SM.r[i].s]; X[(int64_t)i * NF + k] = d, v += d * d; }
        v = sqrt(v / N) + 1e-9;
        for (int i = 0; i < N; i++) X[(int64_t)i * NF + k] /= v;
    }
    float *z = xm(4 * (size_t)N); int use[MAXF], d; double mean, by[MAXS];
    const int deals = (int)optd("--deals", 0);
    if (deals) {   /* the floor: real against real, dealt so many times; the spread of one deal is what chance does */
        double a1 = 0, a2 = 0;
        for (d = 0; d < NF; d++) use[d] = d;
        for (int k = 1; k <= deals; k++) { relot(k, ns), fit(X, N, ns, use, NF, z), spread(z, N, ns, &mean, by), a1 += mean, a2 += mean * mean; printf("deal %d\t%.3f\n", k, mean); }
        a1 /= deals, printf("%s: %d deals of real against real: mean %.3f, one deal's spread %.3f\n", list, deals, a1, sqrt(fmax(a2 / deals - a1 * a1, 0)));
        return 0;
    }
    printf("%d scrolls, %lld windows a side of %lld px, %d numbers each, measured in %.0f s\n", ns, (long long)N / 2, (long long)SM.T, NF, now() - t0);
    for (d = 0; d < NF; d++) use[d] = d;
    fit(X, N, ns, use, NF, z);
    double sd = spread(z, N, ns, &mean, by);
    printf("ALL\t%.3f +- %.3f\tin pairs %.3f\tby scroll:", mean, sd, paired(z, N, ns));
    for (int s = 0; s < ns; s++) printf(" %s %.2f", SM.nm[s], by[s]);
    printf("\n");
    for (int k = 0; k < NF; k++) { int old = 0; for (int j = 0; j < k; j++) old |= !strcmp(FG[j], FG[k]); if (old) continue; d = 0; for (int j = 0; j < NF; j++) if (!strcmp(FG[j], FG[k])) use[d++] = j; fit(X, N, ns, use, d, z), sd = spread(z, N, ns, &mean, nullptr), printf("group\t%-10s\t%3d\t%.3f +- %.3f\tin pairs %.3f\n", FG[k], d, mean, sd, paired(z, N, ns)); }
    /* each number alone */
    typedef struct { double a, r, m, sd; int k, up; } one;
    one *O = xm(sizeof *O * (size_t)NF); val *q = xm(sizeof *q * (size_t)N);
    for (int k = 0; k < NF; k++) {
        one *o = &O[k]; *o = (one){.k = k}; double nr = 0, nm = 0, v = 0;
        for (int s = 0; s < ns; s++) { int n = 0; for (int i = 0; i < N; i++) if (SM.r[i].s == s) q[n++] = (val){SM.x[(int64_t)i * MAXF + k], SM.r[i].made}; const double u = auc(q, n); o->a += u / ns, o->up += u > .5; }
        for (int i = 0; i < N; i++) { const double x = SM.x[(int64_t)i * MAXF + k]; if (SM.r[i].made) o->m += x, nm++; else o->r += x, nr++; }
        o->m /= nm, o->r /= nr;
        for (int i = 0; i < N; i++) { const double x = SM.x[(int64_t)i * MAXF + k] - (SM.r[i].made ? o->m : o->r); v += x * x; }
        o->sd = sqrt(v / N);
    }
    for (int i = 0; i < NF; i++) for (int j = i + 1; j < NF; j++) if (fabs(O[j].a - .5) > fabs(O[i].a - .5)) { const one t = O[i]; O[i] = O[j], O[j] = t; }
    for (int i = 0; i < NF && i < show; i++) printf("number\t%.3f\t%2d of %d scrolls higher\treal %8.3f made %8.3f (spread %.3f)\t%s\t%s\n", O[i].a, O[i].up, ns, O[i].r, O[i].m, O[i].sd, FG[O[i].k], FN[O[i].k]);
    if (out) {
        if (!(f = fopen(out, "w"))) die("cannot write", out);
        fprintf(f, "scroll\twindow\tmade"); for (int k = 0; k < NF; k++) fprintf(f, "\t%s", FN[k]); fprintf(f, "\n");
        for (int i = 0; i < N; i++) { fprintf(f, "%s\t%d\t%d", SM.nm[SM.r[i].s], SM.r[i].w, SM.r[i].made); for (int k = 0; k < NF; k++) fprintf(f, "\t%.5g", SM.x[(int64_t)i * MAXF + k]); fprintf(f, "\n"); }
        if (fclose(f)) die("cannot write", out);
    }
    return 0;
}
/* judge diff LIST --data DIR: do the windows of bank REAL come through as they went in (bank MADE)? Layers 4 to 27, greys */
static int cmd_diff(const char *list)
{
    FILE *f = fopen(list, "r"); char a[48], b[200], c[200]; const char *dir = opt("--data", ".");
    if (!f) die("cannot open", list);
    printf("scroll\twindows\tmean difference\tmean |difference|\tshare over 1\tover 3\tmost\tholes that differ\tmean grey by layer, most\n");
    while (fscanf(f, " %47s %199s %199s", a, b, c) == 3) {
        bank *p = bank_open(dir, b), *q = bank_open(dir, c); const int64_t n = p->n < q->n ? p->n : q->n; double s = 0, t = 0, k = 0, o1 = 0, o3 = 0, lay[NL] = {}, ln[NL] = {}; int mx = 0; int64_t ho = 0;
        for (int64_t i = 0; i < n; i++) {
            uint8_t *u = layers_of(p, i), *v = layers_of(q, i);
            for (int64_t j = 0; j < p->H * p->W; j++) for (int z = L0; z < L0 + LD; z++) { const int x = u[j * NL + z], y = v[j * NL + z], e = y - x; if (!x != !y) { ho++; continue; } if (!x) continue; k++, s += e, t += abs(e), o1 += abs(e) > 1, o3 += abs(e) > 3, lay[z] += e, ln[z]++; if (abs(e) > mx) mx = abs(e); }
            free(u), free(v);
        }
        double w = 0; for (int z = L0; z < L0 + LD; z++) if (fabs(lay[z] / (ln[z] + 1e-9)) > fabs(w)) w = lay[z] / (ln[z] + 1e-9);
        printf("%s\t%lld\t%+.3f\t%.3f\t%.4f\t%.5f\t%d\t%.1e of all\t%+.3f\n", a, (long long)n, s / k, t / k, o1 / k, o3 / k, mx, (double)ho / k, w), fflush(stdout);
    }
    return 0;
}
/* ---- pictures ---- */
typedef struct { uint8_t *o; int64_t w, h; } canvas;   /* RGB */
static canvas paper(int64_t w, int64_t h) { canvas c = {xm((size_t)(3 * w * h)), w, h}; memset(c.o, 255, (size_t)(3 * w * h)); return c; }
static void say_at(canvas *c, int64_t x, int64_t y, int s, const char *t)
{
    const int64_t w = c->w - x, h = 7 * s + 1; if (w < 1 || y < 0 || y + h > c->h) return;
    uint8_t *g = xm((size_t)(w * h)); memset(g, 255, (size_t)(w * h)), png_text(g, w, h, 0, 0, s, t);
    for (int64_t i = 0; i < w * h; i++) if (!g[i]) memset(c->o + 3 * ((y + i / w) * c->w + x + i % w), 0, 3);
    free(g);
}
static void png_rgb(const char *nm, const canvas *c)
{
    FILE *f = fopen(nm, "wb"); if (!f) die("cannot write", nm);
    const size_t L = (size_t)c->w * 3 + 1; uLongf n = compressBound((uLong)(L * (size_t)c->h)); uint8_t *r = xm(L * (size_t)c->h), *z = xm(n);
    for (int64_t y = 0; y < c->h; y++) { r[(size_t)y * L] = 0; memcpy(r + (size_t)y * L + 1, c->o + y * 3 * c->w, L - 1); }
    if (compress2(z, &n, r, (uLong)(L * (size_t)c->h), 6) != Z_OK) die("zlib", nullptr);
    fwrite("\x89PNG\r\n\x1a\n", 1, 8, f); const uint32_t a = (uint32_t)c->w, b = (uint32_t)c->h;
    const uint8_t H[13] = {(uint8_t)(a >> 24), (uint8_t)(a >> 16), (uint8_t)(a >> 8), (uint8_t)a, (uint8_t)(b >> 24), (uint8_t)(b >> 16), (uint8_t)(b >> 8), (uint8_t)b, 8, 2, 0, 0, 0};
    png_chunk(f, "IHDR", H, 13), png_chunk(f, "IDAT", z, (uint32_t)n), png_chunk(f, "IEND", nullptr, 0), free(r), free(z);
    if (fclose(f)) die("cannot write", nm);
}
static void grey_of(const uint8_t *v, int64_t P, int a, int b, double *lo, double *hi)   /* 1 and 99 % of a slab */
{
    int64_t h[256] = {}, n = 0, c = 0; *lo = 0, *hi = 255;
    for (int64_t i = 0; i < P; i++) { int s = 0, k = 1; for (int z = a; z <= b; z++) s += v[i * NL + z], k &= v[i * NL + z] > 0; if (k) h[s / (b - a + 1)]++, n++; }
    for (int g = 0; g < 256; g++) { if (c * 100 < n) *lo = g; c += h[g]; if (c * 100 < 99 * n) *hi = g + 1; }
}
static void slab_at(canvas *c, int64_t x0, int64_t y0, const uint8_t *v, int64_t H, int64_t W, int a, int b, double lo, double hi)
{
    for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < W; x++) { int s = 0, k = 1; const uint8_t *p = v + (y * W + x) * NL; for (int z = a; z <= b; z++) s += p[z], k &= p[z] > 0; const double g = ((double)s / (b - a + 1) - lo) / (hi - lo) * 255; uint8_t *o = c->o + 3 * ((y0 + y) * c->w + x0 + x); if (!k) o[0] = 120, o[1] = 130, o[2] = 190; else memset(o, g < 0 ? 0 : g > 255 ? 255 : (int)g, 3); }
}
static void side_at(canvas *c, int64_t x0, int64_t y0, const uint8_t *v, int64_t W, int64_t row, int f, double lo, double hi)   /* a cut across the sheet along a row, f times as high, the written face on top */
{
    for (int z = 0; z < LD; z++) for (int q = 0; q < f; q++) for (int64_t x = 0; x < W; x++) { const uint8_t p = v[(row * W + x) * NL + L0 + LD - 1 - z]; const double g = (p - lo) / (hi - lo) * 255; uint8_t *o = c->o + 3 * ((y0 + z * f + q) * c->w + x0 + x); if (!p) o[0] = 120, o[1] = 130, o[2] = 190; else memset(o, g < 0 ? 0 : g > 255 ? 255 : (int)g, 3); }
}
/* judge look LIST OUT.png --pick SCROLL@I,SCROLL@I.. [--match 1]: a row a window: real, made; the papyrus under its written face, deeper in, and a cut across */
static int cmd_look(const char *list, const char *out)
{
    FILE *f = fopen(list, "r"); char a[48], b[200], c[200], pk[1000]; const char *dir = opt("--data", "."); snprintf(pk, sizeof pk, "%s", opt("--pick", ""));
    int np = 1; for (const char *p = pk; *p; p++) np += *p == ',';
    const int64_t T = 640, G = 12, X = 4 * (T + G) + G, Y = T + 24 * 4 + 40; canvas C = paper(X, np * Y + 34);
    const char *ti[4] = {"REAL, under the written face (layers 12-15)", "MADE UP, the same place", "REAL, deeper in the sheet (layers 6-9)", "MADE UP, the same place"};
    for (int i = 0; i < 4; i++) say_at(&C, G + i * (T + G), 8, 2, ti[i]);
    if (!f) die("cannot open", list);
    int r = 0;
    for (char *p = strtok(pk, ","); p; p = strtok(nullptr, ","), r++) {
        char *e = strchr(p, '@'); if (!e) die("SCROLL@I", p);
        *e = 0; int ok = 0; rewind(f); while (!ok && fscanf(f, " %47s %199s %199s", a, b, c) == 3) ok = !strcmp(a, p);
        if (!ok) die("no such scroll in the list", p);
        bank *q = bank_open(dir, b), *m = bank_open(dir, c); const int64_t i = atoll(e + 1); uint8_t *v[2] = {layers_of(q, i), layers_of(m, i)};
        if (optd("--match", 0)) matched(v[1], v[0], T * T);
        for (int k = 0; k < 2; k++) { const int z0 = k ? 6 : 12; double lo, hi; grey_of(v[0], T * T, z0, z0 + 3, &lo, &hi); for (int d = 0; d < 2; d++) { const int64_t x = G + (2 * k + d) * (T + G), y = 30 + r * Y; slab_at(&C, x, y, v[d], T, T, z0, z0 + 3, lo, hi); if (!k) { double l2, h2; grey_of(v[0], T * T, 15, 15, &l2, &h2); side_at(&C, x, y + T + 6, v[d], T, T / 2, 4, l2, h2); } } }
        char t[200]; snprintf(t, sizeof t, "%s, window %lld; 6 mm wide. Below: a cut across, 4 x as high, written face on top", a, (long long)i); say_at(&C, G, 30 + r * Y + T + 6 + 96 + 6, 2, t);
        free(v[0]), free(v[1]);
    }
    fclose(f), png_rgb(out, &C);
    return 0;
}
/* judge panel ROWS OUT.png --data DIR: a row a line of ROWS: SCROLL REAL MADE WINDOW Y X SIDE MATCH TITLE..: a square of SIDE pixels at Y, X, real and made, drawn 600 wide with the same greys on both sides; beside them how the greys are spread (black: real, red: made). MATCH 1: the made one has been given the real one's greys */
static int cmd_panel(const char *rows, const char *out)
{
    FILE *f = fopen(rows, "r"); char l[1024]; int n = 0; const char *dir = opt("--data", ".");
    if (!f) die("cannot open", rows);
    while (fgets(l, sizeof l, f)) n += *l > ' ';
    rewind(f);
    const int64_t V = 600, G = 14, X = 3 * (V + G) + G, Y = V + 30 + G; canvas C = paper(X, n * Y + 8);
    for (int r = 0; fgets(l, sizeof l, f);) {
        char s[48], a[200], b[200]; long long w, y0, x0, T; int m, at;
        if (*l <= ' ') continue;
        l[strcspn(l, "\r\n")] = 0;
        if (sscanf(l, "%47s %199s %199s %lld %lld %lld %lld %d %n", s, a, b, &w, &y0, &x0, &T, &m, &at) != 8) die("a row is SCROLL REAL MADE WINDOW Y X SIDE MATCH TITLE", l);
        bank *p = bank_open(dir, a), *q = bank_open(dir, b); uint8_t *v[2] = {layers_of(p, w), layers_of(q, w)}; const int64_t S = p->W, top = 8 + r++ * Y;
        if (m) { uint8_t *o[2]; for (int d = 0; d < 2; d++) o[d] = square(v[d], S, y0, x0, T); matched(o[1], o[0], T * T); for (int64_t y = 0; y < T; y++) memcpy(v[1] + ((y0 + y) * S + x0) * NL, o[1] + y * T * NL, (size_t)(T * NL)); free(o[0]), free(o[1]); }
        double lo, hi; grey_of(v[0], S * S, 12, 15, &lo, &hi);
        say_at(&C, G, top, 2, l + at);
        double h[2][256] = {}, most = 0;
        for (int d = 0; d < 2; d++) {
            canvas c = paper(T, T); uint8_t *k = xm((size_t)(T * T * NL)); for (int64_t y = 0; y < T; y++) memcpy(k + y * T * NL, v[d] + ((y0 + y) * S + x0) * NL, (size_t)(T * NL));
            slab_at(&c, 0, 0, k, T, T, 12, 15, lo, hi);
            for (int64_t y = 0; y < V; y++) for (int64_t x = 0; x < V; x++) memcpy(C.o + 3 * ((top + 24 + y) * X + G + d * (V + G) + x), c.o + 3 * (y * T / V * T + x * T / V), 3);
            say_at(&C, G + d * (V + G) + 440, top, 2, d ? "MADE UP" : "REAL");
            double t = 1e-9; for (int64_t i = 0; i < T * T; i++) for (int z = 12; z < 16; z++) if (k[i * NL + z]) h[d][k[i * NL + z]]++, t++;
            double g[256]; for (int i = 0; i < 256; i++) { double u = 0, e = 0; for (int j = -2; j <= 2; j++) if (i + j >= 0 && i + j < 256) u += h[d][i + j], e++; g[i] = u / e / t; if (g[i] > most) most = g[i]; }
            memcpy(h[d], g, sizeof g), free(k), free(c.o);
        }
        const int64_t gx = G + 2 * (V + G) + 30, gy = top + 24 + V - 40, gw = 512, gh = V - 90;
        for (int64_t x = 0; x < gw; x++) memset(C.o + 3 * (gy * X + gx + x), 90, 3);
        for (int d = 0; d < 2; d++) for (int x = 1; x < gw; x++) { const int64_t u = (int64_t)(h[d][(x - 1) / 2] / most * gh), e = (int64_t)(h[d][x / 2] / most * gh); for (int64_t t = u < e ? u : e; t <= (u > e ? u : e) + 2; t++) { uint8_t *o = C.o + 3 * ((gy - t) * X + gx + x); o[0] = d ? 210 : 0, o[1] = d ? 50 : 0, o[2] = d ? 30 : 0; } }
        for (int g = 0; g <= 250; g += 50) { char t[8]; snprintf(t, 8, "%d", g); say_at(&C, gx + 2 * g - 6, gy + 8, 2, t); }
        say_at(&C, gx, top, 2, m ? "greys: made equal on purpose" : "greys of this place: black real, red made"), say_at(&C, gx + 90, gy + 26, 2, "grey (air 30-45, papyrus 115)");
        free(v[0]), free(v[1]);
    }
    fclose(f), png_rgb(out, &C);
    return 0;
}
#include "judgenet.h"
int main(int argc, char **argv)
{
    AC = argc, AV = argv;
    NTH = (int)optd("--threads", 8), NTH = NTH < 1 ? 1 : NTH > 64 ? 64 : NTH;
    setenv("NWC_TUNE", "0", 0), setenv("NWC_SEARCH", "0", 0), setenv("NWC_GEMM", "bf16", 0), setenv("NWC_PREC", "off", 0);
    if (argc > 4 && !strcmp(argv[1], "ask")) return cmd_ask(argc - 2, argv + 2);
    if (argc > 2 && !strcmp(argv[1], "simple")) return cmd_simple(argv[2]);
    if (argc > 2 && !strcmp(argv[1], "diff")) return cmd_diff(argv[2]);
    if (argc > 3 && !strcmp(argv[1], "look")) return cmd_look(argv[2], argv[3]);
    if (argc > 3 && !strcmp(argv[1], "panel")) return cmd_panel(argv[2], argv[3]);
    return net_main(argc, argv);
}
