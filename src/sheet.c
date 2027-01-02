/* sheet.c: made-up CT of a flattened sheet with ink where it is asked for (docs/sheet.md). A diffusion net from random weights, p(CT window | ink map, the sheet's coarse shape, style):

     sheet train LIST --data DIR --out RUN
         [--steps N --batch 8 --win 256 --width 64 --lr 2e-4 --warm 1000 --save 1000 --threads 8 --stop MIN --noink .1 --hole .15 --noR .4 --smin 1.5 --smax 12 --probe 1000]
     sheet make NET JOBS OUT --data DIR [--steps 24 --keep 0]      a line a job: CT INK STYLE FROM GUIDE S INVERT SEED; OUT: a piece after another, as `flat2d pack BANK H W` takes them: u8 [H][W][32], then u8 [5][H][W]
         CT      BANK@WINDOW, or - (nothing: the sheet is drawn from noise alone)
         INK     BANK@WINDOW, or FILE@I (u8 [..][H][W], 1 + 254 p as the readers say it, so some .24 on blank ground; 0 unknown), self (the CT's own), none (the net is not told), blank (told that there is none).
                 BANK@WINDOW+BANK@WINDOW: the second one's strokes are decoys (see --keep)
         STYLE   SCROLL, SCROLL:SCANNER, any, or own (the CT's)
         FROM    how much noise the scan is taken to before it is taken away again: noise over picture, .25 .. 8; inf: all noise, the scan is then gone but for S; 0: the scan as it is, with the layers a made one has
         GUIDE   how strongly the ink is followed: 1 as learnt, 0 as if not told, over 1 stronger. G:X leads away from the scan's own ink besides, X strong: new strokes need a G of 2 to 4 to come out, old ones are gone with a smaller X; with too much of it they show as places less inked than blank papyrus
                 G:X:B: each dial only where it has something to do: G on asked ink, X on the scan's own strokes where none is asked, B on all blank ground. One strong G everywhere makes blank ground blanker than any papyrus
         S       the scan's shape is told, blurred by S voxels; 0: not told
         INVERT  1: the noise is not drawn but found, by turning the steps round with the CT's own ink; what is no ink stays nearer to the scan
         --keep R    only strokes are drawn anew, with R pixels round them: the scan's own (they go), the asked ones, and the decoys, which are told blank. All other places stay the scan to the last grain. Without decoys a net taught on such sheets
                     could learn that ink is where somebody has been drawing
     sheet page NET STRIP OUT --style S --guide G [--calm B (the guidance on blank ground; else G too) --top MM --left MM --high MM --wide MM --steps 24 --seed 1 --tile 640 --over 128]    a piece of an ink strip (STRIP.ink, STRIP.txt: docs/interfaces.md) as one made sheet of any size, from noise alone.
         The net looks at a tile at a time; where tiles lie over one another their answers are blended at every step, and the lattice is moved from step to step, so that no seam is drawn. OUT.made.raw: one piece as `make` writes it, sides multiples of 128 pixels; OUT.made.txt
     sheet styles NET
     sheet cut WINDOWS OUT --data DIR     a line a window, BANK@WINDOW: as `flat2d pack` takes them

   LIST: a line a bank, BANK ROLE WEIGHT SCROLL SCANNER, ROLE train or val. A bank (flat2d pack of SuperOptimizer/max) is BANK.idx .vc .mz: windows of H x W pixels of 9.362 um and 32 layers, papyrus first, the written face at layer 16,
   with the ink maps of three readers and a mask. BANK.nop: a byte a window, 1: not for a painter. The net works on layers 4 to 27.

   Diffusion as in paint.c: angle p from 0 (picture) to pi/2 (noise), x_p = cos(p) x + sin(p) e, the net gives v = cos(p) e - sin(p) x. */
#include <fcntl.h>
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

#define PI 3.14159265358979323846
enum { NL = 32, SQ = 128, CH = 5, V3 = 0, V4, ST3, MASK, HAND, MAXSTY = 64, FOUR = 32, NRP = 4, L0 = 4, LD = 24, NIN = 5, MAXB = 1024, BLANK = 61 };   /* BLANK: what the three readers' mean says where there is no ink, .24 of 254: no map ever says 0, so the net is never told it */
static const int64_t MAGIC = 0x3230443254414c46;
[[noreturn]] static void die(const char *a, const char *b) { fprintf(stderr, "sheet: %s%s%s\n", a, b ? ": " : "", b ? b : ""); exit(1); }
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
static inline uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu; return x ^ x >> 31; }
typedef struct { uint64_t s; } rng;
static double ru(rng *r) { r->s += 0x9e3779b97f4a7c15u; return (double)(mix(r->s) >> 11) * 0x1p-53; }
static double rn(rng *r) { return sqrt(-2 * log(1 - ru(r))) * cos(2 * PI * ru(r)); }
static float QT[4097];   /* the normal's quantiles at (i + .5) / 4097 */
static void qt_init(void)
{
    double x = -4;
    for (int i = 0; i <= 4096; i++) {
        const double p = (i + .5) / 4097;
        for (int k = 0; k < 30; k++) { const double e = .5 * erfc(-x / sqrt(2)) - p, d = exp(-.5 * x * x) / sqrt(2 * PI); double s = e / d; s = s > .5 ? .5 : s < -.5 ? -.5 : s; x -= s; if (fabs(s) < 1e-12) break; }
        QT[i] = (float)x;
    }
}
static inline float qg(uint64_t b) { const int i = (int)(b & 4095); return QT[i] + (QT[i + 1 > 4096 ? 4096 : i + 1] - QT[i]) * (float)(b >> 12 & 511) * (1.f / 512); }
static void noise(float *e, int64_t n, uint64_t s) { for (int64_t j = 0; j < n; j++) e[j] = qg(mix(s + 0x9e3779b97f4a7c15u * (uint64_t)(j + 1))); }

/* ---- the net ---- */
static struct { nt p[640]; char nm[640][24]; int n, k, W; int64_t count; uint64_t seed; } NP;
static nt par(const char *what, int rank, const int64_t *sh, double std)
{
    if (NP.k < NP.n) return NP.p[NP.k++];
    if (NP.n == 640) die("too many parameters", nullptr);
    char *nm = NP.nm[NP.n];
    snprintf(nm, 24, "%s%d", what, NP.n);
    nt p = nt_param(nm, rank, sh);
    if (std > 0) nt_init_normal(p, std, ++NP.seed);
    int64_t n = 1;
    for (int i = 0; i < rank; i++) n *= sh[i];
    NP.count += n, NP.k++;
    return NP.p[NP.n++] = p;
}
static nt conv(nt x, int64_t co, int k, const int st[3], double gain)
{
    const int pd[3] = {(k - 1) / 2, (k - 1) / 2, (k - 1) / 2};
    const int64_t ci = nt_dim(x, 1), sh[5] = {co, ci, k, k, k};
    nt w = par("w", 5, sh, gain / sqrt((double)(ci * k * k * k))), b = par("b", 1, &co, 0);
    return nt_add(nt_conv(x, w, st, pd, nullptr, 1), nt_reshape(b, 5, (int64_t[]){1, co, 1, 1, 1}));
}
static const int ONE[3] = {1, 1, 1};
static nt lin(nt x, int64_t out, double gain)
{
    const int64_t in = nt_dim(x, -1);
    return nt_add(nt_matmul(x, par("l", 2, (int64_t[]){in, out}, gain / sqrt((double)in))), par("lb", 1, &out, 0));
}
static nt norm(nt x) { return nt_mul(x, nt_rsqrt(nt_adds(nt_mean(nt_square(x), 2, 1), 1e-4))); }   /* each voxel's channels to unit mean square: nothing is taken over a window */
static nt block(nt x, int64_t co, nt e)
{
    const int64_t B = nt_dim(x, 0);
    nt h = conv(nt_silu(norm(x)), co, 3, ONE, 1);
    nt f = lin(e, 2 * co, .1), g = nt_reshape(nt_slice(f, (int64_t[]){0, 0}, (int64_t[]){B, co}), 5, (int64_t[]){B, co, 1, 1, 1}),
       o = nt_reshape(nt_slice(f, (int64_t[]){0, co}, (int64_t[]){B, 2 * co}), 5, (int64_t[]){B, co, 1, 1, 1});
    h = nt_add(nt_mul(norm(h), nt_adds(g, 1)), o);
    h = conv(nt_silu(h), co, 3, ONE, 1e-3);
    return nt_add(nt_dim(x, 1) == co ? x : conv(x, co, 1, ONE, 1), h);
}
/* in [B][NIN][LD][H][W], the noisy picture first; folded 2 x 2 x 2, then halved three times in the plane and twice in depth */
static nt net(nt in, nt four, nt rp, nt ss, nt sc)
{
    const int64_t W = NP.W, w[4] = {W, 2 * W, 3 * W, 4 * W}, E = 4 * W;
    const int n = 4, fold[3] = {2, 2, 2}, dz[4] = {1, 2, 2, 1};
    NP.k = 0;
    nt e = nt_add(nt_add(lin(four, E, 1), lin(rp, E, 1)), nt_add(lin(ss, E, 4), lin(sc, E, 4)));
    e = nt_silu(lin(nt_silu(e), E, 1));
    nt sk[4], h = conv(nt_pixel_unshuffle(in, fold), W, 3, ONE, 1);
    for (int i = 0; i < n; i++) {
        if (i) h = conv(h, w[i], 3, (int[]){dz[i], 2, 2}, 1);
        h = block(h, w[i], e), h = block(h, w[i], e);
        sk[i] = h;
    }
    for (int i = n - 2; i >= 0; i--) {
        h = conv(nt_upsample_nearest(h, (int[]){dz[i + 1], 2, 2}), w[i], 3, ONE, 1);
        h = block(nt_concat(2, (nt[]){h, sk[i]}, 1), w[i], e), h = block(h, w[i], e);
    }
    h = nt_pixel_shuffle(conv(nt_silu(norm(h)), 64, 3, ONE, 1), fold);   /* back to whole voxels, and two convs there, so that the cells the net works in leave no grid */
    h = conv(nt_concat(2, (nt[]){h, in}, 1), 16, 3, ONE, 1);
    return conv(nt_silu(h), 1, 3, ONE, 1e-3);
}
static void fourier(double p, float *o) { for (int i = 0; i < FOUR / 2; i++) { const double f = exp2(i * 7. / (FOUR / 2 - 1)); o[2 * i] = (float)sin(f * p), o[2 * i + 1] = (float)cos(f * p); } }
/* the net's scale of a picture: relative grey a (air 0, papyrus 1) -> x, about 0 +- 1 */
static inline float x_of(float a) { return (a - .7f) / .45f; }
static inline float a_of(float x) { return x * .45f + .7f; }

/* ---- styles and the net's file ---- */
typedef struct { char nm[64]; } name;
static struct { int ns, nc, nk; name s[MAXSTY], c[MAXSTY]; struct { int s, c; double air, pap; } k[MAXSTY]; } ST;   /* scrolls, scanners, and the pairs of them that were seen with their two greys */
static int intern(name *v, int *n, const char *s)
{
    for (int i = 0; i < *n; i++) if (!strcmp(v[i].nm, s)) return i;
    if (*n == MAXSTY) die("too many styles", s);
    snprintf(v[*n].nm, sizeof v[*n].nm, "%s", s);
    return (*n)++;
}
static int find(const name *v, int n, const char *s) { for (int i = 0; i < n; i++) if (!strcmp(v[i].nm, s)) return i; return -1; }
static int pair_of(int s, int c) { for (int k = 0; k < ST.nk; k++) if (ST.k[k].s == s && ST.k[k].c == c) return k; if (ST.nk == MAXSTY) die("too many styles", nullptr); ST.k[ST.nk].s = s, ST.k[ST.nk].c = c; return ST.nk++; }
static void net_save(const char *path, const nt *p, int64_t step)
{
    char tmp[1200];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) die("cannot write", tmp);
    fprintf(f, "sheet 1\nwidth %d\nstep %lld\n", NP.W, (long long)step);
    for (int i = 0; i < ST.ns; i++) fprintf(f, "scroll %s\n", ST.s[i].nm);
    for (int i = 0; i < ST.nc; i++) fprintf(f, "scanner %s\n", ST.c[i].nm);
    for (int i = 0; i < ST.nk; i++) fprintf(f, "style %d %d %.1f %.1f\n", ST.k[i].s, ST.k[i].c, ST.k[i].air, ST.k[i].pap);
    fprintf(f, "\n");
    int ok = 1;
    for (int i = 0; i < NP.n; i++) {
        const size_t n = (size_t)nt_numel(p[i]);
        float *b = xm(n * 4);
        nt_param_get(p[i], b), ok &= fwrite(b, 4, n, f) == n, free(b);
    }
    ok &= !fclose(f);
    remove(path);
    if (!ok || rename(tmp, path)) die("cannot write", path);
}
static void build_params(void)
{
    const int64_t s[5] = {1, NIN, 8, 32, 32};
    nt_step_begin();
    (void)net(nt_full(NT_F32, 5, s, 0), nt_full(NT_F32, 2, (int64_t[]){1, FOUR}, 0), nt_full(NT_F32, 2, (int64_t[]){1, NRP}, 0), nt_full(NT_F32, 2, (int64_t[]){1, MAXSTY}, 0), nt_full(NT_F32, 2, (int64_t[]){1, MAXSTY}, 0));
    nt_step_end();
}
static void net_load(const char *path, int weights)
{
    FILE *f = fopen(path, "rb");
    char l[256], a[64];
    int v, s, c; double x, y;
    if (!f || !fgets(l, sizeof l, f) || strncmp(l, "sheet 1", 7)) die("not a net of this program", path);
    while (fgets(l, sizeof l, f) && l[0] != '\n') {
        if (sscanf(l, "width %d", &v) == 1) NP.W = v;
        else if (sscanf(l, "scroll %63s", a) == 1) intern(ST.s, &ST.ns, a);
        else if (sscanf(l, "scanner %63s", a) == 1) intern(ST.c, &ST.nc, a);
        else if (sscanf(l, "style %d %d %lf %lf", &s, &c, &x, &y) == 4) { const int k = pair_of(s, c); ST.k[k].air = x, ST.k[k].pap = y; }
    }
    if (weights) {
        if (NP.W < 8) die("no width", path);
        build_params();
        for (int i = 0; i < NP.n; i++) {
            const size_t n = (size_t)nt_numel(NP.p[i]);
            float *b = xm(n * 4);
            if (fread(b, 4, n, f) != n) die("short file", path);
            nt_param_set(NP.p[i], b), free(b);
        }
    }
    fclose(f);
}

/* ---- banks ---- */
typedef struct {
    char name[512];
    int val, s, c, k;
    double w;
    int64_t H, W, n, ns, *av, *am;
    FILE *fv, *fm;
    pthread_mutex_t mu;
    uint8_t *no;
    int32_t *ink, *all; int64_t nink, nall;   /* squares with ink (2 % of the read ground over .5), squares with ground: window * ns + square */
} bank;
static bank *BK;
static int NB;
typedef struct { uint8_t *v, *m, *t, *c; int64_t cap; } piece;   /* v [H][W][NL], m [CH][H][W] */
static FILE *op(const char *b, const char *e)
{
    char p[1200];
    snprintf(p, sizeof p, "%s.%s", b, e);
    FILE *f = fopen(p, "rb");
    if (!f) die("cannot open", p);
    return f;
}
static void take(bank *b, FILE *f, int64_t at, int64_t n, uint8_t *o)
{
    pthread_mutex_lock(&b->mu);
    const int bad = fseeko(f, at, SEEK_SET) || fread(o, 1, (size_t)n, f) != (size_t)n;
    pthread_mutex_unlock(&b->mu);
    if (bad) die("cannot read", b->name);
}
static void piece_room(piece *p, int64_t P)
{
    if (P <= p->cap) return;
    free(p->v), free(p->m), free(p->t), free(p->c), p->c = xm(128 * 128 * 128), p->v = xm((size_t)(P * NL) + 64), p->m = xm((size_t)(P * CH)), p->t = xm(VOLCOMP_ENCODE_BOUND + CH * SQ * SQ), p->cap = P;
}
static void maps_of(bank *b, int64_t i, piece *p)
{
    uint8_t q[CH * SQ * SQ];
    piece_room(p, b->H * b->W);
    for (int64_t s = 0; s < b->ns; s++) {
        const int64_t k = i * b->ns + s, y0 = s / (b->W / SQ) * SQ, x0 = s % (b->W / SQ) * SQ;
        const int64_t n = b->am[k + 1] - b->am[k];
        take(b, b->fm, b->am[k], n, p->t);
        if (ZSTD_decompress(q, sizeof q, p->t, (size_t)n) != sizeof q) die("a square of maps is broken", b->name);
        for (int64_t h = 0; h < CH; h++) for (int64_t y = 0; y < SQ; y++) memcpy(p->m + (h * b->H + y0 + y) * b->W + x0, q + (h * SQ + y) * SQ, SQ);
    }
}
static void layers_of(bank *b, int64_t i, piece *p)
{
    piece_room(p, b->H * b->W);
    int64_t have = -1;
    for (int64_t s = 0; s < b->ns; s++) {
        const int64_t k = i * b->ns + s, c = k / 4, y0 = s / (b->W / SQ) * SQ, x0 = s % (b->W / SQ) * SQ;
        if (c != have) {
            const int64_t n = b->av[c + 1] - b->av[c];
            take(b, b->fv, b->av[c], n, p->t);
            if (volcomp_decode(p->t, (size_t)n, p->c, 128 * 128 * 128)) die("a chunk is broken", b->name);
            have = c;
        }
        for (int64_t y = 0; y < SQ; y++) for (int64_t x = 0; x < SQ; x++) memcpy(p->v + ((y0 + y) * b->W + x0 + x) * NL, p->c + (y * 128 + x) * 128 + k % 4 * NL, NL);
    }
}
static inline float mean3(const uint8_t *m, int64_t P, int64_t i) { return ((float)m[V3 * P + i] + (float)m[V4 * P + i] + (float)m[ST3 * P + i] - 3) / 762; }
static void bank_open(bank *b)
{
    FILE *x = op(b->name, "idx");
    int64_t h[6];
    if (fread(h, 8, 6, x) != 6 || h[0] != MAGIC) die("not a bank", b->name);
    b->H = h[1], b->W = h[2], b->n = h[3], b->ns = b->H * b->W / (SQ * SQ), b->av = xm(8 * (size_t)(h[4] + 1)), b->am = xm(8 * (size_t)(h[5] + 1));
    if (fread(b->av, 8, (size_t)h[4] + 1, x) != (size_t)h[4] + 1 || fread(b->am, 8, (size_t)h[5] + 1, x) != (size_t)h[5] + 1) die("not whole", b->name);
    fclose(x), b->fv = op(b->name, "vc"), b->fm = op(b->name, "mz"), pthread_mutex_init(&b->mu, nullptr);
    b->no = calloc(1, (size_t)b->n);
    char p[1200];
    snprintf(p, sizeof p, "%s.nop", b->name);
    if ((x = fopen(p, "rb"))) { if (fread(b->no, 1, (size_t)b->n, x) != (size_t)b->n) die("not whole", p); fclose(x); }
}
static void squares(void *c, int64_t j)
{
    (void)c;
    bank *b = &BK[j];
    piece p = {};
    const int64_t P = b->H * b->W;
    b->ink = xm(4 * (size_t)(b->n * b->ns)), b->all = xm(4 * (size_t)(b->n * b->ns));
    for (int64_t i = 0; i < b->n; i++) {
        if (b->no[i]) continue;
        maps_of(b, i, &p);
        for (int64_t s = 0; s < b->ns; s++) {
            const int64_t y0 = s / (b->W / SQ) * SQ, x0 = s % (b->W / SQ) * SQ;
            int64_t g = 0, k = 0;
            for (int64_t y = y0; y < y0 + SQ; y += 2) for (int64_t x = x0; x < x0 + SQ; x += 2) if (p.m[MASK * P + y * b->W + x]) g++, k += mean3(p.m, P, y * b->W + x) > .5f;
            if (g >= SQ * SQ / 16) { b->all[b->nall++] = (int32_t)(i * b->ns + s); if (k * 50 >= g) b->ink[b->nink++] = (int32_t)(i * b->ns + s); }
        }
    }
    free(p.v), free(p.m), free(p.t), free(p.c);
}
/* The levels of air and papyrus of one scan from a histogram: paint.c's rule */
static int half(const double *h, double from)
{
    double n = 0, c = 0;
    int i, a = (int)floor(from) + 1;
    for (i = a; i < 256; i++) n += h[i];
    for (i = a; i < 255 && (c += h[i]) * 2 < n; i++);
    return i;
}
static void greys(const int64_t h0[256], double *air, double *pap)
{
    double h[256], g[256], w = 0, m = 0, W = 0, M = 0, best = -1, c = 0;
    int t = 128, e, i, k = -1;
    for (i = 0; i < 256; i++) h[i] = (double)h0[i], W += h[i], M += h[i] * i;
    for (i = 0; i < 256; i++) {
        double a = 0, b = 0;
        for (int j = -6; j <= 6; j++) if (i + j >= 0 && i + j < 256) { const double q = exp(-j * j / 8.); a += q * h[i + j], b += q; }
        g[i] = a / b;
    }
    for (i = 0; i < 256; i++) {
        w += h[i], m += h[i] * i;
        if (w <= 0 || w >= W) continue;
        const double d = M / W * w - m, v = d * d / (w * (W - w));
        if (v > best) best = v, t = i;
    }
    for (e = 0; e < 255 && (c += h[e]) < .003 * W; e++);
    double p = half(h, t), a = e + .15 * (p - e);
    for (i = e + 2 > 3 ? e + 2 : 3; i < e + (p - e) / 2; i++) {
        int top = 1;
        for (int j = -3; j <= 3; j++) if (i + j < 256 && g[i + j] > g[i]) top = 0;
        if (top && (k < 0 || g[i] > g[k])) k = i;
    }
    if (k > 0) {
        double low = g[k];
        for (i = k; i < p; i++) if (g[i] < low) low = g[i];
        if (low < .6 * g[k]) a = k;
    }
    for (i = 0; i < 4; i++) p = half(h, (a + p) / 2);
    *air = a, *pap = p > a + 10 ? p : a + 10;
}
static int64_t (*HI)[256];
static pthread_mutex_t HMU = PTHREAD_MUTEX_INITIALIZER;
static void levels(void *c, int64_t j)   /* six windows of a bank: voxels smoothed over 2 x 2 x 2 */
{
    (void)c;
    bank *b = &BK[j];
    piece p = {};
    int64_t h[256] = {}, left = 0;
    for (int64_t i = 0; i < b->n; i++) left += !b->no[i];
    if (!left) return;
    for (int64_t i = 0, k = 0; i < b->n; i++) {
        if (b->no[i] || k++ % (left < 6 ? 1 : left / 6)) continue;
        layers_of(b, i, &p);
        for (int64_t y = 0; y + 1 < b->H; y += 3) for (int64_t x = 0; x + 1 < b->W; x += 3) for (int z = L0; z + 1 < L0 + LD; z++) {
            const uint8_t *q = p.v + (y * b->W + x) * NL + z;
            const int64_t d = b->W * NL;
            if (!q[0] || !q[1] || !q[NL] || !q[d] || !q[d + NL]) continue;
            h[(q[0] + q[1] + q[NL] + q[NL + 1] + q[d] + q[d + 1] + q[d + NL] + q[d + NL + 1] + 4) >> 3]++;
        }
    }
    pthread_mutex_lock(&HMU);
    for (int i = 0; i < 256; i++) HI[b->k][i] += h[i];
    pthread_mutex_unlock(&HMU);
    free(p.v), free(p.m), free(p.t), free(p.c);
}
static void banks(const char *list, const char *dir)
{
    FILE *f = fopen(list, "r");
    char nm[400], role[32], s[64], c[64];
    double w;
    if (!f) die("cannot open", list);
    BK = calloc(MAXB, sizeof *BK);
    while (NB < MAXB && fscanf(f, " %399s %31s %lf %63s %63s", nm, role, &w, s, c) == 5) {
        bank *b = &BK[NB++];
        snprintf(b->name, sizeof b->name, "%s/%s", dir, nm);
        b->val = !strcmp(role, "val"), b->w = w, b->s = intern(ST.s, &ST.ns, s), b->c = intern(ST.c, &ST.nc, c), b->k = pair_of(b->s, b->c);
        bank_open(b);
    }
    fclose(f);
    if (!NB) die("no bank in", list);
    HI = calloc(MAXSTY, sizeof *HI);
    pfor(NB, squares, nullptr), pfor(NB, levels, nullptr);
    for (int k = 0; k < ST.nk; k++) {
        int64_t a = 0, i = 0, v = 0; double sh = 0, t = 0;
        greys(HI[k], &ST.k[k].air, &ST.k[k].pap);
        for (int j = 0; j < NB; j++) { if (!BK[j].val) t += BK[j].w; if (BK[j].k == k) { if (BK[j].val) v += BK[j].nall; else a += BK[j].nall, i += BK[j].nink, sh += BK[j].w; } }
        printf("%-16s %-34s air %3.0f papyrus %3.0f; %lld squares, %lld with ink, %lld kept back, share %.3f\n", ST.s[ST.k[k].s].nm, ST.c[ST.k[k].c].nm, ST.k[k].air, ST.k[k].pap, (long long)a, (long long)i, (long long)v, sh / t);
    }
    fflush(stdout);
}

/* ---- the sheet's coarse shape ---- */
static int kern(double s, float *k)
{
    const int r = (int)ceil(3 * s);
    double t = 0;
    for (int i = -r; i <= r; i++) t += exp(-.5 * i * i / (s * s));
    for (int i = -r; i <= r; i++) k[i + r] = (float)(exp(-.5 * i * i / (s * s)) / t);
    return r;
}
static void blur(float *a, int64_t Z, int64_t Y, int64_t X, double s)   /* [Z][Y][X], edges repeated */
{
    float k[256], *row = xm(4 * (size_t)((Z > Y ? Z : Y) * X + X + 512));
    const int r = kern(s, k);
    for (int64_t y = 0; y < Y; y++) {   /* along z: the planes y together */
        for (int64_t z = 0; z < Z; z++) {
            float *o = row + z * X;
            memset(o, 0, 4 * (size_t)X);
            for (int t = -r; t <= r; t++) { const int64_t q = z + t < 0 ? 0 : z + t >= Z ? Z - 1 : z + t; const float *b = a + (q * Y + y) * X, w = k[t + r]; for (int64_t x = 0; x < X; x++) o[x] += w * b[x]; }
        }
        for (int64_t z = 0; z < Z; z++) memcpy(a + (z * Y + y) * X, row + z * X, 4 * (size_t)X);
    }
    for (int64_t z = 0; z < Z; z++) {
        float *p = a + z * Y * X;
        for (int64_t y = 0; y < Y; y++) {
            float *o = row + y * X;
            memset(o, 0, 4 * (size_t)X);
            for (int t = -r; t <= r; t++) { const int64_t q = y + t < 0 ? 0 : y + t >= Y ? Y - 1 : y + t; const float *b = p + q * X, w = k[t + r]; for (int64_t x = 0; x < X; x++) o[x] += w * b[x]; }
        }
        for (int64_t y = 0; y < Y; y++) {
            const float *b = row + y * X;
            float *o = p + y * X, e[X + 2 * r];
            for (int64_t x = 0; x < X + 2 * r; x++) e[x] = b[x < r ? 0 : x - r >= X ? X - 1 : x - r];
            memset(o, 0, 4 * (size_t)X);
            for (int t = 0; t <= 2 * r; t++) { const float w = k[t], *q = e + t; for (int64_t x = 0; x < X; x++) o[x] += w * q[x]; }
        }
    }
    free(row);
}
/* the coarse shape of layers L0 .. of the pixels y0 .. y0 + h, x0 .. x0 + w of a piece, blurred by s voxels: o [LD][h][w], relative grey */
static void shape_of(const piece *p, int64_t H, int64_t W, int64_t y0, int64_t x0, int64_t h, int64_t w, double air, double pap, double s, float *o)
{
    const int64_t M = (int64_t)ceil(3 * s), Q = h + 2 * M, R = w + 2 * M, Z = LD + 2;   /* one layer more on either side: the bank's own */
    float *a = xm(4 * (size_t)(Z * Q * R)), q = (float)(1 / (pap - air)), lv[256];
    for (int i = 0; i < 256; i++) { const float e = ((float)i - (float)air) * q; lv[i] = !i || e < -.3f ? (i ? -.3f : 0) : e > 1.5f ? 1.5f : e; }
    for (int64_t y = 0; y < Q; y++) for (int64_t x = 0; x < R; x++) {
        int64_t i = y0 - M + y, j = x0 - M + x;
        i = i < 0 ? 0 : i >= H ? H - 1 : i, j = j < 0 ? 0 : j >= W ? W - 1 : j;
        const uint8_t *v = p->v + (i * W + j) * NL + L0 - 1;
        for (int64_t z = 0; z < Z; z++) a[(z * Q + y) * R + x] = lv[v[z]];
    }
    blur(a, Z, Q, R, s);
    for (int64_t z = 0; z < LD; z++) for (int64_t y = 0; y < h; y++) memcpy(o + (z * h + y) * w, a + ((z + 1) * Q + y + M) * R + M, 4 * (size_t)w);
    free(a);
}
static const double SREF = 4;
static void rp_ct(double s, int ink, float *o) { o[0] = s > 0 ? (float)log2(s / SREF) : 0, o[1] = s > 0 ? 1 : -1, o[2] = ink ? 1 : -1, o[3] = 0; }

/* ---- samples ---- */
typedef struct { uint8_t *x, *w, *ink, *kn; float *c, *e, *rp, *ss, *sc, *lv; } slot;   /* x, w [D][T][T]; ink (254 p), kn (0, 1) [T][T]; c, e [D][T][T]; lv: air, 1 / (papyrus - air) */
static struct { int B, T; double noink, hole, noR, s0, s1; uint64_t seed; } TR;
static slot slot_new(int B)
{
    const size_t t = (size_t)B * (size_t)TR.T * (size_t)TR.T, n = t * LD;
    return (slot){nt_host_alloc(n), nt_host_alloc(n), nt_host_alloc(t), nt_host_alloc(t), nt_host_alloc(4 * n), nt_host_alloc(4 * n), xm(4 * NRP * (size_t)B), xm(4 * MAXSTY * (size_t)B), xm(4 * MAXSTY * (size_t)B), xm(8 * (size_t)B)};
}
static slot at(const slot *s, int64_t i)
{
    const int64_t t = (int64_t)TR.T * TR.T, n = t * LD;
    return (slot){s->x + i * n, s->w + i * n, s->ink + i * t, s->kn + i * t, s->c + i * n, s->e + i * n, s->rp + i * NRP, s->ss + i * MAXSTY, s->sc + i * MAXSTY, s->lv + 2 * i};
}
/* the window at y0, x0 of a piece; plain: nothing left out or turned (for looks at what the net has learnt) */
static void window(const bank *b, const piece *p, int64_t y0, int64_t x0, rng *r, int plain, slot o)
{
    const int64_t H = b->H, W = b->W, P = H * W, T = TR.T, t = T * T;
    const int fy = !plain && ru(r) < .5, fx = !plain && ru(r) < .5;
    const double air = ST.k[b->k].air, pap = ST.k[b->k].pap, s = plain || ru(r) < TR.noR ? 0 : TR.s0 * pow(TR.s1 / TR.s0, ru(r));
    const int told = plain || ru(r) >= TR.noink;
    for (int64_t y = 0; y < T; y++) for (int64_t x = 0; x < T; x++) {
        const int64_t i = y0 + (fy ? T - 1 - y : y), j = x0 + (fx ? T - 1 - x : x), k = i * W + j, q = y * T + x;
        const uint8_t *v = p->v + k * NL + L0, *u = p->v + (k + (j + 2 < W ? 2 : -2)) * NL + L0, *d = p->v + (k + (i + 2 < H ? 2 : -2) * W) * NL + L0;
        for (int z = 0; z < LD; z++) o.x[z * t + q] = v[z], o.w[z * t + q] = v[z] || (u[z] && d[z]);   /* a lone 0 is dark air; one among others is ground that the scan or the sheet does not have */
        const int kn = told && p->m[MASK * P + k] && p->m[V3 * P + k] && p->m[V4 * P + k] && p->m[ST3 * P + k];
        o.kn[q] = (uint8_t)kn, o.ink[q] = kn ? (uint8_t)(254 * fminf(fmaxf(mean3(p->m, P, k), 0), 1) + .5f) : 0;
    }
    if (!plain && told && ru(r) < TR.hole) {   /* a part of the window of which the net is told nothing */
        const int64_t h = (int64_t)((.15 + .5 * ru(r)) * (double)T), w = (int64_t)((.15 + .5 * ru(r)) * (double)T), a = (int64_t)(ru(r) * (double)(T - h)), c = (int64_t)(ru(r) * (double)(T - w));
        for (int64_t y = a; y < a + h; y++) memset(o.kn + y * T + c, 0, (size_t)w), memset(o.ink + y * T + c, 0, (size_t)w);
    }
    if (s > 0) {
        float *a = xm(4 * (size_t)(t * LD));
        shape_of(p, H, W, y0, x0, T, T, air, pap, s, a);
        const float g = (float)exp(.1 * rn(r)), of = (float)(.05 * rn(r));
        for (int64_t z = 0; z < LD; z++) for (int64_t y = 0; y < T; y++) for (int64_t x = 0; x < T; x++) o.c[(z * T + y) * T + x] = x_of(a[(z * T + (fy ? T - 1 - y : y)) * T + (fx ? T - 1 - x : x)] * g + of);
        free(a);
    } else memset(o.c, 0, 4 * (size_t)(t * LD));
    rp_ct(s, told, o.rp);
    memset(o.ss, 0, MAXSTY * 4), memset(o.sc, 0, MAXSTY * 4);
    if (plain || ru(r) > .1) o.ss[b->s] = 1;
    if (plain || ru(r) > .1) o.sc[b->c] = 1;
    o.lv[0] = (float)air, o.lv[1] = (float)(1 / (pap - air));
    noise(o.e, t * LD, mix(r->s));
}
static const bank *pick(rng *r, int val)
{
    double t = 0;
    for (int i = 0; i < NB; i++) t += BK[i].val == val && BK[i].nall ? BK[i].w : 0;
    if (t <= 0) die("no bank to draw from", nullptr);
    double u = ru(r) * t;
    const bank *l = nullptr;
    for (int i = 0; i < NB; i++) if (BK[i].val == val && BK[i].nall) { l = &BK[i]; if ((u -= BK[i].w) < 0) break; }
    return l;
}
static void corner(const bank *b, int64_t s, rng *r, int64_t o[2])   /* a window with square s somewhere in it */
{
    const int64_t T = TR.T, q[2] = {s / (b->W / SQ) * SQ, s % (b->W / SQ) * SQ}, N[2] = {b->H, b->W};
    for (int d = 0; d < 2; d++) { const int64_t a = q[d] + (int64_t)(ru(r) * SQ) - T / 2, m = N[d] - T; o[d] = a < 0 ? 0 : a > m ? m : a; }
}
enum { SLOTS = 8, K = 4 };   /* a job takes a piece and cuts K windows from it, for K steps that follow one another */
static struct { pthread_mutex_t mu; pthread_cond_t cv; int stop; int64_t next, taken; int left[SLOTS]; slot s[SLOTS]; } FD;
static void *feeder(void *v)
{
    (void)v;
    piece p = {};
    for (;;) {
        pthread_mutex_lock(&FD.mu);
        while (!FD.stop && FD.next / TR.B * K + K > FD.taken + SLOTS) pthread_cond_wait(&FD.cv, &FD.mu);
        if (FD.stop) { pthread_mutex_unlock(&FD.mu); return nullptr; }
        const int64_t n = FD.next++;
        pthread_mutex_unlock(&FD.mu);
        rng r = {mix(TR.seed * 0x100000001b3u + (uint64_t)n)};
        const bank *b = pick(&r, 0);
        const int ink = ru(&r) < .6 && b->nink;
        const int32_t *L = ink ? b->ink : b->all;
        const int64_t nL = ink ? b->nink : b->nall, i0 = (int64_t)(ru(&r) * (double)nL), w = L[i0] / b->ns;
        int64_t lo = i0, hi = i0;
        maps_of((bank *)b, w, &p), layers_of((bank *)b, w, &p);
        while (lo > 0 && L[lo - 1] / b->ns == w) lo--;
        while (hi + 1 < nL && L[hi + 1] / b->ns == w) hi++;
        for (int k = 0; k < K; k++) {
            const int64_t q = n / TR.B * K + k;
            slot o = at(&FD.s[q % SLOTS], n % TR.B);
            int64_t c[2];
            corner(b, L[lo + (int64_t)(ru(&r) * (double)(hi - lo + 1))] % b->ns, &r, c), window(b, &p, c[0], c[1], &r, 0, o);
            pthread_mutex_lock(&FD.mu);
            if (!--FD.left[q % SLOTS]) pthread_cond_broadcast(&FD.cv);
            pthread_mutex_unlock(&FD.mu);
        }
    }
}

/* ---- training ---- */
typedef struct { nt in, x, e, w, v; } graph;
/* from a batch to the net's answer at angles whose cosines and sines are cs, sn */
static graph step_graph(const slot *q, int64_t B, const float *four, const float *cs, const float *sn)
{
    const int64_t T = TR.T, s5[5] = {B, 1, LD, T, T}, sf[5] = {B, 1, 1, T, T}, s1[5] = {B, 1, 1, 1, 1};
    graph g;
    nt u = nt_cast(nt_input_ref(NT_U8, 5, s5, q->x), NT_F32), e = nt_input_ref(NT_F32, 5, s5, q->e), a = nt_input(NT_F32, 5, s1, cs), s = nt_input(NT_F32, 5, s1, sn), c = nt_input_ref(NT_F32, 5, s5, q->c);
    g.w = nt_cast(nt_input_ref(NT_U8, 5, s5, q->w), NT_F32), g.e = e;
    nt l = nt_input(NT_F32, 2, (int64_t[]){B, 2}, q->lv), air = nt_reshape(nt_slice(l, (int64_t[]){0, 0}, (int64_t[]){B, 1}), 5, s1), k = nt_reshape(nt_slice(l, (int64_t[]){0, 1}, (int64_t[]){B, 2}), 5, s1);
    g.x = nt_muls(nt_adds(nt_mul(nt_sub(u, air), k), -.7), 1 / .45);
    g.x = nt_mul(g.x, g.w);   /* nothing there: the middle grey, and nothing is asked */
    nt xt = nt_add(nt_mul(a, g.x), nt_mul(s, e));
    static float zz[LD];
    for (int z = 0; z < LD; z++) zz[z] = (float)(z + L0 - NL / 2) / 8;
    nt one = nt_full(NT_F32, 5, s5, 1), kn = nt_cast(nt_input_ref(NT_U8, 5, sf, q->kn), NT_F32), ink = nt_muls(nt_cast(nt_input_ref(NT_U8, 5, sf, q->ink), NT_F32), 2 / 254.);
    g.in = nt_concat(NIN, (nt[]){xt, c, nt_mul(one, nt_sub(ink, kn)), nt_mul(one, kn), nt_mul(one, nt_input(NT_F32, 5, (int64_t[]){1, 1, LD, 1, 1}, zz))}, 1);   /* ink: 1 for certain, -.52 blank ground, 0 not told */
    g.v = net(g.in, nt_input(NT_F32, 2, (int64_t[]){B, FOUR}, four), nt_input(NT_F32, 2, (int64_t[]){B, NRP}, q->rp), nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, q->ss), nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, q->sc));
    return g;
}
/* Does the net use the ink it is told? Windows kept back, rich in ink, the same noise each time; the error on inked pixels (p over .6) in the eight layers about the face, when it is told the truth, nothing, "no ink", and another
   window's ink. Truth has to be best, and the gap is how much the ink changes what the net expects to see */
enum { PRB = 8, PRN = 4 };
static struct { slot s[PRN]; uint8_t *ink[PRN], *kn[PRN]; int have; } PB;
static void probe_make(void)
{
    const int64_t t = (int64_t)TR.T * TR.T;
    piece p = {};
    rng r = {mix(4242)};
    for (int n = 0; n < PRN; n++) {
        PB.s[n] = slot_new(PRB), PB.ink[n] = xm((size_t)(PRB * t)), PB.kn[n] = xm((size_t)(PRB * t));
        for (int i = 0; i < PRB; i++) for (int tries = 0;; tries++) {
            const bank *b = pick(&r, 1);
            if (!b->nink) continue;
            const int64_t q = b->ink[(int64_t)(ru(&r) * (double)b->nink)];
            int64_t c[2], k = 0;
            maps_of((bank *)b, q / b->ns, &p), layers_of((bank *)b, q / b->ns, &p), corner(b, q % b->ns, &r, c);
            window(b, &p, c[0], c[1], &r, 1, at(&PB.s[n], i));
            for (int64_t j = 0; j < t; j++) k += PB.s[n].ink[i * t + j] > 152;
            if (k * 20 > t || tries > 20) break;
        }
        memcpy(PB.ink[n], PB.s[n].ink, (size_t)(PRB * t)), memcpy(PB.kn[n], PB.s[n].kn, (size_t)(PRB * t));
    }
    free(p.v), free(p.m), free(p.t), free(p.c), PB.have = 1;
}
static void probe(FILE *L, int64_t step)
{
    static const double tn[3] = {.4, 1.2, 3.5};
    const int64_t T = TR.T, t = T * T, B = PRB, s5[5] = {B, 1, LD, T, T};
    double er[4][3] = {}, cn[3] = {};
    float *mk = xm(4 * (size_t)(B * t * LD));
    for (int n = 0; n < PRN; n++) {
        slot *s = &PB.s[n];
        for (int64_t i = 0; i < B; i++) for (int64_t z = 0; z < LD; z++) for (int64_t j = 0; j < t; j++) mk[(i * LD + z) * t + j] = z >= 8 && z < 16 && PB.ink[n][i * t + j] > 152;
        for (int h = 0; h < 4; h++) {
            for (int64_t i = 0; i < B; i++) {
                const uint8_t *a = PB.ink[n] + (h == 3 ? (i + 1) % B : i) * t, *k = PB.kn[n] + (h == 3 ? (i + 1) % B : i) * t;
                if (h == 1) memset(s->ink + i * t, 0, (size_t)t), memset(s->kn + i * t, 0, (size_t)t);
                else if (h == 2) memset(s->ink + i * t, BLANK, (size_t)t), memcpy(s->kn + i * t, k, (size_t)t);
                else memcpy(s->ink + i * t, a, (size_t)t), memcpy(s->kn + i * t, k, (size_t)t);
                s->rp[i * NRP + 2] = h == 1 ? -1 : 1;
            }
            for (int j = 0; j < 3; j++) {
                float fr[PRB * FOUR], cs[PRB], sn[PRB], o[2];
                for (int i = 0; i < PRB; i++) fourier(atan(tn[j]), fr + i * FOUR), cs[i] = (float)cos(atan(tn[j])), sn[i] = (float)sin(atan(tn[j]));
                nt_step_begin();
                graph g = step_graph(s, B, fr, cs, sn);
                nt m = nt_mul(nt_input_ref(NT_F32, 5, s5, mk), g.w), a = nt_input(NT_F32, 5, (int64_t[]){B, 1, 1, 1, 1}, cs), b = nt_input(NT_F32, 5, (int64_t[]){B, 1, 1, 1, 1}, sn);
                nt_out(nt_sum_all(nt_mul(m, nt_square(nt_sub(g.v, nt_sub(nt_mul(a, g.e), nt_mul(b, g.x)))))), o), nt_out(nt_sum_all(m), o + 1);
                nt_step_end();
                er[h][j] += o[0]; if (!h) cn[j] += o[1];
            }
        }
    }
    char m[512]; int l = snprintf(m, sizeof m, "probe\t%lld", (long long)step);
    for (int j = 0; j < 3; j++) { const double e = er[0][j] / cn[j]; l += snprintf(m + l, sizeof m - (size_t)l, "\tnoise %.1f: %.4f, not told +%.2f%%, told none +%.2f%%, another's +%.2f%%", tn[j], e, 100 * (er[1][j] / er[0][j] - 1), 100 * (er[2][j] / er[0][j] - 1), 100 * (er[3][j] / er[0][j] - 1)); }
    printf("%s\n", m), fprintf(L, "%s\n", m), fflush(L), fflush(stdout), free(mk);
}
static int cmd_train(const char *list)
{
    const char *out = opt("--out", nullptr);
    if (!out) die("train needs --out", nullptr);
    mkdir(out, 0755);
    NP.W = (int)optd("--width", 64);
    TR.B = (int)optd("--batch", 8), TR.T = (int)optd("--win", 256), TR.seed = (uint64_t)optd("--seed", 1);
    TR.noink = optd("--noink", .1), TR.hole = optd("--hole", .15), TR.noR = optd("--noR", .4), TR.s0 = optd("--smin", 1.5), TR.s1 = optd("--smax", 12);
    if (TR.T % 32) die("--win: a multiple of 32", nullptr);
    const int64_t steps = (int64_t)optd("--steps", 1000), every = (int64_t)optd("--save", 1000), warm = (int64_t)optd("--warm", 1000), pr = (int64_t)optd("--probe", 1000), B = TR.B, T = TR.T;
    const double lr = optd("--lr", 2e-4), stop = optd("--stop", 1e9) * 60, t0 = now();
    banks(list, opt("--data", "."));
    build_params();
    printf("%.1f M parameters, batch %lld of %d x %lld x %lld; made ready in %.0f s\n", (double)NP.count / 1e6, (long long)B, LD, (long long)T, (long long)T, now() - t0);
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, NP.n, NP.p);
    o.beta2 = .99, o.wd = 1e-3;
    nt *ema = xm(sizeof(nt) * 640), *g = xm(sizeof(nt) * 640);
    for (int i = 0; i < NP.n; i++) {
        char nm[40]; int64_t s[8];
        for (int d = 0; d < nt_rank(NP.p[i]); d++) s[d] = nt_dim(NP.p[i], d);
        snprintf(nm, sizeof nm, "ema.%s", NP.nm[i]), ema[i] = nt_state(nm, nt_rank(NP.p[i]), s);
    }
    char st[1200], nf[1200], lg[1200];
    snprintf(st, sizeof st, "%s/state.nwc", out), snprintf(nf, sizeof nf, "%s/sheet.net", out), snprintf(lg, sizeof lg, "%s/loss.tsv", out);
    struct stat sb;
    int64_t at0 = 0;
    if (!stat(st, &sb)) { if (nt_load_opt(st, &o)) die("cannot read", st); at0 = o.t; printf("going on from step %lld\n", (long long)at0); }
    FILE *L = fopen(lg, at0 ? "a" : "w");
    if (!L) die("cannot write", lg);
    if (pr) probe_make();
    for (int i = 0; i < SLOTS; i++) FD.s[i] = slot_new((int)B), FD.left[i] = (int)B;
    pthread_mutex_init(&FD.mu, nullptr), pthread_cond_init(&FD.cv, nullptr);
    FD.taken = at0 / K * K, FD.next = at0 / K * B;
    pthread_t th[64];
    for (int i = 0; i < NTH; i++) pthread_create(&th[i], nullptr, feeder, nullptr);
    float *four = xm((size_t)B * FOUR * 4), *cs = xm((size_t)B * 4), *sn = xm((size_t)B * 4), *per = xm((size_t)B * 4);
    const int64_t s1[5] = {B, 1, 1, 1, 1};
    double sum[4] = {0}, cnt[4] = {0}, tl = now(), wait = 0;
    int dead = -1;
    const char *gout = opt("--gradout", nullptr);
    float *gb[640];
    for (int64_t step = FD.taken; step < steps; step++) {
        slot *q = &FD.s[step % SLOTS];
        const double w0 = now();
        pthread_mutex_lock(&FD.mu);
        while (FD.left[step % SLOTS]) pthread_cond_wait(&FD.cv, &FD.mu);
        pthread_mutex_unlock(&FD.mu);
        wait += now() - w0;
        if (step >= at0) {
            double ph[256];
            rng r = {mix(TR.seed * 77 + (uint64_t)step * 131 + 5)};
            const double u0 = ru(&r);
            for (int64_t i = 0; i < B; i++) {   /* even over 0 .. pi/2; every other window with four times the noise, every fourth about 1.2, where detail of 2.5 to 7 voxels is settled, ink's own among it */
                double u = u0 + (double)i / (double)B;
                u -= floor(u), ph[i] = (i & 3) == 3 ? atan(1.2 * tan(u * PI / 2)) : i & 1 ? atan(4 * tan(u * PI / 2)) : u * PI / 2, fourier(ph[i], four + i * FOUR), cs[i] = (float)cos(ph[i]), sn[i] = (float)sin(ph[i]);
            }
            const double f = step < warm ? (double)(step + 1) / (double)warm : .5 + .5 * cos(PI * (double)(step - warm) / (double)(steps - warm + 1));
            o.lr = lr * (f > .02 ? f : .02);
            const float dec = (float)fmin(.9995, (1 + (double)step) / (10 + (double)step));
            float l = 0, gn = 0, zero[640];
            const int look = step == at0 + 199;
            nt_step_begin();
            graph y = step_graph(q, B, four, cs, sn);
            nt a = nt_input(NT_F32, 5, s1, cs), s = nt_input(NT_F32, 5, s1, sn);
            nt d = nt_square(nt_sub(y.v, nt_sub(nt_mul(a, y.e), nt_mul(s, y.x))));
            nt li = nt_div(nt_sum(nt_mul(d, y.w), 30, 0), nt_adds(nt_sum(y.w, 30, 0), 1)), loss = nt_mean_all(li);
            nt_grad(loss, NP.n, NP.p, g);
            if (gout) for (int i = 0; i < NP.n; i++) gb[i] = xm(4 * (size_t)nt_numel(NP.p[i])), nt_out(nt_cast(g[i], NT_F32), gb[i]);
            nt G = nt_const(0);
            for (int i = 0; i < NP.n; i++) { nt n2 = nt_sum_all(nt_square(g[i])); if (look) nt_out(n2, zero + i); G = nt_add(G, n2); }
            G = nt_sqrt(G);
            nt sc = nt_min(nt_const(1), nt_recip(nt_adds(G, 1e-6)));
            for (int i = 0; i < NP.n; i++) g[i] = nt_mul(g[i], sc);
            nt_opt_step(&o, g);
            nt dc = nt_input(NT_F32, 0, nullptr, &dec);
            for (int i = 0; i < NP.n; i++) nt_assign(ema[i], nt_add(ema[i], nt_mul(nt_sub(NP.p[i], ema[i]), nt_sub(nt_const(1), dc))));
            nt_out(loss, &l), nt_out(G, &gn), nt_out(li, per);
            nt_step_end();
            if (gout) {   /* --gradout FILE: the first step's gradient before it is clipped, every parameter's f32 in the order they are made, a count before each, and the end: for a change of number formats, its cosine with f32's (NWC_GEMM=f32 NWC_PREC=f32) */
                FILE *f = fopen(gout, "wb");
                if (!f) die("cannot write", gout);
                for (int i = 0; i < NP.n; i++) { const int64_t m = nt_numel(NP.p[i]); fwrite(&m, 8, 1, f), fwrite(gb[i], 4, (size_t)m, f); }
                fclose(f), printf("gradient at step %lld, loss %.7f, norm %.6f\n", (long long)step, (double)l, (double)gn), fflush(stdout), _Exit(0);
            }
            if (!(l < 1e6f)) die("the loss blew up", nullptr);
            if (look) { dead = 0; for (int i = 0; i < NP.n; i++) if (!(zero[i] > 0)) dead++, printf("no gradient reaches %s\n", NP.nm[i]); printf("%d of %d parameters without a gradient at step 200\n", dead, NP.n); }
            for (int64_t i = 0; i < B; i++) { int k = (int)(ph[i] / (PI / 8)); k = k > 3 ? 3 : k; sum[k] += per[i], cnt[k]++; }
            const int last = step + 1 == steps || now() - t0 > stop, say = (int)optd("--say", 50);
            if ((step + 1) % say == 0 || last) {
                double t = 0; for (int k = 0; k < 4; k++) sum[k] /= cnt[k] > 0 ? cnt[k] : 1, t += sum[k] / 4;
                const double n = (double)((step + 1) % say ? (step + 1) % say : say);
                char m[256];
                snprintf(m, sizeof m, "%lld\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.2f\t%.0f\t%.0f", (long long)step + 1, t, sum[0], sum[1], sum[2], sum[3], gn, (now() - tl) * 1e3 / n, wait * 1e3 / n);
                printf("%s\n", m), fprintf(L, "%s\n", m), fflush(L), fflush(stdout);
                memset(sum, 0, sizeof sum), memset(cnt, 0, sizeof cnt), tl = now(), wait = 0;
            }
            if (pr && ((step + 1) % pr == 0 || last)) probe(L, step + 1), tl = now();
            if ((step + 1) % every == 0 || last) { if (nt_save_opt(st, &o)) die("cannot write", st); net_save(nf, ema, step + 1), tl = now(); }
            if (last) break;
        }
        pthread_mutex_lock(&FD.mu);
        FD.left[step % SLOTS] = (int)B, FD.taken = step + 1, pthread_cond_broadcast(&FD.cv);
        pthread_mutex_unlock(&FD.mu);
    }
    pthread_mutex_lock(&FD.mu), FD.stop = 1, pthread_cond_broadcast(&FD.cv), pthread_mutex_unlock(&FD.mu);
    for (int i = 0; i < NTH; i++) pthread_join(th[i], nullptr);
    const nt_mem_info mi = nt_mem_last();
    printf("a step's device memory: %.2f GB in buffers, %.2f GB in parameters; %d recomputed, %d offloaded\n", (double)mi.arena / 1e9, (double)mi.params / 1e9, mi.recompute, mi.offload);
    fclose(L);
    return 0;
}

/* ---- use ---- */
static void style_of(const char *s, const bank *own, float *ss, float *sc, double *air, double *pap)
{
    char a[200], *c;
    int is = -1, ic = -1, k = -1;
    memset(ss, 0, MAXSTY * 4), memset(sc, 0, MAXSTY * 4);
    snprintf(a, sizeof a, "%s", s), c = strchr(a, ':');
    if (c) *c++ = 0;
    if (!strcmp(a, "own")) { if (!own) die("own: of no scan", nullptr); is = own->s, ic = own->c; }
    else {
        if (strcmp(a, "any") && (is = find(ST.s, ST.ns, a)) < 0) die("the net knows no such scroll", a);
        if (c && strcmp(c, "any") && (ic = find(ST.c, ST.nc, c)) < 0) die("the net knows no such scanner", c);
    }
    for (int i = 0; i < ST.nk && k < 0; i++) if ((is < 0 || ST.k[i].s == is) && (ic < 0 || ST.k[i].c == ic) && (is >= 0 || ic >= 0)) k = i;
    if (is >= 0 && ic < 0 && !c && k >= 0) ic = ST.k[k].c;
    if (is >= 0) ss[is] = 1;
    if (ic >= 0) sc[ic] = 1;
    *air = k >= 0 ? ST.k[k].air : 45, *pap = k >= 0 ? ST.k[k].pap : 125;
}
static bank *opened(const char *dir, const char *nm)   /* a bank of --list, or any other: its greys are then measured on its own windows */
{
    char p[512];
    snprintf(p, sizeof p, "%s/%s", dir, nm);
    for (int i = 0; i < NB; i++) if (!strcmp(BK[i].name, p)) return &BK[i];
    if (!BK) BK = calloc(MAXB, sizeof *BK), HI = calloc(MAXSTY, sizeof *HI);
    if (NB == MAXB) die("too many banks", nullptr);
    bank *b = &BK[NB++];
    snprintf(b->name, sizeof b->name, "%s", p), bank_open(b);
    memset(b->no, 0, (size_t)b->n);
    char q[600], s[64] = "any", c[64] = "any";   /* BANK.sty: its scroll and scanner */
    snprintf(q, sizeof q, "%s.sty", p);
    FILE *f = fopen(q, "r");
    if (f) { if (fscanf(f, "%63s %63s", s, c) != 2) die("not a style", q); fclose(f); }
    const int is = find(ST.s, ST.ns, s), ic = find(ST.c, ST.nc, c);
    b->s = is, b->c = ic, b->k = -1;
    for (int k = 0; k < ST.nk; k++) if (ST.k[k].s == is && ST.k[k].c == ic && is >= 0) b->k = k;
    if (b->k < 0) {   /* a scan the net has not learnt from */
        int k = MAXSTY - 1;
        memset(HI[k], 0, sizeof *HI), b->k = k, levels(nullptr, b - BK);
        double air, pap;
        greys(HI[k], &air, &pap);
        if (ST.nk >= MAXSTY - 1) die("too many styles", nullptr);
        /* kept beside the known ones, without a number of its own */
        b->k = ST.nk, ST.k[ST.nk].s = -2 - (int)(b - BK), ST.k[ST.nk].c = -2, ST.k[ST.nk].air = air, ST.k[ST.nk++].pap = pap;
        fprintf(stderr, "sheet: %s: not a scan the net knows; greys of air and papyrus by its own windows %.0f %.0f\n", nm, air, pap);
    }
    return b;
}
static bank *word(const char *dir, char *w, int64_t *i) { char *c = strrchr(w, '@'); if (!c) die("BANK@WINDOW is wanted", w); *c = 0, *i = atoll(c + 1); bank *b = opened(dir, w); if (*i < 0 || *i >= b->n) die("no such window in", w); return b; }
static float *keep_of(const float *const *hint, const float *const *known, const uint8_t *decoy, int64_t H, int64_t W, int R)   /* 1: the scan stays; 0 on strokes and R pixels round them; some 6 pixels between */
{
    const int64_t A = H * W;
    float *m = xm(4 * (size_t)A), *t = xm(4 * (size_t)A);
    for (int64_t i = 0; i < A; i++) m[i] = (known[0][i] > 0 && hint[0][i] > -.2f) || (known[1][i] > 0 && hint[1][i] > -.2f) || (decoy && decoy[V3 * A + i] && decoy[V4 * A + i] && decoy[ST3 * A + i] && 2 * mean3(decoy, A, i) - 1 > -.2f);   /* p over .4: blank ground says .24 */
    for (int pass = 0; pass < 2; pass++) {   /* as far as R along rows, then along columns */
        const int64_t n = pass ? W : H, l = pass ? H : W, st = pass ? W : 1, sl = pass ? 1 : W;
        for (int64_t a = 0; a < n; a++) { int64_t last = -1 - R; for (int64_t b = 0; b < l; b++) { if (m[a * sl + b * st] > 0) last = b; t[a * sl + b * st] = b - last <= R; } last = l + R; for (int64_t b = l - 1; b >= 0; b--) { if (m[a * sl + b * st] > 0) last = b; if (last - b <= R) t[a * sl + b * st] = 1; } }
        float *e = m; m = t, t = e;
    }
    blur(m, 1, H, W, 3);
    for (int64_t i = 0; i < A; i++) m[i] = 1 - fminf(1, fmaxf(0, m[i]));
    free(t);
    return m;
}
static void dials_of(float *const *hint, float *const *known, int64_t A, double g, double x, double b, float *const *cm)   /* three dials, place by place: g on asked ink, x on the scan's own where none is asked, b on blank ground; between .3 and .5 of the readers' scale from the one to the other */
{
    for (int64_t i = 0; i < A; i++) {
        float in[2];
        for (int h = 0; h < 2; h++) in[h] = known[h][i] > 0 ? fminf(1, fmaxf(0, ((hint[h][i] + 1) / 2 - .3f) / .2f)) : 0;
        const float u = (float)(b + (g - b) * in[1]), o = (float)x * in[0] * (1 - in[1]);
        cm[0][i] = 1 - u + o, cm[1][i] = u, cm[2][i] = -o;
    }
}
static int cmd_make(const char *nf, const char *jobs, const char *out)
{
    net_load(nf, 1);
    const char *dir = opt("--data", ".");
    const int KS = (int)optd("--steps", 24), KEEP = (int)optd("--keep", 0);
    FILE *J = fopen(jobs, "r"), *O = fopen(out, "wb");
    char ct[512], ink[512], sty[200], from[32];
    double guide, off, calm, S, T0 = now(), tn = 0; char gs[64];
    int inv, made = 0;
    unsigned long long seed;
    if (!J || !O) die("cannot open", J ? out : jobs);
    while (fscanf(J, " %511s %511s %199s %31s %63s %lf %d %llu", ct, ink, sty, from, gs, &S, &inv, &seed) == 8) {
        off = 0, calm = 1; const int dials = sscanf(gs, "%lf:%lf:%lf", &guide, &off, &calm); if (dials < 1 || !isfinite(guide) || !isfinite(off) || !isfinite(calm)) die("GUIDE is a number, or two or three with colons between", gs);
        piece p = {}, q = {};
        int64_t H = (int64_t)optd("--high", 640), W = (int64_t)optd("--wide", 640), wi = 0;
        bank *b = nullptr;
        char inks[512], *plus; piece dec = {};
        snprintf(inks, sizeof inks, "%s", ink);
        if ((plus = strchr(ink, '+'))) *plus++ = 0;
        if (strcmp(ct, "-")) b = word(dir, ct, &wi), H = b->H, W = b->W, maps_of(b, wi, &p), layers_of(b, wi, &p);
        const int64_t A = H * W, N = A * LD, s5[5] = {1, 1, LD, H, W}, sf[5] = {1, 1, 1, H, W}, s1[5] = {1, 1, 1, 1, 1};
        TR.T = (int)H;
        float *x = nt_host_alloc(4 * (size_t)N), *y = nt_host_alloc(4 * (size_t)N), *x0 = nt_host_alloc(4 * (size_t)N), *y0 = nt_host_alloc(4 * (size_t)N), *c = nt_host_alloc(4 * (size_t)N), ss[MAXSTY], sc[MAXSTY], os[MAXSTY], oc[MAXSTY], *pic = xm(4 * (size_t)N);
        uint8_t *have = xm((size_t)N), *V = calloc((size_t)A, NL), *M = calloc((size_t)A, CH);
        float *hint[2], *known[2];   /* 0: the scan's own ink, 1: what is asked for */
        for (int i = 0; i < 2; i++) hint[i] = nt_host_alloc(4 * (size_t)A), known[i] = nt_host_alloc(4 * (size_t)A), memset(hint[i], 0, 4 * (size_t)A), memset(known[i], 0, 4 * (size_t)A);
        double air, pap, ia = 0, ip = 1;
        style_of(sty, b, ss, sc, &air, &pap);
        if (!strcmp(sty, "own") && b) air = ST.k[b->k].air, pap = ST.k[b->k].pap;
        memset(os, 0, sizeof os), memset(oc, 0, sizeof oc);
        if (b) { ia = ST.k[b->k].air, ip = ST.k[b->k].pap; if (b->s >= 0) os[b->s] = 1; if (b->c >= 0) oc[b->c] = 1; }
        for (int64_t i = 0; i < A; i++) for (int z = 0; z < LD; z++) {
            const int64_t k = z * A + i;
            const uint8_t g = b ? p.v[i * NL + L0 + z] : 1;
            have[k] = g > 0, pic[k] = b && g ? x_of((float)((g - ia) / (ip - ia))) : 0;
        }
        #define TELL(h, m) for (int64_t i = 0; i < A; i++) if ((m)[MASK * A + i] && (m)[V3 * A + i] && (m)[V4 * A + i] && (m)[ST3 * A + i]) known[h][i] = 1, hint[h][i] = 2 * fminf(fmaxf(mean3(m, A, i), 0), 1) - 1
        if (b) { TELL(0, p.m); }
        int told = 1;
        if (!strcmp(ink, "none")) told = 0;
        else if (!strcmp(ink, "blank")) for (int64_t i = 0; i < A; i++) known[1][i] = !b || known[0][i] > 0, hint[1][i] = known[1][i] * (2 * BLANK / 254.f - 1);
        else if (!strcmp(ink, "self")) memcpy(hint[1], hint[0], 4 * (size_t)A), memcpy(known[1], known[0], 4 * (size_t)A);
        else {
            char *e = strrchr(ink, '@');
            if (!e) die("what ink is that?", ink);
            *e = 0;
            struct stat sb;
            if (!stat(ink, &sb)) {
                FILE *f = fopen(ink, "rb");
                uint8_t *m = xm((size_t)A);
                if (!f || fseeko(f, atoll(e + 1) * A, SEEK_SET) || fread(m, 1, (size_t)A, f) != (size_t)A) die("no such map in", ink);
                fclose(f);
                for (int64_t i = 0; i < A; i++) known[1][i] = m[i] > 0, hint[1][i] = m[i] ? 2 * (float)(m[i] - 1) / 254 - 1 : 0;
                free(m);
            } else { *e = '@'; int64_t wj; bank *k = word(dir, ink, &wj); if (k->H != H || k->W != W) die("ink of another size", ink); maps_of(k, wj, &q); TELL(1, q.m); }
        }
        if (S > 0) { if (!b) die("the shape of no scan", nullptr); float *a = xm(4 * (size_t)N); shape_of(&p, H, W, 0, 0, H, W, ia, ip, S, a); for (int64_t i = 0; i < N; i++) c[i] = x_of(a[i]); free(a); } else memset(c, 0, 4 * (size_t)N);
        const double big = 64, tmin = 1. / 64, t0 = !strcmp(from, "inf") ? INFINITY : atof(from);
        float *kp = nullptr, *e0 = nullptr;
        if (plus) { int64_t wd; bank *k = word(dir, plus, &wd); if (k->H != H || k->W != W) die("decoys of another size", inks); maps_of(k, wd, &dec); }
        if (KEEP > 0 && b && t0 > 0) kp = keep_of((const float *const *)hint, (const float *const *)known, plus ? dec.m : nullptr, H, W, KEEP), e0 = xm(4 * (size_t)N);
        if (!b && !isinf(t0)) die("no scan: FROM has to be inf", nullptr);
        float *e = x, rp[2][NRP], zz[LD];
        rp_ct(S, 1, rp[1]), rp_ct(S, 0, rp[0]);
        float *cm[3] = {};   /* three dials: each acts where it has something to do; the shares of the three answers, place by place */
        if (dials == 3 && told) {
            for (int w = 0; w < 3; w++) cm[w] = nt_host_alloc(4 * (size_t)A);
            dials_of(hint, known, A, guide, b && !isinf(t0) ? off : 0, calm, cm);
            guide = calm == 1 && guide == 1 ? 1 : 2, off = isinf(t0) || !b ? 0 : off;   /* only which answers are asked for hangs on these from here */
        }
        for (int z = 0; z < LD; z++) zz[z] = (float)(z + L0 - NL / 2) / 8;
        double ph[130];
        if (KS > 128 || KS < 3) die("--steps: 3 to 128", nullptr);
        if (isinf(t0)) { ph[0] = PI / 2; for (int k = 1; k < KS; k++) ph[k] = atan(big * pow(tmin / big, (double)(k - 1) / (KS - 2))); }
        else for (int k = 0; k < KS; k++) ph[k] = atan(t0 * pow(tmin / t0, (double)k / (KS - 1)));
        ph[KS] = 0;
        const double tt = now();
        /* one answer of the net: x at angle p -> A x + C v + G (x0 - the last x0). g: how strongly the ink h is followed, o: how strongly it is led away from the scan's own: v = (1 - g + o) v(not told) + g v(h) - o v(own) */
        #define ASK(h, p_, g_, o_, sty_s, sty_c, A_, C_, G_) do { \
            float fr[FOUR], cp = (float)cos(p_), sp = (float)sin(p_), fa = (float)(A_), fc = (float)(C_), fg = (float)(G_), ow = (float)(o_), cw[3] = {1 - (float)(g_) + ow, (float)(g_), -ow}; \
            fourier(p_, fr); \
            float *const *CM = (h) ? cm : (float *const[3]){}; \
            nt_step_begin(); \
            nt xt = nt_input_ref(NT_F32, 5, s5, x), one = nt_full(NT_F32, 5, s5, 1), ci = nt_input_ref(NT_F32, 5, s5, c), zi = nt_mul(one, nt_input(NT_F32, 5, (int64_t[]){1, 1, LD, 1, 1}, zz)), nul = nt_full(NT_F32, 5, s5, 0), \
               fi = nt_input(NT_F32, 2, (int64_t[]){1, FOUR}, fr), si = nt_input(NT_F32, 2, (int64_t[]){1, MAXSTY}, sty_s), sj = nt_input(NT_F32, 2, (int64_t[]){1, MAXSTY}, sty_c), v = nullptr; \
            for (int w = 0; w < 3; w++) if (cw[w] != 0) { const int hh = w == 1 ? (h) : 0; \
                nt vw = net(nt_concat(5, (nt[]){xt, ci, w ? nt_mul(one, nt_input_ref(NT_F32, 5, sf, hint[hh])) : nul, w ? nt_mul(one, nt_input_ref(NT_F32, 5, sf, known[hh])) : nul, zi}, 1), fi, nt_input(NT_F32, 2, (int64_t[]){1, NRP}, rp[w > 0]), si, sj); \
                if (CM[w]) vw = nt_mul(vw, nt_mul(one, nt_input_ref(NT_F32, 5, sf, CM[w]))); else if (cw[w] != 1) vw = nt_mul(vw, nt_input(NT_F32, 5, s1, &cw[w])); v = v ? nt_add(v, vw) : vw; } \
            nt pc = nt_sub(nt_mul(xt, nt_input(NT_F32, 5, s1, &cp)), nt_mul(v, nt_input(NT_F32, 5, s1, &sp))); \
            nt_out(nt_add(nt_add(nt_mul(xt, nt_input(NT_F32, 5, s1, &fa)), nt_mul(v, nt_input(NT_F32, 5, s1, &fc))), nt_mul(nt_sub(pc, nt_input_ref(NT_F32, 5, s5, x0)), nt_input(NT_F32, 5, s1, &fg))), y); \
            nt_out(pc, y0); \
            nt_step_end(); } while (0)
        if (t0 > 0) {
            if (inv && b && !isinf(t0)) {   /* the steps turned round: from the scan to the noise that the net would have drawn it from */
                memcpy(x, pic, 4 * (size_t)N), memset(x0, 0, 4 * (size_t)N);
                for (int k = KS; k > 0; k--) { const double d = ph[k - 1] - ph[k], p0 = k == KS ? atan(tmin / 4) : ph[k]; ASK(0, p0, 1, 0, os, oc, cos(d), sin(d), 0); e = x, x = y, y = e; }
            } else {
                noise(x, N, mix(seed + 9001));
                if (kp) memcpy(e0, x, 4 * (size_t)N);
                if (!isinf(t0)) { const float cp = (float)cos(ph[0]), sp = (float)sin(ph[0]); for (int64_t i = 0; i < N; i++) x[i] = cp * pic[i] + sp * x[i]; }
            }
            if (kp && inv) { const double a = ph[0]; for (int64_t i = 0; i < N; i++) e0[i] = (float)((x[i] - cos(a) * pic[i]) / sin(a)); }   /* the noise that was found, as far as one angle tells it */
            memset(x0, 0, 4 * (size_t)N);
            for (int k = 0; k < KS; k++) {   /* second order, as in paint.c */
                const double p0 = ph[k], q1 = ph[k + 1], from1 = isinf(t0) ? 1 : 0, dl = k && k + 1 < KS ? log(tan(p0) / tan(q1)) : 0, r2 = dl > 0 && k > from1 ? dl / (2 * log(tan(ph[k - 1]) / tan(p0))) : 0;
                ASK(1, p0, told ? guide : 0, told && b && !isinf(t0) ? off : 0, ss, sc, cos(p0 - q1), -sin(p0 - q1), r2 * (cos(q1) - sin(q1) * cos(p0) / sin(p0)));
                e = x0, x0 = y0, y0 = e, e = x, x = y, y = e;
                if (kp) { const float cq = (float)cos(q1), sq = (float)sin(q1); for (int64_t i = 0; i < N; i++) { const float w = kp[i % A]; x[i] = w * (cq * pic[i] + sq * e0[i]) + (1 - w) * x[i], x0[i] = w * pic[i] + (1 - w) * x0[i]; } }   /* where the scan stays, it is put back at every step, with as much of its noise as the rest still has */
            }
        } else memcpy(x, pic, 4 * (size_t)N), air = ia, pap = ip;
        tn += now() - tt;
        for (int64_t i = 0; i < A; i++) {
            for (int z = 0; z < LD; z++) { const double g = air + a_of(x[z * A + i]) * (pap - air); V[i * NL + L0 + z] = !have[z * A + i] ? 0 : t0 > 0 && !(kp && kp[i] >= 1 && air == ia && pap == ip) ? (uint8_t)(g < 1 ? 1 : g > 255 ? 255 : lrint(g)) : p.v[i * NL + L0 + z]; }
            const int k = told && known[1][i] > 0, m = !b || p.m[MASK * A + i];
            for (int h = 0; h < 3; h++) M[h * A + i] = k && m ? (uint8_t)(1.5f + 127 * (hint[1][i] + 1)) : 0;   /* the maps of a made piece: the ink that was asked for */
            M[MASK * A + i] = m ? 2 : 0;
        }
        if (fwrite(V, NL, (size_t)A, O) != (size_t)A || fwrite(M, CH, (size_t)A, O) != (size_t)A) die("cannot write", out);
        made++, fprintf(stderr, "sheet: %d: %s@%lld ink %s style %s from %s guide %s shape %g invert %d\n", made, ct, (long long)wi, inks, sty, from, gs, S, inv);
        nt_host_free(x), nt_host_free(y), nt_host_free(x0), nt_host_free(y0), nt_host_free(c), free(pic), free(have), free(V), free(M);
        for (int i = 0; i < 2; i++) nt_host_free(hint[i]), nt_host_free(known[i]);
        for (int w = 0; w < 3; w++) if (cm[w]) nt_host_free(cm[w]);
        free(kp), free(e0), free(dec.v), free(dec.m), free(dec.t), free(dec.c);
        free(p.v), free(p.m), free(p.t), free(p.c), free(q.v), free(q.m), free(q.t), free(q.c);
    }
    fclose(J);
    if (fclose(O)) die("cannot write", out);
    printf("%d pieces in %.1f s, %.1f of them in the net\n", made, now() - T0, tn);
    return 0;
}
/* ---- a sheet of any size ---- */
static struct { int64_t H, W, T, O, y0, x0; float *X, *P, *N, *D, *ink, *t, *pc; double a, c, g, cp, sp; uint64_t seed; int64_t ay, ax; } PG;   /* ay, ax: the page's corner on the strip, pixels: the noise belongs to the place */
static void pg_noise(void *u, int64_t y) { (void)u; for (int64_t z = 0; z < LD; z++) for (int64_t x = 0; x < PG.W; x++) PG.X[(z * PG.H + y) * PG.W + x] = qg(mix(PG.seed + 0x9e3779b97f4a7c15u * (uint64_t)((((PG.ay + y) << 26) + PG.ax + x) * LD + z + 1))); }
static void pg_take(void *u, int64_t z) { (void)u; for (int64_t y = 0; y < PG.T; y++) memcpy(PG.t + (z * PG.T + y) * PG.T, PG.X + (z * PG.H + PG.y0 + y) * PG.W + PG.x0, 4 * (size_t)PG.T); }
static inline float pg_ramp(int64_t i) { const int64_t d = i < PG.T - 1 - i ? i : PG.T - 1 - i; return d >= PG.O ? 1 : ((float)d + .5f) / (float)PG.O; }
static void pg_give(void *u, int64_t z)
{
    (void)u;
    for (int64_t y = 0; y < PG.T; y++) {
        float *n = PG.N + (z * PG.H + PG.y0 + y) * PG.W + PG.x0, *d = PG.D + (PG.y0 + y) * PG.W + PG.x0;
        const float *v = PG.pc + (z * PG.T + y) * PG.T, wy = pg_ramp(y);
        for (int64_t x = 0; x < PG.T; x++) { const float w = wy * pg_ramp(x); n[x] += w * v[x]; if (!z) d[x] += w; }
    }
}
static void pg_step(void *u, int64_t j)   /* x at angle p, and what the net takes the picture for, to x at the next angle: as in `make` */
{
    (void)u;
    const int64_t y = j % PG.H, i0 = j * PG.W;
    for (int64_t x = 0; x < PG.W; x++) {
        const double pc = PG.N[i0 + x] / PG.D[y * PG.W + x], v = (PG.cp * PG.X[i0 + x] - pc) / PG.sp;
        PG.X[i0 + x] = (float)(PG.a * PG.X[i0 + x] + PG.c * v + PG.g * (pc - PG.P[i0 + x])), PG.P[i0 + x] = (float)pc;
    }
}
static int starts(int64_t n, int64_t t, int64_t o, int64_t shift, int64_t *s)   /* tiles of t, o over one another, that cover 0 .. n, the lattice moved back by shift */
{
    int k = 0;
    for (int64_t a = -shift; ; a += t - o) {
        const int64_t b = a < 0 ? 0 : a > n - t ? n - t : a;
        if (!k || b != s[k - 1]) { if (k == 4096) die("too large a page", nullptr); s[k++] = b; }
        if (a >= n - t) return k;
    }
}
static int cmd_page(const char *nf, const char *strip, const char *out)
{
    net_load(nf, 1);
    const int KS = (int)optd("--steps", 24);
    if (KS > 128 || KS < 3) die("--steps: 3 to 128", nullptr);
    const double guide = optd("--guide", 1), calm = optd("--calm", guide), px = 9.362e-3, big = 64, tmin = 1. / 64, T0 = now();
    char nm[1100], ln[400], word1[64];
    snprintf(nm, sizeof nm, "%s.txt", strip);
    FILE *f = fopen(nm, "r");
    if (!f) die("cannot read", nm);
    double um = 0; long long h = 0, w = 0;
    while (fgets(ln, sizeof ln, f)) if (sscanf(ln, "%63s", word1) == 1) { if (!strcmp(word1, "um")) sscanf(ln, "um %lf", &um); else if (!strcmp(word1, "n")) sscanf(ln, "n %lld %lld", &h, &w); }
    fclose(f);
    if (!(um > 1) || h < 1 || w < 1) die("no `um` or `n H W` in", nm);
    const double r = px * 1e3 / um, top = optd("--top", 0), left = optd("--left", 0);   /* strip pixels a pixel */
    const int64_t H = PG.H = 128 * (int64_t)lrint(optd("--high", (double)h * um * 1e-3) / px / 128), W = PG.W = 128 * (int64_t)lrint(optd("--wide", (double)w * um * 1e-3) / px / 128), T = PG.T = (int64_t)optd("--tile", 640), A = H * W, TA = T * T, TN = TA * LD;
    PG.O = (int64_t)optd("--over", 128), PG.seed = mix((uint64_t)optd("--seed", 1) + 9001), PG.ay = (int64_t)floor(top / px), PG.ax = (int64_t)floor(left / px);
    if (H < T || W < T) die("the page is smaller than a tile", nullptr);
    if (PG.O < 1 || 2 * PG.O > T || T % 32) die("--tile: a multiple of 32; --over: at most half of it", nullptr);
    /* the ink of this place, drawn up to the net's pixels */
    PG.ink = xm(4 * (size_t)A); uint8_t *kn = xm((size_t)A), *m = xm((size_t)(h * w));
    snprintf(nm, sizeof nm, "%s.ink", strip);
    f = fopen(nm, "rb");
    if (!f || fread(m, 1, (size_t)(h * w), f) != (size_t)(h * w)) die("cannot read all of", nm);
    fclose(f);
    for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < W; x++) {
        const double v = ((double)(PG.ay + y) + .5) * r - .5, u = ((double)(PG.ax + x) + .5) * r - .5, fv = floor(v), fu = floor(u), b = v - fv, a = u - fu;
        double s = 0, q = 0;
        for (int k = 0; k < 4; k++) { const int64_t yy = (int64_t)fv + (k >> 1), xx = (int64_t)fu + (k & 1); if (yy < 0 || xx < 0 || yy >= h || xx >= w || !m[yy * w + xx]) continue; const double z = (k >> 1 ? b : 1 - b) * (k & 1 ? a : 1 - a); s += z * (m[yy * w + xx] - 1) / 254., q += z; }
        PG.ink[y * W + x] = q > .5 ? (float)(2 * s / q - 1) : 0, kn[y * W + x] = q > .5;
    }
    free(m);
    PG.X = xm(4 * (size_t)(A * LD)), PG.P = xm(4 * (size_t)(A * LD)), PG.N = xm(4 * (size_t)(A * LD)), PG.D = xm(4 * (size_t)A);
    memset(PG.P, 0, 4 * (size_t)(A * LD));
    pfor(H, pg_noise, nullptr);
    TR.T = (int)T;
    const int64_t N = TN, s5[5] = {1, 1, LD, T, T}, sf[5] = {1, 1, 1, T, T}, s1[5] = {1, 1, 1, 1, 1};
    float *x = nt_host_alloc(4 * (size_t)N), *y = nt_host_alloc(4 * (size_t)N), *x0 = nt_host_alloc(4 * (size_t)N), *y0 = nt_host_alloc(4 * (size_t)N), *c = nt_host_alloc(4 * (size_t)N), ss[MAXSTY], sc[MAXSTY], rp[2][NRP], zz[LD], *hint[2], *known[2];
    memset(x0, 0, 4 * (size_t)N), memset(c, 0, 4 * (size_t)N);
    for (int i = 0; i < 2; i++) hint[i] = nt_host_alloc(4 * (size_t)TA), known[i] = nt_host_alloc(4 * (size_t)TA), memset(hint[i], 0, 4 * (size_t)TA), memset(known[i], 0, 4 * (size_t)TA);
    float *cm[3] = {};
    if (calm != guide) for (int i = 0; i < 3; i++) cm[i] = nt_host_alloc(4 * (size_t)TA);
    double air, pap, ph[130];
    style_of(opt("--style", "any"), nullptr, ss, sc, &air, &pap);
    rp_ct(0, 1, rp[1]), rp_ct(0, 0, rp[0]);
    for (int z = 0; z < LD; z++) zz[z] = (float)(z + L0 - NL / 2) / 8;
    ph[0] = PI / 2; for (int k = 1; k < KS; k++) ph[k] = atan(big * pow(tmin / big, (double)(k - 1) / (KS - 2)));
    ph[KS] = 0;
    static int64_t sy[4096], sx[4096];
    rng rg = {PG.seed ^ 0x517cc1b727220a95u}; long tiles = 0;
    for (int k = 0; k < KS; k++) {
        const double p0 = ph[k], q1 = ph[k + 1], dl = k && k + 1 < KS ? log(tan(p0) / tan(q1)) : 0, r2 = dl > 0 && k > 1 ? dl / (2 * log(tan(ph[k - 1]) / tan(p0))) : 0;
        const int ny = starts(H, T, PG.O, H > T ? (int64_t)(ru(&rg) * (double)(T - PG.O)) : 0, sy), nx = starts(W, T, PG.O, W > T ? (int64_t)(ru(&rg) * (double)(T - PG.O)) : 0, sx);
        memset(PG.N, 0, 4 * (size_t)(A * LD)), memset(PG.D, 0, 4 * (size_t)A);
        for (int i = 0; i < ny * nx; i++) {
            PG.y0 = sy[i / nx], PG.x0 = sx[i % nx], PG.t = x, pfor(LD, pg_take, nullptr);
            for (int64_t v = 0; v < T; v++) { memcpy(hint[1] + v * T, PG.ink + (PG.y0 + v) * W + PG.x0, 4 * (size_t)T); for (int64_t u = 0; u < T; u++) known[1][v * T + u] = kn[(PG.y0 + v) * W + PG.x0 + u]; }
            if (cm[0]) dials_of(hint, known, TA, guide, 0, calm, cm);
            ASK(1, p0, cm[0] ? 2 : guide, 0, ss, sc, 1, 0, 0);
            PG.pc = y0, pfor(LD, pg_give, nullptr);   /* the weights are added up by the first layer alone */
            tiles++;
        }
        PG.a = cos(p0 - q1), PG.c = -sin(p0 - q1), PG.g = r2 * (cos(q1) - sin(q1) * cos(p0) / sin(p0)), PG.cp = cos(p0), PG.sp = sin(p0);
        pfor(LD * H, pg_step, nullptr);
        fprintf(stderr, "sheet: step %d of %d, %d x %d tiles, %.0f s\n", k + 1, KS, ny, nx, now() - T0);
    }
    snprintf(nm, sizeof nm, "%s.made.raw", out);
    f = fopen(nm, "wb");
    if (!f) die("cannot write", nm);
    uint8_t *row = xm((size_t)(W * NL)), *mp = xm((size_t)A);
    for (int64_t v = 0; v < H; v++) {
        memset(row, 0, (size_t)(W * NL));
        for (int64_t u = 0; u < W; u++) for (int z = 0; z < LD; z++) { const double g = air + a_of(PG.X[(z * H + v) * W + u]) * (pap - air); row[u * NL + L0 + z] = (uint8_t)(g < 1 ? 1 : g > 255 ? 255 : lrint(g)); }
        if (fwrite(row, NL, (size_t)W, f) != (size_t)W) die("cannot write", nm);
    }
    for (int h3 = 0; h3 < CH; h3++) {   /* the ink that was asked for, as `make` writes it */
        for (int64_t i = 0; i < A; i++) mp[i] = h3 < 3 ? kn[i] ? (uint8_t)(1.5f + 127 * (PG.ink[i] + 1)) : 0 : h3 == MASK ? 2 : 0;
        if (fwrite(mp, 1, (size_t)A, f) != (size_t)A) die("cannot write", nm);
    }
    if (fclose(f)) die("cannot write", nm);
    snprintf(nm, sizeof nm, "%s.made.txt", out);
    f = fopen(nm, "w");
    if (!f || fprintf(f, "made-up scan: no real scroll looks or says this\num 9.362\nn %lld %lld %d\nstrip %s\nfrom %.3f %.3f mm\nstyle %s\nguide %g\nsteps %d\nseed %s\n", (long long)H, (long long)W, NL, strip, (double)PG.ay * px, (double)PG.ax * px, opt("--style", "any"), guide, KS, opt("--seed", "1")) < 0 || fclose(f)) die("cannot write", nm);
    printf("%lld x %lld pixels, %.1f x %.1f mm, %ld tiles in %.0f s\n", (long long)H, (long long)W, (double)H * px, (double)W * px, tiles, now() - T0);
    return 0;
}
static int cmd_cut(const char *list, const char *out)
{
    FILE *f = fopen(list, "r"), *o = fopen(out, "wb");
    char w[512]; int64_t n = 0;
    if (!f || !o) die("cannot open", f ? out : list);
    BK = calloc(MAXB, sizeof *BK);
    piece p = {};
    while (fscanf(f, " %511s", w) == 1) {
        char *c = strrchr(w, '@'), nm[600];
        if (!c) die("BANK@WINDOW is wanted", w);
        *c = 0, snprintf(nm, sizeof nm, "%s/%s", opt("--data", "."), w);
        bank *b = nullptr;
        for (int i = 0; i < NB && !b; i++) if (!strcmp(BK[i].name, nm)) b = &BK[i];
        if (!b) { if (NB == MAXB) die("too many banks", nullptr); b = &BK[NB++], snprintf(b->name, sizeof b->name, "%s", nm), bank_open(b); }
        const int64_t i = atoll(c + 1), A = b->H * b->W;
        if (i < 0 || i >= b->n) die("no such window in", nm);
        maps_of(b, i, &p), layers_of(b, i, &p);
        if (fwrite(p.v, NL, (size_t)A, o) != (size_t)A || fwrite(p.m, CH, (size_t)A, o) != (size_t)A) die("cannot write", out);
        n++;
    }
    fclose(f);
    if (fclose(o)) die("cannot write", out);
    fprintf(stderr, "sheet: %lld windows cut\n", (long long)n);
    return 0;
}
int main(int argc, char **argv)
{
    AC = argc, AV = argv;
    NTH = (int)optd("--threads", 8), NTH = NTH < 1 ? 1 : NTH > 64 ? 64 : NTH;
    setenv("NWC_TUNE", "0", 0), setenv("NWC_SEARCH", "0", 0), setenv("NWC_GEMM", "bf16", 0), setenv("NWC_PREC", "off", 0);
    setenv("NWC_STORE_BF16", "16", 0);   /* maps of 16 MB and more in bf16, as the convs read them: a training step in 521 ms for 608 and in half the memory, its gradient as near f32's as before (cosine .9998 and .99999 on two batches) */
    qt_init();
    if (argc > 2 && !strcmp(argv[1], "train")) return cmd_train(argv[2]);
    if (argc > 4 && !strcmp(argv[1], "make")) return cmd_make(argv[2], argv[3], argv[4]);
    if (argc > 4 && !strcmp(argv[1], "page")) return cmd_page(argv[2], argv[3], argv[4]);
    if (argc > 2 && !strcmp(argv[1], "styles")) { net_load(argv[2], 0); for (int i = 0; i < ST.nk; i++) printf("%s:%s\tair %.0f papyrus %.0f\n", ST.s[ST.k[i].s].nm, ST.c[ST.k[i].c].nm, ST.k[i].air, ST.k[i].pap); return 0; }
    if (argc > 3 && !strcmp(argv[1], "cut")) return cmd_cut(argv[2], argv[3]);
    die("train | make | page | cut | styles (see the head of src/sheet.c)", nullptr);
}
