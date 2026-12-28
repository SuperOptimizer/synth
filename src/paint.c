/* paint.c: the look of real CT on a simple render, without moving a sheet (docs/painter.md).

     paint train --list data/painter.tsv --data DIR --out DIR [--ranks 9, or 6-9 --um LO,HI --codec 16 --steps N --batch B --patch P --width W --lr X --save N --threads N --warm N --stop MIN --until STEP
                 --smin 1.2 --smax 10 --noR .125 --noT .25 --grain G: every fourth patch at noises about G, 1.2 for waves of 2.5 to 7 voxels --skip SCROLL,..: no patch of these any more; they keep their numbers, so that a training can go on]
     paint SIMPLEDIR OUTDIR --net FILE --style STYLE [--seed N: else the scroll's own] [--steps 16 --order 2|1 --tile P --batch B --whole 1 --grey AIR,PAP --rs S --rk K --rn N --turn 0|1 --gt G --labels 0|1]
     paint many JOBS.txt --net FILE ..        a line a box: SIMPLEDIR OUTDIR STYLE SEED (one start for all of them)
     paint refine ..                          a net that changes a drawing a little, taught by two critics: src/refine.h; used like a painter
     paint box ZARR OUTDIR [--um U --org Z,Y,X --n NZ,NY,NX --name NAME]   a piece of real CT as a box; it gets no `scroll` line, so that the unrolling nets' loader refuses it
     paint coarse BOXDIR OUT.f32 [--grey AIR,PAP --rs S --rk K --rn N]     R of a box, as the net gets it
     paint turn BOXDIR OUT.f32                the sheets' turn as the net gets it: cos, sin, known, at every voxel
     paint styles FILE                        the styles a net knows
   --whole 1: the box is one tile. No overlaps to pay for, so several times cheaper for boxes of 256^3 cut out for training; neighbours then only nearly agree. Sides: multiples of 16
   STYLE: a style's name as in data/painter.tsv; or SCROLL or SCROLL:SCANNER, freely mixed; or any
   DIR of the training: a folder a box, STYLE_rRANK, as `realbox.py painter` fetches them. Every scroll of the list gives the same share of the patches, whatever number of scans and boxes it has

   A diffusion net learns p(real CT | R(real CT), style); in use it is given R(simple render). R keeps where papyrus and air are and drops everything finer:
     a = (grey - air) / (papyrus - air), clipped; smoothed by .8 voxels; an S curve of steepness k about the middle grey; smoothed by s voxels; a little noise.
   In training s, k, the noise, gain, offset and a slow change of gain are drawn at random for each sample, wider than the two pictures differ; s, k and the noise are told to the net.
   The wider the blur, the more the net draws by itself: at 1.2 voxels it hands the drawing through, at 10 (some .1 mm) only the wide gaps and the shades are left. So that sheets stay where the labels have them, the
   net is also told the turn: cos and sin of 2 pi ph and where they are known. For real boxes that comes from an unroller's answer (turn.i8), for ours from the labels; a quarter of the patches go without it.
   It grows outwards in both, so the net can tell the written side, with its level fibres, from the other.

   Diffusion: angle p from 0 (picture) to pi/2 (noise): x_p = cos(p) x + sin(p) e; the net gives v = cos(p) e - sin(p) x; a step of d: x_(p-d) = cos(d) x_p - sin(d) v (DDIM, no new noise).
   The noise e at a voxel is a function of (seed, the voxel's place in the scroll), tiles lie on a lattice fixed in the scroll, and the net has no statistics over a tile: a tile that two boxes share
   whole comes out the same in both. */
#include <math.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "nt.h"
#include "nt_data.h"

#define PI 3.14159265358979323846
enum { MAXSTY = 64, FOUR = 32, NRP = 3, TCH = 3 };   /* TCH: the turn's channels: cos, sin, known */
[[noreturn]] static void die(const char *a, const char *b) { fprintf(stderr, "paint: %s%s%s\n", a, b ? ": " : "", b ? b : ""); exit(1); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("no memory", nullptr); return p; }

/* ---- options ---- */
static int AC; static char **AV;
static const char *opt(const char *k, const char *d) { for (int i = 1; i + 1 < AC; i++) if (!strcmp(AV[i], k)) return AV[i + 1]; return d; }
static double optd(const char *k, double d) { const char *s = opt(k, nullptr); return s ? atof(s) : d; }
static int opt3(const char *k, double v[3]) { const char *s = opt(k, nullptr); return s && sscanf(s, "%lf,%lf,%lf", v, v + 1, v + 2) == 3; }

/* ---- threads: fn(ctx, i) for i < n ---- */
static int NTH = 4;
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

/* ---- random numbers as functions of a place ---- */
static inline uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu; return x ^ x >> 31; }
static inline uint64_t h3(uint64_t s, int64_t z, int64_t y, int64_t x) { return mix(mix(mix(s + 0x9e3779b97f4a7c15u * (uint64_t)z) + 0xd1342543de82ef95u * (uint64_t)y) + 0x2545f4914f6cdd1du * (uint64_t)x); }
static inline float gauss(uint64_t h)
{
    const float u = ((float)(h >> 40) + .5f) * 0x1p-24f, v = (float)(h & 0xffffff) * 0x1p-24f;
    return sqrtf(-2 * logf(u)) * cosf((float)(2 * PI) * v);
}
typedef struct { uint64_t s; } rng;
static double ru(rng *r) { r->s += 0x9e3779b97f4a7c15u; return (double)(mix(r->s) >> 11) * 0x1p-53; }
static double rn(rng *r) { r->s += 0x9e3779b97f4a7c15u; return gauss(mix(r->s)); }

/* ---- R ---- */
static int kern(double s, float *k)   /* a gaussian, cut at 3 s; its radius */
{
    const int r = (int)ceil(3 * s);
    double t = 0;
    for (int i = -r; i <= r; i++) t += exp(-.5 * i * i / (s * s));
    for (int i = -r; i <= r; i++) k[i + r] = (float)(exp(-.5 * i * i / (s * s)) / t);
    return r;
}
typedef struct { float *a, *b; const int64_t *n; const float *k; int r, ax; } smj;
static void smrow(void *c, int64_t i)   /* a plane of b from a, edges repeated. ax 0: planes are y, the sum runs over z */
{
    const smj *j = c;
    const int64_t *n = j->n, X = n[2], P = n[1] * X;
    const int r = j->r;
    if (j->ax == 0) {
        for (int64_t z = 0; z < n[0]; z++) {
            float *o = j->b + z * P + i * X;
            memset(o, 0, (size_t)X * 4);
            for (int t = -r; t <= r; t++) {
                const int64_t q = z + t < 0 ? 0 : z + t >= n[0] ? n[0] - 1 : z + t;
                const float *s = j->a + q * P + i * X, w = j->k[t + r];
                for (int64_t x = 0; x < X; x++) o[x] += w * s[x];
            }
        }
        return;
    }
    float row[X + 2 * r];
    for (int64_t y = 0; y < n[1]; y++) {
        float *o = j->b + i * P + y * X;
        memset(o, 0, (size_t)X * 4);
        if (j->ax == 1) {
            for (int t = -r; t <= r; t++) {
                const int64_t q = y + t < 0 ? 0 : y + t >= n[1] ? n[1] - 1 : y + t;
                const float *s = j->a + i * P + q * X, w = j->k[t + r];
                for (int64_t x = 0; x < X; x++) o[x] += w * s[x];
            }
        } else {
            const float *s = j->a + i * P + y * X;
            for (int64_t x = 0; x < X + 2 * r; x++) row[x] = s[x < r ? 0 : x - r >= X ? X - 1 : x - r];
            for (int t = 0; t <= 2 * r; t++) { const float w = j->k[t], *q = row + t; for (int64_t x = 0; x < X; x++) o[x] += w * q[x]; }
        }
    }
}
static void smooth(float **a, float **b, const int64_t n[3], double s, int par)   /* *a smoothed; *b: as much room; the two may change places */
{
    float k[256];
    if (s > 40) die("a blur over 40 voxels", nullptr);
    const int r = kern(s, k);
    for (int ax = 0; ax < 3; ax++) {
        smj j = {*a, *b, n, k, r, ax};
        const int64_t m = ax ? n[0] : n[1];
        if (par) pfor(m, smrow, &j); else for (int64_t i = 0; i < m; i++) smrow(&j, i);
        float *t = *a; *a = *b, *b = t;
    }
}
typedef struct { double s, k, n; } rpar;   /* blur, steepness, noise */
static const double PRE = .8, SNONE = 40;   /* SNONE: a blur so wide stands for no picture at all: c is 0 and the turn alone says what to draw */
static int reach(double s) { return (int)ceil(3 * PRE) + (int)ceil(3 * s) + 1; }   /* how far R looks */
/* a: relative grey (air 0, papyrus 1), clipped here; becomes R(a) without its noise */
static void coarse(float **a, float **b, const int64_t n[3], const rpar *r, int par)
{
    const int64_t N = n[0] * n[1] * n[2];
    for (int64_t i = 0; i < N; i++) (*a)[i] = (*a)[i] < -.3f ? -.3f : (*a)[i] > 1.5f ? 1.5f : (*a)[i];
    smooth(a, b, n, PRE, par);
    if (r->k > .05) {
        const float k = (float)r->k, q = .5f / tanhf(k / 2);
        for (int64_t i = 0; i < N; i++) (*a)[i] = .5f + q * tanhf(k * ((*a)[i] - .5f));
    }
    smooth(a, b, n, r->s, par);
}
/* the net's own scale of the picture: relative grey a -> x, about 0 +- 1 over real boxes */
static inline float x_of(float a) { return (a - .7f) / .45f; }
static inline float a_of(float x) { return x * .45f + .7f; }

/* ---- the net ---- */
static struct { nt p[512]; char nm[512][24]; int n, k, W, T; int64_t count; uint64_t seed; double bound, hp; } NP;   /* bound, hp: a refiner (src/refine.h), else 0. T: 1: the net is told the sheets' turn (nets of before 27 December 2026: 0) */
static nt par(const char *what, int rank, const int64_t *sh, double std)   /* made at the first build, the same ones after */
{
    if (NP.k < NP.n) return NP.p[NP.k++];
    if (NP.n == 512) die("too many parameters", nullptr);
    char *nm = NP.nm[NP.n];
    snprintf(nm, 24, "%s%d", what, NP.n);
    nt p = nt_param(nm, rank, sh);
    if (std > 0) nt_init_normal(p, std, ++NP.seed);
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
static nt lin(nt x, int64_t out, double gain)
{
    const int64_t in = nt_dim(x, -1);
    return nt_add(nt_matmul(x, par("l", 2, (int64_t[]){in, out}, gain / sqrt((double)in))), par("lb", 1, &out, 0));
}
/* each voxel's channels to unit mean square: nothing is taken over a tile, so a tile's answer does not hang on how it was cut */
static nt norm(nt x) { return nt_mul(x, nt_rsqrt(nt_adds(nt_mean(nt_square(x), 2, 1), 1e-4))); }
static nt block(nt x, int64_t co, nt e)
{
    const int64_t B = nt_dim(x, 0);
    nt h = conv(nt_silu(norm(x)), co, 3, 1, 1);
    nt f = lin(e, 2 * co, .1), g = nt_reshape(nt_slice(f, (int64_t[]){0, 0}, (int64_t[]){B, co}), 5, (int64_t[]){B, co, 1, 1, 1}),
       o = nt_reshape(nt_slice(f, (int64_t[]){0, co}, (int64_t[]){B, 2 * co}), 5, (int64_t[]){B, co, 1, 1, 1});
    h = nt_add(nt_mul(norm(h), nt_adds(g, 1)), o);
    h = conv(nt_silu(h), co, 3, 1, 1e-3);
    return nt_add(nt_dim(x, 1) == co ? x : conv(x, co, 1, 1, 1), h);
}
/* xt, c [B][1][P^3]; tn [B][TCH][P^3]: cos and sin of 2 pi turn and 1 where it is known, 0 0 0 where not (NP.T 0: not read); four [B][FOUR] of the angle; rp [B][NRP]; ss, sc [B][MAXSTY]: the weights of scrolls and scanners (all 0: any). v [B][1][P^3] */
static nt net(nt xt, nt c, nt tn, nt four, nt rp, nt ss, nt sc)
{
    const int64_t W = NP.W, w[4] = {W, 2 * W, 3 * W, 4 * W}, E = 4 * W;
    const int two[3] = {2, 2, 2};
    NP.k = 0;
    nt e = nt_add(nt_add(lin(four, E, 1), lin(rp, E, 1)), nt_add(lin(ss, E, 4), lin(sc, E, 4)));
    e = nt_silu(lin(nt_silu(e), E, 1));
    nt in = nt_concat(NP.T ? 3 : 2, (nt[]){xt, c, tn}, 1), sk[4], h = conv(nt_pixel_unshuffle(in, two), W, 3, 1, 1);
    for (int i = 0; i < 4; i++) {
        if (i) h = conv(h, w[i], 3, 2, 1);
        h = block(h, w[i], e), h = block(h, w[i], e);
        sk[i] = h;
    }
    for (int i = 2; i >= 0; i--) {
        h = conv(nt_upsample_nearest(h, two), w[i], 3, 1, 1);
        h = block(nt_concat(2, (nt[]){h, sk[i]}, 1), w[i], e), h = block(h, w[i], e);
    }
    /* back to whole voxels, and two convs there, so that the pairs of voxels the net works in leave no grid */
    h = nt_pixel_shuffle(conv(nt_silu(norm(h)), 64, 3, 1, 1), two);
    h = conv(nt_concat(2, (nt[]){h, in}, 1), 16, 3, 1, 1);
    return conv(nt_silu(h), 1, 3, 1, 1e-3);
}
static void fourier(double p, float *o) { for (int i = 0; i < FOUR / 2; i++) { const double f = exp2(i * 7. / (FOUR / 2 - 1)); o[2 * i] = (float)sin(f * p), o[2 * i + 1] = (float)cos(f * p); } }
static void rp_of(const rpar *r, float *o) { o[0] = (float)(NP.T ? log2(r->s / 3) : r->s - 2), o[1] = (float)(r->k / 3 - 1), o[2] = (float)(r->n * 10 - .5); }

/* the angles of a picture drawn in K steps, from pi/2 (noise alone) to 0. With even angles all that is wide is settled in the first step and comes out as a mean; so for the newer nets the noise falls by the
   same factor each step, from 2K times the picture to 1/2K of it */
static void sched(int K, double *ph)
{
    ph[0] = PI / 2;
    for (int k = 1; k < K; k++) ph[k] = NP.T ? atan(2 * K * pow(.25 / K / K, K > 2 ? (k - 1.) / (K - 2) : .5)) : PI / 2 * (K - k) / K;
    ph[K] = 0;
}

/* ---- styles, and the net's file: text up to an empty line, then every parameter's f32 in the order they are made ---- */
typedef struct { char nm[64]; } name;
static struct { int ns, nc, nk; name s[MAXSTY], c[MAXSTY]; struct { int s, c; double air, pap; char nm[64]; } k[256]; } ST;   /* scrolls, scanners, and the styles seen: a pair of them, its greys, its name */
static int intern(name *v, int *n, const char *s)
{
    for (int i = 0; i < *n; i++) if (!strcmp(v[i].nm, s)) return i;
    if (*n == MAXSTY) die("too many styles", s);
    snprintf(v[*n].nm, sizeof v[*n].nm, "%s", s);
    return (*n)++;
}
static int find(const name *v, int n, const char *s) { for (int i = 0; i < n; i++) if (!strcmp(v[i].nm, s)) return i; return -1; }
static void net_save(const char *path, const nt *p, int64_t step)
{
    char tmp[1200];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) die("cannot write", tmp);
    fprintf(f, "painter 1\nwidth %d\nturn %d\nstep %lld\n", NP.W, NP.T, (long long)step);
    if (NP.bound > 0) fprintf(f, "refine %g %g\n", NP.bound, NP.hp);
    for (int i = 0; i < ST.ns; i++) fprintf(f, "scroll %s\n", ST.s[i].nm);
    for (int i = 0; i < ST.nc; i++) fprintf(f, "scanner %s\n", ST.c[i].nm);
    for (int i = 0; i < ST.nk; i++) fprintf(f, "style %d %d %.1f %.1f %s\n", ST.k[i].s, ST.k[i].c, ST.k[i].air, ST.k[i].pap, ST.k[i].nm);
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
static void build_params(void)   /* a graph thrown away: it makes the parameters */
{
    const int64_t s[5] = {1, 1, 16, 16, 16};
    nt_step_begin();
    nt x = nt_full(NT_F32, 5, s, 0);
    (void)net(x, x, nt_full(NT_F32, 5, (int64_t[]){1, TCH, 16, 16, 16}, 0), nt_full(NT_F32, 2, (int64_t[]){1, FOUR}, 0), nt_full(NT_F32, 2, (int64_t[]){1, NRP}, 0), nt_full(NT_F32, 2, (int64_t[]){1, MAXSTY}, 0), nt_full(NT_F32, 2, (int64_t[]){1, MAXSTY}, 0));
    nt_step_end();
}
static FILE *net_head(const char *path)
{
    FILE *f = fopen(path, "rb");
    char l[256], a[64];
    int v = 0;
    if (!f || !fgets(l, sizeof l, f) || strncmp(l, "painter 1", 9)) die("not a painter's net", path);
    while (fgets(l, sizeof l, f) && l[0] != '\n') {
        int s, c; double x, y;
        if (sscanf(l, "width %d", &v) == 1) NP.W = v;
        else if (sscanf(l, "turn %d", &v) == 1) NP.T = v;
        else if (sscanf(l, "refine %lf %lf", &x, &y) == 2) NP.bound = x, NP.hp = y;
        else if (sscanf(l, "scroll %63s", a) == 1) intern(ST.s, &ST.ns, a);
        else if (sscanf(l, "scanner %63s", a) == 1) intern(ST.c, &ST.nc, a);
        else if (sscanf(l, "style %d %d %lf %lf %63s", &s, &c, &x, &y, a) == 5 && ST.nk < 256) strcpy(ST.k[ST.nk].nm, a), ST.k[ST.nk].s = s, ST.k[ST.nk].c = c, ST.k[ST.nk].air = x, ST.k[ST.nk++].pap = y;
    }
    return f;
}
static void net_load(const char *path)
{
    FILE *f = net_head(path);
    if (NP.W < 8) die("no width", path);
    build_params();
    for (int i = 0; i < NP.n; i++) {
        const size_t n = (size_t)nt_numel(NP.p[i]);
        float *b = xm(n * 4);
        if (fread(b, 4, n, f) != n) die("short file", path);
        nt_param_set(NP.p[i], b), free(b);
    }
    fclose(f);
}

/* ---- boxes ---- */
typedef struct { double um, org[3]; int64_t n[3]; char text[4096]; uint8_t *ct; int8_t *t; } box;   /* t: the turn, [TCH][n / 2], or null */
static uint8_t *slurp(const char *path, size_t n)
{
    FILE *f = fopen(path, "rb");
    uint8_t *b = xm(n);
    if (!f || fread(b, 1, n, f) != n) die("cannot read, or too short", path);
    fclose(f);
    return b;
}
static void spit(const char *path, const void *b, size_t n) { FILE *f = fopen(path, "wb"); if (!f || fwrite(b, 1, n, f) != n || fclose(f)) die("cannot write", path); }
static int MAPPED;   /* 1: a box's picture is mapped, not read: many boxes, more than the memory holds. 2: so, but the turn is made from ph.f32 where there is no turn.i8 */
static uint8_t *mapped(const char *path, size_t n)
{
    const int f = open(path, O_RDONLY);
    struct stat sb;
    if (f < 0 || fstat(f, &sb) || (size_t)sb.st_size < n) die("cannot read, or too short", path);
    void *b = mmap(nullptr, n, PROT_READ, MAP_SHARED, f, 0);
    if (b == MAP_FAILED) die("cannot map", path);
    close(f);
    return b;
}
static box box_load(const char *dir)
{
    box b = {0};
    char p[1200], l[256];
    snprintf(p, sizeof p, "%s/box.txt", dir);
    FILE *f = fopen(p, "r");
    if (!f) die("no box", p);
    size_t at = 0;
    while (fgets(l, sizeof l, f)) {
        long long a, c, d;
        if (sscanf(l, "n %lld %lld %lld", &a, &c, &d) == 3) b.n[0] = a, b.n[1] = c, b.n[2] = d;
        sscanf(l, "um %lf", &b.um), sscanf(l, "org %lf %lf %lf", b.org, b.org + 1, b.org + 2);
        if (at + strlen(l) + 2 < sizeof b.text) at += (size_t)sprintf(b.text + at, "%s", l);
    }
    fclose(f);
    if (at && b.text[at - 1] != '\n') strcat(b.text, "\n");
    if (b.n[0] < 1 || b.n[1] < 1 || b.n[2] < 1 || b.um <= 0) die("box.txt lacks n or um", p);
    snprintf(p, sizeof p, "%s/ct.u8", dir);
    b.ct = (MAPPED ? mapped : slurp)(p, (size_t)(b.n[0] * b.n[1] * b.n[2]));
    /* where the sheets run: turn.i8 (cos, sin, sure, x 127; half resolution), as made for real boxes from an unroller's answer, else the labels' own ph.f32 */
    const size_t H = (size_t)((b.n[0] / 2) * (b.n[1] / 2) * (b.n[2] / 2));
    struct stat sb;
    snprintf(p, sizeof p, "%s/turn.i8", dir);
    if (!stat(p, &sb)) b.t = (int8_t *)(MAPPED ? mapped : slurp)(p, H * TCH);
    else if (snprintf(p, sizeof p, "%s/ph.f32", dir), MAPPED != 1 && !stat(p, &sb)) {
        float *h = (float *)slurp(p, H * 4);
        b.t = xm(H * TCH);
        for (size_t i = 0; i < H; i++) { const int ok = isfinite(h[i]) != 0; const float a = ok ? (float)(2 * PI) * (h[i] - floorf(h[i])) : 0; b.t[i] = ok ? (int8_t)lrintf(127 * cosf(a)) : 0, b.t[H + i] = ok ? (int8_t)lrintf(127 * sinf(a)) : 0, b.t[2 * H + i] = ok ? 127 : 0; }
        free(h);
    }
    return b;
}
/* the turn at voxel e of a box of n: between the 8 cells about it, each by how sure it is; known where they are sure by half and agree */
static void turn_at(const int8_t *t, const int64_t n[3], const int64_t e[3], float o[TCH])
{
    const int64_t m[3] = {n[0] / 2, n[1] / 2, n[2] / 2}, H = m[0] * m[1] * m[2];
    int64_t i[3][2]; float w[3][2], c = 0, s = 0, q = 0;
    for (int d = 0; d < 3; d++) {
        const int64_t a = (e[d] - 1) >> 1;
        i[d][0] = a < 0 ? 0 : a >= m[d] ? m[d] - 1 : a, i[d][1] = a + 1 >= m[d] ? m[d] - 1 : a + 1, w[d][1] = e[d] & 1 ? .25f : .75f, w[d][0] = 1 - w[d][1];
    }
    for (int k = 0; k < 8; k++) {
        const int64_t j = (i[0][k >> 2] * m[1] + i[1][k >> 1 & 1]) * m[2] + i[2][k & 1];
        const float g = w[0][k >> 2] * w[1][k >> 1 & 1] * w[2][k & 1] * (float)t[2 * H + j];
        c += g * (float)t[j], s += g * (float)t[H + j], q += g;
    }
    const float l = sqrtf(c * c + s * s) / 127;
    if (q < 63.5f || l < .4f * q) { o[0] = o[1] = o[2] = 0; return; }
    o[0] = c / 127 / l, o[1] = s / 127 / l, o[2] = 1;
}
/* The levels of air and papyrus of one scan, from its boxes' histogram, smoothed so that noise does not widen it. Air: the peak in the lower half, if it stands clear; packed scans have none, there it is a little (.15) above the lowest .3 %.
   Papyrus: the middle of what is over half way. By this rule solid ground, smoothed by 6 voxels, lies at 1.07 in the middle of 51 scans, 1.03 to 1.16 in four of five. (Until step 7,000 of the second painter air was the lowest .3 %, and that came
   out at 1 to 7 for ten of the new reconstructions, where it lies at 41 to 48) */
static int half(const double *h, double from)   /* the middle of a histogram's part above `from` */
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
    for (i = 0; i < 256; i++) {   /* Otsu's cut, to begin with */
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
/* A drawn box's two levels, brought to the same rule. The drawing says its grey of air and of papyrus without a pore (`grey AIR PAPYRUS`), and its solid ground, smoothed by 6 voxels, lies at .87 of the way: FULL puts that where solid ground lies in
   real scans. With the drawing's own levels the net was told that solid papyrus is a sixth too thin, and filled it with holes. */
static const double FULL = .81;
static int drawn_greys(const char *text, double *air, double *pap)
{
    const char *l = strstr(text, "grey ");
    double p;
    if (!l || sscanf(l, "grey %lf %lf", air, &p) != 2 || p <= *air) return 0;
    *pap = *air + (NP.n && !NP.T ? 1 : FULL) * (p - *air);   /* (the first painters' nets learned with other levels: as they were) */
    return 1;
}
/* What is masked in a scan, block by block (4^3 voxels) over the window lo .. hi of a box: blocks that are 0 throughout, and `grow` blocks next to them. A lone 0 is air as dark as the scale goes: the new reconstructions cut it off there, up to a
   twelfth of the dark voxels. bo: the first block, bn: how many */
enum { BK = 4 };
static uint8_t *blank(const uint8_t *u, const int64_t n[3], const int64_t lo[3], const int64_t hi[3], int grow, int64_t bo[3], int64_t bn[3])
{
    for (int d = 0; d < 3; d++) {
        int64_t a = (lo[d] < 0 ? 0 : lo[d]) / BK - grow, b = ((hi[d] > n[d] ? n[d] : hi[d]) - 1) / BK + grow;
        const int64_t e = (n[d] - 1) / BK;
        bo[d] = a < 0 ? 0 : a, bn[d] = (b > e ? e : b) - bo[d] + 1;
    }
    const size_t N = (size_t)(bn[0] * bn[1] * bn[2]);
    uint8_t *m = xm(N), *t = xm(N);
    for (int64_t z = 0, i = 0; z < bn[0]; z++) for (int64_t y = 0; y < bn[1]; y++) for (int64_t x = 0; x < bn[2]; x++, i++) {
        const int64_t z0 = (z + bo[0]) * BK, y0 = (y + bo[1]) * BK, x0 = (x + bo[2]) * BK;
        int any = 0;
        for (int64_t c = z0; c < z0 + BK && c < n[0] && !any; c++) for (int64_t b = y0; b < y0 + BK && b < n[1] && !any; b++) for (int64_t a = x0; a < x0 + BK && a < n[2]; a++) any |= u[(c * n[1] + b) * n[2] + a];
        m[i] = !any;
    }
    const int64_t st[3] = {bn[1] * bn[2], bn[2], 1};
    for (int g = 0; g < grow; g++) for (int d = 0; d < 3; d++) {
        memcpy(t, m, N);
        for (int64_t i = 0; i < (int64_t)N; i++) if (!t[i]) { const int64_t k = i / st[d] % bn[d]; m[i] = (k > 0 && t[i - st[d]]) || (k + 1 < bn[d] && t[i + st[d]]); }
    }
    free(t);
    return m;
}
static void hist_add(const uint8_t *u, const int64_t n[3], int64_t h[256])   /* of the middle of a box, up to 160^3, smoothed by 1.5 voxels; without what is masked and what the smoothing mixes with it */
{
    int64_t m[3], o[3];
    for (int d = 0; d < 3; d++) m[d] = n[d] < 160 ? n[d] : 160, o[d] = (n[d] - m[d]) / 2;
    const size_t N = (size_t)(m[0] * m[1] * m[2]);
    float *a = xm(N * 4), *t = xm(N * 4);
    int64_t hi[3] = {o[0] + m[0], o[1] + m[1], o[2] + m[2]}, bo[3], bn[3];
    uint8_t *z = xm(N), *bl = blank(u, n, o, hi, 2, bo, bn);
    for (int64_t i = 0, k = 0; k < m[0]; k++) for (int64_t y = 0; y < m[1]; y++) for (int64_t x = 0; x < m[2]; x++, i++) {
        a[i] = u[((k + o[0]) * n[1] + y + o[1]) * n[2] + x + o[2]];
        z[i] = !bl[(((k + o[0]) / BK - bo[0]) * bn[1] + (y + o[1]) / BK - bo[1]) * bn[2] + (x + o[2]) / BK - bo[2]];
    }
    smooth(&a, &t, m, 1.5, 1);
    for (size_t i = 0; i < N; i++) if (z[i]) h[(int)(a[i] + .5f)]++;
    free(a), free(t), free(z), free(bl);
}
static void box_greys(const box *b, double *air, double *pap)
{
    double v[3];
    const char *g = opt("--grey", nullptr);
    if (g && sscanf(g, "%lf,%lf", v, v + 1) == 2) { *air = v[0], *pap = v[1]; return; }
    if (drawn_greys(b->text, air, pap)) return;   /* the renderer's own, if it says so: the same in every box of a scroll */
    int64_t h[256] = {0};
    hist_add(b->ct, b->n, h);
    greys(h, air, pap);
    fprintf(stderr, "paint: greys of air and papyrus guessed from this box alone: %.0f %.0f; give --grey so that all boxes of a scroll have the same\n", *air, *pap);
}

/* ---- training ---- */
static float QT[4097];   /* normal quantiles: for training, where many are wanted and the far tail does not matter */
static void qt_init(void)
{
    double x = -4;   /* the normal's quantiles at (i + .5) / 4097, by Newton from the last */
    for (int i = 0; i <= 4096; i++) {
        const double p = (i + .5) / 4097;
        for (int k = 0; k < 30; k++) { const double e = .5 * erfc(-x / sqrt(2)) - p, d = exp(-.5 * x * x) / sqrt(2 * PI); double s = e / d; s = s > .5 ? .5 : s < -.5 ? -.5 : s; x -= s; if (fabs(s) < 1e-12) break; }
        QT[i] = (float)x;
    }
}
static inline float qg(uint64_t b) { const int i = (int)(b & 4095); return QT[i] + (QT[i + 1] - QT[i]) * (float)(b >> 12 & 511) * (1.f / 512); }

typedef struct { uint8_t *u; const int8_t *t; int64_t n[3]; int s, c; double air, pap, wt; } vol;   /* t: the turn, as in box; wt: the share of the patches cut from it */
static struct { vol *v; int n; double tot; } DV;
static struct { int B, P, codec; double s0, s1, noR, noT; uint64_t seed; } TR;   /* s0, s1: R's blur; noR, noT: the shares of patches without R, without the turn */
typedef struct { float *x, *c, *w, *e, *t, *rp, *ss, *sc; int64_t step; int *vol; uint8_t *bad; int64_t (*at)[3]; } batch;   /* if there: bad, each sample's voxels of grey 0; vol and at, given: which box each is cut from, and where */
typedef struct { batch *b; } bjob;
/* The scans on the server are coded with loss in cubes of 16^3, and at the cubes' faces the grey jumps by some 2 more than elsewhere. Voxels on a face do not count in the loss, so the net never learns to
   draw them (a box begins on a face: realbox.py's do) */
static uint8_t CF[1 << 14];
static void ahead(const uint8_t *u, const int64_t n[3], const int64_t lo[3], const int64_t hi[3], int f, int vols)   /* the window's pages of mapped volumes asked for at once, not one by one as they are touched: boxes that do not all fit into memory */
{
#ifdef MADV_WILLNEED
    const int64_t X = n[2] / f, Y = n[1] / f, Z = n[0] / f, z1 = (hi[0] > n[0] ? n[0] : hi[0]) / f, y0 = (lo[1] < 0 ? 0 : lo[1]) / f, y1 = (hi[1] > n[1] ? n[1] : hi[1]) / f;
    for (int v = 0; v < vols; v++) for (int64_t z = (lo[0] < 0 ? 0 : lo[0]) / f; z < z1; z++) {
        const uintptr_t a = (uintptr_t)(u + ((v * Z + z) * Y + y0) * X), b = a & ~(uintptr_t)4095;
        madvise((void *)b, (size_t)(a - b) + (size_t)((y1 - y0) * X), MADV_WILLNEED);
    }
#else
    (void)u, (void)n, (void)lo, (void)hi, (void)f, (void)vols;
#endif
}
static void sample(void *cx, int64_t i)   /* sample i of a step: a function of (seed, step, i) */
{
    batch *b = ((bjob *)cx)->b;
    const int P = TR.P;
    rng r = {mix(TR.seed ^ mix((uint64_t)b->step * 1000003u + (uint64_t)i + 1))};
    double pick = ru(&r) * DV.tot;
    int q = 0;
    while (q + 1 < DV.n && (pick -= DV.v[q].wt) > 0) q++;
    const vol *v = &DV.v[q];
    if (b->vol) v = &DV.v[b->vol[i]];
    int64_t o[3];
    for (int d = 0; d < 3; d++) o[d] = (int64_t)(ru(&r) * (double)(v->n[d] - P + 1));
    if (b->vol) memcpy(o, b->at[i], sizeof o);
    const int fz = ru(&r) < .5, fy = ru(&r) < .5, fx = ru(&r) < .5, sw = ru(&r) < .5;   /* mirrored, and y with x; z stays z: scanners and scrolls tell it apart */
    /* R, wider than it is used: blur, curve, gain, offset, a slow change of gain from corner to corner. A wide blur leaves a faint picture, so its noise is less too */
    rpar R = {TR.s0 * pow(TR.s1 / TR.s0, ru(&r)), 6 * ru(&r), .2 * pow(ru(&r), 1.5)};
    const int noR = ru(&r) < TR.noR, noT = !v->t || ru(&r) < TR.noT;
    if (R.s > 2) R.n *= 2 / R.s;
    if (noR) R = (rpar){SNONE, 0, 0};
    const int M = noR ? 0 : reach(R.s), Q = P + 2 * M;
    const int64_t nq[3] = {Q, Q, Q}, N = (int64_t)Q * Q * Q, PP = (int64_t)P * P * P;
    float *a = xm((size_t)N * 4), *t = xm((size_t)N * 4), *x = b->x + i * PP, *w = b->w + i * PP, *c = b->c + i * PP, *tn = b->t + i * PP * TCH;
    if (noT) memset(tn, 0, (size_t)PP * TCH * 4);
    const float air = (float)v->air, k = (float)(1 / (v->pap - v->air));
    int64_t lo[3], hi[3], bo[3], bn[3];
    for (int d = 0; d < 3; d++) lo[d] = o[d] - M, hi[d] = lo[d] + Q;
    ahead(v->u, v->n, lo, hi, 1, 1);
    if (!noT) ahead((const uint8_t *)v->t, v->n, o, (int64_t[]){o[0] + P, o[1] + P, o[2] + P}, 2, 3);
    uint8_t *bl = blank(v->u, v->n, lo, hi, 1, bo, bn);
    for (int z = 0; z < Q; z++) for (int y = 0; y < Q; y++) for (int xx = 0; xx < Q; xx++) {
        int64_t e[3] = {fz ? Q - 1 - z : z, fy ? Q - 1 - y : y, fx ? Q - 1 - xx : xx};
        if (sw) { const int64_t m = e[1]; e[1] = e[2], e[2] = m; }
        for (int d = 0; d < 3; d++) { e[d] += o[d] - M; e[d] = e[d] < 0 ? 0 : e[d] >= v->n[d] ? v->n[d] - 1 : e[d]; }
        const uint8_t g = v->u[(e[0] * v->n[1] + e[1]) * v->n[2] + e[2]];
        const int no = bl[((e[0] / BK - bo[0]) * bn[1] + e[1] / BK - bo[1]) * bn[2] + e[2] / BK - bo[2]];
        const float s = no ? 0 : ((float)g - air) * k;
        a[((int64_t)z * Q + y) * Q + xx] = s;
        const int zz = z - M, yy = y - M, x2 = xx - M;
        if ((unsigned)zz < (unsigned)P && (unsigned)yy < (unsigned)P && (unsigned)x2 < (unsigned)P) { const int64_t j = ((int64_t)zz * P + yy) * P + x2; x[j] = x_of(s), w[j] = !no && !(CF[e[0]] | CF[e[1]] | CF[e[2]]); if (b->bad) b->bad[i * PP + j] = (uint8_t)no; if (!noT) { float q3[TCH]; turn_at(v->t, v->n, e, q3); tn[j] = q3[0], tn[PP + j] = q3[1], tn[2 * PP + j] = q3[2]; } }
    }
    free(bl);
    const float gain = (float)exp(.12 * rn(&r)), off = (float)(.06 * rn(&r));
    float cn[8]; const float am = (float)(.15 * ru(&r));
    for (int j = 0; j < 8; j++) cn[j] = 1 + am * (float)rn(&r);
    for (int64_t z = 0, j = 0; z < Q; z++) for (int y = 0; y < Q; y++) {
        const float fz1 = (float)z / (float)(Q - 1), fy1 = (float)y / (float)(Q - 1);
        float l = 0, h = 0;
        for (int q1 = 0; q1 < 4; q1++) { const float ww = (q1 & 1 ? fy1 : 1 - fy1) * (q1 & 2 ? fz1 : 1 - fz1); l += ww * cn[2 * q1], h += ww * cn[2 * q1 + 1]; }
        for (int xx = 0; xx < Q; xx++, j++) a[j] = a[j] * gain * (l + (h - l) * (float)xx / (float)(Q - 1)) + off;
    }
    if (!noR) coarse(&a, &t, nq, &R, 0);
    for (int z = 0; z < P; z++) for (int y = 0; y < P; y++) memcpy(c + ((int64_t)z * P + y) * P, a + ((int64_t)(z + M) * Q + y + M) * Q + M, (size_t)P * 4);
    free(a), free(t);
    rp_of(&R, b->rp + i * NRP);
    uint64_t g = r.s;
    float *e = b->e + i * PP;
    for (int64_t j = 0; j < PP; j++) { g += 0x9e3779b97f4a7c15u; const uint64_t q1 = mix(g); e[j] = qg(q1), c[j] = noR ? 0 : 2 * (c[j] + (float)R.n * qg(q1 >> 32)) - 1; }
    memset(b->ss + i * MAXSTY, 0, MAXSTY * 4), memset(b->sc + i * MAXSTY, 0, MAXSTY * 4);
    if (ru(&r) > .1) b->ss[i * MAXSTY + v->s] = 1;   /* now and then no style: `any`, and one of the two without the other */
    if (ru(&r) > .1) b->sc[i * MAXSTY + v->c] = 1;
}
static void *fill(void *a) { bjob j = {a}; pfor(TR.B, sample, &j); return nullptr; }
static batch batch_new(void)
{
    const size_t n = (size_t)TR.B * (size_t)TR.P * (size_t)TR.P * (size_t)TR.P, b = (size_t)TR.B;
    return (batch){nt_host_alloc(n * 4), nt_host_alloc(n * 4), nt_host_alloc(n * 4), nt_host_alloc(n * 4), nt_host_alloc(n * TCH * 4), xm(b * NRP * 4), xm(b * MAXSTY * 4), xm(b * MAXSTY * 4), 0};
}
/* the scanner's part of a volume's name, 20250821151825-9.362um-1.2m-113keV-masked.zarr: what lies between the date and "masked", and the level */
static void scanner_of(const char *v, const char *lv, char o[64])
{
    const char *a = strchr(v, '-'), *b = strstr(v, "-masked");
    a = a ? a + 1 : v;
    snprintf(o, 64, "%.*s-L%s", (int)(b && b > a ? b - a : (long long)strcspn(a, "/")), a, lv);
}
/* What the painter may never learn from, whatever a list says: the test scroll, the ladder's scrolls (docs/ladder.md), and of the thirteen Grand Prize scrolls all but the listed scan below its reserved third
   (tools/vcbox.py has the same tables). z1: where the box ends at level 0, -1: not said */
static const char *barred(const char *scroll, const char *volume, long long z1)
{
    static const char *const ladder[] = {"PHerc0139", "PHerc1667", "PHerc0009B", "PHerc0814", "PHerc0841"};
    static const struct { const char *s, *v; int z; } gp[] = {{"PHerc0125", "20250821151825", 13893}, {"PHerc0191", "20250821151635", 12651}, {"PHerc0211", "20250821151803", 12944}, {"PHerc0257", "20250821151750", 12581},
        {"PHerc0268", "20251110183117", 9888}, {"PHerc0358", "20250821151737", 9829}, {"PHerc0800", "20250521135224", 16198}, {"PHerc0813", "20250821151723", 11328}, {"PHerc0826", "20250821151701", 11280},
        {"PHerc1203", "20250820131727", 12651}, {"PHerc1218", "20250521120456", 15498}, {"PHerc1447", "20250521151220", 16198}, {"PHerc1545", "20250821151648", 13974},
        /* the same scans built anew in December 2026 */
        {"PHerc0125", "20261223220532", 13828}, {"PHerc0211", "20261223201402", 12877}, {"PHerc0358", "20261223203033", 9717}, {"PHerc0813", "20261223203449", 11254}, {"PHerc1447", "20261223155235", 16072}, {"PHerc0191", "20261223220531", 12251},
        {"PHerc0257", "20261223202814", 12181}, {"PHerc0268", "20261223214137", 9488}, {"PHerc1203", "20261223201356", 12251}, {"PHerc1218", "20261223210333", 15098}};
    if (strstr(scroll, "0332")) return "PHerc0332 is the test scroll";
    if (strstr(scroll, "0500P2")) return "PHerc0500P2 is the sealed box's";
    for (int i = 0; i < 5; i++) if (!strcmp(scroll, ladder[i])) return "a scroll of the ladder: the painter may not learn from it";
    int known = 0;
    for (size_t i = 0; i < sizeof gp / sizeof *gp; i++) if (!strcmp(scroll, gp[i].s)) {
        known = 1;
        if (strncmp(volume, gp[i].v, 14)) continue;
        if (z1 < 0) return "a Grand Prize scroll and the list does not say where the box ends (columns z, side)";
        return z1 > gp[i].z ? "reserved by the prize" : nullptr;
    }
    return known ? "another scan of a Grand Prize scroll" : nullptr;
}
static int inlist(const char *l, const char *w)   /* is w one of l's names, which commas part? */
{
    const size_t n = strlen(w);
    for (const char *p = l; p; p = strchr(p, ','), p = p ? p + 1 : p) if (!strncmp(p, w, n) && (!p[n] || p[n] == ',')) return 1;
    return 0;
}
static void list_load(const char *path, const char *data)   /* data/painter.tsv: tab separated, a line of column names first */
{
    static const char *const want[] = {"rank", "scroll", "volume", "level", "um", "style"};
    FILE *f = fopen(path, "r");
    char l[4096];
    int c[6], cz = -1, cs = -1, head = 0;
    double um[2] = {8, 10.5};
    const char *us = opt("--um", nullptr);
    int least = 1, ranks = 9;   /* boxes 10 to 12 of a scan are for judging, never for training */
    if (sscanf(opt("--ranks", "9"), "%d-%d", &least, &ranks) == 1) ranks = least, least = 1;
    if (us) sscanf(us, "%lf,%lf", um, um + 1);
    if (!f) die("no list", path);
    int64_t (*hist)[256] = calloc(256, sizeof *hist);
    int *vk = nullptr, gone = 0, turns = 0, left = 0;
    const char *skip = opt("--skip", nullptr);
    while (fgets(l, sizeof l, f)) {
        if (l[0] == '#' || l[0] == '\n' || l[0] == '\r') continue;
        char *col[64]; int n = 0;
        l[strcspn(l, "\r\n")] = 0;
        for (char *p = l; n < 64; p++) { col[n++] = p; p += strcspn(p, "\t"); if (!*p) break; *p = 0; }
        if (!head) {
            for (int j = 0; j < 6; j++) { c[j] = -1; for (int i = 0; i < n; i++) if (!strcmp(col[i], want[j])) c[j] = i; if (c[j] < 0) die("the list has no column", want[j]); }
            for (int i = 0; i < n; i++) { if (!strcmp(col[i], "z")) cz = i; if (!strcmp(col[i], "side")) cs = i; }
            head = 1;
            continue;
        }
        for (int j = 0; j < 6; j++) if (c[j] >= n) die("short line in", path);
        if (atoi(col[c[0]]) > ranks || atoi(col[c[0]]) < least || atof(col[c[4]]) < um[0] || atof(col[c[4]]) > um[1]) continue;
        {
            const char *why = barred(col[c[1]], col[c[2]], cz >= 0 && cs >= 0 && cz < n && cs < n ? (atoll(col[cz]) + atoll(col[cs])) << atoi(col[c[3]]) : -1);
            if (why) die(why, col[c[1]]);
        }
        char p[2048], sc[64];
        snprintf(p, sizeof p, "%s/%s_r%s", data, col[c[5]], col[c[0]]);
        struct stat sb;
        char q[2100];
        scanner_of(col[c[2]], col[c[3]], sc);
        const int is = intern(ST.s, &ST.ns, col[c[1]]), ic = intern(ST.c, &ST.nc, sc);   /* every row of the list, there or not: a scroll keeps its number when more boxes come between two parts of a training */
        snprintf(q, sizeof q, "%s/box.txt", p);
        if (stat(q, &sb)) { gone++; continue; }
        MAPPED = 1;
        const box b = box_load(p);
        MAPPED = 0;
        if (strstr(b.text, "PHerc0332")) die("PHerc0332 is the test scroll", p);
        turns += b.t != nullptr;
        vol v = {.u = b.ct, .t = b.t, .n = {b.n[0], b.n[1], b.n[2]}, .s = is, .c = ic};
        for (int d = 0; d < 3; d++) if (v.n[d] < TR.P || v.n[d] > 1 << 14) die("box smaller than a patch, or too large", p);
        int k = 0;
        while (k < ST.nk && strcmp(ST.k[k].nm, col[c[5]])) k++;
        if (k == 256) die("too many styles", path);
        if (k == ST.nk) ST.k[k].s = v.s, ST.k[k].c = v.c, snprintf(ST.k[k].nm, 64, "%s", col[c[5]]), ST.nk++;
        hist_add(v.u, v.n, hist[k]);
        if (skip && inlist(skip, col[c[1]])) { left++; continue; }
        DV.v = realloc(DV.v, (size_t)(DV.n + 1) * sizeof *DV.v), vk = realloc(vk, (size_t)(DV.n + 1) * sizeof *vk);
        vk[DV.n] = k, DV.v[DV.n++] = v, DV.tot += (double)(v.n[0] * v.n[1] * v.n[2]);
    }
    fclose(f);
    if (!DV.n) die("none of the list's boxes in", data);
    if (skip) { printf("left out by --skip %s: %d boxes\n", skip, left); if (!left) die("--skip names no scroll of the list:", skip); }
    for (int k = 0; k < ST.nk; k++) greys(hist[k], &ST.k[k].air, &ST.k[k].pap), printf("%s (%s, %s): air %.0f papyrus %.0f\n", ST.k[k].nm, ST.s[ST.k[k].s].nm, ST.c[ST.k[k].c].nm, ST.k[k].air, ST.k[k].pap);
    for (int i = 0; i < DV.n; i++) DV.v[i].air = ST.k[vk[i]].air, DV.v[i].pap = ST.k[vk[i]].pap;
    printf("%d boxes (%d more in the list are not there), %d with turns, %.2f billion voxels, %d styles, %d scrolls, %d scanners\n", DV.n, gone, turns, DV.tot / 1e9, ST.nk, ST.ns, ST.nc);
    /* every scroll gives as many patches as any other, however many scans and boxes it has; within a scroll by voxels */
    double sv[MAXSTY] = {0};
    for (int i = 0; i < DV.n; i++) DV.v[i].wt = (double)DV.v[i].n[0] * (double)DV.v[i].n[1] * (double)DV.v[i].n[2], sv[DV.v[i].s] += DV.v[i].wt;
    DV.tot = 0;
    for (int i = 0; i < DV.n; i++) DV.v[i].wt /= sv[DV.v[i].s], DV.tot += DV.v[i].wt;
    free(hist), free(vk);
}
static int cmd_train(void)
{
    const char *out = opt("--out", nullptr), *list = opt("--list", nullptr);
    if (!out || !list) die("train needs --list and --out", nullptr);
    mkdir(out, 0755);
    TR.B = (int)optd("--batch", 4), TR.P = (int)optd("--patch", 96), TR.seed = (uint64_t)optd("--seed", 1), TR.codec = (int)optd("--codec", 16);
    if (TR.codec > 1) for (int i = 0; i < 1 << 14; i++) CF[i] = i % TR.codec == 0 || i % TR.codec == TR.codec - 1;
    if (TR.P % 16) die("--patch: a multiple of 16", nullptr);
    const int64_t steps = (int64_t)optd("--steps", 1000), every = (int64_t)optd("--save", 1000), warm = (int64_t)optd("--warm", 500), until = (int64_t)optd("--until", 0), B = TR.B, P = TR.P;
    const double grain = optd("--grain", 0), lr = optd("--lr", 2e-4), stop = optd("--stop", 1e9) * 60, t0 = now();
    qt_init();
    list_load(list, opt("--data", "."));
    NP.W = (int)optd("--width", 64), NP.T = 1;
    TR.s0 = optd("--smin", 1.2), TR.s1 = optd("--smax", 10), TR.noR = optd("--noR", .125), TR.noT = optd("--noT", .25);
    build_params();
    printf("%.1f M parameters, batch %d of %d^3; R's blur %.1f .. %.1f voxels, none in %.3f of the patches; no turn in %.2f\n", (double)NP.count / 1e6, TR.B, TR.P, TR.s0, TR.s1, TR.noR, TR.noT);
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, NP.n, NP.p);
    o.beta2 = .99, o.wd = 1e-3;
    nt *ema = xm(sizeof(nt) * 512), *g = xm(sizeof(nt) * 512);
    for (int i = 0; i < NP.n; i++) {
        char nm[40]; int64_t s[8];
        for (int d = 0; d < nt_rank(NP.p[i]); d++) s[d] = nt_dim(NP.p[i], d);
        snprintf(nm, sizeof nm, "ema.%s", NP.nm[i]), ema[i] = nt_state(nm, nt_rank(NP.p[i]), s);
    }
    char st[1200], nf[1200], lg[1200];
    snprintf(st, sizeof st, "%s/state.nwc", out), snprintf(nf, sizeof nf, "%s/painter.net", out), snprintf(lg, sizeof lg, "%s/loss.tsv", out);
    struct stat sb;
    int64_t at = 0;
    if (!stat(st, &sb)) { if (nt_load_opt(st, &o)) die("cannot read", st); at = o.t; printf("going on from step %lld\n", (long long)at); }
    FILE *L = fopen(lg, at ? "a" : "w");
    if (!L) die("cannot write", lg);
    batch b[2] = {batch_new(), batch_new()};
    float *four = xm((size_t)B * FOUR * 4), *cs = xm((size_t)B * 4), *sn = xm((size_t)B * 4), *per = xm((size_t)B * 4);
    const int64_t s5[5] = {B, 1, P, P, P}, st5[5] = {B, TCH, P, P, P}, s1[5] = {B, 1, 1, 1, 1};
    double sum[4] = {0}, cnt[4] = {0}, tl = now(), wait = 0;
    b[at & 1].step = at, fill(&b[at & 1]);
    for (; at < steps; at++) {
        batch *q = &b[at & 1], *nx = &b[(at + 1) & 1];
        pthread_t th;
        nx->step = at + 1, pthread_create(&th, nullptr, fill, nx);
        double ph[64];
        for (int64_t i = 0; i < B; i++) {   /* the angle: even over 0 .. pi/2, one to each B-th of it; every other patch with 8 times the noise, where what is wide gets settled; with --grain G every fourth with G times: waves of 2.5 to 7 voxels are settled at 30 to 70 degrees, so about 1.2 for them */
            rng r = {mix(TR.seed * 77 + (uint64_t)at * 131 + 5)};
            double u = ru(&r) + (double)i / (double)B;
            u -= floor(u), ph[i] = (i & 3) == 3 && grain > 0 ? atan(grain * tan(u * PI / 2)) : i & 1 ? atan(8 * tan(u * PI / 2)) : u * PI / 2, fourier(ph[i], four + i * FOUR), cs[i] = (float)cos(ph[i]), sn[i] = (float)sin(ph[i]);
        }
        const double f = at < warm ? (double)(at + 1) / (double)warm : .5 + .5 * cos(PI * (double)(at - warm) / (double)(steps - warm + 1));
        o.lr = lr * (f > .02 ? f : .02);
        const float dec = (float)fmin(.9995, (1 + (double)at) / (10 + (double)at));
        float l = 0, gn = 0;
        nt_step_begin();
        nt x = nt_input_ref(NT_F32, 5, s5, q->x), c = nt_input_ref(NT_F32, 5, s5, q->c), w = nt_input_ref(NT_F32, 5, s5, q->w);
        nt e = nt_input_ref(NT_F32, 5, s5, q->e), a = nt_input(NT_F32, 5, s1, cs), s = nt_input(NT_F32, 5, s1, sn);
        nt v = net(nt_add(nt_mul(a, x), nt_mul(s, e)), c, nt_input_ref(NT_F32, 5, st5, q->t), nt_input(NT_F32, 2, (int64_t[]){B, FOUR}, four), nt_input(NT_F32, 2, (int64_t[]){B, NRP}, q->rp),
                   nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, q->ss), nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, q->sc));
        nt d = nt_square(nt_sub(v, nt_sub(nt_mul(a, e), nt_mul(s, x))));
        nt li = nt_div(nt_sum(nt_mul(d, w), 30, 0), nt_adds(nt_sum(w, 30, 0), 1)), loss = nt_mean_all(li);
        nt_grad(loss, NP.n, NP.p, g);
        nt G = nt_const(0);
        for (int i = 0; i < NP.n; i++) G = nt_add(G, nt_sum_all(nt_square(g[i])));
        G = nt_sqrt(G);
        nt sc = nt_min(nt_const(1), nt_recip(nt_adds(G, 1e-6)));
        for (int i = 0; i < NP.n; i++) g[i] = nt_mul(g[i], sc);
        nt_opt_step(&o, g);
        nt dc = nt_input(NT_F32, 0, nullptr, &dec);
        for (int i = 0; i < NP.n; i++) nt_assign(ema[i], nt_add(ema[i], nt_mul(nt_sub(NP.p[i], ema[i]), nt_sub(nt_const(1), dc))));
        nt_out(loss, &l), nt_out(G, &gn), nt_out(li, per);
        nt_step_end();
        const double tw = now();
        pthread_join(th, nullptr), wait += now() - tw;
        if (!(l < 1e6f)) die("the loss blew up", nullptr);
        for (int64_t i = 0; i < B; i++) { int k = (int)(ph[i] / (PI / 8)); k = k > 3 ? 3 : k; sum[k] += per[i], cnt[k]++; }
        const int last = at + 1 == steps || at + 1 == until || now() - t0 > stop, say = (int)optd("--say", 50);
        if ((at + 1) % say == 0 || last) {
            double t = 0; for (int k = 0; k < 4; k++) sum[k] /= cnt[k] > 0 ? cnt[k] : 1, t += sum[k] / 4;
            const double ms = (now() - tl) * 1e3 / (double)((at + 1) % say ? (at + 1) % say : say);
            char m[256];
            snprintf(m, sizeof m, "%lld\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.2f\t%.0f\t%.0f", (long long)at + 1, t, sum[0], sum[1], sum[2], sum[3], gn, ms, wait * 1e3 / say);
            printf("%s\n", m), fprintf(L, "%s\n", m), fflush(L), fflush(stdout);
            memset(sum, 0, sizeof sum), memset(cnt, 0, sizeof cnt), tl = now(), wait = 0;
        }
        if ((at + 1) % every == 0 || last) { if (nt_save_opt(st, &o)) die("cannot write", st); net_save(nf, ema, at + 1), tl = now(); }
        if (last) break;
    }
    const nt_mem_info mi = nt_mem_last();
    printf("a step's device memory: %.2f GB in buffers, %.2f GB in parameters; %d recomputed, %d offloaded\n", (double)mi.arena / 1e9, (double)mi.params / 1e9, mi.recompute, mi.offload);
    fclose(L);
    return 0;
}

/* ---- use ---- */
typedef struct { const float *c; float *o; const box *b; int64_t k0[3]; uint64_t seed; double nz; } nzj;
static void noise_plane(void *cx, int64_t z)   /* c, with R's noise */
{
    const nzj *j = cx;
    const int64_t *n = j->b->n, X = n[2];
    for (int64_t y = 0; y < n[1]; y++) for (int64_t x = 0; x < X; x++) {
        const int64_t i = (z * n[1] + y) * X + x;
        j->o[i] = 2 * (j->c[i] + (float)j->nz * gauss(h3(j->seed, z + j->k0[0], y + j->k0[1], x + j->k0[2]))) - 1;
    }
}
static int64_t fdiv(int64_t a, int64_t b) { return a >= 0 ? a / b : -((b - 1 - a) / b); }
typedef struct { const float *c; float *x, *ct, *tn; const box *b; const int64_t *k0; const int64_t (*o)[3]; const int64_t *P; uint64_t seed; } tij;
static int NOT;   /* --turn 0: the net is not told the turn */
static void tile_in(void *cx, int64_t i)   /* plane i of a batch of tiles: its noise, and c, mirrored where the box ends */
{
    const tij *j = cx;
    const int64_t *P = j->P, *n = j->b->n, z = i % P[0];
    i /= P[0];
    const int64_t PP = P[0] * P[1] * P[2];
    float *x = j->x + (i * P[0] + z) * P[1] * P[2], *c = j->ct + (i * P[0] + z) * P[1] * P[2], *tn = j->tn + (i * TCH * P[0] + z) * P[1] * P[2];
    for (int64_t y = 0; y < P[1]; y++) for (int64_t q = 0; q < P[2]; q++, x++, c++, tn++) {
        const int64_t a[3] = {j->o[i][0] + z, j->o[i][1] + y, j->o[i][2] + q};
        int64_t e[3];
        for (int d = 0; d < 3; d++) { e[d] = a[d] - j->k0[d]; if (e[d] < 0) e[d] = -e[d]; if (e[d] >= n[d]) e[d] = 2 * n[d] - 2 - e[d]; e[d] = e[d] < 0 ? 0 : e[d] >= n[d] ? n[d] - 1 : e[d]; }
        *x = gauss(h3(j->seed, a[0], a[1], a[2])), *c = j->c ? j->c[(e[0] * n[1] + e[1]) * n[2] + e[2]] : 0;
        float t[TCH] = {0};
        if (j->b->t && !NOT) turn_at(j->b->t, n, e, t);
        tn[0] = t[0], tn[PP] = t[1], tn[2 * PP] = t[2];
    }
}
static struct { double steps, tiles, vox, net, all; } TM;
static uint8_t *refine_box(const box *b, const char *style, uint64_t seed);
static uint8_t *paint_box(const box *b, const char *style, uint64_t seed)
{
    if (NP.bound > 0) return refine_box(b, style, seed);
    const double T0 = now();
    const int whole = optd("--whole", 0) != 0;
    const int64_t P1 = (int64_t)optd("--tile", 128), B = whole ? 1 : (int64_t)optd("--batch", 1), H = (int64_t)optd("--halo", 8), M = (int64_t)optd("--ramp", 16), S = P1 - 2 * H - M,
        P[3] = {whole ? b->n[0] : P1, whole ? b->n[1] : P1, whole ? b->n[2] : P1}, N = b->n[0] * b->n[1] * b->n[2];
    const int K = (int)optd("--steps", 16);
    if (P[0] % 16 || P[1] % 16 || P[2] % 16) die("a tile's sides (--whole: the box's) have to be multiples of 16", nullptr);
    if (!whole && S < 16) die("--tile: larger than 2 halo + ramp + 16", nullptr);
    /* the style */
    float ss[MAXSTY] = {0}, sc[MAXSTY] = {0};
    char s1[64], s2[64] = "";
    double air = 0, pap = 0, oa = 45, op = 125;
    snprintf(s1, sizeof s1, "%s", style);
    char *co = strchr(s1, ':');
    if (co) *co = 0, snprintf(s2, sizeof s2, "%s", co + 1);
    int is = -1, ic = -1, kk = -1;
    for (int k = 0; k < ST.nk; k++) if (!strcmp(ST.k[k].nm, style)) kk = k;
    if (kk >= 0) is = ST.k[kk].s, ic = ST.k[kk].c;
    else {
        if (strcmp(s1, "any") && (is = find(ST.s, ST.ns, s1)) < 0) die("the net knows no such style (paint styles FILE)", s1);
        if (s2[0] && strcmp(s2, "any") && (ic = find(ST.c, ST.nc, s2)) < 0) die("the net knows no such scanner", s2);
        /* the greys: of this pair, else of a style of this scanner, else of this scroll; a scroll alone brings its first scanner */
        for (int k = 0; k < ST.nk && kk < 0; k++) if (is >= 0 && ST.k[k].s == is && (ic < 0 || ST.k[k].c == ic)) kk = k;
        for (int k = 0; k < ST.nk && kk < 0; k++) if (ic >= 0 && ST.k[k].c == ic) kk = k;
        for (int k = 0; k < ST.nk && kk < 0; k++) if (ST.k[k].s == is) kk = k;
        if (is >= 0 && !s2[0]) ic = ST.k[kk].c;
    }
    if (kk >= 0) oa = ST.k[kk].air, op = ST.k[kk].pap;
    if (is >= 0) ss[is] = 1;
    if (ic >= 0) sc[ic] = 1;
    /* R */
    rpar R = {optd("--rs", 1.5), optd("--rk", 3), optd("--rn", .05)};   /* --rs 0: no R, the turn alone */
    const int noR = R.s <= 0;
    if (noR && !NP.T) die("this net knows no turn: it needs R", nullptr);
    if (noR) R = (rpar){SNONE, 0, 0};
    NOT = optd("--turn", 1) == 0;
    if (NP.T && !b->t && !NOT) fprintf(stderr, "paint: the box has no turns (turn.i8 or ph.f32); painted without\n");
    box_greys(b, &air, &pap);
    float *a = xm((size_t)N * 4), *t = xm((size_t)N * 4);
    for (int64_t i = 0; i < N; i++) a[i] = b->ct[i] ? (float)((b->ct[i] - air) / (pap - air)) : 0;
    if (!noR) coarse(&a, &t, b->n, &R, 1);
    int64_t k0[3], lo[3], hi[3], m = 1;
    for (int d = 0; d < 3; d++) k0[d] = llround(b->org[d] * 1e3 / b->um);
    nzj nj = {a, t, b, {k0[0], k0[1], k0[2]}, mix(seed + 7001), R.n};
    pfor(b->n[0], noise_plane, &nj);
    /* tiles at whole multiples of S in the scroll's own voxels; each answers for its inside, H from its faces, and fades over M */
    for (int d = 0; d < 3; d++) lo[d] = whole ? 0 : fdiv(k0[d] - H - M, S), hi[d] = whole ? 0 : fdiv(k0[d] + b->n[d] - 1 - H, S), m *= hi[d] - lo[d] + 1;
    int64_t (*o)[3] = xm((size_t)(m + B) * sizeof *o), q = 0;
    for (int64_t z = lo[0]; z <= hi[0]; z++) for (int64_t y = lo[1]; y <= hi[1]; y++) for (int64_t x = lo[2]; x <= hi[2]; x++) o[q][0] = z * S, o[q][1] = y * S, o[q++][2] = x * S;
    if (whole) memcpy(o[0], k0, sizeof *o);
    for (int64_t i = m; i < m + B; i++) memcpy(o[i], o[m - 1], sizeof *o);
    float *sum = calloc((size_t)N, 4), *W = xm((size_t)(P[0] + P[1] + P[2]) * 4), *WZ = W, *WY = W + P[0], *WX = WY + P[1];
    if (!sum) die("no memory", nullptr);
    for (int d = 0, q1 = 0; d < 3; d++) for (int64_t i = 0; i < P[d]; i++) { const int64_t e = i < P[d] - 1 - i ? i : P[d] - 1 - i; const double u = ((double)(e - H) + .5) / (double)M; W[q1++] = (float)(whole || u >= 1 ? 1 : u <= 0 ? 0 : u); }
    const int64_t PP = P[0] * P[1] * P[2], s5[5] = {B, 1, P[0], P[1], P[2]}, st5[5] = {B, TCH, P[0], P[1], P[2]}, s1a[5] = {1, 1, 1, 1, 1};
    float *x = nt_host_alloc((size_t)(B * PP) * 4), *c = nt_host_alloc((size_t)(B * PP) * 4), *y = nt_host_alloc((size_t)(B * PP) * 4), *x0 = nt_host_alloc((size_t)(B * PP) * 4), *y0 = nt_host_alloc((size_t)(B * PP) * 4), *tn = nt_host_alloc((size_t)(B * PP) * TCH * 4);
    float *rp = xm((size_t)B * NRP * 4), *fr = xm((size_t)B * FOUR * 4), *bs = xm((size_t)B * MAXSTY * 4), *bc = xm((size_t)B * MAXSTY * 4);
    for (int64_t i = 0; i < B; i++) rp_of(&R, rp + i * NRP), memcpy(bs + i * MAXSTY, ss, sizeof ss), memcpy(bc + i * MAXSTY, sc, sizeof sc);
    const int ord = (int)optd("--order", 2);   /* 2: each step also uses how the last one's picture changed (DPM-Solver++ 2M): 16 such give detail its full strength, 32 of the first order .8 of it. A net tuned by `paint tune` is tuned and used the same way */
    const float gt = (float)optd("--gt", 1);   /* over 1: the turn is followed more firmly than the net would by itself, at twice the time */
    double ph[K + 1];
    sched(K, ph);
    memset(x0, 0, (size_t)(B * PP) * 4);
    for (int64_t i = 0; i < m; i += B) {
        tij tj = {noR ? nullptr : t, x, c, tn, b, k0, o + i, P, mix(seed + 9001)};
        pfor(B * P[0], tile_in, &tj);
        const double t1 = now();
        for (int k = 0; k < K; k++) {
            /* x0 = cos p x - sin p v is the picture as the net sees it now; the next x = A x + C v + G (x0 - the last x0) */
            const double p = ph[k], q1 = ph[k + 1], dl = k && k + 1 < K ? log(tan(p) / tan(q1)) : 0, r2 = ord > 1 && dl > 0 && k > 1 ? dl / (2 * log(tan(ph[k - 1]) / tan(p))) : 0;
            const float cp = (float)cos(p), sp = (float)sin(p), A = (float)cos(p - q1), C = -(float)sin(p - q1), G = (float)(r2 * (cos(q1) - sin(q1) * cos(p) / sin(p)));
            for (int64_t j = 0; j < B; j++) fourier(p, fr + j * FOUR);
            nt_step_begin();
            nt xt = nt_input_ref(NT_F32, 5, s5, x), ci = nt_input_ref(NT_F32, 5, s5, c), ti = nt_input_ref(NT_F32, 5, st5, tn), fi = nt_input(NT_F32, 2, (int64_t[]){B, FOUR}, fr), ri = nt_input(NT_F32, 2, (int64_t[]){B, NRP}, rp),
               si = nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, bs), sj = nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, bc), v = net(xt, ci, ti, fi, ri, si, sj);
            if (gt != 1) { nt u = net(xt, ci, nt_full(NT_F32, 5, st5, 0), fi, ri, si, sj); v = nt_add(u, nt_mul(nt_sub(v, u), nt_input(NT_F32, 5, s1a, &gt))); }
            nt pic = nt_sub(nt_mul(xt, nt_input(NT_F32, 5, s1a, &cp)), nt_mul(v, nt_input(NT_F32, 5, s1a, &sp)));
            nt_out(nt_add(nt_add(nt_mul(xt, nt_input(NT_F32, 5, s1a, &A)), nt_mul(v, nt_input(NT_F32, 5, s1a, &C))), nt_mul(nt_sub(pic, nt_input_ref(NT_F32, 5, s5, x0)), nt_input(NT_F32, 5, s1a, &G))), y);
            nt_out(pic, y0);
            nt_step_end();
            float *h0 = x0; x0 = y0, y0 = h0;
            float *h = x; x = y, y = h;
        }
        TM.net += now() - t1, TM.steps += K;
        for (int64_t j = 0; j < B && i + j < m; j++) for (int64_t z = 0; z < P[0]; z++) {
            const int64_t zz = o[i + j][0] + z - k0[0];
            if (zz < 0 || zz >= b->n[0] || WZ[z] <= 0) continue;
            for (int64_t yy = 0; yy < P[1]; yy++) {
                const int64_t y1 = o[i + j][1] + yy - k0[1];
                if (y1 < 0 || y1 >= b->n[1] || WY[yy] <= 0) continue;
                const float w = WZ[z] * WY[yy], *s = x + ((j * P[0] + z) * P[1] + yy) * P[2];
                float *u = sum + (zz * b->n[1] + y1) * b->n[2];
                for (int64_t q1 = 0; q1 < P[2]; q1++) { const int64_t x1 = o[i + j][2] + q1 - k0[2]; if (x1 >= 0 && x1 < b->n[2]) u[x1] += w * WX[q1] * s[q1]; }
            }
        }
    }
    uint8_t *u = xm((size_t)N);
    const double dark = ic >= 0 && strstr(ST.c[ic].nm, "vctomo") ? 0 : 1;   /* the new reconstructions cut dark air off at 0, the old scans keep 0 for what is masked */
    for (int64_t i = 0; i < N; i++) { const double g = oa + a_of(sum[i]) * (op - oa); u[i] = b->ct[i] ? (uint8_t)(g < dark ? dark : g > 255 ? 255 : lrint(g)) : 0; }
    nt_host_free(x), nt_host_free(c), nt_host_free(y), nt_host_free(x0), nt_host_free(y0), nt_host_free(tn), free(rp), free(fr), free(bs), free(bc), free(sum), free(W), free(o), free(a), free(t);
    TM.tiles += (double)m, TM.vox += (double)N, TM.all += now() - T0;
    return u;
}
static void one(const char *in, const char *out, const char *style, uint64_t seed)
{
    box b = box_load(in);
    if (!seed) {   /* not given: the scroll's own, so that two scrolls never share noise at the same place */
        const char *l = strstr(b.text, "seed ");
        if (!l || !(seed = mix(strtoull(l + 5, nullptr, 10) + 0x5eed))) die("no --seed, and box.txt has none", in);
    }
    uint8_t *u = paint_box(&b, style, seed);
    char p[1200], q[1200];
    mkdir(out, 0755);
    snprintf(p, sizeof p, "%s/ct.u8", out), spit(p, u, (size_t)(b.n[0] * b.n[1] * b.n[2]));
    snprintf(p, sizeof p, "%s/box.txt", out);
    FILE *f = fopen(p, "w");
    if (!f) die("cannot write", p);
    fprintf(f, "%spainted %s %llu\n", b.text, style, (unsigned long long)seed), fclose(f);
    static const char *const lab[] = {"T.f32", "ph.f32", "uv.f32", "w.f32", "n.i8", "m.u8", "see.u8", "turn.i8"};   /* the labels go along unchanged */
    if (optd("--labels", 1) != 0) for (int i = 0; i < 8; i++) {
        struct stat sb;
        snprintf(p, sizeof p, "%s/%s", in, lab[i]), snprintf(q, sizeof q, "%s/%s", out, lab[i]);
        if (stat(p, &sb)) continue;
        uint8_t *d = slurp(p, (size_t)sb.st_size);
        spit(q, d, (size_t)sb.st_size), free(d);
    }
    free(u), free(b.ct), free(b.t);
}
static void told(void)
{
    printf("%.4f billion voxels, %.0f tiles, %.0f net calls: net %.1f s, all %.1f s; %.0f s a billion voxels (%.0f in the net)\n", TM.vox / 1e9, TM.tiles, TM.steps, TM.net, TM.all, TM.all / TM.vox * 1e9, TM.net / TM.vox * 1e9);
    const nt_mem_info mi = nt_mem_last();
    printf("device memory %.2f GB\n", (double)(mi.arena + mi.params) / 1e9);
}
#include "tune.h"
#include "refine.h"

int main(int argc, char **argv)
{
    AC = argc, AV = argv;
    NTH = (int)optd("--threads", 4), NTH = NTH < 1 ? 1 : NTH > 64 ? 64 : NTH;
    if (argc < 3) die("train | many | box | coarse | turn | styles | SIMPLEDIR OUTDIR (see the head of src/paint.c)", nullptr);
    setenv("NWC_TUNE", "0", 0), setenv("NWC_SEARCH", "0", 0), setenv("NWC_GEMM", "bf16", 0), setenv("NWC_PREC", "off", 0);
    if (!strcmp(argv[1], "train")) return cmd_train();
    if (!strcmp(argv[1], "tune")) return cmd_tune();
    if (!strcmp(argv[1], "refine")) return cmd_refine();
    if (!strcmp(argv[1], "styles")) {
        fclose(net_head(argv[2]));
        for (int i = 0; i < ST.nk; i++) printf("%s\t%s:%s\tair %.0f papyrus %.0f\n", ST.k[i].nm, ST.s[ST.k[i].s].nm, ST.c[ST.k[i].c].nm, ST.k[i].air, ST.k[i].pap);
        return 0;
    }
    if (argc < 4) die("too few words", nullptr);
    if (!strcmp(argv[1], "locks")) return cmd_locks(argv[2], argv[3]);
    if (!strcmp(argv[1], "box")) {
        nt_arr *a = nt_arr_open(argv[2]);
        if (!a) die(argv[2], nt_data_error());
        int64_t s[3], q[6]; double o[3] = {0}, n[3], um = optd("--um", 9.6);
        nt_arr_shape(a, s);
        opt3("--org", o);
        if (!opt3("--n", n)) for (int d = 0; d < 3; d++) n[d] = (double)s[d] - o[d];
        for (int d = 0; d < 3; d++) q[d] = (int64_t)o[d], q[3 + d] = (int64_t)n[d];
        const size_t N = (size_t)(q[3] * q[4] * q[5]);
        uint8_t *u = xm(N);
        if (nt_arr_read(a, q, NT_D_U8, u)) die(argv[2], nt_data_error());
        char p[1200], t[512];
        mkdir(argv[3], 0755), snprintf(p, sizeof p, "%s/ct.u8", argv[3]), spit(p, u, N);
        const int l = snprintf(t, sizeof t, "um %g\norg %.6f %.6f %.6f\nn %lld %lld %lld\nreal %s\n", um, o[0] * um / 1e3, o[1] * um / 1e3, o[2] * um / 1e3, (long long)q[3], (long long)q[4], (long long)q[5], opt("--name", "real"));
        snprintf(p, sizeof p, "%s/box.txt", argv[3]), spit(p, t, (size_t)l);
        return 0;
    }
    if (!strcmp(argv[1], "turn")) {
        box b = box_load(argv[2]);
        const int64_t N = b.n[0] * b.n[1] * b.n[2];
        if (!b.t) die("no turn.i8 and no ph.f32 in", argv[2]);
        float *o = xm((size_t)N * TCH * 4);
        for (int64_t i = 0; i < N; i++) { float q[TCH]; turn_at(b.t, b.n, (int64_t[]){i / b.n[2] / b.n[1], i / b.n[2] % b.n[1], i % b.n[2]}, q); for (int k = 0; k < TCH; k++) o[(int64_t)k * N + i] = q[k]; }
        spit(argv[3], o, (size_t)N * TCH * 4);
        return 0;
    }
    if (!strcmp(argv[1], "coarse")) {
        box b = box_load(argv[2]);
        const int64_t N = b.n[0] * b.n[1] * b.n[2];
        const rpar R = {optd("--rs", 1.5), optd("--rk", 3), optd("--rn", .05)};
        double air, pap;
        box_greys(&b, &air, &pap);
        float *a = xm((size_t)N * 4), *t = xm((size_t)N * 4);
        for (int64_t i = 0; i < N; i++) a[i] = b.ct[i] ? (float)((b.ct[i] - air) / (pap - air)) : 0;
        coarse(&a, &t, b.n, &R, 1);
        nzj nj = {a, t, &b, {0}, 7001, R.n};
        for (int d = 0; d < 3; d++) nj.k0[d] = llround(b.org[d] * 1e3 / b.um);
        pfor(b.n[0], noise_plane, &nj);
        spit(argv[3], t, (size_t)N * 4);
        return 0;
    }
    const char *nf = opt("--net", nullptr);
    if (!nf) die("--net FILE", nullptr);
    net_load(nf);
    if (!strcmp(argv[1], "many")) {
        FILE *f = fopen(argv[2], "r");
        char a[1024], b[1024], s[128]; unsigned long long sd;
        if (!f) die("no list of jobs", argv[2]);
        while (fscanf(f, "%1023s %1023s %127s %llu", a, b, s, &sd) == 4) one(a, b, s, sd);
        fclose(f);
    } else one(argv[1], argv[2], opt("--style", "any"), strtoull(opt("--seed", "0"), nullptr, 10));
    told();
    return 0;
}
