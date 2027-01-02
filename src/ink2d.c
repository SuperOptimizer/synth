/* ink2d.c: strokes, or letters, to the ink of a papyrus strip as ink maps of real scrolls show it, in the style of a sample (docs/text.md). A 2D diffusion net on nwc.

     ink2d thin IN.u8 NY NX OUT.ln [--least MM]                 a map's bare lines
     ink2d train --set DIR --out DIR [--steps N --batch B --width W --refs 2 --lr X --save N --threads N --letters P --lines P --seed N --stop MIN --until STEP --from FILE --window HxW --axial 1 --strip LEN --shift S --weight KIND --vram GB]
     ink2d draw LINES.ln|- NY NX OUT.u8 --net FILE --set DIR --style HAND[:W],HAND[:W].. [--seed N --steps 16 --letters FILE.let --strength FILE.u8 --ground V --org Y,X --loose S --churn C --least T --window HxW]
     ink2d judge train|score .., ink2d reader train|read ..      src/judge2d.h: a classifier of hands, a critic, a reader of letters

   Maps are u8 at 37.448 um a pixel: 0 not read, else 1 + 254 p. A set is a folder (tools/text/prep.sh): pieces.tsv (NAME HAND NY NX USE), and for each piece NAME.u8, NAME.ln (bare lines, blurred by a pixel), NAME.win (windows worth learning
   from: y x weight, upper left corner of 256 x 256), NAME.let if its letters are known (class y0 x0 y1 x1 sure).
   The net learns p(map | what stands there, sample of the hand). What stands there: the bare lines of the real map, or which letter stands in which box, or both, or nothing; drawn by lot for each patch.
   The sample: two other windows of the same hand, seen by an encoder; the net attends to its tokens, so it can copy the shape of a letter as well as the grain. Target and sample are stretched, slanted and turned alike, so that there are more
   hands than scrolls. Two maps of low resolution say how strong the ink stands along the lines and how much the ground is marked beside them; they are left out half of the time, and are dials in use.

   Diffusion as in src/paint.c: angle p from 0 (picture) to pi/2 (noise): x_p = cos(p) x + sin(p) e; the net gives v = cos(p) e - sin(p) x. The noise at a pixel is a function of (seed, its place on the strip).
   A strip is drawn as a whole: at every step it is cut into tiles on a lattice that lies elsewhere each time, and a pixel takes its answer from the tile whose inside it lies in. So there are no seams to hide. */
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

#define PI 3.14159265358979323846
static int GH = 256, GW = 256;   /* the window that is drawn or taught at: rows, columns; a net's file says it. The sample's windows are always P x P */
enum { P = 256, Q = P / 2, FOUR = 32, NL = 24, EMB = 16, LOW = P / 8, MAXR = 4, NDIAL = 4, MAXH = 256 };
[[noreturn]] static void die(const char *a, const char *b) { fprintf(stderr, "ink2d: %s%s%s\n", a, b ? ": " : "", b ? b : ""); exit(1); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static double START;
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("no memory", nullptr); return p; }
static int AC; static char **AV;
static const char *opt(const char *k, const char *d) { for (int i = 1; i + 1 < AC; i++) if (!strcmp(AV[i], k)) return AV[i + 1]; return d; }
static double optd(const char *k, double d) { const char *s = opt(k, nullptr); return s ? atof(s) : d; }

static int NTH = 4; static _Thread_local int ALONE;   /* ALONE: this thread is one of many already */
typedef struct { void (*fn)(void *, int64_t); void *c; int64_t n; _Atomic int64_t at; } job;
static void *pwork(void *a) { job *j = a; for (int64_t i; (i = j->at++) < j->n;) j->fn(j->c, i); return nullptr; }
static void pfor(int64_t n, void (*fn)(void *, int64_t), void *c)
{
    job j = {fn, c, n, 0};
    pthread_t t[64];
    const int t0 = ALONE ? 1 : NTH, k = (int)(n < t0 ? n : t0);
    for (int i = 1; i < k; i++) pthread_create(&t[i], nullptr, pwork, &j);
    pwork(&j);
    for (int i = 1; i < k; i++) pthread_join(t[i], nullptr);
}
static inline uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu; return x ^ x >> 31; }
static inline uint64_t h3(uint64_t s, int64_t z, int64_t y, int64_t x) { return mix(mix(mix(s + 0x9e3779b97f4a7c15u * (uint64_t)z) + 0xd1342543de82ef95u * (uint64_t)y) + 0x2545f4914f6cdd1du * (uint64_t)x); }
static inline float gauss(uint64_t h) { const float u = ((float)(h >> 40) + .5f) * 0x1p-24f, v = (float)(h & 0xffffff) * 0x1p-24f; return sqrtf(-2 * logf(u)) * cosf((float)(2 * PI) * v); }
typedef struct { uint64_t s; } rng;
static double ru(rng *r) { r->s += 0x9e3779b97f4a7c15u; return (double)(mix(r->s) >> 11) * 0x1p-53; }
static double rn(rng *r) { r->s += 0x9e3779b97f4a7c15u; return gauss(mix(r->s)); }
static float QT[4097];   /* the normal's quantiles, for training */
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

static uint8_t *slurp(const char *path, size_t n) { FILE *f = fopen(path, "rb"); uint8_t *b = xm(n); if (!f || fread(b, 1, n, f) != n) die("cannot read, or too short", path); fclose(f); return b; }
static void spit(const char *path, const void *b, size_t n) { FILE *f = fopen(path, "wb"); if (!f || fwrite(b, 1, n, f) != n || fclose(f)) die("cannot write", path); }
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

/* ---- bare lines ---- */
typedef struct { const float *a; float *b; int64_t h, w; const float *k; int r, ax; } blj;
static void blrow(void *c, int64_t y)
{
    const blj *j = c;
    float *o = j->b + y * j->w;
    memset(o, 0, (size_t)j->w * 4);
    for (int t = -j->r; t <= j->r; t++) {
        const float k = j->k[t + j->r];
        if (!j->ax) { int64_t q = y + t; q = q < 0 ? 0 : q >= j->h ? j->h - 1 : q; const float *s = j->a + q * j->w; for (int64_t x = 0; x < j->w; x++) o[x] += k * s[x]; }
        else { const float *s = j->a + y * j->w; for (int64_t x = 0; x < j->w; x++) { int64_t q = x + t; q = q < 0 ? 0 : q >= j->w ? j->w - 1 : q; o[x] += k * s[q]; } }
    }
}
static void blur(float *a, int64_t h, int64_t w, double s)
{
    float k[256]; const int r = (int)ceil(3 * s); double t = 0;
    for (int i = -r; i <= r; i++) t += exp(-.5 * i * i / (s * s));
    for (int i = -r; i <= r; i++) k[i + r] = (float)(exp(-.5 * i * i / (s * s)) / t);
    float *b = xm((size_t)(h * w) * 4);
    blj j = {a, b, h, w, k, r, 0}; pfor(h, blrow, &j);
    blj q = {b, a, h, w, k, r, 1}; pfor(h, blrow, &q);
    free(b);
}
typedef struct { const uint8_t *m; uint8_t *d; int64_t h, w; int odd; _Atomic int64_t gone; } thj;
static void throw_(void *c, int64_t y)   /* one half step of Zhang and Suen's thinning */
{
    thj *j = c;
    const int64_t w = j->w;
    const uint8_t *m = j->m + y * w;
    uint8_t *d = j->d + y * w;
    int64_t n = 0;
    memset(d, 0, (size_t)w);
    if (y == 0 || y == j->h - 1) return;
    for (int64_t x = 1; x < w - 1; x++) {
        if (!m[x]) continue;
        const int p2 = m[x - w], p3 = m[x - w + 1], p4 = m[x + 1], p5 = m[x + w + 1], p6 = m[x + w], p7 = m[x + w - 1], p8 = m[x - 1], p9 = m[x - w - 1], b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
        if (b < 2 || b > 6) continue;
        const int a = (!p2 && p3) + (!p3 && p4) + (!p4 && p5) + (!p5 && p6) + (!p6 && p7) + (!p7 && p8) + (!p8 && p9) + (!p9 && p2);
        if (a != 1) continue;
        if (j->odd ? (p2 && p4 && p8) || (p2 && p6 && p8) : (p2 && p4 && p6) || (p4 && p6 && p8)) continue;
        d[x] = 1, n++;
    }
    j->gone += n;
}
/* u: a map. o: its lines, blurred by a pixel, 255 on a line. Marks whose line is shorter than `least` pixels are left out: specks, not writing */
static void thin(const uint8_t *u, int64_t h, int64_t w, int least, uint8_t *o)
{
    const size_t N = (size_t)(h * w);
    float *a = xm(N * 4);
    for (size_t i = 0; i < N; i++) a[i] = u[i] ? (float)(u[i] - 1) / 254 : .2f;
    blur(a, h, w, .8);
    uint8_t *m = xm(N), *d = xm(N);
    for (size_t i = 0; i < N; i++) m[i] = a[i] > .55f && u[i];
    for (int64_t x = 0; x < w; x++) m[x] = m[(h - 1) * w + x] = 0;
    for (int64_t y = 0; y < h; y++) m[y * w] = m[y * w + w - 1] = 0;
    for (int it = 0; it < 200; it++) {
        int64_t gone = 0;
        for (int odd = 0; odd < 2; odd++) {
            thj j = {m, d, h, w, odd, 0};
            pfor(h, throw_, &j), gone += j.gone;
            for (size_t i = 0; i < N; i++) m[i] &= (uint8_t)!d[i];
        }
        if (!gone) break;
    }
    /* connected marks (8 neighbours), by size */
    int64_t *st = xm(N / 4 * 8 + 64), cap = (int64_t)N / 4, sn;
    memset(d, 0, N);
    for (size_t i = 0; i < N; i++) {
        if (!m[i] || d[i]) continue;
        st[0] = (int64_t)i, sn = 1, d[i] = 1;
        for (int64_t k = 0; k < sn; k++) for (int e = 0; e < 9; e++) {
            const int64_t q = st[k] + (e / 3 - 1) * w + e % 3 - 1;
            if (q >= 0 && q < (int64_t)N && m[q] && !d[q] && sn < cap) d[q] = 1, st[sn++] = q;
        }
        if (sn < least) for (int64_t k = 0; k < sn; k++) m[st[k]] = 0;
    }
    for (size_t i = 0; i < N; i++) a[i] = m[i] ? 2.2f : 0;
    blur(a, h, w, 1);
    for (size_t i = 0; i < N; i++) { const float v = a[i] * 255; o[i] = (uint8_t)(v > 255 ? 255 : v + .5f); }
    free(a), free(m), free(d), free(st);
}

/* ---- the net ---- */
static struct { nt p[1024]; char nm[1024][24]; int n, k, W, R, axial, strip; int64_t count; uint64_t seed; } NP;   /* axial, strip: the new branches of blocks.h at the two coarser levels */
static nt par(const char *what, int rank, const int64_t *sh, double std)
{
    if (NP.k < NP.n) return NP.p[NP.k++];
    if (NP.n == 1024) die("too many parameters", nullptr);
    char *nm = NP.nm[NP.n];
    snprintf(nm, 24, "%s%d", what, NP.n);
    nt p = nt_param(nm, rank, sh);
    if (std > 0) nt_init_normal(p, std, ++NP.seed);
    int64_t n = 1;
    for (int i = 0; i < rank; i++) n *= sh[i];
    NP.count += n, NP.k++;
    return NP.p[NP.n++] = p;
}
#include "blocks.h"
static nt conv(nt x, int64_t co, int k, int s, double gain)
{
    const int64_t ci = nt_dim(x, 1), sh[4] = {co, ci, k, k};
    nt w = par("w", 4, sh, gain / sqrt((double)(ci * k * k))), b = par("b", 1, &co, 0);
    const int st[2] = {s, s}, pd[2] = {(k - 1) / 2, (k - 1) / 2};
    return nt_add(nt_conv(x, w, st, pd, nullptr, 1), nt_reshape(b, 4, (int64_t[]){1, co, 1, 1}));
}
static nt lin(nt x, int64_t out, double gain) { const int64_t in = nt_dim(x, -1); return nt_add(nt_matmul(x, par("l", 2, (int64_t[]){in, out}, gain / sqrt((double)in))), par("lb", 1, &out, 0)); }
static nt norm(nt x) { return nt_mul(x, nt_rsqrt(nt_adds(nt_mean(nt_square(x), 2, 1), 1e-4))); }   /* each pixel's channels to unit mean square: nothing is taken over a tile */
static nt block(nt x, int64_t co, nt e)   /* e: what the whole patch is told, or none */
{
    const int64_t B = nt_dim(x, 0);
    nt h = norm(conv(nt_silu(norm(x)), co, 3, 1, 1));
    if (e) {
        nt f = lin(e, 2 * co, .1);
        h = nt_add(nt_mul(h, nt_adds(nt_reshape(nt_slice(f, (int64_t[]){0, 0}, (int64_t[]){B, co}), 4, (int64_t[]){B, co, 1, 1}), 1)), nt_reshape(nt_slice(f, (int64_t[]){0, co}, (int64_t[]){B, 2 * co}), 4, (int64_t[]){B, co, 1, 1}));
    }
    h = conv(nt_silu(h), co, 3, 1, 1e-3);
    return nt_add(nt_dim(x, 1) == co ? x : conv(x, co, 1, 1, 1), h);
}
static nt tokens(nt x) { const int64_t B = nt_dim(x, 0), C = nt_dim(x, 1), S = nt_dim(x, 2) * nt_dim(x, 3); return nt_transpose(nt_reshape(x, 3, (int64_t[]){B, C, S}), 1, 2); }
static nt heads(nt x, int64_t H) { const int64_t B = nt_dim(x, 0), S = nt_dim(x, 1), C = nt_dim(x, 2); return nt_transpose(nt_reshape(x, 4, (int64_t[]){B, S, H, C / H}), 1, 2); }
/* every place of 256 x 256 pixels looks at all others there and, if there are any, at the sample's tokens t [B][S'][C'] */
static nt attend_(nt x, nt t)
{
    const int64_t B = nt_dim(x, 0), C = nt_dim(x, 1), h = nt_dim(x, 2), w = nt_dim(x, 3), H = C / 32;
    nt pos = par("pos", 4, (int64_t[]){1, C, h, w}, .02), y = tokens(nt_add(norm(x), pos)), q = lin(y, C, 1), k = lin(y, C, 1), v = lin(y, C, 1);
    if (t) k = nt_concat(2, (nt[]){k, lin(t, C, 1)}, 1), v = nt_concat(2, (nt[]){v, lin(t, C, 1)}, 1);
    q = heads(q, H), k = heads(k, H), v = heads(v, H);
    q = nt_mul(q, nt_rsqrt(nt_adds(nt_mean(nt_square(q), 8, 1), 1e-4))), k = nt_mul(k, nt_rsqrt(nt_adds(nt_mean(nt_square(k), 8, 1), 1e-4)));
    nt a = nt_reshape(nt_transpose(nt_attention(q, k, v, nullptr), 1, 2), 3, (int64_t[]){B, h * w, C});
    return nt_add(x, nt_reshape(nt_transpose(lin(a, C, 1e-3), 1, 2), 4, (int64_t[]){B, C, h, w}));
}
/* id [B][Q][Q] i32, 0 none, 1 .. 24 a letter; uv [B][2][Q][Q] the place in its box, -1 .. 1: [B][EMB + 2][Q][Q] */
static nt letters(nt id, nt uv)
{
    const int64_t B = nt_dim(id, 0);
    nt t = par("emb", 2, (int64_t[]){NL + 1, EMB}, .5), a = nt_arange(EMB), i = nt_add(nt_mul(nt_reshape(id, 4, (int64_t[]){B, 1, nt_dim(id, 1), nt_dim(id, 2)}), nt_cast(nt_const(EMB), NT_I32)), nt_reshape(a, 4, (int64_t[]){1, EMB, 1, 1}));
    return nt_concat(2, (nt[]){nt_gather(t, nt_expand(i, 4, (int64_t[]){B, EMB, nt_dim(id, 1), nt_dim(id, 2)})), uv}, 1);
}
static nt attend(nt x, nt t)   /* a larger window in pieces of 256 x 256, each as a window by itself: what lies further apart meets in blocks.h's branches */
{
    const int64_t B = nt_dim(x, 0), H = nt_dim(x, 2), W = nt_dim(x, 3), h = H * P / GH, w = W * P / GW, n = H / h * (W / w);
    if (n > 1 && t) { const int64_t S = nt_dim(t, 1), C = nt_dim(t, 2); t = nt_reshape(nt_expand(nt_reshape(t, 4, (int64_t[]){B, 1, S, C}), 4, (int64_t[]){B, n, S, C}), 3, (int64_t[]){B * n, S, C}); }
    return bl_windows_back(attend_(bl_windows(x, h, w), t), H, W);
}
static nt more(nt h, int level)   /* what blocks.h adds after a block */
{
    const int c = 2 << level; if (level < 2) return h;
    if (NP.axial) h = bl_axial(h, BL_2ROWS | BL_2COLS, (int[]){NP.axial / 10000 / c, NP.axial % 10000 / c});
    return NP.strip ? bl_strip(h, NP.strip) : h;
}
typedef struct { nt x, ln, m, id, uv, sg, four, dial, r, rm, rid, ruv, rk; } in2;   /* x ln m [B][1][P][P]; sg [B][2][Q][Q]; four, dial [B][..]; r rm [B R][1][P][P]; rid [B R][Q][Q]; rk [B][1]: 1 a sample is given */
static nt net(const in2 *i)
{
    const int64_t W = NP.W, R = NP.R, w[4] = {W, 2 * W, 3 * W, 4 * W}, E = 4 * W, B = nt_dim(i->x, 0);
    const int two[2] = {2, 2};
    NP.k = 0;
    /* the sample */
    nt s = conv(nt_concat(2, (nt[]){nt_pixel_unshuffle(nt_concat(2, (nt[]){i->r, i->rm}, 1), two), letters(i->rid, i->ruv)}, 1), W, 3, 1, 1);
    s = block(s, W, nullptr), s = conv(s, 2 * W, 3, 2, 1), s = block(block(s, 2 * W, nullptr), 2 * W, nullptr), s = conv(s, 3 * W, 3, 2, 1), s = norm(block(block(s, 3 * W, nullptr), 3 * W, nullptr));
    const int64_t S = (Q / 4) * (Q / 4);
    nt t = nt_mul(nt_reshape(tokens(s), 3, (int64_t[]){B, R * S, 3 * W}), nt_reshape(i->rk, 3, (int64_t[]){B, 1, 1}));
    nt e = nt_add(nt_add(lin(i->four, E, 1), lin(i->dial, E, 1)), lin(nt_reshape(nt_mean(t, 2, 0), 2, (int64_t[]){B, 3 * W}), E, 2));
    e = nt_silu(lin(nt_silu(e), E, 1));
    nt in = nt_concat(3, (nt[]){i->x, i->ln, i->m}, 1), sk[4], h = conv(nt_concat(3, (nt[]){nt_pixel_unshuffle(in, two), letters(i->id, i->uv), i->sg}, 1), W, 3, 1, 1);
    for (int k = 0; k < 4; k++) {
        if (k) h = conv(h, w[k], 3, 2, 1);
        h = block(h, w[k], e), h = more(block(h, w[k], e), k);
        if (k == 2) h = attend(h, t);
        if (k == 3) h = attend(h, nullptr);
        sk[k] = h;
    }
    for (int k = 2; k >= 0; k--) {
        h = conv(nt_upsample_nearest(h, two), w[k], 3, 1, 1);
        h = block(nt_concat(2, (nt[]){h, sk[k]}, 1), w[k], e);
        if (k == 2) h = attend(h, t);
        h = more(block(h, w[k], e), k);
    }
    h = nt_pixel_shuffle(conv(nt_silu(norm(h)), 64, 3, 1, 1), two);
    h = conv(nt_concat(2, (nt[]){h, in}, 1), 16, 3, 1, 1);
    return conv(nt_silu(h), 1, 3, 1, 1e-3);
}
static void fourier(double p, float *o) { for (int i = 0; i < FOUR / 2; i++) { const double f = exp2(i * 7. / (FOUR / 2 - 1)); o[2 * i] = (float)sin(f * p), o[2 * i + 1] = (float)cos(f * p); } }
static inline float x_of(float p) { return (p - .32f) * 4.5f; }   /* the net's scale: real windows lie about 0 +- 1 */
static inline float p_of(float x) { return x / 4.5f + .32f; }

/* ---- a set of maps ---- */
typedef struct { int c; float y0, x0, y1, x1, sure; } let;
typedef struct { char nm[64]; uint8_t *u, *ln; int64_t h, w; int hand, judge, nl, nw; let *l; float (*win)[3]; double wt; } piece;   /* win: y, x, the weights' running sum */
static struct { piece *p; int n, nh; char hand[MAXH][32]; double hw[MAXH], tot; } DS;
static void set_load(const char *dir, int judge)   /* judge 0: pieces to learn from, 1: places kept for judging, 2: both */
{
    char a[1200], l[512];
    snprintf(a, sizeof a, "%s/pieces.tsv", dir);
    FILE *f = fopen(a, "rb");
    if (!f) die("no set", a);
    while (fgets(l, sizeof l, f)) {
        char nm[64], hd[32], use[16]; long long h, w;
        if (l[0] == '#' || sscanf(l, "%63s %31s %lld %lld %15s", nm, hd, &h, &w, use) != 5) continue;
        const int j = !strcmp(use, "judge");
        if (judge < 2 && j != judge) continue;
        piece p = {.h = h, .w = w, .judge = j};
        snprintf(p.nm, sizeof p.nm, "%s", nm);
        while (p.hand < DS.nh && strcmp(DS.hand[p.hand], hd)) p.hand++;
        if (p.hand == DS.nh) { if (DS.nh == MAXH) die("too many hands", hd); snprintf(DS.hand[DS.nh++], 32, "%s", hd); }
        snprintf(a, sizeof a, "%s/%s.u8", dir, nm), p.u = mapped(a, (size_t)(h * w));
        snprintf(a, sizeof a, "%s/%s.ln", dir, nm), p.ln = mapped(a, (size_t)(h * w));
        snprintf(a, sizeof a, "%s/%s.win", dir, nm);
        FILE *g = fopen(a, "rb");
        double y, x, v;
        while (g && fscanf(g, "%lf %lf %lf", &y, &x, &v) == 3) { if (!(p.nw & 1023)) p.win = realloc(p.win, (size_t)(p.nw + 1024) * sizeof *p.win); p.wt += v; p.win[p.nw][0] = (float)y, p.win[p.nw][1] = (float)x, p.win[p.nw++][2] = (float)p.wt; }
        if (g) fclose(g);
        snprintf(a, sizeof a, "%s/%s.let", dir, nm);
        let t;
        if ((g = fopen(a, "rb"))) { while (fscanf(g, "%d %f %f %f %f %f", &t.c, &t.y0, &t.x0, &t.y1, &t.x1, &t.sure) == 6) { if (!(p.nl & 1023)) p.l = realloc(p.l, (size_t)(p.nl + 1024) * sizeof *p.l); p.l[p.nl++] = t; } fclose(g); }
        if (!p.nw) continue;
        DS.p = realloc(DS.p, (size_t)(DS.n + 1) * sizeof *DS.p), DS.p[DS.n++] = p, DS.hw[p.hand] += p.wt;
    }
    fclose(f);
    if (!DS.n) die("an empty set", dir);
    for (int i = 0; i < DS.nh; i++) DS.hw[i] = sqrt(DS.hw[i]), DS.tot += DS.hw[i];   /* a hand's share goes with the root of its ground */
}
static int pick_hand(rng *r) { double q = ru(r) * DS.tot; int h = 0; while (h + 1 < DS.nh && (q -= DS.hw[h]) > 0) h++; return h; }
static void pick_win(rng *r, int hand, int near, int *pi, double *y, double *x)   /* a window of a hand; near >= 0: on that piece if it can be */
{
    double t = 0;
    for (int i = 0; i < DS.n; i++) if (DS.p[i].hand == hand) t += DS.p[i].wt;
    double q = ru(r) * t; int k = -1;
    for (int i = 0; i < DS.n; i++) if (DS.p[i].hand == hand) { k = i; if ((q -= DS.p[i].wt) <= 0) break; }
    if (near >= 0) k = near;
    const piece *p = &DS.p[k];
    const float v = (float)(ru(r) * p->wt);
    int a = 0, b = p->nw - 1;
    while (a < b) { const int m = (a + b) / 2; if (p->win[m][2] < v) a = m + 1; else b = m; }
    *pi = k, *y = p->win[a][0] + 64 * (ru(r) - .5) + P / 2, *x = p->win[a][1] + 64 * (ru(r) - .5) + P / 2;   /* its middle */
}
typedef struct { double a[4]; } warp;   /* out - middle -> source - middle */
static warp warp_of(rng *r, double amt)
{
    const double sy = exp(amt * .16 * rn(r)), sx = sy * exp(amt * .10 * rn(r)), sh = amt * .10 * rn(r), ro = amt * .025 * rn(r), c = cos(ro), s = sin(ro);
    return (warp){{c * sy, s * sx, -s * sy + c * sh, c * sx + s * sh}};   /* y' = a0 y + a1 x, x' = a2 y + a3 x */
}
/* a window through a warp: u (map, x scale; 0 where not read), m (1 where read), ln; id, uv at half size */
static void cut(const piece *p, int H, int W, double cy, double cx, const warp *A, float *u, float *m, float *ln, int32_t *id, float *uv, double sure)
{
    const int hh = H / 2, hw = W / 2, QQ = hh * hw;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const double oy = y + .5 - H / 2., ox = x + .5 - W / 2., sy = cy + A->a[0] * oy + A->a[1] * ox - .5, sx = cx + A->a[2] * oy + A->a[3] * ox - .5;
        const int64_t iy = (int64_t)floor(sy), ix = (int64_t)floor(sx), i = (int64_t)y * W + x;
        u[i] = 0, m[i] = 0;
        if (ln) ln[i] = 0;
        if (iy < 0 || ix < 0 || iy + 1 >= p->h || ix + 1 >= p->w) continue;
        const float fy = (float)(sy - (double)iy), fx = (float)(sx - (double)ix), w[4] = {(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx};
        const uint8_t *a = p->u + iy * p->w + ix, *b = p->ln + iy * p->w + ix;
        if (a[0] && a[1] && a[p->w] && a[p->w + 1]) m[i] = 1, u[i] = x_of((w[0] * a[0] + w[1] * a[1] + w[2] * a[p->w] + w[3] * a[p->w + 1] - 1) / 254);
        if (ln) ln[i] = (w[0] * b[0] + w[1] * b[1] + w[2] * b[p->w] + w[3] * b[p->w + 1]) / 255;
    }
    if (!id) return;
    memset(id, 0, (size_t)QQ * 4), memset(uv, 0, (size_t)QQ * 8);
    if (sure > 1) return;
    const double det = A->a[0] * A->a[3] - A->a[1] * A->a[2], I[4] = {A->a[3] / det, -A->a[1] / det, -A->a[2] / det, A->a[0] / det};
    for (int k = 0; k < p->nl; k++) {
        const let *l = &p->l[k];
        if (l->sure < sure) continue;
        const double my = (l->y0 + l->y1) / 2 - cy, mx = (l->x0 + l->x1) / 2 - cx, hy = (l->y1 - l->y0) / 2, hx = (l->x1 - l->x0) / 2;
        if (fabs(my) > H || fabs(mx) > W) continue;
        const double oy = (I[0] * my + I[1] * mx + H / 2.) / 2, ox = (I[2] * my + I[3] * mx + W / 2.) / 2, ry = (fabs(I[0]) * hy + fabs(I[1]) * hx) / 2 + 1, rx = (fabs(I[2]) * hy + fabs(I[3]) * hx) / 2 + 1;
        for (int y = (int)floor(oy - ry); y <= (int)ceil(oy + ry); y++) for (int x = (int)floor(ox - rx); x <= (int)ceil(ox + rx); x++) {
            if ((unsigned)y >= (unsigned)hh || (unsigned)x >= (unsigned)hw) continue;
            const float a = (float)((y + .5 - oy) / ry), b = (float)((x + .5 - ox) / rx); const int i = y * hw + x;
            if (fabsf(a) > 1 || fabsf(b) > 1 || (id[i] && uv[i] * uv[i] + uv[QQ + i] * uv[QQ + i] < a * a + b * b)) continue;   /* where boxes lie over one another: the nearer letter */
            id[i] = l->c + 1, uv[i] = a, uv[QQ + i] = b;
        }
    }
}
/* how strong the ink stands along the lines, and how much is marked beside them, over about a millimetre: [2][Q][Q] */
static void low_maps(const float *u, const float *m, const float *ln, float *sg)
{
    const int LH = GH / 8, LW = GW / 8, hh = GH / 2, hw = GW / 2; const size_t Z = (size_t)(LH * LW); float *s = calloc(7 * Z, 4), *sw = s + Z, *g = sw + Z, *gw = g + Z, *n = gw + Z, *d = n + Z, *o = d + Z, k[9]; if (!s) die("no memory", nullptr);
    for (int y = 0; y < GH; y++) for (int x = 0; x < GW; x++) {
        const int i = y * GW + x, j = y / 8 * LW + x / 8;
        if (m[i] <= 0) continue;
        if (ln[i] > .7f) s[j] += u[i], sw[j]++;
        else if (ln[i] <= 0) g[j] += u[i], gw[j]++;
    }
    for (int i = -4; i <= 4; i++) k[i + 4] = expf(-.5f * (float)(i * i) / 4);
    for (int q = 0; q < 2; q++) {
        const float *a = q ? g : s, *b = q ? gw : sw;
        for (int y = 0; y < LH; y++) for (int x = 0; x < LW; x++) { float v = 0, w = 0; for (int t = -4; t <= 4; t++) if ((unsigned)(x + t) < (unsigned)LW) v += k[t + 4] * a[y * LW + x + t], w += k[t + 4] * b[y * LW + x + t]; n[y * LW + x] = v, d[y * LW + x] = w; }
        for (int x = 0; x < LW; x++) for (int y = 0; y < LH; y++) { float v = 0, w = 0; for (int t = -4; t <= 4; t++) if ((unsigned)(y + t) < (unsigned)LH) v += k[t + 4] * n[(y + t) * LW + x], w += k[t + 4] * d[(y + t) * LW + x]; o[y * LW + x] = (v + 3 * (q ? -.4f : 1.5f)) / (w + 3); }
        for (int y = 0; y < hh; y++) for (int x = 0; x < hw; x++) sg[(q * hh + y) * hw + x] = o[y / 4 * LW + x / 4];
    }
    free(s);
}
typedef struct { float *x, *m, *ln, *uv, *sg, *e, *dial, *r, *rm, *ruv, *rk; int32_t *id, *rid; int *hand; int64_t step; } batch;
static struct { int B, R; double pl, pt, aug, sure; uint64_t seed; } TR;   /* pl, pt: the shares of patches that are told the lines, the letters */
static void sample(void *cx, int64_t i)
{
    batch *b = cx;
    rng r = {mix(TR.seed ^ mix((uint64_t)b->step * 1000003u + (uint64_t)i + 1))};
    const int R = TR.R, hand = pick_hand(&r), PP = GH * GW, QQ = PP / 4, P2 = P * P, Q2 = Q * Q;
    int pi; double y, x;
    pick_win(&r, hand, -1, &pi, &y, &x);
    const warp A = warp_of(&r, TR.aug);
    const double u1 = ru(&r), u2 = ru(&r);
    int lines = u1 < TR.pl, lets = DS.p[pi].nl && u2 < TR.pt;
    if (DS.p[pi].nl && lines && lets && ru(&r) < .6) lines = 0;
    float *X = b->x + i * PP, *M = b->m + i * PP, *L = b->ln + i * PP, *d = b->dial + i * NDIAL;
    cut(&DS.p[pi], GH, GW, y, x, &A, X, M, L, b->id + i * QQ, b->uv + i * 2 * QQ, lets ? TR.sure : 2);
    low_maps(X, M, L, b->sg + i * 2 * QQ);
    const int s = ru(&r) < .5, g = ru(&r) < .5;
    if (!s) memset(b->sg + i * 2 * QQ, 0, (size_t)QQ * 4);
    if (!g) memset(b->sg + (i * 2 + 1) * QQ, 0, (size_t)QQ * 4);
    if (!lines) memset(L, 0, (size_t)PP * 4);
    else if (ru(&r) < .5) { const float k = (float)(.6 + .6 * ru(&r)); for (int j = 0; j < PP; j++) L[j] = L[j] * k > 1 ? 1 : L[j] * k; }
    d[0] = (float)lines, d[1] = (float)lets, d[2] = (float)s, d[3] = (float)g;
    for (int q = 0; q < R; q++) {   /* the sample: other windows of the hand, at least 9.6 mm away */
        int pj; double y2, x2;
        for (int t = 0; t < 20; t++) { pick_win(&r, hand, ru(&r) < .5 ? pi : -1, &pj, &y2, &x2); if (pj != pi || fabs(y2 - y) > GH / 2. + .7 * P || fabs(x2 - x) > GW / 2. + .7 * P) break; }
        const int64_t j = i * R + q;
        cut(&DS.p[pj], P, P, y2, x2, &A, b->r + j * P2, b->rm + j * P2, nullptr, b->rid + j * Q2, b->ruv + j * 2 * Q2, lets ? TR.sure : 2);
    }
    b->rk[i] = ru(&r) < .9;
    b->hand[i] = hand;
    uint64_t c = r.s;
    for (int j = 0; j < PP; j++) c += 0x9e3779b97f4a7c15u, b->e[i * PP + j] = qg(mix(c));
}
static void *fill(void *a) { pfor(TR.B, sample, a); return nullptr; }
static batch batch_new(void)
{
    const size_t B = (size_t)TR.B, R = (size_t)TR.R, n = B * (size_t)GH * (size_t)GW, q = n / 4, n2 = B * P * P, q2 = B * Q * Q;
    return (batch){nt_host_alloc(n * 4), nt_host_alloc(n * 4), nt_host_alloc(n * 4), nt_host_alloc(q * 8), nt_host_alloc(q * 8), nt_host_alloc(n * 4), xm(B * NDIAL * 4), nt_host_alloc(n2 * R * 4), nt_host_alloc(n2 * R * 4), nt_host_alloc(q2 * R * 8), xm(B * 4), nt_host_alloc(q * 4), nt_host_alloc(q2 * R * 4), xm(B * sizeof(int)), 0};
}
static in2 feed(const batch *b, int64_t B, int64_t R)   /* x is left to the caller */
{
    const int64_t s[4] = {B, 1, GH, GW}, s2[4] = {B, 2, GH / 2, GW / 2}, s3[3] = {B, GH / 2, GW / 2}, t[4] = {B * R, 1, P, P}, t2[4] = {B * R, 2, Q, Q}, t3[3] = {B * R, Q, Q};
    return (in2){.ln = nt_input_ref(NT_F32, 4, s, b->ln), .m = nt_input_ref(NT_F32, 4, s, b->m), .id = nt_input_ref(NT_I32, 3, s3, b->id), .uv = nt_input_ref(NT_F32, 4, s2, b->uv), .sg = nt_input_ref(NT_F32, 4, s2, b->sg),
        .dial = nt_input(NT_F32, 2, (int64_t[]){B, NDIAL}, b->dial), .r = nt_input_ref(NT_F32, 4, t, b->r), .rm = nt_input_ref(NT_F32, 4, t, b->rm), .rid = nt_input_ref(NT_I32, 3, t3, b->rid), .ruv = nt_input_ref(NT_F32, 4, t2, b->ruv), .rk = nt_input(NT_F32, 2, (int64_t[]){B, 1}, b->rk)};
}

/* ---- the net's file ---- */
static void net_save(const char *path, const char *kind, const nt *p, int64_t step, const char *more)
{
    char tmp[1200];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) die("cannot write", tmp);
    fprintf(f, "%s 1\nwidth %d\nrefs %d\nstep %lld\n", kind, NP.W, NP.R, (long long)step); if (NP.axial || NP.strip || GH != P || GW != P) fprintf(f, "window %d %d\naxial %d\nstrip %d\n", GH, GW, NP.axial, NP.strip);
    fprintf(f, "%s\n", more);   /* the numbers: the old net's first, then those of the new branches */
    int ok = 1;
    for (int q = 0; q < 2; q++) for (int i = 0; i < NP.n; i++) if (bl_new(NP.nm[i]) == q) { const size_t n = (size_t)nt_numel(p[i]); float *b = xm(n * 4); nt_param_get(p[i], b), ok &= fwrite(b, 4, n, f) == n, free(b); }
    ok &= !fclose(f), remove(path);
    if (!ok || rename(tmp, path)) die("cannot write", path);
}
static void build_params(void)
{
    const int64_t R = NP.R, a[4] = {1, 1, GH, GW}, c[4] = {1, 2, GH / 2, GW / 2}, d[3] = {1, GH / 2, GW / 2}, r[4] = {R, 1, P, P}, r2[4] = {R, 2, Q, Q}, r3[3] = {R, Q, Q};
    nt_step_begin();
    nt x = nt_full(NT_F32, 4, a, 0), y = nt_full(NT_F32, 4, r, 0);
    const in2 i = {x, x, x, nt_full(NT_I32, 3, d, 0), nt_full(NT_F32, 4, c, 0), nt_full(NT_F32, 4, c, 0), nt_full(NT_F32, 2, (int64_t[]){1, FOUR}, 0), nt_full(NT_F32, 2, (int64_t[]){1, NDIAL}, 0), y, y, nt_full(NT_I32, 3, r3, 0), nt_full(NT_F32, 4, r2, 0), nt_full(NT_F32, 2, (int64_t[]){1, 1}, 0)};
    (void)net(&i);
    nt_step_end();
}
static int HAS;   /* the file read last has the new branches */
static FILE *net_head(const char *path, const char *kind)
{
    FILE *f = fopen(path, "rb");
    char l[512]; int v, w;
    if (!f || !fgets(l, sizeof l, f) || strncmp(l, kind, strlen(kind))) die("not a net of this kind", path);
    while (fgets(l, sizeof l, f) && l[0] != '\n') { if (sscanf(l, "width %d", &v) == 1) NP.W = v; else if (sscanf(l, "refs %d", &v) == 1) NP.R = v; else if (sscanf(l, "axial %d", &v) == 1) NP.axial = v; else if (sscanf(l, "strip %d", &v) == 1) NP.strip = v; else if (sscanf(l, "window %d %d", &v, &w) == 2) GH = v, GW = w; }
    HAS = NP.axial || NP.strip;
    return f;
}
static void params_read(FILE *f, const char *path) { for (int q = 0; q <= HAS; q++) for (int i = 0; i < NP.n; i++) if (bl_new(NP.nm[i]) == q) { const size_t n = (size_t)nt_numel(NP.p[i]); float *b = xm(n * 4); if (fread(b, 4, n, f) != n) die("short file", path); nt_param_set(NP.p[i], b), free(b); } fclose(f); }

/* ---- training ---- */
static nt *EMA;
static void ema_new(void)
{
    EMA = xm(sizeof(nt) * 1024);
    for (int i = 0; i < NP.n; i++) { char nm[40]; int64_t s[8]; for (int d = 0; d < nt_rank(NP.p[i]); d++) s[d] = nt_dim(NP.p[i], d); snprintf(nm, sizeof nm, "ema.%s", NP.nm[i]), EMA[i] = nt_state(nm, nt_rank(NP.p[i]), s); }
}
static nt step_end(nt loss, nt_opt *o, int64_t at, float *dec)   /* gradients held to length 1, the optimiser's step, the running mean of the weights; the gradient's length */
{
    static nt g[1024];
    nt_grad(loss, NP.n, NP.p, g);
    nt G = nt_const(0);
    for (int i = 0; i < NP.n; i++) G = nt_add(G, nt_sum_all(nt_square(g[i])));
    G = nt_sqrt(G);
    nt sc = nt_min(nt_const(1), nt_recip(nt_adds(G, 1e-6)));
    for (int i = 0; i < NP.n; i++) g[i] = nt_mul(g[i], sc);
    nt_opt_step(o, g);
    *dec = (float)fmin(.9995, (1 + (double)at) / (10 + (double)at));
    nt dc = nt_input(NT_F32, 0, nullptr, dec);
    for (int i = 0; i < NP.n; i++) nt_assign(EMA[i], nt_add(EMA[i], nt_mul(nt_sub(NP.p[i], EMA[i]), nt_sub(nt_const(1), dc))));
    return G;
}
static double rate(int64_t at, int64_t steps, int64_t warm) { const double f = at < warm ? (double)(at + 1) / (double)warm : .5 + .5 * cos(PI * (double)(at - warm) / (double)(steps - warm + 1)); return f > .02 ? f : .02; }
static void window_of(const char *s) { if (s && sscanf(s, "%dx%d", &GH, &GW) != 2) die("--window HIGHxWIDE", s); if (GH % P || GW % P || GH < P || GW < P) die("a window is made of pieces of 256 x 256", s); }
static int cmd_train(void)
{
    const char *out = opt("--out", nullptr), *set = opt("--set", nullptr);
    if (!out || !set) die("train needs --set and --out", nullptr);
    mkdir(out, 0755), qt_init(), set_load(set, 0);
    TR.B = (int)optd("--batch", 16), TR.R = (int)optd("--refs", 2), TR.seed = (uint64_t)optd("--seed", 1), TR.pl = optd("--lines", .9), TR.pt = optd("--letters", .7), TR.aug = optd("--aug", 1), TR.sure = optd("--sure", .5);
    const char *from = opt("--from", nullptr), *win = opt("--window", nullptr); FILE *ff = nullptr;   /* --from: a net to go on from, with a fresh optimiser; branches it has not got begin at nothing */
    NP.W = (int)optd("--width", 64), NP.R = TR.R;
    if (from) { ff = net_head(from, "ink2d"); if (NP.R != TR.R) die("--refs has to be as the net has it", from); }
    window_of(win);
    const int ax = (int)optd("--axial", NP.axial > 0), sl = (int)optd("--strip", NP.strip);
    if (HAS && (ax != (NP.axial > 0) || sl != NP.strip)) die("the net has other branches", from);
    NP.axial = ax ? GH * 10000 + GW : 0, NP.strip = sl;
    const double shift = opt("--shift", nullptr) ? optd("--shift", 1) : 1; const int kind = (int)optd("--weight", 0);   /* see blocks.h: noise for a larger window, loss by noise */
    if (optd("--vram", 0) > 0) nt_set_vram((int64_t)(optd("--vram", 0) * 1e9));
    if (TR.R < 1 || TR.R > MAXR) die("--refs 1 .. 4", nullptr);
    int nl = 0; double area = 0;
    for (int i = 0; i < DS.n; i++) nl += DS.p[i].nl, area += DS.p[i].nw;
    for (int i = 0; i < DS.nh; i++) printf("%s %.3f  ", DS.hand[i], DS.hw[i] / DS.tot);
    printf("\n%d pieces, %d hands, %.0f windows, %d letters\n", DS.n, DS.nh, area, nl);
    const int64_t steps = (int64_t)optd("--steps", 1000), every = (int64_t)optd("--save", 1000), until = (int64_t)optd("--until", 0), B = TR.B, R = TR.R;
    const double lr = optd("--lr", 3e-4), stop = optd("--stop", 1e9) * 60, t0 = now();
    build_params();
    printf("%.1f M parameters, batch %d of %d x %d\n", (double)NP.count / 1e6, TR.B, GH, GW);
    if (ff) params_read(ff, from);
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, NP.n, NP.p), o.beta2 = .99, o.wd = 1e-3, ema_new();
    if (ff) for (int i = 0; i < NP.n; i++) { float *v = xm((size_t)nt_numel(NP.p[i]) * 4); nt_param_get(NP.p[i], v), nt_param_set(EMA[i], v), free(v); }   /* the mean goes on from the old net */
    char st[1200], nf[1200], lg[1200];
    snprintf(st, sizeof st, "%s/state.nwc", out), snprintf(nf, sizeof nf, "%s/ink2d.net", out), snprintf(lg, sizeof lg, "%s/loss.tsv", out);
    struct stat sb;
    int64_t at = 0;
    if (!stat(st, &sb)) { if (nt_load_opt(st, &o)) die("cannot read", st); at = o.t; printf("going on from step %lld\n", (long long)at); }
    FILE *L = fopen(lg, at ? "a" : "w");
    if (!L) die("cannot write", lg);
    batch b[2] = {batch_new(), batch_new()};
    float *four = xm((size_t)B * FOUR * 4), *cs = xm((size_t)B * 4), *sn = xm((size_t)B * 4), *per = xm((size_t)B * 4);
    const int64_t s4[4] = {B, 1, GH, GW}, s1[4] = {B, 1, 1, 1};
    double sum[4] = {0}, cnt[4] = {0}, tl = now(), wait = 0;
    b[at & 1].step = at, fill(&b[at & 1]);
    for (; at < steps; at++) {
        batch *q = &b[at & 1], *nx = &b[(at + 1) & 1];
        pthread_t th;
        nx->step = at + 1, pthread_create(&th, nullptr, fill, nx);
        double ph[256]; float lw[256];
        for (int64_t i = 0; i < B; i++) { rng r = {mix(TR.seed * 77 + (uint64_t)at * 131 + 5)}; double u = ru(&r) + (double)i / (double)B; u -= floor(u), ph[i] = i & 1 ? atan(4 * shift * tan(u * PI / 2)) : shift == 1 ? u * PI / 2 : bl_angle(u, shift), lw[i] = (float)bl_weight(ph[i], kind), fourier(ph[i], four + i * FOUR), cs[i] = (float)cos(ph[i]), sn[i] = (float)sin(ph[i]); }
        o.lr = lr * rate(at, steps, (int64_t)optd("--warm", 500));
        float l = 0, gn = 0, dec;
        nt_step_begin();
        in2 in = feed(q, B, R);
        nt x = nt_input_ref(NT_F32, 4, s4, q->x), e = nt_input_ref(NT_F32, 4, s4, q->e), a = nt_input(NT_F32, 4, s1, cs), s = nt_input(NT_F32, 4, s1, sn);
        in.x = nt_add(nt_mul(a, x), nt_mul(s, e)), in.four = nt_input(NT_F32, 2, (int64_t[]){B, FOUR}, four);
        nt d = nt_square(nt_sub(net(&in), nt_sub(nt_mul(a, e), nt_mul(s, x)))), li = nt_div(nt_sum(nt_mul(d, in.m), 14, 0), nt_adds(nt_sum(in.m, 14, 0), 1)), loss = nt_mean_all(kind ? nt_mul(li, nt_input(NT_F32, 4, s1, lw)) : li);
        nt G = step_end(loss, &o, ff ? at + 2000 : at, &dec);
        nt_out(loss, &l), nt_out(G, &gn), nt_out(li, per);
        nt_step_end();
        const double tw = now();
        pthread_join(th, nullptr), wait += now() - tw;
        if (!(l < 1e6f)) die("the loss blew up", nullptr);
        for (int64_t i = 0; i < B; i++) { int k = (int)(ph[i] / (PI / 8)); k = k > 3 ? 3 : k; sum[k] += per[i], cnt[k]++; }
        const int last = at + 1 == steps || at + 1 == until || now() - t0 > stop, say = (int)optd("--say", 100);
        if ((at + 1) % say == 0 || last) {
            double t = 0; for (int k = 0; k < 4; k++) sum[k] /= cnt[k] > 0 ? cnt[k] : 1, t += sum[k] / 4;
            const double ms = (now() - tl) * 1e3 / (double)((at + 1) % say ? (at + 1) % say : say);
            char m[256];
            snprintf(m, sizeof m, "%lld\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.2f\t%.0f\t%.0f", (long long)at + 1, t, sum[0], sum[1], sum[2], sum[3], gn, ms, wait * 1e3 / say);
            printf("%s\n", m), fprintf(L, "%s\n", m), fflush(L), fflush(stdout);
            memset(sum, 0, sizeof sum), memset(cnt, 0, sizeof cnt), tl = now(), wait = 0;
        }
        if ((at + 1) % every == 0 || last) { if (nt_save_opt(st, &o)) die("cannot write", st); net_save(nf, "ink2d", EMA, at + 1, ""), tl = now(); }
        if (last) break;
    }
    const nt_mem_info mi = nt_mem_last();
    printf("device memory: %.2f GB in buffers, %.2f GB in parameters; %d recomputed, %d offloaded\n", (double)mi.arena / 1e9, (double)mi.params / 1e9, mi.recompute, mi.offload);
    fclose(L);
    return 0;
}

/* ---- use ---- */
typedef struct { float *x, *v, *x0, *ln, *sg[2], *uv; int32_t *id; uint8_t *known; int64_t h, w; const int64_t (*o)[2]; batch *b; float *y; } stj;
static void tile_in(void *c, int64_t i)
{
    const stj *j = c;
    const batch *b = j->b;
    const int HH = GH / 2, HW = GW / 2;
    for (int y = 0; y < GH; y++) for (int x = 0; x < GW; x++) {
        int64_t sy = j->o[i][0] + y, sx = j->o[i][1] + x; const int64_t k = (i * GH + y) * GW + x;
        sy = sy < 0 ? -1 - sy : sy >= j->h ? 2 * j->h - 1 - sy : sy, sx = sx < 0 ? -1 - sx : sx >= j->w ? 2 * j->w - 1 - sx : sx;   /* beyond the edge the picture goes on as in a mirror */
        sy = sy < 0 ? 0 : sy >= j->h ? j->h - 1 : sy, sx = sx < 0 ? 0 : sx >= j->w ? j->w - 1 : sx;
        const int64_t s = sy * j->w + sx;
        b->x[k] = j->x[s], b->ln[k] = j->ln ? j->ln[s] : 0, b->m[k] = 1;
    }
    for (int y = 0; y < HH; y++) for (int x = 0; x < HW; x++) {
        const int64_t sy = (j->o[i][0] + 2 * y) >> 1, sx = (j->o[i][1] + 2 * x) >> 1, hh = j->h / 2, hw = j->w / 2, k = (i * HH + y) * HW + x; const int in = sy >= 0 && sx >= 0 && sy < hh && sx < hw; const int64_t s = in ? sy * hw + sx : 0;
        b->id[k] = in && j->id ? j->id[s] : 0;
        for (int q = 0; q < 2; q++) { const int64_t kk = ((i * 2 + q) * HH + y) * HW + x; b->uv[kk] = in && j->uv ? j->uv[q * hh * hw + s] : 0; const int64_t cy = sy < 0 ? 0 : sy >= hh ? hh - 1 : sy, cx = sx < 0 ? 0 : sx >= hw ? hw - 1 : sx; b->sg[kk] = j->sg[q] ? j->sg[q][cy * hw + cx] : 0; }
    }
}
typedef struct { const float *x; float *o; int64_t h, w; uint64_t s; int64_t oy, ox; } nsj;
static void noise_row(void *c, int64_t y) { const nsj *j = c; for (int64_t x = 0; x < j->w; x++) j->o[y * j->w + x] = gauss(h3(j->s, 7, y + j->oy, x + j->ox)); }
typedef struct { char nm[64]; double w; } want;
static int styles_of(const char *s, want *o, int max)
{
    int n = 0;
    for (const char *p = s; *p && n < max;) { const size_t k = strcspn(p, ",:"); if (k > 63) die("a style's name is too long", p); memcpy(o[n].nm, p, k), o[n].nm[k] = 0, o[n].w = 1, p += k; if (*p == ':') o[n].w = strtod(p + 1, (char **)&p); if (*p == ',') p++; n++; }
    return n;
}
/* the strip's letters at half size, from a .let file in the strip's pixels */
static void let_maps(const char *path, int64_t h, int64_t w, int64_t oy, int64_t ox, int32_t **id, float **uv)
{
    const int64_t hh = h / 2, hw = w / 2, N = hh * hw;
    FILE *f = fopen(path, "rb");
    let l;
    if (!f) die("no letters", path);
    *id = calloc((size_t)N, 4), *uv = calloc((size_t)N * 2, 4);
    if (!*id || !*uv) die("no memory", nullptr);
    while (fscanf(f, "%d %f %f %f %f %f", &l.c, &l.y0, &l.x0, &l.y1, &l.x1, &l.sure) == 6) {
        const double cy = ((l.y0 + l.y1) / 2 - (double)oy) / 2, cx = ((l.x0 + l.x1) / 2 - (double)ox) / 2, ry = (l.y1 - l.y0) / 4 + 1, rx = (l.x1 - l.x0) / 4 + 1;
        for (int64_t y = (int64_t)floor(cy - ry); y <= (int64_t)ceil(cy + ry); y++) for (int64_t x = (int64_t)floor(cx - rx); x <= (int64_t)ceil(cx + rx); x++) {
            if (y < 0 || x < 0 || y >= hh || x >= hw) continue;
            const float a = (float)(((double)y + .5 - cy) / ry), b = (float)(((double)x + .5 - cx) / rx); const int64_t i = y * hw + x;
            if (fabsf(a) > 1 || fabsf(b) > 1 || ((*id)[i] && (*uv)[i] * (*uv)[i] + (*uv)[N + i] * (*uv)[N + i] < a * a + b * b)) continue;
            (*id)[i] = l.c + 1, (*uv)[i] = a, (*uv)[N + i] = b;
        }
    }
    fclose(f);
}
/* the net's answer j->v for a whole strip j->x at the angle p, on a lattice of its windows that `lat` draws */
typedef struct { int64_t oy, ox; uint64_t seed; const want *st; int ns; double wt; float gs; batch b; float *y; int64_t (*o)[2]; } asker;
enum { HALO = 32 };
static asker ask_new(int64_t h, int64_t w, int64_t oy, int64_t ox, uint64_t seed, const want *st, int ns, double gs)
{
    asker a = {oy, ox, seed, st, ns, 0, (float)gs, batch_new(), nt_host_alloc((size_t)TR.B * (size_t)GH * (size_t)GW * 4), xm((size_t)((h / (GH - 2 * HALO) + 3) * (w / (GW - 2 * HALO) + 3) + TR.B) * 16)};
    for (int i = 0; i < ns; i++) a.wt += st[i].w;
    return a;
}
static void ask(const asker *K, stj *j, double p, uint64_t lat)
{
    const int64_t h = j->h, w = j->w, oy = K->oy, ox = K->ox, R = NP.R, B = TR.B, SH = GH - 2 * HALO, SW = GW - 2 * HALO; const batch b = K->b; int64_t (*o)[2] = K->o; const want *st = K->st; const int ns = K->ns; const double wt = K->wt; float four[FOUR * 256], *y = K->y; batch bb = b; j->b = &bb;
    rng r = {lat};
    /* the lattice belongs to the strip, not to this window of it: two windows that overlap are drawn alike but near their edges */
    const int64_t zy = 2 * (int64_t)(ru(&r) * (double)(SH / 2)), zx = 2 * (int64_t)(ru(&r) * (double)(SW / 2)), ly = -((oy - zy) % SH + SH) % SH - HALO, lx = -((ox - zx) % SW + SW) % SW - HALO;
    int64_t m = 0;
    for (int64_t a = ly; a + HALO < h; a += SH) for (int64_t c = lx; c + HALO < w; c += SW) o[m][0] = a, o[m++][1] = c;
    for (int64_t i = m; i < m + B; i++) memcpy(o[i], o[m - 1], sizeof *o);
    for (int64_t i = 0; i < m; i += B) {
        j->o = (const int64_t (*)[2])(o + i);
        pfor(B, tile_in, j);
        for (int64_t t = 0; t < B; t++) {
            fourier(p, four + t * FOUR);
            float *d = b.dial + t * NDIAL;
            d[0] = j->ln != nullptr, d[1] = j->id != nullptr, d[2] = j->sg[0] != nullptr, d[3] = j->sg[1] != nullptr;
            b.rk[t] = strcmp(st[0].nm, "any") != 0;
            for (int64_t q = 0; q < R; q++) {   /* which windows: by the tile's place, so that a place keeps its sample from step to step as far as the lattice lets it */
                rng s = {h3(K->seed + 5, (o[i + t][0] + oy + 64 * P) / (8 * P), (o[i + t][1] + ox + 64 * P) / (8 * P), q)};
                double c = ru(&s) * wt; int z = 0, hd = 0, pj; double yy, xx;
                while (z + 1 < ns && (c -= st[z].w) > 0) z++;
                if (!b.rk[t]) { memset(b.r + (t * R + q) * P * P, 0, P * P * 4), memset(b.rm + (t * R + q) * P * P, 0, P * P * 4), memset(b.rid + (t * R + q) * Q * Q, 0, Q * Q * 4), memset(b.ruv + (t * R + q) * 2 * Q * Q, 0, 2 * Q * Q * 4); continue; }
                while (hd < DS.nh && strcmp(DS.hand[hd], st[z].nm)) hd++;
                if (hd == DS.nh) die("the set has no such hand", st[z].nm);
                pick_win(&s, hd, -1, &pj, &yy, &xx);
                const warp I = {{1, 0, 0, 1}};
                cut(&DS.p[pj], P, P, yy, xx, &I, b.r + (t * R + q) * P * P, b.rm + (t * R + q) * P * P, nullptr, b.rid + (t * R + q) * Q * Q, b.ruv + (t * R + q) * 2 * Q * Q, j->id ? TR.sure : 2);
            }
        }
        nt_step_begin();
        in2 in = feed(&b, B, R);
        in.x = nt_input_ref(NT_F32, 4, (int64_t[]){B, 1, GH, GW}, b.x), in.four = nt_input(NT_F32, 2, (int64_t[]){B, FOUR}, four);
        nt v = net(&in);
        if (K->gs != 1) { in2 iu = in; iu.rk = nt_full(NT_F32, 2, (int64_t[]){B, 1}, 0); nt u = net(&iu); v = nt_add(u, nt_mul(nt_sub(v, u), nt_input(NT_F32, 4, (int64_t[]){1, 1, 1, 1}, &K->gs))); }
        nt_out(v, y);
        nt_step_end();
        for (int64_t t = 0; t < B && i + t < m; t++) for (int64_t a = HALO; a < GH - HALO; a++) {
            const int64_t yy = o[i + t][0] + a;
            if (yy < 0 || yy >= h) continue;
            for (int64_t c = HALO; c < GW - HALO; c++) { const int64_t xx = o[i + t][1] + c; if (xx >= 0 && xx < w) j->v[yy * w + xx] = y[(t * GH + a) * GW + c]; }
        }
    }
}
static double angle_of(int s, int K, double least) { return s <= 0 ? PI / 2 : s >= K ? 0 : atan(2 * K * pow(least / 2 / K, K > 2 ? (s - 1.) / (K - 2) : .5)); }
static int cmd_draw(void)
{
    if (AC < 6) die("draw LINES.ln|- NY NX OUT.u8 --net FILE --set DIR --style HAND", nullptr);
    const int64_t h = atoll(AV[3]), w = atoll(AV[4]), N = h * w, hh = h / 2, hw = w / 2;
    const char *nf = opt("--net", nullptr), *set = opt("--set", nullptr), *lf = opt("--letters", nullptr), *sf = opt("--strength", nullptr), *og = opt("--org", "0,0"), *tf = opt("--trace", nullptr);
    const uint64_t seed = strtoull(opt("--seed", "1"), nullptr, 10);
    const int K = (int)optd("--steps", 16);
    long long oy = 0, ox = 0;
    sscanf(og, "%lld,%lld", &oy, &ox);
    if (!nf || !set) die("draw needs --net and --set", nullptr);
    if (h < 2 || w < 2 || h % 2 || w % 2 || oy % 2 || ox % 2) die("NY, NX and --org have to be even", nullptr);
    FILE *f = net_head(nf, "ink2d");
    window_of(opt("--window", nullptr)), build_params(), params_read(f, nf);
    const int64_t B = (int64_t)optd("--batch", GH * GW > 2 * P * P ? 1 : 8);
    set_load(set, 2);
    TR.B = (int)B, TR.R = NP.R, TR.sure = optd("--sure", .5);
    want st[8]; const int ns = styles_of(opt("--style", "any"), st, 8);
    stj j = {.h = h, .w = w};
    if (strcmp(AV[2], "-")) { uint8_t *u = slurp(AV[2], (size_t)N); j.ln = xm((size_t)N * 4); for (int64_t i = 0; i < N; i++) j.ln[i] = (float)u[i] / 255; free(u); }
    if (lf) let_maps(lf, h, w, oy, ox, &j.id, &j.uv);
    if (sf) {   /* as low_maps makes it in training: along the lines only, over about a millimetre, and the same value where no line is near */
        uint8_t *u = slurp(sf, (size_t)N);
        const int64_t ch = (h + 7) / 8, cw = (w + 7) / 8;
        float *v = calloc((size_t)(ch * cw), 4), *c = calloc((size_t)(ch * cw), 4);
        if (!v || !c) die("no memory", nullptr);
        for (int64_t i = 0; i < N; i++) if (!j.ln || j.ln[i] > .7f) { const int64_t q = i / w / 8 * cw + i % w / 8; v[q] += x_of((float)u[i] / 255), c[q]++; }
        double k0 = 0;
        for (int i = -6; i <= 6; i++) k0 += exp(-.5 * i * i / 4.);
        blur(v, ch, cw, 2), blur(c, ch, cw, 2);   /* blur's weights add up to one, those of low_maps to k0 a side */
        j.sg[0] = xm((size_t)(hh * hw) * 4);
        for (int64_t y = 0; y < hh; y++) for (int64_t x = 0; x < hw; x++) { const int64_t q = y / 4 * cw + x / 4; j.sg[0][y * hw + x] = (float)((v[q] * k0 * k0 + 3 * 1.5) / (c[q] * k0 * k0 + 3)); }
        free(u), free(v), free(c);
    }
    if (opt("--ground", nullptr)) { j.sg[1] = xm((size_t)(hh * hw) * 4); for (int64_t i = 0; i < hh * hw; i++) j.sg[1][i] = x_of((float)optd("--ground", .22)); }
    j.x = xm((size_t)N * 4), j.v = xm((size_t)N * 4), j.x0 = calloc((size_t)N, 4);
    if (!j.x0) die("no memory", nullptr);
    nsj nz = {nullptr, j.x, h, w, mix(seed + 9001), oy, ox};
    pfor(h, noise_row, &nz);
    const asker ak = ask_new(h, w, oy, ox, seed, st, ns, optd("--guide", 1));
    /* the sample: windows of the hand drawn by lot, the same for a whole strip up to a slow change: each batch's tiles get their own, so that no two windows stand for the whole hand */
    /* --loose: the lines are told only as long as the noise is at least S times the picture (tan p); below that the net goes on by the sample alone, and strokes bend, join and break as this hand's do. 0: told to the end */
    const double loose = optd("--loose", 0);
    float *const told = j.ln;
    /* --churn C, 0 to 1: at every step this much of the noise is drawn anew; what the net smoothed away has a chance to come back. --least T: the smallest noise, as a share of the picture, that the net is asked about before the last step */
    const double least = optd("--least", .5 / K), churn = optd("--churn", 0); float *fr = churn > 0 ? xm((size_t)N * 4) : nullptr;
    for (int k = 0; k < K; k++) {
        double ph[2];
        for (int q = 0; q < 2; q++) ph[q] = angle_of(k + q, K, least);
        const double p = ph[0], q1 = ph[1];
        const float cp = (float)cos(p), sp = (float)sin(p), A = (float)cos(p - q1), C = -(float)sin(p - q1);
        j.ln = tan(p) >= loose ? told : nullptr;
        double G = 0;
        if (k > 1 && k + 1 < K) { const double pp = angle_of(k - 1, K, least), dl = log(tan(p) / tan(q1)), d0 = log(tan(pp) / tan(p)); G = dl / (2 * d0) * (cos(q1) - sin(q1) * cos(p) / sin(p)); }
        ask(&ak, &j, p, mix(seed * 31 + (uint64_t)k));
        if (fr && k + 1 < K) { nsj nf = {nullptr, fr, h, w, mix(seed + 9100 + (uint64_t)k), oy, ox}; pfor(h, noise_row, &nf); const float kp = (float)(sin(q1) * (sqrt(1 - churn * churn) - 1)), nw = (float)(sin(q1) * churn); for (int64_t i = 0; i < N; i++) fr[i] = kp * (sp * j.x[i] + cp * j.v[i]) + nw * fr[i]; }
        else if (fr) memset(fr, 0, (size_t)N * 4);
        for (int64_t i = 0; i < N; i++) { const float pic = cp * j.x[i] - sp * j.v[i], nw = A * j.x[i] + C * j.v[i] + (float)G * (pic - j.x0[i]); j.x0[i] = pic, j.x[i] = fr ? nw + fr[i] : nw; }
        if (tf) { char q[1200]; snprintf(q, sizeof q, "%s%02d.f32", tf, k), spit(q, j.x0, (size_t)N * 4); }
    }
    uint8_t *u = xm((size_t)N);
    for (int64_t i = 0; i < N; i++) { const float q = p_of(j.x[i]); u[i] = (uint8_t)(q <= 0 ? 1 : q >= 1 ? 255 : 1 + lrintf(254 * q)); }
    spit(AV[5], u, (size_t)N);
    printf("%lld x %lld pixels, %d steps, %.1f s\n", (long long)h, (long long)w, K, now() - START);
    return 0;
}
#include "judge2d.h"

int main(int argc, char **argv)
{
    AC = argc, AV = argv, START = now();
    NTH = (int)optd("--threads", 4), NTH = NTH < 1 ? 1 : NTH > 64 ? 64 : NTH;
    if (argc < 3) die("thin | train | draw | judge (see the head of src/ink2d.c)", nullptr);
    setenv("NWC_TUNE", "0", 0), setenv("NWC_SEARCH", "0", 0), setenv("NWC_GEMM", "bf16", 0), setenv("NWC_PREC", "off", 0);
    if (!strcmp(argv[1], "train")) return cmd_train();
    if (!strcmp(argv[1], "draw")) return cmd_draw();
    if (!strcmp(argv[1], "judge") || !strcmp(argv[1], "reader")) return cmd_judge();
    if (strcmp(argv[1], "thin") || argc < 6) die("no such word, or too few", argv[1]);
    const int64_t h = atoll(argv[3]), w = atoll(argv[4]);
    uint8_t *u = slurp(argv[2], (size_t)(h * w)), *o = xm((size_t)(h * w));
    thin(u, h, w, (int)lround(optd("--least", .7) / .037448), o), spit(argv[5], o, (size_t)(h * w));
    return 0;
}
