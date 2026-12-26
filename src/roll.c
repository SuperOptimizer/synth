/* roll: a flat sheet of papyrus, wound in 3D round a core: the scroll before anything has pressed it.

     roll OUT.scr --seed N [--like KIND] [--mm-high H] [--radius R | --turns N | --length L] [--step S]
          [--thick T] [--pad F] [--pitch P] [--core R] [--oval E] [--bend B] [--slip S] [--loose L] [--ragged MM] [--hand 1|-1] [--name NAME]

   What is not given is drawn from the seed. KIND: any, plain (straight, even, whole edges), tight, loose, hollow, oval, bent. Prints its dials and what it measured on the points, one `key value` a line.

   No two turns can cross. Round the core's line c(z) the sheet is r(T, z) at the angle phi0 + hand 2 pi T, at every height one radius per running turn T, and
       r(T + 1, z) = r(T, z) + gap(T + 1, z),   gap = (half of both sheets + air) / cos(slope) > 0.
   r is a uniform cubic B-spline over a table whose turns have a whole number of columns, so gap is that spline of the table's gaps: its weights are positive, and it is nowhere less than the least of them.
   Air is where the looseness is: a tight or loose stretch of turns, one side of the scroll looser than the other, otherwise at another height. A sheet does not stretch, so at any height the turns
   must have used up the same length, and the sheet must stay nearly upright: what the patterns leave of a difference is taken back out of the air of the next turns (see `ctl`).
   Points: along a row (one v) each is exactly one step from the one before, found by Newton's method on the surface itself; so T is what that length of sheet winds up to, and is never assumed. */
#include "scroll.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>

#define TAU 6.283185307179586
enum { NTH = 256 };   /* columns of the table a turn */

static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "roll: %s%s\n", a, b), exit(2); }

/* threads: f(ctx, i) for i in 0..n */
typedef struct { void (*f)(void *, int64_t); void *c; int64_t n; _Atomic int64_t at; } par_job;
static void *par_run(void *p) { par_job *j = p; for (int64_t i; (i = atomic_fetch_add(&j->at, 1)) < j->n;) j->f(j->c, i); return nullptr; }
static void par(int64_t n, void (*f)(void *, int64_t), void *c)
{
    const char *e = getenv("SYNTH_THREADS");
    int nt = e ? atoi(e) : 6;
    nt = nt < 1 ? 1 : nt > 64 ? 64 : nt;
    par_job j = {f, c, n, 0};
    pthread_t t[64];
    int made = 0;
    while (made < nt - 1 && !pthread_create(&t[made], nullptr, par_run, &j)) made++;
    par_run(&j);
    for (int i = 0; i < made; i++) pthread_join(t[i], nullptr);
}

/* chance: a hash of (seed, what, where), so every draw stands on its own */
static uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu; return x ^ x >> 31; }
static uint64_t hash(uint64_t s, int64_t a, int64_t b) { return mix(mix(mix(s + 0x9e3779b97f4a7c15u) + (uint64_t)a * 0x9e3779b97f4a7c15u) + (uint64_t)b * 0xd1b54a32d192ed03u); }
static double uni(uint64_t s, int64_t a, int64_t b) { return ((double)(hash(s, a, b) >> 11) + .5) / 9007199254740992.; }
static double gau(uint64_t s, int64_t a, int64_t b) { return sqrt(-2 * log(uni(s, a, 2 * b))) * cos(TAU * uni(s, a, 2 * b + 1)); }
static double between(uint64_t s, int64_t what, double lo, double hi) { return lo + (hi - lo) * uni(s, what, 77); }
static inline void bsp(double f, double w[4]) { const double g = 1 - f; w[0] = g * g * g / 6, w[1] = (4 - 6 * f * f + 3 * f * f * f) / 6, w[3] = f * f * f / 6, w[2] = 1 - w[0] - w[1] - w[3]; }
static inline void dbsp(double f, double w[4]) { const double g = 1 - f; w[0] = -g * g / 2, w[1] = (3 * f * f - 4 * f) / 2, w[2] = (1 + 2 * f - 3 * f * f) / 2, w[3] = f * f / 2; }
/* smooth noise, spread about 1 */
static double noise1(uint64_t s, double x)
{
    const double i = floor(x); double w[4], r = 0; bsp(x - i, w);
    for (int a = 0; a < 4; a++) r += w[a] * gau(s, (int64_t)i + a, 0);
    return r * 1.445;
}
static double noise2(uint64_t s, double x, double y)
{
    const double i = floor(x), j = floor(y); double w[4], q[4], r = 0; bsp(x - i, w), bsp(y - j, q);
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) r += w[a] * q[b] * gau(s, (int64_t)i + a, (int64_t)j + b);
    return r * 2.088;
}
static double smooth(double x) { x = x < 0 ? 0 : x > 1 ? 1 : x; return x * x * (3 - 2 * x); }

enum { K_THICK = 1, K_JOIN, K_CORE, K_BEND, K_SLIP, K_BAND, K_LOOSE, K_AIR, K_SIDE, K_EDGE, K_PHI, K_DIAL = 100 };
typedef struct {
    uint64_t seed;
    double high, radius, turns, length, step, thick, pad, pitch, core, oval, bend, slip, loose, ragged, hand, phi0;
    const char *name, *like;
} dials;

static int njoin;
static double joinu[4096], joinw[4096], joins[4096];
static double thick_at(const dials *D, double u, double v)   /* mm, at (u, v) mm of the flat sheet */
{
    if (!strcmp(D->like, "plain")) return D->thick;
    double t = D->thick * exp(.07 * noise2(D->seed + K_THICK, u / 70, v / 30) + .05 * noise2(D->seed + 1000 + K_THICK, u / 14, v / 11));
    t = t < .08 ? .08 : t > .25 ? .25 : t;
    int lo = 0, hi = njoin;   /* the join nearest from below */
    while (lo < hi) { const int m = (lo + hi) / 2; if (joinu[m] < u - 20) lo = m + 1; else hi = m; }
    for (int k = lo; k < njoin && k < lo + 2; k++) {
        const double d = u - joinu[k] - joins[k] * v - .5 * noise1(D->seed + 7919 * (uint64_t)(k + 1), v / 12), half = joinw[k] / 2;
        t *= 1 + smooth((half + 1.2 - fabs(d)) / 2.4);   /* the second sheet's edge, thinned over 2.4 mm */
    }
    return t;
}

/* the table */
static int64_t nj, nk;      /* columns (T), heights */
static double dz, z0;       /* height k: z0 + k dz */
static double *R, *Th, *S;  /* [nj nk] radius, thickness, length used up; column j is T = (j - PAD) / NTH */
static float *W;            /* [nj nk] where the air goes, about 1 on average */
static double *Cy, *Cx, *Sl, *tight;   /* the core's line [nk]; slip along the axis [nj]; tight and loose turns [nj] */
enum { PAD = 4 };
static dials D;

static void make_w(void *c, int64_t j)
{
    (void)c;
    const double T = (double)(j - PAD) / NTH, th = TAU * T;
    const int plain = !strcmp(D.like, "plain");
    double cs[6], sn[6];
    for (int m = 1; m < 6; m++) cs[m] = cos(m * th), sn[m] = sin(m * th);
    tight[j] = plain ? 1 : exp(D.loose * .8 * noise1(D.seed + K_LOOSE, T / 4.5) + D.loose * .35 * noise1(D.seed + 1000 + K_LOOSE, T / 1.6));
    /* the height's part of each mode: few lattice heights, so draw them at the lattice and blend */
    for (int64_t k = 0; k < nk; k++) {
        if (plain) { W[j * nk + k] = 1; continue; }
        const double z = z0 + (double)k * dz;
        double f = 0;
        for (int m = 1; m < 6; m++) {
            const double a = (m == 1 ? .75 : .7 / m) * D.loose;
            const uint64_t s = D.seed + 100 * (uint64_t)m;
            f += a * (noise2(s + K_AIR, T / 5, z / 38) * cs[m] + noise2(s + 5000 + K_AIR, T / 5, z / 38) * sn[m]);
            if (m < 3) f += (m == 1 ? .6 : .4) * a * (noise1(s + K_SIDE, z / 90) * cs[m] + noise1(s + 5000 + K_SIDE, z / 90) * sn[m]);   /* the same side all through the scroll */
        }
        W[j * nk + k] = (float)exp(f);
    }
}

static void even_w(void *c, int64_t k)   /* every height has the same air round a turn */
{
    (void)c;
    double *m = malloc(sizeof(double) * (size_t)(nj + 1));
    if (!m) die("no memory", "");
    m[0] = 0;
    for (int64_t j = 0; j < nj; j++) m[j + 1] = m[j] + W[j * nk + k];
    for (int64_t j = 0; j < nj; j++) {
        const int64_t a = j - NTH / 2 < 0 ? 0 : j + NTH / 2 > nj ? nj - NTH : j - NTH / 2;
        W[j * nk + k] = (float)(W[j * nk + k] * NTH / (m[a + NTH] - m[a]));
    }
    free(m);
}

static int64_t build(double air, int64_t *jend)   /* the table for this much air; returns the first column past the end of the sheet, 0: the table is too short */
{
    const int64_t N = NTH;
    const double h = TAU / N, tau = 2.5;   /* ctl: differences between heights die out over tau turns */
    double *mr = malloc(sizeof(double) * (size_t)nk * 4), *ar = mr + nk, *nx = ar + nk, *half = nx + nk;
    if (!mr) die("no memory", "");
    int64_t end = 0;
    *jend = nj;
    for (int64_t j = 0; j < nj; j++) {
        double *r = R + j * nk, *t = Th + j * nk, *s = S + j * nk, ms = 0, mean = 0;
        if (j) for (int64_t k = 0; k < nk; k++) ms += s[k - nk] / (double)nk;
        const double T = (double)(j - PAD) / N;
        double tm = 0, pm = 0;   /* the turn below, mean over the heights */
        if (j >= N) for (int64_t k = 0; k < nk; k++) pm += r[k - N * nk] / (double)nk;
        for (int64_t k = 0; k < nk; k++) {
            const double z = z0 + (double)k * dz, v = z - Sl[j] + D.high / 2;
            if (j < N + PAD) {   /* the first turn: round the core, rising by its own thickness */
                double e = 0, g = 0;
                const double th = TAU * T;
                for (int m = 2; m < 5; m++) {
                    const double a = D.oval * (m == 2 ? 1 : .35 / (m - 1)) * (m == 2 ? 1 : gau(D.seed + K_CORE, m, 1)), ph = TAU * uni(D.seed + K_CORE, m, 2) + .4 * noise1(D.seed + K_CORE + 10 * (uint64_t)m, z / 80);
                    e += a * cos(m * th - ph), g += a * a * (m * m - 1) / 4;   /* g: what the wave adds to the way round; taken off, so that it is the same at all heights */
                }
                r[k] = D.core * (1 + e - g) + (D.thick + air) * T;
                const double dr = j ? (r[k] - r[k - nk]) / h : 0, rm = j ? (r[k] + r[k - nk]) / 2 : 0;
                s[k] = j ? s[k - nk] + h * sqrt(rm * rm + dr * dr) : -PAD * h * D.core;   /* an oval core's way round is longer than its mean radius says */
                t[k] = thick_at(&D, s[k], v);
                continue;
            }
            const double r1 = 2 * r[k - nk] - r[k - 2 * nk], rs = (r[k - nk] - r[k - 2 * nk]) / h;   /* one column on */
            s[k] = s[k - nk] + h * sqrt((r[k - nk] + r1) * (r[k - nk] + r1) / 4 + rs * rs);
            if (j == N + PAD) nx[k] = thick_at(&D, s[k], v);
            const double *o = t + k - N * nk;
            t[k] = nx[k], nx[k] = thick_at(&D, 2 * s[k] - s[k - nk], v);   /* one column on */
            half[k] = (fmax(t[k - nk], fmax(t[k], nx[k])) + fmax(o[-nk], fmax(o[0], o[nk]))) / 2, tm += half[k] / (double)nk;   /* what both sheets take, with a column's room for an edge */
        }
        /* a sheet runs straight up past its own thin and thick places, so air makes up for them; ctl: heights that have used up more sheet than the mean, are wider now, or stand out here, get less air */
        const double least = .004 + .1 * air;
        double lift = 0;
        if (j >= N + PAD) for (int64_t k = 0; k < nk; k++) {
            const double *p = r - N * nk;
            ar[k] = air * tight[j] * W[j * nk + k] + tm - half[k] - 2 / tau * mr[k] - (s[k] - ms) / (TAU * tau * tau) - (p[k] - pm) / 5;
            lift = fmax(lift, least - ar[k]);
        }
        if (j >= N + PAD) for (int64_t k = 0; k < nk; k++) {
            const double *p = r - N * nk;
            const double rt = (p[k + nk] - p[k - nk]) / (2 * h), rz = (k == 0 ? p[1] - p[0] : k == nk - 1 ? p[k] - p[k - 1] : (p[k + 1] - p[k - 1]) / 2) / dz;
            const double nf = sqrt(1 + rt * rt / (p[k] * p[k]) + rz * rz), a = fmax(least, ar[k] + .6 * lift);
            double b = 0;
            /* where the turn below is hollow, a sheet under tension bridges part of it */
            for (int q = 1; q <= 4; q++) {
                const int64_t d = (int64_t)(q * 1.6 / (p[k] * h)) + 1;
                if (d >= N / 6 || j - N - d < 0) break;
                const double c = (p[k + d * nk] + p[k - d * nk]) / 2 - p[k] - p[k] * (double)(d * d) * h * h / 2;
                b = c > b ? c : b;
            }
            /* the second turn starts on the first one's rise, so that nothing jumps where the first ends */
            const double now = smooth(T - 1), g = (half[k] + a) * nf + .5 * b;
            r[k] = p[k] + (now < 1 ? fmax(now * g + (1 - now) * (D.thick + air), (half[k] + least) * nf) : g);
        }
        /* mr: how much wider this height is than the mean, over the last turn */
        const int64_t j0 = j - N > 0 ? j - N : 0;
        double m = 0;
        for (int64_t k = 0; k < nk; k++) mr[k] = j ? (s[k] - S[j0 * nk + k]) / (h * (double)(j - j0)) : 0, m += mr[k] / (double)nk, mean += r[k] / (double)nk;
        for (int64_t k = 0; k < nk; k++) mr[k] -= m;
        if (!end && j >= N + PAD && (D.turns > 0 ? T >= D.turns : D.length > 0 ? S[j * nk + nk / 2] >= D.length : mean >= D.radius)) end = j, *jend = j + N / 2 < nj ? j + N / 2 : nj;
        if (j >= *jend) break;
    }
    free(mr);
    return end;
}

static void surf(double T, double z, double *r, double *rT, double *rz)
{
    double x = T * NTH + PAD, y = (z - z0) / dz;
    int64_t i = (int64_t)floor(x), k = (int64_t)floor(y);
    i = i < 1 ? 1 : i > nj - 3 ? nj - 3 : i, k = k < 1 ? 1 : k > nk - 3 ? nk - 3 : k;
    double a[4], da[4], b[4], db[4], v = 0, vt = 0, vz = 0;
    bsp(x - (double)i, a), dbsp(x - (double)i, da), bsp(y - (double)k, b), dbsp(y - (double)k, db);
    for (int p = 0; p < 4; p++) {
        const double *q = R + (i - 1 + p) * nk + k - 1;
        const double e = b[0] * q[0] + b[1] * q[1] + b[2] * q[2] + b[3] * q[3], f = db[0] * q[0] + db[1] * q[1] + db[2] * q[2] + db[3] * q[3];
        v += a[p] * e, vt += da[p] * e, vz += a[p] * f;
    }
    *r = v, *rT = vt * NTH, *rz = vz / dz;
}
static double line(const double *c, int64_t n, double y, double *d)   /* a table's spline and its slope by index */
{
    int64_t k = (int64_t)floor(y); k = k < 1 ? 1 : k > n - 3 ? n - 3 : k;
    double b[4], db[4], v = 0; *d = 0;
    bsp(y - (double)k, b), dbsp(y - (double)k, db);
    for (int p = 0; p < 4; p++) v += b[p] * c[k - 1 + p], *d += db[p] * c[k - 1 + p];
    return v;
}
static void place(double T, double zr, double x[3], double dT[3])   /* the point at turn T of the row that lies at height zr where nothing slipped */
{
    double r, rT, rz, sl, dsl, cy, dcy, cx, dcx;
    sl = line(Sl, nj, T * NTH + PAD, &dsl), dsl *= NTH;
    const double z = zr + sl;
    surf(T, z, &r, &rT, &rz);
    cy = line(Cy, nk, (z - z0) / dz, &dcy), cx = line(Cx, nk, (z - z0) / dz, &dcx);
    const double f = D.phi0 + D.hand * TAU * T, c = cos(f), s = sin(f), rr = rT + rz * dsl;
    x[0] = z, x[1] = cy + r * s, x[2] = cx + r * c;
    dT[0] = dsl, dT[1] = dcy / dz * dsl + rr * s + r * c * D.hand * TAU, dT[2] = dcx / dz * dsl + rr * c - r * s * D.hand * TAU;
}

static scr G;
static double *zrow;
static _Atomic int64_t bad;
static void make_row(void *c, int64_t j)
{
    (void)c;
    const double st = D.step;
    double T = 0, x[3], g[3];
    place(0, zrow[j], x, g);
    for (int64_t i = 0; i < G.h.nu; i++) {
        const int64_t n = i * G.h.nv + j;
        if (i) {
            double a = T + st / sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]), y[3], e = 1;
            for (int it = 0; it < 12 && fabs(e) > 1e-10; it++) {
                place(a, zrow[j], y, g);
                const double d0 = y[0] - x[0], d1 = y[1] - x[1], d2 = y[2] - x[2], l = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
                e = l - st, a -= e * l / (d0 * g[0] + d1 * g[1] + d2 * g[2]);
            }
            if (!(fabs(e) < 1e-6) || !(a > T)) atomic_fetch_add(&bad, 1);
            T = a, place(T, zrow[j], x, g);
        }
        for (int d = 0; d < 3; d++) G.x[3 * n + d] = (float)x[d];
        G.T[n] = (float)T, G.t[n] = (float)thick_at(&D, (double)i * st, (double)j * st);
    }
}

int main(int argc, char **argv)
{
    if (argc < 2 || argv[1][0] == '-') die("usage: roll OUT.scr --seed N [--like any|plain|tight|loose|hollow|oval|bent] [--mm-high H] [--radius R | --turns N | --length L] [--step S] [--thick T] [--pad F] [--pitch P] "
        "[--core R] [--oval E] [--bend B] [--slip S] [--loose L] [--ragged MM] [--hand 1|-1] [--name NAME]", "");
    D = (dials){.seed = 1, .step = .3, .like = "any", .high = -1, .thick = -1, .pad = 1, .pitch = -1, .core = -1, .oval = -1, .bend = -1, .slip = -1, .loose = -1, .ragged = -1};
    for (int i = 2; i < argc; i += 2) {
        const char *k = argv[i];
        if (i + 1 >= argc) die("no value for ", k);
        if (!strcmp(k, "--like")) { D.like = argv[i + 1]; continue; }
        if (!strcmp(k, "--name")) { D.name = argv[i + 1]; continue; }
        char *e;
        if (!strcmp(k, "--seed")) { D.seed = strtoull(argv[i + 1], &e, 10); if (*e) die("not a number: ", argv[i + 1]); continue; }
        const double v = strtod(argv[i + 1], &e);
        if (*e || !isfinite(v)) die("not a number: ", argv[i + 1]);
        double *to = !strcmp(k, "--mm-high") ? &D.high : !strcmp(k, "--radius") ? &D.radius : !strcmp(k, "--turns") ? &D.turns : !strcmp(k, "--length") ? &D.length : !strcmp(k, "--step") ? &D.step
            : !strcmp(k, "--thick") ? &D.thick : !strcmp(k, "--pad") ? &D.pad : !strcmp(k, "--pitch") ? &D.pitch : !strcmp(k, "--core") ? &D.core : !strcmp(k, "--oval") ? &D.oval : !strcmp(k, "--bend") ? &D.bend
            : !strcmp(k, "--slip") ? &D.slip : !strcmp(k, "--loose") ? &D.loose : !strcmp(k, "--ragged") ? &D.ragged : !strcmp(k, "--hand") ? &D.hand : nullptr;
        if (!to) die("unknown: ", k);
        *to = v;
    }
    const uint64_t s0 = D.seed;
    D.seed = mix(s0 + 0x51ed27);   /* neighbouring seeds share nothing */
    static const char *const kinds[] = {"any", "plain", "tight", "loose", "hollow", "oval", "bent"};
    int kind = -1;
    for (int i = 0; i < 7; i++) if (!strcmp(D.like, kinds[i])) kind = i;
    if (kind < 0) die("unknown kind ", D.like);
    const int plain = kind == 1;
#define DRAW(f, n, lo, hi, p) if (D.f < 0) D.f = plain ? (p) : between(D.seed, K_DIAL + (n), lo, hi)
    DRAW(high, 0, 60, 200, 80);
    if (D.radius <= 0 && D.turns <= 0 && D.length <= 0) D.radius = plain ? 18 : between(D.seed, K_DIAL + 1, 13, 28);
    const double airy = D.pad > 1 ? .35 : 1;   /* --pad F, for crush --pad F: the sheets take up F times the room of their papyrus, and there is less air beside */
    DRAW(thick, 2, D.pad > 1 ? .085 : .09, D.pad > 1 ? .125 : .15, .12);   /* measured whole sheets: .107 in the middle, turns .13 - .20 apart (docs/style-measured.md) */
    D.thick *= D.pad;
    if (D.pitch < 0) D.pitch = D.thick * (1 - airy) + airy * D.thick * (plain ? 1.4 : kind == 2 ? between(D.seed, K_DIAL + 3, 1.12, 1.25) : kind == 3 ? between(D.seed, K_DIAL + 3, 1.6, 2.3) : between(D.seed, K_DIAL + 3, 1.18, 1.7));
    DRAW(core, 4, kind == 4 ? 4.5 : 1.8, kind == 4 ? 8 : 4, 3);
    DRAW(oval, 5, kind == 5 ? .15 : .02, kind == 5 ? .28 : .14, 0);
    DRAW(bend, 6, kind == 6 ? .03 : .004, kind == 6 ? .04 : .025, 0);
    DRAW(slip, 7, 0, .02, 0);
    DRAW(loose, 8, .35, 1.0, 0);
    DRAW(ragged, 9, .3, 3, 0);
    if (D.hand == 0) D.hand = plain || uni(D.seed, K_DIAL + 10, 0) < .5 ? 1 : -1;
    D.hand = D.hand > 0 ? 1 : -1, D.phi0 = plain ? 0 : TAU * uni(D.seed, K_PHI, 0);
    if (!(D.step > 0) || !(D.high >= 2 * D.step) || D.high > 600 || !(D.pad >= 1) || !(D.thick >= .02) || D.thick > .5 || !(D.pitch > D.thick) || !(D.core > .3) || D.oval > .3 || D.bend > .06 || D.slip > .04 || D.loose > 1.5
        || (D.radius > 0 && D.radius < D.core + 2 * D.pitch) || D.radius > 100 || D.turns > 400 || (D.turns > 0 && D.turns < 1.5)) die("a dial is out of its range", "");
    if (D.step * D.step / (8 * D.core) > .35 * D.pitch) fprintf(stderr, "roll: warning: a step of %g mm is too coarse for a core of %g mm: the first turns' straight pieces may touch\n", D.step, D.core);

    for (double u = TAU * 1.1 * (D.core + D.pitch) + between(D.seed, K_JOIN, 20, 200); njoin < 4096; njoin++) {
        joinu[njoin] = u, joinw[njoin] = 8 + 12 * uni(D.seed + K_JOIN, njoin, 1), joins[njoin] = .012 * gau(D.seed + K_JOIN, njoin, 2);
        u += 150 + 100 * uni(D.seed + K_JOIN, njoin, 3);
    }
    /* how far the table has to reach */
    const double most = D.turns > 0 ? D.turns : D.length > 0 ? (sqrt(D.core * D.core + D.length * D.pitch / (TAU / 2)) - D.core) / D.pitch : (D.radius - D.core) / D.pitch;
    const double reach = most * 1.35 + 6;
    nj = (int64_t)(reach * NTH) + PAD + 8;
    /* slip: a cone, a wander, and one or two bands of turns that slid; no steeper along the sheet than D.slip */
    Sl = calloc((size_t)nj, 8), tight = calloc((size_t)nj, 8);
    double steep = 0, sm = 0, amp = 0;
    for (int64_t j = 0; j < nj; j++) {
        const double T = (double)(j - PAD) / NTH;
        Sl[j] = between(D.seed, K_SLIP, -5, 5) * T / most + 1.2 * noise1(D.seed + K_SLIP, T / 5);
        for (int b = 0; b < 2; b++) Sl[j] += gau(D.seed + K_BAND, b, 0) * 1.5 * smooth((T - most * uni(D.seed + K_BAND, b, 1)) / 3 + .5);
        if (j) { const double q = fabs(Sl[j] - Sl[j - 1]) * NTH / (TAU * (D.core + D.pitch * (T > 0 ? T : 0))); steep = q > steep ? q : steep; }
    }
    for (int64_t j = 0; j < nj; j++) Sl[j] *= steep > 0 ? D.slip / steep : 0, sm += Sl[j] / (double)nj;
    for (int64_t j = 0; j < nj; j++) Sl[j] -= sm, amp = fabs(Sl[j]) > amp ? fabs(Sl[j]) : amp;
    dz = 1.5, z0 = -D.high / 2 - amp - 2 * dz, nk = (int64_t)((D.high + 2 * amp) / dz) + 6;
    /* the core's line */
    Cy = calloc((size_t)nk, 8), Cx = calloc((size_t)nk, 8);
    steep = 0;
    double my = 0, mx = 0;
    for (int64_t k = 0; k < nk; k++) {
        const double z = z0 + (double)k * dz, l = D.high * .45, q = z / D.high;
        Cy[k] = noise1(D.seed + K_BEND, z / l) + 4 * gau(D.seed + K_BEND, 0, 9) * q * q, Cx[k] = noise1(D.seed + 1000 + K_BEND, z / l) + 4 * gau(D.seed + K_BEND, 1, 9) * q * q;
        if (k) { const double q2 = hypot(Cy[k] - Cy[k - 1], Cx[k] - Cx[k - 1]) / dz; steep = q2 > steep ? q2 : steep; }
        my += Cy[k] / (double)nk, mx += Cx[k] / (double)nk;
    }
    for (int64_t k = 0; k < nk; k++) Cy[k] = (Cy[k] - my) * D.bend / steep, Cx[k] = (Cx[k] - mx) * D.bend / steep;

    const size_t nt = (size_t)(nj * nk);
    R = malloc(nt * 8), Th = malloc(nt * 8), S = malloc(nt * 8), W = malloc(nt * 4);
    if (!R || !Th || !S || !W) die("no memory", "");
    par(nj, make_w, nullptr), par(nk, even_w, nullptr);
    /* as much air as gives the pitch asked for */
    double air = D.pitch - D.thick, pitch = 0, was = 0, wasp = 0, grow = 1.6;
    int64_t end = 0, jend = 0;
    for (int it = 0; it < 7; it++) {
        end = build(air, &jend);
        if (!end) { if (it > 5) die("the table is too short: this never happens", ""); air *= 1.3; continue; }
        double a = 0, b = 0;
        const int64_t j0 = end - NTH / 2 > PAD + NTH ? PAD + NTH / 2 : PAD, j1 = j0 + (end - j0) / NTH * NTH;
        for (int64_t q = 0; q < NTH; q++) for (int64_t k = 0; k < nk; k++) a += R[(j0 + q - (j0 + q > j1 ? NTH : 0)) * nk + k], b += R[(j1 - NTH + q) * nk + k];
        const double T = (double)(j1 - NTH - j0) / NTH;
        pitch = T > 0 ? (b - a) / (double)(NTH * nk) / T : D.pitch;
        if (plain || fabs(pitch / D.pitch - 1) < .01 || it == 6 || T < 1) break;
        if (it && fabs(air - was) > 1e-6) grow = fmin(4, fmax(.5, (pitch - wasp) / (air - was)));   /* the secant's slope */
        was = air, wasp = pitch;
        const double na = air + (D.pitch - pitch) / grow, floor_ = .1 * (D.pitch - D.thick);
        if (na < floor_ && air <= floor_ * 1.001) break;   /* no tighter than this: the thick places need the room */
        air = na < floor_ ? floor_ : na;
    }
    nj = jend;

    /* the points */
    const double len = S[end * nk + nk / 2];
    G.h.nu = (int64_t)(len / D.step + .5) + 1, G.h.nv = (int64_t)(D.high / D.step + .5) + 1;
    G.h.step = D.step, G.h.hand = D.hand, G.h.thick = D.thick, G.h.seed = s0;
    if (D.name) snprintf(G.h.name, sizeof G.h.name, "%s", D.name); else snprintf(G.h.name, sizeof G.h.name, "synth-%s-%llu", D.like, (unsigned long long)s0);
    if (scr_alloc(&G)) die("no memory", "");
    zrow = malloc(sizeof(double) * (size_t)G.h.nv);
    double z = 0;   /* a row is one step from the next along the bent core's line */
    for (int64_t j = 0; j < G.h.nv; j++) {
        zrow[j] = z;
        for (int q = 0; q < 8; q++) { double a, b; const double y = (z - D.high / 2 - z0) / dz; line(Cy, nk, y, &a), line(Cx, nk, y, &b); z += D.step / 8 / sqrt(1 + (a * a + b * b) / (dz * dz)); }
    }
    for (int64_t j = 0; j < G.h.nv; j++) zrow[j] -= D.high / 2;
    par(G.h.nv, make_row, nullptr);
    if (bad) die("Newton's method did not settle: this never happens", "");

    /* uneven ends: worn edges above and below, slanting ends */
    const int64_t nu = G.h.nu, nv = G.h.nv;
    int64_t gone = 0;
    if (D.ragged > 0) for (int64_t i = 0; i < nu; i++) for (int64_t j = 0; j < nv; j++) {
        const double u = ((double)i + .5) * D.step, v = ((double)j + .5) * D.step, vb = (double)(nv - 1) * D.step - v, ub = (double)(nu - 1) * D.step - u, m = 3 * D.ragged + 2;
        if (v > 2 * m && vb > 2 * m && u > 3 * m && ub > 3 * m) continue;
        const double fine = .25 * noise2(D.seed + K_EDGE + 9, u / 1.5, v / 1.5);
        const int off = v < D.ragged * (.35 * noise1(D.seed + K_EDGE, u / 25) + .25 * noise1(D.seed + K_EDGE + 1, u / 4) + fine) || vb < D.ragged * (.35 * noise1(D.seed + K_EDGE + 2, u / 25) + .25 * noise1(D.seed + K_EDGE + 3, u / 4) + fine)
            || u < D.ragged * (.5 + .7 * noise1(D.seed + K_EDGE + 4, v / 20) + fine) || ub < D.ragged * (.5 + noise1(D.seed + K_EDGE + 5, v / 20) + fine);
        if (off) G.q[i * nv + j] |= SQ_MISSING, gone++;
    }

    /* what came out, measured on the points */
    double lu = 0, lv = 0, ar = 0, wv = 0, ws = 0, tmin = 9, tmax = 0, dT = 0;
    for (int64_t i = 0; i < nu; i++) {
        double a = 1e9, b = -1e9;
        for (int64_t j = 0; j < nv; j++) {
            const int64_t n = i * nv + j;
            a = fmin(a, G.T[n]), b = fmax(b, G.T[n]), tmin = fmin(tmin, G.t[n]), tmax = fmax(tmax, G.t[n]);
            double p[3] = {0}, q[3] = {0};
            if (i + 1 < nu) { for (int d = 0; d < 3; d++) p[d] = (double)G.x[3 * (n + nv) + d] - G.x[3 * n + d]; lu += sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]); }
            if (j + 1 < nv) { for (int d = 0; d < 3; d++) q[d] = (double)G.x[3 * (n + 1) + d] - G.x[3 * n + d]; const double l = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]); lv += l, wv = fmax(wv, fabs(l / D.step - 1)); }
            if (i + 1 < nu && j + 1 < nv) {
                double e[3], f[3];   /* both triangles */
                for (int d = 0; d < 3; d++) e[d] = (double)G.x[3 * (n + nv + 1) + d] - G.x[3 * n + d];
                for (int w = 0; w < 2; w++) { const double *g = w ? q : p; f[0] = e[1] * g[2] - e[2] * g[1], f[1] = e[2] * g[0] - e[0] * g[2], f[2] = e[0] * g[1] - e[1] * g[0], ar += sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) / 2; }
                const double sh = fabs(p[0] * q[0] + p[1] * q[1] + p[2] * q[2]) / (D.step * D.step); ws = fmax(ws, sh);
            }
        }
        dT = fmax(dT, b - a);
    }
    if (scr_save(argv[1], &G)) die("cannot write ", argv[1]);
    printf("name %s\nseed %llu\nlike %s\npoints %lld %lld\nstep %g\nhigh %g\nlength %.2f\nturns %.3f\nhand %g\nthick %.4f\npitch %.4f\nair %.4f\ncore %.3f\noval %.3f\nbend %.4f\nslip %.4f\nloose %.3f\nragged %.2f\n", G.h.name, (unsigned long long)s0,
        D.like, (long long)nu, (long long)nv, D.step, D.high, (double)(nu - 1) * D.step, G.T[(nu - 1) * nv + nv / 2], D.hand, D.thick, pitch, air, D.core, D.oval, D.bend, D.slip, D.loose, D.ragged);
    printf("size_mm %.2f %.2f %.2f\nthick_min_max %.4f %.4f\nlength_err %.6f\nheight_err %.6f\narea_err %.6f\nworst_edge %.5f\nworst_shear %.4f\nT_spread_over_height %.4f\nlost_at_edges %.5f\n", G.h.hi[0] - G.h.lo[0], G.h.hi[1] - G.h.lo[1],
        G.h.hi[2] - G.h.lo[2], tmin, tmax, lu / ((double)((nu - 1) * nv) * D.step) - 1, lv / ((double)(nu * (nv - 1)) * D.step) - 1, ar / ((double)((nu - 1) * (nv - 1)) * D.step * D.step) - 1, wv, ws, dT,
        (double)gone / (double)((nu - 1) * (nv - 1)));
    return 0;
}
