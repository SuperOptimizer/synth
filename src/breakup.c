/* breakup: what years, heat and hands do to a rolled and pressed scroll.

     breakup IN.scr OUT.scr --seed N [--damage D] [--cracks C] [--holes H] [--outer TURNS] [--ends MM] [--flakes N] [--shift N] [--ply MM] [--fuse F]

   --damage scales everything (0: nothing happens); a dial that is not given is drawn from the seed. Marks go into q; the grid of points and T are never changed. In this order:
     crushed   quads bent or pressed past what papyrus takes
     cracks    along the fibres (lines of one u or one v, with jogs): where it is crushed, and some anywhere; a few gape
     outer     the outermost turns torn away, with a ragged edge; ends: the edges above and below crumbled, neighbouring turns alike
     holes     in one sheet, and through several turns
     fused     faces that touch, in patches, more where pressed; both sheets are marked
     ply       the two layers part, only into air: each sheet may use less than half of a gap, so two that part towards each other cannot meet; the middle surface moves towards the freer side
     shift     pieces broken out and a little moved: they keep their turn
     flakes    pieces broken out and moved into free air (the hollow core, wide gaps, just outside): SQ_FLAKE, no turn
   A piece moves only as a rigid whole, and the quads round it are marked missing, for they still hang on both. Every place it is put is tested: no crossing, and not nearer than the two half thicknesses.
   What parting layers moved is tested too, and put back where it would cross. */
#include "scroll.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>

#define TAU 6.283185307179586
static _Noreturn void die(const char *a, const char *b) { fprintf(stderr, "breakup: %s%s\n", a, b), exit(2); }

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

static uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu; return x ^ x >> 31; }
static uint64_t hash(uint64_t s, int64_t a, int64_t b) { return mix(mix(mix(s + 0x9e3779b97f4a7c15u) + (uint64_t)a * 0x9e3779b97f4a7c15u) + (uint64_t)b * 0xd1b54a32d192ed03u); }
static double uni(uint64_t s, int64_t a, int64_t b) { return ((double)(hash(s, a, b) >> 11) + .5) / 9007199254740992.; }
static double gau(uint64_t s, int64_t a, int64_t b) { return sqrt(-2 * log(uni(s, a, 2 * b))) * cos(TAU * uni(s, a, 2 * b + 1)); }
static inline void bsp(double f, double w[4]) { const double g = 1 - f; w[0] = g * g * g / 6, w[1] = (4 - 6 * f * f + 3 * f * f * f) / 6, w[3] = f * f * f / 6, w[2] = 1 - w[0] - w[1] - w[3]; }
static double noise2(uint64_t s, double x, double y)   /* smooth, spread about 1 */
{
    const double i = floor(x), j = floor(y); double w[4], q[4], r = 0; bsp(x - i, w), bsp(y - j, q);
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) r += w[a] * q[b] * gau(s, (int64_t)i + a, (int64_t)j + b);
    return r * 2.088;
}
static double noise3(uint64_t s, const double p[3], double l)
{
    const double k = floor(p[0] / l); double w[4], r = 0; bsp(p[0] / l - k, w);
    for (int a = 0; a < 4; a++) r += w[a] * noise2(s + 0x10001u * (uint64_t)((int64_t)k + a + 100000), p[1] / l, p[2] / l);
    return r * 1.445;
}

enum { B_CRUSH = 1, B_CRACK, B_OUTER, B_ENDS, B_HOLE, B_FUSE, B_PLY, B_SHIFT, B_FLAKE, B_DIAL = 100 };
static scr G;
static int64_t nu, nv, np;
static uint64_t seed;
static double st, damage = -1, dcracks = -1, dholes = -1, douter = -1, dends = -1, dflakes = -1, dshift = -1, dply = -1, dfuse = -1;

typedef double v3[3];
static inline void sub(const double *a, const double *b, double *r) { r[0] = a[0] - b[0], r[1] = a[1] - b[1], r[2] = a[2] - b[2]; }
static inline double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline void cross(const double *a, const double *b, double *r) { const double x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0]; r[0] = x, r[1] = y, r[2] = z; }
static inline void pt(int64_t n, double *r) { r[0] = G.x[3 * n], r[1] = G.x[3 * n + 1], r[2] = G.x[3 * n + 2]; }
static inline int isquad(int64_t n) { return n % nv < nv - 1 && n / nv < nu - 1; }
static void quad_pts(int64_t q, v3 p[4]) { pt(q, p[0]), pt(q + nv, p[1]), pt(q + nv + 1, p[2]), pt(q + 1, p[3]); }
static void quad_mid(int64_t q, double *m) { v3 p[4]; quad_pts(q, p); for (int d = 0; d < 3; d++) m[d] = (p[0][d] + p[1][d] + p[2][d] + p[3][d]) / 4; }
static void quad_nrm(int64_t q, double *n)   /* towards verso; the arrays are z y x, so the product changes its sign */
{
    v3 p[4], a, b; quad_pts(q, p), sub(p[2], p[0], a), sub(p[3], p[1], b), cross(a, b, n);
    const double l = sqrt(dot(n, n)), s = l > 0 ? -G.h.hand / l : 0;
    for (int d = 0; d < 3; d++) n[d] *= s;
}
static double quad_t(int64_t q) { return (G.t[q] + G.t[q + nv] + G.t[q + nv + 1] + G.t[q + 1] + G.ply[q] + G.ply[q + nv] + G.ply[q + nv + 1] + G.ply[q + 1]) / 4.; }

/* ---- quads by place ---- */
static double cs, clo[3];
static int64_t cn[3];
static uint32_t *cat, *cq;   /* where each cell's quads start; the quads */
static double qr;            /* no corner is farther than this from its quad's middle */
static int64_t cell_of(const double *p) { int64_t c[3]; for (int d = 0; d < 3; d++) { c[d] = (int64_t)((p[d] - clo[d]) / cs); if (c[d] < 0) c[d] = 0; if (c[d] >= cn[d]) c[d] = cn[d] - 1; } return (c[0] * cn[1] + c[1]) * cn[2] + c[2]; }
static void bins(void)
{
    scr_box(&G);
    cs = fmax(.5, 1.7 * st);
    for (int d = 0; d < 3; d++) clo[d] = G.h.lo[d] - .01, cn[d] = (int64_t)((G.h.hi[d] - G.h.lo[d] + .02) / cs) + 1;
    const int64_t nc = cn[0] * cn[1] * cn[2];
    free(cat), free(cq);
    cat = calloc((size_t)nc + 2, 4), cq = malloc((size_t)np * 4);
    if (!cat || !cq) die("no memory", "");
    qr = 0;
    v3 m, p[4], e;
    for (int64_t q = 0; q < np; q++) {
        if (!isquad(q) || G.q[q] & SQ_MISSING) continue;
        quad_mid(q, m), quad_pts(q, p);
        for (int c = 0; c < 4; c++) sub(p[c], m, e), qr = fmax(qr, dot(e, e));
        cat[cell_of(m) + 2]++;
    }
    qr = sqrt(qr) + 1e-6;
    for (int64_t c = 0; c < nc; c++) cat[c + 2] += cat[c + 1];
    for (int64_t q = 0; q < np; q++) if (isquad(q) && !(G.q[q] & SQ_MISSING)) quad_mid(q, m), cq[cat[cell_of(m) + 1]++] = (uint32_t)q;
}
static void span(const double *lo, const double *hi, double pad, int64_t a[3], int64_t b[3])
{
    for (int d = 0; d < 3; d++) {
        a[d] = (int64_t)floor((lo[d] - pad - clo[d]) / cs), b[d] = (int64_t)floor((hi[d] + pad - clo[d]) / cs);
        if (a[d] < 0) a[d] = 0;
        if (b[d] >= cn[d]) b[d] = cn[d] - 1;
    }
}
#define NEAR(lo, hi, pad, q) \
    int64_t a_[3], b_[3]; span(lo, hi, pad, a_, b_); \
    for (int64_t z_ = a_[0]; z_ <= b_[0]; z_++) for (int64_t y_ = a_[1]; y_ <= b_[1]; y_++) for (int64_t x_ = a_[2], c_ = (z_ * cn[1] + y_) * cn[2] + x_; x_ <= b_[2]; x_++, c_++) \
        for (int64_t i_ = cat[c_], q; i_ < cat[c_ + 1] && (q = cq[i_], 1); i_++)

/* the segment o + s d, 0 <= s <= 1, through the triangle: s, or -1 */
static double seg_tri(const double *o, const double *d, const double *a, const double *b, const double *c)
{
    v3 e1, e2, h, w, g; sub(b, a, e1), sub(c, a, e2), cross(d, e2, h);
    const double de = dot(e1, h);
    if (fabs(de) < 1e-12) return -1;
    sub(o, a, w);
    const double u = dot(w, h) / de; if (u < -1e-7 || u > 1 + 1e-7) return -1;
    cross(w, e1, g);
    const double v = dot(d, g) / de; if (v < -1e-7 || u + v > 1 + 1e-7) return -1;
    const double s = dot(e2, g) / de;
    return s >= -1e-7 && s <= 1 + 1e-7 ? fmax(s, 0) : -1;
}
static int quads_cross(v3 p[4], v3 q[4])
{
    static const int ed[5][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {0, 2}};
    for (int k = 0; k < 2; k++) {
        v3 *a = k ? q : p, *b = k ? p : q;
        for (int e = 0; e < 5; e++) { v3 d; sub(a[ed[e][1]], a[ed[e][0]], d); if (seg_tri(a[ed[e][0]], d, b[0], b[1], b[2]) >= 0 || seg_tri(a[ed[e][0]], d, b[0], b[2], b[3]) >= 0) return 1; }
    }
    return 0;
}
static double pt_tri2(const double *p, const double *a, const double *b, const double *c)   /* squared distance (Ericson, Real-Time Collision Detection 5.1.5) */
{
    v3 ab, ac, ap, bp, cp, r; sub(b, a, ab), sub(c, a, ac), sub(p, a, ap), sub(p, b, bp), sub(p, c, cp);
    const double d1 = dot(ab, ap), d2 = dot(ac, ap), d3 = dot(ab, bp), d4 = dot(ac, bp), d5 = dot(ab, cp), d6 = dot(ac, cp);
    double v, w;
    if (d1 <= 0 && d2 <= 0) v = 0, w = 0;
    else if (d3 >= 0 && d4 <= d3) v = 1, w = 0;
    else if (d6 >= 0 && d5 <= d6) v = 0, w = 1;
    else {
        const double vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) v = d1 / (d1 - d3), w = 0;
        else if (vb <= 0 && d2 >= 0 && d6 <= 0) v = 0, w = d2 / (d2 - d6);
        else if (va <= 0 && d4 >= d3 && d5 >= d6) w = (d4 - d3) / (d4 - d3 + d5 - d6), v = 1 - w;
        else v = vb / (va + vb + vc), w = vc / (va + vb + vc);
    }
    for (int d = 0; d < 3; d++) r[d] = ap[d] - v * ab[d] - w * ac[d];
    return dot(r, r);
}

/* ---- marks that need only the sheet itself ---- */
static float *strain;    /* [np] bending strain at the faces; its sign says about which line: + round a line of one u, - round a line of one v */
static double press0;
static void bend_row(void *c, int64_t i)
{
    (void)c;
    for (int64_t j = 0; j < nv; j++) {
        const int64_t n = i * nv + j, ku = (int64_t)fmax(1, floor(.6 / st + .5)), a = i - ku, b = i + ku, e = j - ku, f = j + ku;
        double k[2] = {0};
        v3 x, y, z;
        pt(n, x);
        if (a >= 0 && b < nu) { pt(n - ku * nv, y), pt(n + ku * nv, z); double s = 0; for (int d = 0; d < 3; d++) { const double g = y[d] - 2 * x[d] + z[d]; s += g * g; } k[0] = sqrt(s) / ((double)(ku * ku) * st * st); }
        if (e >= 0 && f < nv) { pt(n - ku, y), pt(n + ku, z); double s = 0; for (int d = 0; d < 3; d++) { const double g = y[d] - 2 * x[d] + z[d]; s += g * g; } k[1] = sqrt(s) / ((double)(ku * ku) * st * st); }
        strain[n] = (float)(G.t[n] / 2 * (k[0] >= k[1] ? k[0] : -k[1]));
    }
}
static double hurt(int64_t n)   /* 1: at what papyrus takes */
{
    return fmax(fabs(strain[n]) / .09, press0 > 0 ? G.press[n] / press0 : 0);
}
static int64_t crush_marks(void)
{
    int64_t c = 0;
    for (int64_t n = 0; n < np; n++) if (isquad(n)) {
        const double h = hurt(n);
        if (h > .5 && h * (1 + .25 * noise2(seed + B_CRUSH, (double)(n / nv) * st / 2, (double)(n % nv) * st / 2)) > 1) G.q[n] |= SQ_CRUSHED, c++;
    }
    return c;
}
static double crack_mm;
static void crack(int64_t i, int64_t j, int alongv, double mm, uint64_t s)   /* between quads, from (i, j) both ways */
{
    const int gape = uni(s, 0, 9) < .12 && mm > 1.5;
    for (int way = -1; way < 2; way += 2) {
        int64_t a = i, b = j;   /* a: across the crack, b: along it */
        if (!alongv) a = j, b = i;
        const int64_t A = (alongv ? nu : nv) - 1, B = (alongv ? nv : nu) - 1, m = (int64_t)(mm / 2 / st + .5);
#define AT(a_, b_) (alongv ? (a_) * nv + (b_) : (b_) * nv + (a_))
        for (int64_t k = 0; k < m; k++) {
            if (a < 0 || a >= A - 1 || b < 0 || b >= B) break;
            const int64_t n = AT(a, b);
            if (G.q[n] & SQ_MISSING) break;   /* it has run into a hole */
            G.q[n] |= alongv ? SQ_CUT_U : SQ_CUT_V, crack_mm += st;
            if (gape && st < .7 && (double)k < (double)m * .6 && uni(s, way, 1000 + k) < .85) G.q[n] |= SQ_MISSING;
            const double r = uni(s, way, 10 + k);
            const int64_t nb = b + way;
            if (r < .10 && nb >= 0 && nb < B) {   /* a jog: the joint of the two rows is torn too */
                const int64_t na = r < .05 ? a + 1 : a - 1, lo = way > 0 ? b : nb, w = na > a ? na : a;
                if (na >= 0 && na < A - 1) G.q[AT(w, lo)] |= alongv ? SQ_CUT_V : SQ_CUT_U, a = na;
            }
            b = nb;
        }
#undef AT
    }
}
static int64_t cracks(void)
{
    int64_t c = 0;
    const double per = dcracks * st * st / 100;   /* cracks per cm2 to per quad */
    for (int64_t n = 0; n < np; n++) if (isquad(n)) {
        const double h = hurt(n), bent = h > .7 ? fmin(12, 25 * (h - .7)) : 0, r = uni(seed + B_CRACK, n, 0);
        if (r > per * (1 + bent)) continue;
        const uint64_t s = hash(seed + B_CRACK, n, 1);
        const int own = r > per, av = own ? strain[n] >= 0 : uni(s, 1, 1) < .5;   /* a bent sheet breaks along the line it is bent round */
        if (G.q[n] & (av ? SQ_CUT_U : SQ_CUT_V)) continue;
        crack(n / nv, n % nv, av, fmin(60, (own ? 5 : 2.5) * exp(.8 * gau(s, 2, 2))), s), c++;
    }
    return c;
}
static int64_t outer_and_ends(void)
{
    int64_t c = 0;
    const uint64_t s = seed + B_OUTER, e = seed + B_ENDS;
    double cy = (G.h.lo[1] + G.h.hi[1]) / 2, cx = (G.h.lo[2] + G.h.hi[2]) / 2;
    for (int64_t n = 0; n < np; n++) if (isquad(n)) {
        const int64_t i = n / nv, j = n % nv;
        const double u = (double)i * st, v = (double)j * st, off = G.T[(nu - 1) * nv + j] - G.T[n];
        int gone = 0;
        if (douter > 0 && off < 3 * douter + .5) gone = off < douter * (1 + .6 * noise2(s, u / 45, v / 25) + .25 * noise2(s + 1, u / 6, v / 5) + .08 * noise2(s + 2, u / 1.2, v / 1.2));
        const double ed = fmin(v, (double)(nv - 2 - j) * st);
        if (!gone && dends > 0 && ed < 4 * dends) {   /* the edge crumbles by place, so neighbouring turns alike */
            v3 m; quad_mid(n, m);
            const int top = j > nv / 2;
            gone = ed < dends * (.3 + .55 * noise2(e + (uint64_t)top, (m[1] - cy) / 9, (m[2] - cx) / 9) + .3 * noise2(e + 2 + (uint64_t)top, (m[1] - cy) / 2, (m[2] - cx) / 2) + .15 * noise2(e + 4, u / 1.5, v / 1.5));
        }
        if (gone && !(G.q[n] & SQ_MISSING)) G.q[n] |= SQ_MISSING, c++;
    }
    return c;
}
/* a ragged blob in the flat sheet round (i, j): how deep inside, < 1 is in; a, b: its half sizes in mm */
static double blob(uint64_t s, double du, double dv, double a, double b)
{
    return sqrt(du * du / (a * a) + dv * dv / (b * b)) * exp(.28 * noise2(s, du / (a * .8), dv / (b * .8)) + .10 * noise2(s + 1, du / .7, dv / .7));
}
static int64_t holes(int64_t *through)
{
    int64_t c = 0;
    const double cm2 = (double)np * st * st / 100;
    const int64_t n1 = (int64_t)(dholes * cm2 * .10 + uni(seed + B_HOLE, 0, 0)), n2 = (int64_t)(dholes * cm2 * .006 + uni(seed + B_HOLE, 0, 1));
    *through = n2;
    for (int64_t k = 0; k < n1; k++) {
        const uint64_t s = hash(seed + B_HOLE, k, 2);
        const double w = pow(uni(s, 0, 0), .7), a = fmin(12, .7 * exp(.75 * gau(s, 0, 1))), sh = exp(.4 * gau(s, 0, 2)), b = a / sh;   /* more of them outside */
        const int64_t i = (int64_t)(w * (double)(nu - 1)), j = (int64_t)(uni(s, 0, 3) * (double)(nv - 1)), ra = (int64_t)(3 * a * sh / st) + 1, rb = (int64_t)(3 * b / st) + 1;
        for (int64_t p = i - ra; p <= i + ra; p++) for (int64_t q = j - rb; q <= j + rb; q++) if (p >= 0 && q >= 0 && p < nu - 1 && q < nv - 1 && blob(s, (double)(p - i) * st, (double)(q - j) * st, a * sh, b) < 1 && !(G.q[p * nv + q] & SQ_MISSING)) G.q[p * nv + q] |= SQ_MISSING, c++;
    }
    if (n2) bins();
    for (int64_t k = 0; k < n2; k++) {   /* through several turns */
        const uint64_t s = hash(seed + B_HOLE, k, 3);
        const int64_t i = (int64_t)(pow(uni(s, 0, 0), .5) * (double)(nu - 1)), j = (int64_t)(uni(s, 0, 3) * (double)(nv - 1));
        const double r = fmin(6, .9 * exp(.7 * gau(s, 0, 1)));
        v3 o, n; quad_mid(i < nu - 1 && j < nv - 1 ? i * nv + j : 0, o), quad_nrm(i < nu - 1 && j < nv - 1 ? i * nv + j : 0, n);
        const double deep = .4 + 1.2 * uni(s, 0, 4);   /* across the sheets, of its width */
        const double lo[3] = {o[0] - 2.2 * r, o[1] - 2.2 * r, o[2] - 2.2 * r}, hi[3] = {o[0] + 2.2 * r, o[1] + 2.2 * r, o[2] + 2.2 * r};
        NEAR(lo, hi, 0, q) {
            v3 m, d; quad_mid(q, m), sub(m, o, d);
            const double h = dot(d, n), l = sqrt(fmax(0, dot(d, d) - h * h) + h * h / (deep * deep));
            if (l < 2.2 * r && l * exp(.25 * noise3(s, m, fmax(.8, r * .7)) + .1 * noise3(s + 1, m, .6)) < r && !(G.q[q] & SQ_MISSING)) G.q[q] |= SQ_MISSING, c++;
        }
    }
    return c;
}

static int64_t crumbs(void)   /* scraps under 4 mm2 that hang on nothing have fallen out */
{
    uint8_t *seen = calloc((size_t)np, 1); int64_t *st_ = malloc((size_t)np * 8), c = 0;
    if (!seen || !st_) die("no memory", "");
    const int64_t least = (int64_t)(4 / (st * st)) + 1;
    for (int64_t n = 0; n < np; n++) {
        if (!isquad(n) || seen[n] || G.q[n] & SQ_MISSING) continue;
        int64_t a = 0, b = 1; st_[0] = n, seen[n] = 1;
        while (a < b) {
            const int64_t q = st_[a++], to[4] = {q - nv, q + nv, q - 1, q + 1};
            for (int k = 0; k < 4; k++) if (to[k] >= 0 && to[k] < np && isquad(to[k]) && (k < 2 || to[k] / nv == q / nv) && !seen[to[k]] && !(G.q[to[k]] & SQ_MISSING)) seen[to[k]] = 1, st_[b++] = to[k];
        }
        if (b < least) for (a = 0; a < b; a++) G.q[st_[a]] |= SQ_MISSING, c++;
    }
    free(seen), free(st_);
    return c;
}

/* ---- room ---- */
static const double FAR = .9;
static float *room[2];       /* [np] mm of air towards the core and away, FAR: none met */
static uint32_t *hit[2];     /* the quad met; its lowest bit in side: met on its verso */
static uint8_t *side;
static void room_row(void *c, int64_t i)
{
    (void)c;
    for (int64_t j = 0; j < nv - 1; j++) {
        const int64_t n = i * nv + j;
        room[0][n] = room[1][n] = (float)FAR, side[n] = 0;
        if (G.q[n] & SQ_MISSING) continue;
        v3 m, k; quad_mid(n, m), quad_nrm(n, k);
        for (int s = 0; s < 2; s++) {
            const double L = FAR + .5; double best = 2;
            int64_t bq = -1;
            v3 d, lo, hi;
            for (int e = 0; e < 3; e++) d[e] = (s ? L : -L) * k[e], lo[e] = fmin(m[e], m[e] + d[e]), hi[e] = fmax(m[e], m[e] + d[e]);
            NEAR(lo, hi, qr, q) {
                if (llabs(q / nv - i) <= 2 && llabs(q % nv - j) <= 2) continue;
                v3 p[4], w, x; quad_mid(q, w), sub(w, m, w);
                const double along = dot(w, d) / (L * L); if (along < -qr / L || along > best + qr / L) continue;
                cross(w, d, x); if (dot(x, x) > qr * qr * L * L) continue;
                quad_pts(q, p);
                double h = seg_tri(m, d, p[0], p[1], p[2]); if (h < 0) h = seg_tri(m, d, p[0], p[2], p[3]);
                if (h >= 0 && (h < best || (h == best && q < bq))) best = h, bq = q;
            }
            if (bq < 0) continue;
            v3 o; quad_nrm(bq, o);
            const double air = best * L - (quad_t(n) + quad_t(bq)) / 2;
            hit[s][n] = (uint32_t)bq, room[s][n] = (float)fmin(FAR, air);
            if (dot(o, d) < 0) side[n] |= (uint8_t)(1 << s);
        }
    }
}
static int64_t fuse(void)
{
    int64_t c = 0;
    if (dfuse <= 0) return 0;
    const double thr = -.2 - 1.2 * log(dfuse) / log(4.);   /* the noise above which a touching place has fused */
    for (int64_t n = 0; n < np; n++) if (isquad(n) && !(G.q[n] & SQ_MISSING)) {
        if (room[1][n] > .012) continue;
        const double f = noise2(seed + B_FUSE, (double)(n / nv) * st / 7, (double)(n % nv) * st / 5) + (press0 > 0 ? 1.5 * fmin(1.5, G.press[n] / press0) : 0);
        if (f < thr) continue;
        G.q[n] |= SQ_FUSED_OUT, G.q[hit[1][n]] |= side[n] & 2 ? SQ_FUSED_OUT : SQ_FUSED_IN, c++;
    }
    return c;
}

/* ---- parting layers ---- */
static void filter(float *a, int64_t r, int mean)   /* least or mean over +- r points both ways */
{
    float *b = malloc((size_t)np * 4);
    if (!b) die("no memory", "");
    for (int way = 0; way < 2; way++) {
        for (int64_t i = 0; i < nu; i++) for (int64_t j = 0; j < nv; j++) {
            double s = mean ? 0 : 1e9;
            const int64_t at = way ? j : i, m = way ? nv : nu, k = way ? 1 : nv, n = i * nv + j;
            for (int64_t d = -r; d <= r; d++) { int64_t q = at + d; q = q < 0 ? 0 : q >= m ? m - 1 : q; const double v = a[n + (q - at) * k]; s = mean ? s + v : v < s ? v : s; }
            b[n] = (float)(mean ? s / (double)(2 * r + 1) : s);
        }
        memcpy(a, b, (size_t)np * 4);
    }
    free(b);
}
static float *x0;
static uint8_t *cross_;
static void cross_row(void *c, int64_t i)
{
    (void)c;
    for (int64_t j = 0; j < nv - 1; j++) {
        const int64_t n = i * nv + j;
        cross_[n] = 0;
        if (G.q[n] & SQ_MISSING) continue;
        int moved = 0;
        for (int k = 0; k < 4; k++) { const int64_t a = n + (k == 1 || k == 2 ? nv : 0) + (k > 1); moved |= memcmp(G.x + 3 * a, x0 + 3 * a, 12) != 0; }
        if (!moved) continue;
        v3 p[4], o[4], m, w; quad_pts(n, p), quad_mid(n, m);
        NEAR(m, m, 2 * qr, q) {
            if (llabs(q / nv - i) <= 1 && llabs(q % nv - j) <= 1) continue;
            quad_mid(q, w), sub(w, m, w); if (dot(w, w) > 4 * qr * qr) continue;
            quad_pts(q, o); if (quads_cross(p, o)) { cross_[n] = 1; break; }
        }
    }
}
static int64_t part_layers(int64_t *undone)
{
    *undone = 0;
    if (dply <= 0) return 0;
    float *a[2];
    for (int s = 0; s < 2; s++) {
        a[s] = malloc((size_t)np * 4); if (!a[s]) die("no memory", "");
        for (int64_t n = 0; n < np; n++) {
            const int64_t i = n / nv, j = n % nv; double r = FAR;
            for (int k = 0; k < 4; k++) { const int64_t p = i - (k & 1), q = j - (k >> 1); if (p < 0 || q < 0 || p >= nu - 1 || q >= nv - 1) continue; const int64_t m = p * nv + q; r = fmin(r, G.q[m] & (SQ_FUSED_IN | SQ_FUSED_OUT) ? 0 : room[s][m]); }
            a[s][n] = (float)fmin(.44 * fmax(0, r - .006), .035 * G.t[n] / fmax(1e-6, fabs(strain[n])));   /* round a sharp bend a face may not move far: it would stretch */
        }
        const int64_t w = st < .5 ? 3 : 1;
        filter(a[s], w, 0), filter(a[s], w, 1);   /* the mean of the least is never more than the value itself, and has no steps */
    }
    x0 = malloc((size_t)np * 12); if (!x0) die("no memory", "");
    memcpy(x0, G.x, (size_t)np * 12);
    for (int64_t n = 0; n < np; n++) {
        const int64_t i = n / nv, j = n % nv;
        const double u = (double)i * st, v = (double)j * st, end = fmin(v, (double)(nv - 1 - j) * st), out = G.T[(nu - 1) * nv + j] - G.T[n];
        const double f = noise2(seed + B_PLY, u / 10, v / 6) + .35 * noise2(seed + B_PLY + 1, u / 3, v / 2.5) + .7 * exp(-end / 6) + .5 * exp(-out / 2), want = dply * fmin(1.5, fmax(0, f - 1.2)), al = a[0][n] + a[1][n];
        const double p = fmin(want, al);
        if (p < .004) continue;
        double sh = 0;   /* towards verso */
        if (p / 2 > a[1][n]) sh = a[1][n] - p / 2;
        if (p / 2 > a[0][n]) sh = p / 2 - a[0][n];
        v3 k = {0}, m;
        for (int c = 0; c < 4; c++) { const int64_t g = i - (c & 1), h = j - (c >> 1); if (g < 0 || h < 0 || g >= nu - 1 || h >= nv - 1) continue; const int64_t q = g * nv + h; v3 y[4], e, b; for (int z = 0; z < 4; z++) for (int d = 0; d < 3; d++) y[z][d] = x0[3 * (q + (z == 1 || z == 2 ? nv : 0) + (z > 1)) + d]; sub(y[2], y[0], e), sub(y[3], y[1], b), cross(e, b, m); for (int d = 0; d < 3; d++) k[d] -= G.h.hand * m[d]; }
        const double l = sqrt(dot(k, k)); if (!(l > 0)) continue;
        G.ply[n] = (float)p;
        for (int d = 0; d < 3; d++) G.x[3 * n + d] = (float)(x0[3 * n + d] + sh * k[d] / l);
    }
    free(a[0]), free(a[1]);
    cross_ = malloc((size_t)np); if (!cross_) die("no memory", "");
    for (int it = 0; it < 60; it++) {   /* what would cross goes back, with what is round it; at the worst all of it does */
        bins(), par(nu - 1, cross_row, nullptr);
        int64_t c = 0;
        const int64_t w = it < 20 ? 3 : 3 + 2 * (it - 20);
        for (int64_t n = 0; n < np; n++) if (isquad(n) && cross_[n]) {
            c++;
            for (int64_t p = n / nv - w; p <= n / nv + 1 + w; p++) for (int64_t q = n % nv - w; q <= n % nv + 1 + w; q++) if (p >= 0 && q >= 0 && p < nu && q < nv) { const int64_t m = p * nv + q; memcpy(G.x + 3 * m, x0 + 3 * m, 12), G.ply[m] = 0; }
        }
        *undone += c;
        if (!c) break;
        if (it == 59) memcpy(G.x, x0, (size_t)np * 12), memset(G.ply, 0, (size_t)np * 4);
    }
    free(cross_), free(x0);
    int64_t c = 0;
    for (int64_t n = 0; n < np; n++) c += G.ply[n] > 0;
    return c;
}

/* ---- pieces ---- */
typedef struct { int64_t n; int64_t *q; v3 *x; int64_t i0, j0, ni, nj; double t, r; v3 o; } piece;   /* its quads; its points as a block [ni nj], where they are now */
typedef struct { v3 o; double r; int64_t n, *q; } placed;
static placed *done;
static int64_t ndone;
static int cut_out(piece *P, int64_t i, int64_t j, double a, double b, uint64_t s)   /* 1: nothing there that could come loose */
{
    const int64_t ra = (int64_t)(1.6 * a / st) + 2, rb = (int64_t)(1.6 * b / st) + 2;
    *P = (piece){.i0 = i - ra, .j0 = j - rb, .ni = 2 * ra + 2, .nj = 2 * rb + 2};
    if (P->i0 < 1 || P->j0 < 1 || P->i0 + P->ni > nu - 1 || P->j0 + P->nj > nv - 1) return 1;
    P->q = malloc((size_t)(P->ni * P->nj) * 8), P->x = malloc((size_t)(P->ni * P->nj) * sizeof(v3));
    if (!P->q || !P->x) die("no memory", "");
    for (int64_t p = 0; p < P->ni - 1; p++) for (int64_t q = 0; q < P->nj - 1; q++) {
        const int64_t n = (P->i0 + p) * nv + P->j0 + q;
        const double f = blob(s, (double)(p - ra) * st, (double)(q - rb) * st, a, b);
        if (p == 0 || q == 0 || p == P->ni - 2 || q == P->nj - 2 || f >= 1) continue;
        if (G.q[n] & (SQ_FLAKE | SQ_FUSED_IN | SQ_FUSED_OUT) || G.ply[n] > 0) goto no;   /* held fast */
        if (!(G.q[n] & SQ_MISSING)) P->q[P->n++] = n;
    }
    if (P->n < 6) goto no;
    v3 c = {0};
    for (int64_t k = 0; k < P->n; k++) { v3 m; quad_mid(P->q[k], m); for (int d = 0; d < 3; d++) c[d] += m[d] / (double)P->n; P->t = fmax(P->t, quad_t(P->q[k])); }
    memcpy(P->o, c, sizeof c);
    for (int64_t k = 0; k < P->n; k++) { v3 p[4], e; quad_pts(P->q[k], p); for (int w = 0; w < 4; w++) sub(p[w], c, e), P->r = fmax(P->r, sqrt(dot(e, e))); }
    return 0;
no: free(P->q), free(P->x), P->q = nullptr, P->x = nullptr;
    return 1;
}
static int mine(const piece *P, int64_t q)   /* the piece itself or a quad that hangs on it */
{
    const int64_t i = q / nv, j = q % nv;
    if (i < P->i0 - 1 || j < P->j0 - 1 || i > P->i0 + P->ni || j > P->j0 + P->nj) return 0;
    for (int64_t k = 0; k < P->n; k++) if (llabs(P->q[k] / nv - i) <= 1 && llabs(P->q[k] % nv - j) <= 1) return 1;
    return 0;
}
static void turned(const piece *P, const double R[3][3], const double *to, const int64_t q, v3 p[4])
{
    v3 o[4], e; quad_pts(q, o);
    for (int k = 0; k < 4; k++) { sub(o[k], P->o, e); for (int d = 0; d < 3; d++) p[k][d] = (double)(float)(to[d] + R[d][0] * e[0] + R[d][1] * e[1] + R[d][2] * e[2]); }
}
static int hits(v3 p[4], double t, int64_t q, double add)   /* 1: the two cross, or a corner of one is nearer to the other than their half thicknesses */
{
    v3 o[4]; quad_pts(q, o);
    const double g = (t + quad_t(q)) / 2 + add, g2 = g * g;
    for (int d = 0; d < 3; d++) {
        const double a = fmin(fmin(p[0][d], p[1][d]), fmin(p[2][d], p[3][d])), b = fmax(fmax(p[0][d], p[1][d]), fmax(p[2][d], p[3][d])), e = fmin(fmin(o[0][d], o[1][d]), fmin(o[2][d], o[3][d])), f = fmax(fmax(o[0][d], o[1][d]), fmax(o[2][d], o[3][d]));
        if (a > f + g || e > b + g) return 0;
    }
    for (int k = 0; k < 4; k++) if (pt_tri2(p[k], o[0], o[1], o[2]) < g2 || pt_tri2(p[k], o[0], o[2], o[3]) < g2 || pt_tri2(o[k], p[0], p[1], p[2]) < g2 || pt_tri2(o[k], p[0], p[2], p[3]) < g2) return 1;
    return quads_cross(p, o);
}
static int fits(const piece *P, const double R[3][3], const double *to, double add)
{
    for (int64_t k = 0; k < P->n; k++) {
        v3 p[4], lo, hi; turned(P, R, to, P->q[k], p);
        const double t = quad_t(P->q[k]);
        for (int d = 0; d < 3; d++) lo[d] = fmin(fmin(p[0][d], p[1][d]), fmin(p[2][d], p[3][d])), hi[d] = fmax(fmax(p[0][d], p[1][d]), fmax(p[2][d], p[3][d]));
        NEAR(lo, hi, qr + .5, q) { if (G.q[q] & (SQ_MISSING | SQ_FLAKE)) continue; if (hits(p, t, q, add) && !mine(P, q)) return 0; }
    }
    for (int64_t f = 0; f < ndone; f++) {   /* pieces that have moved are no longer where the bins say */
        v3 e; sub(done[f].o, to, e); const double r = done[f].r + P->r + .6;
        if (dot(e, e) > r * r) continue;
        for (int64_t k = 0; k < P->n; k++) { v3 p[4]; turned(P, R, to, P->q[k], p); const double t = quad_t(P->q[k]); for (int64_t m = 0; m < done[f].n; m++) if (hits(p, t, done[f].q[m], add)) return 0; }
    }
    return 1;
}
static void put(piece *P, const double R[3][3], const double *to, int flake)
{
    /* the quads round it hang on both: missing. Then its points move, each once */
    for (int64_t k = 0; k < P->n; k++) G.q[P->q[k]] |= 128;
    for (int64_t k = 0; k < P->n; k++) for (int64_t a = -nv; a <= nv; a += nv) for (int64_t b = -1; b < 2; b++) if (!(G.q[P->q[k] + a + b] & 128)) G.q[P->q[k] + a + b] |= SQ_MISSING;
    uint8_t *seen = calloc((size_t)(P->ni * P->nj), 1); if (!seen) die("no memory", "");
    for (int64_t k = 0; k < P->n; k++) { v3 p[4]; turned(P, R, to, P->q[k], p); for (int c = 0; c < 4; c++) { const int64_t i = P->q[k] / nv + (c == 1 || c == 2) - P->i0, j = P->q[k] % nv + (c > 1) - P->j0; memcpy(P->x[i * P->nj + j], p[c], sizeof(v3)), seen[i * P->nj + j] = 1; } }
    for (int64_t i = 0; i < P->ni; i++) for (int64_t j = 0; j < P->nj; j++) if (seen[i * P->nj + j]) for (int d = 0; d < 3; d++) G.x[3 * ((P->i0 + i) * nv + P->j0 + j) + d] = (float)P->x[i * P->nj + j][d];
    for (int64_t k = 0; k < P->n; k++) G.q[P->q[k]] = (uint8_t)((G.q[P->q[k]] & 127) | (flake ? SQ_FLAKE : 0));
    free(seen);
    done = realloc(done, (size_t)(ndone + 1) * sizeof *done); if (!done) die("no memory", "");
    done[ndone++] = (placed){.o = {to[0], to[1], to[2]}, .r = P->r, .n = P->n, .q = P->q};
    P->q = nullptr;
}
static void spin(const double *axis, double a, double R[3][3])   /* turn by a round an axis of length 1 */
{
    const double c = cos(a), s = sin(a), x = axis[0], y = axis[1], z = axis[2];
    const double M[3][3] = {{c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s}, {y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s}, {z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)}};
    memcpy(R, M, sizeof M);
}
static void any_way(uint64_t s, double *r) { r[0] = 2 * uni(s, 0, 0) - 1; const double f = TAU * uni(s, 0, 1), l = sqrt(1 - r[0] * r[0]); r[1] = l * cos(f), r[2] = l * sin(f); }

static int64_t shifted(int64_t want)
{
    int64_t c = 0;
    for (int64_t k = 0; k < 12 * want && c < want; k++) {
        const uint64_t s = hash(seed + B_SHIFT, k, 0);
        piece P;
        if (cut_out(&P, (int64_t)(uni(s, 1, 0) * (double)(nu - 1)), (int64_t)(uni(s, 1, 1) * (double)(nv - 1)), 1 + 4 * uni(s, 1, 2), 1 + 4 * uni(s, 1, 3), s)) continue;
        const int64_t mid = P.q[P.n / 2];
        v3 n, ax, to; quad_nrm(mid, n), any_way(s, ax);
        double in = -FAR, out = FAR;   /* what air there is round it */
        for (int64_t m = 0; m < P.n; m++) in = fmax(in, -(double)room[0][P.q[m]]), out = fmin(out, room[1][P.q[m]]);
        double how = 1, ang = .12 * gau(s, 2, 0);
        const double along = in + (out - in) * uni(s, 2, 1);
        for (int it = 0; it < 6; it++, how *= .6) {
            double R[3][3]; v3 e; spin(ax, ang * how, R);
            const double g = dot(ax, n);
            for (int d = 0; d < 3; d++) e[d] = ax[d] - g * n[d], to[d] = P.o[d] + how * (along * n[d] + .8 * st * e[d]);
            if (fits(&P, R, to, .002)) { put(&P, R, to, 0), c++; break; }
        }
        free(P.q), free(P.x);
    }
    return c;
}
static int64_t flakes(int64_t want)
{
    if (want <= 0) return 0;
    /* how far every cell of a grid is from the nearest cell with papyrus, in thirds of a cell (3-4-5) */
    const double pad = 4;
    int64_t n[3]; double lo[3];
    for (int d = 0; d < 3; d++) { const double p = d ? pad : 0; lo[d] = clo[d] - p, n[d] = (int64_t)ceil((G.h.hi[d] - clo[d] + 2 * p) / cs) + 1; }
    const int64_t sy = n[2], sz = n[1] * n[2], N = n[0] * sz;
    uint16_t *D = malloc((size_t)N * 2); if (!D) die("no memory", "");
    for (int64_t i = 0; i < N; i++) D[i] = 9999;
    for (int64_t q = 0; q < np; q++) if (isquad(q) && !(G.q[q] & SQ_MISSING)) { v3 m; quad_mid(q, m); D[(int64_t)((m[0] - lo[0]) / cs) * sz + (int64_t)((m[1] - lo[1]) / cs) * sy + (int64_t)((m[2] - lo[2]) / cs)] = 0; }
    for (int way = 1; way >= -1; way -= 2) for (int64_t w = 0; w < N; w++) {
        const int64_t i = way > 0 ? w : N - 1 - w, z = i / sz, y = i / sy % n[1], x = i % sy;
        if (!D[i]) continue;
        for (int a = -1; a < 1; a++) for (int b = -1; b < 2; b++) for (int c = -1; c < 2; c++) {
            if (a == 0 && (b > 0 || (b == 0 && c >= 0))) continue;
            const int64_t Z = z + a * way, Y = y + b * way, X = x + c * way;
            if (Z < 0 || Y < 0 || X < 0 || Z >= n[0] || Y >= n[1] || X >= n[2]) continue;
            const int v = D[Z * sz + Y * sy + X] + 2 + abs(a) + abs(b) + abs(c);
            if (v < D[i]) D[i] = (uint16_t)v;
        }
    }
    int64_t c = 0;
    for (int64_t k = 0; k < 60 * want && c < want; k++) {
        const uint64_t s = hash(seed + B_FLAKE, k, 0);
        piece P;
        const double a = fmin(9, 1.6 * exp(.6 * gau(s, 1, 2)));
        if (cut_out(&P, (int64_t)(pow(uni(s, 1, 0), .6) * (double)(nu - 1)), (int64_t)(uni(s, 1, 1) * (double)(nv - 1)), fmax(4 * st, a), fmax(4 * st, a * exp(.4 * gau(s, 1, 3))), s)) continue;
        v3 pn; quad_nrm(P.q[P.n / 2], pn);
        int ok = 0;
        const int inside = uni(s, 2, 0) < .75;
        for (int it = 0; it < 400 && !ok; it++) {
            const uint64_t h = hash(s, it, 5);
            const int64_t z = 1 + (int64_t)(uni(h, 0, 0) * (double)(n[0] - 2)), y = 1 + (int64_t)(uni(h, 0, 1) * (double)(n[1] - 2)), x = 1 + (int64_t)(uni(h, 0, 2) * (double)(n[2] - 2)), i = z * sz + y * sy + x;
            if (D[i] < 4 || D[i] * cs / 3 > 3.5) continue;
            int walls = 0;   /* papyrus on all four sides at this height: inside the scroll */
            for (int64_t e = y; e >= 0; e--) if (!D[z * sz + e * sy + x]) { walls++; break; }
            for (int64_t e = y; e < n[1]; e++) if (!D[z * sz + e * sy + x]) { walls++; break; }
            for (int64_t e = x; e >= 0; e--) if (!D[z * sz + y * sy + e]) { walls++; break; }
            for (int64_t e = x; e < n[2]; e++) if (!D[z * sz + y * sy + e]) { walls++; break; }
            if ((walls == 4) != inside) continue;
            v3 g = {(double)D[i + sz] - D[i - sz], (double)D[i + sy] - D[i - sy], (double)D[i + 1] - D[i - 1]}, to = {lo[0] + ((double)z + uni(h, 1, 0)) * cs, lo[1] + ((double)y + uni(h, 1, 1)) * cs, lo[2] + ((double)x + uni(h, 1, 2)) * cs}, ax;
            const double gl = sqrt(dot(g, g));
            double R[3][3];
            any_way(h, ax);
            if (gl > 0 && uni(h, 2, 0) < .75) {   /* lying along the nearest sheet, tilted a little */
                v3 nn; for (int d = 0; d < 3; d++) nn[d] = g[d] / gl + .35 * ax[d];
                const double nl = sqrt(dot(nn, nn)), sg = dot(nn, pn) < 0 ? -1 : 1; for (int d = 0; d < 3; d++) nn[d] *= sg / nl;
                cross(pn, nn, ax); const double al = sqrt(dot(ax, ax));
                if (al > 1e-6) { for (int d = 0; d < 3; d++) ax[d] /= al; spin(ax, atan2(al, dot(pn, nn)), R); } else spin(pn, 0, R);
                double Q[3][3], M[3][3]; spin(nn, TAU * uni(h, 2, 1), Q);
                for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) M[p][q] = Q[p][0] * R[0][q] + Q[p][1] * R[1][q] + Q[p][2] * R[2][q];
                memcpy(R, M, sizeof M);
            } else spin(ax, TAU * uni(h, 2, 1), R);
            if (!fits(&P, R, to, .01)) continue;
            if (gl > 0) for (int m = 0; m < 60; m++) {   /* it comes to rest on what is nearest */
                v3 t2; for (int d = 0; d < 3; d++) t2[d] = to[d] - .06 * g[d] / gl;
                if (!fits(&P, R, t2, .01)) break;
                memcpy(to, t2, sizeof to);
            }
            put(&P, R, to, 1), ok = 1, c++;
        }
        free(P.q), free(P.x);
    }
    free(D);
    return c;
}

static int up(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
int main(int argc, char **argv)
{
    if (argc < 3 || argv[1][0] == '-' || argv[2][0] == '-') die("usage: breakup IN.scr OUT.scr --seed N [--damage D] [--cracks C] [--holes H] [--outer TURNS] [--ends MM] [--flakes N] [--shift N] [--ply MM] [--fuse F]", "");
    uint64_t s0 = 1;
    for (int i = 3; i < argc; i += 2) {
        const char *k = argv[i]; char *e;
        if (i + 1 >= argc) die("no value for ", k);
        if (!strcmp(k, "--seed")) { s0 = strtoull(argv[i + 1], &e, 10); if (*e) die("not a number: ", argv[i + 1]); continue; }
        const double v = strtod(argv[i + 1], &e);
        if (*e || !(v >= 0) || !isfinite(v)) die("not a number: ", argv[i + 1]);
        double *to = !strcmp(k, "--damage") ? &damage : !strcmp(k, "--cracks") ? &dcracks : !strcmp(k, "--holes") ? &dholes : !strcmp(k, "--outer") ? &douter : !strcmp(k, "--ends") ? &dends : !strcmp(k, "--flakes") ? &dflakes
            : !strcmp(k, "--shift") ? &dshift : !strcmp(k, "--ply") ? &dply : !strcmp(k, "--fuse") ? &dfuse : nullptr;
        if (!to) die("unknown: ", k);
        *to = v;
    }
    if (scr_load(argv[1], &G)) die("not a scroll: ", argv[1]);
    nu = G.h.nu, nv = G.h.nv, np = nu * nv, st = G.h.step, seed = mix(s0 + 0xb4ea) ^ mix(G.h.seed);
    if (np >= UINT32_MAX) die("too many points", "");
    if (damage < 0) damage = .4 + 1.2 * uni(seed, B_DIAL, 0);
    const double cm2 = (double)np * st * st / 100, turns = G.T[np - 1];
#define DRAW(f, n, lo, hi) if (f < 0) f = damage * ((lo) + ((hi) - (lo)) * uni(seed, B_DIAL + (n), 0))
    DRAW(dcracks, 1, .02, .5);   /* a cm2 of sheet */
    DRAW(dholes, 2, .1, 1.5);
    DRAW(douter, 3, 0, fmin(3, .06 * turns));
    DRAW(dends, 4, 0, 3);
    DRAW(dflakes, 5, .01 * cm2, .06 * cm2);
    DRAW(dshift, 6, .005 * cm2, .05 * cm2);
    DRAW(dply, 7, .02, .3);
    DRAW(dfuse, 8, .2, 2);
    strain = malloc((size_t)np * 4);
    for (int s = 0; s < 2; s++) room[s] = malloc((size_t)np * 4), hit[s] = malloc((size_t)np * 4);
    side = malloc((size_t)np);
    if (!strain || !room[0] || !room[1] || !hit[0] || !hit[1] || !side) die("no memory", "");
    /* pressure is relative: what the hardest pressed twentieth of the pressed places has borne is taken for what papyrus bears */
    int64_t m = 0;
    for (int64_t n = 0; n < np; n++) if (G.press[n] > 0) room[0][m++] = G.press[n];
    if (m > np / 100) qsort(room[0], (size_t)m, 4, up), press0 = room[0][m - 1 - m / 20];
    int64_t crushed = 0, cr = 0, og = 0, ho = 0, th = 0, fu = 0, pl = 0, un = 0, sh = 0, fl = 0, miss = 0, fk = 0;
    if (damage > 0 || dcracks + dholes + douter + dends + dflakes + dshift + dply + dfuse > 0) {
        par(nu, bend_row, nullptr);
        crushed = crush_marks(), cr = cracks(), og = outer_and_ends(), ho = holes(&th), ho += crumbs();
        bins(), par(nu - 1, room_row, nullptr);
        fu = fuse(), pl = part_layers(&un);
        bins();
        sh = shifted((int64_t)dshift), fl = flakes((int64_t)dflakes);
    }
    for (int64_t n = 0; n < np; n++) if (isquad(n)) miss += (G.q[n] & SQ_MISSING) != 0, fk += (G.q[n] & SQ_FLAKE) != 0;
    if (scr_save(argv[2], &G)) die("cannot write ", argv[2]);
    const double all = (double)((nu - 1) * (nv - 1));
    printf("damage %.3f\ncracks_per_cm2 %.3f\nholes %.3f\nouter %.2f\nends %.2f\nply %.3f\nfuse %.3f\n", damage, dcracks, dholes, douter, dends, dply, dfuse);
    printf("crushed_share %.5f\ncracks %lld\ncrack_mm_per_cm2 %.3f\nouter_ends_lost %.5f\nholes_lost %.5f\nholes_through %lld\nfused_share %.5f\nparted_share %.5f\nparting_undone %lld\nshifted %lld of %lld\nflakes %lld of %lld\nflake_share %.5f\nmissing_share %.5f\n",
        (double)crushed / all, (long long)cr, crack_mm / cm2, (double)og / all, (double)ho / all, (long long)th, (double)fu / all, (double)pl / (double)np, (long long)un, (long long)sh, (long long)dshift, (long long)fl, (long long)dflakes, (double)fk / all, (double)miss / all);
    return 0;
}
