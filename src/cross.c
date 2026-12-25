/* cross IN.scr [--close F] [--list N] [--brute] [--threads N]
   Does the sheet pass through itself? Every pair of triangles is tested with exact arithmetic on the stored numbers: touching counts as crossing. Triangles that share a corner or an edge are tested for
   meeting anywhere else. Prints the number of crossing pairs of triangles and the first N of them; exit 1 if there are any, 2 on a bad file.
   Also prints how near the sheet comes to itself, as distance / the two half thicknesses there; with --close F, nearer than F is an error too (exit 1).
   Shares no code with crush: that one works in f32 on bounds, this one on the signs of determinants. */
#include "scroll.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>

/* ---- signs of determinants, exact ---- */
typedef struct { int n; double e[400]; } expn;   /* a sum of doubles that do not overlap, smallest first (Shewchuk 1997) */
static void grow(expn *a, double b)
{
    int m = 0;
    double q = b;
    for (int i = 0; i < a->n; i++) {
        const double e = a->e[i], s = q + e, bb = s - q, err = (q - (s - bb)) + (e - bb);
        q = s;
        if (err != 0) a->e[m++] = err;
    }
    if (q != 0 || m == 0) a->e[m++] = q;
    a->n = m;
}
static void addprod3(expn *a, double x, double y, double z, double sign)   /* + sign x y z, exact */
{
    const double p = x * y, pe = fma(x, y, -p), h = p * z, he = fma(p, z, -h), l = pe * z, le = fma(pe, z, -l);
    grow(a, sign * le), grow(a, sign * l), grow(a, sign * he), grow(a, sign * h);
}
static int esign(const expn *a) { const double t = a->n ? a->e[a->n - 1] : 0; return (t > 0) - (t < 0); }
static void diff2(double a, double b, double d[2])   /* a - b = d[0] + d[1], exact */
{
    const double s = a - b, bb = a - s;
    d[0] = s, d[1] = (a - (s + bb)) + (bb - b);
}
static _Atomic long g_exact;
/* > 0 if d is on the one side of the plane a b c, < 0 on the other, 0: on it */
static int orient3(const double *a, const double *b, const double *c, const double *d)
{
    const double ax = a[0] - d[0], ay = a[1] - d[1], az = a[2] - d[2], bx = b[0] - d[0], by = b[1] - d[1], bz = b[2] - d[2], cx = c[0] - d[0], cy = c[1] - d[1], cz = c[2] - d[2];
    const double m1 = by * cz, m2 = bz * cy, m3 = bz * cx, m4 = bx * cz, m5 = bx * cy, m6 = by * cx;
    const double det = ax * (m1 - m2) + ay * (m3 - m4) + az * (m5 - m6);
    const double per = fabs(ax) * (fabs(m1) + fabs(m2)) + fabs(ay) * (fabs(m3) + fabs(m4)) + fabs(az) * (fabs(m5) + fabs(m6));
    if (fabs(det) > 1e-15 * per) return det > 0 ? 1 : -1;   /* Shewchuk's bound is 7.8e-16 per */
    atomic_fetch_add_explicit(&g_exact, 1, memory_order_relaxed);
    double A[3][2], B[3][2], C[3][2];
    for (int k = 0; k < 3; k++) diff2(a[k], d[k], A[k]), diff2(b[k], d[k], B[k]), diff2(c[k], d[k], C[k]);
    static const int P[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 2, 0}, {1, 0, 2}, {2, 0, 1}, {2, 1, 0}};
    expn s = {0};
    for (int p = 0; p < 6; p++)
        for (int q = 0; q < 8; q++) {
            const double x = A[P[p][0]][q & 1], y = B[P[p][1]][q >> 1 & 1], z = C[P[p][2]][q >> 2];
            if (x != 0 && y != 0 && z != 0) addprod3(&s, x, y, z, p & 1 ? -1 : 1);
        }
    return esign(&s);
}
static int orient2(const double *a, const double *b, const double *c, int u, int v)   /* the same in a plane of two axes */
{
    double A[2][2], B[2][2];
    diff2(a[u], c[u], A[0]), diff2(a[v], c[v], A[1]), diff2(b[u], c[u], B[0]), diff2(b[v], c[v], B[1]);
    const double l = A[0][0] * B[1][0], r = A[1][0] * B[0][0], det = l - r;
    if (fabs(det) > 1e-15 * (fabs(l) + fabs(r))) return det > 0 ? 1 : -1;
    expn s = {0};
    for (int q = 0; q < 4; q++) {
        addprod3(&s, A[0][q & 1], B[1][q >> 1], 1, 1);
        addprod3(&s, A[1][q & 1], B[0][q >> 1], 1, -1);
    }
    return esign(&s);
}

/* ---- segment and triangle, closed ---- */
typedef struct { const double *p[3]; int64_t id[3]; double th[3]; } tri;   /* th: thickness at the corners */
static int flat_axis(const tri *t)   /* an axis along which the triangle is not seen edge on; -1: it has no area */
{
    for (int k = 0; k < 3; k++) if (orient2(t->p[0], t->p[1], t->p[2], (k + 1) % 3, (k + 2) % 3)) return k;
    return -1;
}
static int on_seg2(const double *a, const double *b, const double *p, int u, int v)   /* p on the line a b: also between them? */
{
    return fmin(a[u], b[u]) <= p[u] && p[u] <= fmax(a[u], b[u]) && fmin(a[v], b[v]) <= p[v] && p[v] <= fmax(a[v], b[v]);
}
static int seg_seg2(const double *a, const double *b, const double *c, const double *d, int u, int v)
{
    const int s1 = orient2(a, b, c, u, v), s2 = orient2(a, b, d, u, v), s3 = orient2(c, d, a, u, v), s4 = orient2(c, d, b, u, v);
    if (s1 * s2 < 0 && s3 * s4 < 0) return 1;
    return (!s1 && on_seg2(a, b, c, u, v)) || (!s2 && on_seg2(a, b, d, u, v)) || (!s3 && on_seg2(c, d, a, u, v)) || (!s4 && on_seg2(c, d, b, u, v));
}
static int in_tri2(const tri *t, const double *p, int u, int v)
{
    const int a = orient2(t->p[0], t->p[1], p, u, v), b = orient2(t->p[1], t->p[2], p, u, v), c = orient2(t->p[2], t->p[0], p, u, v);
    return (a >= 0 && b >= 0 && c >= 0) || (a <= 0 && b <= 0 && c <= 0);
}
static int seg_tri(const double *p, const double *q, const tri *t)
{
    const int s0 = orient3(t->p[0], t->p[1], t->p[2], p), s1 = orient3(t->p[0], t->p[1], t->p[2], q);
    if (s0 * s1 > 0) return 0;
    if (s0 || s1) {
        const int a = orient3(p, q, t->p[0], t->p[1]), b = orient3(p, q, t->p[1], t->p[2]), c = orient3(p, q, t->p[2], t->p[0]);
        return (a >= 0 && b >= 0 && c >= 0) || (a <= 0 && b <= 0 && c <= 0);
    }
    const int k = flat_axis(t), u = (k + 1) % 3, v = (k + 2) % 3;
    return in_tri2(t, p, u, v) || in_tri2(t, q, u, v) || seg_seg2(p, q, t->p[0], t->p[1], u, v) || seg_seg2(p, q, t->p[1], t->p[2], u, v) || seg_seg2(p, q, t->p[2], t->p[0], u, v);
}
static int tri_tri(const tri *a, const tri *b)   /* do they meet anywhere but in shared corners? Neither is without area */
{
    int sa[3], sb[3], n = 0;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) if (a->id[i] == b->id[j]) sa[n] = i, sb[n] = j, n++;
    if (n == 0) {
        for (int i = 0; i < 3; i++) if (seg_tri(a->p[i], a->p[(i + 1) % 3], b) || seg_tri(b->p[i], b->p[(i + 1) % 3], a)) return 1;
        return 0;
    }
    if (n == 1) return seg_tri(a->p[(sa[0] + 1) % 3], a->p[(sa[0] + 2) % 3], b) || seg_tri(b->p[(sb[0] + 1) % 3], b->p[(sb[0] + 2) % 3], a);   /* they would meet along a line from the shared corner, which ends on one of the opposite sides */
    if (n == 2) {   /* one edge shared: only folded flat onto each other */
        const double *p = a->p[sa[0]], *q = a->p[sa[1]], *x = a->p[3 - sa[0] - sa[1]], *y = b->p[3 - sb[0] - sb[1]];
        if (orient3(p, q, x, y)) return 0;
        const int k = flat_axis(a);
        return orient2(p, q, x, (k + 1) % 3, (k + 2) % 3) * orient2(p, q, y, (k + 1) % 3, (k + 2) % 3) > 0;
    }
    return 1;
}

/* ---- distances, f64, not exact ---- */
static double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static double clamp01(double x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
static double pt_tri2(const double *p, const tri *t, double *th)   /* squared; th: the triangle's thickness at the nearest place */
{
    double best = 1e300, e0[3], e1[3], d[3];
    for (int i = 0; i < 3; i++) {   /* sides */
        const double *a = t->p[i], *b = t->p[(i + 1) % 3];
        for (int k = 0; k < 3; k++) e0[k] = b[k] - a[k], d[k] = p[k] - a[k];
        const double s = clamp01(dot(d, e0) / fmax(dot(e0, e0), 1e-300));
        for (int k = 0; k < 3; k++) d[k] -= s * e0[k];
        if (dot(d, d) < best) best = dot(d, d), *th = (1 - s) * t->th[i] + s * t->th[(i + 1) % 3];
    }
    for (int k = 0; k < 3; k++) e0[k] = t->p[1][k] - t->p[0][k], e1[k] = t->p[2][k] - t->p[0][k], d[k] = p[k] - t->p[0][k];
    const double a = dot(e0, e0), b = dot(e0, e1), c = dot(e1, e1), x = dot(d, e0), y = dot(d, e1), det = a * c - b * b;
    if (det > 0) {
        const double u = (c * x - b * y) / det, v = (a * y - b * x) / det;
        if (u >= 0 && v >= 0 && u + v <= 1) {
            for (int k = 0; k < 3; k++) d[k] -= u * e0[k] + v * e1[k];
            if (dot(d, d) < best) best = dot(d, d), *th = (1 - u - v) * t->th[0] + u * t->th[1] + v * t->th[2];
        }
    }
    return best;
}
static double seg_seg_d2(const double *p1, const double *q1, const double *p2, const double *q2, double *s_, double *t_)   /* Ericson 5.1.9 */
{
    double d1[3], d2[3], r[3], s, t;
    for (int k = 0; k < 3; k++) d1[k] = q1[k] - p1[k], d2[k] = q2[k] - p2[k], r[k] = p1[k] - p2[k];
    const double a = fmax(dot(d1, d1), 1e-300), e = fmax(dot(d2, d2), 1e-300), f = dot(d2, r), c = dot(d1, r), b = dot(d1, d2), den = a * e - b * b;
    s = den > 1e-14 * a * e ? clamp01((b * f - c * e) / den) : 0;
    t = (b * s + f) / e;
    if (t < 0) t = 0, s = clamp01(-c / a);
    else if (t > 1) t = 1, s = clamp01((b - c) / a);
    for (int k = 0; k < 3; k++) r[k] += s * d1[k] - t * d2[k];
    *s_ = s, *t_ = t;
    return dot(r, r);
}
static double tri_dist(const tri *a, const tri *b, double *half)   /* half: the two half thicknesses at the nearest places */
{
    double m = 1e300;
    for (int i = 0; i < 3; i++) {
        double th = 0, d = pt_tri2(a->p[i], b, &th);
        if (d < m) m = d, *half = .5 * (a->th[i] + th);
        d = pt_tri2(b->p[i], a, &th);
        if (d < m) m = d, *half = .5 * (b->th[i] + th);
        for (int j = 0; j < 3; j++) {
            const int i1 = (i + 1) % 3, j1 = (j + 1) % 3;
            double s, t;
            d = seg_seg_d2(a->p[i], a->p[i1], b->p[j], b->p[j1], &s, &t);
            if (d < m) m = d, *half = .5 * ((1 - s) * a->th[i] + s * a->th[i1] + (1 - t) * b->th[j] + t * b->th[j1]);
        }
    }
    return sqrt(m);
}

/* ---- the search ---- */
enum { MAXLIST = 1000000, HIST = 40 };
static scr S;
static int64_t NQ, *cell_at, ncell, dim[3];
static uint32_t *order, *big;   /* quads by cell; those too large for a cell */
static int64_t nbig, nlisted;
static double cell, reach;      /* mm; how far apart two quads may be and still matter */
static int nlist = 10, brute, nthr = 6;
static struct { int64_t a, b; } list[MAXLIST];
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int64_t next_job;
typedef struct { int64_t cross, tested, flat, hist[HIST]; double min, minrel; int64_t mina, minb; } tally;

static int64_t quad(int64_t k) { return k / (S.h.nv - 1) * S.h.nv + k % (S.h.nv - 1); }   /* its first corner */
static void qbox(int64_t q, float lo[3], float hi[3])
{
    const float *c[4] = {S.x + 3 * q, S.x + 3 * (q + 1), S.x + 3 * (q + S.h.nv), S.x + 3 * (q + S.h.nv + 1)};
    for (int d = 0; d < 3; d++) {
        lo[d] = hi[d] = c[0][d];
        for (int i = 1; i < 4; i++) { if (c[i][d] < lo[d]) lo[d] = c[i][d]; if (c[i][d] > hi[d]) hi[d] = c[i][d]; }
    }
}
typedef struct { double x[4][3]; tri t[2]; int flat[2]; } qd;
static void qget(int64_t q, qd *o)
{
    const int64_t c[4] = {q, q + S.h.nv, q + S.h.nv + 1, q + 1};
    for (int i = 0; i < 4; i++) for (int d = 0; d < 3; d++) o->x[i][d] = S.x[3 * c[i] + d];
    o->t[0] = (tri){{o->x[0], o->x[1], o->x[2]}, {c[0], c[1], c[2]}, {S.t[c[0]], S.t[c[1]], S.t[c[2]]}};
    o->t[1] = (tri){{o->x[0], o->x[2], o->x[3]}, {c[0], c[2], c[3]}, {S.t[c[0]], S.t[c[2]], S.t[c[3]]}};
    for (int i = 0; i < 2; i++) o->flat[i] = flat_axis(&o->t[i]) < 0;
}
static void pair(int64_t p, int64_t q, const qd *a, const float *alo, const float *ahi, tally *r)
{
    float lo[3], hi[3];
    qbox(q, lo, hi);
    for (int d = 0; d < 3; d++) if (lo[d] > ahi[d] + reach || hi[d] < alo[d] - reach) return;
    int apart = 0;
    for (int d = 0; d < 3; d++) apart |= lo[d] > ahi[d] || hi[d] < alo[d];
    qd b;
    qget(q, &b);
    r->tested++;
    int hit = 0;
    if (!apart) for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
        if (a->flat[i] || b.flat[j] || !tri_tri(&a->t[i], &b.t[j])) continue;
        hit = 1, r->cross++;
        pthread_mutex_lock(&mu);
        if (nlisted < nlist) list[nlisted].a = p, list[nlisted].b = q, nlisted++;
        pthread_mutex_unlock(&mu);
    }
    /* nearness: only between places that are not neighbours along the sheet */
    const double ta = S.t[p], tb = S.t[q];
    double want = .5 * (ta + tb);
    const int64_t du = llabs(p / S.h.nv - q / S.h.nv), dv = llabs(p % S.h.nv - q % S.h.nv), g = du > dv ? du : dv;
    if ((double)(g - 1) * S.h.step < 2 * fmax(ta, tb) || want <= 0) return;
    double d = 1e300;
    if (hit) d = 0; else for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
        double half = 0;
        const double e = tri_dist(&a->t[i], &b.t[j], &half);
        if (e < d) d = e, want = half;
    }
    if (d < r->min) r->min = d;
    const double rel = want > 0 ? d / want : HIST;
    if (rel < r->minrel) r->minrel = rel, r->mina = p, r->minb = q;
    const int h = (int)(rel * 20);
    if (h < HIST) r->hist[h]++;
}
static int64_t cid(const float *x, int d)
{
    const int64_t c = (int64_t)((x[d] - S.h.lo[d]) / cell);
    return c < 0 ? 0 : c >= dim[d] ? dim[d] - 1 : c;
}
static int is_big(const float *lo, const float *hi) { for (int d = 0; d < 3; d++) if (hi[d] - lo[d] + reach > cell) return 1; return 0; }
static void self(int64_t p, const qd *a, tally *r)   /* a quad's own two triangles, and those without area */
{
    r->flat += a->flat[0] + a->flat[1];
    if (!a->flat[0] && !a->flat[1] && tri_tri(&a->t[0], &a->t[1])) { r->cross++; pthread_mutex_lock(&mu); if (nlisted < nlist) list[nlisted].a = list[nlisted].b = p, nlisted++; pthread_mutex_unlock(&mu); }
}
static void *work(void *arg)
{
    tally *r = arg;
    qd a;
    float lo[3], hi[3];
    if (brute) {
        for (int64_t k; (k = atomic_fetch_add(&next_job, 1)) < NQ;) {
            const int64_t p = quad(k);
            if (S.q[p] & SQ_MISSING) continue;
            qget(p, &a), qbox(p, lo, hi), self(p, &a, r);
            for (int64_t m = k + 1; m < NQ; m++) if (!(S.q[quad(m)] & SQ_MISSING)) pair(p, quad(m), &a, lo, hi, r);
        }
        return 0;
    }
    /* quads that fit a cell lie, by their lowest corner, in the cell or one next to it of whatever they can meet */
    const int64_t chunk = 256;
    for (int64_t j; (j = atomic_fetch_add(&next_job, chunk)) < ncell;)
        for (int64_t c = j; c < j + chunk && c < ncell; c++) {
            const int64_t cz = c / (dim[1] * dim[2]), cy = c / dim[2] % dim[1], cx = c % dim[2];
            for (int64_t i = cell_at[c]; i < cell_at[c + 1]; i++) {
                const int64_t p = order[i];
                qget(p, &a), qbox(p, lo, hi), self(p, &a, r);
                for (int64_t m = i + 1; m < cell_at[c + 1]; m++) pair(p, order[m], &a, lo, hi, r);
                for (int k = 14; k < 27; k++) {
                    const int64_t z = cz + k / 9 - 1, y = cy + k / 3 % 3 - 1, x = cx + k % 3 - 1;
                    if (z < 0 || y < 0 || x < 0 || z >= dim[0] || y >= dim[1] || x >= dim[2]) continue;
                    const int64_t o = (z * dim[1] + y) * dim[2] + x;
                    for (int64_t m = cell_at[o]; m < cell_at[o + 1]; m++) pair(p, order[m], &a, lo, hi, r);
                }
            }
        }
    return 0;
}
int main(int argc, char **argv)
{
    double close = 0;
    const char *in = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--close") && i + 1 < argc) close = atof(argv[++i]);
        else if (!strcmp(argv[i], "--list") && i + 1 < argc) nlist = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nthr = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--brute")) brute = 1;
        else if (argv[i][0] != '-' && !in) in = argv[i];
        else { in = 0; break; }
    }
    if (!in) { fprintf(stderr, "usage: cross IN.scr [--close F] [--list N] [--brute] [--threads N]\n"); return 2; }
    if (scr_load(in, &S)) { fprintf(stderr, "cross: cannot read %s\n", in); return 2; }
    if (nlist > MAXLIST) nlist = MAXLIST;
    if (nthr < 1) nthr = 1; else if (nthr > 64) nthr = 64;
    for (int64_t i = 0; i < 3 * scr_n(&S); i++) if (!isfinite(S.x[i])) { printf("cross: point %lld is not a number\n", (long long)(i / 3)); return 1; }
    if (scr_n(&S) >> 32) { fprintf(stderr, "cross: too many points\n"); return 2; }
    scr_box(&S);
    NQ = (S.h.nu - 1) * (S.h.nv - 1);
    float tmax = 0;
    for (int64_t i = 0; i < scr_n(&S); i++) if (S.t[i] > tmax) tmax = S.t[i];
    reach = tmax;
    if (!brute) {
        /* a cell holds all but the largest few quads */
        double sum = 0;
        for (int64_t k = 0; k < NQ; k++) { float lo[3], hi[3], m = 0; qbox(quad(k), lo, hi); for (int d = 0; d < 3; d++) m = fmaxf(m, hi[d] - lo[d]); sum += m; }
        cell = fmax(1.6 * sum / (double)NQ + reach, 1e-6);
        for (;; cell *= 1.26) {
            double n = 1;
            for (int d = 0; d < 3; d++) dim[d] = (int64_t)((S.h.hi[d] - S.h.lo[d]) / cell) + 1, n *= (double)dim[d];
            if (n < 5e8) break;
        }
        ncell = dim[0] * dim[1] * dim[2];
        cell_at = calloc((size_t)ncell + 2, 8), order = malloc((size_t)NQ * 4 + 4), big = malloc((size_t)NQ * 4 + 4);
        if (!cell_at || !order || !big) { fprintf(stderr, "cross: no memory\n"); return 2; }
        for (int pass = 0; pass < 2; pass++) {
            nbig = 0;
            for (int64_t k = 0; k < NQ; k++) {
                const int64_t q = quad(k);
                if (S.q[q] & SQ_MISSING) continue;
                float lo[3], hi[3];
                qbox(q, lo, hi);
                if (is_big(lo, hi)) { big[nbig++] = (uint32_t)q; continue; }
                const int64_t c = (cid(lo, 0) * dim[1] + cid(lo, 1)) * dim[2] + cid(lo, 2);
                if (!pass) cell_at[c + 2]++; else order[cell_at[c + 1]++] = (uint32_t)q;
            }
            if (!pass) for (int64_t c = 0; c < ncell; c++) cell_at[c + 2] += cell_at[c + 1];
        }
    }
    tally r[64], all = {.min = 1e300, .minrel = 1e300};
    pthread_t th[64];
    for (int i = 0; i < nthr; i++) { r[i] = (tally){.min = 1e300, .minrel = 1e300}; pthread_create(&th[i], 0, work, &r[i]); }
    for (int i = 0; i < nthr; i++) pthread_join(th[i], 0);
    for (int64_t b = 0; b < nbig; b++) {   /* the large ones, against every cell they reach and each other */
        qd a;
        float lo[3], hi[3], l2[3], h2[3];
        qget(big[b], &a), qbox(big[b], lo, hi), self(big[b], &a, &r[0]);
        for (int d = 0; d < 3; d++) l2[d] = lo[d] - (float)(reach + cell) * 1.0001f, h2[d] = hi[d] + (float)reach * 1.0001f;
        for (int64_t z = cid(l2, 0); z <= cid(h2, 0); z++) for (int64_t y = cid(l2, 1); y <= cid(h2, 1); y++) for (int64_t x = cid(l2, 2); x <= cid(h2, 2); x++) {
            const int64_t o = (z * dim[1] + y) * dim[2] + x;
            for (int64_t m = cell_at[o]; m < cell_at[o + 1]; m++) pair(big[b], order[m], &a, lo, hi, &r[0]);
        }
        for (int64_t m = b + 1; m < nbig; m++) pair(big[b], big[m], &a, lo, hi, &r[0]);
    }
    for (int i = 0; i < nthr; i++) {
        all.cross += r[i].cross, all.tested += r[i].tested, all.flat += r[i].flat;
        for (int h = 0; h < HIST; h++) all.hist[h] += r[i].hist[h];
        if (r[i].min < all.min) all.min = r[i].min;
        if (r[i].minrel < all.minrel) all.minrel = r[i].minrel, all.mina = r[i].mina, all.minb = r[i].minb;
    }
    const long long nv = S.h.nv;
    printf("%s: %lld x %lld points, %lld pairs of quads tested, %ld determinants needed exact arithmetic\n", in, (long long)S.h.nu, nv, (long long)all.tested, (long)g_exact);
    printf("crossings %lld\n", (long long)all.cross);
    for (int64_t i = 0; i < nlisted; i++) printf("  quad (%lld, %lld) with (%lld, %lld)\n", (long long)list[i].a / nv, (long long)list[i].a % nv, (long long)list[i].b / nv, (long long)list[i].b % nv);
    if (all.flat) printf("triangles without area %lld\n", (long long)all.flat);
    int64_t near = 0;
    if (all.min < 1e300) {
        printf("nearest %.5f mm; least part of the two half thicknesses %.3f, quads (%lld, %lld) and (%lld, %lld)\n", all.min, all.minrel, (long long)all.mina / nv, (long long)all.mina % nv, (long long)all.minb / nv, (long long)all.minb % nv);
        printf("pairs of quads by distance / half thicknesses, steps of .1:");
        for (int h = 0; h < HIST; h += 2) printf(" %lld", (long long)(all.hist[h] + all.hist[h + 1]));
        printf("\n");
        for (int h = 0; h < HIST && (h + .5) / 20 < close; h++) near += all.hist[h];
    }
    const int tooclose = close > 0 && all.minrel < close;
    if (tooclose) printf("closer than %.3f: about %lld pairs\n", close, (long long)near);
    return all.cross || all.flat || tooclose;
}
