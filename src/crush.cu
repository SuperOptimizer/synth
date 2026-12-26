/* crush IN.scr OUT.scr --seed N [--loads LIST] [--levels L] [--ckpt FILE --every N] [--resume FILE] ...    (usage below)
   Presses a rolled scroll. The whole sheet is one thin shell; it is moved in small steps to places where the forces balance, and no step lets it pass through itself.

   Solver: block descent as in vertex block descent (Chen et al. 2024), but a block is a piece of a grid line, 64 points: it goes to its own least energy while the others stand; pieces that do not feel each other move
   at once (k_line). Contact is worked out once a round and split between the points so that all may move together without overshooting.
   No crossings: Offset Geometric Contact (Chen, Hsu, Liu, Macklin, Yang, Yuksel, SIGGRAPH 2025, section 3.7). After each search for neighbours every point gets a bound: GAMMA x the least distance from anything
   it is a corner of (point, edges, triangles) to anything it is not. As long as no point leaves its bound, two parts d apart move less than d together and cannot meet. No continuous collision test is needed.
   Loads move the scroll faster than the bounds would let them by a smooth map of space applied to all points at once (k_warp). A smooth map cannot make sheets cross, its bending inside one triangle might: that part
   is measured at every point and kept to a third of the bound.
   Forces: springs along the fibres (nearly no stretch) and across the diagonals (shear), bending by second differences with a rest curvature that follows where the bend is too sharp, contact on the nearest piece of sheet
   on either side (each point against triangles, each edge against edges), friction, plates. Thickness gives under pressure and stays given.
   Refinement puts new points on the middles of the old edges: the same surface, cut finer along the same diagonals, so it cannot make crossings.
   Forces on a point are summed as whole numbers, so that the order does not matter: the same seed gives the same bytes on the same machine.
   Units: mm; force: contact stiffness of one point at .3 mm = 1 per mm. */
#include <cuda_runtime.h>
#include <math.h>
#include <time.h>
#include "scroll.h"

#define HD __host__ __device__ static __forceinline__
#define CK(e) do { cudaError_t e_ = (e); if (e_ != cudaSuccess) { fprintf(stderr, "crush: %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static const unsigned NONE = 0xffffffffu;
static const float GAMMA = .42f;
static const float FIX = 4294967296.f;   /* sums of forces: whole numbers of 2^-32 */
enum { HAS_U = 1, HAS_V = 2, HAS_Q = 4 };  /* fl: the edge to (i+1, j), to (i, j+1), the quad (and its diagonal) */
enum { NT = 512, NPL = 2 };

/* ---- small vectors ---- */
typedef struct __attribute__((aligned(8))) { float x, y, z; } v3;   /* aligned: mcc passes the first two by one 8-byte load, on which a GPU faults at an odd multiple of 4 */
HD v3 V(float x, float y, float z) { v3 r = {x, y, z}; return r; }
HD v3 add(v3 a, v3 b) { return V(a.x + b.x, a.y + b.y, a.z + b.z); }
HD v3 sub(v3 a, v3 b) { return V(a.x - b.x, a.y - b.y, a.z - b.z); }
HD v3 mul(v3 a, float s) { return V(a.x * s, a.y * s, a.z * s); }
HD v3 mad(v3 a, v3 b, float s) { return V(a.x + b.x * s, a.y + b.y * s, a.z + b.z * s); }
HD float dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD v3 cross(v3 a, v3 b) { return V(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
HD float len(v3 a) { return sqrtf(dot(a, a)); }
HD v3 unit(v3 a) { const float l = len(a); return l > 1e-20f ? mul(a, 1 / l) : V(0, 0, 0); }
HD v3 ld(const float *x, int i) { return V(x[3 * i], x[3 * i + 1], x[3 * i + 2]); }
HD void st(float *x, int i, v3 a) { x[3 * i] = a.x, x[3 * i + 1] = a.y, x[3 * i + 2] = a.z; }
HD float clamp01(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
HD float fmin2(float a, float b) { return a < b ? a : b; }
HD float fmax2(float a, float b) { return a > b ? a : b; }

/* ---- loads ---- */
typedef struct {          /* a plate or roller: pushes what lies behind its face */
    int on;
    v3 p, n, a, b;        /* a point of the face, its direction (into the scroll), two directions along it */
    float ka, kb;         /* 1 / radius along a and b (0: flat) */
    float depth, bulge;   /* the map: how deep the push is felt, how much goes sideways along a */
    float push;           /* mm in this step */
} plate;
typedef struct {
    plate pl[NPL];
    int lean;             /* the leaning map: height -> sideways; tables lz1 -> (lz2, lm) over the height */
    float zlo, dz; v3 lm; /* direction of leaning */
    v3 g;                 /* body force on a point */
    float shz, shr, shk, shp; v3 shc;   /* the shrinking map: part of the height and of the width in this step, uneven along the height (1 / mm, phase), about a place */
    float squeeze;        /* body force towards the axis */
    float cy, cx;         /* the axis */
} loads;
HD float gap(const plate *p, v3 x)
{
    const v3 d = sub(x, p->p);
    const float a = dot(d, p->a), b = dot(d, p->b);
    return dot(d, p->n) + .5f * (a * a * p->ka + b * b * p->kb);
}

typedef struct {
    int nu, nv, n;
    float h, tmid, rmin, hd;         /* point distance; the middle thickness; the least reach of any point; the furthest corner from a quad's middle */
    float he;                        /* half the longest edge along or across */
    float kc, ks, kv, kg, kb, ktw, kd, kp, mu, p0, yield, floor, tau, fold, hard, rigid, crease;
    float *x, *xp, *x0, *xs, *nn, *b, *t, *t0, *kap, *press;
    long long *f;                    /* [n][10]: force, its derivative (6), pressure */
    unsigned *vf, *ee;               /* [n][2] quad; [n][3][2] 3 quad + edge: the nearest on either side */
    unsigned char *fl;
    unsigned *cs; float4 *sc;        /* first of each cell; middles of quads by cell, w: which */
    unsigned *key;
    float ox, oy, oz, ic; int dx, dy, dz;
    float *work;                     /* for the lines: SEG x KEEP a line */
    float *lt;                       /* [3][NT]: the leaning map */
    unsigned *cnt;                   /* counters */
    int own;                         /* t0 holds the papyrus' own thickness: t is swollen by pockets and gives no more */
    loads L;                         /* what presses now */
} dev;
enum { C_SAT, C_MAX, C_HD, C_MEET, C_WARP, C_STRETCH, C_CONTACT, C_NEAR, C_BOX, C_HE = C_BOX + 6, NCNT = 16 };

HD unsigned f2u(float f) { union { float f; unsigned u; } c; c.f = f; return c.u; }   /* keeps the order for f >= 0 */
HD float u2f(unsigned u) { union { float f; unsigned u; } c; c.u = u; return c.f; }

/* ---- closest places ---- */
HD v3 tri_near(v3 p, v3 a, v3 b, v3 c, float w[3])   /* Ericson 5.1.5; returns the place, w: its shares of the corners */
{
    const v3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) { w[0] = 1, w[1] = w[2] = 0; return a; }
    const v3 bp = sub(p, b);
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) { w[1] = 1, w[0] = w[2] = 0; return b; }
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { const float v = d1 / fmax2(d1 - d3, 1e-30f); w[0] = 1 - v, w[1] = v, w[2] = 0; return mad(a, ab, v); }
    const v3 cp = sub(p, c);
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) { w[2] = 1, w[0] = w[1] = 0; return c; }
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { const float v = d2 / fmax2(d2 - d6, 1e-30f); w[0] = 1 - v, w[1] = 0, w[2] = v; return mad(a, ac, v); }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const float v = (d4 - d3) / fmax2(d4 - d3 + d5 - d6, 1e-30f); w[0] = 0, w[1] = 1 - v, w[2] = v; return mad(b, sub(c, b), v); }
    const float q = 1 / fmax2(va + vb + vc, 1e-30f), v = vb * q, u = vc * q;
    w[0] = 1 - v - u, w[1] = v, w[2] = u;   /* tests/crushnear.cu: these two were once the wrong way round, and sheets went through each other */
    return mad(mad(a, ab, v), ac, u);
}
HD v3 seg_near(v3 p1, v3 q1, v3 p2, v3 q2, float *s_, float *t_)   /* Ericson 5.1.9; returns second - first */
{
    const v3 d1 = sub(q1, p1), d2 = sub(q2, p2), r = sub(p1, p2);
    const float a = fmax2(dot(d1, d1), 1e-20f), e = fmax2(dot(d2, d2), 1e-20f), f = dot(d2, r), c = dot(d1, r), b = dot(d1, d2), den = a * e - b * b;
    float s = den > 1e-6f * a * e ? clamp01((b * f - c * e) / den) : 0, t = (b * s + f) / e;
    if (t < 0) t = 0, s = clamp01(-c / a);
    else if (t > 1) t = 1, s = clamp01((b - c) / a);
    *s_ = s, *t_ = t;
    return sub(mad(p2, d2, t), mad(p1, d1, s));
}
/* Nearer than this two pieces press on each other whatever way they lie: a pleat of one sheet closes sideways. In a flat sheet nothing is nearer than .7 h to what it does not touch */
HD float tight2(const dev *D) { return .1225f * D->h * D->h; }
/* how far a point looks for neighbours: further than it can touch */
HD float reach(const dev *D, float t) { return 1.25f * t + .35f * D->tmid + .1f * D->h; }
/* the edges that belong to point i: 0 to (i+1, j), 1 to (i, j+1), 2 the diagonal */
HD int e_end(const dev *D, int i, int e) { return e == 0 ? i + D->nv : e == 1 ? i + 1 : i + D->nv + 1; }
HD int e_has(int fl, int e) { return fl >> e & 1; }

/* ---- the search ---- */
__global__ void k_mid(dev D)   /* half the size of the largest quad */
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    const int fl = D.fl[i];
    const v3 a = ld(D.x, i);
    v3 c = a;   /* as in k_key and k_place */
    float r = 0;
    if (fl & HAS_Q) c = mul(add(a, ld(D.x, i + D.nv + 1)), .5f), r = fmax2(len(sub(ld(D.x, i + D.nv), c)), fmax2(len(sub(ld(D.x, i + 1), c)), len(sub(a, c))));
    else if (fl & HAS_U) c = mul(add(a, ld(D.x, i + D.nv)), .5f), r = len(sub(a, c));
    else if (fl & HAS_V) c = mul(add(a, ld(D.x, i + 1)), .5f), r = len(sub(a, c));
    if (!(fl & HAS_Q) && (fl & 3) == 3) r = fmax2(r, len(sub(ld(D.x, i + 1), c)));
    atomicMax(&D.cnt[C_HD], f2u(r));
    float e = 0;
    if (fl & HAS_U) e = len(sub(ld(D.x, i + D.nv), a));
    if (fl & HAS_V) e = fmax2(e, len(sub(ld(D.x, i + 1), a)));
    atomicMax(&D.cnt[C_HE], f2u(.5f * e));
}
HD int cell1(float v, float o, float ic, int n) { const int c = (int)floorf((v - o) * ic); return c < 0 ? 0 : c >= n ? n - 1 : c; }
__global__ void k_key(dev D)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    const int fl = D.fl[i];
    const v3 a = ld(D.x, i), c = fl & HAS_Q ? mul(add(a, ld(D.x, i + D.nv + 1)), .5f) : fl & HAS_U ? mul(add(a, ld(D.x, i + D.nv)), .5f) : fl & HAS_V ? mul(add(a, ld(D.x, i + 1)), .5f) : a;
    const unsigned k = ((unsigned)cell1(c.x, D.ox, D.ic, D.dx) * D.dy + cell1(c.y, D.oy, D.ic, D.dy)) * D.dz + cell1(c.z, D.oz, D.ic, D.dz);
    D.key[i] = k;
    atomicAdd(&D.cs[k + 2], 1u);
}
/* running sums, in pieces of 64: the sums of the pieces, and back */
__global__ void k_sums(const unsigned *a, unsigned *s, int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (64LL * t >= n) return;
    unsigned c = 0;
    for (int k = 64 * t; k < 64 * t + 64 && k < n; k++) c += a[k];
    s[t] = c;
}
__global__ void k_run(unsigned *a, const unsigned *s, int n)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (64LL * t >= n) return;
    unsigned c = t ? s[t - 1] : 0;
    for (int k = 64 * t; k < 64 * t + 64 && k < n; k++) c += a[k], a[k] = c;
}
__global__ void k_place(dev D)   /* the middles by cell, in any order within one: what is found does not depend on it. cs[k + 1], the start of cell k, becomes its end */
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    const unsigned m = atomicAdd(&D.cs[D.key[i] + 1], 1u);
    const int fl = D.fl[i];
    const v3 a = ld(D.x, i), c = fl & HAS_Q ? mul(add(a, ld(D.x, i + D.nv + 1)), .5f) : fl & HAS_U ? mul(add(a, ld(D.x, i + D.nv)), .5f) : fl & HAS_V ? mul(add(a, ld(D.x, i + 1)), .5f) : a;
    D.sc[m].x = c.x, D.sc[m].y = c.y, D.sc[m].z = c.z, D.sc[m].w = u2f(i);
}
__global__ void k_box(dev D)   /* least and greatest coordinate, + 4096 so that they compare as whole numbers */
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    for (int d = 0; d < 3; d++) { const unsigned u = f2u(D.x[3 * i + d] + 4096.f); if (u < D.cnt[C_BOX + d]) atomicMin(&D.cnt[C_BOX + d], u); if (u > D.cnt[C_BOX + 3 + d]) atomicMax(&D.cnt[C_BOX + 3 + d], u); }
}
#define NEAR_LOOP(P, R) \
    const int z0_ = cell1(P.x - (R), D.ox, D.ic, D.dx), z1_ = cell1(P.x + (R), D.ox, D.ic, D.dx), y0_ = cell1(P.y - (R), D.oy, D.ic, D.dy), y1_ = cell1(P.y + (R), D.oy, D.ic, D.dy), \
        x0_ = cell1(P.z - (R), D.oz, D.ic, D.dz), x1_ = cell1(P.z + (R), D.oz, D.ic, D.dz); \
    for (int z_ = z0_; z_ <= z1_; z_++) for (int y_ = y0_; y_ <= y1_; y_++) \
        for (unsigned m_ = D.cs[((unsigned)z_ * D.dy + y_) * D.dz + x0_], e_ = D.cs[((unsigned)z_ * D.dy + y_) * D.dz + x1_ + 1]; m_ < e_; m_++)

/* The quads with their middle within r of p, one after another, r may shrink on the way. A thread goes on to its next quad in a short loop and does the long tests outside of it: so the threads of a warp do those together. */
typedef struct { v3 p; int z0, y0, nz, ny, row, rows; unsigned m, e; } walk;
HD walk walk_from(const dev *D, v3 p, float r)
{
    walk w;
    w.p = p, w.z0 = cell1(p.x - r, D->ox, D->ic, D->dx), w.y0 = cell1(p.y - r, D->oy, D->ic, D->dy);
    w.nz = cell1(p.x + r, D->ox, D->ic, D->dx) - w.z0 + 1, w.ny = cell1(p.y + r, D->oy, D->ic, D->dy) - w.y0 + 1;
    w.rows = w.nz * w.ny, w.row = 0, w.m = w.e = 0;
    return w;
}
HD int walk_next(const dev *D, walk *w, float r)   /* the quad; -1: no more; -2: ask again */
{
    if (w->m < w->e) {
        const float4 c = D->sc[w->m++];
        const v3 d = V(c.x - w->p.x, c.y - w->p.y, c.z - w->p.z);
        return dot(d, d) > r * r ? -2 : (int)f2u(c.w);
    }
    if (w->row >= w->rows) return -1;
    const int k = (w->row++ + w->rows / 2) % w->rows, z = w->z0 + k / w->ny, y = w->y0 + k % w->ny;   /* the middle first */
    const float s = 1 / D->ic, lz = D->ox + (float)z * s, ly = D->oy + (float)y * s;
    const float dz = fmax2(0, fmax2(lz - w->p.x, w->p.x - lz - s)), dy = fmax2(0, fmax2(ly - w->p.y, w->p.y - ly - s)), left = r * r - dz * dz - dy * dy;
    if (left < 0) return -2;
    const float x = sqrtf(left) + 1e-4f;
    const unsigned row = ((unsigned)z * D->dy + y) * D->dz;
    w->m = D->cs[row + cell1(w->p.z - x, D->oz, D->ic, D->dz)], w->e = D->cs[row + cell1(w->p.z + x, D->oz, D->ic, D->dz) + 1];
    return -2;
}

/* points against triangles: bounds of both, and the nearest quad on either side */
__global__ void k_find_v(dev D)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    const v3 p = ld(D.x, i), n = ld(D.nn, i);
    const float rq = reach(&D, D.t[i]);
    float least = rq * rq, best[2] = {least, least};
    unsigned slot[2] = {NONE, NONE};
    walk w = walk_from(&D, p, rq + D.hd);
    for (;;) {
        int q;
        while ((q = walk_next(&D, &w, rq + D.hd)) == -2 || (q >= 0 && (!(D.fl[q] & HAS_Q) || i == q || i == q + D.nv + 1))) { }
        if (q < 0) break;
        const v3 x0 = ld(D.x, q), x2 = ld(D.x, q + D.nv + 1);
        for (int k = 0; k < 2; k++) {
            const int o = k ? q + 1 : q + D.nv;
            if (i == o) continue;
            const v3 x1 = ld(D.x, o);
            float sh[3];
            const v3 d = sub(tri_near(p, x0, x1, x2, sh), p);
            const float d2 = dot(d, d);
            if (d2 >= rq * rq) continue;
            const unsigned u = f2u(d2);
            unsigned *const B = (unsigned *)D.b;
            if (u < B[q]) atomicMin(&B[q], u);
            if (u < B[o]) atomicMin(&B[o], u);
            if (u < B[q + D.nv + 1]) atomicMin(&B[q + D.nv + 1], u);
            if (d2 < least) least = d2;
            const float side = dot(d, n), l = sqrtf(d2);
            const int s = side > 0;
            if (d2 > best[s] || (d2 == best[s] && (unsigned)q >= slot[s])) continue;
            /* pieces of the same flat stretch lie sideways, not above or below: no contact */
            if (d2 < tight2(&D) || fabsf(side) > .5f * l || fabsf(dot(d, unit(cross(sub(x1, x0), sub(x2, x0))))) > .5f * l) best[s] = d2, slot[s] = q;
        }
    }
    atomicMin((unsigned *)&D.b[i], f2u(least));
    D.vf[2 * i] = slot[0], D.vf[2 * i + 1] = slot[1];
}
/* edges against edges */
__global__ void k_find_e(dev D)   /* one thread an edge */
{
    const int me = blockIdx.x * blockDim.x + threadIdx.x, i = me / 3, e = me % 3;
    if (i >= D.n) return;
    unsigned slot0 = NONE, slot1 = NONE;
    if (e_has(D.fl[i], e)) {
        const int ie = e_end(&D, i, e);
        const v3 p = ld(D.x, i), p1 = ld(D.x, ie), n = ld(D.nn, i), mid = mul(add(p, p1), .5f);
        const float rq = reach(&D, D.t[i]), own = .5f * len(sub(p1, p)) + 1e-5f;
        float least = rq * rq, best0 = least, best1 = least;
        float far = rq + own;   /* + the other's half length: no nearer than the nearest already found on both sides beyond that */
        walk w = walk_from(&D, mid, far + D.hd);
        int q = -1, g = 3, fq = 0;
        v3 a = p, b = p;
        for (;;) {
            for (;;) {   /* to the next edge near enough */
                if (g < 3) {
                    const int qe = e_end(&D, q, g);
                    if (!e_has(fq, g) || i == qe || ie == qe) { g++; continue; }
                    b = ld(D.x, qe);
                    const v3 hh = sub(mul(add(a, b), .5f), mid);
                    const float lim = far + (g == 2 ? D.hd : D.he);
                    if (dot(hh, hh) > lim * lim) { g++; continue; }
                    break;
                }
                q = walk_next(&D, &w, far + D.hd);
                if (q == -1) break;
                if (q == -2 || q == i || q == ie) continue;   /* the three edges of a point meet in it */
                fq = D.fl[q], a = ld(D.x, q), g = 0;
            }
            if (q < 0) break;
            float s, t;
            const v3 d = seg_near(p, p1, a, b, &s, &t);
            const float d2 = dot(d, d), side = dot(d, n);
            const unsigned id = 3u * q + g++;
            if (d2 < least) least = d2;
            if (s <= 0 || s >= 1 || t <= 0 || t >= 1 || (side * side <= .25f * d2 && d2 >= tight2(&D))) continue;
            if (side > 0) { if (d2 < best1 || (d2 == best1 && id < slot1)) best1 = d2, slot1 = id; }
            else if (d2 < best0 || (d2 == best0 && id < slot0)) best0 = d2, slot0 = id;
            far = sqrtf(fmax2(best0, best1)) * 1.0001f + own;
        }
        atomicMin((unsigned *)&D.b[i], f2u(least)), atomicMin((unsigned *)&D.b[ie], f2u(least));
    }
    D.ee[2 * me] = slot0, D.ee[2 * me + 1] = slot1;
}
__global__ void k_bound(dev D)   /* least distances to bounds; where the points are now is where the bounds are counted from */
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    const float d = fmin2(sqrtf(u2f(((unsigned *)D.b)[i])), D.rmin);   /* what was not looked for is at least that far */
    atomicMin(&D.cnt[C_NEAR], f2u(d));
    D.b[i] = fmax2(GAMMA * d - 2e-5f, 0);   /* 2e-5: rounding of places up to 100 mm */
    st(D.xp, i, ld(D.x, i));
}
/* does any edge pass through a triangle? In f64; not the judge (that is cross), but tells whether a start is sound */
__global__ void k_meet(dev D)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n || !D.fl[i]) return;
    const v3 p = ld(D.x, i);
    const float R = 3 * D.hd, R2 = R * R;
    unsigned hit = 0;
    NEAR_LOOP(p, R) {
        const float4 c = D.sc[m_];
        const v3 dc = V(c.x - p.x, c.y - p.y, c.z - p.z);
        if (dot(dc, dc) > R2) continue;
        const int q = (int)f2u(c.w);
        if (!(D.fl[q] & HAS_Q) || q == i || q + D.nv + 1 == i) continue;
        for (int k = 0; k < 2; k++) for (int e = 0; e < 3; e++) {
            const int o = k ? q + 1 : q + D.nv, ie = e_end(&D, i, e);
            if (!e_has(D.fl[i], e) || i == o || ie == q || ie == o || ie == q + D.nv + 1) continue;
            const int id[5] = {q, o, q + D.nv + 1, i, ie};
            double v[5][3], s[5];
            for (int m = 0; m < 5; m++) for (int d = 0; d < 3; d++) v[m][d] = (double)D.x[3 * id[m] + d] - D.x[3 * i + d];
            for (int m = 0; m < 5; m++) {
                const int T[4] = {m < 2 ? 0 : 3, m < 2 ? 1 : 4, m < 2 ? 2 : m - 2, m < 2 ? 3 + m : m == 4 ? 0 : m - 1};   /* 0 1 2 with 3 and 4; 3 4 with each side of 0 1 2 */
                double a[3][3];
                for (int r = 0; r < 3; r++) for (int d = 0; d < 3; d++) a[r][d] = v[T[r]][d] - v[T[3]][d];
                s[m] = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) + a[0][1] * (a[1][2] * a[2][0] - a[1][0] * a[2][2]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
            }
            const double z = 1e-10;   /* mm^3: flat neighbours give rounding, not a crossing */
            if (((s[0] > z && s[1] < -z) || (s[0] < -z && s[1] > z)) && ((s[2] > z && s[3] > z && s[4] > z) || (s[2] < -z && s[3] < -z && s[4] < -z))) hit++;
        }
    }
    if (hit) atomicAdd(&D.cnt[C_MEET], hit);
}

/* ---- forces that are summed ---- */
__global__ void k_normal(dev D)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    const int nv = D.nv, j = i % nv, u = i / nv;
    const int up = D.fl[i] & HAS_U, um = u > 0 && (D.fl[i - nv] & HAS_U), vp = D.fl[i] & HAS_V, vm = j > 0 && (D.fl[i - 1] & HAS_V);
    const v3 a = sub(ld(D.x, up ? i + nv : i), ld(D.x, um ? i - nv : i)), b = sub(ld(D.x, vp ? i + 1 : i), ld(D.x, vm ? i - 1 : i));
    st(D.nn, i, unit(cross(a, b)));
}
HD void put(long long *f, v3 g, float c, float hn, float ht, v3 n, float p)   /* force c g; derivative: hn along n, ht across */
{
#ifdef __CUDA_ARCH__
#define ADD(k, v) atomicAdd((unsigned long long *)&f[k], (unsigned long long)(long long)((v) * FIX))
#else
#define ADD(k, v) f[k] += (long long)((v) * FIX)
#endif
    ADD(0, g.x * c); ADD(1, g.y * c); ADD(2, g.z * c);
    const float q = hn - ht;
    ADD(3, ht + q * n.x * n.x); ADD(4, ht + q * n.y * n.y); ADD(5, ht + q * n.z * n.z);
    ADD(6, q * n.x * n.y); ADD(7, q * n.x * n.z); ADD(8, q * n.y * n.z);
    if (p > 0) ADD(9, p);
}
/* contact force for distance d, reach r: a spring down to tau r, below that rising as 1 / d (OGC eq. 18) */
HD float push(const dev *D, float d, float r, float *h)
{
    const float s = D->tau * r;
    if (d >= s) { *h = D->kc; return D->kc * (r - d); }
    d = fmax2(d, 1e-3f * r);
    *h = D->kc * (r - s) * s / (d * d);
    return D->kc * (r - s) * s / d;
}
/* the force between two places made of m points with shares w (first side +, second -). The derivative used is one that is never too small when all points move at once: 2 |w| k */
__device__ static __forceinline__ void contact(const dev *D, const int *id, const float *w, int m, v3 d, float l, float r, float part)
{
    float k;
    const float fn = push(D, l, r, &k) * part;
    k *= part;
    const v3 n = mul(d, 1 / fmax2(l, 1e-9f));   /* from the first to the second */
    v3 s = V(0, 0, 0);
    for (int a = 0; a < m; a++) s = mad(s, sub(ld(D->x, id[a]), ld(D->x0, id[a])), w[a]);
    s = mad(s, n, -dot(s, n));
    const float eps = .02f * r, sl = len(s), kt = D->mu * fn / fmax2(sl, eps);
    const v3 g = add(mul(n, -fn), mul(s, -kt));
    for (int a = 0; a < m; a++) {
        const float wa = fabsf(w[a]);
        if (wa > 1e-4f) put(D->f + 10 * (long long)id[a], g, w[a], 2 * wa * k, 2 * wa * kt, n, wa * fn);
    }
}
__global__ void k_zero(dev D)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D.n) for (int k = 0; k < 10; k++) D.f[10 * (long long)i + k] = 0;
}
__global__ void k_contact(dev D)
{
    const loads &L = D.L;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    const v3 p = ld(D.x, i);
    const float ti = D.t[i];
    unsigned nc = 0;
    for (int s = 0; s < 2; s++) {
        const unsigned q = D.vf[2 * i + s];
        if (q == NONE) continue;
        const int a = q, c = q + D.nv + 1;
        float w[3], wb[3], bd = 1e30f;
        int bo = 0;
        v3 dd = V(0, 0, 0);
        for (int k = 0; k < 2; k++) {
            const int o = k ? a + 1 : a + D.nv;
            if (o == i) continue;
            const v3 d = sub(tri_near(p, ld(D.x, a), ld(D.x, o), ld(D.x, c), w), p);
            const float d2 = dot(d, d);
            if (d2 < bd) bd = d2, bo = o, dd = d, wb[0] = w[0], wb[1] = w[1], wb[2] = w[2];
        }
        const float l = sqrtf(bd), r = .5f * (ti + wb[0] * D.t[a] + wb[1] * D.t[bo] + wb[2] * D.t[c]);
        if (l >= r) continue;
        const int id[4] = {i, a, bo, c};
        const float ww[4] = {1, -wb[0], -wb[1], -wb[2]};
        contact(&D, id, ww, 4, dd, l, r, 1), nc++;
    }
    for (int k = 0; k < 6; k++) {
        const unsigned g = D.ee[6 * i + k];
        if (g == NONE) continue;
        const int q = g / 3, qe = e_end(&D, q, g % 3), ie = e_end(&D, i, k / 2);
        float s, t;
        const v3 d = seg_near(p, ld(D.x, ie), ld(D.x, q), ld(D.x, qe), &s, &t);
        const float l = len(d), r = .5f * ((1 - s) * ti + s * D.t[ie] + (1 - t) * D.t[q] + t * D.t[qe]);
        if (l >= r || s <= 0 || s >= 1 || t <= 0 || t >= 1) continue;
        const int id[4] = {i, ie, q, qe};
        const float ww[4] = {1 - s, s, t - 1, -t};
        contact(&D, id, ww, 4, d, l, r, .25f), nc++;
    }
    long long *f = D.f + 10 * (long long)i;
    const v3 zero = V(0, 0, 0), drag = mul(sub(p, ld(D.x0, i)), -D.kd);
    put(f, add(drag, L.g), 1, D.kd, D.kd, zero, 0);
    if (L.squeeze > 0) {
        const v3 r = V(0, L.cy - p.y, L.cx - p.z);
        put(f, unit(r), L.squeeze * fmin2(1, len(r)), 0, 0, zero, 0);
    }
    for (int k = 0; k < NPL; k++) if (L.pl[k].on) {
        const float g = gap(&L.pl[k], p) - .5f * ti;
        if (g >= 0) continue;
        const float fn = -D.kp * g;
        const v3 s0 = sub(p, ld(D.x0, i)), n = L.pl[k].n, s = mad(s0, n, -dot(s0, n));
        const float kt = D.mu * fn / fmax2(len(s), .02f * ti);
        put(f, add(mul(n, fn), mul(s, -kt)), 1, D.kp, kt, n, fn);
    }
    if (nc) atomicAdd(&D.cnt[C_CONTACT], nc);
}

/* ---- pieces of lines, each to its own best place ----
   A block is SEG points along u or along v: stretching and bending carry far along the fibres and would need thousands of rounds from point to point. Blocks that feel each other are never moved at once: every third line,
   every other piece. The system of a block has 3 x 3 blocks, two beside the middle on either side; it is solved exactly. */
enum { SEG = 64, KEEP = 19 };
HD v3 mulsym(const float *m, v3 a) { return V(m[0] * a.x + m[3] * a.y + m[4] * a.z, m[3] * a.x + m[1] * a.y + m[5] * a.z, m[4] * a.x + m[5] * a.y + m[2] * a.z); }   /* xx yy zz xy xz yz */
HD void invsym(float *m)
{
    const float a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], A = b * c - f * f, B = e * f - d * c, C = d * f - b * e, det = a * A + d * B + e * C, q = 1 / fmax2(det, 1e-30f);
    m[0] = A * q, m[1] = (a * c - e * e) * q, m[2] = (a * b - d * d) * q, m[3] = B * q, m[4] = C * q, m[5] = (d * e - a * f) * q;
}
/* Bending grows stiff where a place is bent much further than it lies at rest, and k_yield lets no rest curvature over `fold`: a sheet as thick as this cannot be folded sharper, and a grid this coarse could not show it.
   Without that a fold, once begun, drew all bending into one step between points: straight limbs and kinks of up to 160 degrees */
/* `rigid` times as stiff while the rest curvature k is well under `crease`: long straight runs, and what is too long goes where the sheet has bent before, into few sharp creases that whole packs share */
HD float stiff(const dev *D, v3 e, float h2, float k)
{
    const float r = len(e) / h2 - .5f, c = k / D->crease;
    return D->kb * (1 + D->rigid / (1 + c * c * c * c)) * (r > 0 ? fmin2(1 + D->hard * r, 40) : 1);
}
/* point i: the force on it g, its own derivative H (6), and within line a those with the next point E (6) and the one after F */
__device__ static __forceinline__ void point(const dev *D, int i, int a, v3 *g_, float *H, float *E, float *F)
{
    const int nv = D->nv, u = i / nv, j = i % nv;
    const long long *ff = D->f + 10 * (long long)i;
    const v3 p = ld(D->x, i), o = sub(p, ld(D->xs, i));
    const float s = 1 / FIX;
    for (int k = 0; k < 6; k++) H[k] = (float)ff[3 + k] * s, E[k] = 0;
    *F = 0;
    v3 g = sub(V((float)ff[0] * s, (float)ff[1] * s, (float)ff[2] * s), mulsym(H, o));   /* contact as it was at xs, carried on */
    const int f0 = D->fl[i];
    const int up = f0 & HAS_U, um = u > 0 && (D->fl[i - nv] & HAS_U), vp = f0 & HAS_V, vm = j > 0 && (D->fl[i - 1] & HAS_V);
    const int qpp = f0 & HAS_Q, qmp = u > 0 && (D->fl[i - nv] & HAS_Q), qpm = j > 0 && (D->fl[i - 1] & HAS_Q), qmm = u > 0 && j > 0 && (D->fl[i - nv - 1] & HAS_Q);
    /* springs */
    const int nb[8] = {i + nv, i - nv, i + 1, i - 1, i + nv + 1, i - nv - 1, i + nv - 1, i - nv + 1}, has[8] = {up, um, vp, vm, qpp, qmm, qpm, qmp};
    v3 q[8];
    for (int e = 0; e < 8; e++) {
        q[e] = p;
        if (!has[e]) continue;
        q[e] = ld(D->x, nb[e]);
        const float K = e < 2 ? D->ks : e < 4 ? D->kv : D->kg, L = e < 4 ? D->h : 1.41421356f * D->h;
        const v3 d = sub(q[e], p);
        const float l = fmax2(len(d), 1e-6f), more = e < 4 && l > 1.02f * L ? 9 * K : 0, most = e < 4 && l > 1.035f * L ? 90 * K : 0;   /* fibres: ten times as stiff past 2 %, a hundred times past 3.5 */
        const float pull = K * (l - L) + more * (l - 1.02f * L) + most * (l - 1.035f * L), ht = fmax2(0, pull / l), q2 = (K + more + most - ht) / (l * l);
        const float m[6] = {ht + q2 * d.x * d.x, ht + q2 * d.y * d.y, ht + q2 * d.z * d.z, q2 * d.x * d.y, q2 * d.x * d.z, q2 * d.y * d.z};
        g = mad(g, d, pull / l);
        for (int k = 0; k < 6; k++) { H[k] += m[k]; if (e == 2 * a) E[k] -= m[k]; }
    }
    /* bending: (second difference - rest curvature h^2 n)^2 at this point and at the ones next to it */
    const float h2 = D->h * D->h;
    float hb = 0, eb = 0;
    for (int c = 0; c < 2; c++) {
        const int st_ = c ? 1 : nv, bit = c ? HAS_V : HAS_U;
        const v3 P = q[2 * c], M = q[2 * c + 1];
        const int hp = has[2 * c], hm = has[2 * c + 1];
        if (hp && hm) {
            const v3 e = sub(sub(add(P, M), mul(p, 2)), mul(ld(D->nn, i), h2 * D->kap[2 * i + c]));
            const float k = stiff(D, e, h2, D->kap[2 * i + c]);
            g = mad(g, e, 2 * k), hb += 4 * k;
            if (c == a) eb -= 2 * k;
        }
        const int i1 = i + st_, i2 = i - st_, far = c ? j < nv - 2 : u < D->nu - 2, far2 = c ? j > 1 : u > 1;
        if (hp && far && (D->fl[i1] & bit)) {
            const v3 e = sub(sub(add(ld(D->x, i1 + st_), p), mul(P, 2)), mul(ld(D->nn, i1), h2 * D->kap[2 * i1 + c]));
            const float k = stiff(D, e, h2, D->kap[2 * i1 + c]);
            g = mad(g, e, -k), hb += k;
            if (c == a) eb -= 2 * k, *F = k;
        }
        if (hm && far2 && (D->fl[i2 - st_] & bit)) {
            const v3 e = sub(sub(add(ld(D->x, i2 - st_), p), mul(M, 2)), mul(ld(D->nn, i2), h2 * D->kap[2 * i2 + c]));
            const float k = stiff(D, e, h2, D->kap[2 * i2 + c]);
            g = mad(g, e, -k), hb += k;
        }
    }
    /* twist: x00 - x10 - x01 + x11 of the quads around */
    if (qpp) g = mad(g, sub(add(p, q[4]), add(q[0], q[2])), -D->ktw), hb += D->ktw, eb -= D->ktw;
    if (qmm) g = mad(g, sub(add(p, q[5]), add(q[1], q[3])), -D->ktw), hb += D->ktw;
    if (qpm) g = mad(g, sub(add(p, q[6]), add(q[0], q[3])), -D->ktw), hb += D->ktw, eb -= a ? 0 : D->ktw;
    if (qmp) g = mad(g, sub(add(p, q[7]), add(q[1], q[2])), -D->ktw), hb += D->ktw, eb -= a ? D->ktw : 0;
    for (int k = 0; k < 3; k++) H[k] += hb, E[k] += eb;
    *g_ = g;
}
__global__ void k_line(dev D, int a, int colour, int odd, int off)
{
    const int T = blockDim.x * gridDim.x, me = blockIdx.x * blockDim.x + threadIdx.x;
    const int nl = ((a ? D.nu : D.nv) - colour + 2) / 3, L = a ? D.nv : D.nu, st_ = a ? 1 : D.nv;
    const int line = me % nl * 3 + colour, piece = 2 * (me / nl) + odd;
    int k0 = piece * SEG - off, k1 = k0 + SEG;
    if (k0 < 0) k0 = 0;
    if (k1 > L) k1 = L;
    if (k0 >= k1) return;
    const int i0 = (a ? line * D.nv : line) + k0 * st_, m = k1 - k0;
#define W(k, c) D.work[((size_t)(k) * KEEP + (c)) * T + me]
    /* down: S = H - B' P B - f^2 P'', with P the inverse of S of the point before, B its (changed) block with this one */
    float P1[6], P2[6], B1[9], f1 = 0, f2 = 0;
    v3 r1 = V(0, 0, 0), r2 = r1;
    for (int k = 0; k < 6; k++) P1[k] = P2[k] = 0;
    for (int k = 0; k < 9; k++) B1[k] = 0;
    for (int k = 0; k < m; k++) {
        float S[6], E[6], F;
        v3 g;
        point(&D, i0 + k * st_, a, &g, S, E, &F);
        if (k >= m - 1) for (int c = 0; c < 6; c++) E[c] = 0;
        if (k >= m - 2) F = 0;
        float PB[9];   /* P1 B1, columns of B1: rows c of [r][c] */
        for (int c = 0; c < 3; c++) { const v3 t = mulsym(P1, V(B1[c], B1[3 + c], B1[6 + c])); PB[c] = t.x, PB[3 + c] = t.y, PB[6 + c] = t.z; }
#define BPB(r, c) (B1[r] * PB[c] + B1[3 + (r)] * PB[3 + (c)] + B1[6 + (r)] * PB[6 + (c)])
        const float ff = f2 * f2;
        S[0] -= BPB(0, 0) + ff * P2[0], S[1] -= BPB(1, 1) + ff * P2[1], S[2] -= BPB(2, 2) + ff * P2[2], S[3] -= BPB(0, 1) + ff * P2[3], S[4] -= BPB(0, 2) + ff * P2[4], S[5] -= BPB(1, 2) + ff * P2[5];
        const v3 pr1 = mulsym(P1, r1), pr2 = mulsym(P2, r2);
        const v3 r = sub(sub(g, V(B1[0] * pr1.x + B1[3] * pr1.y + B1[6] * pr1.z, B1[1] * pr1.x + B1[4] * pr1.y + B1[7] * pr1.z, B1[2] * pr1.x + B1[5] * pr1.y + B1[8] * pr1.z)), mul(pr2, f2));
        float B[9] = {E[0], E[3], E[4], E[3], E[1], E[5], E[4], E[5], E[2]};
        for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) B[3 * x + y] -= PB[3 * y + x] * f1;   /* (P1 B1)' f1 */
        invsym(S);
        for (int c = 0; c < 6; c++) W(k, c) = S[c], P2[c] = P1[c], P1[c] = S[c];
        for (int c = 0; c < 9; c++) W(k, 6 + c) = B[c], B1[c] = B[c];
        W(k, 15) = r.x, W(k, 16) = r.y, W(k, 17) = r.z, W(k, 18) = F;
        r2 = r1, r1 = r, f2 = f1, f1 = F;
    }
    /* up */
    v3 d1 = V(0, 0, 0), d2 = d1;
    float most = 0;
    unsigned sat = 0;
    for (int k = m - 1; k >= 0; k--) {
        float S[6], B[9];
        for (int c = 0; c < 6; c++) S[c] = W(k, c);
        for (int c = 0; c < 9; c++) B[c] = W(k, 6 + c);
        const v3 r = sub(sub(V(W(k, 15), W(k, 16), W(k, 17)), V(B[0] * d1.x + B[1] * d1.y + B[2] * d1.z, B[3] * d1.x + B[4] * d1.y + B[5] * d1.z, B[6] * d1.x + B[7] * d1.y + B[8] * d1.z)), mul(d2, W(k, 18)));
        v3 d = mulsym(S, r);
        const float l0 = len(d);
        if (!(l0 < 1e6f)) d = V(0, 0, 0); else if (l0 > most) most = l0;
        d2 = d1, d1 = d;
        /* never out of its bound */
        const int i = i0 + k * st_;
        const v3 o = ld(D.xp, i), to = sub(add(ld(D.x, i), d), o);
        const float l = len(to), b = D.b[i];
        if (l > b) sat++;
        st(D.x, i, l > b ? (b > 0 ? mad(o, to, b * .9999f / l) : o) : add(o, to));
    }
#undef W
#undef BPB
    if (sat) atomicAdd(&D.cnt[C_SAT], sat);
    atomicMax(&D.cnt[C_MAX], f2u(most));
}

/* ---- after a step: folds, thickness ---- */
HD unsigned mix(unsigned a) { a ^= a >> 16; a *= 0x7feb352du; a ^= a >> 15; a *= 0x846ca68bu; a ^= a >> 16; return a; }
HD float rnd2(int x, int y, unsigned s) { return (float)mix(mix(mix(s) + (unsigned)x) + (unsigned)y) * 4.6566129e-10f - 1; }
HD float noise(float x, float y, unsigned s)   /* smooth, about -1..1, one swing over about 2 */
{
    const float fx = floorf(x), fy = floorf(y), a = x - fx, b = y - fy, u = a * a * a * (a * (a * 6 - 15) + 10), v = b * b * b * (b * (b * 6 - 15) + 10);
    const int i = (int)fx, j = (int)fy;
    return (rnd2(i, j, s) * (1 - u) + rnd2(i + 1, j, s) * u) * (1 - v) + (rnd2(i, j + 1, s) * (1 - u) + rnd2(i + 1, j + 1, s) * u) * v;
}
__global__ void k_toward(int n, float *t, const float *to, float part) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) t[i] += part * (to[i] - t[i]); }
__global__ void k_yield(dev D, unsigned seed, float crinkle, float wave, float fine)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    const int nv = D.nv, j = i % nv, u = i / nv;
    const v3 p = ld(D.x, i), n = ld(D.nn, i);
    const float ih2 = 1 / (D.h * D.h);
    const float c = crinkle == 0 ? 0 : crinkle * noise((float)u * D.h / wave, (float)j * D.h / wave, seed) * (.5f + .5f * noise((float)u * D.h / (9 * wave), (float)j * D.h / (9 * wave), seed ^ 77));
    const float c2 = crinkle * fine;   /* and finer ones, each way by itself */
    float w2[2] = {0, 0};
    if (c2 != 0) for (int a = 0; a < 2; a++) w2[a] = noise((float)u * D.h / (.42f * wave), (float)j * D.h / (.42f * wave), seed ^ (a ? 1234567u : 7654321u));
    for (int a = 0; a < 2; a++) {
        const int st_ = a ? 1 : nv, bit = a ? HAS_V : HAS_U;
        if (!(D.fl[i] & bit) || (a ? j : u) == 0 || !(D.fl[i - st_] & bit)) continue;
        const float k = dot(sub(add(ld(D.x, i + st_), ld(D.x, i - st_)), mul(p, 2)), n) * ih2, k0 = D.kap[2 * i + a], e = k - k0;
        const float to = k0 + (e > D.yield ? e - D.yield : e < -D.yield ? e + D.yield : 0) + (a ? -c : c) + c2 * (a ? w2[1] : w2[0]);
        D.kap[2 * i + a] = to > D.fold ? D.fold : to < -D.fold ? -D.fold : to;
    }
    const float q = (float)D.f[10 * (long long)i + 9] / FIX * .25f / D.p0, t0 = D.t0[i];
    if (q > D.press[i]) D.press[i] = q;
    const float want = t0 * (D.floor + (1 - D.floor) / (1 + (q > .5f ? q - .5f : 0)));   /* gives only above half of p0 */
    if (!D.own && want < D.t[i]) D.t[i] += .3f * (want - D.t[i]);
}
/* pockets: spots of the sheet that ask for much more room than they fill push the turns on either side away, and stay open when it is over. Some long, some short, longer along the fibres of the verso */
HD float pocket(float u, float v, unsigned s) { return .55f * noise(u / .8f, v / 2.f, s) + .45f * noise(u / 2.3f, v / 5.f, s ^ 0x51u) + .25f * noise(u / 14, v / 14, s ^ 0xa3u); }
__global__ void k_pocket(dev D, unsigned seed, float high, float from, float at)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    const float u = (float)(i / D.nv) * D.h, v = (float)(i % D.nv) * D.h, f = (pocket(u, v, seed ^ 0x9090u) - from) * 3.5f;
    D.t[i] = D.t0[i] + high * at * (f < 0 ? 0 : f > 1 ? 1 : f) * (.75f + .25f * noise(u / 3, v / 3, seed ^ 0x77u));
}

/* ---- the smooth map that goes with a load ---- */
__device__ static __forceinline__ v3 warp(const dev *D, const loads *L, v3 x)
{
    v3 u = V(0, 0, 0);
    for (int k = 0; k < NPL; k++) if (L->pl[k].on && L->pl[k].push != 0) {
        const plate *P = &L->pl[k];
        const float z = 1 - gap(P, x) / P->depth, r = sqrtf(z * z + .01f), f = .5f * (r + z), df = .5f * (1 + z / r);   /* 1 at the face, falls straight to 0 at the depth */
        u = mad(u, P->n, P->push * f);
        u = mad(u, P->a, P->push * P->bulge * df / P->depth * dot(sub(x, P->p), P->a));
    }
    if (L->shz != 0 || L->shr != 0) {
        const v3 d = sub(x, L->shc);
        const float w = 1 + .5f * sinf(L->shk * d.x + L->shp);
        u = sub(u, V(L->shz * d.x, L->shr * w * d.y, L->shr * w * d.z));
    }
    if (L->lean) {
        const float a = (x.x - L->zlo) / L->dz;   /* tables over the height as it is now */
        const int i = a < 0 ? 0 : a > NT - 2 ? NT - 2 : (int)a;
        const float w = clamp01(a - (float)i);
        u.x += (1 - w) * D->lt[i] + w * D->lt[i + 1];
        u = mad(u, L->lm, (1 - w) * D->lt[NT + i] + w * D->lt[NT + i + 1]);
    }
    return u;
}
__global__ void k_warp(dev D, float part, int go)   /* go 0: how much of the step the bounds allow; 1: move */
{
    const loads &L = D.L;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    const v3 p = ld(D.x, i), u = warp(&D, &L, p);
    if (go) { st(D.x, i, mad(p, u, part)); return; }
    const float e = .4f;
    float m = 0;
    for (int a = 0; a < 6; a++) {   /* second differences along the axes and three slants */
        const v3 d = a == 0 ? V(e, 0, 0) : a == 1 ? V(0, e, 0) : a == 2 ? V(0, 0, e) : a == 3 ? V(e * .7f, e * .7f, 0) : a == 4 ? V(e * .7f, 0, e * .7f) : V(0, e * .7f, e * .7f);
        m = fmax2(m, len(sub(add(warp(&D, &L, add(p, d)), warp(&D, &L, sub(p, d))), mul(u, 2))));
    }
    /* the map itself keeps sheets apart; a flat triangle between moved corners is off it by at most half the second derivative x the triangle's radius squared, on either side */
    m = 1.5f * m / (e * e) * D.hd * D.hd;
    atomicMax(&D.cnt[C_WARP], f2u(m / fmax2(.33f * D.b[i], 1e-7f)));
}
__global__ void k_fit(dev D)   /* at the end: where two pieces lie nearer than their half thicknesses both are that much thinner. Into x0 */
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    const v3 p = ld(D.x, i);
    float f = 1;
    for (int s = 0; s < 2; s++) {
        const unsigned q = D.vf[2 * i + s];
        if (q == NONE) continue;
        for (int k = 0; k < 2; k++) {
            const int a = q, o = k ? a + 1 : a + D.nv, c = a + D.nv + 1;
            if (o == i) continue;
            float w[3];
            const float l = len(sub(tri_near(p, ld(D.x, a), ld(D.x, o), ld(D.x, c), w), p));
            f = fmin2(f, l / (.5f * (D.t[i] + w[0] * D.t[a] + w[1] * D.t[o] + w[2] * D.t[c])));
        }
    }
    for (int k = 0; k < 6; k++) {
        const unsigned g = D.ee[6 * i + k];
        if (g == NONE) continue;
        const int q = g / 3, qe = e_end(&D, q, g % 3), ie = e_end(&D, i, k / 2);
        float s, t;
        const float l = len(seg_near(p, ld(D.x, ie), ld(D.x, q), ld(D.x, qe), &s, &t));
        f = fmin2(f, l / (.5f * ((1 - s) * D.t[i] + s * D.t[ie] + (1 - t) * D.t[q] + t * D.t[qe])));
    }
    /* and in crumpled places, where the nearest piece is no contact: the bound knows the least distance (nearer than any neighbour in the flat sheet) */
    const float d = (D.b[i] + 2e-5f) / GAMMA;
    D.x0[i] = fmin2(D.t[i] * f, d < .6f * D.h && d < .999f * D.rmin ? d : D.t[i]);
}
__global__ void k_copy(float *to, const float *from, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) to[i] = from[i];
}
__global__ void k_stretch(dev D)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D.n) return;
    for (int e = 0; e < 2; e++) if (e_has(D.fl[i], e)) atomicMax(&D.cnt[C_STRETCH], f2u(len(sub(ld(D.x, e_end(&D, i, e)), ld(D.x, i))) / D.h));
}

/* ================ host ================ */
static dev D;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static int each;   /* CRUSH_EACH=1: wait for every kernel, name the one that fails, sums over the arrays; 2: only times */
static struct { const char *k; double t, least; long n; } spent[32];
static void waited(const char *k, double t0)
{
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "crush: %s: %s\n", k, cudaGetErrorString(e)); exit(1); }
    int i = 0;
    while (spent[i].k && strcmp(spent[i].k, k)) i++;
    const double t = now() - t0;
    if (!spent[i].k || t < spent[i].least) spent[i].least = t;
    spent[i].k = k, spent[i].t += t, spent[i].n++;
}
#define RUN(K, N, ...) do { if (each) CK(cudaDeviceSynchronize()); const double t_ = each ? now() : 0; K<<<(unsigned)(((N) + 255) / 256), 256>>>(__VA_ARGS__); CK(cudaGetLastError()); if (each) waited(#K, t_); } while (0)
static size_t held, cells_held;
static long n_find, n_iter;
template <class T> static void take(T **p, size_t n) { CK(cudaMalloc((void **)p, n * sizeof(T))); held += n * sizeof(T); }
template <class T> static void drop(T **p) { if (*p) CK(cudaFree(*p)); *p = 0; }
template <class T> static void up(T *d, const T *h, size_t n) { CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> static void down(T *h, const T *d, size_t n) { CK(cudaMemcpy(h, d, n * sizeof(T), cudaMemcpyDeviceToHost)); }
static unsigned cnt(int k) { unsigned c[NCNT]; down(c, D.cnt, NCNT); return c[k]; }
static void zero(int k, unsigned v) { up(D.cnt + k, &v, 1); }

/* ---- what a run is ---- */
enum { SIDE, END, LEAN, SHRINK, SQUEEZE, SETTLE, POCKET, NKIND };   /* up to SHRINK: with a map */
static const char *const kname[NKIND] = {"side", "end", "lean", "shrink", "squeeze", "settle", "pocket"};
typedef struct {
    int kind, steps;
    double angle, amount;      /* degrees; side, end: part of the width or height; shrink: part of the width, z x that of the height; lean: degrees; squeeze, settle: force */
    double tilt, ra, rb;       /* degrees; radii of the faces in mm, 0: flat */
    double z;                  /* where along the height, 0..1 */
    double crinkle;
    double wedge;              /* side: degrees by which the second face is turned about the axis: two faces that are not parallel make corners */
} event;
/* pad: the sheets are rolled and pressed this many times as thick as their papyrus: so far apart do their loosened faces keep them. uneven: how much that changes from place to place, the spread of its logarithm */
typedef struct { double ks, kv, kg, kb, ktw, kd, mu, p0, yield, floor, tau, push, wave, fine, fold, hard, crinkle, pad, uneven, rigid, crease; int iters, rest; } options;
static options opt = {15, 12, 1, .09, .03, .002, .4, .005, .15, -1, .5, .15, 1.8, 1, 3, 8, 3, 1, -1, 1, .6, 8, 150};   /* bending soft: how short the wrinkles are depends on it (docs/style-measured.md, bending) */
typedef struct {   /* all that changes and is not a point; saved with the points */
    int64_t version, level, ev, step, done, nev, total;
    uint64_t seed;
    event e[16];
    plate pl[NPL];
    double at, before;         /* how much of the event is done, 0..1; steps' worth of the events before it */
    double travel[NPL], wide, over, zlo, zhi;
    float shift[3];
    options o;
    int64_t rounds;
} state;

/* host copies of the grid at the present level */
typedef struct { int nu, nv; double h; float *x, *t, *t0, *kap, *press; unsigned char *fl; } grid;
static void galloc(grid *g, int nu, int nv, double h)
{
    const size_t n = (size_t)nu * nv;
    g->nu = nu, g->nv = nv, g->h = h;
    g->x = (float *)malloc(n * 12), g->t = (float *)malloc(n * 4), g->t0 = (float *)malloc(n * 4), g->kap = (float *)calloc(n, 8), g->press = (float *)calloc(n, 4), g->fl = (unsigned char *)calloc(n, 1);
    if (!g->x || !g->t || !g->t0 || !g->kap || !g->press || !g->fl) { fprintf(stderr, "crush: no memory\n"); exit(1); }
}
static void gfree(grid *g) { free(g->x), free(g->t), free(g->t0), free(g->kap), free(g->press), free(g->fl); memset(g, 0, sizeof *g); }
static void flags(grid *g, const uint8_t *q)   /* q: marks at this level, or 0: whole */
{
    const int nu = g->nu, nv = g->nv;
#define QUAD(a, b) ((a) >= 0 && (b) >= 0 && (a) < nu - 1 && (b) < nv - 1 && !(q && q[(size_t)(a) * nv + (b)] & SQ_MISSING))
    for (int i = 0; i < nu; i++) for (int j = 0; j < nv; j++)
        g->fl[(size_t)i * nv + j] = (unsigned char)((QUAD(i, j) || QUAD(i, j - 1) ? HAS_U : 0) | (QUAD(i, j) || QUAD(i - 1, j) ? HAS_V : 0) | (QUAD(i, j) ? HAS_Q : 0));
#undef QUAD
}
static void bends(grid *g)   /* the rest curvature: as it lies */
{
    const int nu = g->nu, nv = g->nv;
    for (int i = 0; i < nu; i++) for (int j = 0; j < nv; j++) {
        const int k = i * nv + j, up_ = g->fl[k] & HAS_U, um = i && (g->fl[k - nv] & HAS_U), vp = g->fl[k] & HAS_V, vm = j && (g->fl[k - 1] & HAS_V);
        const v3 n = unit(cross(sub(ld(g->x, up_ ? k + nv : k), ld(g->x, um ? k - nv : k)), sub(ld(g->x, vp ? k + 1 : k), ld(g->x, vm ? k - 1 : k))));
        for (int a = 0; a < 2; a++) {
            const int s = a ? 1 : nv;
            g->kap[2 * k + a] = (a ? vp && vm : up_ && um) ? (float)(dot(sub(add(ld(g->x, k + s), ld(g->x, k - s)), mul(ld(g->x, k), 2)), n) / (g->h * g->h)) : 0;
            g->kap[2 * k + a] = fmin2(fmax2(g->kap[2 * k + a], -(float)opt.fold), (float)opt.fold);   /* as k_yield leaves it: a scroll pressed on is held open at its folds by this */
        }
    }
}
/* the rest curvature less its waves: the mean over so many points to either side along the sheet and up it; short waves have no hold then, a turn's own bend and long folds keep theirs */
static void iron(grid *g, int far)
{
    const int nu = g->nu, nv = g->nv, most = nu > nv ? nu : nv;
    double *sum = (double *)malloc((size_t)(most + 1) * 8);
    if (!sum) { fprintf(stderr, "crush: no memory\n"); exit(1); }
    for (int a = 0; a < 2; a++) for (int d = 0; d < 2; d++) {
        const int n = d ? nv : nu, step = d ? 1 : nv, w = far;
        for (int l = 0; l < (d ? nu : nv); l++) {
            float *k = g->kap + 2 * ((size_t)l * (size_t)(d ? nv : 1)) + a;
            sum[0] = 0;
            for (int i = 0; i < n; i++) sum[i + 1] = sum[i] + k[(size_t)2 * step * i];
            for (int i = 0; i < n; i++) { const int lo = i - w < 0 ? 0 : i - w, hi = i + w + 1 > n ? n : i + w + 1; k[(size_t)2 * step * i] = (float)((sum[hi] - sum[lo]) / (hi - lo)); }
        }
    }
    free(sum);
}
static float *plain, *plain_;   /* --iron's rest shape, here and on the card; the sheet takes it on over the steps of the first load */
static void finer(grid *g)   /* new points on the middles of edges: the same surface */
{
    grid f;
    galloc(&f, 2 * g->nu - 1, 2 * g->nv - 1, g->h / 2);
    const int nv = g->nv;
#define MID(A, w) for (int d = 0; d < (w); d++) f.A[(size_t)(w) * k + d] = .5f * (g->A[(size_t)(w) * a + d] + g->A[(size_t)(w) * b + d])
    for (int i = 0; i < f.nu; i++) for (int j = 0; j < f.nv; j++) {
        const size_t k = (size_t)i * f.nv + j, a = (size_t)(i / 2) * nv + j / 2, b = (size_t)((i + 1) / 2) * nv + (j + 1) / 2;   /* both odd: the diagonal's middle */
        MID(x, 3); MID(t, 1); MID(t0, 1); MID(press, 1); MID(kap, 2);
    }
    flags(&f, 0);
    gfree(g), *g = f;
}
/* Missing papyrus is pressed along as if it were there: its place and turn stay defined, and points without a sheet would only get in the way. Only a missing quad between pieces that lie apart (tests: stacks) is a cut */
static int cut(const scr *s, int64_t k)
{
    if (!(s->q[k] & SQ_MISSING)) return 0;
    const v3 a = ld(s->x, (int)k), b = ld(s->x, (int)(k + s->h.nv)), c = ld(s->x, (int)(k + 1));
    return len(sub(b, a)) > 1.5f * (float)s->h.step || len(sub(c, a)) > 1.5f * (float)s->h.step;
}
static void mark(grid *g, const uint8_t *cuts, const scr *s, int level)
{
    if (level || !cuts) { flags(g, 0); return; }
    uint8_t *q = (uint8_t *)malloc((size_t)g->nu * g->nv);
    for (int i = 0; i < g->nu; i++) for (int j = 0; j < g->nv; j++) q[(size_t)i * g->nv + j] = i < s->h.nu - 1 && j < s->h.nv - 1 ? cuts[i * s->h.nv + j] : 0;
    flags(g, q), free(q);
}
static void put_grid(const grid *g)
{
    const size_t n = (size_t)g->nu * g->nv;
    up(D.x, g->x, 3 * n), up(D.t, g->t, n), up(D.t0, g->t0, n), up(D.kap, g->kap, 2 * n), up(D.press, g->press, n), up(D.fl, g->fl, n);
}
static void get_grid(grid *g)
{
    const size_t n = (size_t)g->nu * g->nv;
    down(g->x, D.x, 3 * n), down(g->t, D.t, n), down(g->t0, D.t0, n), down(g->kap, D.kap, 2 * n), down(g->press, D.press, n);
}
static int lines_n(int a, int c) { return ((a ? D.nu : D.nv) - c + 2) / 3 * (((a ? D.nv : D.nu) + SEG) / (2 * SEG) + 1); }
static void middle(const grid *g)
{
    const size_t n = (size_t)g->nu * g->nv;
    double tm = 0;
    float least = 1e9f;
    for (size_t i = 0; i < n; i++) tm += g->t0[i], least = fmin2(least, g->t0[i]);
    D.tmid = (float)(tm / (double)n), D.rmin = reach(&D, D.floor * least);
}
static void device_for(const grid *g)
{
    drop(&D.x), drop(&D.xp), drop(&D.x0), drop(&D.xs), drop(&D.work), drop(&D.nn), drop(&D.b), drop(&D.t), drop(&D.t0), drop(&D.kap), drop(&D.press), drop(&D.f), drop(&D.vf), drop(&D.ee), drop(&D.fl), drop(&D.sc), drop(&D.key);
    drop(&D.cs), cells_held = 0, held = 0;
    const size_t n = (size_t)g->nu * g->nv;
    D.nu = g->nu, D.nv = g->nv, D.n = (int)n, D.h = (float)g->h;
    take(&D.x, 3 * n), take(&D.xp, 3 * n), take(&D.x0, 3 * n), take(&D.xs, 3 * n), take(&D.nn, 3 * n), take(&D.b, n), take(&D.t, n), take(&D.t0, n), take(&D.kap, 2 * n), take(&D.press, n), take(&D.f, 10 * n);
    take(&D.vf, 2 * n), take(&D.ee, 6 * n), take(&D.fl, n), take(&D.sc, n), take(&D.key, n);
    size_t w = 0;
    for (int a = 0; a < 2; a++) for (int c = 0; c < 3; c++) { const size_t m = ((size_t)lines_n(a, c) + 255) / 256 * 256 * SEG * KEEP; if (m > w) w = m; }
    take(&D.work, w);
    if (!D.lt) take(&D.lt, 2 * NT), take(&D.cnt, NCNT);
    /* a point stands for h^2 of sheet: contact grows with it, stretching along and across does not, bending falls */
    const float s = (float)(g->h * g->h / .09);
    D.kc = s, D.kp = 2 * s, D.kd = (float)opt.kd * s, D.p0 = (float)opt.p0 * s, D.ks = (float)opt.ks, D.kv = (float)opt.kv, D.kg = (float)opt.kg, D.kb = (float)opt.kb / s, D.ktw = (float)opt.ktw / s;
    D.mu = (float)opt.mu, D.yield = (float)opt.yield, D.floor = (float)opt.floor, D.tau = (float)opt.tau, D.fold = (float)fmin(opt.fold, .9 / g->h), D.hard = (float)(opt.hard * g->h / .3), D.rigid = (float)opt.rigid - 1, D.crease = (float)opt.crease;
    middle(g);
    put_grid(g);
}

static void probe(const char *what)   /* CRUSH_EACH: a sum over each array, to tell one machine from another */
{
    if (each != 1) return;
    struct { const char *n; void *p; size_t b; } a[] = {{"x", D.x, 12}, {"xp", D.xp, 12}, {"nn", D.nn, 12}, {"b", D.b, 4}, {"f", D.f, 80}, {"vf", D.vf, 8}, {"ee", D.ee, 24}, {"fl", D.fl, 1}, {"sc", D.sc, 16}, {"key", D.key, 4}};
    printf("%s: hd %g ic %g cells %d %d %d;", what, D.hd, D.ic, D.dx, D.dy, D.dz);
    for (size_t k = 0; k < sizeof a / sizeof a[0]; k++) {
        const size_t n = a[k].b * (size_t)D.n;
        unsigned char *h = (unsigned char *)malloc(n);
        down(h, (unsigned char *)a[k].p, n);
        unsigned s = 0;
        for (size_t i = 0; i < n; i++) s = s * 31 + h[i];
        printf(" %s %08x", a[k].n, s), free(h);
    }
    printf("\n"), fflush(stdout);
}
/* bounds and nearest pieces for where the points are now */
static void cells(float cell)
{
    const unsigned big = f2u(8192.f), z[6] = {big, big, big, 0, 0, 0};
    unsigned c[NCNT];
    up(D.cnt + C_BOX, z, 6);
    RUN(k_box, D.n, D);
    down(c, D.cnt, NCNT);
    float lo[3], hi[3];
    for (int d = 0; d < 3; d++) lo[d] = u2f(c[C_BOX + d]) - 4096, hi[d] = u2f(c[C_BOX + 3 + d]) - 4096;
    for (;; cell *= 1.2f) {
        D.dx = (int)((hi[0] - lo[0]) / cell) + 3, D.dy = (int)((hi[1] - lo[1]) / cell) + 3, D.dz = (int)((hi[2] - lo[2]) / cell) + 3;
        if ((double)D.dx * D.dy * D.dz < 3e8) break;
    }
    D.ox = lo[0] - cell, D.oy = lo[1] - cell, D.oz = lo[2] - cell, D.ic = 1 / cell;
}
static void running(unsigned *a, int n, int level)   /* a[k] = a[0] + .. + a[k] */
{
    static unsigned *s[4]; static int held_[4];
    const int m = (n + 63) / 64;
    if (n <= 4096 || level == 4) {
        unsigned *h = (unsigned *)malloc((size_t)n * 4);
        down(h, a, n);
        for (int k = 1; k < n; k++) h[k] += h[k - 1];
        up(a, h, n), free(h);
        return;
    }
    if (held_[level] < m) { drop(&s[level]); held_[level] = m + m / 4; CK(cudaMalloc((void **)&s[level], (size_t)held_[level] * 4)); }
    RUN(k_sums, m, a, s[level], n);
    running(s[level], m, level + 1);
    RUN(k_run, m, a, s[level], n);
}
static float cellx = 1;
static void find(int meet)
{
    n_find++;
    zero(C_HD, 0), zero(C_HE, 0);
    RUN(k_mid, D.n, D);
    D.hd = u2f(cnt(C_HD)) * 1.0001f + 1e-5f, D.he = u2f(cnt(C_HE)) * 1.0001f + 1e-5f;
    cells(.5f * (reach(&D, D.tmid) + 2 * D.hd) * cellx);
    const size_t nc = (size_t)D.dx * D.dy * D.dz + 2;
    if (nc > cells_held) { drop(&D.cs); cells_held = nc + nc / 4; CK(cudaMalloc((void **)&D.cs, cells_held * 4)); }
    CK(cudaMemset(D.cs, 0, nc * 4));
    RUN(k_key, D.n, D);
    running(D.cs, (int)nc, 0);
    RUN(k_place, D.n, D);
    probe("placed");
    RUN(k_normal, D.n, D);
    CK(cudaMemset(D.b, 0x7f, (size_t)D.n * 4));
    RUN(k_find_v, D.n, D);
    probe("found v");
    RUN(k_find_e, 3 * D.n, D);
    probe("found e");
    zero(C_NEAR, f2u(1e9f));
    RUN(k_bound, D.n, D);
    probe("bounds");
    if (meet) { zero(C_MEET, 0); RUN(k_meet, D.n, D); }
}
static int stale;   /* the bounds are used up somewhere */
static float iterate(const loads *L)   /* one round over all points; returns the longest wish to move */
{
    if (stale) find(0);
    RUN(k_normal, D.n, D);
    RUN(k_zero, D.n, D);
    const unsigned z[3] = {0, 0, 0};
    up(D.cnt, z, 2), zero(C_CONTACT, 0);
    D.L = *L;
    RUN(k_contact, D.n, D);
    RUN(k_copy, 3 * D.n, D.xs, D.x, 3 * D.n);
    const int off = n_iter % 4 * 16;   /* where the pieces end changes from round to round */
    for (int a = 0; a < 2; a++) for (int odd = 0; odd < 2; odd++) for (int c = 0; c < 3; c++) RUN(k_line, lines_n(a, c), D, a, c, odd, off);
    unsigned r[NCNT];
    down(r, D.cnt, NCNT);
    stale = r[C_SAT] > 0;
    n_iter++;
    return u2f(r[C_MAX]);
}

/* ---- the loads as a list of events ---- */
static uint64_t rs;
static double rnd(void) { rs += 0x9E3779B97F4A7C15ull; uint64_t z = rs; z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull, z = (z ^ z >> 27) * 0x94D049BB133111EBull, z ^= z >> 31; return (double)(z >> 11) * 0x1p-53; }
static double between(double a, double b) { return a + (b - a) * rnd(); }
static event ev(int kind, double amount)
{
    event e = {};
    e.kind = kind, e.amount = amount, e.angle = between(0, 180), e.tilt = kind == SIDE ? between(-6, 6) : between(-4, 4), e.z = between(.2, .8);
    if (kind == SIDE && rnd() < .5) e.rb = between(150, 600);   /* a roller, pressing most at one height */
    if (kind == SIDE && rnd() < .3) e.ra = between(60, 200);
    e.crinkle = opt.crinkle * between(.2, 2);
    return e;
}
static void program(state *s, const char *list)
{
    rs = s->seed * 0x2545F4914F6CDD1Dull + 99, rs = (rs ^ rs >> 31) * 0xD6E8FEB86659FD93ull, rs ^= rs >> 32;   /* (not a multiple of rnd's own step: seeds 1 and 2 would draw the same dials, one place on) */
    if (!list) {
        /* about what whole real scrolls show (docs/style-measured.md; the figures of 9 um scans, none of a scroll of the ladder): flattened, wrinkled as much round the axis as along it, a middle lean of 9 - 42 degrees */
        s->e[s->nev++] = ev(SIDE, between(.12, .45));
        if (rnd() < .85) s->e[s->nev++] = ev(END, between(.03, .15));
        if (rnd() < .9) s->e[s->nev++] = ev(SHRINK, between(.05, .16));   /* the way round gets too long: wrinkles in the slice */
        if (rnd() < .4) s->e[s->nev++] = ev(SQUEEZE, between(.0005, .002));
        if (rnd() < .6) { event b = ev(SIDE, between(.05, .25)); b.angle = s->e[0].angle + between(-40, 40); s->e[s->nev++] = b; }
        if (rnd() < .8) {   /* a fifth of the papyrus in real boxes leans over 45 degrees; some lean in two places, the one another way than the other */
            event b = ev(LEAN, between(25, 85)), c = ev(LEAN, between(20, 65));
            b.angle = s->e[0].angle, c.angle = b.angle + between(60, 300), c.z = b.z < .5 ? b.z + .42 : b.z - .42;
            s->e[s->nev++] = b;
            if (rnd() < .4) s->e[s->nev++] = c;
        }
        s->e[s->nev++] = ev(SETTLE, between(.0002, .001));
        if (opt.pad > 1) { event b = ev(POCKET, between(.25, .8)); b.z = between(.03, .12); s->e[s->nev++] = b; }
        return;
    }
    char b[1024], *save = 0;   /* side=.4:angle=30:rb=200,lean=60,settle=.0005 */
    snprintf(b, sizeof b, "%s", list);
    for (char *w = strtok_r(b, ",", &save); w && s->nev < 16; w = strtok_r(0, ",", &save)) {
        char *in = 0, *a = strtok_r(w, ":", &in), *eq = strchr(a, '=');
        int k = 0;
        if (eq) *eq = 0;
        while (k < NKIND && strcmp(a, kname[k])) k++;
        if (k == NKIND || !eq) { fprintf(stderr, "crush: no load '%s' (side, end, lean, shrink, squeeze, settle, pocket: NAME=AMOUNT)\n", a); exit(2); }
        event e = ev(k, atof(eq + 1));
        while ((a = strtok_r(0, ":", &in))) {
            eq = strchr(a, '=');
            if (!eq) continue;
            *eq = 0;
            const double v = atof(eq + 1);
            if (!strcmp(a, "angle")) e.angle = v; else if (!strcmp(a, "tilt")) e.tilt = v; else if (!strcmp(a, "ra")) e.ra = v; else if (!strcmp(a, "rb")) e.rb = v;
            else if (!strcmp(a, "z")) e.z = v; else if (!strcmp(a, "crinkle")) e.crinkle = v; else if (!strcmp(a, "steps")) e.steps = (int)v; else if (!strcmp(a, "wedge")) e.wedge = v;
            else { fprintf(stderr, "crush: load: no '%s'\n", a); exit(2); }
        }
        s->e[s->nev++] = e;
    }
}
static void extent(const grid *g, v3 d, float *lo, float *hi)
{
    *lo = 1e30f, *hi = -1e30f;
    for (size_t i = 0, n = (size_t)g->nu * g->nv; i < n; i++) { const float a = dot(ld(g->x, (int)i), d); *lo = fmin2(*lo, a), *hi = fmax2(*hi, a); }
}
/* the plates of an event that begins, laid against the scroll as it is; the number of steps */
static int begin(state *s, const grid *g)
{
    event *e = &s->e[s->ev];
    memset(s->pl, 0, sizeof s->pl), s->travel[0] = s->travel[1] = 0;
    const double a = e->angle * M_PI / 180, ti = e->tilt * M_PI / 180;
    float lo, hi, alo, ahi, zlo, zhi;
    extent(g, V(1, 0, 0), &zlo, &zhi);
    s->zlo = zlo, s->zhi = zhi;
    if (e->kind == SIDE || e->kind == END) {
        const v3 r = V(0, (float)sin(a), (float)cos(a)), z = V(1, 0, 0);
        v3 n = e->kind == SIDE ? r : z, b = e->kind == SIDE ? z : r;
        const v3 n0 = n, b0 = b;
        for (int k = 0; k < 2; k++) {
            const double t = k && e->kind == SIDE ? a + e->wedge * M_PI / 180 : a;
            const v3 m = e->kind == SIDE ? V(0, (float)sin(t), (float)cos(t)) : n0;
            n = unit(add(mul(m, (float)cos(ti)), mul(b0, (float)sin(ti))));
            b = unit(sub(b0, mul(n, dot(b0, n))));
            const v3 along = cross(n, b);
            extent(g, n, &lo, &hi), extent(g, along, &alo, &ahi);
            const float wide = hi - lo;
            if (!k) s->wide = wide, s->over = ahi - alo;
            plate *p = &s->pl[k];
            p->on = 1, p->n = k ? mul(n, -1) : n, p->a = along, p->b = b;
            const float zc = zlo + (float)e->z * (zhi - zlo);
            const v3 mid = e->kind == SIDE ? V(zc, 0, 0) : V(0, 0, 0);
            p->p = add(mad(mid, n, (k ? hi : lo) - dot(mid, n)), mul(along, .5f * (alo + ahi) - dot(mid, along)));
            p->ka = e->ra > 0 ? (float)(1 / e->ra) : 0, p->kb = e->rb > 0 ? (float)(1 / e->rb) : 0;
            p->depth = e->kind == SIDE ? wide : fmin2(wide, 12 + (float)e->z * wide);   /* from the ends: felt near them only, or right through */
            s->travel[k] = .5 * e->amount * wide;
        }
        return (int)ceil(s->travel[0] / opt.push);
    }
    if (e->kind == LEAN) return (int)ceil(e->amount / 180 * M_PI * .25 * (zhi - zlo) / (2 * opt.push));
    if (e->kind == SETTLE) {   /* lying on a plate */
        const v3 n = V(0, (float)sin(a), (float)cos(a));
        extent(g, n, &lo, &hi);
        plate *p = &s->pl[0];
        p->on = 1, p->n = n, p->a = V(0, -n.z, n.y), p->b = V(1, 0, 0), p->p = mul(n, lo), p->depth = hi - lo;
    }
    return 40;
}
/* leaning: along its height the scroll turns by amount x shape(v), v along the sheet; the table is the step from one amount to the next over the height as it is before the step */
static void lean_table(const state *s, const event *e, double a0, double a1, loads *L)
{
    static float tb[2 * NT];
    enum { M = 4096 };
    static double z0[M + 1], z1[M + 1], m0[M + 1], m1[M + 1];
    const double H = s->zhi - s->zlo;
    z0[0] = z1[0] = m0[0] = m1[0] = 0;
    for (int i = 0; i < M; i++) {
        const double q = ((i + .5) / M - e->z) / .18, w = exp(-q * q * q * q);   /* one leaning stretch of about a third of the height */
        const double p0 = a0 * w, p1 = a1 * w;
        z0[i + 1] = z0[i] + H / M * cos(p0), z1[i + 1] = z1[i] + H / M * cos(p1), m0[i + 1] = m0[i] + H / M * sin(p0), m1[i + 1] = m1[i] + H / M * sin(p1);
    }
    const double top = z0[M];
    for (int k = 0, i = 0; k < NT; k++) {
        const double z = top * k / (NT - 1);
        while (i < M - 1 && z0[i + 1] < z) i++;
        const double w = (z - z0[i]) / (z0[i + 1] - z0[i]);
        tb[k] = (float)(z1[i] - z0[i] + w * (z1[i + 1] - z0[i + 1] - z1[i] + z0[i]) - .5 * (z1[M] - z0[M]));
        tb[NT + k] = (float)(m1[i] - m0[i] + w * (m1[i + 1] - m0[i + 1] - m1[i] + m0[i]) - .5 * (m1[M] - m0[M]));
    }
    up(D.lt, tb, 2 * NT);
    const double a = e->angle * M_PI / 180;
    L->lean = 1, L->dz = (float)(top / (NT - 1)), L->zlo = (float)(.5 * (s->zlo + s->zhi) - .5 * top), L->lm = V(0, (float)sin(a), (float)cos(a));
}

/* how much wider the scroll gets for being pressed, so that the way round stays as long: of an ellipse, half axes b (pressed) and a */
static double way(double a, double b) { return 3 * (a + b) - sqrt((3 * a + b) * (a + 3 * b)); }
static double wider(double r0, double b)   /* the a that goes with b when a = b = r0 before */
{
    double lo = r0, hi = 2 * r0;
    for (int i = 0; i < 60; i++) { const double m = .5 * (lo + hi); if (way(m, b) < way(r0, r0)) lo = m; else hi = m; }
    return lo;
}
static const char *ckpt;
static void save(state *s, grid *g)
{
    const int ironing = plain && !s->ev;   /* --iron's rest shape is still being taken on */
    s->o = opt, s->rounds = n_iter;
    get_grid(g);
    char p[1024];
    snprintf(p, sizeof p, "%s.part", ckpt);
    FILE *f = fopen(p, "wb");
    const size_t n = (size_t)g->nu * g->nv;
    const int64_t dim[2] = {g->nu, g->nv};
    int ok = f && fwrite("crushck7", 8, 1, f) == 1 && fwrite(s, sizeof *s, 1, f) == 1 && fwrite(dim, 16, 1, f) == 1 && fwrite(&g->h, 8, 1, f) == 1 && fwrite(g->x, 12, n, f) == n && fwrite(g->t, 4, n, f) == n
        && fwrite(g->t0, 4, n, f) == n && fwrite(g->kap, 8, n, f) == n && fwrite(g->press, 4, n, f) == n && fwrite(g->fl, 1, n, f) == n && fwrite(&ironing, 4, 1, f) == 1 && (!ironing || fwrite(plain, 8, n, f) == n);
    if (f) ok &= !fclose(f);
    remove(ckpt);
    if (!ok || rename(p, ckpt)) fprintf(stderr, "crush: cannot write %s\n", ckpt);
}
static int load(const char *path, state *s, grid *g)
{
    int ironing = 0;
    FILE *f = fopen(path, "rb");
    char m[8];
    int64_t dim[2];
    double h;
    if (!f || fread(m, 8, 1, f) != 1 || memcmp(m, "crushck7", 8) || fread(s, sizeof *s, 1, f) != 1 || s->version != 1 || fread(dim, 16, 1, f) != 1 || fread(&h, 8, 1, f) != 1) return 1;
    galloc(g, (int)dim[0], (int)dim[1], h);
    const size_t n = (size_t)g->nu * g->nv;
    const int ok = fread(g->x, 12, n, f) == n && fread(g->t, 4, n, f) == n && fread(g->t0, 4, n, f) == n && fread(g->kap, 8, n, f) == n && fread(g->press, 4, n, f) == n && fread(g->fl, 1, n, f) == n && fread(&ironing, 4, 1, f) == 1 && (!ironing || ((plain = (float *)malloc(n * 8)) && fread(plain, 8, n, f) == n));
    fclose(f);
    return !ok;
}
static void times(void) { for (int i = 0; i < 32 && spent[i].k; i++) printf("  %-9s %6ld x %8.3f ms, least %8.3f\n", spent[i].k, spent[i].n, 1e3 * spent[i].t / (double)spent[i].n, 1e3 * spent[i].least); }
static void fit(void)
{
    find(0);
    for (int k = 0; k < 2; k++) { RUN(k_fit, D.n, D); RUN(k_copy, D.n, D.t, D.x0, D.n); }
}
/* how much thicker or thinner than the others a place of the sheet is while it is pressed, 1 in the middle. A part of it belongs to the sheet, stretches of some millimetres; the greater part to the place in the roll before it was pressed,
   so that packs of a few turns lie close and the next few loose. It is there while the pile is made, and is divided out when the papyrus is written */
static float *rough, *own;  /* own: the same without --least, which stands for thicker papyrus and not for more air: written with it */
static double least;       /* mm: no two sheets lie nearer than this, middle to middle, before they give */
static double most = 2.4;   /* and no place more than this; but the core and a few patches of some millimetres stay as loose as they were: real scrolls have their open ground there (docs/style-measured.md, sections) */
#define SHEETS .6   /* shares of the two parts of it */
#define PLACES 1.
static double noise3(double x, double y, double z, unsigned s)
{
    const double p[3] = {x, y, z};
    double w[3], r = 0;
    int i[3];
    for (int d = 0; d < 3; d++) { const double f = floor(p[d]), a = p[d] - f; i[d] = (int)f, w[d] = a * a * a * (a * (a * 6 - 15) + 10); }
    for (int k = 0; k < 8; k++) r += (k >> 2 ? w[0] : 1 - w[0]) * (k >> 1 & 1 ? w[1] : 1 - w[1]) * (k & 1 ? w[2] : 1 - w[2]) * rnd2(i[0] + (k >> 2), i[1] + (k >> 1 & 1), s + 7919u * (unsigned)(i[2] + (k & 1)));
    return r;
}
static void uneven(const scr *s, unsigned seed, double most, double least)
{
    const int64_t n = scr_n(s);
    free(rough), rough = (float *)malloc((size_t)n * 4);
    if (!rough) { fprintf(stderr, "crush: no memory\n"); exit(1); }
    const double cy = .5 * (s->h.lo[1] + s->h.hi[1]), cx = .5 * (s->h.lo[2] + s->h.hi[2]), wide = .25 * (s->h.hi[1] - s->h.lo[1] + s->h.hi[2] - s->h.lo[2]);
    for (int64_t i = 0; i < s->h.nu; i++) for (int64_t j = 0; j < s->h.nv; j++) {
        const int64_t k = i * s->h.nv + j;
        const double from = hypot(s->x[3 * k + 1] - cy, s->x[3 * k + 2] - cx) / wide, core = .5 * fmin(1, fmax(0, (.5 - from) / .3)), spot = most < 2.4 ? fmin(1, fmax(0, (noise3(s->x[3 * k] / 12, s->x[3 * k + 1] / 4, s->x[3 * k + 2] / 4, seed ^ 0x3535u) - .42) * 6)) : 0, cap = most + (2.4 - most) * fmax(core, spot);
        const double u = (double)i * s->h.step, v = (double)j * s->h.step, a = (.75 * noise((float)(u / 3.5), (float)(v / 9), seed ^ 0x3131u) + .66 * noise((float)(u / 1.6), (float)(v / 4), seed ^ 0x3232u)) / .42,
            b = (.85 * noise3(s->x[3 * k] / 4, s->x[3 * k + 1] / 1.5, s->x[3 * k + 2] / 1.5, seed ^ 0x3333u) + .53 * noise3(s->x[3 * k] / 9, s->x[3 * k + 1] / 3.5, s->x[3 * k + 2] / 3.5, seed ^ 0x3434u)) / .36;
        rough[k] = (float)fmax(fmax(1.02 / opt.pad, fmax(.75, least / s->t[k])), fmin(cap, exp(opt.uneven * (SHEETS * a + PLACES * b) - .35 * opt.uneven * opt.uneven)));
    }
}
static void spread(const scr *s, unsigned seed)
{
    uneven(s, seed, most, 0);
    if (least > 0) own = rough, rough = 0, uneven(s, seed, most, least); else own = rough;
}
#define TOWARD 20   /* steps over which the sheet takes on its uneven thickness */
static int put_out(const char *path, scr *s, grid *g, const state *S)   /* the finest level as a scroll, without the added ends */
{
    /* the papyrus alone: it has air on its faces now, and gives way only where even so it does not fit */
    get_grid(g);
    for (int64_t i = 0; i < g->nu; i++) for (int64_t j = 0; j < g->nv; j++) {
        const int64_t o = i * g->nv + j;
        g->t[o] = (float)((D.own ? g->t0[o] : g->t[o]) / (opt.pad * (rough && i < s->h.nu && j < s->h.nv ? own[i * s->h.nv + j] : 1)));
    }
    up(D.t, g->t, (size_t)g->nu * g->nv);
    fit(), get_grid(g);
    for (int64_t i = 0; i < s->h.nu; i++) for (int64_t j = 0; j < s->h.nv; j++) {
        const int64_t k = i * s->h.nv + j, o = i * g->nv + j;
        for (int d = 0; d < 3; d++) s->x[3 * k + d] = g->x[3 * o + d] + S->shift[d];
        s->t[k] = g->t[o], s->press[k] = g->press[o];
    }
    const double thick = s->h.thick;
    s->h.thick = thick / opt.pad;
    const int r = scr_save(path, s);
    s->h.thick = thick;
    if (!r) return 0;
    fprintf(stderr, "crush: cannot write %s\n", path);
    return 1;
}
static int usage(void)
{
    fprintf(stderr, "usage: crush IN.scr OUT.scr --seed N [--loads side=.4:angle=30:rb=200:wedge=40,lean=60,shrink=.05:z=.8,end=.03,squeeze=.001,settle=.0005,pocket=.5:z=.08] [--levels 1..3: start at 1, 2, 4 x the point distance]\n"
        "  [--ckpt FILE --every STEPS] [--resume FILE] [--stop STEPS | --seconds S: save, stop, write what there is, exit 3] [--iters N a step] [--rest N at the end] [--push MM a step] [--check: look for crossings after every step]\n"
        "  [--again ROLLED: IN is what crush made of ROLLED with the same --seed, --pad and --uneven; it is pressed on by --loads]\n"
        "  [--iron MM: with --again, the bends it lies in are its rest shape as a mean over so far to either side: waves shorter than that lose their hold, little by little over the steps of the first load]\n"
        "  [--most R: no place of the sheet, but for the core and a few patches, keeps its neighbours more than R times as far off as --pad says (2.4)] [--least MM: none nearer than this before it gives]\n"
        "  [--rigid R: R times as stiff where the sheet lies bent by less than --crease 1/mm (.6): straight runs and few sharp creases]\n"
        "  [--soft S: 1 as papyrus, less is softer] [--floor F: thickness left at most pressure] [--yield K 1/mm] [--mu M] [--wave MM: of the crinkles]\n"
        "  [--pad F: the sheets come in F times as thick as their papyrus (roll --pad F), so far apart do their loosened faces keep them; written is the papyrus. Pockets are drawn too, and --floor is .9]\n"
        "  [--uneven S: that thickness changes from place to place, S the spread of its logarithm; .5 with --pad, else 0]\n"
        "  [--crinkle K: times the crinkles' strength] [--fine F: share of a second, finer crinkle] [--fold 1/mm: the sharpest rest shape kept] [--hard H: the sheet stiffens where it is bent over .5/mm]\n");
    return 2;
}
static int up4(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
int main(int argc, char **argv)
{
    const char *in = 0, *out = 0, *list = 0, *resume = 0, *again = 0;
    double ironed = 0;
    int levels = 1, every = 0, check = 0, stop = 0;
    double soft = 1, seconds = 0;
    state S = {};
    S.version = 1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : 0;
        if (a[0] != '-') { if (!in) in = a; else if (!out) out = a; else return usage(); continue; }
        if (!strcmp(a, "--check")) { check = 1; continue; }
        if (!v) return usage();
        i++;
        if (!strcmp(a, "--seed")) S.seed = strtoull(v, 0, 10); else if (!strcmp(a, "--loads")) list = v; else if (!strcmp(a, "--levels")) levels = atoi(v);
        else if (!strcmp(a, "--ckpt")) ckpt = v; else if (!strcmp(a, "--every")) every = atoi(v); else if (!strcmp(a, "--resume")) resume = v; else if (!strcmp(a, "--again")) again = v; else if (!strcmp(a, "--most")) most = atof(v); else if (!strcmp(a, "--iron")) ironed = atof(v); else if (!strcmp(a, "--least")) least = atof(v); else if (!strcmp(a, "--rigid")) opt.rigid = atof(v); else if (!strcmp(a, "--crease")) opt.crease = atof(v); else if (!strcmp(a, "--stop")) stop = atoi(v);
        else if (!strcmp(a, "--seconds")) seconds = atof(v);
        else if (!strcmp(a, "--iters")) opt.iters = atoi(v); else if (!strcmp(a, "--rest")) opt.rest = atoi(v); else if (!strcmp(a, "--push")) opt.push = atof(v); else if (!strcmp(a, "--soft")) soft = atof(v);
        else if (!strcmp(a, "--floor")) opt.floor = atof(v); else if (!strcmp(a, "--yield")) opt.yield = atof(v); else if (!strcmp(a, "--wave")) opt.wave = atof(v); else if (!strcmp(a, "--mu")) opt.mu = atof(v);
        else if (!strcmp(a, "--fine")) opt.fine = atof(v); else if (!strcmp(a, "--fold")) opt.fold = atof(v); else if (!strcmp(a, "--hard")) opt.hard = atof(v); else if (!strcmp(a, "--crinkle")) opt.crinkle = atof(v); else if (!strcmp(a, "--pad")) opt.pad = atof(v); else if (!strcmp(a, "--uneven")) opt.uneven = atof(v);
        else return usage();
    }
    if (!in || !out || levels < 1 || levels > 4 || !(opt.pad >= 1)) return usage();
    if (opt.uneven < 0) opt.uneven = opt.pad > 1 ? .5 : 0;
    if (opt.floor < 0) opt.floor = opt.pad > 1 ? .9 : .38;   /* loosened papyrus is not pressed thinner than so; bare sheets are */
    opt.kb *= soft, opt.ktw *= soft, opt.p0 *= soft;
    static scr s;
    if (scr_load(in, &s)) { fprintf(stderr, "crush: cannot read %s\n", in); return 1; }
    static scr before;   /* pressed on: as it was rolled, for how uneven it is depends on where a place lay then; written was the papyrus alone */
    if (again) {
        if (scr_load(again, &before) || before.h.nu != s.h.nu || before.h.nv != s.h.nv) { fprintf(stderr, "crush: %s is not what %s was made of\n", again, in); return 1; }
        for (int64_t i = 0, n = scr_n(&s); i < n; i++) s.t[i] = fmax2(s.t[i] * (float)opt.pad, (float)opt.floor * before.t[i]);   /* thinner than pressure makes it only for lack of room (k_fit): without what pushed there the sheet would jump */
    }
    if (scr_n(&s) > 700000000 / 10) { fprintf(stderr, "crush: too many points\n"); return 1; }
    each = getenv("CRUSH_EACH") ? atoi(getenv("CRUSH_EACH")) : 0;
    setenv("MCUDA_SASS", "driver", 0);   /* the driver's compiler: 40 x faster code for k_find_e than mcc 7882bd4's own, about 3 x for the others */
    if (getenv("CRUSH_CELL")) cellx = (float)atof(getenv("CRUSH_CELL"));
    const double t00 = now();
    grid g = {};
    uint8_t *cuts = (uint8_t *)calloc((size_t)scr_n(&s), 1);
    int64_t ncut = 0;
    for (int64_t i = 0; i < s.h.nu - 1; i++) for (int64_t j = 0; j < s.h.nv - 1; j++) if (cut(&s, i * s.h.nv + j)) cuts[i * s.h.nv + j] = SQ_MISSING, ncut++;
    if (ncut) levels = 1; else free(cuts), cuts = 0;
    if (resume) {
        if (load(resume, &S, &g)) { fprintf(stderr, "crush: cannot read %s\n", resume); return 1; }
        opt = S.o, n_iter = S.rounds, device_for(&g);
        if (opt.uneven > 0) spread(again ? &before : &s, (unsigned)(S.seed * 2654435761u + 12345u));
        for (int64_t i = 0; i < S.ev; i++) D.own |= S.e[i].kind == POCKET;
        printf("going on from step %lld\n", (long long)S.done);
    } else {
        for (int d = 0; d < 3; d++) S.shift[d] = (float)(.5 * (s.h.lo[d] + s.h.hi[d]));
        program(&S, list);
        if (opt.uneven > 0 && again) {   /* how thick it lies now, its own unevenness with it; from there it takes on the new one */
            uneven(&before, (unsigned)(S.seed * 2654435761u + 12345u), 2.4, 0);
            for (int64_t i = 0, n = scr_n(&s); i < n; i++) before.press[i] = s.t[i] * rough[i];
        }
        if (opt.uneven > 0) spread(again ? &before : &s, (unsigned)(S.seed * 2654435761u + 12345u));
        for (S.level = levels - 1;; S.level--) {   /* the coarsest start that does not cross itself */
            const int m = 1 << S.level, nu = (int)((s.h.nu - 2) / m) + 2, nv = (int)((s.h.nv - 2) / m) + 2;
            galloc(&g, nu, nv, s.h.step * m);
            for (int i = 0; i < nu; i++) for (int j = 0; j < nv; j++) {   /* past the sheet's end: straight on; cut off again when written */
                const int64_t a = (int64_t)i * m, b = (int64_t)j * m, a1 = a < s.h.nu ? a : s.h.nu - 1, b1 = b < s.h.nv ? b : s.h.nv - 1, k = a1 * s.h.nv + b1, ku = a > a1 ? k - s.h.nv : k, kv = b > b1 ? k - 1 : k;
                const size_t o = (size_t)i * nv + j;
                for (int d = 0; d < 3; d++) g.x[3 * o + d] = s.x[3 * k + d] - S.shift[d] + (float)(a - a1) * (s.x[3 * k + d] - s.x[3 * ku + d]) + (float)(b - b1) * (s.x[3 * k + d] - s.x[3 * kv + d]);
                g.t0[o] = s.t[k] * (rough ? rough[k] : 1), g.t[o] = fmin2(again && rough ? before.press[k] : again ? g.t0[o] : s.t[k], g.t0[o]), g.press[o] = s.press[k];
            }
            mark(&g, cuts, &s, (int)S.level), bends(&g);
            if (ironed > 0) {   /* the bends without their waves: the sheet's rest shape goes over to these little by little */
                const size_t n2 = (size_t)nu * nv * 2;
                float *lies = (float *)malloc(n2 * 4);
                if (!lies) { fprintf(stderr, "crush: no memory\n"); return 1; }
                memcpy(lies, g.kap, n2 * 4), iron(&g, (int)(ironed / g.h + .5)), free(plain), plain = (float *)malloc(n2 * 4), memcpy(plain, g.kap, n2 * 4), memcpy(g.kap, lies, n2 * 4), free(lies);
            }
            device_for(&g), find(1);
            const unsigned bad = cnt(C_MEET);
            printf("level %d: %d x %d points %.2f mm apart, %.2f GB, nearest %.4f mm, %u crossings\n", (int)S.level, g.nu, g.nv, g.h, (double)held / 1e9, u2f(cnt(C_NEAR)), bad);
            if (!bad) break;
            if (!S.level) { fprintf(stderr, "crush: the scroll crosses itself before it is pressed\n"); return 1; }
            gfree(&g);
        }
        S.total = 0;
        /* rough count of steps, for where to refine; steps of an event are fixed when it begins */
        for (int i = 0; i < S.nev; i++) {
            event *e = &S.e[i];
            const double w = fmax(s.h.hi[1] - s.h.lo[1], s.h.hi[2] - s.h.lo[2]), hh = s.h.hi[0] - s.h.lo[0];
            if (!e->steps) e->steps = e->kind == SIDE ? (int)ceil(.5 * e->amount * w / opt.push) : e->kind == END ? (int)ceil(.5 * e->amount * hh / opt.push) : e->kind == LEAN ? (int)ceil(e->amount / 180 * M_PI * .25 * hh / (2 * opt.push)) : e->kind == SHRINK ? (int)ceil(e->amount / .002) : 40;
            if (e->steps < 1) e->steps = 1;
            S.total += e->steps;
            printf("load %d: %s %.4g, angle %.0f, tilt %.1f, radii %.0f %.0f, height %.2f, crinkle %.2f, %d steps\n", i, kname[e->kind], e->amount, e->angle, e->tilt, e->ra, e->rb, e->z, e->crinkle, e->steps);
        }
    }
    fflush(stdout);
    const unsigned seed = (unsigned)(S.seed * 2654435761u + 12345u);
    double t0 = now(), tl = t0;
    int64_t it0 = n_iter, fi0 = 0;
    for (; S.ev < S.nev; S.before += S.e[S.ev].steps, S.ev++, S.step = 0, S.at = 0) {
        event *e = &S.e[S.ev];
        if (!S.step) get_grid(&g), begin(&S, &g);
        float from = 0;
        if (e->kind == POCKET) {   /* z: the share of the sheet that has them */
            if (!D.own) { D.own = 1; if (!S.step) { RUN(k_copy, D.n, D.t0, D.t, D.n); get_grid(&g), middle(&g); } }
            static float q[20001];
            for (int k = 0; k < 20001; k++) q[k] = pocket((float)(k % 141) * 1.37f, (float)(k / 141) * 2.11f, seed ^ 0x9090u);
            qsort(q, 20001, sizeof *q, up4), from = q[(int)(20000 * (1 - fmin2(fmax2((float)e->z, 0), 1)))];
        }
        while (S.at < 1 - 1e-9) {
            /* refine: two levels up at 0, one at 60 %, the finest from 80 % of the steps on */
            while (S.level > 0 && S.before + S.at * e->steps >= (double)S.total * (S.level == 1 ? .8 : S.level == 2 ? .6 : .4)) {
                get_grid(&g), finer(&g), S.level--, mark(&g, cuts, &s, (int)S.level), device_for(&g), find(1);
                printf("level %d: %d x %d points %.2f mm apart, %.2f GB, nearest %.4f mm, %u crossings\n", (int)S.level, g.nu, g.nv, g.h, (double)held / 1e9, u2f(cnt(C_NEAR)), cnt(C_MEET));
            }
            loads L = {};
            const double part = fmin(1. / e->steps, 1 - S.at);
            float want = 1, go = 1;
            memcpy(L.pl, S.pl, sizeof L.pl);
            for (int k = 0; k < NPL; k++) if (L.pl[k].on) {
                L.pl[k].push = (float)(S.travel[k] * part);
                if (e->kind == SIDE) {
                    const double w0 = S.wide - 2 * S.travel[k] * S.at, w1 = w0 - 2 * L.pl[k].push, r0 = way(.5 * S.over, .5 * S.wide) / way(1, 1);
                    L.pl[k].depth = (float)w0;
                    L.pl[k].bulge = (float)(log(wider(r0, .5 * w1) / wider(r0, .5 * w0)) / log(w0 / w1));
                }
                S.pl[k].p = L.pl[k].p;
            }
            if (e->kind == LEAN) lean_table(&S, e, e->amount * M_PI / 180 * S.at, e->amount * M_PI / 180 * (S.at + part), &L);
            if (e->kind == SHRINK) L.shz = (float)(e->amount * e->z * part), L.shr = (float)(e->amount * (1 - .5 * e->z) * part), L.shk = (float)(2 * M_PI / 40), L.shp = (float)(e->angle * M_PI / 90), L.shc = V(.5f * (float)(S.zlo + S.zhi), 0, 0);
            if (rough && S.done < TOWARD) RUN(k_toward, D.n, D.n, D.t, D.t0, 1.f / (float)(TOWARD - S.done));
            if (plain && !S.ev) {
                if (!plain_) take(&plain_, 2 * (size_t)D.n), up(plain_, plain, 2 * (size_t)D.n);
                RUN(k_toward, 2 * D.n, 2 * D.n, D.kap, plain_, 1.f / (float)(e->steps - S.step));
            }
            if (e->kind == POCKET) RUN(k_pocket, D.n, D, seed, (float)e->amount, from, (float)(S.at + part));
            if (e->kind == SQUEEZE) L.squeeze = (float)(e->amount * g.h * g.h / .09);
            if (e->kind == SETTLE) L.g = mul(S.pl[0].n, (float)(-e->amount * g.h * g.h / .09));
            find(0);
            if (e->kind <= SHRINK) {
                zero(C_WARP, 0);
                D.L = L;
                RUN(k_warp, D.n, D, 1, 0);
                const float r = u2f(cnt(C_WARP));
                if (r > 1) want = 1 / r;
                if (want < 1e-3f) want = 0;   /* somewhere two pieces are as near as places are rounded: the map's own rounding could carry them through each other */
                go = fmax2(want, .2f);   /* the plates wait for the map, but not for ever */
                RUN(k_warp, D.n, D, want, 1);
                find(0);
            }
            for (int k = 0; k < NPL; k++) if (S.pl[k].on) S.pl[k].p = L.pl[k].p = mad(S.pl[k].p, S.pl[k].n, L.pl[k].push * go), L.pl[k].push = 0;
            RUN(k_copy, 3 * D.n, D.x0, D.x, 3 * D.n);
            stale = 0;
            float mv = 0;
            float longest = 0;
            for (int m = 0; m < 6; m++) {   /* until no edge is much too long */
                for (int k = 0; k < opt.iters; k++) mv = iterate(&L);
                zero(C_STRETCH, 0);
                RUN(k_stretch, D.n, D);
                longest = u2f(cnt(C_STRETCH));
                if (longest < 1.02f) break;
            }
            RUN(k_yield, D.n, D, seed, (float)(e->crinkle * part * go), (float)opt.wave, (float)opt.fine);
            S.step++, S.done++, S.at += part * go;
            if (S.done % 10 == 0 || check || S.at >= 1 - 1e-9) {
                if (check) find(1);
                const double t = now();
                printf("step %lld, %.0f %%, %s: map %.2f, last move %.4f mm, nearest %.4f mm, longest edge %.3f, %u contacts, %.1f ms a round, %.2f searches a round", (long long)S.done, 100 * (S.before + S.at * e->steps) / (double)S.total, kname[e->kind], want, mv, u2f(cnt(C_NEAR)),
                    longest, cnt(C_CONTACT), 1e3 * (t - tl) / (double)(n_iter - it0), (double)(n_find - fi0) / (double)(n_iter - it0));
                if (check) printf(", %u crossings", cnt(C_MEET));
                printf("\n"), fflush(stdout);
                tl = t, it0 = n_iter, fi0 = n_find;
                if (check && cnt(C_MEET)) return 1;
            }
            if (ckpt && every && S.done % every == 0) save(&S, &g);
            if ((stop && S.done >= stop) || (seconds > 0 && now() - t00 > seconds)) { if (ckpt) save(&S, &g); if (!S.level) put_out(out, &s, &g, &S); times(); printf("stopped at step %lld\n", (long long)S.done); return 3; }
        }
        if (e->kind == POCKET) RUN(k_copy, D.n, D.t, D.t0, D.n);   /* open: what held the turns apart is gone again, and the stretched sheet may go back a little */
    }
    while (S.level > 0) get_grid(&g), finer(&g), S.level--, mark(&g, cuts, &s, (int)S.level), device_for(&g);
    /* nothing presses any more: to rest */
    loads L = {};
    find(0), stale = 0;
    float mv = 0, first = 0;
    int k = 0;
    for (const int most = 4 * opt.rest; k < opt.rest; k++) {
        if (k % 10 == 0) RUN(k_copy, 3 * D.n, D.x0, D.x, 3 * D.n);
        mv = iterate(&L);
        if (!k) first = mv;
        if (k % 10 == 9) RUN(k_yield, D.n, D, seed, 0, (float)opt.wave, (float)opt.fine);
        if (k == opt.rest - 1 && k < most) {   /* longer if an edge is still too long */
            zero(C_STRETCH, 0);
            RUN(k_stretch, D.n, D);
            if (u2f(cnt(C_STRETCH)) > 1.04f) opt.rest += 50;
        }
    }
    printf("rest: longest move %.5f mm at first, %.5f mm after %d rounds\n", first, mv, k);
    if (put_out(out, &s, &g, &S)) return 1;
    times();
    printf("%s: %ld rounds, %ld searches, %.1f s\n", out, n_iter, n_find, now() - t00);
    return 0;
}
