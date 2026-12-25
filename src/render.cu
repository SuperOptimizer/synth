/* render: any box of a scroll (.scr) at any voxel size: the CT a scanner would give and the exact labels. docs/interfaces.md has the files, docs/style.md the look.

   render IN.scr OUTDIR --um 9.6|2.4 --org Z,Y,X --n NZ,NY,NX [--style FILE] [--seed N] [--labels 1] [--ct 1] [--list FILE] [--sub N] [--reach MM] [--tile N]
   --list: more boxes in one run, a line each: OUTDIR Z,Y,X NZ,NY,NX (then OUTDIR, --org and --n are left out)

   How: the scroll's points carry a smooth surface (cubic patches through them). Each patch is cut into small triangles, each triangle swept along the surface's normals into a prism as thick as the sheet, and every
   sample asks which prism it is in and where: that gives u, v and depth. Rays from the sheet's middle find the next sheet on either side; prisms swept on across the gap to it carry the turn there. What no prism
   reaches is filled from its neighbours, and wide hollows from a coarse picture of the whole scroll, which also says what lies outside.
   Everything is a function of the scroll and of the place on one lattice of voxels tied to 0 mm, never of the box asked for: a box cut from a larger one has the same bytes. The origin is therefore rounded to that lattice
   (even voxels). Labels use only + - * / and roots, so that the CPU and the GPU give the same bytes. */
#include <cuda_runtime.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <sys/stat.h>
#include <time.h>
#include "scroll.h"
#include "labels.h"

#define HD static __host__ __device__ __forceinline__
#define DEV static __device__ __forceinline__
typedef unsigned long long u64;
enum { KP = 4, KV = KP + 1, KV2 = KV * KV, NATT = 4 };   /* the rays start from a KV x KV grid on each quad */
enum { Q_CUT_U0 = 256, Q_CUT_V0 = 512, Q_RAGGED = 1024, Q_BAD = 2048 };   /* besides SQ_*: torn at the quad's first edges; not whole; stretched between pieces that have come apart: no sheet there */
#define TOUCH .015f     /* mm: sheets nearer than this touch */
#define LOST .1f        /* mm: how far from the last papyrus a turn can be told where the next sheet is missing */
#define FUSE_FILL .012f /* mm: how far a fused face grows into the gap */

/* ---- small vectors, order z y x ---- */
typedef struct __attribute__((aligned(8))) { float z, y, x; } f3;   /* aligned: mcc passes the first two by one 8-byte load, which a GPU faults on at an odd multiple of 4 (error 716) */
HD f3 F3(float z, float y, float x) { f3 r = {z, y, x}; return r; }
HD f3 add(f3 a, f3 b) { return F3(a.z + b.z, a.y + b.y, a.x + b.x); }
HD f3 sub(f3 a, f3 b) { return F3(a.z - b.z, a.y - b.y, a.x - b.x); }
HD f3 mul(f3 a, float s) { return F3(a.z * s, a.y * s, a.x * s); }
HD f3 mad(f3 a, f3 b, float s) { return F3(a.z + b.z * s, a.y + b.y * s, a.x + b.x * s); }
HD float dot(f3 a, f3 b) { return a.z * b.z + a.y * b.y + a.x * b.x; }
HD f3 cross(f3 a, f3 b) { return F3(a.x * b.y - a.y * b.x, a.z * b.x - a.x * b.z, a.y * b.z - a.z * b.y); }   /* right-handed in x, y, z */
HD float minf(float a, float b) { return a < b ? a : b; }
HD float maxf(float a, float b) { return a > b ? a : b; }
HD float clampf(float a, float lo, float hi) { return a < lo ? lo : a > hi ? hi : a; }
HD int mini(int a, int b) { return a < b ? a : b; }
HD int maxi(int a, int b) { return a > b ? a : b; }
HD float wrapf(float a) { return a - floorf(a + .5f); }   /* to -.5 .. .5 */

/* ---- noise: a function of whole numbers ---- */
HD unsigned mix(unsigned h) { h ^= h >> 16, h *= 0x7feb352du, h ^= h >> 15, h *= 0x846ca68bu, h ^= h >> 16; return h; }
HD unsigned hash3(int a, int b, int c, unsigned s) { return mix(((unsigned)a * 0x9e3779b1u ^ (unsigned)b * 0x85ebca6bu) + (unsigned)c * 0xc2b2ae35u + s * 0x27d4eb2fu); }
HD float unit(unsigned h) { return (float)(h >> 8) * 5.9604644775390625e-8f; }
HD float ease(float f) { return f * f * (3 - 2 * f); }
HD float noise1(double x, unsigned s)
{
    const double i = floor(x);
    const float f = ease((float)(x - i));
    const int a = (int)i;
    return unit(hash3(a, 7, 1, s)) * (1 - f) + unit(hash3(a + 1, 7, 1, s)) * f;
}
HD float noise2(double x, double y, unsigned s)   /* 0 .. 1 */
{
    const double i = floor(x), j = floor(y);
    const float f = ease((float)(x - i)), g = ease((float)(y - j));
    const int a = (int)i, b = (int)j;
    return (unit(hash3(a, b, 2, s)) * (1 - f) + unit(hash3(a + 1, b, 2, s)) * f) * (1 - g) + (unit(hash3(a, b + 1, 2, s)) * (1 - f) + unit(hash3(a + 1, b + 1, 2, s)) * f) * g;
}
HD float noise3(double x, double y, double z, unsigned s)
{
    const double k = floor(z);
    const float f = ease((float)(z - k));
    return noise2(x, y, s + 0x51ed27u * (unsigned)(int)k) * (1 - f) + noise2(x, y, s + 0x51ed27u * (unsigned)((int)k + 1)) * f;
}

/* the same over places in whole 1/64 um, cells of s um: 32-bit arithmetic is exact over a whole scroll where a float is not, and a GPU's doubles are slow */
#define FX 64
HD float cell_of(int x, float s, int *i) { const int c = (int)(s * FX); *i = x / c; return (float)(x - *i * c) / (float)c; }
HD float wave1(int x, float sx, unsigned s) { int i; const float f = ease(cell_of(x, sx, &i)); return unit(hash3(i, 7, 1, s)) * (1 - f) + unit(hash3(i + 1, 7, 1, s)) * f; }
HD float wave2(int x, float sx, int y, float sy, unsigned s)
{
    int i, j;
    const float f = ease(cell_of(x, sx, &i)), g = ease(cell_of(y, sy, &j));
    return (unit(hash3(i, j, 2, s)) * (1 - f) + unit(hash3(i + 1, j, 2, s)) * f) * (1 - g) + (unit(hash3(i, j + 1, 2, s)) * (1 - f) + unit(hash3(i + 1, j + 1, 2, s)) * f) * g;
}
HD float wave3(int x, float sx, int y, float sy, float z, unsigned s)
{
    const float k = floorf(z), f = ease(z - k);
    return wave2(x, sx, y, sy, s + 0x51ed27u * (unsigned)(int)k) * (1 - f) + wave2(x, sx, y, sy, s + 0x51ed27u * (unsigned)((int)k + 1)) * f;
}

/* ---- the surface ---- */
typedef struct {   /* a quad with all that is needed of its surroundings. Corners: (0,0) (1,0) (1,1) (0,1) in (u, v) */
    float o[3];              /* its first corner, mm */
    f3 P[4], U[4], V[4], W[4];   /* from o: place, d/du, d/dv, d2/dudv a quad's side */
    float t[4], ply[4], T[4], occ[4];
    float lo[3], hi[3];      /* from o: the middle surface's box */
    int i, j;
    unsigned q;
    int near;                /* it can reach the box: rays are cast from it */
} quad;
HD void herm(float a, float h[4]) { const float a2 = a * a, a3 = a2 * a; h[0] = 1 - 3 * a2 + 2 * a3, h[1] = 3 * a2 - 2 * a3, h[2] = a - 2 * a2 + a3, h[3] = a3 - a2; }
HD void dherm(float a, float h[4]) { const float a2 = a * a; h[0] = 6 * a2 - 6 * a, h[1] = 6 * a - 6 * a2, h[2] = 1 - 4 * a + 3 * a2, h[3] = 3 * a2 - 2 * a; }
HD f3 patch(const quad *q, const float ha[4], const float hb[4])
{
    f3 r = F3(0, 0, 0);
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
        const int k = i ? 1 + j : 3 * j;
        r = mad(r, q->P[k], ha[i] * hb[j]), r = mad(r, q->U[k], ha[2 + i] * hb[j]), r = mad(r, q->V[k], ha[i] * hb[2 + j]), r = mad(r, q->W[k], ha[2 + i] * hb[2 + j]);
    }
    return r;
}
HD f3 place(const quad *q, float a, float b) { float ha[4], hb[4]; herm(a, ha), herm(b, hb); return patch(q, ha, hb); }
HD f3 normal(const quad *q, float a, float b, float hand)
{
    float ha[4], hb[4], da[4], db[4];
    herm(a, ha), herm(b, hb), dherm(a, da), dherm(b, db);
    const f3 n = cross(patch(q, da, hb), patch(q, ha, db));
    const float l = dot(n, n);
    return l > 1e-20f ? mul(n, hand / sqrtf(l)) : F3(0, 0, 0);
}
HD float bil(const float c[4], float a, float b) { return (c[0] * (1 - a) + c[1] * a) * (1 - b) + (c[3] * (1 - a) + c[2] * a) * b; }

/* what the rays found, per point of the KV x KV grid and side (0 recto, 1 verso): q = 1 / distance to the next middle; g the gap between the faces, mm, -1: nothing within reach;
   p: is there papyrus at the far face, 0 .. 1; E the turn at the far face less the turn here; dph the same for the material's angle, -.5 .. .5. E is NaN where the gap is the core or the outside */
typedef struct { float q, g, E, dph, p; } side;
HD side side_at(const side *s, float a, float b, int w)   /* s: the quad's KV2 x 2 */
{
    float x = a * KP, y = b * KP;
    const int i = mini(maxi((int)floorf(x), 0), KP - 1), j = mini(maxi((int)floorf(y), 0), KP - 1);
    x -= i, y -= j;
    const side *c = s + 2 * (i * KV + j) + w, *d = c + 2 * KV;
    const float w0 = (1 - x) * (1 - y), w1 = x * (1 - y), w2 = x * y, w3 = (1 - x) * y;
    side r;
    r.q = c->q * w0 + d->q * w1 + d[2].q * w2 + c[2].q * w3;
    r.g = c->g < 0 || d->g < 0 || d[2].g < 0 || c[2].g < 0 ? -1 : c->g * w0 + d->g * w1 + d[2].g * w2 + c[2].g * w3;
    r.E = c->E * w0 + d->E * w1 + d[2].E * w2 + c[2].E * w3;
    r.p = c->p * w0 + d->p * w1 + d[2].p * w2 + c[2].p * w3;
    r.dph = c->dph * w0 + d->dph * w1 + d[2].dph * w2 + c[2].dph * w3;
    return r;
}

/* ---- what the programs share ---- */
typedef struct { double s; int o[3], n[3]; } lat;   /* samples at (o + k + .5) s, k < n */
typedef struct {
    const quad *q; const side *sd;
    int K;                 /* small triangles: K x K x 2 a quad */
    float hand, step, thick, seg;   /* seg: prisms are cut to this height, mm */
    unsigned seed;
    int label;             /* 1: also the gaps and the places of missing papyrus */
    const f3 *vt;          /* the small triangles' corners, place and normal, (K+1)^2 a quad, of the quads near the block at work */
    const unsigned *slot;  /* where in vt a quad's are */
} geo;
/* one small triangle, swept along its normals: x = x0 + l1 e1 + l2 e2 + d (n0 + l1 m1 + l2 m2) */
typedef struct { f3 x0, e1, e2, n0, m1, m2, c, nc; float a0, b0, a1, b1, a2, b2, turn; } tri;
DEV tri tri_of(const geo *g, unsigned qi, int m)   /* m = 2 (ia K + ib) + which */
{
    const int K = g->K, ia = (m >> 1) / K, ib = (m >> 1) % K, w = m & 1;
    const float s = 1.f / K;
    const f3 *v = g->vt + (size_t)g->slot[qi] * 2 * (K + 1) * (K + 1), *v0 = v + 2 * (ia * (K + 1) + ib), *v1 = v + 2 * ((ia + 1) * (K + 1) + ib + w), *v2 = v + 2 * ((ia + 1 - w) * (K + 1) + ib + 1);
    tri t;
    t.a0 = ia * s, t.b0 = ib * s, t.a1 = (ia + 1) * s, t.b1 = (ib + w) * s, t.a2 = (ia + 1 - w) * s, t.b2 = (ib + 1) * s;
    t.x0 = v0[0], t.n0 = v0[1], t.e1 = sub(v1[0], t.x0), t.e2 = sub(v2[0], t.x0), t.m1 = sub(v1[1], t.n0), t.m2 = sub(v2[1], t.n0);
    t.c = mad(t.x0, add(t.e1, t.e2), 1 / 3.f), t.nc = mad(t.n0, add(t.m1, t.m2), 1 / 3.f);
    const float l = dot(t.nc, t.nc);
    t.nc = l > 1e-12f ? mul(t.nc, 1 / sqrtf(l)) : F3(0, 0, 0);
    t.turn = dot(cross(t.e1, t.e2), t.nc);
    return t;
}
#define EDGE 1e-3f
HD int solve(const tri *t, f3 p, float *l1, float *l2, float *d)   /* 1: p lies on the triangle's sweep */
{
    float a = 1 / 3.f, b = 1 / 3.f, h = dot(t->nc, sub(p, t->c)), last = 1;
    for (int k = 0; k < 5; k++) {
        const f3 n = mad(mad(t->n0, t->m1, a), t->m2, b), r = sub(p, mad(mad(mad(t->x0, t->e1, a), t->e2, b), n, h));
        const f3 A = mad(t->e1, t->m1, h), B = mad(t->e2, t->m2, h), BC = cross(B, n);
        const float det = dot(A, BC);
        if (!(det * t->turn > 0)) return 0;   /* past the place where the normals meet */
        const float i = 1 / det, da = dot(r, BC) * i, db = dot(A, cross(r, n)) * i, dh = dot(A, cross(B, r)) * i;
        a += da, b += db, h += dh, last = fabsf(da) + fabsf(db);
        if (k == 1 && (a < -3 || b < -3 || a + b > 4)) return 0;
        if (last < 1e-5f) break;
    }
    *l1 = a, *l2 = b, *d = h;
    return last < 1e-2f && a >= -EDGE && b >= -EDGE && a + b <= 1 + EDGE;
}

HD int present(const geo *g, const quad *q, float a, float b, float d)   /* is there papyrus at this place of the quad, d mm from the middle? Broken edges are ragged, each leaf of the sheet on its own */
{
    if (!(q->q & Q_RAGGED)) return 1;
    const double u = ((double)q->i + a) * g->step, v = ((double)q->j + b) * g->step;
    const float e = .5f * noise2(u * 14, v * 14, g->seed + 11) + .3f * noise2(u * 40, v * 40, g->seed + 12) + .2f * noise2(u * 110, v * 110, g->seed + 13) - .5f;
    const float leaf = noise2(u * 5, v * 5, g->seed + 14 + 97u * (unsigned)((int)floorf(d * 40) + 64)) - .5f;   /* leaves of 25 um */
    const float bump = 16 * a * (1 - a) * b * (1 - b), own = q->q & SQ_MISSING ? -.25f : .25f;
    if (bil(q->occ, a, b) + own * bump + .68f * e + .3f * leaf < .5f) return 0;
    const float w = .010f + .03f * (e + .3f) + .02f * leaf;   /* half a crack, mm */
    if (q->q & SQ_CUT_U && (1 - a) * g->step < w) return 0;
    if (q->q & Q_CUT_U0 && a * g->step < w) return 0;
    if (q->q & SQ_CUT_V && (1 - b) * g->step < w) return 0;
    if (q->q & Q_CUT_V0 && b * g->step < w) return 0;
    return 1;
}
HD float grow(const quad *q, const side *s, int w)   /* a fused face reaches into the gap by this, mm */
{
    return q->q & (w ? SQ_FUSED_OUT : SQ_FUSED_IN) && s->g > 0 ? minf(s->g * .5f, FUSE_FILL) : 0;
}

/* ---- finding the prism of every sample ---- */
/* a sample's key: 2 bits class (0 papyrus, 2 a missing sheet's place, 3 gap), 23 bits how far out in the prism, 28 bits quad, 11 bits triangle. The least wins */
#define NOKEY (~0ull)
typedef struct { unsigned q, m; int s; } item;   /* s: which piece of the height, times 4, plus 0 sheet, 1 gap on the recto side, 2 on the verso side */
HD void prism_box(const tri *t, float d0, float d1, float lo[3], float hi[3])
{
    lo[0] = lo[1] = lo[2] = 1e30f, hi[0] = hi[1] = hi[2] = -1e30f;
    for (int k = 0; k < 6; k++) {
        const int c = k >> 1;
        const f3 x = c == 0 ? t->x0 : add(t->x0, c == 1 ? t->e1 : t->e2), n = c == 0 ? t->n0 : add(t->n0, c == 1 ? t->m1 : t->m2), p = mad(x, n, k & 1 ? d1 : d0);
        lo[0] = minf(lo[0], p.z), lo[1] = minf(lo[1], p.y), lo[2] = minf(lo[2], p.x), hi[0] = maxf(hi[0], p.z), hi[1] = maxf(hi[1], p.y), hi[2] = maxf(hi[2], p.x);
    }
}
HD int cell_range(const lat *L, const quad *q, const float lo[3], const float hi[3], int a[3], int b[3])   /* the lattice's samples in a box, not cut to the lattice's own ends; 0: none inside it */
{
    int in = 1;
    for (int d = 0; d < 3; d++) {
        a[d] = (int)ceil(((double)q->o[d] + lo[d]) / L->s - .5 - 1e-3), b[d] = (int)floor(((double)q->o[d] + hi[d]) / L->s - .5 + 1e-3);
        in &= a[d] <= b[d] && b[d] >= L->o[d] && a[d] < L->o[d] + L->n[d];
    }
    return in;
}
__global__ void k_cull(geo g, lat L, int nq, unsigned *out, unsigned *cnt, unsigned *slot)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nq) return;
    const quad *q = g.q + k;
    if (!q->near || (!g.label && q->q & SQ_MISSING && !(q->q & Q_RAGGED)) || q->q & Q_BAD) return;
    float r = 0;
    for (int c = 0; c < 4; c++) r = maxf(r, .5f * (q->t[c] + q->ply[c]));
    r += FUSE_FILL;
    if (g.label) { float m = 0; for (int c = 0; c < 2 * KV2; c++) { const float e = g.sd[(size_t)k * 2 * KV2 + c].g; m = maxf(m, e < 0 ? .25f : e); } r += m; }
    float lo[3], hi[3];
    int a[3], b[3];
    for (int d = 0; d < 3; d++) lo[d] = q->lo[d] - r, hi[d] = q->hi[d] + r;
    if (cell_range(&L, q, lo, hi, a, b)) { const unsigned at = atomicAdd(cnt, 1u); out[at] = (unsigned)k, slot[k] = at; }
}
__global__ void k_verts(geo g, const unsigned *list, unsigned n, f3 *vt)
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int V = g.K + 1;
    if (k >= (size_t)n * V * V) return;
    const quad *q = g.q + list[k / (V * V)];
    const int m = (int)(k % (V * V));
    const float a = (float)(m / V) / g.K, b = (float)(m % V) / g.K;
    vt[2 * k] = place(q, a, b), vt[2 * k + 1] = normal(q, a, b, g.hand);
}
__global__ void k_items(geo g, lat L, const unsigned *list, unsigned n, item *out, unsigned *cnt)   /* out NULL: only counts */
{
    const u64 k = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned per = 2u * g.K * g.K;
    if (k >= (u64)n * per) return;
    const unsigned qi = list[k / per], m = (unsigned)(k % per);
    const quad *q = g.q + qi;
    const side *sd = g.sd + (size_t)qi * 2 * KV2;
    const tri t = tri_of(&g, qi, (int)m);
    const float a[3] = {t.a0, t.a1, t.a2}, b[3] = {t.b0, t.b1, t.b2};
    float h = 0, top[2] = {0, 0};
    int none[2] = {0, 0};
    for (int c = 0; c < 3; c++) {
        const float hc = .5f * (bil(q->t, a[c], b[c]) + bil(q->ply, a[c], b[c]));
        h = maxf(h, hc);
        for (int w = 0; w < 2; w++) { const side s = side_at(sd, a[c], b[c], w); if (s.g < 0) none[w] = 1; top[w] = maxf(top[w], hc + s.g); }
    }
    h += FUSE_FILL;
    for (int kind = 0; kind < (g.label && !(q->q & SQ_FLAKE) ? 3 : 1); kind++) {
        /* the height of the prism from d0 to d1, cut into pieces; the same pieces whatever the box */
        float d0 = -h, d1 = h;
        if (kind) {
            const int w = kind - 1;
            const float e = none[w] ? h + .25f : top[w] * 1.001f + 1e-4f;
            float hl = 1e30f;
            for (int c = 0; c < 3; c++) hl = minf(hl, .5f * (bil(q->t, a[c], b[c]) + bil(q->ply, a[c], b[c])));
            if (w) d0 = hl, d1 = e; else d0 = -e, d1 = -hl;
        }
        const int s0 = (int)floorf(d0 / g.seg), s1 = (int)floorf(d1 / g.seg);
        for (int s = s0; s <= s1; s++) {
            float lo[3], hi[3];
            int ca[3], cb[3];
            prism_box(&t, maxf(d0, s * g.seg), minf(d1, (s + 1) * g.seg), lo, hi);
            if (!cell_range(&L, q, lo, hi, ca, cb)) continue;
            const unsigned at = atomicAdd(cnt, 1u);
            if (out) { item e; e.q = qi, e.m = m, e.s = s * 4 + kind; out[at] = e; }
        }
    }
}
DEV u64 key_of(unsigned cls, float f, unsigned q, unsigned m) { return (u64)cls << 62 | (u64)(unsigned)(clampf(f, 0, 1) * 8388607.f) << 39 | (u64)q << 11 | m; }
__global__ void k_rast(geo g, lat L, const item *it, unsigned n, u64 *key)
{
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const item e = it[k];
    const quad *q = g.q + e.q;
    const side *sd = g.sd + (size_t)e.q * 2 * KV2;
    const tri t = tri_of(&g, e.q, (int)e.m);
    const int kind = e.s & 3, s = e.s >> 2;
    float lo[3], hi[3];
    int a[3], b[3];
    prism_box(&t, s * g.seg, (s + 1) * g.seg, lo, hi);
    if (!cell_range(&L, q, lo, hi, a, b)) return;
    const float sp = (float)L.s;
    const f3 p0 = F3((float)((a[0] + .5) * L.s - q->o[0]), (float)((a[1] + .5) * L.s - q->o[1]), (float)((a[2] + .5) * L.s - q->o[2]));
    for (int z = maxi(a[0], L.o[0]); z <= mini(b[0], L.o[0] + L.n[0] - 1); z++) for (int y = maxi(a[1], L.o[1]); y <= mini(b[1], L.o[1] + L.n[1] - 1); y++) for (int x = maxi(a[2], L.o[2]); x <= mini(b[2], L.o[2] + L.n[2] - 1); x++) {
        const f3 p = F3(p0.z + (z - a[0]) * sp, p0.y + (y - a[1]) * sp, p0.x + (x - a[2]) * sp);
        float l1, l2, d;
        if (!solve(&t, p, &l1, &l2, &d)) continue;
        const float l0 = 1 - l1 - l2, qa = clampf(l0 * t.a0 + l1 * t.a1 + l2 * t.a2, 0, 1), qb = clampf(l0 * t.b0 + l1 * t.b1 + l2 * t.b2, 0, 1);
        const int w = d > 0;
        const float h = .5f * (bil(q->t, qa, qb) + bil(q->ply, qa, qb)), ad = fabsf(d);
        const side sa = side_at(sd, qa, qb, w);
        const float hx = h + grow(q, &sa, w);
        u64 kk;
        if (ad <= hx) {
            if (kind) continue;
            const int pr = present(&g, q, qa, qb, d);
            if (!pr && !g.label) continue;
            kk = key_of(pr ? 0 : 2, ad / hx * .999f, e.q, e.m);
        } else {
            if (kind != 1 + w) continue;
            if (sa.g < 0 ? ad > h + .25f : ad > h + sa.g * 1.001f + 1e-4f) continue;
            kk = key_of(3, (ad - h) * .125f, e.q, e.m);
        }
        atomicMin(&key[((size_t)(z - L.o[0]) * L.n[1] + (y - L.o[1])) * L.n[2] + (x - L.o[2])], kk);
    }
}
typedef struct { const quad *q; const side *sd; float a, b, d, h; f3 n; } hit;   /* where a sample is */
DEV int hit_of(const geo *g, const lat *L, u64 key, int z, int y, int x, hit *h)
{
    if (key == NOKEY) return 0;
    const unsigned qi = (unsigned)(key >> 11) & 0xfffffffu, m = (unsigned)key & 2047u;
    const quad *q = g->q + qi;
    const tri t = tri_of(g, qi, (int)m);
    const f3 p = F3((float)((z + .5) * L->s - q->o[0]), (float)((y + .5) * L->s - q->o[1]), (float)((x + .5) * L->s - q->o[2]));
    float l1 = 0, l2 = 0, d = 0;
    if (!solve(&t, p, &l1, &l2, &d)) { if (!(l1 > -.1f && l2 > -.1f && l1 + l2 < 1.1f)) return 0; }
    const float l0 = 1 - l1 - l2;
    h->q = q, h->sd = g->sd + (size_t)qi * 2 * KV2, h->a = clampf(l0 * t.a0 + l1 * t.a1 + l2 * t.a2, 0, 1), h->b = clampf(l0 * t.b0 + l1 * t.b1 + l2 * t.b2, 0, 1), h->d = d;
    h->h = .5f * (bil(q->t, h->a, h->b) + bil(q->ply, h->a, h->b));
    const f3 n = mad(mad(t.n0, t.m1, l1), t.m2, l2);
    const float l = dot(n, n);
    h->n = l > 1e-12f ? mul(n, 1 / sqrtf(l)) : t.nc;
    return 1;
}

/* ---- rays from a sheet to its neighbours ---- */
typedef struct { const unsigned *start, *idx; float lo[3]; int n[3]; float cell; } grid;   /* which quads lie in which cell */
__global__ void k_points(geo g, int nq, f3 *pt)   /* the KV x KV points of each quad, from its own corner */
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nq * KV2) return;
    pt[k] = place(g.q + k / KV2, (float)(k % KV2 / KV) / KP, (float)(k % KV) / KP);
}
DEV int ray_quad(const geo *g, const f3 *pt, unsigned qi, f3 org, const float oo[3], f3 dir, float *best, float *Tb, float *hb, float *side_b, float *cosb, float *there)
{
    const quad *q = g->q + qi;
    const f3 o = F3(org.z + (oo[0] - q->o[0]), org.y + (oo[1] - q->o[1]), org.x + (oo[2] - q->o[2]));
    float t0 = 0, t1 = *best;
    const float od[3] = {o.z, o.y, o.x}, dd[3] = {dir.z, dir.y, dir.x};
    for (int d = 0; d < 3; d++) {
        if (fabsf(dd[d]) < 1e-9f) { if (od[d] < q->lo[d] - 1e-4f || od[d] > q->hi[d] + 1e-4f) return 0; continue; }
        const float i = 1 / dd[d], a = (q->lo[d] - 1e-4f - od[d]) * i, b = (q->hi[d] + 1e-4f - od[d]) * i;
        t0 = maxf(t0, minf(a, b)), t1 = minf(t1, maxf(a, b));
    }
    if (t0 > t1) return 0;
    const f3 *c = pt + (size_t)qi * KV2;
    int found = 0;
    for (int m = 0; m < 2 * KP * KP; m++) {
        const int ia = (m >> 1) / KP, ib = (m >> 1) % KP, w = m & 1;
        const f3 x0 = c[ia * KV + ib], e1 = sub(c[(ia + 1) * KV + ib + w], x0), e2 = sub(c[(ia + 1 - w) * KV + ib + 1], x0);
        const f3 pv = cross(dir, e2);
        const float det = dot(e1, pv);
        if (fabsf(det) < 1e-14f) continue;
        const float i = 1 / det;
        const f3 tv = sub(o, x0), qv = cross(tv, e1);
        const float u = dot(tv, pv) * i, v = dot(dir, qv) * i, t = dot(e2, qv) * i;
        if (u < -1e-4f || v < -1e-4f || u + v > 1 + 1e-4f || t < 0 || t >= *best) continue;
        const float a = (ia + u + (w ? 0 : v)) / KP, b = (ib + v + (w ? u : 0)) / KP;
        const f3 n = cross(e1, e2);
        const float l = dot(n, n), cs = l > 0 ? dot(n, dir) * g->hand / sqrtf(l) : 0;
        *best = t, *Tb = bil(q->T, a, b), *hb = .5f * (bil(q->t, a, b) + bil(q->ply, a, b)), *side_b = cs > 0 ? -1.f : 1.f, *cosb = fabsf(cs), *there = q->q & SQ_MISSING ? 0.f : 1.f, found = 1;   /* going with its normal: meets its recto */
    }
    return found;
}
__global__ void k_rays(geo g, grid G, const f3 *pt, int nq, float reach, float Tend, side *out)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nq * KV2) return;
    const int qi = k / KV2;
    const quad *q = g.q + qi;
    side r[2];
    const float a = (float)(k % KV2 / KV) / KP, b = (float)(k % KV) / KP;
    const float h = .5f * (bil(q->t, a, b) + bil(q->ply, a, b)), T = bil(q->T, a, b), def = 1 / (2.3f * h + 1e-6f);
    int have[2] = {0, 0};
    for (int w = 0; w < 2; w++) {
        r[w].q = def, r[w].g = -1, r[w].E = 0, r[w].dph = 0, r[w].p = 1;
        if (!q->near || q->q & (SQ_FLAKE | Q_BAD)) continue;
        const f3 dir = mul(normal(q, a, b, g.hand), w ? 1.f : -1.f), org = mad(pt[k], dir, .5f * h);
        if (dot(dir, dir) < .5f) continue;
        const float od[3] = {org.z + (q->o[0] - G.lo[0]), org.y + (q->o[1] - G.lo[1]), org.x + (q->o[2] - G.lo[2])}, dd[3] = {dir.z, dir.y, dir.x};
        int c[3], st[3];
        float next[3], inc[3];
        for (int d = 0; d < 3; d++) {
            c[d] = (int)floorf(od[d] / G.cell), st[d] = dd[d] > 0 ? 1 : -1;
            const float i = fabsf(dd[d]) > 1e-9f ? 1 / dd[d] : 1e30f;
            inc[d] = fabsf(G.cell * i), next[d] = fabsf(dd[d]) > 1e-9f ? ((c[d] + (dd[d] > 0)) * G.cell - od[d]) * i : 1e30f;
        }
        float best = reach, Tb = 0, hb = 0, sb = 0, cb = 1, at = 0, there = 1;
        int found = 0;
        while (at <= best) {
            if (c[0] >= 0 && c[1] >= 0 && c[2] >= 0 && c[0] < G.n[0] && c[1] < G.n[1] && c[2] < G.n[2]) {
                const size_t ci = ((size_t)c[0] * G.n[1] + c[1]) * G.n[2] + c[2];
                for (unsigned e = G.start[ci]; e < G.start[ci + 1]; e++) if (G.idx[e] != (unsigned)qi) found |= ray_quad(&g, pt, G.idx[e], org, q->o, dir, &best, &Tb, &hb, &sb, &cb, &there);
            }
            const int d = next[0] < next[1] ? (next[0] < next[2] ? 0 : 2) : next[1] < next[2] ? 1 : 2;
            at = next[d], next[d] += inc[d], c[d] += st[d];
        }
        if (!found) continue;
        have[w] = 1;
        const float D = best + .5f * h, hf = hb / maxf(cb, .3f);   /* a leaning neighbour's face is met earlier */
        r[w].q = 1 / D, r[w].g = maxf(D - h - hf, 0);
        r[w].E = Tb - T + sb * minf(hf / D, .5f), r[w].dph = wrapf(Tb - T), r[w].p = there;
        if (r[w].g > TOUCH && ((!w && sb < 0 && T < 1 && Tb < 1) || (w && sb > 0 && T > Tend - 1 && Tb > Tend - 1))) r[w].E = NAN, r[w].dph = NAN;   /* across the core; or outside, from one bulge of the last turn to the next */
    }
    if (!have[0] && have[1]) r[0].q = r[1].q;
    if (!have[1] && have[0]) r[1].q = r[0].q;
    out[2 * k] = r[0], out[2 * k + 1] = r[1];
}

/* ---- labels ---- */
enum { L_NONE, L_SHEET, L_GAP, L_VOID, L_WIDE };   /* nothing known; papyrus or its place; a gap with a turn; no turn here; a gap wider than the rays reach */
typedef struct { float *T, *ph, *uv, *w; int8_t *n; uint8_t *m, *see, *st; float *g; } lab;   /* g: how much the turn should change from here to the next cell along the normal */
typedef struct { const float *T, *ph, *in, *core; int o[3], n[3]; double cell; } crude;   /* the coarse picture of the whole scroll, a cut of it; ph: the material's angle 0 .. 1 */
HD float tell(const side *s, const quad *q, int w, float um, float h)   /* what contrast the face on this side has to the next sheet, 0 .. 1 */
{
    if (s->g < 0) return 1;
    const float v = um * 1e-3f, gap = s->g / (s->g + .5f * v), D = 1 / maxf(s->q, 1e-3f);
    if (q->q & (w ? SQ_FUSED_OUT : SQ_FUSED_IN) && s->g < 2 * FUSE_FILL) return 0;
    const float layers = .2f * clampf(h / (6 * v), 0, 1);   /* pressed together, the two layers' different grain still tells a little */
    return clampf(gap + layers * (1 - gap), 0, 1) * clampf((D / v - 2) / 5, 0, 1);
}
__global__ void k_label(geo g, lat L, const u64 *key, lab o, float um, float Tend)
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)L.n[0] * L.n[1] * L.n[2]) return;
    const int x = (int)(k % L.n[2]), y = (int)(k / L.n[2] % L.n[1]), z = (int)(k / L.n[2] / L.n[1]);
    hit h;
    const unsigned cls = (unsigned)(key[k] >> 62);
    float T = NAN, ph = NAN, U = NAN, V = NAN, W = NAN, se = 0, dT = 0;
    int m = 0, st = L_NONE;
    f3 n = F3(0, 0, 0);
    if (hit_of(&g, &L, key[k], L.o[0] + z, L.o[1] + y, L.o[2] + x, &h)) {
        const quad *q = h.q;
        const float Tm = bil(q->T, h.a, h.b), kn = floorf(Tm), fr = Tm - kn;
        const int w = h.d > 0;
        const side s = side_at(h.sd, h.a, h.b, w);
        n = h.n, dT = s.q * (float)L.s;
        if (cls == 3) {
            if (s.g < 0) st = (w ? Tm > Tend - 1 : Tm < 1) ? L_VOID : L_WIDE;
            else if (s.E != s.E) st = L_VOID;
            else {
                const float f0 = (w ? 1.f : -1.f) * minf(h.h * s.q, .5f), r = s.g > 1e-6f ? clampf((fabsf(h.d) - h.h) / s.g, 0, 1) : .5f, up = f0 + (s.E - f0) * r;
                float fi = fr + r * s.dph, k1 = kn;
                if (fi >= 1) fi -= 1, k1 += 1;
                if (fi < 0) fi += 1, k1 -= 1;
                /* T = ph + angle: the angle goes over from this sheet's to the next one's */
                T = Tm + up, ph = T - fi, st = L_GAP, se = tell(&s, q, w, um, h.h);
                (void)k1;
                /* where a sheet is lost nothing says how far on the turn is: only close to the one that is left */
                const float on = present(&g, q, h.a, h.b, w ? h.h : -h.h) ? 1.f : 0.f, off = fabsf(h.d) - h.h;
                if (on * s.p < .999f) se *= maxf(on * clampf(1 - off / LOST, 0, 1), s.p * clampf(1 - (s.g - off) / LOST, 0, 1));
            }
        } else {
            const side s2 = side_at(h.sd, h.a, h.b, !w);
            const float ply = bil(q->ply, h.a, h.b), t = bil(q->t, h.a, h.b), ad = fabsf(h.d), lean = clampf(ad / h.h, 0, 1), up = (w ? 1.f : -1.f) * minf(ad * s.q, .5f);
            const int air = ply > 0 && ad < .5f * ply;
            const side *in = w ? &s2 : &s, *ou = w ? &s : &s2;
            st = L_SHEET;
            if (q->q & SQ_FLAKE) m |= LM_FLAKE; else T = Tm + up, ph = kn + up;
            if (cls == 2) m |= LM_MISSING;
            else {
                if (!air) m |= LM_SHEET, U = (float)(((double)q->i + h.a) * g.step), V = (float)(((double)q->j + h.b) * g.step), W = (w ? 1.f : -1.f) * clampf((ad - .5f * ply) / maxf(t, 1e-6f), 0, .5f);
                if (ply > 2e-3f) m |= LM_PARTED;
                if (!air && in->g >= 0 && in->g < TOUCH) m |= LM_TOUCH_IN;
                if (!air && ou->g >= 0 && ou->g < TOUCH) m |= LM_TOUCH_OUT;
                if (!air && ((q->q & SQ_FUSED_IN && in->g >= 0 && in->g <= 2 * FUSE_FILL) || (q->q & SQ_FUSED_OUT && ou->g >= 0 && ou->g <= 2 * FUSE_FILL))) m |= LM_FUSED;
                if (q->q & SQ_CRUSHED) m |= LM_CRUSHED;
                const float a = tell(&s, q, w, um, h.h), b = tell(&s2, q, !w, um, h.h);
                se = (a * (1 + lean) + b * (1 - lean)) * .5f * (1 - .4f * clampf(ply / .05f, 0, 1));
            }
        }
    }
    o.g[k] = dT, o.T[k] = T, o.ph[k] = ph, o.uv[2 * k] = U, o.uv[2 * k + 1] = V, o.w[k] = W, o.m[k] = (uint8_t)m, o.see[k] = (uint8_t)(clampf(se, 0, 1) * 255 + .5f), o.st[k] = (uint8_t)st;
    o.n[3 * k] = (int8_t)floorf(n.z * 127 + .5f), o.n[3 * k + 1] = (int8_t)floorf(n.y * 127 + .5f), o.n[3 * k + 2] = (int8_t)floorf(n.x * 127 + .5f);
}
DEV int crude_at(const crude *c, const lat *L, int z, int y, int x, float *T, float *fi)   /* 1: a turn; 0: outside or the core */
{
    const int p[3] = {L->o[0] + z, L->o[1] + y, L->o[2] + x};
    int i[3];
    float f[3];
    for (int d = 0; d < 3; d++) {
        const double at = (p[d] + .5) * L->s / c->cell - .5, fl = floor(at);
        i[d] = mini(maxi((int)fl - c->o[d], 0), c->n[d] - 2), f[d] = clampf((float)(at - fl), 0, 1);
    }
    float sT = 0, sw = 0, in = 0, core = 0, f0 = 0, sf = 0;
    for (int k = 0; k < 8; k++) {
        const size_t j = ((size_t)(i[0] + (k >> 2)) * c->n[1] + i[1] + (k >> 1 & 1)) * c->n[2] + i[2] + (k & 1);
        const float w = (k >> 2 ? f[0] : 1 - f[0]) * (k >> 1 & 1 ? f[1] : 1 - f[1]) * (k & 1 ? f[2] : 1 - f[2]) + 1e-6f;
        in += w * c->in[j], core += w * c->core[j];
        if (c->T[j] == c->T[j]) { if (sw == 0) f0 = c->ph[j]; sT += w * c->T[j], sf += w * wrapf(c->ph[j] - f0), sw += w; }
    }
    if (in < .65f || core > .35f || sw == 0) return 0;
    float a = f0 + sf / sw;
    a -= floorf(a);
    *T = sT / sw, *fi = a;
    return 1;
}
__global__ void k_crude(lat L, crude c, lab o, int last)   /* first: what lies outside; last: the turn of what is still open */
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)L.n[0] * L.n[1] * L.n[2] || (o.st[k] != L_NONE && o.st[k] != L_WIDE)) return;
    float T, fi;
    if (!crude_at(&c, &L, (int)(k / L.n[2] / L.n[1]), (int)(k / L.n[2] % L.n[1]), (int)(k % L.n[2]), &T, &fi)) o.st[k] = L_VOID;
    else if (last || o.st[k] == L_WIDE) o.T[k] = T, o.ph[k] = T - fi, o.st[k] = L_GAP, o.see[k] = 0;   /* a guess across a wide hollow, not to be asked for */
}
__global__ void k_spread(lat L, lab o, const float *T, const float *ph, const uint8_t *st, int stride)   /* stride 0: cells with nothing known take their neighbours' mean. Else gap cells go to the mean of what
   lies `stride` cells away along each axis, or of the sheet that comes before that, by the distances: the turn runs evenly between the faces, without the steps between the patches of single rays */
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)L.n[0] * L.n[1] * L.n[2]) return;
    o.T[k] = T[k], o.ph[k] = ph[k], o.st[k] = st[k];
    if (st[k] != (stride ? L_GAP : L_NONE)) return;
    const int x = (int)(k % L.n[2]), y = (int)(k / L.n[2] % L.n[1]), z = (int)(k / L.n[2] / L.n[1]);
    if (stride) {
        float s = 0, sw = 0;
        for (int d = 0; d < 3; d++) {
            float v[2], r[2];
            for (int e = 0; e < 2; e++) {
                int a = 0;
                size_t j = k;
                for (a = 1; a <= stride; a++) {
                    const int t = e ? a : -a, zz = z + (d == 0 ? t : 0), yy = y + (d == 1 ? t : 0), xx = x + (d == 2 ? t : 0);
                    if (zz < 0 || yy < 0 || xx < 0 || zz >= L.n[0] || yy >= L.n[1] || xx >= L.n[2]) return;
                    j = ((size_t)zz * L.n[1] + yy) * L.n[2] + xx;
                    if ((st[j] != L_SHEET && st[j] != L_GAP) || T[j] != T[j]) return;   /* next to the outside, the core or a flake: as it is */
                    if (st[j] == L_SHEET) break;
                }
                v[e] = T[j], r[e] = (float)mini(a, stride);
            }
            const float w = 2 / (r[0] + r[1]);
            s += w * (v[0] / r[0] + v[1] / r[1]), sw += w * (1 / r[0] + 1 / r[1]);
        }
        const float d = (s / sw - T[k]) * .7f;
        o.T[k] = T[k] + d, o.ph[k] = ph[k] + d;
        return;
    }
    const int dz[6] = {-1, 1, 0, 0, 0, 0}, dy[6] = {0, 0, -1, 1, 0, 0}, dx[6] = {0, 0, 0, 0, -1, 1};
    float sT = 0, sf = 0, f0 = 0;
    int c = 0, se = 255;
    size_t from = k;
    for (int e = 0; e < 6; e++) {
        const int a = z + dz[e], b = y + dy[e], d = x + dx[e];
        if (a < 0 || b < 0 || d < 0 || a >= L.n[0] || b >= L.n[1] || d >= L.n[2]) continue;
        const size_t j = ((size_t)a * L.n[1] + b) * L.n[2] + d;
        if ((st[j] != L_SHEET && st[j] != L_GAP) || T[j] != T[j]) continue;
        const float fj = T[j] - ph[j];
        if (!c) f0 = fj, from = j;
        sT += T[j], sf += wrapf(fj - f0), se = mini(se, o.see[j]), c++;
    }
    if (!c) return;
    float a = f0 + sf / c;
    a -= floorf(a);
    o.T[k] = sT / c, o.ph[k] = o.T[k] - a, o.st[k] = L_GAP, o.see[k] = (uint8_t)se, o.g[k] = o.g[from];
    for (int e = 0; e < 3; e++) o.n[3 * k + e] = o.n[3 * from + e];   /* settled before this round: only open cells are written */
}
__global__ void k_steps(lat L, lab a, uint8_t *see)   /* where the turn still jumps (beside sharp folds the same place has two answers) it cannot be told */
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)L.n[0] * L.n[1] * L.n[2]) return;
    see[k] = a.see[k];
    if (a.T[k] != a.T[k]) return;
    const int p[3] = {(int)(k / L.n[2] / L.n[1]), (int)(k / L.n[2] % L.n[1]), (int)(k % L.n[2])};
    const size_t by[3] = {(size_t)L.n[1] * L.n[2], (size_t)L.n[2], 1};
    for (int d = 0; d < 3; d++) for (int e = -1; e <= 1; e += 2) {
        if (p[d] + e < 0 || p[d] + e >= L.n[d]) continue;
        const size_t j = e < 0 ? k - by[d] : k + by[d];
        if (a.T[j] == a.T[j] && fabsf(a.T[j] - a.T[k]) > .1f + 2 * maxf(a.g[k], a.g[j])) see[k] = 0;
    }
}
__global__ void k_cut(lat L, int pad, int nz, int ny, int nx, lab a, lab b)   /* without the margin */
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)nz * ny * nx) return;
    const int x = (int)(k % nx), y = (int)(k / nx % ny), z = (int)(k / nx / ny);
    const size_t j = ((size_t)(z + pad) * L.n[1] + y + pad) * L.n[2] + x + pad;
    b.T[k] = a.T[j], b.ph[k] = a.ph[j], b.uv[2 * k] = a.uv[2 * j], b.uv[2 * k + 1] = a.uv[2 * j + 1], b.w[k] = a.w[j], b.m[k] = a.m[j], b.see[k] = a.see[j];
    for (int e = 0; e < 3; e++) b.n[3 * k + e] = a.n[3 * j + e];
}

/* ---- the material: density at a place of the sheet, 1: solid papyrus ---- */
#define STYLE(X) /* the defaults at 9.6 um and at 2.4 um: the middles of the fitted styles of docs/style-measured.md, none of a scroll of the ladder */ \
    X(um, 0, 0) X(cell_long, 100, 85) X(cell_wide, 30, 25) X(cell_high, 15, 16) X(wall, 3.5, 3.5) X(hollow, .56, .6) X(fuzz, .32, .32) X(fibre_pitch, 260, 260) X(fibre_radius, 34, 34) X(fibre_dense, 1.04, 1) \
    X(strip_wide, 14000, 14000) X(slit, .6, .6) X(slit_open, 30, 30) X(rough, 12, 12.8) X(uneven, .12, .12) X(grain_rate, 73, 20) X(grain_size, 14, 14) X(grain_dense, 3, 3) \
    X(blur, .88, 1.84) X(fringe, .9, .46) X(fringe_wide, 1.45, 2.25) X(noise, 1.6, 3.8) X(noise_sheet, 5.3, 11.6) X(noise_wide, 2, 2.46) X(ring, .7, .7) X(drift, 3, 3) X(drift_mm, 8, 8) \
    X(air, 58, 42) X(sheet, 170, 172) X(mask_mm, 1.5, 1.5)
#define X(k, d, e) float k;
typedef struct { STYLE(X) } style;
#undef X
DEV float cells(int ia, float A, int ib, float B, float C, float sa, float sb, float sc, float hollow, float wall, float fine, unsigned seed)   /* hollow cells: ia + A, ib + B, C: the place counted in cells, sa sb sc their sizes in um as pressed */
{
    const int ic = (int)floorf(C);
    const f3 p = F3(A, B, C - ic);
    float d1 = 1e9f, d2 = 1e9f;
    f3 p1 = F3(0, 0, 0), p2 = p1;
    unsigned h1 = 0;
    for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int c = -1; c <= 1; c++) {
        const unsigned h = hash3(ia + a, ib + b, ic + c, seed);
        const f3 r = F3(a + .1f + .8f * (h & 1023) * (1 / 1023.f) - p.z, b + .1f + .8f * (h >> 10 & 1023) * (1 / 1023.f) - p.y, c + .1f + .8f * (h >> 20 & 1023) * (1 / 1023.f) - p.x);
        const float d = dot(r, r);
        if (d < d1) d2 = d1, p2 = p1, d1 = d, p1 = r, h1 = h; else if (d < d2) d2 = d, p2 = r;
    }
    const f3 e = sub(p2, p1), s = F3(e.z / sa, e.y / sb, e.x / sc);
    const float to = .5f * (d2 - d1) / maxf(sqrtf(dot(s, s)), 1e-9f);   /* um to the wall's middle */
    const float in = clampf((to - .5f * wall) / fine + .5f, 0, 1), full = unit(mix(h1 + 5));
    return 1 - in * hollow * (full < .15f ? .15f : .6f + .55f * full);
}
DEV float material(const geo *g, const style *y, const hit *h, float fine)   /* fine: um, the samples' distance */
{
    const quad *q = h->q;
    const float ply = bil(q->ply, h->a, h->b) * 1000, t = maxf(bil(q->t, h->a, h->b) * 1000, 1), ad = fabsf(h->d) * 1000, half = .5f * t, rest = g->thick * 500;
    const int w = h->d > 0;
    if (ad < .5f * ply) return 0;
    const float dep = ad - .5f * ply, press = clampf(t / (g->thick * 1000), .2f, 1.3f);   /* um from the middle, as pressed */
    const int u = (int)((((double)q->i + h->a) * g->step * 1000 + 8192) * FX), v = (int)((((double)q->j + h->b) * g->step * 1000 + 8192) * FX);   /* 1/64 um, never below 0 */
    const unsigned s = g->seed + (w ? 1000u : 0u);
    const int fused = q->q & (w ? SQ_FUSED_OUT : SQ_FUSED_IN) ? 1 : 0;
    /* faces: pits and bumps */
    if (!fused) {
        const float r = wave2(u, 45, v, 45, s + 21) * .5f + wave2(u, 160, v, 160, s + 22) * .5f, lim = half - y->rough * 2 * maxf(r - .25f, 0);
        if (dep > lim) return 0;
    }
    const int a = w ? v : u;             /* recto: fibres along u; verso: along v */
    int b = w ? u : v;
    b += (int)(FX * (60 * wave1(a, 3000, s + 31) + 25 * wave2(a, 900, b, 700, s + 32)));
    const float z = minf(dep / half, 1) * rest, sq = half / rest;   /* depth in the unpressed layer, um */
    /* leaves: the layer splits at two depths */
    if (y->slit > 0) for (int l = 0; l < 2; l++) {
        const float at = (l ? .70f : .36f) + .2f * (wave2(a, 2500, b, 800, s + 41 + l) - .5f) + .14f * (wave2(a, 420, b, 260, s + 47 + l) - .5f), f = .65f * wave2(a, 1400, b, 330, s + 43 + l) + .35f * wave2(a, 420, b, 120, s + 45 + l);
        const float open = (f - (.72f - .5f * y->slit)) * 5;
        if (open > 0 && fabsf(dep - at * half) < .5f * minf(y->slit_open, .25f * half) * minf(open, 1) * clampf(2.2f * press - 1.0f, .1f, 1)) return 0;
    }
    /* strips: a groove where one ends, denser where the next overlaps it */
    int sf, ca, cb2, bk;
    const float se = cell_of(b + (int)(FX * .02f * y->strip_wide * wave1(a, 20000, s + 51)), y->strip_wide, &sf) * y->strip_wide;
    float d = 1;
    if (se < 14 && z > .4f * rest) return 0;
    /* pressed, the cells close: the same mass in less room */
    const float hollow = y->hollow * clampf((press - .45f) / .55f, 0, 1.2f);
    const float fa = cell_of(a, y->cell_long, &ca), fb = cell_of(b, y->cell_wide, &cb2);
    d = cells(ca, fa, cb2, fb, z / y->cell_high, y->cell_long, y->cell_wide, y->cell_high * sq, hollow, y->wall, fine, s + 61);
    /* bundles of fibres */
    const float bf = cell_of(b, y->fibre_pitch, &bk) * y->fibre_pitch;
    for (int k = -1; k <= 1; k++) {
        const unsigned e = hash3(bk + k, sf, 3, s + 71);
        if ((e & 15) > 6) continue;
        const float r = y->fibre_radius * (.6f + .9f * unit(e) * unit(mix(e + 1))) * (.85f + .3f * wave1(a, 2000, e));
        const float cb = bf - (k + .15f + .7f * unit(mix(e + 2))) * y->fibre_pitch + 30 * (wave1(a, 5000, e + 1) - .5f);
        const float cz = (z - (.25f + .5f * unit(mix(e + 3))) * rest) * (.4f + .6f * sq), rr = sqrtf(cb * cb + cz * cz);
        const float in = clampf((r - rr) / fine + .5f, 0, 1);
        if (in <= 0) continue;
        float f = y->fibre_dense;
        for (int l = 0; l < 3; l++) {   /* its vessels, open pipes */
            const float px = cb - r * (l - 1) * .5f, pz = cz - r * (l == 1 ? .3f : -.15f), ro = r * (.17f + .07f * unit(mix(e + 7 + l)));
            f *= 1 - .55f * clampf((ro - sqrtf(px * px + pz * pz)) / fine + .5f, 0, 1);
        }
        d = d * (1 - in) + f * in;
    }
    if (se < 900) d *= 1.08f;
    d *= 1 + y->fuzz * (wave3(a, 22, b, 9, z / 6, s + 85) + wave3(a, 9, b, 4, z / 3.5f, s + 86) - 1);   /* ash is not smooth */
    if (q->q & SQ_CRUSHED) {   /* broken across: short cracks */
        const float c = wave2(a, 60, b, 200, s + 81), c2 = wave2(a, 25, b, 60, s + 82);
        if (fabsf(c - .5f) < .03f && c2 > .4f) return 0;
    }
    d *= 1 + y->uneven * (2 * (.6f * wave2(u, 2600, v, 2600, s + 91) + .4f * wave2(u, 500, v, 500, s + 92)) - 1);
    /* mineral grains */
    const float gc = 110;
    int gu, gv;
    const float fu = cell_of(u, gc, &gu) * gc, fv = cell_of(v, gc, &gv) * gc, depth = h->d * 1000;
    const float many = y->grain_rate * gc * gc * t * 1e-9f;
    for (int k = 0; k < 9 && many > 0; k++) {
        const int ku = k / 3 - 1, kv = k % 3 - 1;
        const unsigned e = hash3(gu + ku, gv + kv, 5, g->seed + 95);
        if (unit(e) >= many) continue;
        const float e1 = unit(mix(e + 1)), r = y->grain_size * (.5f + 1.8f * e1 * e1 * e1);
        const float du = fu - (ku + unit(mix(e + 2))) * gc, dv = fv - (kv + unit(mix(e + 3))) * gc, dz = depth - (unit(mix(e + 4)) - .5f) * maxf(t - 2 * r, 0);
        const float rr = sqrtf(du * du + dv * dv * (1 + unit(mix(e + 5))) + dz * dz), in = clampf((r - rr) / fine + .5f, 0, 1);
        d = d * (1 - in) + y->grain_dense * in;
    }
    return d;
}

/* ---- the scanner ---- */
typedef struct {
    double um, cy, cx;        /* voxel, um; the axis of the rings, voxels */
    double my, mx, z0, dz;    /* the outline: middle, first height and step of its rows, mm */
    int nz, na;
    const float *R;           /* outline's radius [nz][na], mm */
    unsigned seed;
} scan;
__global__ void k_dens(geo g, lat F, const u64 *key, style y, int sub, float fine, float *out, lat C, int oz, int oy, int ox)   /* the mean of sub^3 samples a voxel; the block starts at oz oy ox of the lattice C */
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int nz = F.n[0] / sub, ny = F.n[1] / sub, nx = F.n[2] / sub;
    if (k >= (size_t)nz * ny * nx) return;
    const int x = (int)(k % nx), y0 = (int)(k / nx % ny), z = (int)(k / nx / ny);
    float s = 0;
    for (int c = 0; c < sub * sub * sub; c++) {
        const int fz = z * sub + c / (sub * sub), fy = y0 * sub + c / sub % sub, fx = x * sub + c % sub;
        hit h;
        if (hit_of(&g, &F, key[((size_t)fz * F.n[1] + fy) * F.n[2] + fx], F.o[0] + fz, F.o[1] + fy, F.o[2] + fx, &h)) s += material(&g, &y, &h, fine);
    }
    out[((size_t)(z + oz) * C.n[1] + y0 + oy) * C.n[2] + x + ox] = s / (sub * sub * sub);
}
DEV float gauss(unsigned h) { const float a = maxf(unit(h), 1e-7f), b = unit(mix(h + 0x9e3779b9u)); return sqrtf(-2 * logf(a)) * cosf(6.2831853f * b); }
__global__ void k_white(lat C, unsigned seed, float *out)
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)C.n[0] * C.n[1] * C.n[2]) return;
    out[k] = gauss(hash3(C.o[0] + (int)(k / C.n[2] / C.n[1]), C.o[1] + (int)(k / C.n[2] % C.n[1]), C.o[2] + (int)(k % C.n[2]), seed));
}
__global__ void k_blur(lat C, const float *in, float *out, const float *w, int r, int axis)   /* one axis; what lies beyond the lattice counts as its last voxel (the margin keeps that out of the box) */
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)C.n[0] * C.n[1] * C.n[2]) return;
    int p[3] = {(int)(k / C.n[2] / C.n[1]), (int)(k / C.n[2] % C.n[1]), (int)(k % C.n[2])};
    const int at = p[axis];
    float s = 0;
    for (int e = -r; e <= r; e++) { p[axis] = mini(maxi(at + e, 0), C.n[axis] - 1); s += w[e < 0 ? -e : e] * in[((size_t)p[0] * C.n[1] + p[1]) * C.n[2] + p[2]]; }
    out[k] = s;
}
__global__ void k_grey(lat C, int pad, int nz, int ny, int nx, const float *d, const float *wide, const float *noise, style y, scan S, uint8_t *out)
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)nz * ny * nx) return;
    const int x = (int)(k % nx), yy = (int)(k / nx % ny), z = (int)(k / nx / ny);
    const size_t j = ((size_t)(z + pad) * C.n[1] + yy + pad) * C.n[2] + x + pad;
    const double pz = (C.o[0] + z + pad + .5) * C.s, py = (C.o[1] + yy + pad + .5) * C.s, px = (C.o[2] + x + pad + .5) * C.s;
    if (y.mask_mm >= 0) {
        const float dy = (float)(py - S.my), dx = (float)(px - S.mx), r = sqrtf(dy * dy + dx * dx);
        const double zr = (pz - S.z0) / S.dz;
        if (pz < S.z0 - y.mask_mm || pz > S.z0 + S.dz * S.nz + y.mask_mm) { out[k] = 0; return; }
        const int iz = mini(maxi((int)floor(zr), 0), S.nz - 1);
        float a = (atan2f(dy, dx) * .15915494f + 1) * S.na - .5f;
        const int ia = (int)floorf(a);
        a -= ia;
        const float R = S.R[(size_t)iz * S.na + ia % S.na] * (1 - a) + S.R[(size_t)iz * S.na + (ia + 1) % S.na] * a;
        if (r > R + y.mask_mm) { out[k] = 0; return; }
    }
    float v = y.air + (y.sheet - y.air) * (d[j] + y.fringe * (d[j] - wide[j]));
    v += noise[j] * (y.noise + (y.noise_sheet - y.noise) * clampf(d[j], 0, 1.5f));
    const float ry = (float)(C.o[1] + yy + pad + .5 - S.cy), rx = (float)(C.o[2] + x + pad + .5 - S.cx), rr = sqrtf(ry * ry + rx * rx);
    v += y.ring * 2.2f * (noise1(rr, S.seed + 3) + .6f * noise1(rr / 3.7, S.seed + 4) - .8f) * (.5f + noise1(pz / 3, S.seed + 5));
    v += y.drift * 2 * (noise3(px / y.drift_mm, py / y.drift_mm, pz / y.drift_mm, S.seed + 6) + .5f * noise3(px * 2.3 / y.drift_mm, py * 2.3 / y.drift_mm, pz * 2.3 / y.drift_mm, S.seed + 7) - .75f);
    out[k] = (uint8_t)clampf(floorf(v + .5f), 1, 255);
}

/* ================ host ================ */
#include <pthread.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
[[noreturn]] static void die(const char *f, ...) { va_list a; va_start(a, f); fprintf(stderr, "render: "), vfprintf(stderr, f, a), fputc('\n', stderr); va_end(a); exit(1); }
static void ok(int e, const char *what) { if (e) die("%s: CUDA error %d (%s)", what, e, cudaGetErrorString((cudaError_t)e)); }
static void *xalloc(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) die("no memory for %.1f GB", n * 1e-9); return p; }
typedef struct { void *p; size_t n; } dbuf;
static void *room(dbuf *b, size_t n)   /* device memory, kept from box to box */
{
    if (n > b->n) { if (b->p) cudaFree(b->p); b->n = n + n / 8 + 1024; ok(cudaMalloc(&b->p, b->n), "cudaMalloc"); }
    return b->p;
}
static dim3 blocks(size_t n) { const size_t b = (n + 255) / 256; if (b > 2147483647) die("too many blocks"); dim3 d = {(unsigned)(b ? b : 1), 1, 1}; return d; }
#define RUN(n) <<<blocks(n), 256>>>

/* threads */
enum { NTH = 6 };
typedef struct { void (*f)(void *, int64_t, int64_t); void *a; int64_t n, *next, grain; pthread_mutex_t *mu; } job;
static void *worker(void *v)
{
    job *j = v;
    for (;;) {
        pthread_mutex_lock(j->mu);
        const int64_t a = *j->next, b = a + j->grain < j->n ? a + j->grain : j->n;
        *j->next = b;
        pthread_mutex_unlock(j->mu);
        if (a >= b) return NULL;
        j->f(j->a, a, b);
    }
}
static void par(void (*f)(void *, int64_t, int64_t), void *a, int64_t n, int64_t grain)
{
    int64_t next = 0;
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    job j = {f, a, n, &next, grain, &mu};
    pthread_t t[NTH];
    int m = 0;
    if (n > grain) for (; m < NTH - 1; m++) if (pthread_create(&t[m], NULL, worker, &j)) break;
    worker(&j);
    for (int k = 0; k < m; k++) pthread_join(t[k], NULL);
}

/* the scroll's surface at its points */
static scr S;
static f3 pt(int64_t i, int64_t j) { const float *x = S.x + 3 * (i * S.h.nv + j); return F3(x[0], x[1], x[2]); }
static int gone(int64_t i, int64_t j) { return i < 0 || j < 0 || i >= S.h.nu - 1 || j >= S.h.nv - 1 || S.q[i * S.h.nv + j] & SQ_MISSING; }
static int span(f3 d) { const float l = dot(d, d), s = (float)S.h.step; return l < 4 * s * s && l > .01f * s * s; }
static int empty(int64_t i, int64_t j) { return gone(i - 1, j - 1) && gone(i - 1, j) && gone(i, j - 1) && gone(i, j); }   /* a point inside a hole */
static int edge_u(int64_t i, int64_t j) { return i >= 0 && i < S.h.nu - 1 && (!(gone(i, j - 1) && gone(i, j)) || empty(i, j) || empty(i + 1, j)) && span(sub(pt(i + 1, j), pt(i, j))); }
static int edge_v(int64_t i, int64_t j) { return j >= 0 && j < S.h.nv - 1 && (!(gone(i - 1, j) && gone(i, j)) || empty(i, j) || empty(i, j + 1)) && span(sub(pt(i, j + 1), pt(i, j))); }
static f3 slope_u(int64_t i, int64_t j, f3 raw)
{
    const int a = edge_u(i - 1, j), b = edge_u(i, j);
    if (a && b) return mul(sub(pt(i + 1, j), pt(i - 1, j)), .5f);
    return a ? sub(pt(i, j), pt(i - 1, j)) : b ? sub(pt(i + 1, j), pt(i, j)) : raw;
}
static f3 slope_v(int64_t i, int64_t j, f3 raw)
{
    const int a = edge_v(i, j - 1), b = edge_v(i, j);
    if (a && b) return mul(sub(pt(i, j + 1), pt(i, j - 1)), .5f);
    return a ? sub(pt(i, j), pt(i, j - 1)) : b ? sub(pt(i, j + 1), pt(i, j)) : raw;
}
static f3 twist(int64_t i, int64_t j)
{
    if (i < 1 || j < 1 || i >= S.h.nu - 1 || j >= S.h.nv - 1) return F3(0, 0, 0);
    for (int a = -1; a <= 0; a++) for (int b = -1; b <= 0; b++) if (gone(i + a, j + b)) return F3(0, 0, 0);
    for (int e = -1; e <= 1; e++) if (!edge_u(i - 1, j + e) || !edge_u(i, j + e) || !edge_v(i + e, j - 1) || !edge_v(i + e, j)) return F3(0, 0, 0);
    return mul(sub(sub(pt(i + 1, j + 1), pt(i + 1, j - 1)), sub(pt(i - 1, j + 1), pt(i - 1, j - 1))), .25f);
}
static float whole(int64_t i, int64_t j)   /* share of the quads round a point that are there */
{
    int n = 0, c = 0;
    for (int a = -1; a <= 0; a++) for (int b = -1; b <= 0; b++) { if (i + a < 0 || j + b < 0 || i + a >= S.h.nu - 1 || j + b >= S.h.nv - 1) continue; c++, n += !gone(i + a, j + b); }
    return c ? (float)n / c : 1;
}
static quad make(int64_t i, int64_t j)
{
    static const int ci[4] = {0, 1, 1, 0}, cj[4] = {0, 0, 1, 1};
    quad q = {.i = (int)i, .j = (int)j};
    const f3 o = pt(i, j);
    q.o[0] = o.z, q.o[1] = o.y, q.o[2] = o.x;
    const f3 ru[2] = {sub(pt(i + 1, j), o), sub(pt(i + 1, j + 1), pt(i, j + 1))}, rv[2] = {sub(pt(i, j + 1), o), sub(pt(i + 1, j + 1), pt(i + 1, j))};
    q.q = S.q[i * S.h.nv + j];
    if (i && S.q[(i - 1) * S.h.nv + j] & SQ_CUT_U) q.q |= Q_CUT_U0;
    if (j && S.q[i * S.h.nv + j - 1] & SQ_CUT_V) q.q |= Q_CUT_V0;
    int torn = (q.q & (SQ_CUT_U | SQ_CUT_V | Q_CUT_U0 | Q_CUT_V0 | SQ_MISSING)) != 0;
    for (int d = 0; d < 3; d++) q.lo[d] = 1e30f, q.hi[d] = -1e30f;
    for (int k = 0; k < 4; k++) {
        const int64_t a = i + ci[k], b = j + cj[k], n = a * S.h.nv + b;
        q.P[k] = sub(pt(a, b), o), q.U[k] = slope_u(a, b, ru[cj[k]]), q.V[k] = slope_v(a, b, rv[ci[k]]), q.W[k] = twist(a, b);
        q.t[k] = S.t[n], q.ply[k] = S.ply[n], q.T[k] = S.T[n], q.occ[k] = whole(a, b);
        torn |= q.occ[k] < 1;
        const float su = ci[k] ? -1 / 3.f : 1 / 3.f, sv = cj[k] ? -1 / 3.f : 1 / 3.f;   /* the box of the patch's Bezier points holds the patch */
        const f3 h[4] = {q.P[k], mad(q.P[k], q.U[k], su), mad(q.P[k], q.V[k], sv), mad(mad(mad(q.P[k], q.U[k], su), q.V[k], sv), q.W[k], su * sv)};
        for (int e = 0; e < 4; e++) q.lo[0] = minf(q.lo[0], h[e].z), q.lo[1] = minf(q.lo[1], h[e].y), q.lo[2] = minf(q.lo[2], h[e].x), q.hi[0] = maxf(q.hi[0], h[e].z), q.hi[1] = maxf(q.hi[1], h[e].y), q.hi[2] = maxf(q.hi[2], h[e].x);
    }
    if (torn) q.q |= Q_RAGGED;
    const float far2 = 6.25f * (float)(S.h.step * S.h.step);
    if ((dot(ru[0], ru[0]) > far2 || dot(ru[1], ru[1]) > far2 || dot(rv[0], rv[0]) > far2 || dot(rv[1], rv[1]) > far2)) { q.q |= Q_BAD; for (int d = 0; d < 3; d++) q.lo[d] = q.hi[d] = 0; }
    return q;
}

/* boxes of 16 x 16 quads, to find a region's quads */
enum { BL = 16 };
static float *bbox;
static int64_t bu, bv;
static void bbox_part(void *, int64_t a, int64_t b)
{
    for (int64_t k = a; k < b; k++) {
        float *o = bbox + 6 * k;
        const int64_t i0 = k / bv * BL, j0 = k % bv * BL;
        for (int d = 0; d < 3; d++) o[d] = 1e30f, o[3 + d] = -1e30f;
        for (int64_t i = i0; i < i0 + BL && i < S.h.nu - 1; i++) for (int64_t j = j0; j < j0 + BL && j < S.h.nv - 1; j++) {
            const quad q = make(i, j);
            for (int d = 0; d < 3; d++) o[d] = minf(o[d], q.o[d] + q.lo[d]), o[3 + d] = maxf(o[3 + d], q.o[d] + q.hi[d]);
        }
    }
}
static int apart(const float *a, const double lo[3], const double hi[3], double r) { for (int d = 0; d < 3; d++) if (a[d] > hi[d] + r || a[3 + d] < lo[d] - r) return 1; return 0; }

/* the coarse picture of the whole scroll: which .4 mm cells hold a sheet, its turn and which way it faces */
#define CC .4
typedef struct { float T, first; float ny, nx; unsigned c; } cc;
static struct { int o[3], n[3]; float *T, *ph, *ny, *nx; } W;
static float Tend;
static void coarse_make(void)
{
    for (int d = 0; d < 3; d++) W.o[d] = (int)floor(S.h.lo[d] / CC) - 2, W.n[d] = (int)floor(S.h.hi[d] / CC) + 3 - W.o[d];
    const size_t n = (size_t)W.n[0] * W.n[1] * W.n[2];
    W.T = xalloc(4 * n), W.ph = xalloc(4 * n), W.ny = xalloc(4 * n), W.nx = xalloc(4 * n);
    unsigned short *c = xalloc(2 * n);
    for (int64_t i = 0; i < S.h.nu - 1; i++) for (int64_t j = 0; j < S.h.nv - 1; j++) {
        const int64_t k = i * S.h.nv + j;
        if (S.q[k] & (SQ_MISSING | SQ_FLAKE)) continue;
        const f3 a = pt(i, j), b = pt(i + 1, j), e = pt(i + 1, j + 1), f = pt(i, j + 1), nn = mul(cross(sub(b, a), sub(f, a)), (float)S.h.hand);
        if (!span(sub(b, a)) || !span(sub(f, a)) || !span(sub(e, b)) || !span(sub(e, f))) continue;
        const float l = sqrtf(nn.y * nn.y + nn.x * nn.x + nn.z * nn.z) + 1e-12f;
        for (int s = 0; s < 4; s++) {
            const float p = s & 1 ? .75f : .25f, r = s & 2 ? .75f : .25f;
            const f3 x = add(add(mul(a, (1 - p) * (1 - r)), mul(b, p * (1 - r))), add(mul(e, p * r), mul(f, (1 - p) * r)));
            const int z = (int)floor(x.z / CC) - W.o[0], y = (int)floor(x.y / CC) - W.o[1], v = (int)floor(x.x / CC) - W.o[2];
            const size_t at = ((size_t)z * W.n[1] + y) * W.n[2] + v;
            const float T = S.T[k] * (1 - p) + S.T[k + S.h.nv] * p;
            if (!c[at]) W.ph[at] = T - floorf(T), W.ny[at] = nn.y / l, W.nx[at] = nn.x / l;
            if (c[at] < 65535) c[at]++, W.T[at] += (T - W.T[at]) / c[at];
        }
    }
    for (size_t k = 0; k < n; k++) if (!c[k]) W.T[k] = NAN;
    free(c);
}
enum { DIRS = 32 };
typedef struct { int o[3], n[3]; float *T, *ph, *in, *core; } cutc;
static void coarse_part(void *v, int64_t a, int64_t b)   /* 32 rays in the slice from each cell to the first sheets. in: the share that ends on a sheet other than on the last turn's outer face; core: that ends on the first turn's inner face; and the mean turn seen */
{
    cutc *c = v;
    static const double tau = 6.283185307179586;
    for (int64_t k = a; k < b; k++) {
        const int z = (int)(k / c->n[2] / c->n[1]) + c->o[0] - W.o[0], y = (int)(k / c->n[2] % c->n[1]) + c->o[1] - W.o[1], x = (int)(k % c->n[2]) + c->o[2] - W.o[2];
        c->T[k] = NAN, c->ph[k] = 0, c->in[k] = c->core[k] = 0;
        if (z < 0 || z >= W.n[0]) continue;
        const size_t row = (size_t)z * W.n[1];
        const int inside = y >= 0 && x >= 0 && y < W.n[1] && x < W.n[2];
        double sT = 0, sw = 0, sf = 0, f0 = 0;
        int hits = 0, core = 0, shut = 0;
        for (int e = 0; e < DIRS; e++) {
            const double dy = sin(tau * (e + .5) / DIRS), dx = cos(tau * (e + .5) / DIRS);
            for (double t = 1;; t += .7) {
                const int yy = (int)floor(y + .5 + dy * t), xx = (int)floor(x + .5 + dx * t);
                if ((yy < 0 && dy <= 0) || (yy >= W.n[1] && dy >= 0) || (xx < 0 && dx <= 0) || (xx >= W.n[2] && dx >= 0)) break;
                if (yy < 0 || xx < 0 || yy >= W.n[1] || xx >= W.n[2]) continue;
                const size_t at = (row + yy) * W.n[2] + xx;
                if (W.T[at] != W.T[at]) continue;
                const int out = dy * W.ny[at] + dx * W.nx[at] > 0;   /* going outwards: sees a recto */
                const double w = 1 / (t * t), f = W.ph[at];
                if (!hits) f0 = f;
                double df = f - f0;
                df -= floor(df + .5);
                hits++, core += out && W.T[at] < 1, shut += out || W.T[at] <= Tend - 1, sT += w * (W.T[at] + (out ? -.1 : .1)), sf += w * df, sw += w;
                break;
            }
        }
        c->in[k] = (float)shut / DIRS, c->core[k] = hits ? (float)core / hits : 0;
        const size_t at = inside ? (row + y) * W.n[2] + x : 0;
        if (inside && W.T[at] == W.T[at]) c->T[k] = W.T[at], c->ph[k] = W.ph[at];
        else if (sw > 0) { const double f = f0 + sf / sw; c->T[k] = (float)(sT / sw), c->ph[k] = (float)(f - floor(f)); }
    }
}
static float *outline_make(scan *s)   /* for the mask: the farthest sheet in 512 directions, a row a mm */
{
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    for (int64_t k = 0; k < scr_n(&S); k++) if (!(S.q[k] & (SQ_MISSING | SQ_FLAKE))) for (int d = 0; d < 3; d++) lo[d] = fmin(lo[d], S.x[3 * k + d]), hi[d] = fmax(hi[d], S.x[3 * k + d]);
    if (!(lo[0] <= hi[0])) die("a scroll without papyrus");
    s->na = 512, s->dz = 1, s->z0 = lo[0], s->nz = (int)ceil(hi[0] - lo[0]) + 1;
    s->my = .5 * (lo[1] + hi[1]), s->mx = .5 * (lo[2] + hi[2]);
    float *r = xalloc((size_t)4 * s->nz * s->na), *o = xalloc((size_t)4 * s->nz * s->na);
    for (int64_t k = 0; k < scr_n(&S); k++) {
        if (S.q[k] & (SQ_MISSING | SQ_FLAKE)) continue;   /* pieces that have come off lie outside it or not, they do not make it */
        const double y = S.x[3 * k + 1] - s->my, x = S.x[3 * k + 2] - s->mx, d = sqrt(y * y + x * x);
        const int z = (int)(S.x[3 * k] - s->z0), a = (int)((atan2(y, x) / 6.283185307179586 + 1) * s->na) % s->na;
        float *p = r + (size_t)z * s->na + a;
        if (d > *p) *p = (float)d;
    }
    for (int z = 0; z < s->nz; z++) for (int a = 0; a < s->na; a++) {   /* closed over small holes, then smooth */
        double sum = 0, w = 0;
        for (int e = -8; e <= 8; e++) {
            float m = 0;
            for (int f = -6; f <= 6; f++) for (int y = maxi(z - 1, 0); y <= mini(z + 1, s->nz - 1); y++) m = maxf(m, r[(size_t)y * s->na + (a + e + f + 2 * s->na) % s->na]);
            sum += m * (9 - abs(e)), w += 9 - abs(e);
        }
        o[(size_t)z * s->na + a] = (float)(sum / w);
    }
    free(r);
    return o;
}

/* a region's quads, in the scroll's order */
typedef struct { quad *q; int n, room; } quads;
static struct { int64_t *id; int64_t n, room; } want;
typedef struct { quad *q; double lo[3], hi[3], r, all; } mk;
static void make_part(void *v, int64_t a, int64_t b)
{
    mk *m = v;
    for (int64_t k = a; k < b; k++) {
        quad q = make(want.id[k] / S.h.nv, want.id[k] % S.h.nv);
        float x[6];
        for (int d = 0; d < 3; d++) x[d] = q.o[d] + q.lo[d], x[3 + d] = q.o[d] + q.hi[d];
        q.near = q.q & Q_BAD || apart(x, m->lo, m->hi, m->all) ? -1 : !apart(x, m->lo, m->hi, m->r);
        m->q[k] = q;
    }
}
static void gather(quads *o, const double lo[3], const double hi[3], double r_near, double r_all)
{
    want.n = 0;
    uint8_t *hit_b = xalloc((size_t)bv);
    for (int64_t b = 0; b < bu; b++) {
        int any = 0;
        for (int64_t c = 0; c < bv; c++) any |= hit_b[c] = !apart(bbox + 6 * (b * bv + c), lo, hi, r_all);
        if (!any) continue;
        for (int64_t i = b * BL; i < (b + 1) * BL && i < S.h.nu - 1; i++) for (int64_t c = 0; c < bv; c++) if (hit_b[c]) for (int64_t j = c * BL; j < (c + 1) * BL && j < S.h.nv - 1; j++) {
            if (want.n == want.room) { want.room = want.room * 2 + 65536; want.id = realloc(want.id, 8 * (size_t)want.room); if (!want.id) die("no memory"); }
            want.id[want.n++] = i * S.h.nv + j;
        }
    }
    free(hit_b);
    if (want.n > (int64_t)1 << 27) die("too many quads in one piece: use a smaller --tile");
    if (want.n > o->room) { free(o->q); o->room = (int)(want.n + want.n / 8); o->q = xalloc(sizeof(quad) * (size_t)o->room); }
    mk m = {.q = o->q, .r = r_near, .all = r_all};
    memcpy(m.lo, lo, 24), memcpy(m.hi, hi, 24);
    par(make_part, &m, want.n, 4096);
    o->n = 0;
    for (int64_t k = 0; k < want.n; k++) if (o->q[k].near >= 0) { if (o->n != k) o->q[o->n] = o->q[k]; o->n++; }
}
static void grid_make(const quads *Q, grid *G, unsigned **start, unsigned **idx, size_t *nc, size_t *ni)
{
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    for (int k = 0; k < Q->n; k++) for (int d = 0; d < 3; d++) { const quad *q = Q->q + k; lo[d] = fmin(lo[d], q->o[d] + q->lo[d]), hi[d] = fmax(hi[d], q->o[d] + q->hi[d]); }
    G->cell = (float)S.h.step;
    for (int d = 0; d < 3; d++) G->lo[d] = Q->n ? (float)lo[d] - .01f : 0, G->n[d] = Q->n ? (int)((hi[d] - lo[d] + .02) / G->cell) + 1 : 1;
    *nc = (size_t)G->n[0] * G->n[1] * G->n[2];
    unsigned *s = xalloc(4 * (*nc + 2)), *ix = NULL;
    for (int pass = 0; pass < 2; pass++) {
        for (int k = 0; k < Q->n; k++) {
            const quad *q = Q->q + k;
            if (q->q & (SQ_FLAKE | Q_BAD)) continue;
            int a[3], b[3];
            for (int d = 0; d < 3; d++) a[d] = maxi((int)floorf((q->o[d] + q->lo[d] - G->lo[d] - 1e-3f) / G->cell), 0), b[d] = mini((int)floorf((q->o[d] + q->hi[d] - G->lo[d] + 1e-3f) / G->cell), G->n[d] - 1);
            for (int z = a[0]; z <= b[0]; z++) for (int y = a[1]; y <= b[1]; y++) for (int x = a[2]; x <= b[2]; x++) {
                const size_t c = ((size_t)z * G->n[1] + y) * G->n[2] + x;
                if (pass) ix[s[c + 1]++] = (unsigned)k; else s[c + 2]++;
            }
        }
        if (!pass) { for (size_t c = 2; c < *nc + 2; c++) s[c] += s[c - 1]; *ni = s[*nc + 1]; ix = xalloc(4 * *ni); }
    }
    *start = s, *idx = ix;
}

/* ---- one piece of a box ---- */
static struct {
    double um;
    int sub, tile, labels, ct, times;
    double reach;
    style y;
    unsigned seed;
    scan s;
} opt = {.um = 0, .ct = 1, .reach = 1};
typedef struct { float *T, *ph, *uv, *w; int8_t *n; uint8_t *m, *see, *ct; } out;   /* host arrays of a layer of pieces */
static dbuf B[40];
enum { B_Q, B_SIDE, B_PT, B_GS, B_GI, B_LIST, B_CNT, B_ITEM, B_KEY, B_D0, B_D1, B_D2, B_D3, B_WT, B_R, B_LT, B_LP, B_LUV, B_LW, B_LN, B_LM, B_LSEE, B_LST, B_T2, B_P2, B_S2, B_CC, B_CT, B_O, B_SLOT, B_VT, B_LG, B_SE2 };
static double tm[8];
static void lap(int k, double *t) { if (opt.times) { cudaDeviceSynchronize(); const double n = now(); tm[k] += n - *t, *t = n; } }
static void raster(geo *gp, lat L, int nq, u64 *key)
{
    const size_t n = (size_t)L.n[0] * L.n[1] * L.n[2];
    unsigned *cnt = room(&B[B_CNT], 8), nl = 0, ni = 0;
    geo g = *gp;
    cudaMemset(key, 255, 8 * n), cudaMemset(cnt, 0, 8);
    if (!nq) return;
    unsigned *slot = room(&B[B_SLOT], 4 * (size_t)nq);
    unsigned *list = room(&B[B_LIST], 4 * (size_t)nq);
    k_cull RUN(nq)(g, L, nq, list, cnt, slot);
    cudaMemcpy(&nl, cnt, 4, cudaMemcpyDeviceToHost);
    if (!nl) return;
    const size_t nv = (size_t)nl * (g.K + 1) * (g.K + 1), all = (size_t)nl * 2 * g.K * g.K;
    f3 *vt = room(&B[B_VT], 2 * sizeof(f3) * nv);
    k_verts RUN(nv)(g, list, nl, vt);
    g.vt = vt, g.slot = slot, *gp = g;
    cudaMemset(cnt, 0, 4);
    if (!B[B_ITEM].n) room(&B[B_ITEM], sizeof(item) * (size_t)1 << 20);
    k_items RUN(all)(g, L, list, nl, NULL, cnt);
    cudaMemcpy(&ni, cnt, 4, cudaMemcpyDeviceToHost);
    if (!ni) return;
    item *it = room(&B[B_ITEM], sizeof(item) * (size_t)ni);
    cudaMemset(cnt, 0, 4);
    k_items RUN(all)(g, L, list, nl, it, cnt);
    k_rast RUN(ni)(g, L, it, ni, key);
}
static int weights(float *w, float sigma)   /* half a Gauss filter, sum 1; its reach */
{
    if (sigma < .05f) { w[0] = 1; return 0; }
    const int r = mini((int)ceilf(3.2f * sigma), 31);
    double s = 0, v[32];
    for (int k = 0; k <= r; k++) v[k] = exp(-.5 * k * k / ((double)sigma * sigma)), s += k ? 2 * v[k] : v[k];
    for (int k = 0; k <= r; k++) w[k] = (float)(v[k] / s);
    return r;
}
static float *blur3(lat C, float *a, float *t, float *o, const float *w, int r)   /* a stays when o is not a */
{
    const size_t n = (size_t)C.n[0] * C.n[1] * C.n[2];
    float *d = room(&B[B_WT], 128 * 4);
    ok(cudaMemcpy(d, w, 4 * (size_t)(r + 1), cudaMemcpyHostToDevice), "copy");
    k_blur RUN(n)(C, a, o, d, r, 0);
    k_blur RUN(n)(C, o, t, d, r, 1);
    k_blur RUN(n)(C, t, o, d, r, 2);
    return o;
}
static void paste(void *dst, const void *src, size_t el, const int n[3], const int at[2], const int full[2])   /* n of the piece; its y, x in the layer; the layer's y, x */
{
    for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++)
        memcpy((char *)dst + el * (((size_t)z * full[0] + at[0] + y) * full[1] + at[1]), (const char *)src + el * (((size_t)z * n[1] + y) * n[2]), el * n[2]);
}
static void piece(const int o[3], const int n[3], out H, const int at[2], const int full[2])
{
    static quads Q;
    static void *hb;
    static size_t hbn;
    double t0 = now();
    const double s = opt.um * 1e-3;
    const int fast = opt.um > 3, spread = fast ? 12 : 24, soft = fast ? 8 : 30, nsoft = fast ? 6 : 11, lp = spread + soft + 3;
    static const int strides[2][11] = {{6, 6, 4, 4, 2, 2, 2, 1, 1, 1, 1}, {2, 2, 1, 1, 1, 1}};
    float wb[32], wf[32], wn[32];
    const int rb = weights(wb, opt.y.blur), rf = weights(wf, opt.y.fringe_wide), rn = weights(wn, opt.y.noise_wide), pad = maxi(rb + rf, rn);
    lat C = {.s = s}, L = {.s = 2 * s};
    double lo[3], hi[3], tmax = 0;
    for (int d = 0; d < 3; d++) {
        C.o[d] = o[d] - pad, C.n[d] = n[d] + 2 * pad, L.o[d] = o[d] / 2 - lp, L.n[d] = n[d] / 2 + 2 * lp;
        lo[d] = 1e30, hi[d] = -1e30;
        if (opt.ct) lo[d] = C.o[d] * s, hi[d] = (C.o[d] + C.n[d]) * s;
        if (opt.labels) lo[d] = fmin(lo[d], L.o[d] * L.s), hi[d] = fmax(hi[d], (L.o[d] + L.n[d]) * L.s);
    }
    static double thickest;
    if (!thickest) { for (int64_t k = 0; k < scr_n(&S); k++) { const double h = .5 * (S.t[k] + S.ply[k]); if (h > thickest) thickest = h; } }
    tmax = thickest;
    const double r_near = opt.reach + tmax + .06;
    gather(&Q, lo, hi, r_near, r_near + 6 * S.h.step + opt.reach + tmax);
    geo g = {.K = 8, .hand = S.h.hand < 0 ? -1.f : 1.f, .step = (float)S.h.step, .thick = (float)S.h.thick, .seed = mix((unsigned)S.h.seed + 0x9e37u * mix((unsigned)(S.h.seed >> 32)))};
    grid G;
    unsigned *gs, *gi;
    size_t nc, ni;
    grid_make(&Q, &G, &gs, &gi, &nc, &ni);
    const size_t qb = sizeof(quad) * (size_t)Q.n;
    g.q = room(&B[B_Q], qb), g.sd = room(&B[B_SIDE], sizeof(side) * 2 * KV2 * (size_t)Q.n), G.start = room(&B[B_GS], 4 * (nc + 1)), G.idx = room(&B[B_GI], 4 * ni);
    f3 *p = room(&B[B_PT], sizeof(f3) * KV2 * (size_t)Q.n);
    if (Q.n) ok(cudaMemcpy((void *)g.q, Q.q, qb, cudaMemcpyHostToDevice), "copy");
    ok(cudaMemcpy((void *)G.start, gs, 4 * (nc + 1), cudaMemcpyHostToDevice), "copy");
    if (ni) ok(cudaMemcpy((void *)G.idx, gi, 4 * ni, cudaMemcpyHostToDevice), "copy");
    free(gs), free(gi);
    lap(0, &t0);
    if (Q.n) {
        k_points RUN((size_t)Q.n * KV2)(g, Q.n, p);
        k_rays RUN((size_t)Q.n * KV2)(g, G, p, Q.n, (float)opt.reach, Tend, (side *)g.sd);
    }
    lap(1, &t0);
    const size_t np = (size_t)n[0] * n[1] * n[2], nl = np / 8;
    if (hbn < 8 * np) { free(hb); hb = xalloc(hbn = 8 * np); }
    if (opt.labels) {
        g.label = 1, g.seg = (float)(8 * L.s);
        const size_t m = (size_t)L.n[0] * L.n[1] * L.n[2];
        u64 *key = room(&B[B_KEY], 8 * m);
        raster(&g, L, Q.n, key);
        lab a = {room(&B[B_LT], 4 * m), room(&B[B_LP], 4 * m), room(&B[B_LUV], 8 * m), room(&B[B_LW], 4 * m), room(&B[B_LN], 3 * m), room(&B[B_LM], m), room(&B[B_LSEE], m), room(&B[B_LST], m), room(&B[B_LG], 4 * m)};
        k_label RUN(m)(g, L, key, a, (float)opt.um, Tend);
        cutc c;
        crude cr = {.cell = CC};
        for (int d = 0; d < 3; d++) c.o[d] = cr.o[d] = (int)floor(L.o[d] * L.s / CC) - 1, c.n[d] = cr.n[d] = (int)floor((L.o[d] + L.n[d]) * L.s / CC) + 3 - c.o[d];
        const size_t cn = (size_t)c.n[0] * c.n[1] * c.n[2];
        float *ch = xalloc(16 * cn), *cd = room(&B[B_CC], 16 * cn);
        c.T = ch, c.ph = ch + cn, c.in = ch + 2 * cn, c.core = ch + 3 * cn;
        par(coarse_part, &c, (int64_t)cn, 64);
        ok(cudaMemcpy(cd, ch, 16 * cn, cudaMemcpyHostToDevice), "copy");
        cr.T = cd, cr.ph = cd + cn, cr.in = cd + 2 * cn, cr.core = cd + 3 * cn;
        free(ch);
        k_crude RUN(m)(L, cr, a, 0);
        lab b = a;
        b.T = room(&B[B_T2], 4 * m), b.ph = room(&B[B_P2], 4 * m), b.st = room(&B[B_S2], m);
        for (int k = 0; k < spread + nsoft; k++) {
            if (k == spread) k_crude RUN(m)(L, cr, a, 1);
            k_spread RUN(m)(L, b, a.T, a.ph, a.st, k < spread ? 0 : strides[fast][k - spread]);
            const lab x = a; a = b, b = x;
        }
        uint8_t *se = room(&B[B_SE2], m);
        k_steps RUN(m)(L, a, se);
        a.see = se;
        /* cut, then to the host */
        char *d = room(&B[B_O], 32 * nl);
        lab z = {(float *)d, (float *)(d + 4 * nl), (float *)(d + 8 * nl), (float *)(d + 16 * nl), (int8_t *)(d + 20 * nl), (uint8_t *)(d + 23 * nl), (uint8_t *)(d + 24 * nl), NULL, NULL};
        const int hn[3] = {n[0] / 2, n[1] / 2, n[2] / 2}, ha[2] = {at[0] / 2, at[1] / 2}, hf[2] = {full[0] / 2, full[1] / 2};
        k_cut RUN(nl)(L, lp, hn[0], hn[1], hn[2], a, z);
        ok(cudaMemcpy(hb, d, 25 * nl, cudaMemcpyDeviceToHost), "labels");
        const char *h = hb;
        paste(H.T, h, 4, hn, ha, hf), paste(H.ph, h + 4 * nl, 4, hn, ha, hf), paste(H.uv, h + 8 * nl, 8, hn, ha, hf), paste(H.w, h + 16 * nl, 4, hn, ha, hf);
        paste(H.n, h + 20 * nl, 3, hn, ha, hf), paste(H.m, h + 23 * nl, 1, hn, ha, hf), paste(H.see, h + 24 * nl, 1, hn, ha, hf);
        lap(2, &t0);
    }
    if (opt.ct) {
        const size_t m = (size_t)C.n[0] * C.n[1] * C.n[2];
        const float fine = (float)(opt.um / opt.sub);
        g.label = 0, g.seg = 8 * fine * 1e-3f;
        for (g.K = 8; g.K < 32 && S.h.step * 1000 / g.K > 10 * fine;) g.K *= 2;
        float *dn = room(&B[B_D0], 4 * m), *wd = room(&B[B_D1], 4 * m), *no = room(&B[B_D2], 4 * m), *tmp = room(&B[B_D3], 4 * m);
        const int bl = 256 / opt.sub;
        for (int z = 0; z < C.n[0]; z += bl) for (int y = 0; y < C.n[1]; y += bl) for (int x = 0; x < C.n[2]; x += bl) {
            lat F = {.s = s / opt.sub, .o = {(C.o[0] + z) * opt.sub, (C.o[1] + y) * opt.sub, (C.o[2] + x) * opt.sub}, .n = {mini(bl, C.n[0] - z) * opt.sub, mini(bl, C.n[1] - y) * opt.sub, mini(bl, C.n[2] - x) * opt.sub}};
            const size_t f = (size_t)F.n[0] * F.n[1] * F.n[2];
            u64 *key = room(&B[B_KEY], 8 * f);
            raster(&g, F, Q.n, key);
            lap(3, &t0);
            k_dens RUN(f / (opt.sub * opt.sub * opt.sub))(g, F, key, opt.y, opt.sub, fine, dn, C, z, y, x);
            lap(4, &t0);
        }
        blur3(C, dn, tmp, wd, wb, rb);
        float *x = dn; dn = wd, wd = x;   /* dn: as the scanner blurs it */
        blur3(C, dn, tmp, wd, wf, rf);
        k_white RUN(m)(C, opt.seed + 1, x = tmp);
        double e = 0;
        for (int k = -rn; k <= rn; k++) e += (double)wn[abs(k)] * wn[abs(k)];
        float *w2 = room(&B[B_CT], 4 * m);
        blur3(C, x, w2, no, wn, rn);
        style yy = opt.y;
        const float up = (float)pow(e, -1.5);   /* the blurred noise back to spread 1 */
        yy.noise *= up, yy.noise_sheet *= up;
        uint8_t *u = room(&B[B_O], np);
        k_grey RUN(np)(C, pad, n[0], n[1], n[2], dn, wd, no, yy, opt.s, u);
        ok(cudaMemcpy(hb, u, np, cudaMemcpyDeviceToHost), "the picture");
        paste(H.ct, hb, 1, n, at, full);
        lap(5, &t0);
    }
    ok(cudaGetLastError(), "render");
}

static void three(const char *a, double v[3]) { if (sscanf(a, "%lf,%lf,%lf", v, v + 1, v + 2) != 3) die("three numbers with commas, not %s", a); }
static void box(const char *dir, const double org[3], const double nn[3])
{
    const double s = opt.um * 1e-3, t0 = now();
    int o[3], n[3];
    for (int d = 0; d < 3; d++) {
        o[d] = 2 * (int)floor(org[d] / (2 * s) + .5), n[d] = (int)nn[d];
        if (n[d] < 2 || n[d] & 1) die("%s: --n takes even numbers", dir);
        if (fabs(org[d]) > 1e4 || fabs((double)(o[d]) + n[d]) * opt.sub > 2e9) die("%s: too far out", dir);
    }
    const int side = opt.tile ? opt.tile : n[0] <= 64 ? 512 : 256;   /* how large a piece is made at once */
    mkdir(dir, 0777);
    char path[4096];
    enum { NF = 8 };
    static const char *name[NF] = {"T.f32", "ph.f32", "uv.f32", "w.f32", "n.i8", "m.u8", "see.u8", "ct.u8"};
    static const int el[NF] = {4, 4, 8, 4, 3, 1, 1, 1};
    FILE *f[NF] = {0};
    for (int k = 0; k < NF; k++) {
        snprintf(path, sizeof path, "%s/%s", dir, name[k]);
        if (!(k == 7 ? opt.ct : opt.labels)) { remove(path); continue; }   /* one of an earlier run would not belong to this box */
        f[k] = fopen(path, "wb"); if (!f[k]) die("cannot write %s", path); setvbuf(f[k], NULL, _IOFBF, 1 << 20); }
    const size_t layer = (size_t)mini(side, n[0]) * n[1] * n[2];
    void *h[NF] = {0};
    for (int k = 0; k < NF; k++) if (f[k]) h[k] = xalloc(el[k] * (k == 7 ? layer : layer / 8));
    const out H = {h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]};
    for (int z = 0; z < n[0]; z += side) {
        const int nz = mini(side, n[0] - z);
        for (int y = 0; y < n[1]; y += side) for (int x = 0; x < n[2]; x += side)
            piece((int[3]){o[0] + z, o[1] + y, o[2] + x}, (int[3]){nz, mini(side, n[1] - y), mini(side, n[2] - x)}, H, (int[2]){y, x}, (int[2]){n[1], n[2]});
        const size_t c = (size_t)nz * n[1] * n[2];
        for (int k = 0; k < NF; k++) if (f[k] && fwrite(h[k], el[k], k == 7 ? c : c / 8, f[k]) != (k == 7 ? c : c / 8)) die("%s: cannot write", dir);
    }
    for (int k = 0; k < NF; k++) { free(h[k]); if (f[k] && fclose(f[k])) die("%s: cannot write", dir); }
    snprintf(path, sizeof path, "%s/box.txt", dir);
    FILE *b = fopen(path, "wb");
    if (!b) die("cannot write %s", path);
    const float air = opt.y.air, sheet = opt.y.sheet;   /* grey: what the painter calls air and papyrus (a histogram's cut), as fitted to 24 boxes of 6 styles, +- 10; the same in every box of a scroll */
    fprintf(b, "um %g\norg %.6f %.6f %.6f\nn %d %d %d\nscroll %s\nseed %u\ngrey %.1f %.1f\n", opt.um, o[0] * s, o[1] * s, o[2] * s, n[0], n[1], n[2], S.h.name[0] ? S.h.name : "unnamed", opt.seed,
        air - 4, air + (sheet - air) * (1 - .64f * opt.y.hollow));
    fclose(b);
    printf("%s: %d x %d x %d at %g um, %.2f s\n", dir, n[0], n[1], n[2], opt.um, now() - t0);
}
static void read_style(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read %s", path);
    char l[512], k[128];
    double v;
    while (fgets(l, sizeof l, f)) {
        char *c = strchr(l, '#');
        if (c) *c = 0;
        const int r = sscanf(l, "%127s %lf", k, &v);
        if (r < 1) continue;
        if (r != 2) die("%s: %s has no number", path, k);
#define X(n, d, e) if (!strcmp(k, #n)) { opt.y.n = (float)v; continue; }
        STYLE(X)
#undef X
        die("%s: no key %s (docs/style.md)", path, k);
    }
    fclose(f);
    if (opt.y.um > 0 && fabs(opt.y.um / opt.um - 1) > .15) fprintf(stderr, "render: %s was measured at %g um, not %g\n", path, opt.y.um, opt.um);
}
int main(int argc, char **argv)
{
    setenv("MCUDA_SASS", "driver", 0);   /* the code mcc 7882bd4's own assembler makes of k_points faults (error 700); the driver's is right */
    const char *pos[2] = {0}, *sty = NULL, *list = NULL, *org = NULL, *nn = NULL, *seed = NULL;
    int np = 0;
    for (int k = 1; k < argc; k++) {
        const char *a = argv[k];
        if (strncmp(a, "--", 2)) { if (np == 2) die("too many names: %s", a); pos[np++] = a; continue; }
        if (!strcmp(a, "--times")) { opt.times = 1; continue; }
        if (k + 1 >= argc) die("%s needs a value", a);
        const char *v = argv[++k];
        if (!strcmp(a, "--um")) opt.um = atof(v);
        else if (!strcmp(a, "--org")) org = v;
        else if (!strcmp(a, "--n")) nn = v;
        else if (!strcmp(a, "--style")) sty = v;
        else if (!strcmp(a, "--seed")) seed = v;
        else if (!strcmp(a, "--labels")) opt.labels = atoi(v);
        else if (!strcmp(a, "--ct")) opt.ct = atoi(v);
        else if (!strcmp(a, "--list")) list = v;
        else if (!strcmp(a, "--sub")) opt.sub = atoi(v);
        else if (!strcmp(a, "--reach")) opt.reach = atof(v);
        else if (!strcmp(a, "--tile")) opt.tile = atoi(v);
        else die("no option %s", a);
    }
    if (!pos[0] || !(opt.um > 0) || (!list && (!pos[1] || !org || !nn))) die("render IN.scr OUTDIR --um U --org Z,Y,X --n NZ,NY,NX [--style FILE --seed N --labels 1 --ct 1 --list FILE --sub N --reach MM --tile N --times]");
    if (!opt.sub) opt.sub = opt.um < 3.5 ? 2 : 4;
    if (opt.sub < 1 || opt.sub > 16 || (opt.tile && opt.tile < 16) || opt.tile & 1 || !(opt.reach >= .1 && opt.reach <= 10)) die("--sub 1 .. 16, --tile even and at least 16, --reach .1 .. 10");
#define X(n, d, e) opt.y.n = (float)(opt.um < 3.5 ? e : d);
    STYLE(X)
#undef X
    if (sty) read_style(sty);
    double t = now();
    if (scr_load(pos[0], &S)) die("cannot read %s", pos[0]);
    scr_box(&S);
    opt.seed = seed ? (unsigned)strtoul(seed, NULL, 0) : (unsigned)S.h.seed;
    bu = (S.h.nu - 2) / BL + 1, bv = (S.h.nv - 2) / BL + 1, bbox = xalloc(24 * (size_t)(bu * bv));
    par(bbox_part, NULL, bu * bv, 16);
    for (int64_t k = 0; k < scr_n(&S); k++) if (S.T[k] > Tend) Tend = S.T[k];
    if (opt.labels) coarse_make();
    float *R = outline_make(&opt.s);
    const size_t rb = (size_t)4 * opt.s.nz * opt.s.na;
    opt.s.R = room(&B[B_R], rb), opt.s.um = opt.um, opt.s.seed = opt.seed;
    ok(cudaMemcpy((void *)opt.s.R, R, rb, cudaMemcpyHostToDevice), "copy");
    free(R);
    opt.s.cy = opt.s.my * 1000 / opt.um + 40 * (unit(mix(opt.seed + 8)) - .5), opt.s.cx = opt.s.mx * 1000 / opt.um + 40 * (unit(mix(opt.seed + 9)) - .5);
    printf("%s: %lld x %lld points, %.1f x %.1f x %.1f mm, %.1f turns; read in %.2f s\n", pos[0], (long long)S.h.nu, (long long)S.h.nv, S.h.hi[0] - S.h.lo[0], S.h.hi[1] - S.h.lo[1], S.h.hi[2] - S.h.lo[2], Tend, now() - t);
    double a[3], b[3];
    if (!list) three(org, a), three(nn, b), box(pos[1], a, b);
    else {
        FILE *f = fopen(list, "rb");
        if (!f) die("cannot read %s", list);
        char l[4096], d[2048], x[512], y[512];
        while (fgets(l, sizeof l, f)) if (sscanf(l, "%2047s %511s %511s", d, x, y) == 3) three(x, a), three(y, b), box(d, a, b);
        fclose(f);
    }
    if (opt.times) printf("prepare %.3f, rays %.3f, labels %.3f, find %.3f, material %.3f, scanner %.3f s\n", tm[0], tm[1], tm[2], tm[3], tm[4], tm[5]);
    return 0;
}
