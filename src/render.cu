/* render: any box of a scroll (.scr) at any voxel size: the CT a scanner would give and the exact labels. docs/interfaces.md has the files, docs/style.md the look.

   render IN.scr OUTDIR --um 9.6|2.4 --org Z,Y,X --n NZ,NY,NX [--style FILE] [--seed N] [--labels 1] [--ct 1] [--list FILE] [--sub N] [--reach MM] [--tile N] [--cell 2|4|8]
   --ask tight: see.u8 holds how firmly sheets are pressed on both sides instead, 0 .. 255, to check drawings by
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
#include "fray.h"

#define DEV static __device__ __forceinline__
typedef unsigned long long u64;
enum { KP = 4, KV = KP + 1, KV2 = KV * KV, NATT = 4 };   /* the rays start from a KV x KV grid on each quad */
enum { Q_CUT_U0 = 256, Q_CUT_V0 = 512, Q_RAGGED = 1024, Q_BAD = 2048 };   /* besides SQ_*: torn at the quad's first edges; not whole; stretched between pieces that have come apart: no sheet there */
#define TOUCH .015f     /* mm: sheets nearer than this touch */
#define LOST .1f        /* mm: how far from the last papyrus a turn can be told where the next sheet is missing */
#define FUSE_FILL .012f /* mm: how far a fused face grows into the gap */

/* ---- the surface ---- */
typedef struct {   /* a quad with all that is needed of its surroundings. Corners: (0,0) (1,0) (1,1) (0,1) in (u, v) */
    float o[3];              /* its first corner, mm */
    f3 P[4], U[4], V[4], W[4];   /* from o: place, d/du, d/dv, d2/dudv a quad's side */
    float t[4], ply[4], T[4], occ[4];
    float lo[3], hi[3];      /* from o: the middle surface's box */
    int i, j;
    unsigned q;
    int nb[4];               /* the quads beside it, -u +u -v +v, in the same list; -1: none, or torn off */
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
typedef struct { float q, g, E, dph, p, own, ruin, full, snap, tight, exit, seam, firm; } side;   /* seam: how much of the line to the next sheet there is where they are pressed together, 0 without `press_break`;  own: mm of the gap that is this sheet's to spread its leaves in; ruin: 0 .. 1, crumbled; full: 0 .. 1, a dense mass (fray.h); snap: over 0 where the sheet is folded so sharply that it has snapped */
HD f3 quad_mean(const f3 *c, float a, float b) { return add(mul(add(mul(c[0], 1 - a), mul(c[1], a)), 1 - b), mul(add(mul(c[3], 1 - a), mul(c[2], a)), b)); }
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
    r.own = c->own * w0 + d->own * w1 + d[2].own * w2 + c[2].own * w3;
    r.ruin = c->ruin * w0 + d->ruin * w1 + d[2].ruin * w2 + c[2].ruin * w3;
    r.full = c->full * w0 + d->full * w1 + d[2].full * w2 + c[2].full * w3;
    r.tight = c->tight * w0 + d->tight * w1 + d[2].tight * w2 + c[2].tight * w3;
    r.exit = c->exit * w0 + d->exit * w1 + d[2].exit * w2 + c[2].exit * w3;
    r.snap = c->snap * w0 + d->snap * w1 + d[2].snap * w2 + c[2].snap * w3;
    r.firm = c->firm * w0 + d->firm * w1 + d[2].firm * w2 + c[2].firm * w3;
    r.seam = c->seam * w0 + d->seam * w1 + d[2].seam * w2 + c[2].seam * w3;
    return r;
}

/* ---- what the programs share ---- */
typedef struct { double s; int o[3], n[3]; } lat;   /* samples at (o + k + .5) s, k < n */
typedef struct {
    const quad *q; const side *sd;
    int K;                 /* small triangles: K x K x 2 a quad */
    float hand, step, thick, seg;   /* seg: prisms are cut to this height, mm */
    unsigned seed;
    float fine;            /* mm: the distance of the samples of the picture */
    int even;              /* the two lines at pressed places drawn alike */
    int ask;               /* see: how firmly pressed on both sides, instead, for checks */
    int label;             /* 1: also the gaps and the places of missing papyrus */
    const f3 *vt;          /* the small triangles' corners, place and normal, (K+1)^2 a quad, of the quads near the block at work */
    const unsigned *slot;  /* where in vt a quad's are */
    float fray, lift, crumble, dense, press, touch, breaks, faint, muddle, line, bond, closes, crooked, litter, rolls;   /* the dials of fray.h */
    bends B;
    const float *lv;       /* [2 NLEAF a corner of a small triangle, as vt] where each leaf begins and ends, mm from the middle surface; between the corners straight on, so leaves keep their order */
    const float *by;       /* from where a place is to where it was before the scroll was bent, 3 a node; NULL: it was not */
    int bR, bo[3], bn[3];  /* the nodes: every bR-th sample of the lattice, from bo, bn of them */
} geo;
HD f3 was(const geo *g, int z, int y, int x, f3 p)   /* p: the place of the lattice's sample z y x. Between the nodes straight on: bends are smooth, that is right to .7 um */
{
    if (!g->by) return p;
    const int c[3] = {z - g->bo[0] * g->bR, y - g->bo[1] * g->bR, x - g->bo[2] * g->bR}, i[3] = {c[0] / g->bR, c[1] / g->bR, c[2] / g->bR};
    const float r = 1.f / g->bR, f[3] = {(c[0] - i[0] * g->bR) * r, (c[1] - i[1] * g->bR) * r, (c[2] - i[2] * g->bR) * r};
    float d[3] = {0, 0, 0};
    for (int k = 0; k < 8; k++) {
        const float w = (k >> 2 ? f[0] : 1 - f[0]) * (k >> 1 & 1 ? f[1] : 1 - f[1]) * (k & 1 ? f[2] : 1 - f[2]);
        if (w == 0) continue;
        const float *b = g->by + 3 * (((size_t)(i[0] + (k >> 2)) * g->bn[1] + i[1] + (k >> 1 & 1)) * g->bn[2] + i[2] + (k & 1));
        for (int e = 0; e < 3; e++) d[e] += w * b[e];
    }
    return F3(p.z + d[0], p.y + d[1], p.x + d[2]);
}
HD int um64(int i, float a, float step) { return (int)((((double)i + a) * step * 1000 + 8192) * FX); }   /* 1/64 um along the sheet, never below 0 */
HD stack leaves_at(const geo *g, const quad *q, const side sd[2], float a, float b)
{
    const float in = q->q & SQ_FLAKE ? 0 : sd[0].own, out = q->q & SQ_FLAKE ? 0 : sd[1].own;
    const float firm = .5f * (sd[0].firm + sd[1].firm), seam[3] = {sd[0].seam, sd[1].seam, 1 - firm};
    stack k = stack_of(g->fray, g->lift, sd[0].full, g->seed, bil(q->t, a, b), bil(q->ply, a, b), in, out, sd[0].ruin, sd[0].tight, sd[1].tight, g->line, g->line * g->bond, g->breaks > 0 ? seam : 0, g->closes, g->even, um64(q->i, a, g->step), um64(q->j, b, g->step));
    k.firm = firm;
    return k;
}
__global__ void k_unbend(geo g, double s, float *by)
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)g.bn[0] * g.bn[1] * g.bn[2]) return;
    const f3 p = F3((float)(((g.bo[0] + (int)(k / g.bn[2] / g.bn[1])) * g.bR + .5) * s), (float)(((g.bo[1] + (int)(k / g.bn[2] % g.bn[1])) * g.bR + .5) * s), (float)(((g.bo[2] + (int)(k % g.bn[2])) * g.bR + .5) * s)), d = sub(unbend(&g.B, p, NULL, NULL), p);
    by[3 * k] = d.z, by[3 * k + 1] = d.y, by[3 * k + 2] = d.x;
}
/* one small triangle, swept along its normals: x = x0 + l1 e1 + l2 e2 + d (n0 + l1 m1 + l2 m2) */
typedef struct { f3 x0, e1, e2, n0, m1, m2, c, nc; float a0, b0, a1, b1, a2, b2, turn; } tri;
DEV stack stack_at(const geo *g, unsigned qi, int m, float l1, float l2, const quad *q, const side sd[2], float a, float b)   /* the leaves at a place of small triangle m */
{
    const int K = g->K, ia = (m >> 1) / K, ib = (m >> 1) % K, w = m & 1;
    const float *v = g->lv + (size_t)g->slot[qi] * 2 * NLEAF * (K + 1) * (K + 1), *v0 = v + 2 * NLEAF * (ia * (K + 1) + ib), *v1 = v + 2 * NLEAF * ((ia + 1) * (K + 1) + ib + w), *v2 = v + 2 * NLEAF * ((ia + 1 - w) * (K + 1) + ib + 1);
    l1 = maxf(l1, 0), l2 = maxf(l2, 0);
    const float l = l1 + l2 > 1 ? 1 / (l1 + l2) : 1, h = .5f * (bil(q->t, a, b) + bil(q->ply, a, b));
    l1 *= l, l2 *= l;
    stack k;
    k.S = 0;
    for (int i = 0; i < NLEAF; i++) {
        const int j = i + NLEAF;
        k.at[i] = v0[i] + l1 * (v1[i] - v0[i]) + l2 * (v2[i] - v0[i]), k.to[i] = v0[j] + l1 * (v1[j] - v0[j]) + l2 * (v2[j] - v0[j]), k.S += k.to[i] - k.at[i];
    }
    k.litter = g->litter, k.rolls = g->rolls, k.firm = .5f * (sd[0].firm + sd[1].firm);
    k.tight[0] = shut_by(sd[0].tight, sd[0].own, g->closes, g->even), k.tight[1] = shut_by(sd[1].tight, sd[1].own, g->closes, g->even);
    k.own[0] = minf(-h - sd[0].own, k.at[0]), k.own[1] = maxf(h + sd[1].own, k.to[NLEAF - 1]), k.u = um64(q->i, a, g->step), k.v = um64(q->j, b, g->step);
    return k;
}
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
    const float dl = d * 40, l0 = floorf(dl);
    float leaf = noise2(u * 5, v * 5, g->seed + 14 + 97u * (unsigned)((int)l0 + 64)) - .5f;   /* leaves of 25 um */
    if (g->fray > 0) {   /* they end slanting and ragged, not in walls */
        const float x = dl - l0, next = noise2(u * 5, v * 5, g->seed + 14 + 97u * (unsigned)((int)l0 + 65)) - .5f;
        leaf = 1.5f * (leaf * (1 - x) + next * x) + .7f * (noise3(u * 22, v * 22, d * 110 + 500, g->seed + 15) - .5f);
    }
    const float bump = 16 * a * (1 - a) * b * (1 - b), own = q->q & SQ_MISSING ? -.25f : .25f;
    if (bil(q->occ, a, b) + own * bump + .68f * e + .3f * leaf < .5f) return 0;
    const float w = .010f + .03f * (e + .3f) + .02f * leaf;   /* half a crack, mm */
    if (g->crooked > 0) {   /* a crack wanders, leans from leaf to leaf, and here and there it is bridged */
        for (int k = 0; k < 2; k++) {
            const int far = q->q & (k ? SQ_CUT_V : SQ_CUT_U) ? 1 : 0, near = q->q & (k ? Q_CUT_V0 : Q_CUT_U0) ? 1 : 0;
            if (!(far | near)) continue;
            const double l = k ? u : v;
            const unsigned r = g->seed + 16 + 5u * (unsigned)k;
            const float x = (k ? b : a) * g->step, at = g->crooked * (.20f * (noise2(l * 1.7, 3.5, r) - .5f) + .12f * (noise2(l * 6, 7.5, r + 1) - .5f) + 2.4f * d * (noise2(l * 1.1, 11.5, r + 2) - .5f) + .05f * leaf), wide = w + .05f * (noise2(l * 3.5, 15.5, r + 3) - .6f);
            if ((far && fabsf(x - g->step - at) < wide) || (near && fabsf(x - at) < wide)) return 0;
        }
        return 1;
    }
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

#define CRUMBS .015f   /* mm */
HD float crumbs(const geo *g, const side *s) { if (!(s->tight > 0 && s->g > 0)) return 0; const float t = shut_by(s->tight, s->own, g->closes, g->even); return g->even ? evenly(t) * clampf(s->g - s->own, 0, 2.5f * CRUMBS) : t * clampf(s->g - s->own, 0, CRUMBS); }   /* pressed: what lies this far beyond a sheet's own air and is nobody's is filled too, by the nearer sheet. Leaves cannot be told to go there, they might cross */
/* ---- finding the prism of every sample ---- */
/* a sample's key: 2 bits class (0 papyrus, 2 a missing sheet's place, 3 gap), 23 bits how far out in the prism, 28 bits quad, 11 bits triangle. The least wins */
#define NOKEY (~0ull)
typedef struct { unsigned q, m; int s; } item;   /* s: which piece of the height, times 4, plus 0 sheet, 1 gap on the recto side, 2 on the verso side */
#define CURVE 14.f   /* 1/mm: how sharply a bend may curve; what the straight box of six bent corners has to be wider by */
HD void prism_box(const geo *g, const quad *q, const tri *t, float d0, float d1, float lo[3], float hi[3], f3 fr[4], float slack[3])   /* fr, slack (or NULL): the prism as an affine frame, middle and the rows that give l1 - 1/3, l2 - 1/3, d - middle; and how far those may be out */
{
    const float dm = .5f * (d0 + d1), dh = .5f * (d1 - d0);
    const f3 n = mad(t->n0, add(t->m1, t->m2), 1 / 3.f);
    f3 v[3] = {t->e1, t->e2, n}, c = mad(t->c, n, dm), mm[2] = {t->m1, t->m2};
    if (g->by) { const f3 o = F3(q->o[0], q->o[1], q->o[2]); f3 u[5] = {v[0], v[1], v[2], mm[0], mm[1]}; c = sub(bend_with(&g->B, add(c, o), u, 5), o); v[0] = u[0], v[1] = u[1], v[2] = u[2], mm[0] = u[3], mm[1] = u[4]; }
    lo[0] = lo[1] = lo[2] = 1e30f, hi[0] = hi[1] = hi[2] = -1e30f;
    for (int k = 0; k < 6; k++) {
        const float l1 = (k >> 1) == 1 ? 2 / 3.f : -1 / 3.f, l2 = (k >> 1) == 2 ? 2 / 3.f : -1 / 3.f, h = k & 1 ? dh : -dh;
        const f3 p = mad(mad(mad(mad(mad(c, v[0], l1), v[1], l2), v[2], h), mm[0], l1 * (dm + h)), mm[1], l2 * (dm + h));
        lo[0] = minf(lo[0], p.z), lo[1] = minf(lo[1], p.y), lo[2] = minf(lo[2], p.x), hi[0] = maxf(hi[0], p.z), hi[1] = maxf(hi[1], p.y), hi[2] = maxf(hi[2], p.x);
    }
    const float w = g->by ? CURVE / 8 * ((d1 - d0) * (d1 - d0) + maxf(dot(t->e1, t->e1), dot(t->e2, t->e2))) : 0;
    for (int d = 0; d < 3; d++) lo[d] -= w, hi[d] += w;
    if (!fr) return;
    const f3 a = mad(v[0], mm[0], dm), b = mad(v[1], mm[1], dm), bn = cross(b, v[2]);
    const float det = dot(a, bn), i = fabsf(det) > 1e-14f ? 1 / det : 0;   /* 0: nothing is left out */
    fr[0] = c, fr[1] = mul(bn, i), fr[2] = mul(cross(v[2], a), i), fr[3] = mul(cross(a, b), i);
    const float out_ = 2 * w + dh * (sqrtf(dot(mm[0], mm[0])) + sqrtf(dot(mm[1], mm[1]))) + 2e-4f;
    for (int e = 0; e < 3; e++) slack[e] = out_ * sqrtf(dot(fr[1 + e], fr[1 + e])) + (e < 2 ? .02f : dh);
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
    { float m = 0; for (int c = 0; c < 2 * KV2; c++) m = maxf(m, g.sd[(size_t)k * 2 * KV2 + c].own); r += m; }
    if (g.label) { float m = 0; for (int c = 0; c < 2 * KV2; c++) { const float e = g.sd[(size_t)k * 2 * KV2 + c].g; m = maxf(m, e < 0 ? .25f : e); } r += m; }
    float lo[3], hi[3];
    int a[3], b[3];
    for (int d = 0; d < 3; d++) lo[d] = q->lo[d] - r, hi[d] = q->hi[d] + r;
    if (g.by) {   /* the bent quad lies in a ball round where its middle goes */
        const f3 o = F3(q->o[0], q->o[1], q->o[2]), c = F3(.5f * (lo[0] + hi[0]), .5f * (lo[1] + hi[1]), .5f * (lo[2] + hi[2])), e = F3(hi[0] - c.z, hi[1] - c.y, hi[2] - c.x), n = sub(bend(&g.B, add(c, o)), o);
        const float far1 = sqrtf(dot(e, e)), R = minf(far1 * 2.2f, far1 + 2 * bend_reach(&g.B));
        const float m[3] = {n.z, n.y, n.x};
        for (int d = 0; d < 3; d++) lo[d] = m[d] - R, hi[d] = m[d] + R;
    }
    if (cell_range(&L, q, lo, hi, a, b)) { const unsigned at = atomicAdd(cnt, 1u); out[at] = (unsigned)k, slot[k] = at; }
}
__global__ void k_verts(geo g, const unsigned *list, unsigned n, f3 *vt, float *lv)
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int V = g.K + 1;
    if (k >= (size_t)n * V * V) return;
    const quad *q = g.q + list[k / (V * V)];
    const int m = (int)(k % (V * V));
    const float a = (float)(m / V) / g.K, b = (float)(m % V) / g.K;
    vt[2 * k] = place(q, a, b), vt[2 * k + 1] = normal(q, a, b, g.hand);
    if (!(g.fray > 0)) return;
    const side *sd = g.sd + (size_t)list[k / (V * V)] * 2 * KV2, both[2] = {side_at(sd, a, b, 0), side_at(sd, a, b, 1)};
    const stack l = leaves_at(&g, q, both, a, b);
    for (int i = 0; i < NLEAF; i++) lv[2 * NLEAF * k + i] = l.at[i], lv[2 * NLEAF * k + NLEAF + i] = l.to[i];
}
__global__ void k_items(geo g, lat L, const unsigned *list, unsigned n, item *out, unsigned most, unsigned *cnt)   /* counts them all, writes the first `most` */
{
    const u64 k = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned per = 2u * g.K * g.K;
    if (k >= (u64)n * per) return;
    const unsigned qi = list[k / per], m = (unsigned)(k % per);
    const quad *q = g.q + qi;
    const side *sd = g.sd + (size_t)qi * 2 * KV2;
    const tri t = tri_of(&g, qi, (int)m);
    const float a[3] = {t.a0, t.a1, t.a2}, b[3] = {t.b0, t.b1, t.b2};
    float h = 0, top[2] = {0, 0}, own[2] = {0, 0};
    int none[2] = {0, 0};
    for (int c = 0; c < 3; c++) {
        const float hc = .5f * (bil(q->t, a[c], b[c]) + bil(q->ply, a[c], b[c]));
        h = maxf(h, hc);
        for (int w = 0; w < 2; w++) { const side s = side_at(sd, a[c], b[c], w); if (s.g < 0) none[w] = 1; top[w] = maxf(top[w], hc + s.g), own[w] = maxf(own[w], hc + s.own); }
    }
    h += FUSE_FILL;
    const float more = g.press > 0 || g.touch > 0 ? g.even ? 2.5f * CRUMBS : CRUMBS : 0;
    float in = maxf(h, own[0]) + more, out_ = maxf(h, own[1]) + more;
    if (g.fray > 0 && !g.label && !(q->q & (SQ_FLAKE | SQ_FUSED_IN | SQ_FUSED_OUT))) {   /* nothing but papyrus is asked for */
        const float far_ = g.rolls > 0 ? 1e30f : g.litter > 0 ? HEAP : .05f;
        in = out_ = -1e30f;
        for (int c = 0; c < 3; c++) { const side both[2] = {side_at(sd, a[c], b[c], 0), side_at(sd, a[c], b[c], 1)}; const stack k6 = stack_at(&g, qi, (int)m, c == 1, c == 2, q, both, a[c], b[c]); in = maxf(in, minf(-k6.at[0] + far_, -k6.own[0] + more)), out_ = maxf(out_, minf(k6.to[NLEAF - 1] + far_, k6.own[1] + more)); }
    }
    for (int kind = 0; kind < (g.label && !(q->q & SQ_FLAKE) ? 3 : 1); kind++) {
        /* the height of the prism from d0 to d1, cut into pieces; the same pieces whatever the box */
        float d0 = -in - 1e-4f, d1 = out_ + 1e-4f;
        if (kind) {
            const int w = kind - 1;
            const float e = none[w] ? h + .25f : top[w] * 1.001f + 1e-4f;
            float hl = 1e30f;
            for (int c = 0; c < 3; c++) hl = minf(hl, .5f * (bil(q->t, a[c], b[c]) + bil(q->ply, a[c], b[c])) + minf(side_at(sd, a[c], b[c], w).own, 0));
            if (w) d0 = hl, d1 = e; else d0 = -e, d1 = -hl;
        }
        const int s0 = (int)floorf(d0 / g.seg), s1 = (int)floorf(d1 / g.seg);
        for (int s = s0; s <= s1; s++) {
            float lo[3], hi[3];
            int ca[3], cb[3];
            prism_box(&g, q, &t, maxf(d0, s * g.seg), minf(d1, (s + 1) * g.seg), lo, hi, NULL, NULL);
            if (!cell_range(&L, q, lo, hi, ca, cb)) continue;
            const unsigned at = atomicAdd(cnt, 1u);
            if (at < most) { item e; e.q = qi, e.m = m, e.s = s * 4 + kind; out[at] = e; }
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
    float lo[3], hi[3], slack[3];
    f3 fr[4];
    int a[3], b[3];
    prism_box(&g, q, &t, s * g.seg, (s + 1) * g.seg, lo, hi, fr, slack);
    if (!cell_range(&L, q, lo, hi, a, b)) return;
    const float sp = (float)L.s;
    const f3 p0 = F3((float)((a[0] + .5) * L.s - q->o[0]), (float)((a[1] + .5) * L.s - q->o[1]), (float)((a[2] + .5) * L.s - q->o[2]));
    for (int z = maxi(a[0], L.o[0]); z <= mini(b[0], L.o[0] + L.n[0] - 1); z++) for (int y = maxi(a[1], L.o[1]); y <= mini(b[1], L.o[1] + L.n[1] - 1); y++) for (int x = maxi(a[2], L.o[2]); x <= mini(b[2], L.o[2] + L.n[2] - 1); x++) {
        const size_t at = ((size_t)(z - L.o[0]) * L.n[1] + (y - L.o[1])) * L.n[2] + (x - L.o[2]);
        const f3 ps = F3(p0.z + (z - a[0]) * sp, p0.y + (y - a[1]) * sp, p0.x + (x - a[2]) * sp), pc = sub(ps, fr[0]);
        if (g.by) {   /* most samples of the box lie beside the prism: seen without going back through the bends */
            const float r1 = dot(fr[1], pc), r2 = dot(fr[2], pc);
            if (r1 < -1 / 3.f - slack[0] || r2 < -1 / 3.f - slack[1] || r1 + r2 > 1 / 3.f + slack[0] + slack[1] || fabsf(dot(fr[3], pc)) > slack[2]) continue;
        }
        const f3 p = was(&g, z, y, x, ps);
        float l1, l2, d;
        if (!solve(&t, p, &l1, &l2, &d)) continue;
        const float l0 = 1 - l1 - l2, qa = clampf(l0 * t.a0 + l1 * t.a1 + l2 * t.a2, 0, 1), qb = clampf(l0 * t.b0 + l1 * t.b1 + l2 * t.b2, 0, 1);
        const int w = d > 0;
        const float h = .5f * (bil(q->t, qa, qb) + bil(q->ply, qa, qb)), ad = fabsf(d);
        const side sa = side_at(sd, qa, qb, w);
        const float hx = h + grow(q, &sa, w);
        u64 kk;
        if (g.fray > 0 && !(q->q & SQ_FLAKE)) {
            const float end = h + (q->q & (w ? SQ_FUSED_OUT : SQ_FUSED_IN) && sa.own >= 0 ? maxf(hx - h, sa.own) : sa.own);
            if (ad <= end) {
                if (kind) continue;
                side both[2];
                both[w] = sa, both[!w] = side_at(sd, qa, qb, !w);
                const stack k6 = stack_at(&g, e.q, (int)e.m, l1, l2, q, both, qa, qb);
                const leaf f = leaf_in(&k6, g.fray, g.seed, sa.ruin, d, g.label ? .5f : .03f);
                int st = f.st;
                if (!g.label && st != LF_ON && (st != LF_BETWEEN || d < k6.at[f.i]) && covered(&k6, d, g.fine) > .02f) st = LF_ON;   /* in part */
                if (st == (w ? LF_OUT : LF_IN) && hx > h && welded(g.seed, k6.u, k6.v) > (g.label ? .5f : .03f)) st = LF_ON;   /* fused: it fills its side */
                const int pr = present(&g, q, qa, qb, f.w * bil(q->t, qa, qb)) && sa.snap + both[!w].snap <= 0;
                if ((st != LF_ON || !pr) && !g.label) continue;
                kk = key_of(!pr ? (st == LF_ON || st == LF_BETWEEN ? 2 : 3) : st == LF_ON ? 0 : st == LF_BETWEEN ? 1 : 3, ad / maxf(end, 1e-6f) * (st == LF_IN || st == LF_OUT ? 1e-3f : .999f), e.q, e.m);
            } else if (!kind) {
                const float past = crumbs(&g, &sa);
                if (ad > end + past || !present(&g, q, qa, qb, w ? h : -h) || sa.snap + side_at(sd, qa, qb, !w).snap > 0) continue;
                kk = key_of(0, .9991f + .0008f * (ad - end) / past, e.q, e.m);
            } else {
                if (kind != 1 + w || (sa.g < 0 ? ad > h + .25f : ad > h + sa.g * 1.001f + 1e-4f)) continue;
                kk = key_of(3, .002f + (ad - h) * .125f, e.q, e.m);
            }
        } else if (ad <= hx) {
            if (kind) continue;
            const int pr = present(&g, q, qa, qb, d);
            if (!pr && !g.label) continue;
            kk = key_of(pr ? 0 : 2, ad / hx * .999f, e.q, e.m);
        } else {
            if (kind != 1 + w) continue;
            if (sa.g < 0 ? ad > h + .25f : ad > h + sa.g * 1.001f + 1e-4f) continue;
            kk = key_of(3, (ad - h) * .125f, e.q, e.m);
        }
        atomicMin(&key[at], kk);
    }
}
typedef struct { const quad *q; const side *sd; float a, b, d, h; f3 n; stack k; leaf f; f3 by, at; float part; } hit;   /* where a sample is; at: its place in the scroll as it was before the bends, mm */
DEV int hit_of(const geo *g, const lat *L, u64 key, int z, int y, int x, hit *h)
{
    if (key == NOKEY) return 0;
    const unsigned qi = (unsigned)(key >> 11) & 0xfffffffu, m = (unsigned)key & 2047u;
    const quad *q = g->q + qi;
    const tri t = tri_of(g, qi, (int)m);
    const f3 here = F3((float)((z + .5) * L->s - q->o[0]), (float)((y + .5) * L->s - q->o[1]), (float)((x + .5) * L->s - q->o[2])), p = was(g, z, y, x, here);
    h->by = sub(p, here), h->at = F3(q->o[0] + p.z, q->o[1] + p.y, q->o[2] + p.x);
    float l1 = 0, l2 = 0, d = 0;
    if (!solve(&t, p, &l1, &l2, &d)) { if (!(l1 > -.1f && l2 > -.1f && l1 + l2 < 1.1f)) return 0; }
    const float l0 = 1 - l1 - l2;
    h->part = 1, h->q = q, h->sd = g->sd + (size_t)qi * 2 * KV2, h->a = clampf(l0 * t.a0 + l1 * t.a1 + l2 * t.a2, 0, 1), h->b = clampf(l0 * t.b0 + l1 * t.b1 + l2 * t.b2, 0, 1), h->d = d;
    h->h = .5f * (bil(q->t, h->a, h->b) + bil(q->ply, h->a, h->b));
    const f3 n = mad(mad(t.n0, t.m1, l1), t.m2, l2);
    const float l = dot(n, n);
    h->n = l > 1e-12f ? mul(n, 1 / sqrtf(l)) : t.nc;
    if (g->fray > 0 && !(q->q & SQ_FLAKE)) {
        const side both[2] = {side_at(h->sd, h->a, h->b, 0), side_at(h->sd, h->a, h->b, 1)};
        h->k = stack_at(g, qi, (int)m, l1, l2, q, both, h->a, h->b), h->f = leaf_in(&h->k, g->fray, g->seed, both[0].ruin, d, g->label ? .5f : .03f);
        if (!g->label && key >> 62 == 0) {   /* the share of the sample that is papyrus; where it lies in a gap that something fills (a bridge, a weld, crumbs), all of it */
            const int i = h->f.i;
            const float in = d < h->k.at[i] || d > h->k.to[i] ? h->f.st == LF_ON ? h->f.part : 0 : 0, c = covered(&h->k, d, g->fine);
            const float weld = (h->f.st == LF_IN || h->f.st == LF_OUT) && q->q & (h->f.st == LF_OUT ? SQ_FUSED_OUT : SQ_FUSED_IN) ? welded(g->seed, h->k.u, h->k.v) : 0;
            h->part = d < h->k.own[0] || d > h->k.own[1] ? 1 : c + (1 - c) * maxf(in, weld);
            if (h->f.litter > 0) h->part = maxf(c, h->f.litter);
            else if (!(h->part > .02f)) h->part = 1;   /* crumbs */
        }
        if (key >> 62 == 0 && (both[0].tight > 0 || both[1].tight > 0) && (h->f.st == LF_IN || h->f.st == LF_OUT)) h->f.w = h->f.st == LF_IN ? -.47f : .47f, h->f.st = LF_ON;   /* crumbs in the last of the gap */
        if (g->label && (key >> 62 == 0 || key >> 62 == 1)) {   /* a leaf leans from its sheet as its distance to the middle changes: the normal of its own small triangle */
            const stack k0 = stack_at(g, qi, (int)m, 0, 0, q, both, h->a, h->b), k1 = stack_at(g, qi, (int)m, 1, 0, q, both, h->a, h->b), k2 = stack_at(g, qi, (int)m, 0, 1, q, both, h->a, h->b);
            const int i = h->f.i;
            const float m0 = .5f * (k0.at[i] + k0.to[i]), m1 = .5f * (k1.at[i] + k1.to[i]) - m0, m2 = .5f * (k2.at[i] + k2.to[i]) - m0;
            const f3 c = cross(add(t.e1, mad(mul(t.n0, m1), t.m1, m0 + m1)), add(t.e2, mad(mul(t.n0, m2), t.m2, m0 + m2)));
            const float cl = dot(c, c);
            if (cl > 1e-20f) h->n = mul(c, (dot(c, h->n) < 0 ? -1.f : 1.f) / sqrtf(cl));
        }
    }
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
typedef struct { float t, T, h, side, cos, there, flake; unsigned q; float a, b; int found; } met;
DEV int ray_quad(const geo *g, const f3 *pt, unsigned qi, f3 org, const float oo[3], f3 dir, met *r)
{
    const quad *q = g->q + qi;
    const f3 o = F3(org.z + (oo[0] - q->o[0]), org.y + (oo[1] - q->o[1]), org.x + (oo[2] - q->o[2]));
    const int loose = (q->q & SQ_FLAKE) != 0;
    float t0 = 0, t1 = r->t;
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
        if (u < -1e-4f || v < -1e-4f || u + v > 1 + 1e-4f || t < 0 || t >= r->t) continue;
        const float a = (ia + u + (w ? 0 : v)) / KP, b = (ib + v + (w ? u : 0)) / KP;
        if (loose) { r->flake = minf(r->flake, t - 2 * bil(q->t, a, b)); continue; }
        const f3 n = cross(e1, e2);
        const float l = dot(n, n), cs = l > 0 ? dot(n, dir) * g->hand / sqrtf(l) : 0;
        r->t = t, r->T = bil(q->T, a, b), r->h = .5f * (bil(q->t, a, b) + bil(q->ply, a, b)), r->side = cs > 0 ? -1.f : 1.f, r->cos = fabsf(cs), r->there = q->q & SQ_MISSING ? 0.f : 1.f, r->q = qi, r->a = a, r->b = b, found = 1;   /* going with its normal: meets its recto */
    }
    return found;
}
typedef struct { unsigned q; float a, b, room, least, cap; } facing;   /* what a point's ray met: the quad (~0: none), where on it, and the air there, mm */
DEV met cast(const geo *g, const grid *G, const f3 *pt, unsigned qi, f3 org, f3 dir, float reach)   /* the first sheet along a ray from org (from quad qi's corner) */
{
    const quad *q = g->q + qi;
    met r = {.t = reach, .cos = 1, .there = 1, .flake = 1e9f, .q = ~0u};
    const float od[3] = {org.z + (q->o[0] - G->lo[0]), org.y + (q->o[1] - G->lo[1]), org.x + (q->o[2] - G->lo[2])}, dd[3] = {dir.z, dir.y, dir.x};
    int c[3], st[3];
    float next[3], inc[3];
    for (int d = 0; d < 3; d++) {
        c[d] = (int)floorf(od[d] / G->cell), st[d] = dd[d] > 0 ? 1 : -1;
        const float i = fabsf(dd[d]) > 1e-9f ? 1 / dd[d] : 1e30f;
        inc[d] = fabsf(G->cell * i), next[d] = fabsf(dd[d]) > 1e-9f ? ((c[d] + (dd[d] > 0)) * G->cell - od[d]) * i : 1e30f;
    }
    float at = 0;
    while (at <= r.t) {
        if (c[0] >= 0 && c[1] >= 0 && c[2] >= 0 && c[0] < G->n[0] && c[1] < G->n[1] && c[2] < G->n[2]) {
            const size_t ci = ((size_t)c[0] * G->n[1] + c[1]) * G->n[2] + c[2];
            for (unsigned e = G->start[ci]; e < G->start[ci + 1]; e++) if (G->idx[e] != qi) r.found |= ray_quad(g, pt, G->idx[e], org, q->o, dir, &r);
        }
        const int d = next[0] < next[1] ? (next[0] < next[2] ? 0 : 2) : next[1] < next[2] ? 1 : 2;
        at = next[d], next[d] += inc[d], c[d] += st[d];
    }
    return r;
}
DEV float inside(const quad *q, float a, float b, float hand, f3 dir)   /* how far one can go that way from the sheet before its own normals meet, mm: the least radius it is bent with towards there */
{
    const float e = .04f;
    const f3 xa = sub(place(q, a + e, b), place(q, a - e, b)), xb = sub(place(q, a, b + e), place(q, a, b - e)), na = sub(normal(q, a + e, b, hand), normal(q, a - e, b, hand)), nb = sub(normal(q, a, b + e, hand), normal(q, a, b - e, hand));
    const float s = dot(dir, normal(q, a, b, hand)) < 0 ? 1.f : -1.f;   /* the normals close up on the side they are bent towards */
    const float E = dot(xa, xa), F = dot(xa, xb), G = dot(xb, xb), L = s * dot(na, xa), M = s * .5f * (dot(na, xb) + dot(nb, xa)), N = s * dot(nb, xb), D = E * G - F * F;
    if (!(D > 1e-16f)) return 0;
    const float tr = (L * G - 2 * M * F + N * E) / D, dt = (L * N - M * M) / D, k = .5f * tr + sqrtf(maxf(.25f * tr * tr - dt, 0));
    return k > 1e-3f ? 1 / k : 1e3f;
}
__global__ void k_rays(geo g, grid G, const f3 *pt, int nq, float reach, float Tend, side *out, facing *meets)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nq * KV2) return;
    const int qi = k / KV2;
    const quad *q = g.q + qi;
    side r[2];
    facing m[2];
    const float a = (float)(k % KV2 / KV) / KP, b = (float)(k % KV) / KP;
    const float h = .5f * (bil(q->t, a, b) + bil(q->ply, a, b)), T = bil(q->T, a, b), def = 1 / (2.3f * h + 1e-6f);
    const f3 o = F3(q->o[0], q->o[1], q->o[2]);
    int have[2] = {0, 0};
    for (int w = 0; w < 2; w++) {
        r[w].q = def, r[w].g = -1, r[w].E = 0, r[w].dph = 0, r[w].p = 1, r[w].own = 0, r[w].ruin = 0, r[w].full = 0, r[w].snap = 0, r[w].tight = 0, r[w].firm = 0, r[w].exit = 1;
        m[w].q = ~0u, m[w].a = m[w].b = m[w].room = m[w].least = m[w].cap = 0;
        if (g.fray > 0 && q->near && q->q & SQ_FLAKE && !(q->q & (SQ_MISSING | Q_BAD))) {   /* a flake looks back: its corners may lie between the sheet's own rays */
            const f3 back = mul(normal(q, a, b, g.hand), w ? 1.f : -1.f);
            if (!(dot(back, back) < .5f)) {
                const met e = cast(&g, &G, pt, (unsigned)qi, pt[k], back, minf(reach, .8f));
                if (e.found) m[w].q = e.q << 1 | (e.side > 0), m[w].a = e.a, m[w].b = e.b, m[w].room = maxf(e.t * e.cos - e.h - bil(q->t, a, b) - .015f, 0);
            }
        }
        if (!q->near || q->q & (SQ_FLAKE | Q_BAD)) continue;
        const f3 dir = mul(normal(q, a, b, g.hand), w ? 1.f : -1.f), org = mad(pt[k], dir, .5f * h);
        if (dot(dir, dir) < .5f) continue;
        const met e = cast(&g, &G, pt, (unsigned)qi, org, dir, reach);
        const float D = e.t + .5f * h, hf = e.h / maxf(e.cos, .3f);   /* a leaning neighbour's face is met earlier */
        if (g.fray > 0) {
            const f3 at = add(pt[k], o);
            r[w].ruin = ruin_at(g.crumble, g.seed, at), r[w].full = g.dense > 0 ? dense_at(g.dense, g.seed, at) : 0, r[w].tight = pressed_at(g.press, g.even, g.seed, at), r[w].firm = maxf(firm_at(g.faint, g.seed, at), mud_at(g.muddle, g.seed, at));
            if (r[w].tight > 0 && g.label) {
                const f3 du = quad_mean(q->U, a, b), dv = quad_mean(q->V, a, b);
                const float lu = dot(du, du), lv = dot(dv, dv);
                if (lu > 1e-12f && lv > 1e-12f) r[w].exit = way_out(g.press, g.even, g.seed, at, mul(du, 1 / sqrtf(lu)), mul(dv, 1 / sqrtf(lv)));
            }
            /* its share of the air: the least that five rays see, not past where its own normals meet */
            float room = e.found ? (D - h) * maxf(e.cos, .3f) - e.h : .6f * reach, loose = e.flake + .5f * h - h;
            const f3 mid = add(mad(pt[k], dir, h + .5f * maxf(D - h - hf, 0)), o);
            const float mine = e.found ? share(g.seed, mid) : .5f;
            r[w].seam = g.breaks <= 0 ? 0 : e.found ? seam_at(g.seed, mid) * (1 - maxf(firm_at(g.faint, g.seed, mid), mud_at(g.muddle, g.seed, mid))) : 1.f;
            if (e.found && g.touch > 0) r[w].tight = maxf(r[w].tight, touch_at(g.touch, g.seed, mid));
            float bent = inside(q, a, b, g.hand, dir);
            for (int c = 0; c < 4; c++) {
                const float a2 = a + (c == 0 ? -.125f : c == 1 ? .125f : 0), b2 = b + (c == 2 ? -.125f : c == 3 ? .125f : 0);
                const f3 d2 = mul(normal(q, a2, b2, g.hand), w ? 1.f : -1.f);
                if (dot(d2, d2) < .5f) { room = bent = 0; break; }
                bent = minf(bent, inside(q, a2, b2, g.hand, d2));
                const met f = cast(&g, &G, pt, (unsigned)qi, mad(place(q, a2, b2), d2, .5f * h), d2, minf(reach, .8f));
                if (f.found) room = minf(room, (f.t - .5f * h) * maxf(f.cos, .3f) - f.h);
                loose = minf(loose, f.flake - .5f * h);
            }
            /* the bending jumps where quads meet: both sides count */
            if (a == 0 && q->nb[0] >= 0) bent = minf(bent, inside(g.q + q->nb[0], .96f, b, g.hand, dir));
            if (a == 1 && q->nb[1] >= 0) bent = minf(bent, inside(g.q + q->nb[1], .04f, b, g.hand, dir));
            if (b == 0 && q->nb[2] >= 0) bent = minf(bent, inside(g.q + q->nb[2], a, .96f, g.hand, dir));
            if (b == 1 && q->nb[3] >= 0) bent = minf(bent, inside(g.q + q->nb[3], a, .04f, g.hand, dir));
            const float turn = .5f * bent - h;
            if (turn < -.65f * h) r[w].snap = 1;
            const float part = room > .002f ? (.97f * room - .001f) * (w ? mine : 1 - mine) : .5f * (room - .002f);
            r[w].own = clampf(minf(minf(part, loose > .015f ? loose - .015f : 0), turn), THINNEST * h, e.found ? OWN_MOST : .5f * OWN_MOST);
            if (q->q & (SQ_MISSING | (w ? SQ_FUSED_OUT : SQ_FUSED_IN))) r[w].own = minf(r[w].own, q->q & SQ_MISSING ? 0 : maxf(part, 0) * r[w].tight);   /* fused: it has nothing to part into; pressed, it fills its share like the others */
            if (e.found) m[w].q = e.q << 1 | (e.side > 0), m[w].a = e.a, m[w].b = e.b, m[w].room = room, m[w].least = THINNEST * h, m[w].cap = q->q & SQ_MISSING ? 0 : minf(minf(loose > .015f ? loose - .015f : 0, turn), OWN_MOST);
        }
        if (!e.found) continue;
        have[w] = 1;
        r[w].q = 1 / D, r[w].g = maxf(D - h - hf, 0);
        r[w].E = e.T - T + e.side * minf(hf / D, .5f), r[w].dph = wrapf(e.T - T), r[w].p = e.there;
        if (r[w].g > TOUCH && ((!w && e.side < 0 && T < 1 && e.T < 1) || (w && e.side > 0 && T > Tend - 1 && e.T > Tend - 1))) r[w].E = NAN, r[w].dph = NAN;   /* across the core; or outside, from one bulge of the last turn to the next */
    }
    if (!have[0] && have[1]) r[0].q = r[1].q;
    if (!have[1] && have[0]) r[1].q = r[0].q;
    out[2 * k] = r[0], out[2 * k + 1] = r[1], meets[2 * k] = m[0], meets[2 * k + 1] = m[1];
}
__global__ void k_agree(geo g, const facing *meets, int nq, float *own)   /* what the sheet on the other side has taken there, by its own rays, is not free: both are asked, and where they do not agree each gives way */
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nq * KV2 * 2) return;
    const facing *m = meets + k;
    float o = g.sd[k].own;
    if (m->q != ~0u && !(g.q[k / (2 * KV2)].q & SQ_FLAKE)) { const side s = side_at(g.sd + (size_t)(m->q >> 1) * 2 * KV2, m->a, m->b, m->q & 1); o = minf(o, maxf((m->room > 0 ? .985f : 1.015f) * m->room - .0005f - s.own, m->least)); }
    own[k] = o;
}
__global__ void k_give(geo g, const facing *meets, int nq, float *own)   /* pressed on each other: what neither has taken is halved between the two, or a gap would stay */
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nq * KV2 * 2) return;
    const facing *m = meets + k;
    const side *sd = g.sd + k;
    float o = sd->own;
    if (m->q != ~0u && sd->tight > 0 && !(g.q[k / (2 * KV2)].q & SQ_FLAKE)) {
        const side s = side_at(g.sd + (size_t)(m->q >> 1) * 2 * KV2, m->a, m->b, m->q & 1);
        o = maxf(o, minf(o + .5f * sd->tight * maxf(.99f * m->room - .0005f - s.own - o, 0), m->cap));
    }
    own[k] = o;
}
__global__ void k_chips(geo g, const facing *meets, int nq, float *own)   /* what flakes leave free, at the points around the place they face */
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nq * KV2 * 2 || !(g.q[k / (2 * KV2)].q & SQ_FLAKE) || meets[k].q == ~0u) return;
    const facing *m = meets + k;
    const int i = mini(maxi((int)(m->a * KP), 0), KP - 1), j = mini(maxi((int)(m->b * KP), 0), KP - 1);
    for (int c = 0; c < 4; c++) {
        int *at = (int *)(own + ((size_t)(m->q >> 1) * KV2 + (i + (c >> 1)) * KV + j + (c & 1)) * 2 + (m->q & 1));
        int old = *at;
        for (;;) {
            float is;
            memcpy(&is, &old, 4);
            if (!(m->room < is)) break;
            int put;
            memcpy(&put, &m->room, 4);
            const int was_ = atomicCAS(at, old, put);
            if (was_ == old) break;
            old = was_;
        }
    }
}
#define CLIMB .45f   /* a sheet's own air widens by this much a mm along it, no faster: its leaves would fold over */
__global__ void k_climb(geo g, const float *in, int nq, float *own)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nq * KV2 * 2) return;
    const int w = k & 1, qi = k / (2 * KV2), i = (k >> 1) % KV2 / KV, j = (k >> 1) % KV;
    const float s = CLIMB * g.step / KP;
    const int *nb = g.q[qi].nb;
    float o = in[k];
#define AT(n, a, b) in[(((size_t)(n) * KV2) + (a) * KV + (b)) * 2 + w]
    if (i > 0) o = minf(o, AT(qi, i - 1, j) + s); else if (nb[0] >= 0) o = minf(o, minf(AT(nb[0], KP, j), AT(nb[0], KP - 1, j) + s));
    if (i < KP) o = minf(o, AT(qi, i + 1, j) + s); else if (nb[1] >= 0) o = minf(o, minf(AT(nb[1], 0, j), AT(nb[1], 1, j) + s));
    if (j > 0) o = minf(o, AT(qi, i, j - 1) + s); else if (nb[2] >= 0) o = minf(o, minf(AT(nb[2], i, KP), AT(nb[2], i, KP - 1) + s));
    if (j < KP) o = minf(o, AT(qi, i, j + 1) + s); else if (nb[3] >= 0) o = minf(o, minf(AT(nb[3], i, 0), AT(nb[3], i, 1) + s));
#undef AT
    own[k] = o;
}
__global__ void k_settle(const float *own, int n, side *sd) { const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k < n) sd[k].own = own[k]; }

/* ---- labels ---- */
enum { L_NONE, L_SHEET, L_GAP, L_VOID, L_WIDE };   /* nothing known; papyrus or its place; a gap with a turn; no turn here; a gap wider than the rays reach */
typedef struct { float *T, *ph, *uv, *w; int8_t *n; uint8_t *m, *see, *st; float *g; } lab;   /* g: how much the turn should change from here to the next cell along the normal */
typedef struct { const float *T, *ph, *in, *core; int o[3], n[3]; double cell; } crude;   /* the coarse picture of the whole scroll, a cut of it; ph: the material's angle 0 .. 1 */
HD float tell(const side *s, const quad *q, int w, float um, float h, float gone_, int shut, float tight, int even)   /* tight: 0 .. 1, pressed on it without air; shut: grown together, if fused at all;  what contrast the face on this side has to the next sheet, 0 .. 1 */
{
    if (s->g < 0) return 1;
    const int fused = q->q & (w ? SQ_FUSED_OUT : SQ_FUSED_IN) && s->g < 2 * FUSE_FILL;
    if (fused && shut) return 0;
    const float v = um * 1e-3f, air = maxf(s->g - maxf(gone_, 0), 0), gap = air / (air + .5f * v), D = 1 / maxf(s->q, 1e-3f);
    const float layers = (.2f + .3f * tight) * clampf(h / (6 * v), 0, 1);   /* pressed together, the two layers' different grain still tells a little; where nothing is broken, more */
    /* pressed, the hair of air left there hardly shows. But the turn is known, and it can be told by the fibres' directions and from where the sheets part again: it is asked for there too */
    const float line = gap * (1 - tight * (even ? 1 : clampf(1 - air / .012f, 0, 1))), out = .8f * tight * s->exit;
    return clampf(1 - (1 - line) * (1 - layers) * (1 - out), 0, 1) * clampf((D / v - 2) / 5, 0, 1);
}
/* how far from its middle to the next sheet's a face lies, in turns: half its thickness over the distance; where it has swollen until they touch, the border itself */
HD float face_at(float h, float q, float tight, float gone, float own) { const float f = minf(h * q, .5f); return tight > 0 ? f + (.495f - f) * tight * clampf(gone / maxf(own, 1e-5f), 0, 1) : f; }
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
        const int fr6 = g.fray > 0 && !(q->q & SQ_FLAKE);
        const side other = side_at(h.sd, h.a, h.b, !w);
        const float own = fr6 ? h.h + (w ? h.k.own[1] - h.h : -h.k.own[0] - h.h) : h.h, gone_ = fr6 ? (w ? h.f.hi : -h.f.lo) - h.h : 0;   /* gone_: how far its last leaf lies out in the gap */
        n = h.n;
        const int shut = !fr6 || welded(g.seed, h.k.u, h.k.v) > .5f;
        float squeeze = 1;
        if (g.by) unbend(&g.B, F3((float)((L.o[0] + z + .5) * L.s), (float)((L.o[1] + y + .5) * L.s), (float)((L.o[2] + x + .5) * L.s)), &n, &squeeze);
        dT = s.q * (float)L.s * squeeze;
        if (cls == 3) {
            if (s.g < 0) st = (w ? Tm > Tend - 1 : Tm < 1) ? L_VOID : L_WIDE;
            else if (s.E != s.E) st = L_VOID;
            else {
                const float tw = fr6 ? h.k.tight[w] : 0, f0 = (w ? 1.f : -1.f) * face_at(h.h, s.q, tw, gone_, own - h.h), E = tw > 0 && fabsf(s.E - (w ? .5f : -.5f)) < .5f ? s.E + ((w ? .505f : -.505f) - s.E) * tw : s.E, far_ = s.g > 1e-6f ? clampf((fabsf(h.d) - h.h) / s.g, 0, 1) : .5f, end = s.g > 1e-6f ? clampf((own - h.h) / s.g, 0, 1) : 0;
                /* in its own air: from its last leaf to what the turn is where that air ends */
                const float r = fabsf(h.d) < own ? end * clampf((fabsf(h.d) - h.h - gone_) / maxf(own - h.h - gone_, 1e-6f), 0, 1) : far_, up = f0 + (E - f0) * r;
                float fi = fr + r * s.dph, k1 = kn;
                if (fi >= 1) fi -= 1, k1 += 1;
                if (fi < 0) fi += 1, k1 -= 1;
                /* T = ph + angle: the angle goes over from this sheet's to the next one's */
                T = Tm + up, ph = T - fi, st = L_GAP, se = tell(&s, q, w, um, h.h, gone_, shut, fr6 ? alike(&h.k, w) : 0, g.even) * (1 - s.ruin * clampf(1 - s.g / .06f, 0, 1));
                (void)k1;
                if (fr6 && fabsf(h.d) < own) {   /* loose bits: they belong to no turn, the place keeps its own */
                    if (h.f.litter > .5f) m |= LM_FLAKE;
                    if (g.litter > 0) se *= 1 - .5f * clampf(heap_at(&h.k, g.seed, w) / maxf(own - h.h - gone_, 1e-4f), 0, 1);
                }
                /* where a sheet is lost nothing says how far on the turn is: only close to the one that is left */
                const float on = present(&g, q, h.a, h.b, w ? h.h : -h.h) && s.snap + other.snap <= 0 ? 1.f : 0.f, off = fabsf(h.d) - h.h;
                if (on * s.p < .999f) se *= maxf(on * clampf(1 - off / LOST, 0, 1), s.p * clampf(1 - (s.g - off) / LOST, 0, 1));
            }
        } else {
            const side s2 = other;
            const float ply = bil(q->ply, h.a, h.b), t = bil(q->t, h.a, h.b), ad = fabsf(h.d), lean = clampf(ad / h.h, 0, 1), up = fr6 ? 2 * h.f.w * (h.f.w > 0 ? face_at(h.h, w ? s.q : s2.q, h.k.tight[1], h.f.hi - h.h, h.k.own[1] - h.h) : face_at(h.h, w ? s2.q : s.q, h.k.tight[0], -h.f.lo - h.h, -h.k.own[0] - h.h)) : (w ? 1.f : -1.f) * minf(ad * s.q, .5f);
            const int air = fr6 ? cls == 1 : ply > 0 && ad < .5f * ply;
            const side *in = w ? &s2 : &s, *ou = w ? &s : &s2;
            st = L_SHEET;
            if (q->q & SQ_FLAKE) m |= LM_FLAKE; else T = Tm + up, ph = kn + up;
            if (cls == 2) m |= LM_MISSING;
            else {
                if (!air) m |= LM_SHEET, U = (float)(((double)q->i + h.a) * g.step), V = (float)(((double)q->j + h.b) * g.step), W = fr6 ? h.f.w : (w ? 1.f : -1.f) * clampf((ad - .5f * ply) / maxf(t, 1e-6f), 0, .5f);
                if (fr6 ? air || h.f.away > .01f : ply > 2e-3f) m |= LM_PARTED;
                const float gi = in->g - (fr6 ? -h.f.lo - h.h : 0), go = ou->g - (fr6 ? h.f.hi - h.h : 0);   /* what is left of the gaps */
                if (!air && in->g >= 0 && gi < TOUCH && (!fr6 || h.f.i < 3)) m |= LM_TOUCH_IN;
                if (!air && ou->g >= 0 && go < TOUCH && (!fr6 || h.f.i > 2)) m |= LM_TOUCH_OUT;
                if (!air && ((q->q & SQ_FUSED_IN && in->g >= 0 && in->g <= 2 * FUSE_FILL) || (q->q & SQ_FUSED_OUT && ou->g >= 0 && ou->g <= 2 * FUSE_FILL))) m |= LM_FUSED;
                if (q->q & SQ_CRUSHED) m |= LM_CRUSHED;
                const float a = tell(&s, q, w, um, h.h, gone_, shut, fr6 ? alike(&h.k, w) : 0, g.even), b = tell(&s2, q, !w, um, h.h, fr6 ? (w ? -h.f.lo : h.f.hi) - h.h : 0, shut, fr6 ? alike(&h.k, !w) : 0, g.even);
                se = (a * (1 + lean) + b * (1 - lean)) * .5f * (1 - .4f * clampf((fr6 ? 0 : ply) / .05f, 0, 1));
                if (fr6) se *= 1 - s.ruin * clampf(1 - minf(s.g < 0 ? 1 : s.g, s2.g < 0 ? 1 : s2.g) / .06f, 0, 1);
            }
        }
        if (g.ask) se = st == L_SHEET || st == L_GAP ? minf(shut_by(s.tight, s.own, g.closes, g.even), shut_by(other.tight, other.own, g.closes, g.even)) : 0;
    }
    o.g[k] = dT, o.T[k] = T, o.ph[k] = ph, o.uv[2 * k] = U, o.uv[2 * k + 1] = V, o.w[k] = W, o.m[k] = (uint8_t)m, o.see[k] = (uint8_t)(clampf(se, 0, 1) * 255 + .5f), o.st[k] = (uint8_t)st;
    o.n[3 * k] = (int8_t)floorf(n.z * 127 + .5f), o.n[3 * k + 1] = (int8_t)floorf(n.y * 127 + .5f), o.n[3 * k + 2] = (int8_t)floorf(n.x * 127 + .5f);
}
DEV int crude_at(const crude *c, const lat *L, const geo *g, int z, int y, int x, float *T, float *fi)   /* 1: a turn; 0: outside or the core */
{
    const int p[3] = {L->o[0] + z, L->o[1] + y, L->o[2] + x};
    const f3 b = was(g, p[0], p[1], p[2], F3(0, 0, 0));
    const float by[3] = {b.z, b.y, b.x};
    int i[3];
    float f[3];
    for (int d = 0; d < 3; d++) {
        const double at = ((p[d] + .5) * L->s + by[d]) / c->cell - .5, fl = floor(at);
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
__global__ void k_crude(lat L, crude c, geo g, lab o, int last)   /* first: what lies outside; last: the turn of what is still open */
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)L.n[0] * L.n[1] * L.n[2] || (o.st[k] != L_NONE && o.st[k] != L_WIDE)) return;
    float T, fi;
    if (!crude_at(&c, &L, &g, (int)(k / L.n[2] / L.n[1]), (int)(k / L.n[2] % L.n[1]), (int)(k % L.n[2]), &T, &fi)) o.st[k] = L_VOID;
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
    if (a.T[k] != a.T[k] || a.m[k] & LM_PARTED) return;   /* a strand that lies against the next sheet does jump, and is told by where it hangs on */
    const int p[3] = {(int)(k / L.n[2] / L.n[1]), (int)(k / L.n[2] % L.n[1]), (int)(k % L.n[2])};
    const size_t by[3] = {(size_t)L.n[1] * L.n[2], (size_t)L.n[2], 1};
    for (int d = 0; d < 3; d++) for (int e = -1; e <= 1; e += 2) {
        if (p[d] + e < 0 || p[d] + e >= L.n[d]) continue;
        const size_t j = e < 0 ? k - by[d] : k + by[d];
        if (a.T[j] == a.T[j] && !(a.m[j] & LM_PARTED) && fabsf(a.T[j] - a.T[k]) > .1f + 2 * maxf(a.g[k], a.g[j])) see[k] = 0;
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
#define FRAYED opt.frayed   /* render --fray 1 */
#define STYLE(X) /* the defaults at 9.6 um and at 2.4 um: the middles of the fitted styles of docs/style-measured.md, none of a scroll of the ladder */ \
    X(um, 0, 0) X(cell_long, 100, 85) X(cell_wide, 30, 25) X(cell_high, 15, 16) X(wall, 3.5, 3.5) X(hollow, .56, .6) X(fuzz, .32, .32) X(streak, 0, 1.7 - .8 * FRAYED) X(bundle, FRAYED, FRAYED) X(bundle_pitch, 230, 230) X(perish, .55, .55) X(relief, .3, .3) X(pith, .8, .8) X(specks, .15, .15) X(plies, .8, .8) X(lines, 1.7, 1.7) X(broken, 0, 0) X(mottle, 0, 0) X(stand, 1, 1) X(tube, 0, 0) X(sizes, 0, 0) X(solid, 0, 0) X(cloud, 1, 1) X(fibre_pitch, 260, 260) X(fibre_radius, 34, 34) X(fibre_dense, 1.04, 1) \
    X(strip_wide, 14000, 14000) X(slit, .6, .6) X(slit_open, 30, 30) X(rough, 12, 12.8) X(uneven, .12, .12) X(grain_rate, 73, 20) X(grain_size, 14, 14) X(grain_dense, 3, 3) \
    X(blur, .88, 1.84) X(fringe, .9, .46) X(fringe_wide, 1.45, 2.25) X(noise, 1.6, 3.8) X(noise_sheet, 5.3, 11.6) X(noise_wide, 2, 2.46) X(noise_fine, 0, .75) X(noise_fine_wide, 1.3, 1.27) X(ring, .7, .7) X(drift, 3, 3) X(drift_mm, 8, 8) \
    X(air, 58, 42) X(sheet, 170, 172) X(mask_mm, 1.5, 1.5) \
    X(fray, FRAYED, FRAYED) X(lift, 1, 1) X(bend, .42f * FRAYED, .42f * FRAYED) X(bend_mm, .55f, .55f) X(bend_long, 1.6f, 1.6f) X(crumble, .5 * FRAYED, .5 * FRAYED) X(dense, .5, .5) X(press, 0, 0) X(touch, 0, 0) X(holes, 0, 0) X(fibres, 0, 0) X(plates, 0, 0) X(press_line, 12, 12) X(press_bond, 1, 1) X(litter, 0, 0) X(rolls, 0, 0) X(press_even, 0, 0) X(press_gap, 240, 240) X(press_break, 0, 0) X(press_faint, 0, 0) X(press_way, 1, 1) X(crooked, 0, 0) X(askew, 0, 0) X(askew_mm, 2.5, 2.5) X(askew_fine, 0, 0) X(askew_spread, 0, 0) X(askew_far, 0, 0) X(askew_far_mm, 5, 5) X(askew_far_long, 2.5f, 2.5f) X(press_less, 0, 0) X(press_deep, 0, 0) X(press_lumps, .45f, 1) X(press_shades, .65f, 1) X(press_slits, 0, 0) X(slit_high, 15, 15) X(slit_in, .5, .5) X(slit_lean, .5, .5) X(slit_lean_long, 0, 0) X(press_bright, 1, 1) X(press_holes, -1, -1) X(press_flat, 1, 1) X(crossed, 0, 0) X(muddle, 0, 0)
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
/* noise of the place in the scroll (mm, cells of `l`) and, layer on layer, of a depth z: what two sheets that lie on each other read alike */
DEV float pack3(f3 p, float l, unsigned s)
{
    const float z = p.z / l, y = p.y / l, x = p.x / l, kz = floorf(z), ky = floorf(y), kx = floorf(x), fz = ease(z - kz), fy = ease(y - ky), fx = ease(x - kx);
    float r = 0;
    for (int c = 0; c < 8; c++) r += unit(hash3((int)kz + (c >> 2), (int)ky + (c >> 1 & 1), (int)kx + (c & 1), s)) * (c >> 2 ? fz : 1 - fz) * (c >> 1 & 1 ? fy : 1 - fy) * (c & 1 ? fx : 1 - fx);
    return r;
}
DEV float pack4(f3 p, float l, float z, unsigned s) { const float k = floorf(z), f = ease(z - k); return pack3(p, l, s + 0x51ed27u * (unsigned)(int)k) * (1 - f) + pack3(p, l, s + 0x51ed27u * (unsigned)((int)k + 1)) * f; }
DEV float pack5(f3 p, float l, float z, unsigned s)   /* the same, each layer's cells moved by a part of a cell of their own: what lies over one another does not begin and end at the same places */
{
    const float k = floorf(z), f = ease(z - k), a = k * .618034f - floorf(k * .618034f), b = k * .754878f - floorf(k * .754878f), a2 = (k + 1) * .618034f - floorf((k + 1) * .618034f), b2 = (k + 1) * .754878f - floorf((k + 1) * .754878f);
    return pack3((f3){p.x + l * a, p.y + l * b, p.z + l * (a + b)}, l, s + 0x51ed27u * (unsigned)(int)k) * (1 - f) + pack3((f3){p.x + l * a2, p.y + l * b2, p.z + l * (a2 + b2)}, l, s + 0x51ed27u * (unsigned)((int)k + 1)) * f;
}
/* one layer of slits along a plane: how much of the `fine` um around a point is open, `x` um off the plane. `key`: which plane; `from`: how rare; cells of `cell` mm along the sheet. They are wedges: highest in the middle, run out to a point, ragged, and lie a little askew to the plane */
DEV float slits_on(f3 at, float x, int key, unsigned s, float from, float high, float cell, float fine)
{
    const float m = key * .618034f - floorf(key * .618034f), n = key * .754878f - floorf(key * .754878f);
    const f3 p = {at.x + cell * m, at.y + cell * n, at.z + cell * (m + n)};
    const unsigned t = s + 0x51ed27u * (unsigned)key;
    const float e = .6f * pack3(p, cell, t + 1) + .4f * pack3(p, .37f * cell, t + 2) - from;
    if (e <= 0) return 0;
    const float half = minf(high * e * (.4f + 1.2f * pack3(p, .05f, t + 3)), 32), d = fabsf(x - 36 * (pack3(p, .4f, t + 4) - .5f));
    return maxf(minf(d + .5f * fine, half) - maxf(d - .5f * fine, -half), 0) / fine;
}
/* sheets that are pressed shut gape again where they touch: a few long high slits and many short thin ones along each seam, and some small ones between a sheet's two layers; in swarms a millimetre wide. dm: um from the sheet's middle, half: half its thickness, T: its turn */
DEV float slits_at(f3 at, float d1, float t1, float d2, float t2, float half, unsigned s, float many, float high, float in, float fine)   /* d1, t1: where the long ones are read (um from a sheet's middle, turn), d2, t2: where the short ones */
{
    const int w1 = d1 > 0, w2 = d2 > 0, k1 = 2 * (int)floorf(t1 + (w1 ? .5f : -.5f)), k2 = 2 * (int)floorf(t2 + (w2 ? .5f : -.5f));   /* the seam between two turns has one number from both sides */
    const float from = .80f - .025f * many - .16f * (pack3(at, 1.2f, s) - .5f);
    float o = slits_on(at, w1 ? d1 - half : d1 + half, k1, s + 200, from, 8 * high, .45f, fine) + slits_on(at, w2 ? d2 - half : d2 + half, k2, s + 100, from - .06f, 3 * high, .16f, fine);
    if (in > 0) o += slits_on(at, d2, 2 * (int)floorf(t2) + 1, s + 100, from - .06f + .12f * (1 - in), 3 * high, .16f, fine);
    return minf(o, 1);
}
/* how far the layers are lifted off their sheets at a place, um: a wave with cells of askew_mm whose slope is `askew` um a mm (root of the mean square), a short one of .5 mm with the slope askew_fine for the wavering, and both steeper here and flatter there, by a field of 2 mm: askew_spread 1, from a third to three times. And a steady one, askew_far um a mm round the scroll by cells of askew_far_mm, askew_far_long times as long and as flat along it: a millimetre and more leads off the same way */
DEV float lift_at(const style *y, f3 at, unsigned s)
{
    const float n = 3 * (y->askew * y->askew_mm * (pack3(at, y->askew_mm, s) - .5f) + y->askew_fine * .5f * (pack3(at, .5f, s + 8) - .5f));
    const float far = y->askew_far > 0 ? 3 * y->askew_far * y->askew_far_mm * (pack3(F3(at.z / y->askew_far_long, at.y, at.x), y->askew_far_mm, s + 10) - .5f) : 0;
    return (y->askew_spread > 0 ? n * expf(y->askew_spread * 3 * (pack3(at, 2, s + 9) - .5f)) : n) + far;
}
DEV float material(const geo *g, const style *y, const hit *h, float fine)   /* fine: um, the samples' distance */
{
    const quad *q = h->q;
    const int fr6 = g->fray > 0 && !(q->q & SQ_FLAKE);
    const float ply = fr6 ? 0 : bil(q->ply, h->a, h->b) * 1000, t = maxf((fr6 ? h->f.S : bil(q->t, h->a, h->b)) * 1000, 1), dm = fr6 ? h->f.w * t : h->d * 1000, ad = fabsf(dm), half = .5f * t, rest = g->thick * 500;
    const int w = dm > 0;
    if (fr6 && h->f.litter > 0) return 1;   /* hit_of has said how much of it is there */
    if (ad < .5f * ply) return 0;
    const float tight = fr6 ? alike(&h->k, w) : 0, soft = fr6 && y->press_faint > 0 ? tight * (.35f + .65f * h->k.firm) : 0, dep = ad - .5f * ply, press = clampf(t / (g->thick * 1000), .2f, 1.3f);   /* um from the middle, as pressed */
    const float still = soft > 0 ? tight : 0;   /* over 0, pressed ground is drawn as real solid papyrus is: one grey, no flecks */
    const int u = um64(q->i, h->a, g->step), v = um64(q->j, h->b, g->step);
    const unsigned s = g->seed + (w ? 1000u : 0u), sp = g->seed + 3000;
    /* `askew`: in solid papyrus the layers one sees do not keep to the sheet. The slow greys, the lenses and the depth at which fine lines are read follow the depth through the whole pack (turn and depth in the sheet, which runs on over a seam), lifted by a slow wave of the place; its slope is `askew` um a mm, the root of the mean square. Seams, sheets, fibres' ways and every label stay the sheet's own */
    const int askew = (y->askew > 0 || y->askew_fine > 0 || y->askew_far > 0) && still > 0;
    const float lift = askew ? lift_at(y, h->at, sp) : 0, deep = askew ? (bil(q->T, h->a, h->b) + h->f.w) * 2 * rest + lift : 0;
    /* `muddle`: solid papyrus in which no layers are to be seen, over some tenths of a millimetre: its greys are lumps, no way before another. Labels stay the sheet's */
    const float bare = askew && y->muddle > 0 ? mud_at(g->muddle, g->seed, h->at) : 0, mud = still * bare, calm = still * (1 - bare);   /* calm: pressed ground with its layers to be seen; real one is quiet and striped there (`press_lumps`, `press_shades`) */
    const int fused = q->q & (w ? SQ_FUSED_OUT : SQ_FUSED_IN) ? 1 : 0;
    /* faces: pits and bumps */
    if (!fused) {
        const float r = wave2(u, 45, v, 45, s + 21) * .5f + wave2(u, 160, v, 160, s + 22) * .5f, lim = half - y->rough * (1 - tight) * 2 * maxf(r - .25f, 0);
        if (dep > lim) return 0;
    }
    const int a = w ? v : u;             /* recto: fibres along u; verso: along v */
    int b = w ? u : v;
    b += (int)(FX * (60 * wave1(a, 3000, s + 31) + 25 * wave2(a, 900, b, 700, s + 32)));
    const float z = minf(dep / half, 1) * rest, sq = half / rest;   /* depth in the unpressed layer, um */
    /* leaves: the layer splits at two depths */
    float whole = 1;
    if (y->slit > 0) for (int l = 0; l < 2; l++) {
        const float at = (l ? .70f : .36f) + .2f * (wave2(a, 2500, b, 800, s + 41 + l) - .5f) + .14f * (wave2(a, 420, b, 260, s + 47 + l) - .5f), f = .65f * wave2(a, 1400, b, 330, s + 43 + l) + .35f * wave2(a, 420, b, 120, s + 45 + l);
        const float open = (f - (.72f - .5f * y->slit)) * 5;
        if (open > 0) { const float g2 = .5f * minf(y->slit_open, .25f * half) * minf(open, 1) * clampf(2.2f * press - 1.0f, .1f, 1) * (1 - (y->press_break > 0 ? 1 : .65f) * tight), x = fabsf(dep - at * half); whole *= 1 - maxf(minf(x + .5f * fine, g2) - maxf(x - .5f * fine, -g2), 0) / fine; if (whole <= .02f) return 0; }
    }
    /* strips: a groove where one ends, denser where the next overlaps it */
    int sf, ca, cb2, bk;
    const float se = cell_of(b + (int)(FX * .02f * y->strip_wide * wave1(a, 20000, s + 51)), y->strip_wide, &sf) * y->strip_wide;
    float d = 1;
    if (se < 14 && z > .4f * rest) return 0;
    /* pressed, the cells close: the same mass in less room */
    const float hollow = y->hollow * clampf((press - .45f) / .55f, 0, 1.2f) * (1 - .6f * tight), plies = y->plies * (1 - .5f * tight);
    const float fa = cell_of(a, y->cell_long, &ca), fb = cell_of(b, y->cell_wide, &cb2);
    if (!(y->bundle > 0)) d = cells(ca, fa, cb2, fb, z / y->cell_high, y->cell_long, y->cell_wide, y->cell_high * sq, hollow, y->wall, fine, s + 61);
    if (y->bundle > 0) {   /* two different things. Ribbons: straight straps of fibres, flat tubes that run on for centimetres, full of fine lines, standing out of the layer; ground: pith, cells without a direction, lower than the ribbons, with holes */
        /* a ribbon is stiff: where the bends push the sheet along itself, it does not follow */
        const f3 tu = quad_mean(q->U, h->a, h->b), tv = quad_mean(q->V, h->a, h->b);
        const int du = (int)(-FX * 1000 * dot(h->by, tu) / sqrtf(maxf(dot(tu, tu), 1e-12f))), dv = (int)(-FX * 1000 * dot(h->by, tv) / sqrtf(maxf(dot(tv, tv), 1e-12f))), ar = w ? v + dv : u + du, br = (w ? u + du : v + dv) + (int)(FX * 150 * wave1(ar, 25000, s + 70));
        const float P = y->bundle_pitch, f0 = cell_of(br, P, &bk), many = clampf(.70f + 1.5f * (.6f * wave2(ar, 14000, br, 2600, s + 77) + .4f * wave2(ar, 9000, br, 900, s + 69) - .5f), .1f, .97f);   /* some alone, some side by side */
        const float hole = .6f * wave2(u, 900, v, 900, s + 75) + .4f * wave2(u, 260, v, 260, s + 76), gone = clampf((hole - 1 + .42f * y->perish) * 7, 0, 1), low = .5f * wave2(u, 420, v, 420, s + 78) + .5f * wave2(u, 130, v, 130, s + 79);
        const float high = rest * (1 - (1 - .6f * fused) * (1 - tight) * y->relief * minf(.3f + 1.1f * low, 1));   /* the ground's height over the sheet's middle */
        float strap = 0, dens = 0, beside = 1e9f;
        for (int k = -1; k <= 1; k++) {
            const unsigned c = hash3(bk + k, 11, 6, s + 72);
            int seg;
            const float fe = cell_of(ar + (int)(FX * 30000 * unit(c)), 30000, &seg) * 30000;
            const unsigned e = hash3(bk + k, seg, 7, c);
            const float e1 = unit(mix(e + 1)), e2 = unit(mix(e + 2)), e3 = unit(mix(e + 3)), end = minf(fe, 30000 * (.55f + .45f * unit(mix(e + 6))) - fe);   /* um to where it ends, cut off square */
            if (unit(e) > many) continue;
            const float hw = P * (.15f + .42f * e2 * sqrtf(e2) + .05f * e1) * (.75f + .5f * wave1(ar, 3500, e + 9)) * expf(y->sizes * (2 * unit(mix(e + 7)) - 1)), top = rest * (1 - .12f * (1 - tight) * unit(mix(e + 5))), bot0 = minf(top - rest * (.45f + .4f * e3), high - .3f * rest), bot = tight > 0 ? bot0 + ((y->press_even > 0 ? 0 : .12f) * e3 * rest - bot0) * tight : bot0, rv = .5f * (top - bot), cb = (f0 - k - .5f - .3f * (unit(mix(e + 4)) - .5f)) * P, cz = z - .5f * (top + bot);   /* rooted in the ground, rounded, standing out of it */
            if (end > 0) beside = minf(beside, maxf(fabsf(cb) - hw * .9f, 0));
            const float x = cb / hw, zz = cz / rv, x4 = x * x * x * x, z2 = zz * zz, rr = sqrtf(x4 + z2), in = minf(clampf((1 - rr) * rv / maxf(fine, 2) + .5f, 0, 1), clampf(end / 8, 0, 1));
            if (in > strap) {   /* denser at its edges, and some all but empty inside; `stand`: how far its grey stands off the ground's */
                strap = in, dens = .78f + .34f * e1 * e1 + .12f * minf(x4, 1);
                if (y->tube > 0) dens *= 1 - y->tube * minf(1.6f * unit(mix(e + 8)), 1) * clampf(3 * wave1(ar, 380, e + 11) - 1.1f, 0, 1) * clampf(((1 - rr) * rv - 5) / 9, 0, 1);
                dens = .62f + (dens - .62f) * y->stand;
            }
        }
        const float there = clampf(((high - .2f * rest * (1 - fused) * (1 - tight) * clampf(1 - beside / 16, 0, 1)) * (1 - gone * (1 - tight)) - z) / maxf(fine, 2) + .5f + (y->press_even > 0 ? .5f * tight : 0), 0, 1);   /* even: as firm at the face as at the bond */
        int cu, cv;
        const float fu = cell_of(u, 46, &cu), fv = cell_of(v, 40, &cv);
        float pith = there <= 0 ? 0 : y->pith * there * cells(cu, fu, cv, fv, z / (1.3f * y->cell_high), 46, 40, 1.3f * y->cell_high * sq, hollow, y->wall, fine, s + 61) * (1 + (askew ? 1 - still : 1) * y->cloud * (.8f * low + .5f * wave2(u, 210, v, 210, s + 68) - .65f));
        /* thin plies through the depth, long along the fibres and narrow across them: long fine lines in a cut along, lumps in a cut across, hardly to be seen from the face; and a denser skin on the face */
        const float ply0 = .6f * wave3(ar, 2200, br, 150, z / 11, s + 66) + .4f * wave3(ar, 900, br, 70, z / 5.5f, s + 67) - .5f,
            /* real ones break up within some tens of micrometres */
            ply1 = y->broken > 0 ? ply0 * (1 - y->broken) + y->broken * (.5f * wave3(ar, 130, br, 70, z / 13, s + 98) + .5f * wave3(ar, 60, br, 34, z / 8, s + 99) - .5f) : ply0, skin = clampf(1 - (high - z) / 7, 0, 1) * (z <= high);
        const float way = 1 - tight * (1 - y->press_way);
        pith *= maxf(1 + plies * 2 * ply1, .1f) * (1 + .35f * skin * (1 - tight));
        if (strap > 0) {
            dens *= maxf(1 + .5f * plies * 2 * ply1, .2f);
            const float bead = y->broken > 0 ? 1 - y->broken + y->broken * 2 * wave3(ar, 110, br, 60, z / 30, s + 100) : 1;
                dens *= maxf(1 + y->lines * way * bead * (.55f * wave3(ar, 9000, br, 26, z / 22, s + 73) + .45f * wave3(ar, 5000, br, 12, z / 12, s + 74) - .5f), .05f);
            if (y->streak > 0) dens *= maxf(1 + y->streak * way * (.5f * wave3(ar, 220, br, 13, z / 11, s + 87) + .5f * wave3(ar, 140, br, 8, z / 7, s + 88) - .5f), 0);
        }
        d = pith * (1 - strap) + dens * strap;
        /* loose, a sheet's lines run straight for millimetres; in solid papyrus they waver up and down and end after a tenth of a millimetre or three */
        const float zw = tight > 0 ? z + tight * (44 * (wave2(ar, 260, br, 260, s + 117) - .5f) + 30 * (wave2(ar, 95, br, 95, s + 118) - .5f)) + (w ? lift : -lift) : z;
        if (y->fibres > 0)   /* the whole layer is fibres side by side, not its ribbons alone: light and dark lines along it */
        {
            const float more = unit(mix(g->seed + 133)), uneq = expf(((mix(g->seed + 134) & 1) == (unsigned)w ? 1 : -1) * (.1f + .3f * more));   /* one side's fibres stand out more than the other's, all through a box: real papyrus seen from the flat side has one way more often than two */
            /* `crossed`: no layer is pure. Here and there, by depth and place, the lines of the other way run in it as well, or hardly any */
            float own = 1, other = 0;
            if (y->crossed > 0) {
                const float to = y->crossed * clampf(.5f + 2.2f * (.6f * wave3(ar, 700, br, 500, (z + (w ? 400 : 0)) / 16, s + 141) + .4f * wave3(ar, 230, br, 230, (z + (w ? 400 : 0)) / 11, s + 142) - .5f), 0, 1), c = 1 / sqrtf(to * to + (1 - to) * (1 - to));   /* as strong together as one way alone */
                own = (1 - to) * c, other = to * c;
            }
            float x = tight < 1 ? .35f * wave3(ar, 9000, br, 90, z / 40, s + 107) + .35f * wave3(ar, 5000, br, 42, z / 22, s + 108) + .3f * wave3(ar, 2500, br, 20, z / 12, s + 109) - .5f : 0;
            if (tight > 0) x += tight * (.35f * wave3(ar, 420, br, 64, zw / 30, s + 119) + .35f * wave3(ar, 260, br, 34, zw / 18, s + 120) + .3f * wave3(ar, 150, br, 17, zw / 12, s + 121) - .5f - x);
            if (other > 0) {
                float x2 = tight < 1 ? .35f * wave3(br, 9000, ar, 90, z / 40, s + 143) + .35f * wave3(br, 5000, ar, 42, z / 22, s + 144) + .3f * wave3(br, 2500, ar, 20, z / 12, s + 145) - .5f : 0;
                if (tight > 0) x2 += tight * (.35f * wave3(br, 420, ar, 64, zw / 30, s + 146) + .35f * wave3(br, 260, ar, 34, zw / 18, s + 147) + .3f * wave3(br, 150, ar, 17, zw / 12, s + 148) - .5f - x2);
                x = own * x + other * x2;
            }
            x *= 1 - .7f * mud;
            d *= maxf(1 + (y->fibres - still * maxf(y->fibres - 1.2f, 0)) * uneq * (1 + still * (1.f - .6f * h->k.firm)) * (.5f + .5f * way) * (x < 0 ? (1 - still) * (1 - .45f * soft) * (2.2f * x - 1.6f * tight * maxf(-x - .05f, 0) + .11f * tight * minf(-x * 20, 1)) + still * 1.5f * x : (.45f + y->press_bright * still) * x), .05f);
        }
        if (y->plates > 0) {   /* and lies in thin plates, one on the other, 8 to 20 um thick: from the side fine bright and dark lines, some of them open */
            float x = tight < 1 ? .55f * wave3(ar, 4000, br, 650, z / 17, s + 115) + .45f * wave3(ar, 1700, br, 240, z / 9, s + 116) - .5f : 0;
            if (tight > 0) x += tight * (.55f * wave3(ar, 190, br, 140, zw / 17, s + 122) + .45f * wave3(ar, 90, br, 75, zw / 10, s + 123) - .5f - x);
            d *= maxf(1 + y->plates * (x < 0 ? (1 - .95f * still) * (2.6f * x - 2.4f * tight * maxf(-x - .06f, 0) + .15f * tight * minf(-x * 16, 1)) : .45f * x), 0);
        }
        if (y->holes > 0) {   /* where they have come apart: flat slits of air, .05 to .3 mm wide and long, some 15 um high, at any depth and most of all at the face, so that a closed seam is a broken line and no whole one */
            const float at = .80f - .10f * minf(y->holes, 3) + .16f * (wave2(ar, 3000, br, 1800, s + 114) - .5f) - .12f * clampf(1 - minf(rest - z, y->press_break > 0 ? z : 1e9f) / 14, 0, 1),
                h1 = .55f * wave3(ar, 270, br, 150, zw / 19, s + 110) + .45f * wave3(ar, 110, br, 72, zw / 15, s + 111), h2 = .55f * wave3(ar, 170, br, 95, zw / 17, s + 112) + .45f * wave3(ar, 78, br, 55, zw / 13, s + 113);
            d *= 1 - (1 - still) * clampf((maxf(h1, h2) - at) * 9, 0, 1);
            if (still > 0) {   /* pressed, there are few and other ones: short black lenses with a sharp edge, .05 to .2 mm long and 10 to 25 um high */
                const float fl = y->press_flat, h3 = mud > 0 ? (1 - mud) * (.6f * pack4(h->at, .18f * fl, deep / 24, sp + 1) + .4f * pack4(h->at, .082f * fl, deep / 14, sp + 2)) + mud * (.6f * pack3(h->at, .045f, sp + 1) + .4f * pack3(h->at, .03f, sp + 2)) : askew ? .6f * pack4(h->at, .18f * fl, deep / 24, sp + 1) + .4f * pack4(h->at, .082f * fl, deep / 14, sp + 2) : .6f * wave3(ar, 210, br, 150, zw / 24, s + 126) + .4f * wave3(ar, 95, br, 70, zw / 14, s + 127);
                d *= 1 - clampf((h3 - (.815f - .03f * (y->press_holes < 0 ? minf(y->holes, 3) : y->press_holes) + .02f * h->k.firm - .22f * ((askew ? pack3(h->at, 1, sp + 3) : wave2(ar, 1300, br, 700, s + 128)) - .5f))) * 25, 0, 1) * tight;   /* in swarms: solid ground is quiet over a millimetre, then has a dozen of them */
            }
        }
        if (askew && still > 0 && y->press_slits > 0) {
            /* where a slit lies: 0 along the seams, 1 along the layers one sees, which do not keep to the sheet. Long ones: a sheet gapes; short ones: a layer comes loose */
            const float T0 = bil(q->T, h->a, h->b), k0 = dm / (2 * half), l0 = lift / (2 * rest), a1 = k0 + y->slit_lean_long * l0, a2 = k0 + y->slit_lean * l0, n1 = floorf(a1 + .5f), n2 = floorf(a2 + .5f);
            d *= 1 - still * slits_at(h->at, (a1 - n1) * 2 * half, T0 + n1, (a2 - n2) * 2 * half, T0 + n2, half, sp + 21, y->press_slits * (1 - mud) - 4 * mud, y->slit_high, y->slit_in, fine);
        }
        if (y->solid > 0 && tight > 0) {   /* pressed: thin plies as dense as wood here and there, a tenth of a millimetre long or three, at any depth. Loose sheets have their bright lines from the scanner, at their edges */
            const float on = clampf(7 * (.45f * wave2(ar, 340, br, 160, s + 103) + .55f * wave2(ar, 130, br, 80, s + 104) - .53f), 0, 1) * (.4f + .9f * wave2(ar, 1200, br, 700, s + 106)) * (1 - mud);
            if (on > 0) {
                float off = fabsf((askew ? z : zw) - rest * clampf(2 * wave2(ar, 900, br, 400, s + 105) - .5f, 0, 1));
                if (askew) { const float k = deep / rest; off = rest * fabsf(k - floorf(k) - .5f); }   /* one at every sheet's half of the pack's own depth */
                d += (y->press_break > 0 ? .5f + .35f * still : 1) * y->solid * tight * on * clampf(1.5f - off / 5, 0, 1);
            }
        }
        if (d <= 0) return 0;
    } else {   /* as they were */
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
    }
    d *= whole;
    if (se < 900) d *= 1.08f;
    d *= 1 + y->fuzz * (wave3(a, 22, b, 9, z / 6, s + 85) + wave3(a, 9, b, 4, z / 3.5f, s + 86) - 1);   /* ash is not smooth */
    if (y->streak > 0 && !(y->bundle > 0)) d *= maxf(1 + y->streak * (.5f * wave3(a, 90, b, 13, z / 11, s + 87) + .5f * wave3(a, 60, b, 8, z / 7, s + 88) - .5f), 0);   /* cell walls run along the fibres */
    if (q->q & SQ_CRUSHED) {   /* broken across: short cracks */
        if (g->fray > 0) {   /* each leaf on its own, so a crack through all of them is rare and never straight */
            const unsigned l = s + (fr6 ? 7u * (unsigned)h->f.i : 0);
            const float c = .7f * wave2(a, 110, b, 260, l + 81) + .3f * wave2(a, 24, b, 24, l + 82), c2 = wave2(a, 420, b, 160, l + 83);
            if (fabsf(c - .5f) < .05f * (c2 - .5f)) { if (still < .5f) return 0; d *= .8f; }   /* pressed solid, it is shut */
        } else {
            const float c = wave2(a, 60, b, 200, s + 81), c2 = wave2(a, 25, b, 60, s + 82);
            if (fabsf(c - .5f) < .03f && c2 > .4f) return 0;
        }
    }
    const float lumps = soft > 0 ? maxf(y->mottle, y->mottle + tight * (1 - y->mottle) * (1 - .7f * still)) : y->mottle;   /* solid papyrus is lumpier than a loose sheet: it is no more alike .1 mm on than real papyrus is */
    if (lumps > 0) { const float x = wave3(u, 24, v, 22, dm / 17, s + 101) + wave3(u, 13, v, 12, dm / 10, s + 102) - 1; d *= maxf(1 + lumps * (1 - (1 - y->press_lumps) * calm) * x * (soft > 0 ? 1 + tight * (x < 0 ? .7f : -.5f) : 1), .1f); }   /* collapsed cells and ash in lumps, no way before another */
    if (soft > 0) d = minf(d, .7f + (d - .7f) * (1 - .3f * tight));   /* pressed solid, papyrus has its odd greys on the dark side */
    if (askew) {   /* the broad shades */
        float x = .40f * pack4(h->at, .30f, deep / 34, sp + 5) + .35f * pack4(h->at, .55f, deep / 70, sp + 6) + .25f * pack4(h->at, .9f, deep / 140, sp + 7);
        if (y->muddle > 0) x += -mud * (x - .5f) + (.25f * minf(10 * y->muddle, 1) + 1.2f * mud) * (.40f * pack3(h->at, .06f, sp + 15) + .35f * pack3(h->at, .11f, sp + 16) + .25f * pack3(h->at, .2f, sp + 17) - .5f);
        d *= maxf(1 + still * (1 - (1 - y->press_shades) * (1 - bare)) * (x - .5f), .2f);
    }
    if (tight > 0 && y->press_deep > 0 && d > 0 && d < .7f) d = maxf(.7f - (.7f - d) * (1 + y->press_deep * tight), minf(d, .02f));   /* and what is darker than its middle is darker still: scans have a long dark tail there */
    if (tight > 0 && y->press_less != 0 && d > 0) d = maxf(d - y->press_less * tight, minf(d, .02f));   /* pressed papyrus is hardly denser than loose: so much less of it, whatever its tone; never nothing, so no mark of a hole moves */
    d *= 1 + y->uneven * (2 * (.6f * wave2(u, 2600, v, 2600, s + 91) + .4f * wave2(u, 500, v, 500, s + 92)) - 1);
    if (y->bundle > 0 && y->specks > 0) {   /* fine bright specks, 3 to 8 um */
        int su, sv;
        const float fu = cell_of(u, 40, &su) * 40, fv = cell_of(v, 40, &sv) * 40;
        const unsigned e = hash3(su, sv, 9, g->seed + 96);
        if (unit(e) < y->specks) {
            const float r = 3 + 5 * unit(mix(e + 1)) * unit(mix(e + 2)), x = fu - 10 - 20 * unit(mix(e + 3)), z1 = fv - 10 - 20 * unit(mix(e + 4)), z2 = dm - (unit(mix(e + 5)) - .5f) * t, in = clampf((r - sqrtf(x * x + z1 * z1 + z2 * z2)) / fine + .5f, 0, 1);
            d = d * (1 - in) + 2.4f * in;
        }
    }
    /* mineral grains */
    const float gc = 110;
    int gu, gv;
    const float fu = cell_of(u, gc, &gu) * gc, fv = cell_of(v, gc, &gv) * gc, depth = dm;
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

__global__ void k_holes(geo g, lat L, const u64 *key, style y, float fine, uint8_t *m)   /* papyrus's room where the material has nothing in the middle of the cell: holes and low ground, slits, pits, cracks: both bits, LM_HOLE */
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)L.n[0] * L.n[1] * L.n[2] || !(m[k] & LM_SHEET)) return;
    hit h;
    if (hit_of(&g, &L, key[k], L.o[0] + (int)(k / L.n[2] / L.n[1]), L.o[1] + (int)(k / L.n[2] % L.n[1]), L.o[2] + (int)(k % L.n[2]), &h) && material(&g, &y, &h, fine) <= 0) m[k] |= LM_MISSING;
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
        if (hit_of(&g, &F, key[((size_t)fz * F.n[1] + fy) * F.n[2] + fx], F.o[0] + fz, F.o[1] + fy, F.o[2] + fx, &h)) s += h.part * material(&g, &y, &h, fine);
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
__global__ void k_plus(float *a, const float *b, size_t n, float w) { const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (k < n) a[k] += w * b[k]; }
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
    /* who lies beside whom */
    size_t H = 64;
    while (H < 3 * (size_t)o->n) H *= 2;
    int *tab = xalloc(4 * H);
    #define SLOT(a, b) size_t at = mix((unsigned)(a) * 0x9e3779b1u ^ (unsigned)(b) * 0x85ebca6bu) & (H - 1)
    for (int k = 0; k < o->n; k++) { SLOT(o->q[k].i, o->q[k].j); while (tab[at]) at = (at + 1) & (H - 1); tab[at] = k + 1; }
    for (int k = 0; k < o->n; k++) for (int e = 0; e < 4; e++) {
        quad *q = o->q + k;
        const int i = q->i + (e == 0 ? -1 : e == 1), j = q->j + (e == 2 ? -1 : e == 3);
        SLOT(i, j);
        while (tab[at] && !(o->q[tab[at] - 1].i == i && o->q[tab[at] - 1].j == j)) at = (at + 1) & (H - 1);
        q->nb[e] = tab[at] && !((q->q | o->q[tab[at] - 1].q) & (SQ_MISSING | SQ_FLAKE | Q_BAD)) && o->q[tab[at] - 1].near > 0 ? tab[at] - 1 : -1;
    }
    #undef SLOT
    free(tab);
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
            if (q->q & Q_BAD) continue;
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
    int sub, tile, labels, ct, times, frayed, cell, ask;   /* cell: voxels to a label, along each side */
    double reach;
    style y;
    unsigned seed;
    scan s;
} opt = {.um = 0, .ct = 1, .reach = 1};
typedef struct { float *T, *ph, *uv, *w; int8_t *n; uint8_t *m, *see, *ct; } out;   /* host arrays of a layer of pieces */
static dbuf B[40];
enum { B_Q, B_SIDE, B_PT, B_GS, B_GI, B_LIST, B_CNT, B_ITEM, B_KEY, B_D0, B_D1, B_D2, B_D3, B_D4, B_WT, B_R, B_LT, B_LP, B_LUV, B_LW, B_LN, B_LM, B_LSEE, B_LST, B_T2, B_P2, B_S2, B_CC, B_CT, B_O, B_SLOT, B_VT, B_LG, B_SE2, B_BY, B_LV, B_OWN, B_OWN2, B_MEET };
static struct { int o[3], n[3], fresh; } boxed;   /* the box at work, voxels */
static double tm[8], tf[4], tw[3];   /* find: bends, quads and corners, items, samples; how many quads, items, samples */
static void lap(int k, double *t) { if (opt.times) { cudaDeviceSynchronize(); const double n = now(); tm[k] += n - *t, *t = n; } }
static void lapf(int k, double *t) { if (opt.times) { cudaDeviceSynchronize(); const double n = now(); tf[k] += n - *t, *t = n; } }
static unsigned raster(geo *gp, lat L, int nq, u64 *key)
{
    double t = now();
    const size_t n = (size_t)L.n[0] * L.n[1] * L.n[2];
    unsigned *cnt = room(&B[B_CNT], 8), nl = 0, ni = 0;
    geo g = *gp;
    cudaMemset(key, 255, 8 * n), cudaMemset(cnt, 0, 8);
    if (!nq) return 0;
    if (g.B.on > 0) {
        size_t m = 3;
        g.bR = maxi(mini((int)(.0201 / L.s), 16), 1);
        for (int d = 0; d < 3; d++) g.bo[d] = (int)floor((double)L.o[d] / g.bR), g.bn[d] = (int)floor((double)(L.o[d] + L.n[d] - 1) / g.bR) + 2 - g.bo[d], m *= (size_t)g.bn[d];
        float *by = room(&B[B_BY], 4 * m);
        k_unbend RUN(m / 3)(g, L.s, by);
        g.by = by, *gp = g;
    }
    lapf(0, &t);
    unsigned *slot = room(&B[B_SLOT], 4 * (size_t)nq);
    unsigned *list = room(&B[B_LIST], 4 * (size_t)nq);
    k_cull RUN(nq)(g, L, nq, list, cnt, slot);
    cudaMemcpy(&nl, cnt, 4, cudaMemcpyDeviceToHost);
    if (!nl) return 0;
    const size_t nv = (size_t)nl * (g.K + 1) * (g.K + 1), all = (size_t)nl * 2 * g.K * g.K;
    f3 *vt = room(&B[B_VT], 2 * sizeof(f3) * nv);
    float *lv = g.fray > 0 ? room(&B[B_LV], 8 * NLEAF * nv) : NULL;
    k_verts RUN(nv)(g, list, nl, vt, lv);
    g.vt = vt, g.slot = slot, g.lv = lv, *gp = g;
    lapf(1, &t);
    cudaMemset(cnt, 0, 4);
    if (!B[B_ITEM].n) room(&B[B_ITEM], sizeof(item) * (size_t)1 << 22);
    item *it = B[B_ITEM].p;
    for (int again = 0; again < 2; again++) {
        const size_t most = B[B_ITEM].n / sizeof(item);
        cudaMemset(cnt, 0, 4);
        k_items RUN(all)(g, L, list, nl, it, most < 0xffffffffu ? (unsigned)most : 0xffffffffu, cnt);
        cudaMemcpy(&ni, cnt, 4, cudaMemcpyDeviceToHost);
        if (!ni) return nl;
        if (ni <= most) break;
        it = room(&B[B_ITEM], sizeof(item) * (size_t)ni);
    }
    lapf(2, &t);
    k_rast RUN(ni)(g, L, it, ni, key);
    lapf(3, &t), tw[0] += nl, tw[1] += ni, tw[2] += (double)n;
    return nl;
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
static const char *leaves_to;
static int leaves_bent;   /* --leaves-bent: the corners after the bends */
static void leaves_out(const geo *g, const quads *Q, unsigned nl)   /* for the judge: both faces of every leaf near the box, as they are drawn, a sheet each, as one .scr that cross reads, before the bends: those are one to one (tests/fray_check.cu) and exact for every sample, while bent corners joined by straight lines would only be nearly so (--leaves-bent writes them after the bends all the same). Faces are drawn in by a tenth of the leaf, a quad's
   edges by a thousandth: leaves that lie on each other touch and do not count. name: which quad and leaf a row belongs to is row / (K + 1) = quad's place in the list x 2 NLEAF + face; the list goes beside it as FILE.quads */
{
    const int V = g->K + 1;
    const size_t nv = (size_t)nl * V * V;
    if (!nl) die("no sheet in this box");
    f3 *vt = xalloc(2 * sizeof(f3) * nv);
    float *lv = xalloc(8 * NLEAF * nv);
    unsigned *list = xalloc(4 * (size_t)nl);
    ok(cudaMemcpy(vt, g->vt, 2 * sizeof(f3) * nv, cudaMemcpyDeviceToHost), "leaves"), ok(cudaMemcpy(lv, g->lv, 8 * NLEAF * nv, cudaMemcpyDeviceToHost), "leaves"), ok(cudaMemcpy(list, B[B_LIST].p, 4 * (size_t)nl, cudaMemcpyDeviceToHost), "leaves");
    side *side_ = xalloc(sizeof(side) * 2 * KV2 * (size_t)Q->n);
    ok(cudaMemcpy(side_, g->sd, sizeof(side) * 2 * KV2 * (size_t)Q->n, cudaMemcpyDeviceToHost), "leaves");
    scr o = {.h = S.h};
    o.h.nu = (int64_t)nl * 2 * NLEAF * V, o.h.nv = V, o.h.step = S.h.step / g->K;
    if (scr_alloc(&o)) die("no memory for the leaves");
    char path[4096];
    snprintf(path, sizeof path, "%s.quads", leaves_to);
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write %s", path);
    for (unsigned l = 0; l < nl; l++) {
        const quad *q = Q->q + list[l];
        fprintf(f, "%d %d %.3f\n", q->i, q->j, q->T[0]);
        uint8_t cut[33 * 33] = {0};   /* small quads with a corner where the sheet has snapped */
        for (int a = 0; a < g->K; a++) for (int b = 0; b < g->K; b++) for (int e = 0; e < 4; e++) {
            const side *sd = side_ + (size_t)list[l] * 2 * KV2;
            const float x = (float)(a + (e & 1)) / g->K, y = (float)(b + (e >> 1)) / g->K;
            cut[a * V + b] |= side_at(sd, x, y, 0).snap + side_at(sd, x, y, 1).snap > 0;
        }
        for (int k = 0; k < 2 * NLEAF; k++) for (int a = 0; a < V; a++) for (int b = 0; b < V; b++) {
            const int64_t n = (((int64_t)l * 2 * NLEAF + k) * V + a) * V + b;
            const size_t m = ((size_t)l * V + a) * V + b, m1 = ((size_t)l * V + (a ? a - 1 : 1)) * V + b, m2 = ((size_t)l * V + a) * V + (b ? b - 1 : 1);
            const float ea = a == 0 || a == V - 1 ? 1e-3f : 0, eb = b == 0 || b == V - 1 ? 1e-3f : 0;
            f3 x[3];
            const size_t mm[3] = {m, m1, m2};
            for (int e = 0; e < 3; e++) {
                const float *v = lv + 2 * NLEAF * mm[e];
                const int i = k >> 1;
                const float at = v[i], to = v[NLEAF + i], d = q->q & SQ_FLAKE ? (k ? .49f : -.49f) * q->t[0] : k & 1 ? to - .1f * (to - at) : at + .1f * (to - at);
                x[e] = mad(vt[2 * mm[e]], vt[2 * mm[e] + 1], d);
            }
            f3 p = mad(mad(x[0], sub(x[1], x[0]), ea), sub(x[2], x[0]), eb);
            p = add(p, F3(q->o[0], q->o[1], q->o[2]));
            if (g->B.on > 0) p = bend(&g->B, p);
            o.x[3 * n] = p.z, o.x[3 * n + 1] = p.y, o.x[3 * n + 2] = p.x, o.T[n] = q->T[0], o.t[n] = 1e-6f;
            const int thin = lv[2 * NLEAF * m + NLEAF + (k >> 1)] - lv[2 * NLEAF * m + (k >> 1)] < .002f;   /* never drawn: torn away */
            if (a == V - 1 || q->q & SQ_MISSING || cut[a * V + b] || (q->q & SQ_FLAKE && k > 1) || (thin && !(q->q & SQ_FLAKE))) o.q[n] |= SQ_MISSING;
        }
    }
    fclose(f);
    if (scr_save(leaves_to, &o)) die("cannot write %s", leaves_to);
    printf("%s: %u quads, %d faces each\n", leaves_to, nl, 2 * NLEAF);
    scr_free(&o), free(side_), free(vt), free(lv), free(list);
}
static void piece(const int o[3], const int n[3], out H, const int at[2], const int full[2])
{
    static quads Q;
    static void *hb;
    static size_t hbn;
    double t0 = now();
    const double s = opt.um * 1e-3;
    const int cl = opt.cell, fast = opt.um * cl > 6, spread = fast ? 12 : 24, soft = fast ? 8 : 30, nsoft = fast ? 6 : 11, lp = spread + soft + 3;
    static const int strides[2][11] = {{6, 6, 4, 4, 2, 2, 2, 1, 1, 1, 1}, {2, 2, 1, 1, 1, 1}};
    float wb[32], wf[32], wn[32], wg[32];
    const int rb = weights(wb, opt.y.blur), rf = weights(wf, opt.y.fringe_wide), rn = weights(wn, opt.y.noise_wide), rg = opt.y.noise_fine > 0 ? weights(wg, opt.y.noise_fine_wide) : 0, pad = maxi(maxi(rb + rf, rn), rg);
    lat C = {.s = s}, L = {.s = cl * s};
    double lo[3], hi[3], tmax = 0;
    for (int d = 0; d < 3; d++) {
        C.o[d] = o[d] - pad, C.n[d] = n[d] + 2 * pad, L.o[d] = o[d] / cl - lp, L.n[d] = n[d] / cl + 2 * lp;
        lo[d] = 1e30, hi[d] = -1e30;
        if (opt.ct) lo[d] = C.o[d] * s, hi[d] = (C.o[d] + C.n[d]) * s;
        if (opt.labels) lo[d] = fmin(lo[d], L.o[d] * L.s), hi[d] = fmax(hi[d], (L.o[d] + L.n[d]) * L.s);
    }
    static double thickest;
    if (!thickest) { for (int64_t k = 0; k < scr_n(&S); k++) { const double h = .5 * (S.t[k] + S.ply[k]); if (h > thickest) thickest = h; } }
    tmax = thickest;
    const unsigned sd = mix((unsigned)S.h.seed + 0x9e37u * mix((unsigned)(S.h.seed >> 32)));
    const bends bn = {.on = leaves_to && !leaves_bent ? 0 : minf(maxf(opt.y.bend, 0), 1.2f), .crumble = minf(maxf(opt.y.crumble, 0), 1) * (opt.y.bend > 0), .cell = clampf(opt.y.bend_mm, .1f, 3), .seed = sd, .tall = clampf(opt.y.bend_long, 1, 4)};
    static geo ready;   /* the sheets near the box and what lies between them: worked out once a box, for all its pieces */
    if (boxed.fresh) {
        boxed.fresh = 0;
        for (int d = 0; d < 3; d++) {   /* as lo and hi above, of the whole box */
            const int ln = boxed.n[d] / cl + 2 * lp, l0 = boxed.o[d] / cl - lp;
            lo[d] = 1e30, hi[d] = -1e30;
            if (opt.ct) lo[d] = (boxed.o[d] - pad) * s, hi[d] = (boxed.o[d] + boxed.n[d] + pad) * s;
            lo[d] = fmin(lo[d], l0 * L.s), hi[d] = fmax(hi[d], (l0 + ln) * L.s);   /* with labels or without: how a layer parts depends on the sheets that are gathered, so the picture has to have the same ones either way */
        }
        const double r_near = opt.reach + tmax + .06 + (bn.on > 0 ? bend_reach(&bn) : 0);
        gather(&Q, lo, hi, r_near, r_near + 6 * S.h.step + opt.reach + tmax);
        geo g = {.K = 8, .hand = S.h.hand < 0 ? -1.f : 1.f, .step = (float)S.h.step, .thick = (float)S.h.thick, .seed = sd, .fray = minf(maxf(opt.y.fray, 0), 1.5f), .lift = clampf(opt.y.lift, 0, 1.5f), .crumble = maxf(opt.y.crumble, 0), .press = clampf(opt.y.press, 0, 1), .touch = clampf(opt.y.touch, 0, 1.5f), .breaks = opt.y.press_break, .faint = opt.y.press_faint, .muddle = clampf(opt.y.muddle, 0, 1), .line = clampf(opt.y.press_line, 0, 60) * 1e-3f, .bond = clampf(opt.y.press_bond, 0, 5), .litter = maxf(opt.y.litter, 0), .rolls = clampf(opt.y.rolls, 0, 1.5f), .closes = clampf(opt.y.press_gap, 1, 1000) * .5e-3f, .even = opt.y.press_even > 0, .ask = opt.ask, .crooked = clampf(opt.y.crooked, 0, 1.5f), .dense = maxf(opt.y.dense, 0), .B = bn};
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
            facing *meets = room(&B[B_MEET], sizeof(facing) * 2 * KV2 * (size_t)Q.n);
            k_rays RUN((size_t)Q.n * KV2)(g, G, p, Q.n, (float)opt.reach, Tend, (side *)g.sd, meets);
            if (g.fray > 0) {
                const size_t m = (size_t)Q.n * KV2 * 2;
                float *own = room(&B[B_OWN], 4 * m);
                k_agree RUN(m)(g, meets, Q.n, own);
                float *o2 = room(&B[B_OWN2], 4 * m);
                k_chips RUN(m)(g, meets, Q.n, own);
                for (int it = 0; it < 10; it++) { k_climb RUN(m)(g, own, Q.n, o2); float *x = own; own = o2, o2 = x; }
                k_settle RUN(m)(own, (int)m, (side *)g.sd);
                for (int more = 0; more < 2 && (g.press > 0 || g.touch > 0); more++) {
                    k_give RUN(m)(g, meets, Q.n, own);
                    k_settle RUN(m)(own, (int)m, (side *)g.sd);
                    k_agree RUN(m)(g, meets, Q.n, own);
                    k_chips RUN(m)(g, meets, Q.n, own);
                    for (int it = 0; it < 10; it++) { k_climb RUN(m)(g, own, Q.n, o2); float *x = own; own = o2, o2 = x; }
                    k_settle RUN(m)(own, (int)m, (side *)g.sd);
                }
            }
        }
        lap(1, &t0);
        ready = g;
    }
    geo g = ready;
    t0 = now();
    const size_t np = (size_t)n[0] * n[1] * n[2], nl = np / ((size_t)cl * cl * cl);
    if (hbn < 8 * np) { free(hb); hb = xalloc(hbn = 8 * np); }
    int small = 8;   /* the same small triangles for the picture and the labels: they carry the leaves */
    while (small < 32 && S.h.step * 1000 / small > 10 * opt.um / opt.sub) small *= 2;
    if (opt.labels) {
        g.K = g.fray > 0 ? small : 8;
        g.label = 1, g.seg = (float)(8 * L.s);
        const size_t m = (size_t)L.n[0] * L.n[1] * L.n[2];
        u64 *key = room(&B[B_KEY], 8 * m);
        const unsigned nl_ = raster(&g, L, Q.n, key);
        if (leaves_to) { leaves_out(&g, &Q, nl_); return; }
        lab a = {room(&B[B_LT], 4 * m), room(&B[B_LP], 4 * m), room(&B[B_LUV], 8 * m), room(&B[B_LW], 4 * m), room(&B[B_LN], 3 * m), room(&B[B_LM], m), room(&B[B_LSEE], m), room(&B[B_LST], m), room(&B[B_LG], 4 * m)};
        k_label RUN(m)(g, L, key, a, (float)opt.um, Tend);
        if (g.fray > 0 && opt.y.bundle > 0) k_holes RUN(m)(g, L, key, opt.y, (float)(opt.um / opt.sub), a.m);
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
        k_crude RUN(m)(L, cr, g, a, 0);
        lab b = a;
        b.T = room(&B[B_T2], 4 * m), b.ph = room(&B[B_P2], 4 * m), b.st = room(&B[B_S2], m);
        for (int k = 0; k < spread + nsoft; k++) {
            if (k == spread) k_crude RUN(m)(L, cr, g, a, 1);
            k_spread RUN(m)(L, b, a.T, a.ph, a.st, k < spread ? 0 : strides[fast][k - spread]);
            const lab x = a; a = b, b = x;
        }
        uint8_t *se = room(&B[B_SE2], m);
        k_steps RUN(m)(L, a, se);
        a.see = se;
        /* cut, then to the host */
        char *d = room(&B[B_O], 32 * nl);
        lab z = {(float *)d, (float *)(d + 4 * nl), (float *)(d + 8 * nl), (float *)(d + 16 * nl), (int8_t *)(d + 20 * nl), (uint8_t *)(d + 23 * nl), (uint8_t *)(d + 24 * nl), NULL, NULL};
        const int hn[3] = {n[0] / cl, n[1] / cl, n[2] / cl}, ha[2] = {at[0] / cl, at[1] / cl}, hf[2] = {full[0] / cl, full[1] / cl};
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
        g.label = 0, g.seg = 8 * fine * 1e-3f, g.fine = fine * 1e-3f;
        g.K = small;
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
        if (opt.y.noise_fine > 0) {   /* a second, finer noise on top, both rising with the papyrus alike */
            double e2 = 0;
            for (int k = -rg; k <= rg; k++) e2 += (double)wg[abs(k)] * wg[abs(k)];
            float *n2 = room(&B[B_D4], 4 * m);
            k_white RUN(m)(C, opt.seed + 0x5bd1u, x);
            blur3(C, x, w2, n2, wg, rg);
            k_plus RUN(m)(no, n2, m, opt.y.noise_fine * (float)pow(e / e2, 1.5));
        }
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
static char looks[136];   /* the scrolls whose papyrus and whose scanner the style is of, for box.txt */
static void box(const char *dir, const double org[3], const double nn[3])
{
    const double s = opt.um * 1e-3, t0 = now();
    int o[3], n[3];
    for (int d = 0; d < 3; d++) {
        o[d] = opt.cell * (int)floor(org[d] / (opt.cell * s) + .5), n[d] = (int)nn[d];
        if (n[d] < opt.cell || n[d] % opt.cell) die("%s: --n takes multiples of %d, the voxels to a label", dir, opt.cell);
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
    const size_t c3 = (size_t)opt.cell * opt.cell * opt.cell, layer = (size_t)mini(side, n[0]) * n[1] * n[2];
    void *h[NF] = {0};
    for (int k = 0; k < NF; k++) if (f[k]) h[k] = xalloc(el[k] * (k == 7 ? layer : layer / c3));
    const out H = {h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]};
    for (int d = 0; d < 3; d++) boxed.o[d] = o[d], boxed.n[d] = n[d];
    boxed.fresh = 1;
    for (int z = 0; z < n[0]; z += side) {
        const int nz = mini(side, n[0] - z);
        for (int y = 0; y < n[1]; y += side) for (int x = 0; x < n[2]; x += side)
            piece((int[3]){o[0] + z, o[1] + y, o[2] + x}, (int[3]){nz, mini(side, n[1] - y), mini(side, n[2] - x)}, H, (int[2]){y, x}, (int[2]){n[1], n[2]});
        const size_t c = (size_t)nz * n[1] * n[2];
        for (int k = 0; k < NF; k++) if (f[k] && fwrite(h[k], el[k], k == 7 ? c : c / c3, f[k]) != (k == 7 ? c : c / c3)) die("%s: cannot write", dir);
    }
    for (int k = 0; k < NF; k++) { free(h[k]); if (f[k] && fclose(f[k])) die("%s: cannot write", dir); }
    snprintf(path, sizeof path, "%s/box.txt", dir);
    FILE *b = fopen(path, "wb");
    if (!b) die("cannot write %s", path);
    const float air = opt.y.air, sheet = opt.y.sheet;   /* grey: what the painter calls air and papyrus (a histogram's cut), as fitted to 24 boxes of 6 styles, +- 10; the same in every box of a scroll */
    fprintf(b, "um %g\norg %.6f %.6f %.6f\nn %d %d %d\nscroll %s\nseed %u\ngrey %.1f %.1f\n", opt.um, o[0] * s, o[1] * s, o[2] * s, n[0], n[1], n[2], S.h.name[0] ? S.h.name : "unnamed", opt.seed,
        air - 4, air + (sheet - air) * (1 - .64f * opt.y.hollow));
    if (opt.cell != 2) fprintf(b, "cell %d\n", opt.cell);
    if (opt.y.fray > 0 && opt.y.press > 0) fprintf(b, "press %g %g\n", opt.y.press, opt.y.press_line);
    if (looks[0]) fprintf(b, "looks %s\n", looks);
    fclose(b);
    printf("%s: %d x %d x %d at %g um, %.2f s\n", dir, n[0], n[1], n[2], opt.um, now() - t0);
}
static void read_style(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read %s", path);
    char l[512], k[128];
    double v;
    looks[0] = 0;
    while (fgets(l, sizeof l, f)) {
        char *c = strchr(l, '#'), a[64], b[64];
        if (c == l && sscanf(l, "# papyrus of %63[A-Za-z0-9]%*[^,], scanner of %63[A-Za-z0-9]", a, b) == 2) snprintf(looks, sizeof looks, "%s %s", a, b);   /* tools/looks.py's and tools/styles.py's line */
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
        else if (!strcmp(a, "--fray")) opt.frayed = atoi(v) != 0;
        else if (!strcmp(a, "--ct")) opt.ct = atoi(v);
        else if (!strcmp(a, "--ask")) { if (strcmp(v, "tight")) die("--ask tight"); opt.ask = 1; }
        else if (!strcmp(a, "--list")) list = v;
        else if (!strcmp(a, "--sub")) opt.sub = atoi(v);
        else if (!strcmp(a, "--reach")) opt.reach = atof(v);
        else if (!strcmp(a, "--leaves")) leaves_to = v, opt.labels = 1, opt.ct = 0;
        else if (!strcmp(a, "--leaves-bent")) leaves_to = v, leaves_bent = 1, opt.labels = 1, opt.ct = 0;
        else if (!strcmp(a, "--tile")) opt.tile = atoi(v);
        else if (!strcmp(a, "--cell")) opt.cell = atoi(v);
        else die("no option %s", a);
    }
    if (!pos[0] || !(opt.um > 0) || (!list && (!pos[1] || !org || !nn))) die("render IN.scr OUTDIR --um U --org Z,Y,X --n NZ,NY,NX [--style FILE --seed N --fray 1 --labels 1 --ct 1 --list FILE --sub N --reach MM --tile N --times] [--leaves FILE: no box, but every leaf round it as a surface, for cross]");
    if (!opt.cell) opt.cell = 2;
    if (opt.cell != 2 && opt.cell != 4 && opt.cell != 8) die("--cell 2, 4 or 8: voxels to a label");
    if (opt.tile % opt.cell) die("--tile: a multiple of --cell");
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
        char l[8192], d[2048], x[512], y[512], z[2048];
        const style all = opt.y;
        while (fgets(l, sizeof l, f)) {
            const int c = sscanf(l, "%2047s %511s %511s %2047s", d, x, y, z);
            if (c < 3) continue;
            opt.y = all;
            if (c == 4) read_style(z);   /* a box may have a style of its own */
            three(x, a), three(y, b), box(d, a, b);
        }
        fclose(f);
    }
    if (opt.times) printf("prepare %.3f, rays %.3f, labels %.3f, find %.3f, material %.3f, scanner %.3f s; of find and labels: bends %.3f, corners %.3f, items %.3f, samples %.3f s; %.3g quads, %.3g items, %.3g samples\n", tm[0], tm[1], tm[2], tm[3], tm[4], tm[5], tf[0], tf[1], tf[2], tf[3], tw[0], tw[1], tw[2]);
    return 0;
}
