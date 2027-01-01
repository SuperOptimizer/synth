/* meshbox: a training box for `bignet train --real 1` out of a scan and the surfaces somebody has laid along its sheets, each point with the number of its turn.

     meshbox SURF CT OUTDIR --n N [--um 2.4] [--from Z,Y,X,AZ,AY,AX,ST] [--off 0] [--snap 0] [--wide 8] [--thick 44] [--far 420] [--text "real .."] [--measure 1]

   SURF: "surfs1\0\0", int64 surfaces; each int64 h, w; double sign; float [h][w][5]: z y x in voxels of the box (a voxel's middle is a whole number), the turn, how far it is to be trusted (0 .. 1); NaN: nothing there.
     The turn is a whole number on a sheet, one more on the next sheet outwards: the winding's angle is taken off already, so that it has no step in the box. sign: +1 if d/dw x d/dh of the grid points outwards, -1 if inwards
   CT: raw u8, N^3 voxels of --um; with --from the scan's own coarser voxels, Z x Y x X of them, voxel i of the box at AZ + ST i there: enlarged as `bignet tiles --um` does
   What comes out is docs/interfaces.md's box with labels in cells of 4 voxels: ct.u8, ph.f32 (T.f32 the same), n.i8, m.u8, see.u8, box.txt; and on stdout one line of what was found.

   0. --clear F: of all cells with a turn only those within F of a whole one, on a sheet and not between two, keep it; the others get see = 0 and no weight in any loss. 0: all keep it
   1. All surfaces are moved by --off voxels along their normals: how far the source's surfaces lie from their sheets' middles in general. --snap V moves each place by itself besides, by at most V voxels, to where the grey over --thick voxels stands
      out most against both sides, seen over +-2 --wide points of the surface at once. OFF: in a drawn box of pressed sheets it put 10 to 26 % of the papyrus on the next sheet, while surfaces 12 +- 12 um off their sheets and left alone put none
      (tests/meshbox_check.py). --measure 1 says what it would have done, and the mean grey across the surfaces.
   2. From every second voxel of every surface a ray goes along the normal to either side until it meets a surface. The next turn: the way between is shared out evenly, so the turn is a whole number on both sheets. The same turn from its
      other side: a fold, .5 at its middle. Anything else: two of the surfaces contradict each other, and nothing is known on that way. Nor where the way holds much more papyrus than one sheet: a sheet was left out.
      No surface within --far um: known for .4 of a turn from the sheet, no further.
   3. see: 255 where rays agree, less by how far the surfaces are to be trusted, 0 elsewhere (and no turn there): nothing is learnt from such a place. */
#define BIGNET_PART
#include "bignet.c"
typedef struct { int64_t h, w; double sg; float *v, *n; } surf;   /* v [h w][5], n [h w][3] outwards; both in voxels */
typedef struct { float q[3], n[3], k, tr; int32_t next; } ent;
static int64_t N, C, C3;
static uint8_t *CT_;
static float *CM;   /* a cell's mean grey */
static double ct_at(const double p[3])   /* the nearest voxel; -1: outside the box or the scan */
{
    int64_t i[3];
    for (int a = 0; a < 3; a++) { i[a] = (int64_t)floor(p[a] + .5); if (i[a] < 0 || i[a] >= N) return -1; }
    const uint8_t v = CT_[(i[0] * N + i[1]) * N + i[2]];
    return v ? v : -1;
}
static int64_t cell(const double q[3]) { int64_t i[3]; for (int a = 0; a < 3; a++) { i[a] = (int64_t)floor(q[a] + .5); if (i[a] < 0 || i[a] >= C) return -1; } return (i[0] * C + i[1]) * C + i[2]; }
static int ok(const surf *s, int64_t i) { return !isn(s->v[5 * i]) && !isn(s->v[5 * i + 3]); }
static double dist(const float *a, const float *b) { double d = 0; for (int i = 0; i < 3; i++) d += (a[i] - b[i]) * (a[i] - b[i]); return sqrt(d); }
static double LONG = 1e9;   /* a grid's edge longer than this is a tear */
static int quad(const surf *s, int64_t y, int64_t x, int64_t c[4])   /* its corners, if they are all there, of one turn and hang together */
{
    if (y + 1 >= s->h || x + 1 >= s->w) return 0;
    c[0] = y * s->w + x, c[1] = c[0] + 1, c[2] = c[0] + s->w, c[3] = c[2] + 1;
    for (int i = 0; i < 4; i++) if (!ok(s, c[i]) || fabsf(s->v[5 * c[i] + 3] - s->v[5 * c[0] + 3]) > .01f) return 0;
    return dist(s->v + 5 * c[0], s->v + 5 * c[1]) < LONG && dist(s->v + 5 * c[0], s->v + 5 * c[2]) < LONG && dist(s->v + 5 * c[3], s->v + 5 * c[1]) < LONG && dist(s->v + 5 * c[3], s->v + 5 * c[2]) < LONG;
}
static void normals(surf *s)
{
    float *f = xm(12 * (size_t)(s->h * s->w));
    memset(f, 0, 12 * (size_t)(s->h * s->w));
    for (int64_t y = 0; y + 1 < s->h; y++) for (int64_t x = 0; x + 1 < s->w; x++) {
        int64_t c[4];
        if (!quad(s, y, x, c)) continue;
        double u[3], v[3];
        for (int a = 0; a < 3; a++) u[a] = s->v[5 * c[1] + a] + s->v[5 * c[3] + a] - s->v[5 * c[0] + a] - s->v[5 * c[2] + a], v[a] = s->v[5 * c[2] + a] + s->v[5 * c[3] + a] - s->v[5 * c[0] + a] - s->v[5 * c[1] + a];
        const double m[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        for (int i = 0; i < 4; i++) for (int a = 0; a < 3; a++) f[3 * c[i] + a] += (float)(s->sg * m[a]);
    }
    for (int64_t i = 0; i < s->h * s->w; i++) {
        const double l = sqrt((double)f[3 * i] * f[3 * i] + (double)f[3 * i + 1] * f[3 * i + 1] + (double)f[3 * i + 2] * f[3 * i + 2]);
        for (int a = 0; a < 3; a++) s->n[3 * i + a] = l > 1e-6 ? (float)(f[3 * i + a] / l) : 0;
    }
    free(f);
}
/* a field on a grid's points smoothed over +-R points, only among points that are there; w: weights. K values a point */
static void soften(const surf *s, float *f, float *w, int K, int R)
{
    const int64_t n = s->h * s->w;
    float *g = xm(4 * (size_t)(n * K)), *u = xm(4 * (size_t)n);
    for (int pass = 0; pass < 2; pass++) {
        const int64_t st = pass ? s->w : 1;
        for (int64_t y = 0; y < s->h; y++) for (int64_t x = 0; x < s->w; x++) {
            const int64_t i = y * s->w + x, at = pass ? y : x, len = pass ? s->h : s->w;
            u[i] = 0;
            for (int k = 0; k < K; k++) g[i * K + k] = 0;
            if (!ok(s, i)) continue;
            for (int side_ = -1; side_ < 2; side_ += 2) for (int r = side_ < 0 ? 0 : 1; r <= R; r++) {   /* outwards from the point; a gap or a tear ends it */
                const int64_t j = i + side_ * r * st;
                if (at + side_ * r < 0 || at + side_ * r >= len || !ok(s, j) || (r && dist(s->v + 5 * j, s->v + 5 * (j - side_ * st)) > LONG)) break;
                const float c = w[j] * (float)(1 - (double)r / (R + 1));
                u[i] += c;
                for (int k = 0; k < K; k++) g[i * K + k] += c * f[j * K + k];
            }
            if (u[i] > 0) for (int k = 0; k < K; k++) g[i * K + k] /= u[i];
        }
        memcpy(f, g, 4 * (size_t)(n * K)), memcpy(w, u, 4 * (size_t)n);
    }
    free(g), free(u);
}
enum { PR = 60, PN = 2 * PR + 1 };   /* the grey across a sheet, voxels to either side */
static double MEANP[PN], MEANW[PN];
static float *SH; static int64_t NSH; static double CLEAR, ALLP;   /* the shifts found where the sheet stands out */
static void snap(surf *s, double reach, double off, double thick, double contrast, int wide, int move)   /* wide: seen over +-2 wide points of the sheet at once. move 0: only measured */
{
    const int64_t n = s->h * s->w;
    const int G = 12, M = (int)reach, K = 2 * M + 1, half = (int)(thick / 2);
    float *P = xm(4 * (size_t)PN), *S = xm(4 * (size_t)(n * K)), *w = xm(4 * (size_t)n), *d = xm(4 * (size_t)n), *c = xm(4 * (size_t)n);
    for (int64_t i = 0; i < n; i++) {
        w[i] = 0, d[i] = (float)off, c[i] = 0;
        for (int k = 0; k < K; k++) S[i * K + k] = 0;
        if (!ok(s, i) || (s->n[3 * i] == 0 && s->n[3 * i + 1] == 0 && s->n[3 * i + 2] == 0)) continue;
        const double nn[3] = {s->n[3 * i], s->n[3 * i + 1], s->n[3 * i + 2]};
        const int m = fabs(nn[0]) < .6 ? 0 : 1;   /* two ways in the sheet */
        double u[3] = {0}, v[3], l = 0;
        u[m] = 1;
        for (int a = 0; a < 3; a++) u[a] -= nn[m] * nn[a];
        for (int a = 0; a < 3; a++) l += u[a] * u[a];
        for (int a = 0; a < 3; a++) u[a] /= sqrt(l);
        for (int a = 0; a < 3; a++) v[a] = nn[(a + 1) % 3] * u[(a + 2) % 3] - nn[(a + 2) % 3] * u[(a + 1) % 3];
        int got = 0;
        double sum = 0;
        for (int t = 0; t < PN; t++) {
            double g = 0; int q = 0;
            for (int j = 0; j < 5; j++) {
                const double du = (j == 1) - (j == 2), dv = (j == 3) - (j == 4);
                double p[3];
                for (int a = 0; a < 3; a++) p[a] = s->v[5 * i + a] + (t - PR) * nn[a] + 6 * (du * u[a] + dv * v[a]);
                const double x = ct_at(p);
                if (x >= 0) g += x, q++;
            }
            P[t] = q ? (float)(g / q) : -1, got += q > 0;
            if (q) sum += P[t];
        }
        if (got < PN) { if (got < PN * 3 / 4) continue; for (int t = 0; t < PN; t++) if (P[t] < 0) P[t] = (float)(sum / got); }
        for (int t = 0; t < PN; t++) MEANP[t] += P[t], MEANW[t]++;
        double cu[PN + 1];
        cu[0] = 0;
        for (int t = 0; t < PN; t++) cu[t + 1] = cu[t] + P[t];
        for (int k = 0; k < K; k++) {
            const int o = PR + k - M, a = o - half < 0 ? 0 : o - half, b = o + half + 1 > PN ? PN : o + half + 1, a0 = a - G < 0 ? 0 : a - G, b1 = b + G > PN ? PN : b + G;
            const double in = (cu[b] - cu[a]) / (b - a), l0 = a > a0 ? (cu[a] - cu[a0]) / (a - a0) : in, r0 = b1 > b ? (cu[b1] - cu[b]) / (b1 - b) : in;
            S[i * K + k] = (float)((in - (l0 + r0) / 2) / contrast);
        }
        w[i] = 1;
    }
    float *w2 = xm(4 * (size_t)n);
    memcpy(w2, w, 4 * (size_t)n), soften(s, S, w2, K, wide);
    for (int64_t i = 0; i < n; i++) {
        if (w2[i] <= 0 || !ok(s, i)) continue;
        int best = 0;
        double b = -1e9, mean = 0;
        for (int k = 0; k < K; k++) { const double x = S[i * K + k] - .15 * pow((k - M - off) / 25, 2); mean += S[i * K + k] / K; if (x > b) b = x, best = k; }
        const double pk = S[i * K + best] - mean;
        d[i] = (float)(best - M), c[i] = (float)fmax(pk, 0), ALLP++;
        if (pk > .1 && best > 0 && best < K - 1) SH[NSH++] = d[i], CLEAR++;
    }
    for (int64_t i = 0; i < n; i++) if (ok(s, i)) d[i] = (float)((c[i] * d[i] + .03 * off) / (c[i] + .03)), c[i] += .03f;
    soften(s, d, c, 1, wide);
    for (int64_t i = 0; i < n; i++) if (move && ok(s, i) && c[i] > 0) for (int a = 0; a < 3; a++) s->v[5 * i + a] += d[i] * s->n[3 * i + a];
    free(P), free(S), free(w), free(w2), free(d), free(c);
}
static int32_t *FIRST; static ent *E; static int64_t NE, CE_;
enum { H_OPEN, H_NEXT, H_FOLD, H_BAD, H_OUT };
typedef struct { float d, pap, low; int32_t e; uint8_t kind; } hit;
/* from q (cells) on a sheet of turn k along dir n */
static hit ray(const double q[3], const double n[3], double k, int dir, double far_, double thr)
{
    hit h = {0, 0, 1e9f, -1, H_OPEN};
    double pap = 0;
    float low = 1e9f;
    for (double t = .5; t <= far_; t += .5) {
        double p[3];
        for (int a = 0; a < 3; a++) p[a] = q[a] + dir * t * n[a];
        const int64_t c = cell(p);
        if (c < 0) return h.d = (float)t, h.pap = (float)pap, h.kind = H_OUT, h;
        double best = 1e9;
        int32_t be = -1;
        for (int32_t e = FIRST[c]; e >= 0; e = E[e].next) {
            const ent *x = &E[e];
            const double co = n[0] * x->n[0] + n[1] * x->n[1] + n[2] * x->n[2];
            const int own = fabsf(x->k - (float)k) < .01f;
            if (fabs(co) < .3) { if (!own && be < 0) best = t, be = e; continue; }
            double s = 0;
            for (int a = 0; a < 3; a++) s += (x->q[a] - p[a]) * x->n[a];
            const double at = t + s / (dir * co);
            if (fabs(at - t) > .9) continue;
            if (own && (co > 0 ? at < 4 : at < 1.5)) continue;   /* the sheet it comes from, or another piece's copy of it */
            if (at < best) best = at, be = e;
        }
        if (be >= 0) {
            const ent *x = &E[be];
            const double co = n[0] * x->n[0] + n[1] * x->n[1] + n[2] * x->n[2];
            h.d = (float)fmax(best, .5), h.e = be, h.pap = (float)pap, h.low = low;
            h.kind = fabs(x->k - k - dir) < .01 && co > .3 ? H_NEXT : fabs(x->k - k) < .01 && co < -.3 ? H_FOLD : H_BAD;
            return h;
        }
        pap += .5 * (CM[c] > thr);
        if (CM[c] < low) low = CM[c];
    }
    return h.d = (float)far_, h.pap = (float)pap, h;
}
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static double pct(float *v, int64_t n, double p) { if (!n) return 0; qsort(v, (size_t)n, 4, cmpf); return v[(int64_t)(p * (double)(n - 1))]; }
static float *W_, *PH, *NV, *TR, *BAD_, *TI, *TO;
static void lay(const double p[3], double w, double ph, const double n[3], double tr, int touch)   /* touch 1: the next sheet inwards does, 2: outwards */
{
    const int64_t c = cell(p);
    if (c < 0) return;
    W_[c] += (float)w, PH[c] += (float)(w * ph), TR[c] += (float)(w * tr);
    for (int a = 0; a < 3; a++) NV[3 * c + a] += (float)(w * n[a]);
    if (touch == 1) TI[c] += (float)w; else if (touch == 2) TO[c] += (float)w;
}
/* every sample of every surface: f(q, n, k, trust) in cells */
static void samples(const surf *s, void (*f)(const double q[3], const double n[3], double k, double tr))
{
    for (int64_t y = 0; y + 1 < s->h; y++) for (int64_t x = 0; x + 1 < s->w; x++) {
        int64_t c[4];
        if (!quad(s, y, x, c)) continue;
        double lo[3] = {1e9, 1e9, 1e9}, hi[3] = {-1e9, -1e9, -1e9};
        for (int i = 0; i < 4; i++) for (int a = 0; a < 3; a++) lo[a] = fmin(lo[a], s->v[5 * c[i] + a]), hi[a] = fmax(hi[a], s->v[5 * c[i] + a]);
        if (hi[0] < 0 || hi[1] < 0 || hi[2] < 0 || lo[0] > (double)N || lo[1] > (double)N || lo[2] > (double)N) continue;
        const int nu = (int)ceil(fmax(dist(s->v + 5 * c[0], s->v + 5 * c[1]), dist(s->v + 5 * c[2], s->v + 5 * c[3])) / 2) + 1, nv = (int)ceil(fmax(dist(s->v + 5 * c[0], s->v + 5 * c[2]), dist(s->v + 5 * c[1], s->v + 5 * c[3])) / 2) + 1;
        for (int j = 0; j < nv; j++) for (int i = 0; i < nu; i++) {
            const double u = (i + .5) / nu, v = (j + .5) / nv, w[4] = {(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
            double q[3], n[3], l = 0, tr = 1;
            for (int a = 0; a < 3; a++) { q[a] = n[a] = 0; for (int m = 0; m < 4; m++) q[a] += w[m] * s->v[5 * c[m] + a], n[a] += w[m] * s->n[3 * c[m] + a]; q[a] = (q[a] - (CE - 1) / 2.) / CE, l += n[a] * n[a]; }
            if (l < .25) continue;
            for (int a = 0; a < 3; a++) n[a] /= sqrt(l);
            for (int m = 0; m < 4; m++) tr = fmin(tr, s->v[5 * c[m] + 4]);
            f(q, n, s->v[5 * c[0] + 3], tr);
        }
    }
}
static void enter(const double q[3], const double n[3], double k, double tr)
{
    const int64_t c = cell(q);
    if (c < 0) return;
    for (int32_t e = FIRST[c]; e >= 0; e = E[e].next) {
        double d = 0;
        for (int a = 0; a < 3; a++) d += (E[e].q[a] - q[a]) * n[a];
        if (fabsf(E[e].k - (float)k) < .01f && fabs(d) < .5) return;
    }
    if (NE == CE_ && !(E = realloc(E, sizeof *E * (size_t)(CE_ = CE_ ? 2 * CE_ : 1 << 20)))) die("out of memory", nullptr);
    E[NE] = (ent){{(float)q[0], (float)q[1], (float)q[2]}, {(float)n[0], (float)n[1], (float)n[2]}, (float)k, (float)tr, FIRST[c]}, FIRST[c] = (int32_t)NE++;
}
static hit *HT; static int64_t NH, CH, IH;
static double FARC, THR, AIR, PAPG, DMED, PMED;
static void trace(const double q[3], const double n[3], double k, double)
{
    for (int dir = -1; dir < 2; dir += 2) {
        if (NH == CH && !(HT = realloc(HT, sizeof *HT * (size_t)(CH = CH ? 2 * CH : 1 << 22)))) die("out of memory", nullptr);
        HT[NH++] = cell(q) < 0 ? (hit){0, 0, 0, -1, H_OUT} : ray(q, n, k, dir, FARC, THR);
    }
}
static int64_t CNT[8], WHY[4];   /* WHY: of the rays that contradict: 0 a turn left out at a distance for it, 1 the same turn again, 2 two turns at one's distance, 3 anything else */
static void splat(const double q[3], const double n[3], double k, double tr)
{
    for (int dir = -1; dir < 2; dir += 2) {
        const hit *h = &HT[IH++];
        if (cell(q) < 0) continue;
        int kind = h->kind;
        if (kind == H_NEXT && h->pap > 1.65 * PMED && h->d > 1.5 * DMED) kind = H_BAD, CNT[5]++;
        if (h->kind == H_BAD && h->e >= 0) { const double dk = dir * (E[h->e].k - k); WHY[fabs(dk) < .01 ? 1 : fabs(dk - 2) < .01 ? (h->d > 1.5 * DMED ? 0 : 2) : 3]++; }
        CNT[kind]++;
        const int touch = h->low > AIR + .65 * (PAPG - AIR);
        for (double t = kind == H_BAD ? 0 : .25; ; t += .5) {
            double p[3], w = 1, ph = k, nn[3] = {n[0], n[1], n[2]}, tt = tr;
            for (int a = 0; a < 3; a++) p[a] = q[a] + dir * t * n[a];
            int tc = 0;
            if (kind == H_BAD) { if (t > h->d) break; const int64_t c = cell(p); if (c >= 0) BAD_[c]++; continue; }
            if (kind == H_NEXT || kind == H_FOLD) {
                if (t > h->d) break;
                const ent *x = &E[h->e];
                const double f = t / h->d, s = kind == H_NEXT ? 1 : -1;
                ph = k + dir * (kind == H_NEXT ? f : .5 - fabs(f - .5)), tt = fmin(tr, x->tr);
                if (kind == H_NEXT) for (int a = 0; a < 3; a++) nn[a] = (1 - f) * n[a] + f * x->n[a];
                else if (f > .5) for (int a = 0; a < 3; a++) nn[a] = x->n[a];   /* past the middle the other side's own way outwards */
                if (touch) tc = (s > 0 ? (f < .5) == (dir > 0) : dir > 0) ? 2 : 1;
            } else {
                if (t > .4 * DMED || (kind == H_OUT && t > h->d)) break;
                w = .02, ph = k + dir * t / DMED;
            }
            lay(p, w, ph, nn, tt, tc);
        }
    }
}
static double opt(int c, char **v, const char *k, double d) { for (int i = 4; i + 1 < c; i += 2) if (!strcmp(v[i], k)) return atof(v[i + 1]); return d; }
int main(int argc, char **argv)
{
    if (argc < 6) return fprintf(stderr, "usage: meshbox SURF CT OUTDIR --n N [--um 2.4] [--from Z,Y,X,AZ,AY,AX,ST] [--off 0] [--snap 0] [--wide 8] [--thick 44] [--far 420] [--text LINES] [--measure 1] [--threads 4]\n"), 2;
    static const char *const known[] = {"--n", "--um", "--from", "--snap", "--off", "--thick", "--far", "--text", "--measure", "--threads", "--wide", "--clear"};
    const char *from = nullptr, *text = "";
    for (int i = 4; i < argc; i += 2) {
        size_t k = 0;
        while (k < sizeof known / sizeof *known && strcmp(argv[i], known[k])) k++;
        if (k == sizeof known / sizeof *known || i + 1 >= argc) die("option", argv[i]);
        if (!strcmp(argv[i], "--from")) from = argv[i + 1]; else if (!strcmp(argv[i], "--text")) text = argv[i + 1];
    }
    CE = 4, N = (int64_t)opt(argc, argv, "--n", 0), C = N / CE, C3 = C * C * C;
    const double um = opt(argc, argv, "--um", 2.4), reach = opt(argc, argv, "--snap", 0), off = opt(argc, argv, "--off", 0), thick = opt(argc, argv, "--thick", 44);
    const int measure = (int)opt(argc, argv, "--measure", 0), wide = (int)opt(argc, argv, "--wide", 8), th = (int)opt(argc, argv, "--threads", 4);
    if (N < 64 || N % CE || reach < 0 || reach > 50 || (reach > 0 && (reach < fabs(off) + 2 || reach + thick / 2 > PR))) die("--n: a multiple of 4; --snap: over --off, and with half of --thick not over 60", nullptr);
    FARC = opt(argc, argv, "--far", 420) / um / CE;
    const double t0 = now();
    /* the scan */
    CT_ = xm((size_t)(N * N * N));
    FILE *f = fopen(argv[2], "rb");
    if (!f) die("cannot read", argv[2]);
    if (from) {
        long long n[3]; double at[3], st;
        if (sscanf(from, "%lld,%lld,%lld,%lf,%lf,%lf,%lf", n, n + 1, n + 2, at, at + 1, at + 2, &st) != 7) die("--from", from);
        const int64_t n0[3] = {n[0], n[1], n[2]}, p[3] = {N, N, N};
        uint8_t *v = xm((size_t)(n0[0] * n0[1] * n0[2]));
        if (fread(v, 1, (size_t)(n0[0] * n0[1] * n0[2]), f) != (size_t)(n0[0] * n0[1] * n0[2])) die("short:", argv[2]);
        enlarged(v, n0, CT_, p, at, st, 4, th), free(v);
    } else if (fread(CT_, 1, (size_t)(N * N * N), f) != (size_t)(N * N * N)) die("short:", argv[2]);
    fclose(f);
    CM = xm(4 * (size_t)C3);
    int64_t H_[256] = {0}, all = 0;
    for (int64_t z = 0, i = 0; z < C; z++) for (int64_t y = 0; y < C; y++) for (int64_t x = 0; x < C; x++, i++) {
        int sum = 0;
        for (int a = 0; a < CE; a++) for (int b = 0; b < CE; b++) for (int c = 0; c < CE; c++) sum += CT_[((z * CE + a) * N + y * CE + b) * N + x * CE + c];
        CM[i] = (float)sum / (float)(CE * CE * CE);
        if (CM[i] >= 1) H_[(int)CM[i]]++, all++;
    }
    {   /* air and papyrus: Otsu's cut of the cells' greys, then the mean grey on both sides */
        double best = -1, tot = 0, w = 0, s = 0, a = 0, b = 0, na = 0, nb = 0;
        for (int i = 0; i < 256; i++) tot += (double)i * (double)H_[i];
        for (int i = 0; i < 255; i++) {
            w += (double)H_[i], s += (double)i * (double)H_[i];
            if (w < 1 || w > (double)all - 1) continue;
            const double d = s / w - (tot - s) / ((double)all - w), v = w * ((double)all - w) * d * d;
            if (v > best) best = v, THR = i + 1;
        }
        for (int i = 0; i < 256; i++) if (i < THR) a += (double)i * (double)H_[i], na += (double)H_[i]; else b += (double)i * (double)H_[i], nb += (double)H_[i];
        AIR = a / fmax(na, 1), PAPG = b / fmax(nb, 1);
    }
    /* the surfaces */
    char m[8];
    int64_t ns = 0, np = 0;
    f = fopen(argv[1], "rb");
    if (!f || fread(m, 1, 8, f) != 8 || memcmp(m, "surfs1\0", 8) || fread(&ns, 8, 1, f) != 1 || ns < 1 || ns > 1 << 20) die("no surfaces:", argv[1]);
    surf *S_ = xm(sizeof *S_ * (size_t)ns);
    float *len = nullptr;
    int64_t nl = 0;
    for (int64_t i = 0; i < ns; i++) {
        surf *s = &S_[i];
        if (fread(&s->h, 8, 1, f) != 1 || fread(&s->w, 8, 1, f) != 1 || fread(&s->sg, 8, 1, f) != 1 || s->h < 1 || s->w < 1 || s->h * s->w > 1 << 28) die("a surface's head:", argv[1]);
        const int64_t n = s->h * s->w;
        s->v = xm(20 * (size_t)n), s->n = xm(12 * (size_t)n), np += n;
        if (fread(s->v, 20, (size_t)n, f) != (size_t)n) die("short:", argv[1]);
        len = realloc(len, 4 * (size_t)(nl + n));
        for (int64_t j = 0; j + 1 < n; j++) if ((j + 1) % s->w && ok(s, j) && ok(s, j + 1)) len[nl++] = (float)dist(s->v + 5 * j, s->v + 5 * (j + 1));
    }
    fclose(f);
    LONG = 3 * fmax(pct(len, nl, .5), 4), free(len);
    SH = xm(4 * (size_t)np);
    for (int64_t i = 0; i < ns; i++) {
        normals(&S_[i]);
        if (reach > 0 || measure) snap(&S_[i], reach > 0 ? reach : 25, off, thick, fmax(PAPG - AIR, 5), wide, reach > 0);
        if (reach <= 0 && off != 0) for (int64_t j = 0; j < S_[i].h * S_[i].w; j++) for (int a = 0; a < 3; a++) S_[i].v[5 * j + a] += (float)(off * S_[i].n[3 * j + a]);
        if (reach > 0) normals(&S_[i]);
    }
    if (measure) {   /* the grey across the surfaces as they came, every 5th voxel, inwards to outwards */
        printf("grey across, -%d .. %d:", PR, PR);
        for (int t = 0; t < PN; t += 5) printf(" %.0f", MEANP[t] / fmax(MEANW[t], 1));
        printf("\n");
    }
    const double s50 = pct(SH, NSH, .5), s10 = pct(SH, NSH, .1), s90 = pct(SH, NSH, .9);
    /* the rays */
    FIRST = xm(4 * (size_t)C3), memset(FIRST, 255, 4 * (size_t)C3);
    for (int64_t i = 0; i < ns; i++) samples(&S_[i], enter);
    if (!NE) return printf("%s: no surface in the box\n", argv[3]), 3;
    for (int64_t i = 0; i < ns; i++) samples(&S_[i], trace);
    float *d = xm(4 * (size_t)NH), *pp = xm(4 * (size_t)NH);
    int64_t nd = 0;
    for (int64_t i = 0; i < NH; i++) if (HT[i].kind == H_NEXT) d[nd] = HT[i].d, pp[nd++] = HT[i].pap;
    if (nd < 1000) return printf("%s: only %lld ways from a sheet to the next\n", argv[3], (long long)nd), 3;
    DMED = pct(d, nd, .5), PMED = pct(pp, nd, .5);
    const double d10 = pct(d, nd, .1), d90 = pct(d, nd, .9);
    free(d), free(pp);
    W_ = calloc((size_t)C3, 4), PH = calloc((size_t)C3, 4), NV = calloc((size_t)C3, 12), TR = calloc((size_t)C3, 4), BAD_ = calloc((size_t)C3, 4), TI = calloc((size_t)C3, 4), TO = calloc((size_t)C3, 4);
    if (!W_ || !PH || !NV || !TR || !BAD_ || !TI || !TO) die("out of memory", nullptr);
    for (int64_t i = 0; i < ns; i++) samples(&S_[i], splat);
    /* the cells */
    uint8_t *mk = xm((size_t)C3), *see = xm((size_t)C3);
    int8_t *nv = xm(3 * (size_t)C3);
    int64_t papn = 0, papk = 0, tch = 0, known_ = 0, cut_ = 0;
    const double clear_ = opt(argc, argv, "--clear", 0);
    uint8_t *off_ = calloc((size_t)C3, 1);
    if (!off_) die("out of memory", nullptr);
    const int64_t st[3] = {C * C, C, 1};
    for (int64_t i = 0; i < C3; i++) { const int good = W_[i] > 0 && BAD_[i] <= .5f * W_[i]; PH[i] = good ? PH[i] / W_[i] : NAN; if (good) TR[i] /= W_[i]; }
    for (int pass = 0; pass < 2; pass++) {   /* a cell no ray went through, among cells that agree */
        float *g = xm(4 * (size_t)C3);
        memcpy(g, PH, 4 * (size_t)C3);
        for (int64_t z = 1; z + 1 < C; z++) for (int64_t y = 1; y + 1 < C; y++) for (int64_t x = 1; x + 1 < C; x++) {
            const int64_t i = (z * C + y) * C + x;
            if (!isn(PH[i]) || BAD_[i] > 0) continue;
            double s = 0, lo = 1e9, hi = -1e9, t = 1, nn[3] = {0};
            int n = 0;
            for (int a = 0; a < 6; a++) {
                const int64_t j = i + (a & 1 ? st[a >> 1] : -st[a >> 1]);
                if (isn(PH[j])) continue;
                n++, s += PH[j], lo = fmin(lo, PH[j]), hi = fmax(hi, PH[j]), t = fmin(t, TR[j]);
                for (int b = 0; b < 3; b++) nn[b] += NV[3 * j + b] / fmax(W_[j], 1e-6);
            }
            if (n < 4 || hi - lo > .4) continue;
            g[i] = (float)(s / n), TR[i] = (float)t, W_[i] = 1;
            for (int b = 0; b < 3; b++) NV[3 * i + b] = (float)(nn[b] / n);
        }
        memcpy(PH, g, 4 * (size_t)C3), free(g);
    }
    for (int64_t z = 0, i = 0; z < C; z++) for (int64_t y = 0; y < C; y++) for (int64_t x = 0; x < C; x++, i++) {   /* two cells side by side over .45 of a turn apart: rays that do not agree, or sheets closer than two cells */
        see[i] = isn(PH[i]) ? 0 : (uint8_t)lrint(255 * fmin(fmax(TR[i], 0), 1));
        const int64_t c[3] = {z, y, x};
        for (int a = 0; a < 3 && see[i]; a++) if (c[a] + 1 < C && !isn(PH[i + st[a]]) && fabsf(PH[i] - PH[i + st[a]]) > .45f) see[i] = 0;
    }
    if (clear_ > 0) for (int64_t i = 0; i < C3; i++) {   /* the figures printed are of all; what is handed on is only what lies clearly on a sheet */
        if (see[i] && CM[i] > THR) known_++;
        if (see[i] && fabsf(PH[i] - rintf(PH[i])) > clear_) { cut_ += CM[i] > THR, off_[i] = 1; }
    }
    double turns[2] = {1e9, -1e9};
    for (int64_t i = 0; i < C3; i++) {
        const int p = CM[i] > THR;
        const double l = sqrt((double)NV[3 * i] * NV[3 * i] + (double)NV[3 * i + 1] * NV[3 * i + 1] + (double)NV[3 * i + 2] * NV[3 * i + 2]);
        if (!see[i]) PH[i] = NAN;
        for (int a = 0; a < 3; a++) nv[3 * i + a] = see[i] && l > 1e-6 ? (int8_t)lrint(127 * NV[3 * i + a] / l) : 0;
        const int in = see[i] && TI[i] > .5f * W_[i], ou = see[i] && TO[i] > .5f * W_[i];
        mk[i] = (uint8_t)(p * M_PAP | (p && in ? M_IN : 0) | (p && ou ? M_OUT : 0)), papn += p, papk += p && see[i], tch += p && see[i] && (in || ou);
        if (see[i]) turns[0] = fmin(turns[0], PH[i]), turns[1] = fmax(turns[1], PH[i]);
    }
    if (clear_ > 0) { for (int64_t i = 0; i < C3; i++) if (off_[i]) see[i] = 0, PH[i] = NAN, nv[3 * i] = nv[3 * i + 1] = nv[3 * i + 2] = 0, mk[i] &= (uint8_t)~(M_IN | M_OUT); }
    mkdir(argv[3], 0755), wr(argv[3], "ct.u8", CT_, (size_t)(N * N * N)), wr(argv[3], "ph.f32", PH, 4 * (size_t)C3), wr(argv[3], "T.f32", PH, 4 * (size_t)C3), wr(argv[3], "n.i8", nv, 3 * (size_t)C3), wr(argv[3], "m.u8", mk, (size_t)C3), wr(argv[3], "see.u8", see, (size_t)C3);
    char o[8192];
    snprintf(o, sizeof o, "um %g\norg 0 0 0\nn %lld %lld %lld\ncell 4\n%s%s", um, (long long)N, (long long)N, (long long)N, text, *text && text[strlen(text) - 1] != '\n' ? "\n" : "");
    wr(argv[3], "box.txt", o, strlen(o));
    double rays = 0;
    for (int i = 0; i < 5; i++) rays += (double)CNT[i];
    printf("%s known %.3f of the papyrus, turns %.1f, touching %.2f | from sheet to sheet %.0f um (%.0f - %.0f) | rays next %.3f fold %.3f open %.3f contradict %.3f of these left out %.4f | surfaces off the middle %.1f um (%.1f - %.1f), clear at %.2f | grey air %.0f cut %.0f papyrus %.0f | %.1f s\n", argv[3], (double)papk / fmax((double)papn, 1),
        turns[1] - turns[0], (double)tch / fmax((double)papk, 1), DMED * CE * um, d10 * CE * um, d90 * CE * um, (double)CNT[H_NEXT] / rays, (double)CNT[H_FOLD] / rays, (double)(CNT[H_OPEN] + CNT[H_OUT]) / rays, (double)CNT[H_BAD] / rays, (double)CNT[5] / rays, s50 * um, s10 * um, s90 * um, CLEAR / fmax(ALLP, 1), AIR, THR, PAPG, now() - t0);
    if (clear_ > 0) printf("clearly on a sheet: %.3f of the papyrus with a turn\n", 1 - (double)cut_ / fmax((double)known_, 1));
    printf("why they contradict: a turn left out %.4f, the same turn again %.4f, two turns at one's distance %.4f, else %.4f\n", (double)WHY[0] / rays, (double)WHY[1] / rays, (double)WHY[2] / rays, (double)WHY[3] / rays);
    return 0;
}
