/* fray.h: the fine shape of the papyrus, finer than the points of a .scr can carry; with the vectors and the noise it is made of. Nothing of it is stored: a function of the scroll's seed, the style's dials (fray, bend, bend_mm, crumble) and the place.

   1. Leaves. A sheet is NLEAF thin leaves one on the other, three in each layer. The air that is the sheet's own (its pores, and its share of the gaps beside it: in, out, which share() deals out so that no two sheets own the
      same) is spread over the NLEAF + 1 slots before, between and behind them. A slot is never less than nothing: so leaves part, wander over the gap, lie against the next sheet and come back, and never pass each other.
      Slots, tears and thin places are long along the fibres and narrow across them: along u in the recto layer, along v in the verso one. The bond of the two layers gives way first.
   2. Bends. The whole scroll is put through a smooth map of space, shears one after the other: each moves every point along one direction e by f(x), and |df/de| < 1, so that no two points of a line along e change places.
      A map that is one to one cannot make sheets cross. Neighbours bend much alike, and come nearer to each other and part.
   The renderer looks at it from behind: for every sample the place it came from (unbend), then which leaf is there (leaf_in). */
#pragma once
#include <math.h>
#define HD static __host__ __device__ __forceinline__

/* ---- vectors and noise ---- */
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

enum { NLEAF = 6, NBEND = 6 };

/* ---- bends ---- */
typedef struct { float on, crumble, cell; unsigned seed; float tall; } bends;   /* tall: cells so many times as long along the scroll (z); 0 or 1: as long as round it */
typedef struct { float f, g[3]; } fg;   /* a value and its slope along three directions */
HD fg value3(const float p[3], unsigned s)   /* smooth noise, -1 .. 1, one cell a unit; its slope is never over 3.75 a unit */
{
    float w[3], d[3], k[3], c[8];
    int i[3];
    for (int a = 0; a < 3; a++) { k[a] = floorf(p[a]), i[a] = (int)k[a]; const float x = p[a] - k[a]; w[a] = x * x * x * (x * (x * 6 - 15) + 10), d[a] = 30 * x * x * (x * (x - 2) + 1); }
    for (int e = 0; e < 8; e++) c[e] = 2 * unit(hash3(i[0] + (e >> 2), i[1] + (e >> 1 & 1), i[2] + (e & 1), s)) - 1;
    const float a0 = c[0] + (c[1] - c[0]) * w[2], a1 = c[2] + (c[3] - c[2]) * w[2], a2 = c[4] + (c[5] - c[4]) * w[2], a3 = c[6] + (c[7] - c[6]) * w[2], b0 = a0 + (a1 - a0) * w[1], b1 = a2 + (a3 - a2) * w[1];
    fg r;
    r.f = b0 + (b1 - b0) * w[0], r.g[0] = (b1 - b0) * d[0], r.g[1] = ((a1 - a0) * (1 - w[0]) + (a3 - a2) * w[0]) * d[1];
    r.g[2] = (((c[1] - c[0]) * (1 - w[1]) + (c[3] - c[2]) * w[1]) * (1 - w[0]) + ((c[5] - c[4]) * (1 - w[1]) + (c[7] - c[6]) * w[1]) * w[0]) * d[2];
    return r;
}
/* two sets of three directions, askew to the axes and to each other; cells are STRETCH times as long along the shear's own direction, so that it tilts sheets much more than it presses them */
#define STRETCH 2.f
#define PRESS .72f   /* the most a shear may press: slope along itself */
HD void frame(int k, f3 e[3])   /* e[0]: the direction of shear k */
{
    const f3 A[2][3] = {{F3(.36f, .48f, -.8f), F3(-.8f, .6f, 0), F3(.48f, .64f, .6f)}, {F3(2 / 3.f, -1 / 3.f, 2 / 3.f), F3(2 / 3.f, 2 / 3.f, -1 / 3.f), F3(-1 / 3.f, 2 / 3.f, 2 / 3.f)}};
    for (int j = 0; j < 3; j++) e[j] = A[k / 3 & 1][(k + j) % 3];
}
HD float bend_cell(const bends *B, int k) { return k < 3 ? B->cell : B->cell * .42f; }
HD float bend_most(const bends *B, int k) { return PRESS * STRETCH * bend_cell(B, k) / 3.75f; }   /* mm: the furthest it moves anything */
HD fg shear(const bends *B, int k, const f3 e[3], f3 p)   /* f and its slopes along e[0..2], 1/mm */
{
    const float tall = maxf(B->tall, 1), less = 1 - 1 / tall, top = 1 / (1 + 1.35f * less);   /* top: a long cell is tilted against the shear, so the slopes along e[1] and e[2] add to the one along e[0], by |e[0].z| (|e[1].z| + |e[2].z|) STRETCH less = 1.35 less at most: the strongest places give way */
    p.z /= tall;
    const float c = 1 / bend_cell(B, k), q[3] = {dot(p, e[0]) * c / STRETCH, dot(p, e[1]) * c, dot(p, e[2]) * c}, z[3] = {q[0] * (STRETCH / 9) + 7.3f, q[1] / 9 + 1.7f, q[2] / 9 + 4.1f}, big = c / 9;
    const fg v = value3(q, B->seed + 401 + 13u * (unsigned)k), m = value3(z, B->seed + 499 + (unsigned)(k / 3));   /* m: where it bends much and where little */
    const float da0 = B->on * (.5f + B->crumble), lo = .1f * B->on;
    float a = .55f * B->on + da0 * m.f, da = da0;
    if (a > top) a = top, da = 0;
    if (a < lo) a = lo, da = 0;
    const float A = bend_most(B, k);
    fg r;
    r.f = A * a * v.f;
    r.g[0] = A * (a * v.g[0] * c / STRETCH + v.f * da * m.g[0] * big), r.g[1] = A * (a * v.g[1] * c + v.f * da * m.g[1] * big), r.g[2] = A * (a * v.g[2] * c + v.f * da * m.g[2] * big);
    const float dz = less * (e[0].z * r.g[0] + e[1].z * r.g[1] + e[2].z * r.g[2]);
    r.g[0] -= e[0].z * dz, r.g[1] -= e[1].z * dz, r.g[2] -= e[2].z * dz;   /* the slope along z is that much less */
    return r;   /* |g[0]| <= PRESS (1 + 2 da / 9) < 1 while da0 <= 1.8 (on <= 1.2, crumble <= 1) */
}
HD float bend_reach(const bends *B) { float s = 0; if (B->on > 0) for (int k = 0; k < NBEND; k++) s += bend_most(B, k) * minf(B->on * (1.05f + B->crumble), 1); return s; }   /* mm: no point moves further */
HD f3 bend(const bends *B, f3 p)   /* where the point of the crushed scroll goes */
{
    if (B->on > 0) for (int k = 0; k < NBEND; k++) { f3 e[3]; frame(k, e); p = mad(p, e[0], shear(B, k, e, p).f); }
    return p;
}
HD f3 bend_with(const bends *B, f3 p, f3 *v, int n)   /* bend, and n small steps from there */
{
    for (int k = 0; k < NBEND; k++) {
        f3 e[3];
        frame(k, e);
        const fg s = shear(B, k, e, p);
        const f3 g = mad(mad(mul(e[0], s.g[0]), e[1], s.g[1]), e[2], s.g[2]);
        for (int i = 0; i < n; i++) v[i] = mad(v[i], e[0], dot(g, v[i]));
        p = mad(p, e[0], s.f);
    }
    return p;
}
HD f3 unbend(const bends *B, f3 p, f3 *n, float *squeeze)   /* where it came from. n (or NULL): a normal there, turned into the normal here; squeeze: how much closer sheets facing that way lie now */
{
    f3 g[NBEND], d[NBEND];
    float by[NBEND];
    if (!(B->on > 0)) return p;
    for (int k = NBEND - 1; k >= 0; k--) {
        f3 e[3];
        frame(k, e);
        float x = 0;   /* p - x e is the place: x = f(p - x e) */
        fg s = shear(B, k, e, p);
        for (int it = 0; it < 8; it++) {
            const float r = x - s.f;
            if (fabsf(r) < 2e-6f) break;
            x -= r / (1 + maxf(s.g[0], -.6f));
            s = shear(B, k, e, mad(p, e[0], -x));
        }
        p = mad(p, e[0], -x);
        g[k] = mad(mad(mul(e[0], s.g[0]), e[1], s.g[1]), e[2], s.g[2]), d[k] = e[0], by[k] = 1 / (1 + s.g[0]);
    }
    if (n) { for (int k = 0; k < NBEND; k++) *n = mad(*n, g[k], -dot(*n, d[k]) * by[k]); const float l = dot(*n, *n); if (squeeze) *squeeze = sqrtf(l); if (l > 1e-12f) *n = mul(*n, 1 / sqrtf(l)); }
    return p;
}

/* ---- leaves ---- */
enum { LF_ON, LF_BETWEEN, LF_IN, LF_OUT };   /* papyrus; the sheet's own air between its leaves; before its first leaf; behind its last */
typedef struct { int st, i; float w, S, lo, hi, away, part, litter; } leaf;   /* litter: 0, or how dense a bit is that lies loose in the air here; part: how much of the place is papyrus, 1 but in what bridges a gap; i: which leaf, or the next; away: air between it and the rest of its sheet, mm; w: depth in the papyrus alone, -.5 .. .5; S: mm of papyrus; lo, hi: where the first leaf begins and the last ends; mm from the middle surface */
typedef struct { float at[NLEAF], to[NLEAF], S, own[2], tight[2], litter, rolls, firm; int u, v, even; } stack;   /* leaf i lies from at[i] to to[i]; firm: firm_at's */
/* the air between two sheets is shared by the place alone: seen from the next sheet the gap's middle is the same one, and what is left is that one's. 0: none, 1: all */
HD float share(unsigned seed, f3 mid) { return clampf(.5f + 2.6f * (.6f * noise3(mid.z / 1.1f + 900, mid.y / .8f + 900, mid.x / .8f + 900, seed + 580) + .4f * noise3(mid.z / .4f + 900, mid.y / .3f + 900, mid.x / .3f + 900, seed + 581) - .5f), 0, 1); }
#define OWN_MOST .22f   /* mm */
#define THINNEST -.8f   /* a share may be less than nothing: where sheets lie closer than they are thick, and on the inside of a sharp fold, each is pressed thinner, by at most this much of its half thickness on either side */
HD float ruin_at(float crumble, unsigned seed, f3 p)   /* 0 .. 1: where the scroll is crumbled and pressed together */
{
    if (!(crumble > 0)) return 0;
    const float n = .6f * noise3(p.z / 7 + 300, p.y / 4 + 300, p.x / 4 + 300, seed + 590) + .4f * noise3(p.z / 2 + 300, p.y / 1.2f + 300, p.x / 1.2f + 300, seed + 591);
    return clampf((n - (.86f - .34f * minf(crumble, 1.5f))) * 7, 0, 1);
}
HD float dense_at(float dense, unsigned seed, f3 p)   /* 0 .. 1: how far the papyrus here has swollen into the air left to it, in masses of a millimetre or two, whatever the turn */
{
    return clampf(.5f + 3.2f * (.55f * noise3(p.z / 3 + 500, p.y / 1.6f + 500, p.x / 1.6f + 500, seed + 570) + .45f * noise3(p.z / .9f + 500, p.y / .6f + 500, p.x / .6f + 500, seed + 571) - .5f) + 1.2f * (dense - .5f), 0, 1);
}
HD float pressed_at(float press, int even, unsigned seed, f3 p)   /* 0 .. 1: where sheets are pressed on each other without air, in masses of some millimetres, whatever the turn. Nothing breaks there, unlike in ruin_at's */
{
    if (!(press > 0)) return 0;
    const float n = .6f * noise3(p.z / 9 + 700, p.y / 3.5f + 700, p.x / 3.5f + 700, seed + 594) + .4f * noise3(p.z / 3 + 700, p.y / 1.2f + 700, p.x / 1.2f + 700, seed + 595);
    return clampf((n - (.85f - .7f * minf(press, 1))) * (even ? 24 : 7) + .5f, 0, 1);   /* even: pressed or not, with a short edge between; half pressed, the line to the next sheet is always the wider one */
}
HD float firm_at(float faint, unsigned seed, f3 p)   /* 0 .. 1, `press_faint`: where in a pressed place all lines are hardly darker than papyrus, the ones between sheets and the ones inside, over a millimetre or three; `faint`: about the share of it */
{
    if (!(faint > 0)) return 0;
    const float n = .65f * noise3(p.z / 6 + 900, p.y / 2.6f + 900, p.x / 2.6f + 900, seed + 580) + .35f * noise3(p.z / 2 + 900, p.y / .9f + 900, p.x / .9f + 900, seed + 581);
    return clampf((n - (.85f - .7f * minf(faint, 1))) * 7 + .5f, 0, 1);
}
HD float mud_at(float muddle, unsigned seed, f3 p)   /* 0 .. 1, `muddle`: where no layers are to be seen in a pressed place, over some tenths of a millimetre; muddle: about the share of the places in which tools/measure.py (bare) finds none */
{
    if (!(muddle > 0)) return 0;
    const float n = .6f * noise3(p.z / .8f + 900, p.y / .42f + 900, p.x / .42f + 900, seed + 582) + .4f * noise3(p.z / .3f + 900, p.y / .17f + 900, p.x / .17f + 900, seed + 583);
    return clampf((n - (.80f - .6f * (.26f * minf(20 * muddle, 1) + 1.08f * minf(muddle, 1)))) * 8 + .5f, 0, 1);
}
HD float touch_at(float touch, unsigned seed, f3 mid)   /* 0 .. 1: where two sheets that lie near each other touch, over some tenths of a millimetre; mid: the middle of the gap, the same place seen from both */
{
    if (!(touch > 0)) return 0;
    const float n = .6f * noise3(mid.z / 1.8f + 800, mid.y / .8f + 800, mid.x / .8f + 800, seed + 597) + .4f * noise3(mid.z / .7f + 800, mid.y / .34f + 800, mid.x / .34f + 800, seed + 598);
    return clampf((n - (.80f - .30f * minf(touch, 1.5f))) * 9 + .5f, 0, 1);
}
HD float way_out(float press, int even, unsigned seed, f3 p, f3 du, f3 dv)   /* 0 .. 1: do the sheets come out of the pressed mass on both sides, within 1 mm along the sheet (du, dv: unit steps along it)? .5 mm away counts whole, 1 mm .6 */
{
    float best = 0;
    for (int k = 0; k < 4; k++) {
        const f3 d = k == 0 ? du : k == 1 ? dv : mul(k == 2 ? add(du, dv) : sub(du, dv), .7071f);
        for (int r = 1; r <= 2; r++) best = maxf(best, (r == 1 ? 1 : .6f) * (1 - maxf(pressed_at(press, even, seed, mad(p, d, .5f * r)), pressed_at(press, even, seed, mad(p, d, -.5f * r)))));
    }
    return best;
}
HD float shut_by(float tight, float own, float closes, int even) { return tight * clampf(even ? 8 * (1.1f - own / closes) + .5f : 2 - own / closes, 0, 1); }   /* a pressed sheet fills its share of the air on a side up to `closes`, mm, half of one of 1.5 times that */
HD float evenly(float shut) { return clampf(4 * shut, 0, 1); }   /* from a quarter pressed on the two lines are alike */
/* line: mm, how wide the line between two layers stays there at most, be it a sheet's own bond or the next sheet */
HD float line_at(float line, unsigned s, int u, int v)   /* here to be seen, there not at all, for any length; seldom it opens to a short lens three times as wide */
{
    const float n = .35f * wave2(u, 3000, v, 3000, s + 2) + .35f * wave2(u, 700, v, 700, s) + .3f * wave2(u, 220, v, 220, s + 1), lens = .6f * wave2(u, 420, v, 420, s + 3) + .4f * wave2(u, 170, v, 170, s + 4);
    return line * (clampf(2.6f * (n - .5f) + .42f, 0, 1) + clampf(6 * (lens - .64f), 0, 2));
}
/* `press_break`: the lines of a pressed place waver, stop and go on: over half of the way there is none. The one between two sheets is drawn from the middle of their gap, so both sides know of it, and the one inside a sheet from
   its own place: the same draw, so that neither is the darker one. In solid places of real scans the two are alike (docs/design.md) */
HD float broken_line(float n) { return clampf((n - .50f) * 8, 0, 1.6f); }
HD float seam_at(unsigned seed, f3 mid) { return broken_line(.45f * noise3(mid.z / .9f + 700, mid.y / .9f + 700, mid.x / .9f + 700, seed + 584) + .33f * noise3(mid.z / .3f + 700, mid.y / .3f + 700, mid.x / .3f + 700, seed + 585) + .22f * noise3(mid.z / .11f + 700, mid.y / .11f + 700, mid.x / .11f + 700, seed + 586)); }
HD float bond_at(unsigned s, int u, int v) { return broken_line(.45f * wave2(u, 900, v, 900, s) + .33f * wave2(u, 300, v, 300, s + 1) + .22f * wave2(u, 110, v, 110, s + 2)); }
#define SWOLLEN 1.5f   /* times as thick as the .scr says, at most */
HD stack stack_of(float fray, float lift, float full, unsigned seed, float t, float ply, float in, float out, float ruin, float tight, float tight2, float line, float bond, const float *seam, float closes, int even, int u, int v)   /* seam: 0, or how much of the line there is on either side (seam_at), and of the one inside; line: between two sheets, bond: the one inside a sheet, mm; even: both are drawn alike, one apiece and as wide as the same draw makes them, so that a pressed place does not say which is which; ply: air between the layers that the .scr has already */
{
    stack k;
    k.firm = 0;
    const unsigned s = seed + 600;
    const float h = .5f * (t + ply), F = minf(fray, 1.5f);
    const float shut[2] = {shut_by(tight, in, closes, even), shut_by(tight2, out, closes, even)};   /* each side for itself: narrow air closes, wide air stays */
    tight = maxf(shut[0], shut[1]);
    /* the papyrus itself: thick and thin places, pores */
    const float th = .5f * wave2(u, 1500, v, 1500, s) + .3f * wave2(u, 420, v, 420, s + 1) + .2f * wave2(u, 170, v, 170, s + 2);
    float S = minf(t * (1 + F * clampf(1.7f * (.5f - th), -.5f, .35f)), (2 * h + in + out) * .995f), p[NLEAF], g[NLEAF], sum = 0;
    g[0] = 0;
    for (int half = 0; half < 2; half++) {
        const int a = half ? v : u, b = half ? u : v;   /* along the fibres, across them */
        float z = 0;
        for (int i = 3 * half; i < 3 * half + 3; i++) p[i] = .25f + 1.5f * wave2(a, 2500, b, 330, s + 10 + i), z += p[i];
        for (int i = 3 * half; i < 3 * half + 3; i++) p[i] *= .5f / z;
        for (int i = 3 * half + 1; i < 3 * half + 3; i++) g[i] = clampf(9 * (.25f * wave2(a, 1200, b, 300, s + 20 + i) + .4f * wave2(a, 300, b, 130, s + 30 + i) + .35f * wave2(a, 120, b, 60, s + 40 + i) - .57f + .05f * ruin), 0, 1);
    }
    g[3] = clampf(9 * (.25f * wave2(u, 700, v, 700, s + 23) + .4f * wave2(u, 200, v, 200, s + 33) + .35f * wave2(u, 85, v, 85, s + 43) - .5f), 0, 2.2f);   /* the bond of the two layers */
    /* lens-shaped openings stay in a dense mass, closing over some .1 mm: faster, and they end in walls, slower, and sheets touch for too long */
    const float fill = full > 0 ? clampf(1.9f * full - 2.6f * (.35f * wave2(u, 560, v, 560, s + 60) + .4f * wave2(u, 230, v, 230, s + 61) + .25f * wave2(u, 120, v, 120, s + 62)) + .5f, 0, 1) : 0;
    S += minf(maxf(2 * h - S + in + out, 0) * fill, maxf(SWOLLEN * t - S, 0));
    const int brk = seam != 0;
    const float at_bond = brk ? .6f * bond * seam[2] * bond_at(s + 86, u, v) : .5f * line_at(bond, s + 80, u, v), at_next = even ? .5f * line_at(line, s + 84, u, v) : 0;
    const float e0 = even ? evenly(shut[0]) : 0;
    if (e0 > 0) S -= tight * clampf(S + at_bond + at_next - 2 * h - in - out, 0, .4f * S);   /* room for the two */
    const float air = maxf(2 * h - S + in + out, 0), base = air > 1e-6f ? (.5f * (2 * h - S) + in) / air : .5f;
    /* how wide the slots open, mm: short openings stay narrow, else leaves would climb steeper than they are apart and fold over each other */
    for (int i = 1; i < NLEAF; i++) g[i] *= F * (1 - .95f * tight), sum += g[i];
    float o[NLEAF], all = 0;
    const float wide = .13f * F * clampf(6 * (.65f * wave2(u, 1000, v, 1000, s + 53) + .35f * wave2(u, 350, v, 350, s + 54) - .5f), 0, 1);   /* the layers' bond, open over long stretches */
    o[0] = 0;
    for (int i = 1; i < NLEAF; i++) o[i] = minf(g[i] * air / (1 + sum), i == 3 ? .035f : .024f), all += o[i];
    { const float more3 = minf(even ? (ply + wide) * (1 - e0) : tight > 0 ? (ply + wide) * (1 - tight) + at_bond * tight : ply + wide, .8f * maxf(air - all, 0)); o[3] += more3, all += more3; }
    /* pressed together: no seam is left at the faces */
    float more = maxf(air - all, 0) * ruin * (1 - clampf((in + out) * 40, 0, 1)), left = maxf(air - all - more, 0), from = base;
    if (tight > 0) {   /* pressed: it swells until a thin line is left on each side, no other than the one at its own bond */
        const float l0 = left * clampf(base, 0, 1), l1 = left - l0;
        if (even) {   /* its share of the air inwards opens its own bond, its share outwards is the line to the next sheet, which lies right at the border: the same draw for both, half pressed too */
            float a = at_bond * shut[0] + l0 * (1 - shut[0]), b = at_next * shut[1] + l1 * (1 - shut[1]);
            const float f = a + b > left ? left / (a + b) : 1;
            a *= f, b *= f, more += maxf(left - a - b, 0), o[3] += e0 * a, left = (1 - e0) * a + b, from = left > 1e-6f ? (1 - e0) * a / left : .5f;
        } else {
            const float m0 = shut[0] * maxf(l0 - .3f * (brk ? line * seam[0] : line_at(line, s + 82, u, v)), 0), m1 = shut[1] * maxf(l1 - .3f * (brk ? line * seam[1] : line_at(line, s + 84, u, v)), 0);
            more += m0 + m1, left = maxf(left - m0 - m1, 0), from = left > 1e-6f ? (l0 - m0) / left : .5f;
        }
    }
    const float shift = fray * (.3f * (wave2(u, 900, v, 900, s + 50) - .5f) + .1f * (wave2(u, 320, v, 320, s + 51) - .5f) + .045f * (wave2(u, 130, v, 130, s + 52) - .5f) + .018f * (wave2(u, 60, v, 60, s + 55) - .5f));
    S += more;
    k.tight[0] = shut[0], k.tight[1] = shut[1], k.S = S, k.own[0] = -h - in, k.own[1] = h + out, k.u = u, k.v = v, k.even = even, k.litter = k.rolls = 0;
    /* a strand of a layer, one leaf of it or two, lifts off over a millimetre or more and hangs in the sheet's own air: the first one inwards, the last one outwards */
    float rest = left;
    if (lift > 0) for (int half = 0; half < 2; half++) {
        const int a = half ? v : u, b = half ? u : v;
        const float up = clampf(4 * (.6f * wave2(a, 2600, b, 700, s + 70 + half) + .4f * wave2(a, 900, b, 340, s + 72 + half) - .62f + .16f * lift), 0, 1) * (1 - ruin) * (1 - e0), two = clampf(6 * (wave2(a, 3000, b, 900, s + 74 + half) - .5f) + .5f, 0, 1);
        const float x = minf(.16f, .45f * left) * up;
        o[half ? 5 : 1] += x * (1 - two), o[half ? 4 : 2] += x * two, rest -= x;
    }
    float at = k.own[0] + clampf(rest * from + shift * (1 - maxf(tight, e0)), .02f * rest * (1 - e0), .98f * rest);
    for (int i = 0; i < NLEAF; i++) { at += o[i]; k.at[i] = at, at += p[i] * S, k.to[i] = at; }
    return k;
}
HD float welded(unsigned seed, int u, int v) { return clampf(9 * (.57f - .35f * wave2(u, 900, v, 900, seed + 680) - .4f * wave2(u, 260, v, 260, seed + 681) - .25f * wave2(u, 90, v, 90, seed + 682)) + .5f, 0, 1); }   /* of a face that has fused: how far grown together here? Between such places a thin broken line stays */
/* loose strands and crumbs bridge the narrow places of every opening, within the sheet's own air: real gaps run clean for some 50 um only.
   They lie along the fibres of the layer they come from (a), so an opening runs out to a point and does not end in a wall */
HD float bridge_at(float fray, unsigned seed, int a, int b, float d) { return fray > 0 ? .5f * wave3(a, 150, b, 40, d / .045f, seed + 560) + .5f * wave3(a, 45, b, 20, d / .018f, seed + 561) : 0; }
HD float alike(const stack *k, int w) { return k->even ? evenly(k->tight[w]) : k->tight[w]; }   /* how far the line on this side looks like the one inside the sheet */
/* how much of the `wide` mm round a depth is papyrus: a sample has a size, and a line thinner than that is a fainter line, not a row of dots where it happens to meet the samples */
HD float covered(const stack *k, float d, float wide)
{
    float s = 0;
    for (int i = 0; i < NLEAF; i++) s += maxf(minf(d + .5f * wide, k->to[i]) - maxf(d - .5f * wide, k->at[i]), 0);
    if (k->even) s += evenly(k->tight[0]) * clampf(k->own[0] - d + .5f * wide, 0, wide) + evenly(k->tight[1]) * clampf(d + .5f * wide - k->own[1], 0, wide);   /* the next sheet begins right there */
    return s / wide;
}
HD float bridged(float bridge, float wide) { return clampf(9 * (bridge - .47f - 6 * wide) + .5f, 0, 1); }   /* how much of the place is filled */
/* what lies loose in the sheet's own air, on its faces: the sheet's inside, broken down to a sponge of cells and crumbs, in heaps, here none and there up to the next sheet; and torn strips of skin rolled up along their fibres and pressed flat.
   In the sheet's own frame, so nothing of it can lie in another sheet; but it is no part of the sheet any more */
#define HEAP .35f   /* mm: no higher */
HD float heap_at(const stack *k, unsigned seed, int w)   /* mm: how high the crumbs lie on this face */
{
    const float room = w ? k->own[1] - k->to[NLEAF - 1] : k->at[0] - k->own[0];
    if (!(k->litter > 0) || room < .008f) return 0;
    const unsigned s = seed + 1200 + 40u * (unsigned)w;
    const float on = clampf(7 * (.4f * wave2(k->u, 4200, k->v, 6000, s) + .35f * wave2(k->u, 1300, k->v, 2000, s + 1) + .25f * wave2(k->u, 420, k->v, 560, s + 2) - (.74f - .34f * minf(k->litter, 1.5f))), 0, 1);
    return on > 0 ? on * minf(room, HEAP) * clampf(1.6f * (.6f * wave2(k->u, 300, k->v, 360, s + 3) + .4f * wave2(k->u, 95, k->v, 110, s + 4)) + .2f, 0, 1) : 0;
}
HD float litter_at(const stack *k, unsigned seed, float d, float fine)   /* how dense, 0: air. fine: mm, the size of a sample */
{
    const int w = d > 0, a = w ? k->v : k->u, b = w ? k->u : k->v;
    const float out = w ? d - k->to[NLEAF - 1] : k->at[0] - d, room = w ? k->own[1] - k->to[NLEAF - 1] : k->at[0] - k->own[0], top = heap_at(k, seed, w);
    const unsigned s = seed + 1200 + 40u * (unsigned)w;
    float r = 0;
    if (out < 0 || out > room) return 0;
    if (out < top) {
        const float e = out / top * clampf(6 * (1 - top / room), 0, 1), c = .34f * wave3(a, 80, b, 60, out / .045f, s + 7) + .36f * wave3(a, 32, b, 26, out / .022f, s + 5) + .30f * wave3(a, 14, b, 12, out / .010f, s + 6);
        r = clampf(9 * (c - .46f - .12f * e * e) + .5f, 0, 1) * (.3f + 1.1f * wave3(a, 45, b, 30, out / .025f, s + 8) * wave2(a, 210, b, 160, s + 9) + .4f * wave3(a, 13, b, 11, out / .009f, s + 10));
    }
    if (k->rolls > 0 && room > .02f) {
        const float P = 300, L = 2600, x0 = out * 1000, R = room * 1000;
        int bk;
        const float f0 = cell_of(b + (int)(FX * 160 * wave1(a, 9000, s + 20)), P, &bk);
        for (int n = -1; n <= 1; n++) {
            const unsigned c = hash3(bk + n, 21 + w, 3, s + 21);
            int seg;
            const float at = cell_of(a + (int)(FX * L * unit(c)), L, &seg) * L;
            const unsigned e = hash3(bk + n, seg, 8, c);
            const float e1 = unit(mix(e + 1)), e2 = unit(mix(e + 2)), end = minf(at, L * (.25f + .7f * e1) - at);
            if (unit(e) > .7f * k->rolls || end <= 0) continue;
            const float A = (28 + 120 * e2 * e2) * minf(1, sqrtf(end / 140)), B = minf(A * (.35f + .5f * unit(mix(e + 3))), .48f * R);
            if (B < 7) continue;
            const float up = unit(mix(e + 4)), x = (f0 - n - .5f - .4f * (unit(mix(e + 5)) - .5f)) * P / A, z = (x0 - B - (R - 2 * B) * up * up) / B, q = sqrtf(x * x + z * z);
            if (q > 1.3f) continue;
            const float turns = clampf(B / 13, .8f, 6), ph = q * turns + (e & 1 ? 1.f : -1.f) * atan2f(z, x) * .15915494f, off = fabsf(ph - floorf(ph + .5f)) / turns, g = q > 1e-3f ? q / sqrtf(x * x / (A * A) + z * z / (B * B)) : B;   /* um for a step of 1 in q */
            r = maxf(r, clampf((4.5f + 2 * unit(mix(e + 6)) - off * g) / maxf(1000 * fine, 2) + .5f, 0, 1) * clampf((1.02f - q) * g / 4, 0, 1) * (.55f + .5f * unit(mix(e + 7))));
        }
    }
    return r;
}
HD void loose_in(const stack *k, unsigned seed, float d, float least, leaf *r)   /* for the picture (least under .5) it is papyrus, for the labels it stays air */
{
    if (!(k->litter > 0 || k->rolls > 0) || d < k->own[0] || d > k->own[1]) return;
    r->litter = litter_at(k, seed, d, .0024f);
    if (least < .5f && r->litter > least) r->st = LF_ON;
}
HD leaf leaf_in(const stack *k, float fray, unsigned seed, float ruin, float d, float least)   /* least: a bridge is papyrus from this part on */
{
    leaf r;
    const float bridge = bridge_at(fray, seed, d < k->to[2] ? k->u : k->v, d < k->to[2] ? k->v : k->u, d);
    r.S = k->S, r.lo = k->at[0], r.hi = k->to[NLEAF - 1], r.away = 0, r.i = 0, r.part = 1, r.litter = 0;
    if (d < r.lo) { r.part = d > r.lo - .05f && d >= k->own[0] ? bridged(bridge, r.lo - k->own[0]) : 0, r.st = r.part > least ? LF_ON : LF_IN, r.w = -.5f; if (r.st != LF_ON) loose_in(k, seed, d, least, &r); return r; }
    if (d > r.hi) { r.part = d < r.hi + .05f && d <= k->own[1] ? bridged(bridge, k->own[1] - r.hi) : 0, r.st = r.part > least ? LF_ON : LF_OUT, r.w = .5f, r.i = NLEAF - 1; if (r.st != LF_ON) loose_in(k, seed, d, least, &r); return r; }
    float z = 0;
    int i = 0;
    while (i < NLEAF - 1 && d > k->to[i]) z += k->to[i] - k->at[i], i++;
    r.i = i;
    if (i < 3) for (int j = i; j < 3; j++) r.away = maxf(r.away, k->at[j + 1] - k->to[j]); else for (int j = i; j > 2; j--) r.away = maxf(r.away, k->at[j] - k->to[j - 1]);
    r.st = d < k->at[i] ? LF_BETWEEN : LF_ON, r.w = clampf((z + maxf(d - k->at[i], 0)) / k->S - .5f, -.5f, .5f);
    /* the faces and the layers' bond part in slits along the fibres, long, thin and seldom, of every size: so sheets that touch do so in stretches. The size of a slit is itself a slow noise */
    float pit = 0;
    if (fray > 0 && r.st == LF_ON && i % 3 != 1) {
        const int a = i < 3 ? k->u : k->v, b = i < 3 ? k->v : k->u;
        const unsigned s = seed + 580 + 10u * (unsigned)i;
        const float big = wave2(a, 2600, b, 500, s), n = big > .5f ? .6f * wave2(a, 1500, b, 190, s + 1) + .4f * wave2(a, 420, b, 80, s + 2) : .6f * wave2(a, 480, b, 80, s + 3) + .4f * wave2(a, 150, b, 34, s + 4);
        pit = clampf((.34f + .12f * fabsf(big - .5f) - n) * .11f, 0, .014f) * minf(fray, 1.5f) * (1 - .7f * ruin) * (i % 5 ? .6f : 1);
        const float c = clampf(5 * (wave2(k->u, 700, k->v, 700, s + 5) - .45f), 0, 1);
        if (c > 0) pit = maxf(pit, c * clampf((.45f - .6f * wave2(a, 75, b, 50, s + 6) - .4f * wave2(a, 30, b, 24, s + 7)) * .1f, 0, .009f) * minf(fray, 1.5f) * (1 - .7f * ruin));
    }
    pit *= 1 - maxf(k->tight[0], k->tight[1]);   /* pressed flat */
    if (r.st == LF_ON && ((i % 3 == 0 && d - k->at[i] < pit) || (i % 3 == 2 && k->to[i] - d < pit))) { r.st = LF_BETWEEN; return r; }
    if (r.st == LF_BETWEEN) { r.part = i ? bridged(bridge, k->at[i] - k->to[i - 1]) : 0; if (r.part > least) r.st = LF_ON; return r; }
    /* a leaf with air on both sides tears along its fibres into strands, and pieces of them are gone */
    const float a0 = i ? k->at[i] - k->to[i - 1] : k->at[0] - k->own[0], a1 = i < NLEAF - 1 ? k->at[i + 1] - k->to[i] : k->own[1] - k->to[i], loose = clampf((minf(a0, a1) - .003f) * 100, 0, 1) * (1 - maxf(k->tight[0], k->tight[1]));
    if (loose > 0) {
        const int a = i < 3 ? k->u : k->v, b = i < 3 ? k->v : k->u;
        const float f = .6f * wave2(a, 2000, b, 260, seed + 660 + i) + .4f * wave2(a, 450, b, 80, seed + 670 + i);
        /* how much of the leaf is left: it thins to a ragged tip, somewhere in its depth, and does not end in a wall */
        const float deep = (d - k->at[i]) / maxf(k->to[i] - k->at[i], 1e-4f), tip = .2f + .6f * wave2(a, 300, b, 60, seed + 690 + i);
        const float left = (.76f - f - .1f * ruin - .14f * minf(fray, 1.5f) * loose + .07f * (wave3(a, 70, b, 14, deep * 2, seed + 700 + i) - .5f)) * 5 + .2f;
        if (k->to[i] - k->at[i] < .011f || left < 1 && (deep < tip * (1 - left) || deep > 1 - (1 - tip) * (1 - left))) r.st = LF_BETWEEN;
    }
    return r;
}
