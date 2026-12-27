/* fray_check.cu: the promises of src/fray.h, on the CPU: a bend goes back exactly and never turns space over; leaves keep their order, stay in the sheet's own air and lose no papyrus; the two sheets beside a gap never own more than it */
#include <cuda_runtime.h>
#include <stdio.h>
#include "../src/fray.h"
static unsigned st = 7;
static float rnd(void) { st = mix(st + 0x9e3779b9u); return unit(st); }
int main(void)
{
    int bad = 0;
    double worst = 0, most = 0, sum = 0, tilt = 0, least = 1e9, slopes = 0;
    for (int c = 0; c < 12; c++) {   /* the last six with cells longer along the scroll */
        const bends B = {.on = c % 3 == 0 ? 1.2f : .8f, .crumble = c & 1 ? 1.f : .4f, .cell = c % 6 > 3 ? .3f : .6f, .seed = 100u + (unsigned)c, .tall = c < 6 ? 0 : c & 1 ? 1.3f : c == 10 ? 4 : 2};
        for (int k = 0; k < 20000; k++) {
            const f3 p = F3(200 * rnd(), 60 * rnd() - 30, 60 * rnd() - 30);
            f3 n = F3(0, 0, 1);
            float sq;
            const f3 o = unbend(&B, p, &n, &sq), r = sub(bend(&B, o), p), m = sub(p, o);
            worst = fmax(worst, sqrt(dot(r, r))), most = fmax(most, sqrt(dot(m, m)) - bend_reach(&B)), sum += sqrt(dot(m, m)) / 240000, tilt += acos(fmin(1, fabs(n.x))) * 57.3 / 240000;
            /* volume: positive */
            const float e = 2e-3f;
            const f3 q = bend(&B, o), a = sub(bend(&B, mad(o, F3(1, 0, 0), e)), q), b = sub(bend(&B, mad(o, F3(0, 1, 0), e)), q), d = sub(bend(&B, mad(o, F3(0, 0, 1), e)), q);
            const double v = -dot(a, cross(b, d)) / (e * e * e);
            least = fmin(least, fabs(v)), bad += !(v > 0);
            slopes = fmax(slopes, sq);
        }
    }
    printf("bends: back within %.2e mm, %.3f mm beyond the promised reach, moved by %.3f mm, tilted by %.1f degrees on average, least volume %.4f, most squeeze %.2f, turned over %d\n", worst, most, sum, tilt, least, slopes, bad);
    int fail = worst > 1e-3 || most > 1e-4 || bad;
    int order = 0, out = 0, lost = 0, parts = 0, hist[4] = {0};
    double thick = 0, away = 0;
    for (int k = 0; k < 200000; k++) {
        const float t = .06f + .1f * rnd(), ply = rnd() < .2f ? .05f * rnd() : 0, in = rnd() < .2f ? -.4f * t * rnd() : maxf(.25f * rnd() - .05f, 0), ou = rnd() < .2f ? -.4f * t * rnd() : maxf(.25f * rnd() - .05f, 0), ruin = rnd() < .3f ? rnd() : 0, fray = 1.5f * rnd();
        const int u = (int)(2e8 * rnd()), v = (int)(2e8 * rnd());
        const float sm[3] = {1.6f * rnd(), 1.6f * rnd(), rnd()};
        const stack s = stack_of(fray, 1.5f * rnd(), rnd(), 5, t, ply, in, ou, ruin, rnd(), rnd(), .03f * rnd(), .05f * rnd(), k & 4 ? sm : 0, k & 2 ? .12f : .015f, k & 1, u, v);
        float z = 0;
        const float h = .5f * (t + ply), eps = 2e-6f;
        for (int i = 0; i < NLEAF; i++) { order += s.to[i] < s.at[i] - eps || (i && s.at[i] < s.to[i - 1] - eps), z += s.to[i] - s.at[i]; }
        out += s.at[0] < -h - in - eps || s.to[NLEAF - 1] > h + ou + eps, lost += fabsf(z - s.S) > 1e-5f, thick += s.S / t / 200000;
        float all = 0;   /* samples side by side miss no papyrus and count none twice */
        const float wide = .0024f + .008f * rnd();
        for (float d = s.at[0] - .5f * wide; d < s.to[NLEAF - 1] + wide; d += wide) all += wide * covered(&s, d, wide);
        if (!s.even) lost += fabsf(all - s.S) > 2e-4f;   /* (else what lies beyond its own air counts as the next sheet's) */
        parts += !(covered(&s, s.own[1] - .3f * wide, wide) >= 0 && covered(&s, s.own[1] - .3f * wide, wide) <= 1.001f);
        const leaf f = leaf_in(&s, fray, 5, ruin, (rnd() - .5f) * 2 * h, .5f);
        parts += !(f.part >= 0 && f.part <= 1) || (f.st == LF_ON && !(f.part > .5f));
        hist[f.st]++, away += f.away > .01f;
    }
    printf("leaves: out of order %d, out of their own air %d, not adding up %d; papyrus left %.2f of the sheet; inside the sheet: papyrus %.3f, air between %.3f, before %.3f, behind %.3f; away from their sheet %.3f\n", order, out, lost, thick, hist[0] / 2e5, hist[1] / 2e5, hist[2] / 2e5, hist[3] / 2e5, away / 2e5);
    if (parts) printf("a place is papyrus in part, but not between 0 and 1, or is taken for papyrus below a half: %d\n", parts);
    fail |= order || out || lost || parts;
    printf(fail ? "fray: FAILED\n" : "fray: ok\n");
    return fail;
}
