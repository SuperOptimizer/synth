/* mkscr KIND OUT.scr [key=value ..]: plain test scrolls, whose turn is known everywhere. Built by tests/render.sh
   KIND spiral: r = r0 + pitch T, about the origin (y, x), z from 0 to high
        warp: the same bent by shears that keep areas (amp, mm) and pressed on one side (press); thickness follows
        fold: one flat sheet (T 5) folded twice, leg above leg at `pitch`, z shaped; hand -1: verso down
   marks=1: also holes, fused faces, parted layers, a flake, crushed places and a crack, at known turns */
#include <math.h>
#include "scroll.h"
static double arg(int c, char **v, const char *k, double d) { const size_t n = strlen(k); for (int i = 3; i < c; i++) if (!strncmp(v[i], k, n) && v[i][n] == '=') return atof(v[i] + n + 1); return d; }
#define A(k, d) arg(argc, argv, k, d)
int main(int argc, char **argv)
{
    if (argc < 3) return 2;
    const char *kind = argv[1];
    const double step = A("step", .3), pitch = A("pitch", .21), r0 = A("r0", 1), turns = A("turns", 12), high = A("high", 6), thick = A("thick", .18), hand = A("hand", 1), amp = A("amp", .8), tau = 6.283185307179586;
    scr s = {.h = {.step = step, .hand = hand, .thick = thick, .seed = (uint64_t)A("seed", 7), .nv = (int64_t)(high / step + 1.5)}};
    snprintf(s.h.name, sizeof s.h.name, "test-%s", kind);
    if (!strcmp(kind, "fold")) {   /* y up through the sheets, x along; radius of the bend pitch / 2 */
        const double leg = A("leg", 6), R = pitch / 2, bend = tau / 2 * R, len = 3 * leg + 2 * bend;
        s.h.nu = (int64_t)(len / step + 1.5);
        if (scr_alloc(&s)) return 1;
        for (int64_t i = 0; i < s.h.nu; i++) for (int64_t j = 0; j < s.h.nv; j++) {
            double u = i * step, y, x;
            const int64_t k = i * s.h.nv + j;
            if (u < leg) x = u, y = 0;
            else if ((u -= leg) < bend) x = leg + R * sin(u / R), y = R - R * cos(u / R);
            else if ((u -= bend) < leg) x = leg - u, y = 2 * R;
            else if ((u -= leg) < bend) x = -R * sin(u / R), y = 3 * R - R * cos(u / R);
            else u -= bend, x = u, y = 4 * R;
            s.x[3 * k] = (float)(j * step), s.x[3 * k + 1] = (float)y, s.x[3 * k + 2] = (float)x, s.t[k] = (float)thick, s.T[k] = (float)(5 + i * step * 1e-3);
        }
        for (int64_t j = 0; j < s.h.nv; j++) s.T[(s.h.nu - 1) * s.h.nv + j] = 8;   /* so that turn 5 is not the last, whose hollows are the outside */
        s.h.hand = A("hand", -1);
    } else {
        double len = 0;
        const int N = 20000 * (int)ceil(turns);
        for (int k = 0; k < N; k++) { const double T = turns * (k + .5) / N, r = r0 + pitch * T; len += turns / N * sqrt(pitch * pitch + tau * tau * r * r); }
        s.h.nu = (int64_t)(len / step) + 1;
        if (scr_alloc(&s)) return 1;
        double u = 0, T = 0;
        for (int64_t i = 0; i < s.h.nu; i++) {
            while (u < i * step) { const double r = r0 + pitch * T, d = sqrt(pitch * pitch + tau * tau * r * r), h = i * step - u < 1e-3 ? i * step - u : 1e-3; T += h / d, u += h; if (i * step - u < 1e-12) break; }
            const double r = r0 + pitch * T;
            for (int64_t j = 0; j < s.h.nv; j++) {
                const int64_t k = i * s.h.nv + j;
                double z = j * step, y = hand * r * sin(tau * T), x = r * cos(tau * T), t = thick;
                if (!strcmp(kind, "warp")) {
                    const double p = A("press", .4);
                    for (int e = 0; e < 3; e++) {
                        const double f = .9 + .55 * e, a = amp / (1 + e);
                        x += a * sin(y * f + e * 2 + .25 * z), y += .8 * a * sin(x * f * 1.1 + 1 + e - .2 * z);
                    }
                    const double w = .5 + .5 * sin(.5 * x + .35 * y + .3 * z);
                    t = thick * (1 - p * w);
                    z += .25 * y;
                }
                s.x[3 * k] = (float)z, s.x[3 * k + 1] = (float)y, s.x[3 * k + 2] = (float)x, s.t[k] = (float)t, s.T[k] = (float)T;
            }
        }
    }
    if (A("marks", 0)) for (int64_t i = 0; i < s.h.nu; i++) for (int64_t j = 0; j < s.h.nv; j++) {   /* places with marks, by turn; z 1.8 - 2.7 */
        const int64_t k = i * s.h.nv + j;
        const double T = s.T[k], z = j * step;
        if (z < 1.79 || z > 2.71) continue;
        if (T >= 5 && T < 5.15) s.q[k] |= SQ_MISSING;
        if (T >= 5.3 && T < 5.5) s.q[k] |= SQ_FUSED_OUT;
        if (T >= 6.3 && T < 6.5) s.q[k] |= SQ_FUSED_IN;
        if (T >= 5.65 && T < 5.85) s.ply[k] = .04f, s.t[k] -= .04f;
        if (T >= 7 && T < 7.15) s.q[k] |= SQ_FLAKE;
        if (T >= 7.3 && T < 7.5) s.q[k] |= SQ_CRUSHED;
        if (fabs(z - 2.1) < .1 && T >= 7.6 && T < 7.9) s.q[k] |= SQ_CUT_V;
    }
    if (scr_save(argv[2], &s)) return 1;
    printf("%s: %lld x %lld points\n", argv[2], (long long)s.h.nu, (long long)s.h.nv);
    scr_free(&s);
    return 0;
}
