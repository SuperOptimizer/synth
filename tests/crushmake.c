/* crushmake KIND OUT.scr [key=value ..]: plain shapes for the tests of crush and cross
   spiral: turns r0 pitch high thick step | stack: sheets n nv gap thick step (one grid, the quads between sheets missing) | random: nu nv range seed (small whole numbers: many exact touches)
   spike=D: afterwards the point in the middle is moved D mm outwards (spiral) or up (stack) */
#include "scroll.h"
#include <math.h>
static int ac; static char **av;
static double arg(const char *k, double d) { const size_t n = strlen(k); for (int i = 3; i < ac; i++) if (!strncmp(av[i], k, n) && av[i][n] == '=') return atof(av[i] + n + 1); return d; }
int main(int argc, char **argv)
{
    ac = argc, av = argv;
    if (argc < 3) return 2;
    scr s = {.h = {.seed = 1, .hand = 1, .step = arg("step", .3), .thick = arg("thick", .2)}};
    const double h = s.h.step;
    int64_t mid = 0;
    if (!strcmp(argv[1], "spiral")) {
        const double turns = arg("turns", 10), r0 = arg("r0", 2), p = arg("pitch", .22), b = p / (2 * M_PI), high = arg("high", 20), len = 2 * M_PI * turns * (r0 + p * turns / 2);
        s.h.nu = (int64_t)(len / h) + 1, s.h.nv = (int64_t)(high / h) + 1;
        if (scr_alloc(&s)) return 1;
        double th = 0;
        for (int64_t i = 0; i < s.h.nu; i++) {
            if (i) for (int k = 0; k < 16; k++) { const double m = th + h / 32 / hypot(r0 + b * th, b); th += h / 16 / hypot(r0 + b * m, b); }
            for (int64_t j = 0; j < s.h.nv; j++) {
                float *x = s.x + 3 * (i * s.h.nv + j);
                x[0] = (float)((double)j * h), x[1] = (float)((r0 + b * th) * sin(th)), x[2] = (float)((r0 + b * th) * cos(th)), s.T[i * s.h.nv + j] = (float)(th / (2 * M_PI));
            }
        }
        mid = s.h.nu / 2 * s.h.nv + s.h.nv / 2;
        const double sp = arg("spike", 0), r = hypot(s.x[3 * mid + 1], s.x[3 * mid + 2]);
        for (int d = 1; d < 3; d++) s.x[3 * mid + d] *= (float)(1 + sp / r);
    } else if (!strcmp(argv[1], "stack")) {
        const int64_t m = (int64_t)arg("sheets", 2), n = (int64_t)arg("n", 40);
        const double gap = arg("gap", .3);
        s.h.nu = m * n, s.h.nv = (int64_t)arg("nv", 40);
        if (scr_alloc(&s)) return 1;
        for (int64_t i = 0; i < s.h.nu; i++) for (int64_t j = 0; j < s.h.nv; j++) {
            float *x = s.x + 3 * (i * s.h.nv + j);
            const int64_t k = i / n;
            x[0] = (float)((double)k * gap), x[1] = (float)((double)(i % n) * h + (k & 1) * arg("shift", .13)), x[2] = (float)((double)j * h + (k & 1) * arg("shift", .13) * .7);
            s.T[i * s.h.nv + j] = (float)k;
            if (i % n == n - 1) s.q[i * s.h.nv + j] = SQ_MISSING;
        }
        mid = n / 2 * s.h.nv + s.h.nv / 2;
        s.x[3 * mid] += (float)arg("spike", 0);
    } else if (!strcmp(argv[1], "random")) {
        s.h.nu = (int64_t)arg("nu", 7), s.h.nv = (int64_t)arg("nv", 6);
        if (scr_alloc(&s)) return 1;
        uint64_t r = (uint64_t)arg("seed", 1) * 0x9E3779B97F4A7C15ull + 1;
        const int m = (int)arg("range", 5);
        for (int64_t i = 0; i < 3 * scr_n(&s); i++) { r ^= r << 13, r ^= r >> 7, r ^= r << 17; s.x[i] = (float)((r >> 20) % (uint64_t)m) * (arg("odd", 0) != 0 ? .1f : 1.f); }
    } else return 2;
    for (int64_t i = 0; i < scr_n(&s); i++) s.t[i] = (float)s.h.thick;
    return scr_save(argv[2], &s);
}
