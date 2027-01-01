/* sheetbank BANK N SEED: a stand-in bank for tests/sheet.sh, N windows of 256 x 256 by 32 layers made by formula (no real CT): a wavy sheet with fibres, and strokes that are a little brighter under its written face, with their map.
   sheetbank - RAW N: RAW holds N pieces as `sheet make` writes them: their mean grey in papyrus, on the strokes they were asked for and off them */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#include "../third_party/volcomp/volcomp.h"   /* nwc's */
enum { P = 256, NL = 32, CH = 5, SQ = 128 };
static _Noreturn void die(const char *m) { fprintf(stderr, "sheetbank: %s\n", m); exit(1); }
static uint32_t lot(uint64_t *s) { *s = *s * 6364136223846793005u + 1442695040888963407u; return (uint32_t)(*s >> 33); }
int main(int argc, char **argv)
{
    if (argc < 4) die("see the head of this file");
    if (!strcmp(argv[1], "-")) {
        FILE *f = fopen(argv[2], "rb");
        uint8_t *v = malloc(P * P * NL), *m = malloc(P * P * CH);
        if (!f || !v || !m) die("cannot open");
        for (int i = 0; i < atoi(argv[3]); i++) {
            double a[2] = {}, n[2] = {}, all = 0, k = 0;
            if (fread(v, 1, P * P * NL, f) != P * P * NL || fread(m, 1, P * P * CH, f) != P * P * CH) die("too short");
            for (int q = 0; q < P * P; q++) for (int z = 9; z < 17; z++) { const int g = v[q * NL + z]; if (g) { const int in = m[q] > 200; a[in] += g, n[in]++, all += g, k++; } }
            printf("%d mean %.2f on %.2f off %.2f\n", i, all / k, a[1] / fmax(n[1], 1), a[0] / fmax(n[0], 1));
        }
        return fgetc(f) != EOF ? 1 : 0;
    }
    const int N = atoi(argv[2]), ns = P * P / SQ / SQ;
    uint64_t s = (uint64_t)atoll(argv[3]) * 2654435761u + 1;
    char p[600];
    FILE *f[3];
    for (int i = 0; i < 3; i++) { snprintf(p, sizeof p, "%s.%s", argv[1], (const char *[]){"idx", "vc", "mz"}[i]); if (!(f[i] = fopen(p, "wb"))) die("cannot write"); }
    int64_t h[6] = {0x3230443254414c46, P, P, N, N * ns / 4, N * ns}, *av = calloc((size_t)N + 1, 8), *am = calloc((size_t)(N * ns) + 1, 8);
    uint8_t *c = malloc(128 * 128 * 128), *e = malloc(VOLCOMP_ENCODE_BOUND), q[CH * SQ * SQ], *z = malloc(ZSTD_compressBound(sizeof q));
    if (!av || !am || !c || !e || !z) die("no memory");
    for (int i = 0; i < N; i++) {
        const double a = lot(&s) % 628 / 100., b = lot(&s) % 628 / 100.; const int r0 = 20 + (int)(lot(&s) % 30);
        for (int k = 0; k < ns; k++) for (int y = 0; y < SQ; y++) for (int x = 0; x < SQ; x++) {
            const int Y = k / 2 * SQ + y, X = k % 2 * SQ + x, ink = (Y + r0) % 64 < 9 && X % 90 > 12;
            const double face = 16 + 1.5 * sin(Y / 70. + a) * cos(X / 90. + b);
            for (int l = 0; l < NL; l++) {
                const double d = face - l, in = fmin(fmax(d + .5, 0), 1) * fmin(fmax(14.5 - d, 0), 1);
                const double g = 40 + in * (75 + 14 * sin(d < 7 ? X / 3. + a : Y / 3. + b) + (ink && d < 4 ? 25 : 0)) + lot(&s) % 9;
                c[(y * 128 + x) * 128 + k * NL + l] = l < 3 || l > 28 ? 0 : (uint8_t)g;
            }
            for (int j = 0; j < CH; j++) q[(j * SQ + y) * SQ + x] = j == 3 ? 2 : j == 4 ? 0 : ink ? 240 : 3;
            if (y == SQ - 1 && x == SQ - 1) { const size_t n = ZSTD_compress(z, ZSTD_compressBound(sizeof q), q, sizeof q, 3); if (fwrite(z, 1, n, f[2]) != n) die("cannot write"); am[i * ns + k + 1] = am[i * ns + k] + (int64_t)n; }
        }
        size_t n;
        if (volcomp_encode(c, 1, e, VOLCOMP_ENCODE_BOUND, &n) || fwrite(e, 1, n, f[1]) != n) die("cannot write");
        av[i + 1] = av[i] + (int64_t)n;
    }
    if (fwrite(h, 8, 6, f[0]) != 6 || fwrite(av, 8, (size_t)N + 1, f[0]) != (size_t)N + 1 || fwrite(am, 8, (size_t)(N * ns) + 1, f[0]) != (size_t)(N * ns) + 1) die("cannot write");
    for (int i = 0; i < 3; i++) if (fclose(f[i])) die("cannot write");
    return 0;
}
