/* boxes IN.scr DIR --n COUNT --um U --side VOXELS [--high VOXELS] --seed N: where to render: COUNT boxes with papyrus in them, a line each as `render --list` takes them: DIR/NNN Z,Y,X NZ,NY,NX (mm, voxels).
   A box is laid round a point drawn anywhere on the sheet, the point anywhere in the box's inner half: so crushed and loose places, core and outside come as often as there is papyrus in them. */
#include "scroll.h"
#include <math.h>

static uint64_t rs;
static double rnd(void) { uint64_t z = rs += 0x9E3779B97F4A7C15u; z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u, z = (z ^ z >> 27) * 0x94D049BB133111EBu, z ^= z >> 31; return (double)(z >> 11) * 0x1p-53; }
int main(int argc, char **argv)
{
    int n = 0, side = 256, high = 0;
    double um = 0;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--n")) n = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--um")) um = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--side")) side = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--high")) high = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--seed")) rs = strtoull(argv[i + 1], nullptr, 10) * 0x2545F4914F6CDD1Du;
        else return fprintf(stderr, "boxes: no option %s\n", argv[i]), 2;
    }
    if (argc < 3 || n < 1 || !(um > 0) || side < 2 || side % 2 || high % 2) return fprintf(stderr, "usage: boxes IN.scr DIR --n COUNT --um U --side VOXELS [--high VOXELS] --seed N\n"), 2;
    scr s;
    if (scr_load(argv[1], &s)) return fprintf(stderr, "boxes: cannot read %s\n", argv[1]), 1;
    const int k[3] = {high ? high : side, side, side};
    for (int i = 0, bad = 0; i < n;) {
        const int64_t p = (int64_t)(rnd() * (double)scr_n(&s));
        if (s.q[p] & (SQ_MISSING | SQ_FLAKE)) { if (++bad > 10000000) return fprintf(stderr, "boxes: no papyrus\n"), 1; continue; }
        double o[3];
        for (int d = 0; d < 3; d++) o[d] = s.x[3 * p + d] - (.25 + .5 * rnd()) * k[d] * um * 1e-3;
        printf("%s/%03d %.4f,%.4f,%.4f %d,%d,%d\n", argv[2], i++, o[0], o[1], o[2], k[0], k[1], k[2]);
    }
    return 0;
}
