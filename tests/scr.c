/* scr: a .scr file comes back as it was written */
#include "scroll.h"
int main(int argc, char **argv)
{
    if (argc != 2) return 2;
    scr s = {.h = {.nu = 5, .nv = 4, .step = .3, .hand = 1, .thick = .2}}, r;
    if (scr_alloc(&s)) return 1;
    s.x[7] = 3, s.q[19] = SQ_FLAKE;
    if (scr_save(argv[1], &s) || scr_load(argv[1], &r)) return 1;
    const int ok = r.x[7] == 3 && r.h.hi[1] == 3 && r.q[19] == SQ_FLAKE && r.h.nv == 4;
    printf("scr: %s\n", ok ? "ok" : "FAILED");
    return !ok;
}
