/* ctbox: a box of a zarr as raw u8:  ctbox ZARR z y x d h w OUT.raw   (nt_arr's codecs, volcomp included; from SuperOptimizer/max, MIT). tools/realbox.py calls it */
#include <stdio.h>
#include <stdlib.h>
#include "nt_data.h"
int main(int c, char **v)
{
    if (c != 9) return fprintf(stderr, "usage: ctbox ZARR z y x d h w OUT.raw\n"), 2;
    nt_arr *a = nt_arr_open(v[1]);
    int64_t b[6];
    for (int i = 0; i < 6; i++) b[i] = atoll(v[2 + i]);
    const size_t n = (size_t)(b[3] * b[4] * b[5]);
    uint8_t *u = malloc(n);
    FILE *f = nullptr;
    if (!a || nt_arr_read(a, b, NT_D_U8, u)) return fprintf(stderr, "ctbox: %s\n", nt_data_error()), 1;
    if (!(f = fopen(v[8], "wb")) || fwrite(u, 1, n, f) != n || fclose(f)) return fprintf(stderr, "ctbox: cannot write %s\n", v[8]), 1;
}
