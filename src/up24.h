/* The 2.4 um grid on the card, for the ink net and the winding nets; depends on nt.h alone.
   A crop comes as the scan has it (8 to 9.4 um: U24_N voxels a side, u8, 0 = empty); up24 brings it to 1024^3 at 2.4 um with one
   [out, U24_N] weight matrix an axis, inputs of the step that up24_axis fills for the crop: one graph for every voxel size and shift. */
#ifndef MAX_UP24_H
#define MAX_UP24_H
#include <math.h>
#include <string.h>
#include "nt.h"

enum { U24_N = 304, U24_P = 1024 };
/* row i: the weights of scan voxels 0 .. n - 1 for output voxel i at scan position at + step * i; taps 1 nearest, 2 linear, 4 cubic
   (Catmull-Rom), 6 and more Lanczos of taps / 2 lobes. Past the ends the last voxel stands */
static void up24_axis(float *w, int p, int n, double at, double step, int taps)
{
    memset(w, 0, sizeof *w * (size_t)p * (size_t)n);
    for (int i = 0; i < p; i++) {
        const double x = at + step * i;
        const int k0 = (int)floor(taps == 1 ? x + .5 : x) - (taps - 1) / 2, A = taps / 2;
        double v[16], s = 0;
        for (int k = 0; k < taps; k++) {
            const double d = fabs(x - (k0 + k));
            v[k] = taps == 1 ? 1 : taps == 2 ? 1 - d : taps == 4 ? (d < 1 ? (1.5 * d - 2.5) * d * d + 1 : d < 2 ? ((-.5 * d + 2.5) * d - 4) * d + 2 : 0)
                 : d < 1e-9 ? 1 : d < A ? A * sin(M_PI * d) * sin(M_PI * d / A) / (M_PI * M_PI * d * d) : 0;
            s += v[k];
        }
        for (int k = 0; k < taps; k++) {
            const int j = k0 + k < 0 ? 0 : k0 + k >= n ? n - 1 : k0 + k;
            w[(size_t)i * (size_t)n + (size_t)j] += (float)(v[k] / s);
        }
    }
}
/* x [n][n][n] f32, w z, y, x of [p][n] -> [p][p][p] */
static nt up24_apply(nt x, const nt w[3])
{
    const int64_t n = nt_dim(x, 0), p = nt_dim(w[0], 0);
    nt h = nt_matmul(nt_reshape(x, 2, (int64_t[]){n * n, n}), nt_transpose(w[2], 0, 1));                /* [n n][p] */
    h = nt_matmul(w[1], nt_reshape(h, 3, (int64_t[]){n, n, p}));                                        /* [n][p][p] */
    return nt_reshape(nt_matmul(w[0], nt_reshape(h, 2, (int64_t[]){n, p * p})), 3, (int64_t[]){p, p, p});
}
#endif
