/* oldsyn: boxes (docs/interfaces.md) cut from a scroll of the old generator, max's tools/synscroll (MIT, same owner), so that the cube net can train on the old scrolls and on the new by the same loader.

     oldsyn SCROLL OUT [--n 256] [--count 16] [--seed 1] [--um 9.6] [--org Z,Y,X (voxels: that one box)] [--box NZ,NY,NX (its size, else n^3)] [--labels all|net (without uv and w)]
        OUT-000, OUT-001, ..: boxes with papyrus in them and without the winding's axis, drawn at random; with --org: OUT itself.

   The old scroll's `W` is our `ph`: whole on a sheet's middle, constant along the sheet, one step where the row through the middle runs left from it. T = ph + angle / 2 pi about the middle.
   Its labels lie on every even voxel, ours in the middle of a 2^3 cell: a quarter of a label cell further on, read between them. It says nothing of contrast: see is 255, and 0 where it gives no label. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static _Noreturn void die(const char *m, const char *a) { fprintf(stderr, "oldsyn: %s %s\n", m, a ? a : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory", nullptr); return p; }
static uint64_t rn(uint64_t *s) { uint64_t z = *s += 0x9e3779b97f4a7c15ull; z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static double ru(uint64_t *s) { return (double)(rn(s) >> 11) * 0x1p-53; }

static const char *DIR_;
static int64_t NZ, N;   /* the scroll: NZ x N x N */
/* e cells of k bytes from o, of a file of [.. ny nx] */
static void rd(const char *nm, int k, const int64_t n[3], const int64_t o[3], const int64_t e[3], void *dst)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", DIR_, nm);
    FILE *f = fopen(p, "rb");
    if (!f) die("no", p);
    uint8_t *row = xm((size_t)(e[1] * n[2] * k)), *d = dst;
    for (int64_t z = 0; z < e[0]; z++) {
        if (fseeko(f, ((o[0] + z) * n[1] + o[1]) * n[2] * k, SEEK_SET) || fread(row, (size_t)(n[2] * k), (size_t)e[1], f) != (size_t)e[1]) die("short:", p);
        for (int64_t y = 0; y < e[1]; y++) memcpy(d + (z * e[1] + y) * e[2] * k, row + (y * n[2] + o[2]) * k, (size_t)(e[2] * k));
    }
    fclose(f), free(row);
}
static void wr(const char *dir, const char *nm, const void *p, size_t n)
{
    char q[1200];
    snprintf(q, sizeof q, "%s/%s", dir, nm);
    FILE *f = fopen(q, "wb");
    if (!f || fwrite(p, 1, n, f) != n || fclose(f)) die("cannot write", q);
}
/* the share of a box that is papyrus, from a few planes */
static double share(const int64_t o[3], const int64_t n[3])
{
    const int64_t h[3] = {NZ / 2, N / 2, N / 2}, e[3] = {1, n[1] / 2, n[2] / 2};
    uint8_t *m = xm((size_t)(e[1] * e[2]));
    int64_t c = 0, t = 0;
    for (int k = 0; k < 4; k++) {
        rd("flags.u8", 1, h, (int64_t[]){(o[0] + n[0] * (2 * k + 1) / 8) / 2, o[1] / 2, o[2] / 2}, e, m);
        for (int64_t i = 0; i < e[1] * e[2]; i++) c += m[i] & 1, t++;
    }
    free(m);
    return (double)c / (double)t;
}
static void box(const char *out, const char *name, const int64_t o[3], const int64_t n[3], double um, uint64_t seed, int all)
{
    const int64_t H[3] = {n[0] / 2, n[1] / 2, n[2] / 2}, hs[3] = {NZ / 2, N / 2, N / 2}, lo[3] = {o[0] / 2, o[1] / 2, o[2] / 2};
    int64_t e[3];
    for (int a = 0; a < 3; a++) e[a] = lo[a] + H[a] < hs[a] ? H[a] + 1 : H[a];
    const size_t E = (size_t)(e[0] * e[1] * e[2]), M = (size_t)(H[0] * H[1] * H[2]), V = 8 * M;
    uint8_t *ct = xm(V), *fl = xm(E), *dm = xm(E), *m = xm(M), *see = xm(M);
    float *W = xm(4 * E), *ph = xm(4 * M), *T = xm(4 * M);
    int8_t *nv = xm(3 * M);
    rd("ct.u8", 1, (int64_t[]){NZ, N, N}, o, n, ct), rd("W.f32", 4, hs, lo, e, W), rd("flags.u8", 1, hs, lo, e, fl), rd("dmg.u8", 1, hs, lo, e, dm);
    /* the running phase between the even voxels; a label whose neighbours are a step away is taken as it is */
    const int64_t st[3] = {e[1] * e[2], e[2], 1};
    int64_t np = 0, bad = 0;
    for (int64_t z = 0; z < H[0]; z++) for (int64_t y = 0; y < H[1]; y++) for (int64_t x = 0; x < H[2]; x++) {
        const int64_t i = (z * H[1] + y) * H[2] + x, c[3] = {z, y, x}, j = z * st[0] + y * st[1] + x;
        const uint8_t f = fl[j], d = dm[j];
        const float w0 = W[j];
        float v = 0;
        int ok = isfinite(w0);
        for (int k = 0; k < 8 && ok; k++) {
            int64_t l = j;
            float g = 1;
            for (int a = 0; a < 3; a++) { const int b = k >> a & 1; g *= b ? .25f : .75f; if (b && c[a] + 1 < e[a]) l += st[a]; }
            if (!isfinite(W[l]) || fabsf(W[l] - w0) > .6f) ok = 0; else v += g * W[l];
        }
        const int none = d & (8 | 32) || !isfinite(w0);
        ph[i] = none ? NAN : ok ? v : w0;
        /* the axis is the grid's middle, the angle from -pi to pi, its step where W steps */
        const double yy = 2 * (double)(lo[1] + y) + .5 - (double)N / 2, xx = 2 * (double)(lo[2] + x) + .5 - (double)N / 2;
        T[i] = none ? NAN : (float)(ph[i] + atan2(yy, xx) / (2 * M_PI));
        const int pap = f & 1 && !(f & 2);
        m[i] = (uint8_t)(pap | (f & 8 ? 2 : 0) | (f & 16 ? 4 : 0) | (d & 1 ? 8 : 0) | (f & 32 ? 16 : 0) | (d & 64 ? 32 : 0) | (d & 8 ? 64 : 0) | (f & 2 ? 128 : 0));
        see[i] = d & 32 ? 0 : 255, np += pap, bad += pap && none;
    }
    /* the normal: where the phase grows, two cells apart */
    const int64_t s2[3] = {H[1] * H[2], H[2], 1};
    for (int64_t i = 0; i < (int64_t)M; i++) {
        const int64_t c[3] = {i / s2[0], i / H[2] % H[1], i % H[2]};
        double g[3], l = 0;
        for (int a = 0; a < 3; a++) {
            const float u = ph[c[a] ? i - s2[a] : i], v = ph[c[a] + 1 < H[a] ? i + s2[a] : i];
            g[a] = v - u, g[a] -= rint(g[a]);   /* (over the step) */
            if (!isfinite(g[a])) g[a] = 0;
            l += g[a] * g[a];
        }
        for (int a = 0; a < 3; a++) nv[3 * i + a] = l > 1e-10 ? (int8_t)lrint(127 * g[a] / sqrt(l)) : 0;
    }
    mkdir(out, 0755);
    if (all) {
        float *uu = xm(4 * E), *vv = xm(4 * E), *ww = xm(4 * E), *uv = xm(8 * M), *wd = xm(4 * M);
        rd("u.f32", 4, hs, lo, e, uu), rd("v.f32", 4, hs, lo, e, vv), rd("depth.f32", 4, hs, lo, e, ww);
        for (int64_t z = 0; z < H[0]; z++) for (int64_t y = 0; y < H[1]; y++) for (int64_t x = 0; x < H[2]; x++) {
            const int64_t i = (z * H[1] + y) * H[2] + x, j = z * st[0] + y * st[1] + x;
            const int p = m[i] & 1 && !(m[i] & 64);
            uv[2 * i] = p ? (float)(uu[j] * um * 1e-3) : NAN, uv[2 * i + 1] = p ? (float)(vv[j] * um * 1e-3) : NAN, wd[i] = p ? ww[j] : NAN;
        }
        wr(out, "uv.f32", uv, 8 * M), wr(out, "w.f32", wd, 4 * M), free(uu), free(vv), free(ww), free(uv), free(wd);
    }
    wr(out, "ct.u8", ct, V), wr(out, "T.f32", T, 4 * M), wr(out, "ph.f32", ph, 4 * M), wr(out, "n.i8", nv, 3 * M), wr(out, "m.u8", m, M), wr(out, "see.u8", see, M);
    char t[1024];
    const int k = snprintf(t, sizeof t, "um %g\norg %.6f %.6f %.6f\nn %lld %lld %lld\nscroll %s\nseed %llu\n", um, (double)o[0] * um * 1e-3, (double)o[1] * um * 1e-3, (double)o[2] * um * 1e-3, (long long)n[0], (long long)n[1], (long long)n[2], name, (unsigned long long)seed);
    wr(out, "box.txt", t, (size_t)k);
    printf("oldsyn: %s at %lld %lld %lld: papyrus %.3f, %.4f of it without a label\n", out, (long long)o[0], (long long)o[1], (long long)o[2], (double)np / (double)M, (double)bad / (double)(np ? np : 1));
    free(ct), free(fl), free(dm), free(m), free(see), free(W), free(ph), free(T), free(nv);
}
int main(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: oldsyn SCROLL OUT [options]: the head of src/oldsyn.c\n"), 2;
    int64_t n[3] = {256, 256, 256}, o[3] = {-1, -1, -1};
    int count = 16, all = 0;
    uint64_t seed = 1;
    double um = 9.6;
    DIR_ = argv[1];
    for (int i = 3; i < argc; i += 2) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        long long q[3];
        if (!v) die("no value for", a);
        if (!strcmp(a, "--n")) n[0] = n[1] = n[2] = atoll(v);
        else if (!strcmp(a, "--count")) count = atoi(v);
        else if (!strcmp(a, "--seed")) seed = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--um")) um = atof(v);
        else if (!strcmp(a, "--labels")) all = !strcmp(v, "all");
        else if (!strcmp(a, "--org") && sscanf(v, "%lld,%lld,%lld", q, q + 1, q + 2) == 3) for (int j = 0; j < 3; j++) o[j] = q[j];
        else if (!strcmp(a, "--box") && sscanf(v, "%lld,%lld,%lld", q, q + 1, q + 2) == 3) for (int j = 0; j < 3; j++) n[j] = q[j];
        else die("option", a);
    }
    char p[1200], l[512], name[256];
    snprintf(p, sizeof p, "%s/meta.txt", DIR_);
    FILE *f = fopen(p, "r");
    long long a = 0, b = 0;
    while (f && fgets(l, sizeof l, f)) if (sscanf(l, "ct %lld %lld", &a, &b) == 2) break;
    if (!f || !a) die("not an old scroll:", DIR_);
    fclose(f), NZ = a, N = b;
    const char *s = strrchr(DIR_, '/');
    snprintf(name, sizeof name, "old-%.200s", s ? s + 1 : DIR_);
    for (int k = 0; k < 3; k++) if (n[k] < 2 || n[k] % 2 || n[k] > (k ? N : NZ)) die("the box: even, inside the scroll", nullptr);
    if (o[0] >= 0) {
        for (int k = 0; k < 3; k++) if (o[k] < 0 || o[k] % 2 || o[k] + n[k] > (k ? N : NZ)) die("--org: even, the box inside the scroll", nullptr);
        box(argv[2], name, o, n, um, seed, all);
        return 0;
    }
    uint64_t r = seed * 1000003;
    for (int k = 0, t = 0; k < count; t++) {
        if (t > 200 * count) die("no boxes with papyrus in", DIR_);
        for (int d = 0; d < 3; d++) o[d] = 2 * (int64_t)(ru(&r) * (double)(((d ? N : NZ) - n[d]) / 2 + 1));
        if (o[1] - 16 < N / 2 && o[1] + n[1] + 16 > N / 2 && o[2] - 16 < N / 2 && o[2] + n[2] + 16 > N / 2) continue;   /* (the axis) */
        if (share(o, n) < .15) continue;
        snprintf(p, sizeof p, "%s-%03d", argv[2], k++), box(p, name, o, n, um, seed, all);
    }
    return 0;
}
