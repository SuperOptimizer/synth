/* boxpack: boxes to compressed files and what they lose. src/boxpack.h

     boxpack BOX OUT.syn [--q 2] [--threads 8]     q: volcomp's step for the picture, 1 to 255; 0: all exact (else the normals at 1). Prints each array's size
     boxpack test BOX FILE.syn                     reads it back whole and in crops against the box: exact, but for the picture's and the normals' error
     boxpack open FILE.syn BOX                     the box as a folder again (its turns less a whole number, as they are packed; T.f32 is ph.f32)
   A box of a real scan (docs/interfaces.md; its box.txt has a line `real`) has ct, ph, m and see alone, and its ph.i16 is packed as it is. `cube --real 1` reads such files as it reads folders. */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#define main cube_main
#include "cube.c"
#undef main
#include "boxpack.h"
typedef struct { const uint8_t *v; int bytes, dt; int64_t n[3]; float q; uint8_t **c; size_t *l; _Atomic int64_t next; _Atomic int bad; } job;
static void *enc(void *p)
{
    job *j = p;
    const int64_t C = PKD, cy = (j->n[1] + C - 1) / C, cx = (j->n[2] + C - 1) / C, nc = (j->n[0] + C - 1) / C * cy * cx, w = j->bytes;
    uint8_t *v = xm((size_t)(C * C * C * w)), *o = xm(VOLCOMP_ENCODE_BOUND * 2);
    for (int64_t i; (i = atomic_fetch_add(&j->next, 1)) < nc;) {
        const int64_t q[3] = {i / (cy * cx) * C, i / cx % cy * C, i % cx * C};
        for (int64_t z = 0; z < C; z++) for (int64_t y = 0; y < C; y++) {   /* past the end its last voxel stands */
            const int64_t a = fmin((double)(q[0] + z), (double)(j->n[0] - 1)), b = fmin((double)(q[1] + y), (double)(j->n[1] - 1)), m = q[2] + C <= j->n[2] ? C : j->n[2] - q[2];
            uint8_t *d = v + (z * C + y) * C * w;
            const uint8_t *s = j->v + ((a * j->n[1] + b) * j->n[2] + q[2]) * w;
            memcpy(d, s, (size_t)(m * w));
            for (int64_t x = m; x < C; x++) memcpy(d + x * w, s + (m - 1) * w, (size_t)w);
        }
        size_t l = 0;
        const volcomp_status st = j->dt == VOLCOMP_DTYPE_U8 ? volcomp_encode(v, j->q, o, VOLCOMP_ENCODE_BOUND * 2, &l) : volcomp_encode_typed(v, (volcomp_dtype)j->dt, j->q, o, VOLCOMP_ENCODE_BOUND * 2, &l);
        if (st != VOLCOMP_OK) atomic_store(&j->bad, 1);
        j->c[i] = xm(l), j->l[i] = l, memcpy(j->c[i], o, l);
    }
    return free(v), free(o), nullptr;
}
static void *readall(const char *dir, const char *nm, size_t n)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", dir, nm);
    FILE *f = fopen(p, "rb");
    void *v = xm(n);
    if (!f || fread(v, 1, n, f) != n) die("cannot read", p);
    return fclose(f), v;
}
typedef struct { int64_t n[3], c[3], cell, wn; char *txt; size_t len; } head;
static head headof(const char *dir)
{
    head h = {.cell = 2};
    char p[1200], l[600];
    snprintf(p, sizeof p, "%s/box.txt", dir);
    FILE *f = fopen(p, "rb");
    if (!f) die("no box:", dir);
    h.txt = calloc(1 << 16, 1), h.len = fread(h.txt, 1, (1 << 16) - 1, f), rewind(f);
    long long n[3] = {0}, c = 2, w = 0;
    while (fgets(l, sizeof l, f)) sscanf(l, "n %lld %lld %lld", n, n + 1, n + 2), sscanf(l, "cell %lld", &c), sscanf(l, "wide %lld", &w);
    fclose(f);
    if (n[0] < 1 || c < 2 || n[0] % c || n[1] % c || n[2] % c) die("no sizes in", p);
    for (int a = 0; a < 3; a++) h.n[a] = n[a], h.c[a] = n[a] / c;
    return h.cell = c, h.wn = w, h;
}
static int16_t *phase(const char *dir, const head *h)   /* null: the winding's axis is in the box */
{
    const int64_t n = h->c[0] * h->c[1] * h->c[2];
    float *ph = readall(dir, "ph.f32", 4 * (size_t)n), *T = readall(dir, "T.f32", 4 * (size_t)n);
    if (runon(ph, T, h->c)) return nullptr;
    double m = 0, k = 0;
    for (int64_t i = 0; i < n; i++) if (!isn(ph[i])) m += ph[i], k++;
    m = rint(m / fmax(k, 1));
    int16_t *o = xm(2 * (size_t)n);
    for (int64_t i = 0; i < n; i++) o[i] = isn(ph[i]) ? PK_NONE : (int16_t)lrint(fmin(fmax((ph[i] - m) * PK_ONE, -32767), 32767));
    return free(ph), free(T), o;
}
static void put_(const char *dir, const char *nm, const void *v, size_t n)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", dir, nm);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(v, 1, n, f) != n || fclose(f)) die("cannot write", p);
}
static int isreal(const char *txt) { return !strncmp(txt, "real ", 5) || strstr(txt, "\nreal "); }
static int unpack(const char *file, const char *dir)
{
    pk_box b;
    if (pk_open(&b, file)) die("not a packed box:", file);
    const int real = isreal(b.txt);
    mkdir(dir, 0755), put_(dir, "box.txt", b.txt, strlen(b.txt));
    const int64_t o[3] = {0};
    uint8_t *n3 = nullptr;
    for (int k = 0; k < b.na; k++) {
        const pk_arr *a = &b.a[k];
        const size_t c = (size_t)(a->n[0] * a->n[1] * a->n[2]);
        uint8_t *v = xm(c * (size_t)a->bytes);
        char nm[16];
        if (pk_read(&b, a->nm, o, a->n, v)) die("cannot read", a->nm);
        if (real && !strcmp(a->nm, "ph")) put_(dir, "ph.i16", v, 2 * c);
        else if (!strcmp(a->nm, "ph")) {
            float *f = xm(4 * c);
            for (size_t i = 0; i < c; i++) f[i] = ((int16_t *)v)[i] == PK_NONE ? NAN : (float)((int16_t *)v)[i] / (float)PK_ONE;
            put_(dir, "ph.f32", f, 4 * c), put_(dir, "T.f32", f, 4 * c), free(f);
        } else if (a->nm[0] == 'n') {
            if (!n3) n3 = xm(3 * c);
            for (size_t i = 0; i < c; i++) n3[3 * i + (size_t)(a->nm[1] - '0')] = v[i] ^ 128;
            if (a->nm[1] == '2') put_(dir, "n.i8", n3, 3 * c);
        } else snprintf(nm, sizeof nm, "%s.u8", a->nm), put_(dir, nm, v, c);
        free(v);
    }
    return free(n3), 0;
}
typedef struct { const char *nm; const void *v; int dt, bytes; const int64_t *n; double q; } arr_;
static void write_(const char *out, const char *txt, size_t len, const arr_ *A, int na, int th)
{
    char tmp[1200];
    snprintf(tmp, sizeof tmp, "%s.tmp", out);
    FILE *f = fopen(tmp, "wb");
    if (!f) die("cannot write", tmp);
    const int64_t hd[2] = {(int64_t)len, na};
    pk_arr P[12] = {0};
    fwrite("synbox1", 1, 8, f), fwrite(hd, 8, 2, f), fwrite(txt, 1, len, f);
    int64_t at = 24 + (int64_t)len + (int64_t)sizeof *P * na;
    const double t0 = now();
    if (fseeko(f, at, SEEK_SET)) die("cannot write", tmp);
    for (int k = 0; k < na; k++) {
        job j = {.v = A[k].v, .bytes = A[k].bytes, .dt = A[k].dt, .n = {A[k].n[0], A[k].n[1], A[k].n[2]}, .q = (float)A[k].q};
        snprintf(P[k].nm, 8, "%s", A[k].nm), P[k].dt = j.dt, P[k].bytes = j.bytes, memcpy(P[k].n, j.n, 24);
        const int64_t nc = pk_chunks(&P[k]);
        j.c = xm(sizeof *j.c * (size_t)nc), j.l = xm(sizeof *j.l * (size_t)nc);
        pthread_t t[64];
        for (int i = 0; i < th; i++) pthread_create(&t[i], nullptr, enc, &j);
        for (int i = 0; i < th; i++) pthread_join(t[i], nullptr);
        if (atomic_load(&j.bad)) die("cannot pack", A[k].nm);
        int64_t *ix = xm(8 * (size_t)(nc + 1)), sum = 0;
        ix[0] = at + 8 * (nc + 1), P[k].index = at;
        for (int64_t i = 0; i < nc; i++) ix[i + 1] = ix[i] + (int64_t)j.l[i], sum += (int64_t)j.l[i];
        fwrite(ix, 8, (size_t)(nc + 1), f);
        for (int64_t i = 0; i < nc; i++) fwrite(j.c[i], 1, j.l[i], f), free(j.c[i]);
        at = ix[nc], printf("%-5s %8.2f MB, 1 : %.1f\n", A[k].nm, (double)sum / 1e6, (double)(j.n[0] * j.n[1] * j.n[2] * j.bytes) / (double)sum), free(ix), free(j.c), free(j.l);
    }
    if (fseeko(f, 24 + (int64_t)len, SEEK_SET) || fwrite(P, sizeof *P, (size_t)na, f) != (size_t)na || ferror(f) || fclose(f)) die("cannot write", tmp);
    remove(out);
    if (rename(tmp, out)) die("cannot write", out);
    printf("%s: %.1f MB in %.1f s\n", out, (double)at / 1e6, now() - t0);
}
/* the scan of a box at four times its resolution (cube train --fine): a raw u8 crop of it, and where the box's first corner lies in that */
static int finepack(char **a)
{
    int64_t n[3], o[3];
    for (int i = 0; i < 3; i++) n[i] = atoll(a[1 + i]), o[i] = atoll(a[4 + i]);
    const size_t c = (size_t)(n[0] * n[1] * n[2]);
    uint8_t *v = xm(c);
    FILE *f = fopen(a[0], "rb");
    if (!f || fread(v, 1, c, f) != c || fclose(f)) die("cannot read all of", a[0]);
    char t[200];
    snprintf(t, sizeof t, "off %lld %lld %lld\n", (long long)o[0], (long long)o[1], (long long)o[2]);
    write_(a[7], t, strlen(t), &(arr_){"fine", v, VOLCOMP_DTYPE_U8, 1, n, 1}, 1, 8);
    return free(v), 0;
}
int main(int argc, char **argv)
{
    if (argc == 10 && !strcmp(argv[1], "fine")) return finepack(argv + 2);
    if (argc == 4 && !strcmp(argv[1], "open")) return unpack(argv[2], argv[3]);
    if (argc < 3 || (!strcmp(argv[1], "test") && argc < 4)) return fprintf(stderr, "usage: boxpack BOX OUT.syn [--q 2] [--threads 8] | test BOX FILE.syn | open FILE.syn BOX | fine RAW NZ NY NX Z Y X OUT.fine\n"), 2;
    const int test = !strcmp(argv[1], "test");
    const char *dir = argv[1 + test], *out = argv[2 + test];
    double q = 2;
    int th = 8;
    for (int i = 3 + test; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--q")) q = atof(argv[i + 1]); else if (!strcmp(argv[i], "--threads")) th = atoi(argv[i + 1]); else die("option", argv[i]);
    if (th < 1 || th > 64 || (q != 0 && (q < 1 || q > 255))) die("--q: 0 or 1 to 255; --threads: 1 to 64", nullptr);
    head h = headof(dir);
    const size_t V = (size_t)(h.n[0] * h.n[1] * h.n[2]), C = (size_t)(h.c[0] * h.c[1] * h.c[2]), W = (size_t)(h.wn * h.wn * h.wn);
    const int real = isreal(h.txt);
    if (real && h.cell != 2) die("a real box has cells of 2:", dir);
    int16_t *ph = real ? readall(dir, "ph.i16", 2 * C) : phase(dir, &h);
    if (!ph) return printf("%s: holds the winding's axis: not packed\n", dir), 3;
    uint8_t *ct = readall(dir, "ct.u8", V), *m = readall(dir, "m.u8", C), *see = readall(dir, "see.u8", C), *n3 = real ? nullptr : readall(dir, "n.i8", 3 * C), *n[3] = {0}, *wd = h.wn ? readall(dir, "wide.u8", W) : nullptr;
    for (int a = 0; a < 3 && !real; a++) { n[a] = xm(C); for (size_t i = 0; i < C; i++) n[a][i] = n3[3 * i + (size_t)a] ^ 128; }
    const int64_t w3[3] = {h.wn, h.wn, h.wn};
    const arr_ A[] = {{"ct", ct, VOLCOMP_DTYPE_U8, 1, h.n, q}, {"ph", ph, VOLCOMP_DTYPE_I16, 2, h.c, 0}, {"m", m, VOLCOMP_DTYPE_U8, 1, h.c, 0}, {"see", see, VOLCOMP_DTYPE_U8, 1, h.c, 0},
        {"n0", n[0], VOLCOMP_DTYPE_U8, 1, h.c, q == 0 ? 0 : 1}, {"n1", n[1], VOLCOMP_DTYPE_U8, 1, h.c, q == 0 ? 0 : 1}, {"n2", n[2], VOLCOMP_DTYPE_U8, 1, h.c, q == 0 ? 0 : 1}, {"wide", wd, VOLCOMP_DTYPE_U8, 1, w3, q}};
    const int na = real ? 4 : 7 + (wd != nullptr);
    if (test) {
        pk_box b;
        if (pk_open(&b, out)) die("not a packed box:", out);
        if (strcmp(b.txt, h.txt)) die("another text in", out);
        uint64_t r = 5;
        for (int k = 0; k < na; k++) for (int t = 0; t < 6; t++) {
            int64_t o[3] = {0}, e[3];
            for (int a = 0; a < 3; a++) { e[a] = A[k].n[a]; if (t) o[a] = (int64_t)(rn(&r) % (uint64_t)A[k].n[a]), e[a] = 1 + (int64_t)(rn(&r) % (uint64_t)(A[k].n[a] - o[a])); }
            const size_t c = (size_t)(e[0] * e[1] * e[2]), w = (size_t)A[k].bytes;
            uint8_t *g = xm(c * w);
            const double t0 = now();
            if (pk_read(&b, A[k].nm, o, e, g)) die("cannot read back", A[k].nm);
            const double dt = now() - t0;
            double se = 0, mx = 0, z = 0;
            size_t i = 0;
            for (int64_t a = 0; a < e[0]; a++) for (int64_t y = 0; y < e[1]; y++) for (int64_t x = 0; x < e[2]; x++, i++) {
                const size_t j = (size_t)(((o[0] + a) * A[k].n[1] + o[1] + y) * A[k].n[2] + o[2] + x);
                const double p = w == 2 ? ((int16_t *)g)[i] : g[i], s = w == 2 ? ((const int16_t *)A[k].v)[j] : ((const uint8_t *)A[k].v)[j], d = p - s;
                se += d * d, mx = fmax(mx, fabs(d)), z += (p > 0) != (s > 0) && w == 1;
            }
            if (!t) printf("%-5s read in %.2f s; error rms %.3f, at most %.0f; %.0f voxels empty on one side only\n", A[k].nm, dt, sqrt(se / (double)c), mx, z);
            if (A[k].q == 0 && mx > 0) die("not exact:", A[k].nm);
            free(g);
        }
        return 0;
    }
    write_(out, h.txt, h.len, A, na, th);
    return 0;
}
