#include "forbid.h"
#include <dirent.h>
/* Windows made on the card (bignet --cell 4, for a CT at 2.4 um with labels in cells of 9.6 um; any even cell will do). The loader only reads: a crop of a box goes up as it lies on the disk, and one gather whose indices are
   computed there turns, mirrors, stretches and shifts it, straight into the net's folded input [B][8][S / 2]^3. A voxel between two of the scan's takes one of them at random, by nearness: the mean is the linear
   interpolation's, the scan's noise keeps its strength. Greys, noise, what cannot be read and all labels are made there too. What differs between windows is data: one program serves every turn. */
typedef struct { uint8_t *ct, *mk, *see, *nv, *wd; float *ph; double *dir, *lo, *ax; } crop_;   /* ax [B][4]: the scroll's axis, its place across the crop's second and third axis at its first plane, and how far it moves a plane; no number: not known. [B] crops of GE^3 voxels and GC^3 cells (n + 128; ph without NaN: NOPH), the wide look's GW^3; dir: the normals' mean, lo: the crop's middle from the box's, wide voxels */
typedef struct { nt t, ww, wb, wq, ts, tb, q, wf, f; } blab;   /* wf, f: only with --way: which way the layer's fibres run, as f f', and what a cell counts */
typedef struct { nt x, fg, r, u, xw, fw, rw, ms, mw, pap, hot, crk, nn; blab l; } gwin;   /* x, fg, xw, fw folded, x standardised by ms = (mean, 1 / deviation) */
enum { KB = 12, G_P = 0, G_D = 3, G_PW = 6, G_DW = 9, G_CP = 12, G_CD = 15, G_LO = 18, G_HI = 21, G_NS = 24, G_GM, G_BL, G_NC = G_BL + 10 * KB, G_NR = G_NC + 3, G_NO, NG };   /* G_NC, G_NR, G_NO: --near: a ball's middle and radius, voxels; 1: another box's scan lies beyond it, 0: nothing */
#define NOPH (-1e6f)
static int64_t GE, GC, GW;
static double HLO = 154, HHI = 768;   /* half axes of the unreadable places, um */
static double GNEAR, NLO = 250, NHI;   /* --near P: so many of the windows show their scan only within a random distance of a random place, --nearr um (NHI 0: up to half the window); beyond lies nothing or another box, and nothing there is learnt.
   Against a net that takes one rate of turns from the whole window and lays it down everywhere. 0: off, and every draw as it was */
/* the boxes: cube.c's rules for what is ours, labels in cells of CE voxels; wide.u8: the wide look, a cube of wn voxels about the box's middle */
typedef struct { boxf b; double ax[4]; int64_t wn; char look[32]; pk_box *pk; int uses, gone; } gbox;   /* pk: the box is one packed file (src/boxpack.h); uses, gone: of a stream's */
static int REAL;   /* --real 1: boxes of real scans are let in, whose turns come from surfaces that somebody has laid (src/meshbox.c). Without it every box with a line `real` is refused, so that no net that is to learn from our scrolls alone takes one by mistake */
static int ASKS;   /* the file of forbidden places is loaded, and every box is asked about */
enum { MIXN = 3 };   /* lists beside a stream */
static gbox *GL[2 + MIXN];   /* to learn from, to check on; and beside a stream (--mix) */
static int GN[2 + MIXN], NMIX;
static const char *MIX;
static double MIXS[MIXN] = {.3};   /* --mixs: so many of the crops come from each of --mix's lists, not from the stream */
static const char *gboxtxt(gbox *g)
{
    boxf *b = &g->b;
    char p[1200], l[600], name[300] = "", rn_[300] = "";
    snprintf(p, sizeof p, "%s/box.txt", b->path), snprintf(g->look, sizeof g->look, "-");
    const size_t pl = strlen(b->path);
    FILE *f;
    if (pl > 4 && !strcmp(b->path + pl - 4, ".syn")) {
        g->pk = calloc(1, sizeof *g->pk);
        if (!g->pk || pk_open(g->pk, b->path)) return "is not a packed box";
        if (!(f = tmpfile()) || fputs(g->pk->txt, f) < 0) return "cannot be looked into";
        rewind(f);
    } else if (!(f = fopen(p, "r"))) return "has no box.txt";
    long long n[3] = {0}, s = -1, wn = 0, cell = 2;
    double e4[4] = {NAN, NAN, NAN, NAN};
    int real = 0, painted = 0, passed = 0;
    char all[8192] = "";
    size_t na = 0;
    while (fgets(l, sizeof l, f)) {
        sscanf(l, "um %lf", &b->um), sscanf(l, "n %lld %lld %lld", n, n + 1, n + 2), sscanf(l, "scroll %299s", name), sscanf(l, "seed %lld", &s), sscanf(l, "cell %lld", &cell), sscanf(l, "wide %lld", &wn), sscanf(l, "look %31s", g->look), sscanf(l, "real %299[^\n]", rn_);
        sscanf(l, "axis %lf %lf %lf %lf", e4, e4 + 1, e4 + 2, e4 + 3);   /* its place (y x) at the box's first plane and at the one past its last, voxels of the box; turns rise away from it */
        real |= !strncmp(l, "real", 4), painted |= !strncmp(l, "painted", 7), passed |= !strncmp(l, "checked ok", 10);
        const size_t e = strlen(l);
        if (na + e < sizeof all) memcpy(all + na, l, e + 1);
        na += e;
    }
    fclose(f), g->wn = wn, g->ax[0] = e4[0], g->ax[1] = e4[1], g->ax[2] = (e4[2] - e4[0]) / (double)(n[0] > 0 ? n[0] : 1), g->ax[3] = (e4[3] - e4[1]) / (double)(n[0] > 0 ? n[0] : 1);
    if (real && !REAL) return "is of a real scan (--real 1 lets it in)";
    if (ASKS) {   /* labels by WSM v3 (`place v3 ..`) are kept out of more scrolls than others */
        static _Thread_local char say[200];
        const char *why = na >= sizeof all ? "with more text than is read" : fb_text("wind", all);
        if (!why && strstr(all, "\nplace v3")) why = fb_text("v3", all);
        if (why) return snprintf(say, sizeof say, "is forbidden ground: %s", why), say;
    }
    if (painted && !passed) return "is painted and has not passed tools/paintcheck.py check";
    if (!real && (!*name || s < 0)) return "has no `scroll` and `seed` line of ours: not a synthetic box";
    if (!real) if (!strncasecmp(name, "pherc", 5) || !strncasecmp(name, "paris", 5) || strcasestr(name, "scan")) return "carries a real scroll's name";
    if (cell != CE) return "has labels in cells of another size than --cell";
    for (int a = 0; a < 3; a++) { b->n[a] = n[a]; if (n[a] < 32 || n[a] % CE) return "has no size, or one that is no whole number of cells"; }
    const int64_t V = n[0] * n[1] * n[2], C = V / (CE * CE * CE);
    if (g->pk) {
        static const char *const N[] = {"ct", "ph", "m", "see", "n0", "n1", "n2", "wide"};
        for (int i = 0; i < 7 + (wn > 0); i++) {
            const pk_arr *a = pk_find(g->pk, N[i]);
            if (!a || a->bytes != 1 + (i == 1)) return "lacks an array";
            for (int k = 0; k < 3; k++) if (a->n[k] != (i == 0 ? n[k] : i == 7 ? wn : n[k] / CE)) return "has an array of another size";
        }
        return nullptr;
    }
    const struct { const char *nm; int64_t n; } F[] = {{"ct.u8", V}, {"T.f32", 4 * C}, {"ph.f32", 4 * C}, {"n.i8", 3 * C}, {"m.u8", C}, {"see.u8", C}, {"wide.u8", wn * wn * wn}};
    for (int i = 0; i < 6 + (wn > 0); i++) {
        struct stat sb;
        snprintf(p, sizeof p, "%s/%s", b->path, F[i].nm);
        if (stat(p, &sb) || sb.st_size != F[i].n) return "lacks a file of exact labels, or its size is wrong";
    }
    return nullptr;
}
static void gload(const char *list, int q)
{
    FILE *f = fopen(list, "r");
    char l[1200];
    if (!f) die("no list", list);
    while (fgets(l, sizeof l, f)) {
        l[strcspn(l, "\r\n")] = 0;
        if (!*l || *l == '#') continue;
        GL[q] = realloc(GL[q], sizeof(gbox) * (size_t)(GN[q] + 1));
        gbox *g = &GL[q][GN[q]++];
        memset(g, 0, sizeof *g), snprintf(g->b.path, sizeof g->b.path, "%s", l);
        const char *why = gboxtxt(g);
        if (why) fprintf(stderr, "bignet: %s %s\n", g->b.path, why), exit(1);
    }
    fclose(f);
    if (!GN[q]) die("no boxes in", list);
    if (q < 2) NB[q] = GN[q];
}
/* a stream: instead of a list a folder, into which another program puts boxes while the run goes on, each whole at once (made elsewhere, then renamed to it). A box that has given USES crops gets a file `done`;
   the other program then takes it away when it has another. While none comes, the boxes that are here go on being used, and the run says so */
static const char *STREAM;
static int USES = 2, LEAST = 8;
static pthread_mutex_t SMU = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int64_t MIXED[MIXN];
static int64_t CAME, AGAIN, GIVEN, SNEXT;   /* boxes seen so far, crops from boxes used up, all crops */
static double SSEEN;
static int slook(void)   /* the folder looked through; how many boxes are here */
{
    DIR *d = opendir(STREAM);
    int n = 0;
    if (!d) return 0;
    for (int i = 0; i < GN[0]; i++) GL[0][i].gone |= 2;   /* 1: no more; 2: not seen this time */
    for (struct dirent *e; (e = readdir(d));) {
        if (*e->d_name == '.') continue;
        char p[900], q[1000];
        struct stat sb;
        snprintf(p, sizeof p, "%s/%s", STREAM, e->d_name), snprintf(q, sizeof q, "%s/box.txt", p);
        int k = 0;
        while (k < GN[0] && ((GL[0][k].gone & 1) || strcmp(GL[0][k].b.path, p))) k++;
        if (k < GN[0]) { GL[0][k].gone = 0, n++; continue; }
        if (stat(q, &sb)) continue;
        gbox g = {0};
        snprintf(g.b.path, sizeof g.b.path, "%s", p);
        const char *why = gboxtxt(&g);
        if (why) { if (!stat(q, &sb)) printf("bignet: %s %s: left out\n", p, why), fflush(stdout); g.gone = 1; }
        if (GN[0] && g.b.n[0] != GL[0][0].b.n[0]) g.gone = 1;
        for (k = 0; k < GN[0] && GL[0][k].gone != 1; k++) ;
        if (k == GN[0]) { if (GN[0] % 256 == 0 && !(GL[0] = realloc(GL[0], sizeof(gbox) * (size_t)(GN[0] + 256)))) die("out of memory", nullptr); GN[0]++; }
        GL[0][k] = g;
        if (!g.gone) n++, CAME++;
    }
    for (int i = 0; i < GN[0]; i++) if (GL[0][i].gone & 2) GL[0][i].gone = 1;
    return closedir(d), n;
}
static int fresh(void) { int n = 0; for (int i = 0; i < GN[0]; i++) n += !GL[0][i].gone && GL[0][i].uses < USES; return n; }
static int spick(uint64_t *r, gbox *o)   /* a box for one crop: one with crops left if there is any. 0: none here at all */
{
    pthread_mutex_lock(&SMU);
    if (now() - SSEEN > 2) slook(), SSEEN = now();
    int c = 0, k = -1, any = 0;
    for (int i = 0; i < GN[0]; i++) c += !GL[0][i].gone && GL[0][i].uses < USES, any += !GL[0][i].gone;
    const int left = c > 0;
    if (any) { int64_t j = (int64_t)(rn(r) % (uint64_t)(left ? c : any)); for (int i = 0; i < GN[0]; i++) if (!GL[0][i].gone && (!left || GL[0][i].uses < USES) && j-- == 0) { k = i; break; } }
    if (k >= 0) {
        *o = GL[0][k], GIVEN++, AGAIN += !left;
        if (++GL[0][k].uses == USES) { char p[1000]; snprintf(p, sizeof p, "%s/done", o->b.path); FILE *f = fopen(p, "wb"); if (f) fclose(f); }
    }
    return pthread_mutex_unlock(&SMU), k >= 0;
}
static void sopen(const char *dir)   /* waits for the first LEAST boxes */
{
    STREAM = dir;
    for (int w = 0, n; (n = slook()) < LEAST; w++) { if (w % 30 == 0) printf("bignet: %d boxes in %s, waits for %d\n", n, dir, LEAST), fflush(stdout); sleep(2); }
    NB[0] = GN[0];
}
static int rdsoft(const boxf *b, const char *nm, int k, const int64_t n[3], const int64_t o[3], const int64_t e[3], void *dst)   /* rdbox, but 1 if the box has gone meanwhile */
{
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", b->path, nm);
    FILE *f = fopen(p, "rb");
    if (!f) return 1;
    const size_t row = (size_t)(e[1] * n[2] * k);
    uint8_t *t = xm(row);
    int bad = 0;
    for (int64_t z = 0; z < e[0] && !bad; z++) {
        bad = fseeko(f, ((o[0] + z) * n[1] + o[1]) * n[2] * k, SEEK_SET) || fread(t, 1, row, f) != row;
        for (int64_t y = 0; y < e[1] && !bad; y++) memcpy((uint8_t *)dst + (z * e[1] + y) * e[2] * k, t + (y * n[2] + o[2]) * k, (size_t)(e[2] * k));
    }
    return fclose(f), free(t), bad;
}
static crop_ cropalloc(int64_t B)
{
    const size_t e = (size_t)(B * GE * GE * GE), c = (size_t)(B * GC * GC * GC);
    pthread_mutex_lock(&HMU);
    const crop_ r = {nt_host_alloc(e), nt_host_alloc(c), nt_host_alloc(c), nt_host_alloc(3 * c), LOOK ? nt_host_alloc((size_t)(B * GW * GW * GW)) : nullptr, nt_host_alloc(4 * c), calloc((size_t)(3 * B), 8), calloc((size_t)(3 * B), 8), calloc((size_t)(4 * B), 8)};
    pthread_mutex_unlock(&HMU);
    return r;
}
static void cfree(crop_ *r) { pthread_mutex_lock(&HMU), nt_host_free(r->ct), nt_host_free(r->mk), nt_host_free(r->see), nt_host_free(r->nv), nt_host_free(r->wd), nt_host_free(r->ph), pthread_mutex_unlock(&HMU), free(r->dir), free(r->lo), free(r->ax); }
static void cropcopy(crop_ *o, int64_t b, const crop_ *c)   /* the one crop of c to place b of o */
{
    const size_t e = (size_t)(GE * GE * GE), n = (size_t)(GC * GC * GC), w = (size_t)(GW * GW * GW), i = (size_t)b;
    memcpy(o->ct + i * e, c->ct, e), memcpy(o->mk + i * n, c->mk, n), memcpy(o->see + i * n, c->see, n), memcpy(o->nv + 3 * i * n, c->nv, 3 * n), memcpy(o->ph + i * n, c->ph, 4 * n), memcpy(o->dir + 3 * i, c->dir, 24), memcpy(o->lo + 3 * i, c->lo, 24), memcpy(o->ax + 4 * i, c->ax, 32);
    if (LOOK) memcpy(o->wd + i * w, c->wd, w);
}
static int64_t least(int q) { int64_t m = 1 << 30; for (int i = 0; i < GN[q]; i++) if (!GL[q][i].gone) for (int a = 0; a < 3; a++) if (GL[q][i].b.n[a] < m) m = GL[q][i].b.n[a]; return m; }
/* the crop's side: the window at its most stretched, or the smallest box */
static void gsize(void)
{
    int64_t m = GN[0] ? least(0) : 1 << 30;
    for (int q = 1; q < 2 + MIXN; q++) if (GN[q] && least(q) < m) m = least(q);
    m = m / CE * CE;
    const int64_t w = ((int64_t)ceil((double)S / SLO) + 2 + 2 * CE) / CE * CE;
    GE = m < w ? m : w, GC = GE / CE;
    if (GE < S) die("a box smaller than the window", nullptr);
    if ((double)BATCH * (double)GE * (double)GE * (double)GE >= 2147483648.) die("--batch, --side: too many voxels at once", nullptr);
    GW = LOOK;
    int first = 1;
    for (int q = 0; LOOK && q < 2 + MIXN; q++) for (int i = 0; i < GN[q]; i++) { if (!GL[q][i].wn || (!first && GL[q][i].wn != GW)) die("no wide look, or one of another size:", GL[q][i].b.path); GW = GL[q][i].wn, first = 0; }
}
/* crop b of a batch from box `line` of list q, or a random one (-1); 0: made */
/* --scanner P: so many of the crops to learn from are seen as by another scanner. In this order: white noise; the scanner's blur over both (so that the noise hangs together as far as the picture does); halos, the difference to a wider blur added or taken
   off, as phase contrast and its filters leave them; and a grey curve that rises everywhere but not evenly. Where the scan has nothing (0) it stays so. n: voxels a side */
static double SCANNER;
static void smear(float *a, float *p, int64_t n, double sg)   /* a gaussian of sg voxels, in its place; p [n][n + 64]: a plane at a time, so that a row comes from memory once and not once for each of the kernel's places */
{
    float k[64];
    int R = (int)ceil(2.6 * sg);
    R = R > 31 ? 31 : R < 1 ? 1 : R;
    double m = 0;
    for (int i = -R; i <= R; i++) m += exp(-.5 * i * i / (sg * sg));
    for (int i = -R; i <= R; i++) k[i + R] = (float)(exp(-.5 * i * i / (sg * sg)) / m);
    for (int ax = 0; ax < 2; ax++) for (int64_t o = 0; o < n; o++) {   /* planes of z and x, then of y and x */
        const int64_t st = ax ? n : n * n;
        float *f = a + o * (ax ? n * n : n);
        for (int64_t c = 0; c < n; c++) memcpy(p + c * n, f + c * st, 4 * (size_t)n);
        for (int64_t c = 0; c < n; c++) {
            float *restrict d = f + c * st;
            memset(d, 0, 4 * (size_t)n);
            for (int i = -R; i <= R; i++) {
                const int64_t g = c + i;
                const float *restrict s = p + (g < 0 ? 0 : g >= n ? n - 1 : g) * n, w = k[i + R];
                for (int64_t x = 0; x < n; x++) d[x] += w * s[x];
            }
        }
    }
    for (int64_t j = 0; j < n * n; j++) {
        float *restrict d = a + j * n;
        for (int64_t x = 0; x < n + 2 * R; x++) p[x] = d[x < R ? 0 : x - R >= n ? n - 1 : x - R];
        memset(d, 0, 4 * (size_t)n);
        for (int i = 0; i <= 2 * R; i++) { const float w = k[i], *restrict s = p + i; for (int64_t x = 0; x < n; x++) d[x] += w * s[x]; }
    }
}
static void rescan(uint8_t *v, int64_t n, uint64_t *r)
{
    const size_t N3 = (size_t)(n * n * n);
    static _Thread_local float *a, *b, *p;   /* kept by the thread: sixteen of them asking the system for a gigabyte each time stood in each other's way */
    static _Thread_local int64_t had;
    if (had != n) free(a), free(b), free(p), a = xm(4 * N3), b = nullptr, p = xm(4 * (size_t)(n * n + 64)), had = n;
    float lut[4097];
    const double sg = .5 * pow(12, ru(r)), nz = ru(r) < .6 ? 12 * ru(r) : 0, hs = sg + 2 + 8 * ru(r), ha = ru(r) < .5 ? -.4 + 1.6 * ru(r) : 0;   /* blur .5 to 6 voxels; the noise's deviation once blurred; halos */
    double q = 0, m = 0;
    for (int i = -31; i <= 31; i++) { const double e = exp(-.5 * i * i / (sg * sg)); m += e, q += e * e; }
    const float amp = (float)(nz * pow(m / sqrt(q), 3) * sqrt(12.));   /* a blur leaves (sqrt q / m) ^ 3 of white noise */
    uint32_t h[16];
    for (int i = 0; i < 16; i++) h[i] = (uint32_t)rn(r) | 1;
    for (size_t i = 0; i < N3; i += 16) for (size_t j = 0; j < 16 && i + j < N3; j++) { h[j] ^= h[j] << 13, h[j] ^= h[j] >> 17, h[j] ^= h[j] << 5; a[i + j] = (float)v[i + j] + amp * ((float)(h[j] >> 8) * 0x1p-24f - .5f); }
    smear(a, p, n, sg);
    if (ha != 0) {
        if (!b) b = xm(4 * N3);
        memcpy(b, a, 4 * N3), smear(b, p, n, hs);
        const float g = (float)ha;
        for (size_t i = 0; i < N3; i++) a[i] += g * (a[i] - b[i]);
    }
    double y[9] = {0};
    for (int i = 1; i < 9; i++) y[i] = y[i - 1] + exp((ru(r) - .5) * 1.8);   /* slopes from .4 to 2.5, evened out below */
    for (int i = 0; i <= 4096; i++) { const double x = i / 512., f = x - floor(x); const int j = i == 4096 ? 7 : (int)x; lut[i] = (float)(255 * (i == 4096 ? 1 : (y[j] + f * (y[j + 1] - y[j])) / y[8])); }
    for (size_t i = 0; i < N3; i++) { const float x = a[i] < 0 ? 0 : a[i] > 255 ? 255 : a[i]; if (v[i]) { const float u = lut[(int)(x * (4096 / 255.f))]; v[i] = u < 1 ? 1 : (uint8_t)(u + .5f); } }
}
static int gread(crop_ *w, int64_t b, int q, int64_t line, uint64_t seed)
{
    uint64_t r = seed;
    gbox sg;
    const gbox *G = &sg;
    int mix = -1;
    if (STREAM && !q && NMIX) { double u = ru(&r); for (int k = 0; k < NMIX && mix < 0; k++) if ((u -= MIXS[k]) < 0) mix = k; }
    const int soft = STREAM && !q && mix < 0;
    if (mix >= 0) G = &GL[2 + mix][rn(&r) % (uint64_t)GN[2 + mix]], atomic_fetch_add(&MIXED[mix], 1); else if (soft) { if (!spick(&r, &sg)) return sleep(1), 1; } else G = &GL[q][line < 0 ? (int64_t)(rn(&r) % (uint64_t)GN[q]) : line];
    const boxf *x = &G->b;
    const int64_t e[3] = {GE, GE, GE}, c[3] = {GC, GC, GC}, C3 = GC * GC * GC;
    int64_t lo[3], lc[3], nc[3], np = 0;
    for (int a = 0; a < 3; a++) nc[a] = x->n[a] / CE, lc[a] = (int64_t)(rn(&r) % (uint64_t)(nc[a] - GC + 1)), lo[a] = lc[a] * CE;
    float *ph = w->ph + b * C3;
    uint8_t *mk = w->mk + b * C3, *nv = w->nv + 3 * b * C3, *se = w->see + b * C3;
    if (G->pk) {
        int16_t *t = xm(2 * (size_t)C3);
        uint8_t *v = (uint8_t *)t;
        int bad = pk_read(G->pk, "ph", lc, c, t);
        for (int64_t i = 0; i < C3; i++) ph[i] = t[i] == PK_NONE ? NOPH : (float)t[i] / PK_ONE;
        bad |= pk_read(G->pk, "m", lc, c, mk) | pk_read(G->pk, "see", lc, c, se);
        for (int a = 0; a < 3 && !bad; a++) { bad = pk_read(G->pk, (char[3]){'n', (char)('0' + a), 0}, lc, c, v); for (int64_t i = 0; i < C3; i++) nv[3 * i + a] = v[i] ^ 128; }
        free(t);
        if (bad) die("cannot read", x->path);
    } else {
        float *T = xm(4 * (size_t)C3);
        int bad = 0;
        if (soft) bad = rdsoft(x, "ph.f32", 4, nc, lc, c, ph) || rdsoft(x, "T.f32", 4, nc, lc, c, T); else rdbox(x, "ph.f32", 4, nc, lc, c, ph), rdbox(x, "T.f32", 4, nc, lc, c, T);
        bad = bad || runon(ph, T, c);
        free(T);
        if (bad) return 1;
        for (int64_t i = 0; i < C3; i++) if (isn(ph[i])) ph[i] = NOPH;
        if (soft) { if (rdsoft(x, "m.u8", 1, nc, lc, c, mk) || rdsoft(x, "see.u8", 1, nc, lc, c, se) || rdsoft(x, "n.i8", 3, nc, lc, c, nv)) return 1; }
        else rdbox(x, "m.u8", 1, nc, lc, c, mk), rdbox(x, "see.u8", 1, nc, lc, c, se), rdbox(x, "n.i8", 3, nc, lc, c, nv);
    }
    double d[3] = {0}, m = 0;
    const int other = !q && SCANNER > 0 && ru(&r) < SCANNER;
    for (int64_t i = 0; i < C3; i++) {
        if (ph[i] > NOPH / 2 && mk[i] & M_PAP && !(mk[i] & (M_MISSING | M_FLAKE))) { np++, m += ph[i]; for (int a = 0; a < 3; a++) d[a] += (int8_t)nv[3 * i + a] / 127.; }
    }
    if (np < C3 / 20) return 1;
    const float mean = (float)rint(m / (double)np);
    for (int64_t i = 0; i < C3; i++) if (ph[i] > NOPH / 2) ph[i] -= mean;
    for (int64_t i = 0; i < 3 * C3; i++) nv[i] ^= 128;
    for (int a = 0; a < 2; a++) w->ax[4 * b + a] = G->ax[a] + G->ax[2 + a] * (double)lo[0] - (double)lo[1 + a], w->ax[4 * b + 2 + a] = G->ax[2 + a];
    for (int a = 0; a < 3; a++) w->dir[3 * b + a] = d[a] / (double)np, w->lo[3 * b + a] = ((double)lo[a] + (double)(GE - 1) / 2 - (double)(x->n[a] - 1) / 2) * GUM / WUM;
    if (G->pk) {
        if (pk_read(G->pk, "ct", lo, e, w->ct + b * GE * GE * GE) || (LOOK && pk_read(G->pk, "wide", (int64_t[]){0, 0, 0}, (int64_t[]){GW, GW, GW}, w->wd + b * GW * GW * GW))) die("cannot read", x->path);
        if (other) rescan(w->ct + b * GE * GE * GE, GE, &r);
        return 0;
    }
    if (soft) { if (rdsoft(x, "ct.u8", 1, x->n, lo, e, w->ct + b * GE * GE * GE)) return 1; } else rdbox(x, "ct.u8", 1, x->n, lo, e, w->ct + b * GE * GE * GE);
    if (other) rescan(w->ct + b * GE * GE * GE, GE, &r);
    if (LOOK) rdbox(x, "wide.u8", 1, (int64_t[]){GW, GW, GW}, (int64_t[]){0, 0, 0}, (int64_t[]){GW, GW, GW}, w->wd + b * GW * GW * GW);
    return 0;
}
static double GDIR[3 * 64];   /* the normals' mean of the windows on the card, for pen */
/* a use of crop b: its turn, stretch, place, greys and unreadable places, all in numbers. p [NG], str [6]: strides of the crop's and the wide look's axes, gain [125], pen [2] */
/* --out 1: the net is told the way outwards. A window's coarse cells [OG]^3 each get the unit vector away from the scroll's axis, in the window's own axes, and a 1; without an axis, nothing. The turns are then asked to rise outwards, where they
   else count in either direction */
enum { OG = 8 };
static int OUTW, OUTS = 1;   /* OUTS 0: told, but the turns may still count in either direction */
static double OUTJ = 1500, OUTN = .1;   /* the axis is moved by so many um (a deviation, along y and x): it is known by hand or by a fit; and so many windows are not told */
static float *OUTV;   /* [B][4][OG]^3 */
static double outside(const double ax[4], const double q[3], double v[3])   /* away from the axis at a place, not yet of length 1 -> its length */
{
    v[0] = 0, v[1] = q[1] - ax[0] - ax[2] * q[0], v[2] = q[2] - ax[1] - ax[3] * q[0];
    return sqrt(v[1] * v[1] + v[2] * v[2]) + 1e-9;
}
static void outcells(const double ax[4], const int *pm, const double p0[3], const double d[3], double side, float *o)   /* window voxel i lies at p0 + d i along the picture's axis pm */
{
    for (int64_t i = 0; i < OG * OG * OG; i++) {
        const double c[3] = {(double)(i / (OG * OG)), (double)(i / OG % OG), (double)(i % OG)};
        double q[3], v[3];
        for (int a = 0; a < 3; a++) q[pm[a]] = p0[a] + d[a] * ((c[a] + .5) * side / OG - .5);
        const double l = outside(ax, q, v);
        for (int a = 0; a < 3; a++) o[a * OG * OG * OG + i] = (float)((d[a] < 0 ? -v[pm[a]] : v[pm[a]]) / l);
        o[3 * OG * OG * OG + i] = 1;
    }
}
static void gdraw(const crop_ *w, int64_t b, uint64_t seed, int aug, double conv_, float *p, int32_t *str, float *gain, float *pen)
{
    uint64_t r = seed;
    memset(p, 0, 4 * NG);
    int fl = aug ? (int)(rn(&r) & 7) : 0;
    const int *pm = PM[aug && PERM ? rn(&r) % 6 : 0], g = aug && GREY;
    double ax[4], p3[3], d3[3];
    int told = OUTW && OUTV && aug && !isnan(w->ax[4 * b]) && ru(&r) >= OUTN;
    if (OUTW && OUTV && aug) memset(OUTV + 4 * b * OG * OG * OG, 0, 16 * OG * OG * OG);
    if (told) {
        for (int a = 0; a < 2; a++) ax[a] = w->ax[4 * b + a] + OUTJ / GUM * sqrt(-2 * log(1 - ru(&r))) * cos(2 * M_PI * ru(&r)), ax[2 + a] = w->ax[4 * b + 2 + a];
    }
    double s = aug ? SLO * pow(SHI / SLO, ru(&r)) : 1;
    if ((double)(S - 1) / s > (double)(GE - 2)) s = GE < S + 2 ? 1 : (double)(S - 1) / (double)(GE - 2);
    const double st = 1 / s, ext = (double)(S - 1) * st, dW = (double)(GW - 1) / 2;
    const int64_t es[3] = {GE * GE, GE, 1}, ws[3] = {GW * GW, GW, 1};
    const int cx = aug && ru(&r) < CUT ? (int)(rn(&r) % 3) : -1, ce = (int)(rn(&r) & 1);
    const double cn = floor(ru(&r) * (double)S / 3);
    bwin pw = {.pen = pen};
    for (int a = 0; a < 3; a++) {
        const int f = fl >> a & 1;
        const double room = (double)(GE - 1) - ext, at = aug ? ru(&r) * room * .999 : floor(room / 2), o = st == 1 ? floor(at) : at, p0 = f ? o + ext : o, d = f ? -st : st;
        p3[a] = p0, d3[a] = d;
        p[G_P + a] = (float)p0, p[G_D + a] = (float)d, str[a] = (int32_t)es[pm[a]], str[3 + a] = (int32_t)ws[pm[a]];
        p[G_CP + a] = (float)((p0 + d * (CE - 1) / 2 + .5) / CE - .5), p[G_CD + a] = (float)d;   /* a cell's middle, in the crop's cells */
        const double mid = (o + ext / 2 - (double)(GE - 1) / 2) * GUM / WUM + w->lo[3 * b + pm[a]] + dW;   /* the wide look about the window's middle */
        p[G_DW + a] = (float)d, p[G_PW + a] = (float)(mid - d * (double)(LOOK - 1) / 2);
        p[G_LO + a] = (float)(cx == a && !ce ? cn : -1e6), p[G_HI + a] = (float)(cx == a && ce ? (double)S - cn : 1e6);
        pw.dir[a] = f ? -w->dir[3 * b + pm[a]] : w->dir[3 * b + pm[a]];
    }
    if (told) outcells(ax, pm, p3, d3, (double)S, OUTV + 4 * b * OG * OG * OG);
    signpen(&pw, conv_), memcpy(GDIR + 3 * b, pw.dir, sizeof pw.dir);
    if (told && OUTS) pen[0] = 0, pen[1] = 1e3f;
    p[G_GM] = (float)(g ? exp((ru(&r) - .5) * .6) : 1), p[G_NS] = (float)(g && ru(&r) < .6 ? ru(&r) * 7 : 0);
    const double sl = g && ru(&r) < .4 ? ru(&r) * .25 : 0;
    for (int i = 0; i < 125; i++) gain[i] = (float)(1 + sl * 2 * (ru(&r) - .5));
    const double lo_ = HLO / GUM, hi_ = HHI / GUM, mean = (pow(hi_, 3) - pow(lo_, 3)) / 3 / log(hi_ / lo_) * 4.19, want = HOT * (double)S3 / mean;
    int nb = aug ? (int)want + (ru(&r) < want - floor(want)) : 0;
    for (int k = 0; k < KB; k++) {
        float *v = p + G_BL + 10 * k;
        for (int a = 0; a < 3; a++) v[a] = -1e6f, v[3 + a] = 1;
        if (k >= nb) continue;
        const double h0 = lo_ * pow(hi_ / lo_, ru(&r));
        for (int a = 0; a < 3; a++) v[a] = (float)(ru(&r) * (double)S), v[3 + a] = (float)(h0 * exp((ru(&r) - .5) * .6));
        v[6 + rn(&r) % 3] = 1, v[9] = (float)(3 + 9 * ru(&r));
    }
    p[G_NR] = 1e6f;
    if (aug && GNEAR > 0 && ru(&r) < GNEAR) {   /* (the last of the draws: without it all others are the same) */
        const double h = (double)S / 2, hi = NHI > 0 && NHI / GUM < h ? NHI / GUM : h, lo = NLO / GUM < hi ? NLO / GUM : hi, R = lo * pow(hi / lo, ru(&r));
        for (int a = 0; a < 3; a++) p[G_NC + a] = (float)(R + ru(&r) * (2 * (h - R)));
        p[G_NR] = (float)R, p[G_NO] = (float)(rn(&r) & 1);
    }
}
/* even in [0, 1): the program's own random field (its seed is part of the program's text: another each step would be another program each step) moved on, modulo 1, by three planes of random numbers that come with the
   step, [3][B][n][n]; which: another field, the planes in another order */
static void planes(float *o, int64_t B, int64_t n, uint64_t seed) { uint64_t r = seed; for (int64_t i = 0; i < 3 * B * n * n; i++) o[i] = (float)(rn(&r) >> 40) * 0x1p-24f; }
static nt grand(nt T, int64_t B, int64_t n, int which)
{
    nt u = nt_rand(5, (int64_t[]){B, 8, n, n, n}, 77 + (uint64_t)which);
    for (int a = 0; a < 3; a++) {
        int64_t s[5] = {B, 1, n, n, n};
        s[2 + a] = 1;
        const int k = (a + which) % 3;
        u = nt_add(u, nt_reshape(nt_slice(T, (int64_t[]){k, 0, 0, 0}, (int64_t[]){k + 1, B, n, n}), 5, s));
    }
    return nt_min(nt_sub(u, nt_floor(u)), nt_const(1 - 0x1p-24));
}
#define COL(k) nt_reshape(nt_slice(P, (int64_t[]){0, k}, (int64_t[]){B, (k) + 1}), 5, (int64_t[]){B, 1, 1, 1, 1})
/* 0, 1 .. n - 1 along axis 2 + a, times step, and of the eight voxels folded together this one's own */
static nt along(int a, int64_t n, int fold)
{
    int64_t s[5] = {1, 1, 1, 1, 1};
    s[2 + a] = n;
    nt i = nt_reshape(nt_cast(nt_arange(n), NT_F32), 5, s);
    if (!fold) return i;
    float bit[8];
    for (int k = 0; k < 8; k++) bit[k] = (float)(k >> (2 - a) & 1);
    return nt_add(nt_muls(i, 2), nt_reshape(nt_input(NT_F32, 1, (int64_t[]){8}, bit), 5, (int64_t[]){1, 8, 1, 1, 1}));
}
static nt clampn(nt x, double lo, double hi) { return nt_min(nt_max(x, nt_const(lo)), nt_const(hi)); }
static nt firsts(nt x) { const int64_t c = CE / 2; if (c == 1) return cut(x, 1, 0, 1); const int k[3] = {(int)c, (int)c, (int)c}; nt y = nt_pixel_unshuffle(cut(x, 1, 0, 1), k); return cut(y, 1, 0, 1); }   /* a cell's first voxel */
/* a folded view of W voxels a side of crops of E: at p0 + d i */
static nt view(nt src, nt P, nt I, int64_t B, int64_t E, int64_t W, int kp, int kd, int ks, nt T, int which, int jit, nt *fg)
{
    const int64_t sh[5] = {B, 8, W / 2, W / 2, W / 2}, b1[5] = {B, 1, 1, 1, 1};
    nt u = jit ? grand(T, B, W / 2, which) : nt_const(.5), idx = nt_const(0), in = nt_const(1);
    nt base = nt_reshape(nt_mul(nt_arange(B), nt_input(NT_I32, 0, nullptr, &(int32_t){(int32_t)(E * E * E)})), 5, b1);
    for (int a = 0; a < 3; a++) {
        nt p = nt_add(COL(kp + a), nt_mul(along(a, W / 2, 1), COL(kd + a)));
        if (jit) { nt f = nt_muls(u, a == 0 ? 1 : a == 1 ? 256 : 65536); p = nt_add(p, nt_muls(a ? nt_sub(f, nt_floor(f)) : f, .999)); } else p = nt_adds(p, .5);   /* (24 random bits serve the three axes; .999: a whole place stays itself, rounded or not) */
        in = nt_mul(in, nt_mul(nt_cast(nt_ge(p, nt_const(0)), NT_F32), nt_cast(nt_lt(p, nt_const((double)E)), NT_F32)));
        nt i = nt_mul(nt_cast(clampn(p, 0, (double)(E - 1)), NT_I32), nt_reshape(nt_slice(I, (int64_t[]){0, ks + a}, (int64_t[]){B, ks + a + 1}), 5, b1));
        idx = a ? nt_add(idx, i) : nt_add(base, i);
    }
    nt v = nt_mul(nt_cast(nt_gather(src, nt_expand(idx, 5, sh)), NT_F32), in);
    *fg = nt_cast(nt_gt(v, nt_const(0)), NT_F32);
    return v;
}
static nt normed(nt x, nt fg, nt *ms)   /* by its voxels > 0, as cube.c's stats */
{
    nt n = nt_adds(sm(fg), 1e-6), y = nt_mul(nt_adds(x, -128), fg), m = nt_div(sm(y), n), d = nt_mul(nt_sub(y, m), fg), g = nt_rsqrt(nt_max(nt_div(sm(nt_square(d)), n), nt_const(1e-12)));
    if (ms) *ms = nt_concat(2, (nt[]){nt_adds(m, 128), g}, 1);
    return nt_mul(d, g);
}
static nt round8(nt x) { return nt_floor(clampn(nt_adds(x, .5), 1, 255)); }
static nt ball(nt P, int64_t B, int k, int64_t n, double step, double at)   /* 1 inside ball k, falling to 0 over its rim, on a grid of n a side at at + step i voxels */
{
    nt d = nt_const(0);
    for (int a = 0; a < 3; a++) d = nt_add(d, nt_square(nt_div(nt_sub(nt_adds(nt_muls(along(a, n, 0), step), at), COL(G_BL + 10 * k + a)), COL(G_BL + 10 * k + 3 + a))));
    return clampn(nt_muls(nt_sub(nt_const(1), d), 8), 0, 1);
}
static nt nearby(nt P, int64_t B, int64_t n, double step, double at)   /* the same for --near's ball; 1 everywhere where there is none */
{
    nt d = nt_const(0);
    for (int a = 0; a < 3; a++) d = nt_add(d, nt_square(nt_div(nt_sub(nt_adds(nt_muls(along(a, n, 0), step), at), COL(G_NC + a)), COL(G_NR))));
    return clampn(nt_muls(nt_sub(nt_const(1), d), 8), 0, 1);
}
static nt within(nt P, int64_t B, int64_t n, double step, double at, nt fg)   /* the side cut off */
{
    for (int a = 0; a < 3; a++) { nt i = nt_adds(nt_muls(along(a, n, 1), step), at); fg = nt_mul(fg, nt_mul(nt_cast(nt_ge(i, COL(G_LO + a)), NT_F32), nt_cast(nt_lt(i, COL(G_HI + a)), NT_F32))); }
    return fg;
}
static nt gauss(nt T, int64_t B, int64_t h) { return nt_mul(nt_sqrt(nt_muls(nt_log(nt_sub(nt_const(1), grand(T, B, h, 1))), -2)), nt_cos(nt_muls(grand(T, B, h, 2), 2 * M_PI))); }
/* whole numbers 0 .. 255, 0 where there is nothing, held as bytes between the passes that make a window (as floats a window of 1024^3 took 4 GB a pass, and eight of them); *fg from them, not a field of its own */
static nt bytes(nt x, nt *fg, nt *u) { *u = nt_cast(x, NT_U8), x = nt_cast(*u, NT_F32), *fg = nt_cast(nt_gt(x, nt_const(0)), NT_F32); return x; }
static nt pooled(nt x, int k, int s, int p) { return nt_avg_pool(x, (int[]){k, k, k}, (int[]){s, s, s}, (int[]){p, p, p}); }
static gwin gmake(const crop_ *w, const crop_ *w2, int64_t B, const float *par_, const int32_t *str, const float *gain, const float *rnd, int aug)   /* rnd: planes() of S / 2 and then of the wide look's half side; w2: other boxes' crops for --near, or null */
{
    const int64_t h = S / 2, E3 = GE * GE * GE, C3 = GC * GC * GC, cs[5] = {B, 1, H, H, H}, c6[5] = {B, 6, H, H, H}, b1[5] = {B, 1, 1, 1, 1};
    nt P = nt_input(NT_F32, 2, (int64_t[]){B, NG}, par_), I = nt_input(NT_I32, 2, (int64_t[]){B, 6}, str), gm = COL(G_GM), ga = {0}, hot = nt_const(0), kind = nt_const(0);
    gwin o = {0};
    nt T = aug ? nt_input_ref(NT_F32, 4, (int64_t[]){3, B, h, h}, rnd) : nt_const(0), Tw = aug && LOOK ? nt_input_ref(NT_F32, 4, (int64_t[]){3, B, LOOK / 2, LOOK / 2}, rnd + 3 * B * h * h) : nt_const(0);
    nt fg, x = view(nt_input_ref(NT_U8, 1, (int64_t[]){B * E3}, w->ct), P, I, B, GE, S, G_P, G_D, 0, T, 0, aug, &fg);
    const int nr = aug && GNEAR > 0;
    if (nr) {   /* before greys, noise and damage: these go over both alike. The other box comes in over the ball's rim, nothing at once */
        nt e = nearby(P, B, h, 2, .5), no = COL(G_NO), f2;
        if (w2) { nt y = view(nt_input_ref(NT_U8, 1, (int64_t[]){B * E3}, w2->ct), P, I, B, GE, S, G_P, G_D, 0, T, 0, aug, &f2); e = nt_where(nt_gt(no, nt_const(.5)), e, nt_cast(nt_gt(e, nt_const(.5)), NT_F32)), x = nt_add(nt_mul(x, e), nt_mul(nt_mul(y, no), nt_sub(nt_const(1), e))); }
        else x = nt_mul(x, nt_cast(nt_gt(e, nt_const(.5)), NT_F32));
        x = bytes(nt_floor(nt_adds(x, .5)), &fg, &o.u);
    }
    if (aug) {
        const int64_t f3[3] = {h, h, h};
        fg = within(P, B, h, 1, 0, fg);
        ga = gauss(T, B, h);
        nt gn = nt_upsample_linear(nt_input(NT_F32, 5, (int64_t[]){B, 1, 5, 5, 5}, gain), f3, 1);
        if (GREY) x = nt_add(nt_mul(nt_muls(nt_exp(nt_mul(nt_log(nt_muls(nt_max(x, nt_const(1)), 1. / 255)), gm)), 255), gn), nt_mul(ga, COL(G_NS)));
        x = bytes(nt_mul(round8(x), fg), &fg, &o.u);
    } else o.u = nt_cast(x, NT_U8);
    /* labels: cells by the nearest of the crop's, the turn between eight of them where they are one sheet */
    nt near_ = nt_const(0), c0 = nt_const(0), f[3], sa[3], base = nt_reshape(nt_mul(nt_arange(B), nt_input(NT_I32, 0, nullptr, &(int32_t){(int32_t)C3})), 5, b1);
    float cs3[3 * 64];   /* strides of the crop's cells along the window's axes */
    for (int64_t b = 0; b < B; b++) for (int a = 0; a < 3; a++) cs3[3 * b + a] = (float)(str[6 * b + a] == 1 ? 1 : str[6 * b + a] == (int32_t)GE ? GC : GC * GC);
    nt Q = nt_cast(nt_input(NT_F32, 2, (int64_t[]){B, 3}, cs3), NT_I32);
    for (int a = 0; a < 3; a++) {
        sa[a] = nt_reshape(nt_slice(Q, (int64_t[]){0, a}, (int64_t[]){B, a + 1}), 5, b1);
        nt p = clampn(nt_add(COL(G_CP + a), nt_mul(along(a, H, 0), COL(G_CD + a))), 0, (double)(GC - 1)), l = nt_min(nt_floor(p), nt_const((double)(GC - 2)));
        f[a] = nt_sub(p, l);
        nt i = nt_mul(nt_cast(nt_adds(p, .5), NT_I32), sa[a]), j = nt_mul(nt_cast(l, NT_I32), sa[a]);
        near_ = a ? nt_add(near_, i) : nt_add(base, i), c0 = a ? nt_add(c0, j) : nt_add(base, j);
    }
    near_ = nt_expand(near_, 5, cs), c0 = nt_expand(c0, 5, cs);
    nt ph = nt_input_ref(NT_F32, 1, (int64_t[]){B * C3}, w->ph), v0 = nt_gather(ph, near_), v = nt_const(0), ok = nt_const(1);
    for (int k = 0; k < 8; k++) {
        nt at_ = c0, wt = nt_const(1);
        for (int a = 0; a < 3; a++) { const int on = k >> (2 - a) & 1; if (on) at_ = nt_add(at_, sa[a]); wt = nt_mul(wt, on ? f[a] : nt_sub(nt_const(1), f[a])); }
        nt t = nt_gather(ph, at_);
        ok = nt_mul(ok, nt_cast(nt_le(nt_abs(nt_sub(t, v0)), nt_const(.6)), NT_F32)), v = nt_add(v, nt_mul(wt, t));
    }
    v = nt_where(nt_gt(ok, nt_const(.5)), v, v0);
    float lut[4][256];
    for (int m = 0; m < 256; m++) {
        const int pap = m & M_PAP && !(m & M_MISSING);
        lut[0][m] = !(m & M_FLAKE), lut[1][m] = (float)pap, lut[2][m] = (float)(pap ? (m & (M_IN | M_OUT) ? TOUCH : 1) * (m & M_CRUSHED ? .5 : 1) : GAP), lut[3][m] = (float)(pap && m & M_CRUSHED);
    }
    nt mk = nt_cast(nt_gather(nt_input_ref(NT_U8, 1, (int64_t[]){B * C3}, w->mk), near_), NT_I32), see = nt_muls(nt_cast(nt_gather(nt_input_ref(NT_U8, 1, (int64_t[]){B * C3}, w->see), near_), NT_F32), 1. / 255), L[4];
    for (int k = 0; k < 4; k++) L[k] = nt_gather(nt_input(NT_F32, 1, (int64_t[]){256}, lut[k]), mk);
    nt seen = nr ? nt_mul(firsts(fg), nt_cast(nt_gt(nearby(P, B, H, CE, (double)(CE - 1) / 2), nt_const(.999)), NT_F32)) : firsts(fg), has = nt_mul(L[0], nt_cast(nt_gt(v0, nt_const(NOPH / 2)), NT_F32)), hs = nt_mul(has, seen), fr = nt_sub(v, nt_floor(nt_adds(v, .5)));
    float pb[256];
    for (int m = 0; m < 256; m++) pb[m] = (float)!(m & M_PAP);
    nt nopap = nt_gather(nt_input(NT_F32, 1, (int64_t[]){256}, pb), mk);
    o.l.t = nt_mul(v, has), o.l.ts = L[1], o.l.ww = nt_mul(nt_mul(hs, see), L[2]), o.l.wb = nt_mul(seen, nt_max(has, nopap));
    o.l.tb = nt_mul(nt_mul(L[1], has), nt_exp(nt_muls(nt_square(nt_muls(fr, 1 / .15)), -1)));
    o.pap = nt_mul(nt_mul(hs, L[1]), nt_cast(nt_gt(see, nt_const(31.5 / 255)), NT_F32)), o.crk = L[3];
    /* the normals: n of the crop's axes, turned as the window is; n n' */
    nt nv = nt_input_ref(NT_U8, 1, (int64_t[]){3 * B * C3}, w->nv), n3 = nt_mul(near_, nt_input(NT_I32, 0, nullptr, &(int32_t){3})), nn[3], ll = nt_const(0);
    for (int a = 0; a < 3; a++) {
        int32_t ax[64];
        for (int64_t b = 0; b < B; b++) ax[b] = str[6 * b + a] == 1 ? 2 : str[6 * b + a] == (int32_t)GE ? 1 : 0;
        nt g = nt_adds(nt_cast(nt_gather(nv, nt_add(n3, nt_reshape(nt_input(NT_I32, 1, (int64_t[]){B}, ax), 5, b1))), NT_F32), -128);
        nn[a] = nt_mul(g, nt_where(nt_lt(COL(G_D + a), nt_const(0)), nt_const(-1), nt_const(1))), ll = nt_add(ll, nt_square(nn[a]));
    }
    nt il = nt_recip(nt_max(ll, nt_const(4000)));   /* (127^2 for a normal; far less: none there, or a packed box's rounding of none) */
    static const int QA[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
    o.nn = nt_concat(3, nn, 1);
    nt qq[6];
    for (int k = 0; k < 6; k++) qq[k] = nt_mul(nt_mul(nn[QA[k][0]], nn[QA[k][1]]), il);
    o.l.q = nt_reshape(nt_concat(6, qq, 1), 5, c6), o.l.wq = nt_mul(nt_mul(nt_mul(hs, L[1]), see), nt_cast(nt_gt(ll, nt_const(4000)), NT_F32));
    if (WAY > 0) {   /* the fibres' way: round the scroll on a sheet's inner side, along the scroll on its outer one, both in the sheet. The scroll's axis is the box's z, which is good to a few degrees where the roll leans little;
                         no answer where the sheet lies across the axis, nor within .06 of the sheet's middle, where the two layers meet, nor at what cannot be read */
        float zx[3 * 64];
        for (int64_t b = 0; b < B; b++) for (int a = 0; a < 3; a++) zx[3 * b + a] = (float)(str[6 * b + a] == (int32_t)(GE * GE));
        nt Z = nt_input(NT_F32, 2, (int64_t[]){B, 3}, zx), z[3], c = nt_const(0), il2 = nt_sqrt(il), vv[3], in = nt_cast(nt_lt(fr, nt_const(0)), NT_F32), ff[6];
        for (int a = 0; a < 3; a++) z[a] = nt_reshape(nt_slice(Z, (int64_t[]){0, a}, (int64_t[]){B, a + 1}), 5, b1), c = nt_add(c, nt_mul(nt_mul(nn[a], il2), z[a]));
        nt up = nt_sub(nt_const(1), nt_square(c)), iu = nt_recip(nt_max(up, nt_const(.05)));
        for (int a = 0; a < 3; a++) vv[a] = nt_sub(z[a], nt_mul(c, nt_mul(nn[a], il2)));
        for (int k = 0; k < 6; k++) {
            nt v2 = nt_mul(nt_mul(vv[QA[k][0]], vv[QA[k][1]]), iu), u2 = nt_sub(nt_sub(nt_const(k < 3), qq[k]), v2);
            ff[k] = nt_add(nt_mul(in, u2), nt_mul(nt_sub(nt_const(1), in), v2));
        }
        o.l.f = nt_reshape(nt_concat(6, ff, 1), 5, c6), o.l.wf = nt_mul(o.l.wq, nt_mul(nt_cast(nt_gt(up, nt_const(.25)), NT_F32), nt_cast(nt_gt(nt_abs(fr), nt_const(.06)), NT_F32)));
    }
    if (aug && HOT > 0) {   /* what cannot be read: 1 one grey and noise, 2 smeared, 3 the gaps filled to papyrus' grey */
        nt cu = firsts(x), np = nt_adds(sm(o.pap), 1e-3), gp = nt_div(sm(nt_mul(cu, o.pap)), np), gb = nt_div(sm(nt_mul(cu, seen)), nt_adds(sm(seen), 1e-3));
        nt mx = pooled(pooled(nt_mean(x, 2u, 1), 8, 8, 0), 3, 1, 1), mf = pooled(pooled(nt_mean(fg, 2u, 1), 8, 8, 0), 3, 1, 1), bl = nt_upsample_linear(nt_div(mx, nt_adds(mf, 1e-3)), (int64_t[]){h, h, h}, 0);
        const double want = HOT * (double)S3 / ((pow(HHI, 3) - pow(HLO, 3)) / 3 / log(HHI / HLO) * 4.19 / pow(GUM, 3));
        const int nb = want + 1 > KB ? KB : (int)want + 1;
        for (int k = 0; k < nb; k++) {
            nt e = ball(P, B, k, h, 2, .5), n = nt_mul(ga, COL(G_BL + 10 * k + 9)), k1 = COL(G_BL + 10 * k + 6), k2 = COL(G_BL + 10 * k + 7), k3 = COL(G_BL + 10 * k + 8);
            nt y = nt_add(nt_mul(k1, nt_add(gb, n)), nt_add(nt_mul(k2, nt_add(bl, nt_muls(n, .3))), nt_mul(k3, nt_max(x, nt_add(gp, n)))));
            x = nt_mul(round8(nt_add(x, nt_mul(e, nt_sub(y, x)))), fg);
            nt in = nt_mul(nt_cast(nt_gt(ball(P, B, k, H, CE, 0), nt_const(.5)), NT_F32), seen);
            hot = nt_max(hot, in), kind = nt_where(nt_gt(in, nt_const(.5)), nt_add(k1, nt_add(nt_muls(k2, 2), nt_muls(k3, 3))), kind);
        }
        x = bytes(x, &fg, &o.u);
        o.l.ww = nt_mul(o.l.ww, nt_adds(nt_muls(hot, HOTW - 1), 1)), o.l.wb = nt_mul(o.l.wb, nt_adds(nt_muls(hot, -.75), 1)), o.l.wq = nt_mul(o.l.wq, nt_adds(nt_muls(hot, -.5), 1));
        if (WAY > 0) o.l.wf = nt_mul(o.l.wf, nt_sub(nt_const(1), hot));
    }
    o.hot = nt_expand(kind, 5, cs), o.fg = fg, o.r = x, o.x = normed(x, fg, &o.ms);
    if (LOOK) {
        const double R = WUM / GUM, at_ = (double)(S - 1) / 2 - R * (double)(LOOK - 1) / 2;
        nt fw, y = view(nt_input_ref(NT_U8, 1, (int64_t[]){B * GW * GW * GW}, w->wd), P, I, B, GW, LOOK, G_PW, G_DW, 3, Tw, 0, aug, &fw);
        if (aug) fw = within(P, B, LOOK / 2, R, at_, fw), y = nt_mul(y, fw);
        if (aug && GREY) y = nt_mul(round8(nt_muls(nt_exp(nt_mul(nt_log(nt_muls(nt_max(y, nt_const(1)), 1. / 255)), gm)), 255)), fw);
        if (aug && HOT > 0) {
            nt gb = nt_div(sm(y), nt_adds(sm(fw), 1e-3)), n = gauss(Tw, B, LOOK / 2);
            for (int k = 0; k < KB; k++) { nt e = nt_cast(nt_gt(ball(P, B, k, LOOK / 2, 2 * R, at_ + R / 2), nt_const(0)), NT_F32); y = nt_add(y, nt_mul(e, nt_sub(nt_mul(nt_add(gb, nt_mul(n, COL(G_BL + 10 * k + 9))), fw), y))); }
        }
        o.rw = y, o.fw = fw, o.xw = normed(y, fw, &o.mw);
    }
    return o;
}
/* The windows are made by a program of their own and stay on the card as bytes, for the net's program to read: made within the net's step they would be kept as floats until its backward pass (34 GB instead of 27 at
   1024^3). ~: not in a checkpoint. q as 1 + 127 (q + 1), the weights in 1/40, the rest in 1/255 */
typedef struct { nt x, xw, ms, mw, t, lab; } gkeep;
static gkeep gkept(int64_t B)
{
    static gkeep k;
    static int had;
    if (!had) {
        const int64_t h = S / 2, w = LOOK / 2;
        had = 1, k.x = nt_state_dt("~x", NT_U8, 5, (int64_t[]){B, 8, h, h, h}), k.ms = nt_state("~ms", 2, (int64_t[]){B, 2}), k.t = nt_state("~t", 5, (int64_t[]){B, 1, H, H, H}), k.lab = nt_state_dt("~lab", NT_U8, 5, (int64_t[]){B, WAY > 0 ? 18 : 11, H, H, H});
        if (LOOK) k.xw = nt_state_dt("~xw", NT_U8, 5, (int64_t[]){B, 8, w, w, w}), k.mw = nt_state("~mw", 2, (int64_t[]){B, 2});
    }
    return k;
}
static void gstep(const crop_ *w, const crop_ *w2, int64_t B, const float *p, const int32_t *str, const float *gain, const float *rnd)
{
    const gkeep k = gkept(B);
    nt_step_begin();
    const gwin g = gmake(w, w2, B, p, str, gain, rnd, 1);
    nt_assign(k.x, g.u), nt_assign(k.ms, nt_reshape(g.ms, 2, (int64_t[]){B, 2})), nt_assign(k.t, g.l.t);
    nt by = nt_muls(nt_concat(4, (nt[]){g.l.wb, g.l.wq, g.l.ts, g.l.tb}, 1), 255);
    nt all[5] = {nt_muls(g.l.ww, 40), by, nt_adds(nt_muls(g.l.q, 127), 128)};
    if (WAY > 0) all[3] = nt_muls(g.l.wf, 255), all[4] = nt_adds(nt_muls(g.l.f, 127), 128);
    nt_assign(k.lab, nt_cast(nt_adds(nt_min(nt_concat(WAY > 0 ? 5 : 3, all, 1), nt_const(255)), .5), NT_U8));
    if (LOOK) nt_assign(k.xw, nt_cast(nt_adds(g.rw, .5), NT_U8)), nt_assign(k.mw, nt_reshape(g.mw, 2, (int64_t[]){B, 2}));
    nt_step_end_async();   /* (the host builds the net's step meanwhile, which waits for it; w lives until that one is done) */
}
/* --keep: the windows on the card turned where they lie, for another step: two axes swapped and one mirrored, by op 0 .. 8 (a program each), the normals' products and pen with them. The same scan, damage and greys */
static void gturn(int64_t B, int op, double conv_, float *pen)
{
    static const int SW[3][2] = {{0, 1}, {0, 2}, {1, 2}}, QS[3][6] = {{1, 0, 2, 3, 5, 4}, {2, 1, 0, 5, 4, 3}, {0, 2, 1, 4, 3, 5}}, QF[3][3] = {{1, 1, 0}, {1, 0, 1}, {0, 1, 1}};   /* q: zz yy xx zy zx yx; which change sign when an axis is mirrored */
    const int a = SW[op % 3][0], b = SW[op % 3][1], f = op / 3;
    const gkeep k = gkept(B);
    int p[8] = {0, 1, 2, 3, 4, 5, 6, 7}, p5[5] = {0, 1, 2, 3, 4};
    p[1 + a] = 1 + b, p[1 + b] = 1 + a, p[4 + a] = 4 + b, p[4 + b] = 4 + a, p5[2 + a] = 2 + b, p5[2 + b] = 2 + a;
    nt_step_begin();
    for (int w = 0; w < (LOOK ? 2 : 1); w++) {   /* a folded window: its eight channels are the last bit of z, y and x */
        nt x = w ? k.xw : k.x;
        const int64_t h = (w ? LOOK : S) / 2;
        nt_assign(x, nt_reshape(nt_flip(nt_permute(nt_reshape(x, 7, (int64_t[]){B, 2, 2, 2, h, h, h}), p), 1u << (1 + f) | 1u << (4 + f)), 5, (int64_t[]){B, 8, h, h, h}));
    }
    nt_assign(k.t, nt_flip(nt_permute(k.t, p5), 1u << (2 + f)));
    nt l = nt_flip(nt_permute(k.lab, p5), 1u << (2 + f)), c[14] = {cut(l, 1, 0, 5)};
    if (WAY > 0) c[7] = cut(l, 1, 11, 12);
    for (int w = 0; w < (WAY > 0 ? 2 : 1); w++) for (int i = 0; i < 6; i++) {   /* n n', f f' */
        nt q = cut(l, 1, 5 + 7 * w + QS[op % 3][i], 6 + 7 * w + QS[op % 3][i]);
        c[1 + 7 * w + i] = i > 2 && QF[f][i - 3] ? nt_cast(nt_sub(nt_const(256), nt_max(nt_cast(q, NT_F32), nt_const(1))), NT_U8) : q;
    }
    nt_assign(k.lab, nt_concat(WAY > 0 ? 14 : 7, c, 1)), nt_step_end();
    for (int64_t i = 0; i < B; i++) {
        double *d = GDIR + 3 * i;
        const double t = d[a];
        d[a] = d[b], d[b] = t, d[f] = -d[f];
        bwin pw = {.pen = pen + 2 * i};
        memcpy(pw.dir, d, sizeof pw.dir), signpen(&pw, conv_);
    }
}
static fold gfold(nt x, nt ms, int64_t B)
{
    nt m = nt_reshape(ms, 5, (int64_t[]){B, 2, 1, 1, 1}), v = nt_cast(x, NT_F32), fg = nt_cast(nt_gt(v, nt_const(0)), NT_F32);
    return (fold){nt_mul(nt_mul(nt_sub(v, cut(m, 1, 0, 1)), cut(m, 1, 1, 2)), fg), fg};
}
static blab glab(int64_t B)
{
    const gkeep k = gkept(B);
    nt l = nt_cast(k.lab, NT_F32);
    return (blab){k.t, nt_muls(cut(l, 1, 0, 1), 1. / 40), nt_muls(cut(l, 1, 1, 2), 1. / 255), nt_muls(cut(l, 1, 2, 3), 1. / 255), nt_muls(cut(l, 1, 3, 4), 1. / 255), nt_muls(cut(l, 1, 4, 5), 1. / 255), nt_adds(nt_muls(cut(l, 1, 5, 11), 1. / 127), -128. / 127), WAY > 0 ? nt_muls(cut(l, 1, 11, 12), 1. / 255) : l, WAY > 0 ? nt_adds(nt_muls(cut(l, 1, 12, 18), 1. / 127), -128. / 127) : l};
}
