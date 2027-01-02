// madeground: which made windows are to be drawn for a net's lessons, and pieces marked real or made for a critic (docs/sheet.md, docs/next.md).
//   plan LIST DIR OUT.jobs --n 1200 --from 16 --guide .5,3 [--off 1] [--decoys 1] [--seed 1]   LIST, DIR: as `sheet train` has them; only its banks for learning. OUT.jobs for `sheet make`: a real scan A by lot (every window that is fit for it alike), the ink of a window of another scroll B by lot, and a guidance
//                                                by lot between the two numbers, even in its logarithm; --off: how strongly it is led away from A's own ink (X or X:B), the same for all. FROM may be several, by lot. --decoys 1: the strokes of a third window, by lot, as decoys for `sheet make --keep`. OUT.tsv: what each one is
//   alike OUT.jobs OUT.win                       the same scans A as they are, for `sheet cut`: the real side of a critic's lessons
//   mark IN.raw OUT.raw real|made                the pieces with their maps overwritten by one word, so that `flat2d` learns to tell real from made: 0 real, 1 made
//   split IN.raw OUT.raw FROM TO                 some of the pieces
// FLAT2D: max's program. Nothing of a scroll that an ink net is judged on may stand in LIST: this program refuses those of docs/next.md by name.
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#define RB "rb"
#else
#define RB "r"
#endif
enum { P = 640, NL = 32, CH = 5, A = P * P, REC = A * (NL + CH), BMAX = 64 };
static const char *shut[] = {"0841", "0009B", "1667", "0500P2", "0172", "0846A", "0846B", "PARIS4", "0332", "0343", "1218", "0175A"};
typedef struct { char key[128], scroll[64]; int no, ni, *on, *ink; } Bank;
static uint64_t seed;
static uint64_t rnd(void) { uint64_t z = (seed += 0x9e3779b97f4a7c15u); z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9u; z = (z ^ z >> 27) * 0x94d049bb133111ebu; return z ^ z >> 31; }
static double u01(void) { return (double)(rnd() >> 11) * 0x1p-53; }
static int die(const char *a, const char *b) { fprintf(stderr, "madeground: %s %s\n", a, b); exit(1); }
static const char *opt(int c, char **v, const char *k, const char *d) { for (int i = 0; i + 1 < c; i++) if (!strcmp(v[i], k)) return v[i + 1]; return d; }
static FILE *op(const char *f, const char *m) { FILE *h = fopen(f, m); if (!h) die("cannot open", f); return h; }
static int plan(int c, char **v) {
    if (c < 3) die("plan", "LIST DIR OUT.jobs ..");
    static Bank B[BMAX]; static uint8_t r[4 * A]; int nb = 0, n = atoi(opt(c, v, "--n", "1200")), nf = 0, tot = 0, I[BMAX], ni = 0; char from[256], *fr[16], l[1024], f[2048]; double g0, g1;
    snprintf(from, sizeof from, "%s", opt(c, v, "--from", "16")); for (char *t = strtok(from, ","); t && nf < 16; t = strtok(NULL, ",")) fr[nf++] = t;
    if (sscanf(opt(c, v, "--guide", "1,1"), "%lf,%lf", &g0, &g1) != 2 || g0 <= 0) die("--guide", "LOW,HIGH"); seed = strtoull(opt(c, v, "--seed", "1"), NULL, 10); const char *off = opt(c, v, "--off", "0"), *prog = getenv("FLAT2D"); int dec = strcmp(opt(c, v, "--decoys", "0"), "0"); if (!prog) die("FLAT2D", "is not set");
    FILE *h = op(v[0], "r");
    while (fgets(l, sizeof l, h)) {
        char kind[32], wt[32], big[64]; if (nb == BMAX) die("too many banks in", v[0]); Bank *b = &B[nb]; if (sscanf(l, "%127s %31s %31s %63s", b->key, kind, wt, b->scroll) < 4 || strcmp(kind, "train")) continue;
        int k = 0; for (; b->scroll[k]; k++) big[k] = (char)toupper((unsigned char)b->scroll[k]); big[k] = 0;
        for (size_t i = 0; i < sizeof shut / sizeof *shut; i++) if (strstr(big, shut[i])) die("closed to made ground:", b->scroll);
        snprintf(f, sizeof f, "%s/%s.nop", v[1], b->key); FILE *q = fopen(f, "rb"); uint8_t *nop = calloc(65536, 1); if (q) { fread(nop, 1, 65536, q); fclose(q); }
        snprintf(f, sizeof f, "%s show %s/%s", prog, v[1], b->key); FILE *s = popen(f, RB); if (!s) die("cannot run", f); int w = 0; size_t got; b->on = calloc(65536, sizeof(int)); b->ink = calloc(65536, sizeof(int));
        for (; (got = fread(r, 1, sizeof r, s)) == sizeof r && w < 65536; w++) { int kn = 0, in = 0; for (int i = 0; i < A; i++) { int x = r[A + i], y = r[2 * A + i], z = r[3 * A + i]; if (x && y && z) kn++, in += x + y + z >= 384; }   // 384: the readers' mean at .5
            if (nop[w]) continue; if (kn > .9 * A) b->on[b->no++] = w; if (kn > .8 * A && in > .04 * A) b->ink[b->ni++] = w; }
        if (pclose(s) || got || !w) die("not read:", f); free(nop); printf("%s: %d windows, %d to draw on, %d with ink to take\n", b->key, w, b->no, b->ni); fflush(stdout); tot += b->no; nb++;
    }
    fclose(h); for (int i = 0; i < nb; i++) if (B[i].ni >= 5) I[ni++] = i;
    if (!tot || ni < 2) die("no windows in", v[0]);
    snprintf(f, sizeof f, "%s", v[2]); char *e = strrchr(f, '.'); if (e) *e = 0; strcat(f, ".tsv"); FILE *o = op(v[2], "wb"), *t = op(f, "wb"); fprintf(t, "i\ta\tb\tfrom\tguide\n");
    for (int i = 0; i < n; i++) {
        int k = (int)(u01() * tot), x = 0; while (k >= B[x].no) k -= B[x++].no;
        int y[2]; char q[512]; for (int d = 0; d < 1 + dec; d++) { int any = 0; for (int j = 0; j < ni; j++) any |= strcmp(B[I[j]].scroll, B[x].scroll) != 0; if (!any) die("no other scroll's ink for", B[x].scroll); do y[d] = I[(int)(u01() * ni)]; while (!strcmp(B[y[d]].scroll, B[x].scroll)); }
        Bank *b = &B[y[0]]; int m = snprintf(q, sizeof q, "%s@%d", b->key, b->ink[(int)(u01() * b->ni)]); if (dec) { b = &B[y[1]]; snprintf(q + m, sizeof q - (size_t)m, "+%s@%d", b->key, b->ink[(int)(u01() * b->ni)]); }
        double g = g0 * exp(u01() * log(g1 / g0)); const char *w = fr[(int)(u01() * nf)];
        fprintf(o, "%s@%d %s own %s %.3f:%s 0 0 %d\n", B[x].key, B[x].on[k], q, w, g, off, 1000 + i); fprintf(t, "%d\t%s@%d\t%s\t%s\t%.3f\n", i, B[x].key, B[x].on[k], q, w, g);
    }
    if (fclose(o) || fclose(t)) die("not written:", v[2]); printf("%d jobs; ink from %d banks\n", n, ni); return 0;
}
static int pieces(int c, char **v, int mk) {   // mark and split
    static uint8_t b[REC]; if (c < (mk ? 3 : 4)) die(mk ? "mark" : "split", "IN OUT .."); FILE *f = op(v[0], "rb"), *o = op(v[1], "wb"); int made = mk && !strcmp(v[2], "made"); long n = 0, i = mk ? 0 : atol(v[2]), j = mk ? -1 : atol(v[3]); size_t g;
    if (mk && !made && strcmp(v[2], "real")) die("neither real nor made:", v[2]);
    for (long k = 0; j < 0 || k < j; k++) {
        if (!(g = fread(b, 1, REC, f)) && j < 0) break; if (g != REC) die("a piece is short in", v[0]); if (k < i) continue;
        if (mk) { uint8_t *m = b + A * NL; for (int p = 0; p < A; p++) { int s = m[3 * A + p] > 0; for (int q = 0; q < 3; q++) m[q * A + p] = (uint8_t)(s ? made ? 255 : 1 : 0); m[4 * A + p] = (uint8_t)(s ? 1 + made : 0); } }
        if (fwrite(b, 1, REC, o) != REC) die("cannot write", v[1]); n++;
    }
    fclose(f); if (fclose(o)) die("cannot write", v[1]); printf("%ld pieces%s%s\n", n, mk ? " marked " : "", mk ? v[2] : ""); return 0;
}
int main(int c, char **v) {
    if (c > 4 && !strcmp(v[1], "plan")) return plan(c - 2, v + 2);
    if (c > 3 && !strcmp(v[1], "alike")) { char l[4096], a[256]; FILE *f = op(v[2], "r"), *o = op(v[3], "wb"); while (fgets(l, sizeof l, f)) if (sscanf(l, "%255s", a) == 1) fprintf(o, "%s\n", a); fclose(f); return fclose(o) != 0; }
    if (c > 4 && (!strcmp(v[1], "mark") || !strcmp(v[1], "split"))) return pieces(c - 2, v + 2, v[1][0] == 'm');
    fprintf(stderr, "madeground plan LIST DIR OUT.jobs .. | alike JOBS WIN | mark IN OUT real|made | split IN OUT FROM TO\n"); return 2;
}
