/* script.c: Greek text to the pen strokes of a papyrus strip (docs/text.md). No net, no card: the first stage of text -> ink.

     script lay TEXT OUTDIR [--style NAME[:W],NAME[:W].. --seed N --verse 0|1 --KEY V ..]      the text in columns: strip.txt, letters.tsv, strokes.f32
     script draw DIR OUT.u8 [--um 18.724 --org Y,X --n NY,NX --what ink|lines --threads N]     the strokes as a picture, any window of it: the same bytes whatever the window. Rows, columns; 0 none .. 255 ink
     script tei EDITION.xml verse|prose OUTDIR                                                an edition of the Perseus library as texts: odyssey-BB.txt, or Diogenes Laertius 10 as epicurus.txt (tools/text/texts.sh)
     script say TEXT                                                                          the text as it will be written, and how it was read

   TEXT: Beta Code (mh=nin a)/eide qea/) or Unicode, told apart by themselves, a mixture too. A line of it is a verse, or a part of prose; an empty line ends a paragraph (a paragraphos is drawn under the line where it ends).
   "REF<tab>text": REF goes into letters.tsv. Lines that begin with # are passed over.
   Written as at the time: capitals, no accents or breathings, lunate sigma, iota beside its vowel (adscript), no gaps between words, no apostrophes; prose is parted at line ends between syllables.
   KEY: a column of data/text/hands.tsv: height width gap line col cgap rows slant lean pen contrast nib shape wobble bob tilt hand feet.  Lengths in mm; feet (0 if the table has no such column): the share of free uprights that stand on a foot. Several styles: the weighted mean of their measures.
   The strip: x runs with the writing from the strip's left end, y down from the papyrus' upper edge, mm. Everything follows from the text, the style and the seed. */
#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define PI 3.14159265358979323846
[[noreturn]] static void die(const char *a, const char *b) { fprintf(stderr, "script: %s%s%s\n", a, b ? ": " : "", b ? b : ""); exit(1); }
static int AC; static char **AV;
static const char *opt(const char *k, const char *d) { for (int i = 1; i + 1 < AC; i++) if (!strcmp(AV[i], k)) return AV[i + 1]; return d; }
static double optd(const char *k, double d) { const char *s = opt(k, nullptr); return s ? atof(s) : d; }
static void *grow(void *p, size_t n) { p = realloc(p, n ? n : 1); if (!p) die("no memory", nullptr); return p; }

/* random numbers as functions of what they are for */
static uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu; return x ^ x >> 31; }
static uint64_t h2(uint64_t s, uint64_t a) { return mix(s + 0x9e3779b97f4a7c15u * (a + 1)); }
static double uni(uint64_t h) { return ((double)(mix(h ^ 0x5bd1e995) >> 11) + .5) * 0x1p-53; }
static double nrm(uint64_t h) { return sqrt(-2 * log(uni(h))) * cos(2 * PI * uni(h + 0x1234567)); }
static double lim(double v, double m) { return v > m ? m : v < -m ? -m : v; }

/* ---- the letters ---- */
enum { NL = 24, MAXV = 32, MAXS = 12, MAXP = 16 };
static const char *const GREEK[NL] = {"Α", "Β", "Γ", "Δ", "Ε", "Ζ", "Η", "Θ", "Ι", "Κ", "Λ", "Μ", "Ν", "Ξ", "Ο", "Π", "Ρ", "Ϲ", "Τ", "Υ", "Φ", "Χ", "Ψ", "Ω"};
static const char BETA[] = "ABGDEZHQIKLMNCOPRSTUFXYW";
typedef struct { double share, w; int ns, np[MAXS]; double p[MAXS][MAXP][2]; } shape;
static struct { int nv; shape v[MAXV]; } LET[NL];
static void letters_load(const char *path, int rest)   /* rest: only letters that have no form yet */
{
    int had[NL];
    for (int k = 0; k < NL; k++) had[k] = rest && LET[k].nv;
    FILE *f = fopen(path, "rb");
    char l[8192];
    if (!f) die("no letters (--letters FILE)", path);
    while (fgets(l, sizeof l, f)) {
        if (l[0] == '#' || l[0] == '\n' || l[0] == '\r') continue;
        int k = 0, n = 0, var;
        while (k < NL && strncmp(l, GREEK[k], strlen(GREEK[k]))) k++;
        if (k == NL) die("no such letter", l);
        if (had[k]) continue;
        if (LET[k].nv == MAXV) die("too many forms of a letter", l);
        shape *s = &LET[k].v[LET[k].nv++];
        *s = (shape){0};
        if (sscanf(l + strlen(GREEK[k]), "%d %lf %lf :%n", &var, &s->share, &s->w, &n) != 3 || !n) die("cannot read", l);
        char *p = l + strlen(GREEK[k]) + n;
        for (s->ns = 1;;) {
            while (*p == ' ' || *p == '|') { if (*p == '|' && ++s->ns > MAXS) die("too many strokes", l); p++; }
            double x, y; int m = 0;
            if (sscanf(p, "%lf,%lf%n", &x, &y, &m) != 2) break;
            int *c = &s->np[s->ns - 1];
            if (*c == MAXP) die("too many points", l);
            s->p[s->ns - 1][*c][0] = x, s->p[s->ns - 1][(*c)++][1] = y, p += m;
        }
    }
    fclose(f);
}

/* ---- the text ---- */
enum { SPACE = -1, STOP = -2, END = -3, PARA = -4 };   /* a word's end; the end of a clause; of a line of the file; of a paragraph */
typedef struct { int16_t c; int32_t ref; } sym;
static sym *TX; static int NTX; static char (*REF)[16]; static int NREF;
static void put(int c)
{
    if (c < 0 && (!NTX || (TX[NTX - 1].c < 0 && TX[NTX - 1].c <= c))) return;   /* of several ends in a row the strongest stays */
    if (c < 0 && TX[NTX - 1].c < 0) { TX[NTX - 1].c = (int16_t)c; return; }
    if ((NTX & 4095) == 0) TX = grow(TX, (size_t)(NTX + 4096) * sizeof *TX);
    TX[NTX++] = (sym){(int16_t)c, NREF - 1};
}
enum { al, be, ga, de, ep, ze, et, th, io, ka, la, mu, nu, xi, om, pi, rh, si, ta, up, ph, ch, ps, oo };
/* a code point's letter, and whether an iota goes with it; -1: none */
static int greek(uint32_t u, int *iota)
{
    static const signed char low[0x3d0 - 0x386] = {   /* U+0386 .. U+03CF, 0: none, else the letter + 1 */
        [0] = al + 1, [2] = ep + 1, [3] = et + 1, [4] = io + 1, [6] = om + 1, [8] = up + 1, [9] = oo + 1, [10] = io + 1, [0x3aa - 0x386] = io + 1, [0x3ab - 0x386] = up + 1, [0x3ac - 0x386] = al + 1, [0x3ad - 0x386] = ep + 1, [0x3ae - 0x386] = et + 1,
        [0x3af - 0x386] = io + 1, [0x3b0 - 0x386] = up + 1, [0x3ca - 0x386] = io + 1, [0x3cb - 0x386] = up + 1, [0x3cc - 0x386] = om + 1, [0x3cd - 0x386] = up + 1, [0x3ce - 0x386] = oo + 1};
    *iota = 0;
    for (int b = 0x391; b <= 0x3b1; b += 0x20) if (u >= (uint32_t)b && u <= (uint32_t)b + 24) { const int k = (int)u - b; return k < 17 ? k : k == 17 ? si : k - 1; }   /* (rho, final sigma, sigma ..) */
    if (u >= 0x386 && u < 0x3d0) return low[u - 0x386] - 1;
    if (u == 0x3f2 || u == 0x3f9) return si;
    if (u == 0x3d0) return be;
    if (u == 0x3d1) return th;
    if (u == 0x3d5) return ph;
    if (u < 0x1f00 || u > 0x1fff) return -1;
    static const signed char blk[16] = {al, ep, et, io, om, up, oo, -1, al, et, oo, al, et, io, up, oo};
    const int b = (int)(u >> 4 & 15), q = (int)(u & 15);
    if (b == 7) { static const signed char v[14] = {al, al, ep, ep, et, et, io, io, om, om, up, up, oo, oo}; return q < 14 ? v[q] : -1; }
    if (b == 14 && (q == 4 || q == 5 || q == 12)) return rh;
    if (b == 12 && (q == 8 || q == 9)) return ep;
    if (b == 15 && (q == 8 || q == 9)) return om;
    if (q >= 13 || (b >= 11 && (q == 0 && b == 12)) || (b == 11 && q > 12)) { if (b == 11 || b == 12 || b == 13 || b == 14 || b == 15) return -1; }
    if ((b >= 8 && b <= 10) || ((b == 11 || b == 12 || b == 15) && (q == 2 || q == 3 || q == 4 || q == 7 || q == 12))) *iota = 1;
    return blk[b];
}
static int BETACODE, UNICODE_;
static void text_load(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) die("no text", path);
    char *l = nullptr; size_t room = 0;
    for (int c, empty = 0;;) {
        size_t n = 0;
        while ((c = fgetc(f)) != EOF && c != '\n') { if (n + 2 > room) l = grow(l, room = 2 * n + 256); l[n++] = (char)c; }
        if (c == EOF && !n) break;
        if (!l) l = grow(nullptr, room = 256);
        l[n] = 0;
        char *p = l, *t;
        if ((uint8_t)p[0] == 0xef && (uint8_t)p[1] == 0xbb) p += 3;
        if (*p == '#') continue;
        if (!p[strspn(p, " \t\r")]) { if (!empty) put(PARA); empty = 1; continue; }
        empty = 0;
        REF = grow(REF, (size_t)(NREF + 1) * 16), REF[NREF][0] = 0;
        if ((t = strchr(p, '\t')) && t - p < 15) { memcpy(REF[NREF], p, (size_t)(t - p)), REF[NREF][t - p] = 0, p = t + 1; }
        NREF++;
        for (; *p; p++) {
            const uint8_t b = (uint8_t)*p;
            if (b < 0x80) {
                const char *q = isalpha(b) ? strchr(BETA, toupper(b)) : nullptr;
                if (q) put((int)(q - BETA)), BETACODE++;
                else if (b == '|') put(io);
                else if (b == ' ') put(SPACE);
                else if (b == '.' || b == ':' || b == ';' || b == ',') put(b == ',' ? SPACE : STOP);
                continue;   /* accents, breathings, the capital's *, apostrophes, digits (sigma's three forms), brackets */
            }
            const int k = b >= 0xf0 ? 3 : b >= 0xe0 ? 2 : 1;
            uint32_t u = b & (0x3fu >> k);
            for (int i = 0; i < k && p[1]; i++) u = u << 6 | (*++p & 0x3f);
            int it, g = greek(u, &it);
            if (g >= 0) { put(g), UNICODE_++; if (it) put(io); }
            else if (u == 0x345) put(io);
            else if (u == 0x387 || u == 0xb7 || u == 0x37e) put(STOP);
            else if (u == 0x2013 || u == 0x2014) put(SPACE);
        }
        put(END);
        if (c == EOF) break;
    }
    fclose(f), free(l);
    if (!NTX) die("no Greek in", path);
}
static int vowel(int c) { return c == al || c == ep || c == et || c == io || c == om || c == up || c == oo; }
/* may a line end before letter i of a run of letters (gaps between words taken out)? a[]: the letters */
static int cut_ok(const sym *a, int n, int i)
{
    if (i <= 0 || i >= n) return i == n;
    const int c = a[i].c, b = a[i - 1].c;
    if (vowel(c)) {   /* not inside a diphthong, nor between a consonant and its vowel */
        if (!vowel(b)) return 0;
        if (c == io) return !(b == al || b == ep || b == om || b == up || b == et || b == oo);
        if (c == up) return !(b == al || b == ep || b == om || b == et);
        return 1;
    }
    int j = i;
    while (j < n && !vowel(a[j].c)) j++;
    if (j == n) return 0;
    const int m = j - i;   /* consonants that would begin the next line */
    if (vowel(b)) {   /* all of the cluster goes on: only if a word can begin so */
        if (m == 1) return 1;
        const int d = a[i + 1].c;
        if (c == d) return 0;
        if ((d == la || d == rh) && (c == be || c == ga || c == de || c == th || c == ka || c == pi || c == ta || c == ph || c == ch)) return m == 2;
        if (c == si && (d == ta || d == pi || d == ka || d == ch || d == th || d == ph || d == mu)) return 1;
        return m == 2 && ((c == pi && d == ta) || (c == ka && d == ta) || (c == mu && d == nu) || (c == ph && d == th) || (c == ch && d == th) || (c == ga && d == nu) || (c == th && d == nu) || (c == pi && d == nu));
    }
    /* b is a consonant that stays behind: only where the two could not go on together, and b closes a syllable */
    if (i < 2 || !vowel(a[i - 2].c) || m > 2) return 0;
    if (b == la || b == rh || b == mu || b == nu || b == ga || b == c) return !(b == mu && c == nu) && !(b == ga && c == nu);
    return b == pi && c == ph ? 1 : (b == ta && c == th) || (b == ka && c == ch);
}

/* ---- the measures of a hand ---- */
enum { HEIGHT, WIDTH, GAP, LINE, COL, CGAP, ROWS, SLANT, LEAN, PEN, CONTRAST, NIB, SHAPE, WOBBLE, BOB, TILT, HAND, FEET, NK };
static const char *const KEY[NK] = {"height", "width", "gap", "line", "col", "cgap", "rows", "slant", "lean", "pen", "contrast", "nib", "shape", "wobble", "bob", "tilt", "hand", "feet"};
static void style_load(const char *path, const char *names, double v[NK])
{
    FILE *f = fopen(path, "rb");
    char l[4096]; int c[NK], head = 0; double tot = 0;
    if (!f) die("no table of hands (--hands FILE)", path);
    for (int i = 0; i < NK; i++) v[i] = 0;
    char want[32][64]; double w[32]; int nw = 0, got[32] = {0};
    for (const char *p = names; *p && nw < 32;) {
        size_t n = strcspn(p, ",:");
        if (n > 63) die("a style's name is too long", p);
        memcpy(want[nw], p, n), want[nw][n] = 0, w[nw] = 1, p += n;
        if (*p == ':') w[nw] = strtod(p + 1, (char **)&p);
        if (*p == ',') p++;
        nw++;
    }
    while (fgets(l, sizeof l, f)) {
        if (l[0] == '#' || l[0] == '\n' || l[0] == '\r') continue;
        char *col[64]; int n = 0;
        l[strcspn(l, "\r\n")] = 0;
        for (char *p = l; n < 64; p++) { col[n++] = p; p += strcspn(p, "\t"); if (!*p) break; *p = 0; }
        if (!head) { for (int k = 0; k < NK; k++) { c[k] = -1; for (int i = 0; i < n; i++) if (!strcmp(col[i], KEY[k])) c[k] = i; if (c[k] < 0 && k != FEET) die("the table of hands has no column", KEY[k]); } head = 1; continue; }
        for (int j = 0; j < nw; j++) if (!strcmp(want[j], col[0])) { got[j] = 1, tot += w[j]; for (int k = 0; k < NK; k++) { if (c[k] < 0) continue; if (c[k] >= n) die("a short line for", col[0]); const double q = atof(col[c[k]]); if (k == HAND) { if (!v[k] || w[j] * 2 > tot) v[k] = q; } else v[k] += w[j] * q; } }
    }
    fclose(f);
    for (int j = 0; j < nw; j++) if (!got[j]) die("no such hand in the table", want[j]);
    for (int k = 0; k < NK; k++) if (k != HAND) v[k] /= tot;
    for (int k = 0; k < NK; k++) { char q[32]; snprintf(q, sizeof q, "--%s", KEY[k]); v[k] = optd(q, v[k]); }
}

/* ---- laying out, and the strokes ---- */
static float *ST; static size_t NST, RST;   /* strokes: letter, n, then n times x, y, half width; mm */
static void st_put(float v) { if (NST == RST) ST = grow(ST, (RST = 2 * RST + 65536) * 4); ST[NST++] = v; }
/* which form of a letter this hand uses: one it likes, now and then another */
static double LIKE = .85;   /* how often the form is the hand's own; a scribe's traced letters: 0, all of them are theirs */
static int form_of(int c, uint64_t hand, uint64_t tok)
{
    double t = 0, like = uni(h2(hand, 1000 + (uint64_t)c)), one = uni(h2(tok, 77));
    for (int i = 0; i < LET[c].nv; i++) t += LET[c].v[i].share;
    double q = (one < LIKE ? like : uni(h2(tok, 78))) * t;
    for (int i = 0; i < LET[c].nv; i++) if ((q -= LET[c].v[i].share) <= 0) return i;
    return LET[c].nv - 1;
}
typedef struct { double x, y, h, w, rot, gain; } place;   /* the foot line's left end, mm; the letter's height and the unit's width, mm */
static void letter_draw(int id, int c, int f, const double v[NK], uint64_t hand, uint64_t tok, place q, double box[4])
{
    const shape *s = &LET[c].v[f];
    const double sl = tan(v[SLANT] * PI / 180), nib = v[NIB] * PI / 180;
    box[0] = box[1] = 1e9, box[2] = box[3] = -1e9;
    for (int k = 0; k < s->ns; k++) {
        const int n = s->np[k];
        if (!n) continue;
        double p[MAXP + 2][2];
        for (int i = 0; i < n; i++) {   /* a point moves by the hand and by this one letter; the key is its place, so joints hold */
            const double x0 = s->p[k][i][0], y0 = s->p[k][i][1];
            const uint64_t key = (uint64_t)(llround(x0 * 100) + 500) * 4096 + (uint64_t)(llround(y0 * 100) + 500) + ((uint64_t)c << 40) + ((uint64_t)f << 48);
            double x = x0 + v[SHAPE] * lim(nrm(h2(hand, 2 * key)), 2.2) + v[WOBBLE] * lim(nrm(h2(tok, 2 * key)), 2.2);
            double y = y0 + v[SHAPE] * lim(nrm(h2(hand, 2 * key + 1)), 2.2) + v[WOBBLE] * lim(nrm(h2(tok, 2 * key + 1)), 2.2);
            x = x * q.w, y = y * q.h, x += sl * y;
            p[i][0] = q.x + x * cos(q.rot) - y * sin(q.rot), p[i][1] = q.y - (x * sin(q.rot) + y * cos(q.rot));
        }
        if (n == 2) {   /* a straight stroke bends a little */
            const double dx = p[1][0] - p[0][0], dy = p[1][1] - p[0][1], b = .03 * lim(nrm(h2(tok, 900 + (uint64_t)k)) + nrm(h2(hand, 900 + (uint64_t)k + 10 * (uint64_t)c)), 2.5);
            p[2][0] = p[1][0], p[2][1] = p[1][1], p[1][0] = p[0][0] + .5 * dx - b * dy, p[1][1] = p[0][1] + .5 * dy + b * dx;
        }
        const int m = n == 2 ? 3 : n;
        double len = 0;
        for (int i = 0; i + 1 < m; i++) len += hypot(p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1]);
        const size_t at = NST;
        int cnt = 0;
        double run = 0, lx = 0, ly = 0;
        st_put((float)id), st_put(0);
        for (int i = 0; i + 1 < m; i++) {
            const double *a = p[i ? i - 1 : 0], *b = p[i], *d = p[i + 1], *e = p[i + 2 < m ? i + 2 : i + 1];
            const int steps = 2 + (int)(hypot(d[0] - b[0], d[1] - b[1]) / .05);
            for (int j = i ? 1 : 0; j <= steps; j++) {
                const double t = (double)j / steps, t2 = t * t, t3 = t2 * t;
                double o[2], g[2];
                for (int z = 0; z < 2; z++) {
                    const double m0 = .5 * (d[z] - a[z]), m1 = .5 * (e[z] - b[z]);
                    o[z] = (2 * t3 - 3 * t2 + 1) * b[z] + (t3 - 2 * t2 + t) * m0 + (3 * t2 - 2 * t3) * d[z] + (t3 - t2) * m1;
                    g[z] = (6 * t2 - 6 * t) * b[z] + (3 * t2 - 4 * t + 1) * m0 + (6 * t - 6 * t2) * d[z] + (3 * t2 - 2 * t) * m1;
                }
                if (cnt) run += hypot(o[0] - lx, o[1] - ly);
                lx = o[0], ly = o[1];
                const double u = run / (len > 0 ? len : 1), di = atan2(-g[1], g[0]), edge = fabs(sin(di - nib));
                double r = .5 * v[PEN] * q.gain * (1 - v[CONTRAST] * (1 - edge));
                r *= 1 + .12 * (u < .12 ? 1 - u / .12 : 0) - .15 * (u > .8 ? (u - .8) / .2 : 0);   /* the pen is set down full and lifted */
                st_put((float)o[0]), st_put((float)o[1]), st_put((float)r), cnt++;
                if (o[0] - r < box[0]) box[0] = o[0] - r;
                if (o[1] - r < box[1]) box[1] = o[1] - r;
                if (o[0] + r > box[2]) box[2] = o[0] + r;
                if (o[1] + r > box[3]) box[3] = o[1] + r;
            }
        }
        ST[at + 1] = (float)cnt;
        /* a foot under an upright that ends free on the foot line: a short level stroke, most of it to the left */
        for (int z = 0; z < 2 && v[FEET] > 0; z++) {
            const double *e0 = s->p[k][z ? 0 : s->np[k] - 1], *e1 = s->p[k][z ? 1 : s->np[k] - 2], up = fabs(e1[1] - e0[1]) * q.h, side = fabs(e1[0] - e0[0]) * q.w;
            int held = e0[1] > .14 || e0[1] < -.5 || side > .4 * up || uni(h2(hand, 7000 + 64 * (uint64_t)c + 2 * (uint64_t)k + (uint64_t)z)) + .25 * (uni(h2(tok, 7100 + 2 * (uint64_t)k + (uint64_t)z)) - .5) > v[FEET];
            for (int i = 0; i < s->ns && !held; i++) for (int t = 0; t < s->np[i] && i != k; t++) held |= hypot(s->p[i][t][0] - e0[0], s->p[i][t][1] - e0[1]) < .12;
            if (held) continue;
            const double *o = p[z ? 0 : m - 1], a = q.h * (.26 + .05 * lim(nrm(h2(tok, 7200 + (uint64_t)k)), 2)), b = .1 * q.h, r = .45 * v[PEN] * q.gain;
            const int c2 = 9;
            st_put((float)id), st_put((float)c2);
            for (int i = 0; i < c2; i++) {
                const double t = (double)i / (c2 - 1), x = o[0] - a + t * (a + b), y = o[1] + .03 * q.h * (1 - t) - (x - o[0]) * sin(q.rot);
                st_put((float)x), st_put((float)y), st_put((float)r);
                box[0] = fmin(box[0], x - r), box[1] = fmin(box[1], y - r), box[2] = fmax(box[2], x + r), box[3] = fmax(box[3], y + r);
            }
        }
    }
}
static double slow(uint64_t s, double t) { const double i = floor(t), f = t - i, w = f * f * (3 - 2 * f); return (1 - w) * nrm(h2(s, (uint64_t)(int64_t)i + 99)) + w * nrm(h2(s, (uint64_t)(int64_t)i + 100)); }   /* noise that changes over a unit of t */

typedef struct { int a, n, para; double w; } row;   /* its letters in LT, and whether a paragraphos goes under it */
static int cmd_lay(void)
{
    if (AC < 4) die("lay TEXT OUTDIR", nullptr);
    double v[NK];
    const char *style = opt("--style", "plain"), *out = AV[3];
    const uint64_t seed = strtoull(opt("--seed", "1"), nullptr, 10);
    const int verse = (int)optd("--verse", 0);
    const char *lf = opt("--letters", nullptr), *lb = "data/text/letters.txt";   /* a scribe's own letters; those that are missing come from ours */
    if (lf) letters_load(lf, 0);
    letters_load(lb, 1);
    LIKE = optd("--like", lf ? 0 : .85);
    for (int k = 0; k < NL; k++) if (!LET[k].nv) die("no form of the letter", GREEK[k]);
    style_load(opt("--hands", "data/text/hands.tsv"), style, v);
    text_load(AV[2]);
    const uint64_t hand = h2(0x6e61, (uint64_t)v[HAND]), sd = h2(0x736565, seed);
    /* letters alone, each with what follows it */
    sym *a = grow(nullptr, (size_t)NTX * sizeof *a);
    int8_t *after = grow(nullptr, (size_t)NTX);
    int n = 0;
    for (int i = 0; i < NTX; i++) if (TX[i].c >= 0) a[n] = TX[i], after[n++] = 0; else if (n) after[n - 1] = (int8_t)TX[i].c;
    /* a letter's advance: its form's width, the gap, a little chance */
    double *adv = grow(nullptr, (size_t)n * sizeof *adv);
    for (int i = 0; i < n; i++) {
        const uint64_t tok = h2(sd, (uint64_t)i);
        const int f = form_of(a[i].c, hand, tok);
        double g = v[GAP] * (1 + .25 * lim(nrm(h2(tok, 5)), 2)) * v[HEIGHT];
        if (after[i] <= STOP) g += .25 * v[HEIGHT];   /* a little room at the end of a clause */
        adv[i] = LET[a[i].c].v[f].w * v[HEIGHT] * v[WIDTH] * (1 + .04 * lim(nrm(h2(tok, 6)), 2)) + g;
    }
    row *r = nullptr; int nr = 0;
    for (int i = 0; i < n;) {
        int e = i; double w = 0;
        if (verse) { while (e < n && after[e] > END) w += adv[e++]; if (e < n) w += adv[e++]; }
        else {   /* prose: the break nearest to the column's width */
            int best = -1; double bw = 0, bd = 1e9; int j = i;
            for (double x = 0; j < n; j++) {
                x += adv[j];
                const int para = after[j] == PARA;
                if (para || cut_ok(a + i, n - i, j + 1 - i)) { const double d = x < v[COL] ? v[COL] - x : 1.3 * (x - v[COL]); if (para && x <= v[COL] * 1.06) { best = j + 1, bw = x; break; } if (d < bd) bd = d, best = j + 1, bw = x; }
                if (x > v[COL] * 1.15 && best > 0) break;
            }
            e = best > 0 ? best : n, w = bw;
        }
        r = grow(r, (size_t)(nr + 1) * sizeof *r);
        r[nr++] = (row){i, e - i, after[e - 1] == PARA, w}, i = e;
    }
    /* columns */
    mkdir(out, 0755);
    char p[1200];
    snprintf(p, sizeof p, "%s/letters.tsv", out);
    FILE *L = fopen(p, "wb");
    if (!L) die("cannot write", p);
    fprintf(L, "n\tletter\tbeta\tref\tcolumn\trow\tplace\tx0\ty0\tx1\ty1\tform\n");
    const int rows = (int)lround(v[ROWS]), nc = (nr + rows - 1) / rows;
    const double top = optd("--top", 20), foot = optd("--foot", 22), side = optd("--margin", 15), H = optd("--sheet", top + foot + v[HEIGHT] + (rows - 1) * v[LINE]);
    double x = side, tiltr = v[TILT] * PI / 180;
    for (int c = 0; c < nc; c++) {
        const int r0 = c * rows, r1 = r0 + rows < nr ? r0 + rows : nr;
        double cw = v[COL];
        if (verse) { cw = 0; for (int i = r0; i < r1; i++) if (r[i].w > cw) cw = r[i].w; }
        const uint64_t cs = h2(sd, 1u << 30 | (uint64_t)c);
        const double ty = top + v[HEIGHT] + .4 * lim(nrm(h2(cs, 1)), 2);
        for (int i = r0; i < r1; i++) {
            const int k = i - r0;
            const uint64_t rs = h2(cs, 100 + (uint64_t)k);
            const double y = ty + k * v[LINE] + .06 * v[LINE] * lim(nrm(h2(rs, 1)), 2) * .5 + .15 * slow(h2(cs, 3), k / 5.);
            /* the column leans back as it goes down; the margin wanders a little */
            double xx = x - k * v[LINE] * tan(v[LEAN] * PI / 180) + .25 * lim(nrm(h2(rs, 2)), 2) + .4 * slow(h2(cs, 4), k / 6.);
            const double sq = verse ? 1 : (r[i].para && r[i].w < .9 * v[COL]) ? 1 : lim(v[COL] / r[i].w - 1, .06) + 1;   /* prose: letters a little closer or wider to fill the line */
            const double x0 = xx;
            for (int j = 0; j < r[i].n; j++) {
                const int id = r[i].a + j, ch = a[id].c;
                const uint64_t tok = h2(sd, (uint64_t)id);
                const int f = form_of(ch, hand, tok);
                place q = {xx, y - (xx - x0) * tan(tiltr) + v[BOB] * (.6 * nrm(h2(tok, 7)) + .8 * slow(h2(rs, 5), j / 6.)), v[HEIGHT] * (1 + .045 * lim(nrm(h2(tok, 8)), 2)), v[HEIGHT] * v[WIDTH] * sqrt(sq) * (1 + .045 * lim(nrm(h2(tok, 9)), 2)),
                    .025 * lim(nrm(h2(tok, 10)), 2), 1 + .08 * lim(nrm(h2(tok, 11)), 2)};
                double b[4];
                letter_draw(id, ch, f, v, hand, tok, q, b);
                fprintf(L, "%d\t%s\t%c\t%s\t%d\t%d\t%d\t%.3f\t%.3f\t%.3f\t%.3f\t%d\n", id, GREEK[ch], BETA[ch], a[id].ref >= 0 && REF[a[id].ref][0] ? REF[a[id].ref] : "-", c + 1, k + 1, j + 1, b[0], b[1], b[2], b[3], f + 1);
                xx += adv[id] * sq;
            }
            if (r[i].para && i + 1 < nr) {   /* paragraphos: a short bar between the lines, at the margin */
                const double yy = y + .42 * (v[LINE] - v[HEIGHT]), len = 2.2 * v[HEIGHT], b0 = x0 - .5 * v[HEIGHT];
                const int m = 2 + (int)(len / .05);
                st_put(-1), st_put((float)m);
                for (int j = 0; j < m; j++) { const double u = (double)j / (m - 1); st_put((float)(b0 + u * len)), st_put((float)(yy + .05 * slow(h2(rs, 8), 3 * u))), st_put((float)(.45 * v[PEN])); }
                fprintf(L, "-1\t-\t-\t-\t%d\t%d\t0\t%.3f\t%.3f\t%.3f\t%.3f\t0\n", c + 1, k + 1, b0, yy - .5 * v[PEN], b0 + len, yy + .5 * v[PEN]);
            }
        }
        x += cw + v[CGAP] + .3 * lim(nrm(h2(cs, 2)), 2);
    }
    fclose(L);
    const double W = x - v[CGAP] + side;
    snprintf(p, sizeof p, "%s/strokes.f32", out);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(ST, 4, NST, f) != NST || fclose(f)) die("cannot write", p);
    snprintf(p, sizeof p, "%s/strip.txt", out);
    if (!(f = fopen(p, "wb"))) die("cannot write", p);
    fprintf(f, "made-up writing: no real scroll says this\nstrip 1\nmm %.3f %.3f\nstyle %s\nseed %llu\nverse %d\nletters %d\nrows %d\ncolumns %d\n", H, W, style, (unsigned long long)seed, verse, n, nr, nc);
    for (int k = 0; k < NK; k++) fprintf(f, "%s %g\n", KEY[k], v[k]);
    fclose(f);
    printf("%d letters, %d lines, %d columns, %.1f x %.1f cm\n", n, nr, nc, H / 10, W / 10);
    return 0;
}

/* ---- drawing ---- */
static int NTH = 4;
typedef struct { const float *s; size_t n; double um, oy, ox; int64_t ny, nx; int lines; uint8_t *u; _Atomic int64_t at; } draw;
enum { BAND = 256 };
/* how much of a pixel lies in the ink: the distance to the stroke's edge, a pixel's width of slope */
static void *draw_band(void *c)
{
    draw *d = c;
    const double k = 1e3 / d->um;
    for (int64_t b; (b = d->at++) * BAND < d->ny;) {
        const int64_t y0 = b * BAND, y1 = y0 + BAND < d->ny ? y0 + BAND : d->ny;
        for (size_t i = 0; i + 1 < d->n;) {
            const int m = (int)d->s[i + 1];
            const float *p = d->s + i + 2;
            i += 2 + 3 * (size_t)m;
            for (int j = 0; j < m; j++) {
                const float *a = p + 3 * j, *e = j + 1 < m ? a + 3 : a;
                const double ax = a[0] * k - d->ox - .5, ay = a[1] * k - d->oy - .5, bx = e[0] * k - d->ox - .5, by = e[1] * k - d->oy - .5, ra = d->lines ? .5 : a[2] * k, rb = d->lines ? .5 : e[2] * k, R = (ra > rb ? ra : rb) + 1;
                int64_t ya = (int64_t)floor((ay < by ? ay : by) - R), yb = (int64_t)ceil((ay > by ? ay : by) + R), xa = (int64_t)floor((ax < bx ? ax : bx) - R), xb = (int64_t)ceil((ax > bx ? ax : bx) + R);
                if (yb < y0 || ya >= y1 || xb < 0 || xa >= d->nx) continue;
                ya = ya < y0 ? y0 : ya, yb = yb >= y1 ? y1 - 1 : yb, xa = xa < 0 ? 0 : xa, xb = xb >= d->nx ? d->nx - 1 : xb;
                const double dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
                for (int64_t y = ya; y <= yb; y++) for (int64_t x = xa; x <= xb; x++) {
                    double t = l2 > 0 ? ((double)x - ax) * dx / l2 + ((double)y - ay) * dy / l2 : 0;
                    t = t < 0 ? 0 : t > 1 ? 1 : t;
                    const double g = ra + t * (rb - ra) + .5 - hypot((double)x - ax - t * dx, (double)y - ay - t * dy);
                    if (g <= 0) continue;
                    const int q = g >= 1 ? 255 : (int)(g * 255 + .5);
                    uint8_t *o = d->u + y * d->nx + x;
                    if (q > *o) *o = (uint8_t)q;
                }
            }
        }
    }
    return nullptr;
}
static int cmd_draw(void)
{
    if (AC < 4) die("draw DIR OUT.u8", nullptr);
    char p[1200], l[256];
    double H = 0, W = 0, um = optd("--um", 18.724), oy = 0, ox = 0, ny = 0, nx = 0;
    snprintf(p, sizeof p, "%s/strip.txt", AV[2]);
    FILE *f = fopen(p, "rb");
    if (!f) die("no strip", p);
    while (fgets(l, sizeof l, f)) sscanf(l, "mm %lf %lf", &H, &W);
    fclose(f);
    const char *s = opt("--org", nullptr);
    if (s && sscanf(s, "%lf,%lf", &oy, &ox) != 2) die("--org Y,X in pixels", s);
    ny = ceil(H * 1e3 / um) - oy, nx = ceil(W * 1e3 / um) - ox;
    if ((s = opt("--n", nullptr)) && sscanf(s, "%lf,%lf", &ny, &nx) != 2) die("--n NY,NX", s);
    if (ny < 1 || nx < 1) die("an empty window", nullptr);
    snprintf(p, sizeof p, "%s/strokes.f32", AV[2]);
    struct stat sb;
    if (stat(p, &sb) || !(f = fopen(p, "rb"))) die("no strokes", p);
    draw d = {.n = (size_t)sb.st_size / 4, .um = um, .oy = oy, .ox = ox, .ny = (int64_t)ny, .nx = (int64_t)nx, .lines = !strcmp(opt("--what", "ink"), "lines")};
    float *q = grow(nullptr, d.n * 4);
    if (fread(q, 4, d.n, f) != d.n) die("cannot read", p);
    fclose(f), d.s = q, d.u = calloc((size_t)d.ny, (size_t)d.nx);
    if (!d.u) die("no memory", nullptr);
    pthread_t t[64];
    NTH = (int)optd("--threads", 4), NTH = NTH < 1 ? 1 : NTH > 64 ? 64 : NTH;
    for (int i = 1; i < NTH; i++) pthread_create(&t[i], nullptr, draw_band, &d);
    draw_band(&d);
    for (int i = 1; i < NTH; i++) pthread_join(t[i], nullptr);
    if (!(f = fopen(AV[3], "wb")) || fwrite(d.u, (size_t)d.nx, (size_t)d.ny, f) != (size_t)d.ny || fclose(f)) die("cannot write", AV[3]);
    printf("%lld %lld\n", (long long)d.ny, (long long)d.nx);
    return 0;
}
/* ---- texts out of the Perseus editions (TEI): what stands in <l n> or in a section, less notes, heads, page marks and the editor's brackets */
static const char *attr(const char *t, const char *e, const char *k, char *o) { const size_t n = strlen(k); *o = 0; for (const char *p = t; p < e; p++) if (isspace((unsigned char)p[0]) && !strncmp(p + 1, k, n) && p[n + 1] == '=') { const char q = p[n + 2]; int i = 0; for (p += n + 3; p < e && *p != q && i < 60; p++) o[i++] = *p; o[i] = 0; return o; } return nullptr; }
static int cmd_tei(void)
{
    const char *how = AV[3], *out = AV[4]; FILE *f = fopen(AV[2], "rb"), *o = nullptr; if (!f) die("cannot open", AV[2]);
    char *t = nullptr; size_t n = 0, r = 0, c = 0; for (size_t g = 1; g;) { if (n + 1 >= r) t = grow(t, r = 2 * r + (1 << 20)); g = fread(t + n, 1, r - n - 1, f), n += g; }
    t[n] = 0, fclose(f); const int prose = !strcmp(how, "prose"); char book[64] = "", *s = grow(nullptr, n + 1), a[64], p[1200], id[64] = ""; int skip = 0, in = 0, all = 0, divs = 0, at = 0, kind[64] = {0};
    for (char *q = strstr(t, "<body"); q && *q;) {
        if (*q != '<') {
            static const char *const no[] = {"〈", "〉", "[", "]", "<", ">", "†", "*"}; size_t k = 1; int drop = skip || !in; if (!strncmp(q, "&amp;", 5)) k = 5, drop = 1; else if (*q == '&') { k = strcspn(q, ";") + 1, drop = 1; }
            for (size_t i = 0; i < sizeof no / sizeof *no; i++) if (!strncmp(q, no[i], strlen(no[i]))) k = strlen(no[i]), drop = 1;
            if (!drop) { if (isspace((unsigned char)*q)) { if (c && s[c - 1] != ' ') s[c++] = ' '; } else s[c++] = *q; }
            q += k; continue;
        }
        if (!strncmp(q, "<!--", 4)) { q = strstr(q, "-->"); if (!q) break; q += 3; continue; }
        char *e = strchr(q, '>'); if (!e) break;
        const int shut = q[1] == '/', lone = e[-1] == '/' || q[1] == '?'; const char *g = q + 1 + shut; const size_t gl = strcspn(g, " \t\r\n/>"); q = e + 1;
#define TAG(x) (gl == strlen(x) && !strncmp(g, x, gl))
        if (TAG("note") || TAG("bibl") || TAG("head")) { if (!lone) skip += shut ? -1 : 1; continue; }
        if (lone) continue;
        int end = 0;
        if (TAG("div")) {
            if (!shut) { if (divs == 64) die("too deep", AV[2]); attr(g, e, "subtype", a), kind[divs++] = !strcasecmp(a, "book") ? 1 : !strcmp(a, "section") ? 2 : 0; if (kind[divs - 1] == 1) attr(g, e, "n", book); if (kind[divs - 1] == 2 && prose && !strcmp(book, "10")) in = 1, c = 0, attr(g, e, "n", id); }
            else { if (!divs--) die("a broken edition", AV[2]); end = kind[divs] == 2 && in; if (kind[divs] == 1) { if (o) fclose(o); o = nullptr, *book = 0; } }
        } else if (TAG("l") && !prose) { if (!shut) in = 1, c = 0, attr(g, e, "n", id); else end = in; }
        if (!end) continue;
        in = 0; while (c && s[c - 1] == ' ') c--; s[c] = 0; if (!c || !*book) continue;
        if (!o) { snprintf(p, sizeof p, prose ? "%s/epicurus.txt" : "%s/odyssey-%02d.txt", out, atoi(book)); if (!(o = fopen(p, "wb"))) die("cannot open", p); at = 0; }
        fprintf(o, "%s%s.%s\t%s\n", prose && at++ ? "\n" : "", book, id, s), all++;
    }
    if (o) fclose(o);
    printf("%d %s\n", all, prose ? "sections of prose" : "verses"); return !all;
}
int main(int argc, char **argv)
{
    AC = argc, AV = argv;
    if (argc < 3) die("lay TEXT OUTDIR | draw DIR OUT.u8 | say TEXT (see the head of src/script.c)", nullptr);
    if (!strcmp(argv[1], "lay")) return cmd_lay();
    if (!strcmp(argv[1], "draw")) return cmd_draw();
    if (!strcmp(argv[1], "tei")) { if (argc < 5) die("tei EDITION.xml verse|prose OUTDIR", nullptr); return cmd_tei(); }
    if (strcmp(argv[1], "say")) die("no such word", argv[1]);
    text_load(argv[2]);
    for (int i = 0; i < NTX; i++) printf("%s", TX[i].c >= 0 ? GREEK[TX[i].c] : TX[i].c == SPACE ? " " : TX[i].c == STOP ? " · " : TX[i].c == END ? "\n" : "\n\n");
    printf("%d letters read from Beta Code, %d from Unicode\n", BETACODE, UNICODE_);
    return 0;
}
