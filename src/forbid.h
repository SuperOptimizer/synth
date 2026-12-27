/* The one file of forbidden places (docs/bignet.md, `--forbidden`): no box of a real scan is learnt from before the file has been asked. The file itself is not in this repository: --forbidden FILE, or FORBIDDEN in the environment. A tab between columns:
     not_for  scroll  scan  um  z0 y0 x0 z1 y1 x1  round_um  why        and at the end `# end N`, N rows
   not_for: uses with commas between them (wind, paint, v3, look, ink, run), or a dash: the scan has been looked at; a scan without such a row is refused. scan *: the whole scroll. Corners in level 0 voxels of the scan, the second one past the last voxel, a dash: no end. */
#ifndef FORBID_H
#define FORBID_H
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { char use[64], scroll[48], scan[40], why[120]; double lo[3], hi[3], m; } fb_row;
static fb_row *FB;
static int FBN, FBS;   /* rows; of these scans looked at */
/* 0: read; else why it is of no use, and then nothing may be learnt */
static const char *fb_load(const char *path)
{
    if (!path || !*path) return "no file of forbidden places: --forbidden FILE";
    FILE *f = fopen(path, "r");
    char l[1024];
    int end = -1;
    if (!f) return "the file of forbidden places is not there";
    FBN = FBS = 0;
    while (fgets(l, sizeof l, f)) {
        if (*l == '#') { sscanf(l, "# end %d", &end); continue; }
        if (!strncmp(l, "not_for\t", 8)) continue;
        l[strcspn(l, "\r\n")] = 0;
        char *w[12];
        int n = 0;
        for (char *p = l; p && n < 12; n++) { w[n] = p; if ((p = strchr(p, '\t'))) *p++ = 0; else { n++; break; } }
        fb_row *q = realloc(FB, sizeof *FB * (size_t)(FBN + 1)), r = {0};
        if (!q) return fclose(f), "no memory for the forbidden places";
        FB = q;
        if (n != 12 || strlen(w[0]) > 60 || strlen(w[1]) > 40 || strlen(w[2]) > 36) return fclose(f), "a row that is not good among the forbidden places";
        snprintf(r.use, sizeof r.use, ",%s,", w[0]), snprintf(r.scroll, sizeof r.scroll, "%s", w[1]), snprintf(r.scan, sizeof r.scan, "%s", w[2]), snprintf(r.why, sizeof r.why, "%s", w[11]);
        for (int k = 0; k < 6; k++) *(k < 3 ? &r.lo[k] : &r.hi[k - 3]) = !strcmp(w[4 + k], "-") ? (k < 3 ? -INFINITY : INFINITY) : strtod(w[4 + k], nullptr);
        r.m = atof(w[10]) > 0 ? atof(w[10]) / atof(w[3]) : 0, FBS += !strcmp(w[0], "-"), FB[FBN++] = r;
    }
    fclose(f);
    return FBN < 1 || FBN != end || !FBS ? "the file of forbidden places is not whole" : nullptr;
}
/* why the box lo .. hi of a scan may not be used, or null */
static const char *fb_ask(const char *use, const char *scroll, const char *scan, const double lo[3], const double hi[3])
{
    char u[32];
    int seen = 0;
    snprintf(u, sizeof u, ",%s,", use);
    for (int i = 0; i < FBN; i++) {
        const fb_row *r = &FB[i];
        if (strcmp(r->scroll, scroll)) continue;
        const int whole = !strcmp(r->scan, "*"), mine = !strcmp(r->scan, scan);
        if (mine && !strcmp(r->use, ",-,")) { seen = 1; continue; }
        if ((!whole && !mine) || !strstr(r->use, u)) continue;
        int in = 1;
        for (int k = 0; k < 3; k++) in &= lo[k] < r->hi[k] + r->m && hi[k] > r->lo[k] - r->m;
        if (whole || in) return r->why;
    }
    return seen ? nullptr : "of a scan nobody has looked at";
}
/* the same for a box by its text. A drawn box says whose looks it wears: `looks SCROLL SCROLL` (papyrus, scanner), or `looks none` */
static const char *fb_text(const char *use, const char *txt)
{
    char l[600], nm[300] = "", vol[300] = "", x[2][48] = {"", ""};
    double at[3] = {NAN, NAN, NAN}, n[3] = {NAN, NAN, NAN}, st = 0;
    int lv = -1, looks = 0;
    for (const char *p = txt; *p;) {
        const size_t e = strcspn(p, "\n");
        snprintf(l, sizeof l, "%.*s", (int)(e < sizeof l - 1 ? e : sizeof l - 1), p), p += e + (p[e] == '\n');
        if (sscanf(l, "real %299[^/]/%299s", nm, vol) == 2) { const char *q = strstr(l, " level "); if (q) lv = atoi(q + 7); }
        sscanf(l, "at %lf %lf %lf", at, at + 1, at + 2), sscanf(l, "n %lf %lf %lf", n, n + 1, n + 2), sscanf(l, "step %lf", &st);
        if (!strncmp(l, "looks ", 6)) looks = sscanf(l + 6, "%47s %47s", x[0], x[1]);
    }
    if (!*nm) {
        if (looks < 1) return "drawn, and does not say whose look it wears (a line `looks`)";
        for (int k = 0; k < looks; k++) for (int i = 0; i < FBN; i++) if (!strcmp(FB[i].scan, "*") && !strcmp(FB[i].scroll, x[k]) && strstr(FB[i].use, ",look,")) return "drawn, and wears the look of a scroll whose looks are kept out";
        return nullptr;
    }
    vol[strcspn(vol, "-.")] = 0;
    const double q = st > 0 ? 1 : lv >= 0 ? (double)(1 << lv) : NAN;   /* with a line `step` the corner is in level 0 voxels already */
    double lo[3], hi[3];
    for (int k = 0; k < 3; k++) { lo[k] = at[k] * q, hi[k] = (at[k] + n[k] * (st > 0 ? st : 1)) * q; if (!isfinite(lo[k]) || !isfinite(hi[k])) return "of a real scan, and does not say where in it"; }
    return fb_ask(use, nm, vol, lo, hi);
}
#endif
