/* cube: the cube net. It learns to unroll from random weights on synthetic boxes alone (docs/interfaces.md; docs/nets.md) and writes its answers as max's `wsm tiles` does, so that max's tools/uw goes on from there.

     cube train LIST OUT [--val LIST] [--steps 20000] [--lr 4e-4] [--batch 1] [--side 192] [--w 32] [--att 6] [--cell 16|8: the side of the cells of the blocks that see the whole window] [--bridge 0|1: what comes up from a coarser level normalised] [--eps 1e-8: Adam's] [--way 0: .5 to have it learn the way the fibres run too] [--near 0: the share of windows of which only a part is shown]
        [--warp 0: how unevenly windows are stretched across their sheets, .3 say] [--blurred 0: K altered copies of each box's CT lie beside it, for half of the windows]
        [--minutes M: stop and save after so long; the same command goes on] [--keep 0|1: the running mean at every --save stays, net-STEP.nwc] [--cache 0: GB of packed boxes kept unpacked in memory; 25 MB a box of 256^3] [--fine-keep 22: 2.4 um views in memory at once, 1.1 GB each] [--ahead 16: steps whose windows are drawn beforehand; fewer take less memory and change nothing else] [--warmup 200] [--from CKPT: the first step begins on this net's weights (same sizes) and a new optimiser, not on random ones]
        [--same 1: pairs 32 and 80 voxels apart in one sheet count so many times as much] [--qroot 0|1: the normals' error by its root] [--part 0: the share of windows drawn where the picture's grain leaves the sheet]
        [--scale .8,1.25] [--hard .5] [--touch 2] [--gap .2] [--circ .2] [--perm 1] [--flip 1] [--grey 1] [--val-n 16] [--val-every 1000] [--save 1000] [--workers 4] [--seed 1] [--fixed N: the same N windows for ever]
        [--fine DIR: the net reads each window from the scan at 2.4 um too, [(4 side)^3], from DIR/NAME.fine; a box without one is enlarged] [--fine-lean 0: 1 takes that view to 9.6 um in one step, 4^3 voxels to 16 numbers, for a third of what it costs] [--sheets 0: a loss on which cells lie on one sheet and which do not, no turns asked for] [--turns 1: the weight of the loss on turns]
        [--phase 0: a second answer, how far from one sheet's middle to the next each cell lies]
        [--opt adamw|muon: the matrices by Muon at --lr (.01, say: its step has one length whatever the gradient's), the norms, offsets and answers' last layers by AdamW at --alr 2e-4]
        [--centre FILE: the net is told where the scroll's middle lies. FILE: lines `SCROLL/VOLUME.zarr UM Z Y X`, places on that middle in voxels of level 0; `-`: only what a drawn box says of itself (`axis` in box.txt)]
        --perm 1 --flip 1: windows are turned and mirrored in all 48 ways; --perm 2: in the 16 that leave the box's first axis (the scroll's) where it is; --perm 0 --flip 0: not at all
        LIST: a box folder a line; or "scr FILE.scr [um [render's options]]": boxes of that scroll at random places, drawn by render (CUBE_RENDER, default out/render) while training:
        [--pool 64] boxes are kept (in CUBE_TMP, 90 MB each), and a new one drawn for every [--fresh 24] windows taken, [--round 8] in one run of render: the first step and the end wait for such a round
        --self N [--kinds 4096] [--hide .65]: a start taught by nothing but the scans (selfloss()): windows of N a side out of the drawn ones of --side, --side 224 --self 192 say; no label is learnt, though the boxes must have them.
        OUT/net.nwc then holds the way down, the blocks and the first step up, and --from takes it: the rest of that net starts at random. --ema .996 suits it
        OUT/net.nwc: the weights' running mean, for everything below; last.nwc: to go on from; net.txt: the net's sizes; train.tsv, val.tsv
     cube check CKPT LIST [--val-n 16] [--out DIR] the figures of a net, beside plain distance; DIR: the windows' truth and the net's answers go there
     cube judge LIST DIR [--side 192]             the same figures, no card, of stored answers: DIR/t0000000.bin on is what `cube tiles` or `wsm tiles` wrote for the middle of LIST's first box, and so on. DIR `truth`: the true turns
     cube middle CKPT LIST OUTDIR [--fine DIR] [--at FILE]   a net's phase on the middle of every box, as cube tiles writes it; FILE: other windows, lines `box z y x` (its number in LIST from 0, the window's first voxel). A box where no winding net may learn is read all the same, unless `run` is barred there
     cube fine LIST DIR WINDOWS                   the 2.4 um views of --fine DIR against the boxes' own pictures: how well they lie on them
     cube part LIST                               writes each box's part.u8, for --part: where the picture's grain leaves the sheet
     cube field CKPT LIST [--val-n 4] [--blank 1] how far it sees: what changes in the middle when all beyond a distance is another box's (blank: nothing), and what the next sheet costs then
     cube dump LIST OUT [N]                       windows as training sees them
     cube leak LIST --side N --self N [--fine DIR] does a --self student see anything of what is hidden from it? Exit 0: not one bit
     cube grow OUT.nwc CKPT [--fine-lean 1]       a net of the 9.6 um picture alone gets the maps for --fine: they come in by weights of 0, so it answers as before until it is taught on (train --from OUT.nwc --fine DIR). net.txt is written beside it
     cube mean OUT.nwc CKPT CKPT ..               a net whose weights are the plain mean of the others' (saves of one run, same sizes; net.txt is written beside it), and how far each lies from it
     cube tiles CKPT SRC NZ NY NX OUTDIR [--org Z,Y,X] [--side 192] [--overlap 38] [--shift Z,Y,X] [--batch 1] [--tta LIST] [--minfg .001] [--zt A,B] [--only FILE] [--dry N] [--mag SIDE] [--sure 0|1] [--axis Y0,X0,Y1,X1]
        SRC: a u8 zarr's directory, or a raw u8 file that is the box; the options and the files are those of max's `wsm tiles` (the head of its src/wsm.c). --sure 1: the band times how sure the net is.
        --axis: the scroll's middle in SRC's first plane and in the one past its last, voxels, for a net trained with --centre (else it is not told)
        CKPT "truth": no net; SRC is then a box folder, and the tiles hold its true phase, each with a sign and an offset of its own: what the unroller makes of perfect tiles

   The net: a U-Net on 2^3-unshuffled voxels: w, 2w, 4w, 8w channels at 1/2, 1/4, 1/8, 1/16, transformer blocks over all of the coarsest cells, so that every cell sees the whole box. Out, at half resolution:
   ph (the sheet phase in turns, running on through the box, up to one constant and one sign), band (on a sheet's middle), sheet (papyrus), sure (its steps are right), Q (n n').
   The loss on ph (from max's src/wsmtrain.c, MIT, same owner): its differences 2, 6, 16 and 40 cells apart against the true ones, and itself less its mean, in the better of the two signs; a cell that touches
   the next sheet counts more, one without contrast (see) less, a gap a little.
   --near P: of that share of windows only what lies within 20 to 80 voxels of a random point is the box (a cube or a ball, half of the times each); beyond there is nothing or, as often, another window's CT, at once or blended in over up to
   16 voxels, and only what is the box is asked for. Without it a net takes one rate of turns from the whole window and lays it down everywhere (docs/nets.md, "The nets lay turns down like a ruler").
   --warp W: each window is bent by a smooth map of its own, one to one, CT and labels together: along the sheets' mean normal it is stretched by exp(g), g smooth and random with a spread of W, never over 1.7 or under 1 / 1.7, in waves of 30 to 200 voxels
   along the normal and more slowly along the sheets; the window's mean scale stays --scale's. A turn stays a turn, only its width changes.
   --blurred K: every box holds K smoothed copies of its CT, ct.1.u8 to ct.K.u8 (tools/blurbox.py: across the sheets and in their plane, by random widths). Half of the windows read one of them in place of ct.u8. Place, turns and greys are drawn
   as without it, so the windows are the same but for that. Thin lines are then no longer always there to be trusted (docs/runs-december.md, "blurred").
   --way W: a head of its own learns the way a layer's fibres run, as a line in space (f f', no sign), on papyrus only, with weight W. Across the pile it goes round, along, round, along: where the line inside a sheet is as dark as
   the line between two, it alone tells them apart. The truth is uv.f32's: on a sheet's inner side (w.f32 < 0) they run along u, on the outer along v. Only training and check use that head.
   The grain is the picture's own direction across its layers: the main direction of the grey steps, smoothed with 8 voxels (sd). In a roll whose layers all run along their sheet it is the sheet's normal, and a net that follows it is right; where
   strands and layers run off, it leads from sheet to sheet, and that is what our nets do on real papyrus (docs/nets.md, "Grain or sheet"). So every report says two more things, of pairs 80 voxels apart in one sheet by the labels: how many the
   net has over half a turn apart; and how far its errors are the grain's own ("follows the grain": 0 the sheet, 1 the grain, +- over windows), if the windows have places where the two part.
   --same K: the loss asks hardly at all whether two far places lie in one sheet (12 % of the weight at 80 voxels): this makes such pairs count K times. --qroot 1: 7 degrees off cost next to nothing as a square. --part P: that share of windows
   is the best of four places by part.u8 (`cube part` first).
   --phase W: two more maps, cos and sin of 2 pi times the turn, asked for at every cell (with weight W, by their squares), whole turns on the sheets' middles: a running phase of the right slope is right on average and slips
   where it will, and this answer it does not help: each sheet has to be put where it is. The sin's sign goes with the hand the running phase has. `cube middle` writes both, x 127 in eight bits, behind the band and the papyrus.
   --whole W: the step from one sheet's middle to the next, the second and the third is asked for as a whole one, whatever its width, with weight W, in full after a tenth of the steps: for a net that already counts (--from).
   Without --real the nets of this program never see a real scan while they learn: a box without a synthetic scroll's name, its seed and its exact turns is refused.
   --real 1 --forbidden FILE (docs/runs-december.md, "the same real boxes at 9.6 um"): boxes of real scans may stand in LIST: box.txt with `real SCROLL/SCAN`, `at`, `n`, `step`, ct.u8, ph.i16 (the turn x 512 at half resolution, running on through the
   box, -32768: not known), m.u8, see.u8; or the same in one packed file, NAME.syn (src/boxpack.c). Every box, drawn ones too, is asked about in the file of forbidden places (src/forbid.h) before anything is read.
   A line `share X` in LIST: of the windows a part in proportion to X is drawn from the boxes after it, up to the next such line. */
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "nt_data.h"
#include "nt.h"
#include "scroll.h"
#include "forbid.h"
#include "boxpack.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
static _Noreturn void die(const char *m, const char *a) { fflush(stdout), fprintf(stderr, "cube: %s %s\n", m, a ? a : ""); exit(1); }
static void *xm(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("out of memory", nullptr); return p; }
static uint64_t rn(uint64_t *s) { uint64_t z = *s += 0x9e3779b97f4a7c15ull; z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static double ru(uint64_t *s) { return (double)(rn(s) >> 11) * 0x1p-53; }
static int isn(float x) { uint32_t u; memcpy(&u, &x, 4); return (u & 0x7fffffffu) >= 0x7f800000u; }   /* (whatever the compiler's flags make of x != x) */

enum { M_PAP = 1, M_IN = 2, M_OUT = 4, M_FUSED = 8, M_PARTED = 16, M_CRUSHED = 32, M_FLAKE = 64, M_MISSING = 128 };
static int64_t S = 192, H = 96, H3 = 96 * 96 * 96, S3 = 192 * 192 * 192;
static double WAY;   /* over 0: the fibres' way is learnt too, with this weight */
static double NEAR;   /* the share of windows of which only a part is shown */
static double WARP;   /* the spread of the windows' stretch across their sheets, as a logarithm */
static double PART, SAME = 1;   /* --part, --same */
static int QROOT;
static _Thread_local const double *PLACE;   /* a window's place in its box, not a random one */
static int BLUR;   /* over 0: so many smoothed copies of each training box's CT */
static int64_t SELF;   /* --self N: no labels are learnt. The net's windows are N a side then, two of them out of each window drawn (see views()) */
static int KINDS = 4096;
static double HIDE = .65;
static int WID = 32, ATT = 6, CELL = 16, BRIDGE;   /* BRIDGE 1: what comes up from a coarser level is normalised before it is added (see bridge()) */
static void side(int64_t s) { if (s < 32 || s % 16 || s > 512) die("--side: a multiple of 16, 32 to 512", nullptr); S = s, H = s / 2, H3 = H * H * H, S3 = S * S * S; }

/* ---- boxes ---- */
typedef struct { char path[900], opt[256]; int64_t n[3]; double um, lo[3], hi[3]; int scr, real, kind, mid; double ax[4]; } boxf;   /* kind: which `share` of the list it belongs to */
static const char *FORBIDDEN;
static int RSCAN;   /* --real 1: boxes of real scans may be in the lists; every box is asked about in the file of forbidden places first */
enum { MAXKIND = 8 };
static struct { double p; int from, n; } KIND[MAXKIND];   /* the training list's shares, if it has any: how much, its first box, how many */
static int NKIND;
static boxf *BL[2];
static int NB[2];
/* a box of a real scan in one file, NAME.syn (src/boxpack.h): the same four arrays, asked about in the same way */
static int packed(const char *p) { const size_t l = strlen(p); return l > 4 && !strcmp(p + l - 4, ".syn"); }
/* --centre: the scroll's middle. FILE: lines `SCROLL/VOLUME.zarr um z y x`, places on its centre line in voxels of level 0, z rising within a scan; `-`: only what a drawn box says of itself (`axis Y0 X0 Y1 X1` in box.txt) */
static const char *CENTRE;
static int NOCEN;   /* the net that was read has no use for it */
typedef struct { char scan[200]; double z, y, x; } cpt;
static cpt *CP;
static int NCP;
static void centres(void)
{
    if (!CENTRE || CP || !strcmp(CENTRE, "-")) return;
    FILE *f = fopen(CENTRE, "r");
    char l[600];
    int cap = 0;
    double um;
    if (!f) die("--centre: no such file:", CENTRE);
    while (fgets(l, sizeof l, f)) {
        if (NCP == cap) CP = realloc(CP, sizeof *CP * (size_t)(cap = cap ? 2 * cap : 1024));
        if (*l != '#' && sscanf(l, "%199s %lf %lf %lf %lf", CP[NCP].scan, &um, &CP[NCP].z, &CP[NCP].y, &CP[NCP].x) == 5) NCP++;
    }
    fclose(f);
    if (!NCP) die("--centre: no line of it says where a scan's middle is:", CENTRE);
}
static int middle_at(const char *scan, double z, double *y, double *x)   /* 0: not known there; past the ends of the line 5 mm go on straight (2,000 voxels) */
{
    int a = -1, b = -1;
    for (int i = 0; i < NCP; i++) if (!strcmp(CP[i].scan, scan)) { if (a < 0) a = i; b = i; }
    if (a < 0 || a == b || z < CP[a].z - 2000 || z > CP[b].z + 2000) return 0;
    int i = a;
    while (i + 2 <= b && CP[i + 1].z < z) i++;
    const double t = (z - CP[i].z) / fmax(CP[i + 1].z - CP[i].z, 1);
    return *y = CP[i].y + t * (CP[i + 1].y - CP[i].y), *x = CP[i].x + t * (CP[i + 1].x - CP[i].x), 1;
}
static void middle(boxf *b, const char *txt)   /* b->ax: the middle's y and x in the box's first plane and in the one past its last, voxels of the picture */
{
    char scan[200];
    int lv = 0;
    double at[3], y[2], x[2];
    b->mid = 0;
    if (!CENTRE) return;
    centres();
    const char *r = strstr(txt, "\nreal "), *a = strstr(txt, "\nat "), *d = strstr(txt, "\naxis ");
    if (d && !r) { b->mid = sscanf(d, "\naxis %lf %lf %lf %lf", b->ax, b->ax + 1, b->ax + 2, b->ax + 3) == 4; return; }
    if (!r || !a || sscanf(r, "\nreal %199s level %d", scan, &lv) < 1 || sscanf(a, "\nat %lf %lf %lf", at, at + 1, at + 2) != 3) return;
    const double k = (double)(1 << lv);
    if (!middle_at(scan, at[0], y, x) || !middle_at(scan, at[0] + k * (double)b->n[0], y + 1, x + 1)) return;
    for (int i = 0; i < 2; i++) b->ax[2 * i] = (y[i] - at[1]) / k, b->ax[2 * i + 1] = (x[i] - at[2]) / k;
    b->mid = 1;
}
static int JUDGED;   /* a net is read here and learns nothing (cube middle): allowed on a judge's scroll, unless nobody may look there at all (`run`) */
static const char *barred(const char *txt)
{
    if (JUDGED) return fb_text("run", txt);
    const char *why = fb_text("wind", txt);
    return why || !strstr(txt, "\nplace v3") ? why : fb_text("v3", txt);
}
static const char *packtxt(boxf *b)
{
    static const struct { const char *nm; int bytes, half; } A[] = {{"ct", 1, 1}, {"ph", 2, 2}, {"m", 1, 2}, {"see", 1, 2}};
    pk_box k;
    if (pk_open(&k, b->path)) return "is not a packed box";
    long long n[3] = {0};
    int real = 0;
    const char *why = nullptr;
    for (const char *l = k.txt; l && *l; l = strchr(l, '\n'), l = l ? l + 1 : l) sscanf(l, "um %lf", &b->um), sscanf(l, "n %lld %lld %lld", n, n + 1, n + 2), real |= !strncmp(l, "real ", 5);
    if (!real) why = "is packed and not of a real scan";
    if (!why) why = barred(k.txt);
    if (!why && (BLUR || PART > 0 || WAY > 0)) why = "is of a real scan, which has nothing for --blurred, --part or --way";
    for (int a = 0; a < 3 && !why; a++) { b->n[a] = n[a]; if (n[a] < 32 || n[a] % 2) why = "has no size, or an odd one"; }
    for (int i = 0; i < 4 && !why; i++) {
        const pk_arr *q = pk_find(&k, A[i].nm);
        if (!q || q->bytes != A[i].bytes || q->n[0] * A[i].half != n[0] || q->n[1] * A[i].half != n[1] || q->n[2] * A[i].half != n[2]) why = "lacks an array, or its size is wrong";
    }
    if (!why) middle(b, k.txt);
    return free(k.txt), b->real = 1, why;
}
/* a box's text; the reason it is refused, or null */
static const char *boxtxt(boxf *b, int q)
{
    char p[1200], l[600], name[300] = "", txt[4096] = "";
    if (packed(b->path)) return RSCAN ? packtxt(b) : "is a packed box of a real scan";
    snprintf(p, sizeof p, "%s/box.txt", b->path);
    FILE *f = fopen(p, "r");
    if (!f) return "has no box.txt";
    long long n[3] = {0}, s = -1;
    int real = 0, painted = 0, passed = 0;
    while (fgets(l, sizeof l, f)) sscanf(l, "um %lf", &b->um), sscanf(l, "n %lld %lld %lld", n, n + 1, n + 2), sscanf(l, "scroll %299s", name), sscanf(l, "seed %lld", &s), real |= !strncmp(l, "real", 4), painted |= !strncmp(l, "painted", 7), passed |= !strncmp(l, "checked ok", 10);
    rewind(f), txt[fread(txt, 1, sizeof txt - 1, f)] = 0, fclose(f);
    if (real && !RSCAN) return "is of a real scan";
    for (int a = 0; a < 3; a++) b->n[a] = n[a];
    middle(b, txt);
    if (RSCAN) { const char *why = barred(txt); if (why) return why; }
    if (real) {   /* its labels are few and compact: the turn x 512 (-32768: not known), papyrus, and how sure */
        static const struct { const char *nm; int num, den; } R[] = {{"ct.u8", 1, 1}, {"ph.i16", 2, 8}, {"m.u8", 1, 8}, {"see.u8", 1, 8}};
        if (BLUR || PART > 0 || WAY > 0) return "is of a real scan, which has nothing for --blurred, --part or --way";
        for (int a = 0; a < 3; a++) { b->n[a] = n[a]; if (n[a] < 32 || n[a] % 2) return "has no size, or an odd one"; }
        for (int i = 0; i < 4; i++) { struct stat sb; snprintf(p, sizeof p, "%s/%s", b->path, R[i].nm); if (stat(p, &sb) || sb.st_size != n[0] * n[1] * n[2] / R[i].den * R[i].num) return "lacks a file, or its size is wrong"; }
        return b->real = 1, nullptr;
    }
    if (painted && !passed) return "is painted and has not passed tools/paintcheck.py check";
    if (!*name || s < 0) return "has no `scroll` and `seed` line of ours: not a synthetic box";
    if (!strncasecmp(name, "pherc", 5) || !strncasecmp(name, "paris", 5) || strcasestr(name, "scan")) return "carries a real scroll's name";
    for (int a = 0; a < 3; a++) { b->n[a] = n[a]; if (n[a] < 32 || n[a] % 2) return "has no size, or an odd one"; }
    const int64_t V = n[0] * n[1] * n[2];
    static const struct { const char *nm; int num, den; } F[] = {{"ct.u8", 1, 1}, {"T.f32", 1, 2}, {"ph.f32", 1, 2}, {"n.i8", 3, 8}, {"m.u8", 1, 8}, {"see.u8", 1, 8}};
    for (int i = 0; i < 6; i++) {
        struct stat sb;
        snprintf(p, sizeof p, "%s/%s", b->path, F[i].nm);
        if (stat(p, &sb) || sb.st_size != V / F[i].den * F[i].num) return "lacks a file of exact labels, or its size is wrong";
    }
    for (int i = 1; i <= BLUR && !q; i++) {
        struct stat sb;
        snprintf(p, sizeof p, "%s/ct.%d.u8", b->path, i);
        if (stat(p, &sb) || sb.st_size != V) return "lacks a smoothed copy, which --blurred needs";
    }
    if (PART > 0 && !q) {
        struct stat sb;
        snprintf(p, sizeof p, "%s/part.u8", b->path);
        if (stat(p, &sb) || sb.st_size != ((n[0] + 15) / 16) * ((n[1] + 15) / 16) * ((n[2] + 15) / 16)) return "lacks part.u8, which --part needs: cube part LIST";
    }
    for (int i = 0; i < 2 && WAY > 0; i++) {
        struct stat sb;
        snprintf(p, sizeof p, "%s/%s", b->path, i ? "w.f32" : "uv.f32");
        if (stat(p, &sb) || sb.st_size != V >> i) return "lacks uv.f32 or w.f32, which --way needs";
    }
    return nullptr;
}
static void asks(void) { const char *f = FORBIDDEN ? FORBIDDEN : getenv("FORBIDDEN"), *why = RSCAN ? fb_load(f) : nullptr; if (why) die(why, f); }
static void load_list(const char *list, int q)
{
    FILE *f = fopen(list, "r");
    char l[1200];
    if (!f) die("no list", list);
    while (fgets(l, sizeof l, f)) {
        l[strcspn(l, "\r\n")] = 0;
        if (!*l || *l == '#') continue;
        if (!strncmp(l, "share ", 6)) {
            if (q || NKIND == MAXKIND || (!NKIND && NB[0]) || (KIND[NKIND].p = atof(l + 6)) <= 0) die("LIST: shares are for training, before the first box, 8 at most:", l);
            KIND[NKIND++].from = NB[0];
            continue;
        }
        BL[q] = realloc(BL[q], sizeof(boxf) * (size_t)(NB[q] + 1));
        boxf *b = &BL[q][NB[q]++];
        memset(b, 0, sizeof *b);
        if (!strncmp(l, "scr ", 4)) {
            b->scr = 1, b->um = 9.6;
            if (sscanf(l + 4, "%899s %lf %255[^\n]", b->path, &b->um, b->opt) < 1) die("LIST:", l);
            FILE *g = fopen(b->path, "rb");
            scr_head h;
            if (!g || fread(&h, sizeof h, 1, g) != 1 || memcmp(h.magic, "synscr1", 8)) die("not a synthetic scroll:", b->path);
            memcpy(b->lo, h.lo, 24), memcpy(b->hi, h.hi, 24), fclose(g);
        } else {
            snprintf(b->path, sizeof b->path, "%s", l);
            const char *why = boxtxt(b, q);
            if (why) fprintf(stderr, "cube: %s %s\n", b->path, why), exit(1);
        }
    }
    fclose(f);
    if (!NB[q]) die("no boxes in", list);
    for (int k = 0; k < NKIND && !q; k++) if ((KIND[k].n = (k + 1 < NKIND ? KIND[k + 1].from : NB[0]) - KIND[k].from) < 1) die("a share without a box in", list);
}
/* --cache GB: the arrays of packed boxes stay in memory, unpacked whole at their first use, until so much is held; those that come after are read from their files as before. With --fine (1.5 GB by itself) what was used longest ago makes room: there the windows come from few boxes at a time */
static double CACHE;
static const char *FINE;                /* --fine DIR: the 2.4 um views; see fineview() */
static struct { char *k; uint8_t *v; int64_t n[3], w, size, used; int refs; pthread_mutex_t mu; } HC[16384];
static int NHC;
static int64_t HCB, HCT;
static pthread_mutex_t HMU = PTHREAD_MUTEX_INITIALIZER;
static int cached(const char *path, const char *nm, const int64_t o[3], const int64_t e[3], void *dst)   /* 1: done */
{
    char k[1200];
    snprintf(k, sizeof k, "%s:%s", path, nm);
    pthread_mutex_lock(&HMU);
    int i = 0;
    while (i < NHC && (!HC[i].k || strcmp(HC[i].k, k))) i++;
    if (i == NHC) {
        pk_box q = {0};
        const pk_arr *a = !pk_open(&q, path) ? pk_find(&q, nm) : nullptr;
        const int64_t l = a ? a->n[0] * a->n[1] * a->n[2] * a->bytes : 0;
        while (FINE && a && (double)(HCB + l) > CACHE * 1e9) {
            int old = -1;
            for (int j = 0; j < NHC; j++) if (HC[j].k && !HC[j].refs && (old < 0 || HC[j].used < HC[old].used)) old = j;
            if (old < 0) break;
            HCB -= HC[old].size, free(HC[old].k), free(HC[old].v), HC[old].k = nullptr, HC[old].v = nullptr;
        }
        for (i = 0; i < NHC && HC[i].k;) i++;
        if (!a || i == (int)(sizeof HC / sizeof *HC) || (double)(HCB + l) > CACHE * 1e9) return pthread_mutex_unlock(&HMU), free(q.txt), 0;
        if (i == NHC) pthread_mutex_init(&HC[NHC++].mu, nullptr);
        HC[i].k = strdup(k), HC[i].v = xm((size_t)l), memcpy(HC[i].n, a->n, sizeof HC[i].n), HC[i].w = a->bytes, HC[i].size = l, HCB += l, HC[i].refs = 1, HC[i].used = ++HCT, pthread_mutex_lock(&HC[i].mu);
        pthread_mutex_unlock(&HMU);
        if (pk_read(&q, nm, (int64_t[3]){0}, HC[i].n, HC[i].v)) die("cannot read the packed box", path);
        free(q.txt);
    } else HC[i].refs++, HC[i].used = ++HCT, pthread_mutex_unlock(&HMU), pthread_mutex_lock(&HC[i].mu);   /* (whoever unpacks it holds it) */
    pthread_mutex_unlock(&HC[i].mu);
    const int64_t *n = HC[i].n, w = HC[i].w;
    for (int a = 0; a < 3; a++) if (o[a] < 0 || o[a] + e[a] > n[a]) die("outside the packed box", path);
    for (int64_t z = 0; z < e[0]; z++) for (int64_t y = 0; y < e[1]; y++) memcpy((uint8_t *)dst + (z * e[1] + y) * e[2] * w, HC[i].v + (((o[0] + z) * n[1] + o[1] + y) * n[2] + o[2]) * w, (size_t)(e[2] * w));
    pthread_mutex_lock(&HMU), HC[i].refs--, pthread_mutex_unlock(&HMU);
    return 1;
}
static void rdbox(const boxf *b, const char *nm, int k, const int64_t n[3], const int64_t o[3], const int64_t e[3], void *dst)
{
    char p[1200];
    if (packed(b->path)) {   /* (its arrays carry the files' names up to the point) */
        pk_box q;
        snprintf(p, sizeof p, "%.*s", (int)strcspn(nm, "."), nm);
        if (CACHE > 0 && cached(b->path, p, o, e, dst)) return;
        if (pk_open(&q, b->path) || pk_read(&q, p, o, e, dst)) die("cannot read the packed box", b->path);
        return free(q.txt);
    }
    snprintf(p, sizeof p, "%s/%s", b->path, nm);
    FILE *f = fopen(p, "rb");
    if (!f) die("cannot read", p);
    const size_t row = (size_t)(e[1] * n[2] * k);
    uint8_t *t = xm(row);
    for (int64_t z = 0; z < e[0]; z++) {
        if (fseeko(f, ((o[0] + z) * n[1] + o[1]) * n[2] * k, SEEK_SET) || fread(t, 1, row, f) != row) die("short:", p);
        for (int64_t y = 0; y < e[1]; y++) memcpy((uint8_t *)dst + (z * e[1] + y) * e[2] * k, t + (y * n[2] + o[2]) * k, (size_t)(e[2] * k));
    }
    fclose(f), free(t);
}

/* ---- windows ---- */
/* u the CT [S^3], ms its mean and 1 / deviation; on H^3: t the turn less its mean, w what a cell's turn counts, tb the band wanted, ts papyrus or not, wb whether those count, q n n' (zz yy xx zy zx yx), wq;
   pen: a price on each sign while the net has not settled on one. pap, tch, n: for the scores. f, wf (with --way): as q and wq, of the way the fibres run */
static _Atomic long long NTOLD;   /* windows that were told the scroll's middle */
typedef struct { uint8_t *u, *pap, *tch; int8_t *n; float *ms, *t, *w, *tb, *ts, *wb, *q, *wq, *pen, *f, *wf; int8_t *g; uint8_t *tu, *su, *tv, *sv, *hid; int32_t *ti; float *tms, *sms, *wh, *wv; uint8_t *v; float *cen, *off; } win;   /* off: what t lacks of the turns that are whole on sheets' middles */   /* g: the grain, to the side n points to; for the scores alone. v: with --fine, the same window from the scan at four times the resolution, [(4 S)^3]. With --self, of the net's side: tu what the teacher sees, su the student (tv, sv: their 2.4 um views, with --fine), standardised by tms, sms; and on the student's cells of 8 voxels: hid the hidden ones, ti the same place's cell among the teacher's, wh and wv the hidden and the shown ones that count */
static double SLO = .8, SHI = 1.25, HARD = .5, TOUCH = 2, GAP = .2;
static int PERM = 1, FLIP = 1, GREY = 1;
static uint64_t SEED = 1;
static const int PM[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
/* --centre, what the net is told: on the cells of 16 voxels the way outwards (a unit vector along the window's axes; 0 along the scroll's), 1 for `told`, how strongly the turns bend there (1 mm over the radius, 1.5 at most) and the radius (log2 of it over 5 mm, a half of that), the window's own scale of 9.6 um a voxel. All 0: not told */
#define CC (6 * (S / 16) * (S / 16) * (S / 16))
static void centre_field(const double ax[4], double n0, const double o[3], double st, int fl, const int *pm, float *out)
{
    const int64_t C = S / 16, C3 = C * C * C;
    for (int64_t j = 0; j < C3; j++) {
        const double p[3] = {16 * (double)(j / (C * C)) + 8, 16 * (double)(j / C % C) + 8, 16 * (double)(j % C) + 8};
        double b[3] = {0};
        for (int a = 0; a < 3; a++) b[pm[a]] = o[pm[a]] + (fl >> a & 1 ? (double)S - p[a] : p[a]) * st - .5;
        const double t = b[0] / n0, y = b[1] - ax[0] - t * (ax[2] - ax[0]), x = b[2] - ax[1] - t * (ax[3] - ax[1]), r = hypot(y, x) + 1, mm = r / st * .0096, u[3] = {0, y / r, x / r};
        for (int a = 0; a < 3; a++) out[a * C3 + j] = (float)((fl >> a & 1 ? -1 : 1) * u[pm[a]]);
        out[3 * C3 + j] = 1, out[4 * C3 + j] = (float)fmin(1 / mm, 1.5), out[5 * C3 + j] = (float)(fmin(fmax(log2(mm / 5), -4), 4) / 2);
    }
}
static win walloc(int64_t B)
{
    const size_t h = (size_t)(B * H3), v = (size_t)(B * S3);
    const size_t sv = (size_t)(B * SELF * SELF * SELF), sc = sv / 512;
    win w = {nt_host_alloc(v), xm(h), xm(h), xm(3 * h), xm(8 * (size_t)B), xm(4 * h), xm(4 * h), xm(4 * h), xm(4 * h), xm(4 * h), xm(24 * h), xm(4 * h), calloc((size_t)B, 8), WAY > 0 ? xm(24 * h) : nullptr, WAY > 0 ? xm(4 * h) : nullptr, nullptr};
    if (FINE && !SELF) w.v = nt_host_alloc(64 * v);
    if (FINE && SELF) w.tv = nt_host_alloc(64 * sv), w.sv = nt_host_alloc(64 * sv), memset(w.tv, 0, 64 * sv), memset(w.sv, 0, 64 * sv);
    if (CENTRE) w.cen = calloc((size_t)(B * CC), 4);
    w.off = calloc((size_t)B, 4);
    if (SELF) w.tu = nt_host_alloc(sv), w.su = nt_host_alloc(sv), w.hid = calloc(sc, 1), w.ti = calloc(sc, 4), w.tms = calloc((size_t)B, 8), w.sms = calloc((size_t)B, 8), w.wh = calloc(sc, 4), w.wv = calloc(sc, 4), memset(w.tu, 0, sv), memset(w.su, 0, sv);
    return w;
}
static win at(const win *w, int64_t b)   /* the batch's b-th window */
{
    const int64_t h = b * H3, v = b * SELF * SELF * SELF, c = v / 512;
    win r = {w->u + b * S3, w->pap + h, w->tch + h, w->n + 3 * h, w->ms + 2 * b, w->t + h, w->w + h, w->tb + h, w->ts + h, w->wb + h, w->q + 6 * h, w->wq + h, w->pen + 2 * b, WAY > 0 ? w->f + 6 * h : nullptr, WAY > 0 ? w->wf + h : nullptr, nullptr};
    if (w->v) r.v = w->v + 64 * b * S3;
    if (SELF && FINE) r.tv = w->tv + 64 * v, r.sv = w->sv + 64 * v;
    if (w->cen) r.cen = w->cen + b * CC;
    r.off = w->off + b;
    if (SELF) r.tu = w->tu + v, r.su = w->su + v, r.hid = w->hid + c, r.ti = w->ti + c, r.tms = w->tms + 2 * b, r.sms = w->sms + 2 * b, r.wh = w->wh + c, r.wv = w->wv + c;
    return r;
}
static double stats(const uint8_t *u, int64_t n, float ms[2])   /* a window standardised by its voxels > 0; the share of them */
{
    int64_t h[4][256] = {0};
    for (int64_t i = 0; i + 3 < n; i += 4) h[0][u[i]]++, h[1][u[i + 1]]++, h[2][u[i + 2]]++, h[3][u[i + 3]]++;
    double c = 0, m = 0, q = 0;
    for (int v = 1; v < 256; v++) { const double k = (double)(h[0][v] + h[1][v] + h[2][v] + h[3][v]); c += k, m += k * v, q += k * v * v; }
    ms[0] = 0, ms[1] = 0;
    if (c <= 0) return 0;
    m /= c, ms[0] = (float)m, ms[1] = (float)(1 / fmax(sqrt(fmax(q / c - m * m, 0)), 1e-6));
    return c / (double)n;
}
/* ph runs on through its step: T - ph is the winding's angle, which turns slowly; where it jumps by one, ph does. Followed cell by cell from a first one. 0: done; 1: the winding's axis is in here (round it no
   whole numbers fit) */
static int runon(float *ph, const float *T, const int64_t e[3])
{
    const int64_t n = e[0] * e[1] * e[2], st[3] = {e[1] * e[2], e[2], 1};
    float *a = xm(4 * (size_t)n);
    int64_t jumps = 0;
    for (int64_t i = 0; i < n; i++) a[i] = T[i] - ph[i];
    for (int64_t z = 0, i = 0; z < e[0]; z++) for (int64_t y = 0; y < e[1]; y++) for (int64_t x = 0; x < e[2]; x++, i++) {
        const int64_t c[3] = {z, y, x};
        for (int d = 0; d < 3; d++) if (c[d] + 1 < e[d] && !isn(a[i]) && !isn(a[i + st[d]])) jumps += fabsf(a[i] - a[i + st[d]]) > .5f;
    }
    if (!jumps) return free(a), 0;
    int8_t *k = xm((size_t)n);
    int32_t *Q = xm(4 * (size_t)n);
    memset(k, 127, (size_t)n);
    for (int64_t s = 0; s < n; s++) {
        if (k[s] != 127 || isn(a[s])) continue;
        int64_t h = 0, t = 0;
        k[s] = 0, Q[t++] = (int32_t)s;
        while (h < t) {
            const int64_t i = Q[h++], c[3] = {i / st[0], i / e[2] % e[1], i % e[2]};
            for (int d = 0; d < 6; d++) {
                const int x = d >> 1;
                if (d & 1 ? c[x] + 1 >= e[x] : c[x] == 0) continue;
                const int64_t j = d & 1 ? i + st[x] : i - st[x];
                if (k[j] != 127 || isn(a[j])) continue;
                const float v = rintf(a[i] - a[j]) + k[i];
                k[j] = (int8_t)fminf(fmaxf(v, -100), 100), Q[t++] = (int32_t)j;
            }
        }
    }
    int64_t bad = 0, all = 0;
    for (int64_t z = 0, i = 0; z < e[0]; z++) for (int64_t y = 0; y < e[1]; y++) for (int64_t x = 0; x < e[2]; x++, i++) {
        const int64_t c[3] = {z, y, x};
        if (isn(a[i])) continue;
        for (int d = 0; d < 3; d++) if (c[d] + 1 < e[d] && !isn(a[i + st[d]])) all++, bad += fabsf(a[i] + k[i] - a[i + st[d]] - k[i + st[d]]) > .5f;
    }
    for (int64_t i = 0; i < n; i++) if (!isn(a[i])) ph[i] -= k[i];
    free(a), free(k), free(Q);
    return bad * 10000 > all;
}
/* the grain of a picture of h cells (each of 2^3 voxels): the main direction of its grey steps, their products smoothed with sd 4 cells; to the side of n, * 127; 0 where n is 0. Nothing comes in from beyond the picture's rim */
static void smooth(float *f, const int64_t h[3], double sd)
{
    const int R = (int)ceil(3 * sd);
    float k[64];
    for (int i = 0; i <= R; i++) k[i] = expf(-.5f * (float)(i * i / (sd * sd)));
    const int64_t st[3] = {h[1] * h[2], h[2], 1}, n = h[0] * h[1] * h[2];
    for (int a = 0; a < 3; a++) {
        const int64_t m = h[a], W = a == 2 ? 1 : a == 1 ? h[2] : h[1] * h[2], lines = n / m / W;   /* W lines beside each other at once */
        float *t = xm(4 * (size_t)(m * W));
        for (int64_t l = 0; l < lines; l++) {
            float *p = f + l * m * W;
            memcpy(t, p, 4 * (size_t)(m * W));
            for (int64_t i = 0; i < m; i++) {
                float *d = p + i * st[a], s = 0;
                memset(d, 0, 4 * (size_t)W);
                for (int64_t j = i - R < 0 ? 0 : i - R; j <= i + R && j < m; j++) { const float c = k[llabs(j - i)], *q = t + j * W; s += c; for (int64_t x = 0; x < W; x++) d[x] += c * q[x]; }
                for (int64_t x = 0; x < W; x++) d[x] /= s;
            }
        }
        free(t);
    }
}
static void grain(const uint8_t *u, const int8_t *n, const int64_t h[3], int8_t *g)
{
    const int64_t N = h[0] * h[1] * h[2], v3[3] = {2 * h[0], 2 * h[1], 2 * h[2]}, st[3] = {v3[1] * v3[2], v3[2], 1};
    float *v = xm(32 * (size_t)N), *J = calloc((size_t)(6 * N), 4);
    if (!J) die("out of memory", nullptr);
    for (int64_t i = 0; i < 8 * N; i++) v[i] = u[i];
    smooth(v, v3, 1);
    /* steps between voxels, not cells, and of the fourth order: a plain difference two cells wide flattens the steep way across the layers (8 voxels a layer) more than the slow way along them, and the grain would look up to half as slanted again as it is */
    for (int64_t z = 0; z < v3[0]; z++) for (int64_t y = 0; y < v3[1]; y++) for (int64_t x = 0; x < v3[2]; x++) {
        const int64_t c[3] = {z, y, x}, i = z * st[0] + y * st[1] + x, k = (z / 2 * h[1] + y / 2) * h[2] + x / 2;
        float d[3];
        for (int a = 0; a < 3; a++) {
            const int64_t t = st[a];
            if (c[a] > 1 && c[a] + 2 < v3[a]) d[a] = (8 * (v[i + t] - v[i - t]) - (v[i + 2 * t] - v[i - 2 * t])) / 12;
            else { const int64_t lo = c[a] ? i - t : i, hi = c[a] + 1 < v3[a] ? i + t : i; d[a] = (v[hi] - v[lo]) / (float)((hi - lo) / t); }
        }
        J[k] += d[0] * d[0], J[N + k] += d[1] * d[1], J[2 * N + k] += d[2] * d[2], J[3 * N + k] += d[0] * d[1], J[4 * N + k] += d[0] * d[2], J[5 * N + k] += d[1] * d[2];
    }
    for (int k = 0; k < 6; k++) smooth(J + k * N, h, 4);
    for (int64_t i = 0; i < N; i++) {
        double a[3] = {n[3 * i], n[3 * i + 1], n[3 * i + 2]};
        const double Q[3][3] = {{J[i], J[3 * N + i], J[4 * N + i]}, {J[3 * N + i], J[N + i], J[5 * N + i]}, {J[4 * N + i], J[5 * N + i], J[2 * N + i]}}, tr = Q[0][0] + Q[1][1] + Q[2][2];
        g[3 * i] = g[3 * i + 1] = g[3 * i + 2] = 0;
        if (a[0] * a[0] + a[1] * a[1] + a[2] * a[2] < 3600 || tr <= 0) continue;
        for (int k = 0; k < 24; k++) { double b[3], l = 1e-20; for (int r = 0; r < 3; r++) b[r] = (Q[r][0] * a[0] + Q[r][1] * a[1] + Q[r][2] * a[2]) / tr, l += b[r] * b[r]; l = 1 / sqrt(l); for (int r = 0; r < 3; r++) a[r] = b[r] * l; }
        const double s = a[0] * n[3 * i] + a[1] * n[3 * i + 1] + a[2] * n[3 * i + 2] < 0 ? -127 : 127;
        for (int r = 0; r < 3; r++) g[3 * i + r] = (int8_t)lrint(a[r] * s);
    }
    free(v), free(J);
}
/* a box's part.u8: blocks of 8^3 cells, 1 + 1000 x how far the grain's mean direction lies from the normals' mean, over a block's papyrus (short waves cancel, a steady drift stays); 0: hardly any papyrus */
static void partmap(const boxf *b)
{
    const int64_t *n = b->n, h[3] = {n[0] / 2, n[1] / 2, n[2] / 2}, m[3] = {(h[0] + 7) / 8, (h[1] + 7) / 8, (h[2] + 7) / 8}, N = h[0] * h[1] * h[2], M = m[0] * m[1] * m[2], o[3] = {0};
    uint8_t *u = xm((size_t)(8 * N)), *k = xm((size_t)N), *out = xm((size_t)M);
    int8_t *nv = xm(3 * (size_t)N), *g = xm(3 * (size_t)N);
    double *a = calloc((size_t)(4 * M), 8);
    if (!a) die("out of memory", nullptr);
    rdbox(b, "ct.u8", 1, n, o, n, u), rdbox(b, "m.u8", 1, h, o, h, k), rdbox(b, "n.i8", 3, h, o, h, nv), grain(u, nv, h, g);
    for (int64_t i = 0; i < N; i++) if (k[i] & M_PAP && !(k[i] & (M_MISSING | M_FLAKE)) && (g[3 * i] | g[3 * i + 1] | g[3 * i + 2])) {
        double *q = a + 4 * ((i / (h[1] * h[2]) / 8 * m[1] + i / h[2] % h[1] / 8) * m[2] + i % h[2] / 8);
        q[3]++;
        for (int r = 0; r < 3; r++) q[r] += (g[3 * i + r] - nv[3 * i + r]) / 127.;
    }
    for (int64_t j = 0; j < M; j++) { const double *q = a + 4 * j; out[j] = q[3] < 64 ? 0 : (uint8_t)fmin(1 + 1000 * sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) / q[3], 255); }
    char p[1200];
    snprintf(p, sizeof p, "%s/part.u8", b->path);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(out, 1, (size_t)M, f) != (size_t)M || fclose(f)) die("cannot write", p);
    free(u), free(k), free(out), free(nv), free(g), free(a);
}
static double parting(const boxf *b, const double o[3], double ext)   /* its mean over a window's blocks that hold papyrus */
{
    const int64_t m[3] = {(b->n[0] + 15) / 16, (b->n[1] + 15) / 16, (b->n[2] + 15) / 16}, z[3] = {0};
    uint8_t *p = xm((size_t)(m[0] * m[1] * m[2]));
    int64_t s = 0, k = 0;
    rdbox(b, "part.u8", 1, m, z, m, p);
    for (int64_t i = 0; i < m[0] * m[1] * m[2]; i++) {
        const int64_t c[3] = {i / (m[1] * m[2]), i / m[2] % m[1], i % m[2]};
        int in = p[i] > 0;
        for (int a = 0; a < 3; a++) in &= (double)(16 * c[a] + 8) >= o[a] && (double)(16 * c[a] + 8) < o[a] + ext;
        if (in) s += p[i] - 1, k++;
    }
    free(p);
    return k > 20 ? (double)s / (double)k : 0;
}
static double touching(const boxf *b, const double o[3], double ext)   /* the share of a window's papyrus that touches, from every twelfth plane */
{
    const int64_t n[3] = {b->n[0] / 2, b->n[1] / 2, b->n[2] / 2}, h = (int64_t)(ext / 2), e[3] = {1, h, h};
    uint8_t *m = xm((size_t)(h * h));
    int64_t t = 0, p = 0;
    for (int64_t z = 0; z < h; z += 12) {
        rdbox(b, "m.u8", 1, n, (int64_t[]){(int64_t)(o[0] / 2) + z, (int64_t)(o[1] / 2), (int64_t)(o[2] / 2)}, e, m);
        for (int64_t i = 0; i < h * h; i++) p += m[i] & 1, t += m[i] & 1 && m[i] & (M_IN | M_OUT);
    }
    free(m);
    return p > h * h ? (double)t / (double)p : 0;
}
/* the pool: boxes of the list's scrolls, drawn by render in the background while the net trains; each is used many times, the oldest replaced as windows are taken */
enum { MAXROUND = 32, MAXPOOL = 512 };
static struct { boxf b; int src, users, state; int64_t born; } POOL[MAXPOOL];   /* state: 0 nothing, 1 there, 2 to go */
static int NPOOL = 64, FRESH = 24, ROUND = 8, RCUBE;
static pthread_mutex_t PMU = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int64_t TAKEN;
static _Atomic int STOP;
static void unbox(const boxf *t)
{
    static const char *const F[] = {"box.txt", "ct.u8", "T.f32", "ph.f32", "uv.f32", "w.f32", "n.i8", "m.u8", "see.u8", "part.u8"};
    char p[1200];
    for (size_t i = 0; i < sizeof F / sizeof *F; i++) snprintf(p, sizeof p, "%s/%s", t->path, F[i]), remove(p);
    rmdir(t->path);
}
static double papyrus(const boxf *b)
{
    const int64_t n[3] = {b->n[0] / 2, b->n[1] / 2, b->n[2] / 2};
    uint8_t *m = xm((size_t)(n[1] * n[2]));
    int64_t p = 0, t = 0;
    for (int64_t z = n[0] / 8; z < n[0]; z += n[0] / 4) { rdbox(b, "m.u8", 1, n, (int64_t[]){z, 0, 0}, (int64_t[]){1, n[1], n[2]}, m); for (int64_t i = 0; i < n[1] * n[2]; i++) p += m[i] & 1, t++; }
    free(m);
    return (double)p / (double)t;
}
static void *renderer(void *)
{
    const char *e = getenv("CUBE_RENDER"), *d = getenv("CUBE_TMP");
    uint64_t r = SEED * 31 + (uint64_t)now();
    int src[4096], ns = 0, bad = 0;
    int64_t id = 0, asked = 0;
    for (int i = 0; i < NB[0] && ns < 4096; i++) if (BL[0][i].scr) src[ns++] = i;
    while (!atomic_load(&STOP)) {
        int have = 0;
        pthread_mutex_lock(&PMU);
        for (int i = 0; i < NPOOL; i++) have += POOL[i].state == 1;
        pthread_mutex_unlock(&PMU);
        if (have >= NPOOL && atomic_load(&TAKEN) < asked) { usleep(20000); continue; }
        const int k = src[id / ROUND % ns < ns && id < (int64_t)ns * ROUND ? (int)(id / ROUND) : (int)(rn(&r) % (uint64_t)ns)];   /* (each scroll once, then at random) */
        const boxf *b = &BL[0][k];
        char l[1200], c[3000];
        boxf t[MAXROUND];
        snprintf(l, sizeof l, "%s/cube-%d.list", d ? d : ".", (int)getpid());
        FILE *f = fopen(l, "w");
        if (!f) die("cannot write", l);
        for (int i = 0; i < ROUND; i++) {
            double o[3];
            for (int a = 0; a < 3; a++) { const double w = (double)RCUBE * b->um * 1e-3; o[a] = b->lo[a] + ru(&r) * fmax(b->hi[a] - b->lo[a] - w, 0); }
            t[i] = *b, t[i].scr = 0, snprintf(t[i].path, sizeof t[i].path, "%s/cube-%d-%lld", d ? d : ".", (int)getpid(), (long long)id++);
            fprintf(f, "%s %.4f,%.4f,%.4f %d,%d,%d\n", t[i].path, o[0], o[1], o[2], RCUBE, RCUBE, RCUBE);
        }
        fclose(f);
        snprintf(c, sizeof c, "%s %s --list %s --um %g --labels 1 %s > %s.log 2>&1", e ? e : "out/render", b->path, l, b->um, b->opt, l);
        if (system(c)) die("render failed:", c);
        remove(l), snprintf(c, sizeof c, "%s.log", l), remove(c);
        int kept = 0;
        for (int i = 0; i < ROUND; i++) {
            const char *why = boxtxt(&t[i], 1);
            if (why) die(why, t[i].path);
            if (papyrus(&t[i]) < .15) { unbox(&t[i]); continue; }
            if (PART > 0) partmap(&t[i]);
            kept++;
            boxf old = {0};
            for (;;) {   /* a free place, or the oldest box's once nobody reads it */
                pthread_mutex_lock(&PMU);
                int j = -1;
                for (int q = 0; q < NPOOL; q++) if (!POOL[q].state) { j = q; break; } else if (!POOL[q].users && (j < 0 || POOL[q].born < POOL[j].born)) j = q;
                if (j >= 0) { if (POOL[j].state) old = POOL[j].b; POOL[j].b = t[i], POOL[j].src = k, POOL[j].state = 1, POOL[j].born = id; }
                pthread_mutex_unlock(&PMU);
                if (j >= 0) break;
                usleep(1000);
            }
            if (*old.path) unbox(&old);
        }
        bad = kept ? 0 : bad + 1;
        if (bad > 20) die("no papyrus in 20 rounds of boxes of", b->path);
        asked = atomic_load(&TAKEN) + (int64_t)FRESH * kept;
    }
    for (int i = 0; i < NPOOL; i++) if (POOL[i].state) unbox(&POOL[i].b);
    return nullptr;
}
static pthread_t RTH;
static int RON;
static void pool_start(void)
{
    int any = 0;
    for (int i = 0; i < NB[0]; i++) any |= BL[0][i].scr;
    if (!any || RON) return;
    if (ROUND < 1 || ROUND > MAXROUND || NPOOL < ROUND || NPOOL > MAXPOOL) die("--round: 1 to 32, --pool: from that to 512", nullptr);
    RCUBE = ((int)ceil((double)S / SLO) + 4 + 15) / 16 * 16, RON = 1, pthread_create(&RTH, nullptr, renderer, nullptr);
}
static void pool_stop(void) { if (RON) pthread_join(RTH, nullptr); }
static int pool_take(uint64_t *r, int src, boxf *b)   /* a box of that scroll if there is one, else any */
{
    atomic_fetch_add(&TAKEN, 1);
    for (;;) {
        int c[MAXPOOL], n = 0, m = 0;
        pthread_mutex_lock(&PMU);
        for (int i = 0; i < NPOOL; i++) if (POOL[i].state == 1 && POOL[i].src == src) c[n++] = i;
        if (!n) for (int i = 0; i < NPOOL; i++) if (POOL[i].state == 1) c[n++] = i;
        if (n) m = c[rn(r) % (uint64_t)n], POOL[m].users++, *b = POOL[m].b;
        pthread_mutex_unlock(&PMU);
        if (n) return m;
        if (atomic_load(&STOP)) return -1;
        usleep(5000);
    }
}
static void pool_give(int m) { if (m < 0) return; pthread_mutex_lock(&PMU), POOL[m].users--, pthread_mutex_unlock(&PMU); }
/* The way the fibres run at cell j (z y x: c) of the crop e: along u on the sheet's inner side (dp < 0), along v on the outer. uv: the place on the flat sheet; n: the sheet's normal, any length. Of u and v the one that stays the same along a
   fibre: its slope, by differences to the cells beside it. It lies in the sheet, so two of the three axes will do. u and v are in mm, so a slope is 1 a mm; one far from that is a step to another sheet or a crack. 1: known */
static int way(const float *uv, const int64_t e[3], const int64_t c[3], int64_t j, float dp, const int8_t *n, double um, float f[3])
{
    const int64_t st[3] = {e[1] * e[2], e[2], 1};
    const int k = dp < 0;   /* on the inner side v is what stays */
    const float mm = (float)(2e-3 * um), l = sqrtf((float)(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]));
    if (isn(uv[2 * j]) || isn(dp) || fabsf(dp) < .06f || l < 60) return 0;
    const float N[3] = {(float)n[0] / l, (float)n[1] / l, (float)n[2] / l};
    float g[3] = {0}, s = 0;
    int miss = -1, m = 0;
    for (int a = 0; a < 3; a++) {
        float d = 0;
        int got = 0;
        for (int i = -1; i < 2; i += 2) {
            if (c[a] + i < 0 || c[a] + i >= e[a]) continue;
            const float *p = uv + 2 * (j + i * st[a]);
            if (isn(*p) || fabsf(p[0] - uv[2 * j]) > 2 * mm || fabsf(p[1] - uv[2 * j + 1]) > 2 * mm) continue;
            d += (float)i * (p[k] - uv[2 * j + k]), got++;
        }
        if (got) g[a] = d / ((float)got * mm); else miss = a, m++;
    }
    if (m > 1 || (m && fabsf(N[miss]) < .3f)) return 0;
    if (m) { for (int a = 0; a < 3; a++) if (a != miss) s += g[a] * N[a]; g[miss] = -s / N[miss], s = 0; }
    for (int a = 0; a < 3; a++) s += g[a] * N[a];
    for (int a = 0; a < 3; a++) g[a] -= s * N[a];
    f[0] = N[1] * g[2] - N[2] * g[1], f[1] = N[2] * g[0] - N[0] * g[2], f[2] = N[0] * g[1] - N[1] * g[0];
    const float r = sqrtf(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    if (!(r > .6f && r < 1.6f)) return 0;
    for (int a = 0; a < 3; a++) f[a] /= r;
    return 1;
}
/* the part of a window that is shown: within R voxels of c, by the largest of the three distances or (ball) the straight one; soft: over how many voxels what is beyond comes in; other: another window's CT, null: nothing */
typedef struct { double c[3], R, soft; int ball; const uint8_t *other; } part;
static double beyond(const part *p, double z, double y, double x)   /* voxels beyond its rim; under 0: inside */
{
    const double a = fabs(z - p->c[0]), b = fabs(y - p->c[1]), c = fabs(x - p->c[2]);
    return (p->ball ? sqrt(a * a + b * b + c * c) : fmax(a, fmax(b, c))) - p->R;
}
static int make(win *w, int q, uint64_t seed, int aug, double conv);
static int choose(part *p, uint64_t seed, int q, double conv)   /* 1: a part is to be shown */
{
    static _Thread_local win o;
    uint64_t r = seed ^ 0x6e656172ull;
    if (ru(&r) >= NEAR) return 0;
    const double hi = fmin(80, .42 * (double)S), lo = fmin(20, hi / 2);
    p->R = lo + ru(&r) * (hi - lo), p->ball = (int)(rn(&r) & 1), p->soft = rn(&r) & 1 ? 2 + 14 * ru(&r) : 0, p->other = nullptr;
    for (int a = 0; a < 3; a++) p->c[a] = p->R + ru(&r) * ((double)(S - 1) - 2 * p->R);
    if (rn(&r) & 1) {
        if (!o.u) o = walloc(1);
        for (int k = 0; make(&o, q, rn(&r) | 1ull << 63, 2, conv); k++) if (atomic_load(&STOP)) return 0; else if (k > 200) die("no windows with papyrus", nullptr);
        p->other = o.u;
    }
    return 1;
}
/* a random window of list q; aug: turned about, scaled, its greys changed (2: and never shown in part). 0: made */
/* the map of --warp: what the window shows at p lies in the box at p + N f(p). f on the window's own lattice, every 4 voxels from -2 on, m nodes a side, in voxels of the box; g: its slope along the window's axes, a voxel of the window */
typedef struct { double N[3], most; int64_t m; float *f, *g; } bend;
static double bent(const bend *b, double z, double y, double x, float g[3])
{
    const double p[3] = {(z + 2) / 4, (y + 2) / 4, (x + 2) / 4};
    int64_t c[3];
    double h[3], v = 0;
    for (int a = 0; a < 3; a++) c[a] = (int64_t)fmin(fmax(p[a], 0), (double)b->m - 1.001), h[a] = p[a] - (double)c[a];
    if (g) g[0] = g[1] = g[2] = 0;
    for (int k = 0; k < 8; k++) {
        const int64_t j = ((c[0] + (k >> 2)) * b->m + c[1] + (k >> 1 & 1)) * b->m + c[2] + (k & 1);
        const double q = (k >> 2 ? h[0] : 1 - h[0]) * (k >> 1 & 1 ? h[1] : 1 - h[1]) * (k & 1 ? h[2] : 1 - h[2]);
        v += q * b->f[j];
        if (g) for (int a = 0; a < 3; a++) g[a] += (float)(q * b->g[3 * j + a]);
    }
    return v;
}
/* N: the direction the normals share, of papyrus cells; st[a]: how far the box's voxel under the window's next one along its axis a lies along the box's axis pm[a]; room: how far a place may move */
static void bending(bend *b, uint64_t r, const int8_t *nv, const uint8_t *mk, size_t E, const int *pm, const double st[3], double ext, double room)
{
    double A[3][3] = {0}, N[3] = {.5, .6, .62}, U[3], V[3], l;
    for (size_t i = 0; i < E; i += 5) if (mk[i] & M_PAP) for (int c = 0; c < 9; c++) A[c / 3][c % 3] += nv[3 * i + (size_t)(c / 3)] * nv[3 * i + (size_t)(c % 3)];
    for (int k = 0; k < 60; k++) {
        double t[3];
        for (int a = 0; a < 3; a++) t[a] = A[a][0] * N[0] + A[a][1] * N[1] + A[a][2] * N[2] + 1e-9 * N[a];
        l = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
        for (int a = 0; a < 3; a++) N[a] = t[a] / l;
    }
    const int s = fabs(N[0]) < .6 ? 0 : 1;
    for (int a = 0; a < 3; a++) U[a] = (a == s) - N[s] * N[a];
    l = sqrt(U[0] * U[0] + U[1] * U[1] + U[2] * U[2]);
    for (int a = 0; a < 3; a++) U[a] /= l;
    for (int a = 0; a < 3; a++) V[a] = N[(a + 1) % 3] * U[(a + 2) % 3] - N[(a + 2) % 3] * U[(a + 1) % 3];
    /* along N every 2 voxels from the middle, across every 10: the stretch, and what it adds up to */
    enum { W = 20 };
    const double L = log(1.7), D = 2, C = 10, R = .87 * ext + 8;
    const int64_t hn = (int64_t)ceil(R / D), nn = 2 * hn + 1, hu = (int64_t)ceil(R / C), nu = 2 * hu + 1;
    double k[W][4], sum = 0;
    float *F = xm(4 * (size_t)(nu * nu * nn));
    for (int w = 0; w < W; w++) { const double q = 2 * M_PI / (30 * pow(200. / 30, ru(&r))), e = 2 * M_PI / (150 * pow(500. / 150, ru(&r))), t = 2 * M_PI * ru(&r); k[w][0] = q, k[w][1] = e * cos(t), k[w][2] = e * sin(t), k[w][3] = 2 * M_PI * ru(&r); }
    for (int64_t u = 0; u < nu; u++) for (int64_t v = 0; v < nu; v++) {
        float *f = F + (u * nu + v) * nn;
        memset(f, 0, 4 * (size_t)nn);
        for (int w = 0; w < W; w++) {
            const double t = k[w][1] * (double)(u - hu) * C + k[w][2] * (double)(v - hu) * C + k[w][3] - k[w][0] * D * (double)hn, c = 2 * cos(k[w][0] * D);
            double x = cos(t), y = cos(t - k[w][0] * D);
            for (int64_t i = 0; i < nn; i++) { const double z = c * x - y; f[i] += (float)x, y = x, x = z; }
        }
        for (int64_t i = 0; i < nn; i++) f[i] = expf(-(float)L * tanhf(f[i] * (float)(WARP * sqrt(2. / W) / L))), sum += f[i];
    }
    const float mean = (float)(sum / (double)(nu * nu * nn));
    for (int64_t j = 0; j < nu * nu; j++) {
        float *f = F + j * nn, a = 0, o = f[hn] / mean - 1, x = o;
        f[hn] = 0;
        for (int64_t i = hn + 1; i < nn; i++) { const float y = f[i] / mean - 1; a += (float)D * .5f * (x + y), x = y, f[i] = a; }
        a = 0, x = o;
        for (int64_t i = hn - 1; i >= 0; i--) { const float y = f[i] / mean - 1; a -= (float)D * .5f * (x + y), x = y, f[i] = a; }
    }
    const int64_t m = b->m = S / 4 + 2;
    b->f = xm(4 * (size_t)(m * m * m)), b->g = xm(12 * (size_t)(m * m * m)), memcpy(b->N, N, sizeof N);
    float lo = 1e9f, hi = -1e9f;
    for (int64_t i = 0; i < m * m * m; i++) {
        const int64_t c[3] = {i / (m * m), i / m % m, i % m};
        double d[3], n = 0, u = 0, v = 0, z = 0;
        for (int a = 0; a < 3; a++) d[pm[a]] = (double)(4 * c[a] - 2) * st[a] - (double)(S - 1) / 2 * st[a];
        for (int a = 0; a < 3; a++) n += d[a] * N[a], u += d[a] * U[a], v += d[a] * V[a];
        const double q[3] = {fmin(fmax(u / C + (double)hu, 0), (double)nu - 1.001), fmin(fmax(v / C + (double)hu, 0), (double)nu - 1.001), fmin(fmax(n / D + (double)hn, 0), (double)nn - 1.001)};
        const int64_t x[3] = {(int64_t)q[0], (int64_t)q[1], (int64_t)q[2]};
        for (int e = 0; e < 8; e++) z += (e >> 2 ? q[0] - (double)x[0] : 1 - q[0] + (double)x[0]) * (e >> 1 & 1 ? q[1] - (double)x[1] : 1 - q[1] + (double)x[1]) * (e & 1 ? q[2] - (double)x[2] : 1 - q[2] + (double)x[2]) * F[((x[0] + (e >> 2)) * nu + x[1] + (e >> 1 & 1)) * nn + x[2] + (e & 1)];
        b->f[i] = (float)z, lo = fminf(lo, b->f[i]), hi = fmaxf(hi, b->f[i]);
    }
    free(F);
    b->most = .5 * (hi - lo);
    room /= fmax(fabs(N[0]), fmax(fabs(N[1]), fabs(N[2])));   /* (along an axis of the box) */
    const float mid = .5f * (lo + hi), z = b->most > room ? (float)(room / b->most) : 1;
    for (int64_t i = 0; i < m * m * m; i++) b->f[i] = (b->f[i] - mid) * z;
    const int64_t e[3] = {m * m, m, 1};
    for (int64_t i = 0; i < m * m * m; i++) for (int a = 0; a < 3; a++) {
        const int64_t c = i / e[a] % m, i0 = c ? i - e[a] : i, i1 = c + 1 < m ? i + e[a] : i;
        b->g[3 * i + a] = (b->f[i1] - b->f[i0]) / (float)(4 * ((i1 - i0) / e[a]));
    }
}
/* a real box's labels as a drawn one's. T: the turn where it is known; ph: the same and, for reading between cells, carried on by its slope one cell into the unknown; the normals are the slope, where the turn is known on some side along every axis */
static void rdreal(const boxf *b, const int64_t n[3], const int64_t o[3], const int64_t e[3], float *ph, float *T, int8_t *nv)
{
    const int64_t N = e[0] * e[1] * e[2], st[3] = {e[1] * e[2], e[2], 1};
    int16_t *k = xm(2 * (size_t)N);
    float *sl = xm(12 * (size_t)N);   /* turns x 512 a cell; not known: the first is NaN */
    rdbox(b, "ph.i16", 2, n, o, e, k);
    uint8_t *near = xm((size_t)N), *u = xm((size_t)N);   /* 1: known, or beside a known cell (corners too) */
    for (int64_t i = 0; i < N; i++) near[i] = k[i] != -32768;
    for (int a = 0; a < 3; a++) {
        const int64_t d = st[a], L = d * e[a];
        memcpy(u, near, (size_t)N);
        for (int64_t j = 0; j < N; j += L) {
            for (int64_t i = j; i < j + L - d; i++) near[i] |= u[i + d];
            for (int64_t i = j + d; i < j + L; i++) near[i] |= u[i - d];
        }
    }
    for (int64_t z = 0, i = 0; z < e[0]; z++) for (int64_t y = 0; y < e[1]; y++) for (int64_t x = 0; x < e[2]; x++, i++) {
        const int64_t c[3] = {z, y, x};
        const int v = k[i];
        float g[3] = {0}, l = 0;
        int ok = 1;
        if (v == -32768) { ph[i] = T[i] = sl[3 * i] = NAN, nv[3 * i] = nv[3 * i + 1] = nv[3 * i + 2] = 0; continue; }
        ph[i] = T[i] = (float)v / 512;
        for (int a = 0; a < 3 && ok; a++) {
            const int64_t p = c[a] + 1 < e[a] && k[i + st[a]] != -32768 && abs(k[i + st[a]] - v) < 256 ? i + st[a] : i, m = c[a] && k[i - st[a]] != -32768 && abs(k[i - st[a]] - v) < 256 ? i - st[a] : i;
            if (p == m) ok = 0; else g[a] = (float)(k[p] - k[m]) * (p - m == st[a] ? 1.f : .5f);
        }
        l = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        for (int a = 0; a < 3; a++) sl[3 * i + a] = ok ? g[a] : NAN, nv[3 * i + a] = ok && l > 5 ? (int8_t)lrintf(127 * g[a] / l) : 0;   /* (under a hundredth of a turn a cell it points nowhere) */
    }
    for (int64_t z = 0, i = 0; z < e[0]; z++) for (int64_t y = 0; y < e[1]; y++) for (int64_t x = 0; x < e[2]; x++, i++) {
        if (!near[i] || k[i] != -32768) continue;
        float s = 0;
        int m = 0;
        for (int64_t a = z ? -1 : 0; a <= (z + 1 < e[0]); a++) for (int64_t b_ = y ? -1 : 0; b_ <= (y + 1 < e[1]); b_++) for (int64_t c = x ? -1 : 0; c <= (x + 1 < e[2]); c++) {
            const int64_t j = i + a * st[0] + b_ * st[1] + c;
            if (k[j] != -32768 && !isn(sl[3 * j])) s += (float)k[j] - (float)a * sl[3 * j] - (float)b_ * sl[3 * j + 1] - (float)c * sl[3 * j + 2], m++;
        }
        if (m) ph[i] = s / (float)m / 512;
    }
    free(near), free(u);
    free(k), free(sl);
}
/* ---- the window at 2.4 um (--fine DIR) ----
   DIR/NAME.fine: the scan of box NAME at four times its resolution, in volcomp chunks of 128^3 (`boxpack fine` writes them; the container of src/boxpack.h with one array, `fine`, and in its text `off Z Y X`: the box's first corner in it).
   A box without one is enlarged: scans of 8 to 9 um have no more, and the net has to read those too. The labels are the same either way */
static _Atomic int64_t NFINE, NCOARSE;
static const char *finename(const boxf *b, char *p, size_t n)
{
    const char *s = strrchr(b->path, '/');
    s = s ? s + 1 : b->path;
    const size_t l = strlen(s);
    return snprintf(p, n, "%s/%.*s.fine", FINE, (int)(l > 4 && !strcmp(s + l - 4, ".syn") ? l - 4 : l), s), p;
}
static int8_t NTAB[(1 << 16) + 1024];   /* noise of spread 32, read from a place of its own for every row */
static void noisetab(void) { uint64_t r = 0x6e6f697365ull; for (size_t i = 0; i < sizeof NTAB; i++) NTAB[i] = (int8_t)lrint(fmin(fmax(32 * sqrt(-2 * log(1 - ru(&r) * .9998)) * cos(2 * M_PI * ru(&r)), -127), 127)); }
static void mixrow(const uint8_t *a, const uint8_t *b, double f, int64_t n, uint8_t *o)   /* reads and writes up to 31 past n */
{
    const int k = f * 127 < 1 ? 1 : (int)lrint(f * 127);   /* (128 is no int8, it is -128: at a whole place 127 and 1) */
    const __m256i w = _mm256_set1_epi16((int16_t)(k << 8 | (128 - k))), h = _mm256_set1_epi16(64);   /* (128 - k and k by turns, of 128) */
    for (int64_t i = 0; i < n; i += 32) {
        const __m256i x = _mm256_loadu_si256((const __m256i *)(a + i)), y = _mm256_loadu_si256((const __m256i *)(b + i));
        const __m256i lo = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(x, y), w), hi = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(x, y), w);
        _mm256_storeu_si256((__m256i *)(o + i), _mm256_packus_epi16(_mm256_srli_epi16(_mm256_add_epi16(lo, h), 7), _mm256_srli_epi16(_mm256_add_epi16(hi, h), 7)));
    }
}
/* 16 rows of 16 bytes turned into its columns; a, b: from row to row */
static void turn16(const uint8_t *s, int64_t a, uint8_t *d, int64_t b)
{
    __m128i x[16], y[16];
    for (int i = 0; i < 16; i++) x[i] = _mm_loadu_si128((const __m128i *)(s + i * a));
    for (int k = 0; k < 2; k++) {   /* (four rounds of row i with row i + 8) */
        for (int i = 0; i < 8; i++) y[2 * i] = _mm_unpacklo_epi8(x[i], x[i + 8]), y[2 * i + 1] = _mm_unpackhi_epi8(x[i], x[i + 8]);
        for (int i = 0; i < 8; i++) x[2 * i] = _mm_unpacklo_epi8(y[i], y[i + 8]), x[2 * i + 1] = _mm_unpackhi_epi8(y[i], y[i + 8]);
    }
    for (int i = 0; i < 16; i++) _mm_storeu_si128((__m128i *)(d + i * b), x[i]);
}
/* src [e]; window axis a runs along its axis pm[a], from p0[a] in steps of st[a] (2 at most), both in its voxels; the first axes are the same. out [N^3], N a multiple of 32 */
static void fineview(const uint8_t *src, const int64_t e[3], const int *pm, const double p0[3], const double st[3], const uint8_t lut[256], double noise, uint64_t seed, int64_t N, uint8_t *out)
{
    if (pm[0]) die("--fine: --perm 0 or 2", nullptr);
    const int tr = pm[1] == 2, wr = tr ? 2 : 1, wc = tr ? 1 : 2;   /* rows run along the box's last axis; if that is the window's y, a plane is turned at the end */
    if (fabs(st[wc]) > 2) die("--fine: a scale under a half", nullptr);
    uint8_t *pl = calloc((size_t)(e[1] * e[2]) + 64, 1), *row = xm((size_t)e[2] + 64), *q = xm((size_t)(N * N) + 64);
    /* a row, 8 voxels at a time: they lie between 16 neighbours of the box from at[] on; each takes its two (sh), by weights of 128 (wt) */
    int32_t *at = xm(4 * (size_t)(N / 8));
    uint8_t *sh = xm(2 * (size_t)N);
    int8_t *wt = xm(2 * (size_t)N);
    int64_t c0 = e[2], c1 = 0;
    for (int64_t g = 0; g < N; g += 8) {
        int64_t i0[8], lo = e[2];
        for (int64_t i = 0; i < 8; i++) {
            const double p = fmin(fmax(p0[wc] + st[wc] * (double)(g + i), 0), (double)e[2] - 1.001);
            const int k = (int)lrint((p - floor(p)) * 127);
            i0[i] = (int64_t)p, lo = i0[i] < lo ? i0[i] : lo, c1 = i0[i] + 2 > c1 ? i0[i] + 2 : c1, wt[2 * (g + i)] = (int8_t)(k ? 128 - k : 127), wt[2 * (g + i) + 1] = (int8_t)(k ? k : 1);   /* (128 is no int8: 127 and 1) */
        }
        for (int64_t i = 0; i < 8; i++) sh[2 * (g + i)] = (uint8_t)(i0[i] - lo), sh[2 * (g + i) + 1] = (uint8_t)(i0[i] - lo + 1);
        at[g / 8] = (int32_t)lo, c0 = lo < c0 ? lo : c0;
    }
    uint8_t lb[16], ls[16];   /* the greys' curve: as it is under 16, else straight between every 16th grey (a grey off at most) */
    for (int i = 0; i < 16; i++) lb[i] = lut[16 * i], ls[i] = (uint8_t)(i < 15 ? lut[16 * i + 16] - lut[16 * i] : (lut[255] - lut[240]) * 16 / 15);
#define X2(t) _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(t)))
    const __m256i first = X2(lut), base = X2(lb), rise = X2(ls), low = _mm256_set1_epi8(15), h8 = _mm256_set1_epi16(8), k16 = _mm256_set1_epi8(16);
#undef X2
    const __m256i am = _mm256_set1_epi16((int16_t)fmin(lrint(noise * 1024), 32767)), h64 = _mm256_set1_epi16(64), top = _mm256_set1_epi8((char)0x80), one = _mm256_set1_epi8(1), none = _mm256_setzero_si256();   /* (the table's spread is 32) */
    uint64_t r = seed ^ 0x66696e65ull;
    const double w0 = fmin(p0[wr], p0[wr] + st[wr] * (double)(N - 1)), w1 = fmax(p0[wr], p0[wr] + st[wr] * (double)(N - 1));   /* the rows the window reaches */
    const int64_t r0 = (int64_t)fmax(w0 - 1, 0), r1 = (int64_t)fmin(w1 + 3, (double)e[1]);
    for (int64_t z = 0; z < N; z++) {
        const double pz = fmin(fmax(p0[0] + st[0] * (double)z, 0), (double)e[0] - 1.001);
        const uint8_t *a = src + (int64_t)pz * e[1] * e[2];
        for (int64_t y = r0; y < r1; y++) mixrow(a + y * e[2] + c0, a + (y + e[1]) * e[2] + c0, pz - floor(pz), c1 - c0, pl + y * e[2] + c0);
        uint8_t *o = tr ? q : out + z * N * N;
        for (int64_t y = 0; y < N; y++) {
            const double py = fmin(fmax(p0[wr] + st[wr] * (double)y, 0), (double)e[1] - 1.001);
            const uint8_t *b = pl + (int64_t)py * e[2];
            mixrow(b + c0, b + e[2] + c0, py - floor(py), c1 - c0, row + c0);
            uint8_t *d = o + y * N;
            const int8_t *g = NTAB + (rn(&r) & 0xffc0);
            for (int64_t x = 0; x < N; x += 32) {
                __m256i v[2];
                for (int k = 0; k < 2; k++) {
                    const int64_t i = x + 16 * k;
                    const __m256i u = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(row + at[i / 8]))), _mm_loadu_si128((const __m128i *)(row + at[i / 8 + 1])), 1);
                    v[k] = _mm256_srli_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(u, _mm256_loadu_si256((const __m256i *)(sh + 2 * i))), _mm256_loadu_si256((const __m256i *)(wt + 2 * i))), h64), 7);
                }
                const __m256i u = _mm256_permute4x64_epi64(_mm256_packus_epi16(v[0], v[1]), 0xD8), t = _mm256_loadu_si256((const __m256i *)(g + x));
                const __m256i ui = _mm256_and_si256(_mm256_srli_epi16(u, 4), low), ul = _mm256_and_si256(u, low), cb = _mm256_shuffle_epi8(base, ui), cs = _mm256_shuffle_epi8(rise, ui);
                const __m256i cl = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(cb, cs), _mm256_unpacklo_epi8(k16, ul)), ch = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(cb, cs), _mm256_unpackhi_epi8(k16, ul));
                const __m256i c = _mm256_blendv_epi8(_mm256_packus_epi16(_mm256_srli_epi16(_mm256_add_epi16(cl, h8), 4), _mm256_srli_epi16(_mm256_add_epi16(ch, h8), 4)), _mm256_shuffle_epi8(first, ul), _mm256_cmpeq_epi8(ui, none));
                const __m256i n = _mm256_packs_epi16(_mm256_mulhrs_epi16(_mm256_srai_epi16(_mm256_unpacklo_epi8(t, t), 8), am), _mm256_mulhrs_epi16(_mm256_srai_epi16(_mm256_unpackhi_epi8(t, t), 8), am));
                const __m256i w = _mm256_xor_si256(_mm256_adds_epi8(_mm256_xor_si256(c, top), n), top);
                _mm256_storeu_si256((__m256i *)(d + x), _mm256_andnot_si256(_mm256_cmpeq_epi8(c, none), _mm256_max_epu8(w, one)));   /* (0 is not papyrus and stays so) */
            }
        }
        if (tr) for (int64_t y = 0; y < N; y += 16) for (int64_t x = 0; x < N; x += 16) turn16(q + x * N + y, N, out + (z * N + y) * N + x, N);
    }
    free(pl), free(row), free(q), free(at), free(sh), free(wt);
}
/* Boxes' fine views stay in memory, --fine-keep of them (1.1 GB a box of 256^3): to open one is a second of a core, a window from it .16 s. The training takes its windows from FTURN of them by turns, every one FUSE times over, in other places, turned and lit otherwise (workers' LINE);
   they change an eighth at a time, and there is room for the next two eighths, opened beforehand, and for the last one, which somebody may still read. (Until 28 December 2026 it went through 40 boxes with room for 22: every window opened its box anew) */
enum { FUSE = 8, FMOST = 64 };
static int FKEEP = 22, FTURN = 16;
static struct { char p[1300]; uint8_t *v; int64_t n[3]; double off[3]; int refs, ready; int64_t used; } FV[FMOST];
static pthread_mutex_t FMU = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t FCV = PTHREAD_COND_INITIALIZER;
static int64_t FTICK;
static int fopenbox(const boxf *b, const char *p)   /* its place in FV, held until fdone(); -1: there is no such file */
{
    struct stat sb;
    if (stat(p, &sb)) return -1;
    pthread_mutex_lock(&FMU);
    for (;;) {
        int at = -1, old = -1;
        for (int i = 0; i < FKEEP; i++) if (!strcmp(FV[i].p, p)) at = i; else if (!FV[i].refs && (old < 0 || FV[i].used < FV[old].used)) old = i;
        if (at >= 0) {
            FV[at].refs++, FV[at].used = ++FTICK;
            while (!FV[at].ready) pthread_cond_wait(&FCV, &FMU);
            pthread_mutex_unlock(&FMU);
            return at;
        }
        if (old < 0) { pthread_cond_wait(&FCV, &FMU); continue; }
        FV[old].refs = 1, FV[old].used = ++FTICK, FV[old].ready = 0, snprintf(FV[old].p, sizeof FV->p, "%s", p), free(FV[old].v), FV[old].v = nullptr;
        pthread_mutex_unlock(&FMU);
        pk_box q;
        const pk_arr *a = pk_open(&q, p) ? nullptr : pk_find(&q, "fine");
        double f[3];
        int64_t lo[3];
        if (!a || sscanf(q.txt, "off %lf %lf %lf", f, f + 1, f + 2) != 3) die("not a fine view:", p);
        for (int i = 0; i < 3; i++) {   /* (the box alone, 4 voxels round it: its chunks reach further) */
            const int64_t hi = (int64_t)ceil(f[i]) + 4 * b->n[i] + 4;
            lo[i] = (int64_t)f[i] > 4 ? (int64_t)f[i] - 4 : 0, FV[old].n[i] = (hi < a->n[i] ? hi : a->n[i]) - lo[i], FV[old].off[i] = f[i] - (double)lo[i];
        }
        uint8_t *v = xm((size_t)(FV[old].n[0] * FV[old].n[1] * FV[old].n[2]) + 64);
        if (pk_read(&q, "fine", lo, FV[old].n, v)) die("cannot read", p);
        free(q.txt), pthread_mutex_lock(&FMU), FV[old].v = v, FV[old].ready = 1, pthread_cond_broadcast(&FCV), pthread_mutex_unlock(&FMU);
        return old;
    }
}
static void fdone(int i) { pthread_mutex_lock(&FMU), FV[i].refs--, pthread_cond_broadcast(&FCV), pthread_mutex_unlock(&FMU); }
static _Thread_local int LINE = -1;   /* the box the window is to come from; -1: drawn by lot */
/* --self: where a window's two crops lie in it, in cells of 8 voxels, the teacher's and the student's, and the student's look; r: the numbers go on from there. seed: views()'s; make() needs them before, for the 2.4 um views, and finds it in VS */
typedef struct { int64_t ot[3], os[3]; double gm, ct, br, ns, bl; uint64_t r; } look;
static look looks(uint64_t seed)
{
    look L = {.r = seed ^ 0x73656c66ull};
    const int64_t k = (S - SELF) / 8;
    for (int a = 0; a < 3; a++) L.ot[a] = (int64_t)(rn(&L.r) % (uint64_t)(k + 1)), L.os[a] = (int64_t)(rn(&L.r) % (uint64_t)(k + 1));
    L.gm = exp((ru(&L.r) - .5) * .8), L.ct = exp((ru(&L.r) - .5) * .5), L.br = (ru(&L.r) - .5) * 40, L.ns = ru(&L.r) < .7 ? ru(&L.r) * 12 : 0, L.bl = ru(&L.r) < .5 ? ru(&L.r) * .8 : 0;
    return L;
}
static float looked(const look *L, int v) { return (float)((255 * pow(v / 255., L->gm) - 110) * L->ct + 110 + L->br); }
static _Thread_local uint64_t VS;
/* the window's fine view: o, st, fl, pm as make() has them, in the box's voxels; ct [ec] at lo: the box's own picture, which is enlarged where there is no finer one, or coarse says so. cr, N: of the window's crop that begins at cell cr of 8 voxels (none: at 0), N voxels a side; L: in this look */
static void fine(const boxf *b, const double o[3], double st, int fl, const int *pm, const uint8_t *ct, const int64_t lo[3], const int64_t ec[3], double gm, double noise, uint64_t seed, int coarse, const int64_t *cr, int64_t N, const look *L, uint8_t *out)
{
    char p[1300];
    uint8_t lut[256];
    for (int i = 0; i < 256; i++) lut[i] = (uint8_t)(i ? fmax(1, rint(255 * pow(i / 255., gm))) : 0);
    if (L) for (int i = 1; i < 256; i++) lut[i] = (uint8_t)fmin(fmax(looked(L, lut[i]) + .5, 1), 255);
    double off[3] = {0}, k = 1, p0[3], s1[3];
    int64_t e[3], l[3] = {0};
    uint8_t *own = nullptr;
    const int at = coarse ? -1 : fopenbox(b, finename(b, p, sizeof p));
    if (at >= 0) k = 4, memcpy(e, FV[at].n, 24), memcpy(off, FV[at].off, 24), atomic_fetch_add(&NFINE, 1);
    else memcpy(l, lo, 24), memcpy(e, ec, 24), own = xm((size_t)(e[0] * e[1] * e[2]) + 64), memcpy(own, ct, (size_t)(e[0] * e[1] * e[2])), atomic_fetch_add(&NCOARSE, 1);
    for (int a = 0; a < 3; a++) {   /* the fine voxel i lies (i + .5) / 4 of a window voxel from the window's edge, at o + that x st - .5 in the box's voxels (from the other edge if turned), and a place p there is (p + .5) k - .5 + off here */
        const int d = pm[a];
        const double c0 = cr ? 8 * (double)cr[a] : 0;
        p0[a] = (o[d] + (fl >> a & 1 ? (double)S - c0 - .125 : c0 + .125) * st) * k - .5 + off[d] - (double)l[d], s1[a] = (fl >> a & 1 ? -.25 : .25) * st * k;
    }
    fineview(at >= 0 ? FV[at].v : own, e, pm, p0, s1, lut, noise, seed, 4 * N, out), free(own);
    if (at >= 0) fdone(at);
}
/* a cube softened along each axis in turn, k 256ths of a voxel going to either side: (1 - 2 k, k, k); nothing over an empty voxel */
static void soft(uint8_t *u, int64_t N, int k)
{
    uint8_t *was = xm(2 * (size_t)N), *a = was, *c = was + N;   /* the row before and this one, as they were */
#define SOFT(p, m, q, j) do { const int t = (c[j] * (256 - 2 * k) + ((m) + (q)) * k + 128) >> 8; (p)[j] = c[j] && (m) && (q) ? (uint8_t)t : c[j]; } while (0)
    for (int ax = 0; ax < 2; ax++) for (int64_t l = 0; l < N; l++) {
        const int64_t d = ax ? N : N * N;
        uint8_t *p = u + (ax ? l * N * N : l * N);
        memcpy(a, p, (size_t)N);
        for (int64_t i = 1; i + 1 < N; i++) {
            uint8_t *r = p + i * d, *t = a;
            const uint8_t *n = r + d;
            memcpy(c, r, (size_t)N);
            for (int64_t j = 0; j < N; j++) SOFT(r, a[j], n[j], j);
            a = c, c = t;
        }
    }
    for (int64_t l = 0; l < N * N; l++) { uint8_t *p = u + l * N; memcpy(c, p, (size_t)N); for (int64_t j = 1; j + 1 < N; j++) SOFT(p, c[j - 1], c[j + 1], j); }
#undef SOFT
    free(was);
}
static int make(win *w, int q, uint64_t seed, int aug, double conv)
{
    uint64_t r = seed;
    const int wp = aug && WARP > 0;
    int line = (int)(rn(&r) % (uint64_t)NB[q]);   /* (LINE: drawn, but not used) */
    if (NKIND && !q) { double s = 0, u; int k = 0; for (int i = 0; i < NKIND; i++) s += KIND[i].p; u = ru(&r) * s; while (k + 1 < NKIND && (u -= KIND[k].p) >= 0) k++; line = KIND[k].from + (int)(rn(&r) % (uint64_t)KIND[k].n); }
    if (LINE >= 0) line = LINE;
    const boxf *b = &BL[q][line];
    boxf tmp;
    int held = -1;
    double s = SLO * pow(SHI / SLO, ru(&r));
    if (b->scr) { if (q) die("draw the boxes to check on beforehand:", b->path); if ((held = pool_take(&r, line, &tmp)) < 0) return 1; b = &tmp; }
    const int64_t mn = b->n[0] < b->n[1] ? b->n[0] < b->n[2] ? b->n[0] : b->n[2] : b->n[1] < b->n[2] ? b->n[1] : b->n[2];
    if (mn < S + 4) die("a box smaller than the window and 4 voxels:", b->path);
    s = fmax(s, (double)S / ((double)(mn - 4) - (wp ? fmin(28, .15 * (double)S) : 0)));
    const double st = 1 / s, ext = (double)S * st, room = wp ? fmin(40, ((double)(mn - 4) - ext) / 2) : 0;   /* room: how far --warp may move a place */
    double o[3] = {0}, bt = -1;
    uint64_t rp = seed ^ 0x70617274ull;
    const int off = aug && PART > 0 && ru(&rp) < PART;   /* where the grain leaves the sheet, not where sheets touch */
    for (int k = 0, nt = (ru(&r) < HARD && !b->real) | off ? 4 : 1; k < nt; k++) {
        double c[3];
        for (int a = 0; a < 3; a++) c[a] = 1 + room + ru(&r) * ((double)b->n[a] - ext - 3 - 2 * room);
        const double t = nt > 1 ? off ? parting(b, c, ext) : touching(b, c, ext) : 0;
        if (t > bt) bt = t, memcpy(o, c, sizeof o);
    }
    if (PLACE) memcpy(o, PLACE, sizeof o);
    const int fl = aug ? (int)(rn(&r) & 7) * FLIP : 0;
    const int *pm = PM[aug && PERM ? rn(&r) % (PERM == 2 ? 2 : 6) : 0];   /* window axis i runs along the box's axis pm[i] */
    if (w->cen) {   /* (numbers of its own. In training one window in seven is not told, and the line is wrong by 1.5 mm (a deviation) along each axis: no line is better known) */
        uint64_t rc = seed ^ 0x63656e74ull;
        const double lost = ru(&rc), g = sqrt(-2 * log(1 - ru(&rc) * .9999)) * 1500 / b->um, h = 2 * M_PI * ru(&rc), dy = aug ? g * cos(h) : 0, dx = aug ? g * sin(h) : 0;
        if (b->mid && !(aug && lost < .15)) centre_field((double[]){b->ax[0] + dy, b->ax[1] + dx, b->ax[2] + dy, b->ax[3] + dx}, (double)b->n[0], o, st, fl, pm, w->cen), atomic_fetch_add(&NTOLD, 1);
        else memset(w->cen, 0, 4 * (size_t)CC);
    }
    const int64_t e = (int64_t)ceil(ext + 2 * room) + 3;
    int64_t lo[3], lh[3], eh[3], nh[3];
    for (int a = 0; a < 3; a++) {
        lo[a] = (int64_t)(o[a] - room), lo[a] = lo[a] > b->n[a] - e ? b->n[a] - e : lo[a], lo[a] = lo[a] < 0 ? 0 : lo[a];
        nh[a] = b->n[a] / 2, eh[a] = e / 2 + 3 < nh[a] ? e / 2 + 3 : nh[a], lh[a] = lo[a] / 2 - 1, lh[a] = lh[a] < 0 ? 0 : lh[a] > nh[a] - eh[a] ? nh[a] - eh[a] : lh[a];
    }
    int64_t ec[3];
    for (int a = 0; a < 3; a++) ec[a] = e < b->n[a] ? e : b->n[a];
    const size_t E = (size_t)(eh[0] * eh[1] * eh[2]);
    uint8_t *ct = xm((size_t)(ec[0] * ec[1] * ec[2])), *mk = xm(E), *see = xm(E);
    int8_t *nv = xm(3 * E);
    float *ph = xm(4 * E), *T = xm(4 * E), *uv = WAY > 0 ? xm(8 * E) : nullptr, *dp = WAY > 0 ? xm(4 * E) : nullptr;
    if (WAY > 0) rdbox(b, "uv.f32", 8, nh, lh, eh, uv), rdbox(b, "w.f32", 4, nh, lh, eh, dp);
    char cn[24] = "ct.u8";
    uint64_t rb = seed ^ 0x626c7572ull;   /* (numbers of its own: the rest of the window stays as it is without --blurred) */
    if (aug && BLUR > 0 && !b->scr && held < 0 && rn(&rb) & 1) snprintf(cn, sizeof cn, "ct.%d.u8", 1 + (int)(rn(&rb) % (uint64_t)BLUR));
    const int bare = SELF && !wp && !(aug == 1 && NEAR > 0);   /* --self looks at no label, and they are most of the work */
    rdbox(b, cn, 1, b->n, lo, ec, ct);
    if (!bare) rdbox(b, "m.u8", 1, nh, lh, eh, mk), rdbox(b, "see.u8", 1, nh, lh, eh, see);
    if (bare) ; else if (b->real) rdreal(b, nh, lh, eh, ph, T, nv); else rdbox(b, "ph.f32", 4, nh, lh, eh, ph), rdbox(b, "T.f32", 4, nh, lh, eh, T), rdbox(b, "n.i8", 3, nh, lh, eh, nv);
    pool_give(held);
    int rc = bare ? 0 : runon(ph, T, eh);
    int64_t np = 0;
    if (!rc) {
        /* window cell i of its axis a -> the box's voxel along pm[a] */
#define POS(a, i) (o[pm[a]] + ((fl >> (a) & 1 ? (double)S - 1 - (i) : (double)(i)) + .5) * st - .5)
        bend bd = {0};
        if (wp) { double sg[3]; for (int a = 0; a < 3; a++) sg[a] = fl >> a & 1 ? -st : st; bending(&bd, seed ^ 0x77617270ull, nv, mk, E, pm, sg, ext, room); }
        const int ss = !wp && st > 1.4 ? 2 : 1;   /* (under that the scan's own blur keeps plain reading honest) */
        int64_t *ix[3], cs[3] = {ec[1] * ec[2], ec[2], 1};
        float *fx[3];
        for (int a = 0; a < 3; a++) {
            ix[a] = xm(8 * (size_t)(S * ss)), fx[a] = xm(4 * (size_t)(S * ss));
            for (int64_t i = 0; i < S * ss; i++) {
                const double p = fmin(fmax(POS(a, ss == 1 ? (double)i : ((double)i - .5) / 2) - (double)lo[pm[a]], 0), (double)ec[pm[a]] - 1.001);
                ix[a][i] = (int64_t)p * cs[pm[a]], fx[a][i] = (float)(p - floor(p));
            }
        }
        /* greys: a curve, noise, blur, slow light */
        const int g = aug && GREY;
        const double gm = g ? exp((ru(&r) - .5) * .6) : 1, ns = g && ru(&r) < .6 ? ru(&r) * 7 : 0, bl = g && ru(&r) < .4 ? ru(&r) * .7 : 0, sl = g && ru(&r) < .4 ? ru(&r) * .25 : 0;
        float lut[257], lg[5][5][5], *row = xm(4 * (size_t)S);
        for (int i = 0; i < 257; i++) lut[i] = (float)(255 * pow(i / 255., gm));
        for (int i = 0; i < 125; i++) lg[i / 25][i / 5 % 5][i % 5] = (float)(1 + sl * 2 * (ru(&r) - .5));
        const int64_t dz = cs[pm[0]], dy = cs[pm[1]], dx = cs[pm[2]];
        /* plain windows: the scan's lines are read along x once for all the rows that lie between them, two planes of them kept; slow light: the weights along x */
        int64_t y0 = INT64_MAX, y1 = 0, tag[2] = {-1, -1};
        for (int64_t i = 0; i < S * ss; i++) y0 = ix[1][i] / dy < y0 ? ix[1][i] / dy : y0, y1 = ix[1][i] / dy + 1 > y1 ? ix[1][i] / dy + 1 : y1;
        float *ln = !wp && ss == 1 ? xm(8 * (size_t)(S * (y1 - y0 + 1))) : nullptr, *lx = xm(16 * (size_t)S), *mm = lx + 2 * S, *cc = lx + 3 * S;
        for (int64_t x = 0; x < S; x++) { const float gx = (float)x * 4 / (float)S; lx[x] = 1 - gx + (float)(int)gx, lx[S + x] = gx - (float)(int)gx; }
        for (int64_t z = 0; z < S; z++) for (int64_t y = 0; y < S; y++) {
            memset(row, 0, 4 * (size_t)S);
            if (wp) {
                double b0[3], fr[2];
                b0[pm[0]] = POS(0, z) - (double)lo[pm[0]], b0[pm[1]] = POS(1, y) - (double)lo[pm[1]], b0[pm[2]] = 0;
                int64_t at = -1;
                for (int64_t x = 0; x < S; x++) {   /* (f is straight between nodes) */
                    const int64_t c = (x + 2) / 4;
                    if (c != at) at = c, fr[0] = bent(&bd, (double)z, (double)y, (double)(4 * c - 2), nullptr), fr[1] = bent(&bd, (double)z, (double)y, (double)(4 * c + 2), nullptr);
                    const double f = fr[0] + (fr[1] - fr[0]) * (double)(x + 2 - 4 * c) / 4;
                    double q[3] = {b0[0], b0[1], b0[2]};
                    int64_t j = 0;
                    float h[3], v = 0;
                    q[pm[2]] = POS(2, x) - (double)lo[pm[2]];
                    for (int a = 0; a < 3; a++) { const double t = fmin(fmax(q[a] + bd.N[a] * f, 0), (double)ec[a] - 1.001); j += (int64_t)t * cs[a], h[a] = (float)(t - floor(t)); }
                    for (int k = 0; k < 4; k++) { const uint8_t *g = ct + j + (k >> 1) * cs[0] + (k & 1) * cs[1]; v += (k >> 1 ? h[0] : 1 - h[0]) * (k & 1 ? h[1] : 1 - h[1]) * ((float)g[0] + h[2] * (float)(g[1] - g[0])); }
                    row[x] = v;
                }
            } else if (ln) {
                const int64_t iz = ix[0][z] / dz, iy = ix[1][y] / dy - y0;
                for (int64_t q = iz; q < iz + 2; q++) if (tag[q & 1] != q) {
                    tag[q & 1] = q;
                    for (int64_t j = y0; j <= y1; j++) {
                        const uint8_t *p = ct + q * dz + j * dy;
                        float *o = ln + ((q & 1) * (y1 - y0 + 1) + j - y0) * S;
                        for (int64_t x = 0; x < S; x++) { const uint8_t *v = p + ix[2][x]; o[x] = (float)v[0] + fx[2][x] * (float)(v[dx] - v[0]); }
                    }
                }
                const float fz = fx[0][z], fy = fx[1][y], *A = ln + ((iz & 1) * (y1 - y0 + 1) + iy) * S, *B = ln + ((~iz & 1) * (y1 - y0 + 1) + iy) * S;
                for (int64_t x = 0; x < S; x++) { const float u0 = A[x] + fy * (A[x + S] - A[x]), u1 = B[x] + fy * (B[x + S] - B[x]); row[x] = u0 + fz * (u1 - u0); }
            } else for (int k = 0; k < ss * ss; k++) {
                const int64_t a = z * ss + k / ss, c = y * ss + k % ss;
                const float fz = fx[0][a], fy = fx[1][c];
                const uint8_t *p = ct + ix[0][a] + ix[1][c];
                for (int64_t x = 0; x < S * ss; x++) {
                    const uint8_t *v = p + ix[2][x];
                    const float f = fx[2][x];
#define L2(d) ((float)v[d] + f * (float)(v[(d) + dx] - v[d]))
                    const float a0 = L2(0), a1 = L2(dy), b0 = L2(dz), b1 = L2(dz + dy), u0 = a0 + fy * (a1 - a0), u1 = b0 + fy * (b1 - b0);
                    row[x / ss] += u0 + fz * (u1 - u0);
                }
            }
            const float gz = (float)z * 4 / (float)S, gy = (float)y * 4 / (float)S;
            const int cz = (int)gz, cy = (int)gy;
            for (int64_t x = 0; x < S; x++) { const float v = row[x] /= (float)(ss * ss * ss); const int i = (int)v; cc[x] = v > 0 ? lut[i] + (v - (float)i) * (lut[i + 1] - lut[i]) : 0; }
            if (sl > 0) {
                const float f[4] = {(1 - gz + (float)cz) * (1 - gy + (float)cy), (1 - gz + (float)cz) * (gy - (float)cy), (gz - (float)cz) * (1 - gy + (float)cy), (gz - (float)cz) * (gy - (float)cy)};
                memset(mm, 0, 4 * (size_t)S);
                for (int64_t x = 0, to; x < S; x = to) {
                    const int cx = (int)((float)x * 4 / (float)S);
                    for (to = x + 1; to < S && (int)((float)to * 4 / (float)S) == cx;) to++;
                    for (int k = 0; k < 8; k++) { const float h = f[k >> 1], g = lg[cz + (k >> 2)][cy + (k >> 1 & 1)][cx + (k & 1)], *q = lx + (k & 1) * S; for (int64_t i = x; i < to; i++) mm[i] += h * q[i] * g; }
                }
                for (int64_t x = 0; x < S; x++) cc[x] *= mm[x];
            }
            if (ns > 0) for (int64_t x = 0; x < S; x++) if (row[x] > 0) { const uint64_t h = rn(&r); cc[x] += (float)(ns * 2 * ((double)(h & 0xfffff) + (double)(h >> 20 & 0xfffff) + (double)(h >> 40 & 0xfffff) - 1.5 * 1048575) / 1048575); }
            uint8_t *to = w->u + (z * S + y) * S;
            for (int64_t x = 0; x < S; x++) to[x] = row[x] > .5f ? (uint8_t)fminf(fmaxf(cc[x] + .5f, 1), 255) : 0;
        }
        free(ln), free(lx);
        if (bl > 0) soft(w->u, S, (int)(bl * 128));
        for (int a = 0; a < 3; a++) free(ix[a]), free(fx[a]);
        free(row);
        if (FINE) {   /* (numbers of its own: the rest of the window is as without it) */
            uint64_t rf = seed ^ 0x32756dull;
            if (wp) die("--fine and --warp do not go together", nullptr);
            const int far = aug && ru(&rf) < .15;
            if (SELF) {   /* the teacher has the fine view always, the student not, as a net on labels has it */
                const look L = looks(VS);
                fine(b, o, st, fl, pm, ct, lo, ec, gm, ns * 1.5, seed, 0, L.ot, SELF, nullptr, w->tv), fine(b, o, st, fl, pm, ct, lo, ec, gm, hypot(ns, L.ns) * 1.5, seed + 1, far, L.os, SELF, &L, w->sv);
            } else fine(b, o, st, fl, pm, ct, lo, ec, gm, ns * 1.5, seed, far, nullptr, S, nullptr, w->v);
        }
        if (bare) {   /* papyrus or no papyrus: half of the window scanned ground */
            int64_t v = 0;
            for (int64_t i = 0; i < S3; i++) v += w->u[i] > 0;
            memset(w->pap, 0, (size_t)H3), stats(w->u, S3, w->ms), np = v >= S3 / 2 ? H3 : 0;
            goto drawn;
        }
        part pt;
        const int some = aug == 1 && NEAR > 0 && choose(&pt, seed, q, conv);
        int64_t in = 0;
        if (some) for (int64_t i = 0; i < S3; i++) {
            const double d = beyond(&pt, (double)(i / (S * S)), (double)(i / S % S), (double)(i % S)), f = d < pt.soft ? d / pt.soft : 1;
            if (d > 0) w->u[i] = (uint8_t)(w->u[i] + f * ((pt.other ? pt.other[i] : 0) - w->u[i]) + .5);
        }
        /* labels */
        const int64_t hs[3] = {eh[1] * eh[2], eh[2], 1};
        double mt = 0, sw = 0, gr[3] = {0};
        for (int64_t z = 0, i = 0; z < H; z++) for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < H; x++, i++) {
            const int64_t c[3] = {z, y, x};
            int64_t j = 0, g0[3];
            float f[3], bg[3] = {0};
            const double df = wp ? bent(&bd, 2 * (double)z + .5, 2 * (double)y + .5, 2 * (double)x + .5, bg) : 0;
            for (int a = 0; a < 3; a++) {
                const int d = pm[a];
                const double p = (POS(a, 2 * (double)c[a] + .5) + (wp ? bd.N[d] * df : 0) - .5) / 2 - (double)lh[d];
                j += (int64_t)fmin(fmax(rint(p), 0), (double)eh[d] - 1) * hs[d], g0[d] = (int64_t)fmin(fmax(floor(p), 0), (double)eh[d] - 2), f[d] = (float)fmin(fmax(p - (double)g0[d], 0), 1);
            }
            const float v0 = b->real ? T[j] : ph[j];   /* (runon has moved a drawn box's ph) */
            float v = 0;
            int ok = !isn(v0);
            for (int k = 0; k < 8 && ok; k++) {
                const float u = ph[(g0[0] + (k >> 2)) * hs[0] + (g0[1] + (k >> 1 & 1)) * hs[1] + g0[2] + (k & 1)];
                if (isn(u) || fabsf(u - v0) > .6f) ok = 0;
                else v += (k >> 2 ? f[0] : 1 - f[0]) * (k >> 1 & 1 ? f[1] : 1 - f[1]) * (k & 1 ? f[2] : 1 - f[2]) * u;
            }
            if (!ok) v = v0;
            const int m = mk[j], shown = !some || beyond(&pt, 2 * (double)z + .5, 2 * (double)y + .5, 2 * (double)x + .5) <= -.87 /* all eight voxels */, seen = shown && w->u[(2 * z * S + 2 * y) * S + 2 * x] > 0, has = !isn(v0) && !(m & M_FLAKE), pap = m & M_PAP && !(m & M_MISSING), tch = pap && m & (M_IN | M_OUT);
            const float sf = (float)see[j] / 255, fr = has ? v - rintf(v) : 0;
            w->t[i] = has ? v : 0, w->pap[i] = (uint8_t)(has && pap && seen && see[j] >= 32), w->tch[i] = (uint8_t)tch;
            w->w[i] = !has || !seen ? 0 : pap ? sf * (float)((tch ? TOUCH : 1) * (m & M_CRUSHED ? .5 : 1)) : (float)GAP * sf;
            w->ts[i] = (float)pap, w->tb[i] = pap && has ? expf(-(fr / .15f) * (fr / .15f)) : 0;
            w->wb[i] = (float)(seen && (has || !(m & M_PAP)));
            /* the normal, along the window's axes */
            float nn[3], l = 0, wn[3];   /* wn: --warp's N along the window's axes; bg: f's slope along them, a voxel of the box. A turn's slope n becomes n + (n N) bg, a line's course t becomes t - N (bg t) / (1 + bg N) */
            for (int a = 0; a < 3; a++) nn[a] = (float)(fl >> a & 1 ? -nv[3 * j + pm[a]] : nv[3 * j + pm[a]]);
            if (wp) {
                const float l0 = sqrtf(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
                float nN = 0, l1 = 0;
                for (int a = 0; a < 3; a++) bg[a] /= (float)st, wn[a] = (float)(fl >> a & 1 ? -bd.N[pm[a]] : bd.N[pm[a]]), nN += nn[a] * wn[a];
                for (int a = 0; a < 3; a++) nn[a] += nN * bg[a], l1 += nn[a] * nn[a];
                for (int a = 0; a < 3 && l1 > 0; a++) nn[a] *= l0 / sqrtf(l1);
            }
            for (int a = 0; a < 3; a++) l += nn[a] * nn[a], w->n[3 * i + a] = (int8_t)lrintf(nn[a]);
            l = l > 0 ? 1 / l : 0;
            w->q[i] = nn[0] * nn[0] * l, w->q[H3 + i] = nn[1] * nn[1] * l, w->q[2 * H3 + i] = nn[2] * nn[2] * l, w->q[3 * H3 + i] = nn[0] * nn[1] * l, w->q[4 * H3 + i] = nn[0] * nn[2] * l, w->q[5 * H3 + i] = nn[1] * nn[2] * l;
            w->wq[i] = l > 0 && pap && has && seen ? sf : 0;
            if (WAY > 0) {   /* the fibres' way, along the window's axes */
                float fb[3], b3[3] = {0};
                const int64_t cj[3] = {j / hs[0], j / hs[1] % eh[1], j % eh[2]};
                w->wf[i] = w->wq[i] > 0 && way(uv, eh, cj, j, dp[j], nv + 3 * j, b->um, fb) ? sf : 0;
                if (w->wf[i] > 0) for (int a = 0; a < 3; a++) b3[a] = fl >> a & 1 ? -fb[pm[a]] : fb[pm[a]];
                if (wp && w->wf[i] > 0) {
                    const float k = (bg[0] * b3[0] + bg[1] * b3[1] + bg[2] * b3[2]) / (1 + bg[0] * wn[0] + bg[1] * wn[1] + bg[2] * wn[2]);
                    float l1 = 0;
                    for (int a = 0; a < 3; a++) b3[a] -= wn[a] * k, l1 += b3[a] * b3[a];
                    for (int a = 0; a < 3; a++) b3[a] /= sqrtf(l1);
                }
                w->f[i] = b3[0] * b3[0], w->f[H3 + i] = b3[1] * b3[1], w->f[2 * H3 + i] = b3[2] * b3[2], w->f[3 * H3 + i] = b3[0] * b3[1], w->f[4 * H3 + i] = b3[0] * b3[2], w->f[5 * H3 + i] = b3[1] * b3[2];
            }
            in += shown;
            if (w->pap[i]) { np++; for (int a = 0; a < 3; a++) gr[a] += nn[a] / 127; }
            mt += (double)w->w[i] * w->t[i], sw += w->w[i];
        }
        mt /= sw > 0 ? sw : 1, w->off[0] = (float)(mt - rint(mt));
        for (int64_t i = 0; i < H3; i++) if (w->w[i] > 0 || w->pap[i]) w->t[i] -= (float)mt; else w->t[i] = 0;
        /* the sign: any will do, but a net that starts from nothing needs one to settle on. At first the one in which the turns grow along a fixed slanting line is cheaper, the more so the clearer that is */
        const double al = (.33 * gr[0] + .56 * gr[1] + .76 * gr[2]) / (double)(np ? np : 1), pr = conv * 4 * fmin(2 * fabs(al), 1);
        w->pen[0] = (float)(al < 0 ? pr : 0), w->pen[1] = (float)(al < 0 ? 0 : pr);
        free(bd.f), free(bd.g);
        stats(w->u, S3, w->ms);
        if (some) np = np * (H3 / 20 + 1) / (in / 20 + 1);
    }
drawn:
    free(ct), free(mk), free(see), free(nv), free(ph), free(T), free(uv), free(dp);
    return rc || np < H3 / 20;   /* (the axis inside, or nearly empty: draw again) */
}

/* --self: two windows out of the one drawn, each moved by whole cells of 8 voxels by itself, so that a place's position in its window tells nothing. The teacher sees the first as it is, the student the second in another look (a curve, contrast, noise,
   blur) with cubes of 2 to 4 cells a side hidden, a share HIDE of its cells. b: the window's number in its batch */
static void views(win *w, int64_t b, uint64_t seed)
{
    const look L = looks(seed);
    uint64_t r = L.r;
    const int64_t N = SELF, D = N / 8, n = D * D * D, *ot = L.ot, *os = L.os;
    const double ns = L.ns, bl = L.bl;
    float lut[256];
    for (int i = 0; i < 256; i++) lut[i] = looked(&L, i);
    for (int64_t z = 0; z < N; z++) for (int64_t y = 0; y < N; y++) {
        const uint8_t *t = w->u + (((z + 8 * ot[0]) * S + y + 8 * ot[1]) * S + 8 * ot[2]), *q = w->u + (((z + 8 * os[0]) * S + y + 8 * os[1]) * S + 8 * os[2]);
        uint8_t *o = w->su + (z * N + y) * N;
        memcpy(w->tu + (z * N + y) * N, t, (size_t)N);
        for (int64_t x = 0; x < N; x++) {
            float c = lut[q[x]];
            if (ns > 0) { const uint64_t h = rn(&r); c += (float)(ns * 2 * ((double)(h & 0xfffff) + (double)(h >> 20 & 0xfffff) + (double)(h >> 40 & 0xfffff) - 1.5 * 1048575) / 1048575); }
            o[x] = q[x] ? (uint8_t)fminf(fmaxf(c + .5f, 1), 255) : 0;
        }
    }
    if (bl > 0) soft(w->su, N, (int)(bl * 128));
    stats(w->tu, N * N * N, w->tms), stats(w->su, N * N * N, w->sms);
    memset(w->hid, 0, (size_t)n);
    for (int64_t h = 0; (double)h < HIDE * (double)n;) {
        const int64_t e = 2 + (int64_t)(rn(&r) % 3);
        int64_t o[3];
        for (int a = 0; a < 3; a++) o[a] = (int64_t)(rn(&r) % (uint64_t)(D + e - 1)) - e + 1;
        for (int64_t z = o[0] < 0 ? 0 : o[0]; z < o[0] + e && z < D; z++) for (int64_t y = o[1] < 0 ? 0 : o[1]; y < o[1] + e && y < D; y++) for (int64_t x = o[2] < 0 ? 0 : o[2]; x < o[2] + e && x < D; x++) { uint8_t *c = &w->hid[(z * D + y) * D + x]; h += !*c, *c = 1; }
    }
    for (int64_t i = 0; i < n; i++) {
        const int64_t c[3] = {i / (D * D), i / D % D, i % D};
        int64_t t[3], in = 1, full = 0;
        for (int a = 0; a < 3; a++) t[a] = c[a] + os[a] - ot[a], in &= t[a] >= 0 && t[a] < D;
        for (int64_t v = 0; in && v < 512; v++) full += w->su[((8 * c[0] + (v >> 6)) * N + 8 * c[1] + (v >> 3 & 7)) * N + 8 * c[2] + (v & 7)] > 0;
        in &= full >= 256;
        w->ti[i] = (int32_t)(in ? b * n + (t[0] * D + t[1]) * D + t[2] : 0), w->wh[i] = (float)(in && w->hid[i]), w->wv[i] = (float)(in && !w->hid[i]);
    }
}

/* ---- the net ---- */
static struct { nt p; char *nm; } *REG;
static int NR;
static nt *TEACH;   /* set: the net is built on these instead of its parameters, the running means of them (--self) */
enum { I_ZERO, I_ONE, I_HE, I_LIN };
static nt par(int rank, const int64_t *sh, int init, double a, const char *fmt, ...)
{
    char nm[128];
    va_list ap;
    va_start(ap, fmt), vsnprintf(nm, sizeof nm, fmt, ap), va_end(ap);
    for (int i = 0; i < NR; i++) if (!strcmp(REG[i].nm, nm)) return TEACH ? TEACH[i] : REG[i].p;
    REG = realloc(REG, sizeof *REG * (size_t)(NR + 1));
    nt p = nt_param(nm, rank, sh);
    static int none;   /* (arrays of --centre: they take no number, so that a net with it starts as the same net without) */
    none += !strncmp(nm, "cen", 3);
    if (init == I_ONE) nt_init_uniform(p, 1, 1, 0);
    else if (init != I_ZERO) nt_init_normal(p, a, SEED * 1000 + 17 + (uint64_t)(NR - none));
    REG[NR].nm = strdup(nm), REG[NR++].p = p;
    return p;
}
static nt cut(nt x, int axis, int64_t lo, int64_t hi)
{
    int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
    for (int i = 0; i < nt_rank(x); i++) b[i] = nt_dim(x, i);
    a[axis] = lo, b[axis] = hi;
    return nt_slice(x, a, b);
}
static nt conv(nt x, const char *n, int64_t co, int k, int s, int bias, double gain)
{
    const int64_t ci = nt_dim(x, 1);
    nt y = nt_conv(x, par(5, (int64_t[]){co, ci, k, k, k}, I_HE, gain * sqrt(2. / (double)(ci * k * k * k)), "%s.w", n), (int[]){s, s, s}, (int[]){(k - 1) / 2, (k - 1) / 2, (k - 1) / 2}, nullptr, 1);
    return bias ? nt_add(y, nt_reshape(par(1, &co, I_ZERO, 0, "%s.b", n), 5, (int64_t[]){1, co, 1, 1, 1})) : y;
}
static nt gn(nt x, const char *n)
{
    const int64_t c = nt_dim(x, 1);
    return nt_group_norm(x, 8, par(1, &c, I_ONE, 0, "%s.g", n), par(1, &c, I_ZERO, 0, "%s.c", n), 1e-5);
}
static const char *J(const char *a, const char *b)
{
    static char B[32][96];
    static int i;
    char *o = B[i++ & 31];
    snprintf(o, 96, "%s.%s", a, b);
    return o;
}
static nt res(nt x, const char *n, int64_t co)
{
    nt h = nt_silu(gn(conv(x, J(n, "a"), co, 3, 1, 0, 1), J(n, "an")));
    h = gn(conv(h, J(n, "z"), co, 3, 1, 0, 1), J(n, "zn"));
    return nt_silu(nt_add(h, nt_dim(x, 1) == co ? x : conv(x, J(n, "s"), co, 1, 1, 0, .7)));
}
static nt attn(nt x, int k, const float *pos)
{
    enum { HD = 48 };
    const int64_t C = nt_dim(x, 2), I = C, F = 2 * C;
    const int h = (int)(I / HD);
    char n[16];
    snprintf(n, sizeof n, "t%d", k);
    const double sd = 1 / sqrt((double)C);
    nt_attn_block_p p = {.heads = h, .pos = pos, .base = 100};
#define V1(f, c, i) p.f = par(1, (int64_t[]){c}, i, 0, "%s." #f, n)
    V1(ln1g, C, I_ONE), V1(ln1b, C, I_ZERO), V1(bqkv, 3 * C, I_ZERO), V1(qg, C, I_ONE), V1(kg, C, I_ONE), V1(bo, C, I_ZERO), V1(ln2g, C, I_ONE), V1(ln2b, C, I_ZERO), V1(b1, 2 * F, I_ZERO), V1(b2, C, I_ZERO);
    p.wqkv = par(2, (int64_t[]){C, 3 * C}, I_LIN, sd, "%s.wqkv", n), p.wo = par(2, (int64_t[]){C, C}, I_LIN, .3 * sd, "%s.wo", n);
    p.w1 = par(2, (int64_t[]){C, 2 * F}, I_LIN, sd, "%s.w1", n), p.w2 = par(2, (int64_t[]){F, C}, I_LIN, .3 / sqrt((double)F), "%s.w2", n);
    return nt_attn_block(x, &p);
}
static nt up2(nt x) { return nt_upsample_nearest(x, (int[]){2, 2, 2}); }
/* What comes up from a coarser level, before it is added. With BRIDGE it has mean 0 and spread 1 over each eighth of its channels. Without, it can drift far below zero in every channel; the silu at the end of the block it goes into then
   passes nothing on and no gradient comes back: so died the way up at 1/8 in every net of 25 December 2026 that was trained on this program's scrolls (docs/nets.md). No parameters of its own: the other weights start as they would without */
static nt bridge(nt x) { return BRIDGE ? nt_group_norm(x, 8, nullptr, nullptr, 1e-5) : x; }
/* The blocks that see the whole window. CELL: their cells' side in voxels, 16 (some .15 mm at 9.6 um, more than a sheet) or 8, as WSM v3's. The blocks themselves are the same either way, places told in cells of 16, so that a net can go on
   from one that had the other cells; only the ways in and out are new then */
static nt far(nt d, const char *in, const char *ou, float unit)
{
    static float *pos;
    static int64_t pd;
    const int64_t B = nt_dim(d, 0), c = nt_dim(d, 1), D = nt_dim(d, 2), C = (8 * WID + 47) / 48 * 48, n = D * D * D;
    if (pd != D) { free(pos), pos = xm(12 * (size_t)n), nt_grid_pos(pos, 0, (int)D, (int)D, (int)D), pd = D; for (int64_t i = 0; i < 3 * n; i++) pos[i] *= unit; }
    nt t = nt_transpose(nt_reshape(conv(d, in, C, 1, 1, 1, .7), 3, (int64_t[]){B, C, n}), 1, 2);
    for (int k = 0; k < ATT; k++) t = attn(t, k, pos);
    return nt_add(d, conv(nt_reshape(nt_transpose(t, 1, 2), 5, (int64_t[]){B, C, D, D, D}), ou, c, 1, 1, 1, .7));
}
typedef struct { nt ph, band, sheet, sure, q, way, c, e, cs; } outs;   /* [B][1 or 6][H^3]; band, sheet, sure: logits; way: only with --way. e: with --sheets, [B][16][H^3], a direction for every cell. With --self c alone: the maps at cells of 8 voxels on the way up */
static double SHEETS, TURNS = 1, PHASE;
static int FLEAN;   /* --fine-lean 1: the view goes from 2.4 to 9.6 um in one step, 4^3 voxels to 16 numbers, without the 3^3 conv at 4.8 um between */
/* --fine: from 2.4 to 9.6 um in two strided steps, [B][16][S^3], beside the picture at 9.6 um. v null: that picture enlarged */
static nt fined(const uint8_t *v, nt u, nt m, int64_t B, const uint8_t *hid)
{
    const int two[3] = {2, 2, 2};
    const int64_t N = 4 * nt_dim(u, 2), n4[3] = {N, N, N}, c = N / 32;
    nt x = v ? nt_cast(nt_pixel_unshuffle(nt_input_ref(NT_U8, 5, (int64_t[]){B, 1, N, N, N}, v), two), NT_F32) : nt_pixel_unshuffle(nt_upsample_linear(u, n4, 0), two);
    x = nt_mul(nt_mul(nt_sub(x, cut(m, 1, 0, 1)), cut(m, 1, 1, 2)), nt_cast(nt_gt(x, nt_const(0)), NT_F32));
    if (hid) x = nt_mul(x, nt_sub(nt_const(1), nt_upsample_nearest(nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){B, 1, c, c, c}, hid), NT_F32), (int[]){16, 16, 16})));   /* (what is hidden is hidden here too) */
    if (FLEAN) return nt_silu(conv(x, "fine2", 16, 2, 2, 1, .7));   /* (not normalised: the picture comes in with mean 0 and spread 1 over its papyrus) */
    x = nt_silu(gn(conv(x, "fine1", 8, 3, 1, 0, 1), "fine1n"));
    return nt_silu(gn(conv(x, "fine2", 16, 2, 2, 0, 1), "fine2n"));
}
static outs netx(const uint8_t *u, const uint8_t *fv, const float *ms, const float *cen, int64_t B, nt *fg, const uint8_t *hid)   /* hid, or none: cells of 8 voxels that are blotted out: the mean grey, where papyrus was scanned */
{
    const int64_t N = SELF ? SELF : S;
    nt m = nt_reshape(nt_input(NT_F32, 2, (int64_t[]){B, 2}, ms), 5, (int64_t[]){B, 2, 1, 1, 1}), v = nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){B, 1, N, N, N}, u), NT_F32);
    *fg = nt_cast(nt_gt(v, nt_const(0)), NT_F32);
    nt x = nt_mul(nt_mul(nt_sub(v, cut(m, 1, 0, 1)), cut(m, 1, 1, 2)), *fg);
    const int two[3] = {2, 2, 2};
    nt seen = *fg;
    if (hid) { nt k = nt_upsample_nearest(nt_cast(nt_input_ref(NT_U8, 5, (int64_t[]){B, 1, N / 8, N / 8, N / 8}, hid), NT_F32), (int[]){8, 8, 8}); x = nt_mul(x, nt_sub(nt_const(1), k)), seen = nt_max(seen, k); }
    x = nt_concat(2, (nt[]){nt_pixel_unshuffle(x, two), nt_pixel_unshuffle(seen, two)}, 1);
    if (FINE) x = nt_concat(2, (nt[]){x, nt_silu(gn(conv(fined(fv, v, m, B, hid), "fine3", WID, 2, 2, 0, 1), "fine3n"))}, 1);
    const int64_t w = WID;
    nt k = nt_silu(gn(conv(x, "in", w, 3, 1, 0, 1), "inn")), mid = CENTRE && !SELF ? nt_input(NT_F32, 5, (int64_t[]){B, 6, N / 16, N / 16, N / 16}, cen) : x;
    if (CENTRE && !SELF) k = nt_add(k, nt_upsample_linear(conv(mid, "cen2", w, 1, 1, 0, 0), (int64_t[]){N / 2, N / 2, N / 2}, 0));   /* (0 at the start: the same net until it finds a use for it) */
    nt a = res(k, "e1", w);
    nt b = res(res(conv(a, "d2", 2 * w, 2, 2, 0, 1), "e2", 2 * w), "e2b", 2 * w);
    nt c = res(res(conv(b, "d3", 4 * w, 2, 2, 0, 1), "e3", 4 * w), "e3b", 4 * w);
    if (ATT && CELL == 8) c = far(c, "tin8", "tout8", .5f);
    nt d = conv(c, "d4", 8 * w, 2, 2, 0, 1);
    if (CENTRE && !SELF) d = nt_add(d, conv(mid, "cen16", 8 * w, 1, 1, 0, 0));
    d = res(d, "e4", 8 * w);
    if (ATT && CELL == 16) d = far(d, "tin", "tout", 1);
    nt p4 = SELF ? d : conv(d, "p4", 1, 1, 1, 1, .1);   /* the phase coarse to fine */
    c = res(nt_add(c, bridge(conv(up2(d), "u3", 4 * w, 1, 1, 0, .7))), "r3", 4 * w);
    if (SELF) return (outs){.c = c};   /* (what is above is not taught, and not in the file: a net that starts from it has its own start there) */
    nt p3 = conv(c, "p3", 1, 1, 1, 1, .1);
    b = res(nt_add(b, bridge(conv(up2(c), "u2", 2 * w, 1, 1, 0, .7))), "r2", 2 * w);
    a = res(nt_add(a, bridge(conv(up2(b), "u1", w, 1, 1, 0, .7))), "r1", w);
    nt h = nt_silu(gn(conv(a, "h", w, 3, 1, 0, 1), "hn")), o = conv(h, "out", 10, 1, 1, 1, .3);
    const int64_t hh[3] = {H, H, H};
    outs r;
    r.ph = nt_add(cut(o, 1, 0, 1), nt_add(nt_upsample_linear(p4, hh, 0), nt_upsample_linear(p3, hh, 0)));
    r.band = cut(o, 1, 1, 2), r.sheet = cut(o, 1, 2, 3), r.sure = cut(o, 1, 3, 4), r.q = cut(o, 1, 4, 10), r.way = WAY > 0 ? conv(h, "way", 6, 1, 1, 1, .3) : r.q;   /* (made last: all other weights start as without it) */
    r.e = SHEETS > 0 ? conv(h, "which", 16, 1, 1, 1, 1) : r.q;
    r.cs = PHASE > 0 ? conv(h, "phase", 2, 1, 1, 1, .3) : r.q;
    return r;
}
static outs net(const uint8_t *u, const uint8_t *fv, const float *ms, const float *cen, int64_t B, nt *fg) { return netx(u, fv, ms, cen, B, fg, nullptr); }

/* ---- the losses ---- */
static nt sm(nt x) { return nt_sum(x, 30u, 1); }   /* a sample's sum: [B][1][1][1][1] */
static nt chb(nt r) { return nt_adds(nt_sqrt(nt_adds(nt_square(r), .0025)), -.05); }
static nt bce(nt x, nt p) { return nt_sub(nt_add(nt_relu(x), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(x))), 1))), nt_mul(x, p)); }   /* from logits */
static const int DD[4] = {2, 6, 16, 40};
static const double DW[4] = {1, 1, 1, .5};
static nt lhand(nt ph, nt t, nt w, nt sw, double hand, nt circ)
{
    nt r = nt_sub(ph, nt_muls(t, hand));
    nt l = nt_muls(nt_div(sm(nt_mul(chb(nt_sub(r, nt_div(sm(nt_mul(r, w)), sw))), w)), sw), .5);
    for (int k = 0; k < 4; k++) if (DD[k] < H * 3 / 4) for (int a = 2; a < 5; a++) {
        nt ww = nt_mul(cut(w, a, DD[k], H), cut(w, a, 0, H - DD[k]));   /* (a pair counts by both its ends) */
        if (SAME != 1 && k > 1) ww = nt_mul(ww, nt_where(nt_lt(nt_abs(nt_sub(cut(t, a, DD[k], H), cut(t, a, 0, H - DD[k]))), nt_const(.25)), nt_const(SAME), nt_const(1)));
        l = nt_add(l, nt_muls(nt_div(sm(nt_mul(chb(nt_sub(cut(r, a, DD[k], H), cut(r, a, 0, H - DD[k]))), ww)), nt_adds(sm(ww), 1)), DW[k] / 3));
    }
    nt a = nt_muls(r, 2 * M_PI), c = nt_div(sm(nt_mul(nt_cos(a), w)), sw), s = nt_div(sm(nt_mul(nt_sin(a), w)), sw);   /* cos and sin, up to the box's one constant */
    return nt_add(l, nt_mul(circ, nt_sub(nt_const(1), nt_sqrt(nt_adds(nt_add(nt_square(c), nt_square(s)), 1e-6)))));
}
/* pairs on sheets' middles, one to three turns apart by the labels: 1 - cos of what the step lacks of the whole turns, for the steps less than half a turn off and hardly for those near that; nothing beyond, where the loss above holds alone.
   So a net that does not know whether one sheet or two lie between has nothing from the middle of the two. A pair counts by its turns a cell: by the sheets' area then, narrow ground as much as wide */
static nt whole(nt r, nt t, nt m)
{
    static const int D[6] = {3, 4, 6, 8, 12, 16};
    nt n = nt_const(0), d = nt_const(0);
    for (int k = 0; k < 6; k++) if (D[k] < H / 2) for (int a = 2; a < 5; a++) {
        nt dt = nt_abs(nt_sub(cut(t, a, D[k], H), cut(t, a, 0, H - D[k]))), e = nt_sub(cut(r, a, D[k], H), cut(r, a, 0, H - D[k]));
        nt w = nt_mul(nt_mul(cut(m, a, D[k], H), cut(m, a, 0, H - D[k])), nt_muls(dt, 1. / D[k]));
        w = nt_mul(w, nt_cast(nt_gt(dt, nt_const(.5)), NT_F32)), w = nt_mul(w, nt_cast(nt_lt(dt, nt_const(3.5)), NT_F32));
        nt near = nt_detach(nt_min(nt_relu(nt_muls(nt_sub(nt_const(.5), nt_abs(e)), 1 / .15)), nt_const(1)));
        n = nt_add(n, sm(nt_mul(nt_mul(w, near), nt_sub(nt_const(1), nt_cos(nt_muls(e, 2 * M_PI)))))), d = nt_add(d, sm(w));
    }
    return nt_mean_all(nt_div(n, nt_adds(d, .1)));
}
/* --sheets W: which cells lie on one sheet and which do not. Two cells on sheets' middles up to 1.3 mm apart, along the axes and across: their directions e are to agree if the labels count under .3 of a turn between them, and to part (cosine under .4) if they count over .7.
   No number is asked for, no order and no hand: only same or other. Both kinds count the same at each distance */
static nt sheets(nt e, nt t, nt m)
{
    static const int D[5] = {3, 6, 14, 30, 64}, W[9][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {1, -1, 0}, {1, 0, 1}, {1, 0, -1}, {0, 1, 1}, {0, 1, -1}};
    e = nt_mul(e, nt_rsqrt(nt_adds(nt_sum(nt_square(e), 2u, 1), 1e-4)));
    nt l = nt_const(0);
    int k = 0;
    for (int i = 0; i < 5; i++) if (D[i] < H * 3 / 4) for (int j = 0; j < 9; j++, k++) {
        const int d = j < 3 ? D[i] : (int)lrint(D[i] * .7071);
        nt a[3] = {e, t, m}, b[3] = {e, t, m};
        for (int q = 0; q < 3; q++) for (int x = 0; x < 3; x++) if (W[j][x]) {
            nt lo = cut(a[q], 2 + x, 0, H - d), hi = cut(b[q], 2 + x, d, H);
            if (W[j][x] < 0) lo = cut(a[q], 2 + x, d, H), hi = cut(b[q], 2 + x, 0, H - d);
            a[q] = lo, b[q] = hi;
        }
        nt dt = nt_abs(nt_sub(a[1], b[1])), w = nt_mul(a[2], b[2]), z = nt_muls(nt_adds(nt_sum(nt_mul(a[0], b[0]), 2u, 1), -.4), 10);
        nt one = nt_mul(w, nt_cast(nt_lt(dt, nt_const(.3)), NT_F32)), two = nt_mul(w, nt_cast(nt_gt(dt, nt_const(.7)), NT_F32));
        l = nt_add(l, nt_add(nt_div(sm(nt_mul(bce(z, nt_const(1)), one)), nt_adds(sm(one), 10)), nt_div(sm(nt_mul(bce(z, nt_const(0)), two)), nt_adds(sm(two), 10))));
    }
    return nt_muls(nt_mean_all(l), .5 / k);
}
typedef struct { nt all, turn, band, sheet, q, sure, way, whole, which, phase; } losses;
static double CIRC = .2, WHOLE;
/* --self: which of KINDS kinds, learnt too, each cell is. The teacher (the running mean A of the weights) says it for the ground it sees whole, its answers shared out evenly among the kinds (three rounds of Sinkhorn's), the student has to say the same of
   that ground where it is hidden from it, and at .3 of the weight where it is only shown in another look. That is iBOT (Zhou et al. 2021) on one pair of windows, as in DINOVOL, without the one answer for a whole window, small windows and anything from
   labels. turn: the loss at hidden cells, band: at shown ones, sheet: the entropy of the teacher's answers, so the loss there can be; q: how many kinds the student uses (e to the entropy of its mean answer); sure: 1 less the length of its mean vector, squared; whole: the entropy of a window's own mean answer. Less the loss at hidden cells, that is what the student knows of them beyond which kinds of ground its window holds: a net that only tells scans apart has 0 there */
static nt unit(nt x) { return nt_mul(x, nt_rsqrt(nt_adds(nt_sum(nt_square(x), 2u, 1), 1e-8))); }
static nt vec(nt c)   /* [B][C][D^3] -> a vector of length 1 a cell */
{
    enum { HH = 512, HZ = 256 };
    const int64_t B = nt_dim(c, 0), C = nt_dim(c, 1), n = nt_dim(c, 2) * nt_dim(c, 3) * nt_dim(c, 4);
    nt x = nt_reshape(nt_transpose(nt_reshape(c, 3, (int64_t[]){B, C, n}), 1, 2), 2, (int64_t[]){B * n, C});
    x = nt_gelu(nt_linear(x, par(2, (int64_t[]){C, HH}, I_LIN, 1 / sqrt((double)C), "self.w1"), par(1, (int64_t[]){HH}, I_ZERO, 0, "self.b1")));
    return unit(nt_linear(x, par(2, (int64_t[]){HH, HZ}, I_LIN, 1 / sqrt((double)HH), "self.w2"), par(1, (int64_t[]){HZ}, I_ZERO, 0, "self.b2")));
}
static nt kinds(nt z) { return nt_matmul_f32(z, nt_transpose(unit(par(2, (int64_t[]){KINDS, nt_dim(z, 1)}, I_LIN, .06, "self.k")), 0, 1)); }
static losses selfloss(const win *w, int64_t B, nt *A)
{
    const int64_t D = SELF / 8, M = B * D * D * D;
    nt fg, z = vec(netx(w->su, w->sv, w->sms, nullptr, B, &fg, w->hid).c), l = nt_log_softmax(nt_muls(kinds(z), 1 / .1), 1);
    TEACH = A;
    nt t = nt_detach(vec(netx(w->tu, w->tv, w->tms, nullptr, B, &fg, nullptr).c));
    const int64_t Z = nt_dim(t, 1);
    nt ix = nt_add(nt_mul(nt_reshape(nt_input_ref(NT_I32, 1, &M, w->ti), 2, (int64_t[]){M, 1}), nt_cast(nt_const((double)Z), NT_I32)), nt_reshape(nt_arange(Z), 2, (int64_t[]){1, Z}));
    t = nt_detach(kinds(nt_gather(t, ix)));
    TEACH = nullptr;
    nt wh = nt_input_ref(NT_F32, 2, (int64_t[]){M, 1}, w->wh), wv = nt_input_ref(NT_F32, 2, (int64_t[]){M, 1}, w->wv), nh = nt_adds(nt_sum_all(wh), 1), nv = nt_adds(nt_sum_all(wv), 1), wa = nt_add(wh, wv);
    nt q = nt_mul(nt_exp(nt_muls(nt_sub(t, nt_amax(t, 2u, 1)), 1 / .05)), wa);
    for (int k = 0; k < 3; k++) q = nt_div(q, nt_adds(nt_sum(q, 1u, 1), 1e-12)), q = nt_div(q, nt_adds(nt_sum(q, 2u, 1), 1e-20));
    q = nt_detach(nt_mul(q, wa));
    nt ce = nt_neg(nt_sum(nt_mul(q, l), 2u, 1)), pm = nt_div(nt_sum(nt_mul(nt_exp(l), wh), 1u, 1), nh), mz = nt_div(nt_sum(nt_mul(z, wh), 1u, 1), nh);
    losses r = {0};
    r.turn = nt_div(nt_sum_all(nt_mul(ce, wh)), nh), r.band = nt_div(nt_sum_all(nt_mul(ce, wv)), nv), r.all = nt_add(r.turn, nt_muls(r.band, .3));
    r.sheet = nt_div(nt_neg(nt_sum_all(nt_mul(nt_mul(q, nt_log(nt_adds(q, 1e-12))), wh))), nh);
    r.q = nt_exp(nt_neg(nt_sum_all(nt_mul(pm, nt_log(nt_adds(pm, 1e-12)))))), r.sure = nt_sub(nt_const(1), nt_sum_all(nt_square(mz)));
    nt w3 = nt_reshape(wh, 3, (int64_t[]){B, M / B, 1}), pw = nt_div(nt_sum(nt_mul(nt_reshape(nt_exp(l), 3, (int64_t[]){B, M / B, KINDS}), w3), 2u, 1), nt_adds(nt_sum(w3, 2u, 1), 1));   /* (a window's own mean answer) */
    r.whole = nt_muls(nt_neg(nt_sum_all(nt_mul(pw, nt_log(nt_adds(pw, 1e-12))))), 1. / (double)B);
    return r;
}
static losses loss(const outs *o, const win *w, int64_t B, const float *circ)   /* circ: the weights of the turns modulo one, and of whole steps */
{
    const int64_t h[5] = {B, 1, H, H, H}, h6[5] = {B, 6, H, H, H};
#define IN(f) nt_input_ref(NT_F32, 5, h, w->f)
    nt t = IN(t), ww = IN(w), wb = IN(wb), wq = IN(wq), sw = nt_adds(sm(ww), 1), nb = nt_adds(sm(wb), 1), cw = nt_input(NT_F32, 0, nullptr, circ);
    nt pen = nt_reshape(nt_input(NT_F32, 2, (int64_t[]){B, 2}, w->pen), 5, (int64_t[]){B, 2, 1, 1, 1});
    nt a = nt_add(lhand(o->ph, t, ww, sw, 1, cw), cut(pen, 1, 0, 1)), b = nt_add(lhand(o->ph, t, ww, sw, -1, cw), cut(pen, 1, 1, 2));
    losses l;
    l.turn = nt_mean_all(nt_min(a, b));
    l.band = nt_mean_all(nt_div(sm(nt_mul(bce(o->band, IN(tb)), wb)), nb));
    l.sheet = nt_mean_all(nt_div(sm(nt_mul(bce(o->sheet, IN(ts)), wb)), nb));
    nt dq = nt_square(nt_sub(o->q, nt_input_ref(NT_F32, 5, h6, w->q)));
    if (QROOT) dq = nt_adds(nt_sqrt(nt_adds(nt_sum(dq, 2u, 1), .0004)), -.02);
    l.q = nt_mean_all(nt_div(sm(nt_mul(dq, wq)), nt_adds(sm(wq), 1)));
    /* sure: that the steps six cells on are right to .3 of a turn; asked wherever there is papyrus, so where no contrast is left too (their weight is small, not nothing) */
    nt hand = nt_detach(nt_where(nt_lt(a, b), nt_const(1), nt_const(-1))), r = nt_detach(nt_sub(o->ph, nt_mul(t, hand))), wp = nt_mul(IN(ts), wb);
    nt e = nt_const(0);
    for (int x = 2; x < 5; x++) {
        nt g = nt_cast(nt_lt(nt_abs(nt_sub(cut(r, x, 6, H), cut(r, x, 0, H - 6))), nt_const(.3)), NT_F32), m = nt_mul(cut(wp, x, 6, H), cut(wp, x, 0, H - 6));
        g = nt_mul(g, nt_cast(nt_gt(cut(ww, x, 0, H - 6), nt_const(.12)), NT_F32));
        e = nt_add(e, nt_muls(nt_mean_all(nt_div(sm(nt_mul(bce(cut(o->sure, x, 0, H - 6), g), m)), nt_adds(sm(m), 1))), 1. / 3));
    }
    l.sure = e;
    l.all = nt_add(nt_add(TURNS == 1 ? l.turn : nt_muls(l.turn, TURNS), nt_muls(l.band, .5)), nt_add(nt_add(nt_muls(l.sheet, .3), nt_muls(l.q, .5)), nt_muls(l.sure, .1)));
    l.way = nt_const(0);
    if (WAY > 0) { nt wf = IN(wf); l.way = nt_mean_all(nt_div(sm(nt_mul(nt_square(nt_sub(o->way, nt_input_ref(NT_F32, 5, h6, w->f))), wf)), nt_adds(sm(wf), 1))), l.all = nt_add(l.all, nt_muls(l.way, WAY)); }
    l.which = nt_const(0);
    if (SHEETS > 0) l.which = sheets(o->e, t, nt_mul(nt_mul(IN(tb), wb), nt_cast(nt_gt(ww, nt_const(.12)), NT_F32))), l.all = nt_add(l.all, nt_muls(l.which, SHEETS));
    l.phase = nt_const(0);
    if (PHASE > 0) {
        nt g = nt_muls(nt_add(t, nt_input(NT_F32, 5, (int64_t[]){B, 1, 1, 1, 1}, w->off)), 2 * M_PI), d = nt_add(nt_square(nt_sub(cut(o->cs, 1, 0, 1), nt_cos(g))), nt_square(nt_sub(cut(o->cs, 1, 1, 2), nt_mul(nt_sin(g), hand))));
        l.phase = nt_mean_all(nt_div(sm(nt_mul(d, ww)), sw)), l.all = nt_add(l.all, nt_muls(l.phase, PHASE));   /* (1 for a net that says nothing) */
    }
    l.whole = nt_const(0);
    if (WHOLE > 0) l.whole = whole(nt_sub(o->ph, nt_mul(t, hand)), t, nt_mul(IN(tb), wb)), l.all = nt_add(l.all, nt_mul(l.whole, nt_input(NT_F32, 0, nullptr, circ + 1)));
    return l;
}

/* ---- the scores ---- */
/* a phase against the true turns, on pairs of sound papyrus along the axes, 12, 32, 64 and 128 voxels apart: the share over half a turn off; of pairs over .75 of a turn apart, 12 voxels, the share within a half,
   all and those that touch; and the turns kept 32 voxels on. odd: from every seventh cell of papyrus straight along the normal to where the turn has changed by one: only where that way is over 1.3 times the window's own mean spacing (wide)
   or under 1 / 1.3 of it (tight), the share within half a turn. A net that lays down one rate of turns over the window does no better there than distance alone */
enum { J_N, J_OFF = 4, J_NEXT = 8, J_RIGHT, J_TN, J_TR, J_T, J_P, J_W, J_BI, J_BU, J_ANG, J_NA, J_LOSS, J_WAY, J_NW, J_TI, J_TIR, J_WI, J_WIR, J_SN, J_SO, J_GN, J_GO, J_GG, J_GE, J_XX, J_XE, J_EE, NJ };
/* J_SN: pairs JS cells apart in one sheet by the labels, J_SO: over half a turn apart. Of those where the grain is known all the way (J_GN; J_GO: those where it leads over half a turn away): x the turns the grain gains on the sheets' own
   normals along the straight way between the two, e the answer's error there; J_GG and J_GE the sums of x x and x e; and for the error over windows the sums of each window's (x x)^2, (x x)(x e), (x e)^2 */
static const int JD[4] = {6, 16, 32, 64}, JS = 40;
/* ph null: plain distance: a pair's way along the mean of its two true normals, times the box's best one number of turns a voxel */
static void judge(const float *ph, const win *w, double o[NJ])
{
    const int64_t st[3] = {H * H, H, 1};
    double dot = 0, a2 = 0, ab = 0;
#define DIST(i, j, a) ((double)(w->n[3 * (i) + (a)] + w->n[3 * (j) + (a)]) / 254)
    for (int64_t i = 0; i < H3; i += 3) for (int a = 0; a < 3; a++) {
        const int64_t c = a == 0 ? i / st[0] : a == 1 ? i / H % H : i % H, j = i + 6 * st[a];
        if (c + 6 >= H || !w->pap[i] || !w->pap[j]) continue;
        const double dt = w->t[j] - w->t[i], d = 6 * DIST(i, j, a);
        if (ph) dot += (ph[j] - ph[i]) * dt;
        ab += d * dt, a2 += d * d;
    }
    const double hand = dot >= 0 ? 1 : -1, dens = ab / fmax(a2, 1e-9);
    o[J_W]++;
    for (int k = 0; k < 4; k++) for (int a = 0; a < 3; a++) for (int64_t i = 0; i < H3; i++) {
        const int64_t c = a == 0 ? i / st[0] : a == 1 ? i / H % H : i % H, D = JD[k], j = i + D * st[a];
        if (c + D >= H) { if (a == 0) break; continue; }
        if (!w->pap[i] || !w->pap[j]) continue;
        const double dt = w->t[j] - w->t[i], dp = ph ? hand * (ph[j] - ph[i]) : (double)D * DIST(i, j, a) * dens, e = fabs(dp - dt);
        o[J_N + k]++, o[J_OFF + k] += e > .5;
        if (k == 0 && fabs(dt) > .75) { const int t = w->tch[i] | w->tch[j]; o[J_NEXT]++, o[J_RIGHT] += e < .5, o[J_TN] += t, o[J_TR] += t && e < .5; }
        if (k == 1 && fabs(dt) > 1) o[J_T] += fabs(dt), o[J_P] += dt < 0 ? -dp : dp;
    }
    for (int64_t i = 3; i < H3; i += 7) {
        const double n[3] = {w->n[3 * i], w->n[3 * i + 1], w->n[3 * i + 2]}, l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!w->pap[i] || l < 60) continue;
        const int64_t c[3] = {i / st[0], i / H % H, i % H};
        int64_t j = i, b = i;
        double r = 1;
        for (; r < 30; r += .5) {   /* cells */
            int64_t q[3];
            int in = 1;
            for (int a = 0; a < 3; a++) q[a] = llrint((double)c[a] + r * n[a] / l), in &= q[a] >= 0 && q[a] < H;
            if (!in) { r = 99; break; }
            j = q[0] * st[0] + q[1] * H + q[2];
            if (!w->pap[j] && !(w->w[j] > 0)) { r = 99; break; }
            if (fabs(w->t[j] - w->t[i]) >= 1) break;
            b = j;
        }
        if (r >= 30 || b == i) continue;
        const double d0 = fabs(w->t[b] - w->t[i]), d1 = fabs(w->t[j] - w->t[i]), L = r - .5 * (d1 - 1) / fmax(d1 - d0, 1e-6), x = L * fabs(dens), dt = w->t[j] - w->t[i], dp = ph ? hand * (ph[j] - ph[i]) : L * dens;
        if (d1 > 1.4 || (x < 1.3 && x > 1 / 1.3)) continue;
        const int ok = fabs(dp - (ph ? dt : dt < 0 ? -1 : 1)) < .5;
        if (x < 1) o[J_TI]++, o[J_TIR] += ok; else o[J_WI]++, o[J_WIR] += ok;
    }
    double xx = 0, xe = 0;
    for (int a = 0; a < 3; a++) for (int64_t l = 0; l < H * H; l++) {   /* a line along axis a: gx, what the grain gained on the normals up to a cell, half of it in; gk, the cells without it */
        const int64_t i0 = a == 0 ? l : a == 1 ? l / H * H * H + l % H : l * H;
        double gx[256], s = 0, last = 0;
        int gk[256], k = 0;
        if (w->g) for (int64_t c = 0; c < H; c++) {
            const int64_t i = i0 + c * st[a];
            const double d = (w->g[3 * i + a] - w->n[3 * i + a]) / 127.;
            const int no = !(w->g[3 * i] | w->g[3 * i + 1] | w->g[3 * i + 2]);
            s += .5 * (last + (no ? 0 : d)), last = no ? 0 : d, gx[c] = s, k += no, gk[c] = k;
        }
        for (int64_t c = 0; c + JS < H; c++) {
            const int64_t i = i0 + c * st[a], j = i + JS * st[a];
            if (!w->pap[i] || !w->pap[j] || fabs(w->t[j] - w->t[i]) >= .25f) continue;
            const double e = (ph ? hand * (ph[j] - ph[i]) : (double)JS * DIST(i, j, a) * dens) - (w->t[j] - w->t[i]);
            o[J_SN]++, o[J_SO] += fabs(e) > .5;
            if (!w->g || gk[c + JS] > gk[c] + JS / 10) continue;
            const double x = (gx[c + JS] - gx[c]) * dens;
            o[J_GN]++, o[J_GO] += fabs(x) > .5, xx += x * x, xe += x * e;
        }
    }
    o[J_GG] += xx, o[J_GE] += xe, o[J_XX] += xx * xx, o[J_XE] += xx * xe, o[J_EE] += xe * xe;
}
static void row(FILE *f, int64_t step, const char *nm, const double *o, const double *d)   /* d: plain distance's, for its floor; null: this is it */
{
    char l[1000], fl[60] = "";
    if (d) snprintf(fl, sizeof fl, " (plain distance %.4f)", d[J_RIGHT] / fmax(d[J_NEXT], 1));
    snprintf(l, sizeof l, "%s %lld %-9s boxes %2.0f loss %.4f | over 1/2 turn off at 12 32 64 128 voxels %.4f %.4f %.4f %.4f | next sheet right %.4f%s touching %.4f | turns kept %.3f | papyrus IoU %.3f normals off %.1f deg\n", f ? "val" : "check", (long long)step, nm, o[J_W], o[J_LOSS] / o[J_W],
             o[J_OFF] / fmax(o[J_N], 1), o[J_OFF + 1] / fmax(o[J_N + 1], 1), o[J_OFF + 2] / fmax(o[J_N + 2], 1), o[J_OFF + 3] / fmax(o[J_N + 3], 1), o[J_RIGHT] / fmax(o[J_NEXT], 1), fl, o[J_TR] / fmax(o[J_TN], 1), o[J_P] / fmax(o[J_T], 1e-9), o[J_BI] / fmax(o[J_BU], 1), o[J_ANG] / fmax(o[J_NA], 1));
    snprintf(l + strlen(l) - 1, sizeof l - strlen(l), " | odd %.4f tight %.4f wide %.4f\n", (o[J_TIR] + o[J_WIR]) / fmax(o[J_TI] + o[J_WI], 1), o[J_TIR] / fmax(o[J_TI], 1), o[J_WIR] / fmax(o[J_WI], 1));
    snprintf(l + strlen(l) - 1, sizeof l - strlen(l), " | one sheet, 80 voxels on, wrong %.4f", o[J_SO] / fmax(o[J_SN], 1));
    if (o[J_GO] < .02 * o[J_GN] || o[J_GN] < 1) strcat(l, "; grain and sheet hardly part in these windows\n");
    else {
        const double s = o[J_GE] / o[J_GG], v = o[J_EE] - 2 * s * o[J_XE] + s * s * o[J_XX];
        snprintf(l + strlen(l), sizeof l - strlen(l), "; follows the grain %+.2f +- %.2f (which leaves the sheet in %.2f)\n", s, sqrt(fmax(v, 0)) / o[J_GG], o[J_GO] / o[J_GN]);
    }
    if (o[J_NW] > 0) snprintf(l + strlen(l) - 1, sizeof l - strlen(l), " | fibres' way off %.1f deg\n", o[J_WAY] / o[J_NW]);
    fputs(l, stdout);
    if (f) fputs(l, f), fflush(f);
}
/* the angle, degrees, between the main direction of the symmetric q (zz yy xx zy zx yx, at cell i) and g */
static double off(const float *q, int64_t i, const double g[3])
{
    const int64_t h = H3;
    double a[3] = {g[0], g[1], g[2]}, l = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + 1e-9);
    const double Q[3][3] = {{q[i], q[3 * h + i], q[4 * h + i]}, {q[3 * h + i], q[h + i], q[5 * h + i]}, {q[4 * h + i], q[5 * h + i], q[2 * h + i]}};
    a[0] += .24 * l, a[1] += .16 * l, a[2] += .08 * l;
    for (int k = 0; k < 12; k++) { double b[3], n = 0; for (int r = 0; r < 3; r++) b[r] = Q[r][0] * a[0] + Q[r][1] * a[1] + Q[r][2] * a[2], n += b[r] * b[r]; n = 1 / sqrt(n + 1e-20); for (int r = 0; r < 3; r++) a[r] = b[r] * n; }
    return acos(fmin(fabs(a[0] * g[0] + a[1] * g[1] + a[2] * g[2]) / l, 1)) * 180 / M_PI;
}
static win *VW;
static int VN;
static const char *OUTDIR;   /* cube check --out */
static void wr(const char *dir, const char *nm, const void *p, size_t n);
static double validate(int64_t step, FILE *f)
{
    const int64_t h = H3;
    float *ph = xm(4 * (size_t)h), *sh = xm(4 * (size_t)h), *q = xm(24 * (size_t)h), *wy = WAY > 0 ? xm(24 * (size_t)h) : nullptr, l = 0, lq = 0, lw = 0, sw = 0;
    double s[NJ] = {0}, d[NJ] = {0}, sr[3] = {0}, sn[3] = {0}, sq = 0;
    float *su = xm(4 * (size_t)h);
    const float cw[2] = {(float)CIRC, (float)WHOLE};
    for (int v = 0; v < VN; v++) {
        win *w = &VW[v];
        nt fg;
        nt_step_begin();
        const outs o = net(w->u, w->v, w->ms, w->cen, 1, &fg);
        const losses L = loss(&o, w, 1, cw);
        nt_out(o.ph, ph), nt_out(o.sheet, sh), nt_out(o.q, q), nt_out(o.sure, su), nt_out(L.turn, &l), nt_out(L.q, &lq);
        if (WAY > 0) nt_out(o.way, wy);
        if (WHOLE > 0) nt_out(L.whole, &lw);
        nt_step_end();
        judge(ph, w, s), judge(nullptr, w, d), s[J_LOSS] += l, sq += lq, sw += lw;
        if (OUTDIR) {
            char p[64];
            const struct { const char *nm; const void *p; int64_t n; } F[] = {{"ct.u8", w->u, S3}, {"t.f32", w->t, 4 * h}, {"w.f32", w->w, 4 * h}, {"q.f32", w->q, 24 * h}, {"wq.f32", w->wq, 4 * h}, {"tb.f32", w->tb, 4 * h}, {"wb.f32", w->wb, 4 * h}, {"ph.f32", ph, 4 * h}, {"qnet.f32", q, 24 * h}};
            for (size_t i = 0; i < sizeof F / sizeof *F; i++) snprintf(p, sizeof p, "v%02d.%s", v, F[i].nm), wr(OUTDIR, p, F[i].p, (size_t)F[i].n);
        }
        for (int64_t i = 0; i < h; i++) {
            if (w->wb[i] > 0) { const int a = sh[i] > 0, b = w->ts[i] > 0; s[J_BI] += a & b, s[J_BU] += a | b; }
            if (w->pap[i] && w->wq[i] > 0 && i % 5 == 0) s[J_ANG] += off(q, i, (double[]){w->n[3 * i], w->n[3 * i + 1], w->n[3 * i + 2]}), s[J_NA]++;
            if (WAY > 0 && w->pap[i] && w->wf[i] > 0 && i % 5 == 0) {   /* the true way from f f': its column with the largest square */
                const float *f = w->f + i;
                const double z = f[0], y = f[h], x = f[2 * h], zy = f[3 * h], zx = f[4 * h], yx = f[5 * h];
                s[J_WAY] += off(wy, i, z >= y && z >= x ? (double[]){z, zy, zx} : y >= x ? (double[]){zy, y, yx} : (double[]){zx, yx, x}), s[J_NW]++;
            }
        }
        /* is it sure where it is right? */
        double dot = 0;
        for (int64_t i = 0; i + 6 * H < h; i += 2) if (w->pap[i] && w->pap[i + 6 * H]) dot += (ph[i + 6 * H] - ph[i]) * (w->t[i + 6 * H] - w->t[i]);
        const float hd = dot < 0 ? -1 : 1;
        for (int64_t i = 0; i < h; i += 2) if (i % H + 6 < H && w->pap[i] && w->pap[i + 6]) { const int b = su[i] < 0 ? 0 : su[i] < 2 ? 1 : 2; sn[b]++, sr[b] += fabsf(hd * (ph[i + 6] - ph[i]) - w->t[i + 6] + w->t[i]) < .5f; }
    }
    row(f, step, "net", s, d), row(f, step, "distance", d, nullptr);
    printf("  sure under .5, .5 - .88, over: right %.3f %.3f %.3f of the pairs, their shares %.2f %.2f %.2f | loss of the normals %.4f\n", sr[0] / fmax(sn[0], 1), sr[1] / fmax(sn[1], 1), sr[2] / fmax(sn[2], 1), sn[0] / (sn[0] + sn[1] + sn[2] + 1), sn[1] / (sn[0] + sn[1] + sn[2] + 1), sn[2] / (sn[0] + sn[1] + sn[2] + 1), sq / VN);
    if (WHOLE > 0) printf("  the loss of whole steps %.4f\n", (double)sw / VN);
    fflush(stdout), free(ph), free(sh), free(q), free(su), free(wy);
    return s[J_OFF + 1] / fmax(s[J_N + 1], 1);
}
static void valwins(int q)
{
    VW = xm(sizeof(win) * (size_t)(VN + 1));
    const double a = HARD, b = SLO, c = SHI;
    HARD = 0, SLO = .9, SHI = 1.1;
    for (int v = 0; v < VN; v++) {
        uint64_t r = 0x5eed0000ull + (uint64_t)v * 31337;
        VW[v] = walloc(1);
        for (int k = 0; make(&VW[v], q, rn(&r), 0, 0); k++) if (k > 200) die("no windows to check on", nullptr);
        VW[v].g = xm(3 * (size_t)H3), grain(VW[v].u, VW[v].n, (int64_t[]){H, H, H}, VW[v].g);
    }
    HARD = a, SLO = b, SHI = c;
}

/* ---- checkpoints ---- */
static void netconf(const char *ckpt)   /* the sizes beside the weights */
{
    char p[1200], l[200];
    snprintf(p, sizeof p, "%s", ckpt);
    char *s = strrchr(p, '/');
    snprintf(s ? s + 1 : p, 16, "net.txt");
    FILE *f = fopen(p, "r");
    if (!f) die("no sizes of the net:", p);
    int fi = 0, ce = 0;
    while (fgets(l, sizeof l, f)) sscanf(l, "fine %d", &fi), sscanf(l, "finelean %d", &FLEAN), sscanf(l, "centre %d", &ce), sscanf(l, "w %d", &WID), sscanf(l, "att %d", &ATT), sscanf(l, "cell %d", &CELL), sscanf(l, "bridge %d", &BRIDGE), sscanf(l, "way %lf", &WAY), sscanf(l, "phase %lf", &PHASE);
    fclose(f);
    if (ce && !CENTRE) CENTRE = "-";   /* (not told) */
    if (!ce) CENTRE = nullptr, NOCEN = 1;
    if (fi && !FINE) FINE = "";   /* (the picture enlarged, where no finer one is given) */
}
static void netload(const char *ckpt)   /* inside a step, after net() */
{
    static int done;
    if (done++) return;
    if (!strcmp(ckpt, "-")) return;   /* (random weights) */
    struct stat sb;
    if (stat(ckpt, &sb) || nt_load(ckpt)) die("cannot load", ckpt);
}

/* ---- training ---- */
enum { NQ = 16 };   /* steps drawn ahead: a window depends on its number alone, so this changes no training, only the waiting (at 4, .018 of .083 s a step on a 5090) */
static struct { win w; _Atomic int left; _Atomic int full; } WQ[NQ];
static int NQA = NQ;   /* of them in use: with --fine a window is .45 GB */
static int64_t BATCH = 1, STEPS = 20000;
static _Atomic int64_t NEXT, DONE;   /* samples handed out, steps done */
static int FIXED;
static double settle(int64_t s) { return fmax(1 - (double)s / (.15 * (double)STEPS), 0); }   /* the price on the wrong sign, over the run */
/* --fine: the box of window i: by its place among those in use together, which take their turns to change (half a turn of the place apart) */
static int64_t turnof(int64_t i) { const int64_t np = FTURN, j = i % np; return (i / np + j * FUSE / np) / FUSE; }
static int turnbox(int64_t i)
{
    uint64_t q = SEED * 7368787 + (uint64_t)turnof(i) * 104729 + (uint64_t)(i % FTURN) * 1299709;
    double sh = 0, u = ru(&q);
    int k = 0;
    for (int j = 0; j < NKIND; j++) sh += KIND[j].p;
    for (u *= sh; k + 1 < NKIND && (u -= KIND[k].p) >= 0; k++) ;
    return NKIND ? KIND[k].from + (int)(rn(&q) % (uint64_t)KIND[k].n) : (int)(rn(&q) % (uint64_t)NB[0]);
}
/* opens the boxes that come new two rounds before their first window, so that no step waits for one */
static int64_t OPENED;   /* windows looked at so far */
static pthread_mutex_t OMU = PTHREAD_MUTEX_INITIALIZER;
static void *opener(void *)
{
    const int64_t np = FTURN;
    for (;;) {
        pthread_mutex_lock(&OMU);
        while (OPENED >= np && turnof(OPENED) == turnof(OPENED - np)) OPENED++;
        const int64_t i = OPENED++;
        pthread_mutex_unlock(&OMU);
        while (i >= atomic_load(&NEXT) + 2 * np) { if (atomic_load(&STOP)) return nullptr; usleep(2000); }
        if (i < atomic_load(&NEXT)) continue;   /* (its worker is at it) */
        char p[1300];
        const boxf *b = &BL[0][turnbox(i)];
        const int at = fopenbox(b, finename(b, p, sizeof p));
        if (at >= 0) pthread_mutex_lock(&FMU), FV[at].used = FTICK + 4 * np, pthread_mutex_unlock(&FMU), fdone(at);   /* (younger than those in use, or the next one opened would take its place) */
    }
}
static void *worker(void *)
{
    for (;;) {
        const int64_t i = atomic_fetch_add(&NEXT, 1), s = i / BATCH;
        while (s >= atomic_load(&DONE) + NQA) { if (atomic_load(&STOP)) return nullptr; usleep(500); }
        uint64_t r = SEED * 1000003 + (uint64_t)(FIXED ? i % FIXED : i) * 7919;
        win w = at(&WQ[s % NQA].w, i % BATCH);
        if (FINE) LINE = turnbox(i);
        for (int k = 0;; k++) {
            const uint64_t sd = rn(&r);
            VS = r;
            if (!make(&w, 0, sd, 1, settle(s))) break;
            if (k == 20) LINE = -1; else if (atomic_load(&STOP)) return nullptr; else if (k > 200) die("no windows with papyrus", nullptr);
        }
        if (SELF) views(&w, i % BATCH, r);
        if (atomic_fetch_sub(&WQ[s % NQA].left, 1) == 1) atomic_store(&WQ[s % NQA].full, 1);
    }
}
/* which part of a net has stopped learning: by level, the share of weights whose gradient (root of Adam's second moment) is under 1e-7. lev: a parameter's level by its name, given in the order they are to be printed */
static const char *level(const char *nm)
{
    static const struct { const char *p, *l; } L[] = {{"in.", "down2"}, {"inn.", "down2"}, {"e1.", "down2"}, {"d2.", "down4"}, {"e2.", "down4"}, {"e2b.", "down4"}, {"d3.", "down8"}, {"e3.", "down8"}, {"e3b.", "down8"}, {"d4.", "down16"}, {"e4.", "down16"},
        {"p4.", "phase16"}, {"u3.", "up8"}, {"r3.", "up8"}, {"p3.", "phase8"}, {"u2.", "up4"}, {"r2.", "up4"}, {"u1.", "up2"}, {"r1.", "up2"}};
    for (size_t i = 0; i < sizeof L / sizeof *L; i++) if (!strncmp(nm, L[i].p, strlen(L[i].p))) return L[i].l;
    return nm[0] == 't' ? "attention" : "out";
}
/* --opt muon: which arrays AdamW keeps: gains, offsets, and the layers that make an answer (they have a scale to learn, and Muon turns every row of a matrix by the same amount) */
static int adams(int i)
{
    static const char *const H[] = {"out.w", "p4.w", "p3.w", "way.w", "which.w", "phase.w", "self.k"};
    int h = nt_rank(REG[i].p) < 2;
    for (size_t k = 0; k < sizeof H / sizeof *H; k++) h |= !strcmp(REG[i].nm, H[k]);
    return h;
}
/* o: the optimisers, one or two; who: which one an array is in, and where */
static void dead(const nt_opt *o, int (*who)[2], const char *(*lev)(const char *), int64_t step)
{
    const char *nm[64];
    double all[64] = {0}, low[64] = {0};
    int k = 0;
    if (o->bits == 8) return;
    for (int i = 0; i < NR; i++) {
        const nt_opt *q0 = &o[who[i][0]];
        const nt s = q0->kind == NT_MUON ? q0->m[who[i][1]] : q0->v[who[i][1]];   /* (Muon has no squares; its momentum is some twenty gradients) */
        const double c = q0->kind == NT_MUON ? 1 : 1 - pow(q0->beta2, (double)q0->t);
        const char *l = lev(REG[i].nm);
        const int64_t m = nt_numel(s);
        float *v = xm(4 * (size_t)m);
        int j = 0;
        while (j < k && strcmp(nm[j], l)) j++;
        if (j == k) { if (k == 64) { free(v); continue; } nm[k++] = l; }
        nt_param_get(s, v), all[j] += (double)m;
        if (q0->kind == NT_MUON) for (int64_t q = 0; q < m; q++) v[q] *= v[q] * .0025f;
        for (int64_t q = 0; q < m; q++) low[j] += (double)v[q] < 1e-14 * c;
        free(v);
    }
    printf("dead %lld: weights with a gradient under 1e-7, %%:", (long long)step);
    for (int j = 0; j < k; j++) printf(" %s %.1f", nm[j], 100 * low[j] / all[j]);
    for (int j = 0; j < k; j++) if (low[j] > .5 * all[j]) printf(" | %s IS DEAD", nm[j]);
    printf("\n"), fflush(stdout);
}
static int cmd_train(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: the head of src/cube.c\n"), 2;
    const char *out = argv[3], *vl = nullptr, *from = nullptr;
    int64_t warm = 200, save = 1000, ve = 1000, sd = 192;
    int nw = 4, keep = 0, ahead = 0, muon = 0;
    double lr = 4e-4, alr = 2e-4, mins = 0, wd = .01, ema = .999, eps = 1e-8;
    VN = 16;
    for (int i = 4; i < argc; i += 2) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) die("no value for", a);
        const struct { const char *n; double *d; int64_t *l; int *i; } O[] = {{"--steps", .l = &STEPS}, {"--lr", .d = &lr}, {"--batch", .l = &BATCH}, {"--side", .l = &sd}, {"--w", .i = &WID}, {"--att", .i = &ATT}, {"--cell", .i = &CELL}, {"--bridge", .i = &BRIDGE}, {"--eps", .d = &eps}, {"--way", .d = &WAY}, {"--near", .d = &NEAR}, {"--warp", .d = &WARP}, {"--blurred", .i = &BLUR}, {"--same", .d = &SAME}, {"--qroot", .i = &QROOT}, {"--part", .d = &PART}, {"--real", .i = &RSCAN}, {"--minutes", .d = &mins},
            {"--warmup", .l = &warm}, {"--hard", .d = &HARD}, {"--touch", .d = &TOUCH}, {"--gap", .d = &GAP}, {"--circ", .d = &CIRC}, {"--whole", .d = &WHOLE}, {"--sheets", .d = &SHEETS}, {"--turns", .d = &TURNS}, {"--phase", .d = &PHASE}, {"--alr", .d = &alr}, {"--perm", .i = &PERM}, {"--fine-lean", .i = &FLEAN}, {"--flip", .i = &FLIP}, {"--grey", .i = &GREY}, {"--val-n", .i = &VN}, {"--val-every", .l = &ve},
            {"--save", .l = &save}, {"--workers", .i = &nw}, {"--fixed", .i = &FIXED}, {"--pool", .i = &NPOOL}, {"--fresh", .i = &FRESH}, {"--round", .i = &ROUND}, {"--wd", .d = &wd}, {"--ema", .d = &ema}, {"--keep", .i = &keep}, {"--cache", .d = &CACHE}, {"--fine-keep", .i = &FKEEP}, {"--ahead", .i = &ahead}, {"--self", .l = &SELF}, {"--kinds", .i = &KINDS}, {"--hide", .d = &HIDE}};
        size_t k = 0;
        for (; k < sizeof O / sizeof *O && strcmp(a, O[k].n); k++) ;
        if (k < sizeof O / sizeof *O) { if (O[k].d) *O[k].d = atof(v); if (O[k].l) *O[k].l = atoll(v); if (O[k].i) *O[k].i = atoi(v); }
        else if (!strcmp(a, "--opt")) { if (!(muon = !strcmp(v, "muon")) && strcmp(v, "adamw")) die("--opt: adamw or muon, not", v); }
        else if (!strcmp(a, "--val")) vl = v;
        else if (!strcmp(a, "--from")) from = v;
        else if (!strcmp(a, "--fine")) FINE = v;
        else if (!strcmp(a, "--centre")) CENTRE = v;
        else if (!strcmp(a, "--forbidden")) FORBIDDEN = v;
        else if (!strcmp(a, "--seed")) SEED = strtoull(v, nullptr, 10);
        else if (strcmp(a, "--scale") || sscanf(v, "%lf,%lf", &SLO, &SHI) != 2 || SLO <= 0 || SHI < SLO) die("option", a);
    }
    side(sd);
    if (SELF && (SELF < 32 || SELF % 16 || SELF > S || KINDS < 2 || HIDE <= 0 || HIDE > .95 || vl)) die("--self: a multiple of 16 up to --side; --hide .05 to .95; no --val", nullptr);
    if (WID % 8 || WID < 8 || BATCH < 1 || BATCH > 16 || nw < 1 || STEPS < 1 || save < 1 || ve < 1) die("bad settings", nullptr);
    const double t00 = now();
    asks(), load_list(argv[2], 0);
    if (CELL != 16 && CELL != 8) die("--cell: 16 or 8", nullptr);
    if ((WHOLE > 0 || SELF) && SHEETS > 0) die("--sheets does not go with --whole or --self", nullptr);
    if (vl) load_list(vl, 1); else VN = 0;
    mkdir(out, 0755);
    char p[1200], tmp[1210], nn[1200];
    snprintf(p, sizeof p, "%s/net.txt", out);
    FILE *f = fopen(p, "w");
    if (!f) die("cannot write", p);
    if (FINE) fprintf(f, "fine 1\n");
    if (FINE && FLEAN) fprintf(f, "finelean 1\n");
    if (CENTRE) fprintf(f, "centre 1\n");
    fprintf(f, "w %d\natt %d\ncell %d\nbridge %d\nway %g\nnear %g\nwarp %g\nblurred %d\nsame %g\nqroot %d\npart %g\nside %lld\nsteps %lld\ntrained on %d %s: %s\n", WID, ATT, CELL, BRIDGE, WAY, NEAR, WARP, BLUR, SAME, QROOT, PART, (long long)S, (long long)STEPS, NB[0], RSCAN ? "boxes, real scans among them" : "synthetic boxes or scrolls", argv[2]);
    if (PHASE > 0) fprintf(f, "phase %g\n", PHASE);
    if (muon) fprintf(f, "optimiser: muon at %g, adamw at %g\n", lr, alr);
    if (SELF) fprintf(f, "self %lld\nkinds %d\nhide %g\n", (long long)SELF, KINDS, HIDE);
    fclose(f);
    snprintf(p, sizeof p, "%s/last.nwc", out), snprintf(nn, sizeof nn, "%s/net.nwc", out);
    if (FKEEP < 6 || FKEEP > FMOST) die("--fine-keep: 6 to 64", nullptr);
    for (FTURN = FKEEP; FTURN + 3 * ((FTURN + FUSE - 1) / FUSE) > FKEEP;) FTURN--;
    if (FINE && CACHE <= 0) CACHE = 1.5;
    if (FINE) NQA = SELF ? 8 : BATCH > 1 ? 12 : 16, noisetab();   /* (enough for every worker to have a window at hand: they take from .3 to 3 s) */
    if (ahead > 1 && ahead < NQA) NQA = ahead;
    for (int i = 0; i < NQA; i++) WQ[i].w = walloc(BATCH), atomic_store(&WQ[i].left, (int)BATCH);
    if (VN) valwins(1);
    /* the parameters: the net built once */
    win w0 = walloc(BATCH);
    memset(w0.u, 0, (size_t)(BATCH * S3));
    if (w0.v) memset(w0.v, 0, (size_t)(64 * BATCH * S3));
    float *sink = xm(4 * (size_t)(BATCH * H3)), ls[2][10] = {{0}};   /* (the losses of a step and the one before; [7]: the gradient's norm, squared) */
    nt fg;
    nt_step_begin(), nt_out(SELF ? selfloss(&w0, BATCH, nullptr).all : net(w0.u, w0.v, w0.ms, w0.cen, BATCH, &fg).ph, sink), nt_step_end(), free(sink);
    const int n = NR;
    int64_t np = 0;
    nt *P = xm(sizeof(nt) * (size_t)n), *g = xm(sizeof(nt) * (size_t)n), *A = xm(sizeof(nt) * (size_t)n);
    for (int i = 0; i < n; i++) {
        int64_t sh[NT_MAXDIM];
        P[i] = REG[i].p, np += nt_numel(P[i]);
        for (int d = 0; d < nt_rank(P[i]); d++) sh[d] = nt_dim(P[i], d);
        snprintf(tmp, sizeof tmp, "ema.%s", REG[i].nm), A[i] = nt_state(tmp, nt_rank(P[i]), sh);
    }
    struct stat sb;
    const int go = !stat(p, &sb);
    int took = 0;
    if (from && !go) {   /* (before the optimiser is there: its state starts at nothing) */
        float **was = xm(sizeof(float *) * (size_t)n);
        for (int i = 0; i < n; i++) { float *v = xm(4 * (size_t)nt_numel(P[i])); was[i] = xm(4 * (size_t)nt_numel(P[i])), nt_param_get(P[i], was[i]); for (int64_t j = 0; j < nt_numel(P[i]); j++) v[j] = 12345; nt_param_set(P[i], v), free(v); }   /* (marked, to see which the file sets) */
        if (nt_load(from)) die("cannot load", from);
        for (int i = 0; i < n; i++) { float *v = xm(4 * (size_t)nt_numel(P[i])); nt_param_get(P[i], v); if (v[0] == 12345) nt_param_set(P[i], was[i]); else took++; free(v), free(was[i]); }
        free(was);
        if (!took) die("nothing in it is this net's:", from);
        printf("cube: %d of the net's %d arrays are taken from %s, the rest start at random\n", took, n, from);
    }
    nt_opt ob[2] = {0};   /* one for all; with --opt muon the second one is Muon's */
    int (*who)[2] = xm(sizeof *who * (size_t)n), k2[2] = {0};
    const int no2 = muon ? 2 : 1;
    nt *P2[2] = {xm(sizeof(nt) * (size_t)n), xm(sizeof(nt) * (size_t)n)}, *g2[2] = {xm(sizeof(nt) * (size_t)n), xm(sizeof(nt) * (size_t)n)};
    for (int i = 0; i < n; i++) { const int k = muon && !adams(i); who[i][0] = k, who[i][1] = k2[k], P2[k][k2[k]++] = P[i]; }
    for (int k = 0; k < no2; k++) nt_opt_init(&ob[k], k ? NT_MUON : NT_ADAMW, k2[k], P2[k]), ob[k].wd = wd, ob[k].beta2 = .99, ob[k].eps = eps;
    if (muon) printf("cube: %d arrays by Muon at %g, %d by AdamW at %g\n", k2[1], lr, k2[0], alr);
    float **hv = xm(sizeof(float *) * (size_t)n);
    for (int i = 0; i < n; i++) hv[i] = xm(4 * (size_t)nt_numel(P[i]));
    int64_t s0 = 0;
    if (go) {   /* (the arrays come back by name, the count of steps with the first optimiser's settings) */
        const double mo = ob[1].momentum;
        if (nt_load_opt(p, &ob[0])) die("cannot load", p);
        s0 = ob[0].t, ob[0].eps = eps, ob[1].t = s0, ob[1].momentum = mo;
    }
    else for (int i = 0; i < n; i++) nt_param_get(P[i], hv[i]), nt_param_set(A[i], hv[i]);
    printf("cube: %d boxes or scrolls (%d to check on), net of %.2f M parameters, side %lld, batch %lld; from step %lld of %lld%s%s\n", NB[0], NB[1], (double)np / 1e6, (long long)S, (long long)BATCH, (long long)s0, (long long)STEPS, from ? ", begun on the weights of " : "", from ? from : ""), fflush(stdout);
    atomic_store(&NEXT, s0 * BATCH), atomic_store(&DONE, s0), OPENED = s0 * BATCH;
    pool_start();
    pthread_t th[64];
    if (nw > 64) nw = 64;
    for (int i = 0; i < nw; i++) pthread_create(&th[i], nullptr, worker, nullptr);
    const int no = FINE ? 2 + (nw > 8) : 0;
    pthread_t to[3];
    for (int i = 0; i < no; i++) pthread_create(&to[i], nullptr, opener, nullptr);
    snprintf(tmp, sizeof tmp, "%s/train.tsv", out);
    FILE *lf = fopen(tmp, "a");
    snprintf(tmp, sizeof tmp, "%s/val.tsv", out);
    FILE *vf = fopen(tmp, "a");
    if (!lf || !vf) die("cannot write", tmp);
    double av[10] = {0}, tl = now(), tw = 0, te = tl;
    int na = 0;
    int64_t in = s0;   /* the steps whose losses are in */
    for (int64_t s = s0; s < STEPS; s++) {
        win *w = &WQ[s % NQA].w;
        const double t0 = now();
        while (!atomic_load(&WQ[s % NQA].full)) usleep(200);
        tw += now() - t0;
        const double rate = (s < warm ? (double)(s + 1) / (double)warm : .02 + .98 * .5 * (1 + cos(M_PI * (double)(s - warm) / (double)(STEPS > warm ? STEPS - warm : 1))));
        const float cw[2] = {(float)(CIRC * fmin(fmax((double)s / (double)STEPS / .15 - 1, 0), 1)), (float)(WHOLE * fmin((double)s / (double)STEPS / .1, 1))};   /* (the loss modulo a turn comes when the turns are roughly there) */
        const float ek = (float)(1 - fmin(ema, ((double)s + 1) / ((double)s + 10)));
        float *l = ls[s & 1];
        nt_step_begin();
        const outs o = SELF ? (outs){0} : net(w->u, w->v, w->ms, w->cen, BATCH, &fg);
        const losses L = SELF ? selfloss(w, BATCH, A) : loss(&o, w, BATCH, cw);
        nt_grad(L.all, n, P, g);
        nt s2 = nt_const(0);
        for (int i = 0; i < n; i++) s2 = nt_add(s2, nt_sum_all(nt_square(g[i])));
        nt sc = nt_min(nt_const(1), nt_rsqrt(nt_adds(s2, 1e-12)));   /* the gradient's norm held to 1 */
        for (int i = 0; i < n; i++) g2[who[i][0]][who[i][1]] = nt_mul(g[i], sc);
        ob[0].lr = (muon ? alr : lr) * rate, ob[1].lr = lr * rate;
        for (int k = 0; k < no2; k++) nt_opt_step(&ob[k], g2[k]);
        nt ke = nt_input(NT_F32, 0, nullptr, &ek);   /* (an input: a constant that changes would be a new program every step) */
        for (int i = 0; i < n; i++) nt_assign(A[i], nt_add(A[i], nt_mul(nt_sub(P[i], A[i]), ke)));
        nt_out(L.all, l), nt_out(L.turn, l + 1), nt_out(L.band, l + 2), nt_out(L.sheet, l + 3), nt_out(L.q, l + 4), nt_out(L.sure, l + 5), nt_out(s2, l + 7);
        if (WAY > 0) nt_out(L.way, l + 6);
        if (WHOLE > 0 || SELF || SHEETS > 0) nt_out(SHEETS > 0 ? L.which : L.whole, l + 8);
        if (PHASE > 0 && !SELF) nt_out(L.phase, l + 9);
        /* the card starts on this step and the next one is built and its windows brought up meanwhile: waited for, that was .026 of .174 s on an RTX 5080 Laptop. So a step's losses are in when the next one starts, or here where they are needed */
        nt_step_end_async();
        const int end = s + 1 == STEPS || (mins > 0 && now() - t00 > 60 * mins), check = VN && ((s + 1) % ve == 0 || s + 1 == STEPS);
        const int whole = s == s0 || s + 1 == 200 || (s + 1) % 50 == 0 || (s + 1) % save == 0 || end || check;
        if (whole) nt_sync();
        for (; in < s + whole; in++, na++) {
            const float *q = ls[in & 1];
            if (!isfinite(q[0] + q[7])) die("the loss is not a number", nullptr);
            fprintf(lf, "%lld\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.3f\t%.3f\n", (long long)in + 1, (double)q[0], (double)q[1], (double)q[2], (double)q[3], (double)q[4], (double)q[5], sqrt((double)q[7]), now() - te), te = now();
            for (int i = 0; i < 10; i++) av[i] += q[i];
            atomic_store(&WQ[in % NQA].full, 0), atomic_store(&WQ[in % NQA].left, (int)BATCH), atomic_fetch_add(&DONE, 1);
        }
        if (s == s0) {
            const nt_mem_info mi = nt_mem_last();
            printf("cube: arena %.2f GB, parameters %.2f; %d recomputed, %d offloaded; the first step %.1f s, %.1f s since the start\n", (double)mi.arena / 1e9, (double)mi.params / 1e9, mi.recompute, mi.offload, now() - t0, now() - t00), fflush(stdout), tl = now(), tw = 0;
        }
        if ((s + 1) % 50 == 0 || end) {
            fflush(lf), (SELF ? printf("step %lld loss %.4f: hidden %.4f shown %.4f teacher's entropy %.4f kinds in use %.1f spread %.4f known %.4f in its window %.4f | %.3f s a step (waits %.3f)\n", (long long)s + 1, av[0] / na, av[1] / na, av[2] / na, av[3] / na, av[4] / na, av[5] / na, log(av[4] / na) - av[1] / na, (av[8] - av[1]) / na, (now() - tl) / na, tw / na) : printf("step %lld loss %.4f: turns %.4f band %.4f sheet %.4f Q %.4f sure %.4f | %.3f s a step (waits %.3f)\n", (long long)s + 1, av[0] / na, av[1] / na, av[2] / na, av[3] / na, av[4] / na, av[5] / na, (now() - tl) / na, tw / na));
            if (WAY > 0) printf("way %.4f\n", av[6] / na);
            if (WHOLE > 0 || SHEETS > 0) printf("%s %.4f\n", WHOLE > 0 ? "whole steps" : "which sheet", av[8] / na);
            if (PHASE > 0 && !SELF) printf("phase %.4f\n", av[9] / na);
            fflush(stdout);
            memset(av, 0, sizeof av), na = 0, tw = 0, tl = now();
        }
        if (s + 1 == 200 && save > 200 && !end) dead(ob, who, level, s + 1);   /* early: four arms ran to their end with a bridge that had stopped learning */
        if ((s + 1) % save == 0 || end || check) {
            const double a = now();
            snprintf(tmp, sizeof tmp, "%s.tmp", p);
            if (nt_save_opt(tmp, &ob[0])) die("cannot write", tmp);
            remove(p);   /* (Windows' rename does not replace) */
            if (rename(tmp, p)) die("cannot write", p);
            dead(ob, who, level, s + 1);
            for (int i = 0; i < n; i++) nt_param_get(P[i], hv[i]);
            for (int i = 0; i < n; i++) { float *v = xm(4 * (size_t)nt_numel(P[i])); nt_param_get(A[i], v), nt_param_set(P[i], v), free(v); }
            if (nt_save(nn)) die("cannot write", nn);
            if (keep && (s + 1) % save == 0) { snprintf(tmp, sizeof tmp, "%s/net-%06lld.nwc", out, (long long)s + 1); if (nt_save(tmp)) die("cannot write", tmp); }
            if (check) validate(s + 1, vf);
            for (int i = 0; i < n; i++) nt_param_set(P[i], hv[i]);
            tl += now() - a;
        }
        if (end) break;
    }
    atomic_store(&STOP, 1);
    for (int i = 0; i < nw; i++) pthread_join(th[i], nullptr);
    for (int i = 0; i < no; i++) pthread_join(to[i], nullptr);
    pool_stop(), fclose(vf);
    return fclose(lf) != 0;
}
static void opts(int argc, char **argv, int i0, int *vn)
{
    int64_t sd = 192;
    for (int i = i0; i < argc; i += 2) {
        if (i + 1 >= argc) die("no value for", argv[i]);
        if (!strcmp(argv[i], "--val-n")) *vn = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--perm")) PERM = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--flip")) FLIP = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--real")) RSCAN = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--forbidden")) FORBIDDEN = argv[i + 1]; else if (!strcmp(argv[i], "--hard")) HARD = atof(argv[i + 1]); else if (!strcmp(argv[i], "--side")) sd = atoll(argv[i + 1]); else if (!strcmp(argv[i], "--fine")) FINE = argv[i + 1]; else if (!strcmp(argv[i], "--self")) SELF = atoll(argv[i + 1]); else if (!strcmp(argv[i], "--centre")) CENTRE = NOCEN ? nullptr : argv[i + 1]; else if (!strcmp(argv[i], "--cache")) CACHE = atof(argv[i + 1]); else if (!strcmp(argv[i], "--w")) WID = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--att")) ATT = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--way")) WAY = atof(argv[i + 1]); else if (!strcmp(argv[i], "--blurred")) BLUR = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--near")) NEAR = atof(argv[i + 1]); else if (!strcmp(argv[i], "--warp")) WARP = atof(argv[i + 1]); else if (!strcmp(argv[i], "--same")) SAME = atof(argv[i + 1]); else if (!strcmp(argv[i], "--whole")) WHOLE = atof(argv[i + 1]); else if (!strcmp(argv[i], "--qroot")) QROOT = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--part")) PART = atof(argv[i + 1]); else if (!strcmp(argv[i], "--hard")) HARD = atof(argv[i + 1]); else if (!strcmp(argv[i], "--out")) OUTDIR = argv[i + 1]; else if (!strcmp(argv[i], "--grey")) GREY = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--seed")) SEED = strtoull(argv[i + 1], nullptr, 10); else die("option", argv[i]);
    }
    side(sd), asks();
}
static void ready(const char *ckpt)   /* the net built and loaded */
{
    win w = walloc(1);
    memset(w.u, 0, (size_t)S3);
    if (w.v) memset(w.v, 0, (size_t)(64 * S3));
    float *sink = xm(4 * (size_t)H3);
    nt fg;
    nt_step_begin(), nt_out(net(w.u, w.v, w.ms, w.cen, 1, &fg).ph, sink), netload(ckpt), nt_step_end(), free(sink);
}
/* the fine views against the pictures at 9.6 um: windows as in training, and the last one as cube middle reads them, at a whole place and in its own size; the means of 4^3 fine voxels should be the picture, at no shift */
static int cmd_fine(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: cube fine LIST DIR WINDOWS [options as check]\n"), 2;
    int n = atoi(argv[4]), vn = 0;
    FINE = argv[3], GREY = 0, PERM = 2, HARD = 0, SLO = .85, SHI = 1.2, opts(argc, argv, 5, &vn), noisetab(), load_list(argv[2], 1);
    win w = walloc(1);
    uint64_t r = SEED;
    float *m = xm(4 * (size_t)S3);
    double tt = 0;
    int bad = 0;
    for (int i = 0; i < n; i++) {
        const int64_t f0 = atomic_load(&NFINE);
        const double t0 = now();
        const double whole[3] = {2, 2, 2};
        const int as = i + 1 < n || n < 2;
        if (!as) PLACE = whole, SLO = SHI = 1;
        for (int k = 0; make(&w, 1, rn(&r), as, as); k++) if (k > 200) die("no windows with papyrus", nullptr);
        tt += now() - t0;
        const int64_t N = 4 * S;
        memset(m, 0, 4 * (size_t)S3);
        for (int64_t z = 0; z < N; z++) for (int64_t y = 0; y < N; y++) { float *q = m + (z / 4 * S + y / 4) * S; const uint8_t *v = w.v + (z * N + y) * N; for (int64_t x = 0; x < N; x++) q[x / 4] += v[x]; }
        double best = -2, c0 = 0;
        int at[3] = {0};
        for (int d = 0; d < 27; d++) {
            const int64_t a = d / 9 - 1, b = d / 3 % 3 - 1, c = d % 3 - 1;
            double k = 0, sx = 0, sy = 0, xx = 0, yy = 0, xy = 0;
            for (int64_t z = 2; z < S - 2; z++) for (int64_t y = 2; y < S - 2; y++) for (int64_t x = 2; x < S - 2; x++) {
                const double p = w.u[(z * S + y) * S + x], q = m[((z + a) * S + y + b) * S + x + c] / 64;
                k++, sx += p, sy += q, xx += p * p, yy += q * q, xy += p * q;
            }
            const double cc = (xy - sx * sy / k) / sqrt((xx - sx * sx / k) * (yy - sy * sy / k) + 1e-9);
            if (d == 13) c0 = cc;
            if (cc > best) best = cc, at[0] = (int)a, at[1] = (int)b, at[2] = (int)c;
        }
        bad += at[0] || at[1] || at[2];   /* (a mirror's own means of 8 voxels and its loss: r .86 to .98) */
        printf("window %d: %s, r %.4f in place, best %.4f at %d %d %d\n", i, atomic_load(&NFINE) > f0 ? "fine" : "enlarged", c0, best, at[0], at[1], at[2]);
    }
    printf("cube fine: %d windows, %d out of place; %.2f s a window\n", n, bad, tt / n);
    return bad > 0;
}
static int cmd_check(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: cube check CKPT LIST [--val-n 16] [--side 192]\n"), 2;
    VN = 16;
    if (strcmp(argv[2], "-")) netconf(argv[2]);
    opts(argc, argv, 4, &VN), load_list(argv[3], 1), valwins(1), ready(argv[2]);
    if (OUTDIR) mkdir(OUTDIR, 0755);
    validate(0, nullptr);
    return 0;
}
/* the figures of answers that are there already: no card, no net */
static int cmd_judge(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: cube judge LIST DIR|truth [--side 192]\n"), 2;
    int vn = 0;
    opts(argc, argv, 4, &vn), load_list(argv[2], 1);
    const int truth = !strcmp(argv[3], "truth"), nb = NB[1];
    const boxf *all = BL[1];
    int16_t *t = xm(2 * (size_t)H3);
    float *ph = xm(4 * (size_t)H3);
    double s[NJ] = {0}, d[NJ] = {0};
    win w = walloc(1);
    w.g = xm(3 * (size_t)H3), HARD = 0, SLO = SHI = 1;
    int n = 0;
    for (int i = 0; i < nb; i++) {
        double o[3];
        char p[1300];
        BL[1] = (boxf *)&all[i], NB[1] = 1;
        for (int a = 0; a < 3; a++) o[a] = (double)((all[i].n[a] - S) / 2);
        PLACE = o;
        if (make(&w, 1, 1, 0, 0)) { printf("left out (the axis in it, or nearly empty): %s\n", all[i].path); continue; }
        grain(w.u, w.n, (int64_t[]){H, H, H}, w.g);
        if (truth) memcpy(ph, w.t, 4 * (size_t)H3);
        else {
            snprintf(p, sizeof p, "%s/t%07d.bin", argv[3], i);
            FILE *f = fopen(p, "rb");
            if (!f || fread(t, 2, (size_t)H3, f) != (size_t)H3) die("no answer, or one of another --side:", p);
            fclose(f);
            for (int64_t j = 0; j < H3; j++) ph[j] = (float)t[j] / 2048;
        }
        judge(ph, &w, s), judge(nullptr, &w, d), n++;
    }
    if (!n) die("no windows to judge", nullptr);
    row(nullptr, 0, truth ? "truth" : "stored", s, d), row(nullptr, 0, "distance", d, nullptr);
    return 0;
}
/* a net's phase on the middle of every box of a list, as cube tiles writes it (the band and the papyrus, here how sure, in eight bits after it; then --phase's two maps), read from the box itself: with --fine from its 2.4 um view, which cube tiles does not know.
   Threads make the windows, two more than there are threads (.45 GB each with --fine); the card takes them in their order */
enum { MMOST = 34 };
static struct { int *k, *bad; double (*o)[3]; win w[MMOST]; int n, r; atomic_int next, taken, made[MMOST]; } MD;
static void *mworker(void *u)
{
    (void)u;
    for (int i; (i = atomic_fetch_add(&MD.next, 1)) < MD.n;) {
        while (i >= atomic_load(&MD.taken) + MD.r) usleep(500);
        LINE = MD.k[i], PLACE = MD.o[i], MD.bad[i] = make(&MD.w[i % MD.r], 1, 1, 0, 0), atomic_store(&MD.made[i % MD.r], i + 1);
    }
    return nullptr;
}
static int cmd_middle(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: cube middle CKPT LIST OUTDIR [--fine DIR] [--at FILE] [--threads 4] [options as check]\n"), 2;
    int vn = 0;
    netconf(argv[2]);
    const char *at = nullptr, *th = "4";
    JUDGED = 1, FKEEP = 3;   /* (a box of 384^3 has a view of 3.6 GB; the windows come box by box) */
    for (int i = 5; i + 1 < argc;) {
        const char **o = !strcmp(argv[i], "--fine") ? &FINE : !strcmp(argv[i], "--at") ? &at : !strcmp(argv[i], "--threads") ? &th : nullptr;
        if (!o) { i += 2; continue; }
        *o = argv[i + 1];
        for (int j = i; j + 2 < argc; j++) argv[j] = argv[j + 2];
        argc -= 2;
    }
    opts(argc, argv, 5, &vn), load_list(argv[3], 1), mkdir(argv[4], 0755), HARD = 0, SLO = SHI = 1;
    if (FINE) noisetab();
    const int nb = NB[1], T = atoi(th) < 1 ? 1 : atoi(th) > MMOST - 2 ? MMOST - 2 : atoi(th);
    const boxf *all = BL[1];
    FILE *fa = at ? fopen(at, "r") : nullptr;
    if (at && !fa) die("no such file:", at);
    for (int i = 0, k = 0;; i++, k++) {   /* k: the box; i: the window, one a box, or with --at a line `box z y x` each: the box's number in LIST from 0 and the window's first voxel in it */
        double o[3];
        if (fa) { if (fscanf(fa, "%d %lf %lf %lf", &k, o, o + 1, o + 2) != 4) break; if (k < 0 || k >= nb) die("--at: no such box", nullptr); }
        else if (k >= nb) break;
        else for (int a = 0; a < 3; a++) o[a] = (double)((all[k].n[a] - S) / 4 * 2);
        for (int a = 0; a < 3; a++) if (o[a] < 0 || o[a] + (double)S > (double)all[k].n[a]) die("--at: a window that leaves its box:", all[k].path);
        if (!(i & (i - 1)) || !i) {
            const size_t c = i ? 2 * (size_t)i : 1;
            MD.k = realloc(MD.k, c * sizeof *MD.k), MD.bad = realloc(MD.bad, c * sizeof *MD.bad), MD.o = realloc(MD.o, c * sizeof *MD.o);
            if (!MD.k || !MD.bad || !MD.o) die("out of memory", nullptr);
        }
        MD.k[i] = k, memcpy(MD.o[i], o, sizeof o), MD.n = i + 1;
    }
    if (fa) fclose(fa);
    ready(argv[2]);
    MD.r = T + 2;
    for (int i = 0; i < MD.r; i++) MD.w[i] = walloc(1);
    float *ph = xm(4 * (size_t)H3), *more = calloc((size_t)H3, 16);
    int16_t *q = xm(2 * (size_t)H3);
    uint8_t *qm = xm(4 * (size_t)H3);
    const size_t nm = (size_t)H3 * (PHASE > 0 ? 4 : 2);
    if (!more) die("out of memory", nullptr);
    pthread_t t[MMOST];
    for (int i = 0; i < T; i++) if (pthread_create(&t[i], nullptr, mworker, nullptr)) die("no thread", nullptr);
    nt fg;
    for (int i = 0; i < MD.n; i++) {
        const win *w = &MD.w[i % MD.r];
        double m = 0;
        char p[1300];
        while (atomic_load(&MD.made[i % MD.r]) != i + 1) usleep(200);
        if (MD.bad[i]) printf("no turns in it: %s\n", all[MD.k[i]].path), memset(ph, 0, 4 * (size_t)H3), memset(more, 0, 16 * (size_t)H3);
        else {
            nt_step_begin();
            const outs o = net(w->u, w->v, w->ms, w->cen, 1, &fg);
            nt_out(o.ph, ph), nt_out(o.band, more), nt_out(o.sheet, more + H3);
            if (PHASE > 0) nt_out(o.cs, more + 2 * H3);
            nt_step_end();
        }
        atomic_store(&MD.taken, i + 1);
        for (int64_t j = 0; j < H3; j++) m += ph[j];
        m = rint(m / (double)H3);
        for (int64_t j = 0; j < H3; j++) q[j] = (int16_t)lrintf(fminf(fmaxf(ph[j] - (float)m, -15.9f), 15.9f) * 2048);
        snprintf(p, sizeof p, "%s/t%07d.bin", argv[4], i);
        FILE *f = fopen(p, "wb");
        for (int64_t j = 0; j < 2 * H3; j++) qm[j] = (uint8_t)lrintf(255 / (1 + expf(-fminf(fmaxf(more[j], -20), 20)))), qm[2 * H3 + j] = (uint8_t)(int8_t)lrintf(127 * fminf(fmaxf(more[2 * H3 + j], -1), 1));
        if (!f || fwrite(q, 2, (size_t)H3, f) != (size_t)H3 || fwrite(qm, 1, nm, f) != nm || fclose(f)) die("cannot write", p);
    }
    for (int i = 0; i < T; i++) pthread_join(t[i], nullptr);
    printf("cube middle: %d %s, %lld with a fine view of their own\n", MD.n, at ? "windows" : "boxes", (long long)atomic_load(&NFINE));
    return 0;
}
static int cmd_part(int argc, char **argv)
{
    if (argc != 3) return fprintf(stderr, "usage: cube part LIST\n"), 2;
    load_list(argv[2], 1);
    for (int i = 0; i < NB[1]; i++) {
        const boxf *b = &BL[1][i];
        const double z[3] = {0}, t0 = now(), n = (double)(b->n[0] > b->n[1] ? b->n[0] > b->n[2] ? b->n[0] : b->n[2] : b->n[1] > b->n[2] ? b->n[1] : b->n[2]);
        if (b->scr) die("draw the boxes beforehand:", b->path);
        partmap(b), printf("%s: the grain lies %.3f off the sheet (mean of blocks), %.1f s\n", b->path, parting(b, z, n) / 1000, now() - t0), fflush(stdout);
    }
    return 0;
}
/* how far does it see? The middle of a window against the same with all voxels further than R from its middle taken from another window */
static int SOFT, BLANK;
static int cmd_field(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: cube field CKPT LIST [--val-n 4] [--side 192] [--soft 0] [--blank 0: 1: nothing there, in place of another box]\n"), 2;
    VN = 4;
    for (int i = 4; i + 1 < argc; i += 2) {
        int *o = !strcmp(argv[i], "--soft") ? &SOFT : !strcmp(argv[i], "--blank") ? &BLANK : nullptr;
        if (o) { *o = atoi(argv[i + 1]); for (int j = i; j + 2 < argc; j++) argv[j] = argv[j + 2]; argc -= 2, i -= 2; }
    }
    if (strcmp(argv[2], "-")) netconf(argv[2]);
    opts(argc, argv, 4, &VN);
    if (VN < 2) die("--val-n: 2 or more", nullptr);
    load_list(argv[3], 1), valwins(1), ready(argv[2]);
    uint8_t *u = nt_host_alloc((size_t)S3);
    float *p0 = xm(4 * (size_t)H3), *b0 = xm(4 * (size_t)H3), *p1 = xm(4 * (size_t)H3), *b1 = xm(4 * (size_t)H3);
    printf("what the middle 8 cells say when all beyond R voxels of the middle is another box's: rms change of the band's logit over its own spread; of the phase's steps 2 cells on, over their size, with the sign free in every cell (cell) and one sign for the middle (steps); and of the phase from the middle to 12 cells aside (24 voxels), turns; and right: of the pairs in the middle 24 voxels that are 12 apart and over .75 of a turn, the share told to half a turn\n   R  band   cell   steps  far    right\n");
    const int64_t c = H / 2;
    for (int64_t R = 8; R <= S / 2; R += R < 32 ? 8 : 16) {
        double e[4] = {0}, z[2] = {0}, r[2] = {0};
        for (int v = 0; v < VN; v++) {
            const win *w = &VW[v], *x = &VW[(v + 1) % VN];
            nt fg;
            nt_step_begin();
            outs o = net(w->u, w->v, w->ms, w->cen, 1, &fg);
            nt_out(o.ph, p0), nt_out(o.band, b0), nt_step_end();
            for (int64_t i = 0; i < S3; i++) {
                const int64_t d[3] = {llabs(2 * (i / (S * S)) + 1 - S), llabs(2 * (i / S % S) + 1 - S), llabs(2 * (i % S) + 1 - S)};
                const int64_t far = d[0] > d[1] ? (d[0] > d[2] ? d[0] : d[2]) : d[1] > d[2] ? d[1] : d[2];
                const double f = fmin(fmax((double)(far - 2 * R) / (2. * (double)SOFT + 1e-9), 0), 1);   /* --soft: the other box comes in over so many voxels, not at an edge */
                u[i] = (uint8_t)(w->u[i] + f * ((BLANK ? 0 : x->u[i]) - w->u[i]) + .5);
            }
            nt_step_begin(), o = net(u, nullptr, w->ms, w->cen, 1, &fg), nt_out(o.ph, p1), nt_out(o.band, b1), nt_step_end();
            double dot = 0, mb = 0, vb = 0;
            int64_t n = 0;
            for (int pass = 0; pass < 2; pass++) for (int64_t a = c - 4; a < c + 4; a++) for (int64_t b = c - 4; b < c + 4; b++) for (int64_t d = c - 4; d < c + 4; d++) {
                const int64_t i = (a * H + b) * H + d, st[3] = {H * H, H, 1};
                if (!pass) { n++, mb += b0[i]; for (int k = 0; k < 3; k++) dot += (p0[i + 2 * st[k]] - p0[i]) * (p1[i + 2 * st[k]] - p1[i]); continue; }
                const double sg = dot < 0 ? -1 : 1;   /* (the sign may turn: that is no error) */
                vb += pow(b0[i] - mb / (double)n, 2), e[0] += pow(b1[i] - b0[i], 2);
                double same = 0, turned = 0;
                for (int k = 0; k < 3; k++) { const double q = p0[i + 2 * st[k]] - p0[i], t = p1[i + 2 * st[k]] - p1[i]; same += (t - q) * (t - q), turned += (t + q) * (t + q); }
                e[3] += fmin(same, turned);
                for (int k = 0; k < 3; k++) {
                    const double q = p0[i + 2 * st[k]] - p0[i], f = p0[i + 12 * st[k]] - p0[i];
                    z[1] += q * q, e[1] += pow(sg * (p1[i + 2 * st[k]] - p1[i]) - q, 2), e[2] += pow(sg * (p1[i + 12 * st[k]] - p1[i]) - f, 2) / 3 / (double)n / VN;
                }
            }
            z[0] += vb;
            double td = 0;   /* the next sheet, against the truth */
            for (int pass = 0; pass < 2; pass++) for (int64_t a = c - 6; a < c + 6; a++) for (int64_t b = c - 6; b < c + 6; b++) for (int64_t d = c - 6; d < c + 6; d++) for (int k = 0; k < 3; k++) {
                const int64_t i = (a * H + b) * H + d, j = i + 6 * (k == 0 ? H * H : k == 1 ? H : 1);
                if ((k == 0 ? a : k == 1 ? b : d) >= c || !w->pap[i] || !w->pap[j]) continue;
                const double dt = w->t[j] - w->t[i], dp = p1[j] - p1[i];
                if (!pass) td += dp * dt; else if (fabs(dt) > .75) r[0]++, r[1] += fabs((td < 0 ? -dp : dp) - dt) < .5;
            }
        }
        printf("%4lld  %.3f  %.3f  %.3f  %.3f  %.3f\n", (long long)R, sqrt(e[0] / fmax(z[0], 1e-20)), sqrt(e[3] / fmax(z[1], 1e-20)), sqrt(e[1] / fmax(z[1], 1e-20)), sqrt(e[2]), r[1] / fmax(r[0], 1)), fflush(stdout);
    }
    return 0;
}
static void wr(const char *dir, const char *nm, const void *p, size_t n)
{
    char q[1200];
    snprintf(q, sizeof q, "%s/%s", dir, nm);
    FILE *f = fopen(q, "wb");
    if (!f || fwrite(p, 1, n, f) != n || fclose(f)) die("cannot write", q);
}
static int cmd_dump(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: cube dump LIST OUT [N] [--side 192]\n"), 2;
    int vn = 0, N = argc > 4 ? atoi(argv[4]) : 4;
    if (argc > 5) opts(argc, argv, 5, &vn);
    if (FINE) noisetab();
    load_list(argv[2], 0), mkdir(argv[3], 0755), NPOOL = ROUND, pool_start();
    win w = walloc(1);
    for (int i = 0; i < N; i++) {
        uint64_t r = SEED * 1000003 + (uint64_t)i * 7919;
        int k = 0;
        const double t0 = now();
        for (;; k++) { const uint64_t sd = rn(&r); VS = r; if (!make(&w, 0, sd, 1, 1)) break; if (k > 200) die("no windows with papyrus", nullptr); }
        double pa = 0, lo = 1e9, hi = -1e9, to = 0;
        for (int64_t j = 0; j < H3; j++) if (w.pap[j]) pa++, to += w.tch[j], lo = fmin(lo, w.t[j]), hi = fmax(hi, w.t[j]);
        printf("window %d: papyrus %.3f, touching %.3f of it, turns %.1f, price of the signs %.2f %.2f, %d draws thrown away, %.2f s\n", i, pa / (double)H3, to / fmax(pa, 1), hi - lo, w.pen[0], w.pen[1], k, now() - t0);
        char p[64];
#define DU(nm, f, sz) snprintf(p, sizeof p, "w%02d.%s", i, nm), wr(argv[3], p, w.f, (size_t)(sz))
        DU("ct.u8", u, S3), DU("t.f32", t, 4 * H3), DU("w.f32", w, 4 * H3), DU("tb.f32", tb, 4 * H3), DU("q.f32", q, 24 * H3), DU("n.i8", n, 3 * H3), DU("pap.u8", pap, H3), DU("tch.u8", tch, H3);
        if (WAY > 0) { DU("f.f32", f, 24 * H3); DU("wf.f32", wf, 4 * H3); }
        if (w.cen) DU("cen.f32", cen, 4 * CC);
        if (SELF) { const int64_t n = SELF * SELF * SELF, c = n / 512; views(&w, 0, r); DU("tu.u8", tu, n); DU("su.u8", su, n); DU("hid.u8", hid, c); DU("ti.i32", ti, 4 * c); DU("wh.f32", wh, 4 * c); DU("wv.f32", wv, 4 * c); DU("sms.f32", sms, 8); if (FINE) { DU("tv.u8", tv, 64 * n); DU("sv.u8", sv, 64 * n); } }
    }
    atomic_store(&STOP, 1), pool_stop();
    return 0;
}

/* does the student see what is hidden from it? A net with random weights answers for one window, for the same with other ground where it is hidden, and with other ground where it is shown: the first two must agree to the last bit */
static int cmd_leak(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: cube leak LIST --side N --self N [--fine DIR] [--w 32] [--att 6]\n"), 2;
    int vn = 0;
    opts(argc, argv, 3, &vn);
    if (!SELF || SELF > S || SELF % 16) die("--self: a multiple of 16 up to --side", nullptr);
    if (FINE) noisetab();
    load_list(argv[2], 0);
    win w = walloc(1);
    uint64_t r = SEED * 1000003;
    for (int k = 0;; k++) { const uint64_t sd = rn(&r); VS = r; if (!make(&w, 0, sd, 1, 1)) break; if (k > 200) die("no windows with papyrus", nullptr); }
    views(&w, 0, r);
    const int64_t N = SELF, D = N / 8, M = D * D * D, Z = 256;
    float *z[3];
    double d[2] = {0};
    for (int k = 0; k < 3; k++) {
        z[k] = xm(4 * (size_t)(M * Z));
        if (k) for (int f = 1; f <= (FINE ? 4 : 1); f += 3) for (int64_t i = 0; i < N * N * N * f * f * f; i++) {
            const int64_t n = N * f, c = i / (n * n) / (8 * f) * D * D + i / n % n / (8 * f) * D + i % n / (8 * f);
            if (w.hid[c] == (k == 1)) (f == 1 ? w.su : w.sv)[i] = (uint8_t)rn(&r);
        }
        nt fg;
        nt_step_begin(), nt_out(vec(netx(w.su, w.sv, w.sms, nullptr, 1, &fg, w.hid).c), z[k]), nt_step_end();
        for (int64_t i = 0; k && i < M * Z; i++) d[k - 1] = fmax(d[k - 1], fabs((double)z[k][i] - (double)z[k - 1][i]));
    }
    printf("other ground where it is hidden: the answers move by %g at most; where it is shown: by %g\n", d[0], d[1]);
    return d[0] != 0 || d[1] < 1e-3;
}

/* ---- tiles: the grid, the options and the files of max's src/wsm.c ---- */
/* orientation k = 8 perm + flips: dst's voxel (a, b, c) reads src: axis PERM[k / 8][i] of src runs with axis i of dst, backwards where src's axis is flipped; inv: the other way round */
static const int PERM6[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
#define ORIENT(NAME, TYPE)                                                                                                          \
static void NAME(const TYPE *src, TYPE *dst, int64_t N, int k, int inv)                                                             \
{                                                                                                                                   \
    if (!k) { memcpy(dst, src, sizeof *src * (size_t)(N * N * N)); return; }                                                        \
    const int64_t st[3] = {N * N, N, 1};                                                                                            \
    int64_t o = 0, d[3];                                                                                                            \
    for (int i = 0; i < 3; i++) {                                                                                                   \
        const int a = PERM6[k / 8][i], fl = k >> a & 1;                                                                             \
        d[i] = fl ? -st[a] : st[a];                                                                                                 \
        if (fl) o += st[a] * (N - 1);                                                                                               \
    }                                                                                                                               \
    for (int64_t a = 0, j = 0; a < N; a++) for (int64_t b = 0; b < N; b++) {                                                        \
        int64_t i = o + a * d[0] + b * d[1];                                                                                        \
        if (inv) for (int64_t c = 0; c < N; c++, i += d[2]) dst[i] = src[j++];                                                      \
        else for (int64_t c = 0; c < N; c++, i += d[2]) dst[j++] = src[i];                                                          \
    }                                                                                                                               \
}
ORIENT(orient_u8, uint8_t)
ORIENT(orient_f, float)
/* a cube of N^3 on a grid of M^3 over the same space, linear between voxels' middles */
#define RESAMPLE(NAME, TYPE, ROUND)                                                                                                 \
static void NAME(const TYPE *u, int64_t N, TYPE *o, int64_t M)                                                                      \
{                                                                                                                                   \
    int64_t j[512];                                                                                                                 \
    float t[512], *a = xm(4 * (size_t)(M * N)), *b = xm(4 * (size_t)(N * M * M));                                                    \
    for (int64_t i = 0; i < M; i++) { const double c = fmin(fmax(((double)i + .5) * (double)N / (double)M - .5, 0), (double)N - 1.001); j[i] = (int64_t)c, t[i] = (float)(c - (double)j[i]); }   \
    for (int64_t z = 0; z < N; z++) {                                                                                               \
        for (int64_t y = 0; y < N; y++) for (int64_t x = 0; x < M; x++) { const TYPE *q = u + (z * N + y) * N + j[x]; a[y * M + x] = (float)q[0] + t[x] * ((float)q[1] - (float)q[0]); }              \
        for (int64_t y = 0; y < M; y++) for (int64_t x = 0; x < M; x++) { const float *q = a + j[y] * M + x; b[(z * M + y) * M + x] = q[0] + t[y] * (q[M] - q[0]); }                                   \
    }                                                                                                                               \
    for (int64_t z = 0; z < M; z++) for (int64_t i = 0; i < M * M; i++) { const float *q = b + j[z] * M * M + i; o[z * M * M + i] = (TYPE)(q[0] + t[z] * (q[M * M] - q[0]) + ROUND); }                  \
    free(a), free(b);                                                                                                               \
}
RESAMPLE(resample_u8, uint8_t, .5f)
RESAMPLE(resample_f, float, 0)
enum { WRITERS = 4, SLOTS = 2 * WRITERS, MAXB = 16 };   /* (a writer has slots of its own: SLOTS a multiple of WRITERS) */
typedef struct { int64_t o[3], g[3], idx; int k; } tile;
typedef struct { int st, n; tile t[MAXB]; uint8_t *u, *bd, *fg, *v; float ms[2 * MAXB], *ph, *cen; } slot;   /* st: 0 free, 1 read, 2 run; n tiles, 0: the end */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    slot s[SLOTS];
    int fail, end, B, dry, sure;   /* end: no batch comes after those that are run */
    int64_t row;                   /* the batch whose rows are written next */
    int64_t P, Q, n[3], org[3], nt, nrun, nskip, nkeep;
    tile *t;
    nt_arr *arr;
    const uint8_t *crop;
    const char *dir;
    double minfg, ax[4];
    int told;                      /* --axis: where the scroll's middle runs, for a net trained with --centre */
    FILE *tsv[48];
} run;
static int wait_st(run *r, slot *s, int st)
{
    pthread_mutex_lock(&r->mu);
    while (s->st != st && !r->fail && !(st == 2 && r->end)) pthread_cond_wait(&r->cv, &r->mu);
    const int ok = !r->fail && s->st == st;
    pthread_mutex_unlock(&r->mu);
    return ok;
}
static void set_st(run *r, slot *s, int st)
{
    pthread_mutex_lock(&r->mu);
    if (st < 0) r->fail = 1; else s->st = st;
    pthread_cond_broadcast(&r->cv), pthread_mutex_unlock(&r->mu);
}
/* wait until it is batch j's turn (0: something failed); done: the next one's */
static int my_row(run *r, int64_t j, int done)
{
    pthread_mutex_lock(&r->mu);
    if (done) r->row = j + 1, pthread_cond_broadcast(&r->cv);
    else while (r->row != j && !r->fail) pthread_cond_wait(&r->cv, &r->mu);
    const int ok = !r->fail;
    pthread_mutex_unlock(&r->mu);
    return ok;
}
static void tpath(const run *r, const tile *t, char *p, size_t n)
{
    if (t->k) snprintf(p, n, "%s/t%02d/t%07lld.bin", r->dir, t->k, (long long)t->idx);
    else snprintf(p, n, "%s/t%07lld.bin", r->dir, (long long)t->idx);
}
static void trow(run *r, const tile *t)
{
    if (r->dry) return;
    fprintf(r->tsv[t->k], "%lld\t%lld\t%lld\t%lld\t%lld\t%lld\t%lld\n", (long long)t->idx, (long long)t->g[0], (long long)t->g[1], (long long)t->g[2], (long long)t->o[0], (long long)t->o[1], (long long)t->o[2]);
    fflush(r->tsv[t->k]);
}
static int kept(run *r, const tile *t)
{
    char p[1200];
    struct stat sb;
    tpath(r, t, p, sizeof p);
    if (r->dry || stat(p, &sb) || sb.st_size != 4 * r->Q * r->Q * r->Q) return 0;
    return r->nkeep++, trow(r, t), 1;
}
static int put_file(run *r, const tile *t, const int16_t *q, const uint8_t *b, const uint8_t *f)
{
    char p[1200], tmp[1210];
    const size_t n = (size_t)(r->Q * r->Q * r->Q);
    tpath(r, t, p, sizeof p), snprintf(tmp, sizeof tmp, "%s.tmp", p);
    FILE *o = fopen(tmp, "wb");
    if (!o || fwrite(q, 2, n, o) != n || fwrite(b, 1, n, o) != n || fwrite(f, 1, n, o) != n || fclose(o)) return 1;
    remove(p);
    return rename(tmp, p) != 0;
}
static int put(run *r, const tile *t, const int16_t *q, const uint8_t *b, const uint8_t *f) { return put_file(r, t, q, b, f) ? 1 : (trow(r, t), 0); }   /* (bignet's too) */
/* a net that has a 2.4 um view beside its picture gets the picture itself there, four times as large, as in training for a box without one */
static void enlarge(const uint8_t *u, uint8_t *out)
{
    uint8_t lut[256], *own = xm((size_t)S3 + 64);
    for (int i = 0; i < 256; i++) lut[i] = (uint8_t)i;
    memcpy(own, u, (size_t)S3), fineview(own, (int64_t[]){S, S, S}, (int[]){0, 1, 2}, (double[]){-.375, -.375, -.375}, (double[]){.25, .25, .25}, lut, 0, 1, 4 * S, out), free(own);
}
static void *reader(void *v)
{
    run *r = v;
    const int64_t P = r->P;   /* (P: what is read; S: what the net sees) */
    uint8_t *raw = xm((size_t)S3), *own = P == S ? raw : xm((size_t)(P * P * P));
    int64_t have = -1;
    double fgs = 0;
    float ms[2] = {0, 0};
    int k = 0, n = 0, sent = 0;
    for (int64_t i = 0; i < r->nt && !(r->dry && sent >= r->dry); i++) {
        const tile *t = r->t + i;
        slot *s = &r->s[k];
        if (!n && !wait_st(r, s, 0)) goto out;
        if (kept(r, t)) continue;
        if (have != t->idx) {
            if (r->arr) {
                if (nt_arr_read(r->arr, (int64_t[]){r->org[0] + t->o[0], r->org[1] + t->o[1], r->org[2] + t->o[2], P, P, P}, NT_D_U8, own)) { fprintf(stderr, "cube: read: %s\n", nt_data_error()), set_st(r, s, -1); goto out; }
            } else for (int64_t a = 0; a < P; a++) for (int64_t b = 0; b < P; b++) memcpy(own + (a * P + b) * P, r->crop + ((t->o[0] + a) * r->n[1] + t->o[1] + b) * r->n[2] + t->o[2], (size_t)P);
            if (P != S) resample_u8(own, P, raw, S);
            have = t->idx, fgs = stats(raw, S3, ms);
        }
        if (fgs <= r->minfg) { r->nskip++; continue; }
        orient_u8(raw, s->u + n * S3, S, t->k, 0);
        if (FINE) enlarge(s->u + n * S3, s->v + n * 64 * S3);
        if (s->cen && r->told) {
            const int *pm = PERM6[t->k / 8];
            centre_field(r->ax, (double)r->n[0], (double[]){(double)t->o[0], (double)t->o[1], (double)t->o[2]}, (double)P / (double)S, (t->k >> pm[0] & 1) | (t->k >> pm[1] & 1) << 1 | (t->k >> pm[2] & 1) << 2, pm, s->cen + n * CC);
        }
        s->ms[2 * n] = ms[0], s->ms[2 * n + 1] = ms[1], s->t[n++] = *t, sent++;
        if (n == r->B) s->n = n, set_st(r, s, 1), k = (k + 1) % SLOTS, n = 0;
    }
    if (n) r->s[k].n = n, set_st(r, &r->s[k], 1), k = (k + 1) % SLOTS;
    if (wait_st(r, &r->s[k], 0)) r->s[k].n = 0, set_st(r, &r->s[k], 1);
out:
    if (own != raw) free(own);
    return free(raw), nullptr;
}
/* the batches w, w + WRITERS, ..: a tile is .03 s of sines on one core, and a net of .015 s waited for a single writer half its time. The
   files are written as they come, the table's rows in the tiles' order */
typedef struct { run *r; int w; } wjob;
static void *writer(void *v)
{
    run *r = ((wjob *)v)->r;
    const int64_t Q = r->Q, Q3 = Q * Q * Q;
    float *ph = xm(4 * (size_t)H3), *phq = xm(4 * (size_t)Q3);
    uint8_t *bq = xm((size_t)Q3), *fq = xm((size_t)Q3), *b = xm((size_t)H3), *f = xm((size_t)H3);
    int16_t *q = xm(2 * (size_t)H3);
    for (int64_t j = ((wjob *)v)->w;; j += WRITERS) {
        slot *s = &r->s[j % SLOTS];
        if (!wait_st(r, s, 2) || !s->n) break;
        for (int i = 0; i < s->n; i++) {
            const tile *t = s->t + i;
            orient_f(s->ph + i * H3, ph, H, t->k, 1), orient_u8(s->bd + i * H3, b, H, t->k, 1), orient_u8(s->fg + i * H3, f, H, t->k, 1);
            double mc = 0, mx = 0, mm = 0, mw = 0;   /* whole turns on the sheets' middles: the band's mean phasor; and the phase about 0, which i16 wants */
            for (int64_t j = 0; j < H3; j++) if (f[j]) { const double w = b[j], a = 2 * M_PI * ph[j]; mc += w * cos(a), mx += w * sin(a), mm += ph[j], mw++; }
            const double c0 = atan2(mx, mc) / (2 * M_PI);
            const float c = (float)(c0 + rint(mm / (mw > 0 ? mw : 1) - c0));
            const float *po = ph;
            const uint8_t *bo = b, *fo = f;
            if (Q != H) resample_f(ph, H, phq, Q), resample_u8(b, H, bq, Q), resample_u8(f, H, fq, Q), po = phq, bo = bq, fo = fq;   /* (the mask's 0 and 1: 1 where half the cell or more) */
            for (int64_t j = 0; j < Q3; j++) q[j] = (int16_t)lrintf(fminf(fmaxf(po[j] - c, -15.9f), 15.9f) * 2048);
            if (!r->dry && put_file(r, t, q, bo, fo)) { fprintf(stderr, "cube: cannot write tile %lld\n", (long long)t->idx), set_st(r, s, -1); goto out; }
        }
        if (!my_row(r, j, 0)) break;
        for (int i = 0; i < s->n; i++) r->nrun++, trow(r, s->t + i);
        my_row(r, j, 1), set_st(r, s, 0);
    }
out:
    free(ph), free(q), free(b), free(f), free(phq), free(bq), free(fq);
    return nullptr;
}
static void launch(const run *r, slot *s)
{
    const int k2[3] = {2, 2, 2};
    nt fg;
    nt_step_begin();
    const outs o = net(s->u, s->v, s->ms, s->cen, r->B, &fg);
    nt b = nt_sigmoid(o.band), f = nt_cast(nt_gt(nt_avg_pool(fg, k2, k2, nullptr), nt_const(0)), NT_F32);
    if (r->sure) b = nt_mul(b, nt_sigmoid(o.sure));
    nt_out(o.ph, s->ph), nt_out_u8(nt_cast(nt_adds(nt_muls(nt_mul(b, f), 255), .5), NT_U8), s->bd), nt_out_u8(nt_cast(f, NT_U8), s->fg);
    nt_step_end_async();
}
static int grid(int64_t n, int64_t side, int64_t st, int64_t sh, int64_t *o)
{
    int c = 0;
    o[c++] = 0;
    for (int64_t p = sh ? sh : st; p < n - side; p += st) o[c++] = p;
    if (n > side) o[c++] = n - side + ((n - side) & 1 & (st % 2 == 0));   /* (even origins: half-resolution voxels meet; the last tile may read one plane past the box) */
    return c;
}
/* the true phase as tiles: each with a sign and a whole number of its own */
static int truth(run *r, const char *box)
{
    boxf b = {0};
    snprintf(b.path, sizeof b.path, "%s", box);
    const char *why = boxtxt(&b, 1);
    if (why) die(why, box);
    for (int a = 0; a < 3; a++) if (b.n[a] != r->n[a]) die("the box is of another size:", box);
    const int64_t Q = r->Q, Q3 = Q * Q * Q, e[3] = {Q, Q, Q}, nh[3] = {b.n[0] / 2, b.n[1] / 2, b.n[2] / 2};
    float *ph = xm(4 * (size_t)Q3), *T = xm(4 * (size_t)Q3);
    uint8_t *m = xm((size_t)Q3), *bd = xm((size_t)Q3), *f = xm((size_t)Q3), *ct = xm((size_t)(8 * Q3));
    int16_t *q = xm(2 * (size_t)Q3);
    int64_t axis = 0;
    for (int64_t i = 0; i < r->nt; i++) {
        const tile *t = r->t + i;
        if (kept(r, t)) continue;
        const int64_t o[3] = {t->o[0] / 2, t->o[1] / 2, t->o[2] / 2};
        rdbox(&b, "ph.f32", 4, nh, o, e, ph), rdbox(&b, "T.f32", 4, nh, o, e, T), rdbox(&b, "m.u8", 1, nh, o, e, m), rdbox(&b, "ct.u8", 1, b.n, t->o, (int64_t[]){2 * Q, 2 * Q, 2 * Q}, ct);
        axis += runon(ph, T, e);
        double mm = 0, n = 0;
        int64_t any = 0;
        for (int64_t j = 0; j < Q3; j++) {
            const int64_t z = j / (Q * Q), y = j / Q % Q, x = j % Q, v = ((2 * z * 2 * Q) + 2 * y) * 2 * Q + 2 * x, d = 2 * Q;
            const uint8_t *c = ct + v;
            f[j] = (c[0] | c[1] | c[d] | c[d + 1] | c[d * d] | c[d * d + 1] | c[d * d + d] | c[d * d + d + 1]) > 0, any += f[j];
            if (!isn(ph[j])) mm += ph[j], n++;
        }
        if ((double)any <= r->minfg * (double)Q3 || n == 0) { r->nskip++; continue; }
        uint64_t s = SEED * 77 + (uint64_t)t->idx * 7919;
        const float sg = rn(&s) & 1 ? 1 : -1, c = rintf((float)(mm / n)), of = (float)((int)(rn(&s) % 5) - 2);
        for (int64_t j = 0; j < Q3; j++) {
            const int has = !isn(ph[j]);
            const float fr = has ? ph[j] - rintf(ph[j]) : 0;
            q[j] = has ? (int16_t)lrintf(fminf(fmaxf(sg * (ph[j] - c) + of, -15.9f), 15.9f) * 2048) : 0;
            bd[j] = has && f[j] && m[j] & M_PAP && !(m[j] & (M_FLAKE | M_MISSING)) ? (uint8_t)lrintf(255 * expf(-(fr / .15f) * (fr / .15f))) : 0;
        }
        r->nrun++;
        if (put(r, t, q, bd, f)) die("cannot write into", r->dir);
    }
    printf("cube tiles: %lld tiles of the truth, %lld of them with the winding's axis; %lld kept, %lld nearly empty\n", (long long)r->nrun, (long long)axis, (long long)r->nkeep, (long long)r->nskip);
    return 0;
}
static int cmd_tiles(int argc, char **argv)
{
    if (argc < 8) return fprintf(stderr, "usage: cube tiles CKPT SRC NZ NY NX OUTDIR [options]: the head of src/cube.c\n"), 2;
    static run r = {.B = 1, .minfg = .001};
    r.dir = argv[7];
    int64_t ov = 38, sh[3] = {0}, za = 0, zb = 1 << 30, sd = 192;
    for (int j = 0; j < 3; j++) r.n[j] = atoll(argv[4 + j]);
    int ks[48] = {0}, nk = 1;
    const char *only = nullptr;
    for (int i = 8; i < argc; i += 2) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        long long q[3];
        if (!v) die("no value for", a);
        if (!strcmp(a, "--side")) sd = atoll(v);
        else if (!strcmp(a, "--mag")) r.P = atoll(v);
        else if (!strcmp(a, "--only")) only = v;
        else if (!strcmp(a, "--overlap")) ov = atoll(v);
        else if (!strcmp(a, "--batch")) r.B = atoi(v);
        else if (!strcmp(a, "--sure")) r.sure = atoi(v);
        else if (!strcmp(a, "--minfg")) r.minfg = atof(v);
        else if (!strcmp(a, "--dry")) r.dry = atoi(v);
        else if (!strcmp(a, "--org") && sscanf(v, "%lld,%lld,%lld", q, q + 1, q + 2) == 3) for (int j = 0; j < 3; j++) r.org[j] = q[j];
        else if (!strcmp(a, "--shift") && sscanf(v, "%lld,%lld,%lld", q, q + 1, q + 2) == 3) for (int j = 0; j < 3; j++) sh[j] = q[j];
        else if (!strcmp(a, "--axis") && sscanf(v, "%lf,%lf,%lf,%lf", r.ax, r.ax + 1, r.ax + 2, r.ax + 3) == 4) r.told = 1;
        else if (!strcmp(a, "--zt") && sscanf(v, "%lld,%lld", q, q + 1) == 2) za = q[0], zb = q[1];
        else if (!strcmp(a, "--tta")) {
            nk = 0;
            for (const char *c = v; *c;) {
                char *e;
                long l = strtol(c, &e, 10), h = l;
                if (*e == '-') h = strtol(e + 1, &e, 10);
                if (e == c || l < 0 || h > 47 || nk + h - l >= 48) die("--tta", v);
                for (; l <= h; l++) ks[nk++] = (int)l;
                c = *e == ',' ? e + 1 : e;
            }
        } else die("option", a);
    }
    side(sd);
    if (!r.P) r.P = S;
    r.Q = r.P / 2;
    const int64_t P = r.P, st = P - ov;
    if (P % 2 || P > S || P < 32) die("--mag: even, 32 .. --side", nullptr);
    if (st <= 0 || r.B < 1 || r.B > MAXB || r.n[0] < P || r.n[1] < P || r.n[2] < P) die("the side must fit the box, the batch 1..16", nullptr);
    for (int a = 0; a < 3; a++) if (sh[a] < 0 || sh[a] >= st || sh[a] % 2) die("--shift: even, 0 .. side - overlap - 1", nullptr);
    const int tr = !strcmp(argv[2], "truth");
    if (tr && (nk > 1 || ks[0] || r.dry || r.n[0] % 2 || r.n[1] % 2 || r.n[2] % 2)) die("truth: a box of even sides, one orientation", nullptr);
    struct stat sb;
    if (tr) ;
    else if (!stat(argv[3], &sb) && S_ISDIR(sb.st_mode)) {
        if (!(r.arr = nt_arr_open(argv[3]))) die(nt_data_error(), argv[3]);
        nt_arr_cache(r.arr, 6ll << 30);
    } else {
        /* (a plane, row and column of zeros more: grid's last tile) */
        FILE *f = fopen(argv[3], "rb");
        const int64_t *n = r.n, N[3] = {n[0] + 1, n[1] + 1, n[2] + 1};
        uint8_t *crop;
        if (!f || !(crop = calloc((size_t)(N[0] * N[1]), (size_t)N[2]))) die("cannot read", argv[3]);
        for (int64_t z = 0; z < n[0]; z++) for (int64_t y = 0; y < n[1]; y++) if (fread(crop + (z * N[1] + y) * N[2], 1, (size_t)n[2], f) != (size_t)n[2]) die("short:", argv[3]);
        fclose(f), r.crop = crop;
    }
    static int64_t og[3][4096];
    int no[3];
    for (int a = 0; a < 3; a++) { if (r.n[a] / st > 4000) die("too many tiles", nullptr); no[a] = grid(r.n[a], P, st, sh[a], og[a]); }
    if (zb > no[0]) zb = no[0];
    uint8_t *want = nullptr;
    const int64_t all = (int64_t)no[0] * no[1] * no[2];
    if (only) {
        FILE *f = fopen(only, "r");
        long long q;
        char l[256];
        if (!f || !(want = calloc((size_t)all, 1))) die("cannot read", only);
        while (fgets(l, sizeof l, f)) if (sscanf(l, "%lld", &q) == 1 && q >= 0 && q < all) want[q] = 1;
        fclose(f);
    }
    r.t = xm(sizeof *r.t * (size_t)((zb > za ? zb - za : 0) * no[1] * no[2] * nk));
    for (int64_t z = za; z < zb; z++) for (int y = 0; y < no[1]; y++) for (int x = 0; x < no[2]; x++) for (int k = 0; k < nk; k++)
        if (!want || want[(z * no[1] + y) * no[2] + x]) r.t[r.nt++] = (tile){.o = {og[0][z], og[1][y], og[2][x]}, .g = {z, y, x}, .idx = (z * no[1] + y) * no[2] + x, .k = ks[k]};
    char p[1200];
    if (!r.dry) {
        mkdir(argv[7], 0755);
        for (int k = 0; k < nk; k++) {
            if (ks[k]) snprintf(p, sizeof p, "%s/t%02d", argv[7], ks[k]), mkdir(p, 0755);
            else snprintf(p, sizeof p, "%s", argv[7]);
            snprintf(p + strlen(p), sizeof p - strlen(p), "/tiles-z%03lld-%03lld.tsv", (long long)za, (long long)zb);
            if (!(r.tsv[ks[k]] = fopen(p, "w"))) die("cannot write", p);
            fprintf(r.tsv[ks[k]], "# idx gz gy gx oz oy ox (side %lld, overlap %lld, crop %lld %lld %lld, org %lld %lld %lld, i16)\n", (long long)P, (long long)ov, (long long)r.n[0], (long long)r.n[1], (long long)r.n[2],
                    (long long)r.org[0], (long long)r.org[1], (long long)r.org[2]);
        }
    }
    int rc = 0;
    if (tr) rc = truth(&r, argv[3]);
    else {
        netconf(argv[2]);
        if (r.crop) for (int a = 0; a < 3; a++) r.n[a]++;
        {   /* (the net built and loaded at this batch) */
            uint8_t *u = nt_host_alloc((size_t)(r.B * S3)), *fv = FINE ? nt_host_alloc((size_t)(r.B * 64 * S3)) : nullptr;
            float ms[2 * MAXB] = {0}, *sink = xm(4 * (size_t)(r.B * H3)), *cn = calloc((size_t)(r.B * CC), 4);
            nt fg;
            memset(u, 0, (size_t)(r.B * S3));
            if (fv) memset(fv, 0, (size_t)(r.B * 64 * S3)), noisetab();
            nt_step_begin(), nt_out(net(u, fv, ms, cn, r.B, &fg).ph, sink), netload(argv[2]), nt_step_end(), free(sink), free(cn), nt_host_free(u);
            if (fv) nt_host_free(fv);
        }
        pthread_mutex_init(&r.mu, nullptr), pthread_cond_init(&r.cv, nullptr);
        for (int k = 0; k < SLOTS; k++) {
            slot *s = &r.s[k];
            s->u = nt_host_alloc((size_t)(r.B * S3)), s->ph = nt_host_alloc(4 * (size_t)(r.B * H3)), s->bd = nt_host_alloc((size_t)(r.B * H3)), s->fg = nt_host_alloc((size_t)(r.B * H3)), s->cen = CENTRE ? calloc((size_t)(r.B * CC), 4) : nullptr;
            memset(s->u, 0, (size_t)(r.B * S3));
            if (FINE) s->v = nt_host_alloc((size_t)(r.B * 64 * S3)), memset(s->v, 0, (size_t)(r.B * 64 * S3));
        }
        pthread_t rt, wt[WRITERS];
        wjob wj[WRITERS];
        if (pthread_create(&rt, nullptr, reader, &r)) die("no thread", nullptr);
        for (int w = 0; w < WRITERS; w++) { wj[w] = (wjob){&r, w}; if (pthread_create(&wt[w], nullptr, writer, &wj[w])) die("no thread", nullptr); }
        double t1 = 0;
        int64_t steps = 0;
        slot *fly = nullptr;
        for (int k = 0;; k = (k + 1) % SLOTS) {
            slot *s = &r.s[k];
            if (!wait_st(&r, s, 1)) break;
            if (s->n) launch(&r, s); else nt_sync();
            if (fly) { nt_out_u8_done(fly->bd), nt_out_u8_done(fly->fg), set_st(&r, fly, 2); if (++steps == 1) t1 = now(); }   /* (the first step compiles) */
            fly = s->n ? s : nullptr;
            if (!s->n) { pthread_mutex_lock(&r.mu), r.end = 1, pthread_cond_broadcast(&r.cv), pthread_mutex_unlock(&r.mu); break; }
        }
        const double t2 = now();
        pthread_join(rt, nullptr);
        for (int w = 0; w < WRITERS; w++) pthread_join(wt[w], nullptr);
        if (r.fail) return 1;
        printf("cube tiles: %lld tiles run, %lld kept, %lld nearly empty; %.3f s a tile after the first step\n", (long long)r.nrun, (long long)r.nkeep, (long long)r.nskip, steps > 1 ? (t2 - t1) / (double)((steps - 1) * r.B) : 0);
    }
    for (int k = 0; k < 48; k++) if (r.tsv[k]) { const int bad = ferror(r.tsv[k]); if (fclose(r.tsv[k]) || bad) die("cannot write all of a table: is the disk full?", nullptr); }
    return rc;
}
/* ---- the 2.4 um view joins a net that has learnt without it ---- */
static void once(void)   /* the net built, so that its parameters are there */
{
    uint8_t *u = calloc((size_t)S3, 1);
    const float ms[2] = {0};
    float *sink = xm(4 * (size_t)H3), *cen = calloc((size_t)CC, sizeof *cen);
    nt fg;
    nt_step_begin(), nt_out(net(u, nullptr, ms, cen, 1, &fg).ph, sink), nt_step_end(), free(sink), free(cen), free(u);
}
static int cmd_grow(int argc, char **argv)
{
    const int lean = argc == 6 && !strcmp(argv[4], "--fine-lean") && !strcmp(argv[5], "1");
    if (argc != 4 && !lean) return fprintf(stderr, "usage: cube grow OUT.nwc CKPT [--fine-lean 1]\n"), 2;
    const char *const in = argv[3];
    struct stat sb;
    netconf(in);
    if (FINE) die("it has the maps for --fine:", in);
    side(64), once();   /* (no weight's size depends on the window's) */
    for (int j = 0; j < NR; j++) { float *h = xm(4 * (size_t)nt_numel(REG[j].p)); for (int64_t q = 0; q < nt_numel(REG[j].p); q++) h[q] = NAN; nt_param_set(REG[j].p, h), free(h); }
    if (stat(in, &sb) || nt_load(in)) die("cannot load", in);
    const int n = NR;
    struct { char *nm; float *v; int64_t n; } *W = xm(sizeof *W * (size_t)n);
    for (int j = 0; j < n; j++) {
        W[j].nm = REG[j].nm, W[j].n = nt_numel(REG[j].p), W[j].v = xm(4 * (size_t)W[j].n), nt_param_get(REG[j].p, W[j].v);
        for (int64_t q = 0; q < W[j].n; q++) if (!isfinite(W[j].v[q])) die("lacks weights:", in);
    }
    nt_free_all(), NR = 0, FINE = "", FLEAN = lean, once();
    int same = 0, wide = 0;
    for (int j = 0; j < NR; j++) {
        const nt p = REG[j].p;
        int k = 0;
        while (k < n && strcmp(W[k].nm, REG[j].nm)) k++;
        if (k == n) continue;   /* (the view's own maps: random) */
        if (nt_numel(p) == W[k].n) { nt_param_set(p, W[k].v), same++; continue; }
        if (strcmp(REG[j].nm, "in.w")) die("another size:", REG[j].nm);   /* [out][in][3^3]: the picture's channels come first, then the view's */
        const int64_t co = nt_dim(p, 0), a = nt_numel(p) / co, b = W[k].n / co;
        float *h = calloc((size_t)nt_numel(p), sizeof *h);
        for (int64_t c = 0; c < co; c++) memcpy(h + c * a, W[k].v + c * b, 4 * (size_t)b);
        nt_param_set(p, h), free(h), wide++;
    }
    if (same + wide != n || wide != 1) die("not every weight found its place:", in);
    if (nt_save(argv[2])) die("cannot write", argv[2]);
    char p[1200], q[1200], l[4096];
    for (int i = 0; i < 2; i++) { char *o = i ? q : p; snprintf(o, 1200, "%s", argv[2 + i]); char *e = strrchr(o, '/'); snprintf(e ? e + 1 : o, 16, "net.txt"); }
    FILE *f = fopen(q, "r");
    const size_t len = f ? fread(l, 1, sizeof l, f) : 0;
    if (f) fclose(f);
    if (!(f = fopen(p, "w")) || fprintf(f, "fine 1\n%s", lean ? "finelean 1\n" : "") < 0 || fwrite(l, 1, len, f) != len || fclose(f)) die("cannot write", p);
    return printf("%s: %d arrays of %s and %d new ones for the view at 2.4 um\n", argv[2], n, in, NR - n), 0;
}

/* ---- the mean of several saves ---- */
static int cmd_mean(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: cube mean OUT.nwc CKPT CKPT ..\n"), 2;
    const int k = argc - 3;
    for (int i = 0; i < k; i++) {   /* (nt_load would take a net of other sizes for as far as the names go) */
        const int a[4] = {WID, ATT, CELL, BRIDGE};
        const double y = WAY;
        netconf(argv[3 + i]);
        if (i && (a[0] != WID || a[1] != ATT || a[2] != CELL || a[3] != BRIDGE || y != WAY)) die("not of the same sizes as the first:", argv[3 + i]);
    }
    side(64);   /* (no weight's size depends on the window's) */
    uint8_t *u = calloc((size_t)S3, 1);
    const float ms[2] = {0};
    float *sink = xm(4 * (size_t)H3);
    nt fg;
    nt_step_begin(), nt_out(net(u, nullptr, ms, nullptr, 1, &fg).ph, sink), nt_step_end(), free(sink);
    int64_t np = 0;
    double **m = xm(sizeof *m * (size_t)NR), sz = 0, *d = calloc((size_t)k, sizeof *d);
    float **v = xm(sizeof *v * (size_t)(NR * k));
    for (int j = 0; j < NR; j++) m[j] = calloc((size_t)nt_numel(REG[j].p), sizeof **m), np += nt_numel(REG[j].p);
    for (int i = 0; i < k; i++) {
        struct stat sb;
        for (int j = 0; j < NR; j++) { float *h = xm(4 * (size_t)nt_numel(REG[j].p)); for (int64_t q = 0; q < nt_numel(REG[j].p); q++) h[q] = NAN; nt_param_set(REG[j].p, h), free(h); }
        if (stat(argv[3 + i], &sb) || nt_load(argv[3 + i])) die("cannot load", argv[3 + i]);
        for (int j = 0; j < NR; j++) {
            const int64_t n = nt_numel(REG[j].p);
            float *h = v[i * NR + j] = xm(4 * (size_t)n);
            nt_param_get(REG[j].p, h);
            for (int64_t q = 0; q < n; q++) { if (!isfinite(h[q])) die("lacks weights:", argv[3 + i]); m[j][q] += (double)h[q] / k; }
        }
    }
    for (int j = 0; j < NR; j++) {
        const int64_t n = nt_numel(REG[j].p);
        float *h = xm(4 * (size_t)n);
        for (int64_t q = 0; q < n; q++) { h[q] = (float)m[j][q], sz += m[j][q] * m[j][q]; for (int i = 0; i < k; i++) d[i] += ((double)v[i * NR + j][q] - m[j][q]) * ((double)v[i * NR + j][q] - m[j][q]); }
        nt_param_set(REG[j].p, h), free(h);
    }
    if (nt_save(argv[2])) die("cannot write", argv[2]);
    char p[1200], q[1200], l[4096];
    for (int i = 0; i < 2; i++) { char *o = i ? q : p; snprintf(o, 1200, "%s", argv[2 + i]); char *e = strrchr(o, '/'); snprintf(e ? e + 1 : o, 16, "net.txt"); }
    FILE *f = fopen(q, "r");
    size_t len = f ? fread(l, 1, sizeof l, f) : 0;
    if (f) fclose(f);
    if (!(f = fopen(p, "w")) || fwrite(l, 1, len, f) != len || fprintf(f, "mean of %d saves\n", k) < 0 || fclose(f)) die("cannot write", p);
    printf("%s: the mean of %d nets, %d tensors, %.2f M numbers; each net's distance from it, over its length:", argv[2], k, NR, (double)np * 1e-6);
    for (int i = 0; i < k; i++) printf(" %.4f", sqrt(d[i] / (sz + 1e-30)));
    return printf("\n"), 0;
}

int main(int argc, char **argv)
{
    const char *c = argc > 1 ? argv[1] : "";
    setenv("NWC_PREC", "auto", 0);
    if (!strcmp(c, "train")) {
        setenv("NWC_NORM_BWD", "2", 0);   /* (the norms' gradients from two sums a channel: 4 % of the step; nwc's default is slower, for plans under tight memory) */
        const char *const p = getenv("NWC_PREC");
        if (strcmp(p ? p : "", "f32")) setenv("NWC_STORE_BF16", "5", 0);   /* (maps of 5 MB and more in bf16: 12 % of the step on an RTX 3090, 2.7 GB of maps instead of 4.6; docs/formats.md, the last rule. 0: all in f32 as before) */
        return cmd_train(argc, argv);
    }
    if (!strcmp(c, "fine")) return cmd_fine(argc, argv);
    if (!strcmp(c, "middle")) return cmd_middle(argc, argv);
    if (!strcmp(c, "check")) return cmd_check(argc, argv);
    if (!strcmp(c, "judge")) return cmd_judge(argc, argv);
    if (!strcmp(c, "part")) return cmd_part(argc, argv);
    if (!strcmp(c, "field")) return cmd_field(argc, argv);
    if (!strcmp(c, "dump")) return cmd_dump(argc, argv);
    if (!strcmp(c, "leak")) return cmd_leak(argc, argv);
    if (!strcmp(c, "tiles")) return cmd_tiles(argc, argv);
    if (!strcmp(c, "mean")) return cmd_mean(argc, argv);
    if (!strcmp(c, "grow")) return cmd_grow(argc, argv);
    return fprintf(stderr, "usage: cube train|check|judge|part|field|dump|tiles|mean|grow ... (the head of src/cube.c)\n"), 2;
}
