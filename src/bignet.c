/* bignet: the cube net with a large window. It takes the boxes, gives the answers and writes the tile files of src/cube.c, whose loader, checks and scores it uses (it includes that file); what differs is the net, what
   it is asked for, and the test of whether it needs what it sees. docs/bignet.md.

     bignet train LIST OUT [--val LIST] [--side 512] [--batch 1] [--steps 20000] [--lr 4e-4] [--warmup 200] [--minutes M] [--w 16,64,128,192,320] [--enc 0,1,2,2,2] [--dec 0,1,1,1] [--att 8] [--attw 384] [--rb 0]
        [--hot .08] [--hotw 2] [--cut .2] [--far 1] [--scale .9,1.25] [--hard 0] [--touch 2] [--gap .2] [--circ .2] [--perm 1] [--grey 1] [--val-n 4] [--val-every 1000] [--save 500] [--workers 6] [--serve 1] [--watch N: the maps', gradients' and weights' sizes every N steps, watch.tsv] [--flat F: stop, exit 4, when the turns' loss over --flat-steps (500) is still over F of a constant answer's, from three times as many steps on] [--norms 0: 1, a cellnorm in front of every change of level on the way up; 2, one and a silu after the first layer; 4, one behind the attention; their sum] [--keep 1: at --cell 4 a window made serves so many steps, turned about] [--until N: stop there, the learning rate still that of --steps] [--seed 1] [--fixed N]
        w: channels at 1/2, 1/4 ..; enc, dec: residual blocks a level on the way in and out; att: attention blocks over all of the coarsest cells; rb: plain residual blocks in their place
        hot: the share of a window made unreadable in blobs (blanked, blurred, fused) where only the surroundings give the turn, hotw: what such a cell counts; cut: windows with a side cut off; far: what pairs over 80 voxels apart count
        serve: each window drawn is used in so many steps, 8 steps apart, turned and mirrored another way each time (where drawing is slower than the card)
        LIST, OUT as cube train; --pool, --fresh, --round too. A folder for LIST is a stream of boxes ([--uses 2] [--least 8]); with it [--mix L1,L2,L3] [--mixs .3,0,0]: so many of the crops come from these lists, whose boxes stay where they are, packed or not
        --cell 4: for scans at 2.4 um, labels and answers in cells of 9.6; windows made on the card (src/grid24.h), boxes as folders drawn with `render --cell 4` or packed (src/boxpack.c). Its defaults: --um 2.4 --w 8,16,64,128,192,320
        --enc 0,0,1,2,2,2 --dec 0,0,1,1,1 --scale 1,1; and [--slots 6] batches of crops at hand, each serving --serve steps, never twice alike; [--hotr 154,768] half axes of the unreadable places, um; [--look 256 --lookum 19.2] a wide look
        [--inb 0] the size (rms) of a new net's random biases in its first layer (with --near and no value: .1): with none, empty cells make the largest gradients of all
        [--way 0] .5: it learns the way the layer's fibres run as well (f f', on papyrus), by a head that only training uses: in pressed papyrus, where the lines between sheets are gone, the layers' changing direction is what is left to count by
        [--near 0] a share of the windows whose scan is seen, and learnt from, only within a random distance, [--nearr 250,0] um (0: up to half the window), of a random place; beyond it another box or nothing: against a net that lays one rate of turns down everywhere
        To grow a net: copy its last.nwc into a new OUT and train on with a larger --side and --steps
        [--from NET --start S]: begins with NET's weights alone, a new optimiser, its steps counted from S (past what is only for a net from nothing); a wider net: tools/widen.py
        [--fall S,F]: the rate falls from --lr at step S to F of it at --steps, half a cosine (0,.02): for a stage that goes on from an older net
     bignet check CKPT LIST [--side 512] [--val-n 4]        the figures of a net
     bignet mean OUT NET NET ..       the mean of several saves' weights (OUT's folder needs its net.txt)
     bignet window CKPT LIST OUT.tsv [--sides 128,192,256,384,512] [--outer 512] [--empty 1] [--n 16] [--rad 32,64]      does the window help? the same middle 96^3 voxels scored in windows of growing side round them: as they are, made unreadable in
        a ball of radius rad (blank, blur, fuse), and at the most crushed places of the boxes; a row a window, for tools/bigscore.py. A net is only itself at the side it was trained at:
        compare nets trained at several, each run at its own (--sides), all with one --outer: the places, the marks and the greys' standard are then the same.
        --empty 1: the net always sees the outer window, emptied outside the middle side^3. --split A,B: rows more for the pairs where the true way from turn to turn is under A um (pressed), between, and over B (loose). --from K: windows K to n - 1 alone
        --uneven F: the same against the window's own mean way: narrower than 1 - F of it, even, wider than 1 + F. --mid N: score the middle N cells a side only. --rad 0: no unreadable places. --turns 1: rows more, "net, even": its answer in each window multiplied to as many turns as there are. (A net that counts sheets keeps its middle when --empty 1 takes the rest away)
     [--out 1]: the net is told the way outwards, from a line `axis Y0 X0 Y1 X1` in box.txt (src/grid24.h), and its turns must rise that way; --outsign 0: told, but it may count either way; --outj UM: how far the axis is moved at random (1500). A net from nothing does not learn while a way is asked of it: first without, then --from. tiles: --axis Y0,X0,Y1,X1
     bignet far CKPT LIST OUT.tsv [--side 512] [--n 8] [--rad 48]     the same middle when all beyond R is another box's, a smoothed copy, or nothing: how much its answer changes, and how right it stays
     bignet hard LIST [--side 224]     where plain distance fails in each box, by the truth alone: the middle 96^3, of all in the window, in which it gets the most next sheets wrong, a line each: share wrong, pairs, crushed share, the middle in mm (Z,Y,X), the box
        (render boxes round the worst of them to test nets on)
     bignet tiles CKPT SRC NZ NY NX OUTDIR [--side 512] [--tile 192] [--margin 64] [--org Z,Y,X] [--overlap 38] [--shift Z,Y,X] [--tta LIST] [--minfg .001] [--zt A,B] [--at PLACES] [--only FILE] [--sure 0|1]
        [--um U]: the scan's voxel, for a net of --cell 4: brought to the net's own; [--cells C]: a tile's cells, in the scan's voxels (4 for a 2.4 um scan, 2 for one of 8 to 9.6)
        the grid and files of `cube tiles` at --side TILE; the net sees windows of SIDE that hold several tiles, margin voxels from the window's faces except at the box's; what lies outside the box is empty
        --at PLACES: instead of a grid, one tile of --tile about each line's Z Y X (voxels of the box), in the middle of a window of its own; tile i for line i
     bignet enlarge COARSE FINE     one place drawn twice: COARSE at a coarser scan's voxel (its picture and `see`), a little larger; FINE at 2.4 um, labels alone (`render --cell 4 --ct 0`). FINE gets COARSE's picture, brought to its
        voxel as --um brings a real scan, and its `see` where that is lower. tools/coarse.py does all of it for a list. enlarge --check: the same bytes as on the net's own way
     bignet plan [train's options] [--infer 1]              the memory plan of a step (with MCUDA_DRY=1 no GPU is touched) */
#define main cube_main
#include "cube.c"
#undef main
#include "up24.h"
#include "boxpack.h"

/* ---- the net ---- */
static int CE = 2, OL;   /* a cell of the labels and the answer, voxels; the level it comes from: 1 / 2, 1 / 4 .. */
static int LV = 5, EW[8] = {16, 64, 128, 192, 320}, EN[8] = {0, 1, 2, 2, 2}, DE[8] = {0, 1, 1, 1}, ATW = 384, RB, NORMS = 5;   /* NORMS: 1, the way up has a cellnorm in front of every change of level; 2, the first layer one and a silu too; 4, the tokens one before they join the cells */
static void bside(int64_t s) { if (s < 1 << LV || s % (1 << LV) || s > 1536) die("--side: a multiple of 2^levels, up to 1536", nullptr); S = s, H = s / CE, H3 = H * H * H, S3 = S * S * S; }
static int ints(const char *s, int *o, int m) { int n = 0; for (char *e; *s && n < m; s = *e ? e + 1 : e) { o[n++] = (int)strtol(s, &e, 10); if (e == s) die("not a list of numbers:", s); } return n; }
/* --watch N: every Nth step the size (rms) and the mean of the maps between the layers, for watch.tsv */
enum { NW = 96 };
static struct { char nm[24]; nt v, m; } WM[NW];
static int NWM = -1;   /* -1: not looking */
static nt look_(nt x, const char *nm, int l) { if (NWM >= 0 && NWM < NW) snprintf(WM[NWM].nm, sizeof WM->nm, l < 0 ? "%s" : "%s%d", nm, l), WM[NWM].m = nt_mean_all(nt_detach(x)), WM[NWM++].v = nt_sqrt(nt_mean_all(nt_square(nt_detach(x)))); return x; }
static char OFF[24];   /* `parts`: this part of the net is taken out */
static int isoff(const char *nm, int l) { char b[24]; return OFF[0] && (snprintf(b, sizeof b, l < 0 ? "%s" : "%s%d", nm, l), !strcmp(b, OFF)); }
static nt gone(nt x, const char *nm, int l) { return isoff(nm, l) ? nt_muls(x, 0) : x; }
static nt cellnorm(nt x, const char *n)   /* a cell by its own channels: nothing in the net depends on the window's size */
{
    const int64_t c = nt_dim(x, 1), sh[5] = {1, c, 1, 1, 1};
    x = nt_mul(x, nt_rsqrt(nt_adds(nt_mean(nt_square(x), 2u, 1), 1e-5)));
    return nt_add(nt_mul(x, nt_reshape(par(1, &c, I_ONE, 0, "%s.g", n), 5, sh)), nt_reshape(par(1, &c, I_ZERO, 0, "%s.c", n), 5, sh));
}
static nt rblock(nt x, const char *n)
{
    const int64_t c = nt_dim(x, 1);
    nt h = nt_silu(cellnorm(conv(x, J(n, "a"), c, 3, 1, 0, 1), J(n, "an")));
    return nt_silu(nt_add(cellnorm(conv(h, J(n, "z"), c, 3, 1, 0, 1), J(n, "zn")), x));
}
static nt blocks(nt x, const char *a, int l, int n) { char s[32]; for (int k = 0; k < n; k++) snprintf(s, sizeof s, "%s%d.%d", a, l, k), x = rblock(x, s); return x; }
typedef struct { nt x, fg; } fold;   /* a view standardised and its voxels > 0, each [B][8][S / 2]^3: the net's input */
static fold folded(const uint8_t *u, const float *ms, int64_t B, int64_t W)
{
    nt m = nt_reshape(nt_input(NT_F32, 2, (int64_t[]){B, 2}, ms), 5, (int64_t[]){B, 2, 1, 1, 1}), v = nt_cast(nt_pixel_unshuffle(nt_input_ref(NT_U8, 5, (int64_t[]){B, 1, W, W, W}, u), (int[]){2, 2, 2}), NT_F32), fg = nt_cast(nt_gt(v, nt_const(0)), NT_F32);
    return (fold){nt_mul(nt_mul(nt_sub(v, cut(m, 1, 0, 1)), cut(m, 1, 1, 2)), fg), fg};
}
static int OUTIN;   /* --out 1 */
static const float *OUTAT;   /* the windows' ways outwards at hand; null: not told */
static int LOOK;   /* the wide look: so many voxels a side; 0: none (src/grid24.h) */
static double WUM = 19.2, GUM = 9.6;   /* its voxel; the voxel the net takes everything for (a box may be drawn a little finer or coarser: its sheets are then so much thicker or thinner) */
/* the wide look's own way down to cells of 16 voxels: tokens beside the window's in the attention, at their true places */
static nt wide(fold w, int64_t B, int64_t D, float *pos)
{
    static const int LW[4] = {16, 64, 128, 192};
    char s[32];
    nt x = conv(nt_concat(2, (nt[]){w.x, w.fg}, 1), "wide", LW[0], 3, 1, 1, 1);
    for (int l = 1; l < 4; l++) snprintf(s, sizeof s, "wdown%d", l), x = cellnorm(conv(x, s, LW[l], 2, 2, 0, 1), J(s, "n")), x = blocks(x, "w", l, 1);
    const int64_t W = LOOK / 16;
    const double c = 16 * WUM / (GUM * (double)(1 << LV));
    for (int64_t z = 0, i = 0; z < W; z++) for (int64_t y = 0; y < W; y++) for (int64_t q = 0; q < W; q++, i++) { const int64_t p[3] = {z, y, q}; for (int a = 0; a < 3; a++) pos[3 * i + a] = (float)((double)(D - 1) / 2 + ((double)p[a] - (double)(W - 1) / 2) * c); }
    return nt_transpose(nt_reshape(conv(x, "wtin", ATW, 1, 1, 1, .7), 3, (int64_t[]){B, ATW, W * W * W}), 1, 2);
}
static nt outin(nt x, nt ov, int l)   /* the way outwards (src/grid24.h) beside the maps of level l; its weights begin at 0 */
{
    const int64_t c = nt_dim(x, 1), h = nt_dim(x, 2);
    char s[16];
    if (!OUTIN) return x;
    snprintf(s, sizeof s, "wo%d", l);
    return nt_add(x, conv(h == 8 ? ov : nt_upsample_linear(ov, (int64_t[]){h, h, h}, 0), s, c, 1, 1, 0, 0));
}
static outs bnetf(fold in, fold look, int64_t B)
{
    char s[32];
    static float *none;
    if (OUTIN && !none) none = calloc(64 * 4 * 512, 4);
    const nt ov = OUTIN ? nt_input(NT_F32, 5, (int64_t[]){B, 4, 8, 8, 8}, OUTAT ? OUTAT : none) : (nt){0};
    nt sk[8], ph = {0}, x = conv(nt_concat(2, (nt[]){in.x, in.fg}, 1), "in", EW[0], 3, 1, 1, 1);
    if (NORMS & 2) x = nt_silu(cellnorm(x, "in.n"));
    look_(x, "in", -1);
    for (int l = 0; l < LV; l++) {
        if (l) snprintf(s, sizeof s, "down%d", l), x = cellnorm(look_(conv(x, s, EW[l], 2, 2, 0, 1), "down", l), J(s, "n"));
        sk[l] = x = look_(blocks(x, "e", l, EN[l]), "e", l);
    }
    x = outin(x, ov, LV - 1);
    if (ATT) {
        static float *pos[1537];
        const int64_t D = S >> LV, n = D * D * D, W = LOOK / 16;
        const int had = pos[D] != nullptr;
        if (!had) pos[D] = xm(12 * (size_t)(n + W * W * W)), nt_grid_pos(pos[D], 0, (int)D, (int)D, (int)D);
        nt t = nt_transpose(nt_reshape(conv(x, "tin", ATW, 1, 1, 1, .7), 3, (int64_t[]){B, ATW, n}), 1, 2);
        if (LOOK) t = nt_concat(2, (nt[]){t, wide(look, B, D, pos[D] + 3 * n)}, 1);
        for (int k = 0; k < ATT; k++) t = look_(attn(t, k, pos[D]), "att", k);
        if (LOOK) t = cut(t, 1, 0, n);
        t = nt_reshape(nt_transpose(t, 1, 2), 5, (int64_t[]){B, ATW, D, D, D});
        if (NORMS & 4) t = cellnorm(t, "tout.n");
        x = nt_add(x, gone(conv(t, "tout", EW[LV - 1], 1, 1, 1, .7), "att", -1));
    }
    x = look_(blocks(x, "rb", 0, RB), "mid", -1);
    for (int l = LV - 2; l >= OL; l--) {   /* the phase is a sum of maps, coarse to fine */
        const int64_t h = S >> (l + 2);
        if (NORMS & 1) snprintf(s, sizeof s, "up%d.n", l), x = cellnorm(x, s);
        snprintf(s, sizeof s, "p%d", l + 1);
        nt p = gone(look_(conv(x, s, 1, 1, 1, 1, .1), "p", l + 1), "p", l + 1);
        ph = l == LV - 2 ? p : nt_add(nt_upsample_linear(ph, (int64_t[]){h, h, h}, 0), p);
        snprintf(s, sizeof s, "up%d", l);
        x = look_(nt_add(gone(sk[l], "skip", l), up2(gone(look_(conv(x, s, EW[l], 1, 1, 0, .7), "up", l), "up", l))), "sum", l);
        x = outin(x, ov, l);
        x = look_(isoff("d", l) ? x : blocks(x, "d", l, DE[l]), "d", l);
    }
    nt hx = nt_silu(cellnorm(x, "hn")), o = conv(hx, "out", 10, 3, 1, 1, .3);
    outs r;
    look_(o, "out", -1);
    r.ph = nt_add(cut(o, 1, 0, 1), nt_upsample_linear(ph, (int64_t[]){H, H, H}, 0));
    r.band = cut(o, 1, 1, 2), r.sheet = cut(o, 1, 2, 3), r.sure = cut(o, 1, 3, 4), r.q = cut(o, 1, 4, 10), r.way = WAY > 0 ? conv(hx, "way", 6, 3, 1, 1, .3) : r.q;   /* (made last: all other weights start as without it) */
    return r;
}

static outs bnet(const uint8_t *u, const float *ms, int64_t B, nt *fg) { if (LOOK) die("a net with a wide look has no answer without it", nullptr); const fold f = folded(u, ms, B, S); *fg = nt_max(f.fg, nt_const(0)); return bnetf(f, (fold){0}, B); }

static int OLD;   /* the net at hand is one of cube.c's */
static outs anet(const uint8_t *u, const float *ms, int64_t B, nt *fg) { return OLD ? net(u, nullptr, ms, nullptr, B, fg) : bnet(u, ms, B, fg); }

/* ---- windows: cube.c's, their weights and marks in bytes (a window of 768^3 would else take 4 GB), and the blobs where nothing can be read ---- */
enum { L_W, L_TB, L_TS, L_WB, L_WQ, L_Q, NLAB = L_Q + 6 };   /* w in 1/40, the rest in 1/255, q (-1 .. 1) as 1 + 127 (q + 1) */
typedef struct { uint8_t *u, *lab, *pap, *tch, *crk, *hot; int8_t *n; float *ms, *t, *pen; double dir[3]; } bwin;   /* lab [NLAB][B][H^3]; crk: crushed; hot: 1 blank 2 blurred 3 fused; dir: the normals' mean, for pen */
static double HOT = .08, HOTW = 2, CUT = .2, FAR = 1;
static pthread_mutex_t PINMU = PTHREAD_MUTEX_INITIALIZER;   /* (nwc's list of page-locked blocks has no lock of its own) */
static bwin bwalloc(int64_t B)
{
    const size_t h = (size_t)(B * H3);
    pthread_mutex_lock(&PINMU);
    const bwin w = {nt_host_alloc((size_t)(B * S3)), nt_host_alloc(NLAB * h), xm(h), xm(h), xm(h), xm(h), xm(3 * h), calloc((size_t)B, 8), nt_host_alloc(4 * h), calloc((size_t)B, 8), {0}};
    pthread_mutex_unlock(&PINMU);
    return w;
}
static void bwfree(bwin *w) { pthread_mutex_lock(&PINMU), nt_host_free(w->u), nt_host_free(w->lab), nt_host_free(w->t), pthread_mutex_unlock(&PINMU), free(w->pap), free(w->tch), free(w->crk), free(w->hot), free(w->n), free(w->ms), free(w->pen); }
/* the price on the sign along which the turns fall, while the net has not settled on one (cube.c) */
static void signpen(bwin *w, double conv_)
{
    const double al = .33 * w->dir[0] + .56 * w->dir[1] + .76 * w->dir[2], pr = conv_ * 4 * fmin(2 * fabs(al), 1);
    w->pen[0] = (float)(al < 0 ? pr : 0), w->pen[1] = (float)(al < 0 ? 0 : pr);
}
#define NGA 65536
static float GA[NGA];
static void noise_init(void) { uint64_t s = 77; for (int i = 0; i < NGA; i++) GA[i] = (float)(sqrt(-2 * log(1 - ru(&s))) * cos(2 * M_PI * ru(&s))); }
/* a ball (half axes r) round c made unreadable. kind 1: one grey and noise; 2: a box mean over 2 rad + 1 voxels, three times; 3: the gaps filled to papyrus' grey. What is empty stays empty */
/* lines i0 .. i1 - 1 of a box blur along axis a: the lines are each their own, so threads may share them */
typedef struct { float *t; const int64_t *E; int a, rad; int64_t i0, i1; } bljob;
static void *blurlines(void *p_)
{
    const bljob *w = p_;
    const int64_t *E = w->E, st[3] = {E[1] * E[2], E[2], 1}, n = E[w->a], sa = st[w->a], rad = w->rad;
    const int b = w->a == 0, d = w->a == 2 ? 1 : 2;
    double *q = xm(8 * (size_t)(n + 1));
    for (int64_t i = w->i0; i < w->i1; i++) for (int64_t j = 0; j < E[d]; j++) {
        float *p = w->t + i * st[b] + j * st[d];
        q[0] = 0;
        for (int64_t k = 0; k < n; k++) q[k + 1] = q[k] + (double)p[k * sa];
        for (int64_t k = 0; k < n; k++) { const int64_t f = k - rad < 0 ? 0 : k - rad, g = k + rad + 1 > n ? n : k + rad + 1; p[k * sa] = (float)((q[g] - q[f]) / (double)(g - f)); }
    }
    return free(q), nullptr;
}
static void blob(uint8_t *u, uint8_t *hot, int64_t N, int64_t B0, const double c[3], const double r[3], int kind, int rad, const float grey[3], uint64_t *s)
{
    int64_t lo[3], hi[3], e[3];
    for (int a = 0; a < 3; a++) { lo[a] = (int64_t)fmax(floor(c[a] - r[a]), 0), hi[a] = (int64_t)fmin(ceil(c[a] + r[a]) + 1, (double)N), e[a] = hi[a] - lo[a]; if (e[a] <= 0) return; }
    float *t = nullptr;
    int64_t L[3] = {0}, E[3] = {0};
    if (kind == 2) {
        for (int a = 0; a < 3; a++) { const int64_t p = 3 * rad; L[a] = lo[a] - p < 0 ? 0 : lo[a] - p; E[a] = (hi[a] + p > N ? N : hi[a] + p) - L[a]; }
        t = xm(4 * (size_t)(E[0] * E[1] * E[2]));
        for (int64_t z = 0; z < E[0]; z++) for (int64_t y = 0; y < E[1]; y++) for (int64_t x = 0; x < E[2]; x++) t[(z * E[1] + y) * E[2] + x] = u[((L[0] + z) * N + L[1] + y) * N + L[2] + x];
        for (int pass = 0; pass < 3; pass++) for (int a = 0; a < 3; a++) {
            enum { MT = 32 };
            const int64_t n = E[a == 0];
            const int nt_ = E[0] * E[1] * E[2] < 20000000 ? 1 : n < MT ? (int)n : MT;   /* (training's are small, and made by many threads already) */
            bljob w[MT];
            pthread_t th[MT];
            for (int k = 0; k < nt_; k++) {
                w[k] = (bljob){t, E, a, rad, n * k / nt_, n * (k + 1) / nt_};
                if (k + 1 == nt_) blurlines(w + k); else if (pthread_create(th + k, nullptr, blurlines, w + k)) die("no thread", nullptr);
            }
            for (int k = 0; k + 1 < nt_; k++) pthread_join(th[k], nullptr);
        }
    }
    for (int64_t z = lo[0]; z < hi[0]; z++) for (int64_t y = lo[1]; y < hi[1]; y++) {
        const double az = ((double)z - c[0]) / r[0], ay = ((double)y - c[1]) / r[1], d0 = az * az + ay * ay;
        if (d0 >= 1) continue;
        uint8_t *p = u + (z * N + y) * N;
        const uint32_t g0 = (uint32_t)rn(s), g1 = (uint32_t)rn(s) | 1;
        for (int64_t x = lo[2]; x < hi[2]; x++) {
            const double ax = ((double)x - c[2]) / r[2], d = d0 + ax * ax;
            if (d >= 1 || !p[x]) continue;
            const float f = (float)fmin((1 - d) * 8, 1), n = grey[2] * GA[(g0 + g1 * (uint32_t)x) >> 16];
            const float v = kind == 1 ? grey[0] + n : kind == 2 ? t[((z - L[0]) * E[1] + y - L[1]) * E[2] + x - L[2]] + .3f * n : fmaxf(p[x], grey[1] + n);
            p[x] = (uint8_t)fminf(fmaxf((float)p[x] + f * (v - (float)p[x]) + .5f, 1), 255);
            if (f > .5f && !((x | y | z) & (CE - 1))) hot[B0 + ((z / CE) * (N / CE) + y / CE) * (N / CE) + x / CE] = (uint8_t)kind;
        }
    }
    free(t);
}
/* a random window of list q, as cube.c's make(): turned about, scaled, its greys changed (aug). at: not null: the window's first voxel in the box, nothing drawn. 0: made; 1: draw again */
static int bmake(bwin *w, int q, uint64_t seed, int aug, double conv_, const boxf *bx, const double *place)
{
    uint64_t r = seed;
    const int line = (int)(rn(&r) % (uint64_t)NB[q]);
    const boxf *b = bx ? bx : &BL[q][line];
    boxf tmp;
    int held = -1;
    double s = aug ? SLO * pow(SHI / SLO, ru(&r)) : 1;
    if (b->scr) { if (q) die("draw the boxes to check on beforehand:", b->path); if ((held = pool_take(&r, line, &tmp)) < 0) return 1; b = &tmp; }
    const int64_t mn = b->n[0] < b->n[1] ? b->n[0] < b->n[2] ? b->n[0] : b->n[2] : b->n[1] < b->n[2] ? b->n[1] : b->n[2];
    if (mn < S + 4) die("a box smaller than the window and 4 voxels:", b->path);
    s = fmax(s, (double)S / (double)(mn - 4));
    const double st = 1 / s, ext = (double)S * st;
    double o[3] = {0}, bt = -1;
    if (place) memcpy(o, place, sizeof o);
    else for (int k = 0, nt = ru(&r) < HARD ? 4 : 1; k < nt; k++) {
        double c[3];
        for (int a = 0; a < 3; a++) c[a] = 1 + ru(&r) * ((double)b->n[a] - ext - 3);
        const double t = nt > 1 ? touching(b, c, ext) : 0;
        if (t > bt) bt = t, memcpy(o, c, sizeof o);
    }
    const int fl = aug ? (int)(rn(&r) & 7) : 0, *pm = PM[aug && PERM ? rn(&r) % 6 : 0];
    const int64_t e = (int64_t)ceil(ext) + 3;
    int64_t lo[3], lh[3], eh[3], nh[3], ec[3];
    for (int a = 0; a < 3; a++) {
        lo[a] = (int64_t)o[a], lo[a] = lo[a] > b->n[a] - e ? b->n[a] - e : lo[a], lo[a] = lo[a] < 0 ? 0 : lo[a], ec[a] = e < b->n[a] ? e : b->n[a];
        nh[a] = b->n[a] / 2, eh[a] = e / 2 + 3 < nh[a] ? e / 2 + 3 : nh[a], lh[a] = lo[a] / 2 - 1, lh[a] = lh[a] < 0 ? 0 : lh[a] > nh[a] - eh[a] ? nh[a] - eh[a] : lh[a];
    }
    const size_t E = (size_t)(eh[0] * eh[1] * eh[2]);
    float *ph = xm(4 * E), *T = xm(4 * E);
    rdbox(b, "ph.f32", 4, nh, lh, eh, ph), rdbox(b, "T.f32", 4, nh, lh, eh, T);
    if (runon(ph, T, eh)) { pool_give(held), free(ph), free(T); return 1; }
    free(T);
    uint8_t *ct = xm((size_t)(ec[0] * ec[1] * ec[2])), *mk = xm(E), *see = xm(E);
    int8_t *nv = xm(3 * E);
    rdbox(b, "ct.u8", 1, b->n, lo, ec, ct), rdbox(b, "m.u8", 1, nh, lh, eh, mk), rdbox(b, "see.u8", 1, nh, lh, eh, see), rdbox(b, "n.i8", 3, nh, lh, eh, nv);
    pool_give(held);
    const int ss = st > 1.4 ? 2 : 1;
    int64_t *ix[3], cs[3] = {ec[1] * ec[2], ec[2], 1};
    float *fx[3];
    for (int a = 0; a < 3; a++) {
        ix[a] = xm(8 * (size_t)(S * ss)), fx[a] = xm(4 * (size_t)(S * ss));
        for (int64_t i = 0; i < S * ss; i++) {
            const double p = fmin(fmax(POS(a, ss == 1 ? (double)i : ((double)i - .5) / 2) - (double)lo[pm[a]], 0), (double)ec[pm[a]] - 1.001);
            ix[a][i] = (int64_t)p * cs[pm[a]], fx[a][i] = (float)(p - floor(p));
        }
    }
    const int g = aug && GREY;
    const double gm = g ? exp((ru(&r) - .5) * .6) : 1, ns = g && ru(&r) < .6 ? ru(&r) * 7 : 0, bl = g && ru(&r) < .4 ? ru(&r) * .7 : 0, sl = g && ru(&r) < .4 ? ru(&r) * .25 : 0;
    float lut[257], lg[5][5][5], *row = xm(4 * (size_t)S), *li = xm(4 * (size_t)S);
    for (int i = 0; i < 257; i++) lut[i] = (float)(255 * pow(i / 255., gm));
    for (int i = 0; i < 125; i++) lg[i / 25][i / 5 % 5][i % 5] = (float)(1 + sl * 2 * (ru(&r) - .5));
    const int64_t dz = cs[pm[0]], dy = cs[pm[1]], dx = cs[pm[2]];
    /* a side cut off, as where a scan, a tile's box or the scroll ends: along one axis, up to a third */
    const int cx_ = aug && ru(&r) < CUT ? (int)(rn(&r) % 3) : -1, ce = (int)(rn(&r) & 1);
    const int64_t cn = (int64_t)(ru(&r) * (double)S / 3);
    for (int64_t z = 0; z < S; z++) for (int64_t y = 0; y < S; y++) {
        uint8_t *out = w->u + (z * S + y) * S;
        if ((cx_ == 0 && (ce ? S - 1 - z : z) < cn) || (cx_ == 1 && (ce ? S - 1 - y : y) < cn)) { memset(out, 0, (size_t)S); continue; }
        memset(row, 0, 4 * (size_t)S);
        for (int k = 0; k < ss * ss; k++) {
            const int64_t a = z * ss + k / ss, c = y * ss + k % ss;
            const float fz = fx[0][a], fy = fx[1][c];
            const uint8_t *p = ct + ix[0][a] + ix[1][c];
            for (int64_t x = 0; x < S * ss; x++) {
                const uint8_t *v = p + ix[2][x];
                const float f = fx[2][x], a0 = L2(0), a1 = L2(dy), b0 = L2(dz), b1 = L2(dz + dy), u0 = a0 + fy * (a1 - a0), u1 = b0 + fy * (b1 - b0);
                row[x / ss] += u0 + fz * (u1 - u0);
            }
        }
        if (sl > 0) {
            const float gz = (float)z * 4 / (float)S, gy = (float)y * 4 / (float)S;
            const int cz = (int)gz, cy = (int)gy;
            float k[5];
            for (int i = 0; i < 5; i++) { const float a = lg[cz][cy][i] + (gy - (float)cy) * (lg[cz][cy + 1][i] - lg[cz][cy][i]), c = lg[cz + 1][cy][i] + (gy - (float)cy) * (lg[cz + 1][cy + 1][i] - lg[cz + 1][cy][i]); k[i] = a + (gz - (float)cz) * (c - a); }
            for (int64_t x = 0; x < S; x++) { const float gx = (float)x * 4 / (float)S; const int i = (int)gx; li[x] = k[i] + (gx - (float)i) * (k[i + 1] - k[i]); }
        } else for (int64_t x = 0; x < S; x++) li[x] = 1;
        const uint32_t g0 = (uint32_t)rn(&r), g1 = (uint32_t)rn(&r) | 1;
        const float nf = (float)ns, iv = 1.f / (float)(ss * ss * ss);
        for (int64_t x = 0; x < S; x++) {
            const float v = row[x] * iv;
            if (v <= .5f) { out[x] = 0; continue; }
            const int i = (int)v;
            const float c = (lut[i] + (v - (float)i) * (lut[i + 1] - lut[i])) * li[x] + nf * GA[(g0 + g1 * (uint32_t)x) >> 16];
            out[x] = (uint8_t)fminf(fmaxf(c + .5f, 1), 255);
        }
        if (cx_ == 2) memset(ce ? out + S - cn : out, 0, (size_t)cn);
    }
    if (bl > 0) for (int a = 0; a < 3; a++) {
        const int64_t d = a == 0 ? S * S : a == 1 ? S : 1;
        const int k = (int)(bl * 128);
        uint8_t *c = xm((size_t)(S * S)), *n = xm((size_t)(S * S));   /* (whole planes or rows at a time: along z a voxel at a time would miss the cache every time) */
        if (a == 0) {
            memcpy(c, w->u, (size_t)(S * S));
            for (int64_t z = 1; z + 1 < S; z++) {
                uint8_t *p = w->u + z * d;
                memcpy(n, p, (size_t)(S * S));
                for (int64_t i = 0; i < S * S; i++) if (n[i] && c[i] && p[i + d]) p[i] = (uint8_t)((n[i] * (256 - 2 * k) + (c[i] + p[i + d]) * k + 128) >> 8);
                uint8_t *t = c; c = n, n = t;
            }
        } else for (int64_t z = 0; z < S; z++) {
            uint8_t *p = w->u + z * S * S;
            memcpy(c, p, (size_t)(S * S));
            for (int64_t y = a == 1; y < S - (a == 1); y++) for (int64_t x = a == 2; x < S - (a == 2); x++) { const int64_t i = y * S + x; if (c[i] && c[i - d] && c[i + d]) p[i] = (uint8_t)((c[i] * (256 - 2 * k) + (c[i - d] + c[i + d]) * k + 128) >> 8); }
        }
        free(c), free(n);
    }
    for (int a = 0; a < 3; a++) free(ix[a]), free(fx[a]);
    free(row), free(li), free(ct);
    /* labels */
    const int64_t hs[3] = {eh[1] * eh[2], eh[2], 1};
    double mt = 0, sw = 0, gr[3] = {0}, gp = 0, gn_ = 0, ga = 0, gan = 0;
    int64_t np = 0;
    uint8_t *lab = w->lab;
    int64_t B3 = H3;   /* (one window; a batch's are put together by the caller) */
    memset(w->hot, 0, (size_t)H3);
    for (int64_t z = 0, i = 0; z < H; z++) for (int64_t y = 0; y < H; y++) for (int64_t x = 0; x < H; x++, i++) {
        const int64_t c[3] = {z, y, x};
        int64_t j = 0, g0[3];
        float f[3];
        for (int a = 0; a < 3; a++) {
            const int d = pm[a];
            const double p = (POS(a, 2 * (double)c[a] + .5) - .5) / 2 - (double)lh[d];
            const int64_t k = (int64_t)(fmin(fmax(p, 0), (double)eh[d] - 1) + .5), l = (int64_t)fmin(fmax(p, 0), (double)eh[d] - 2);
            j += k * hs[d], g0[d] = l, f[d] = (float)fmin(fmax(p - (double)l, 0), 1);
        }
        const float v0 = ph[j];
        const int has0 = !isn(v0);
        float v = 0;
        int ok = has0;
        const float *p = ph + g0[0] * hs[0] + g0[1] * hs[1] + g0[2];
        for (int k = 0; k < 8 && ok; k++) {
            const float t = p[(k >> 2) * hs[0] + (k >> 1 & 1) * hs[1] + (k & 1)];
            if (isn(t) || fabsf(t - v0) > .6f) ok = 0;
            else v += (k >> 2 ? f[0] : 1 - f[0]) * (k >> 1 & 1 ? f[1] : 1 - f[1]) * (k & 1 ? f[2] : 1 - f[2]) * t;
        }
        if (!ok) v = v0;
        const uint8_t cu = w->u[(2 * z * S + 2 * y) * S + 2 * x];
        const int m = mk[j], seen = cu > 0, has = has0 && !(m & M_FLAKE), pap = m & M_PAP && !(m & M_MISSING), tch = pap && m & (M_IN | M_OUT);
        const float sf = (float)see[j] / 255, fr = has ? v - rintf(v) : 0, ww = !has || !seen ? 0 : pap ? sf * (float)((tch ? TOUCH : 1) * (m & M_CRUSHED ? .5 : 1)) : (float)GAP * sf;
        w->t[i] = has ? v : 0, w->pap[i] = (uint8_t)(has && pap && seen && see[j] >= 32), w->tch[i] = (uint8_t)tch, w->crk[i] = (uint8_t)(pap && m & M_CRUSHED);
        lab[L_W * B3 + i] = (uint8_t)fminf(ww * 40 + .5f, 255), lab[L_TS * B3 + i] = pap ? 255 : 0, lab[L_WB * B3 + i] = seen && (has || !(m & M_PAP)) ? 255 : 0;
        lab[L_TB * B3 + i] = pap && has ? (uint8_t)(255 * expf(-(fr / .15f) * (fr / .15f)) + .5f) : 0;
        float nn[3], l = 0;
        for (int a = 0; a < 3; a++) nn[a] = (float)(fl >> a & 1 ? -nv[3 * j + pm[a]] : nv[3 * j + pm[a]]), l += nn[a] * nn[a], w->n[3 * i + a] = (int8_t)nn[a];
        l = l > 0 ? 1 / l : 0;
        const float qq[6] = {nn[0] * nn[0] * l, nn[1] * nn[1] * l, nn[2] * nn[2] * l, nn[0] * nn[1] * l, nn[0] * nn[2] * l, nn[1] * nn[2] * l};
        for (int a = 0; a < 6; a++) lab[(L_Q + a) * B3 + i] = (uint8_t)(1 + 127 * (qq[a] + 1) + .5f);
        lab[L_WQ * B3 + i] = l > 0 && pap && has && seen ? see[j] : 0;
        if (w->pap[i]) { np++; for (int a = 0; a < 3; a++) gr[a] += nn[a] / 127; }
        if (seen) { if (pap && fabsf(fr) < .1f) gp += cu, gn_++; ga += cu, gan++; }
        mt += (double)ww * w->t[i], sw += ww;
    }
    mt /= sw > 0 ? sw : 1;
    for (int64_t i = 0; i < H3; i++) if (lab[L_W * B3 + i] || w->pap[i]) w->t[i] -= (float)mt; else w->t[i] = 0;
    for (int a = 0; a < 3; a++) w->dir[a] = gr[a] / (double)(np ? np : 1);
    signpen(w, conv_);
    stats(w->u, S3, w->ms);
    /* the blobs: so many a volume whatever the window's side, their middles anywhere in it */
    if (aug && HOT > 0 && np) {
        const double lo_ = 16, hi_ = 80, mean = (pow(hi_, 3) - pow(lo_, 3)) / 3 / log(hi_ / lo_) * 4.19, want = HOT * (double)S3 / mean;   /* (half axes: even in the logarithm) */
        const int nb = (int)want + (ru(&r) < want - floor(want));
        for (int k = 0; k < nb; k++) {
            double c[3], h[3];
            const double h0 = lo_ * pow(hi_ / lo_, ru(&r));
            for (int a = 0; a < 3; a++) c[a] = ru(&r) * (double)S, h[a] = h0 * exp((ru(&r) - .5) * .6);
            const float gy[3] = {(float)(ga / fmax(gan, 1) + (ru(&r) - .5) * 40), (float)(gp / fmax(gn_, 1)), (float)(3 + 9 * ru(&r))};
            blob(w->u, w->hot, S, 0, c, h, 1 + (int)(rn(&r) % 3), 4 + (int)(rn(&r) % 5), gy, &r);
        }
        for (int64_t i = 0; i < H3; i++) if (w->hot[i]) {
            lab[L_W * B3 + i] = (uint8_t)fmin(lab[L_W * B3 + i] * HOTW, 255);
            lab[L_WB * B3 + i] /= 4, lab[L_WQ * B3 + i] /= 2;
        }
        stats(w->u, S3, w->ms);
    }
    free(mk), free(see), free(nv), free(ph);
    return np < H3 / 20;
}

#include "grid24.h"

/* a cube turned about: cube.c's orientation k, in blocks (along the wrong axis every voxel would miss the cache) */
#define TURN(NAME, TYPE)                                                                                                            \
static void NAME(const TYPE *src, TYPE *dst, int64_t N, int k)                                                                      \
{                                                                                                                                   \
    if (!k) { memcpy(dst, src, sizeof *src * (size_t)(N * N * N)); return; }                                                        \
    const int64_t st[3] = {N * N, N, 1}, L = 64;                                                                                    \
    int64_t o = 0, d[3];                                                                                                            \
    for (int i = 0; i < 3; i++) { const int a = PERM6[k / 8][i], fl = k >> a & 1; d[i] = fl ? -st[a] : st[a]; if (fl) o += st[a] * (N - 1); } \
    for (int64_t A = 0; A < N; A += L) for (int64_t B = 0; B < N; B += L) for (int64_t C = 0; C < N; C += L)                         \
        for (int64_t a = A; a < A + L && a < N; a++) for (int64_t b = B; b < B + L && b < N; b++) {                                 \
            const TYPE *p = src + o + a * d[0] + b * d[1];                                                                          \
            TYPE *q = dst + (a * N + b) * N;                                                                                        \
            for (int64_t c = C; c < C + L && c < N; c++) q[c] = p[c * d[2]];                                                        \
        }                                                                                                                           \
}
TURN(turn_u8, uint8_t)
TURN(turn_f, float)
/* window w turned by k as number b of a batch of B: what training reads of it */
static void bturn(const bwin *w, bwin *o, int64_t b, int64_t B, int k, double conv_)
{
    static const int QA[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}}, QI[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};
    const int *pm = PERM6[k / 8];
    turn_u8(w->u, o->u + b * S3, S, k), turn_f(w->t, o->t + b * H3, H, k);
    for (int l = 0; l < L_Q; l++) turn_u8(w->lab + l * H3, o->lab + (l * B + b) * H3, H, k);
    for (int q = 0; q < 6; q++) {
        const int a = pm[QA[q][0]], c = pm[QA[q][1]];
        uint8_t *d = o->lab + (L_Q * B + 6 * b + q) * H3;
        turn_u8(w->lab + (L_Q + QI[a][c]) * H3, d, H, k);
        if ((k >> a ^ k >> c) & 1) for (int64_t i = 0; i < H3; i++) d[i] = (uint8_t)(256 - d[i]);   /* (-q; a byte of q is never 0) */
    }
    bwin p = {.pen = o->pen + 2 * b};
    for (int i = 0; i < 3; i++) p.dir[i] = k >> pm[i] & 1 ? -w->dir[pm[i]] : w->dir[pm[i]];
    signpen(&p, conv_), memcpy(o->ms + 2 * b, w->ms, 8);
}
static int SERVE = 1;
/* the way its c-th use turns window id: none the first time, never one twice */
static int bway(int64_t id, int c)
{
    if (!c) return 0;
    uint64_t r = SEED * 7368787 + (uint64_t)id * 104729;
    const uint64_t m = PERM ? 47 : 7, a = rn(&r) % m, g = 1 + rn(&r) % (m - 1);
    return 1 + (int)((a + (uint64_t)(c - 1) * g) % m);
}

/* ---- the loss: cube.c's, and pairs from one side of the window to the other ---- */
static int BD[8] = {2, 6, 16, 40, 64, 128, 192, 256}, SD = 6;   /* cells apart; SD: the pairs `sure` speaks of. At --cell 4 of 2.4 um a cell is half as wide: scales() */
static nt bhand(nt ph, nt t, nt w, nt sw, double hand, nt circ, nt *far)
{
    nt r = nt_sub(ph, nt_muls(t, hand)), l = nt_muls(nt_div(sm(nt_mul(chb(nt_sub(r, nt_div(sm(nt_mul(r, w)), sw))), w)), sw), .5);
    *far = nt_const(0);
    for (int k = 0; k < 8; k++) if (BD[k] < H * 7 / 8) for (int a = 2; a < 5; a++) {
        nt ww = nt_mul(cut(w, a, BD[k], H), cut(w, a, 0, H - BD[k]));
        nt e = nt_muls(nt_div(sm(nt_mul(chb(nt_sub(cut(r, a, BD[k], H), cut(r, a, 0, H - BD[k]))), ww)), nt_adds(sm(ww), 1)), 1. / 3);   /* (a mean a distance: many near pairs do not outweigh few far ones) */
        if (k < 4) l = nt_add(l, k == 3 ? nt_muls(e, .5) : e); else *far = nt_add(*far, e);
    }
    nt a = nt_muls(r, 2 * M_PI), c = nt_div(sm(nt_mul(nt_cos(a), w)), sw), s = nt_div(sm(nt_mul(nt_sin(a), w)), sw);
    return nt_add(nt_add(l, nt_muls(*far, FAR)), nt_mul(circ, nt_sub(nt_const(1), nt_sqrt(nt_adds(nt_add(nt_square(c), nt_square(s)), 1e-6)))));
}
typedef struct { nt all, turn, far, band, sheet, q, sure, flat, way, wayr; } blosses;   /* flat: the turns' loss of one number everywhere, on the same windows; wayr: how often `way` tells the layer's direction from the other layer's */
static blosses blossl(const outs *o, const blab *y, const float *pen_, int64_t B, const float *circ)
{
    nt t = y->t, ww = y->ww, wb = y->wb, wq = y->wq, ts = y->ts, q = y->q, sw = nt_adds(sm(ww), 1), nb = nt_adds(sm(wb), 1), cw = nt_input(NT_F32, 0, nullptr, circ);
    nt pen = nt_reshape(nt_input(NT_F32, 2, (int64_t[]){B, 2}, pen_), 5, (int64_t[]){B, 2, 1, 1, 1}), fa, fb;
    nt a = nt_add(bhand(o->ph, t, ww, sw, 1, cw, &fa), cut(pen, 1, 0, 1)), b = nt_add(bhand(o->ph, t, ww, sw, -1, cw, &fb), cut(pen, 1, 1, 2)), up = nt_lt(a, b);
    blosses l;
    l.turn = nt_mean_all(nt_min(a, b)), l.far = nt_mean_all(nt_where(up, fa, fb));
    l.band = nt_mean_all(nt_div(sm(nt_mul(bce(o->band, y->tb), wb)), nb));
    l.sheet = nt_mean_all(nt_div(sm(nt_mul(bce(o->sheet, ts), wb)), nb));
    l.q = nt_mean_all(nt_div(sm(nt_mul(nt_square(nt_sub(o->q, q)), wq)), nt_adds(sm(wq), 1)));
    nt hand = nt_detach(nt_where(up, nt_const(1), nt_const(-1))), r = nt_detach(nt_sub(o->ph, nt_mul(t, hand))), wp = nt_mul(ts, nt_cast(nt_gt(wb, nt_const(0)), NT_F32)), e = nt_const(0);   /* (`sure` counts unreadable places in full: there above all it must say that it does not know) */
    for (int x = 2; x < 5; x++) {
        nt g = nt_cast(nt_lt(nt_abs(nt_sub(cut(r, x, SD, H), cut(r, x, 0, H - SD))), nt_const(.3)), NT_F32), m = nt_mul(cut(wp, x, SD, H), cut(wp, x, 0, H - SD));
        g = nt_mul(g, nt_cast(nt_gt(cut(ww, x, 0, H - SD), nt_const(.12)), NT_F32));
        e = nt_add(e, nt_muls(nt_mean_all(nt_div(sm(nt_mul(bce(cut(o->sure, x, 0, H - SD), g), m)), nt_adds(sm(m), 1))), 1. / 3));
    }
    l.sure = e;
    nt no = nt_const(0);
    l.flat = nt_detach(nt_mean_all(bhand(nt_muls(nt_detach(o->ph), 0), t, ww, sw, 1, cw, &no)));
    l.all = nt_add(nt_add(l.turn, nt_muls(l.band, .5)), nt_add(nt_add(nt_muls(l.sheet, .3), nt_muls(l.q, .5)), nt_muls(l.sure, .1)));
    l.way = l.wayr = nt_const(0);
    if (WAY > 0) {   /* f f' by its squares: where it is not sure the answer lies between the two directions, so it needs no output more to say so */
        const float d2[6] = {1, 1, 1, 2, 2, 2}, id[6] = {1, 1, 1};
        const int64_t s6[5] = {1, 6, 1, 1, 1};
        nt wf = y->wf, n = nt_adds(sm(wf), 1), D = nt_input(NT_F32, 5, s6, d2);
        l.way = nt_mean_all(nt_div(sm(nt_mul(nt_square(nt_sub(o->way, y->f)), wf)), n)), l.all = nt_add(l.all, nt_muls(l.way, WAY));
        nt side = nt_muls(nt_mean(nt_mul(nt_mul(nt_detach(o->way), D), nt_add(nt_sub(nt_muls(y->f, 2), nt_input(NT_F32, 5, s6, id)), q)), 2u, 1), 6);   /* nearer to f f' than to the sheet's other direction, I - n n' - f f' */
        l.wayr = nt_mean_all(nt_div(sm(nt_mul(nt_cast(nt_gt(side, nt_const(0)), NT_F32), wf)), n));
    }
    return l;
}
static blosses bloss(const outs *o, const bwin *w, int64_t B, const float *circ)
{
    const int64_t h[5] = {B, 1, H, H, H}, h6[5] = {B, 6, H, H, H};
#define LB(k, f) nt_muls(nt_cast(nt_input_ref(NT_U8, 5, h, w->lab + (k) * B * H3), NT_F32), f)
    const blab y = {nt_input_ref(NT_F32, 5, h, w->t), LB(L_W, 1. / 40), LB(L_WB, 1. / 255), LB(L_WQ, 1. / 255), LB(L_TS, 1. / 255), LB(L_TB, 1. / 255), nt_adds(nt_muls(nt_cast(nt_input_ref(NT_U8, 5, h6, w->lab + L_Q * B * H3), NT_F32), 1. / 127), -128. / 127)};
    return blossl(o, &y, w->pen, B, circ);
}

/* ---- the scores ---- */
/* pairs of sound papyrus along the axes in cells lo .. hi - 1 of a window of h cells a side, 12, 32, 64, 128, 256 and 384 voxels apart: how many, how many over half a turn off; and of pairs 12 voxels and over .75 of a
   turn apart how many, right. sel: only pairs with both ends marked there (null: all). ph null: plain distance. The truth's arrays have hw cells a side and the window's cell 0 at their cell of; the sign is one for all */
enum { KD = 6, K_N = 0, K_OFF = KD, K_NN = 2 * KD, K_NR, K_T, K_P, K_SN, K_SR, K_MR, NK };   /* K_SN: of the next sheets how many the net is sure of, K_SR: of these right, K_MR: right when plain distance speaks where it is not sure */
static const float *SURE;   /* for bjudge: the net's `sure` (over 0: more likely right than not) beside its ph, or null */
static double SUD;          /* and distance's turns a cell */
static int KJ[KD] = {6, 16, 32, 64, 128, 192}, HV = 2;   /* HV: a cell in voxels of 9.6 um, or 1 */
static void scales(void)   /* pairs the same way apart in um whether a cell is 19.2 or 9.6 of them */
{
    if (HV == 1 || CE * GUM > 14) return;
    memcpy(BD, (int[8]){4, 12, 32, 80, 128, 160, 192, 384}, sizeof BD), memcpy(KJ, (int[KD]){12, 32, 64, 128, 192, 384}, sizeof KJ), SD = 12, HV = 1;
}
/* the sign of a net's turns, by pairs 12 voxels of 9.6 um apart. even: what its steps are to be multiplied by, with the sign, that pairs 32 voxels and over a turn apart add up to as many turns as the true ones ("turns counted for one" is 1 then) */
static double bsign(const float *ph, int64_t h, const bwin *w, int64_t hw, int64_t of, int64_t lo, int64_t hi, double *even)
{
    double d = 0, t = 0, p = 0;
    for (int k = 0; k < (even ? 2 : 1); k++) for (int64_t z = lo; z < hi; z++) for (int64_t y = lo; y < hi; y++) for (int64_t x = lo; x < hi; x++) for (int a = 0; a < 3; a++) {
        const int64_t c[3] = {z, y, x}, i = (z * h + y) * h + x, j = i + KJ[k] * (a == 0 ? h * h : a == 1 ? h : 1), I = ((z + of) * hw + y + of) * hw + x + of, K = I + KJ[k] * (a == 0 ? hw * hw : a == 1 ? hw : 1);
        if (c[a] + KJ[k] >= hi || !w->pap[I] || !w->pap[K]) continue;
        const double dp = ph[j] - ph[i], dt = w->t[K] - w->t[I];
        if (!k) d += dp * dt; else if (fabs(dt) > 1) t += fabs(dt), p += dt < 0 ? -dp : dp;
    }
    const double s = d < 0 ? -1 : 1;
    if (even) *even = s * p > .05 * t ? t / p : s;   /* (no such pairs, or a net that counts next to nothing: as it is) */
    return s;
}
static double bdens(const bwin *w, int64_t hw, int64_t lo, int64_t hi)
{
    double ab = 0, a2 = 0;
    for (int64_t z = lo; z < hi; z++) for (int64_t y = lo; y < hi; y++) for (int64_t x = lo; x < hi; x++) for (int a = 0; a < 3; a++) {
        const int64_t c[3] = {z, y, x}, i = (z * hw + y) * hw + x, j = i + KJ[0] * (a == 0 ? hw * hw : a == 1 ? hw : 1);
        if (c[a] + KJ[0] >= hi || !w->pap[i] || !w->pap[j]) continue;
        const double d = KJ[0] * DIST(i, j, a);
        ab += d * (w->t[j] - w->t[i]), a2 += d * d;
    }
    return ab / fmax(a2, 1e-9);
}
static void bjudge(const float *ph, int64_t h, const bwin *w, int64_t hw, int64_t of, int64_t lo, int64_t hi, const uint8_t *sel, double k_, double o[NK])   /* k_: the sign, or distance's turns a cell */
{
    const int64_t st[3] = {h * h, h, 1}, sw[3] = {hw * hw, hw, 1};
    for (int k = 0; k < KD; k++) for (int a = 0; a < 3; a++) for (int64_t z = lo; z < hi; z++) for (int64_t y = lo; y < hi; y++) for (int64_t x = lo; x < hi; x++) {
        const int64_t c[3] = {z, y, x}, D = KJ[k];
        if (c[a] + D >= hi) break;
        const int64_t I = ((z + of) * hw + y + of) * hw + x + of, K = I + D * sw[a], i = (z * h + y) * h + x, j = i + D * st[a];
        if (!w->pap[I] || !w->pap[K] || (sel && (!sel[I] || !sel[K]))) continue;
        const double dt = w->t[K] - w->t[I], dp = ph ? k_ * (double)(ph[j] - ph[i]) : (double)D * DIST(I, K, a) * k_, e = fabs(dp - dt);
        o[K_N + k]++, o[K_OFF + k] += e > .5;
        if (!k && fabs(dt) > .75) { const int s = !ph || !SURE || SURE[i] > 0; o[K_NN]++, o[K_NR] += e < .5, o[K_SN] += s, o[K_SR] += s && e < .5, o[K_MR] += s ? e < .5 : fabs((double)D * DIST(I, K, a) * SUD - dt) < .5; }
        if (k == 1 && fabs(dt) > 1) o[K_T] += fabs(dt), o[K_P] += dt < 0 ? -dp : dp;
    }
}
static bwin *BV;
static double FALL0 = 0, FALLR = .02;   /* --fall STEP,SHARE: the learning rate falls from --lr at STEP (warm-up first) along half a cosine to that share of it at --steps: a stage that goes on from an older net has a curve of its own */
static int KEEP = 1;   /* --cell 4: a window made serves so many steps, turned on the card between them. The loader then counts makings, not steps */
static int CARD, NSLOT = 6;   /* CARD: windows made on the card (src/grid24.h); so many batches of crops kept for it */
static int EACH;   /* --each 1: a window from each box to check on, in the list's order, and a line of scores for each */
static void blist(const char *l, int q) { if (CARD) gload(l, q); else load_list(l, q); }
static uint8_t **BL_;         /* the windows' wide looks */
static float *BLM;
/* a window as it lies, made on the card and brought back; v: whose wide look it is. 0: made */
static int gvalwin(bwin *w, int v, int q, int64_t line, uint64_t r)
{
    crop_ c = cropalloc(1);
    for (int k = 0; gread(&c, 0, q, line, rn(&r)); k++) if (k > (line < 0 || EACH ? 200 : 20)) return cfree(&c), 1;
    float *p = xm(4 * NG), gain[125], pen[2], *pap = xm(4 * (size_t)H3), *crk = xm(4 * (size_t)H3), *nn = xm(12 * (size_t)H3);
    int32_t str[6];
    gdraw(&c, 0, 1, 0, 0, p, str, gain, pen);
    nt_step_begin();
    const gwin g = gmake(&c, nullptr, 1, p, str, gain, nullptr, 0);
    const int two[3] = {2, 2, 2};
    nt ms = nt_reshape(g.ms, 5, (int64_t[]){1, 2, 1, 1, 1});
    nt_out_u8(nt_cast(nt_pixel_shuffle(nt_mul(nt_adds(nt_add(nt_div(g.x, cut(ms, 1, 1, 2)), cut(ms, 1, 0, 1)), .5), g.fg), two), NT_U8), w->u);
    nt_out(g.l.t, w->t), nt_out(g.pap, pap), nt_out(g.crk, crk), nt_out(g.ms, w->ms), nt_out(g.nn, nn);
    if (LOOK) nt_out_u8(nt_cast(nt_pixel_shuffle(g.rw, two), NT_U8), BL_[v]);
    nt_step_end();
    memset(w->hot, 0, (size_t)H3);
    for (int64_t i = 0; i < H3; i++) w->pap[i] = pap[i] > .5f, w->crk[i] = crk[i] > .5f;
    for (int64_t i = 0; i < H3; i++) for (int a = 0; a < 3; a++) w->n[3 * i + a] = (int8_t)nn[a * H3 + i];
    free(p), free(pap), free(crk), free(nn), cfree(&c);
    return 0;
}
static void bvalwins(int q)
{
    BV = xm(sizeof(bwin) * (size_t)(VN + 1));
    const double a = HARD;
    HARD = 0;
    for (int v = 0; v < VN; v++) {
        uint64_t r = 0x5eed0000ull + (uint64_t)v * 31337;
        BV[v] = bwalloc(1);
        if (CARD) {
            if (!v && LOOK) BL_ = xm(sizeof *BL_ * (size_t)VN), BLM = xm(8 * (size_t)VN);
            if (LOOK) BL_[v] = nt_host_alloc((size_t)LOOK * (size_t)LOOK * (size_t)LOOK);
            if (gvalwin(&BV[v], v, q, EACH ? v % GN[q] : -1, r)) die("no windows to check on", nullptr);
        } else for (int k = 0; bmake(&BV[v], q, rn(&r), 0, 0, nullptr, nullptr); k++) if (k > 200) die("no windows to check on", nullptr);
        if (v & 1) {   /* every other one with blobs */
            bwin *w = &BV[v];
            const float g[3] = {w->ms[0], w->ms[0] + 1 / w->ms[1], 6};
            const double z = 9.6 / GUM;
            for (int k = 0, n = (int)(HOT * (double)S3 / 3e5 / (z * z * z)) + 1; k < n; k++) {
                double c[3], h[3];
                for (int d = 0; d < 3; d++) c[d] = ru(&r) * (double)S, h[d] = fmin((20 + 44 * ru(&r)) * z, (double)S / 4);
                blob(w->u, w->hot, S, 0, c, h, 1 + k % 3, (int)(8 * z), g, &r);
                for (int64_t i = 0; LOOK && i < (int64_t)LOOK * LOOK * LOOK; i++) {
                    const double f = WUM / GUM, m = (double)(S - 1) / 2, l = (double)(LOOK - 1) / 2, a = (m + f * ((double)(i / LOOK / LOOK) - l) - c[0]) / h[0], b = (m + f * ((double)(i / LOOK % LOOK) - l) - c[1]) / h[1], e = (m + f * ((double)(i % LOOK) - l) - c[2]) / h[2];
                    if (a * a + b * b + e * e < 1 && BL_[v][i]) BL_[v][i] = (uint8_t)g[0];
                }
            }
        }
        if (LOOK) stats(BL_[v], (int64_t)LOOK * LOOK * LOOK, BLM + 2 * v);
    }
    HARD = a;
}
static void brow(FILE *f, int64_t step, const char *nm, const double *o)
{
    char l[700];
    int n = snprintf(l, sizeof l, "%s %lld %-13s over 1/2 turn off at %d %d %d %d %d %d voxels", f ? "val" : "check", (long long)step, nm, KJ[0] * HV, KJ[1] * HV, KJ[2] * HV, KJ[3] * HV, KJ[4] * HV, KJ[5] * HV);
    for (int k = 0; k < KD; k++) n += snprintf(l + n, sizeof l - (size_t)n, o[K_N + k] > 0 ? " %.4f" : " -", o[K_OFF + k] / fmax(o[K_N + k], 1));
    snprintf(l + n, sizeof l - (size_t)n, " | next sheet right %.4f | turns kept %.3f | sure of %.3f, correct there %.4f, with distance elsewhere %.4f\n", o[K_NR] / fmax(o[K_NN], 1), o[K_P] / fmax(o[K_T], 1e-9), o[K_SN] / fmax(o[K_NN], 1), o[K_SR] / fmax(o[K_SN], 1), o[K_MR] / fmax(o[K_NN], 1));
    fputs(l, stdout);
    if (f) fputs(l, f), fflush(f);
}
static void bvalidate(int64_t step, FILE *f)
{
    float *ph = xm(4 * (size_t)H3), *su = xm(4 * (size_t)H3);
    double s[NK] = {0}, d[NK] = {0}, sh[NK] = {0}, dh[NK] = {0};
    for (int v = 0; v < VN; v++) {
        bwin *w = &BV[v];
        nt fg;
        nt_step_begin();
        const outs a = LOOK ? bnetf(folded(w->u, w->ms, 1, S), folded(BL_[v], BLM + 2 * v, 1, LOOK), 1) : anet(w->u, w->ms, 1, &fg);
        nt_out(a.ph, ph), nt_out(a.sure, su), nt_step_end();
        const double g = bsign(ph, H, w, H, 0, 0, H, nullptr), k = bdens(w, H, 0, H);
        SURE = su, SUD = k;
        double o[NK] = {0}, od[NK] = {0};
        bjudge(ph, H, w, H, 0, 0, H, nullptr, g, o), bjudge(nullptr, H, w, H, 0, 0, H, nullptr, k, od);
        for (int i = 0; i < NK; i++) s[i] += o[i], d[i] += od[i];
        if (EACH && CARD) {   /* each window by itself, with its box's name: which place, which scroll does the net fail on */
            const char *at = GL[1][v % GN[1]].b.path, *e = strrchr(at, '/');
            printf("each %lld %-24s", (long long)step, e ? e + 1 : at);
            for (int i = 0; i < KD; i++) if (o[K_N + i] > 0) printf(" %d: %.4f (distance %.4f)", KJ[i] * HV, o[K_OFF + i] / o[K_N + i], od[K_OFF + i] / o[K_N + i]);
            printf(" | next sheet %.4f | turns kept %.3f\n", o[K_NR] / fmax(o[K_NN], 1), o[K_P] / fmax(o[K_T], 1e-9));
        }
        if (v & 1) bjudge(ph, H, w, H, 0, 0, H, w->hot, g, sh), bjudge(nullptr, H, w, H, 0, 0, H, w->hot, k, dh);
    }
    if (OFF[0]) { char a[64], b[64]; snprintf(a, sizeof a, "no %s", OFF), snprintf(b, sizeof b, "no %s, blobs", OFF), brow(f, step, a, s), brow(f, step, b, sh); }
    else brow(f, step, "net", s), brow(f, step, "distance", d), brow(f, step, "net, blobs", sh), brow(f, step, "dist., blobs", dh);
    fflush(stdout), free(ph), free(su), SURE = nullptr;
}

/* ---- options, the net's file ---- */
static int WATCH, FLATN = 500;
static double INB;   /* --inb V: the size (rms) of a new net's biases in its first layer; 0: none, but .1 with --near */
static double FLAT;   /* --flat F, 0: never: a run whose turns' loss over FLATN steps is still over F of a constant answer's, 3 FLATN steps after it began, stops with exit 4 */
static int64_t UNTIL;   /* a run stops after so many steps, its learning rate still that of --steps: for growing in stages */
static struct { const char *vl, *from; int64_t start, warm, save, ve, side; int nw, infer; double lr, mins, wd, ema, eps; } O = {nullptr, nullptr, 0, 200, 500, 1000, 512, 6, 0, 4e-4, 0, .01, .999, 1e-15};   /* eps: Adam's; at the usual 1e-8 the trial's nets at 512^3 had up to half of a layer's gradients under it: those weights stood still */
static void cells(void)
{
    if (CE != 2 && CE != 4 && CE != 8) die("--cell: 2, 4 or 8", nullptr);
    for (OL = 0; 2 << OL < CE; OL++) ;
    if (LV < OL + 2) die("--w: too few levels for --cell", nullptr);
    scales();
}
static int KNOWN;   /* the net's sizes were read from its net.txt: --cell 4 beside it changes none of them */
static const char *FORBID;   /* --forbidden */
static void bopts(int argc, char **argv, int i0)
{
    for (int i = i0; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--cell") && atoi(argv[i + 1]) == 4) {   /* the net and the voxel for 2.4 um, unless told otherwise */
        CARD = 1, SLO = SHI = 1;
        if (KNOWN) continue;
        LV = 6, GUM = 2.4;
        memcpy(EW, (int[8]){8, 16, 64, 128, 192, 320}, sizeof EW), memcpy(EN, (int[8]){0, 0, 1, 2, 2, 2}, sizeof EN), memcpy(DE, (int[8]){0, 0, 1, 1, 1}, sizeof DE);
    }
    for (int i = i0; i < argc; i += 2) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) die("no value for", a);
        const struct { const char *n; double *d; int64_t *l; int *i; } Q[] = {{"--steps", .l = &STEPS}, {"--until", .l = &UNTIL}, {"--lr", .d = &O.lr}, {"--batch", .l = &BATCH}, {"--side", .l = &O.side}, {"--att", .i = &ATT}, {"--attw", .i = &ATW}, {"--rb", .i = &RB}, {"--norms", .i = &NORMS},
            {"--minutes", .d = &O.mins}, {"--warmup", .l = &O.warm}, {"--start", .l = &O.start}, {"--hard", .d = &HARD}, {"--touch", .d = &TOUCH}, {"--gap", .d = &GAP}, {"--circ", .d = &CIRC}, {"--perm", .i = &PERM}, {"--grey", .i = &GREY}, {"--each", .i = &EACH}, {"--scanner", .d = &SCANNER}, {"--val-n", .i = &VN},
            {"--val-every", .l = &O.ve}, {"--save", .l = &O.save}, {"--workers", .i = &O.nw}, {"--fixed", .i = &FIXED}, {"--serve", .i = &SERVE}, {"--pool", .i = &NPOOL}, {"--fresh", .i = &FRESH}, {"--round", .i = &ROUND}, {"--wd", .d = &O.wd}, {"--eps", .d = &O.eps}, {"--ema", .d = &O.ema},
            {"--keep", .i = &KEEP}, {"--watch", .i = &WATCH}, {"--flat", .d = &FLAT}, {"--flat-steps", .i = &FLATN}, {"--hot", .d = &HOT}, {"--hotw", .d = &HOTW}, {"--cut", .d = &CUT}, {"--far", .d = &FAR}, {"--infer", .i = &O.infer},
            {"--um", .d = &GUM}, {"--out", .i = &OUTIN}, {"--outsign", .i = &OUTS}, {"--outj", .d = &OUTJ}, {"--look", .i = &LOOK}, {"--lookum", .d = &WUM}, {"--card", .i = &CARD}, {"--slots", .i = &NSLOT}, {"--near", .d = &GNEAR}, {"--inb", .d = &INB}, {"--way", .d = &WAY},
            {"--real", .i = &REAL}, {"--uses", .i = &USES}, {"--least", .i = &LEAST}};
        size_t k = 0;
        for (; k < sizeof Q / sizeof *Q && strcmp(a, Q[k].n); k++) ;
        if (k < sizeof Q / sizeof *Q) { if (Q[k].d) *Q[k].d = atof(v); if (Q[k].l) *Q[k].l = atoll(v); if (Q[k].i) *Q[k].i = atoi(v); }
        else if (!strcmp(a, "--cell")) CE = atoi(v);
        else if (!strcmp(a, "--fall")) { if (sscanf(v, "%lf,%lf", &FALL0, &FALLR) != 2 || FALL0 < 0 || FALLR < 0 || FALLR > 1) die("option", a); }
        else if (!strcmp(a, "--hotr")) { if (sscanf(v, "%lf,%lf", &HLO, &HHI) != 2 || HLO <= 0 || HHI <= HLO) die("option", a); }
        else if (!strcmp(a, "--nearr")) { if (sscanf(v, "%lf,%lf", &NLO, &NHI) != 2 || NLO <= 0 || (NHI && NHI <= NLO)) die("option", a); }
        else if (!strcmp(a, "--w")) LV = ints(v, EW, 8);
        else if (!strcmp(a, "--enc")) memset(EN, 0, sizeof EN), ints(v, EN, 8);
        else if (!strcmp(a, "--dec")) memset(DE, 0, sizeof DE), ints(v, DE, 8);
        else if (!strcmp(a, "--val")) O.vl = v;
        else if (!strcmp(a, "--from")) O.from = v;
        else if (!strcmp(a, "--mix")) MIX = v;
        else if (!strcmp(a, "--forbidden")) FORBID = v;
        else if (!strcmp(a, "--mixs")) { if (sscanf(v, "%lf,%lf,%lf", MIXS, MIXS + 1, MIXS + 2) < 1) die("option", a); }
        else if (!strcmp(a, "--seed")) SEED = strtoull(v, nullptr, 10);
        else if (strcmp(a, "--scale") || sscanf(v, "%lf,%lf", &SLO, &SHI) != 2 || SLO <= 0 || SHI < SLO) die("option", a);
    }
    if (LV < 2 || BATCH < 1 || BATCH > 64 || O.nw < 1 || O.nw > 64 || STEPS < 1 || O.save < 1 || O.ve < 1 || (ATT && ATW % 48) || SERVE < 1 || (!CARD && SERVE > (PERM ? 48 : 8)) || NSLOT < 2 || NSLOT > 64 || KEEP < 1 || KEEP > 64 || (KEEP > 1 && (!CARD || !PERM)) || LOOK % 16 || (LOOK && (!ATT || !CARD)) || (CE > 2 && !CARD) || GNEAR < 0 || GNEAR > 1 || (GNEAR > 0 && (!CARD || LOOK))) die("bad settings", nullptr);
    cells(), bside(O.side);
}
static void bconf(const char *ckpt, int write)
{
    char p[1200], l[300];
    snprintf(p, sizeof p, "%s", ckpt);
    char *s = strrchr(p, '/');
    snprintf(s ? s + 1 : p, 16, "net.txt");
    FILE *f = fopen(p, write ? "w" : "r");
    if (!f) die("no sizes of the net:", p);
    if (write) {
        fprintf(f, "bignet 1\nw "); for (int i = 0; i < LV; i++) fprintf(f, "%d%c", EW[i], i + 1 < LV ? ',' : '\n');
        fprintf(f, "enc "); for (int i = 0; i < LV; i++) fprintf(f, "%d%c", EN[i], i + 1 < LV ? ',' : '\n');
        fprintf(f, "dec "); for (int i = 0; i < LV; i++) fprintf(f, "%d%c", DE[i], i + 1 < LV ? ',' : '\n');
        fprintf(f, "cell %d\num %g\nlook %d\nlookum %g\n", CE, GUM, LOOK, WUM);
        fprintf(f, "norms %d\nway %g\n", NORMS, WAY);
        if (OUTIN) fprintf(f, "out 1\n");
        fprintf(f, "att %d\nattw %d\nrb %d\nside %lld\nbatch %lld\nsteps %lld\ntrained on %d synthetic boxes or scrolls\n", ATT, ATW, RB, (long long)S, (long long)BATCH, (long long)STEPS, NB[0]);
    } else {
        int big = 0;
        long long sd = 0;
        NORMS = 0;   /* (a net from before 2026-12-26 says nothing of them) */
        while (fgets(l, sizeof l, f)) {
            if (!strncmp(l, "w ", 2)) LV = ints(l + 2, EW, 8);
            if (!strncmp(l, "enc ", 4)) memset(EN, 0, sizeof EN), ints(l + 4, EN, LV);
            if (!strncmp(l, "dec ", 4)) memset(DE, 0, sizeof DE), ints(l + 4, DE, LV);
            sscanf(l, "bignet %d", &big), sscanf(l, "att %d", &ATT), sscanf(l, "attw %d", &ATW), sscanf(l, "rb %d", &RB), sscanf(l, "norms %d", &NORMS), sscanf(l, "way %lf", &WAY), sscanf(l, "out %d", &OUTIN), sscanf(l, "cell %d", &CE), sscanf(l, "um %lf", &GUM), sscanf(l, "look %d", &LOOK), sscanf(l, "lookum %lf", &WUM);
            if (sscanf(l, "side %lld", &sd) == 1) O.side = sd;
        }
        KNOWN = 1;
        if (CE > 2) CARD = 1;
        if (big) cells();
        if (!big) OLD = 1, LV = 4, WID = 32, ATT = 6, netconf(ckpt);   /* (cube.c's, for the scores beside each other) */
    }
    if (fclose(f)) die("cannot write", p);
}
static void bready(const char *ckpt)
{
    uint8_t *u = nt_host_alloc((size_t)S3);
    float ms[2] = {0}, *sink = xm(4 * (size_t)H3);
    nt fg;
    memset(u, 0, (size_t)S3), nt_step_begin(), nt_out(LOOK ? bnetf(folded(u, ms, 1, S), folded(u, ms, 1, LOOK), 1).ph : anet(u, ms, 1, &fg).ph, sink), netload(ckpt), nt_step_end(), free(sink), nt_host_free(u);
    const double sb = INB > 0 ? INB : GNEAR > 0 ? .1 : 0;
    for (int i = 0; i < NR && sb > 0 && !strcmp(ckpt, "-"); i++) if (!strcmp(REG[i].nm, "in.b")) {   /* a new net's biases are 0, an empty cell is 0 at every level, and each cellnorm on its way multiplies its gradient by 300: with half a window emptied by --near the first step's was no number */
        float v[2048];
        for (int k = 0; k < EW[0] && k < 2048; k++) { uint64_t r = SEED * 1000 + 11 + (uint64_t)k * 7919; v[k] = (float)((ru(&r) + ru(&r) + ru(&r) - 1.5) * 2 * sb); }
        nt_param_set(REG[i].p, v);
    }
}

static int st(const char *p) { const size_t n = strlen(p); return n > 12 && !strcmp(p + n - 12, ".safetensors"); }
static int nload(const char *p) { return st(p) ? nt_load_safetensors(p) : nt_load(p); }
/* ---- training ---- */
enum { BQ = 3 };
static struct { bwin w; _Atomic int left, full; } Q[BQ];
static void *bworker(void *)
{
    bwin one = bwalloc(1);
    for (;;) {
        const int64_t i = atomic_fetch_add(&NEXT, 1), s = i / BATCH, b = i % BATCH;
        while (s >= atomic_load(&DONE) + BQ) { if (atomic_load(&STOP)) return bwfree(&one), nullptr; usleep(500); }
        uint64_t r = SEED * 1000003 + (uint64_t)(FIXED ? i % FIXED : i) * 7919;
        for (int k = 0; bmake(&one, 0, rn(&r), 1, settle(s), nullptr, nullptr); k++) if (atomic_load(&STOP)) return bwfree(&one), nullptr; else if (k > 200) die("no windows with papyrus", nullptr);
        bwin *w = &Q[s % BQ].w;
        memcpy(w->u + b * S3, one.u, (size_t)S3), memcpy(w->t + b * H3, one.t, 4 * (size_t)H3), memcpy(w->ms + 2 * b, one.ms, 8), memcpy(w->pen + 2 * b, one.pen, 8);
        for (int k = 0; k < L_Q; k++) memcpy(w->lab + (k * BATCH + b) * H3, one.lab + k * H3, (size_t)H3);
        memcpy(w->lab + (L_Q * BATCH + 6 * b) * H3, one.lab + L_Q * H3, (size_t)(6 * H3));
        if (atomic_fetch_sub(&Q[s % BQ].left, 1) == 1) atomic_store(&Q[s % BQ].full, 1);
    }
}
/* --serve K: windows drawn ahead into a store of two blocks; a block is SM K steps, whose first SM steps' windows come round K times. Drawers fill the store, servers turn its windows into the steps' batches */
enum { SM = 8 };
static struct { bwin w; _Atomic int64_t id; _Atomic int left; } *ST;   /* id: the window in it + 1; left: uses to come, 0: free */
static _Atomic int64_t DRAWN;
static int64_t SFROM;
static void *bdrawer(void *)
{
    bwin one = bwalloc(1);
    const int64_t M = SM * BATCH, n = 2 * M;
    for (;;) {
        const int64_t i = atomic_fetch_add(&DRAWN, 1), s0 = i / M * SM * SERVE + i % M / BATCH;
        int uses = 0;
        for (int c = 0; c < SERVE; c++) uses += s0 + c * SM >= SFROM;
        if (!uses) { atomic_store(&ST[i % n].id, i + 1); continue; }   /* (a run that goes on: used up before) */
        while ((i - n >= SFROM / (SM * SERVE) * M && atomic_load(&ST[i % n].id) != i - n + 1) || atomic_load(&ST[i % n].left)) { if (atomic_load(&STOP)) return bwfree(&one), nullptr; usleep(2000); }
        uint64_t r = SEED * 1000003 + (uint64_t)(FIXED ? i % FIXED : i) * 7919;
        for (int k = 0; bmake(&one, 0, rn(&r), 1, 0, nullptr, nullptr); k++) if (atomic_load(&STOP)) return bwfree(&one), nullptr; else if (k > 200) die("no windows with papyrus", nullptr);
        bwin *w = &ST[i % n].w;
        memcpy(w->u, one.u, (size_t)S3), memcpy(w->t, one.t, 4 * (size_t)H3), memcpy(w->lab, one.lab, (size_t)(NLAB * H3)), memcpy(w->ms, one.ms, 8), memcpy(w->dir, one.dir, sizeof one.dir);
        atomic_store(&ST[i % n].left, uses), atomic_store(&ST[i % n].id, i + 1);
    }
}
static void *bserver(void *)
{
    const int64_t M = SM * BATCH;
    for (;;) {
        const int64_t i = atomic_fetch_add(&NEXT, 1), s = i / BATCH, b = i % BATCH, in = s % (SM * SERVE), id = s / (SM * SERVE) * M + in % SM * BATCH + b, sl = id % (2 * M);
        while (s >= atomic_load(&DONE) + BQ || atomic_load(&ST[sl].id) != id + 1) { if (atomic_load(&STOP)) return nullptr; usleep(500); }
        const int c = (int)(in / SM);
        bturn(&ST[sl].w, &Q[s % BQ].w, b, BATCH, bway(id, c), settle(s)), atomic_fetch_sub(&ST[sl].left, 1);
        if (atomic_fetch_sub(&Q[s % BQ].left, 1) == 1) atomic_store(&Q[s % BQ].full, 1);
    }
}
/* --cell 4: batches of crops, NSLOT of them side by side, step s taking number s mod NSLOT; each serves SERVE of the steps that come to it and is then replaced, the slots not all at once */
static struct { crop_ w; _Atomic int64_t id, got; } *GS;   /* got: crops read into it so far */
static int64_t gid(int64_t s) { const int64_t k = s % NSLOT; return (s / NSLOT + k * SERVE / NSLOT) / SERVE * NSLOT + k; }
static pthread_mutex_t GMU = PTHREAD_MUTEX_INITIALIZER;
static void *gloader(void *)   /* a thread takes a crop, not a batch: a slot is free for a few steps only, and its batch of 32 took one thread 11 s */
{
    static int64_t at, nb;   /* the batch being given out: its first step, crops given */
    const int first = STREAM || SCANNER > 0;   /* a crop that takes seconds is made before its slot is free, beside the slots, and then only copied */
    crop_ c = first ? cropalloc(1) : (crop_){0};
    for (;;) {
        pthread_mutex_lock(&GMU);
        if (!nb) for (at = atomic_load(&NEXT); at - NSLOT >= SFROM && gid(at) == gid(at - NSLOT);) at++;
        const int64_t s = at, b = nb;
        if (++nb == BATCH) nb = 0, atomic_store(&NEXT, s + 1);
        pthread_mutex_unlock(&GMU);
        const int64_t id = gid(s), i = id * BATCH + b;
        uint64_t r = SEED * 1000003 + (uint64_t)(FIXED ? i % FIXED : i) * 7919;
        for (int k = 0; first && gread(&c, 0, 0, -1, rn(&r)); k++) if (atomic_load(&STOP)) return nullptr; else if (k > 200) die("no windows with papyrus", nullptr);
        while (atomic_load(&DONE) <= s - NSLOT) { if (atomic_load(&STOP)) return nullptr; usleep(500); }
        for (int k = 0; !first && gread(&GS[s % NSLOT].w, b, 0, -1, rn(&r)); k++) if (atomic_load(&STOP)) return nullptr; else if (k > 200) die("no windows with papyrus", nullptr);
        if (first) cropcopy(&GS[s % NSLOT].w, b, &c);
        if (atomic_fetch_add(&GS[s % NSLOT].got, 1) % BATCH == BATCH - 1) atomic_store(&GS[s % NSLOT].id, id + 1);   /* (a slot's next batch is not begun before this one is used up) */
    }
}
typedef struct { float *p, *gain, *pen, *rnd; int32_t *str; } guse;
static guse gusealloc(void) { return (guse){xm(4 * NG * (size_t)BATCH), xm(500 * (size_t)BATCH), calloc((size_t)BATCH, 8), nt_host_alloc(3 * (size_t)(BATCH * (S * S + (int64_t)LOOK * LOOK))), xm(24 * (size_t)BATCH)}; }
static int gop(int64_t s) { uint64_t r = SEED * 6700417 + (uint64_t)s * 7919; const int f = (int)(rn(&r) % 3); return 3 * f + (int)(rn(&r) % 3); }
static void gdraws(const crop_ *w, guse *u, int64_t s, double conv_)
{
    planes(u->rnd, BATCH, S / 2, SEED * 65537 + 2 * (uint64_t)s), planes(u->rnd + 3 * BATCH * S * S / 4, BATCH, LOOK / 2, SEED * 65537 + 2 * (uint64_t)s + 1);
    for (int64_t b = 0; b < BATCH; b++) gdraw(w, b, SEED * 7368787 + (uint64_t)(s * BATCH + b) * 104729, 1, conv_, u->p + b * NG, u->str + 6 * b, u->gain + 125 * b, u->pen + 2 * b);
}
/* another box's crops for --near's windows of step s: a slot that no loader touches before this step is over (its next batch is the one it holds). None (the first steps, --serve 1): nothing lies beyond */
static const crop_ *gother(guse *u, int64_t s)
{
    if (GNEAR <= 0) return nullptr;
    for (int64_t t = s + 1; t < s + NSLOT; t++) if (t - NSLOT >= SFROM && gid(t) == gid(t - NSLOT)) return &GS[t % NSLOT].w;
    for (int64_t b = 0; b < BATCH; b++) u->p[b * NG + G_NO] = 0;
    return &GS[s % NSLOT].w;
}
static void memline(double t)
{
    const nt_mem_info m = nt_mem_last();
    printf("bignet: needs %.2f GB, arena %.2f, parameters %.2f, host %.2f; %d recomputed, %d offloaded, floor %.3f s; the first step %.1f s\n", (double)m.live / 1e9, (double)m.arena / 1e9, (double)m.params / 1e9, (double)m.host / 1e9, m.recompute, m.offload, m.step_s + m.extra_s, t), fflush(stdout);
}
/* boxes of real scans are learnt from only when the file of forbidden places has been read; drawn ones alone are asked about when it is there */
static void askfile(void)
{
    const char *f = FORBID ? FORBID : getenv("FORBIDDEN"), *why = REAL || (f && *f) ? fb_load(f) : nullptr;
    if (why) die(why, f);
    if ((ASKS = FBN > 0)) printf("bignet: %d scans may be learnt from but for %d forbidden places (%s)\n", FBS, FBN - FBS, f), fflush(stdout);
}
/* bignet forbidden FILE USE: lines `scroll scan z y x z y x` from stdin; for each why it may not be used, or free */
static int cmd_forbidden(const char *f, const char *use)
{
    char l[400], s[64], v[64];
    double a[3], b[3];
    const char *why = fb_load(f);
    if (why) die(why, f);
    while (fgets(l, sizeof l, stdin)) { if (sscanf(l, "%63s %63s %lf %lf %lf %lf %lf %lf", s, v, a, a + 1, a + 2, b, b + 1, b + 2) != 8) die("a line that is not good", l); why = fb_ask(use, s, v, a, b), puts(why ? why : "free"); }
    return 0;
}
static int cmd_btrain(int argc, char **argv, int plan)
{
    const char *out = plan ? nullptr : argv[3];
    VN = 4, HARD = 0, SLO = .9;
    bopts(argc, argv, plan ? 2 : 4);
    const double t00 = now();
    char p[1200] = "", tmp[1210], nn[1200];
    noise_init();
    if (!plan) {
        struct stat ds;
        askfile();
        if (CARD && !stat(argv[2], &ds) && S_ISDIR(ds.st_mode)) {
            sopen(argv[2]);
            for (const char *m = MIX; m && *m; m += *m == ',') { char l[1200]; const int n = (int)strcspn(m, ","); if (NMIX == MIXN) die("--mix: too many lists", nullptr); snprintf(l, sizeof l, "%.*s", n, m), blist(l, 2 + NMIX++), m += n; }
        } else blist(argv[2], 0);
        if (O.vl) blist(O.vl, 1); else VN = 0;
        if (CARD) gsize();
        mkdir(out, 0755), snprintf(p, sizeof p, "%s/last.nwc", out), snprintf(nn, sizeof nn, "%s/net.nwc", out), bconf(p, 1);
        if (VN) bvalwins(1);
    } else VN = 0, STEPS = 1;
    for (int i = 0; !CARD && i < (plan ? 1 : BQ); i++) Q[i].w = bwalloc(BATCH), atomic_store(&Q[i].left, (int)BATCH);
    guse use = gusealloc();
    if (CARD) {
        if (plan) NSLOT = 1, gsize();
        if (!(GS = calloc((size_t)NSLOT, sizeof *GS))) die("no memory", nullptr);
        for (int i = 0; i < NSLOT; i++) GS[i].w = cropalloc(BATCH);
        printf("bignet: windows made on the card from crops of %lld, %d batches of them, each serving %d steps: %.1f GB of memory\n", (long long)GE, NSLOT, SERVE, (double)NSLOT * (double)BATCH * ((double)(GE * GE * GE) + 9 * (double)(GC * GC * GC) + (double)(LOOK ? GW * GW * GW : 0)) / 1e9), fflush(stdout);
        if (plan) memset(GS[0].w.ct, 100, (size_t)(BATCH * GE * GE * GE)), memset(GS[0].w.mk, 1, (size_t)(BATCH * GC * GC * GC)), memset(GS[0].w.see, 255, (size_t)(BATCH * GC * GC * GC)), memset(GS[0].w.nv, 200, (size_t)(3 * BATCH * GC * GC * GC)), memset(GS[0].w.ph, 0, 4 * (size_t)(BATCH * GC * GC * GC));
        if (plan && LOOK) memset(GS[0].w.wd, 100, (size_t)(BATCH * GW * GW * GW));
    } else if (plan) memset(Q[0].w.u, 100, (size_t)(BATCH * S3)), memset(Q[0].w.lab, 100, (size_t)(NLAB * BATCH * H3)), memset(Q[0].w.t, 0, 4 * (size_t)(BATCH * H3));
    float l[10];
    if (plan && O.infer) {
        float *sink = nt_host_alloc(4 * (size_t)(BATCH * H3));
        nt fg;
        const double t0 = now();
        nt_step_begin(), nt_out(LOOK ? bnetf(folded(GS[0].w.ct, use.pen, BATCH, S), folded(GS[0].w.wd, use.pen, BATCH, LOOK), BATCH).ph : bnet(CARD ? GS[0].w.ct : Q[0].w.u, use.pen, BATCH, &fg).ph, sink), nt_step_end(), memline(now() - t0);
        return 0;
    }
    if ((OUTW = OUTIN)) { if (!CARD || KEEP > 1) die("--out: with --cell 4, without --keep", nullptr); OUTV = calloc((size_t)(BATCH * 4 * OG * OG * OG), 4); }
    bready("-");
    const int n = NR;
    int64_t np = 0;
    nt *P = xm(sizeof(nt) * (size_t)n), *g = xm(sizeof(nt) * (size_t)n), *A = xm(sizeof(nt) * (size_t)n);
    float **hv = xm(sizeof(float *) * (size_t)n);
    for (int i = 0; i < n; i++) {
        int64_t sh[NT_MAXDIM];
        P[i] = REG[i].p, np += nt_numel(P[i]), hv[i] = xm(4 * (size_t)nt_numel(P[i]));
        for (int d = 0; d < nt_rank(P[i]); d++) sh[d] = nt_dim(P[i], d);
        snprintf(tmp, sizeof tmp, "ema.%s", REG[i].nm), A[i] = nt_state(tmp, nt_rank(P[i]), sh);
    }
    nt_opt opt;
    nt_opt_init(&opt, NT_ADAMW, n, P), opt.wd = O.wd, opt.beta2 = .99, opt.eps = O.eps;
    struct stat sb;
    int64_t s0 = 0;
    if (!plan && !stat(p, &sb)) { if (nt_load_opt(p, &opt)) die("cannot load", p); s0 = opt.t, opt.eps = O.eps; }
    else {
        if (O.from && !plan) { if (nload(O.from)) die("cannot load", O.from); opt.t = s0 = O.start; }
        for (int i = 0; i < n; i++) nt_param_get(P[i], hv[i]), nt_param_set(A[i], hv[i]);
    }
    printf("bignet: %d boxes or scrolls (%d to check on), net of %.2f M parameters, side %lld, batch %lld; from step %lld of %lld\n", NB[0], NB[1], (double)np / 1e6, (long long)S, (long long)BATCH, (long long)s0, (long long)STEPS);
    if (FALL0 > 0) printf("bignet: the rate falls from %g at step %.0f to %g at %lld\n", O.lr, FALL0 + (double)O.warm, O.lr * FALLR, (long long)STEPS);
    fflush(stdout);
    const int64_t m0 = CARD ? s0 / KEEP : s0;
    atomic_store(&NEXT, CARD ? m0 : s0 * BATCH), SFROM = m0, atomic_store(&DONE, m0);
    pthread_t th[64 + 4];
    int nth = 0;
    FILE *lf = nullptr, *vf = nullptr;
    if (!plan) {
        if (!CARD) pool_start();
        if (!CARD && SERVE > 1) {
            const int64_t n = 2 * SM * BATCH;
            if (!(ST = calloc((size_t)n, sizeof *ST))) die("no memory", nullptr);
            for (int64_t i = 0; i < n; i++) ST[i].w = (bwin){.u = xm((size_t)S3), .lab = xm((size_t)(NLAB * H3)), .t = xm(4 * (size_t)H3), .ms = calloc(2, 4)};
            SFROM = s0, atomic_store(&DRAWN, s0 / (SM * SERVE) * SM * BATCH), printf("bignet: each window serves %d steps, turned about; a store of %.1f GB\n", SERVE, (double)n * ((double)S3 + (NLAB + 4) * (double)H3) / 1e9);
            for (int i = 0; i < 4; i++) pthread_create(&th[nth++], nullptr, bserver, nullptr);
        }
        for (int i = 0; i < O.nw; i++) pthread_create(&th[nth++], nullptr, CARD ? gloader : SERVE > 1 ? bdrawer : bworker, nullptr);
        snprintf(tmp, sizeof tmp, "%s/train.tsv", out), lf = fopen(tmp, "a");
        snprintf(tmp, sizeof tmp, "%s/val.tsv", out), vf = fopen(tmp, "a");
        if (!lf || !vf) die("cannot write", tmp);
    }
    double av[10] = {0}, tl = now(), tw = 0, tm = 0, f5[2] = {0};
    int na = 0, flat = 0, ahead = 0;   /* ahead: this step's window was made while the last one's losses came in */
    float *wv = calloc((size_t)(2 * NW + 4 * n), 4);
    FILE *wf = nullptr;
    if (!plan && WATCH > 0) { snprintf(tmp, sizeof tmp, "%s/watch.tsv", out); if (!(wf = fopen(tmp, "a"))) die("cannot write", tmp); }
    for (int64_t s = s0; s < STEPS; s++) {
        bwin *w = &Q[plan ? 0 : s % BQ].w;
        const double t0 = now();
        const int64_t m = s / KEEP;
        const int make = s == s0 || s % KEEP == 0;
        while (!plan && (CARD ? make && atomic_load(&GS[m % NSLOT].id) != gid(m) + 1 : !atomic_load(&Q[s % BQ].full))) usleep(200);
        if (CARD && make && !ahead) gdraws(&GS[m % NSLOT].w, &use, m, settle(s));
        tw += now() - t0;
        const double sf = (double)s - FALL0, wu = (double)O.warm, len = (double)STEPS - FALL0 - wu;
        opt.lr = O.lr * (sf < wu ? fmax(sf + 1, 1) / wu : FALLR + (1 - FALLR) * .5 * (1 + cos(M_PI * (sf - wu) / (len > 0 ? len : 1))));
        const float cw = (float)(CIRC * fmin(fmax((double)s / (double)STEPS / .15 - 1, 0), 1)), ek = (float)(1 - fmin(O.ema, ((double)s + 1) / ((double)s + 10)));
        float gn2 = 0;
        nt fg;
        if (CARD && !ahead) {
            const double a = now();
            if (make) gstep(&GS[m % NSLOT].w, plan ? &GS[0].w : gother(&use, m), BATCH, use.p, use.str, use.gain, use.rnd); else gturn(BATCH, gop(s), settle(s), use.pen);
            tm += now() - a;
            if (s == s0) memline(now() - t0), tm = 0;
        }
        nt_step_begin();
        const int watch = WATCH > 0 && ((s + 1) % WATCH == 0 || s == s0);
        NWM = watch ? 0 : -1;
        const gkeep K = CARD ? gkept(BATCH) : (gkeep){0};
        OUTAT = OUTV;
        const outs o = CARD ? bnetf(gfold(K.x, K.ms, BATCH), LOOK ? gfold(K.xw, K.mw, BATCH) : (fold){0}, BATCH) : bnet(w->u, w->ms, BATCH, &fg);
        OUTAT = nullptr;
        const blab Y = CARD ? glab(BATCH) : (blab){0};
        const blosses L = CARD ? blossl(&o, &Y, use.pen, BATCH, &cw) : bloss(&o, w, BATCH, &cw);
        nt_grad(L.all, n, P, g);
        nt s2 = nt_const(0);
        for (int i = 0; i < n; i++) s2 = nt_add(s2, nt_sum_all(nt_square(g[i])));
        nt sc = nt_min(nt_const(1), nt_rsqrt(nt_adds(s2, 1e-12)));
        for (int i = 0; i < n; i++) g[i] = nt_mul(g[i], sc);
        if (watch) {
            for (int i = 0; i < NWM; i++) nt_out(WM[i].v, wv + i), nt_out(WM[i].m, wv + NW + i);
            for (int i = 0; i < n; i++) nt_out(nt_sqrt(nt_mean_all(nt_square(g[i]))), wv + 2 * NW + i), nt_out(nt_sqrt(nt_mean_all(nt_square(P[i]))), wv + 2 * NW + n + i);   /* (as the optimiser takes them: the whole scaled to 1) */
            for (int i = 0; i < n && !opt.bits; i++) for (int k = 0; k < 2; k++) nt_out(nt_mean_all(nt_cast(nt_lt(opt.v[i], nt_const(k ? 1e-16 : 1e-14)), NT_F32)), wv + 2 * NW + (2 + k) * n + i);   /* (what is left standing at the usual eps, 1e-8) */
        }
        nt_opt_step(&opt, g);
        nt ke = nt_input(NT_F32, 0, nullptr, &ek);
        for (int i = 0; i < n; i++) nt_assign(A[i], nt_add(A[i], nt_mul(nt_sub(P[i], A[i]), ke)));
        nt_out(L.all, l), nt_out(L.turn, l + 1), nt_out(L.far, l + 2), nt_out(L.band, l + 3), nt_out(L.sheet, l + 4), nt_out(L.q, l + 5), nt_out(L.sure, l + 6), nt_out(L.flat, l + 7), nt_out(s2, &gn2);
        if (WAY > 0) nt_out(L.way, l + 8), nt_out(L.wayr, l + 9);
        nt_step_end_async();
        /* the next window, if its crop is at hand and nothing comes between: its bytes go to the card while the net's step runs there, and it is made when that is done (at 1024^3 they are 1.1 GB, for which the card would stand still) */
        const int64_t m1 = (s + 1) / KEEP;
        if ((ahead = CARD && !plan && s != s0 && (s + 1) % KEEP == 0 && s + 1 < STEPS && s + 1 != UNTIL && (s + 1) % O.save && !(VN && (s + 1) % O.ve == 0) && atomic_load(&GS[m1 % NSLOT].id) == gid(m1) + 1)) {
            gdraws(&GS[m1 % NSLOT].w, &use, m1, settle(s + 1)), gstep(&GS[m1 % NSLOT].w, gother(&use, m1), BATCH, use.p, use.str, use.gain, use.rnd);
        } else nt_sync();
        if (s == s0) memline(now() - t0), tl = now(), tw = 0;
        if (plan) return 0;
        if (!isfinite(l[0] + gn2)) die("the loss is not a number", nullptr);
        fprintf(lf, "%lld", (long long)s + 1);
        for (int i = 0; i < 7; i++) fprintf(lf, "\t%.5f", (double)l[i]);
        for (int i = 0; i < 8 + 2 * (WAY > 0); i++) av[i] += l[i];
        fprintf(lf, "\t%.3f\t%.3f\t%.5f\n", sqrt((double)gn2), now() - t0, (double)l[7]), na++;
        f5[0] += l[1], f5[1] += l[7];
        if (watch) {
            for (int i = 0; i < NWM; i++) fprintf(wf, "%lld\tmap\t%s\t%.4g\n%lld\tmean\t%s\t%.4g\n", (long long)s + 1, WM[i].nm, (double)wv[i], (long long)s + 1, WM[i].nm, (double)wv[NW + i]);
            for (int i = 0; i < n; i++) for (int k = 0; k < 4; k++) fprintf(wf, "%lld\t%s\t%s\t%.4g\n", (long long)s + 1, ((const char *[]){"grad", "par", "under1e-7", "under1e-8"})[k], REG[i].nm, (double)wv[2 * NW + k * n + i]);
            fflush(wf);
        }
        if ((s + 1 - s0) % FLATN == 0) {
            flat = FLAT > 0 && s + 1 - s0 >= 3 * FLATN && f5[0] > FLAT * f5[1];
            if (flat) printf("bignet: STUCK: the turns' loss over the last %d steps is %.3f of a constant answer's: stopped\n", FLATN, f5[0] / f5[1]);
            f5[0] = f5[1] = 0;
        }
        if (!CARD) atomic_store(&Q[s % BQ].full, 0), atomic_store(&Q[s % BQ].left, (int)BATCH);
        if (!CARD || (s + 1) % KEEP == 0) atomic_fetch_add(&DONE, 1);
        const int end = s + 1 == STEPS || s + 1 == UNTIL || flat || (O.mins > 0 && now() - t00 > 60 * O.mins), check = VN && ((s + 1) % O.ve == 0 || s + 1 == STEPS);
        if ((s + 1) % 50 == 0 || end) {
            fflush(lf), printf("step %lld loss %.4f: turns %.4f (far %.4f; %.3f of a constant's) band %.4f sheet %.4f Q %.4f sure %.4f | %.3f s a step (waits %.3f, makes windows %.3f) | rate %.3g\n", (long long)s + 1, av[0] / na, av[1] / na, av[2] / na, av[1] / fmax(av[7], 1e-9), av[3] / na, av[4] / na, av[5] / na, av[6] / na, (now() - tl) / na, tw / na, tm / na, opt.lr);
            if (STREAM) pthread_mutex_lock(&SMU), printf("step %lld the stream: %lld boxes came so far, %d with crops left; %lld crops taken, %lld of them from boxes used up; %lld, %lld, %lld from --mix\n", (long long)s + 1, (long long)CAME, fresh(), (long long)GIVEN, (long long)AGAIN, (long long)atomic_load(MIXED), (long long)atomic_load(MIXED + 1), (long long)atomic_load(MIXED + 2)), pthread_mutex_unlock(&SMU);
            if (WAY > 0) printf("step %lld the fibres' way: loss %.4f, right in %.3f (.5: chance)\n", (long long)s + 1, av[8] / na, av[9] / na);
            fflush(stdout);
            memset(av, 0, sizeof av), na = 0, tw = tm = 0, tl = now();
        }
        if ((s + 1) % O.save == 0 || end || check) {
            const double a = now();
            snprintf(tmp, sizeof tmp, "%s.tmp", p);
            if (nt_save_opt(tmp, &opt)) die("cannot write", tmp);
            remove(p);
            if (rename(tmp, p)) die("cannot write", p);
            for (int i = 0; i < n; i++) nt_param_get(P[i], hv[i]);
            for (int i = 0; i < n; i++) { float *v = xm(4 * (size_t)nt_numel(P[i])); nt_param_get(A[i], v), nt_param_set(P[i], v), free(v); }
            if (nt_save(nn)) die("cannot write", nn);
            if (check) bvalidate(s + 1, vf);
            for (int i = 0; i < n; i++) nt_param_set(P[i], hv[i]);
            tl += now() - a;
        }
        if (end) break;
    }
    atomic_store(&STOP, 1);
    for (int i = 0; i < nth; i++) pthread_join(th[i], nullptr);
    pool_stop(), fclose(vf);
    if (wf) fclose(wf);
    return fclose(lf) != 0 ? 1 : flat ? 4 : 0;
}
/* the mean of nets of one shape (names in .safetensors are read and written as such: of one net, its weights for another program): saves from the end of a run, as each is read (net.nwc is itself a mean over about 1 / (1 - --ema) steps) */
static int cmd_bmean(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: bignet mean OUT.nwc NET.nwc NET.nwc ..\n"), 2;
    bconf(argv[3], 0), O.side = (int64_t)2 << LV, bopts(argc, argv, argc);   /* (its weights know no window: the smallest will do) */
    double **m = nullptr;
    for (int k = 3; k < argc; k++) {
        if (k == 3) bready(st(argv[k]) ? "-" : argv[k]), m = xm(sizeof *m * (size_t)NR);
        if ((k > 3 || st(argv[k])) && nload(argv[k])) die("cannot load", argv[k]);
        for (int i = 0; i < NR; i++) {
            const int64_t n = nt_numel(REG[i].p);
            float *v = xm(4 * (size_t)n);
            nt_param_get(REG[i].p, v);
            if (k == 3 && !(m[i] = calloc((size_t)n, sizeof(double)))) die("no memory", nullptr);
            for (int64_t j = 0; j < n; j++) m[i][j] += (double)v[j] / (argc - 3);
            free(v);
        }
    }
    for (int i = 0; i < NR; i++) {
        const int64_t n = nt_numel(REG[i].p);
        float *v = xm(4 * (size_t)n);
        for (int64_t j = 0; j < n; j++) v[j] = (float)m[i][j];
        nt_param_set(REG[i].p, v), free(v), free(m[i]);
    }
    free(m);
    if (st(argv[2]) ? nt_save_safetensors(argv[2]) : nt_save(argv[2])) die("cannot write", argv[2]);
    return printf("%s: the mean of %d nets, %d tensors\n", argv[2], argc - 3, NR), 0;
}
static int cmd_bcheck(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: bignet check CKPT LIST [--side 512] [--val-n 4]\n"), 2;
    VN = 4, noise_init();
    if (strcmp(argv[2], "-")) bconf(argv[2], 0);
    bopts(argc, argv, 4), blist(argv[3], 1);
    if (CARD) gsize();
    bvalwins(1), bready(argv[2]), bvalidate(0, nullptr);
    return 0;
}

/* what does the net lose without a part of itself? A part that costs nothing is dead, whatever its gradients say: att (what the attention adds), upN (all that comes up into level N but the phase maps), pN (a phase map), dN (its blocks), skipN */
static int cmd_bparts(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: bignet parts CKPT LIST [--side 512] [--val-n 8]\n"), 2;
    VN = 8, noise_init(), bconf(argv[2], 0), bopts(argc, argv, 4), blist(argv[3], 1);
    if (CARD) gsize();
    bvalwins(1), bready(argv[2]);
    for (int v = 0; v < 2 && v < VN && !LOOK; v++) {   /* where the maps lie: a sum far below zero comes to nothing in the silu behind it */
        float o[2 * NW];
        nt fg;
        NWM = 0, nt_step_begin(), nt_out(anet(BV[v].u, BV[v].ms, 1, &fg).ph, xm(4 * (size_t)H3));
        for (int i = 0; i < NWM; i++) nt_out(WM[i].v, o + i), nt_out(WM[i].m, o + NW + i);
        nt_step_end(), printf("window %d, a map's size (its mean):", v);
        for (int i = 0; i < NWM; i++) printf(" %s %.3g (%.2g)", WM[i].nm, (double)o[i], (double)o[NW + i]);
        printf("\n"), fflush(stdout), NWM = -1;
    }
    bvalidate(0, nullptr);
    if (ATT) strcpy(OFF, "att"), bvalidate(0, nullptr);
    for (int l = LV - 2; l >= OL; l--) for (int k = 0; k < 4; k++) if (k != 2 || DE[l]) snprintf(OFF, sizeof OFF, "%s%d", ((const char *[]){"up", "p", "d", "skip"})[k], l + (k == 1)), bvalidate(0, nullptr);
    return 0;
}

/* ---- does the window help? ---- */
static int MID = 48;   /* the middle scored, cells a side: .92 mm */
static void crop(const uint8_t *u, int64_t N, uint8_t *o, int64_t W) { const int64_t f = (N - W) / 2; for (int64_t z = 0; z < W; z++) for (int64_t y = 0; y < W; y++) memcpy(o + (z * W + y) * W, u + ((z + f) * N + y + f) * N + f, (size_t)W); }
/* the box's place, of some, whose window has the most crushed papyrus in its middle; the share there */
static double crushedest(const boxf *b, uint64_t *r, double best[3])
{
    const int64_t n[3] = {b->n[0] / 2, b->n[1] / 2, b->n[2] / 2}, e[3] = {MID, MID, MID};
    uint8_t *m = xm((size_t)(MID * MID * MID));
    double bs = -1;
    for (int k = 0; k < 60; k++) {
        double c[3];
        int64_t o[3], a = 0, p = 0;
        for (int d = 0; d < 3; d++) c[d] = 2 * floor(ru(r) * (double)(b->n[d] - S) / 2), o[d] = (int64_t)c[d] / 2 + H / 2 - MID / 2;
        rdbox(b, "m.u8", 1, n, o, e, m);
        for (int i = 0; i < MID * MID * MID; i++) p += (m[i] & (M_PAP | M_MISSING | M_FLAKE)) == M_PAP, a += (m[i] & (M_PAP | M_MISSING | M_FLAKE)) == M_PAP && m[i] & M_CRUSHED;
        const double s = p > MID * MID * MID / 5 ? (double)a / (MID * MID * MID) : -1;
        if (s > bs) bs = s, memcpy(best, c, sizeof c);
    }
    free(m);
    return bs;
}
static void trow_(FILE *f, int v, const char *place, int side_, const char *who, const double o[NK])
{
    fprintf(f, "%d\t%s\t%d\t%s", v, place, side_, who);
    for (int k = 0; k < NK; k++) fprintf(f, "\t%.6g", o[k]);
    fputc('\n', f), fflush(f);
}
/* --split A,B: the middle's cells by the true way from one turn to the next about them: 1 under A um, 2 between, 3 over B; 0 where too little is known. The way is fitted over cubes of .4 mm, a value
   every .12 mm: neighbours share most of their cube, so a pair's two ends are seldom of two kinds */
static int EVENED;   /* --turns 1: the net once more, its answer in each window multiplied so that it counts as many turns as there are ("net, even"), as distance has the spacing that fits best */
static double SPA, SPB, UNEV;   /* UNEV: --uneven F: the same against the window's mean way: narrower than 1 - F of it, even, wider than 1 + F. Where a net has laid one rate down everywhere it is wrong in the uneven ones */
static struct { uint8_t *c; const char *nm[4]; } KDS[2] = {{nullptr, {"", " pressed", " middling", " loose"}}, {nullptr, {"", " narrower", " even", " wider"}}};
static void classes(const bwin *w, int64_t hw, int64_t of, double A, double B, uint8_t *c, double *way, int *nw)
{
    const int64_t st[3] = {hw * hw, hw, 1}, L = MID / 8, D = KJ[0], R0 = (int64_t)(200 / (CE * GUM)), R = R0 > D ? R0 : D, e = R < 16 ? 1 : 2;
    memset(c, 0, (size_t)(hw * hw * hw)), *nw = 0;
    for (int64_t z = 0; z < 8; z++) for (int64_t y = 0; y < 8; y++) for (int64_t x = 0; x < 8; x++) {
        const int64_t b[3] = {of + z * L, of + y * L, of + x * L};
        int64_t lo[3], hi[3], n = 0;
        for (int a = 0; a < 3; a++) lo[a] = b[a] + L / 2 - R < 0 ? 0 : b[a] + L / 2 - R, hi[a] = b[a] + L / 2 + R > hw ? hw : b[a] + L / 2 + R;
        double ab = 0, a2 = 0;
        for (int64_t i = lo[0]; i < hi[0]; i += e) for (int64_t j = lo[1]; j < hi[1]; j += e) for (int64_t k = lo[2]; k < hi[2]; k += e) {
            const int64_t I = (i * hw + j) * hw + k, q[3] = {i, j, k};
            if (!w->pap[I]) continue;
            for (int a = 0; a < 3; a++) {
                const int64_t K = I + D * st[a];
                if (q[a] + D >= hi[a] || !w->pap[K]) continue;
                const double d = (double)D * DIST(I, K, a);
                ab += d * (w->t[K] - w->t[I]), a2 += d * d, n++;
            }
        }
        if (n < 200 || a2 <= 0 || ab <= 0) continue;
        const double um = CE * GUM * a2 / ab;
        way[(*nw)++] = um;
        for (int64_t i = 0; i < L; i++) for (int64_t j = 0; j < L; j++) memset(c + ((b[0] + i) * hw + b[1] + j) * hw + b[2], um < A ? 1 : um > B ? 3 : 2, (size_t)L);
    }
}
static int bydbl(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
/* a place's row, and with --split and --uneven one for each kind of it that has any pairs */
static void judged(FILE *f, int v, const char *place, int side_, const char *who, const float *ph, int64_t h, const bwin *w, int64_t hw, int64_t of, int64_t lo, int64_t hi, const uint8_t *sel, double k_)
{
    uint8_t *m = KDS[0].c || KDS[1].c ? xm((size_t)(hw * hw * hw)) : nullptr;
    for (int g = 0; g < 2; g++) for (int c = g; c < (KDS[g].c ? 4 : 1); c++) {
        const uint8_t *cl = KDS[g].c;
        double z[NK] = {0};
        char nm[48];
        if (c) for (int64_t i = 0; i < hw * hw * hw; i++) m[i] = cl[i] == c && (!sel || sel[i]);
        bjudge(ph, h, w, hw, of, lo, hi, c ? m : sel, k_, z), snprintf(nm, sizeof nm, "%s%s", place, KDS[g].nm[c]);
        if (!c || z[K_N] > 0) trow_(f, v, nm, side_, who, z);
    }
    free(m);
}
static int cmd_window(int argc, char **argv, int far)
{
    if (argc < 5) return fprintf(stderr, "usage: bignet %s CKPT LIST OUT.tsv [options]: the head of src/bignet.c\n", far ? "far" : "window"), 2;
    int sd[16] = {128, 192, 256, 384, 512}, ns = 5, rad[8] = {32, 64}, nr = 2, N = far ? 8 : 16, outer = 0, empty = 0, from = 0, mid_ = 0;
    if (far) rad[0] = 48, nr = 1;
    noise_init();
    if (strcmp(argv[2], "-")) bconf(argv[2], 0);
    if (!far) O.side = 512;
    char *a2[64] = {0};
    int n2 = 0;
    for (int i = 5; i + 1 < argc && n2 < 60; i += 2) if (!strcmp(argv[i], "--sides")) ns = ints(argv[i + 1], sd, 16); else if (!strcmp(argv[i], "--rad")) nr = ints(argv[i + 1], rad, 8); else if (!strcmp(argv[i], "--n")) N = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--from")) from = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--split")) { if (far || sscanf(argv[i + 1], "%lf,%lf", &SPA, &SPB) != 2 || SPA <= 0 || SPB < SPA) die("--split A,B: um, of `window` alone", nullptr); } else if (!strcmp(argv[i], "--uneven")) { UNEV = atof(argv[i + 1]); if (far || UNEV <= 0 || UNEV >= 1) die("--uneven: a share, of `window` alone", nullptr); }
        else if (!strcmp(argv[i], "--mid")) mid_ = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--turns")) EVENED = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--outer")) outer = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--empty")) empty = atoi(argv[i + 1]); else a2[n2++] = argv[i], a2[n2++] = argv[i + 1];
    O.side = far ? O.side : 0;
    for (int i = 0; i < ns && !far; i++) { if (sd[i] < 2 * 48 && !empty) die("--sides: at least 96, the middle that is scored", nullptr); if (sd[i] > O.side) O.side = sd[i]; }
    if (outer && !far) { if (outer < O.side) die("--outer: at least the largest of --sides", nullptr); O.side = outer; }
    bopts(n2, a2, 0), blist(argv[3], 1);
    if (CARD) { if (far || LOOK) die("far, and nets with a wide look: not for windows made on the card", nullptr); gsize(); }
    if (CARD) MID = (int)(96 * 9.6 / (GUM * CE) + .5);
    if (mid_) MID = mid_;
    if (nr == 1 && !rad[0]) nr = 0;
    if (MID < 16 || MID % 8) die("--mid: cells, eights of them, 16 or more", nullptr);
    const int64_t W = S, HW = H, SR = MID * 2 / 3;
    if (MID > HW) die("--sides, --outer: smaller than the middle that is scored", nullptr);
    FILE *f = fopen(argv[4], "w");
    if (!f) die("cannot write", argv[4]);
    fprintf(f, "window\tplace\tside\twho"); for (int k = 0; k < KD; k++) fprintf(f, "\tn%d", HV * KJ[k]); for (int k = 0; k < KD; k++) fprintf(f, "\toff%d", HV * KJ[k]); fprintf(f, "\tnext_n\tnext_right\tturns\tkept\tsure_n\tsure_right\tmixed_right\n");
    bready(argv[2]);
    bwin w = bwalloc(1), other = bwalloc(1);
    uint8_t *u = nt_host_alloc((size_t)(W * W * W)), *c = nt_host_alloc((size_t)(W * W * W)), *sm_ = far ? xm((size_t)(W * W * W)) : nullptr, *keep = xm((size_t)(HW * HW * HW));
    float *ph = xm(4 * (size_t)(HW * HW * HW)), *p0 = xm(4 * (size_t)(HW * HW * HW)), *su = xm(4 * (size_t)(HW * HW * HW));
    int made = 0;
    double qc = 0;
    for (int v = from; v < N; v++) {
        const boxf *b = &BL[1][v % NB[1]];
        uint64_t r = 0xb16b0000ull + (uint64_t)v * 7919;
        for (int pl = 0; pl < (CARD ? 1 : 2); pl++) {   /* a place anywhere, and the most crushed one (on the card's path: the window in a box, and its crushed cells) */
            double o[3];
            int k = 0, bad = 1;
            double q = 0;
            if (CARD) bad = gvalwin(&w, 0, 1, v % GN[1], r);
            else for (; k < 20 && bad; k++) {
                if (pl) q = crushedest(b, &r, o); else for (int d = 0; d < 3; d++) o[d] = 2 * floor(ru(&r) * (double)(b->n[d] - W) / 2);
                bad = (pl && q < .05) || bmake(&w, 1, rn(&r), 0, 0, b, o);
            }
            if (bad) { printf("window %d: no %s place in %s\n", v, pl ? "crushed" : "fit", b->path); continue; }
            made++, qc += pl ? q : 0;
            if (far && bmake(&other, 1, rn(&r), 0, 0, &BL[1][(v + 1) % NB[1]], nullptr)) { printf("window %d: no other box's window\n", v); continue; }
            const int64_t of = HW / 2 - MID / 2;
            const double dk = bdens(&w, HW, HW / 2 - SR, HW / 2 + SR), dw_ = bdens(&w, HW, 0, HW), mid[3] = {(double)W / 2, (double)W / 2, (double)W / 2};
            const float gy[3] = {w.ms[0], w.ms[0] + 1 / w.ms[1], 6};
            for (int g = 0; g < 2; g++) if (g ? UNEV > 0 : SPA > 0) {
                static double way[512];
                const double all = CE * GUM / dw_;
                int nw, ne = 0;
                if (!KDS[g].c) KDS[g].c = xm((size_t)(HW * HW * HW));
                classes(&w, HW, of, g ? (1 - UNEV) * all : SPA, g ? (1 + UNEV) * all : SPB, KDS[g].c, way, &nw);
                for (int q = 0; q < nw; q++) ne += fabs(way[q] / all - 1) > UNEV;
                if (g) { printf("window %d: %.0f um from turn to turn on average; %d of %d places over %.0f %% off it\n", v, all, ne, nw, 100 * UNEV); continue; }
                qsort(way, (size_t)nw, sizeof *way, bydbl);
                printf("window %d: from turn to turn", v);
                for (int q = 10; q < 100 && nw; q += 20) printf(" %.0f", way[nw * q / 100]);
                printf(" um (10, 30, 50, 70 and 90 %% of %d of 512 cubes)\n", nw);
            }
            const int cr = CARD;   /* one kind more: the crushed cells alone */
            for (int kind = 0; kind < (pl ? 1 : 4 + cr); kind++) for (int ir = 0; ir < (kind && kind < 4 ? nr : 1); ir++) {
                static const char *const KN[5] = {"plain", "blank", "blur", "fuse", "crushed"};
                char nm[32];
                snprintf(nm, sizeof nm, kind && kind < 4 ? "%s%d" : "%s", pl ? "crushed" : KN[kind], rad[ir]);
                memcpy(u, w.u, (size_t)(W * W * W)), memset(w.hot, 0, (size_t)(HW * HW * HW));
                if (kind && kind < 4) blob(u, w.hot, W, 0, mid, (double[]){rad[ir], rad[ir], rad[ir]}, kind, CARD ? (int)(8 * 9.6 / GUM) : 8, gy, &r);
                const uint8_t *sel = pl || kind == 4 ? w.crk : kind ? w.hot : nullptr;
                double z[NK] = {0};
                judged(f, v, nm, 0, "distance", nullptr, HW, &w, HW, 0, of, of + MID, sel, dk);
                if (!far) judged(f, v, nm, 0, "distance, wide", nullptr, HW, &w, HW, 0, of, of + MID, sel, dw_);   /* (its spacing taken from the whole window, not from the very voxels it is judged on) */
                if (!far) for (int i = 0; i < ns; i++) {
                    nt fg;
                    if (empty) {   /* the window whole, all outside the middle sd^3 emptied */
                        const int64_t f = (W - sd[i]) / 2;
                        for (int64_t z = 0; z < W; z++) for (int64_t y = 0; y < W; y++) {
                            uint8_t *q = c + (z * W + y) * W;
                            if (z < f || z >= W - f || y < f || y >= W - f) memset(q, 0, (size_t)W); else memcpy(q, u + (z * W + y) * W, (size_t)W), memset(q, 0, (size_t)f), memset(q + W - f, 0, (size_t)f);
                        }
                    } else bside(sd[i]), crop(u, W, c, S);
                    const int64_t s = HW / 2 - H / 2, sr = H < 2 * SR ? H / 2 : SR;
                    nt_step_begin();
                    const outs a = anet(c, w.ms, 1, &fg);
                    nt_out(a.ph, ph), nt_out(a.sure, su), nt_step_end(), SURE = su, SUD = dw_;   /* (the greys' mean and spread are the large window's for all: only the surroundings differ) */
                    double ev;
                    const double sg = bsign(ph, H, &w, HW, s, H / 2 - sr, H / 2 + sr, &ev);
                    judged(f, v, nm, sd[i], empty ? "emptied" : "net", ph, H, &w, HW, s, H / 2 - MID / 2, H / 2 + MID / 2, sel, sg);
                    if (EVENED) judged(f, v, nm, sd[i], empty ? "emptied, even" : "net, even", ph, H, &w, HW, s, H / 2 - MID / 2, H / 2 + MID / 2, sel, ev);
                    bside(W), SURE = nullptr;
                } else {
                    memcpy(sm_, u, (size_t)(W * W * W));
                    memcpy(keep, w.hot, (size_t)(HW * HW * HW));   /* (the smoothing marks everything) */
                    blob(sm_, w.hot, W, 0, mid, (double[]){4. * (double)W, 4. * (double)W, 4. * (double)W}, 2, 8, gy, &r);
                    memcpy(w.hot, keep, (size_t)(HW * HW * HW));
                    static const char *const WH[4] = {"whole", "other", "smooth", "empty"};
                    for (int how = 0; how < 4; how++) for (int64_t R = how ? 64 : W / 2; R <= W / 2 - (how ? 32 : 0); R += R < 128 ? 32 : 64) {
                        const uint8_t *q_ = how == 1 ? other.u : sm_;
                        for (int64_t i = 0; i < W * W * W; i++) {
                            const int64_t d[3] = {llabs(2 * (i / (W * W)) + 1 - W), llabs(2 * (i / W % W) + 1 - W), llabs(2 * (i % W) + 1 - W)}, m = d[0] > d[1] ? (d[0] > d[2] ? d[0] : d[2]) : d[1] > d[2] ? d[1] : d[2];
                            const float g = fminf(fmaxf((float)(m - 2 * R) / 32, 0), 1);   /* (it comes in over 16 voxels: no edge) */
                            c[i] = !how ? u[i] : how == 3 ? (m > 2 * R ? 0 : u[i]) : (uint8_t)((float)u[i] + g * ((float)q_[i] - (float)u[i]) + .5f);
                        }
                        nt fg;
                        nt_step_begin(), nt_out(anet(c, w.ms, 1, &fg).ph, how ? ph : p0), nt_step_end();
                        const float *a = how ? ph : p0;
                        const double sg = bsign(a, HW, &w, HW, 0, HW / 2 - 32, HW / 2 + 32, nullptr), sz = bsign(p0, HW, &w, HW, 0, HW / 2 - 32, HW / 2 + 32, nullptr);
                        memset(z, 0, sizeof z), bjudge(a, HW, &w, HW, 0, of, of + MID, sel, sg, z);
                        double e = 0, n0 = 0;   /* the change of its steps 12 voxels on over their size */
                        for (int64_t x = of; x < of + MID - 6; x++) for (int64_t y = of; y < of + MID; y++) for (int64_t t = of; t < of + MID; t++) { const int64_t i = (x * HW + y) * HW + t, j = i + 6 * HW * HW; const double g0 = sz * (double)(p0[j] - p0[i]), g1 = sg * (double)(a[j] - a[i]); e += (g1 - g0) * (g1 - g0), n0 += g0 * g0; }
                        char who[32];
                        snprintf(who, sizeof who, "%s:%.3f", WH[how], sqrt(e / fmax(n0, 1e-20)));
                        trow_(f, v, nm, (int)(2 * R), who, z);
                    }
                }
            }
        }
        printf("window %d of %d done\n", v + 1, N), fflush(stdout);
    }
    printf("%d places; the crushed ones: %.2f of the middle on average\n", made, qc / fmax(N, 1));
    return fclose(f) != 0;
}

/* ---- where distance fails ---- */
static int cmd_hard(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: bignet hard LIST [--side 224]\n"), 2;
    O.side = 224, noise_init(), bopts(argc, argv, 3), load_list(argv[2], 1);
    bwin w = bwalloc(1);
    for (int q = 0; q < NB[1]; q++) {
        const boxf *b = &BL[1][q];
        double o[3], best[3] = {0}, um = 0, og[3] = {0}, bs = -1, bn = 0, bc = 0;
        char l[1300];
        for (int d = 0; d < 3; d++) o[d] = 2 * floor((double)(b->n[d] - S) / 4);
        snprintf(l, sizeof l, "%s/box.txt", b->path);
        FILE *f = fopen(l, "r");
        while (f && fgets(l, sizeof l, f)) sscanf(l, "um %lf", &um), sscanf(l, "org %lf %lf %lf", og, og + 1, og + 2);
        if (!f || fclose(f) || um <= 0) die("no place of", b->path);
        if (bmake(&w, 1, 1, 0, 0, b, o)) { printf("# %s: no fit window\n", b->path); continue; }
        for (int64_t z = 0; z + MID <= H; z += 16) for (int64_t y = 0; y + MID <= H; y += 16) for (int64_t x = 0; x + MID <= H; x += 16) {   /* the middle at z, y, x: bjudge's cube is a diagonal one, so by hand */
            double n = 0, bad = 0, ab = 0, a2 = 0, cr = 0;
            for (int pass = 0; pass < 2; pass++) for (int a = 0; a < 3; a++) for (int64_t i = z; i < z + MID - 6 * (a == 0); i++) for (int64_t j = y; j < y + MID - 6 * (a == 1); j++) for (int64_t k = x; k < x + MID - 6 * (a == 2); k++) {
                const int64_t I = (i * H + j) * H + k, K = I + 6 * (a == 0 ? H * H : a == 1 ? H : 1);
                if (!w.pap[I] || !w.pap[K]) continue;
                const double d = 6 * ((double)(w.n[3 * I + a] + w.n[3 * K + a]) / 254), dt = w.t[K] - w.t[I];
                if (!pass) ab += d * dt, a2 += d * d; else if (fabs(dt) > .75) n++, bad += fabs(d * ab / fmax(a2, 1e-9) - dt) > .5, cr += w.crk[I];
            }
            if (n >= 1000 && bad / n > bs) bs = bad / n, bn = n, bc = cr / n, best[0] = (double)z, best[1] = (double)y, best[2] = (double)x;
        }
        if (bs >= 0) printf("%.4f\t%.0f\t%.3f\t%.4f,%.4f,%.4f\t%s\n", bs, bn, bc, og[0] + (o[0] + 2 * best[0] + MID) * um / 1e3, og[1] + (o[1] + 2 * best[1] + MID) * um / 1e3, og[2] + (o[2] + 2 * best[2] + MID) * um / 1e3, b->path), fflush(stdout);
    }
    return 0;
}

/* ---- a coarser scan of ours, brought to 2.4 um as `tiles --um` brings a real one ---- */
typedef struct { double um, og[3]; int64_t n[3], cell; char *txt; } bhead;
static bhead bheadof(const char *dir)
{
    bhead h = {.cell = 2};
    char p[1200], l[600];
    long long n[3] = {0}, c = 2;
    snprintf(p, sizeof p, "%s/box.txt", dir);
    FILE *f = fopen(p, "rb");
    if (!f) die("no box:", dir);
    h.txt = calloc(1 << 16, 1);
    while (fgets(l, sizeof l, f)) {
        l[strcspn(l, "\r\n")] = 0;
        sscanf(l, "um %lf", &h.um), sscanf(l, "org %lf %lf %lf", h.og, h.og + 1, h.og + 2), sscanf(l, "n %lld %lld %lld", n, n + 1, n + 2), sscanf(l, "cell %lld", &c);
        if (strncmp(l, "scan ", 5) && strncmp(l, "look um", 7) && strlen(h.txt) + strlen(l) + 2 < 1 << 16) strcat(strcat(h.txt, l), "\n");
    }
    fclose(f);
    for (int a = 0; a < 3; a++) h.n[a] = n[a];
    if (h.um <= 0 || n[0] < 1 || c < 2 || n[0] % c || n[1] % c || n[2] % c) die("no sizes in", p);
    return h.cell = c, h;
}
static uint8_t *bfile(const char *dir, const char *nm, int64_t n)
{
    char p[1200];
    uint8_t *v = xm((size_t)n);
    snprintf(p, sizeof p, "%s/%s", dir, nm);
    FILE *f = fopen(p, "rb");
    if (!f || fread(v, 1, (size_t)n, f) != (size_t)n || fgetc(f) != EOF) die("cannot read, or of another size:", p);
    return fclose(f), v;
}
/* v [n] u8 -> o [p] u8: voxel i of the finer grid lies at at + st * i of the coarser one, an axis each. taps 4: the cubic and the mask of nearest voxels of answer(), rounded as there; 2: linear, for labels */
typedef struct { const uint8_t *v; const int64_t *n, *p; float *w[3], *a; int *k[3], *q[3], taps; uint8_t *o; _Atomic int64_t next; int step; } blow;
static void *blower(void *x_)
{
    blow *b = x_;
    const int64_t *n = b->n, *p = b->p;
    const int T = b->taps;
    if (!b->step) {
        for (int64_t z; (z = atomic_fetch_add(&b->next, 1)) < n[0];) for (int64_t y = 0; y < n[1]; y++) {
            const uint8_t *s = b->v + (z * n[1] + y) * n[2];
            float *d = b->a + (z * n[1] + y) * p[2];
            for (int64_t x = 0; x < p[2]; x++) { float t = 0; for (int i = 0; i < T; i++) t += b->w[2][x * T + i] * (float)s[b->k[2][x * T + i]]; d[x] = t; }
        }
        return nullptr;
    }
    float *g = xm(4 * (size_t)(n[1] * p[2])), *h = xm(4 * (size_t)p[2]);
    for (int64_t z; (z = atomic_fetch_add(&b->next, 1)) < p[0];) {
        memset(g, 0, 4 * (size_t)(n[1] * p[2]));
        for (int i = 0; i < T; i++) { const float w = b->w[0][z * T + i], *s = b->a + b->k[0][z * T + i] * n[1] * p[2]; for (int64_t j = 0; j < n[1] * p[2]; j++) g[j] += w * s[j]; }
        for (int64_t y = 0; y < p[1]; y++) {
            memset(h, 0, 4 * (size_t)p[2]);
            for (int i = 0; i < T; i++) { const float w = b->w[1][y * T + i], *s = g + b->k[1][y * T + i] * p[2]; for (int64_t x = 0; x < p[2]; x++) h[x] += w * s[x]; }
            uint8_t *d = b->o + (z * p[1] + y) * p[2];
            const uint8_t *m = b->v + (b->q[0][z] * n[1] + b->q[1][y]) * n[2];
            for (int64_t x = 0; x < p[2]; x++) d[x] = T == 4 && !m[b->q[2][x]] ? 0 : (uint8_t)fminf(fmaxf(h[x] + .5f, T == 4), 255);
        }
    }
    return free(g), free(h), nullptr;
}
static void enlarged(const uint8_t *v, const int64_t n[3], uint8_t *o, const int64_t p[3], const double at[3], double st, int taps, int threads)
{
    blow b = {.v = v, .n = n, .p = p, .taps = taps, .o = o, .a = xm(4 * (size_t)(n[0] * n[1] * p[2]))};
    for (int a = 0; a < 3; a++) {   /* up24_axis has a row for every voxel, nearly all of it nothing: only its taps are kept */
        float *w = xm(4 * (size_t)(p[a] * n[a]));
        b.w[a] = xm(4 * (size_t)(p[a] * taps)), b.k[a] = xm(4 * (size_t)(p[a] * taps)), b.q[a] = xm(4 * (size_t)p[a]);
        up24_axis(w, (int)p[a], (int)n[a], at[a], st, 1);
        for (int64_t i = 0; i < p[a]; i++) for (int64_t j = 0; j < n[a]; j++) if (w[i * n[a] + j] > .5f) b.q[a][i] = (int)j;
        up24_axis(w, (int)p[a], (int)n[a], at[a], st, taps);
        for (int64_t i = 0; i < p[a]; i++) {
            int c = 0;
            for (int64_t j = 0; j < n[a]; j++) if (w[i * n[a] + j] != 0) b.k[a][i * taps + c] = (int)j, b.w[a][i * taps + c++] = w[i * n[a] + j];
            for (; c < taps; c++) b.k[a][i * taps + c] = 0, b.w[a][i * taps + c] = 0;
        }
        free(w);
    }
    pthread_t th[64];
    for (b.step = 0; b.step < 2; b.step++) {
        atomic_store(&b.next, 0);
        for (int i = 0; i < threads; i++) if (pthread_create(&th[i], nullptr, blower, &b)) die("no thread", nullptr);
        for (int i = 0; i < threads; i++) pthread_join(th[i], nullptr);
    }
    for (int a = 0; a < 3; a++) free(b.w[a]), free(b.k[a]), free(b.q[a]);
    free(b.a);
}
static int cmd_enlarge(int argc, char **argv)
{
    const int check = argc > 2 && !strcmp(argv[2], "--check");
    int th = 8;
    if (argc < 4 && !check) return fprintf(stderr, "usage: bignet enlarge COARSE FINE [--threads 8]\n"), 2;
    if (check) {   /* against answer()'s own way there: up24_apply */
        const int64_t n[3] = {40, 40, 40}, p[3] = {128, 128, 128}, s5[5] = {1, 1, 128, 128, 128};
        const double st = 2.4 / 8.64, at = ((double)39 - 127 * st) / 2 + .137;
        uint8_t *v = xm(64000), *o = xm(1 << 21), *q = xm(1 << 21);
        float *w = xm(4 * 128 * 40), *m = xm(4 * 128 * 40);
        uint64_t r = 7;
        for (int i = 0; i < 64000; i++) r = r * 6364136223846793005ull + 1442695040888963407ull, v[i] = (r >> 40) % 9 ? (uint8_t)(r >> 33) : 0;
        up24_axis(w, 128, 40, at, st, 4), up24_axis(m, 128, 40, at, st, 1), enlarged(v, n, o, p, (double[]){at, at, at}, st, 4, 3), nt_step_begin();
        nt W = nt_input_ref(NT_F32, 2, (int64_t[]){128, 40}, w), N = nt_input_ref(NT_F32, 2, (int64_t[]){128, 40}, m), raw = nt_cast(nt_input_ref(NT_U8, 3, n, v), NT_F32);
        nt f = nt_reshape(up24_apply(nt_cast(nt_gt(raw, nt_const(0)), NT_F32), (nt[]){N, N, N}), 5, s5);
        nt_out_u8(nt_cast(nt_mul(round8(nt_reshape(up24_apply(raw, (nt[]){W, W, W}), 5, s5)), f), NT_U8), q), nt_step_end();
        int bad = 0, most = 0, none = 0;
        for (int i = 0; i < 1 << 21; i++) { const int d = abs(o[i] - q[i]); bad += d > 0, most = d > most ? d : most, none += !o[i]; }
        printf("of %d voxels %d differ from the net's own way there, by %d at most; %d are empty\n", 1 << 21, bad, most, none);
        return bad > 40 || most > 1 || none < 1 << 16;
    }
    for (int i = 4; i + 1 < argc; i += 2) if (!strcmp(argv[i], "--threads")) th = atoi(argv[i + 1]); else die("no option", argv[i]);
    if (th < 1 || th > 64) die("--threads: 1 to 64", nullptr);
    const bhead c = bheadof(argv[2]), f = bheadof(argv[3]);
    double at[3], as[3];
    int64_t cs[3], fs[3], N = 1, M = 1;
    if (c.um < f.um) die("the coarse box is the finer one:", argv[2]);
    for (int a = 0; a < 3; a++) {   /* voxel i's middle lies at org + (i + 1/2) um in both */
        const double d = (f.og[a] - c.og[a]) * 1e3, uc = c.um * (double)c.cell, uf = f.um * (double)f.cell;
        at[a] = (d + .5 * f.um) / c.um - .5, as[a] = (d + .5 * uf) / uc - .5, cs[a] = c.n[a] / c.cell, fs[a] = f.n[a] / f.cell, N *= f.n[a], M *= fs[a];
        if (at[a] < 1 || at[a] + (double)(f.n[a] - 1) * f.um / c.um > (double)c.n[a] - 3) die("the coarse box does not reach two voxels beyond the fine one:", argv[2]);
    }
    uint8_t *v = bfile(argv[2], "ct.u8", c.n[0] * c.n[1] * c.n[2]), *o = xm((size_t)N), *s = bfile(argv[2], "see.u8", cs[0] * cs[1] * cs[2]), *t = xm((size_t)M), *e = bfile(argv[3], "see.u8", M);
    enlarged(v, c.n, o, f.n, at, f.um / c.um, 4, th), wr(argv[3], "ct.u8", o, (size_t)N);
    enlarged(s, cs, t, fs, as, f.um * (double)f.cell / (c.um * (double)c.cell), 2, th);
    double was = 0, is = 0;
    for (int64_t i = 0; i < M; i++) was += e[i], e[i] = t[i] < e[i] ? t[i] : e[i], is += e[i];
    wr(argv[3], "see.u8", e, (size_t)M);
    char l[400];
    snprintf(l, sizeof l, "scan %g\nlook um%g\n", c.um, c.um), strcat(f.txt, l), wr(argv[3], "box.txt", f.txt, strlen(f.txt));
    printf("%s: from %g um; what can be told, mean of 255: %.0f, at %g um alone %.0f\n", argv[3], c.um, is / (double)M, f.um, was / (double)M);
    return 0;
}
/* ---- tiles: cube.c's grid and files, from windows larger than a tile ---- */
typedef struct { int64_t o; int a, b; } span;   /* a window's first voxel along an axis, the tiles a .. b - 1 in it */
static int spans(const int64_t *og, int n, int64_t len, int64_t P, int64_t mg, int64_t S, int64_t C, span *s)   /* windows of S voxels, on whole cells of C */
{
    int c = 0;
    for (int i = 0; i < n;) {
        int j = i + 1;
        const int64_t lo = og[i] <= mg ? 0 : og[i] - mg;
        while (j < n && (og[j] + P >= len - mg ? len : og[j] + P + mg) - lo <= S) j++;
        const int64_t hi = og[j - 1] + P >= len - mg ? len : og[j - 1] + P + mg;
        int64_t o = (lo + hi - S) / 2;   /* the tiles in its middle; never more outside the box than must be */
        if (len >= S) o = o < 0 ? 0 : o > len - S ? len - S : o; else o = (len - S) / 2;
        s[c++] = (span){o & ~(C - 1), i, j}, i = j;
        if (s[c - 1].o > og[s[c - 1].a] || s[c - 1].o + S < og[j - 1] + P) die("--margin: too large for this window", nullptr);
    }
    return c;
}
/* one window's answer: u [R]^3 of the scan's own voxels of um; ph, sureness and mask in cells of C of them. --cell 4: brought to the net's voxel by a cubic (src/up24.h), the answer back by a linear one, all on the card */
static void answer(const uint8_t *u, const float *ms, int64_t R, int64_t C, double um, int sure, float *ph, uint8_t *bd, uint8_t *fo)
{
    const int k[3] = {(int)C, (int)C, (int)C};
    nt fg;
    outs o;
    const int same = R == S && C == CE;
    static float *w[2], *back;
    nt_step_begin();
    if (!CARD || same) o = anet(u, ms, 1, &fg);
    else {
        const double st = GUM / um, at = ((double)(R - 1) - (double)(S - 1) * st) / 2;   /* the window in the middle of what was read */
        if (!back) {
            for (int i = 0; i < 2; i++) w[i] = xm(4 * (size_t)(S * R)), up24_axis(w[i], (int)S, (int)R, at, st, i ? 1 : 4);
            back = xm(4 * (size_t)(R / C * H)), up24_axis(back, (int)(R / C), (int)H, ((((double)(C - 1) / 2 - at) / st) + .5) / CE - .5, (double)C / st / CE, 2);
        }
        nt W = nt_input_ref(NT_F32, 2, (int64_t[]){S, R}, w[0]), N = nt_input_ref(NT_F32, 2, (int64_t[]){S, R}, w[1]);
        nt raw = nt_cast(nt_input_ref(NT_U8, 3, (int64_t[]){R, R, R}, u), NT_F32);
        const int64_t s5[5] = {1, 1, S, S, S};
        const int two[3] = {2, 2, 2};
        nt f = nt_pixel_unshuffle(nt_reshape(up24_apply(nt_cast(nt_gt(raw, nt_const(0)), NT_F32), (nt[]){N, N, N}), 5, s5), two), x = nt_pixel_unshuffle(nt_reshape(up24_apply(raw, (nt[]){W, W, W}), 5, s5), two);
        o = bnetf((fold){normed(nt_mul(round8(x), f), f, nullptr), f}, (fold){0}, 1);
    }
    nt b = nt_sigmoid(o.band), p = o.ph;
    if (sure) b = nt_mul(b, nt_sigmoid(o.sure));
    if (CARD && !same) {
        const int64_t c = R / C, h3[3] = {H, H, H}, c5[5] = {1, 1, c, c, c};
        nt B = nt_input_ref(NT_F32, 2, (int64_t[]){c, H}, back);
        p = nt_reshape(up24_apply(nt_reshape(p, 3, h3), (nt[]){B, B, B}), 5, c5), b = nt_reshape(up24_apply(nt_reshape(b, 3, h3), (nt[]){B, B, B}), 5, c5);
    }
    nt v = nt_reshape(nt_cast(nt_input_ref(NT_U8, 3, (int64_t[]){R, R, R}, u), NT_F32), 5, (int64_t[]){1, 1, R, R, R}), f = nt_cast(nt_gt(nt_avg_pool(nt_cast(nt_gt(v, nt_const(0)), NT_F32), k, k, nullptr), nt_const(0)), NT_F32);
    nt_out(p, ph), nt_out_u8(nt_cast(nt_adds(nt_muls(nt_mul(b, f), 255), .5), NT_U8), bd), nt_out_u8(nt_cast(f, NT_U8), fo), nt_step_end();
}
static int cmd_btiles(int argc, char **argv)
{
    if (argc < 8) return fprintf(stderr, "usage: bignet tiles CKPT SRC NZ NY NX OUTDIR [options]: the head of src/bignet.c\n"), 2;
    static run r = {.B = 1, .minfg = .001};
    r.dir = argv[7], r.P = 192;
    bconf(argv[2], 0);
    double um = GUM;   /* the scan's voxel */
    int64_t C = 0, ov = 38, sh[3] = {0}, za = 0, zb = 1 << 30, mg = 64;
    int ks[48] = {0}, nk = 1;
    const char *only = nullptr, *places = nullptr;
    double ax[4] = {NAN, NAN, NAN, NAN};
    float ov_[4 * OG * OG * OG];
    for (int j = 0; j < 3; j++) r.n[j] = atoll(argv[4 + j]);
    for (int i = 8; i < argc; i += 2) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        long long q[3];
        if (!v) die("no value for", a);
        if (!strcmp(a, "--side")) O.side = atoll(v);
        else if (!strcmp(a, "--tile")) r.P = atoll(v);
        else if (!strcmp(a, "--margin")) mg = atoll(v);
        else if (!strcmp(a, "--only")) only = v;
        else if (!strcmp(a, "--at")) places = v;
        else if (!strcmp(a, "--um")) um = atof(v);
        else if (!strcmp(a, "--axis")) { if (sscanf(v, "%lf,%lf,%lf,%lf", ax, ax + 1, ax + 2, ax + 3) != 4) die("option", a); for (int j = 0; j < 2; j++) ax[2 + j] = (ax[2 + j] - ax[j]) / (double)r.n[0]; }
        else if (!strcmp(a, "--cells")) C = atoll(v);
        else if (!strcmp(a, "--overlap")) ov = atoll(v);
        else if (!strcmp(a, "--sure")) r.sure = atoi(v);
        else if (!strcmp(a, "--minfg")) r.minfg = atof(v);
        else if (!strcmp(a, "--org") && sscanf(v, "%lld,%lld,%lld", q, q + 1, q + 2) == 3) for (int j = 0; j < 3; j++) r.org[j] = q[j];
        else if (!strcmp(a, "--shift") && sscanf(v, "%lld,%lld,%lld", q, q + 1, q + 2) == 3) for (int j = 0; j < 3; j++) sh[j] = q[j];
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
    if (places) ov = 0;
    bside(O.side);
    if (LOOK) die("tiles from a net with a wide look: not built", nullptr);
    if (!CARD) um = GUM;
    if (!C) C = um * 2 < GUM * CE * .8 ? CE : 2;   /* (a 2.4 um scan: cells of 4 voxels; one of 8 to 9.6: of 2, as wsm tiles has them) */
    if ((C != 2 && C != 4 && C != 8) || (!CARD && C != 2) || um <= 0) die("--um, --cells: cells of 2, 4 or 8 of the scan's voxels", nullptr);
    const int64_t R = CARD ? (int64_t)((double)S * GUM / um + 1e-6) / C * C : S, NC = R / C, NC3 = NC * NC * NC, R3 = R * R * R;   /* the window in the scan's voxels, and in cells */
    r.Q = r.P / C;
    const int64_t P = r.P, st = P - ov, PQ = r.Q, P3 = PQ * PQ * PQ;
    if (P % C || P < 8 * C || P > R || st <= 0 || mg < 0 || r.n[0] < P || r.n[1] < P || r.n[2] < P) die("a tile must be whole cells, at least 8, fit the window and the box", nullptr);
    for (int a = 0; a < 3; a++) if (sh[a] < 0 || sh[a] >= st || sh[a] % C) die("--shift: whole cells, 0 .. tile - overlap - 1", nullptr);
    struct stat sb;
    uint8_t *box = nullptr;
    int64_t nn[3] = {r.n[0], r.n[1], r.n[2]};   /* what may be read */
    if (!stat(argv[3], &sb) && S_ISDIR(sb.st_mode)) { if (!(r.arr = nt_arr_open(argv[3]))) die(nt_data_error(), argv[3]); nt_arr_cache(r.arr, 6ll << 30); }
    else {
        FILE *f = fopen(argv[3], "rb");
        const size_t all = (size_t)(nn[0] * nn[1] * nn[2]);
        if (!f || fread(box = xm(all), 1, all, f) != all) die("cannot read", argv[3]);
        fclose(f);
    }
    static int64_t og[3][4096];
    static span sp[3][4096];
    int no[3] = {1, 1, 1}, ns[3] = {1, 1, 1};
    for (int a = 0; a < 3 && !places; a++) { if (r.n[a] / st > 4000) die("too many tiles", nullptr); no[a] = grid(r.n[a], P, st, sh[a], og[a]), ns[a] = spans(og[a], no[a], r.n[a], P, mg, R, C, sp[a]); }
    int64_t all = (int64_t)no[0] * no[1] * no[2], (*mid)[3] = nullptr;   /* --at: a tile and a window about each place of a list */
    if (places) {
        FILE *f = fopen(places, "r");
        long long q[3];
        char l[256];
        if (!f) die("cannot read", places);
        for (all = 0; fgets(l, sizeof l, f);) if (sscanf(l, "%lld %lld %lld", q, q + 1, q + 2) == 3) {
            if (!(mid = realloc(mid, (size_t)(all + 1) * sizeof *mid))) die("out of memory", nullptr);
            for (int a = 0; a < 3; a++) if ((mid[all][a] = (q[a] - P / 2) & ~(C - 1)) < 0 || mid[all][a] + P > r.n[a]) die("--at: a tile about a place must lie in the box:", l);
            all++;
        }
        fclose(f), no[0] = ns[0] = (int)all;
        if (!all || all > 4096) die("--at: 1 to 4096 places, a line Z Y X each:", places);
    }
    uint8_t *want = nullptr;
    if (only) {
        FILE *f = fopen(only, "r");
        long long q;
        char l[256];
        if (!f || !(want = calloc((size_t)all, 1))) die("cannot read", only);
        while (fgets(l, sizeof l, f)) if (sscanf(l, "%lld", &q) == 1 && q >= 0 && q < all) want[q] = 1;
        fclose(f);
    }
    if (zb > no[0]) zb = no[0];
    char p[1200];
    mkdir(argv[7], 0755);
    for (int k = 0; k < nk; k++) {
        if (ks[k]) snprintf(p, sizeof p, "%s/t%02d", argv[7], ks[k]), mkdir(p, 0755); else snprintf(p, sizeof p, "%s", argv[7]);
        snprintf(p + strlen(p), sizeof p - strlen(p), "/tiles-z%03lld-%03lld.tsv", (long long)za, (long long)zb);
        if (!(r.tsv[ks[k]] = fopen(p, "w"))) die("cannot write", p);
        fprintf(r.tsv[ks[k]], "# idx gz gy gx oz oy ox (side %lld, overlap %lld, crop %lld %lld %lld, org %lld %lld %lld, i16)\n", (long long)(P * 2 / C), (long long)(ov * 2 / C), (long long)(r.n[0] * 2 / C), (long long)(r.n[1] * 2 / C), (long long)(r.n[2] * 2 / C), (long long)(r.org[0] * 2 / C), (long long)(r.org[1] * 2 / C), (long long)(r.org[2] * 2 / C));
    }
    bready(argv[2]);
    uint8_t *raw = xm((size_t)R3), *u = nt_host_alloc((size_t)R3), *bd = nt_host_alloc((size_t)NC3), *fg_ = nt_host_alloc((size_t)NC3), *b1 = xm((size_t)NC3), *f1 = xm((size_t)NC3), *tb = xm((size_t)P3), *tf = xm((size_t)P3), *rd = xm((size_t)R3);
    float *ph = nt_host_alloc(4 * (size_t)NC3), *p1 = xm(4 * (size_t)NC3), *tp = xm(4 * (size_t)P3), ms[2];
    int16_t *tq = xm(2 * (size_t)P3);
    int64_t runs = 0, clip = 0;
    double t1 = 0;
    for (int64_t iw = 0; iw < (int64_t)ns[0] * ns[1] * ns[2]; iw++) {
        const span *c[3] = {&sp[0][iw / (ns[1] * ns[2])], &sp[1][iw / ns[2] % ns[1]], &sp[2][iw % ns[2]]};
        int64_t lo[3], e[3], fgn = 0;
        int read = 0;
        if (mid) for (int a = 0; a < 3; a++) og[a][a ? 0 : iw] = mid[iw][a], sp[a][a ? 0 : iw] = (span){(mid[iw][a] - (R - P) / 2) & ~(C - 1), a ? 0 : (int)iw, a ? 1 : (int)iw + 1};
        for (int a = 0; a < 3; a++) lo[a] = c[a]->o < 0 ? 0 : c[a]->o, e[a] = (c[a]->o + R > nn[a] ? nn[a] : c[a]->o + R) - lo[a];
        for (int k = 0; k < nk; k++) {
            int done = 0;
            for (int z = c[0]->a; z < c[0]->b; z++) for (int y = c[1]->a; y < c[1]->b; y++) for (int x = c[2]->a; x < c[2]->b; x++) {
                const tile t = {.o = {og[0][z], og[1][y], og[2][x]}, .g = {z, y, x}, .idx = ((int64_t)z * no[1] + y) * no[2] + x, .k = ks[k]};
                if (z < za || z >= zb || (want && !want[t.idx]) || kept(&r, &(tile){.o = {t.o[0] * 2 / C, t.o[1] * 2 / C, t.o[2] * 2 / C}, .g = {z, y, x}, .idx = t.idx, .k = t.k})) continue;
                if (!read) {
                    read = 1, memset(raw, 0, (size_t)R3);
                    if (r.arr && nt_arr_read(r.arr, (int64_t[]){r.org[0] + lo[0], r.org[1] + lo[1], r.org[2] + lo[2], e[0], e[1], e[2]}, NT_D_U8, rd)) die("read:", nt_data_error());
                    for (int64_t i = 0; i < e[0]; i++) for (int64_t j = 0; j < e[1]; j++) memcpy(raw + ((lo[0] - c[0]->o + i) * R + lo[1] - c[1]->o + j) * R + lo[2] - c[2]->o, r.arr ? rd + (i * e[1] + j) * e[2] : box + ((lo[0] + i) * nn[1] + lo[1] + j) * nn[2] + lo[2], (size_t)e[2]);
                    stats(raw, R3, ms);
                }
                fgn = 0;
                const int64_t q[3] = {t.o[0] - c[0]->o, t.o[1] - c[1]->o, t.o[2] - c[2]->o};
                for (int64_t i = 0; i < P; i++) for (int64_t j = 0; j < P; j++) { const uint8_t *v = raw + ((q[0] + i) * R + q[1] + j) * R + q[2]; for (int64_t l = 0; l < P; l++) fgn += v[l] > 0; }
                if ((double)fgn <= r.minfg * (double)(P * P * P)) { r.nskip++; continue; }
                if (!done) {
                    done = 1, runs++;
                    int kk = t.k;
                    if (OUTIN && !isnan(ax[0])) {
                        const double o[3] = {(double)c[0]->o, (double)c[1]->o, (double)c[2]->o};
                        const double a4[4] = {ax[0] + ax[2] * o[0] - o[1], ax[1] + ax[3] * o[0] - o[2], ax[2], ax[3]};
                        double p0[3], d[3];
                        for (int a = 0; a < 3; a++) { const int f = kk >> PERM6[kk / 8][a] & 1; p0[a] = f ? (double)(R - 1) : 0, d[a] = f ? -1 : 1; }
                        outcells(a4, PERM6[kk / 8], p0, d, (double)R, ov_), OUTAT = ov_;
                    }
                    orient_u8(raw, u, R, kk, 0), answer(u, ms, R, C, um, r.sure, ph, bd, fg_);
                    orient_f(ph, p1, NC, kk, 1), orient_u8(bd, b1, NC, kk, 1), orient_u8(fg_, f1, NC, kk, 1);
                    if (runs == 1) t1 = now();
                }
                double mc = 0, mx = 0, mm = 0, mw = 0;
                for (int64_t i = 0; i < PQ; i++) for (int64_t j = 0; j < PQ; j++) {
                    const int64_t s = ((q[0] / C + i) * NC + q[1] / C + j) * NC + q[2] / C, d = (i * PQ + j) * PQ;
                    memcpy(tp + d, p1 + s, 4 * (size_t)PQ), memcpy(tb + d, b1 + s, (size_t)PQ), memcpy(tf + d, f1 + s, (size_t)PQ);
                }
                for (int64_t j = 0; j < P3; j++) if (tf[j]) { const double w = tb[j], a = 2 * M_PI * (double)tp[j]; mc += w * cos(a), mx += w * sin(a), mm += (double)tp[j], mw++; }
                const double c0 = atan2(mx, mc) / (2 * M_PI);
                const float cc = (float)(c0 + rint(mm / (mw > 0 ? mw : 1) - c0));
                for (int64_t j = 0; j < P3; j++) { const float v = tp[j] - cc; clip += fabsf(v) > 15.9f, tq[j] = (int16_t)lrintf(fminf(fmaxf(v, -15.9f), 15.9f) * 2048); }
                r.nrun++;
                const tile w = {.o = {t.o[0] * 2 / C, t.o[1] * 2 / C, t.o[2] * 2 / C}, .g = {t.g[0], t.g[1], t.g[2]}, .idx = t.idx, .k = t.k};   /* (the tables count in half cells, as wsm tiles' readers do) */
                if (put(&r, &w, tq, tb, tf)) die("cannot write into", r.dir);
            }
        }
    }
    printf("bignet tiles: %lld tiles from %lld windows of %lld, %lld kept, %lld nearly empty; %lld cells past the file's 15.9 turns; %.3f s a window after the first\n", (long long)r.nrun, (long long)runs, (long long)R, (long long)r.nkeep, (long long)r.nskip, (long long)clip, runs > 1 ? (now() - t1) / (double)(runs - 1) : 0);
    for (int k = 0; k < 48; k++) if (r.tsv[k]) { const int bad = ferror(r.tsv[k]); if (fclose(r.tsv[k]) || bad) die("cannot write all of a table: is the disk full?", nullptr); }
    return 0;
}
/* the same of windows made on the card: scan and labels as the net gets them, i's use c as w<i>.*<c> */
static int gdump(char **argv)
{
    blist(argv[2], 0), gsize(), mkdir(argv[3], 0755), BATCH = 1;
    crop_ w = cropalloc(1), w2 = GNEAR > 0 ? cropalloc(1) : (crop_){0};
    const crop_ *o2 = GNEAR > 0 ? &w2 : nullptr;
    guse use = gusealloc();
    float *t = xm(4 * (size_t)H3), *lab = xm(4 * 18 * (size_t)H3), *pap = xm(4 * (size_t)H3), *hot = xm(4 * (size_t)H3), ms[2];
    uint8_t *u = xm((size_t)S3), *wd = LOOK ? xm((size_t)LOOK * (size_t)LOOK * (size_t)LOOK) : nullptr;
    for (int i = 0; i < atoi(argv[4]); i++) {
        uint64_t r = SEED * 1000003 + (uint64_t)i * 7919;
        const double t0 = now();
        for (int k = 0; gread(&w, 0, 0, -1, rn(&r)); k++) if (k > 200) die("no windows with papyrus", nullptr);
        const double t1 = now();
        for (int k = 0; o2 && gread(&w2, 0, 0, (i + 1) % GN[0], rn(&r)); k++) if (k > 200) die("no windows with papyrus", nullptr);
        for (int c = 0; c < SERVE; c++) {
            const int two[3] = {2, 2, 2};
            const double t2 = now();
            gdraws(&w, &use, (int64_t)i * SERVE + c, settle((int64_t)i * SERVE + c)), nt_step_begin();
            const gwin g = gmake(&w, o2, 1, use.p, use.str, use.gain, use.rnd, 1);
            nt m = nt_reshape(g.ms, 5, (int64_t[]){1, 2, 1, 1, 1});
            nt_out_u8(nt_cast(nt_pixel_shuffle(nt_mul(nt_adds(nt_add(nt_div(g.x, cut(m, 1, 1, 2)), cut(m, 1, 0, 1)), .5), g.fg), two), NT_U8), u);
            nt_out(g.l.t, t), nt_out(nt_concat(6, (nt[]){g.l.ww, g.l.tb, g.l.ts, g.l.wb, g.l.wq, g.l.q}, 1), lab), nt_out(g.pap, pap), nt_out(g.hot, hot), nt_out(g.ms, ms);
            if (LOOK) nt_out_u8(nt_cast(nt_pixel_shuffle(g.rw, two), NT_U8), wd);
            nt_step_end();
            char p[64], n[8] = "";
            if (c) snprintf(n, sizeof n, "%d", c);
            printf("window %d use %d: read in %.2f s, made in %.3f s\n", i, c, t1 - t0, now() - t2);
#define GU(nm, v, z) snprintf(p, sizeof p, "w%02d." nm, i, n), wr(argv[3], p, v, (size_t)(z))
            GU("ct%s.u8", u, S3), GU("t%s.f32", t, 4 * H3), GU("lab%s.f32", lab, 4 * NLAB * H3), GU("pap%s.f32", pap, 4 * H3), GU("hot%s.f32", hot, 4 * H3), GU("use%s.f32", use.p, 4 * NG);
            if (LOOK) GU("wide%s.u8", wd, (int64_t)LOOK * LOOK * LOOK);
            if (KEEP == 1 || c) continue;   /* the window as training keeps it, and as it lies after each of KEEP - 1 turns */
            gstep(&w, o2, 1, use.p, use.str, use.gain, use.rnd);
            float dir[5];
            for (int k = 0; k < KEEP; k++) {
                const double t3 = now();
                if (k) gturn(1, gop(i * KEEP + k), 1, use.pen);
                const double t4 = now();
                const gkeep K = gkept(1);
                nt_step_begin(), nt_out_u8(nt_pixel_shuffle(K.x, two), u), nt_out(K.t, t), nt_out(nt_cast(K.lab, NT_F32), lab);
                if (LOOK) nt_out_u8(nt_pixel_shuffle(K.xw, two), wd);
                nt_step_end();
                for (int a = 0; a < 3; a++) dir[a] = (float)GDIR[a];
                dir[3] = use.pen[0], dir[4] = use.pen[1], snprintf(n, sizeof n, "%d", k), printf("window %d turn %d: %.3f s\n", i, k, t4 - t3);
                GU("kct%s.u8", u, S3), GU("kt%s.f32", t, 4 * H3), GU("klab%s.f32", lab, 4 * (WAY > 0 ? 18 : NLAB) * H3), GU("kdir%s.f32", dir, 20);
                if (LOOK) GU("kwide%s.u8", wd, (int64_t)LOOK * LOOK * LOOK);
            }
        }
    }
    return 0;
}
static int cmd_bdump(int argc, char **argv)   /* windows as training sees them */
{
    if (argc < 5) return fprintf(stderr, "usage: bignet dump LIST OUT N [options]\n"), 2;
    HARD = 0, SLO = .9, noise_init(), bopts(argc, argv, 5);
    if (CARD) return gdump(argv);
    load_list(argv[2], 0), mkdir(argv[3], 0755);
    bwin w = bwalloc(1), tw_ = SERVE > 1 ? bwalloc(1) : (bwin){0};
    for (int i = 0; i < atoi(argv[4]); i++) {
        uint64_t r = SEED * 1000003 + (uint64_t)i * 7919;
        int k = 0;
        const double t0 = now();
        while (bmake(&w, 0, rn(&r), 1, 1, nullptr, nullptr)) if (++k > 200) die("no windows with papyrus", nullptr);
        double pa = 0, ho = 0, lo = 1e9, hi = -1e9, cr = 0;
        const double t1 = now();
        for (int64_t j = 0; j < H3; j++) { ho += w.hot[j] > 0; if (w.pap[j]) pa++, cr += w.crk[j], lo = fmin(lo, w.t[j]), hi = fmax(hi, w.t[j]); }
        printf("window %d: papyrus %.3f, crushed %.3f of it, turns %.1f, unreadable %.3f, %d draws thrown away, %.2f s\n", i, pa / (double)H3, cr / fmax(pa, 1), hi - lo, ho / (double)H3, k, t1 - t0);
        char p[64];
        DU("ct.u8", u, S3), DU("t.f32", t, 4 * H3), DU("lab.u8", lab, NLAB * H3), DU("n.i8", n, 3 * H3), DU("pap.u8", pap, H3), DU("hot.u8", hot, H3);
        for (int c = 1; c < SERVE; c++) {   /* and as its later uses see it */
            bturn(&w, &tw_, 0, 1, bway(i, c), 1);
            snprintf(p, sizeof p, "w%02d.ct%d.u8", i, c), wr(argv[3], p, tw_.u, (size_t)S3), snprintf(p, sizeof p, "w%02d.t%d.f32", i, c), wr(argv[3], p, tw_.t, 4 * (size_t)H3), snprintf(p, sizeof p, "w%02d.lab%d.u8", i, c), wr(argv[3], p, tw_.lab, (size_t)(NLAB * H3));
        }
    }
    return 0;
}
#ifndef BIGNET_PART   /* src/meshbox.c takes the rest */
int main(int argc, char **argv)
{
    const char *c = argc > 1 ? argv[1] : "";
    setenv("NWC_PREC", "auto", 0), setenv("NWC_PLAN", "recompute", 0);
    if (!strcmp(c, "train") && argc > 3) return cmd_btrain(argc, argv, 0);
    if (!strcmp(c, "forbidden") && argc == 4) return cmd_forbidden(argv[2], argv[3]);
    if (!strcmp(c, "plan")) return cmd_btrain(argc, argv, 1);
    if (!strcmp(c, "check")) return cmd_bcheck(argc, argv);
    if (!strcmp(c, "mean")) return cmd_bmean(argc, argv);
    if (!strcmp(c, "parts")) return cmd_bparts(argc, argv);
    if (!strcmp(c, "window")) return cmd_window(argc, argv, 0);
    if (!strcmp(c, "far")) return cmd_window(argc, argv, 1);
    if (!strcmp(c, "hard")) return cmd_hard(argc, argv);
    if (!strcmp(c, "dump")) return cmd_bdump(argc, argv);
    if (!strcmp(c, "tiles")) return cmd_btiles(argc, argv);
    if (!strcmp(c, "enlarge")) return cmd_enlarge(argc, argv);
    return fprintf(stderr, "usage: bignet train|plan|check|window|far|hard|dump|tiles|enlarge ... (the head of src/bignet.c)\n"), 2;
}
#endif
