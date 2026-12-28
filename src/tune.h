/* tune.h: the critic as the painter's teacher (docs/critic.md, part B). Part of paint.c.

     paint tune --net PAINTER.net --drawn LIST --list data/painter.tsv --data DIR --out DIR [--steps 6000 --batch 2 --patch 96 --lr 2e-5 --clr 5e-4 --rs 3, 0: no R --rk 3 --rn .05 --walk 16 --order 2 --through 8 --match 64 --push .5 --critic CRITIC.net --alone 200 --extra 2 --store 128 --leave FILE --save 500 --stop MIN]
     paint locks BOXDIR OTHER [--rs S --rk K --patch 64]     what the three locks say of OTHER/ct.u8 as a painted BOXDIR

   LIST: a line a drawn box with its labels (ct.u8, ph.f32, box.txt): BOXDIR, or BOXDIR STYLE; the style is else read off the name, STYLE_sROLL_N. --leave: styles that neither side ever shows, a line each: for the judge.
   A step: the painter draws patches of ours from pure noise in --walk steps, the very steps it is used with, the gradient going through the last --through of them; the critic, trained beside it (from --critic, else from nothing), says of each place whether it is painted or real; real patches of the same
   styles, with about as much papyrus, stand against them and are at the same time the painter's ordinary training (the anchor). Locks, so that the labels stay true:
     1  R(painted) is R(drawn), at the s and k in use; what is finer is free, and so are a gain and an offset within what R's training draws
     2  the picture's first wave over a turn, a cos 2 pi ph and a sin 2 pi ph smoothed, stands to the drawn one's as it did: sheets neither change places nor go nor come. Under a sixth of a spacing costs nothing
     3  nothing lies in wide gaps
   --push: how hard the critic pulls: its gradient on the painter's last layer, as a share of what the locks and the anchor give together; measured every 100 steps. --alone: so many steps the critic learns before it pulls.
   --extra: after each step the critic takes so many of its own, on patches out of the last --store painted ones and the real ones beside them, under new guards: a teacher that is outplayed teaches nothing. */
enum { CH = 22, CJ = 4, TBIN = 23, LOCKS = 3 };   /* the critic's reach to every side, voxels from answer to answer */

/* ---- the locks: [B][1][P^3] in relative grey, 0 air, 1 papyrus; one figure a sample out, [B] ---- */
static nt sm1(nt x, double s, int ax)   /* one channel, smoothed along an axis; what lacks neighbours falls away */
{
    float k[64];
    const int st[3] = {1, 1, 1}, pd[3] = {0, 0, 0};
    int64_t w[5] = {1, 1, 1, 1, 1};
    w[2 + ax] = 2 * kern(s, k) + 1;
    return nt_conv(x, nt_input(NT_F32, 5, w, k), st, pd, nullptr, 1);
}
static nt sm3(nt x, double s) { return sm1(sm1(sm1(x, s, 0), s, 1), s, 2); }
static nt crop(nt x, int64_t m)
{
    const int64_t a[5] = {0, 0, m, m, m}, b[5] = {nt_dim(x, 0), nt_dim(x, 1), nt_dim(x, 2) - m, nt_dim(x, 3) - m, nt_dim(x, 4) - m};
    return nt_slice(x, a, b);
}
static nt chan(nt x, int64_t c) { const int64_t a[5] = {0, c, 0, 0, 0}, b[5] = {nt_dim(x, 0), c + 1, nt_dim(x, 2), nt_dim(x, 3), nt_dim(x, 4)}; return nt_slice(x, a, b); }
static nt part(nt x, int64_t i, int64_t n) { const int64_t a[5] = {i, 0, 0, 0, 0}, b[5] = {i + n, nt_dim(x, 1), nt_dim(x, 2), nt_dim(x, 3), nt_dim(x, 4)}; return nt_slice(x, a, b); }
static nt per1(nt x) { return nt_reshape(x, 1, (int64_t[]){nt_dim(x, 0)}); }
/* c0: R of the drawing without its noise, P^3 */
static nt lock_r(nt ap, nt c0, const rpar *R)
{
    const double tol = .05, q = .5 / tanh(R->k / 2);
    nt a = sm3(nt_clamp(ap, -.3, 1.5), PRE);
    if (R->k > .05) a = nt_adds(nt_muls(nt_tanh(nt_muls(nt_adds(a, -.5), R->k)), q), .5);
    a = sm3(a, R->s);
    nt c = crop(c0, (nt_dim(c0, 2) - nt_dim(a, 2)) / 2), d = nt_sub(a, c), m = nt_mean(d, 30, 1), v = nt_sub(c, nt_mean(c, 30, 1)), vv = nt_mean(nt_square(v), 30, 1);
    d = nt_sub(d, m);
    nt b = nt_div(nt_mean(nt_mul(d, v), 30, 1), nt_adds(vv, 1e-3));   /* a gain, left free up to .25; an offset up to .1 */
    d = nt_sub(d, nt_mul(b, v));
    nt o = nt_relu(nt_adds(nt_abs(m), -.1)), g = nt_relu(nt_adds(nt_abs(b), -.25));
    return per1(nt_muls(nt_add(nt_mean(nt_square(d), 30, 1), nt_add(nt_square(o), nt_mul(nt_square(g), vv))), 1 / (tol * tol)));
}
/* tn: cos and sin of 2 pi turn and 1, all three 0 where no turn is known. Only where the drawing itself shows the turn */
static nt lock_turn(nt ap, nt ad, nt tn)
{
    const int two[3] = {2, 2, 2};
    const double s = optd("--ts", 3), show = optd("--tshow", .06), free_ = optd("--tfree", .3);
    const int64_t B = nt_dim(ap, 0);
    nt t = nt_avg_pool(tn, two, two, nullptr), p = nt_avg_pool(ap, two, two, nullptr), d = nt_avg_pool(ad, two, two, nullptr), c = chan(t, 0), z = chan(t, 1), m = chan(t, 2);
    nt x = sm3(nt_concat(9, (nt[]){m, c, z, nt_mul(p, m), nt_mul(p, c), nt_mul(p, z), nt_mul(d, m), nt_mul(d, c), nt_mul(d, z)}, 0), s), v[9];
    for (int i = 0; i < 9; i++) v[i] = part(x, i * B, B);
    nt w = nt_adds(v[0], 1e-3), pm = nt_div(v[3], w), dm = nt_div(v[6], w);
    nt pc = nt_sub(v[4], nt_mul(pm, v[1])), ps = nt_sub(v[5], nt_mul(pm, v[2])), dc = nt_sub(v[7], nt_mul(dm, v[1])), ds = nt_sub(v[8], nt_mul(dm, v[2]));
    nt dd = nt_add(nt_square(dc), nt_square(ds)), q = nt_div(nt_add(nt_mul(pc, dc), nt_mul(ps, ds)), nt_adds(dd, 1e-6));
    nt on = nt_detach(nt_mul(nt_cast(nt_gt(dd, nt_const(show * show)), NT_F32), nt_cast(nt_gt(v[0], nt_const(.8)), NT_F32)));
    const double n = (double)(nt_dim(x, 2) * nt_dim(x, 3) * nt_dim(x, 4));
    return per1(nt_div(nt_sum(nt_mul(on, nt_square(nt_relu(nt_adds(nt_neg(q), free_)))), 30, 1), nt_adds(nt_sum(on, 30, 1), .02 * n)));
}
static nt lock_gap(nt ap, nt gap)   /* gap: 1 where the drawing has air and nothing within three voxels */
{
    nt a = sm3(ap, 1), g = crop(gap, 3);
    const double n = (double)(nt_dim(a, 2) * nt_dim(a, 3) * nt_dim(a, 4));
    return per1(nt_div(nt_sum(nt_mul(g, nt_square(nt_relu(nt_adds(a, -.5)))), 30, 1), nt_const(.02 * n)));   /* (not over the gap's own size: a clump counts alike in a wide one) */
}
static const double LOCKW[LOCKS] = {1, 10, 100};

/* ---- the critic: critic.c's net at three levels, and its guards ---- */
static struct { nt p[128]; char nm[128][24]; int n, k; } CNS[2];   /* a second one: src/refine.h */
static int CK;   /* which of them is meant */
#define CN CNS[CK]
static nt cpar(const char *what, int rank, const int64_t *sh, double std)
{
    if (CN.k < CN.n) return CN.p[CN.k++];
    if (CN.n == 128) die("too many parameters", nullptr);
    snprintf(CN.nm[CN.n], 24, "%s.%s%d", CK ? "coarse" : "critic", what, CN.n);
    nt p = nt_param(CN.nm[CN.n], rank, sh);
    if (std > 0) nt_init_normal(p, std, TR.seed * 1000 + 500 + 200 * (uint64_t)CK + (uint64_t)CN.n);
    CN.k++;
    return CN.p[CN.n++] = p;
}
static nt cconv(nt x, int64_t co, int k, int s, double gain)
{
    const int64_t ci = nt_dim(x, 1), sh[5] = {co, ci, k, k, k};
    nt w = cpar("w", 5, sh, gain / sqrt((double)(ci * k * k * k))), b = cpar("b", 1, &co, 0);
    const int st[3] = {s, s, s}, pd[3] = {(k - 1) / 2, (k - 1) / 2, (k - 1) / 2};
    return nt_add(nt_conv(x, w, st, pd, nullptr, 1), nt_reshape(b, 5, (int64_t[]){1, co, 1, 1, 1}));
}
static nt cblock(nt x) { const int64_t c = nt_dim(x, 1); return nt_add(x, cconv(nt_silu(norm(cconv(nt_silu(norm(x)), c, 3, 1, 1.4))), c, 3, 1, .3)); }
static int ccells(void) { return (TR.P - 1 - CH) / CJ - (CH + CJ - 1) / CJ + 1; }
static nt critic_net(nt x)   /* [N][1][P^3] -> [N][1][C^3], only answers whose whole cube lies in the patch */
{
    CN.k = 0;
    nt h = cblock(cconv(x, 16, 3, 1, 1));
    for (int l = 1; l < 3; l++) h = cblock(cconv(nt_silu(norm(h)), 16 << l, 3, 2, 1.4));
    h = cconv(nt_silu(norm(h)), nt_dim(h, 1), 3, 1, 1.4);
    h = cconv(nt_silu(norm(h)), nt_dim(h, 1), 1, 1, 1.4);
    h = cconv(nt_silu(norm(h)), 1, 1, 1, 1);
    const int64_t lo = (CH + CJ - 1) / CJ, hi = lo + ccells();
    return nt_slice(h, (int64_t[]){0, 0, lo, lo, lo}, (int64_t[]){nt_dim(h, 0), 1, hi, hi, hi});
}
static nt sm3b(nt x, double s) { const int64_t r = (int64_t)ceil(3 * s), p[5] = {0, 0, r, r, r}; return sm3(nt_pad_mode(x, p, p, NT_PAD_BORDER), s); }
/* blur, a bend, gain, offset, noise: g [N][6] of the CPU's drawing; n: white noise */
static nt guards(nt a, nt g, nt n)
{
    nt v[6];
    for (int i = 0; i < 6; i++) v[i] = nt_reshape(nt_slice(g, (int64_t[]){0, i}, (int64_t[]){nt_dim(g, 0), i + 1}), 5, (int64_t[]){nt_dim(g, 0), 1, 1, 1, 1});
    a = nt_clamp(a, -.5, 2.2);
    nt b = nt_add(a, nt_mul(v[0], nt_sub(sm3b(a, 1), a))), c = nt_clamp(b, 0, 1);
    b = nt_add(nt_mul(nt_add(b, nt_mul(v[1], nt_mul(c, nt_adds(nt_neg(c), 1)))), v[2]), v[3]);
    b = nt_add(b, nt_mul(v[4], nt_add(nt_mul(nt_adds(nt_neg(v[5]), 1), n), nt_mul(nt_muls(v[5], 4), sm3b(n, .8)))));
    return nt_muls(nt_adds(b, -.6), 2);
}
static void guard_draw(rng *r, float e[6]) { e[0] = (float)ru(r), e[1] = (float)(.25 * (2 * ru(r) - 1)), e[2] = (float)exp(.15 * rn(r)), e[3] = (float)(.08 * rn(r)), e[4] = (float)(.03 + .12 * ru(r)), e[5] = (float)ru(r); }
static nt softplus(nt x) { return nt_add(nt_relu(x), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(x))), 1))); }

/* ---- drawn boxes ---- */
typedef struct { uint8_t *u; const int8_t *t; int64_t n[3]; double air, pap; int s, c; } dvol;
static struct { dvol *v; int n; } TD;
static int nm_cut(const char *dir, char o[64])   /* STYLE of .../STYLE_sROLL_N */
{
    const char *b = dir + strlen(dir), *e = nullptr;
    while (b > dir && b[-1] != '/') b--;
    for (const char *p = b; (p = strstr(p, "_s")); p += 2) if (p[2] >= '0' && p[2] <= '9') e = p;
    if (!e || e - b > 63) return 0;
    snprintf(o, 64, "%.*s", (int)(e - b), b);
    return 1;
}
static dvol drawn_load(const char *dir)
{
    MAPPED = 2;
    const box b = box_load(dir);
    MAPPED = 0;
    dvol v = {.u = b.ct, .t = b.t, .n = {b.n[0], b.n[1], b.n[2]}, .s = -1, .c = -1};
    if (!strstr(b.text, "scroll ")) die("not a drawn box: no line `scroll`", dir);
    if (!drawn_greys(b.text, &v.air, &v.pap)) die("no line `grey AIR PAPYRUS`", dir);
    if (!v.t) die("no turn: neither ph.f32 nor turn.i8", dir);
    for (int d = 0; d < 3; d++) if (b.n[d] % 2) die("odd sides", dir);
    return v;
}
/* a window of a drawn box, Q = P + 2 M wide: a [Q^3] relative grey (0 on masked ground), and of its middle P: tn, bad (masked) */
static void drawn_cut(const dvol *v, const int64_t o[3], const int f[4], int M, float *a, float *tn, uint8_t *bad)
{
    const int P = TR.P, Q = P + 2 * M;
    const float air = (float)v->air, k = (float)(1 / (v->pap - v->air));
    const int64_t *n = v->n;
    int64_t *ix[3]; int64_t st[3] = {n[1] * n[2], n[2], 1};   /* where row i of window axis d lies along the box's axis ax[d] */
    const int ax[3] = {0, f[3] ? 2 : 1, f[3] ? 1 : 2};
    for (int d = 0; d < 3; d++) {
        ix[d] = xm((size_t)Q * 8);
        for (int i = 0; i < Q; i++) { int64_t e = o[ax[d]] - M + (f[ax[d]] ? Q - 1 - i : i); ix[d][i] = e < 0 ? 0 : e >= n[ax[d]] ? n[ax[d]] - 1 : e; }
    }
    for (int z = 0; z < Q; z++) for (int y = 0; y < Q; y++) {
        const uint8_t *u = v->u + ix[0][z] * st[0] + ix[1][y] * st[ax[1]];
        float *w = a + ((int64_t)z * Q + y) * Q;
        for (int x = 0; x < Q; x++) { const uint8_t g = u[ix[2][x] * st[ax[2]]]; w[x] = g ? ((float)g - air) * k : 0; }
        if (bad && z >= M && z < M + P && y >= M && y < M + P) { uint8_t *b = bad + ((int64_t)(z - M) * P + y - M) * P; for (int x = 0; x < P; x++) b[x] = !u[ix[2][x + M] * st[ax[2]]]; }
    }
    const int64_t PP = (int64_t)P * P * P;
    for (int z = 0, j = 0; z < P; z++) for (int y = 0; y < P; y++) for (int x = 0; x < P; x++, j++) {
        int64_t e[3]; float q[TCH];
        e[0] = ix[0][z + M], e[ax[1]] = ix[1][y + M], e[ax[2]] = ix[2][x + M], turn_at(v->t, n, e, q);
        for (int k1 = 0; k1 < TCH; k1++) tn[k1 * PP + j] = q[k1];
    }
    for (int d = 0; d < 3; d++) free(ix[d]);
}
/* air with nothing within three voxels: a, Q wide, is smoothed here; t: room */
static void gaps(float **a, float **t, int M, const uint8_t *bad, float *gap)
{
    const int P = TR.P, Q = P + 2 * M;
    const int64_t n[3] = {Q, Q, Q}, N = (int64_t)Q * Q * Q, st[3] = {(int64_t)Q * Q, Q, 1};
    smooth(a, t, n, 1, 0);
    for (int64_t i = 0; i < N; i++) (*a)[i] = (*a)[i] > .35f;
    for (int d = 0; d < 3; d++) {
        for (int z = 0, i = 0; z < Q; z++) for (int y = 0; y < Q; y++) for (int x = 0; x < Q; x++, i++) {
            const int p = d == 0 ? z : d == 1 ? y : x;
            float m = 0;
            for (int e = p < 3 ? -p : -3; e <= 3 && p + e < Q; e++) if ((*a)[i + e * st[d]] > m) m = 1;
            (*t)[i] = m;
        }
        float *q = *a; *a = *t, *t = q;
    }
    for (int z = 0, i = 0; z < P; z++) for (int y = 0; y < P; y++) for (int x = 0; x < P; x++, i++) gap[i] = (*a)[((int64_t)(z + M) * Q + y + M) * Q + x + M] == 0 && !(bad && bad[i]);
}

/* ---- a step's data ---- */
typedef struct { batch r; float *z, *c, *c0, *ad, *tn, *gap, *n, *g, *rp, *ss, *sc, *ok, *sh, *off; int64_t step; rpar R; int *who; } tbatch;   /* who, if there: which drawn box each of ours is cut from; off: how much more or less papyrus the real patch has than ours */
/* the real boxes' share of papyrus in every patch laid on a lattice of 16 voxels. Real papyrus is seldom solid (3 % of the places at random), our drawings often: patches taken blindly would hardly ever show the critic solid real
   ground, and the painter would hear nothing of its own. So each of ours meets a real patch of its look with about as much papyrus */
static struct { float *sh; int64_t m[3]; } *RS;
static void share_box(void *cx, int64_t i)
{
    (void)cx;
    const vol *v = &DV.v[i];
    const int64_t K = 16, e = TR.P / K, *n = v->n, g[3] = {n[0] / K, n[1] / K, n[2] / K};
    const double cut = 8 * (v->air + v->pap);   /* a cell of 16 greys (of 2 x 4 x 2 voxels), over half way */
    float *c = calloc((size_t)(g[0] * g[1] * g[2]), 4);
    if (!c) die("no memory", nullptr);
    for (int64_t z = 0; z < g[0]; z++) for (int64_t y = 0; y < g[1]; y++) for (int64_t x = 0; x < g[2]; x++) {
        int k = 0;
        for (int a = 0; a < 16; a += 4) for (int b = 0; b < 16; b += 4) for (int d = 0; d < 16; d += 4) {
            int t = 0;
            for (int q = 0; q < 4; q++) { const uint8_t *u = v->u + ((z * K + a + (q & 1)) * n[1] + y * K + b + (q >> 1)) * n[2] + x * K + d; t += u[0] + u[1] + u[2] + u[3]; }
            k += t > cut;
        }
        c[(z * g[1] + y) * g[2] + x] = (float)k / 64;
    }
    int64_t *m = RS[i].m;
    for (int d = 0; d < 3; d++) m[d] = g[d] - e + 1;
    RS[i].sh = xm((size_t)(m[0] * m[1] * m[2]) * 4);
    for (int64_t z = 0, j = 0; z < m[0]; z++) for (int64_t y = 0; y < m[1]; y++) for (int64_t x = 0; x < m[2]; x++, j++) {
        double t = 0;
        for (int64_t a = 0; a < e; a++) for (int64_t b = 0; b < e; b++) for (int64_t d = 0; d < e; d++) t += c[((z + a) * g[1] + y + b) * g[2] + x + d];
        RS[i].sh[j] = (float)(t / (double)(e * e * e));
    }
    free(c);
}
static int MATCH = 64;   /* so many places are looked at for one; 1: by chance */
static double real_like(const dvol *w, double share, rng *r, int *vol_, int64_t o[3])   /* returns how far off the share is */
{
    int own[256], k = 0;
    for (int i = 0; i < DV.n && k < 256; i++) if (DV.v[i].s == w->s && DV.v[i].c == w->c && DV.v[i].wt > 0) own[k++] = i;
    if (!k) die("a drawn box in a look that no real box has", ST.s[w->s].nm);
    double best = 9;
    for (int t = 0; t < MATCH; t++) {
        const int q = own[(int)(ru(r) * k)];
        int64_t e[3];
        for (int d = 0; d < 3; d++) e[d] = (int64_t)(ru(r) * (double)RS[q].m[d]);
        const double b = fabs(RS[q].sh[(e[0] * RS[q].m[1] + e[1]) * RS[q].m[2] + e[2]] - share);
        if (b < best) { best = b, *vol_ = q; for (int d = 0; d < 3; d++) o[d] = e[d] * 16; }
    }
    for (int d = 0; d < 3; d++) { const int64_t top = DV.v[*vol_].n[d] - TR.P; o[d] += (int64_t)(ru(r) * 16) - 8, o[d] = o[d] < 0 ? 0 : o[d] > top ? top : o[d]; }
    return best;
}
static void cells(const float *a, const uint8_t *bad, float *ok, float *sh)   /* for each answer: does it count, and the share of papyrus in its cube */
{
    const int P = TR.P, S = P + 1, C = ccells(), lo = (CH + CJ - 1) / CJ, K = 2 * CH + 1;
    const int64_t n[3] = {P, P, P}, N = (int64_t)P * P * P;
    float *p = xm((size_t)N * 4), *t = xm((size_t)N * 4);
    int32_t *I = calloc((size_t)S * (size_t)S * (size_t)S, 8), *J = I + (size_t)S * (size_t)S * (size_t)S;
    if (!I) die("no memory", nullptr);
    memcpy(p, a, (size_t)N * 4), smooth(&p, &t, n, 1.5, 0);
    for (int z = 0, i = 0; z < P; z++) for (int y = 0; y < P; y++) for (int x = 0, r = 0, b = 0; x < P; x++, i++) {
        const int64_t j = ((int64_t)(z + 1) * S + y + 1) * S + x + 1, u = S, w = (int64_t)S * S;
        r += p[i] > .5f, b += bad[i], I[j] = r + I[j - u] + I[j - w] - I[j - u - w], J[j] = b + J[j - u] + J[j - w] - J[j - u - w];
    }
    for (int z = 0, i = 0; z < C; z++) for (int y = 0; y < C; y++) for (int x = 0; x < C; x++, i++) {
        const int64_t q = ((int64_t)((z + lo) * CJ - CH) * S + (y + lo) * CJ - CH) * S + (x + lo) * CJ - CH, u = (int64_t)K * S, w = (int64_t)K * S * S;
#define SUM(T) (T[q + w + u + K] - T[q + w + u] - T[q + w + K] - T[q + u + K] + T[q + w] + T[q + u] + T[q + K] - T[q])
        sh[i] = (float)SUM(I) / ((float)K * (float)K * (float)K), ok[i] = sh[i] >= .1f && !SUM(J);
#undef SUM
    }
    free(p), free(t), free(I);
}
/* the share of papyrus in the places of a painted patch against the drawn one's: o[0], o[1] all places, o[2], o[3] those solid in the drawing (over 95 %), sums; o[4], o[5] how many. Falling in solid places: gaps are dug */
static void dug(const float *ap, const float *ad, const uint8_t *bad, double o[6])
{
    const int C = ccells(), n = C * C * C;
    float *v = xm((size_t)n * 16), *ok = v + n, *d = ok + n, *k = d + n;
    cells(ap, bad, k, v), cells(ad, bad, ok, d);
    for (int j = 0; j < n; j++) if (ok[j] > 0) { o[0] += v[j], o[1] += d[j], o[4]++; if (d[j] >= .95f) o[2] += v[j], o[3] += d[j], o[5]++; }
    free(v);
}
static void tsample(void *cx, int64_t i)   /* sample i: a real patch, and ours in its look */
{
    tbatch *b = cx;
    const int noR = b->R.s == SNONE, P = TR.P, M = noR ? 8 : reach(b->R.s), Q = P + 2 * M, C = ccells();
    const int64_t PP = (int64_t)P * P * P, QQ = (int64_t)Q * Q * Q, C3 = (int64_t)C * C * C, B = TR.B, nq[3] = {Q, Q, Q};
    rng r = {mix(TR.seed * 31 + 17 ^ mix((uint64_t)b->step * 1000003u + (uint64_t)i + 1))};
    const dvol *v = &TD.v[(int)(ru(&r) * TD.n)];
    if (b->who) b->who[i] = (int)(v - TD.v);
    int64_t o[3];
    for (int d = 0; d < 3; d++) o[d] = (int64_t)(ru(&r) * (double)(v->n[d] - P + 1));
    const int f[4] = {ru(&r) < .5, ru(&r) < .5, ru(&r) < .5, ru(&r) < .5};
    float *a = xm((size_t)QQ * 4), *t = xm((size_t)QQ * 4), *g = xm((size_t)QQ * 4);
    uint8_t *bad = xm((size_t)PP);
    drawn_cut(v, o, f, M, a, b->tn + i * 3 * PP, bad);
    if (ru(&r) < .5) for (int64_t j = 0; j < PP; j++) b->tn[(i * 3 + 1) * PP + j] *= -1;   /* which way the turn counts is chance, as in training */
    memcpy(g, a, (size_t)QQ * 4);
    for (int z = 0; z < P; z++) for (int y = 0; y < P; y++) memcpy(b->ad + i * PP + ((int64_t)z * P + y) * P, a + ((int64_t)(z + M) * Q + y + M) * Q + M, (size_t)P * 4);
    if (!noR) coarse(&a, &t, nq, &b->R, 0);
    for (int z = 0; z < P; z++) for (int y = 0; y < P; y++) memcpy(b->c0 + i * PP + ((int64_t)z * P + y) * P, a + ((int64_t)(z + M) * Q + y + M) * Q + M, (size_t)P * 4);
    gaps(&g, &t, M, bad, b->gap + i * PP);
    uint64_t s = r.s;
    for (int64_t j = 0; j < PP; j++) {
        s += 0x9e3779b97f4a7c15u;
        const uint64_t q1 = mix(s), q2 = mix(s ^ 0x5851f42d4c957f2du);
        b->z[i * PP + j] = qg(q1), b->c[i * PP + j] = noR ? 0 : 2 * (b->c0[i * PP + j] + (float)b->R.n * qg(q1 >> 32)) - 1, b->n[i * PP + j] = qg(q2), b->n[(i + B) * PP + j] = qg(q2 >> 32);
    }
    r.s = s;
    rp_of(&b->R, b->rp + i * NRP);
    memset(b->ss + i * MAXSTY, 0, MAXSTY * 4), memset(b->sc + i * MAXSTY, 0, MAXSTY * 4);
    b->ss[i * MAXSTY + v->s] = b->sc[i * MAXSTY + v->c] = 1;
    for (int q = 0; q < 2; q++) guard_draw(&r, b->g + (i + q * B) * 6);
    cells(b->ad + i * PP, bad, b->ok + i * C3, b->sh + i * C3);
    double in = 0;
    for (int64_t j = 0; j < PP; j++) in += b->ad[i * PP + j] > .5f;
    b->off[i] = (float)real_like(v, in / (double)PP, &r, &b->r.vol[i], b->r.at[i]);
    sample(&(bjob){&b->r}, i);
    for (int64_t j = 0; j < PP; j++) t[j] = a_of(b->r.x[i * PP + j]);
    cells(t, b->r.bad + i * PP, b->ok + (i + B) * C3, b->sh + (i + B) * C3);
    free(a), free(t), free(g), free(bad);
}
static void *tfill(void *a) { pfor(TR.B, tsample, a); return nullptr; }
static tbatch tbatch_new(rpar R)
{
    const size_t B = (size_t)TR.B, P = (size_t)TR.P, n = B * P * P * P * 4, C = (size_t)ccells(), c = 2 * B * C * C * C * 4;
    tbatch b = {.r = batch_new(), .z = nt_host_alloc(n), .c = nt_host_alloc(n), .c0 = nt_host_alloc(n), .ad = nt_host_alloc(n), .tn = nt_host_alloc(3 * n), .gap = nt_host_alloc(n), .n = nt_host_alloc(2 * n), .g = xm(B * 48),
                .rp = xm(B * NRP * 4), .ss = xm(B * MAXSTY * 4), .sc = xm(B * MAXSTY * 4), .ok = xm(c), .sh = xm(c), .off = xm(B * 4), .R = R};
    b.r.vol = xm(B * sizeof(int)), b.r.at = xm(B * sizeof *b.r.at), b.r.bad = xm(B * P * P * P);
    return b;
}
/* both kinds count alike at every share of papyrus: from a running count of each. w: sums to 1 over each kind */
static void weigh(const float *ok, const float *sh, double h[2][TBIN], float *w)
{
    const int C = ccells(), n = TR.B * C * C * C;
    for (int k = 0; k < 2; k++) for (int j = 0; j < TBIN; j++) h[k][j] *= .98;
    for (int k = 0; k < 2; k++) for (int j = 0; j < n; j++) { const float s = sh[k * n + j]; h[k][s < .95f ? (int)(s * 20) : s < .97f ? 19 : s < .99f ? 20 : s < .999f ? 21 : 22] += ok[k * n + j]; }
    for (int k = 0; k < 2; k++) {
        double t = 0, a[2] = {1e-9, 1e-9};
        for (int j = 0; j < TBIN; j++) a[0] += h[0][j], a[1] += h[1][j];
        for (int j = 0; j < n; j++) { const float s = sh[k * n + j]; const int e = s < .95f ? (int)(s * 20) : s < .97f ? 19 : s < .99f ? 20 : s < .999f ? 21 : 22; const double p = h[k][e] / a[k], q = h[1 - k][e] / a[1 - k]; w[k * n + j] = ok[k * n + j] > 0 ? (float)((p < q ? p : q) / (p + 1e-9)) : 0, t += w[k * n + j]; }
        for (int j = 0; j < n; j++) w[k * n + j] = (float)(w[k * n + j] / (t + 1e-9));
    }
}
/* the store: the last painted patches and the real ones beside them, for the critic's own steps. In 8 bits by the look's two levels, as boxes are: nothing finer than a grey can be hidden, nor learned */
static struct { uint8_t *u; float *ok, *sh, *lev; int cap, n; int64_t put; } SO;   /* u: [cap][2][P^3], ours and real */
static void store_new(int cap)
{
    const size_t PP = (size_t)TR.P * (size_t)TR.P * (size_t)TR.P, C = (size_t)ccells(), c = (size_t)cap * 2 * C * C * C * 4;
    SO.cap = cap, SO.u = xm((size_t)cap * 2 * PP), SO.ok = xm(c), SO.sh = xm(c), SO.lev = xm((size_t)cap * 8);
}
typedef struct { const tbatch *q; const float *pics; } sjob;
static void store_put(void *cx, int64_t i)
{
    const sjob *j = cx;
    const tbatch *q = j->q;
    const int C = ccells();
    const int64_t PP = (int64_t)TR.P * TR.P * TR.P, C3 = (int64_t)C * C * C, k = (SO.put + i) % SO.cap;
    const vol *v = &DV.v[q->r.vol[i]];
    const float air = (float)v->air, d = (float)(v->pap - v->air);
    SO.lev[2 * k] = air, SO.lev[2 * k + 1] = d;
    for (int e = 0; e < 2; e++) {
        uint8_t *u = SO.u + (2 * k + e) * PP;
        for (int64_t m = 0; m < PP; m++) { const float g = air + d * (e ? a_of(q->r.x[i * PP + m]) : j->pics[i * PP + m]) + .5f; u[m] = g < 0 ? 0 : g > 255 ? 255 : (uint8_t)g; }
        memcpy(SO.ok + (2 * k + e) * C3, q->ok + (i + e * TR.B) * C3, (size_t)C3 * 4), memcpy(SO.sh + (2 * k + e) * C3, q->sh + (i + e * TR.B) * C3, (size_t)C3 * 4);
    }
}
typedef struct { float *y, *n, *g, *ok, *sh; const float *white; uint64_t seed; } sbatch;
static void store_get(void *cx, int64_t i)
{
    sbatch *b = cx;
    const int C = ccells();
    const int64_t PP = (int64_t)TR.P * TR.P * TR.P, C3 = (int64_t)C * C * C, B = TR.B;
    rng r = {mix(b->seed + (uint64_t)i)};
    const int64_t k = (int64_t)(((double)i + ru(&r)) / (double)B * SO.n);   /* (one from every B-th of it: no patch twice) */
    for (int e = 0; e < 2; e++) {
        const uint8_t *u = SO.u + (2 * k + e) * PP;
        float t[256], *y = b->y + (i + e * B) * PP, *g = b->g + (i + e * B) * 6;
        for (int m = 0; m < 256; m++) t[m] = ((float)m - SO.lev[2 * k]) / SO.lev[2 * k + 1];
        for (int64_t m = 0; m < PP; m++) y[m] = t[u[m]];
        const int64_t o = (int64_t)(ru(&r) * (double)(2 * B * PP - PP));   /* the step's noise again, from another place on */
        memcpy(b->n + (i + e * B) * PP, b->white + o, (size_t)PP * 4);
        memcpy(b->ok + (i + e * B) * C3, SO.ok + (2 * k + e) * C3, (size_t)C3 * 4), memcpy(b->sh + (i + e * B) * C3, SO.sh + (2 * k + e) * C3, (size_t)C3 * 4);
        guard_draw(&r, g);
    }
}
/* what the critic learns by. y: both kinds, guarded; n: white noise, for the brake: a little noise should not change its mind */
static nt critic_loss(nt y, nt n, nt W, double brake, nt *crit)
{
    const int64_t B = nt_dim(y, 0) / 2;
    nt D1 = critic_net(y);
    *crit = nt_muls(nt_add(nt_sum_all(nt_mul(part(W, 0, B), softplus(nt_neg(part(D1, 0, B))))), nt_sum_all(nt_mul(part(W, B, B), softplus(part(D1, B, B))))), .5);
    if (brake <= 0) return *crit;
    nt D2 = critic_net(nt_add(y, nt_muls(nt_flip(n, 28), .1)));
    return nt_add(*crit, nt_muls(nt_sum_all(nt_mul(W, nt_square(nt_muls(nt_sub(D2, D1), 10)))), brake * .5));
}
static nt critic_step(nt lossc, nt_opt *oc, nt *gc)
{
    nt_grad(lossc, CN.n, CN.p, gc);
    nt gk = nt_const(0);
    for (int i = 0; i < CN.n; i++) gk = nt_add(gk, nt_sum_all(nt_square(gc[i])));
    nt sk = nt_min(nt_const(1), nt_recip(nt_adds(nt_sqrt(gk), 1e-6)));
    for (int i = 0; i < CN.n; i++) gc[i] = nt_mul(gc[i], sk);
    nt_opt_step(oc, gc);
    return gk;
}
typedef struct { float s, w; int y; } tsw;
static int by_s(const void *a, const void *b) { const float x = ((const tsw *)a)->s, y = ((const tsw *)b)->s; return (x > y) - (x < y); }
static double tauc(tsw *v, size_t n)   /* how often a painted place is called more painted than a real one, by weight */
{
    double n0 = 0, n1 = 0, t = 0;
    qsort(v, n, sizeof *v, by_s);
    for (size_t i = 0; i < n; i++) if (v[i].y) t += v[i].w * n0, n1 += v[i].w; else n0 += v[i].w;
    return n0 > 0 && n1 > 0 ? t / n0 / n1 : .5;
}
static void critic_load(const char *path)   /* critic.c's file, of a net like ours */
{
    FILE *f = fopen(path, "rb");
    char l[256];
    int L = 0, W = 0, v = 0;
    if (!f || !fgets(l, sizeof l, f) || strncmp(l, "critic 1", 8)) die("not a critic's net", path);
    while (fgets(l, sizeof l, f) && l[0] != '\n') sscanf(l, "levels %d", &L), sscanf(l, "width %d", &W), v |= !strcmp(l, "view ct\n");
    if (L != 3 || W != 16 || !v) die("--critic: not of three levels, width 16, view ct", path);
    for (int i = 0; i < CN.n; i++) { const size_t n = (size_t)nt_numel(CN.p[i]); float *b = xm(n * 4); if (fread(b, 4, n, f) != n) die("short file", path); nt_param_set(CN.p[i], b), free(b); }
    if (fgetc(f) != EOF) die("--critic: more in it than our net has", path);
    fclose(f);
}
static void drawn_list(const char *path)
{
    FILE *f = fopen(path, "r");
    char l[1300], d[1024], s[64];
    if (!f) die("no list of drawn boxes", path);
    while (fgets(l, sizeof l, f)) {
        const int k = sscanf(l, "%1023s %63s", d, s);
        if (k < 1 || d[0] == '#') continue;
        if (k < 2 && !nm_cut(d, s)) die("no style in the box's name, and none given", d);
        dvol v = drawn_load(d);
        for (int i = 0; i < ST.nk; i++) if (!strcmp(ST.k[i].nm, s)) v.s = ST.k[i].s, v.c = ST.k[i].c;
        if (v.s < 0) { printf("the painter knows no style %s: %s left out\n", s, d); continue; }
        for (int e = 0; e < 3; e++) if (v.n[e] < TR.P) die("a drawn box smaller than a patch", d);
        TD.v = realloc(TD.v, (size_t)(TD.n + 1) * sizeof *TD.v), TD.v[TD.n++] = v;
    }
    fclose(f);
    if (!TD.n) die("no drawn box in a style that the painter knows", path);
}
static void leave_out(const char *path)   /* styles of the judge: neither side shows them */
{
    FILE *f = fopen(path, "r");
    char s[64]; int n = 0, nb = TD.n;
    if (!f) die("no file", path);
    while (fscanf(f, "%63s", s) == 1) {
        int k = 0;
        while (k < ST.nk && strcmp(ST.k[k].nm, s)) k++;
        if (k == ST.nk) die("--leave: the painter knows no such style", s);
        for (int i = 0; i < DV.n; i++) if (DV.v[i].s == ST.k[k].s) DV.v[i].wt = 0;   /* by scroll: its other scans show the same papyrus */
        for (int i = 0; i < TD.n;) if (TD.v[i].s == ST.k[k].s) TD.v[i] = TD.v[--TD.n]; else i++;
        n++;
    }
    fclose(f), DV.tot = 0;
    for (int i = 0; i < DV.n; i++) DV.tot += DV.v[i].wt;
    if (DV.tot <= 0 || !TD.n) die("--leave leaves nothing", path);
    printf("left to the judge: %d styles; %d of %d drawn boxes stay\n", n, TD.n, nb);
}
static double norm_of(int n, const float *g) { double s = 0; for (int i = 0; i < n; i++) s += (double)g[i] * g[i]; return sqrt(s); }
static int cmd_tune(void)
{
    const char *out = opt("--out", nullptr), *list = opt("--list", nullptr), *nf = opt("--net", nullptr), *dl = opt("--drawn", nullptr);
    if (!out || !list || !nf || !dl) die("tune needs --net, --drawn, --list, --data and --out", nullptr);
    mkdir(out, 0755);
    TR.B = (int)optd("--batch", 2), TR.P = (int)optd("--patch", 96), TR.seed = (uint64_t)optd("--seed", 1), TR.codec = (int)optd("--codec", 16);
    if (TR.codec > 1) for (int i = 0; i < 1 << 14; i++) CF[i] = i % TR.codec == 0 || i % TR.codec == TR.codec - 1;
    if (TR.P % 16 || TR.P < 2 * CH + 1 + CJ) die("--patch: a multiple of 16, 64 or more", nullptr);
    const int64_t steps = (int64_t)optd("--steps", 6000), every = (int64_t)optd("--save", 500), alone = (int64_t)optd("--alone", 200), B = TR.B, P = TR.P, C = ccells();
    const int K = (int)optd("--walk", 16), G = (int)fmin(K, optd("--through", 8)), say = (int)optd("--say", 50), gauge = (int)optd("--gauge", 100), extra = (int)optd("--extra", 2);
    const double lr = optd("--lr", 2e-5), clr = optd("--clr", 5e-4), push = optd("--push", .5), brake = optd("--brake", .02), stop = optd("--stop", 1e9) * 60, t0 = now();
    rpar R = {optd("--rs", 3), optd("--rk", 3), optd("--rn", .05)};
    const int noR = R.s <= 0;   /* --rs 0: no R, the turn alone, as in use; lock 1 has nothing to hold then */
    if (!noR && (R.s < .5 || R.s > 10)) die("--rs: .5 .. 10, or 0", nullptr);
    if (noR) R = (rpar){SNONE, 0, 0};
    if (K < 1 || K > 16) die("--walk: 1 .. 16", nullptr);
    qt_init(), net_load(nf);
    const int ord = (int)optd("--order", NP.T ? 2 : 1);
    TR.s0 = optd("--smin", 1.2), TR.s1 = optd("--smax", NP.T ? 10 : 3), TR.noR = NP.T ? .125 : 0, TR.noT = .25;   /* the anchor: as the painter was trained */
    const typeof(ST) keep = ST;   /* the net's own styles and their greys: the boxes at hand may be fewer */
    if (noR && !NP.T) die("this painter knows no turn: it needs R", nullptr);
    list_load(list, opt("--data", "."));
    for (int i = 0; i < DV.n; i++) if (DV.v[i].s >= keep.ns || DV.v[i].c >= keep.nc) die("a real box of a scroll or scanner that the painter does not know", ST.s[DV.v[i].s].nm);   /* (new names come after the net's) */
    for (int i = 0; i < DV.n; i++) for (int k = 0; k < keep.nk; k++) if (keep.k[k].s == DV.v[i].s && keep.k[k].c == DV.v[i].c) DV.v[i].air = keep.k[k].air, DV.v[i].pap = keep.k[k].pap;
    ST = keep;
    drawn_list(dl);
    if (opt("--leave", nullptr)) leave_out(opt("--leave", nullptr));
    MATCH = (int)optd("--match", 64), MATCH = MATCH < 1 ? 1 : MATCH;
    for (int i = 0; i < TD.n;) {   /* looks without a real box teach nothing */
        int k = 0;
        for (int j = 0; j < DV.n; j++) k += DV.v[j].s == TD.v[i].s && DV.v[j].c == TD.v[i].c && DV.v[j].wt > 0;
        if (k) i++; else printf("no real box in the look of a drawn one (%s): left out\n", ST.s[TD.v[i].s].nm), TD.v[i] = TD.v[--TD.n];
    }
    if (!TD.n) die("no drawn box has the look of a real one", nullptr);
    RS = xm((size_t)DV.n * sizeof *RS), pfor(DV.n, share_box, nullptr);
    nt_step_begin(), (void)critic_net(nt_full(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, 0)), nt_step_end();
    if (opt("--critic", nullptr)) critic_load(opt("--critic", nullptr));
    nt_opt o, oc;
    nt_opt_init(&o, NT_ADAMW, NP.n, NP.p), nt_opt_init(&oc, NT_ADAMW, CN.n, CN.p);
    o.beta1 = .5, o.beta2 = .99, o.wd = 0, oc.beta1 = .5, oc.beta2 = .99, oc.wd = 1e-3;
    nt *ema = xm(sizeof(nt) * 512), *g = xm(sizeof(nt) * 512), *gc = xm(sizeof(nt) * 128);
    for (int i = 0; i < NP.n; i++) {
        char nm[40]; int64_t s[8];
        for (int d = 0; d < nt_rank(NP.p[i]); d++) s[d] = nt_dim(NP.p[i], d);
        snprintf(nm, sizeof nm, "ema.%s", NP.nm[i]), ema[i] = nt_state(nm, nt_rank(NP.p[i]), s);
        float *b = xm((size_t)nt_numel(NP.p[i]) * 4);
        nt_param_get(NP.p[i], b), nt_param_set(ema[i], b), free(b);
    }
    float held[2] = {1e-3f, 0};   /* the critic's weight, kept with the nets */
    nt hold = nt_state("tune.held", 1, (int64_t[]){2});
    nt_param_set(hold, held);
    char st[1200], of[1200], lg[1200], pk[1200];
    snprintf(st, sizeof st, "%s/state.nwc", out), snprintf(of, sizeof of, "%s/painter.net", out), snprintf(lg, sizeof lg, "%s/loss.tsv", out), snprintf(pk, sizeof pk, "%s/peek.f32", out);
    struct stat sb;
    int64_t at = 0;
    if (!stat(st, &sb)) { if (nt_load_opt(st, &o)) die("cannot read", st); at = o.t, oc.t = o.t * (1 + extra), nt_param_get(hold, held); printf("going on from step %lld\n", (long long)at); }
    FILE *L = fopen(lg, at ? "a" : "w");
    if (!L) die("cannot write", lg);
    if (!at) fprintf(L, "step\tcritic\tauc\tpull\tlock1\tlock2\tlock3\tanchor\tweight\tgrad\tms\twaited\tstore\n");
    printf("painter %.1f M parameters, critic %d tensors; %d real boxes, %d drawn; patches %d real and %d ours of %lld^3; R %.2f %.2f %.3f; %d steps from noise of order %d, the gradient through the last %d\n", (double)NP.count / 1e6, CN.n, DV.n, TD.n, TR.B, TR.B, (long long)P, R.s, R.k, R.n, K, ord, G);
    tbatch b[2] = {tbatch_new(R), tbatch_new(R)};
    const int64_t C3 = C * C * C, PP = P * P * P, s5[5] = {B, 1, P, P, P}, s3[5] = {B, 3, P, P, P}, n5[5] = {2 * B, 1, P, P, P}, w5[5] = {2 * B, 1, C, C, C}, s1[5] = {B, 1, 1, 1, 1};
    float *four = xm((size_t)B * FOUR * 4), *cs = xm((size_t)B * 4), *sn = xm((size_t)B * 4), *w = xm((size_t)(2 * B * C3) * 4), *ans = xm((size_t)(2 * B * C3) * 4), *we = xm((size_t)(2 * B * C3) * 4), *peek = xm((size_t)(B * PP) * 4), *pics = xm((size_t)(B * PP) * 4);
    sbatch eb = {0};
    double he[2][TBIN] = {0};
    if (extra) store_new((int)optd("--store", 128) < (int)B ? (int)B : (int)optd("--store", 128)), eb = (sbatch){.y = nt_host_alloc((size_t)(2 * B * PP) * 4), .n = nt_host_alloc((size_t)(2 * B * PP) * 4), .g = xm((size_t)B * 48), .ok = xm((size_t)(2 * B * C3) * 4), .sh = xm((size_t)(2 * B * C3) * 4)};
    double share[6] = {0}, firm[2] = {0}, off = 0; int64_t nfirm = 0;   /* firm: the share of the critic's weight that lies on solid places, ours and real */
    tsw *sw = xm((size_t)say * (size_t)(2 * B * C3) * sizeof *sw);
    size_t nsw = 0;
    double h[2][TBIN] = {0}, sum[8] = {0}, tl = now(), wait = 0, ang[17];
    int cnt = 0;
    int64_t none = 0;   /* steps in which the critic had nothing to compare */
    sched(K, ang);
    b[at & 1].step = b[at & 1].r.step = at, tfill(&b[at & 1]);
    for (; at < steps; at++) {
        tbatch *q = &b[at & 1], *nx = &b[(at + 1) & 1];
        pthread_t th;
        nx->step = nx->r.step = at + 1, pthread_create(&th, nullptr, tfill, nx);
        weigh(q->ok, q->sh, h, w);
        const int measure = at >= alone && (at - alone) % gauge == 0, last = at + 1 == steps || now() - t0 > stop;
        const float lam = at < alone ? 0 : held[0];
        o.lr = at < alone ? 0 : lr * fmin(1, (double)(at - alone + 1) / 200), oc.lr = clr * fmin(1, (double)(at + 1) / 100);
        for (int64_t i = 0; i < B; i++) {
            rng r = {mix(TR.seed * 77 + (uint64_t)at * 131 + 5)};
            double u = ru(&r) + (double)i / (double)B;
            u -= floor(u), fourier(u * PI / 2, four + i * FOUR), cs[i] = (float)cos(u * PI / 2), sn[i] = (float)sin(u * PI / 2);
        }
        float lc = 0, lg1 = 0, k1 = 0, k2 = 0, k3 = 0, la = 0, gn = 0;
        nt_step_begin();
        /* the walk from noise to a picture */
        nt x = nt_input_ref(NT_F32, 5, s5, q->z), c = nt_input_ref(NT_F32, 5, s5, q->c), tn = nt_input_ref(NT_F32, 5, s3, q->tn);
        nt rp = nt_input(NT_F32, 2, (int64_t[]){B, NRP}, q->rp), ss = nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, q->ss), sc = nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, q->sc);
        nt seen = x;
        for (int k = 0; k < K; k++) {
            float *fr = xm((size_t)B * FOUR * 4);
            for (int64_t j = 0; j < B; j++) fourier(ang[k], fr + j * FOUR);
            if (k && k == K - G) x = nt_detach(x), seen = nt_detach(seen);
            nt v = net(x, c, tn, nt_input(NT_F32, 2, (int64_t[]){B, FOUR}, fr), rp, ss, sc);
            free(fr);
            /* the very step of paint_box: the picture as seen now, and at second order how it changed since the last step */
            const double p = ang[k], q1 = ang[k + 1], dl = k && k + 1 < K ? log(tan(p) / tan(q1)) : 0, r2 = ord > 1 && dl > 0 && k > 1 ? dl / (2 * log(tan(ang[k - 1]) / tan(p))) : 0, H = r2 * (cos(q1) - sin(q1) * cos(p) / sin(p));
            nt pic = nt_sub(nt_muls(x, cos(p)), nt_muls(v, sin(p)));
            x = nt_sub(nt_muls(x, cos(p - q1)), nt_muls(v, sin(p - q1)));
            if (H != 0) x = nt_add(x, nt_muls(nt_sub(pic, seen), H));
            seen = pic;
        }
        nt ap = nt_adds(nt_muls(x, .45), .7), rx = nt_input_ref(NT_F32, 5, s5, q->r.x), ar = nt_adds(nt_muls(rx, .45), .7);
        /* the critic on both */
        nt n = nt_input_ref(NT_F32, 5, n5, q->n), y = guards(nt_concat(2, (nt[]){ap, ar}, 0), nt_input(NT_F32, 2, (int64_t[]){2 * B, 6}, q->g), n), D = critic_net(y), W = nt_input(NT_F32, 5, w5, w), crit, lossc = critic_loss(nt_detach(y), n, W, brake, &crit);
        nt pull = nt_sum_all(nt_mul(part(W, 0, B), softplus(part(D, 0, B))));
        /* the locks */
        nt ad = nt_input_ref(NT_F32, 5, s5, q->ad), l1 = noR ? nt_const(0) : nt_mean_all(lock_r(ap, nt_input_ref(NT_F32, 5, s5, q->c0), &R)), l2 = nt_mean_all(lock_turn(ap, ad, tn)), l3 = nt_mean_all(lock_gap(ap, nt_input_ref(NT_F32, 5, s5, q->gap)));
        /* the anchor: the ordinary training on the real patches */
        nt e = nt_input_ref(NT_F32, 5, s5, q->r.e), a = nt_input(NT_F32, 5, s1, cs), s = nt_input(NT_F32, 5, s1, sn), rw = nt_input_ref(NT_F32, 5, s5, q->r.w);
        nt v = net(nt_add(nt_mul(a, rx), nt_mul(s, e)), nt_input_ref(NT_F32, 5, s5, q->r.c), nt_input_ref(NT_F32, 5, s3, q->r.t), nt_input(NT_F32, 2, (int64_t[]){B, FOUR}, four), nt_input(NT_F32, 2, (int64_t[]){B, NRP}, q->r.rp),
                    nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, q->r.ss), nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, q->r.sc));
        nt anc = nt_mean_all(nt_div(nt_sum(nt_mul(nt_square(nt_sub(v, nt_sub(nt_mul(a, e), nt_mul(s, rx)))), rw), 30, 0), nt_adds(nt_sum(rw, 30, 0), 1)));
        nt rest = nt_add(anc, nt_add(nt_muls(l1, LOCKW[0]), nt_add(nt_muls(l2, LOCKW[1]), nt_muls(l3, LOCKW[2])))), loss = nt_add(rest, nt_mul(pull, nt_input(NT_F32, 0, nullptr, &lam)));
        nt_grad(loss, NP.n, NP.p, g);
        nt gg = nt_const(0);
        for (int i = 0; i < NP.n; i++) gg = nt_add(gg, nt_sum_all(nt_square(g[i])));
        gg = nt_sqrt(gg);
        nt sg = nt_min(nt_const(1), nt_recip(nt_adds(gg, 1e-6)));
        for (int i = 0; i < NP.n; i++) g[i] = nt_mul(g[i], sg);
        nt_opt_step(&o, g), (void)critic_step(lossc, &oc, gc);
        const float dec = at < alone ? 1 : (float)fmin(.999, (1 + (double)(at - alone)) / (10 + (double)(at - alone)));
        nt dc = nt_input(NT_F32, 0, nullptr, &dec);
        for (int i = 0; i < NP.n; i++) nt_assign(ema[i], nt_add(ema[i], nt_mul(nt_sub(NP.p[i], ema[i]), nt_sub(nt_const(1), dc))));
        nt lp = NP.p[NP.n - 2], m1, m2;   /* the last layer's weights */
        const int nl = (int)nt_numel(lp);
        float *g1 = xm((size_t)nl * 8), *g2 = g1 + nl;
        if (measure) nt_grad(pull, 1, &lp, &m1), nt_grad(rest, 1, &lp, &m2), nt_out(m1, g1), nt_out(m2, g2);
        if (measure || extra) nt_out(ap, pics);
        nt_out(crit, &lc), nt_out(pull, &lg1), nt_out(l1, &k1), nt_out(l2, &k2), nt_out(l3, &k3), nt_out(anc, &la), nt_out(gg, &gn), nt_out(D, ans);
        nt_step_end();
        if (measure) {
            const double want = push * norm_of(nl, g2) / (norm_of(nl, g1) + 1e-12), f = held[1] < 3 ? .7 : .3;   /* in its logarithm, slowly: one batch says little */
            held[0] = (float)exp((1 - f) * log(held[0]) + f * log(want < 1e-5 ? 1e-5 : want > 30 ? 30 : want)), held[1]++, nt_param_set(hold, held);
            FILE *f1 = fopen(pk, "wb");   /* ours, painted, real, relative grey: for the eye */
            if (f1) { fwrite(q->ad, 4, (size_t)(B * PP), f1), fwrite(pics, 4, (size_t)(B * PP), f1); for (int64_t j = 0; j < B * PP; j++) peek[j] = a_of(q->r.x[j]); fwrite(peek, 4, (size_t)(B * PP), f1), fclose(f1); }
        }
        if (measure) {
            double u[6] = {0};
            uint8_t *zero = calloc((size_t)PP, 1);
            if (!zero) die("no memory", nullptr);
            for (int64_t i = 0; i < B; i++) dug(pics + i * PP, q->ad + i * PP, zero, u);
            free(zero);
            for (int k = 0; k < 6; k++) share[k] += u[k];
        }
        free(g1);
        /* the critic's own steps, on the store */
        if (extra) pfor(B, store_put, &(sjob){q, pics}), SO.put += B, SO.n = SO.put < SO.cap ? (int)SO.put : SO.cap;
        for (int k = 0; k < extra; k++) {
            float l1 = 0;
            eb.white = q->n, eb.seed = mix(TR.seed * 131 + (uint64_t)at * 64 + (uint64_t)k), pfor(B, store_get, &eb), weigh(eb.ok, eb.sh, he, we);
            nt_step_begin();
            nt nn = nt_input_ref(NT_F32, 5, n5, eb.n), yy = guards(nt_input_ref(NT_F32, 5, n5, eb.y), nt_input(NT_F32, 2, (int64_t[]){2 * B, 6}, eb.g), nn), ce, le = critic_loss(yy, nn, nt_input(NT_F32, 5, w5, we), brake, &ce);
            (void)critic_step(le, &oc, gc), nt_out(ce, &l1), nt_step_end();
            sum[7] += l1 / (double)extra;
        }
        const double tw = now();
        pthread_join(th, nullptr), wait += now() - tw;
        if (!(lc < 1e6f) || !(la < 1e6f) || !(gn < 1e30f)) die("the loss blew up", nullptr);
        for (int64_t j = 0; j < 2 * B * C3; j++) if (w[j] > 0) sw[nsw++] = (tsw){ans[j], w[j], j < B * C3};
        double both[2] = {0};
        for (int64_t j = 0; j < 2 * B * C3; j++) { both[j / (B * C3)] += w[j]; if (q->sh[j] >= .95f) firm[j / (B * C3)] += w[j]; }
        nfirm++;
        for (int64_t i = 0; i < B; i++) off += q->off[i] / (double)B;
        none = both[0] > 0 && both[1] > 0 ? 0 : none + 1;
        if (none == 200) die("for 200 steps the critic had no places of both kinds to compare: masked ground, or shares of papyrus that never meet", nullptr);
        const float v1[8] = {lc, lg1, k1, k2, k3, la, gn, 0};
        for (int k = 0; k < 7; k++) sum[k] += v1[k];
        cnt++;
        if (cnt == say || last) {
            const double ms = (now() - tl) * 1e3 / cnt;
            char m[320];
            for (int k = 0; k < 8; k++) sum[k] /= cnt;
            snprintf(m, sizeof m, "%lld\t%.4f\t%.3f\t%.4f\t%.3f\t%.4f\t%.5f\t%.4f\t%.2e\t%.2f\t%.0f\t%.0f\t%.4f", (long long)at + 1, sum[0], tauc(sw, nsw), sum[1], sum[2], sum[3], sum[4], sum[5], (double)(at < alone ? 0 : held[0]), sum[6], ms, wait * 1e3 / cnt, sum[7]);
            printf("%s\n", m), fprintf(L, "%s\n", m), fflush(L), fflush(stdout);
            memset(sum, 0, sizeof sum), nsw = 0, cnt = 0, tl = now(), wait = 0;
        }
        if (share[4] > 0 && ((at + 1) % (5 * gauge) == 0 || last)) {
            char m[400];
            snprintf(m, sizeof m, "# step %lld: papyrus in ours, painted %.3f, drawn %.3f; where the drawing is solid %.3f, %.3f; solid places have %.2f of the critic's weight in ours, %.2f in real ones; a real patch differs by %.3f from ours beside it", (long long)at + 1, share[0] / share[4], share[1] / share[4], share[2] / (share[5] + 1e-9), share[3] / (share[5] + 1e-9), firm[0] / (double)nfirm, firm[1] / (double)nfirm, off / (double)nfirm);
            firm[0] = firm[1] = off = 0, nfirm = 0;
            printf("%s\n", m), fprintf(L, "%s\n", m), fflush(L), fflush(stdout), memset(share, 0, sizeof share);
        }
        if ((at + 1) % every == 0 || last) { if (nt_save_opt(st, &o)) die("cannot write", st); net_save(of, ema, at + 1), tl = now(); }
        if (last) break;
    }
    const nt_mem_info mi = nt_mem_last();
    printf("a step's device memory: %.2f GB in buffers, %.2f GB in parameters; %d recomputed, %d offloaded\n", (double)mi.arena / 1e9, (double)mi.params / 1e9, mi.recompute, mi.offload);
    fclose(L);
    return 0;
}
/* what the locks say of a changed copy of a drawn box: the worst patch, and the mean over patches laid half a patch apart */
static int cmd_locks(const char *dir, const char *other)
{
    TR.P = (int)optd("--patch", 64), TR.B = 1;
    const rpar R = {optd("--rs", 3), optd("--rk", 3), 0};
    const dvol v = drawn_load(dir);
    dvol u = v;
    const int P = TR.P, M = reach(R.s), Q = P + 2 * M;
    const int64_t PP = (int64_t)P * P * P, QQ = (int64_t)Q * Q * Q, nq[3] = {Q, Q, Q}, s5[5] = {1, 1, P, P, P}, s3[5] = {1, 3, P, P, P};
    char p[1200];
    snprintf(p, sizeof p, "%s/ct.u8", other), u.u = mapped(p, (size_t)(v.n[0] * v.n[1] * v.n[2]));
    float *a = xm((size_t)QQ * 4), *t = xm((size_t)QQ * 4), *g = xm((size_t)QQ * 4), *ad = xm((size_t)PP * 4), *ap = xm((size_t)PP * 4), *c0 = xm((size_t)PP * 4), *tn = xm((size_t)PP * 12), *gap = xm((size_t)PP * 4);
    uint8_t *bad = xm((size_t)PP);
    double top[3] = {0}, mean[3] = {0}, u6[6] = {0}; int n = 0;
    int64_t m[3];
    for (int d = 0; d < 3; d++) { m[d] = (v.n[d] - P) / (P / 2) + 1; if (v.n[d] < P) die("a box smaller than a patch", dir); }
    for (int64_t i = 0; i < m[0] * m[1] * m[2]; i++) {
        const int64_t o[3] = {i / m[2] / m[1] * (P / 2), i / m[2] % m[1] * (P / 2), i % m[2] * (P / 2)};
        const int f[4] = {0};
#define MID(to) for (int z = 0; z < P; z++) for (int y = 0; y < P; y++) memcpy(to + ((int64_t)z * P + y) * P, a + ((int64_t)(z + M) * Q + y + M) * Q + M, (size_t)P * 4)
        drawn_cut(&u, o, f, M, a, tn, nullptr);
        MID(ap);
        drawn_cut(&v, o, f, M, a, tn, bad);
        MID(ad);
        memcpy(g, a, (size_t)QQ * 4), coarse(&a, &t, nq, &R, 0);
        MID(c0);
#undef MID
        gaps(&g, &t, M, bad, gap);
        float k[3];
        nt_step_begin();
        nt x = nt_input(NT_F32, 5, s5, ap);
        nt_out(lock_r(x, nt_input(NT_F32, 5, s5, c0), &R), k), nt_out(lock_turn(x, nt_input(NT_F32, 5, s5, ad), nt_input(NT_F32, 5, s3, tn)), k + 1), nt_out(lock_gap(x, nt_input(NT_F32, 5, s5, gap)), k + 2);
        nt_step_end();
        for (int j = 0; j < 3; j++) { mean[j] += k[j]; if (k[j] > top[j]) top[j] = k[j]; }
        dug(ap, ad, bad, u6);
        n++;
    }
    if (u6[4] > 0) printf("papyrus in the places that count: %.3f, drawn %.3f; where the drawing is solid %.3f, %.3f\n", u6[0] / u6[4], u6[1] / u6[4], u6[2] / (u6[5] + 1e-9), u6[3] / (u6[5] + 1e-9));
    printf("%d patches; worst: lock1 %.4f lock2 %.4f lock3 %.5f; mean: lock1 %.4f lock2 %.4f lock3 %.5f\n", n, top[0], top[1], top[2], mean[0] / n, mean[1] / n, mean[2] / n);
    return 0;
}
