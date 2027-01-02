/* judge2d.h: judges of made ink (docs/text.md), and a reader of letters. Part of src/ink2d.c, whose sets and windows they use.

     ink2d judge train --set DIR --out DIR [--steps N --batch B --aug A]      a small classifier of windows into the hands of the set (pieces marked learn). A critic is the same with two hands, real and made
     ink2d judge score --set DIR --net FILE [--use judge|learn --n 64]        for every piece: how often a window is taken for each hand; with two hands also the area under the curve
     ink2d reader train --set DIR --out DIR [--steps N --rough 1 --ground SET --start FILE]  where letters stand and which: pieces with NAME.let. --rough: blur, fading, specks and streaks laid over clean strokes
     ink2d reader read IN.u8 NY NX OUT.let --net FILE                           class y0 x0 y1 x1 sure, and OUT.let.p with the 24 chances of each */
static nt judge_net(nt x, nt m, int64_t C)
{
    const int64_t W = NP.W; const int two[2] = {2, 2};
    NP.k = 0;
    nt h = conv(nt_pixel_unshuffle(nt_concat(2, (nt[]){x, m}, 1), two), W, 3, 1, 1);
    for (int k = 0; k < 4; k++) { if (k) h = conv(h, W << (k < 3 ? k : 2), 3, 2, 1); h = block(h, W << (k < 3 ? k : 2), nullptr), h = block(h, W << (k < 3 ? k : 2), nullptr); }
    h = norm(h);
    return lin(nt_mean(h, 12, 0), C, 1e-2);
}
/* clean strokes made rough, as a map might show them: a plain recipe of our own that no net has a part in. With real maps at hand (--ground SET: GD) the strokes are laid on a place of one where little is marked, with its grain and holes */
static typeof(DS) GD;
static int ground_at(rng *r, float *g, float *gm)
{
    const warp A = {{ru(r) < .5 ? 1 : -1, 0, 0, ru(r) < .5 ? 1 : -1}};
    for (int t = 0; t < 12; t++) {
        const piece *q = &GD.p[(int)(ru(r) * GD.n)];
        cut(q, P, P, P / 2 + ru(r) * (double)(q->h - P), P / 2 + ru(r) * (double)(q->w - P), &A, g, gm, nullptr, nullptr, nullptr, 2);
        int n = 0, k = 0;
        for (int i = 0; i < P * P; i++) n += gm[i] > 0, k += gm[i] > 0 && g[i] > x_of(.55f);
        if (n > P * P * 6 / 10 && k < n * (t < 8 ? .015 : .04)) return 1;
    }
    return 0;
}
static void roughen(float *x, float *m, rng *r)
{
    float a[P * P], n[P * P], f[P * P], h[P * P], g[P * P], gm[P * P];
    const int real = GD.n && ru(r) < .75 && ground_at(r, g, gm);
    const double s = .5 + 1.3 * ru(r), lev = .55 + .4 * ru(r), fade = .6 * ru(r), sn = 1.5 + 5 * ru(r), amp = .02 + .16 * ru(r) * ru(r) * 2, ground = .12 + .15 * ru(r), sh = 3 + 9 * ru(r), lose = ru(r) < .5 ? 1.3 - 2.2 * ru(r) * ru(r) : 9;
    for (int i = 0; i < P * P; i++) a[i] = p_of(x[i]), n[i] = (float)rn(r), f[i] = (float)rn(r), h[i] = (float)rn(r);
    ALONE = 1;
    blur(n, P, P, sn), blur(f, P, P, 24), blur(h, P, P, sh);
    for (int i = 0; lose < 5 && i < P * P; i++) { const float q = (float)(2 + 3 * (lose + h[i] * 2 * sqrt(PI) * sh)); a[i] *= q < 0 ? 0 : q > 1 ? 1 : q; }   /* parts of strokes are lost */
    blur(a, P, P, s);
    ALONE = 0;
    const float nk = (float)(amp * 2 * sqrt(PI) * sn), fk = (float)(fade * 2 * sqrt(PI) * 24);
    for (int i = 0; i < P * P; i++) {
        float e = 1 - fabsf(f[i] * fk), b = real ? p_of(g[i]) : (float)ground + n[i] * nk; e = e < .1f ? .1f : e;
        if (real) m[i] *= gm[i];
        const float v = b + ((float)lev - b) * a[i] * e;
        x[i] = m[i] > 0 ? x_of(v < 0 ? 0 : v > 1 ? 1 : v) : 0;
    }
    for (int q = real ? 0 : (int)(ru(r) * 14); q > 0; q--) {   /* specks, and streaks along the fibres */
        const double y = ru(r) * P, xx = ru(r) * P, ly = 1.2 + 1.5 * ru(r), lx = ru(r) < .5 ? ly : 6 + 30 * ru(r), v = .7 * ru(r), c = ru(r) < .5;
        const int ry = (int)(3 * (c > 0 ? ly : lx)) + 1, rx = (int)(3 * (c > 0 ? lx : ly)) + 1;
        for (int b = -ry; b <= ry; b++) for (int d = -rx; d <= rx; d++) { const int i = (int)y + b, j = (int)xx + d; if ((unsigned)i < P && (unsigned)j < P && m[i * P + j] > 0) { const double e = exp(-.5 * (b * b / (c > 0 ? ly * ly : lx * lx) + d * d / (c > 0 ? lx * lx : ly * ly))); const float w = x_of((float)(v * e)); if (w > x[i * P + j]) x[i * P + j] = w; } }
    }
}
enum { LT = P / 4 };
static void targets(const piece *p, double cy, double cx, const warp *A, int32_t *cls, float *reg, float *w)   /* cells of 4 pixels: 0 none, else letter + 1; reg [4]: the middle and the size of its box from here; w: 0 where a letter's edge leaves it open */
{
    float near[LT * LT];
    for (int i = 0; i < LT * LT; i++) cls[i] = 0, w[i] = 1, near[i] = 1e9f;
    memset(reg, 0, 4 * LT * LT * 4);
    const double det = A->a[0] * A->a[3] - A->a[1] * A->a[2], I[4] = {A->a[3] / det, -A->a[1] / det, -A->a[2] / det, A->a[0] / det};
    for (int k = 0; k < p->nl; k++) {
        const let *l = &p->l[k];
        const double my = (l->y0 + l->y1) / 2 - cy, mx = (l->x0 + l->x1) / 2 - cx, hy = (l->y1 - l->y0) / 2, hx = (l->x1 - l->x0) / 2;
        if (fabs(my) > P || fabs(mx) > P) continue;
        const double oy = I[0] * my + I[1] * mx + P / 2., ox = I[2] * my + I[3] * mx + P / 2., ry = fabs(I[0]) * hy + 2, rx = fabs(I[3]) * hx + 2;
        for (int y = (int)((oy - ry) / 4) - 1; y <= (int)((oy + ry) / 4) + 1; y++) for (int x = (int)((ox - rx) / 4) - 1; x <= (int)((ox + rx) / 4) + 1; x++) {
            if ((unsigned)y >= LT || (unsigned)x >= LT) continue;
            const double a = (4 * y + 2 - oy) / ry, b = (4 * x + 2 - ox) / (rx < 8 ? 8 : rx), e = a * a + b * b; const int i = y * LT + x;
            if (e > 1 || e > near[i]) continue;
            near[i] = (float)e;
            if (e < .36) { cls[i] = l->c + 1, w[i] = l->sure >= TR.sure, reg[i] = (float)(oy - 4 * y - 2) / 16, reg[LT * LT + i] = (float)(ox - 4 * x - 2) / 16, reg[2 * LT * LT + i] = (float)log(ry / 24), reg[3 * LT * LT + i] = (float)log(rx / 24); }
            else cls[i] = 0, w[i] = 0;
        }
    }
}
typedef struct { float *x, *m, *w, *reg; int32_t *cls; int64_t step; int rough; } rbatch;
static void rsample(void *c, int64_t i)
{
    rbatch *b = c;
    rng r = {mix(TR.seed ^ mix((uint64_t)b->step * 1000003u + (uint64_t)i + 17))};
    const int hand = pick_hand(&r);
    int pi; double y, x;
    pick_win(&r, hand, -1, &pi, &y, &x);
    const warp A = warp_of(&r, TR.aug);
    float *X = b->x + i * P * P, *M = b->m + i * P * P;
    cut(&DS.p[pi], P, P, y, x, &A, X, M, nullptr, nullptr, nullptr, 2);
    if (b->rough && ru(&r) > .1) roughen(X, M, &r);
    if (b->cls) targets(&DS.p[pi], y, x, &A, b->cls + i * LT * LT, b->reg + i * 4 * LT * LT, b->w + i * LT * LT);
    else b->w[i] = (float)hand;
}
static void *rfill(void *a) { pfor(TR.B, rsample, a); return nullptr; }
/* the reader: [B][25 + 4][LT][LT] */
static nt reader_net(nt x, nt m)
{
    const int64_t W = NP.W, w[4] = {W, 2 * W, 3 * W, 4 * W}; const int two[2] = {2, 2};
    nt sk[4], h = (NP.k = 0, conv(nt_pixel_unshuffle(nt_concat(2, (nt[]){x, m}, 1), two), W, 3, 1, 1));
    for (int k = 0; k < 4; k++) { if (k) h = conv(h, w[k], 3, 2, 1); h = block(block(h, w[k], nullptr), w[k], nullptr); if (k == 3) h = attend(h, nullptr); sk[k] = h; }
    for (int k = 2; k >= 1; k--) h = conv(nt_upsample_nearest(h, two), w[k], 3, 1, 1), h = block(block(nt_concat(2, (nt[]){h, sk[k]}, 1), w[k], nullptr), w[k], nullptr);
    return conv(nt_silu(norm(h)), 29, 3, 1, .1);
}
static void judge_build(int C)   /* C 0: the reader */
{
    const int64_t a[4] = {1, 1, P, P};
    nt_step_begin();
    nt x = nt_full(NT_F32, 4, a, 0);
    (void)(C ? judge_net(x, x, C) : reader_net(x, x));
    nt_step_end();
}
static int judge_train(int reader)
{
    const char *out = opt("--out", nullptr), *set = opt("--set", nullptr), *from = opt("--start", nullptr);
    if (!out || !set) die("train needs --set and --out", nullptr);
    mkdir(out, 0755), qt_init();
    if (reader && opt("--ground", nullptr)) set_load(opt("--ground", nullptr), 0), GD = DS, memset(&DS, 0, sizeof DS);
    set_load(set, 0);
    TR.B = (int)optd("--batch", 32), TR.seed = (uint64_t)optd("--seed", 1), TR.aug = optd("--aug", reader ? 1 : .3), TR.sure = optd("--sure", .5);
    if (!reader) { DS.tot = 0; for (int i = 0; i < DS.nh; i++) DS.hw[i] = 1, DS.tot++; }   /* every hand alike */
    NP.W = (int)optd("--width", reader ? 48 : 32);
    const int C = reader ? 0 : DS.nh;
    if (from) { FILE *f = net_head(from, reader ? "reader2d" : "judge2d"); judge_build(C), params_read(f, from); } else judge_build(C);
    const int64_t steps = (int64_t)optd("--steps", 3000), B = TR.B, s4[4] = {B, 1, P, P}, LL = LT * LT;
    printf("%d pieces, %d hands, %.1f M parameters\n", DS.n, DS.nh, (double)NP.count / 1e6);
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, NP.n, NP.p), o.beta2 = .99, o.wd = reader ? 1e-3 : 1e-2, ema_new();
    for (int i = 0; from && i < NP.n; i++) { const size_t n = (size_t)nt_numel(NP.p[i]); float *q = xm(n * 4); nt_param_get(NP.p[i], q), nt_param_set(EMA[i], q), free(q); }
    rbatch b[2];
    for (int i = 0; i < 2; i++) b[i] = (rbatch){nt_host_alloc((size_t)(B * P * P) * 4), nt_host_alloc((size_t)(B * P * P) * 4), nt_host_alloc((size_t)(B * LL) * 4), reader ? nt_host_alloc((size_t)(B * LL) * 16) : nullptr, reader ? nt_host_alloc((size_t)(B * LL) * 4) : nullptr, 0, optd("--rough", 0) != 0};
    double s1 = 0, s2 = 0, s3 = 0, tl = now(); const int say = (int)optd("--say", 200);
    b[0].step = 0, rfill(&b[0]);
    char nf[1200], names[MAXH * 40] = "";
    snprintf(nf, sizeof nf, "%s/%s.net", out, reader ? "reader2d" : "judge2d");
    for (int i = 0; i < DS.nh && !reader; i++) snprintf(names + strlen(names), 40, "hand %s\n", DS.hand[i]);
    for (int64_t at = 0; at < steps; at++) {
        rbatch *q = &b[at & 1], *nx = &b[(at + 1) & 1];
        pthread_t th;
        nx->step = at + 1, pthread_create(&th, nullptr, rfill, nx);
        o.lr = optd("--lr", 5e-4) * rate(at, steps, 300);
        float l = 0, l2 = 0, l3 = 0, dec; int32_t own[256];
        nt_step_begin();
        nt x = nt_input_ref(NT_F32, 4, s4, q->x), m = nt_input_ref(NT_F32, 4, s4, q->m), loss, a, c;
        if (reader) {
            nt y = reader_net(x, m), lg = nt_permute(nt_slice(y, (int64_t[]){0, 0, 0, 0}, (int64_t[]){B, 25, LT, LT}), (int[]){0, 2, 3, 1}), t = nt_input_ref(NT_I32, 3, (int64_t[]){B, LT, LT}, q->cls), w = nt_input_ref(NT_F32, 3, (int64_t[]){B, LT, LT}, q->w);
            nt on = nt_mul(w, nt_cast(nt_gt(t, nt_cast(nt_const(0), NT_I32)), NT_F32)), off = nt_sub(w, on), ce = nt_cross_entropy(lg, t), n = nt_adds(nt_sum_all(on), 1);
            a = nt_div(nt_sum_all(nt_mul(ce, on)), n), c = nt_div(nt_sum_all(nt_mul(ce, off)), nt_adds(nt_sum_all(off), 1));
            nt d = nt_sub(nt_slice(y, (int64_t[]){0, 25, 0, 0}, (int64_t[]){B, 29, LT, LT}), nt_input_ref(NT_F32, 4, (int64_t[]){B, 4, LT, LT}, q->reg));
            nt g = nt_div(nt_sum_all(nt_mul(nt_sub(nt_sqrt(nt_adds(nt_square(d), .01)), nt_const(.1)), nt_reshape(on, 4, (int64_t[]){B, 1, LT, LT}))), n);
            loss = nt_add(nt_add(a, nt_muls(c, 2)), nt_muls(g, .5));
            nt_out(g, &l3);
        } else {
            for (int64_t i = 0; i < B; i++) own[i] = (int32_t)q->w[i];
            nt y = judge_net(x, m, C), t = nt_input(NT_I32, 1, &B, own);
            loss = nt_mean_all(nt_cross_entropy(y, t)), a = loss, c = loss;
        }
        step_end(loss, &o, at, &dec);
        nt_out(a, &l), nt_out(c, &l2);
        nt_step_end();
        pthread_join(th, nullptr);
        if (!(l < 1e6f)) die("the loss blew up", nullptr);
        s1 += l, s2 += l2, s3 += l3;
        if ((at + 1) % say == 0) printf("%lld\t%.4f\t%.4f\t%.4f\t%.0f ms\n", (long long)at + 1, s1 / say, s2 / say, s3 / say, (now() - tl) * 1e3 / say), fflush(stdout), s1 = s2 = s3 = 0, tl = now();
        if (at + 1 == steps || (at + 1) % 5000 == 0) net_save(nf, reader ? "reader2d" : "judge2d", EMA, at + 1, names);
    }
    return 0;
}
static int cmpf(const void *a, const void *b) { const float *x = a, *y = b; return (x[0] > y[0]) - (x[0] < y[0]); }
static int judge_score(void)
{
    const char *nf = opt("--net", nullptr), *set = opt("--set", nullptr), *use = opt("--use", "judge");
    if (!nf || !set) die("score needs --net and --set", nullptr);
    static char cl[MAXH][32]; int C = 0; char l[512];
    FILE *f = net_head(nf, "judge2d");
    const long at = ftell(f);
    rewind(f);
    while (fgets(l, sizeof l, f) && l[0] != '\n') if (sscanf(l, "hand %31s", cl[C]) == 1) C++;
    fseek(f, at, SEEK_SET), judge_build(C), params_read(f, nf);
    set_load(set, !strcmp(use, "judge") ? 1 : !strcmp(use, "learn") ? 0 : 2);
    const int64_t B = 32, s4[4] = {B, 1, P, P}; const int n = (int)optd("--n", 64);
    float *x = nt_host_alloc((size_t)(B * P * P) * 4), *m = nt_host_alloc((size_t)(B * P * P) * 4), *y = xm((size_t)(B * C) * 4);
    float (*roc)[2] = xm((size_t)(DS.n * n) * sizeof *roc); int nr = 0;
    printf("piece\thand\twindows\town\tshare\tmost"); for (int c = 0; c < C; c++) printf("\t%s", cl[c]); printf("\n");
    for (int i = 0; i < DS.n; i++) {
        const piece *p = &DS.p[i];
        double sh[MAXH] = {0}, pr = 0; int own = -1;
        for (int c = 0; c < C; c++) if (!strcmp(cl[c], DS.hand[p->hand])) own = c;
        for (int k = 0; k < n; k += (int)B) {
            for (int64_t j = 0; j < B; j++) { rng r = {mix((uint64_t)(k + j) * 77 + 5)}; int pi; double cy, cx; pick_win(&r, p->hand, i, &pi, &cy, &cx); const warp I = {{1, 0, 0, 1}}; cut(p, P, P, cy, cx, &I, x + j * P * P, m + j * P * P, nullptr, nullptr, nullptr, 2); }
            nt_step_begin();
            nt_out(nt_softmax(judge_net(nt_input_ref(NT_F32, 4, s4, x), nt_input_ref(NT_F32, 4, s4, m), C), 1), y);
            nt_step_end();
            for (int64_t j = 0; j < B && k + j < n; j++) { int b = 0; for (int c = 1; c < C; c++) if (y[j * C + c] > y[j * C + b]) b = c; sh[b]++; if (own >= 0) pr += y[j * C + own]; if (C == 2) roc[nr][0] = y[j * C], roc[nr++][1] = (float)own; }
        }
        int b = 0; for (int c = 1; c < C; c++) if (sh[c] > sh[b]) b = c;
        printf("%s\t%s\t%d\t%.3f\t%.3f\t%s", p->nm, DS.hand[p->hand], n, pr / n, own >= 0 ? sh[own] / n : 0, cl[b]);
        for (int c = 0; c < C; c++) printf("\t%.3f", sh[c] / n);
        printf("\n");
    }
    if (C == 2) { qsort(roc, (size_t)nr, sizeof *roc, cmpf); double a = 0, n1 = 0, n0 = 0; for (int i = 0; i < nr; i++) { if (roc[i][1] == 0) a += n0, n1++; else n0++; } printf("area under the curve %.4f over %d windows\n", n1 * n0 > 0 ? a / (n1 * n0) : .5, nr); }
    return 0;
}
typedef struct { float y, x, ry, rx, conf; int c; } vote;
static int cmpv(const void *a, const void *b) { const vote *x = a, *y = b; return (x->conf < y->conf) - (x->conf > y->conf); }
static int reader_read(void)
{
    if (AC < 7) die("reader read IN.u8 NY NX OUT.let --net FILE", nullptr);
    const int64_t h = atoll(AV[4]), w = atoll(AV[5]), hh = h / 4, hw = w / 4, B = 16, halo = 48, S = P - 2 * halo, s4[4] = {B, 1, P, P};
    const char *nf = opt("--net", nullptr);
    uint8_t *u = slurp(AV[3], (size_t)(h * w));
    FILE *f = net_head(nf ? nf : "", "reader2d");
    judge_build(0), params_read(f, nf);
    float *x = nt_host_alloc((size_t)(B * P * P) * 4), *m = nt_host_alloc((size_t)(B * P * P) * 4), *y = nt_host_alloc((size_t)(B * 29 * LT * LT) * 4), *pr = calloc((size_t)(hh * hw) * 29, 4);
    int64_t (*o)[2] = xm((size_t)((h / S + 3) * (w / S + 3) + B) * sizeof *o), n = 0;
    if (!pr) die("no memory", nullptr);
    for (int64_t a = -halo; a + halo < h; a += S) for (int64_t c = -halo; c + halo < w; c += S) {   /* tiles that hold nothing are passed over */
        int any = 0;
        for (int64_t i = a < 0 ? 0 : a; i < a + P && i < h && !any; i += 7) for (int64_t j = c < 0 ? 0 : c; j < c + P && j < w; j += 7) if (u[i * w + j]) { any = 1; break; }
        if (any) o[n][0] = a, o[n++][1] = c;
    }
    for (int64_t i = 0; i < n; i += B) {
        for (int64_t t = 0; t < B; t++) for (int64_t a = 0; a < P; a++) for (int64_t c = 0; c < P; c++) { const int64_t q = i + t < n ? i + t : n - 1, yy = o[q][0] + a, xx = o[q][1] + c, k = (t * P + a) * P + c; const uint8_t v = yy >= 0 && xx >= 0 && yy < h && xx < w ? u[yy * w + xx] : 0; m[k] = v > 0, x[k] = v ? x_of((float)(v - 1) / 254) : 0; }
        nt_step_begin();
        nt z = reader_net(nt_input_ref(NT_F32, 4, s4, x), nt_input_ref(NT_F32, 4, s4, m));
        nt_out(nt_concat(2, (nt[]){nt_softmax(nt_slice(z, (int64_t[]){0, 0, 0, 0}, (int64_t[]){B, 25, LT, LT}), 1), nt_slice(z, (int64_t[]){0, 25, 0, 0}, (int64_t[]){B, 29, LT, LT})}, 1), y);
        nt_step_end();
        for (int64_t t = 0; t < B && i + t < n; t++) for (int64_t a = halo / 4; a < LT - halo / 4; a++) for (int64_t c = halo / 4; c < LT - halo / 4; c++) {
            const int64_t yy = o[i + t][0] / 4 + a, xx = o[i + t][1] / 4 + c;
            if (yy < 0 || xx < 0 || yy >= hh || xx >= hw) continue;
            for (int k = 0; k < 29; k++) pr[(yy * hw + xx) * 29 + k] = y[((t * 29 + k) * LT + a) * LT + c];
        }
    }
    vote *v = nullptr; int64_t nv = 0;
    for (int64_t i = 0; i < hh * hw; i++) {
        const float *q = pr + i * 29;
        if (!u[(i / hw * 4 + 2) * w + i % hw * 4 + 2] || q[0] > .6f) continue;
        if (!(nv & 65535)) v = realloc(v, (size_t)(nv + 65536) * sizeof *v);
        v[nv++] = (vote){(float)(i / hw * 4 + 2) + 16 * q[25], (float)(i % hw * 4 + 2) + 16 * q[26], 24 * expf(q[27]), 24 * expf(q[28]), 1 - q[0], (int)i};
    }
    if (nv) qsort(v, (size_t)nv, sizeof *v, cmpv);
    /* cells that point at one middle are one letter; the surest first, and each cell counts once */
    uint8_t *used = calloc((size_t)(hh * hw), 1);
    char p2[1200];
    snprintf(p2, sizeof p2, "%s.p", AV[6]);
    f = fopen(AV[6], "wb"); FILE *g = fopen(p2, "wb");
    int nl = 0;
    if (!f || !g || !used) die("cannot write", AV[6]);
    for (int64_t i = 0; i < nv; i++) {
        if (used[v[i].c]) continue;
        const vote a = v[i];
        double s[25] = {0}, n1 = 0, my = 0, mx = 0, ry = 0, rx = 0; const float Ry = a.ry < 8 ? 8 : a.ry, Rx = a.rx < 8 ? 8 : a.rx;
        for (int64_t yy = (int64_t)((a.y - Ry) / 4); yy <= (int64_t)((a.y + Ry) / 4); yy++) for (int64_t xx = (int64_t)((a.x - Rx) / 4); xx <= (int64_t)((a.x + Rx) / 4); xx++) {
            if (yy < 0 || xx < 0 || yy >= hh || xx >= hw || used[yy * hw + xx]) continue;
            const float *q = pr + (yy * hw + xx) * 29, cy = (float)(yy * 4 + 2) + 16 * q[25], cx = (float)(xx * 4 + 2) + 16 * q[26];
            const double e = pow((cy - a.y) / Ry, 2) + pow((cx - a.x) / Rx, 2), on = 1 - q[0];
            if (q[0] > .6f || e > .2) continue;
            used[yy * hw + xx] = 1, n1 += on, my += on * cy, mx += on * cx, ry += on * 24 * expf(q[27]), rx += on * 24 * expf(q[28]);
            for (int k = 1; k < 25; k++) s[k] += q[k];
        }
        const double want1 = PI * .36 * Ry * Rx / 16;   /* cells that a letter of this size should have */
        if (n1 < .3 * want1 || n1 < 2) continue;
        int b = 1; for (int k = 2; k < 25; k++) if (s[k] > s[b]) b = k;
        const double full = n1 / want1 > 1 ? 1 : n1 / want1;
        my /= n1, mx /= n1, ry = ry / n1 - 2, rx = rx / n1 - 2;
        fprintf(f, "%d %.1f %.1f %.1f %.1f %.3f\n", b - 1, my - ry, mx - rx, my + ry, mx + rx, s[b] / n1 * sqrt(full)), nl++;
        for (int k = 1; k < 25; k++) fprintf(g, "%.3f%c", s[k] / n1, k < 24 ? ' ' : '\n');
    }
    fclose(f), fclose(g);
    printf("%d letters\n", nl);
    return 0;
}
static int cmd_judge(void)
{
    const int reader = !strcmp(AV[1], "reader");
    if (!strcmp(AV[2], "train")) return judge_train(reader);
    if (!reader && !strcmp(AV[2], "score")) return judge_score();
    if (reader && !strcmp(AV[2], "read")) return reader_read();
    die("judge train|score, reader train|read", AV[2]);
}
