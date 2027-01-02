/* judgenet.h: the judge that is a net (docs/judge.md). Part of src/judge.c.

     judge train LIST --data DIR --out NET [--skip S1,S2,.. --steps 3000 --batch 8 --win 512 --lr 1e-3 --width 48 --seed 1 --n 99 --say 100]
                     LIST: SCROLL REAL MADE[,MADE..]: a window of REAL and the same window of one of the MADE banks, the same cut, mirrored and greyed alike, side by side in every batch. --skip: scrolls that are held back
     judge score NET LIST --data DIR [--only S1,S2,.. --n 99 --out FILE]      whole windows; by reach and together: the AUC within a scroll. MADE may be a planted fault (see `simple`), or REAL's own bank
                     several nets of several parts: NET1:S1,S2 NET2:S3,.. each asked on its own scrolls, with commas and a + between: score "a.net:PHerc0211,PHerc0826+b.net:PHerc0257" LIST
                     --cut 1: each window half real, half made, cut hard in the middle: are the patches told apart, over 1 mm from the cut?
     judge map NET LIST OUT --data DIR --w I [--only S]      for the first scroll of LIST: window I real and made, side by side, with the maps of every reach (OUT.raw: u8 RGB, its size is printed; tools: src/png8.h)

   Reaches: what an answer hangs on, in pixels of 9.362 um: 22, 58, 130, 274 round the place, and 722 along rows and along columns. */
enum { RE = 5 };
static const int ST_[RE] = {2, 4, 8, 16, 16}, RF_[RE] = {22, 58, 130, 274, 722};
static struct { nt p[200]; char nm[200][24]; int n, k, W; int64_t count; uint64_t seed; } NP;
static nt par(const char *what, int rank, const int64_t *sh, double std)
{
    if (NP.k < NP.n) return NP.p[NP.k++];
    if (NP.n == 200) die("too many parameters", nullptr);
    char *nm = NP.nm[NP.n];
    snprintf(nm, 24, "%s%d", what, NP.n);
    nt p = nt_param(nm, rank, sh);
    if (std > 0) nt_init_normal(p, std, mix(NP.seed * 1000003 + (uint64_t)NP.n));
    int64_t n = 1;
    for (int i = 0; i < rank; i++) n *= sh[i];
    NP.count += n, NP.k++;
    return NP.p[NP.n++] = p;
}
static nt conv2(nt x, int64_t co, int ky, int kx, int s, int own, double gain)   /* own: every channel by itself */
{
    const int64_t ci = own ? 1 : nt_dim(x, 1), sh[4] = {co, ci, ky, kx};
    nt w = par("w", 4, sh, gain / sqrt((double)(ci * ky * kx))), b = par("b", 1, &co, 0);
    return nt_add(nt_conv(x, w, (int[]){s, s}, (int[]){(ky - 1) / 2, (kx - 1) / 2}, nullptr, own ? (int)co : 1), nt_reshape(b, 4, (int64_t[]){1, co, 1, 1}));
}
static nt norm(nt x) { return nt_mul(x, nt_rsqrt(nt_adds(nt_mean(nt_square(x), 2, 1), 1e-4))); }   /* each place's channels to unit mean square: nothing is taken over the window */
static nt block(nt x)
{
    const int64_t c = nt_dim(x, 1);
    nt h = conv2(nt_silu(norm(x)), c, 3, 3, 1, 0, 1);
    return nt_add(x, conv2(nt_silu(norm(h)), c, 3, 3, 1, 0, .1));
}
static nt longer(nt x)   /* 15 cells along rows, and 15 along columns */
{
    const int64_t c = nt_dim(x, 1);
    nt h = norm(x);
    h = nt_concat(2, (nt[]){conv2(h, c, 1, 15, 1, 1, 1), conv2(h, c, 15, 1, 1, 1, 1)}, 1);
    return nt_add(x, conv2(nt_silu(norm(conv2(h, c, 1, 1, 1, 0, 1))), c, 1, 1, 1, 0, .1));
}
static void net(nt in, nt out[RE])   /* in [B][LD + 1][H][W]; out: [B][1][H / stride][W / stride], over 0: made */
{
    const int64_t W = NP.W, w[4] = {W, 2 * W, W * 8 / 3, 4 * W};
    NP.k = 0;
    nt h = conv2(nt_pixel_unshuffle(in, (int[]){2, 2}), w[0], 3, 3, 1, 0, 1);
    for (int i = 0; i < 4; i++) {
        if (i) h = conv2(nt_silu(norm(h)), w[i], 3, 3, 2, 0, 1);
        h = block(block(h)), out[i] = conv2(nt_silu(norm(h)), 1, 1, 1, 1, 0, 1e-2);
    }
    h = longer(longer(h)), out[4] = conv2(nt_silu(norm(h)), 1, 1, 1, 1, 0, 1e-2);
}
static void build_params(void)
{
    nt o[RE];
    nt_step_begin(), net(nt_full(NT_F32, 4, (int64_t[]){1, LD + 1, 64, 64}, 0), o), nt_step_end();
}
static void net_save(const char *path, const char *skip)
{
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    fprintf(f, "judge 1 THROWAWAY: learnt from made-up windows, teaches nothing that is kept\nwidth %d\nskip %s\n\n", NP.W, *skip ? skip : "-");
    for (int i = 0; i < NP.n; i++) { const size_t n = (size_t)nt_numel(NP.p[i]); float *b = xm(4 * n); nt_param_get(NP.p[i], b); if (fwrite(b, 4, n, f) != n) die("cannot write", path); free(b); }
    if (fclose(f)) die("cannot write", path);
}
static char SKIPPED[1024];
static void net_load(const char *path)
{
    FILE *f = fopen(path, "rb"); char l[1200]; int w = 0;
    if (!f || !fgets(l, sizeof l, f) || strncmp(l, "judge 1", 7)) die("not a judge's net", path);
    while (fgets(l, sizeof l, f) && *l != '\n') { sscanf(l, "width %d", &w); sscanf(l, "skip %1023s", SKIPPED); }
    if (NP.n && NP.W != w) die("nets of another width", path);
    NP.W = w; if (!NP.n) build_params();
    for (int i = 0; i < NP.n; i++) { const size_t n = (size_t)nt_numel(NP.p[i]); float *b = xm(4 * n); if (fread(b, 4, n, f) != n) die("short file", path); nt_param_set(NP.p[i], b), free(b); }
    fclose(f);
}
static int named(const char *list, const char *s) { const size_t n = strlen(s); for (const char *p = list; (p = strstr(p, s)); p += n) if ((p == list || p[-1] == ',') && (!p[n] || p[n] == ',')) return 1; return 0; }

/* ---- what it is shown ---- */
typedef struct { char nm[48], plant[64]; bank *real, *made[8]; int nm_; int64_t n; } set;
static struct { int ns; set s[MAXS]; } DS;
static void sets(const char *list, const char *skip, const char *only)
{
    FILE *f = fopen(list, "r"); char a[48], b[200], c[800]; const char *dir = opt("--data", "."); const int64_t cap = (int64_t)optd("--n", 99);
    if (!f) die("cannot open", list);
    while (fscanf(f, " %47s %199s %799s", a, b, c) == 3) {
        if (named(skip, a) || (*only && !named(only, a))) continue;
        set *s = &DS.s[DS.ns++]; *s = (set){};
        snprintf(s->nm, sizeof s->nm, "%s", a), s->real = bank_open(dir, b), s->n = s->real->n < cap ? s->real->n : cap;
        if (*c == '+') { snprintf(s->plant, sizeof s->plant, "%.63s", c); continue; }
        for (char *w = strtok(c, ","); w; w = strtok(nullptr, ",")) { if (s->nm_ == 8) die("too many made banks", a); same_chain(w); bank *m = s->made[s->nm_++] = bank_open(dir, w); if (m->H != s->real->H || m->W != s->real->W) die("windows of another size", w); if (m->n < s->n) s->n = m->n; }
    }
    fclose(f);
    if (!DS.ns) die("no scroll in", list);
}
typedef struct { uint8_t *x; float *g, *kn[RE]; } slot;
enum { SLOTS = 8, K = 4 };
static struct { pthread_mutex_t mu; pthread_cond_t cv; int stop, B, T; int64_t next, taken; int left[SLOTS]; slot s[SLOTS]; uint64_t seed; } FD;
static slot slot_new(int B, int H, int W)
{
    slot s = {nt_host_alloc((size_t)B * LD * (size_t)H * (size_t)W), xm(4 * 3 * (size_t)B)};
    for (int r = 0; r < RE; r++) s.kn[r] = nt_host_alloc(4 * (size_t)B * (size_t)(H / ST_[r]) * (size_t)(W / ST_[r]));
    return s;
}
/* a cut of a window into place i of a batch: layers, and for each reach which cells are known (nine tenths of the cell, eight layers about the face) */
static void cut(const uint8_t *v, int64_t S, int64_t y0, int64_t x0, int H, int W, int fy, int fx, slot o, int i)
{
    const int64_t A = (int64_t)H * W;
    uint8_t *x = o.x + i * LD * A, *k = xm((size_t)A);
    for (int64_t y = 0; y < H; y++) for (int64_t q = 0; q < W; q++) {
        const uint8_t *p = v + ((y0 + (fy ? H - 1 - y : y)) * S + x0 + (fx ? W - 1 - q : q)) * NL;
        for (int z = 0; z < LD; z++) x[z * A + y * W + q] = p[L0 + z];
        int a = 1; for (int z = 10; z < 18; z++) a &= p[z] > 0;
        k[y * W + q] = (uint8_t)a;
    }
    for (int r = 0; r < RE; r++) {
        const int s = ST_[r], h = H / s, w = W / s; float *m = o.kn[r] + (int64_t)i * h * w;
        for (int y = 0; y < h; y++) for (int q = 0; q < w; q++) { int c = 0; for (int a = 0; a < s; a++) for (int b = 0; b < s; b++) c += k[(int64_t)(y * s + a) * W + q * s + b]; m[y * w + q] = 10 * c >= 9 * s * s; }
    }
    free(k);
}
static void *feeder(void *v)
{
    (void)v;
    for (;;) {
        pthread_mutex_lock(&FD.mu);
        while (!FD.stop && FD.next / (FD.B / 2) * K + K > FD.taken + SLOTS) pthread_cond_wait(&FD.cv, &FD.mu);
        if (FD.stop) { pthread_mutex_unlock(&FD.mu); return nullptr; }
        const int64_t n = FD.next++;
        pthread_mutex_unlock(&FD.mu);
        rng r = {mix(FD.seed * 0x100000001b3u + (uint64_t)n)};
        const set *s = &DS.s[(int)(ru(&r) * DS.ns)];
        const int64_t w = (int64_t)(ru(&r) * (double)s->n);
        uint8_t *a = layers_of(s->real, w), *b;
        if (s->nm_) b = layers_of(s->made[(int)(ru(&r) * s->nm_)], w);
        else { b = xm((size_t)(s->real->H * s->real->W * NL)), memcpy(b, a, (size_t)(s->real->H * s->real->W * NL)); uint8_t *m = maps_of(s->real, (w + 7) % s->real->n); plant(b, m, s->real->H, s->real->W, s->plant, (uint64_t)n), free(m), recode(b, s->real->H, s->real->W), recode(a, s->real->H, s->real->W); }
        for (int k = 0; k < K; k++) {
            const int64_t q = n / (FD.B / 2) * K + k, y0 = (int64_t)(ru(&r) * (double)(s->real->H - FD.T + 1)), x0 = (int64_t)(ru(&r) * (double)(s->real->W - FD.T + 1)); const int i = (int)(n % (FD.B / 2)) * 2, fy = ru(&r) < .5, fx = ru(&r) < .5;
            const float g = (float)exp(.1 * rn(&r)), of = (float)(.15 * rn(&r)), bend = (float)(.05 * rn(&r));
            slot o = FD.s[q % SLOTS];
            for (int e = 0; e < 2; e++) cut(e ? b : a, s->real->W, y0, x0, FD.T, FD.T, fy, fx, o, i + e), o.g[3 * (i + e)] = g, o.g[3 * (i + e) + 1] = of, o.g[3 * (i + e) + 2] = bend;
            pthread_mutex_lock(&FD.mu);
            if (!--FD.left[q % SLOTS]) pthread_cond_broadcast(&FD.cv);
            pthread_mutex_unlock(&FD.mu);
        }
        free(a), free(b);
    }
}
static nt into(const slot *q, int64_t B, int64_t H, int64_t W)   /* grey 100 to 0, 40 to 1; what is not known to 0, and a channel that says how much is */
{
    const int64_t s4[4] = {B, LD, H, W};
    nt u = nt_cast(nt_input_ref(NT_U8, 4, s4, q->x), NT_F32), k = nt_cast(nt_gt(u, nt_const(.5)), NT_F32), x = nt_muls(nt_adds(u, -100), 1 / 40.);
    nt l = nt_input(NT_F32, 2, (int64_t[]){B, 3}, q->g), g[3];
    for (int i = 0; i < 3; i++) g[i] = nt_reshape(nt_slice(l, (int64_t[]){0, i}, (int64_t[]){B, i + 1}), 4, (int64_t[]){B, 1, 1, 1});
    x = nt_add(nt_add(nt_mul(x, g[0]), g[1]), nt_mul(nt_square(x), g[2]));
    return nt_concat(2, (nt[]){nt_mul(x, k), nt_mean(k, 2, 1)}, 1);
}
static nt softplus(nt q) { nt p = nt_relu(q); return nt_add(p, nt_log(nt_adds(nt_exp(nt_neg(nt_add(p, nt_relu(nt_neg(q))))), 1))); }
static int cmd_train(const char *list)
{
    const char *out = opt("--out", nullptr), *skip = opt("--skip", "");
    if (!out) die("train needs --out", nullptr);
    sets(list, skip, "");
    NP.W = (int)optd("--width", 48), NP.seed = (uint64_t)optd("--seed", 1), FD.seed = NP.seed * 7907 + 13, FD.B = (int)optd("--batch", 8), FD.T = (int)optd("--win", 512);
    const int64_t steps = (int64_t)optd("--steps", 3000), B = FD.B, T = FD.T; const int say = (int)optd("--say", 100); const double lr = optd("--lr", 1e-3);
    if (T % 32 || B % 2) die("--win a multiple of 32, --batch even", nullptr);
    build_params();
    printf("%.2f M numbers; %d scrolls; batch %lld of %lld x %lld\n", (double)NP.count / 1e6, DS.ns, (long long)B, (long long)T, (long long)T), fflush(stdout);
    nt_opt o; nt g[200];
    nt_opt_init(&o, NT_ADAMW, NP.n, NP.p), o.wd = .02, o.beta2 = .99;
    for (int i = 0; i < SLOTS; i++) FD.s[i] = slot_new((int)B, (int)T, (int)T), FD.left[i] = (int)B / 2;
    pthread_mutex_init(&FD.mu, nullptr), pthread_cond_init(&FD.cv, nullptr);
    pthread_t th[64]; for (int i = 0; i < NTH; i++) pthread_create(&th[i], nullptr, feeder, nullptr);
    float *y = xm(4 * (size_t)B); for (int64_t i = 0; i < B; i++) y[i] = i & 1 ? 1 : -1;
    double sum[RE] = {}, tl = now(), wait = 0;
    for (int64_t step = 0; step < steps; step++) {
        slot *q = &FD.s[step % SLOTS]; const double w0 = now();
        pthread_mutex_lock(&FD.mu); while (FD.left[step % SLOTS]) pthread_cond_wait(&FD.cv, &FD.mu); pthread_mutex_unlock(&FD.mu);
        wait += now() - w0, o.lr = lr * (step < 200 ? (double)(step + 1) / 200 : .01 + .495 * (1 + cos(PI * (double)(step - 200) / (double)(steps - 200))));
        float l[RE], gn;
        nt_step_begin();
        nt z[RE], L = nt_const(0), Y = nt_input(NT_F32, 4, (int64_t[]){B, 1, 1, 1}, y), G = nt_const(0);
        net(into(q, B, T, T), z);
        for (int r = 0; r < RE; r++) { nt m = nt_input_ref(NT_F32, 4, (int64_t[]){B, 1, T / ST_[r], T / ST_[r]}, q->kn[r]), e = nt_div(nt_sum_all(nt_mul(softplus(nt_neg(nt_mul(z[r], Y))), m)), nt_adds(nt_sum_all(m), 1)); nt_out(e, &l[r]), L = nt_add(L, nt_muls(e, 1. / RE)); }
        nt_grad(L, NP.n, NP.p, g);
        for (int i = 0; i < NP.n; i++) G = nt_add(G, nt_sum_all(nt_square(g[i])));
        G = nt_sqrt(G); nt c = nt_min(nt_const(1), nt_recip(nt_adds(G, 1e-6)));
        for (int i = 0; i < NP.n; i++) g[i] = nt_mul(g[i], c);
        nt_opt_step(&o, g), nt_out(G, &gn), nt_step_end();
        for (int r = 0; r < RE; r++) { if (!isfinite(l[r])) die("the loss blew up", nullptr); sum[r] += l[r]; }
        if ((step + 1) % say == 0) { printf("%lld", (long long)step + 1); for (int r = 0; r < RE; r++) printf("\t%.3f", sum[r] / say), sum[r] = 0; printf("\tgradient %.2f\t%.0f ms, %.0f of it waiting\n", gn, 1e3 * (now() - tl) / say, 1e3 * wait / say), fflush(stdout), tl = now(), wait = 0; }
        pthread_mutex_lock(&FD.mu), FD.left[step % SLOTS] = (int)B / 2, FD.taken = step + 1, pthread_cond_broadcast(&FD.cv), pthread_mutex_unlock(&FD.mu);
    }
    pthread_mutex_lock(&FD.mu), FD.stop = 1, pthread_cond_broadcast(&FD.cv), pthread_mutex_unlock(&FD.mu);
    for (int i = 0; i < NTH; i++) pthread_join(th[i], nullptr);
    net_save(out, skip);
    return 0;
}
/* the net's answers for two whole windows; z[r]: [2][h][w] */
static void answers(slot *q, int64_t H, int64_t W, float *z[RE])
{
    for (int i = 0; i < 2; i++) q->g[3 * i] = 1, q->g[3 * i + 1] = q->g[3 * i + 2] = 0;
    nt o[RE];
    nt_step_begin(), net(into(q, 2, H, W), o);
    for (int r = 0; r < RE; r++) nt_out(o[r], z[r]);
    nt_step_end();
}
static void two(const set *s, int64_t w, uint8_t *v[2], uint8_t **m)   /* a window real and made */
{
    bank *a = s->real; const size_t n = (size_t)(a->H * a->W * NL);
    v[0] = layers_of(a, w);
    if (s->nm_) v[1] = layers_of(s->made[0], w);
    else { uint8_t *k = maps_of(a, (w + 7) % a->n); v[1] = xm(n), memcpy(v[1], v[0], n), plant(v[1], k, a->H, a->W, s->plant, (uint64_t)w * 31 + 7), recode(v[1], a->H, a->W), free(k); if (strcmp(s->plant, "+pack")) recode(v[0], a->H, a->W); }
    if (m) *m = maps_of(a, w);
}
static int cmd_score(const char *nets, const char *list)
{
    char w[4096]; snprintf(w, sizeof w, "%s", nets);
    const int half = (int)optd("--cut", 0); const char *out = opt("--out", nullptr);
    sets(list, "", opt("--only", ""));
    int64_t P = 0; for (int s = 0; s < DS.ns; s++) P += DS.s[s].n;
    const int N = (int)(2 * P);
    float *Z[RE + 1]; for (int r = 0; r <= RE; r++) Z[r] = xz(4 * (size_t)N);
    SM.r = xz(sizeof(row) * (size_t)N), SM.nc = 1;
    double pa[RE] = {}; int pn[RE] = {};
    char done[MAXS] = {}; int ns = 0, at = 0;
    for (char *sv = nullptr, *e = strtok_r(w, "+", &sv); e; e = strtok_r(nullptr, "+", &sv)) {
        char *c = strrchr(e, ':'); const char *mine = "";
        if (c && c > e + 2) *c = 0, mine = c + 1;   /* C:/ is no list of scrolls */
        net_load(e);
        for (int s = 0; s < DS.ns; s++) {
            if (done[s] || (*mine && !named(mine, DS.s[s].nm))) continue;
            if (*SKIPPED != '-' && !named(SKIPPED, DS.s[s].nm) && !optd("--seen", 0)) die("this net has learnt from that scroll (--seen 1 to ask all the same):", DS.s[s].nm);
            done[s] = 1;
            const int64_t H = DS.s[s].real->H, W = DS.s[s].real->W;
            slot q = slot_new(2, (int)H, (int)W); float *z[RE]; for (int r = 0; r < RE; r++) z[r] = xm(4 * 2 * (size_t)(H / ST_[r] * (W / ST_[r])));
            for (int64_t i = 0; i < DS.s[s].n; i++) {
                uint8_t *v[2]; two(&DS.s[s], i, v, nullptr);
                if (half) for (int64_t y = 0; y < H; y++) for (int64_t x = W / 2 * NL; x < W * NL; x++) { uint8_t *a = v[0] + y * W * NL + x, *b = v[1] + y * W * NL + x; const uint8_t t = *a; *a = *b, *b = t; }
                for (int k = 0; k < 2; k++) cut(v[k], W, 0, 0, (int)H, (int)W, 0, 0, q, k), free(v[k]);
                answers(&q, H, W, z);
                for (int k = 0; k < 2; k++) SM.r[at + k] = (row){ns, (int)i, k};
                for (int r = 0; r < RE; r++) {
                    const int64_t h = H / ST_[r], u = W / ST_[r];
                    for (int k = 0; k < 2; k++) { double a = 0, n = 1e-9; for (int64_t j = 0; j < h * u; j++) if (q.kn[r][k * h * u + j] > 0) a += z[r][k * h * u + j], n++; Z[r][at + k] = (float)(a / n), Z[RE][at + k] += (float)(a / n / RE); }
                    if (half) {   /* patches by themselves, away from the cut and the edge */
                        val *t = xm(sizeof *t * (size_t)(2 * h * u)); int n = 0; const int far = 110 / ST_[r];
                        for (int k = 0; k < 2; k++) for (int64_t y = far; y < h - far; y++) for (int64_t x = far; x < u - far; x++) if (llabs(x - u / 2) >= far && q.kn[r][(k * h + y) * u + x] > 0) t[n++] = (val){z[r][(k * h + y) * u + x], k ^ (x >= u / 2)};
                        const double a = n ? auc(t, n) : NAN; if (isfinite(a)) pa[r] += a, pn[r]++; free(t);
                    }
                }
                at += 2;
            }
            snprintf(SM.nm[ns++], 48, "%s", DS.s[s].nm);
        }
    }
    double m, by[MAXS];
    printf("%s, %d scrolls, %d windows\n", list, ns, at / 2);
    for (int r = RE; r >= 0; r--) {
        char t[40]; if (r == RE) snprintf(t, sizeof t, "TOGETHER"); else snprintf(t, sizeof t, "reach %d px%s", RF_[r], r == 4 ? ", long" : "");
        if (half) { if (r < RE) printf("%s\tpatches of the two halves of a window told apart\t%.3f\n", t, pa[r] / pn[r]); continue; }
        const double sd = spread(Z[r], at, ns, &m, by);
        printf("%s\t%.3f +- %.3f\tin pairs %.3f\t", t, m, sd, paired(Z[r], at, ns)); for (int s = 0; s < ns; s++) printf(" %s %.2f", SM.nm[s], by[s]); printf("\n");
    }
    if (out) { FILE *f = fopen(out, "w"); if (!f) die("cannot write", out); for (int i = 0; i < at; i++) { fprintf(f, "%s\t%d\t%d", SM.nm[SM.r[i].s], SM.r[i].w, SM.r[i].made); for (int r = 0; r <= RE; r++) fprintf(f, "\t%.4f", Z[r][i]); fprintf(f, "\n"); } if (fclose(f)) die("cannot write", out); }
    return 0;
}
static int net_main(int argc, char **argv)
{
    if (argc > 2 && !strcmp(argv[1], "train")) return cmd_train(argv[2]);
    if (argc > 3 && !strcmp(argv[1], "score")) return cmd_score(argv[2], argv[3]);
    die("ask | simple | train | score (see the heads of src/judge.c and src/judgenet.h)", nullptr);
}
