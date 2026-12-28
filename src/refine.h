/* refine.h: a net that changes our drawing a little, taught by two critics (docs/critic.md, "The refiner"). Part of paint.c.

     paint refine --drawn LIST --list data/painter.tsv --data DIR --out DIR --ranks 6-9 [--steps 10000 --batch 3 --patch 96 --width 32 --lr 2e-4 --clr 5e-4 --push 1 --keep 1 --bound .7 --hp 3 --lp 1.6 --alone 300 --teach N --extra 2 --store 128 --save 500 --say 50 --seconds S]
     paint many JOBS.txt --net DIR/painter.net      as for a painter: the net's file says which of the two it is

   The painter draws a box anew from noise; the refiner is given the drawing itself, the turn, noise and the look, and answers in one pass with what is to be added to it:
     refined = drawing + r - blur(r),  r = bound tanh(net),  blur: a gaussian of --hp voxels, which lets half of a wave of 5.3 --hp voxels through (3: 16 voxels, .15 mm).
   So nothing wider than that can change but by a trace, whatever the critics say; lock 1 (tune.h) holds the rest of it, locks 2 and 3 as for the painter. It keeps the drawing's own greys: where the net says 0 the bytes are the drawing's.
   Two critics of tune.h's kind learn beside it, each from nothing:
     0  sees the pictures as they are
     1  sees both kinds only after a gaussian of --lp voxels (1.6: half of a wave of 80 um is left), so that it can only be pleased by what is coarser: there our unrolling nets were seen to fail (docs/next.md, "what in the look?")
   Drawn boxes, looks, matching of real patches to ours, weights, guards and the store: as in tune.h. --push: the critics' weight against locks of fixed weights; --keep: the price of the change's mean square.
   --seconds: ends in good order after so long, exit code 3 while steps are left. The store is kept in DIR/store.u8, so that stopping forgets nothing. */
static nt refine_net(nt z, nt ad, nt tn, nt ss, nt sc)   /* [B][1][P^3] of relative grey -> what is added */
{
    const int64_t B = nt_dim(ad, 0);
    nt v = net(z, nt_adds(nt_muls(ad, 2), -1), tn, nt_full(NT_F32, 2, (int64_t[]){B, FOUR}, 0), nt_full(NT_F32, 2, (int64_t[]){B, NRP}, 0), ss, sc), r = nt_muls(nt_tanh(nt_muls(v, 1 / NP.bound)), NP.bound);
    return nt_sub(r, sm3b(r, NP.hp));
}
static nt within(nt x, nt lohi)   /* no darker and no lighter than a byte can say. lohi: [B][2] */
{
    const int64_t B = nt_dim(x, 0), s[5] = {B, 1, 1, 1, 1};
    return nt_min(nt_max(x, nt_reshape(nt_slice(lohi, (int64_t[]){0, 0}, (int64_t[]){B, 1}), 5, s)), nt_reshape(nt_slice(lohi, (int64_t[]){0, 1}, (int64_t[]){B, 2}), 5, s));
}
static uint8_t *refine_box(const box *b, const char *style, uint64_t seed)   /* the box in one piece */
{
    const double T0 = now();
    int is = -1, ic = -1;
    double air, pap;
    if (strcmp(style, "any")) {
        for (int k = 0; k < ST.nk; k++) if (!strcmp(ST.k[k].nm, style)) is = ST.k[k].s, ic = ST.k[k].c;
        if (is < 0) die("the refiner knows no such style", style);
    }
    if (!b->t) die("a refiner needs the turn: no turn.i8 and no ph.f32", nullptr);
    if (!drawn_greys(b->text, &air, &pap)) die("a refiner needs a drawn box: no line `grey`", nullptr);
    for (int d = 0; d < 3; d++) if (b->n[d] % 16) die("a refiner needs sides that are multiples of 16", nullptr);
    const int64_t *n = b->n, N = n[0] * n[1] * n[2], s5[5] = {1, 1, n[0], n[1], n[2]}, s3[5] = {1, TCH, n[0], n[1], n[2]};
    int64_t k0[3];
    for (int d = 0; d < 3; d++) k0[d] = llround(b->org[d] * 1e3 / b->um);
    float *a = nt_host_alloc((size_t)N * 4), *x = nt_host_alloc((size_t)N * 4), *tn = nt_host_alloc((size_t)N * TCH * 4), *y = nt_host_alloc((size_t)N * 4), ss[MAXSTY] = {0}, sc[MAXSTY] = {0}, lh[2] = {(float)((1 - air) / (pap - air)), (float)((255 - air) / (pap - air))};
    if (is >= 0) ss[is] = 1, sc[ic] = 1;
    for (int64_t z = 0, i = 0; z < n[0]; z++) for (int64_t v = 0; v < n[1]; v++) for (int64_t w = 0; w < n[2]; w++, i++) x[i] = gauss(h3(mix(seed + 9001), z + k0[0], v + k0[1], w + k0[2]));   /* by the place in the scroll, as for the painter */
    for (int64_t i = 0; i < N; i++) {
        float q[TCH];
        a[i] = b->ct[i] ? (float)((b->ct[i] - air) / (pap - air)) : 0;
        turn_at(b->t, n, (int64_t[]){i / n[2] / n[1], i / n[2] % n[1], i % n[2]}, q);
        for (int k = 0; k < TCH; k++) tn[k * N + i] = q[k];
    }
    const double t1 = now();
    nt_step_begin();
    nt ad = nt_input_ref(NT_F32, 5, s5, a), r = refine_net(nt_input_ref(NT_F32, 5, s5, x), ad, nt_input_ref(NT_F32, 5, s3, tn), nt_input(NT_F32, 2, (int64_t[]){1, MAXSTY}, ss), nt_input(NT_F32, 2, (int64_t[]){1, MAXSTY}, sc));
    nt_out(within(nt_add(ad, r), nt_input(NT_F32, 2, (int64_t[]){1, 2}, lh)), y);
    nt_step_end();
    TM.net += now() - t1, TM.steps++, TM.tiles++, TM.vox += (double)N;
    uint8_t *u = xm((size_t)N);
    for (int64_t i = 0; i < N; i++) { const long g = lrint(air + y[i] * (pap - air)); u[i] = b->ct[i] ? (uint8_t)(g < 1 ? 1 : g > 255 ? 255 : g) : 0; }
    nt_host_free(a), nt_host_free(x), nt_host_free(tn), nt_host_free(y), TM.all += now() - T0;
    return u;
}

static void store_file(const char *path, int put)   /* what the critics were shown last, from one stretch of the training to the next */
{
    const size_t PP = (size_t)TR.P * (size_t)TR.P * (size_t)TR.P, C = (size_t)ccells(), c = 2 * C * C * C;
    FILE *f = fopen(path, put ? "wb" : "rb");
    if (!f) { if (put) die("cannot write", path); return; }
    int64_t h[4] = {TR.P, SO.cap, SO.n, SO.put};
    const size_t n = (size_t)SO.cap;
    int ok;
    if (put) ok = fwrite(h, 8, 4, f) == 4 && fwrite(SO.u, 2 * PP, n, f) == n && fwrite(SO.ok, 4 * c, n, f) == n && fwrite(SO.sh, 4 * c, n, f) == n && fwrite(SO.lev, 8, n, f) == n;
    else {
        ok = fread(h, 8, 4, f) == 4 && h[0] == TR.P && h[1] == SO.cap && fread(SO.u, 2 * PP, n, f) == n && fread(SO.ok, 4 * c, n, f) == n && fread(SO.sh, 4 * c, n, f) == n && fread(SO.lev, 8, n, f) == n;
        if (ok) SO.n = (int)h[2], SO.put = h[3];
    }
    if (fclose(f) || !ok) die(put ? "cannot write" : "not this training's store", path);
}
static nt critics_loss(nt y, nt yl, nt n, nt W, double brake, nt_opt *oc, nt gc[2][128], nt crit[2])   /* one step of each critic */
{
    nt all = nt_const(0);
    for (CK = 0; CK < 2; CK++) { nt l = critic_loss(CK ? yl : y, n, W, brake, &crit[CK]); (void)critic_step(l, &oc[CK], gc[CK]), all = nt_add(all, crit[CK]); }
    CK = 0;
    return all;
}
/* --teach N: the two critics alone, the drawing as it is against real, N steps, as the judges' critics are taught (beta .9, decay .02, no brake; take --batch 16 --patch 64, --clr 1e-3). Many places a step: with the refiner's few
   they stay for a thousand steps where every answer is the same. Writes OUT/critics.nwc, which a training that begins in OUT starts from, and OUT/teach.tsv (step, critic, auc, coarse, auc, ms, waited); 3 while steps are left */
static int teach(const char *out, int64_t steps, double clr, double lp, double stop, int say, nt_opt oc[2], nt gc[2][128])
{
    char st[1200], lg[1200];
    snprintf(st, sizeof st, "%s/critics.nwc", out), snprintf(lg, sizeof lg, "%s/teach.tsv", out);
    struct stat sb;
    int64_t at = 0;
    if (!stat(st, &sb)) { if (nt_load_opt(st, &oc[0])) die("cannot read", st); at = oc[1].t = oc[0].t; printf("the critics go on from step %lld\n", (long long)at); }
    if (at >= steps) return 0;
    const int64_t B = TR.B, P = TR.P, C = ccells(), C3 = C * C * C, s5[5] = {B, 1, P, P, P}, n5[5] = {2 * B, 1, P, P, P}, w5[5] = {2 * B, 1, C, C, C};
    for (int k = 0; k < 2; k++) oc[k].beta1 = .9, oc[k].wd = .02;
    FILE *L = fopen(lg, at ? "a" : "w");
    if (!L) die("cannot write", lg);
    const rpar none = {0};
    tbatch b[2] = {tbatch_new(none), tbatch_new(none)};
    for (int k = 0; k < 2; k++) b[k].who = xm((size_t)B * sizeof(int));
    float *w = xm((size_t)(2 * B * C3) * 4), *ans = xm((size_t)(4 * B * C3) * 4);
    double h[2][TBIN] = {0}, sum[2] = {0}, wait = 0, tl = now();
    const double t0 = now();
    tsw *sw[2]; size_t nsw[2] = {0};
    for (int k = 0; k < 2; k++) sw[k] = xm((size_t)say * (size_t)(2 * B * C3) * sizeof **sw);
    int cnt = 0, last = 0;
    b[at & 1].step = b[at & 1].r.step = at, tfill(&b[at & 1]);
    for (; at < steps && !last; at++) {
        tbatch *q = &b[at & 1], *nx = &b[(at + 1) & 1];
        pthread_t th;
        nx->step = nx->r.step = at + 1, pthread_create(&th, nullptr, tfill, nx);
        weigh(q->ok, q->sh, h, w);
        last = at + 1 == steps || now() - t0 > stop, oc[0].lr = oc[1].lr = clr * fmin(1, (double)(at + 1) / 100);
        float lc[2];
        nt_step_begin();
        nt both = nt_concat(2, (nt[]){nt_input_ref(NT_F32, 5, s5, q->ad), nt_adds(nt_muls(nt_input_ref(NT_F32, 5, s5, q->r.x), .45), .7)}, 0), n = nt_input_ref(NT_F32, 5, n5, q->n), gd = nt_input(NT_F32, 2, (int64_t[]){2 * B, 6}, q->g), y[2] = {guards(both, gd, n), guards(sm3b(both, lp), gd, n)}, D[2], crit[2];
        for (CK = 0; CK < 2; CK++) D[CK] = critic_net(y[CK]);
        CK = 0;
        (void)critics_loss(y[0], y[1], n, nt_input(NT_F32, 5, w5, w), 0, oc, gc, crit);
        for (int k = 0; k < 2; k++) nt_out(crit[k], &lc[k]), nt_out(D[k], ans + 2 * B * C3 * k);
        nt_step_end();
        const double tw = now();
        pthread_join(th, nullptr), wait += now() - tw;
        if (!(lc[0] < 1e6f) || !(lc[1] < 1e6f)) die("the critics' loss blew up", nullptr);
        for (int k = 0; k < 2; k++) { sum[k] += lc[k]; for (int64_t j = 0; j < 2 * B * C3; j++) if (w[j] > 0) sw[k][nsw[k]++] = (tsw){ans[2 * B * C3 * k + j], w[j], j < B * C3}; }
        if (++cnt == say || last) {
            char m[200];
            snprintf(m, sizeof m, "%lld\t%.4f\t%.3f\t%.4f\t%.3f\t%.0f\t%.0f", (long long)at + 1, sum[0] / cnt, tauc(sw[0], nsw[0]), sum[1] / cnt, tauc(sw[1], nsw[1]), (now() - tl) * 1e3 / cnt, wait * 1e3 / cnt);
            printf("%s\n", m), fprintf(L, "%s\n", m), fflush(L), fflush(stdout), sum[0] = sum[1] = wait = 0, nsw[0] = nsw[1] = 0, cnt = 0, tl = now();
        }
    }
    if (nt_save_opt(st, &oc[0])) die("cannot write", st);
    fclose(L);
    return at < steps ? 3 : 0;
}
static int cmd_refine(void)
{
    const char *out = opt("--out", nullptr), *list = opt("--list", nullptr), *dl = opt("--drawn", nullptr);
    if (!out || !list || !dl) die("refine needs --drawn, --list, --data and --out", nullptr);
    mkdir(out, 0755);
    TR.B = (int)optd("--batch", 3), TR.P = (int)optd("--patch", 96), TR.seed = (uint64_t)optd("--seed", 1), TR.codec = 0;
    if (TR.P % 16 || TR.P < 2 * CH + 1 + CJ) die("--patch: a multiple of 16, 64 or more", nullptr);
    TR.s0 = TR.s1 = 1.2, TR.noR = 1, TR.noT = 1;   /* (of the real patches only the picture is used) */
    const int64_t steps = (int64_t)optd("--steps", 10000), every = (int64_t)optd("--save", 500), alone = (int64_t)optd("--alone", 300), B = TR.B, P = TR.P, C = ccells(), C3 = C * C * C, PP = P * P * P;
    const int say = (int)optd("--say", 50), gauge = (int)optd("--gauge", 100), extra = (int)optd("--extra", 2);
    const double lr = optd("--lr", 2e-4), clr = optd("--clr", 5e-4), push = optd("--push", 1), keep = optd("--keep", 1), brake = optd("--brake", .02), lp = optd("--lp", 1.6), stop = optd("--seconds", 1e9), t0 = now();
    const rpar R = {optd("--rs", 3), optd("--rk", 3), 0};
    NP.W = (int)optd("--width", 32), NP.T = 1, NP.bound = optd("--bound", .7), NP.hp = optd("--hp", 3), NP.seed = TR.seed * 100000;
    if (NP.bound <= 0 || NP.hp < .5 || lp < .3) die("--bound, --hp, --lp: too small", nullptr);
    qt_init(), list_load(list, opt("--data", ".")), drawn_list(dl);
    if (opt("--leave", nullptr)) leave_out(opt("--leave", nullptr));
    MATCH = (int)optd("--match", 64), MATCH = MATCH < 1 ? 1 : MATCH;
    for (int i = 0; i < TD.n;) {
        int k = 0;
        for (int j = 0; j < DV.n; j++) k += DV.v[j].s == TD.v[i].s && DV.v[j].c == TD.v[i].c && DV.v[j].wt > 0;
        if (k) i++; else printf("no real box in the look of a drawn one (%s): left out\n", ST.s[TD.v[i].s].nm), TD.v[i] = TD.v[--TD.n];
    }
    if (!TD.n) die("no drawn box has the look of a real one", nullptr);
    RS = xm((size_t)DV.n * sizeof *RS), pfor(DV.n, share_box, nullptr), build_params();
    for (CK = 0; CK < 2; CK++) nt_step_begin(), (void)critic_net(nt_full(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, 0)), nt_step_end();
    CK = 0;
    nt_opt o, oc[2];
    nt_opt_init(&o, NT_ADAMW, NP.n, NP.p), o.beta1 = .5, o.beta2 = .99, o.wd = 0;
    for (int k = 0; k < 2; k++) nt_opt_init(&oc[k], NT_ADAMW, CNS[k].n, CNS[k].p), oc[k].beta1 = .5, oc[k].beta2 = .99, oc[k].wd = 1e-3;
    static nt gc[2][128];
    if (optd("--teach", 0) > 0) return teach(out, (int64_t)optd("--teach", 0), clr, lp, stop, say, oc, gc);
    nt *ema = xm(sizeof(nt) * 512), *g = xm(sizeof(nt) * 512);
    for (int i = 0; i < NP.n; i++) {
        char nm[40]; int64_t s[8];
        for (int d = 0; d < nt_rank(NP.p[i]); d++) s[d] = nt_dim(NP.p[i], d);
        snprintf(nm, sizeof nm, "ema.%s", NP.nm[i]), ema[i] = nt_state(nm, nt_rank(NP.p[i]), s);
        float *b = xm((size_t)nt_numel(NP.p[i]) * 4);
        nt_param_get(NP.p[i], b), nt_param_set(ema[i], b), free(b);
    }
    char st[1200], of[1200], lg[1200], pk[1200], sf[1200];
    snprintf(st, sizeof st, "%s/state.nwc", out), snprintf(of, sizeof of, "%s/painter.net", out), snprintf(lg, sizeof lg, "%s/loss.tsv", out), snprintf(pk, sizeof pk, "%s/peek.f32", out), snprintf(sf, sizeof sf, "%s/store.u8", out);
    struct stat sb;
    int64_t at = 0;
    store_new((int)optd("--store", 128) < (int)B ? (int)B : (int)optd("--store", 128));
    if (!stat(st, &sb)) { if (nt_load_opt(st, &o)) die("cannot read", st); at = o.t, oc[0].t = oc[1].t = at * (1 + extra), store_file(sf, 0); printf("going on from step %lld, %d pairs in the store\n", (long long)at, SO.n); }
    else {
        char cf[1200];
        snprintf(cf, sizeof cf, "%s/critics.nwc", out);
        nt_opt had = {0};
        if (!stat(cf, &sb)) { if (nt_load_opt(cf, &had)) die("cannot read", cf); oc[0].t = oc[1].t = had.t, printf("the critics have learned the drawing for %lld steps\n", (long long)had.t); }
    }
    if (at >= steps) { printf("done at step %lld\n", (long long)at); return 0; }
    FILE *L = fopen(lg, at ? "a" : "w");
    if (!L) die("cannot write", lg);
    if (!at) fprintf(L, "step\tcritic\tauc\tcoarse\tauc\tpull\tlock1\tlock2\tlock3\tchange\tgrad\tms\twaited\tstore\n");
    printf("refiner %.1f M parameters, critics 2 x %d tensors; %d real boxes, %d drawn; patches %d real and %d ours of %lld^3; change under %.2f, less its blur of %.1f voxels; the second critic's blur %.1f\n", (double)NP.count / 1e6, CNS[0].n, DV.n, TD.n, TR.B, TR.B, (long long)P, NP.bound, NP.hp, lp);
    tbatch b[2] = {tbatch_new(R), tbatch_new(R)};
    for (int k = 0; k < 2; k++) b[k].who = xm((size_t)B * sizeof(int));
    const int64_t s5[5] = {B, 1, P, P, P}, s3[5] = {B, 3, P, P, P}, n5[5] = {2 * B, 1, P, P, P}, w5[5] = {2 * B, 1, C, C, C};
    float *w = xm((size_t)(2 * B * C3) * 4), *ans = xm((size_t)(4 * B * C3) * 4), *we = xm((size_t)(2 * B * C3) * 4), *peek = xm((size_t)(B * PP) * 4), *pics = xm((size_t)(B * PP) * 4), *lh = xm((size_t)B * 8);
    sbatch eb = {.y = nt_host_alloc((size_t)(2 * B * PP) * 4), .n = nt_host_alloc((size_t)(2 * B * PP) * 4), .g = xm((size_t)B * 48), .ok = xm((size_t)(2 * B * C3) * 4), .sh = xm((size_t)(2 * B * C3) * 4)};
    double h[2][TBIN] = {0}, he[2][TBIN] = {0}, sum[9] = {0}, share[6] = {0}, firm[2] = {0}, off = 0, tl = now(), wait = 0;
    int64_t nfirm = 0, none = 0;
    tsw *sw[2]; size_t nsw[2] = {0};
    for (int k = 0; k < 2; k++) sw[k] = xm((size_t)say * (size_t)(2 * B * C3) * sizeof **sw);
    int cnt = 0, rest = 0;
    b[at & 1].step = b[at & 1].r.step = at, tfill(&b[at & 1]);
    for (; at < steps; at++) {
        tbatch *q = &b[at & 1], *nx = &b[(at + 1) & 1];
        pthread_t th;
        nx->step = nx->r.step = at + 1, pthread_create(&th, nullptr, tfill, nx);
        weigh(q->ok, q->sh, h, w);
        rest = now() - t0 > stop;
        const int measure = at % gauge == 0, last = at + 1 == steps || rest;
        const double down = at < .7 * (double)steps ? 1 : 1 - .9 * ((double)at / (double)steps - .7) / .3;   /* even, then down to a tenth */
        o.lr = at < alone ? 0 : lr * down * fmin(1, (double)(at - alone + 1) / 200), oc[0].lr = oc[1].lr = clr * down * fmin(1, (double)(at + 1) / 100);
        for (int64_t i = 0; i < B; i++) { const dvol *v = &TD.v[q->who[i]]; lh[2 * i] = (float)((1 - v->air) / (v->pap - v->air)), lh[2 * i + 1] = (float)((255 - v->air) / (v->pap - v->air)); }
        float lc[2] = {0}, lg1 = 0, k1 = 0, k2 = 0, k3 = 0, ch = 0, gn = 0;
        nt_step_begin();
        nt ad = nt_input_ref(NT_F32, 5, s5, q->ad), tn = nt_input_ref(NT_F32, 5, s3, q->tn), r = refine_net(nt_input_ref(NT_F32, 5, s5, q->z), ad, tn, nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, q->ss), nt_input(NT_F32, 2, (int64_t[]){B, MAXSTY}, q->sc));
        nt ap = within(nt_add(ad, r), nt_input(NT_F32, 2, (int64_t[]){B, 2}, lh)), ar = nt_adds(nt_muls(nt_input_ref(NT_F32, 5, s5, q->r.x), .45), .7);
        /* both critics on both kinds, through the same guards */
        nt n = nt_input_ref(NT_F32, 5, n5, q->n), gd = nt_input(NT_F32, 2, (int64_t[]){2 * B, 6}, q->g), both = nt_concat(2, (nt[]){ap, ar}, 0), y[2] = {guards(both, gd, n), guards(sm3b(both, lp), gd, n)}, W = nt_input(NT_F32, 5, w5, w), D[2], crit[2], pull = nt_const(0);
        for (CK = 0; CK < 2; CK++) D[CK] = critic_net(y[CK]), pull = nt_add(pull, nt_muls(nt_sum_all(nt_mul(part(W, 0, B), softplus(part(D[CK], 0, B)))), .5));
        CK = 0;
        nt l1 = nt_mean_all(lock_r(ap, nt_input_ref(NT_F32, 5, s5, q->c0), &R)), l2 = nt_mean_all(lock_turn(ap, ad, tn)), l3 = nt_mean_all(lock_gap(ap, nt_input_ref(NT_F32, 5, s5, q->gap))), r2 = nt_mean_all(nt_square(r));
        nt loss = nt_add(nt_muls(pull, push), nt_add(nt_muls(r2, keep), nt_add(nt_muls(l1, LOCKW[0]), nt_add(nt_muls(l2, LOCKW[1]), nt_muls(l3, LOCKW[2])))));
        nt_grad(loss, NP.n, NP.p, g);
        nt gg = nt_const(0);
        for (int i = 0; i < NP.n; i++) gg = nt_add(gg, nt_sum_all(nt_square(g[i])));
        gg = nt_sqrt(gg);
        nt sg = nt_min(nt_const(1), nt_recip(nt_adds(gg, 1e-6)));
        for (int i = 0; i < NP.n; i++) g[i] = nt_mul(g[i], sg);
        nt_opt_step(&o, g), (void)critics_loss(nt_detach(y[0]), nt_detach(y[1]), n, W, brake, oc, gc, crit);
        const float dec = at < alone ? 1 : (float)fmin(.999, (1 + (double)(at - alone)) / (10 + (double)(at - alone)));
        nt dc = nt_input(NT_F32, 0, nullptr, &dec);
        for (int i = 0; i < NP.n; i++) nt_assign(ema[i], nt_add(ema[i], nt_mul(nt_sub(NP.p[i], ema[i]), nt_sub(nt_const(1), dc))));
        nt_out(ap, pics), nt_out(crit[0], &lc[0]), nt_out(crit[1], &lc[1]), nt_out(pull, &lg1), nt_out(l1, &k1), nt_out(l2, &k2), nt_out(l3, &k3), nt_out(r2, &ch), nt_out(gg, &gn), nt_out(D[0], ans), nt_out(D[1], ans + 2 * B * C3);
        nt_step_end();
        if (measure) {
            FILE *f1 = fopen(pk, "wb");   /* ours, refined, real, relative grey: for the eye */
            if (f1) { fwrite(q->ad, 4, (size_t)(B * PP), f1), fwrite(pics, 4, (size_t)(B * PP), f1); for (int64_t j = 0; j < B * PP; j++) peek[j] = a_of(q->r.x[j]); fwrite(peek, 4, (size_t)(B * PP), f1), fclose(f1); }
            uint8_t *zero = calloc((size_t)PP, 1);
            if (!zero) die("no memory", nullptr);
            for (int64_t i = 0; i < B; i++) dug(pics + i * PP, q->ad + i * PP, zero, share);
            free(zero);
        }
        pfor(B, store_put, &(sjob){q, pics}), SO.put += B, SO.n = SO.put < SO.cap ? (int)SO.put : SO.cap;
        for (int k = 0; k < extra; k++) {
            float s1 = 0;
            nt c2[2];
            eb.white = q->n, eb.seed = mix(TR.seed * 131 + (uint64_t)at * 64 + (uint64_t)k), pfor(B, store_get, &eb), weigh(eb.ok, eb.sh, he, we);
            nt_step_begin();
            nt nn = nt_input_ref(NT_F32, 5, n5, eb.n), e = nt_input_ref(NT_F32, 5, n5, eb.y), eg = nt_input(NT_F32, 2, (int64_t[]){2 * B, 6}, eb.g);
            nt_out(critics_loss(guards(e, eg, nn), guards(sm3b(e, lp), eg, nn), nn, nt_input(NT_F32, 5, w5, we), 0, oc, gc, c2), &s1), nt_step_end();
            sum[8] += s1 / (2. * extra);
        }
        const double tw = now();
        pthread_join(th, nullptr), wait += now() - tw;
        if (!(lc[0] < 1e6f) || !(lc[1] < 1e6f) || !(gn < 1e30f)) die("the loss blew up", nullptr);
        double bw[2] = {0};
        for (int k = 0; k < 2; k++) for (int64_t j = 0; j < 2 * B * C3; j++) if (w[j] > 0) sw[k][nsw[k]++] = (tsw){ans[2 * B * C3 * k + j], w[j], j < B * C3};
        for (int64_t j = 0; j < 2 * B * C3; j++) { bw[j / (B * C3)] += w[j]; if (q->sh[j] >= .95f) firm[j / (B * C3)] += w[j]; }
        nfirm++;
        for (int64_t i = 0; i < B; i++) off += q->off[i] / (double)B;
        none = bw[0] > 0 && bw[1] > 0 ? 0 : none + 1;
        if (none == 200) die("for 200 steps the critics had no places of both kinds to compare: masked ground, or shares of papyrus that never meet", nullptr);
        const float v1[8] = {lc[0], lc[1], lg1, k1, k2, k3, ch, gn};
        for (int k = 0; k < 8; k++) sum[k] += v1[k];
        cnt++;
        if (cnt == say || last) {
            char m[400];
            for (int k = 0; k < 9; k++) sum[k] /= cnt;
            snprintf(m, sizeof m, "%lld\t%.4f\t%.3f\t%.4f\t%.3f\t%.4f\t%.3f\t%.4f\t%.5f\t%.4f\t%.2f\t%.0f\t%.0f\t%.4f", (long long)at + 1, sum[0], tauc(sw[0], nsw[0]), sum[1], tauc(sw[1], nsw[1]), sum[2], sum[3], sum[4], sum[5], sqrt(sum[6]), sum[7], (now() - tl) * 1e3 / cnt, wait * 1e3 / cnt, sum[8]);
            printf("%s\n", m), fprintf(L, "%s\n", m), fflush(L), fflush(stdout);
            memset(sum, 0, sizeof sum), nsw[0] = nsw[1] = 0, cnt = 0, tl = now(), wait = 0;
        }
        if (share[4] > 0 && ((at + 1) % (5 * gauge) == 0 || last)) {
            char m[400];
            snprintf(m, sizeof m, "# step %lld: papyrus in ours, refined %.3f, drawn %.3f; where the drawing is solid %.3f, %.3f; solid places have %.2f of the critics' weight in ours, %.2f in real ones; a real patch differs by %.3f from ours beside it", (long long)at + 1, share[0] / share[4], share[1] / share[4],
                     share[2] / (share[5] + 1e-9), share[3] / (share[5] + 1e-9), firm[0] / (double)nfirm, firm[1] / (double)nfirm, off / (double)nfirm);
            firm[0] = firm[1] = off = 0, nfirm = 0;
            printf("%s\n", m), fprintf(L, "%s\n", m), fflush(L), memset(share, 0, sizeof share);
        }
        if ((at + 1) % every == 0 || last) { if (nt_save_opt(st, &o)) die("cannot write", st); net_save(of, ema, at + 1); if (last) store_file(sf, 1); tl = now(); }
        if (last) break;
    }
    const nt_mem_info mi = nt_mem_last();
    printf("a step's device memory: %.2f GB in buffers, %.2f GB in parameters; %d recomputed, %d offloaded\n", (double)mi.arena / 1e9, (double)mi.params / 1e9, mi.recompute, mi.offload);
    fclose(L);
    return at + 1 < steps ? 3 : 0;
}
