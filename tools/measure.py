"""measure.py BOX.. [--json OUT.json] [--side 384] [--n 20000] [--look: the grey, the scanner and loose sheets only]     how a box of CT and its scanner look, without any label: the same figures of a real box (tools/realbox.py) and of a drawn one (render)
measure.py --compare A.json B.json [--names]                      two sets side by side: the spread over A's boxes, B's middle, and how many of A's spreads they lie apart

A box is a folder with ct.u8 and box.txt (um, n). 0 is outside. Everything about shape is measured on the box at about 9.6 um (a finer one is averaged down first), in micrometres and mm; everything about
the scanner on the voxels as they are, in voxels. Grey is ct.u8's. A figure that the box has no place for (no open air, no loose sheet) is nan. Started from max's tools/synstat.py (MIT, same owner).

grey     air, pap: middle grey of open air (4 voxels and more from papyrus; without any: of all below the threshold) and of papyrus; cut: Otsu's threshold; bright: share of papyrus over pap + 1.5 (pap - air), per mille; in_10, in_90: grey inside papyrus, a voxel from its faces and more;
         drift: deviation of the papyrus's middle grey over blocks of an eighth of the box's volume each
noise    n_air: deviation in open air inside 16^3 windows; a1..a4: how its power is spread over |f| 0-.125-.25-.375-.5 cycles a voxel (mean power of a band, shares of their sum);
         n_col: deviation of open air's 64-slice columns' means beyond what the noise explains: rings and streaks that run along z; p_sd, p1..p4: the same of 16^3 windows of papyrus (texture and noise together);
         tx_t, tx_n: how fine the texture is: grey inside papyrus 10 um apart (over 3 um a voxel: 20) differs this much of what it does 80 um apart, along the sheet and across it
edge     faces with 8 voxels of open air before them, each line lined up where it crosses half way: e_wide: 10 - 90 % rise, voxels; e_dip: the dark line before the face, e_over: the bright line behind it, both as a
         share of pap - air (over the grey 6 - 8 voxels in); of a face's middle profile
sheet    single loose sheets: papyrus between two stretches of 60 um of air: s_n: how many; s_10 s_50 s_90: thickness, um, at half grey; s_mid: grey at the sheet's middle over that of its two halves' (under 1: a seam);
         at under 3 um a voxel also: s_two: share of them whose fibres run crosswise on the two sides (whole sheets; the others are single layers), t_two: the thickness of those, seam: where the fibres' direction
         turns, share of the thickness (the thinner side), s_one: the thickness of the others
turns    at under 3 um a voxel: without any label, by the two layers of every sheet, whose fibres run round the scroll and along it: t_10 t_50 t_90: from one layer to the next that runs the same way, um: the spacing of turns, whether
         sheets touch or their layers have parted (measured over +-.3 mm along the normal: spacings over .3 mm are missed); l_round l_along: papyrus in a layer of either kind, um, middle
spacing  along the sheets' normal, on the mean of nine lines within 60 um along the sheet (else single fibres count as sheets): p_10 p_50 p_90: from one ridge to the next, um; run_50 run_90: papyrus without air, um; air_50 air_90: air without papyrus, um; void: share of air;
         fused: share of papyrus runs over 1.8 spacings; seamless: share of neighbouring ridges between which the grey stays over half way to the threshold; touch_len: how far along the sheet such contact goes on,
         um (where its correlation has fallen to 1/e)
shape    lean_10 lean_50 lean_90: the sheets against the z axis, degrees (0: upright); bz_50 bz_90, bs_50 bs_90: bending along z and in the slice, 1/mm over .12 mm; crink: angle between normals .06 mm apart,
         degrees, middle; coh: share of papyrus with one clear direction
parting  pieces of papyrus between two stretches of air, followed along the sheet, 10 um a step, up to .4 mm: _s in the slice (round the scroll), _z along the axis. pt_split: how often a piece splits in two, a mm; pt_join: how often it joins
         the piece beside it; pt_end: how often it ends in air; pt_thin: share of the way on which it is under 60 um thick (a single layer or less); pt_len: how long such a thin stretch goes on, um; pt_w pt_w90: the pieces' thickness, um.
         At 4.8 um a voxel (from finer boxes) or the box's own: compare only boxes of one size. Air under 6 um does not count. The public copies are coded with loss: what is finer than about 4 voxels is partly gone"""
import json, os, sys, numpy as np
from scipy import ndimage as nd
NAN = float("nan")
def boxof(d):
    t = {l.split()[0]: l.split()[1:] for l in open(d + "/box.txt") if l.strip()}; n = tuple(int(v) for v in t["n"]); return np.memmap(d + "/ct.u8", np.uint8, "r", shape=n), float(t["um"][0])
def otsu(h): p = h / h.sum(); w = np.cumsum(p); m = np.cumsum(p * np.arange(256)); return int(np.argmax((m[-1] * w - m) ** 2 / np.maximum(w * (1 - w), 1e-12)))
def middle(a): return float(np.median(a)) if len(a) else NAN
def pct(a, q, least=50): return [float(v) for v in np.percentile(a, q)] if len(a) >= least else [NAN] * len(q)
def down(u, k):
    n = [v // k * k for v in u.shape]; o = np.empty([v // k for v in n], np.float32)
    for i in range(o.shape[0]): o[i] = u[i * k:i * k + k, :n[1], :n[2]].astype(np.float32).reshape(k, o.shape[1], k, o.shape[2], k).mean((0, 2, 4))
    return o
def samp(v, p, order=1): return nd.map_coordinates(v, np.moveaxis(p, -1, 0), order=order, mode="nearest", output=np.float32)
class Dirs:   # the sheets' normal from the smoothed grey's structure tensor, kept at half resolution
    def __init__(s, v, wide=1.25, blur=1.2):
        w = nd.gaussian_filter(v, blur); G = np.gradient(w); s.J = {}
        for i in range(3):
            for j in range(i, 3): s.J[i, j] = nd.gaussian_filter(down(G[i] * G[j], 2), wide)
        s.h = np.array(s.J[0, 0].shape)
    def at(s, p):
        q = np.clip(np.rint((p - .5) / 2).astype(int), 0, s.h - 1); M = np.zeros((len(p), 3, 3), np.float32)
        for (i, j), x in s.J.items(): M[:, i, j] = M[:, j, i] = x[tuple(q.T)]
        return np.linalg.eigh(M)
    def __call__(s, p): e, V = s.at(p); return V[:, :, 2], 1 - e[:, 1] / np.maximum(e[:, 2], 1e-9)
def tang(N):   # in the sheet: along z, and in the slice
    e = np.zeros_like(N); e[:, 0] = 1; a = e - (e * N).sum(1)[:, None] * N; f = np.linalg.norm(a, axis=1) < .05; a[f] = np.cross(N[f], [0, 0, 1.]); a /= np.linalg.norm(a, axis=1)[:, None]; return a, np.cross(N, a)
def bands(v, C, w, rng, most=200):   # the mean power by |f| of w^3 windows at the corners C, each less its mean: deviation, 4 shares
    if len(C) < 4: return [NAN] * 5
    C = C[rng.permutation(len(C))[:most]]; h = np.hanning(w + 1)[:w]; W = h[:, None, None] * h[None, :, None] * h[None, None]; f = np.fft.fftfreq(w); k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + np.fft.rfftfreq(w)[None, None] ** 2); P = 0; s = 0
    for c in C: x = v[tuple(slice(a, a + w) for a in c)].astype(np.float32); x = x - x.mean(); s += x.var(); P = P + abs(np.fft.rfftn(x * W)) ** 2
    b = np.array([P[(k > a) & (k <= a + .125)].mean() for a in (0, .125, .25, .375)]); return [float((s / len(C)) ** .5)] + [float(x) for x in b / b.sum()]
def windows(m, w, share):   # corners of the w^3 windows (on their own grid) at least `share` of which is m
    d = down(m, w); return np.argwhere(d >= share) * w
def shape(R, g, gu, k, um, v, D, Q, N, a, c, T, air, P, gi, rng):   # spacing, bending, contact, the two layers
    t = np.arange(-24, 24.01, .5, np.float32); L = np.mean([samp(g, Q[:, None] + t[None, :, None] * N[:, None] + (i * a + j * c)[:, None]) for i in (-3, 0, 3) for j in (-3, 0, 3)], 0); inb = ((Q[:, None] + t[None, :, None] * N[:, None] >= 0) & (Q[:, None] + t[None, :, None] * N[:, None] <= np.array(g.shape) - 1)).all(2); B = L >= T; rp, ra, sp, seam, near = [], [], [], [], np.full(len(L), np.nan); Ls = nd.gaussian_filter1d(L, 1.6, axis=1); mid = len(t) // 2
    for i, (b, x, f) in enumerate(zip(B, Ls, inb)):
        e = np.flatnonzero(b[1:] != b[:-1])
        for p, r in zip(e[:-1], e[1:]):
            if f[p] and f[r]: (rp if b[p + 1] else ra).append((r - p) / 2)
        m = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > T)) + 1; last = None
        for j in m:
            if not f[j]: continue
            if last is not None and j - last < 6:
                if x[j] > x[last]: last = j
                continue
            if last is not None:
                z = x[last:j].min() > T + .5 * (min(x[j], x[last]) - T); sp.append((j - last) / 2); seam.append(z)
                if last <= mid + 2 and j > mid + 2: near[i] = z
            last = j
    sp = np.array(sp); R |= dict(zip(("p_10", "p_50", "p_90"), [a * gu for a in pct(sp, [10, 50, 90])])); R |= dict(zip(("run_50", "run_90"), [a * gu for a in pct(rp, [50, 90])])); R |= dict(zip(("air_50", "air_90"), [a * gu for a in pct(ra, [50, 90])]))
    R["fused"] = float(np.mean(np.array(rp) > 1.8 * np.median(sp))) if len(sp) > 50 and len(rp) > 50 else NAN; R["seamless"] = float(np.mean(seam)) if len(seam) > 50 else NAN
    for nm, e in (("bz", a), ("bs", c)): M, w = D(Q + 120 / gu * e); f = w > .5; R |= dict(zip((nm + "_50", nm + "_90"), pct(np.arccos(np.clip(abs((N * M).sum(1)), 0, 1))[f] / .12, [50, 90])))
    M, w = D(Q + 60 / gu * c); R["crink"] = float(np.degrees(np.median(np.arccos(np.clip(abs((N * M).sum(1)), 0, 1))[w > .5])))
    # how far contact goes on: the same flag (this ridge and the next outwards: no air between) at places further along the sheet
    f0 = np.isfinite(near); q0, n0, e0, y0 = Q[f0][:4000], N[f0][:4000], c[f0][:4000], near[f0][:4000]; pr = []
    if len(q0) > 500 and .02 < y0.mean() < .98:
        def flag(q, nn):
            x = nd.gaussian_filter1d(samp(g, q[:, None] + t[None, :, None] * nn[:, None]), 1.6, axis=1); r = np.full(len(q), np.nan)
            for i, x_ in enumerate(x):
                m = np.flatnonzero((x_[1:-1] > x_[:-2]) & (x_[1:-1] >= x_[2:]) & (x_[1:-1] > T)) + 1; i0 = m[abs(m - mid) <= 8]; 
                if not len(i0): continue
                j0 = i0[np.argmin(abs(i0 - mid))]; j1 = m[m >= j0 + 6]
                if len(j1): r[i] = x_[j0:j1[0]].min() > T + .5 * (min(x_[j0], x_[j1[0]]) - T)
            return r
        q, nn, e = q0.copy(), n0.copy(), e0.copy(); pr = [(0, 1.)]; b0 = flag(q, nn)
        for step in range(1, 13):
            for _ in range(2): q = q + 2 * e; m, _w = D(q); m = m * np.sign((m * nn).sum(1) + 1e-9)[:, None]; nn = m; e = e - (e * nn).sum(1)[:, None] * nn; e /= np.linalg.norm(e, axis=1)[:, None] + 1e-9
            b1 = flag(q, nn); f = np.isfinite(b0) & np.isfinite(b1) & ((q > 4) & (q < np.array(g.shape) - 4)).all(1)
            if f.sum() < 200: break
            pr.append((step * 4 * gu, float(np.corrcoef(b0[f], b1[f])[0, 1])))
        z = next((i for i, x in enumerate(pr) if x[1] < np.exp(-1)), None); R["touch_len"] = NAN if z is None and len(pr) < 12 else pr[-1][0] if z is None else float(np.interp(-np.exp(-1), [-pr[z - 1][1], -pr[z][1]], [pr[z - 1][0], pr[z][0]]))
    # the two layers: which way the fibres run, along the normal
    if um > 3: return   # (coarser voxels do not show the direction: there it came out at 180 - 200 um whatever the scroll)
    F = Dirs(v, 2.); i = rng.permutation(len(Q))[:3000]; at, ct = a[i], c[i]; X = (Q[i] + .5) * k - .5; t = np.arange(-300, 300.1, 6, np.float32) / um; O, G = 0, 0; NN = N[i]
    for y in (-25, 0, 25):
        for x in (-25, 0, 25):
            p = X[:, None] + t[None, :, None] * NN[:, None] + ((y * at + x * ct) / um)[:, None]; _, V = F.at(p.reshape(-1, 3)); e = V[:, :, 0].reshape(p.shape); O = O + ((e * ct[:, None]).sum(2) ** 2 - (e * at[:, None]).sum(2) ** 2) / 9; G = G + samp(v, p) / 9
    f = ((X[:, None] + t[None, :, None] * NN[:, None] >= 4) & (X[:, None] + t[None, :, None] * NN[:, None] <= np.array(v.shape) - 5)).all(2); O = nd.gaussian_filter1d(O, 1., axis=1); st = (t[1] - t[0]) * um; TU, LR, LV = [], [], []
    for o, g_, f_ in zip(O, G, f):
        j = np.flatnonzero(f_ & (abs(o) > .15)); b = np.sign(o[j]); e = np.flatnonzero(b[1:] != b[:-1]); z = (j[e] + j[e + 1]) / 2; lay = np.diff(z); TU += list((lay[1:] + lay[:-1]) * st)
        for q0_, q1_, s_ in zip(z[:-1], z[1:], b[e[:-1] + 1]): (LR if s_ > 0 else LV).append(st * float((g_[int(np.ceil(q0_)):int(q1_) + 1] > (air + P) / 2).sum()))
    R |= dict(zip(("t_10", "t_50", "t_90"), pct(TU, [10, 50, 90]))) | dict(l_round=middle(LR), l_along=middle(LV), l_n=len(TU))
def parting(v, um, T, ins, rng, most=1500, steps=40):   # pieces of papyrus followed along the sheet, 10 um a step: where they split, join and end
    k = max(1, round(4.8 / um)); g = v if k == 1 else down(v, k); gu = um * k; gi = ins if k == 1 else down(ins, k) > .99; D = Dirs(g, 1.25 if gu > 7 else 2., 1.2); R = {}; t = np.arange(-150, 150.1, 3, np.float32) / gu; mid = len(t) // 2; ds = 10 / gu; box = np.array(g.shape) - 1; lim = int(160 / gu)
    m = (g >= T) & gi; Q = np.argwhere(m[(slice(lim, -lim),) * 3]) + lim
    if len(Q) < 1000: return R
    def pieces(P, N, lat):   # the papyrus along the normals: starts and ends of runs, by line; air under 6 um and papyrus under 9 um do not count
        x = np.mean([samp(g, P[:, None] + t[None, :, None] * N[:, None] + (e * 5 / gu * lat)[:, None]) for e in (-1, 0, 1)], 0) >= T
        pad = np.pad(x, ((0, 0), (1, 1))); e = np.diff(pad.astype(np.int8), axis=1); return [(a[b - a >= 3], b[b - a >= 3]) for a, b in ((np.flatnonzero(r > 0), np.flatnonzero(r < 0)) for r in e)]
    for nm, ax in (("s", 1), ("z", 0)):
        P = Q[rng.integers(0, len(Q), most)].astype(np.float32); N, coh = D(P); f = coh > .5; P, N = P[f], N[f]; e = tang(N)[ax] * rng.choice([-1, 1], len(P))[:, None]; was = None; on = np.ones(len(P), bool); path = thin = split = join = end = tj = gapn = gapo = 0; w = []
        for s in range(steps + 1):
            lat = np.cross(N, e); L = pieces(P, N, lat); now = [None] * len(P)
            for i in np.flatnonzero(on):
                a, b = L[i]
                if s == 0:
                    j = np.flatnonzero((a <= mid) & (b > mid))
                    if len(j): now[i] = (a, b, j[0], b[j[0]] - a[j[0]])
                    else: on[i] = False
                    continue
                pa, pb, pj, pw = was[i]; path += 10; thin += 10 * (pw * 3 < 60); q0, q1 = pa[pj] - sh[i], pb[pj] - sh[i]; ov = np.minimum(b, q1) - np.maximum(a, q0); j = np.flatnonzero(ov >= 3)
                if not len(j): end += 1; on[i] = False; continue
                split += len(j) - 1; j = j[np.argmax(ov[j])]; o2 = np.minimum(b[j], pb - sh[i]) - np.maximum(a[j], pa - sh[i]); nj = int((o2 >= 3).sum()) - 1; join += max(nj, 0); now[i] = (a, b, j, b[j] - a[j]); w.append(3. * (b[j] - a[j]))
                if pw * 3 < 60 and (b[j] - a[j]) * 3 >= 60: tj += 1
            c = np.array([(x[0][x[2]] + x[1][x[2]]) / 2 - mid if x else 0 for x in now]); sh = c; was = now; P = P + (c * 3 / gu)[:, None] * N + ds * e; on &= ((P > 4) & (P < box - 4)).all(1); q = np.clip(np.rint(P).astype(int), 0, box); on &= gi[tuple(q.T)]
            M, _c = D(P); M = M * np.sign((M * N).sum(1) + 1e-9)[:, None]; N = M; e = e - (e * N).sum(1)[:, None] * N; e /= np.linalg.norm(e, axis=1)[:, None] + 1e-9
        if path > 5000: R |= {"pt_split_" + nm: 1e3 * split / path, "pt_join_" + nm: 1e3 * join / path, "pt_end_" + nm: 1e3 * end / path, "pt_thin_" + nm: thin / path, "pt_len_" + nm: thin / max(tj + end, 1), "pt_w_" + nm: float(np.median(w)), "pt_w90_" + nm: float(np.percentile(w, 90))}
    return R
def measure(d, side=384, n=20000, look=False):
    U, um = boxof(d); s = [slice((a - min(a, side)) // 2, (a - min(a, side)) // 2 + min(a, side)) for a in U.shape]; u = np.array(U[tuple(s)]); rng = np.random.default_rng(1); R = {"um": um}
    v = u.astype(np.float32); ins = u > 0; h = np.bincount(u[ins], minlength=256).astype(float); T = otsu(h); pap = nd.gaussian_filter(v, .7) >= T; far = nd.maximum_filter(pap, 7) == 0
    far &= nd.binary_erosion(ins, iterations=2); P = middle(v[pap][::7]); air = middle(v[far][::3]) if far.sum() > 3000 else middle(v[ins & (u < T)][::3]); R |= dict(cut=T, air=air, pap=P, bright=1000 * float((u > P + 1.5 * (P - air)).mean()) / max(float(pap.mean()), 1e-6))
    b = [np.array_split(np.arange(k), 4) for k in u.shape]; q = [middle(v[z[0]:z[-1] + 1, y[0]:y[-1] + 1, x[0]:x[-1] + 1][pap[z[0]:z[-1] + 1, y[0]:y[-1] + 1, x[0]:x[-1] + 1]][::11]) for z in b[0] for y in b[1] for x in b[2]]; R["drift"] = float(np.nanstd(q))
    A = windows(far, 16, 1); R |= dict(zip(("n_air", "a1", "a2", "a3", "a4"), bands(v, A, 16, rng))); c = []   # columns of 64 slices
    for y, x in {(a[1], a[2]) for a in A}:
        f = far[:, y:y + 16, x:x + 16].all((1, 2)); z = 0
        while z + 64 <= len(f):
            if f[z:z + 64].all(): w = v[z:z + 64, y:y + 16, x:x + 16]; m = [w[i::2].mean(0) for i in (0, 1)]; w8 = [w[i * 8:i * 8 + 8].mean(0) for i in range(8)]; w8 = [k - k.mean() for k in w8]; c.append(np.mean([(w8[i] * w8[j]).mean() for i in range(8) for j in range(i + 2, 8)])); z += 64
            else: z += 16
    R["n_col"] = float(np.sign(np.mean(c)) * abs(np.mean(c)) ** .5) if len(c) >= 4 else NAN   # (what far slices of a column share)
    R |= dict(zip(("p_sd", "p1", "p2", "p3", "p4"), bands(v, windows(pap, 16, .9), 16, rng)))
    e = v[nd.minimum_filter(pap, 3)][::13]; R |= dict(zip(("in_10", "in_90"), pct(e, [10, 90])))
    # shape, at about 9.6 um
    k = max(1, round(9.6 / um)); g = v if k == 1 else down(v, k); gu = um * k; gi = ins if k == 1 else down(ins, k) > .99; D = Dirs(g); lim = 14 if min(g.shape) < 200 else 26; pg = (g >= T) & gi; Q = np.argwhere(pg[(slice(lim, -lim),) * 3]) + lim; R["void"] = 1 - float(pg.sum() / max(gi.sum(), 1))
    if len(Q) < 1000: return R
    Q = Q[rng.integers(0, len(Q), n)].astype(np.float32); N, coh = D(Q); ok = coh > .5; R["coh"] = float(ok.mean()); Q, N = Q[ok], N[ok]; lean = np.degrees(np.arcsin(np.clip(abs(N[:, 0]), 0, 1))); R |= dict(zip(("lean_10", "lean_50", "lean_90"), pct(lean, [10, 50, 90])))
    a, c = tang(N); x = (Q + .5) * k - .5; deep = nd.minimum_filter(pap, 3); q = np.rint(x).astype(int); f = deep[tuple(q.T)]; x, y = x[f], N[f]; w = np.cross(y, rng.normal(size=y.shape)); w /= np.linalg.norm(w, axis=1)[:, None]; o = samp(v, x); wide = 80 / um; near = (10 if um < 3 else 20) / um
    def far_(e, l): b = samp(v, x + e * l); return float(np.mean((b - o)[b >= T] ** 2)) ** .5 if (b >= T).sum() > 300 else NAN
    R |= dict(tx_t=far_(w, near) / far_(w, wide), tx_n=far_(y, near) / far_(y, wide))
    if not look: shape(R, g, gu, k, um, v, D, Q, N, a, c, T, air, P, gi, rng); R |= parting(v, um, T, ins, np.random.default_rng(2))
    # faces and loose sheets, on the voxels as they are
    X = (Q[: min(len(Q), 12000)] + .5) * k - .5; NN, a, c = N[:len(X)], a[:len(X)], c[:len(X)]; hw = min(int(300 / um), 60 if um > 5 else 125); t = np.arange(-hw, hw + .01, .5, np.float32); lat = [(i * 10 / um, j * 10 / um) for i in (-1, 0, 1) for j in (-1, 0, 1)] if um < 5 else [(0, 0)]
    pos = X[:, None] + t[None, :, None] * NN[:, None]; inb = ((pos >= 0) & (pos <= np.array(u.shape) - 1)).all(2); one = samp(v, pos); L = np.mean([samp(v, pos + i * a[:, None] + j * c[:, None]) for i, j in lat], 0) if len(lat) > 1 else one; open_ = np.where(ins, 0, 1).astype(np.float32); out = samp(open_, pos, 0) > 0; half = (air + P) / 2; B = nd.gaussian_filter1d(L, 1.2, axis=1) > half
    gap = int(round(20 / um)); need = int(round(120 / um)); E, S = [], []
    if gap: B = nd.binary_closing(np.pad(B, ((0, 0), (gap, gap)), mode="edge"), np.ones((1, 2 * gap + 1), bool))[:, gap:-gap]   # (a sheet's own hollows, up to 20 um, are the sheet)
    for i in range(len(L)):
        if not (inb[i].all() and not out[i].any()): pass
        e = np.flatnonzero(B[i, 1:] != B[i, :-1]); m0 = len(t) // 2
        lo = e[e < m0]; hi = e[e >= m0]
        if not B[i, m0] or not len(lo) or not len(hi): continue
        lo, hi = lo[-1], hi[0]; f = inb[i] & ~out[i]; l0 = lo - need >= 0 and not B[i, lo - need:lo + 1].any() and f[lo - need:lo].all(); h0 = hi + 1 + need < len(t) and not B[i, hi + 1:hi + 1 + need].any() and f[hi:hi + need].all()
        if l0 and h0: S.append((i, lo + .5, hi + .5))
        for side_, good, w0 in ((1, lo - 17 >= 0 and not B[i, lo - 17:lo + 1].any() and f[max(lo - 17, 0):lo].all() and hi - lo > 18, lo), (-1, hi + 18 < len(t) and not B[i, hi + 1:hi + 18].any() and f[hi:hi + 18].all() and hi - lo > 18, hi + 1)):
            if not good: continue
            j = w0 + side_ * np.arange(-18, 19)
            if j.min() < 0 or j.max() >= len(t): continue
            x = one[i, j]; r = np.flatnonzero((x[12:25] < half) & (x[13:26] >= half))
            if len(r): r0 = 12 + r[np.argmin(abs(r - 6))]; z = r0 + (half - x[r0]) / (x[r0 + 1] - x[r0]); E.append(np.interp(z + np.arange(-12, 13), np.arange(37), x))
    if len(E) >= 100:
        E = np.mean(E, 0); pl = E[-5:].mean(); q = (E - E[:4].mean()) / max(pl - E[:4].mean(), 1); m = 12; fine = np.linspace(-6, 6, 481); y = np.interp(fine, (np.arange(25) - 12) / 2, q); i0 = 240; lo = i0 - np.argmax(y[i0::-1] < .1); hi = i0 + np.argmax(y[i0:] > .9); R |= dict(e_wide=float(fine[hi] - fine[lo]), e_dip=float(-y[:i0].min()), e_over=float(y[i0:].max() - 1), e_n=int(1))
    R["s_n"] = len(S)
    if len(S) >= 30:
        w = np.array([(b - a_) / 2 * um for _, a_, b in S]); R |= dict(zip(("s_10", "s_50", "s_90"), pct(w, [10, 50, 90], 30))); z = np.array([np.interp(np.linspace(a_, b, 21), np.arange(len(t)), L[i]) for i, a_, b in S]); m = z.mean(0); R["s_mid"] = float(m[9:12].mean() / ((m[4:7].mean() + m[14:17].mean()) / 2)); R["prof"] = [round(float(x), 1) for x in m]
        if um < 3:   # which way the fibres run, by depth (1: round the scroll, -1: along it): the direction in which the grey changes least, over 100 um of the sheet
            F = Dirs(v, 2.); fr = np.linspace(.1, .9, 15); I = np.array([i for i, _, _ in S]); O = []; r = np.arange(-2, 3) * 25 / um
            for f in fr:
                p = np.array([X[i] + np.interp(a_ + f * (b - a_), np.arange(len(t)), t) * NN[i] for i, a_, b in S]); q = 0
                for y in r:
                    for x in r: _, V = F.at((p + y * a[I] + x * c[I]).astype(np.float32)); q = q + (V[:, :, 0] * c[I]).sum(1) ** 2 - (V[:, :, 0] * a[I]).sum(1) ** 2
                O.append(q / 25)
            O = np.array(O).T; np.save(d + '/O.npy', O) if os.environ.get('DBG') else 0; p, q = O[:, :3].mean(1), O[:, -3:].mean(1); two = (p * q < 0) & (np.minimum(abs(p), abs(q)) > .1); one_ = (p * q > 0) & (np.minimum(abs(p), abs(q)) > .1); R["s_two"] = float(two.sum() / max(two.sum() + one_.sum(), 1)); R["t_two"] = middle(w[two]); R["s_one"] = middle(w[one_]); at = []
            for o in O[two]: o = nd.gaussian_filter1d(o, 1) * np.sign(o[:3].mean()); j = np.argmax(o < 0); at.append(np.interp(0, [-o[j - 1], -o[j]], [fr[j - 1], fr[j]]) if j else fr[0])
            R["seam"] = middle(np.minimum(at, 1 - np.array(at))) if len(at) else NAN; R["n_two"] = int(two.sum())
    return R
KEYS = "air pap in_10 in_90 cut bright drift n_air a1 a2 a3 a4 n_col p_sd p1 p2 p3 p4 tx_t tx_n e_wide e_dip e_over s_n s_10 s_50 s_90 s_mid s_two t_two s_one seam t_10 t_50 t_90 l_round l_along p_10 p_50 p_90 run_50 run_90 air_50 air_90 void fused seamless touch_len lean_10 lean_50 lean_90 bz_50 bz_90 bs_50 bs_90 crink coh pt_split_s pt_join_s pt_end_s pt_thin_s pt_len_s pt_w_s pt_w90_s pt_split_z pt_join_z pt_end_z pt_thin_z pt_len_z pt_w_z pt_w90_z".split()
def show(R):
    nm = list(R); w = max(map(len, nm)) + 1
    for g in ("um air pap in_10 in_90 cut bright drift n_air a1 a2 a3 a4 n_col p_sd p1 p2 p3 p4 tx_t tx_n e_wide e_dip e_over", "s_n s_10 s_50 s_90 s_mid s_two t_two s_one seam t_10 t_50 t_90 l_round l_along p_10 p_50 p_90 run_50 run_90 air_50 air_90 void fused seamless touch_len", "lean_10 lean_50 lean_90 bz_50 bz_90 bs_50 bs_90 crink coh", "pt_split_s pt_join_s pt_end_s pt_thin_s pt_len_s pt_w_s pt_w90_s pt_split_z pt_join_z pt_end_z pt_thin_z pt_len_z pt_w_z pt_w90_z"):
        print(" " * w + "".join(f"{k:>10s}" for k in g.split())); [print(f"{n:{w}s}" + "".join(f"{R[n].get(k, NAN):10.3g}" for k in g.split())) for n in nm]
def main():
    A = sys.argv[1:]; op = lambda k, d: A.pop(A.index(k) + 1) if k in A else d; js, side, n = op("--json", None), int(op("--side", 384)), int(op("--n", 20000)); cmp_ = "--compare" in A; look = "--look" in A; A = [a for a in A if not a.startswith("--")]
    if not A: sys.exit(__doc__)
    if cmp_:
        X, Y = (json.load(open(f)) for f in A[:2]); print(f"{'':10s}{'first: 10 %':>12s}{'middle':>10s}{'90 %':>10s}{'second':>10s}  apart, in the first's own spreads")
        for k in KEYS:
            x, y = (np.array([r.get(k, NAN) for r in Z.values()], float) for Z in (X, Y)); x, y = x[np.isfinite(x)], y[np.isfinite(y)]
            if len(x) and len(y): lo, m, hi = np.percentile(x, [10, 50, 90]); print(f"{k:10s}{lo:12.3g}{m:10.3g}{hi:10.3g}{np.median(y):10.3g}  {(np.median(y) - m) / max((hi - lo) / 2.56, .03 * abs(m), 1e-9):+.1f}")
        return
    R = {}
    for a in A:
        a = a.rstrip("/\\"); R[os.path.basename(a)] = r = measure(a, side, n, look); print(os.path.basename(a), "done", flush=True, file=sys.stderr)
        if js: json.dump(R, open(js, "w"))
    show(R)
if __name__ == "__main__": main()
