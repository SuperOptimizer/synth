"""paintsay.py ways LIST OUT.npz          ways that stay in one sheet of drawn boxes, by their labels (ph.f32): 120 voxels along the scroll or round it, some 100 a box, and from the middle of each the place two sheets on
paintsay.py say WAYS.npz SET SET ..      what nets make of the same boxes in another look (docs/painter.md, "The second painter"). SET: a folder with list.txt (box folders in the order of LIST: ct.u8) and t/NET/tNNNNNNN.bin, a net's
                                         turns on the middle 192^3 of each (wsm tiles or cube tiles). The first SET is the drawing, the others are set against it on the same ways. NETS: the nets, by a blank
paintsay.py selftest

For each set and net, in solid places (the fainter of the two seams over .47 of the way from air to papyrus in the DRAWING, by ladder's rule) and in loose ones:
  one    the net's turns between a way's two ends, where the labels have none: wrong over half a turn, after one factor for the set that brings the net's spacing to the labels' (equal turns)
  two    the net's turns from the middle to the place two sheets on: wrong if more than half a turn off two. No factor: a sheet too many, one too few, or a net that has lost count
  moved  (sets after the first) where the net puts the same place's turn in the drawing and in this look, one start and one way round a box: share over a quarter and over half a turn: sheets the painter moved, or that the net no longer finds
and of the picture: lead, ways on which the layers of fibres (the direction the grey changes most) lead off the sheet by over half a turn; still, solid ways that are solid in this look too.
Errors: rolls drawn anew (the number after _s in a box's name), else boxes. No net is trained here, and no real scan is read."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import os, re, sys, numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter, map_coordinates
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import Dirs
H, N = 96, 192; NETS = os.environ.get("NETS", "v3 blurm-1 proof-1").split(); NP = int(os.environ.get("NP", 4))
def at(v, x, **k): return map_coordinates(v, (x.reshape(-1, 3) / 2 - .25).T, order=1, mode=k.get("mode", "nearest"), cval=np.nan).reshape(x.shape[:-1])
def middle(v, m, w): o = [(n - w) // 2 for n in m]; return v.reshape(m)[tuple(slice(a, a + w) for a in o)]
def size(d): return [int(x) for x in next(l for l in boxes.lines(d) if l.startswith("n ")).split()[1:4]]
def pic(d): return middle(np.fromfile(d + "/ct.u8", "u1"), size(d), N).astype("f4")
def tile(p): return gaussian_filter(np.fromfile(p, np.uint8)[:2 * H ** 3].view("<i2").reshape(H, H, H) / np.float32(2048), .7)
def grad(v, q): return np.stack([(at(v, q + 2 * e, mode="constant") - at(v, q - 2 * e, mode="constant")) / 4 for e in np.eye(3)], -1)
def ways(d, most=110):
    ph = middle(np.fromfile(d + "/ph.f32", "<f4"), [x // 2 for x in size(d)], H); rng = np.random.default_rng(7); c = np.argwhere(np.isfinite(ph) & (abs(ph - np.rint(ph)) < .25)); out = []
    if len(c) < 3000: return np.zeros((0, 22, 3), "f4")
    c = c[rng.permutation(len(c))[:6000]] * 2. + .5; c = c[((c > 9) & (c < N - 10)).all(1)]; f = lambda q: at(ph, q, mode="constant")
    for V in (True, False):
        p = c[V::2]; t0 = f(p); g = grad(ph, p); k = np.isfinite(t0) & np.isfinite(g).all(1) & (np.linalg.norm(np.nan_to_num(g), axis=1) > 1 / 80) & (np.linalg.norm(np.nan_to_num(g), axis=1) < 1 / 5); p, t0, g = p[k], t0[k], g[k]; n = g / np.linalg.norm(g, axis=1, keepdims=True); u = np.array([1., 0, 0]) - n[:, :1] * n; k = np.linalg.norm(u, axis=1) > .5; p, t0, n, u = p[k], t0[k], n[k], u[k]; u /= np.linalg.norm(u, axis=1, keepdims=True)
        if not V: u = np.cross(n, u)
        P = [p]; ok = np.ones(len(p), bool); q = p
        for _ in range(20):
            q = q + 6 * u
            for _ in range(3): g = grad(ph, q); s = (g * g).sum(1, keepdims=True); m = np.clip(f(q) - t0, -.3, .3)[:, None] * g / np.maximum(s, 1e-5); l = np.linalg.norm(m, axis=1, keepdims=True); q = q - m * np.minimum(1, 3 / np.maximum(l, 1e-6))
            ok &= np.isfinite(q).all(1) & (abs(f(q) - t0) < .08) & ((q >= 8) & (q <= N - 9)).all(1); q = np.where(ok[:, None], q, P[-1]); g = np.nan_to_num(grad(ph, q)); u = u - (u * g).sum(1, keepdims=True) / np.maximum((g * g).sum(1, keepdims=True), 1e-9) * g; u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9); P.append(q)
        P = np.stack(P, 1); m = P[:, 10]; x = np.full_like(m, np.nan); live = ok.copy(); q = m.copy()   # two sheets on, along the slope
        for _ in range(140):
            g = grad(ph, q); l = np.linalg.norm(g, axis=1, keepdims=True); live &= np.isfinite(l[:, 0]) & (l[:, 0] > 1 / 100) & (l[:, 0] < 1 / 3); q = np.where(live[:, None], q + np.nan_to_num(g / np.maximum(l, 1e-9)), q); t = f(q) - t0; hit = live & (t >= 2); x[hit & (t < 2.2)] = q[hit & (t < 2.2)]; live &= ~hit & ((q > 4) & (q < N - 5)).all(1)
        k = np.flatnonzero(ok)[:most // 2]; out.append(np.concatenate([P[k], x[k][:, None]], 1))
    return np.concatenate(out).astype("f4")
def look(a):   # of a picture on given ways: the fainter seam, and how far the layers lead off, voxels
    d, f = a; g = pic(d); D = Dirs(g); f = f[:, :21].astype(float); s = g[::2, ::2, ::2]; lo, hi = np.percentile(s[s > 0], (3, 90)) if (s > 0).any() else (0, 1); off = np.arange(-1.1, 1.11, .1) * 16
    if not len(f): return np.zeros((0, 2))
    nf = D(f.reshape(-1, 3))[0].reshape(f.shape); w = (map_coordinates(g, np.clip(f[:, :, None] + off[None, None, :, None] * nf[:, :, None], 0, N - 1).reshape(-1, 3).T, order=1).reshape(len(f), 21, -1) - lo) / max(hi - lo, 1e-6); side = np.stack([w[:, :, off < -4.8].min(2), w[:, :, off > 4.8].min(2)], 2).mean(1).max(1)
    T = np.zeros((len(f) * 21, 3, 3), "f4"); sg = np.sqrt(100 - 2.5 ** 2) / 2
    for (x, y), v in D.J.items(): T[:, x, y] = T[:, y, x] = map_coordinates(gaussian_filter(v, sg), (f.reshape(-1, 3) / 2 - .25).T, order=1, mode="nearest")
    M = np.linalg.eigh(T)[1][:, :, 2].reshape(f.shape)
    for k in range(1, 21): M[:, k] *= np.sign((M[:, k] * M[:, k - 1]).sum(1, keepdims=True) + 1e-9)
    return np.stack([side, abs(((f[:, 1:] - f[:, :-1]) * (M[:, 1:] + M[:, :-1]) / 2).sum((1, 2)))], 1)
def read(a):   # a net's turns on the ways: along, two on, 8 voxels to either side of the middle; and its turns at the middle and the start
    p, q, f = a; T = tile(p); ph = q; c = f[:, 10].astype(float); g = grad(ph, c); n = np.nan_to_num(g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)); x = np.nan_to_num(f[:, 21].astype(float), nan=0.)
    ac = at(T, c + 8 * n) - at(T, c - 8 * n); tr = at(ph, c + 8 * n) - at(ph, c - 8 * n); s = np.sign(np.nansum(ac * np.sign(np.nan_to_num(tr)))) or 1.; r = [at(T, f[:, 20].astype(float)) - at(T, f[:, 0].astype(float)), s * (at(T, x) - at(T, c)), s * ac, tr, s * at(T, c), s * at(T, f[:, 0].astype(float))]; r[1] = np.where(np.isfinite(f[:, 21, 0]), r[1], np.nan); return np.stack(r, 1)
def phs(d): return middle(np.fromfile(d + "/ph.f32", "<f4"), [x // 2 for x in size(d)], H)
def boot(v, g, rng):
    u = np.unique(g); z = np.array([[np.nansum(v[g == i]), np.isfinite(v[g == i]).sum()] for i in u], float); r = z[rng.integers(0, len(u), (2000, len(u)))].sum(1); return f"{100 * np.nanmean(v):5.1f} +- {100 * np.nanstd(r[:, 0] / np.maximum(r[:, 1], 1)):3.1f}" if np.isfinite(v).any() else "    -       "
def say(W, sets):
    Z = np.load(W); F, B, L = Z["pts"], Z["box"], [str(x) for x in Z["names"]]; roll = np.array([(re.search(r"_s(\d+)", os.path.basename(n)) or re.search(r"(.*)", str(i))).group(1) for i, n in enumerate(L)])[B]; rng = np.random.default_rng(1); R = {}
    with Pool(NP) as p:
        for S in sets:
            D = open(S + "/list.txt").read().split(); assert len(D) == len(L), (S, len(D), len(L)); R[S, "pic"] = np.concatenate(p.map(look, [(d, F[B == i]) for i, d in enumerate(D)], 1)); PH = [phs(d) for d in L] if S == sets[0] else PH
            for n in NETS:
                if os.path.exists(f"{S}/t/{n}/t{0:07d}.bin"): R[S, n] = np.concatenate(p.map(read, [(f"{S}/t/{n}/t{i:07d}.bin", PH[i], F[B == i]) for i in range(len(L))], 1))
    E = {}; ph0 = np.nanmedian(np.abs(R[sets[0], NETS[0]][:, 3])); solid = R[sets[0], "pic"][:, 0] > .47
    for S in sets:
        print(f"== {os.path.basename(S.rstrip('/'))}"); lead = (R[S, "pic"][:, 1] / 16 * np.maximum(np.nan_to_num(np.abs(R[sets[0], NETS[0]][:, 3]), nan=.5), .5) > .5).astype(float)
        for nm, q in (("solid", solid), ("loose", ~solid)):
            if q.any(): print(f"  {nm}: {q.sum()} ways, layers lead off {boot(lead[q], roll[q], rng)} %, solid in this look {100 * (R[S, 'pic'][q, 0] > .47).mean():.0f} %, fainter seam {np.median(R[S, 'pic'][q, 0]):.2f}")
        for n in NETS:
            if (S, n) not in R: continue
            r = R[S, n]; k = np.nanmedian(np.abs(r[:, 2])) / ph0; one = (abs(r[:, 0] / k) > .5).astype(float); two = np.where(np.isfinite(r[:, 1]), (abs(r[:, 1] - 2) > .5).astype(float), np.nan); E[S, n] = one, two; t = f"  {n:9s} turns {k:.2f}"
            mv = None
            if S != sets[0] and (sets[0], n) in R:
                a = r[:, 4] - R[sets[0], n][:, 4]; e = np.zeros(len(a))
                for b in np.unique(B): i = B == b; z = np.exp(2j * np.pi * a[i]); e[i] = abs(np.angle(z * np.exp(-1j * np.angle(z.sum())))) / 2 / np.pi
                mv = e
            for nm, q in ((a, b) for a, b in (("solid", solid), ("loose", ~solid)) if b.any()):
                t += f" | {nm}: one {boot(one[q], roll[q], rng)}"
                if S != sets[0] and (sets[0], n) in E: t += f" ({boot(one[q] - E[sets[0], n][0][q], roll[q], rng)})"
                t += f", two {boot(two[q], roll[q], rng)}"
                if S != sets[0] and (sets[0], n) in E: t += f" ({boot(two[q] - E[sets[0], n][1][q], roll[q], rng)})"
                if mv is not None: t += f", moved over a quarter {100 * (mv[q] > .25).mean():.1f}"
            print(t, flush=True)
    return R
def selftest():
    import tempfile, shutil; d = tempfile.mkdtemp(); g = np.stack(np.meshgrid(*[np.arange(H) * 2 + .5] * 3, indexing="ij")); T = (np.hypot(g[1] + 300, g[2] + 200) / 14 + .1 * np.sin(g[0] / 30)).astype("<f4"); L = []
    for s, bad in (("draw", 0), ("same", 0), ("extra", 1)):
        os.makedirs(f"{d}/{s}/t/net"); l = []
        for i in range(3):
            b = f"{d}/{s}/A_s20{i}_1"; os.makedirs(b); T.tofile(b + "/ph.f32"); f = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij")); p = np.hypot(f[1] + 300, f[2] + 200) / 14 + .1 * np.sin(f[0] / 30); np.clip(100 + 40 * np.cos(2 * np.pi * p), 1, 255).astype("u1").tofile(b + "/ct.u8"); open(b + "/box.txt", "w").write("um 9.6\nn 192 192 192\nscroll made\n"); l.append(b)
            q = -T + 3 * i + (1 / (1 + np.exp(-(g[0] - 96) / 6)) if bad else 0); np.concatenate([np.rint((q - q.mean()) * 2048).astype("<i2").ravel().view("u1"), np.ones(2 * H ** 3, "u1")]).tofile(f"{d}/{s}/t/net/t{i:07d}.bin")
        open(f"{d}/{s}/list.txt", "w").write("\n".join(l)); L.append(f"{d}/{s}")
    global NETS; NETS[:] = ["net"]; F = [ways(x) for x in open(L[0] + "/list.txt").read().split()]; np.savez(d + "/w.npz", pts=np.concatenate(F), box=np.repeat(np.arange(3), [len(x) for x in F]), names=np.array(open(L[0] + "/list.txt").read().split())); R = say(d + "/w.npz", L); w = np.concatenate(F)
    x = R[L[2], "net"]; up = abs(w[:, 20, 0] - w[:, 0, 0]) > 60; cross = up & ((w[:, 0, 0] < 70) & (w[:, 20, 0] > 122) | (w[:, 0, 0] > 122) & (w[:, 20, 0] < 70)); ok = len(w) > 150 and (abs(R[L[1], "net"][:, 0]) < .1).all() and np.nanmax(abs(R[L[1], "net"][:, 1] - 2)) < .25 and (abs(x[cross, 0]) > .5).mean() > .95 and cross.sum() > 10; shutil.rmtree(d); print("paintsay selftest", "ok" if ok else "FAILED", len(w), cross.sum()); sys.exit(not ok)
if __name__ == "__main__":
    A = sys.argv[1:]
    if A[:1] == ["selftest"]: selftest()
    if A[:1] == ["ways"] and len(A) == 3:
        L = open(A[1]).read().split()
        with Pool(NP) as p: F = p.map(ways, L, 1)
        np.savez(A[2], pts=np.concatenate(F), box=np.repeat(np.arange(len(L)), [len(x) for x in F]), names=np.array(L)); print(f"{sum(map(len, F))} ways in {sum(len(x) > 0 for x in F)} of {len(L)} boxes")
    elif A[:1] == ["say"] and len(A) > 2: say(A[1], A[2:])
    else: sys.exit(__doc__)
