"""rollflat.py: a made roll unrolled by its own surface: the flat windows that the ink nets read, cut from the boxes of a crushed roll's picture (docs/next.md, "From a text to a scroll").

  cut ROLL.scr LIST OUT.raw [--strip STRIP [--of ink] [--top MM] [--out MM]] [--from U,V --count NU,NV] [--most N] [--win 640]     LIST: a line a box, as rollvol reads it: LABELS [PICTURE]; only box.txt and ct.u8 are looked at
  check ROLL.scr LIST [--strip STRIP ..]                                                                                the same places asked of the boxes' labels instead: uv.f32 and w.f32, and ink.u8 if `rollink` has written it. --least .95: ends badly when less than that of the places is the sheet's own, or the ink is less like the strip

  put ROLL.scr LIST WAS.raw MADE.raw WINDOWS.tsv [--suffix .ink] [--rounds 4]                                            what was changed in flat windows goes back into the roll's picture: PICTURE.ink/ct.u8. WAS.raw and its WINDOWS.tsv from `cut`,
        MADE.raw the same windows as `sheet make --keep` gave them back. Only the sheet's own depth is changed (layers 9 to 18), so the neighbours stay. Each round lays down what is still missing when the picture is unrolled again
  --along z|y|x (cut, check): a window wherever the line through the middle of a box, along that axis, meets the sheet, outside first, instead of windows side by side; --turns A,B: each A'th of them from the B'th on

A window is 640 x 640 pixels (--win ROWS[xCOLUMNS]) of 9.362 um and 32 layers, papyrus first, the written face at layer 16, rows and columns as one reads (rollink's rule); then five maps: the strip's ink three times (61: blank, where no strip is given), the mask, 0: one piece as
`flat2d pack` and `sheetjudge.py read` take it. Windows lie side by side from (U, V) mm on the flat sheet; kept are those that the boxes hold to nine tenths. OUT.tsv: where each lies. Where the sheet is torn away the mask says 0."""
import os, sys
import numpy as np
from scipy.ndimage import map_coordinates as mc
P, Q, NL, FACE, PX = 640, 640, 32, 16, 9.362e-3   # a window's rows and columns
def opts(a):
    o, r, i = {}, [], 0
    while i < len(a):
        if a[i].startswith("--"): o[a[i][2:]] = a[i + 1]; i += 2
        else: r.append(a[i]); i += 1
    return r, o
class Roll:
    def __init__(s, f):
        b = open(f, "rb").read(); s.nu, s.nv = (int(v) for v in np.frombuffer(b, "<i8", 2, 16)); s.step, s.hand = np.frombuffer(b, "<f8", 2, 40); n = s.nu * s.nv; g = lambda off, k=1: np.frombuffer(b, "<f4", k * n, 256 + 4 * n * off).reshape((s.nu, s.nv) + ((k,) if k > 1 else ()))
        s.X, s.t, s.ply = g(0, 3).astype("f8"), g(3), g(5); s.q = np.frombuffer(b, "u1", n, 256 + 28 * n).reshape(s.nu, s.nv); s.L, s.V = (s.nu - 1) * s.step, (s.nv - 1) * s.step
    def window(s, u0, v0):   # a window's pixels: place of the written face, the way into the papyrus, and where papyrus is; (u0, v0): mm from the reader's left end and from the upper edge
        c, r = u0 + (np.arange(Q) + .5) * PX, v0 + (np.arange(P) + .5) * PX; u = (s.L - c) / s.step; v = ((s.V - r) if s.hand > 0 else r) / s.step
        i0, i1, j0, j1 = max(int(u.min()) - 4, 0), min(int(u.max()) + 6, s.nu), max(int(v.min()) - 4, 0), min(int(v.max()) + 6, s.nv); G = np.meshgrid(v - j0, u - i0, indexing="ij")[::-1]; X = s.X[i0:i1, j0:j1]
        at = lambda a, du=0, dv=0, k=3: mc(a, [G[0] + du, G[1] + dv], order=k, mode="nearest")
        x = np.stack([at(X[..., d]) for d in range(3)], -1); du = np.stack([at(X[..., d], .5) - at(X[..., d], -.5) for d in range(3)], -1); dv = np.stack([at(X[..., d], 0, .5) - at(X[..., d], 0, -.5) for d in range(3)], -1)
        n = -np.cross(du, dv) * s.hand; n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12; h = at(s.t[i0:i1, j0:j1] + s.ply[i0:i1, j0:j1], k=1) / 2   # (minus: the places are z y x, a left-handed order)
        q = s.q[np.clip((G[0] + i0).astype(int), 0, s.nu - 2), np.clip((G[1] + j0).astype(int), 0, s.nv - 2)]; return x - n * h[..., None], n, 2 * h, (q & (1 | 8)) == 0, np.stack([G[0] + i0, G[1] + j0], -1) * s.step
class Boxes:
    def __init__(s, f):
        s.b = []
        for l in open(f):
            w = l.split()
            if not w: continue
            t = dict(m.rstrip("\n").split(" ", 1) for m in open(w[0] + "/box.txt") if " " in m); um = float(t["um"]) * 1e-3; n = [int(v) for v in t["n"].split()]; s.b.append((w[0], w[-1], um, np.array([float(v) for v in t["org"].split()]), n))
    def read(s, x, name="ct.u8", pic=True, cell=1, k=1, dtype="u1", order=1):   # places [..][3] mm -> the picture there, nan outside all boxes
        o = np.full(x.shape[:-1] + ((k,) if k > 1 else ()), np.nan, "f4")
        for lab, p, um, org, n in s.b:
            y = (x - org) / (um * cell) - .5; m = [v // cell for v in n]; i = np.all((y >= 0) & (y <= np.array(m) - 1), -1) & (np.isnan(o) if k == 1 else np.isnan(o[..., 0]))
            if not i.any(): continue
            a = np.memmap((p if pic else lab) + "/" + name, dtype, "r", shape=tuple(m) + ((k,) if k > 1 else ())); c = y[i]; lo = np.floor(c.min(0)).astype(int); hi = np.ceil(c.max(0)).astype(int) + 1; z = np.asarray(a[tuple(slice(l, h) for l, h in zip(lo, hi))]).astype("f4"); g = (c - lo).T
            o[i] = mc(z, g, order=order) if k == 1 else np.stack([mc(z[..., d], g, order=order) for d in range(k)], -1)
        return o
def strip_of(o, roll):
    if "strip" not in o: return None
    t = dict(l.rstrip("\n").split(" ", 1) for l in open(o["strip"] + ".txt") if " " in l); um = float(t["um"]) * 1e-3; H, W = (int(v) for v in t["n"].split()); a = np.memmap(o["strip"] + "." + o.get("of", "ink"), "u1", "r", shape=(H, W)); top = float(o.get("top", (roll.V - H * um) / 2)); left = float(o.get("out", 0))
    def at(u0, v0):
        c, r = ((d + (np.arange(p) + .5) * PX - e) / um - .5 for d, e, p in ((u0, left, Q), (v0, top, P))); i, j = np.meshgrid(np.rint(r).astype(int), np.rint(c).astype(int), indexing="ij"); k = (i >= 0) & (j >= 0) & (i < H) & (j < W); m = np.zeros((P, Q), "u1"); m[k] = a[i[k], j[k]]; return m
    return at
def along(roll, B, o):   # where the line through the middle of each box, along z, y or x, meets the sheet: one window a turn, outside first
    d = "zyx".index(o["along"]); e = [c for c in range(3) if c != d]; R, done = [], set()
    for _, _, um, org, n in B.b:
        lo, hi = org, org + np.array(n) * um; m = (lo + hi) / 2
        if (k := tuple(np.round(m[e], 2))) in done: continue
        done.add(k); L = [(b[3][d], b[3][d] + b[4][d] * b[2]) for b in B.b if np.allclose((b[3] + np.array(b[4]) * b[2] / 2)[e], m[e], atol=.02)]; lo, hi = min(l[0] for l in L), max(l[1] for l in L)
        r = np.hypot(roll.X[..., e[0]] - m[e[0]], roll.X[..., e[1]] - m[e[1]]); I = np.argwhere((r < 1.5 * max(roll.step, .2)) & (roll.X[..., d] > lo) & (roll.X[..., d] < hi)); I = I[np.argsort(I[:, 0], kind="stable")]
        if not len(I): continue
        for g in np.split(I, np.flatnonzero(np.diff(I[:, 0]) * roll.step > 2) + 1)[::-1]: i, j = g[np.argmin(r[g[:, 0], g[:, 1]])]; v = j * roll.step; R.append((roll.L - i * roll.step - Q * PX / 2, (roll.V - v if roll.hand > 0 else v) - P * PX / 2))
    a, b = (int(x) for x in o.get("turns", "1,0").split(",")); return R[b::a]
def places(o, roll, B=None):
    if "along" in o: return along(roll, B, o)
    u, v = (float(x) for x in o.get("from", "0,0").split(",")); w, h = Q * PX, P * PX; nu, nv = (int(x) for x in o["count"].split(",")) if "count" in o else (int((roll.L - u) / w), int((roll.V - v) / h)); return [(u + i * w, v + j * h) for i in range(nu) for j in range(nv)]
def near(roll, B, u0, v0):   # does any box hold the window's middle? cheap, before anything is cut
    u, v = (roll.L - u0 - Q * PX / 2) / roll.step, v0 + P * PX / 2; v = (roll.V - v if roll.hand > 0 else v) / roll.step; x = roll.X[int(min(max(u, 0), roll.nu - 1)), int(min(max(v, 0), roll.nv - 1))]; return any(np.all((x > org) & (x < org + np.array(n) * um)) for _, _, um, org, n in B.b)
def cut(a, o):
    roll, B = Roll(a[0]), Boxes(a[1]); ink = strip_of(o, roll); T = []
    with open(a[2], "wb") as f:
        for u0, v0 in places(o, roll, B):
            if not near(roll, B, u0, v0): continue
            x, n, _, ok, _ = roll.window(u0, v0); V = np.stack([B.read(x + n * ((FACE - k) * PX)) for k in range(NL)], -1); k = np.isfinite(V).all(-1)
            if k.mean() < .9: continue
            V = np.where(k[..., None], np.clip(np.nan_to_num(V), 1, 255), 0); M = np.zeros((5, P, Q), "u1"); M[:3] = np.where(k & ok, ink(u0, v0) if ink else 61, 0); M[3] = np.where(k & ok, 2, 0); f.write(np.rint(V).astype("u1").tobytes()); f.write(M.tobytes()); T.append(f"{len(T)}\t{u0:.3f}\t{v0:.3f}\t{ok.mean():.3f}")
            if len(T) >= int(o.get("most", 1 << 30)): break
    open(a[2].rsplit(".", 1)[0] + ".tsv", "w").write("i\tleft_mm\ttop_mm\tpapyrus\n" + "\n".join(T) + "\n"); print(len(T), "windows")
def put(a, o):
    roll, B = Roll(a[0]), Boxes(a[1]); suf = o.get("suffix", ".ink"); n1 = P * Q * (NL + 5); T = [l.split("\t") for l in open(a[4])][1:]; W = np.memmap(a[2], "u1", "r").reshape(-1, n1); M = np.memmap(a[3], "u1", "r").reshape(-1, n1); assert len(W) == len(M) == len(T), "not the same windows"
    lay = np.clip(np.minimum(np.arange(NL) - 7.5, 19 - np.arange(NL)), 0, 1).astype("f4"); lay[lay < 1] *= .5; C = {}
    for lab, pic, um, org, n in B.b:
        os.makedirs(pic + suf, exist_ok=True); t = open((pic if os.path.exists(pic + "/box.txt") else lab) + "/box.txt").read(); open(pic + suf + "/box.txt", "w").write(t + "inked flat\n"); C[pic] = np.fromfile(pic + "/ct.u8", "u1").reshape(n).astype("f4")
    E = []
    for i, t in enumerate(T):
        D = (M[i, :P * Q * NL].reshape(P, Q, NL).astype("f4") - W[i, :P * Q * NL].reshape(P, Q, NL)) * (W[i, :P * Q * NL].reshape(P, Q, NL) > 0) * lay
        if not D.any(): continue
        x, nn, _, _, _ = roll.window(float(t[1]), float(t[2])); S = np.argwhere(np.pad(abs(D).max(-1) > 0, 1)); r0, r1, c0, c1 = max(S[:, 0].min() - 3, 0), S[:, 0].max() + 1, max(S[:, 1].min() - 3, 0), S[:, 1].max() + 1; x, nn, D = x[r0:r1, c0:c1], nn[r0:r1, c0:c1], D[r0:r1, c0:c1]; K = np.arange(7, 21); D = D[..., K]; Y = x[:, :, None] + nn[:, :, None] * ((FACE - K) * PX)[None, None, :, None]; near0 = (abs(D) > 0); got = np.zeros(D.shape, "f4"); q = []
        H = []   # the boxes that this window lies in: which voxels its samples touch, with what weight
        for lab, pic, um, org, n in B.b:
            y = (Y - org) / um - .5; k = np.all((y >= 0) & (y <= np.array(n) - 1.001), -1) & near0
            if not k.any(): continue
            y = y[k]; f = np.floor(y).astype("i8"); g = (y - f).astype("f4"); lo = f.min(0); sh = f.max(0) + 2 - lo; f -= lo; J, G = [], []
            for c in range(8): b = np.array([c >> 2 & 1, c >> 1 & 1, c & 1]); J.append(np.ravel_multi_index((f + b).T, sh)); G.append(np.prod(np.where(b, g, 1 - g), -1))
            H.append((pic, k, lo, sh, np.stack(J), np.stack(G)))
        for rnd in range(int(o.get("rounds", 4))):
            for pic, k, lo, sh, J, G in H:
                miss = (D - got)[k]; m = int(np.prod(sh)); a1 = np.bincount(J.ravel(), (G * miss).ravel(), m); a2 = np.bincount(J.ravel(), G.ravel(), m); z = (a1 / np.maximum(a2, .25)).reshape(sh).astype("f4"); C[pic][tuple(slice(l, l + h) for l, h in zip(lo, sh))] += z; got[k] += (z.ravel()[J] * G).sum(0)
            q.append(np.sqrt(np.mean((D - got)[near0] ** 2) / max(np.mean(D[near0] ** 2), 1e-9)))
        E.append(q)
    for lab, pic, um, org, n in B.b: np.where(np.fromfile(pic + "/ct.u8", "u1").reshape(n) > 0, np.clip(np.rint(C[pic]), 1, 255), 0).astype("u1").tofile(pic + suf + "/ct.u8")
    print(len(E), "windows put back; still missing of the change, by rounds:", " ".join(f"{v:.3f}" for v in np.mean(E, 0)) if E else "-")
def check(a, o):
    roll, B = Roll(a[0]), Boxes(a[1]); ink = strip_of(o, roll); D, E, Q, R, m = [], [], [], [], 0
    for u0, v0 in places(o, roll, B):
        if not near(roll, B, u0, v0): continue
        x, n, t, ok, uv = roll.window(u0, v0); s = (slice(4, None, 8),) * 2; y = x[s] + n[s] * 1.5 * PX; w = B.read(y, "w.f32", False, 2, 1, "<f4", 0); g = B.read(y, "uv.f32", False, 2, 2, "<f4", 0); k = np.isfinite(w) & ok[s]
        if np.isfinite(B.read(x[s], "m.u8", False, 2, 1, "u1", 0)).mean() < .9: continue
        m += 1; D.append(k.sum() / max(ok[s].sum(), 1)); E.append(np.linalg.norm(g[k] - uv[s][k], axis=-1) * 1e3); Q.append((w[k] + .5) * t[s][k] * 1e3)
        if ink and os.path.exists(B.b[0][0] + "/ink.u8"): i = B.read(y, "ink.u8", False, 2, 1, "u1", 0); p = ink(u0, v0)[s]; j = k & (i > 0) & (p > 0); R.append((i[j], p[j]))
    if not m: raise SystemExit("no window lies in these boxes")
    e, q = np.concatenate(E), np.concatenate(Q); own = e < 300; print(f"{m} windows; papyrus met at {np.mean(D):.3f} of the places 14 um under the written face; the sheet's own at {own.mean():.3f} of these, within {np.percentile(e[own], 50):.0f} um of its place in the middle, {np.percentile(e[own], 95):.0f} at 95 %; depth there {np.percentile(q[own], 50):.0f} um in the middle (14 wanted), {np.percentile(q[own], 5):.0f} to {np.percentile(q[own], 95):.0f}")
    if R:
        i, p = (np.concatenate([r[c] for r in R]).astype("f8") for c in (0, 1)); print(f"ink laid by rollink, read back through the roll: like the strip by {np.corrcoef(i, p)[0, 1]:.3f}; inked where the strip is: {(i[p > 128] > 128).mean():.3f}, where it is not: {(i[p <= 128] > 128).mean():.3f}")
        if "least" in o and np.corrcoef(i, p)[0, 1] < float(o["least"]): raise SystemExit("the ink does not come back as it was written")
    if "least" in o and (own.mean() < float(o["least"]) or abs(np.percentile(q[own], 50) - 1.5 * PX * 1e3) > 4): raise SystemExit("the windows do not lie where the sheet does")
if __name__ == "__main__":
    a, o = opts(sys.argv[2:]); P, Q = (int(v) for v in (o.get("win", "640") + "x" + o.get("win", "640")).split("x")[:2]); cut(a, o) if sys.argv[1] == "cut" else put(a, o) if sys.argv[1] == "put" else check(a, o) if sys.argv[1] == "check" else sys.exit(__doc__)
