"""paintcheck.py: did the painter move a sheet, lose one or add one?

  paintcheck.py check SIMPLEDIR PAINTEDDIR [..more pairs]   one line a box; exit 1 if any box fails
  paintcheck.py plant PAINTEDDIR OUTDIR KIND                a copy with a fault: shift (a corner of the box pushed by half a sheet's thickness), lose (a sheet turned to air), add (a sheet drawn
                                                            in a gap, or where gaps are narrow over a seam), bridge (a gap between two sheets filled over 40 x 40 voxels), none
  paintcheck.py make OUTDIR --org Z,Y,X --n NZ,NY,NX [--um U --pitch P]   a stand-in for the renderer: a wavy spiral by formula, with ph, n, w and m (org in mm)
  paintcheck.py seam A B [D]                                two painted boxes that overlap: how they differ where both have a voxel; D: exit 1 if a voxel at least D inside both differs at all
  paintcheck.py grid DIR [..]                               a pattern of period 2, 4, 8, 16 along any axis: its size against what chance gives
  paintcheck.py like --real DIR.. --made DIR.. [--coarse]   can the two kinds be told apart by a linear classifier on simple figures of 32^3 pieces? --coarse: the f32 files c.f32 (R of a box)

check, in the simple render's own frame. Relative grey: 0 air, 1 papyrus, each picture by its own two levels, smoothed by 1 voxel.
  moved   at up to 12,000 places on sheets' middles the profile along the sheet's normal, averaged over 9 x 9 voxels of the sheet, is laid over the simple render's; the best shift is the move.
          A place counts where the simple render shows the sheet. The middle move of every block of 40^3 has to be within a quarter of the sheet's thickness there, and 95 % of all blocks' places too.
  lost    seams and gaps the simple render shows (a dip of .2 or more between two sheets) that are gone in the painted one: at most 10 % of a block's; and no filled patch of more than BRIDGE cells
          (with labels: dips .3 to .75 of the way from a sheet's middle to the next one's; nearer ones are splits inside a sheet, which may close)
  gained  papyrus where the simple render has a gap, or a gap inside a sheet, in pieces as large as a sheet is thick in every direction: none
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import sys, os, numpy as np
from scipy import ndimage as nd

def box(d):
    b = {}
    for l in boxes.lines(d):
        k, _, v = l.strip().partition(" ")
        if k in ("n", "org"): b[k] = np.array([float(x) for x in v.split()])
        elif k: b[k] = v
    b["n"] = b["n"].astype(int); b["um"] = float(b["um"]); b["ct"] = np.fromfile(d + "/ct.u8", np.uint8).reshape(b["n"]); b["d"] = d
    return b
def lab(b, f, t, c=()):
    p = b["d"] + "/" + f
    return np.fromfile(p, t).reshape(tuple(b["n"] // 2) + c) if os.path.exists(p) else None
def arg(a, k, d=None):
    if k in a: i = a.index(k); v = a[i + 1]; del a[i:i + 2]; return v
    return d
def triple(s, t=float): return np.array([t(x) for x in s.split(",")])

# ---- a stand-in for the renderer ----
def field(z, y, x, p0):
    """mm -> ph, papyrus's half share: a spiral about (0, 0) whose spacing goes from .45 to 1.55 of p0 every few turns, with waves along the sheet and along z"""
    th = np.arctan2(y, x); r = np.hypot(y, x)
    r = r + .12 * np.sin(7 * th + .9 * z) + .05 * np.sin(23 * th - 2.1 * z) + .1 * np.sin(1.3 * z + 2 * th)
    L = 9 * p0
    return r / p0 + .55 * L / (2 * np.pi * p0) * np.sin(2 * np.pi * r / L) - (th / (2 * np.pi)) % 1
def make(a):
    um = float(arg(a, "--um", "9.6")); org = triple(arg(a, "--org")); n = triple(arg(a, "--n"), int); p0 = float(arg(a, "--pitch", ".15")); d = a[0]
    os.makedirs(d, exist_ok=True); s = um / 1e3; k0 = np.rint(org / s).astype(int); g = 3
    ax = [(np.arange(-g, m + g) + k + .5) * s for m, k in zip(n, k0)]
    ph = field(ax[0][:, None, None], ax[1][None, :, None], ax[2][None, None, :], p0).astype(np.float64)
    w = (ph - np.rint(ph)) / .72; e = np.sqrt(sum(((np.roll(ph, -1, i) - np.roll(ph, 1, i) + 1.5) % 1 - .5) ** 2 for i in range(3)) / 4) / .72   # w a voxel
    c = np.clip((.5 - np.abs(w)) / np.maximum(e, 1e-6) + .5, 0, 1) * (1 - .12 * np.exp(-(w / .12) ** 2))
    ct = nd.gaussian_filter(45 + 80 * c, .7)
    # noise as a function of the place
    h = np.zeros(ct.shape)
    for i, m in enumerate((12.9898, 78.233, 37.719)): h += np.floor(ax[i] / s).reshape([-1 if j == i else 1 for j in range(3)]) * m
    ct = np.clip(np.rint(ct + 6 * (np.modf(np.abs(np.sin(h) * 43758.5453))[0] - .5)), 1, 255).astype(np.uint8)[g:-g, g:-g, g:-g]
    ct.tofile(d + "/ct.u8")
    hx = [(np.arange(m // 2) * 2 + k + 1) * s for m, k in zip(n, k0)]; f = lambda dz, dy, dx: field(hx[0][:, None, None] + dz, hx[1][None, :, None] + dy, hx[2][None, None, :] + dx, p0)
    p = f(0, 0, 0); q = .002; G = np.stack([((f(*v) - f(*[-t for t in v]) + 1.5) % 1 - .5) for v in ((q, 0, 0), (0, q, 0), (0, 0, q))], -1); G /= np.linalg.norm(G, axis=-1, keepdims=True)
    w = (p - np.rint(p)) / .72; P = np.abs(w) < .5
    p.astype(np.float32).tofile(d + "/ph.f32"); np.where(P, w, np.nan).astype(np.float32).tofile(d + "/w.f32"); np.rint(G * 127).astype(np.int8).tofile(d + "/n.i8"); P.astype(np.uint8).tofile(d + "/m.u8")
    open(d + "/box.txt", "w").write(f"um {um:g}\norg {k0[0] * s:.6f} {k0[1] * s:.6f} {k0[2] * s:.6f}\nn {n[0]} {n[1]} {n[2]}\nscroll standin\nseed 0\ngrey 45 125\n")

# ---- check ----
BRIDGE = 30   # cells of 2^3 voxels
def normals(b, S):
    n = lab(b, "n.i8", np.int8, (3,))
    if n is not None: return n.astype(np.float32), 2
    w = nd.gaussian_filter(S, 1.0); G = [nd.sobel(w, i)[::2, ::2, ::2] for i in range(3)]; M = np.zeros(G[0].shape + (3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3): M[..., i, j] = M[..., j, i] = nd.gaussian_filter(G[i] * G[j], 2)
    return np.linalg.eigh(M)[1][..., 2].astype(np.float32), 2
def relgrey(b, ref=None):
    """0 air, 1 papyrus: by what the simple render has there, so that both pictures are read by the same places"""
    v = b["ct"].astype(np.float32); s = nd.gaussian_filter(v, 1.0)
    if ref is None:
        g = np.array([float(x) for x in b["grey"].split()]) if "grey" in b and "painted" not in b else None
        if g is None:
            z = s[v > 0]; h = np.histogram(z, 256, (0, 256))[0].astype(float); w = np.cumsum(h); m = np.cumsum(h * np.arange(256)); t = np.argmax((m[-1] / w[-1] * w - m) ** 2 / np.maximum(w * (w[-1] - w), 1)); g = np.percentile(z, .3), np.median(z[z > t])
    else:
        A, P = ref < .2, ref > .85; g = [np.median(s[A]) if A.sum() > 500 else np.percentile(s, .3), np.median(s[P])]
    return (s - g[0]) / max(g[1] - g[0], 1)
T9 = np.arange(-4, 5, 2.)
def profiles(V, p, nv, L, st=.5):
    """V along nv at p, averaged over 9 x 9 voxels of the sheet: [places, 2 L / st + 1]"""
    a = np.where(np.abs(nv[:, :1]) < .7, np.array([[1., 0, 0]]), np.array([[0, 1., 0]])); t1 = np.cross(nv, a); t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(nv, t1)
    s = np.arange(-L, L + st / 2, st); o = 0
    for u in T9:
        for w in T9: o = o + nd.map_coordinates(V, np.moveaxis(p[:, None] + nv[:, None] * s[None, :, None] + (u * t1 + w * t2)[:, None], -1, 0), order=1, mode="nearest")
    return o / len(T9) ** 2, s
def none(a, S, Q, pd, say):   # hardly any sheet in it: nothing may have come and nothing gone
    d = nd.gaussian_filter(Q, 1) - nd.gaussian_filter(S, 1); x = [int((np.bincount(nd.label(F)[0].ravel())[1:] > 600).sum()) for F in (d > .4, d < -.4)]; good = x == [0, 0]
    if say: print(f"{'ok  ' if good else 'FAIL'} {pd}: no sheet's middle in its inside; gained {x[0]}, lost {x[1]}", flush=True)
    return good
def bridges(ph, S, Q):   # the largest patch, in cells of 2^3 voxels, of a seam between two sheets that the simple render shows and the painter has filled: there an unroller would step from sheet to sheet
    h = lambda V: V[:V.shape[0] // 2 * 2, :V.shape[1] // 2 * 2, :V.shape[2] // 2 * 2].reshape(V.shape[0] // 2, 2, V.shape[1] // 2, 2, V.shape[2] // 2, 2).mean((1, 3, 5))
    s, q = h(S), h(Q); m = (np.abs(ph - np.floor(ph) - .5) < .22) & (s < .7) & (q - s > .25) & (q > .7); l, k = nd.label(m); return int(np.bincount(l.ravel())[1:].max()) if k else 0
def judged(sd, pd):   # check, and its answer written down in the painted box's box.txt: cube.c takes no painted box without `checked ok`
    try: g = check(sd, pd)
    except Exception as e: g = False; print(f"FAIL {pd}: {type(e).__name__}: {e}", flush=True)
    f = pd + "/box.txt"
    if os.path.abspath(sd) != os.path.abspath(pd) and os.path.exists(f): L = [l for l in open(f, encoding="utf-8").read().splitlines() if not l.startswith("checked ")]; open(f, "w", encoding="utf-8", newline="\n").write("\n".join(L + ["checked ok" if g else "checked FAILED"]) + "\n")
    return g
def check(sd, pd, say=True):
    a, b = box(sd), box(pd); assert (a["n"] == b["n"]).all(); rng = np.random.default_rng(1)
    S = relgrey(a); Q = relgrey(b, S); N, f = normals(a, S); n = a["n"]; M = np.minimum(20, n // 6)   # (a stack of few slices has no 20 to spare)
    ph = lab(a, "ph.f32", np.float32)
    # the middles of sheets: whole ph; without labels: ridges
    if ph is not None:
        j = (ph - np.rint(ph)); gr = np.sqrt(sum(((np.roll(ph, -1, i) - np.roll(ph, 1, i) + 1.5) % 1 - .5) ** 2 for i in range(3)) / 4) / 2   # turns a voxel
        c = np.argwhere(np.abs(j) < .5 * gr * 2); c = c[((c * 2 >= M) & (c * 2 < n - M)).all(1)]; c = c[rng.permutation(len(c))[:12000]]
        
        if len(c) == 0: return none(a, S, Q, pd, say)
        nv = N[tuple(c.T)]; nv = nv / np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-6); g = np.maximum(gr[tuple(c.T)], 1e-3); p = c * 2 + .5 - nv * (j[tuple(c.T)] / g)[:, None]; pitch = 1 / g
    else:
        c = np.argwhere(S[::2, ::2, ::2] > .7); c = c[((c * 2 >= M) & (c * 2 < n - M)).all(1)]; c = c[rng.permutation(len(c))[:12000]]
        
        if len(c) == 0: return none(a, S, Q, pd, say)
        nv = N[tuple(c.T)]; p = c * 2.; W = nd.gaussian_filter(S, 1.5); q, s = profiles(W, p, nv, 5); p = p + nv * s[np.argmax(q, 1)][:, None]; pitch = np.full(len(p), 40.)
    L = 14; A, s = profiles(S, p, nv, L); B, _ = profiles(Q, p, nv, L); mid = len(s) // 2
    # the sheet's thickness here: the run of papyrus about its middle, no more than the spacing
    up = lambda X: np.where((X < .5).any(1), np.argmax(X < .5, 1), X.shape[1]) * .5
    th = np.minimum(np.clip(up(A[:, mid:]) + up(A[:, mid::-1]), 2, 2 * L), pitch)
    # the best shift within +-half the spacing, at most 7 voxels
    K = 14; k = np.arange(-K, K + 1); a0 = A[:, K:-K] - A[:, K:-K].mean(1, keepdims=True); na = np.sqrt((a0 ** 2).sum(1)); R = np.zeros((len(p), len(k)))
    for i, q in enumerate(k):
        b0 = B[:, K + q:B.shape[1] - K + q]; b0 = b0 - b0.mean(1, keepdims=True); R[:, i] = (a0 * b0).sum(1) / (na * np.sqrt((b0 ** 2).sum(1)) + 1e-6)
    R[np.abs(k)[None] * .5 > np.maximum(pitch, 4)[:, None] / 2] = -1
    i = np.clip(np.argmax(R, 1), 1, 2 * K - 1); r = np.arange(len(p)); y0, y1, y2 = R[r, i - 1], R[r, i], R[r, i + 1]; dd = y0 - 2 * y1 + y2
    mv = .5 * (k[i] + np.where((dd < -1e-9) & (y0 > -1) & (y2 > -1), np.clip(.5 * (y0 - y2) / np.where(dd < -1e-9, dd, -1), -.5, .5), 0))
    seen = np.ptp(A[:, K:-K], axis=1) > .25                    # the simple render shows a sheet here
    ok = seen & (y1 > .3); far = np.abs(mv) > th / 4
    blk = (p // 40).astype(int); key = blk @ np.array([10000, 100, 1]); worst = 0.; nb = bad = 0
    for q in np.unique(key[seen]):
        m = seen & (key == q)
        if m.sum() < 25: continue
        nb += 1; x = abs(np.median(mv[m & ok] / th[m & ok])) if (m & ok).sum() >= m.sum() / 2 else 9.; worst = max(worst, x); bad += x > .25
    pf = float(far[ok].mean()) if ok.any() else 1.; un = float((seen & ~ok).sum() / max(seen.sum(), 1))
    # seams the simple render shows between a sheet and its neighbour outwards and inwards
    ls = []; seams = []
    for sg in (1, -1):
        X, Y = (A[:, mid:], B[:, mid:]) if sg > 0 else (A[:, mid::-1], B[:, mid::-1]); m = X.shape[1]
        e = np.clip((pitch / .5).astype(int), 6, m - 1); R1 = np.arange(m)[None] <= e[:, None]; R2 = R1 if ph is None else R1 & (np.arange(m)[None] >= .3 * e[:, None]) & (np.arange(m)[None] <= .75 * e[:, None]); x = np.where(R2, X, 9); i = np.argmin(x, 1); lo = x[r, i]
        far2 = np.where((np.arange(m)[None] >= i[:, None]) & R1, X, -9).max(1); dep = np.minimum(X[:, :4].max(1), far2) - lo; ok1 = (dep > .2) & (i > 1) & (i < e)
        # the painted seam: the least within a quarter of the sheet's thickness (and at least a voxel) of it
        W1 = np.maximum(th / 4, 1) / .5; near = np.abs(np.arange(m)[None] - i[:, None]) <= W1[:, None]; lq = np.where(near, Y, 9).min(1)
        u = np.minimum(np.where(np.arange(m)[None] <= i[:, None], Y, -9).max(1), np.where((np.arange(m)[None] >= i[:, None]) & (np.arange(m)[None] <= e[:, None] + 2), Y, -9).max(1)) - lq
        ls.append((u < .25 * dep)[ok1]); seams.append(key[ok1])
    ls, seams = np.concatenate(ls), np.concatenate(seams); lost = float(ls.mean()) if len(ls) else 0.; lb = 0
    for q in np.unique(seams):
        m = seams == q
        if m.sum() >= 40: lb = max(lb, float(ls[m].mean()))
    # pieces of papyrus in gaps, of gap in sheets
    t = float(np.median(th)); Qs, Ss = nd.gaussian_filter(Q, 1), nd.gaussian_filter(S, 1); it = max(1, int(t / 8)); g = [0, 0]
    for q, F in enumerate(((Ss < .3) & (Qs > .6), (Ss > .75) & (Qs < .3))):
        l, m = nd.label(F); sz = np.bincount(l.ravel())[1:] if m else np.zeros(0); g[q] = int((sz > t ** 3 / 2).sum())
    br = bridges(ph, S, Q) if ph is not None else 0
    good = br <= BRIDGE and nb > 0 and bad == 0 and pf <= .05 and un <= .1 and lb <= .1 and g[0] == 0 and g[1] == 0
    if nb == 0 and not seen.any(): good = g[0] == 0 and g[1] == 0   # nothing but solid papyrus or air
    if say: print(f"{'ok  ' if good else 'FAIL'} {pd}: moved: worst block {worst:.3f} of a sheet, {bad}/{nb} blocks over a quarter; places over a quarter {100 * pf:.1f} %, middle |move| {np.median(np.abs(mv[ok])) if ok.any() else 0:.2f} voxels; "
                  f"not found {100 * un:.1f} %; seams lost {100 * lost:.1f} % (worst block {100 * lb:.0f} %) of {len(ls)}; gained {g[0]}, holes {g[1]}; largest bridge {br} cells; thickness {t:.1f}", flush=True)
    return good
def plant(sd, od, kind):
    import shutil
    b = box(sd); os.makedirs(od, exist_ok=True)
    for f in os.listdir(sd):
        if f != "ct.u8": shutil.copy(sd + "/" + f, od + "/" + f)
    u = b["ct"].astype(np.float32); n = b["n"]; ph = np.kron(np.nan_to_num(lab(b, "ph.f32", np.float32)), np.ones((2, 2, 2), np.float32)); N = lab(b, "n.i8", np.int8, (3,)).astype(np.float32) / 127
    gr = np.sqrt(sum(((np.roll(ph, -2, i) - np.roll(ph, 2, i) + 1.5) % 1 - .5) ** 2 for i in range(3))) / 4
    X = np.stack(np.meshgrid(*[np.arange(m) for m in n], indexing="ij")).astype(np.float32)
    if kind == "shift":   # one eighth of the box, by half a sheet's thickness, fading over 12 voxels
        w = np.ones(n, np.float32)
        for i in range(3): w = w * np.clip((X[i] - n[i] * .45) / 12, 0, 1)
        d = np.stack([np.kron(N[..., i], np.ones((2, 2, 2), np.float32)) for i in range(3)]) * w * np.minimum(.36 / np.maximum(gr, .02), 8); u = nd.map_coordinates(u, X + d, order=1, mode="nearest")
    elif kind in ("lose", "add"):
        q = ph if kind == "lose" else ph - .5; c = np.rint(np.median(q[n[0] // 2 - 4:n[0] // 2 + 4, n[1] // 2 - 4:n[1] // 2 + 4, n[2] // 2 - 4:n[2] // 2 + 4])); m = (np.abs(q - c) < (.42 if kind == "lose" else .3)) & (X[0] > n[0] / 3)
        lo, hi = np.percentile(u, 2), np.percentile(u, 75); r = np.random.default_rng(1).normal(0, 6, n); u = np.where(m, (lo if kind == "lose" else hi) + r, u)
    elif kind == "bridge":
        c = n // 2; q = np.median(ph[tuple(slice(i - 3, i + 3) for i in c)]); m = (np.abs(ph - np.floor(q) - .5) < .3) & np.all([np.abs(X[i] - c[i]) < 20 for i in range(3)], 0); u = np.where(m, np.percentile(u, 75) + np.random.default_rng(1).normal(0, 4, n), u)
    np.clip(np.rint(u), 1, 255).astype(np.uint8).tofile(od + "/ct.u8")
def seam(x, y, D0=None):
    a, b = box(x), box(y); s = a["um"] / 1e3; oa, ob = np.rint(a["org"] / s).astype(int), np.rint(b["org"] / s).astype(int); lo, hi = np.maximum(oa, ob), np.minimum(oa + a["n"], ob + b["n"]); assert (hi > lo).all()
    A = a["ct"][tuple(slice(l, h) for l, h in zip(lo - oa, hi - oa))].astype(float); B = b["ct"][tuple(slice(l, h) for l, h in zip(lo - ob, hi - ob))].astype(float); D = A - B; e = np.zeros(A.shape, int) + 9999
    for i in range(3):   # how far inside both boxes
        x = np.arange(lo[i], hi[i]); m = np.minimum.reduce([x - oa[i], oa[i] + a["n"][i] - 1 - x, x - ob[i], ob[i] + b["n"][i] - 1 - x]); e = np.minimum(e, m.reshape([-1 if j == i else 1 for j in range(3)]))
    sd = A.std(); out = []
    for l, h in ((0, 16), (16, 32), (32, 48), (48, 64), (64, 96), (96, 9999)):
        m = (e >= l) & (e < h)
        if m.sum() > 100: out.append(f"{l}+: rms {np.sqrt((D[m] ** 2).mean()):.2f}, same {100 * (D[m] == 0).mean():.1f} %")
    print(f"overlap {tuple(hi - lo)}, deviation of the picture {sd:.1f}; by voxels inside both boxes: " + "; ".join(out))
    if D0 is not None: m = e >= int(D0); print(f"{int(m.sum())} voxels {D0} or more inside both, {int((D[m] != 0).sum())} differ"); sys.exit(0 if m.any() and not D[m].any() else 1)
def grid(d):
    b = box(d); v = b["ct"].astype(float); v = v - nd.uniform_filter(v, 3); o = []
    for p in (2, 4, 8, 16):   # means by place in the period, along each axis, against the scatter of planes
        for i in range(3):
            x = v.mean(tuple(j for j in range(3) if j != i))[4:-4]; e = np.abs(nd.convolve1d(v, [-1, 1], i)).mean(tuple(j for j in range(3) if j != i))[4:-4]
            for nm, q in (("grey", x), ("edge", e)):
                m = len(q) // p * p; f = q[:m].reshape(-1, p); f = f - f.mean(1, keepdims=True); z = np.abs(f.mean(0)) / (f.std(0) / np.sqrt(len(f)) + 1e-9); o.append((np.abs(f.mean(0)).max() / (v.std() if nm == "grey" else q.mean()), z.max(), p, "zyx"[i], nm))
    m = max(o); print(f"{d}: strongest pattern {100 * m[0]:.2f} % of the texture's deviation (period {m[2]} along {m[3]}, {m[4]}, z {m[1]:.1f})"); return m[0]
def figs(v):
    """simple figures of a 32^3 piece"""
    g = [np.diff(v, axis=i) for i in range(3)]; w = nd.uniform_filter(v, 5); F = np.abs(np.fft.rfftn((v - v.mean()) * HAN)) ** 2; e = [np.log(F[(KR >= a) & (KR < b)].mean() + 1e-9) for a, b in zip(BND[:-1], BND[1:])]; s = v.std() + 1e-6
    return [v.mean(), np.log(s), *(np.percentile(v, [2, 10, 25, 50, 75, 90, 98]) - v.mean()) / s, *[np.log(np.abs(q).mean() + 1e-6) for q in g], np.log((v - w).std() + 1e-6), *e, *[e[i] - e[i + 1] for i in range(len(e) - 1)], ((v - v.mean()) ** 3).mean() / s ** 3, ((v - v.mean()) ** 4).mean() / s ** 4]
HAN = np.hanning(32)[:, None, None] * np.hanning(32)[None, :, None] * np.hanning(32)[None, None, :]; KR = np.sqrt(np.fft.fftfreq(32)[:, None, None] ** 2 + np.fft.fftfreq(32)[None, :, None] ** 2 + np.fft.rfftfreq(32)[None, None, :] ** 2); BND = [0, .05, .1, .15, .2, .3, .4, .51]
def auc(s, y): o = np.argsort(np.argsort(s)); n = y.sum(); return (o[y].sum() - n * (n - 1) / 2) / (n * (~y).sum())
def like(real, made, co):
    X, y, g = [], [], []; rng = np.random.default_rng(1)
    for k, d in enumerate(real + made):
        b = box(d); v = np.fromfile(d + "/c.f32", np.float32).reshape(b["n"]) if co else b["ct"].astype(np.float32)
        for _ in range(150):
            o = [rng.integers(16, m - 48) if m > 80 else rng.integers(0, m - 31) for m in b["n"]]; X.append(figs(v[tuple(slice(q, q + 32) for q in o)])); y.append(k >= len(real)); g.append(k)
    X, y, g = np.array(X), np.array(y), np.array(g); s = np.zeros(len(y))
    gr = np.array([k // 1 for k in g]); R, Mx = list(range(len(real))), list(range(len(real), len(real) + len(made)))
    for f in range(max(len(R), len(Mx))):   # leave out one real and one made box
        te = (gr == R[f % len(R)]) | (gr == Mx[f % len(Mx)]); tr = ~te
        if len(set(y[tr])) < 2: tr = np.ones(len(y), bool)
        m, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; Z = np.c_[np.clip((X - m) / sd, -5, 5), np.ones(len(X))]; w = np.zeros(Z.shape[1]); pw = np.where(y[tr], .5 / y[tr].mean(), .5 / (~y[tr]).mean())
        for _ in range(30):   # logistic regression, Newton
            q = 1 / (1 + np.exp(-Z[tr] @ w)); H = (Z[tr] * (pw * q * (1 - q))[:, None]).T @ Z[tr] + 5 * np.eye(len(w)); w += np.linalg.solve(H, Z[tr].T @ (pw * (y[tr] - q)) - 5 * w)
        s[te] = Z[te] @ w
    a = auc(s, y); print(f"{'R of the boxes' if co else 'the pictures'}: told apart with AUC {a:.3f} (.5: not at all), {len(real)} real and {len(made)} made boxes, 150 pieces each"); return a
def main():
    a = sys.argv[1:]; k = a.pop(0) if a else "help"
    if k == "check": sys.exit(0 if all([judged(a[i], a[i + 1]) for i in range(0, len(a), 2)]) else 1)
    elif k == "plant": plant(*a)
    elif k == "make": make(a)
    elif k == "seam": seam(*a)
    elif k == "grid": [grid(d) for d in a]
    elif k == "like": co = "--coarse" in a; a = [x for x in a if x != "--coarse"]; i = a.index("--made"); like(a[1:i], a[i + 1:], co)
    else: print(__doc__)
if __name__ == "__main__": main()
