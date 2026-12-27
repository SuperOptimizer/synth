"""sections.py: where the open ground of a scroll lies, on whole cross-sections at 19 um, real and drawn the same way (docs/critic.md)
sections.py real OUT.tsv [--n 1] [--seed 1] [--pics DIR] [--keep DIR] [--scans STYLE ..] [--procs 4] [--only shape]     the raw scans of data/painter.tsv, one level coarser, only through realbox.py and so vcbox.py: N slabs of 128 layers (2.4 mm) at heights drawn by seed; --keep: the slabs stay there and are not fetched twice
sections.py made OUT.tsv NAME=BOX ..  [--pics DIR] [--procs 4]                              drawn slabs: boxes that hold the whole cross-section, 128 layers at 19.2 um, or 256 at 9.6 um, which are halved here as the scans' pyramid is
sections.py say OUT.tsv ..                                                                  the tables
A slab gives lines `kind key area value`. where: share of papyrus by the way from the core (0) to the outer edge (1), by mm from the edge and by mm from the core. high: which part of the section is air in gaps so high (um; the largest
circle that fits in the gap and holds the place). along, up: starts drawn in gaps of 80 um and more, the hollow at the core left out; the way to either end along the sheet round the scroll, mm, and which part of them goes on for so many mm along the axis. place, gathered: how uneven a section is, by blocks of 1.2 mm. size, flanks, straight, bend, round, flat: how flat the section and its sheets lie (--only shape: these alone, quickly).
The holder's foam (blocks of 1.2 mm, even or bright as in pressed.py) is left out. The core is where the sheets' normals meet. The part of a prize scroll that is reserved is never read, at no level."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import os, sys, numpy as np
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import critic as C, pressed as P
HIGH = (40, 80, 160, 320, 640); OPEN = 80; B = 64
def smooth(v, z, um): k = [np.clip(z + d, 0, len(v) - 1) for d in (-1, 0, 1)]; f = .2 * v[k[0]].astype(np.float32) + .6 * v[k[1]] + .2 * v[k[2]]; return nd.gaussian_filter(f, 14.4 / um)
def core(m, ins, um):   # the point nearest to all normals; far ones count less
    C2, S2, w = way(m, um); a = .5 * np.arctan2(S2, C2); p = np.argwhere(ins[::4, ::4][:w.shape[0], :w.shape[1]] & (w > .5)); p = p[:: max(1, len(p) // 20000)]; t = tuple(p.T); n = np.stack([np.sin(a[t]), np.cos(a[t])], 1); q = np.eye(2) - n[:, :, None] * n[:, None]; c = p.mean(0); W = w[t]
    for _ in range(30): r = np.linalg.norm(np.einsum("nij,nj->ni", q, p - c), axis=1); u = W / (r + 5); c = np.linalg.solve(np.einsum("n,nij->ij", u, q), np.einsum("n,nij,nj->i", u, q, p))
    return c * 4 + 1.5
def gaps(air):   # how high the gap at each place is, in voxels: the largest circle in it that holds the place
    e = nd.distance_transform_edt(air).astype(np.float32); D = {}
    def op(r):
        k = round(r, 4)
        if k not in D: D[k] = (nd.distance_transform_edt(e < r) <= r) & air if (e >= r).any() else np.zeros_like(air)
        return D[k]
    return e, op
def dents(pap, i, um):   # inside, without the dents of the outer edge: air in gaps of 160 um and more that open to the outside, down to 1.5 mm from the edge
    a = np.pad(i & ~pap, 1); d = nd.distance_transform_edt(np.pad(i, 1)); l, _ = nd.label(gaps(a)[1](80 / um)); k = np.unique(l[(d > 0) & (d < 3)]); return i & ~(np.isin(l, k[k > 0]) & (d * um < 1500))[1:-1, 1:-1]
def way(pap, um, sd=.3):   # the sheets' normals at every 4th voxel, smoothed over sd mm: twice the angle's cosine and sine, 0 where there is no layering. Slopes at the full voxel: taken at every 4th they lean to the axes
    f = pap.astype(np.float32); q = 28.8 / um; gy, gx = (nd.gaussian_filter(f, q, order=o) for o in ((1, 0), (0, 1))); ny, nx = (k // 4 for k in f.shape); d = lambda a: nd.gaussian_filter(a[:ny * 4, :nx * 4].reshape(ny, 4, nx, 4).mean((1, 3)), sd * 1e3 / um / 4)
    C2, S2, T = d(gx * gx - gy * gy), d(2 * gx * gy), d(gx * gx + gy * gy); h = np.hypot(C2, S2); return C2 / (h + 1e-12), S2 / (h + 1e-12), h / (T + 1e-12)
def shape(name, F, cut, IN, bad, c, um):   # the outline's widths, the flat packs and the sheets' bend
    mm4 = um * 4 / 1e3; g = np.random.default_rng(2); W, N, PK, RUN, B = [], [], [], [], {}; tot = 0; HI = np.zeros(72)
    for z in F:
        C2, S2, h = way(F[z] > cut, um); i = IN[z][::4, ::4][:h.shape[0], :h.shape[1]]; ok = nd.binary_erosion(i, iterations=int(.5 / mm4) + 1) & ~bad[::4, ::4][:h.shape[0], :h.shape[1]] & (h > .3); yx = np.argwhere(i) * mm4; ph = np.arange(0, 180, 3) * np.pi / 180; w = np.ptp(yx @ np.stack([np.sin(ph), np.cos(ph)]), axis=0); W.append((w.min(), w.max()))
        a = .5 * np.arctan2(S2, C2); y, x = np.indices(i.shape); ny, nx = np.sin(a), np.cos(a); o = np.where(ny * (y * mm4 - c[0] * um / 1e3) + nx * (x * mm4 - c[1] * um / 1e3) < 0, -1, 1); q = np.degrees(np.arctan2(ny * o, nx * o)) % 360; H = np.bincount((q[ok] / 5).astype(int) % 72, minlength=72).astype(float); H /= max(H.sum(), 1); got = []   # the outward normal's angle: a flank is a window of 30 degrees with twice its share of the section
        K = H.copy()
        for _ in range(6):
            r = sum(np.roll(K, -k) for k in range(6)); k = int(r.argmax())
            if r[k] < 2 / 12: break
            got.append(float(r[k])); K[[(k + j) % 72 for j in range(-3, 9)]] = 0
        N.append(len(got)); PK.append(sum(got)); d = lambda f, ax: np.gradient(f, mm4, axis=ax); ty, tx = -nx, ny; bend = abs(.5 * (C2 * (ty * d(S2, 0) + tx * d(S2, 1)) - S2 * (ty * d(C2, 0) + tx * d(C2, 1))))   # 1/mm
        rc = np.hypot(y * mm4 - c[0] * um / 1e3, x * mm4 - c[1] * um / 1e3); b = ((np.arctan2(y - c[0] / 4, x - c[1] / 4) + np.pi) / (2 * np.pi) * 180).astype(int) % 180; R = np.array(nd.maximum(rc * i, b, range(180))); rel = np.minimum(rc / np.maximum(R[b], 1e-6), .999)
        for k in range(5): m = ok & (rel >= k / 5) & (rel < (k + 1) / 5); B.setdefault(k, []).append((bend[m], rc[m]))
        p0 = np.argwhere(ok); p0 = p0[g.integers(0, len(p0), 1500)].astype(float); at = lambda f, p: f[np.clip(np.rint(p[:, 0]).astype(int), 0, f.shape[0] - 1), np.clip(np.rint(p[:, 1]).astype(int), 0, f.shape[1] - 1)]; T0 = np.zeros(len(p0))
        for sg in (-1, 1):   # along the sheet until its direction has turned by 15 degrees
            p = p0.copy(); t0 = np.stack([at(ty, p), at(tx, p)], 1) * sg; t = t0.copy(); live = np.ones(len(p), bool)
            for _ in range(int(40 / mm4)):
                if not live.any(): break
                l = np.flatnonzero(live); p[l] += t[l]; t1 = np.stack([at(ty, p[l]), at(tx, p[l])], 1); t1 *= np.where((t1 * t[l]).sum(1) < 0, -1, 1)[:, None]; on = ((t1 * t0[l]).sum(1) > np.cos(np.radians(15))) & at(ok, p[l]); t[l] = t1; T0[l[on]] += mm4; live[l[~on]] = False
        RUN += list(T0)
    W = np.median(np.array(W), 0); L = [[name, "size", "short", 0, float(W[0])], [name, "size", "long", 0, float(W[1])], [name, "size", "ratio", 0, float(W[0] / W[1])], [name, "flanks", "number", 0, float(np.mean(N))], [name, "flanks", "part", 0, float(np.mean(PK))]]
    for u in (10, 25, 50, 75, 90): L.append([name, "straight", u, len(RUN), float(np.percentile(RUN, u))])
    al = np.concatenate([b for k in B for b, _ in B[k]])
    for k in B: b = np.concatenate([b for b, _ in B[k]]); rr = np.concatenate([r for _, r in B[k]]); L += [[name, "bend", round(k / 5, 1), len(b), float(np.median(b)) if len(b) else 0.], [name, "round", round(k / 5, 1), len(b), float(np.median(b * rr)) if len(b) else 0.]]
    for u in (20, 10, 5): L.append([name, "flat", u, len(al), float((al < 1 / u).mean())])
    L.append([name, "flat", "-2", len(al), float((al > .5).mean())]); return L
def slab(name, v, um, pics, only=None):
    L = []; g = np.random.default_rng(1); q = v[:, :v.shape[1] // 8 * 8, :v.shape[2] // 8 * 8]; v = q; A = np.stack([q[z:z + 2].astype(np.float32).mean(0).reshape(q.shape[1] // 8, 8, q.shape[2] // 8, 8).mean((1, 3)) for z in range(0, len(q), 16)]).astype(np.uint8); O = P.outline(A, um * 8); ins = lambda z: O[min(z // 16, len(O) - 1)].repeat(8, 0).repeat(8, 1)
    Z = [len(v) * k // 8 for k in (1, 3, 5, 7)]; F = {z: smooth(v, z, um) for z in Z}; h = lambda bad: C.levels(sum(np.bincount(np.rint(F[z][ins(z) & (v[z] > 0) & ~bad]).astype(int), minlength=256) for z in Z)); bad = np.zeros(v.shape[1:], bool); lv = h(bad)
    for _ in range(2):   # the foam, block by block; then the greys again without it
        ny, nx = (k // B for k in v.shape[1:]); new = np.zeros(v.shape[1:], bool)
        for y in range(ny):
            for x in range(nx):
                s = (slice(y * B, y * B + B), slice(x * B, x * B + B)); R, M = [], []
                for z in Z:
                    a = (F[z][s] - lv[0]) / (lv[1] - lv[0]); m = nd.binary_erosion(a > .5) & (v[z][s] > 0) & ins(z)[s]; R.append(abs(a - nd.gaussian_filter(a, 48 / um))[m]); M.append(a[m])
                R = np.concatenate(R); new[s] = len(R) > B * B and P.foam(float(np.median(R)), float(np.median(np.concatenate(M))))
        bad = new; lv = h(bad)
    cut = sum(lv) / 2; IN = {z: dents(F[z] > cut, ins(z), um) for z in Z}; c = np.median([core(F[z] > cut, ins(z) & ~bad, um) for z in Z], 0); mm = um / 1e3; L += shape(name, F, cut, IN, bad, c, um)
    if only == "shape": return L
    yy, xx = np.ogrid[:v.shape[1], :v.shape[2]]; rc = np.hypot(yy - c[0], xx - c[1]) * mm; th = np.arctan2(yy - c[0], xx - c[1]); W, H, area, S, X, Q = {}, {}, 0, [], [], []
    for z in Z:
        i = IN[z]; ok = i & ~bad & (nd.uniform_filter((v[z] == 0).astype(np.float32), 9) < .5); pap = F[z] > cut; ed = nd.distance_transform_edt(np.pad(i, 1))[1:-1, 1:-1] * mm; b = ((th + np.pi) / (2 * np.pi) * 180).astype(int) % 180; R = np.array(nd.maximum(rc * i, b, range(180))); rel = np.minimum(rc / np.maximum(R[b], 1e-6), .999)
        for k, d, e in (("way", rel, np.arange(0, 1.01, .1)), ("edge", ed, np.array([0, .5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 40])), ("core", rc, np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 40]))):
            j = np.digitize(d, e) - 1; n = np.bincount(j[ok], minlength=len(e)); p = np.bincount(j[ok & pap], minlength=len(e))
            for a in range(len(e) - 1): t = W.setdefault((k, round(float(e[a]), 2)), [0, 0]); t[0] += int(n[a]); t[1] += int(p[a])
        air = ~pap & i & ~bad; e, op = gaps(air); area += int(ok.sum()); last = air
        for u in HIGH: o = op(u / um / 2); H[u] = H.get(u, 0) + int((o & ok).sum())
        ny, nx = (k // B for k in ok.shape); blk = lambda a: a[:ny * B, :nx * B].reshape(ny, B, nx, B).sum((1, 3)).ravel(); q = np.stack([blk(ok), blk(ok & pap), blk(ok & op(80 / um)), blk(ok & op(OPEN / um / 2))], 1); Q.append(q[q[:, 0] > B * B / 2])
        H[0] = H.get(0, 0) + int((air & ok).sum())
        # along the sheet: the way at half the gap's height, until it is lower than OPEN; its direction from the sheets round about (.3 mm), not from the gap's own ends, or it would turn there
        r0 = OPEN / um / 2; C2, S2, _ = way(pap, um); a = .5 * np.arctan2(S2, C2); a = a.repeat(4, 0).repeat(4, 1); a = np.pad(a, [(0, k - m) for k, m in zip(pap.shape, a.shape)], mode="edge"); ny_, nx_ = np.sin(a), np.cos(a); o = op(r0) & ok; l, _ = nd.label(op(160 / um)); k = l[max(int(c[0]) - 8, 0):int(c[0]) + 9, max(int(c[1]) - 8, 0):int(c[1]) + 9]; o &= ~np.isin(l, np.unique(k[k > 0])); p0 = np.argwhere(o)   # not the hollow at the core
        if len(p0) < 100: continue
        p0 = p0[g.integers(0, len(p0), 1000)].astype(float); near = lambda f, p: f[np.clip(np.rint(p[:, 0]).astype(int), 0, f.shape[0] - 1), np.clip(np.rint(p[:, 1]).astype(int), 0, f.shape[1] - 1)]
        def mid(p, n, w, f=e): T = np.arange(-w, w + 1); q = np.stack([near(f, p + t * n) - .01 * abs(t) for t in T], 1); k = q.argmax(1); return p + T[k][:, None] * n, near(f, p + T[k][:, None] * n)
        N = lambda p: np.stack([near(ny_, p), near(nx_, p)], 1); w = int(320 / um); p0, q = mid(p0, N(p0), w); go = q >= r0; p0 = p0[go]; T0 = np.zeros((len(p0), 2)); lim = int(30 / mm)
        for sg in (0, 1):
            p = p0.copy(); n = N(p); t = np.stack([-n[:, 1], n[:, 0]], 1) * (1 if sg else -1); live = np.ones(len(p), bool)
            for st in range(0, lim, 2):
                if not live.any(): break
                l = np.flatnonzero(live); p1 = p[l] + 2 * t[l]; n = N(p1); t1 = np.stack([-n[:, 1], n[:, 0]], 1); t1 *= np.where((t1 * t[l]).sum(1) < 0, -1, 1)[:, None]; p1, q = mid(p1, n, 2); on = q >= r0; T0[l[on], sg] += 2 * mm; p[l], t[l] = p1, t1; live[l[~on]] = False
        S += list(T0.sum(1)); near0 = near(rel, p0); X += list(near0)
        # along the axis: 154 um a step
        for sg in (1, -1):
            p = p0.copy(); n = N(p); live = np.ones(len(p), bool); far = np.zeros(len(p)); z1 = z + 8 * sg; room = 0
            while 0 <= z1 < len(v) and room * mm < 1.2:
                l = np.flatnonzero(live); room += 8
                if len(l): e1 = E1(z1, v, um, cut, ins, bad); p1, q = mid(p[l], n[l], 6, e1); on = q >= r0; far[l[on]] = room * mm; p[l] = p1; live[l[~on]] = False
                z1 += 8 * sg
            for d in (.3, .6, 1.2):
                if room * mm >= d - 1e-6: t = W.setdefault(("up", d), [0, 0]); t[0] += len(far); t[1] += int((far >= d - 8 * mm).sum())
    E1.keep.clear(); full = sum(W[k][0] for k in W if k[0] == "way")
    for (k, a), (n, p) in sorted(W.items()): L.append([name, k, a, n * mm * mm if k != "up" else n, p / max(n, 1)])
    for u in (0, *HIGH): L.append([name, "high", u, area * mm * mm, H[u] / area])
    S = np.array(S); X = np.array(X)
    for u in (10, 25, 50, 75, 90): L.append([name, "along", u, len(S), float(np.percentile(S, u)) if len(S) else 0.])
    for u in (1, 2, 4, 8): L.append([name, "over", u, len(S), float((S >= u).mean()) if len(S) else 0.])
    Q = np.concatenate(Q).astype(float); sh = Q[:, 1] / Q[:, 0]
    for u in (10, 25, 50, 75, 90): L.append([name, "place", u, len(Q), float(np.percentile(sh, u))])
    for u, k in ((80, 3), (160, 2)): o = np.sort(Q[:, k])[::-1]; L.append([name, "gathered", u, len(Q), float(o[:max(1, round(len(o) / 10))].sum() / max(o.sum(), 1))])
    L.append([name, "size", "mm", area * mm * mm / 4, 2 * float(np.sqrt(area / 4 / np.pi)) * mm]); L.append([name, "foam", 0, 0, float((bad & ins(Z[1])).sum() / max(ins(Z[1]).sum(), 1))])
    if pics:
        from PIL import Image
        z = Z[1]; a = np.clip((F[z] - lv[0]) / (lv[1] - lv[0]), 0, 1.4) * 150 + 20; im = np.stack([a] * 3, -1); air = ~(F[z] > cut) & IN[z] & ~bad; _, op = gaps(air)
        for u, col in ((80, (40, 90, 200)), (160, (40, 180, 90)), (320, (240, 170, 30)), (640, (230, 40, 40))): im[op(u / um / 2)] = col
        i = IN[z]; im[i ^ nd.binary_erosion(i, iterations=3)] = 255; im[bad & i] = im[bad & i] * .5 + np.array([120, 0, 120]); y, x = c.astype(int); im[max(y - 12, 0):y + 12, max(x - 12, 0):x + 12] = (255, 0, 255); os.makedirs(pics, exist_ok=True); im = Image.fromarray(im.clip(0, 255).astype(np.uint8)); im.thumbnail((1400, 1400)); im.save(f"{pics}/{name}.jpg", quality=88)
    return L
def E1(z, v, um, cut, ins, bad):   # the gaps' half heights in one layer, kept: the starts of several layers pass through it
    if z not in E1.keep: E1.keep[z] = nd.distance_transform_edt(~(smooth(v, z, um) > cut) & ins(z) & ~bad).astype(np.float32)
    return E1.keep[z]
E1.keep = {}
def held(f):
    if not f.endswith(".zst"): return np.load(f, mmap_mode="r")
    import io, subprocess; return np.load(io.BytesIO(subprocess.run(["zstd", "-dc", f], check=True, capture_output=True).stdout))
def real1(q):
    import json, tempfile, io, contextlib; r, n, seed, pics, keep, only = q; from concurrent.futures import ThreadPoolExecutor; import realbox as R; R.RAW = True; z, lv, _ = R.row(r); um = float(r["um"]) * 2; say = io.StringIO()
    try:
        with tempfile.TemporaryDirectory() as T, contextlib.redirect_stdout(say):
            K = sorted(f for f in os.listdir(keep) if f.startswith(r["style"] + ".")) if keep and os.path.isdir(keep) else []
            if len(K) >= n: return r["style"], sum((slab(r["style"] + (f"@{i}" if i else ""), held(f"{keep}/{f}"), um, pics, only) for i, f in enumerate(K[:n])), []), "kept slabs " + " ".join(K[:n])
            def cut(lv, o, m, d="b"): d = f"{T}/{d}"; os.makedirs(d, exist_ok=True); t = np.fromfile(d + "/ct.u8", np.uint8).reshape(m) if R.rawbox(z, lv, o, m, d) else None; t is None or os.remove(d + "/ct.u8"); return t
            for up in (5, 4, 3):
                b = R.get(f"{R.BUCKET}{z}/{lv + up}/.zarray")
                if b: break
            else: return r["style"], None, "no coarse level"
            b1 = R.get(f"{R.BUCKET}{z}/{lv + 1}/.zarray")
            if not b1: return r["style"], None, "no level one coarser"
            sh, full = json.loads(b)["shape"], json.loads(b1)["shape"]; s = z.split("/")[0]; top = sh[0]
            if s in R.GP: top = min(top, (R.GP[s][1] >> (lv + up)) // 128 * 128)
            if top < 1: return r["style"], None, "nothing below the reserved part at the coarse level"
            A = cut(lv + up, [0, 0, 0], [top, sh[1], sh[2]]); k = max(1, int(round(150 / (um / 2 * 2 ** up)))); A = A[::k, ::k, ::k]; O = P.outline(A, um / 2 * 2 ** up * k); f = 2 ** (up - 1) * k; big = O.sum((1, 2)); L = []; g = np.random.default_rng(seed); did = []
            for c in g.permutation(min(top * 2 ** (up - 1), full[0]) // 128):
                lo, hi = c * 128 // f, min((c * 128 + 127) // f + 1, len(O))
                if hi <= lo or big[lo:hi].min() < .5 * np.median(big[big > 0]) or R.allowed(z, lv + 1, int(c) * 128 + 128, False): continue
                m = O[lo:hi].any(0); yy, xx = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0)); y0, y1, x0, x1 = (int(v) for v in (yy[0] * f // 128, min((yy[-1] + 1) * f, full[1]) // -128 * -1, xx[0] * f // 128, min((xx[-1] + 1) * f, full[2]) // -128 * -1)); v = np.zeros((128, (y1 - y0) * 128, (x1 - x0) * 128), np.uint8)
                def line(y):
                    w = np.flatnonzero(m[y * 128 // f:(y * 128 + 127) // f + 1].any(0))
                    if len(w): a, b2 = int(w[0] * f // 128), int(min(-(-(w[-1] + 1) * f // 128), x1)); t = cut(lv + 1, [int(c) * 128, y * 128, a * 128], [128, 128, (b2 - a) * 128], f"y{y}")
                    if len(w) and t is not None: v[:, (y - y0) * 128:(y - y0 + 1) * 128, (a - x0) * 128:(b2 - x0) * 128] = t
                with ThreadPoolExecutor(5) as e: list(e.map(line, range(y0, y1)))
                if keep: os.makedirs(keep, exist_ok=True); np.save(f"{keep}/{r['style']}.{len(did)}.part.npy", v); os.replace(f"{keep}/{r['style']}.{len(did)}.part.npy", f"{keep}/{r['style']}.{len(did)}.npy")
                L += slab(r["style"] if not did else f"{r['style']}@{len(did)}", v, um, pics, only); did.append(int(c) * 128 * 2)
                if len(did) == n: break
        return r["style"], L, f"at z {did}, below {top * 2 ** up}, {v.shape}"
    except SystemExit as e: return r["style"], None, str(e)
def made1(q):
    s, pics, only = q; name, d = s.split("=", 1); t = boxes.head(d); n = [int(v) for v in t["n"]]; um = float(t["um"][0]); v = np.memmap(d + "/ct.u8", np.uint8, "r", shape=tuple(n))
    if um > 14: return name, slab(name, v, um, pics, only), str(v.shape)
    m = [k // 2 for k in n]; o = np.zeros(m, np.uint8)
    for z in range(m[0]): o[z] = (v[2 * z:2 * z + 2, :m[1] * 2, :m[2] * 2].astype(np.uint16).sum(0).reshape(m[1], 2, m[2], 2).sum((1, 3)) + 4) >> 3
    return name, slab(name, o, um * 2, pics, only), str(o.shape)
def save(p, L): open(p, "w", newline="\n").write("name\tkind\tkey\tarea\tvalue\n" + "".join("\t".join(f"{x:.5g}" if isinstance(x, float) else str(x) for x in l) + "\n" for l in L))
def say(ps):
    D = {}; [D.setdefault(l[0], {}).__setitem__((l[1], l[2]), (float(l[3]), float(l[4]))) for p in ps for l in (x.rstrip("\n").split("\t") for x in open(p)) if l[0] != "name"]; real = [n for n in D if "@" not in n and n.startswith("PHerc")]; ours = [n for n in D if not n.startswith("PHerc")]; K = lambda k: sorted({q[1] for d in D.values() for q in d if q[0] == k}, key=lambda s: (float(s) if s.lstrip("-")[0].isdigit() else 0, s))
    for kind, what in (("way", "papyrus by the way from the core (0) to the edge (1)"), ("edge", "papyrus by mm from the edge"), ("core", "papyrus by mm from the core"), ("high", "part of the section in gaps at least so many um high (0: all air)"), ("along", "way along the sheet that a gap of 80 um stays open, mm: percentiles over open ground"), ("over", "part of that ground whose gap stays open for so many mm"), ("up", "part that stays open so many mm along the axis"), ("place", "papyrus in blocks of 1.2 mm of one section: percentiles, the loosest tenth to the fullest"), ("gathered", "part of the ground in gaps so high that lies in a tenth of the blocks (.1: spread evenly)"), ("size", "the section's widths, mm: shortest, longest, one over the other; mm: a circle of the same area"), ("flanks", "flanks: windows of 30 degrees of the sheets' outward direction with twice their share of the section; how many, and the part of the section in them (round: 0)"), ("straight", "way along the sheet until it has turned by 15 degrees, mm: percentiles over the section"), ("bend", "the sheets' bend, 1/mm, by the way from the core to the edge, median"), ("round", "the bend times the way to the core: 1 round, 0 flat"), ("flat", "part of the section whose sheets bend less than a circle of 20, 10, 5 mm; -2: more than one of 2 mm"), ("foam", "left out as foam")):
        k = K(kind)
        if not k: continue
        print(f"\n{what}\n{'':28s}" + "".join(f"{a[:7]:>7s}" for a in k)); T = []; ok = lambda d, a: (kind, a) in d and d[(kind, a)][0] >= (1 if kind in ("way", "edge", "core") else 0)
        row = lambda n, v: print(f"{n:28s}" + "".join("      -" if not np.isfinite(x) else f"{x:7.3f}" if abs(x) < 10 else f"{x:7.1f}" for x in v)); get = lambda n: [D[n][(kind, a)][1] if ok(D[n], a) else np.nan for a in k]
        for n in sorted(real): T.append(get(n)); row(n, T[-1])
        if T:
            import warnings; warnings.simplefilter("ignore"); [row(m, np.nanpercentile(T, q, axis=0)) for m, q in (("REAL a sixth lie below", 16), ("REAL median", 50), ("REAL a sixth lie above", 84))]
        for n in ours: row(n, get(n))
def main():
    from multiprocessing import Pool
    a = sys.argv[1:]; pr = int(C.arg(a, "--procs", 4)); pics = C.arg(a, "--pics", None)
    if a[:1] == ["real"]:
        import realbox as R; want = C.arg(a, "--scans", [], True); J = [(r, int(C.arg(a, "--n", 1)), int(C.arg(a, "--seed", 1)), pics, C.arg(a, "--keep", None), C.arg(a, "--only", None)) for r in R.table("painter.tsv") if r["rank"] == "1" and 8 <= float(r["um"]) < 11 and (not want or r["style"] in want)]; f = real1
    elif a[:1] == ["made"]: J = [(s, pics, C.arg(a, "--only", None)) for s in a[2:] if "=" in s]; f = made1
    elif a[:1] == ["say"]: return say(a[1:])
    else: sys.exit(__doc__)
    L = []
    with Pool(pr, maxtasksperchild=1) as p:
        for s, l, t in p.imap_unordered(f, J): print(s, t, flush=True); L += l or []; save(a[1], L)
    say([a[1]])
if __name__ == "__main__": main()
