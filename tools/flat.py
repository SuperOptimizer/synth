"""flat.py BOX.. [--out PREFIX] [--n 3] [--json FILE]     sheets of a CT box laid flat, seen from the face, by the greys alone: the same for real boxes and for drawn ones
A box is a folder with ct.u8 and box.txt (um, n). The sheets must stand roughly across y or x. A smooth surface follows the slope of the sheets and is drawn into the middle of papyrus; the box is read on surfaces beside it, and
the two layers are the depths where streaks run most round the scroll and most along it: a picture each, PREFIX BOX-K{a,b}.npy (f32, 0 air, 1 papyrus, z along the first axis, a voxel a pixel; a: fibres round the scroll, b: along).
Figures, a layer (its fibres' direction found by the strongest streaks): see measure()."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import json, os, sys, numpy as np
from scipy import ndimage as nd
def load(d):
    t = boxes.head(d); n = [int(v) for v in t["n"]]; return np.fromfile(d + "/ct.u8", "u1").reshape(n), float(t["um"][0])
def surface(u, um, seed):
    """u [z][a][b], the sheets roughly across b: a smooth surface b = h(z, a) through seed (a place along b, 0 .. 1) that follows the sheets' slope and lies in the middle of papyrus; voxels"""
    from scipy.fft import dctn, idctn
    c = max(1, round(max(9.6 / um, max(u.shape) / 200))); n = [k // c for k in u.shape]; s = u[:n[0] * c, :n[1] * c, :n[2] * c].reshape(n[0], c, n[1], c, n[2], c).mean((1, 3, 5), dtype="f4"); g = [nd.gaussian_filter(s, 1, order=[int(i == k) for i in range(3)]) for k in range(3)]
    T = {(i, j): nd.gaussian_filter(g[i] * g[j], 3) for i in range(3) for j in range(i, 3)}; M = np.stack([np.stack([T[min(i, j), max(i, j)] for j in range(3)], -1) for i in range(3)], -2); v = np.linalg.eigh(M)[1][..., 2]; q = v[..., 2] + np.where(v[..., 2] < 0, -1e-3, 1e-3)
    sl = [np.clip(-v[..., k] / q, -1.2, 1.2) for k in (0, 1)]; H, W = n[:2]; zz, aa = np.meshgrid(np.arange(H), np.arange(W), indexing="ij"); h = np.full((H, W), seed * n[2], "f8")
    kz, ka = np.meshgrid(2 - 2 * np.cos(np.pi * np.arange(H) / H), 2 - 2 * np.cos(np.pi * np.arange(W) / W), indexing="ij"); E = kz + ka; E[0, 0] = 1
    for it in range(40):   # grad h = slope at h, in the least squares sense, the middle held
        p, r = [nd.map_coordinates(k, (zz, aa, h), order=1, mode="nearest") for k in sl]; dz = np.diff(p[:, :], axis=0) * 0 + .5 * (p[1:] + p[:-1]); da = .5 * (r[:, 1:] + r[:, :-1]); div = np.zeros((H, W)); div[:-1] += dz; div[1:] -= dz; div[:, :-1] += da; div[:, 1:] -= da
        f = dctn(-div, norm="ortho") / E; f[0, 0] = 0; f = idctn(f, norm="ortho"); f += seed * n[2] - f[H // 2, W // 2]; h = .5 * h + .5 * f
    D = np.arange(-6, 7)
    for w in (10, 5, 3):   # into the middle of papyrus, smoothly
        C = np.stack([nd.gaussian_filter(nd.map_coordinates(nd.gaussian_filter(s, 1.5), (zz, aa, h + d), order=1, mode="nearest"), w) for d in D]); C -= .02 * C.std() * (D ** 2)[:, None, None]; h = h + nd.gaussian_filter(D[C.argmax(0)].astype("f8"), w)
    return h, c
def peel(u, um, h, c):
    """the greys on surfaces 4.8 um (or a voxel) apart, up to 90 um to either side: [depth][z][a], nan outside the box"""
    H, W = h.shape; zz, aa = np.meshgrid((np.arange(H * c) + .5) / c - .5, (np.arange(W * c) + .5) / c - .5, indexing="ij"); f = (nd.map_coordinates(h, (zz, aa), order=3, mode="nearest") + .5) * c - .5; gz, ga = np.gradient(f); l = np.sqrt(1 + gz ** 2 + ga ** 2)
    zi, ai = np.meshgrid(np.arange(H * c), np.arange(W * c), indexing="ij"); st = max(4.8 / um, 1); K = np.arange(-int(90 / um / st), int(90 / um / st) + 1); O = np.empty((len(K), H * c, W * c), "f4")
    for i, k in enumerate(K): d = k * st / l; x = (zi - d * gz, ai - d * ga, f + d); O[i] = nd.map_coordinates(u, x, order=1, mode="nearest", output="f4"); O[i][np.any([(a < 0) | (a > m - 1) for a, m in zip(x, u.shape)], 0)] = np.nan
    return O, K * st * um
def lines(p, um):
    """power of streaks along either axis, 30 - 300 um across: (along the second axis, along the first)"""
    g, m = fill(p, 300 / um); d = np.where(m, p - g, 0); F = abs(np.fft.fft2(d)) ** 2; fy, fx = np.meshgrid(*[np.fft.fftfreq(k, um * 1e-3) for k in d.shape], indexing="ij"); fr = np.hypot(fy, fx); b = (fr > 1000 / 300) & (fr < 1000 / 30); return [float(F[b & (abs(q) < .3 * abs(o))].sum() / max(m.sum(), 1)) for q, o in ((fx, fy), (fy, fx))]
def layers(O, dep, um):
    """the two layers' depths: where streaks run most along the one axis and where most along the other, within 60 um of the middle; and the pictures: three depths' mean"""
    P = np.array([lines(o, um) for o in O]); P = nd.uniform_filter1d(P, 3, axis=0); q = P / P.sum(1, keepdims=True) * np.sqrt(P.sum(1, keepdims=True)); near = abs(dep) <= 60; R = []
    for k in (0, 1): i = int(np.where(near, q[:, k], -1).argmax()); i = min(max(i, 1), len(O) - 2); R.append((dep[i], O[i - 1:i + 2].mean(0)))
    return R
def fill(s, w):
    m = np.isfinite(s).astype("f4"); return nd.gaussian_filter(np.where(m > 0, s, 0), w) / np.maximum(nd.gaussian_filter(m, w), 1e-3), m > 0
def turn(s, deg, fillv):   # the picture turned so that the fibres run along the second axis
    return nd.rotate(np.where(np.isfinite(s), s, fillv), deg, order=1, reshape=False, cval=fillv), nd.rotate(np.isfinite(s).astype("f4"), deg, order=1, reshape=False, cval=0) > .99
def measure(s, um, ground):
    """dir: degrees of the strongest streaks from the box's horizontal; aniso: power of lines within 10 degrees of it over that of the crosswise ones, at 30 - 300 um; line_x: grey's relative spread across the fibres of lines averaged 400 um along them, bands of
    period 15-40, 40-100, 100-300, 300-900 um; len_x: how alike the picture is 100, 300, 1000 um along the fibre, same bands taken together over 30 um: r"""
    g, m = fill(s, 400 / um); d = np.where(m, s - g, 0) / ground; F = np.fft.fftshift(abs(np.fft.fft2(d)) ** 2); n = [np.fft.fftshift(np.fft.fftfreq(k, um * 1e-3)) for k in d.shape]; fy, fx = np.meshgrid(*n, indexing="ij"); fr = np.hypot(fy, fx); an = np.degrees(np.arctan2(fy, fx)) % 180; b = (fr > 1000 / 300) & (fr < 1000 / 30)
    P = np.array([F[b & (abs((an - a + 90) % 180 - 90) < 6)].mean() for a in range(0, 180, 3)]); a = int(P.argmax()) * 3; band = lambda x: F[b & (abs((an - x + 90) % 180 - 90) < 10)].mean(); deg = (a - 90 + 90) % 180 - 90
    r, k = turn(np.where(m, d, np.nan), deg, 0.); r = np.where(k, r, 0); R = dict(dir=deg, aniso=float(band(a) / band(a + 90)))
    q = max(1, int(400 / um)); A = nd.uniform_filter1d(r, q, axis=1); K = nd.uniform_filter1d(k.astype("f4"), q, axis=1) > .95
    for lo, hi in ((15, 40), (40, 100), (100, 300), (300, 900)):
        x = nd.gaussian_filter1d(A, lo / um / 5, axis=0) - nd.gaussian_filter1d(A, hi / um / 5, axis=0); R[f"line_{lo}"] = float(x[K].std()) if K.sum() > 500 and lo / um > 3 else np.nan
    x = nd.gaussian_filter1d(r, 30 / um / 2.5, axis=0) - nd.gaussian_filter1d(r, 300 / um / 2.5, axis=0)
    for L in (100, 300, 1000):
        j = int(L / um); R[f"len_{L}"] = np.nan
        if j < x.shape[1] - 5:
            kk = k[:, j:] & k[:, :-j]
            if kk.sum() > 2000: R[f"len_{L}"] = float((x[:, j:] * x[:, :-j])[kk].mean() / np.sqrt((x[:, j:][kk] ** 2).mean() * (x[:, :-j][kk] ** 2).mean()))
    return R
def bundles(p, um, tile=500):
    """p: 0 air, 1 papyrus. Tiles of tile um full of papyrus, both directions of streaks: what stands out as a line as long as the tile (three quarters of it: 375 um). A list of lines: (direction, width at half height um, height, share of 100 um pieces along the tile on which it stands out by a
    third of its height, distance to the next um); and a list of tiles: (direction, relative spread of the lines' profile over 40 - 400 um, the same of the picture there, spread of the fine lines' profile: 12 - 40 um)"""
    k = int(tile / um); L, T = [], []; full = nd.gaussian_filter(np.nan_to_num(p), 20 / um) > .5
    for z in range(0, p.shape[0] - k + 1, k // 2):
        for a in range(0, p.shape[1] - k + 1, k // 2):
            t = p[z:z + k, a:a + k]
            if not np.isfinite(t).all() or full[z:z + k, a:a + k].mean() < .9: continue
            for dr in (0, 1):
                best = None
                for deg in range(-24, 25, 3):   # streaks along the second axis after turning
                    q = t if dr == 0 else t.T; r = nd.rotate(q, deg, order=1, reshape=False, mode="reflect") if deg else q; m = r[k // 8:-k // 8, k // 8:-k // 8]; f = m.mean(1); f = nd.gaussian_filter1d(f, 8 / um) - nd.gaussian_filter1d(f, 170 / um)
                    if best is None or f.std() > best[0]: best = (f.std(), f, m)
                sd, f, m = best; b = nd.gaussian_filter(m, 8 / um) - nd.gaussian_filter(m, 170 / um); fine = m.mean(1); fine = nd.gaussian_filter1d(fine, 5 / um) - nd.gaussian_filter1d(fine, 16 / um); T.append((dr, float(sd), float(b.std()), float(fine.std()) if um < 4 else np.nan))
                import scipy.signal as sg
                q, i = sg.find_peaks(f, prominence=.03); w = sg.peak_widths(f, q, .5)[0] * um; n = max(1, int(100 / um)); P = np.stack([m[:, j:j + n].mean(1) for j in range(0, m.shape[1] - n + 1, n)]); P = nd.gaussian_filter1d(P, 8 / um, axis=1) - nd.gaussian_filter1d(P, 170 / um, axis=1)
                for j, c in enumerate(q): L.append((dr, float(w[j]), float(i["prominences"][j]), float((P[:, max(0, c - 1):c + 2].mean(1) > f[c] / 3).mean()), float((q[j + 1] - c) * um) if j + 1 < len(q) else np.nan))
    return L, T
def table(P, um):
    A = [bundles(p, um) for p in P]; L = np.array([x for a in A for x in a[0]]).reshape(-1, 5); T = np.array([x for a in A for x in a[1]]).reshape(-1, 4)
    if len(T) < 2: return None
    big = L[L[:, 2] > .08]; q = lambda v: " ".join("%.3g" % x for x in np.nanpercentile(v, [10, 50, 90])) if np.isfinite(v).any() else "-"; area = len(T) * (.75 * .9) ** 2   # mm2 looked at, counted once a direction
    return dict(tiles=len(T) // 2, lines_mm=len(L) / area * .675, width=q(L[:, 1]), height=q(L[:, 2]), kept=q(L[:, 3]), apart=q(L[:, 4]), strong_mm=len(big) / area * .675, strong_width=q(big[:, 1]) if len(big) else "-", strong_kept=q(big[:, 3]) if len(big) else "-", profile=q(T[:, 1]), share=q(T[:, 1] / T[:, 2]), fine=q(T[:, 3]))
def straps(p, um):
    """where fine lines run one way and where none do. By the greys' slopes at 5 um, over windows of 50 um in papyrus: coh 0 (no direction) .. 1 (lines). lined, plain: shares with coh over .5 and under .2; both ways: the lesser of the two directions' shares of the lined;
    wander: how far lines turn from the usual direction of the 1 mm around them, degrees, middle and 90 %: 0 where straight; edge: the steepest tenth of the slopes across the lines, at 5 um, a step of air to papyrus over 1 um x 1000"""
    ok = np.isfinite(p); ok &= nd.uniform_filter(ok.astype("f4"), int(60 / um)) > .999; q = np.nan_to_num(p); g = [nd.gaussian_filter(q, 5 / um, order=o) for o in ((1, 0), (0, 1))]; W = 50 / um / 2; J = [nd.gaussian_filter(a, W) for a in (g[0] ** 2, g[1] ** 2, g[0] * g[1])]
    ok &= nd.gaussian_filter(q, 25 / um) > .45; tr = J[0] + J[1]; c = np.hypot(J[0] - J[1], 2 * J[2]) / np.maximum(tr, 1e-12); th = .5 * np.arctan2(2 * J[2], J[0] - J[1])   # the slope's direction, from the first axis
    L = ok & (c > .5); e4 = np.exp(4j * th) * L; m = [nd.uniform_filter(v.astype("f4"), int(1000 / um), mode="constant") for v in (e4.real, e4.imag)]; ref = np.arctan2(m[1], m[0]); dv = np.degrees(np.abs(np.angle(np.exp(1j * (4 * th - ref))))) / 4
    a = np.abs(np.cos(th[L] - np.angle(e4.sum()) / 4)) > .707 if L.any() else np.zeros(1); return dict(area=ok.sum() * (um * 1e-3) ** 2, lined=L.sum() / max(ok.sum(), 1), plain=(ok & (c < .2)).sum() / max(ok.sum(), 1), both=min(a.mean(), 1 - a.mean()), wander=np.percentile(dv[L], [50, 90]) if L.any() else [np.nan] * 2, edge=1000 * np.percentile(np.sqrt(tr[ok]), 90) / um if ok.any() else np.nan)
def body(u, um):
    """the cut across the sheets, by the greys alone. A sheet's body: what is brighter than half way from air to papyrus at 5 um, with every opening narrower than 40 um closed. empty: share of the body that is not bright; solid: share of the whole box that is bright;
    thick: length of the body's runs across the sheets, um, 10, 50, 90 %; fine: relative unevenness inside bright papyrus at 5 - 15 um"""
    c = max(1, round(4.8 / um)); n = [k // c * c for k in u.shape]; s = u[:n[0], :n[1], :n[2]].reshape(n[0] // c, c, n[1] // c, c, n[2] // c, c).mean((1, 3, 5), dtype="f4"); w = um * c; s = nd.gaussian_filter(s, 2.5 / w)
    H, e = np.histogram(s[s > 0], 200); H = nd.gaussian_filter1d(H.astype("f8"), 2); top = s[s > 0]; low = e[:-1] < .5 * (np.percentile(top, 1) + np.percentile(top, 80)); air = e[int(np.where(low, H, 0)[:int(low.sum())].argmax())]; pap = np.median(top[top > (air + np.percentile(top, 95)) / 2]); on = s > (air + pap) / 2
    r = 20 / w; far = nd.distance_transform_edt(~on) <= r; b = nd.distance_transform_edt(far) > r; m = int(r) + 2; b, on, s = (v[m:-m, m:-m, m:-m] for v in (b, on, s)); g = [np.abs(np.diff(s, axis=k)).mean() for k in (1, 2)]; v = (b if g[1] > g[0] else b.transpose(0, 2, 1)).reshape(-1, b.shape[2] if g[1] > g[0] else b.shape[1])[::7]
    q = np.diff(np.pad(v.astype("i1"), ((0, 0), (1, 1))), axis=1); lo, hi = np.argwhere(q == 1), np.argwhere(q == -1); k = (lo[:, 1] > 0) & (hi[:, 1] < v.shape[1]); f = s - nd.gaussian_filter(s, 15 / w); deep = nd.distance_transform_edt(on) * w > 12
    return dict(air=float(air), papyrus=float(pap), empty=float((b & ~on).sum() / b.sum()), solid=float(on.mean()), thick=np.percentile((hi - lo)[k, 1] * w, [10, 50, 90]), fine=float(f[deep].std() / (pap - air)))
def main():
    a = sys.argv[1:]; op = lambda k, d: a.pop(a.index(k) + 1) if k in a else d; pre, most, js = op("--out", ""), int(op("--n", "3")), op("--json", ""); a = [v for v in a if v[:2] != "--"]; J = {}
    if a[:1] == ["bundles"]:   # flat.py bundles UM FILE.npy ..
        for k, v in (table([np.load(f) for f in a[2:]], float(a[1])) or {"no tile": "full of papyrus"}).items(): print(f"{k:14s}", v if isinstance(v, str) else "%.3g" % v)
        return
    if a[:1] == ["body"]:   # flat.py body BOX ..
        for d in a[1:]: print(f"{d[-24:]:24s}", " ".join(f"{k} {np.array2string(np.asarray(v), precision=3)}" for k, v in body(*load(d)).items()), flush=True)
        return
    if a[:1] == ["straps"]:   # flat.py straps UM FILE.npy ..
        for f in a[2:]: print(f"{os.path.basename(f)[:-4]:22s}", " ".join(f"{k} {np.array2string(np.asarray(v), precision=3)}" for k, v in straps(np.load(f), float(a[1])).items()), flush=True)
        return
    if not a: sys.exit(__doc__)
    for d in a:
        u, um = load(d); s = nd.zoom(u[::4, ::4, ::4].astype("f4"), 1) if um < 4 else u.astype("f4"); s = nd.gaussian_filter(s, 1.5); g = [np.abs(np.diff(s, axis=k)).mean() for k in (1, 2)]
        v = u.transpose(0, 2, 1) if g[0] > g[1] else u; t = nd.gaussian_filter(v[::2, ::2, ::2].astype("f4"), 1); air, pap = np.percentile(t[t > 0], [5, 80]); nm = os.path.basename(os.path.normpath(d))
        for i in range(most):
            h, c = surface(v, um, (i + 1) / (most + 1)); O, dep = peel(v, um, h, c)
            for n, (z, p) in zip("ab", layers(O, dep, um)):
                R = measure(p, um, pap - air); R["um"], R["depth"], R["papyrus"] = um, float(z), float(np.nanmean(p > (air + pap) / 2)); J[f"{nm}-{i}{n}"] = R; print(f"{nm[-28:]}-{i}{n}", *(f"{k} {x:.3g}" for k, x in R.items()), flush=True)
                if pre: np.save(f"{pre}{nm}-{i}{n}.npy", ((p - air) / (pap - air)).astype("f4"))
    if js: json.dump(J, open(js, "w"))
if __name__ == "__main__": main()
