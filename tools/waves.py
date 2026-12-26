"""waves.py LABEL BOX..      how sheets bend along their way round the scroll, by length: real against drawn. A line is followed along the sheets in the slice, by the normals (measure.py's Dirs), and its direction taken every 2 voxels:
    kappa    bending, 1/mm, over .12 mm: 10/50/90/99 %
    waves    the bending's power by wavelength, in steps of a third of an octave from .25 mm to the way's length: the share of the direction's variance (degrees^2) in each. A hump is a wave of one length, buckling; real papyrus falls
             off evenly. A way is as long as the box allows, 3/4 of its side; its mean and its slope over the way are taken out first, so a long even bend does not count
    packs    how alike sheets .15, .3, .6, 1.2 mm apart bend at the same place, 1: the same, 0: nothing in common. Over .4 mm along the way
Boxes hold ct.u8 and box.txt; those finer than 4 um are averaged 4 x 4 x 4. The middle SIDE^3 (256) voxels are used. AXIS=z: along the scroll instead of round it. SHOW=DIR: pictures of the ways, to see that they follow the sheets."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure as M
from multiprocessing import Pool
from scipy import ndimage as nd
STEP, SIDE = 2., int(os.environ.get("SIDE", 256))
def follow(D, p, sgn, n):   # n steps along the sheets in the slice; the direction as an angle, its trust
    p = p.copy(); last = None; th = np.zeros((len(p), n), np.float32); tr = np.zeros((len(p), n), np.float32); at = np.zeros((len(p), n, 3), np.float32)
    for i in range(n):
        N, w = D(p); d = np.stack([np.zeros(len(p)), -N[:, 2], N[:, 1]], 1); f = np.linalg.norm(d, axis=1); d /= np.maximum(f, 1e-6)[:, None]
        if last is None: d *= sgn[:, None]
        else: d *= np.where((d * last).sum(1) < 0, -1, 1)[:, None]
        last = d; th[:, i] = np.arctan2(d[:, 1], d[:, 2]); tr[:, i] = np.where(f > .5, w, 0); at[:, i] = p; p = p + STEP * d
    return np.unwrap(th, axis=1), tr, at
def show(v, at, d):   # the ways near the middle slice, over it
    from PIL import Image
    z = v.shape[0] // 2; k = 4; im = np.repeat(np.repeat(np.clip(v[z], 0, 255).astype(np.uint8), k, 0), k, 1); im = np.stack([im] * 3, -1); w = at[(abs(at[:, :, 0] - z) < 5).all(1)][:40]
    for i, t in enumerate(w):
        t = np.concatenate([t[:-1] + (t[1:] - t[:-1]) * f for f in (0, .25, .5, .75)]); q = np.rint((t[:, 1:] + .5) * k).astype(int).clip(0, im.shape[0] - 1); im[q[:, 0], q[:, 1]] = [(255, 60, 60), (60, 255, 60), (90, 160, 255), (255, 220, 0)][i % 4]
    Image.fromarray(im).save(os.environ["SHOW"] + "/" + os.path.basename(d) + ".png")
def one(d):
    v, um = M.boxof(d); v = np.asarray(v).astype("f4")
    if um < 4: v, um = M.down(v, 4), um * 4
    c = [max((k - SIDE) // 2, 0) for k in v.shape]; v = v[tuple(slice(k, k + SIDE) for k in c)]
    if os.environ.get("AXIS") == "z":   # the cut that holds the axis and the way the sheets face most
        m = np.argwhere(np.ones([k // 16 for k in v.shape])) * 16. + 8; N, w = M.Dirs(v, 2.5)(m); v = v.transpose((2, 0, 1) if (abs(N[:, 1]) * w).sum() > (abs(N[:, 2]) * w).sum() else (1, 0, 2))
    n = np.array(v.shape); rng = np.random.default_rng(5); D = M.Dirs(v, 2.5); g = v[v > 0]; T = M.otsu(np.bincount(np.clip(g, 0, 255).astype(np.uint8), minlength=256)); mm = um * 1e-3; half = int(.375 * min(n[1:]) / STEP); m = 9000
    p = np.stack([rng.uniform(8, n[0] - 9, m), rng.uniform(.3 * n[1], .7 * n[1], m), rng.uniform(.3 * n[2], .7 * n[2], m)], 1); p = p[M.samp(nd.gaussian_filter(v, .8), p) > T]; one_ = np.ones(len(p))
    a, ta, pa = follow(D, p, one_, half + 1); b, tb, pb = follow(D, p, -one_, half + 1); b = b + np.pi; b += 2 * np.pi * np.rint((a[:, :1] - b[:, :1]) / (2 * np.pi)); th = np.concatenate([b[:, :0:-1], a], 1); tr = np.concatenate([tb[:, :0:-1], ta], 1); at = np.concatenate([pb[:, :0:-1], pa], 1)
    ok = ((at > 3) & (at < n - 4)).all((1, 2)) & (tr.mean(1) > .55) & (np.percentile(tr, 5, axis=1) > .25); th, at = th[ok], at[ok]
    if os.environ.get("SHOW"): show(v, at, d)
    if len(th) < 40: return None
    k = max(int(round(.06 / (STEP * mm))), 1); ka = (th[:, 2 * k:] - th[:, :-2 * k]) / (2 * k * STEP * mm)   # 1/mm
    L = th.shape[1]; s = np.linspace(-1, 1, L); x = th - th.mean(1, keepdims=True); x = x - (x * s).sum(1, keepdims=True) / (s * s).sum() * s; w = np.hanning(L + 2)[1:-1]; F = abs(np.fft.rfft(np.degrees(x) * w, axis=1)) ** 2 * 2 / (L * (w * w).sum()); fr = np.fft.rfftfreq(L, STEP * mm)
    e = 2 ** (np.arange(-6, 13) / 3.) / 1.; P = np.array([F[:, (fr > 1 / y) & (fr <= 1 / x_)].sum(1).mean() if ((fr > 1 / y) & (fr <= 1 / x_)).any() else np.nan for x_, y in zip(e[:-1], e[1:])]); c = L // 2; q = at[:, c]; N, _ = D(q); r = max(int(.2 / (STEP * mm)), 1); C = []
    kc = th[:, c + r] - th[:, c - r]
    for off in (.15, .3, .6, 1.2):
        z = q + off / mm * N; in_ = ((z > 8) & (z < n - 9)).all(1); z = z[in_]; sg = np.where((np.stack([np.zeros(len(z)), -D(z)[0][:, 2], D(z)[0][:, 1]], 1) * (at[in_, c + 1] - at[in_, c - 1])).sum(1) < 0, -1., 1.)
        if len(z) < 40: C.append(np.nan); continue
        a1, t1, p1 = follow(D, z, sg, r + 1); b1, t2, p2 = follow(D, z, -sg, r + 1); b1 = b1 + np.pi; b1 += 2 * np.pi * np.rint((a1[:, :1] - b1[:, :1]) / (2 * np.pi)); k2 = a1[:, -1] - b1[:, -1]; g_ = (t1.min(1) > .25) & (t2.min(1) > .25); x1, x2 = np.clip(kc[in_][g_], -1.5, 1.5), np.clip(k2[g_], -1.5, 1.5); C.append(np.corrcoef(x1, x2)[0, 1] if g_.sum() > 40 else np.nan)
    return np.percentile(abs(ka), [10, 50, 90, 99]), P, np.array(C), L * STEP * mm, x.std(1).mean() * 57.3
def main():
    if len(sys.argv) < 3: sys.exit(__doc__)
    with Pool(int(os.environ.get("NP", 8))) as p: R = [r for r in p.imap(one, sys.argv[2:]) if r]
    if not R: sys.exit("no box with ways enough")
    K, P, C = (np.array([r[i] for r in R]) for i in range(3)); e = 2 ** (np.arange(-6, 13) / 3.); f = lambda a: "/".join(f"{x:.2f}" for x in a); q = lambda a: np.nanpercentile(a, [10, 50, 90], 0)
    print(f"{sys.argv[1]}: {len(R)} boxes, ways of {R[0][3]:.2f} mm; bending 10/50/90/99 % {f(np.median(K, 0))} a mm (half {f(q(K)[:, 1])}, 90 % {f(q(K)[:, 2])}, 99 % {f(q(K)[:, 3])}); direction's spread {np.median([r[4] for r in R]):.1f} degrees")
    ok = np.isfinite(P).any(0); Q = np.nanpercentile(P[:, ok], [10, 50, 90], 0); w = (e[:-1] * e[1:])[ok] ** .5
    print("  wavelength, mm " + " ".join(f"{x:6.2f}" for x in w)); [print(f"  {n:14s} " + " ".join(f"{x:6.2f}" for x in Q[i])) for i, n in ((1, "power, middle"), (0, "10 %"), (2, "90 %"))]
    print("  packs, .15 .3 .6 1.2 mm apart: " + f(np.nanmedian(C, 0)) + "  (10 % " + f(q(C)[0]) + ", 90 % " + f(q(C)[2]) + ")")
if __name__ == "__main__": main()
