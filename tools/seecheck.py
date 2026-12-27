"""seecheck.py BOX..: does `see` say what the picture shows? At the places half way between two sheets (ph half a whole number) that lie .02 mm or less from papyrus on both sides:
how deep the grey dips there against the sheets on its two sides, as a share of papyrus less air, by `see`. Where see is high a dip should show, where none shows see should be low."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import sys, numpy as np
from scipy import ndimage as nd
def box(d):
    t = boxes.head(d); n = [int(v) for v in t["n"]]; h = [v // 2 for v in n]; r = lambda k, ty, *s: np.fromfile(f"{d}/{k}", ty).reshape(*h, *s)
    u = np.fromfile(d + "/ct.u8", "u1").reshape(n).astype("f4"); ph, m, see, N = r("ph.f32", "f4"), r("m.u8", "u1"), r("see.u8", "u1"), r("n.i8", "i1", 3) / 127.; um = float(t["um"][0]); a, p = (float(v) for v in t["grey"]); return u, ph, m, see, N, um, a, p
def main():
    S, D, C = [], [], []
    for d in sys.argv[1:]:
        u, ph, m, see, N, um, a, p = box(d); cell = 2 * um; near = nd.distance_transform_edt((m & 1) == 0) * cell; on = np.isfinite(ph); f = np.where(on, ph - np.floor(np.where(on, ph, 0)), 0)
        k = int(90 / cell) + 1
        for mid in (0, 1):   # 1: the middles of sheets, where no seam is: what texture alone does
            q = np.argwhere(on & ((abs(f - .5) < .06) if not mid else (f < .06) & ((m & 17) == 1)) & (near < 20)); q = q[((q >= k) & (q < np.array(ph.shape) - k)).all(1)]
            if len(q) < 100: continue
            q = q[np.random.default_rng(0).integers(0, len(q), 20000)]; n = N[tuple(q.T)]; t = np.arange(-80, 80.1, 4); X = nd.map_coordinates(u, ((q[:, None] * 2 + .5) + t[None, :, None] / um * n[:, None]).reshape(-1, 3).T, order=1).reshape(len(q), -1)
            i = abs(t) <= 14; L = X[:, t < -10].max(1); R = X[:, t > 10].max(1); dip = (np.minimum(L, R) - X[:, i].min(1)) / (p - a)
            if mid: C.append(dip)
            else: D.append(dip); S.append(see[tuple(q.T)] / 255)
    S, D = np.concatenate(S), np.concatenate(D); print(f"{len(S)} places between close sheets; a dip of .1 and more shows at {100 * (D > .1).mean():.0f} %, of .25 at {100 * (D > .25).mean():.0f} %; in the middle of sheets, by texture alone: {100 * (np.concatenate(C) > .1).mean():.0f} %, {100 * (np.concatenate(C) > .25).mean():.0f} %, middle {np.median(np.concatenate(C)):.2f}")
    for a, b in ((0, .05), (.05, .15), (.15, .3), (.3, .5), (.5, .75), (.75, 1.01)):
        i = (S >= a) & (S < b); print(f"  see {a:.2f} - {min(b, 1):.2f}: {100 * i.mean():5.1f} % of them, dip {np.median(D[i]) if i.any() else np.nan:.2f}, shows (.1) at {100 * (D[i] > .1).mean() if i.any() else np.nan:.0f} %")
if __name__ == "__main__": main()
