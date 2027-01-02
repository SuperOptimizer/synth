"""rollput_check.py change WAS.raw MADE.raw PxQ | back WAS.raw MADE.raw BACK.raw PxQ: a smooth made-up change of flat windows, put into a roll by `rollflat.py put`, comes back when the roll is unrolled again"""
import sys
import numpy as np
from scipy.ndimage import gaussian_filter as gf
P, Q = (int(v) for v in sys.argv[-1].split("x")); n1 = P * Q * 37; V = lambda f: np.fromfile(f, "u1").reshape(-1, n1)
if sys.argv[1] == "change":   # a grain of some 3 pixels, 12 greys strong, in the layers of ink, on a third of the ground
    w = V(sys.argv[2]); m = w.copy(); g = np.random.default_rng(1); pr = np.zeros(32, "f4"); pr[11:18] = [.3, .7, 1, 1, 1, .7, .3]
    for i in range(len(w)): a = w[i, :P * Q * 32].reshape(P, Q, 32); d = gf(g.standard_normal(a.shape, "f4"), 1.3); on = gf(g.standard_normal((P, Q), "f4"), 12); d *= 12 / d.std() * pr * (on > np.quantile(on, .67))[..., None]; m[i, :P * Q * 32] = np.where(a > 0, np.clip(np.rint(a + d), 1, 255), 0).ravel()
    m.tofile(sys.argv[3]); print(len(w), "windows changed")
else:
    r = lambda f: V(f)[:, :P * Q * 32].reshape(-1, P, Q, 32)[..., 10:18].astype("f4"); w, m, b = (r(f) for f in sys.argv[2:5]); k = (w > 1) & (w < 254); d, e = (m - w)[k], (b - w)[k]; c = d != 0; like, s, rest = np.corrcoef(d[c], e[c])[0, 1], (d[c] * e[c]).sum() / (d[c] ** 2).sum(), np.sqrt(np.mean(e[~c] ** 2))
    print(f"put into the roll and unrolled again: like what was wanted by {like:.3f}, {s:.3f} of its strength; where nothing was wanted {rest:.2f} greys"); sys.exit(not (like > .9 and .85 < s < 1.1 and rest < 2))
