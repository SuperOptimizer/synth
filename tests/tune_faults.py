"""tune_faults.py OUTDIR [--pitch P]: a stand-in box by formula (paintcheck.py's spiral) with labels, and copies whose picture has one known fault, for paint's locks. OUTDIR/box, and OUTDIR/NAME for:
grey (gain and offset), fine (detail of a voxel), s10 s20 s50 (every sheet moved along the turn by that share of a spacing), gone (one sheet turned to air), more (one more sheet between two), gap (a clump in a wide gap)"""
import os, subprocess, sys
import numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from paintcheck import field, box
o = sys.argv[1]; P = float(sys.argv[sys.argv.index("--pitch") + 1]) if "--pitch" in sys.argv else .2
b = o + "/box"; subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "paintcheck.py"), "make", b, "--org", "5,3,4", "--n", "96,128,128", "--pitch", str(P)], check=True)
q = box(b); s = q["um"] / 1e3; n = q["n"]; k0 = np.rint(q["org"] / s); ax = [(np.arange(m) + k + .5) * s for m, k in zip(n, k0)]
ph = field(ax[0][:, None, None], ax[1][None, :, None], ax[2][None, None, :], P)
FILL = .72 if P < .3 else .4                       # with wide gaps, sheets are thinner
def draw(ph, f=FILL): return nd.gaussian_filter(np.clip((f / 2 - np.abs(ph - np.rint(ph))) * 12 + .5, 0, 1), .7)
def put(d, a):
    os.makedirs(f"{o}/{d}", exist_ok=True); r = np.random.default_rng(1); np.clip(np.rint(45 + 80 * a + 3 * r.standard_normal(a.shape)), 1, 255).astype(np.uint8).tofile(f"{o}/{d}/ct.u8")
a = draw(ph); put("box", a)
put("same", a); put("grey", (a - .5) * 1.12 + .53); r = np.random.default_rng(2); put("fine", a + .12 * r.standard_normal(a.shape))
for t in (10, 20, 50): put(f"s{t}", draw(ph + t / 100))
t = int(np.rint(np.median(ph))); put("gone", np.where(np.rint(ph) == t, 0, a))
h = ph - t; put("more", np.maximum(a, nd.gaussian_filter(np.clip((.14 - np.abs(h - .5)) * 12 + .5, 0, 1), .7)))
d = nd.distance_transform_edt(a < .3); c = np.unravel_index(np.argmax(np.where(np.all(np.indices(d.shape) > 40, 0) & np.all(np.indices(d.shape) < np.array(d.shape)[:, None, None, None] - 40, 0), d, 0)), d.shape)
g = sum((i - j) ** 2 for i, j in zip(np.indices(d.shape), c)) < 5 ** 2; put("gap", np.maximum(a, nd.gaussian_filter(g.astype(float), .7))); print(f"widest gap near {c}: {d[c]:.1f} voxels to the next papyrus")
