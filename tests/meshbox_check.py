"""meshbox_check.py SCROLL.scr BOXDIR WORK [--shift UM] [--wave UM] [--hole P] [--meshbox out/meshbox]: is a box that src/meshbox.c makes from a scroll's own surface and picture the box the renderer drew?
BOXDIR: from `render --cell 4 --um 2.4 --labels 1`. The surface is cut out of the scroll's points, its turns counted by the angle round the axis (tools/surfs.py), moved off its sheet by --shift, and by a slow wave of +- --wave, and a share --hole of it is taken out.
Prints how far turn, normal and papyrus are from the renderer's where both know them, and fails (exit 1) over the marks at its end"""
import os, subprocess, sys, numpy as np
from scipy.ndimage import gaussian_filter
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "tools")); import surfs
a = sys.argv[1:]; o = dict(shift=0., wave=0., hole=0., meshbox=os.path.join(H, "..", "out", "meshbox"), snap=0., thick=16., wide=8)
while any(x.startswith("--") for x in a): i = next(i for i, x in enumerate(a) if x.startswith("--")); k = a[i][2:]; o[k] = type(o[k])(a[i + 1]); del a[i:i + 2]
scr, box, work = a; B = {l.split()[0]: l.split()[1:] for l in open(box + "/box.txt") if l.strip()}; um = float(B["um"][0]); org = np.array([float(v) for v in B["org"]]); n = int(B["n"][0])
h = np.fromfile(scr, "u1", 256); nu, nv = h[16:32].view("<i8"); X = np.fromfile(scr, "<f4", nu * nv * 3, offset=256).reshape(nu, nv, 3)
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt
q = 6; mm = n * um * 1e-3; near = ((X > org - .6) & (X < org + mm + .6)).all(-1); j = np.flatnonzero(near.any(0)); u = near.any(1); st = np.flatnonzero(np.diff(np.r_[0, u.astype(int), 0])); c = n // 4; p0 = np.fromfile(box + "/ph.f32", "f4").reshape(c, c, c); S = []; rg = np.random.default_rng(1)
for lo, hi in zip(st[::2], st[1::2]):   # each stretch of the sheet that passes by; its points are .3 mm apart, too far for a flat quad on a crushed sheet: cubic between them, as the renderer has it
    lo, hi = max(lo - 4, 0), min(hi + 4, nu); Y = X[lo:hi, max(j[0] - 4, 0):j[-1] + 5].astype("f8"); Y = CubicSpline(np.arange(Y.shape[1]), Y, axis=1)(np.arange((Y.shape[1] - 1) * q + 1) / q); Y = CubicSpline(np.arange(len(Y)), Y, axis=0)(np.arange((len(Y) - 1) * q + 1) / q)
    P = ((Y - org) / (um * 1e-3) - .5).transpose(1, 0, 2); i = np.floor(P / 4 + .125).astype(int); m = ((i >= 0) & (i < c)).all(-1)
    if not m.any(): continue
    K = np.full(P.shape[:2], np.nan); K[m] = np.round(p0[tuple(i[m].T)]); K = K[tuple(distance_transform_edt(~m, return_indices=True)[1])]   # the turn as the drawing has it on the sheet: this checks what is made of it, not the counting
    N = surfs.normals(P) * (sg := -h[48:56].view("<f8")[0]); g = gaussian_filter(rg.normal(size=P.shape[:2]), 6); g /= g.std(); P = P + N * ((o["shift"] + o["wave"] * g) / um)[..., None]
    if o["hole"]: g = gaussian_filter(rg.normal(size=P.shape[:2]), 3); P = np.where((g < np.quantile(g, o["hole"]))[..., None], np.nan, P)
    S += surfs.crop(P, K, np.ones(P.shape[:2], "f4"), sg, n, 40)
os.makedirs(work, exist_ok=True); surfs.write(work + "/s.surfs", S); print(len(S), "pieces of surface")
r = subprocess.run([o["meshbox"], work + "/s.surfs", box + "/ct.u8", work + "/box", "--n", str(n), "--um", str(um), "--snap", str(o["snap"]), "--thick", str(o["thick"]), "--wide", str(o["wide"]), "--measure", "1", "--text", "real test\nseed 0"], capture_output=True, text=True); print(r.stdout, r.stderr[-500:])
if r.returncode: sys.exit(1)
rd = lambda d, f, t, *s: np.fromfile(f"{d}/{f}", t).reshape(c, c, c, *s); w = work + "/box"
p0, p1 = rd(box, "ph.f32", "f4"), rd(w, "ph.f32", "f4"); m0, m1 = rd(box, "m.u8", "u1"), rd(w, "m.u8", "u1"); n0, n1 = rd(box, "n.i8", "i1", 3), rd(w, "n.i8", "i1", 3)
both = np.isfinite(p0) & np.isfinite(p1); d = (p1 - p0)[both]; pap = (m0 & 129) == 1; q = pap[both]
e = d - np.median(d); e -= np.round(np.median(e)); wrong = np.abs(e) > .5; f = e - np.round(e); known = (both & pap).sum() / (np.isfinite(p0) & pap).sum(); u = both & pap & (np.abs(n0).sum(-1) > 0); nn = (n0.astype(float) * n1).sum(-1)[u] / 127 ** 2; t = both & pap
print(f"known {known:.3f} of the papyrus; half a turn or more off {wrong[q].mean():.4f}; error of the rest, turns: middle {np.median(f[q]):+.3f}, rms {np.sqrt((f[q] ** 2).mean()):.3f}, over .25 {np.mean(np.abs(f[q]) > .25):.4f}; normals: middle cosine {np.median(nn):.4f}, under .9 {np.mean(nn < .9):.4f}; papyrus the same in {np.mean(pap[both] == ((m1 & 1) == 1)[both]):.3f}; touching: drawn {np.mean((m0[t] & 6) > 0):.3f} found {np.mean((m1[t] & 6) > 0):.3f}; whole number {np.median(d):+.3f}")
sys.exit(int(known < .9 * (1 - 2 * o["hole"]) or wrong[q].mean() > .02 or np.sqrt((f[q] ** 2).mean()) > .12))
