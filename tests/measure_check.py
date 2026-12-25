"""measure_check.py DIR: tools/measure.py on boxes made here from a formula, whose every figure is known: flat sheets of two layers with fibres crosswise, leaning against the axis, blurred and with noise"""
import os, sys, numpy as np
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../tools"); import measure
def make(d, um, n, thick, pitch, lean, blur, noise, air, pap, seed=0):   # um; pitch: a list, gone through again and again; lean in degrees; the noise white
    rng = np.random.default_rng(seed); a = np.radians(lean); nv = np.array([np.sin(a), np.cos(a), 0]); al = np.array([np.cos(a), -np.sin(a), 0]); z, y, x = (g.astype("f4") * um for g in np.meshgrid(*[np.arange(n)] * 3, indexing="ij", sparse=True))
    q = z * nv[0] + y * nv[1]; along = z * al[0] + y * al[1]; e = np.cumsum([0] + list(pitch) * (int(3 * n * um / sum(pitch)) + 1)) - n * um; k = np.searchsorted(e, q, "right") - 1; f = q - e[k]; sheet = f < thick; up = f > thick / 2   # sheets start at e
    fib = 1 + .25 * np.where(up, np.sin(2 * np.pi * along / 60), np.sin(2 * np.pi * x / 60)); u = np.where(sheet, air + (pap - air) * fib, air).astype("f4"); u = gaussian_filter(u, blur) + rng.normal(0, noise, u.shape)
    os.makedirs(d, exist_ok=True); np.rint(u).clip(1, 255).astype("u1").tofile(d + "/ct.u8"); open(d + "/box.txt", "w").write(f"um {um}\norg 0 0 0\nn {n} {n} {n}\nscroll formula\nseed {seed}\n"); return d
bad = 0
def want(what, got, true, off):
    global bad; ok = abs(got - true) <= off; bad += not ok; print(f"  {what:44s}{got:8.3g}   true {true:.4g} +- {off:.2g}{'' if ok else '   WRONG'}")
D = sys.argv[1]
for nm, um, n, thick, pitch, lean, blur, noise in (("fine", 2.4, 256, 120, [180], 20, 1.6, 3), ("steep", 2.4, 256, 100, [150], 55, 1.2, 5)):
    r = measure.measure(make(f"{D}/{nm}", um, n, thick, pitch, lean, blur, noise, 45, 125), n, 12000); print(nm)
    want("grey of the air", r["air"], 45, 1.5); want("grey of the papyrus", r["pap"], 125, 5); want("sheets against the axis, degrees", r["lean_50"], lean, 2); want("spacing of turns by the layers, um", r["t_50"], pitch[0], 8)
    want("papyrus without air, um", r["run_50"], thick, 10); want("share of air", r["void"], 1 - thick / pitch[0], .06); want("bending, 1/mm", r["bz_50"], 0, .5)
r = measure.measure(make(D + "/loose", 2.4, 256, 110, [290], 10, 1.5, 4, 40, 120), 256, 12000); print("loose")
want("noise of open air, grey", r["n_air"], 4, .4); want("its lowest quarter's share, white noise", r["a1"], .25, .05); want("rise of a face, voxels (2.56 sigma)", r["e_wide"], 2.56 * 1.5, .5); want("dark line before a face", r["e_dip"], 0, .03)
want("thickness of a loose sheet, um", r["s_50"], 110, 6); want("loose sheets of two crosswise layers", r["s_two"], 1, .15); want("where the direction turns", r["seam"], .5, .07)
r = measure.measure(make(D + "/coarse", 9.6, 160, 120, [260, 420], 15, .9, 2, 50, 130), 160, 12000); print("coarse")
want("grey of the air", r["air"], 50, 1.5); want("sheets against the axis, degrees", r["lean_50"], 15, 2); want("thickness of a loose sheet, um", r["s_50"], 120, 10); want("rise of a face, voxels", r["e_wide"], 2.56 * .9, .5)
sys.exit(bad > 0)
