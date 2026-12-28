"""facecut_check.py DIR: tools/facecut.py on sheets made here, slanted by 25 degrees: loose ones with bright faces and a dark middle, loose ones even inside, and packs with one free face. The figures must come out as they were put in"""
import sys, os, subprocess, numpy as np
from scipy.ndimage import gaussian_filter as G
D = sys.argv[1]; T = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "facecut.py"); N, UM = 128, 9.6; os.makedirs(D, exist_ok=True); r = np.random.default_rng(5)
def box(name, dip, pack):
    L = []
    for i in range(3):
        z, y, x = np.mgrid[:N, :N, :N].astype("f4") * UM; a = np.radians(25); s = np.cos(a) * y + np.sin(a) * x + 90 * i; far = 280.
        if pack: t = s % 1400; g = np.where(t < 700, 1 + 0 * t, 0)   # packs 700 um thick with as much air between
        else: t = s % far; w = t / 115; g = np.where(w < 1, 1.05 - dip * ((w > .3) & (w < .7)), 0)   # sheets of 115 um, .16 mm of air between them
        v = 50 + 110 * G(g, .6) + r.normal(0, 2, g.shape); d = f"{D}/{name}{i}_s1_1"; os.makedirs(d, exist_ok=True); np.clip(v, 1, 255).astype("u1").tofile(d + "/ct.u8"); open(d + "/box.txt", "w").write(f"um {UM}\nn {N} {N} {N}\nscroll made\n"); L.append(d)
    open(f"{D}/{name}.list", "w").write("\n".join(L) + "\n"); return f"{name}={D}/{name}.list"
A = [box("hollow", .3, 0), box("even", 0, 0), box("pack", 0, 1)]
o = subprocess.run([sys.executable, "-W", "ignore", T] + A, capture_output=True, text=True, env={**os.environ, "NP": "1", "POINTS": "8000"}); print(o.stdout); assert o.returncode == 0, o.stderr[-800:]
k, v = "", {}
for l in o.stdout.splitlines():
    if l in ("loose", "packed"): k = l
    elif "scrolls/looks" in l: v[k, l.split(":")[0]] = [float(x) for x in l.split("looks")[1].split()]
h, e, p = v["loose", "hollow"], v["loose", "even"], v["packed", "pack"]
assert abs(h[2] - .3) < .06 and abs(e[2]) < .02, "hollow"
assert abs(h[5] - 115) < 8 and abs(e[5] - 115) < 8, "thick"
assert abs(p[0] - .5) < .03 and p[1] > .85 and max(abs(x - 1) for x in p[3:]) < .03, "packed"
assert ("loose", "pack") not in v and ("packed", "even") not in v, "a pack is no loose sheet"
print("facecut ok")
