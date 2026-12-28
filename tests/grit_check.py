"""grit_check.py DIR: tools/grit.py on grains made here in even papyrus: balls, and spindles twice as long as thick of the same volume. Number, size, brightness and length must come out as they were put in; and a real box in which the holder stands is left out by the lists' own reader"""
import sys, os, subprocess, numpy as np
from scipy.ndimage import gaussian_filter as G
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = sys.argv[1]; T = os.path.join(H, "tools", "grit.py"); N, UM = 144, 9.6; os.makedirs(D, exist_ok=True); r = np.random.default_rng(6); R = 36.
def box(name, long):
    L = []
    for i in range(3):
        g = np.ones((N,) * 3, "f4"); g[:8] = 0; c = [(z, y, x) for z in range(24, N - 12, 20) for y in range(16, N - 12, 20) for x in range(16, N - 12, 20)]
        for p in c:
            q = r.normal(size=3); q /= np.linalg.norm(q); s = tuple(slice(k - 9, k + 10) for k in p); d = (np.stack(np.mgrid[-9:10, -9:10, -9:10], -1) + r.random(3) - .5) * UM; a = d @ q; b2 = (d ** 2).sum(-1) - a ** 2; t = R / long ** (1 / 3); g[s] = np.where((a / long) ** 2 + b2 < t * t, 2.4, g[s])
        v = 50 + 80 * G(g, .5) + r.normal(0, 1.5, g.shape); d = f"{D}/{name}{i}_s1_1"; os.makedirs(d, exist_ok=True); np.clip(v, 1, 255).astype("u1").tofile(d + "/ct.u8"); open(d + "/box.txt", "w").write(f"um {UM}\nn {N} {N} {N}\nscroll made\n"); L.append(d)
    open(f"{D}/{name}.list", "w").write("\n".join(L) + "\n"); return f"{name}={D}/{name}.list", len(c) / (N * N * (N - 8) * (UM / 1e3) ** 3)
A, n = box("balls", 1); B, _ = box("spindles", 2)
o = subprocess.run([sys.executable, "-W", "ignore", T, A, B], capture_output=True, text=True, env={**os.environ, "NP": "1"}); print(o.stdout); assert o.returncode == 0, o.stderr[-800:]
v = {l.split(":")[0]: [float(x) for x in l.split("looks")[1].split()[1:]] for l in o.stdout.splitlines() if "scrolls/looks" in l}; b, s = v["balls"], v["spindles"]
assert abs(b[0] / n - 1) < .08 and abs(s[0] / n - 1) < .08, f"number, {n:.0f} put in"
assert abs(b[2] / (2 * R) - 1) < .1 and abs(s[2] / (2 * R) - 1) < .1, "across"
assert abs(b[4] - 2.4) < .25, "top"
assert b[6] < 1.25 and 1.6 < s[6] < 2.4, "long"
sys.path.insert(0, os.path.join(H, "tools")); import stripes as S
bad = next(l.strip() for l in open(H + "/data/critic-leave.txt", encoding="utf-8") if l[:1] == "P"); open(D + "/mixed.list", "w").write(f"out/{bad}\nout/none_r1\n"); assert S.read(D + "/mixed.list") == ["out/none_r1"], "the leave-out list"
print("grit ok")
