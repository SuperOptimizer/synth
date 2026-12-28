"""stripes_check.py DIR: tools/stripes.py on solid ground made here: grain without a direction, the same drawn out along two ways of a slanted sheet, and with slow clouds added. Each figure must see its own fault and leave the others alone"""
import sys, os, subprocess, numpy as np
from scipy.ndimage import gaussian_filter as G, rotate
D = sys.argv[1]; T = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "stripes.py"); N = 96; M = 140; os.makedirs(D, exist_ok=True); r = np.random.default_rng(3)
def box(name, long, cloud):
    L = []
    for i in range(3):   # three looks, one box each: sheets across y, fibres along x, all turned by 25 degrees in the slice
        a = G(r.standard_normal((M, M, M)), (1.2 * long ** .5, 1.2, 1.2 * long)); a = rotate(a, 25, axes=(1, 2), reshape=False, order=1, mode="wrap"); c = (M - N) // 2; a = a[c:c+N, c:c+N, c:c+N]; a /= a.std(); s = G(r.standard_normal((N, N, N)), 9); s /= s.std()
        g = 170 + 9 * a + cloud * 9 * s; g[:4] = 40; d = f"{D}/{name}{i}_s1_1"; os.makedirs(d, exist_ok=True); np.clip(g, 1, 255).astype("u1").tofile(d + "/ct.u8"); open(d + "/box.txt", "w").write(f"um 9.6\nn {N} {N} {N}\nscroll made\n"); L.append(d)
    open(f"{D}/{name}.list", "w").write("\n".join(L) + "\n"); return f"{name}={D}/{name}.list"
A = [box("even", 1, 0), box("stripes", 4, 0), box("clouds", 1, 1)]
o = subprocess.run([sys.executable, "-W", "ignore", T] + A, capture_output=True, text=True, env={**os.environ, "NP": "3"}); print(o.stdout); assert o.returncode == 0, o.stderr[-800:]
v = {l.split(":")[0].strip(): [float(x) for x in l.split("looks")[1].split()[1:]] for l in o.stdout.splitlines() if "scrolls/looks" in l}; e, s, c = v["even"], v["stripes"], v["clouds"]
assert e[0] < .5 and s[0] > e[0] + .15 and abs(c[0] - e[0]) < .06, "across"
assert s[2] > e[2] + .2 and abs(c[2] - e[2]) < .15, "lead"
assert c[3] > 1.4 * e[3] + .2, "clouds"
print("stripes ok")
