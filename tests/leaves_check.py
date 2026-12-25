"""leaves_check.py LEAVES.scr CROSS: runs cross on the leaves render --leaves wrote and says whose faces cross: leaves of one stack, of the same sheet close by (a fold sharper than the sheet is thick), or of different turns"""
import re, os, subprocess, sys, collections
f, cross = sys.argv[1:3]; Q = [tuple(float(v) for v in l.split()) for l in open(f + ".quads")]; nl = len(Q)
r = subprocess.run([os.path.abspath(cross + (".exe" if os.name == "nt" and not cross.endswith(".exe") else "")), f, "--list", "1000000"], capture_output=True, text=True).stdout
n = int(re.search(r"crossings (\d+)", r)[1]); V = int(re.search(r"(\d+) x (\d+) points", r)[2]); c = collections.Counter(); pairs = collections.Counter(); F = collections.Counter()
for a in re.finditer(r"quad \((\d+), \d+\) with \((\d+), \d+\)", r):
    k = [int(v) // V for v in a.groups()]; (qa, fa), (qb, fb) = (divmod(v, 12) for v in k); d = max(abs(Q[qa][0] - Q[qb][0]), abs(Q[qa][1] - Q[qb][1]))
    w = "one stack" if qa == qb else "the same sheet close by" if d <= 6 else "different places"; c[w] += 1; F[w, "faces that touch" if w == "one stack" and abs(fa - fb) == 1 and min(fa, fb) & 1 else "the same face" if fa == fb and w == "one stack" else "other"] += 1; pairs[w, min(qa, qb), max(qa, qb)] += 1
print(f"{nl} quads, {n} crossing triangles:", dict(c), {" / ".join(k): v for k, v in F.items() if k[0] == "one stack"}); [print("  ", w, Q[a], Q[b], m) for (w, a, b), m in pairs.most_common(8)]
if len(sys.argv) > 5:   # ORG N UM: only what lies in the drawn box counts; far outside it a sheet's neighbours have not all been gathered, and nothing is drawn there
    import numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../tools"); import look_scr
    x = look_scr.load(f)["x"]; lo = np.array([float(v) for v in sys.argv[3].split(",")]); hi = lo + int(sys.argv[4]) * float(sys.argv[5]) / 1e3; far = lambda p: np.maximum(np.maximum(lo - p, p - hi), 0).max(-1)
    d = [min(float(far(x[i:i + 2, j:j + 2].reshape(-1, 3)).min()) for i, j in ((a[0], a[1]), (a[2], a[3]))) for a in ([int(v) for v in m.groups()] for m in re.finditer(r"quad \((\d+), (\d+)\) with \((\d+), (\d+)\)", r))]
    q = far(x.reshape(nl, -1, 3)).min(1); n = sum(v <= 0 for v in d); print(f"in the box: {int((q <= 0).sum())} quads reach into it, {n} crossing triangles there; the nearest outside {min([v for v in d if v > 0], default=float('nan')):.3f} mm from it")
sys.exit(n > 0)
