"""madeground.py: which made windows are to be drawn for a net's lessons, and pieces marked real or made for a critic (docs/sheet.md, docs/next.md).

  plan LIST DIR OUT.jobs --n 1200 --from 16 --guide .5,3 [--off 1] [--decoys 1] [--seed 1]     LIST, DIR: as `sheet train` has them; only its banks for learning. OUT.jobs for `sheet make`: a real scan A by lot (every window that is fit for it alike), the ink of a window
                                                                        of another scroll B by lot, and a guidance by lot between the two numbers, even in its logarithm; --off: how strongly it is led away from A's own ink, the same for all. FROM may be several, by lot. --decoys 1: the strokes of a third window, by lot, as decoys for `sheet make --keep`. OUT.tsv: what each one is
  alike OUT.jobs OUT.win                                                the same scans A as they are, for `sheet cut`: the real side of a critic's lessons
  mark IN.raw OUT.raw real|made                                         the pieces with their maps overwritten by one word, so that `flat2d` learns to tell real from made: 0 real, 1 made
  split IN.raw OUT.raw FROM TO                                          some of the pieces

FLAT2D: max's program. Nothing of a scroll that an ink net is judged on may stand in LIST: this tool refuses those of docs/next.md by name."""
import os, subprocess, sys
import numpy as np
P, NL, CH = 640, 32, 5; A = P * P; REC = A * (NL + CH); CLOSED = ["0841", "0009B", "1667", "0500P2", "0172", "0846A", "0846B", "PARIS4", "0332", "0343", "1218", "0175A"]
def opt(a, k, d): return a[a.index(k) + 1] if k in a else d
def plan(a):
    lst, root, out = a[:3]; n = int(opt(a, "--n", 1200)); fr = opt(a, "--from", "16").split(","); g0, g1 = (float(v) for v in opt(a, "--guide", "1,1").split(",")); g = np.random.default_rng(int(opt(a, "--seed", 1))); B = []
    for l in open(lst):
        w = l.split()
        if not w or w[1] != "train": continue
        assert not any(c in w[3].upper() for c in CLOSED), f"{w[3]} is closed to made ground"
        r = np.frombuffer(subprocess.run([os.environ["FLAT2D"], "show", f"{root}/{w[0]}"], stdout=subprocess.PIPE, check=True).stdout, "u1").reshape(-1, 4, P, P); m = r[:, 1:].astype("f4"); k = (m > 0).all(1); q = (m.sum(1) - 3) / 762
        no = np.fromfile(f"{root}/{w[0]}.nop", "u1") if os.path.exists(f"{root}/{w[0]}.nop") else np.zeros(len(r), "u1"); know = k.mean((1, 2)); ink = ((q >= .5) & k).mean((1, 2)); ok = no[:len(r)] == 0
        B.append((w[0], w[3], float(w[2]), np.flatnonzero((know > .9) & ok), np.flatnonzero((know > .8) & (ink > .04) & ok))); print(f"{w[0]}: {len(r)} windows, {len(B[-1][3])} to draw on, {len(B[-1][4])} with ink to take", flush=True)
    W = np.array([float(len(b[3])) for b in B]); W /= W.sum(); I = np.flatnonzero([len(b[4]) >= 5 for b in B]); J, T = [], ["i\ta\tb\tfrom\tguide"]
    for i in range(n):
        x = B[g.choice(len(B), p=W)]; y = B[g.choice([j for j in I if B[j][1] != x[1]])]; p, q = f"{x[0]}@{g.choice(x[3])}", f"{y[0]}@{g.choice(y[4])}"; gd = round(float(np.exp(g.uniform(np.log(g0), np.log(g1)))), 3); f = g.choice(fr)
        if opt(a, "--decoys", "0") != "0": z = B[g.choice([j for j in I if B[j][1] != x[1]])]; q += f"+{z[0]}@{g.choice(z[4])}"
        J.append(f"{p} {q} self {f} {gd}:{opt(a, '--off', 0)} 0 0 {1000 + i}"); T.append(f"{i}\t{p}\t{q}\t{f}\t{gd}")
    open(out, "w").write("\n".join(J) + "\n"); open(out.rsplit(".", 1)[0] + ".tsv", "w").write("\n".join(T) + "\n"); print(n, "jobs; ink from", len(I), "banks")
def mark(a):
    v = {"real": 1, "made": 255}[a[2]]; n, r = divmod(os.path.getsize(a[0]), REC); assert not r
    with open(a[0], "rb") as f, open(a[1], "wb") as o:
        for _ in range(n):
            b = f.read(A * NL); m = np.frombuffer(f.read(A * CH), "u1").reshape(CH, A).copy(); m[:3] = np.where(m[3] > 0, v, 0); m[4] = np.where(m[3] > 0, 2 if v > 1 else 1, 0); o.write(b), o.write(m.tobytes())
    print(n, "pieces marked", a[2])
def split(a):
    i, j = int(a[2]), int(a[3])
    with open(a[0], "rb") as f, open(a[1], "wb") as o:
        f.seek(i * REC)
        for _ in range(j - i): b = f.read(REC); assert len(b) == REC; o.write(b)
def main():
    c, a = sys.argv[1], sys.argv[2:]
    if c == "plan": plan(a)
    elif c == "alike": open(a[1], "w").write("".join(l.split()[0] + "\n" for l in open(a[0]) if l.strip()))
    elif c == "mark": mark(a)
    elif c == "split": split(a)
    else: raise SystemExit(__doc__)
main()
