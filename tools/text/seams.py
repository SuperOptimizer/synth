"""seams.py OUT [--chunk 8192 --lap 1024]: are the places where strip.py joined two drawn parts to be seen? OUT.ink of strip.py. The step in grey from one column of pixels to the next, at each join, against the same at the 60 columns on either side of it, which cross the same lines of writing
(columns from anywhere in the strip would not do: margins have hardly any steps). Only even columns are held against a join, which is one itself: the net's picture is drawn up two to one, and the two kinds differ a little."""
import sys
import numpy as np
def main():
    a = sys.argv; o = a[1]; W = int(a[a.index("--chunk") + 1]) if "--chunk" in a else 8192; V = int(a[a.index("--lap") + 1]) if "--lap" in a else 1024; h, w = [int(x) for l in open(o + ".txt", encoding="utf8") if l.startswith("n ") for x in l.split()[1:]]; u = np.memmap(o + ".ink", "u1", "r", shape=(h, w)); J = [2 * (i + V // 2) for i in range(W - V, max(1, w // 2 - V), W - V)]
    f = lambda x: np.abs(np.asarray(u[:, x], "f4") - np.asarray(u[:, x - 1], "f4")).mean(); S, N = [], []
    if not J: sys.exit("one part only: no join")
    for x in J: n = np.array([f(x + d) for d in range(-60, 61, 2) if d and 0 < x + d < w]); S.append(f(x)); N.append(n.mean()); print(f"join at column {x}: step {S[-1]:.3f} greys; beside it {n.mean():.3f}, largest {n.max():.3f}, {np.mean(n > S[-1]):.2f} of them larger than the join")
    print(f"{len(J)} joins: {np.mean(S):.3f} greys, beside them {np.mean(N):.3f}")
if __name__ == "__main__": main()
