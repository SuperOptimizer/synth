"""seams.py OUT [--chunk 8192 --lap 1024]: are the places where strip.py joined two drawn parts to be seen? OUT.ink of strip.py. The step in grey from one column of pixels to the next, at the joins, against the same at 400 columns by lot; and the share of columns by lot with a larger step than the joins' largest."""
import sys
import numpy as np
def main():
    a = sys.argv; o = a[1]; W = int(a[a.index("--chunk") + 1]) if "--chunk" in a else 8192; V = int(a[a.index("--lap") + 1]) if "--lap" in a else 1024; h, w = [int(x) for l in open(o + ".txt", encoding="utf8") if l.startswith("n ") for x in l.split()[1:]]; u = np.memmap(o + ".ink", "u1", "r", shape=(h, w)); J = [2 * (i + V // 2) for i in range(W - V, max(1, w // 2 - V), W - V)]
    f = lambda x: np.abs(np.asarray(u[:, x], "f4") - np.asarray(u[:, x - 1], "f4")).mean(); r = np.random.default_rng(0); L = np.array([f(int(x)) for x in r.integers(10, w - 10, 400)])
    if not J: sys.exit("one part only: no join")
    S = np.array([f(x) for x in J]); print(f"{len(J)} joins: mean step {S.mean():.3f} greys, largest {S.max():.3f}; elsewhere {L.mean():.3f}, the middle nine tenths {np.quantile(L, .05):.3f} to {np.quantile(L, .95):.3f}; larger than the largest join: {np.mean(L > S.max()):.2f} of them")
if __name__ == "__main__": main()
