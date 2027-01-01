"""readtest.py SET [NAME ..]: what the reader of letters (ink2d reader read: NAME.got) found on pages whose letters are known (NAME.let): share found, share named rightly, and found where there is none. Classes that are most often mixed up. --use judge|learn"""
import os, sys
from collections import Counter
import numpy as np
L = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩ"
def score(t, g, least=.3):
    """t, g [n, 6]: class, box, sure. A find counts for the letter whose middle lies nearest, within half a letter"""
    g = g[g[:, 5] >= least]; c = lambda a: np.stack([(a[:, 1] + a[:, 3]) / 2, (a[:, 2] + a[:, 4]) / 2], 1); h = np.median(t[:, 3] - t[:, 1]); used = np.zeros(len(g), bool); right = found = 0; M = Counter()
    if not len(g): return len(t), 0, 0, 0, M
    G = c(g)
    for a, m in zip(t, c(t)):
        d = np.hypot(*(G - m).T) + 1e9 * used; j = int(np.argmin(d))
        if d[j] > .5 * h: continue
        used[j] = True; found += 1; ok = int(g[j, 0]) == int(a[0]); right += ok
        if not ok: M[L[int(a[0])] + ">" + L[int(g[j, 0])]] += 1
    return len(t), found, right, int((~used).sum()), M
def main():
    a = sys.argv; use = a[a.index("--use") + 1] if "--use" in a else "judge"; S = a[1]; only = [x for x in a[2:] if x not in ("--use", use, "-v")]; A = np.zeros(4); M = Counter()
    for l in open(S + "/pieces.tsv"):
        v = l.split()
        if l[0] == "#" or v[4] != use or (only and v[0] not in only) or not os.path.exists(f"{S}/{v[0]}.got"): continue
        t = np.loadtxt(f"{S}/{v[0]}.let", ndmin=2); g = np.loadtxt(f"{S}/{v[0]}.got", ndmin=2).reshape(-1, 6); r = score(t, g); A += r[:4]; M += r[4]
        if only or "-v" in a: print(v[0], v[1], "letters %d, found %.3f, right %.3f, false %.3f" % (r[0], r[1] / r[0], r[2] / r[0], r[3] / r[0]))
    print("all: %d letters, found %.3f, right %.3f, false %.3f |" % (A[0], *(A[1:] / A[0])), " ".join("%s %d" % x for x in M.most_common(14)))
if __name__ == "__main__": main()
