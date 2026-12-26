"""pressgate.py NAME=FILE.tsv[,FILE.tsv ..] [NAME=..] [--group 40] [--under .05] [--choose]     gate P of the full run (docs/bignet.md): does a net hold strongly pressed boxes of rolls it has never seen as well as plain distance does?
FILE: `bignet window .. --turns 1`, one a kind of look, the same places in each; the list has each roll's boxes together, --group of them. Both sides know the truth's scale: the net's answer in a window is multiplied to as many turns as there
are, distance has the spacing that fits the window best. Shown: next sheets and pairs 32 voxels apart, the share over half a turn off; their difference +- one error (places drawn anew within each roll), then roll by roll and look by look; and how
many turns the net counts for one by itself in each look, which the multiplying hides.
Passes: both differences, all files together, are at most one error above 0, that error is under --under, and by itself the net counts .9 to 1.1 turns for one in every look. Asks: all of that but the count in one look alone, 1.1 to 1.15 there: to be
decided by hand. --choose: of the nets that pass, the first goes on, unless another gets next sheets right oftener by more than twice the paired error.
Exit 0 if the last net passes (--choose: if any does), 4 if it asks (--choose: if none passes and one asks), 3 if not"""
import sys, numpy as np
A = sys.argv[1:]; pick = "--choose" in A
if pick: A.remove("--choose")
opt = lambda k, d: float((A.pop(A.index(k) + 1), A.remove(k))[0]) if k in A else d
G, U = int(opt("--group", 40)), opt("--under", .05)
if not A or any("=" not in a for a in A): sys.exit(__doc__)
def rows(f, who):   # window: [[next sheets wrong, all], [pairs 32 apart wrong, all]]
    h, *R = [l.rstrip("\n").split("\t") for l in open(f)]; D = [d for d in (dict(zip(h, r)) for r in R) if d["place"] == "plain" and d["who"] == who]
    return {int(d["window"]): [[float(d["next_n"]) - float(d["next_right"]), float(d["next_n"])], [float(d["off32"]), float(d["n32"])]] for d in D}
def count(f): h, *R = [l.rstrip("\n").split("\t") for l in open(f)]; D = [d for d in (dict(zip(h, r)) for r in R) if d["place"] == "plain" and d["who"] == "net"]; return sum(float(d['kept']) for d in D) / max(sum(float(d['turns']) for d in D), 1)
N = {a.split("=", 1)[0]: a.split("=", 1)[1].split(",") for a in A}; T = {n: [(rows(f, "net, even"), rows(f, "distance")) for f in fs] for n, fs in N.items()}
K = sorted(set.intersection(*[set(x) for t in T.values() for p in t for x in p]))
if not K: sys.exit("no window has rows of `net, even` and distance in every file: bignet window --turns 1")
roll = np.array([k // G for k in K]); M = {n: np.array([[[p[j][k] for k in K] for p in t] for j in (0, 1)]) for n, t in T.items()}   # [net or distance, look, place, question, wrong and all]
r = np.random.default_rng(1); w = np.zeros((1000, len(K)))
for u in np.unique(roll):
    s = np.flatnonzero(roll == u)
    for b in range(1000): np.add.at(w[b], s[r.integers(0, len(s), len(s))], 1)
one = np.ones((1, len(K))); share = lambda x, W, q: (W @ x[..., q, 0].sum(0)) / np.maximum(W @ x[..., q, 1].sum(0), 1)   # x: [look, place, question, 2]
hold, ask = [], []
for n, x in M.items():
    ok = True
    for q, what in enumerate(("next sheets", "32 voxels apart")):
        diff = lambda W, l=slice(None): share(x[0][l], W, q) - share(x[1][l], W, q); d, e = float(diff(one)[0]), float(diff(w).std()); good = d <= e and e < U and x[0][:, :, q, 1].sum() > 0; ok &= good
        print(f"{n:8s} {what:15s} net {share(x[0], one, q)[0]:.3f}  distance {share(x[1], one, q)[0]:.3f}  difference {d:+.3f} +- {e:.3f}: {'holds' if good else 'does not hold'} | roll by roll "
              + " ".join(f"{float(diff((roll == u)[None] * 1.)[0]):+.3f}" for u in np.unique(roll)) + (" | look by look " + " ".join(f"{float(diff(one, slice(l, l + 1))[0]):+.3f}" for l in range(x.shape[1])) if x.shape[1] > 1 else ""))
    C = [count(f) for f in N[n]]; off = [c for c in C if not .9 <= c <= 1.1]; ok = bool(ok); hair = ok and len(off) == 1 and 1.1 < off[0] <= 1.15; ok = ok and not off; hold += [n] * ok; ask += [n] * hair
    print(f"{n:8s} by itself it counts " + ", ".join(f"{c:.3f}" for c in C) + f" turns for one: {'does not hold (.9 to 1.1)' if off else 'holds'}\n{n}: {'passes' if ok else 'asks: a hair off in one look alone, all else holds' if hair else 'does not pass'}, {len(K)} places")
if not pick: n = list(M)[-1]; sys.exit(0 if n in hold else 4 if n in ask else 3)
if not hold: print("asks:", *ask) if ask else print("none goes on"); sys.exit(4 if ask else 3)
best = hold[0]
for n in hold[1:]:
    d = share(M[n][0], w, 0) - share(M[best][0], w, 0); m = float((share(M[n][0], one, 0) - share(M[best][0], one, 0))[0]); print(f"{n} less {best}: next sheets wrong {m:+.3f} +- {d.std():.3f}"); best = n if m < -2 * d.std() else best
print("goes on:", best)
