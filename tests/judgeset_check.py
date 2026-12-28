"""judgeset_check.py OUTDIR: data/judgeset.tsv holds no held-back roll, and in B a roll carries only looks of its own part of the critic's scrolls; tools/judgeset.sh lays every box of it once, but in the sets that something learns from none with the look of a scroll that is out"""
import os, subprocess, sys
O = sys.argv[1]; os.makedirs(O, exist_ok=True); L = [l.split("\t") for l in open("data/judgeset.tsv", encoding="utf-8").read().splitlines()[2:]]; bad = 0
def say(ok, s): global bad; bad += not ok; print("ok  " if ok else "FAIL", s)
R = {s: sorted({l[1] for l in L if l[0] == s}, key=int) for s in ("A", "B", "A2", "T", "U", "H")}; say(not set(R["H"]) & set(R["T"] + R["U"]), "no net learns from a roll of set H"); say(not {"203", "216", "222", "226", "239"} & {l[1] for l in L} and not set(R["A"] + R["A2"]) & set(R["B"]), "held-back rolls are in no set, and none of the painter's tuning in the judging one")
D = {q[0]: {R["B"][int(k)] for k in q[2:]} for q in (l.split() for l in subprocess.run([sys.executable, "tools/critic.py", "rolls", str(len(R["B"])), *sorted({l[6] for l in L if l[0] == "B"})], capture_output=True, text=True).stdout.splitlines()) if len(q) > 2}
say(len(D) > 30 and all(D[s] == {l[1] for l in L if l[0] == "B" and l[6] == s} for s in D), f"set B: each of {len(D)} looks lies on its part's two rolls")
OUT = {l.split("\t")[0] for l in open("data/real.tsv", encoding="utf-8") if l[0] != "#" and "out" in l.split("\t")[5].split(",")}; no = lambda s, l: s not in "BH" and l[3].split("_")[0] in OUT   # nothing learns from the look of a scroll that is out
for s in R:
    e = list(dict.fromkeys((R[s][0], R[s][-1])))
    p = subprocess.run(["sh", "tools/judgeset.sh", s, O + "/" + s, *e], env=dict(os.environ, LISTS="1", PYTHON=sys.executable), capture_output=True, text=True); q = [l.split() for r in e if os.path.exists(f"{O}/{s}/l/{r}.l") for l in open(f"{O}/{s}/l/{r}.l")]
    say(p.returncode == 0 and sorted(os.path.basename(l[0]) for l in q) == sorted(l[3] for l in L if l[0] == s and l[1] in e and not no(s, l)) and all("askew " in open(l[3]).read() for l in q), f"set {s}: {len(q)} boxes of {len(e)} rolls laid, each once, with the slant ({sum(no(s, l) for l in L if l[0] == s and l[1] in e)} left out) {p.stderr[-200:]}")
X = {}
for l in L: X.setdefault((l[0], l[1]), []).append(([float(x) for x in l[4].split(",")], int(l[5]) * .0096))
apart = lambda p, q: any(a + p[1] <= b + 1e-3 or b + q[1] <= a + 1e-3 for a, b in zip(p[0], q[0])); n = [(r, i) for (s, r), P in X.items() if s in "TU" for i, p in enumerate(P) if not all(apart(p, q) for q in P[:i] + X.get(("B", r), []))]
w = {l.split("\t")[0] for l in open("data/pressed.tsv")}; q = subprocess.run([sys.executable, "tools/rolls.py", "press", "219", "none"], capture_output=True, text=True).stdout; say({l[1] for l in L} <= w and "angle=74" in q and "0.098" in q, "how each roll is pressed lies in data/pressed.tsv and is taken from there")
say(not n, f"sets T and U: the boxes of each share no ground with each other nor with B's {n[:3]}"); sys.exit(bad > 0)
