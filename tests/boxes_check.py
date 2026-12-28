"""boxes_check.py DIR: no tool opens a box of a real scan without asking (tools/boxes.py). With a forbid.py made up here, and names no scroll has; FORBID given: the true one is asked too, that it can be"""
import sys, os, re, glob, subprocess, shutil, numpy as np
T = os.path.abspath(sys.argv[1] + "/boxes"); shutil.rmtree(T, ignore_errors=True); os.makedirs(T); true = os.environ.pop("FORBID", None); os.environ.pop("REAL_FOR", None); sys.path.insert(0, "tools"); import boxes
def box(name, *more):
    d = f"{T}/{name}"; os.makedirs(d); open(d + "/box.txt", "w", newline="\n").write("\n".join(["um 9.6", "org 0 0 0", "n 64 64 64", *more]) + "\n"); np.random.default_rng(0).integers(1, 255, (64,) * 3, "u1").tofile(d + "/ct.u8"); return d
def no(what, d, say, use=None):
    try: boxes.head(d, use)
    except boxes.Refused as e: assert say in str(e), (what, str(e)); return
    raise SystemExit(f"FAILED: opened all the same: {what}")
drawn, cut, free, bar, dumb = box("drawn", "scroll made"), box("cut"), box("free", "real S1/1-9.6um level 0", "at 0 0 0"), box("bar", "real S1/1-9.6um level 0", "at 900 0 0"), box("dumb", "real S1/1-9.6um level 0"); judge, new = box("judge", "real S2/2-9.6um level 1", "at 0 0 0"), box("new", "real S1/7-9.6um level 0", "at 0 0 0")
assert boxes.head(drawn)["n"] == ["64"] * 3; no("a cut that does not say of what", cut, "cut from"); no("no FORBID", free, "FORBID"); os.environ["FORBID"] = T + "/none.py"; no("FORBID is not there", free, "not there")
open(T + "/forbid.py", "w").write('''import numpy as np
def place(t): B = {l.split()[0]: l.split()[1:] for l in t.splitlines()}; s, v = B["real"][0].split("/"); a = np.array(B["at"], float); return s, v.split("-")[0], a, a + 64
class Table:
    def ask(s, use, scroll, scan, lo, hi): return "a scroll that judges" if scroll == "S2" and use == "look" else "a scan nobody has looked at" if (scroll, scan) not in (("S1", "1"), ("S2", "2")) else "over the bar" if hi[0] > 900 else None
load = Table
'''); os.environ["FORBID"] = T + "/forbid.py"
assert boxes.head(free)["at"] == ["0"] * 3 and boxes.head(judge, "run") and boxes.head(drawn); no("over the bar", bar, "over the bar"); no("a judge's scroll", judge, "judges"); no("no place", dumb, "where in its scan"); no("a new scan", new, "nobody"); os.environ["REAL_FOR"] = "run"; assert boxes.head(judge); no("over the bar, to run", bar, "over the bar"); del os.environ["REAL_FOR"]
# an old list with a barred box in it, through tools as they are called, workers and all: they stop, and say why
for a in (["tools/measure.py"], ["tools/solid.py", "on"], ["tools/leadoff.py"], ["tools/across.py"], ["tools/critic.py", "inside", "--real"]):
    open(T + "/list", "w").write(f"{bar}\n"); q = a + ([f"x={T}/list"] if "across" in a[0] else [f"x={bar}"] if "solid" in a[0] or "leadoff" in a[0] else [bar]); r = subprocess.run([sys.executable, "-W", "ignore", *q], capture_output=True, text=True, timeout=300); assert r.returncode and "over the bar" in r.stderr, (q, r.returncode, r.stdout[-300:], r.stderr[-500:])
# and no tool goes round it: only those that fetch write or read a box.txt of their own
bad = [f"{f}:{i}" for f in sorted(glob.glob("tools/*.py")) if os.path.basename(f) not in ("boxes.py", "realbox.py", "vcbox.py", "newscan.py") for i, l in enumerate(open(f, encoding="utf8"), 1) for m in re.finditer(r'open\((?:[^()]|\([^()]*\))*box\.txt"(?:[^()]|\([^()]*\))*\)', l) if not re.search(r'"[wa]"', m[0])]
assert not bad, "these open a box.txt themselves, not by boxes.py: " + ", ".join(bad)
if true: os.environ["FORBID"] = true; no("the true table, a scroll nobody has", new, "nobody")
print("  drawn: opened; real: only what the table lets, by need; 5 tools stop at an old list" + ("; the true table answers" if true else ""))
