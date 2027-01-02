"""text_check.py OUT: the page of a text (script, tools/text): its parts fit together, its tables are true, its measures come back, and closed ground stays closed. SCRIPT: the program."""
import os, shutil, subprocess, sys
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); TT = os.path.join(HERE, "..", "tools", "text"); sys.path.insert(0, TT); import prep
S = os.environ["SCRIPT"]; out = sys.argv[1]; shutil.rmtree(out, True); os.makedirs(out); bad = 0
def ok(name, good, note=""):
    global bad; bad += not good; print("ok  " if good else "FAIL", name, note, flush=True)
def run(*a, **k): return subprocess.run([str(x) for x in a], check=k.pop("check", True), capture_output=True, text=True, encoding="utf8", **k)
py = [sys.executable, "-X", "utf8", "-W", "ignore"]; text = out + "/t.txt"
open(text, "w", encoding="utf8", newline="\n").write("\n".join(["Ἄνδρα μοι ἔννεπε, Μοῦσα, πολύτροπον, ὃς μάλα πολλὰ", "πλάγχθη, ἐπεὶ Τροίης ἱερὸν πτολίεθρον ἔπερσε·"] * 30) + "\n")
said = "".join(c for c in run(S, "say", text).stdout if "Α" <= c <= "Ω" or c == "Ϲ"); ok("capitals, no accents, lunate sigma", said.startswith("ΑΝΔΡΑΜΟΙΕΝΝΕΠΕΜΟΥϹΑΠΟΛΥΤΡΟΠΟΝΟϹΜΑΛΑΠΟΛΛΑ"), said[:40])
d = out + "/lay"; run(S, "lay", text, d, "--verse", 1, "--style", "plain", "--seed", 5); R = [l.rstrip("\n").split("\t") for l in open(d + "/letters.tsv", encoding="utf8")][1:]
ok("the table of letters is the text", "".join(r[1] for r in R) == said, f"{len(R)} letters")
def draw(name, oy, ox, h, w): run(S, "draw", d, out + "/" + name, "--um", "37.448", "--org", f"{oy},{ox}", "--n", f"{h},{w}"); return np.fromfile(out + "/" + name, "u1").reshape(h, w)
a = draw("whole", 0, 0, 1200, 1600); b = draw("part", 300, 410, 700, 900); ok("a part of a strip is the strip's part", (a[300:1000, 410:1310] == b).all()); U = .037448
def share(r): y0, x0, y1, x1 = [float(r[k]) / U for k in (8, 7, 10, 9)]; return y1 < 1200 and x1 < 1600 and (a[int(y0) - 1:int(y1) + 2, int(x0) - 1:int(x1) + 2] > 128).mean()
v = [share(r) for r in R]; v = [x for x in v if x is not False]; ok("every letter stands in its box", len(v) > 50 and min(v) > .05, f"{len(v)} boxes, least share of ink {min(v):.2f}")
E = [py[0], *py[1:], os.path.join(TT, "strip.py"), text]; P = ["--verse", 1, "--plain", 1, "--seed", 5]
run(*E, out + "/a", *P, "--wear", .2); run(*E, out + "/b", *P, "--wear", .2); run(*E, out + "/c", *P, "--wear", .6); f = lambda n: np.fromfile(out + "/" + n, "u1"); ok("the same seed, the same strip", (f("a.ink") == f("b.ink")).all() and (f("a.pen") == f("b.pen")).all()); ok("wear leaves the writing alone", (f("a.pen") == f("c.pen")).all() and (f("c.ink") > 128).sum() < .8 * (f("a.ink") > 128).sum(), "marked %d, %d" % ((f("a.ink") > 128).sum(), (f("c.ink") > 128).sum())); ok("0 is kept for not known", min(f("a.ink").min(), f("a.pen").min()) >= 1)
tab = out + "/s.tsv"
for line, height, slant, pen in ((5., 2., 2, .34), (6.2, 2.5, -6, .4)):
    run(*E, out + "/known", "--verse", 1, "--plain", 1, "--seed", 4, "--wear", .2, "--line", line, "--height", height, "--slant", slant, "--pen", pen); h, w = [int(x) for l in open(out + "/known.txt", encoding="utf8") if l.startswith("n ") for x in l.split()[1:]]; Image.fromarray(np.ascontiguousarray(f("known.ink").reshape(h, w)[::2, ::2])).save(out + "/known-000.png"); open(tab, "w").write("known\tsample\t0\t-\t-\t.01\n")
    m = run(*py, os.path.join(TT, "measure.py"), out, tab, out + "/m.tsv").stdout.split("\t"); got = [float(m[k]) for k in (3, 6, 7, 8)]; ok("measures come back", abs(got[0] - line) < .1 and -.05 < got[1] - height < .45 and abs(got[2] - slant) < 3 and abs(got[3] - pen) < .1, "line %.2f of %.1f, height with the pen %.2f of %.1f, slant %.1f of %d, stroke %.2f of %.2f" % (got[0], line, got[1], height, got[2], slant, got[3], pen))
open(tab, "w").write("known\tlearn\t0\t-\t-\t.01\n"); r = run(*py, os.path.join(TT, "measure.py"), out, tab, out + "/m.tsv"); ok("no list of closed ground, no measure", "left out" in r.stdout and len(open(out + "/m.tsv").read().splitlines()) == 2, r.stdout.strip())
# closed ground: pictures begin every 13352 pixels and the list's columns run the other way, from the strip's far end
W = 13352; n = W + 2000; os.makedirs(out + "/free"); F = np.zeros((4, -(-n // 100)), "u1"); F[:, :25] = 1; F[1] = 0; np.save(out + "/free/x.npy", F); open(out + "/free/x.cell", "w").write("100"); Image.fromarray(np.full((400, W + 300), 200, "u1")).save(out + "/x-000.png"); Image.fromarray(np.full((400, 2015), 200, "u1")).save(out + "/x-001.png")
m = prep.open_ground(np.full((400, 2015), 200, "u1"), out + "/x-001.png", out + "/free", "x"); m0 = prep.open_ground(np.full((400, W + 300), 200, "u1"), out + "/x-000.png", out + "/free", "x"); keep = m[0] > 0; ok("closed ground is as if never read", keep[:2000].all() and not m[100:200].any() and not m0[0, :W - 501].any() and (m0[0, W - 499:W] > 0).all(), f"{keep.mean():.2f} of the last picture, {(m0[0] > 0).mean():.3f} of the one before")
r = np.random.default_rng(1); u = 60 + 6 * prep.nd.gaussian_filter(r.standard_normal((600, 700)), 3) * 10; v = np.zeros((600, 700)); v[200:216, 100:500] = 120; v[:, 300:314] = 90; u += prep.nd.gaussian_filter(v, 2); x = u.copy(); x[:, 410] += 30; x[333] -= 9; m, n = prep.seams(np.clip(x, 1, 255).astype("u1")); e = np.abs(m.astype("f4") - u); ok("seams go, strokes stay", max(e[20:-20, c].mean() for c in range(405, 416)) < 1.5 and max(e[r, 20:-20].mean() for r in range(328, 339)) < 1.5 and e.mean() < .6 and n < .005, f"{max(e[20:-20, c].mean() for c in range(405, 416)):.1f} and {max(e[r, 20:-20].mean() for r in range(328, 339)):.1f} greys left at most within 5 pixels of seams of 30 and 9, {100 * n:.2f} % touched")
shutil.rmtree(out); sys.exit(bad > 0)
