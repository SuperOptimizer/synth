"""ink2d_check.py OUT: the ink net's program without a card: bare lines lie in the middle of strokes, a tiny net learns a few steps, draws, and draws a part of a strip as it draws the whole. SCRIPT, INK2D. No real map, and no judge of how good a net is."""
import os, shutil, subprocess, sys
import numpy as np
from scipy import ndimage as nd
S, N = os.environ["SCRIPT"], os.environ["INK2D"]; out = sys.argv[1]; shutil.rmtree(out, True); os.makedirs(out + "/set"); bad = 0
def ok(name, good, note=""):
    global bad; bad += not good; print("ok  " if good else "FAIL", name, note, flush=True)
def run(*a): r = subprocess.run([str(x) for x in a], capture_output=True, text=True, encoding="utf8"); assert r.returncode == 0, (a[:3], r.stderr[-600:]); return r.stdout
open(out + "/t.txt", "w", encoding="utf8", newline="\n").write("ανδρα μοι εννεπε μουσα πολυτροπον ος μαλα πολλα πλαγχθη επει τροιης ιερον πτολιεθρον επερσε " * 12); P = []
for k, hand in ((0, "a"), (1, "a"), (2, "b"), (3, "b")):
    run(S, "lay", out + "/t.txt", out + "/lay", "--seed", k, "--hand", 11 + k // 2); h, w = 512, 768; run(S, "draw", out + "/lay", out + "/p", "--um", "37.448", "--org", "600,300", "--n", f"{h},{w}", "--pen", .6); u = np.fromfile(out + "/p", "u1").reshape(h, w) / 255.; g = nd.gaussian_filter(np.random.default_rng(k).standard_normal((h, w)), 3) * 6
    m = (1 + np.round(254 * np.clip(.22 + .6 * nd.gaussian_filter(u, 1) + .03 * g, .1, .9))).astype("u1"); m.tofile(f"{out}/set/{hand}{k}.u8"); run(N, "thin", f"{out}/set/{hand}{k}.u8", h, w, f"{out}/set/{hand}{k}.ln"); open(f"{out}/set/{hand}{k}.win", "w").write("".join(f"{y} {x} .1\n" for y in range(0, h - 255, 64) for x in range(0, w - 255, 64))); P.append(f"{hand}{k}\t{hand}\t{h}\t{w}\t{'judge' if k % 2 else 'learn'}\n")
open(out + "/set/pieces.tsv", "w").write("# name hand ny nx use\n" + "".join(P)); l = np.fromfile(out + "/set/b3.ln", "u1").reshape(h, w) > 178; d = nd.distance_transform_edt(m > 128); ridge = nd.maximum_filter(d, 7); ok("bare lines lie in the middle of strokes", l.sum() > 500 and (d[l] > 0).all() and np.mean(d[l] > .6 * ridge[l]) > .85, f"{l.sum()} pixels, {np.mean(d[l] > .6 * ridge[l]):.2f} of them on the ridge"); ok("lines are thin", (nd.distance_transform_edt(l) > 1.5).mean() < 1e-4)   # soft edged; above .7 is what src/ink2d.c takes for a line
run(N, "train", "--set", out + "/set", "--out", out + "/net", "--steps", 4, "--batch", 2, "--width", 16, "--letters", 0, "--save", 2, "--say", 2, "--threads", 2); ok("a tiny net is taught and kept", os.path.exists(out + "/net/ink2d.net") and len(open(out + "/net/loss.tsv").read().splitlines()) >= 2)
a = lambda o, oy, ox, y, x, *more: (np.fromfile(out + "/set/b3.ln", "u1").reshape(h, w)[oy:oy + y, ox:ox + x].tofile(out + "/q.ln"), run(N, "draw", out + "/q.ln", y, x, out + "/" + o, "--net", out + "/net/ink2d.net", "--set", out + "/set", "--style", "a:1,b:1", "--steps", 3, "--seed", 9, "--org", f"{oy},{ox}", "--batch", 2, "--threads", 2, *more), np.fromfile(out + "/" + o, "u1").reshape(y, x).astype(int))[2]
A = a("w.u8", 0, 0, 384, 640); B = a("w2.u8", 0, 0, 384, 640); ok("the same seed draws the same", (A == B).all()); C = a("c.u8", 0, 192, 384, 448); e = np.abs(A[:, 192:] - C); ok("a part is drawn as the whole, but for its edge", e[:, 300:].max() <= 2 and A.std() > 3, f"difference {e[:, 300:].max()} greys away from the edge, {e[:, :64].max()} at it")
ok("let go at once, the lines count for nothing; never, for all", (a("l.u8", 0, 0, 384, 640, "--loose", 0) == A).all() and (a("l.u8", 0, 0, 384, 640, "--loose", 1e9) != A).any())
if "KEEP" not in os.environ: shutil.rmtree(out)
sys.exit(bad > 0)
