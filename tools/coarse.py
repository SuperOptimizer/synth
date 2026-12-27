"""coarse.py SCROLL.scr LIST.txt [--render out/render] [--bignet out/bignet] [--pack out/boxpack] [--at 2] [--q 1] [--gpu CMD]     draws a list of boxes at 2.4 um, each as its own scanner sees it
LIST: render's, a line each: DIR Z,Y,X NZ,NY,NX STYLE. A style of a 2.2 to 2.4 um scan: drawn at 2.4 um. One of 7 to 10 um: its picture is drawn at that scan's own voxel, with a rim, and brought to 2.4 um by `bignet enlarge`, the way
`bignet tiles --um` brings a real scan; the labels are drawn at 2.4 um at the same place (cells of 9.6 um either way), and `see`, what can be told there, is the lower of the two.
--at: so many boxes lie unpacked at one time (one of 1088^3: 1.9 GB). --pack "": leave them as folders. --gpu: a command before each render, a lock for a shared card. A box that is there (DIR.syn, or DIR/ct.u8 with --pack "") is left alone;
one with the winding's axis in it cannot be packed and is left out, with a line that says so."""
import argparse, os, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import axis
A = argparse.ArgumentParser(); A.add_argument("scr"); A.add_argument("list"); X = ".exe" if os.name == "nt" else ""
for k, d in (("render", "out/render" + X), ("bignet", "out/bignet" + X), ("pack", "out/boxpack" + X), ("gpu", "")): A.add_argument("--" + k, default=d)
A.add_argument("--at", type=int, default=2); A.add_argument("--q", type=int, default=1); A.add_argument("--threads", type=int, default=8); a = A.parse_args(); UM, RIM = 2.4, 6; a.render, a.bignet, a.pack = (os.path.abspath(p) if p else "" for p in (a.render, a.bignet, a.pack))
L = [l.split() for l in open(a.list) if len(l.split()) == 4]; done = lambda d: os.path.exists(d + (".syn" if a.pack else "/ct.u8")); bad = 0; S = None
def um(style): return float(next(l.split()[1] for l in open(style) if l.split()[:1] == ["um"]))
def render(boxes, u, *o):
    if not boxes: return
    t = boxes[0][0] + ".list"
    with open(t, "w", newline="\n") as f: f.writelines(" ".join(b) + "\n" for b in boxes)
    r = subprocess.run([*a.gpu.split(), a.render, a.scr, "--list", t, "--um", f"{u:g}", "--fray", "1", "--labels", "1", *o], capture_output=True, text=True); os.remove(t)
    if r.returncode: sys.exit(f"render: {r.stderr[-300:]}")
L = [b for b in L if not done(b[0])]
for i in range(0, len(L), a.at):
    now = [(b, um(b[3])) for b in L[i:i + a.at]]; fine = [b for b, u in now if u < 3.5]; far = [(b, u) for b, u in now if u >= 3.5]
    if any(not 7 < u < 10 for _, u in far): sys.exit("a style of neither kind of scan")
    render(fine, UM, "--sub", "1", "--cell", "4"); render([b for b, _ in far], UM, "--sub", "1", "--cell", "4", "--ct", "0")
    for u in sorted({u for _, u in far}):
        # as many voxels as the box and a rim on each side take, on the renderer's own lattice of even voxels
        c = [([b[0] + "-scan", ",".join(f"{float(x) - RIM * u / 1e3:.6f}" for x in b[1].split(",")), ",".join(str(2 * int((int(n) * UM / u + 2 * RIM + 3) / 2)) for n in b[2].split(",")), b[3]], b[0]) for b, v in far if v == u]
        render([x for x, _ in c], u)
        for x, d in c: subprocess.run([a.bignet, "enlarge", x[0], d, "--threads", str(a.threads)], check=True, stdout=subprocess.DEVNULL); shutil.rmtree(x[0])
    S = S or axis.load(a.scr); axis.write(S, [b[0] for b, _ in now])   # which way is outwards
    for b, _ in now:
        d = b[0]
        if a.pack:
            r = subprocess.run([a.pack, d, d + ".part", "--q", str(a.q), "--threads", str(a.threads)], capture_output=True, text=True); shutil.rmtree(d)
            if r.returncode == 0: os.replace(d + ".part", d + ".syn")
            else:
                bad += 1; print(f"{d} left out: {r.stderr.strip()[-120:]}")
                if os.path.exists(d + ".part"): os.remove(d + ".part")
print(f"{len(L) - bad} boxes drawn, {bad} left out")
