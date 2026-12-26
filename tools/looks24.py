"""looks24.py LIST.txt OUTDIR [--seed N] [--share .63] [--styles styles]     looks for boxes at 2.4 um: so many as a scanner of 7.9 to 9.4 um sees them, the rest as one of 2.2 to 2.4
.63: of the 46 scrolls on the server on 26 December 2026, 17 had a scan of 2.2 to 2.4 um and 29 only coarser ones (10 of 8.64 um, 9 of 9.362, 8 of 8.139, one of 7.91, one of 4.32), and every scan is brought to 2.4 um for the nets.
Both kinds by tools/looks.py: every scroll as likely as any other within its kind, half of the boxes papyrus of one scan and scanner of another. A fine scan's averaged level (_L2) is no scan anybody would enlarge: left out.
Writes OUTDIR/list.txt, styles/ and looks.tsv as looks.py does, the boxes in LIST's order; then tools/presslist.py, then tools/coarse.py, which reads a box's kind off its style's `um`."""
import argparse, os, shutil, subprocess, sys, zlib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); A = argparse.ArgumentParser(); A.add_argument("list"); A.add_argument("out"); A.add_argument("--seed", type=int, default=1); A.add_argument("--share", type=float, default=.63); A.add_argument("--styles", default=H + "/../styles"); a = A.parse_args()
L = [l.split()[:3] for l in open(a.list) if len(l.split()) > 2]; n = len(L); r = np.random.default_rng([a.seed, 24, zlib.crc32(os.path.basename(os.path.normpath(a.out)).encode())])
k = a.share * n; coarse = r.permutation(n) < int(k) + (r.random() < k - int(k)); os.makedirs(a.out + "/styles", exist_ok=True); F, T = {}, {}   # (the fraction of a box by lot, so that short lists keep the share too)
for name, um, on in (("fine", 2.4, ~coarse), ("coarse", 8.6, coarse)):
    if not on.any(): continue
    d = f"{a.out}/{name}"; s = d + "-styles"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); os.makedirs(s, exist_ok=True)
    for f in os.listdir(a.styles):
        if f.endswith(".txt") and "_L2" not in f: shutil.copy(f"{a.styles}/{f}", s)
    with open(d + "/in.txt", "w", newline="\n") as f: f.writelines(" ".join(l) + "\n" for l, c in zip(L, on) if c)
    subprocess.run([sys.executable, H + "/looks.py", d + "/in.txt", d, "--um", str(um), "--seed", str(a.seed), "--styles", s], check=True, stdout=subprocess.DEVNULL)
    T.update((l.split("\t")[0], l) for l in open(d + "/looks.tsv").read().split("\n")[1:] if l)
    for l in open(d + "/list.txt"): p = l.split(); b = os.path.basename(p[0]); shutil.copy(p[3], f"{a.out}/styles/{b}.txt"); F[b] = f"{a.out}/{b} {p[1]} {p[2]} {a.out}/styles/{b}.txt\n"
    shutil.rmtree(d); shutil.rmtree(s)
B = [os.path.basename(os.path.normpath(l[0])) for l in L]
if len(set(B)) < n: raise SystemExit("two boxes of one name")
with open(a.out + "/list.txt", "w", newline="\n") as f: f.writelines(F[b] for b in B)
with open(a.out + "/looks.tsv", "w", newline="\n") as f: f.write("box\tpapyrus\tscanner\tkind\n" + "".join(f"{T[b]}\t{'coarse' if c else 'fine'}\n" for b, c in zip(B, coarse)))
print(f"{n} boxes, {coarse.sum()} of them as a coarser scanner sees them")
