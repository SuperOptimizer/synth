"""presslist.py: gives each box of a render list its own share of pressed papyrus (docs/style.md: press, press_line).
python presslist.py LIST.txt OUTDIR [--seed N] [--share .5] [--press .4,1] [--few 0,.3] [--line 4,20]
LIST: render's, a line each: DIR Z,Y,X NZ,NY,NX (a fourth word, a box's own style, is kept: the new lines go under it).
Writes OUTDIR/list.txt, the same boxes under OUTDIR/NAME with a style file each (OUTDIR/styles/), and OUTDIR/press.tsv: box, press, press_line.
`share` of the boxes are pressed in much of their room (`press` drawn from --press), a quarter in a few places (--few), a quarter nowhere. The same boxes, last folder of OUTDIR and seed give the same draw.
The scroll should have gone through tools/spread.py first: the crush leaves pressed sheets closer than real ones lie."""
import os, argparse, zlib
import numpy as np
A = argparse.ArgumentParser(); A.add_argument("list"); A.add_argument("out"); A.add_argument("--seed", type=int, default=1); A.add_argument("--share", type=float, default=.5); A.add_argument("--press", default=".4,1"); A.add_argument("--few", default="0,.3"); A.add_argument("--line", default="4,20"); a = A.parse_args()
two = lambda s: [float(x) for x in s.split(",")]
r = np.random.default_rng([a.seed, zlib.crc32(os.path.basename(os.path.normpath(a.out)).encode())]); L = [l.split() for l in open(a.list) if len(l.split()) > 2]
n = len(L); many = round(a.share * n); kind = r.permutation([2] * many + [1] * ((n - many) // 2) + [0] * (n - many - (n - many) // 2)); os.makedirs(a.out + "/styles", exist_ok=True); F, T = [], ["box\tpress\tpress_line"]
for l, k in zip(L, kind):
    b = os.path.basename(l[0]); press = r.uniform(*two(a.press if k == 2 else a.few)) * (k > 0); line = r.uniform(*two(a.line)); st = f"{a.out}/styles/{b}.txt"
    with open(st, "w", newline="\n") as f: f.write((open(l[3]).read().rstrip() + "\n" if len(l) > 3 else "") + f"press {press:.3f}\npress_line {line:.1f}\n")
    F.append(f"{a.out}/{b} {l[1]} {l[2]} {st}\n"); T.append(f"{b}\t{press:.3f}\t{line:.1f}\n")
with open(a.out + "/list.txt", "w", newline="\n") as f: f.writelines(F)
with open(a.out + "/press.tsv", "w", newline="\n") as f: f.write(T[0] + "\n" + "".join(T[1:]))
