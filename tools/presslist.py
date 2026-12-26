"""presslist.py: gives each box of a render list its own share of pressed papyrus (docs/style.md: press, press_line, press_gap, press_break, press_faint, touch).
python presslist.py LIST.txt OUTDIR [--seed N] [--share .85] [--press .6,1] [--few 0,.3] [--line 4,20] [--bond 1,1] [--gap 40,90] [--touch .6,1.5] [--faint 0,.75]
LIST: render's, a line each: DIR Z,Y,X NZ,NY,NX (a fourth word, a box's own style, is kept: the new lines go under it).
Writes OUTDIR/list.txt, the same boxes under OUTDIR/NAME with a style file each (OUTDIR/styles/), and OUTDIR/press.tsv: box, press, press_line, press_bond, press_gap, touch, press_faint.
--gap: the widest gap, um, that pressing closes. Up to 240, as it was, sheets that lie 270 um apart swelled to 230, and nets took each for two; now none grows by more than the gap drawn here.
--bond: how wide the line inside a sheet is beside the one to the next sheet; .4,2.5 makes it the fainter one in half of the boxes and the darker one in the others.
`share` of the boxes are pressed in much of their room (`press` drawn from --press); of the others half in a few places (--few), half nowhere. The same boxes, last folder of OUTDIR and seed give the same draw.
A style from before the dials of what papyrus is like inside (no `holes` in it) gets their middle values.
The scroll should be rolled and crushed with --pad 1.6, or have gone through tools/spread.py: else pressed sheets lie closer than real ones."""
import os, argparse, zlib
import numpy as np
A = argparse.ArgumentParser(); A.add_argument("list"); A.add_argument("out"); A.add_argument("--seed", type=int, default=1); A.add_argument("--share", type=float, default=.85); A.add_argument("--press", default=".6,1"); A.add_argument("--few", default="0,.3"); A.add_argument("--line", default="4,20"); A.add_argument("--bond", default="1,1"); A.add_argument("--gap", default="40,90"); A.add_argument("--touch", default=".6,1.5"); A.add_argument("--faint", default="0,.75"); a = A.parse_args()
LATER = "tube .4\nsizes .5\nsolid .6\npress_way .2\ncrooked 1\nholes 1.5\nfibres 1.7\nplates 1\n"
two = lambda s: [float(x) for x in s.split(",")]
r = np.random.default_rng([a.seed, zlib.crc32(os.path.basename(os.path.normpath(a.out)).encode())]); L = [l.split() for l in open(a.list) if len(l.split()) > 2]
n = len(L); many = round(a.share * n); kind = r.permutation([2] * many + [1] * ((n - many) // 2) + [0] * (n - many - (n - many) // 2)); os.makedirs(a.out + "/styles", exist_ok=True); F, T = [], ["box\tpress\tpress_line\tpress_bond\tpress_gap\ttouch\tpress_faint"]; r3 = np.random.default_rng([a.seed, 11, zlib.crc32(os.path.basename(os.path.normpath(a.out)).encode())]); r4 = np.random.default_rng([a.seed, 13, zlib.crc32(os.path.basename(os.path.normpath(a.out)).encode())]); r5 = np.random.default_rng([a.seed, 17, zlib.crc32(os.path.basename(os.path.normpath(a.out)).encode())]); r2 = np.random.default_rng([a.seed, 7, zlib.crc32(os.path.basename(os.path.normpath(a.out)).encode())])
for l, k in zip(L, kind):
    b = os.path.basename(l[0]); press = r.uniform(*two(a.press if k == 2 else a.few)) * (k > 0); line = r.uniform(*two(a.line)); bond = np.exp(r2.uniform(*np.log(two(a.bond)))); gap = r3.uniform(*two(a.gap)); touch = r4.uniform(*two(a.touch)); faint = r5.uniform(*two(a.faint)); st = f"{a.out}/styles/{b}.txt"
    own = open(l[3]).read().rstrip() + "\n" if len(l) > 3 else ""; own += "" if not own or "\nholes " in own else LATER
    with open(st, "w", newline="\n") as f: f.write(own + f"press {press:.3f}\npress_line {line:.1f}\npress_gap {gap:.0f}\npress_break 1\npress_faint {faint:.2f}\ntouch {touch:.2f}\n" + (f"press_bond {bond:.2f}\n" if a.bond != "1,1" else ""))
    F.append(f"{a.out}/{b} {l[1]} {l[2]} {st}\n"); T.append(f"{b}\t{press:.3f}\t{line:.1f}\t{bond:.2f}\t{gap:.0f}\t{touch:.2f}\t{faint:.2f}\n")
with open(a.out + "/list.txt", "w", newline="\n") as f: f.writelines(F)
with open(a.out + "/press.tsv", "w", newline="\n") as f: f.write(T[0] + "\n" + "".join(T[1:]))
