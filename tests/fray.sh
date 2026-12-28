#!/bin/sh
# tests/fray.sh: the papyrus itself (src/fray.h, render --fray 1), on the CPU: leaves and bends as functions; the drawn leaves of a spiral and of a folded sheet given to cross; the same seed the same bytes, a box cut from a larger one too. MCCDIR as for build.sh; PY: a python with numpy and PIL
set -e
cd "$(dirname "$0")/.."
: "${MCCDIR:?the folder of mcc}"
PY=${PY:-python3} O=${O:-out/frt}
case $(uname -s) in Linux) H=linux-x64 X= ;; *) H=windows-x64 X=.exe ;; esac
mkdir -p "$O"
[ -n "${NOBUILD:-}" ] || sh build.sh render cross
cc() { "$MCCDIR/mcc$X" -std=gnu23 -Wall -Wextra -O2 -march=native -ffp-contract=off -D_GNU_SOURCE -Iinclude -isystem "$MCCDIR/$H/ext/include" "$@"; }
cc -o "$O/fray_check$X" tests/fray_check.cu -L"$MCCDIR/cuda/lib64" -L"$MCCDIR/$H/ext/lib" -lcudart -lm
cc -o "$O/mkscr$X" tests/mkscr.c -lm
export MCUDA_BACKEND=cpu MCUDA_THREADS="${THREADS:-6}"
"$O/fray_check$X"
"$O/mkscr$X" spiral "$O/s.scr" thick=.09; "$O/mkscr$X" fold "$O/f.scr"
r() { "out/render$X" "$@" > "$O/log" || { cat "$O/log"; exit 1; }; }
r "$O/s.scr" "$O/x" --um 9.6 --org 2,.4,1.6 --n 48,64,64 --fray 1 --leaves "$O/sl.scr"; "$PY" tests/leaves_check.py "$O/sl.scr" "out/cross$X"
r "$O/f.scr" "$O/x" --um 9.6 --org 2,-1,-1 --n 32,96,96 --fray 1 --leaves "$O/fl.scr"; "$PY" tests/leaves_check.py "$O/fl.scr" "out/cross$X"
for k in a b; do r "$O/s.scr" "$O/$k" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1; done
r "$O/s.scr" "$O/c" --um 9.6 --org 2.0736,.6144,1.7664 --n 8,32,40 --labels 1 --fray 1 --tile 30
for f in ct.u8 T.f32 m.u8 see.u8 n.i8 w.f32; do cmp "$O/a/$f" "$O/b/$f"; done; echo "same bytes twice: ok"
"$PY" tests/render_check.py same "$O/a" "$O/c" 4 20 16
r "$O/s.scr" "$O/d" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --cell 4
"$PY" - "$O/a" "$O/d" <<'P'
import sys, numpy as np
a, d = sys.argv[1:]; assert open(a + "/ct.u8", "rb").read() == open(d + "/ct.u8", "rb").read(), "another CT with --cell 4"; assert "cell 4" in open(d + "/box.txt").read()
p, q = np.fromfile(a + "/ph.f32", "f4").reshape(8, 32, 32), np.fromfile(d + "/ph.f32", "f4").reshape(4, 16, 16); s = np.stack([p[i::2, j::2, k::2] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
e = abs(s.mean(0) - q)[(s.max(0) - s.min(0)) < .2]; assert len(e) > 200 and np.median(e) < .02, (len(e), np.median(e)); print(f"labels of 4 voxels against those of 2: {len(e)} cells, middle difference {np.median(e):.4f} turns: ok")
P
printf 'bundle 0\n' > "$O/plain.txt"; r "$O/s.scr" "$O/e" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/plain.txt"
for f in T.f32 ph.f32 uv.f32 w.f32 n.i8 see.u8; do cmp "$O/a/$f" "$O/e/$f"; done
"$PY" - "$O/a" "$O/e" <<'P'
import sys, numpy as np
a, e = sys.argv[1:]; m, k = (np.fromfile(d + "/m.u8", "u1") for d in (a, e)); c = np.fromfile(a + "/ct.u8", "u1").reshape(8, 2, 32, 2, 32, 2).mean((1, 3, 5)).ravel(); hole, pap = (m & 129) == 129, (m & 129) == 1
assert ((k & 129) != 129).all() and (np.where(hole, m & 127, m) == k).all(), "ribbons change more of m.u8 than the mark for holes"; assert hole.sum() > 50 and c[hole].mean() < c[pap].mean() - 20, (hole.sum(), c[hole].mean(), c[pap].mean()); print(f"ribbons and pith: labels as without them, {hole.sum()} holes marked, grey {c[hole].mean():.0f} there, {c[pap].mean():.0f} on papyrus: ok")
P
# the dials of the material change the picture alone
printf 'mottle .5\ncloud .2\nstand .3\ntube .9\nsizes .9\nlines 1\nplies .4\n' > "$O/look.txt"; r "$O/s.scr" "$O/g" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/look.txt"
for f in T.f32 ph.f32 uv.f32 w.f32 n.i8 see.u8; do cmp "$O/a/$f" "$O/g/$f"; done; ! cmp -s "$O/a/ct.u8" "$O/g/ct.u8"; echo "other material, same labels: ok"
# pressed on each other: the leaves cross nothing, the gaps are filled, and the turn runs on evenly from sheet to sheet
printf 'press 1\npress_line 12\n' > "$O/press.txt"
r "$O/s.scr" "$O/x" --um 9.6 --org 2,.4,1.6 --n 48,64,64 --fray 1 --style "$O/press.txt" --leaves "$O/spl.scr"; "$PY" tests/leaves_check.py "$O/spl.scr" "out/cross$X"
r "$O/f.scr" "$O/x" --um 9.6 --org 2,-1,-1 --n 32,96,96 --fray 1 --style "$O/press.txt" --leaves "$O/fpl.scr"; "$PY" tests/leaves_check.py "$O/fpl.scr" "out/cross$X"
r "$O/s.scr" "$O/p" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/press.txt"
# the two lines alike: no crossings either; --ask tight changes `see` alone
printf 'press 1\npress_line 12\npress_even 1\npress_way 0\ncrooked 1\n' > "$O/even.txt"
r "$O/s.scr" "$O/x" --um 9.6 --org 2,.4,1.6 --n 48,64,64 --fray 1 --style "$O/even.txt" --leaves "$O/sev.scr"; "$PY" tests/leaves_check.py "$O/sev.scr" "out/cross$X"
r "$O/f.scr" "$O/x" --um 9.6 --org 2,-1,-1 --n 32,96,96 --fray 1 --style "$O/even.txt" --leaves "$O/fev.scr"; "$PY" tests/leaves_check.py "$O/fev.scr" "out/cross$X"
r "$O/s.scr" "$O/ev" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/even.txt"; r "$O/s.scr" "$O/ask" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/even.txt" --ask tight
for f in T.f32 ph.f32 w.f32 m.u8 ct.u8; do cmp "$O/ev/$f" "$O/ask/$f"; done; if cmp -s "$O/ev/see.u8" "$O/ask/see.u8" || cmp -s "$O/ev/ct.u8" "$O/p/ct.u8"; then echo "press_even or --ask does nothing"; exit 1; fi
"$PY" - "$O/a" "$O/p" <<'P'
import sys, numpy as np
R = []
for d in sys.argv[1:]:
    m = np.fromfile(d + "/m.u8", "u1").reshape(8, 32, 32); T, see = np.fromfile(d + "/T.f32", "f4").reshape(m.shape), np.fromfile(d + "/see.u8", "u1").reshape(m.shape); st = max(np.nanpercentile(abs(np.diff(T, axis=k)), 99.5) for k in (0, 1, 2)); R.append((((m & 1) > 0).mean(), st, see[np.isfinite(T)].mean() / 255))
(a, sa, ea), (p, sp, ep) = R; print(f"pressed: papyrus {a:.2f} -> {p:.2f} of the room, largest step of the turn between cells {sa:.2f} -> {sp:.2f}, see {ea:.2f} -> {ep:.2f}"); assert p > a + .1 and p > .85 and sp < sa + .05 and ep > .3, "press"
P
# single neighbours touch here and there: nothing crosses either, both sides of a gap agree, and it is less than pressing
printf 'touch 1.2\npress_gap 120\n' > "$O/touch.txt"
r "$O/s.scr" "$O/x" --um 9.6 --org 2,.4,1.6 --n 48,64,64 --fray 1 --style "$O/touch.txt" --leaves "$O/stl.scr"; "$PY" tests/leaves_check.py "$O/stl.scr" "out/cross$X"
r "$O/f.scr" "$O/x" --um 9.6 --org 2,-1,-1 --n 32,96,96 --fray 1 --style "$O/touch.txt" --leaves "$O/ftl.scr"; "$PY" tests/leaves_check.py "$O/ftl.scr" "out/cross$X"
r "$O/s.scr" "$O/t" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/touch.txt"
# lines that waver and stop: nothing crosses, the turns are those of a whole line within a twentieth
printf 'press 1\npress_line 30\npress_break 1\n' > "$O/break.txt"; printf 'press 1\npress_line 30\n' > "$O/whole.txt"
r "$O/s.scr" "$O/x" --um 9.6 --org 2,.4,1.6 --n 48,64,64 --fray 1 --style "$O/break.txt" --leaves "$O/sbl.scr"; "$PY" tests/leaves_check.py "$O/sbl.scr" "out/cross$X"
r "$O/f.scr" "$O/x" --um 9.6 --org 2,-1,-1 --n 32,96,96 --fray 1 --style "$O/break.txt" --leaves "$O/fbl.scr"; "$PY" tests/leaves_check.py "$O/fbl.scr" "out/cross$X"
for i in break whole; do r "$O/s.scr" "$O/$i" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/$i.txt"; done
"$PY" - "$O/break" "$O/whole" <<'P'
import sys, numpy as np
(b, tb), (w, tw) = (((np.fromfile(d + "/m.u8", "u1") & 1) > 0, np.fromfile(d + "/T.f32", "<f4")) for d in sys.argv[1:]); f = b & w & np.isfinite(tb) & np.isfinite(tw); e = np.percentile(abs(tb - tw)[f], [50, 99]); print(f"broken lines: papyrus {w.mean():.3f} -> {b.mean():.3f}, turns {e[0]:.3f} apart in the middle, {e[1]:.3f} at 99 %: ok")
assert f.sum() > 1000 and e[0] < .05 and b.mean() > w.mean() - .06, "press_break"
P
# lines that are faint for millimetres: the turns stay, and the darkest tenth of the papyrus comes near its middle
for i in 0 1; do printf "press 1\\npress_line 30\\npress_break 1\\nholes 2\\nplates 1\\nfibres 1.7\\npress_faint $i\\n" > "$O/faint.txt"; r "$O/s.scr" "$O/fa$i" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/faint.txt"; done
r "$O/f.scr" "$O/x" --um 9.6 --org 2,-1,-1 --n 32,96,96 --fray 1 --style "$O/faint.txt" --leaves "$O/ffl.scr"; "$PY" tests/leaves_check.py "$O/ffl.scr" "out/cross$X"
"$PY" - "$O/fa0" "$O/fa1" <<'P'
import sys, numpy as np
(a, ta), (b, tb) = ((np.fromfile(d + "/ct.u8", "u1").astype(float), np.fromfile(d + "/T.f32", "<f4")) for d in sys.argv[1:]); f = np.isfinite(ta) & np.isfinite(tb); e = np.percentile(abs(ta - tb)[f], 50); m = .5 * (np.percentile(b, 1) + np.median(b)); x, y = ((v < m).mean() for v in (a, b))
assert f.sum() > 1000 and e < .05 and y < .7 * x, ("press_faint", e, x, y); print(f"faint lines: {100 * x:.1f} -> {100 * y:.1f} % darker than half way, turns {e:.3f} apart: ok")
P
# lines along the fibres and holes in the papyrus: the picture alone changes, and a hole says so in m.u8 (128) and keeps its turn
printf 'fibres 2\nholes 2.5\n' > "$O/holes.txt"; r "$O/s.scr" "$O/h" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/holes.txt"
for f in T.f32 ph.f32 uv.f32 w.f32 n.i8 see.u8; do cmp "$O/a/$f" "$O/h/$f"; done
"$PY" - "$O/a" "$O/h" "$O/t" "$O/p" <<'P'
import sys, numpy as np
M = lambda d: np.fromfile(d + "/m.u8", "u1"); C = lambda d: np.fromfile(d + "/ct.u8", "u1").reshape(8, 2, 32, 2, 32, 2).mean((1, 3, 5)).ravel(); a, h, t, p = sys.argv[1:]; x, y = M(a), M(h); hole = ((y & 129) == 129) & ((x & 128) == 0)
assert ((x & 127) == (y & 127)).all() and hole.mean() > .002 and (C(h) - C(a))[hole].mean() < -15, (hole.mean(), (C(h) - C(a))[hole].mean()); f = lambda d: ((M(d) & 1) > 0).mean(); assert f(a) + .01 < f(t) < f(p), (f(a), f(t), f(p))
print(f"holes: {hole.mean():.3f} more of the room, {(C(h) - C(a))[hole].mean():.0f} greys there, turns as without them; touching: papyrus {f(a):.2f} -> {f(t):.2f}, pressed {f(p):.2f}: ok")
P
# press_gap: only narrow gaps close
printf 'press 1\npress_line 12\npress_gap 1\n' > "$O/narrow.txt"; r "$O/s.scr" "$O/n" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/narrow.txt"
# what lies loose in the gaps: the picture fills, the labels keep their turns and say that it is no papyrus of the sheet; a cut box is the same bytes
printf 'litter 1.5\nrolls 1\n' > "$O/litter.txt"; r "$O/s.scr" "$O/li" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/litter.txt"; r "$O/s.scr" "$O/lc" --um 9.6 --org 2.0736,.6144,1.7664 --n 8,32,40 --labels 1 --fray 1 --tile 30 --style "$O/litter.txt"
for f in T.f32 ph.f32 uv.f32 w.f32 n.i8; do cmp "$O/a/$f" "$O/li/$f"; done; "$PY" tests/render_check.py same "$O/li" "$O/lc" 4 20 16
"$PY" - "$O/a" "$O/li" "$O/p" "$O/n" <<'P'
import sys, numpy as np
M = lambda d: np.fromfile(d + "/m.u8", "u1"); C = lambda d: np.fromfile(d + "/ct.u8", "u1").reshape(8, 2, 32, 2, 32, 2).mean((1, 3, 5)).ravel(); S = lambda d: np.fromfile(d + "/see.u8", "u1").astype(int); a, l, p, n = sys.argv[1:]
x, y = M(a), M(l); bit = (y & 64) > 0; ca, cl = C(a), C(l); assert ((y & 191) == (x & 191)).all() and not (y[bit] & 1).any(), "litter changes the sheets' marks"; assert bit.mean() > .02 and (cl - ca)[bit].mean() > 25, (bit.mean(), (cl - ca)[bit].mean()); assert abs((cl - ca)[(x & 1) > 0]).mean() < 6 and (S(l) <= S(a)).all() and (S(l) < S(a)).any(), "see"
print(f"loose bits: {bit.mean():.2f} of the room, {(cl - ca)[bit].mean():.0f} greys brighter there, turns as without them: ok")
f = lambda d: ((M(d) & 1) > 0).mean(); assert f(n) < f(a) + .3 * (f(p) - f(a)), (f(a), f(n), f(p)); print(f"press_gap 1: papyrus {f(a):.2f} -> {f(n):.2f} of the room, 240: {f(p):.2f}: ok")
P
# layers that lead off the sheet in solid papyrus: another picture, the same labels, only the marks of holes move
for k in 0 80; do printf 'press 1\npress_line 12\npress_break 1\npress_faint .3\nholes 1.5\nfibres 1.5\nsolid .6\naskew %s\naskew_mm 1.5\naskew_fine %s\naskew_spread 1\n' $k $k > "$O/ask$k.txt"; r "$O/s.scr" "$O/as$k" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/ask$k.txt"; done
r "$O/s.scr" "$O/asc" --um 9.6 --org 2.0736,.6144,1.7664 --n 8,32,40 --labels 1 --fray 1 --style "$O/ask80.txt" --tile 30; "$PY" tests/render_check.py same "$O/as80" "$O/asc" 4 20 16
for f in T.f32 ph.f32 uv.f32 w.f32 n.i8 see.u8; do cmp "$O/as0/$f" "$O/as80/$f"; done
"$PY" - "$O/as0" "$O/as80" <<'P'
import sys, numpy as np
m, k = (np.fromfile(d + "/m.u8", "u1") for d in sys.argv[1:]); c, e = (np.fromfile(d + "/ct.u8", "u1").astype(int) for d in sys.argv[1:]); assert not ((m ^ k) & 126).any(), "askew changes more of m.u8 than the marks for holes"; assert abs(c - e).mean() > 3 and abs(c.mean() - e.mean()) < 3, (abs(c - e).mean(), c.mean(), e.mean()); print(f"askew: labels as without it, greys {abs(c - e).mean():.1f} apart, {e.mean() - c.mean():+.1f} in the mean: ok")
P
# pressed ground's own dials: written out at their defaults they change no byte; set, they darken it and move no label but the marks for holes
{ cat "$O/ask80.txt"; printf 'press_less 0\npress_bright 1\npress_holes -1\npress_flat 1\ncrossed 0\nmuddle 0\npress_deep 0\npress_slits 0\nslit_high 15\nslit_in .5\npress_lumps .45\npress_shades .65\n'; } > "$O/pg0.txt"; { cat "$O/ask80.txt"; printf 'press_less .08\npress_bright .3\npress_holes 4\npress_flat .8\npress_deep .4\npress_slits 6\n'; } > "$O/pg1.txt"; { cat "$O/ask80.txt"; echo 'crossed 1'; } > "$O/pg2.txt"; { cat "$O/ask80.txt"; echo 'muddle .6'; } > "$O/pg3.txt"; { echo '# papyrus of PHercA_1_L0, scanner of PHercB_2_L0'; cat "$O/ask80.txt"; printf 'press_slits 11\nslit_in 0\nslit_lean 0\nslit_lean_long 0\n'; } > "$O/pg4.txt"; sed 's/^\(slit_lean[_long]*\) 0/\1 1/' "$O/pg4.txt" > "$O/pg5.txt"
for k in 0 1 2 3 4 5; do r "$O/s.scr" "$O/pg$k" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/pg$k.txt"; done
for f in ct.u8 T.f32 m.u8 see.u8 n.i8 w.f32 uv.f32; do cmp "$O/as80/$f" "$O/pg0/$f"; done; for f in T.f32 ph.f32 uv.f32 w.f32 n.i8 see.u8; do for k in 1 2 4 5; do cmp "$O/as80/$f" "$O/pg$k/$f"; done; done
"$PY" - "$O/as80" "$O/pg1" "$O/pg2" <<'P'
import sys, numpy as np
(m, k, l), (c, e, x) = ([np.fromfile(d + f, "u1").astype(int) for d in sys.argv[1:]] for f in ("/m.u8", "/ct.u8")); assert not ((m ^ k | m ^ l) & 126).any(), "more of m.u8 than the marks for holes"
d = e.mean() - c.mean(); assert -40 < d < -3 and abs(e - c).mean() > 3, (d, abs(e - c).mean()); print(f"pressed ground: labels as without it, {d:+.1f} greys in the mean: ok"); q = abs(x - c).mean(); assert q > 2 and abs(x.mean() - c.mean()) < 2, (q, x.mean() - c.mean()); print(f"crossed: labels as without it, greys {q:.1f} apart, {x.mean() - c.mean():+.1f} in the mean: ok")
P
# solid ground is striped along the sheet, not lumpy: how alike the fine greys are 29 um further along the scroll. With both dials at 1 it is drawn as before 27 December 2026 and must fail the bar
printf 'press 1\npress_line 12\npress_break 1\npress_faint .3\nholes 1\nfibres .5\nsolid .4\nplates .4\nplies .5\nlines .9\nstand .4\nnoise 0\nnoise_sheet 0\naskew 80\naskew_mm 1.5\naskew_fine 80\naskew_spread 1\nmottle .4\n' > "$O/pg6.txt"; { cat "$O/pg6.txt"; printf 'press_lumps 1\npress_shades 1\n'; } > "$O/pg7.txt"
for k in 6 7; do r "$O/s.scr" "$O/pg$k" --um 9.6 --org 2.0352,.4224,1.6128 --n 16,64,64 --labels 1 --fray 1 --style "$O/pg$k.txt"; done; for f in T.f32 ph.f32 uv.f32 w.f32 n.i8 see.u8 m.u8; do cmp "$O/pg6/$f" "$O/pg7/$f"; done
"$PY" - "$O/pg6" "$O/pg7" <<'P'
import sys, numpy as np
from scipy.ndimage import gaussian_filter as G
def along(d): v = np.fromfile(d + "/ct.u8", "u1").reshape(16, 64, 64).astype("f4"); b = G(v, .64) - G(v, 2.6); q = v > .6 * np.percentile(v, 75); k = q[:-3] & q[3:]; return float(np.corrcoef(b[:-3][k], b[3:][k])[0, 1])
a, o = map(along, sys.argv[1:]); assert a > .44 > o, (a, o); print(f"solid ground: labels as before, alike 29 um along the scroll {a:.2f}, was {o:.2f}: ok")
P
"$PY" - "$O/as80" "$O/pg3" <<'P'
import sys, numpy as np
from scipy.ndimage import gaussian_filter as G
c, e = (np.fromfile(d + "/ct.u8", "u1").reshape(16, 64, 64).astype("f4") for d in sys.argv[1:]); T, U = (np.fromfile(d + "/T.f32", "<f4") for d in sys.argv[1:]); k = np.isfinite(T) & np.isfinite(U); d = abs(T - U)[k]; assert k.sum() > .98 * np.isfinite(T).sum() and np.percentile(d, 99) < .1, (k.sum(), np.percentile(d, 99))
def way(v): g = np.gradient(G(v, 1.)); J = np.stack([G(a * b, 3.)[4:-4, 8:-8, 8:-8] for a in g for b in g], -1).reshape(-1, 3, 3); w = np.linalg.eigvalsh(J); return float(np.median((w[:, 2] - w[:, 1]) / np.maximum(w[:, 2], 1e-6)))
a, b = way(c), way(e); assert b < a - .05 and abs(c.mean() - e.mean()) < 6, (a, b, c.mean(), e.mean()); print(f"muddle: the turn as without it, one way stands out by {b:.2f}, was {a:.2f}: ok")
P
"$PY" - "$O/as80" "$O/pg4" "$O/pg5" <<'P'
import sys, numpy as np
c, e, g = (np.fromfile(d + "/ct.u8", "u1").reshape(16, 64, 64).astype("f4") for d in sys.argv[1:]); w = np.fromfile(sys.argv[1] + "/w.f32", "<f4"); k = round((16 * 64 * 64 / w.size) ** (1 / 3)); w = abs(w.reshape(16 // k, 64 // k, 64 // k)); f = np.isfinite(w); dark = lambda e: f & ((c - e).reshape(16 // k, k, 64 // k, k, 64 // k, k).mean((1, 3, 5)) > 20); s, l = dark(e), dark(g); a, b, h = (w[s] > .3).mean(), (w[f] > .3).mean(), (w[l] > .3).mean()
assert l.sum() > 40 and h < a - .1, (l.sum(), h, a); print(f"slits along the layers one sees: {l.mean():.1%} of the room, {h:.0%} of it in a sheet's outer two fifths: ok")
assert s.sum() > 40 and a > b + .2, (s.sum(), a, b); assert "looks PHercA PHercB" in open(sys.argv[2] + "/box.txt").read() and "looks" not in open(sys.argv[1] + "/box.txt").read(); print(f"slits: {s.mean():.1%} of the room, {a:.0%} of it in a sheet's outer two fifths (evenly spread {b:.0%}): ok")
P
# tools/spread.py: wider only where the sheets are close, no crossings, a box goes with its papyrus; tools/presslist.py: the same draw twice
printf 'X 1.9,.3,1.5 32,64,64\nY 1.9,-1.8,-.3 32,64,64\n' > "$O/l.txt"; "$PY" tools/spread.py "$O/s.scr" "$O/w.scr" --to .22 --most 1.5 --along .5 --list "$O/l.txt" "$O/lw.txt"; "out/cross$X" "$O/w.scr" | grep "^crossings 0"
"$PY" tools/spread.py "$O/s.scr" "$O/same.scr" --to .01 > "$O/log"
for k in 1 2; do "$PY" tools/presslist.py "$O/lw.txt" "$O/arm"; cat "$O/arm/list.txt" "$O/arm/press.tsv" "$O/arm/styles/X.txt" > "$O/arm$k.txt"; done; cmp "$O/arm1.txt" "$O/arm2.txt"
"$PY" - "$O" <<'P'
import sys, numpy as np
O = sys.argv[1]; R = lambda f: open(f"{O}/{f}.scr", "rb").read(); a, w, z = R("s"), R("w"), R("same"); nu, nv = np.frombuffer(a, "<i8", 2, 16); n = nu * nv; P = lambda b: np.frombuffer(b, "<f4", 3 * n, 256).reshape(n, 3)
assert a[256 + 12 * n:] == w[256 + 12 * n:] and abs(P(a) - P(z)).max() < 1e-5, "spread.py changes more than places"
r, q = (np.hypot(*(P(b)[:, 1:] - P(b)[:, 1:][np.frombuffer(b, "<f4", n, 256 + 16 * n) < 1.5].mean(0)).T) for b in (a, w)); assert (q > r - .03).all() and 1.02 < np.median(q / np.maximum(r, .1)) < 1.51, (np.min(q - r), np.median(q / r))
o, m = ([[float(v) for v in l.split()[1].split(",")] for l in open(f"{O}/{f}.txt")] for f in ("l", "lw")); h = np.array([32, 64, 64]) * .0048
for x, y in zip(np.array(o) + h, np.array(m) + h): i = np.argsort(((P(a) - x) ** 2).sum(1))[:4]; assert abs((P(w)[i] - P(a)[i]).mean(0) - (y - x)).max() < .06, "the box did not go along"
print(f"spread: radius times {np.median(q / np.maximum(r, .1)):.2f} in the middle, boxes went along: ok")
P
# tools/spread.py --turn: turns as high as asked for, of many heights with SD, no crossings, a box goes with its papyrus, the same seed the same bytes
"$PY" tools/spread.py "$O/s.scr" "$O/h.scr" --turn 150 --list "$O/l.txt" "$O/lh.txt" > "$O/log"; for k in 1 2; do "$PY" tools/spread.py "$O/s.scr" "$O/v$k.scr" --turn 150,.12,1.5 > "$O/log"; done; cmp "$O/v1.scr" "$O/v2.scr"
for f in h v1; do "out/cross$X" "$O/$f.scr" | grep "^crossings 0"; done
"$PY" - "$O" <<'P'
import sys, numpy as np
from scipy.spatial import cKDTree
O = sys.argv[1]; a, h, v = (open(f"{O}/{f}.scr", "rb").read() for f in ("s", "h", "v1")); nu, nv = np.frombuffer(a, "<i8", 2, 16); n = int(nu * nv); F = lambda b, k, m=1: np.frombuffer(b, "<f4", m * n, 256 + 4 * n * k); S = np.frombuffer(h, "<f8", 1, 40)[0] / np.frombuffer(a, "<f8", 1, 40)[0]
for k in (0, 1, 2, 3, 5): assert np.allclose(F(h, k), S * F(a, k), rtol=3e-3, atol=2e-3), ("not all lengths alike", k)
for b in (h, v): assert F(b, 4).tobytes() == F(a, 4).tobytes() and b[256 + 24 * n:] == a[256 + 24 * n:], "turns or marks have changed"
def apart(b): P, T = F(b, 0, 3).reshape(n, 3), F(b, 4); q = np.random.default_rng(1).choice(n, 3000, False); d, k = cKDTree(P).query(P[q], 90, distance_upper_bound=.6); k = np.minimum(k, n - 1); d = np.where(np.isfinite(d) & (abs(abs(T[k] - T[q][:, None]) - 1) < .1), d, 9).min(1); return np.percentile(d[d < 9], (10, 50, 90))
x, y = apart(h), apart(v); assert .145 < x[1] < .17 and .145 < y[1] < .175 and y[2] / y[0] > 1.25 * x[2] / x[0], (x, y)
o, m = ([[float(z) for z in l.split()[1].split(",")] for l in open(f"{O}/{f}.txt")] for f in ("l", "lh")); g = np.array([32, 64, 64]) * .0048; assert abs((np.array(m) + g) - S * (np.array(o) + g)).max() < 2e-2, "the box did not go along"
print("heights: turns %.0f um, with SD %.0f to %.0f: ok" % (x[1] * 1e3, y[0] * 1e3, y[2] * 1e3))
P
echo "fray: ok"
