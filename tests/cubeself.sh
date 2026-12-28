#!/bin/sh
# tests/cubeself.sh: the self-taught start of the cube net (cube train --self), on the CPU (2 minutes). Needs NWC, MCCDIR, a Python with numpy (PYTHON)
set -e
cd "$(dirname "$0")/.."; P=${PYTHON:-python}; T=out/cubeself; rm -rf out/cubeself; mkdir -p $T
: "${NWC:?a built nwc}" "${MCCDIR:?the folder of mcc}"
export MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_THREADS="${NWC_THREADS:-6}" NWC_CACHE="${NWC_CACHE:-$PWD/out/cache}"
[ -n "${NOBUILD:-}" ] || sh build.sh cube
fail() { echo "FAIL: $*"; exit 1; }
"$P" tests/cubebox.py $T/a 128 128 128 14 -100 60 1 2; "$P" tests/cubebox.py $T/b 128 128 128 14 60 -70 2 2; printf '%s\n' $T/a $T/b > $T/l
# 1. the two windows: the teacher's is the drawn one moved by whole cells; a student's cell and the teacher's it is told to be are the same ground; what is hidden and what counts
out/cube dump $T/l $T/d 8 --side 96 --self 64 > /dev/null
"$P" - $T/d <<'P'
import sys, numpy as np
S, N, D = 96, 64, 8; moved = set(); c = []; h = []
for i in range(8):
    g = lambda k, t, s: np.fromfile(f"{sys.argv[1]}/w{i:02d}.{k}", t).reshape(s)
    u, t, v = g("ct.u8", "u1", (S,) * 3), g("tu.u8", "u1", (N,) * 3), g("su.u8", "u1", (N,) * 3); hid, ti, wh, wv = (g(k, d, D ** 3) for k, d in (("hid.u8", "u1"), ("ti.i32", "i4"), ("wh.f32", "f4"), ("wv.f32", "f4")))
    at = [o for o in np.ndindex(5, 5, 5) if (u[8 * o[0]:8 * o[0] + N, 8 * o[1]:8 * o[1] + N, 8 * o[2]:8 * o[2] + N] == t).all()]; assert len(at) == 1, "the teacher's window is not one of the drawn one's"
    cells = lambda a: a.reshape(D, 8, D, 8, D, 8).transpose(0, 2, 4, 1, 3, 5).reshape(D ** 3, 512).astype(float)
    use = (wh + wv) > 0; assert not (wh * wv).any() and (wh[use] == hid[use]).all() and (cells(v)[use] > 0).mean() > .4
    a, b = cells(v)[use], cells(t)[ti[use]]; r = [np.corrcoef(x, y)[0, 1] for x, y in zip(a, b) if x.std() > 5 and y.std() > 5]; far = [np.corrcoef(x, y)[0, 1] for x, y in zip(a, np.random.default_rng(i).permutation(b)) if x.std() > 5 and y.std() > 5]
    d = np.array(np.unravel_index(ti[use], (D,) * 3)) - np.array(np.unravel_index(np.nonzero(use)[0], (D,) * 3)); assert (d == d[:, :1]).all(); moved.add(tuple(d[:, 0])); c.append((np.median(r), np.median(far))); h.append(hid.mean())
c = np.array(c); print(f"same ground: a cell and its fellow agree at {c[:, 0].min():.2f} or better, another one {abs(c[:, 1]).max():.2f}; {len(moved)} different shifts in 8 windows; hidden {min(h):.2f} to {max(h):.2f}")
assert c[:, 0].min() > .6 and abs(c[:, 1]).max() < .5 and len(moved) > 4 and .65 <= min(h) and max(h) < .8
P
# 2. it learns: of a hidden cell the student knows more than how often each kind comes (that much is `known` over 0, in nats: the log of the kinds in use less the loss there), and the kinds do not run together.
#    (Not the loss less the teacher's entropy: the teacher sharpens as it goes, so that grows in a sound run)
Q="--side 64 --self 48 --w 8 --att 2 --bridge 1 --kinds 64 --batch 1 --lr 1e-3 --warmup 20 --ema .98 --workers 4 --save 100 --keep 1"
out/cube train $T/l $T/n --steps 250 $Q > $T/n.log 2>&1 || { tail -3 $T/n.log; fail train; }
awk '/^step/ { for (i = 1; i < NF; i++) { if ($i == "known") h[++n] = $(i + 1); if ($i == "window") v = $(i + 1); if ($i == "use") k = $(i + 1); if ($i == "spread") s = $(i + 1) } } END { printf "known of a hidden cell: %.3f nats at step 50, %.3f at the end, %.3f of it beyond its own window'"'"'s mix; %s of 64 kinds in use, spread %s\n", h[1], h[n], v, k, s; exit !(h[n] > .25 && h[n] > h[1] + .2 && v > .15 && k > 16 && s > .1) }' $T/n.log || { grep ^step $T/n.log; fail "it does not learn, or runs together"; }
ls $T/n | tr "\n" " "; [ -s $T/n/net-000100.nwc ] && [ -s $T/n/net-000200.nwc ] || fail "--keep"; echo
# 3. a net that learns the turns begins on it: the taught part is taken, the rest its own start; a file with nothing of its own is refused
M="--steps 2 --side 64 --att 2 --bridge 1 --val-n 0 --lr 1e-9"
out/cube train $T/l $T/m $M --w 8 --from $T/n/net.nwc > $T/m.log 2>&1 || { tail -3 $T/m.log; fail from; }
out/cube train $T/l $T/m2 $M --w 8 --from $T/m/net.nwc > $T/m2.log 2>&1 || { tail -3 $T/m2.log; fail "from a whole net"; }
grep -h 'arrays are taken' $T/m.log $T/m2.log; awk '/arrays are taken/ { a[++k] = $2; n[k] = $6 } END { exit !(k == 2 && a[1] < a[2] && a[1] > n[1] / 2 && a[2] == n[2]) }' $T/m.log $T/m2.log || fail "not the arrays it should have taken"
# 4. nothing hidden reaches the student, with and without the 2.4 um view; the two crops' fine views lie where the crops do, the hidden cells too; and a net learns with them, and one that learns turns takes the way down from 2.4 um as well
F=$T/fine; mkdir -p $F/ok; "$P" - $T/a $F/v.u8 <<'P'
import sys, numpy as np
c = np.fromfile(sys.argv[1] + "/ct.u8", "u1").reshape(128, 128, 128); v = np.zeros((544, 560, 520), "u1"); v[8:520, 20:532, 4:516] = c.repeat(4, 0).repeat(4, 1).repeat(4, 2); v.tofile(sys.argv[2])
P
out/boxpack fine $F/v.u8 544 560 520 8 20 4 $F/ok/a.fine > /dev/null
echo $T/a > $T/l1; out/cube leak $T/l --side 64 --self 48 --w 8 --att 2 2>&1 | grep ground || fail "the student sees what is hidden"
out/cube leak $T/l1 --side 64 --self 48 --w 8 --att 2 --fine $F/ok --perm 2 2>&1 | grep ground || fail "the student sees what is hidden, at 2.4 um"
out/cube dump $T/l1 $F/d 6 --side 64 --self 48 --fine $F/ok --perm 2 > /dev/null
"$P" - $F/d <<'P'
import sys, numpy as np
N = 48; w = []
for i in range(6):
    g = lambda k, n: np.fromfile(f"{sys.argv[1]}/w{i:02d}.{k}", "u1").reshape(n, n, n).astype(float)
    for u, v in (("tu.u8", "tv.u8"), ("su.u8", "sv.u8")):
        a = g(u, N); b = g(v, 4 * N).reshape(N, 4, N, 4, N, 4).mean((1, 3, 5)); k = 3; c = a[k:-k, k:-k, k:-k].ravel()
        r = {(x, y, z): np.corrcoef(c, b[k + x:N - k + x, k + y:N - k + y, k + z:N - k + z].ravel())[0, 1] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)}; w.append((r[0, 0, 0], max(r, key=r.get)))
print("fine views of both crops: r", " ".join(f"{a:.2f}" for a, _ in w)); assert all(a > .8 and b == (0, 0, 0) for a, b in w), w
P
out/cube train $T/l $T/f --steps 3 $Q --fine $F/ok --perm 2 > $T/f.log 2>&1 || { tail -3 $T/f.log; fail "--self with --fine"; }
out/cube train $T/l $T/g $M --w 8 --fine $F/ok --perm 2 --from $T/f/net.nwc > $T/g.log 2>&1 || { tail -3 $T/g.log; fail "from a net with a fine view"; }
grep -h 'arrays are taken' $T/g.log; awk '/arrays are taken/ { left[++k] = $6 - $2; n[k] = $6 } END { exit !(k == 2 && n[2] > n[1] && left[1] == left[2]) }' $T/m.log $T/g.log || fail "the way down from 2.4 um is not taken"
echo "tests/cubeself.sh: ok"
