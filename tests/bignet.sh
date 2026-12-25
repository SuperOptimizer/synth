#!/bin/sh
# tests/bignet.sh: the large-window net against known answers, on the CPU (about 5 minutes). Needs NWC, MCCDIR, a Python with numpy (PYTHON)
set -e
cd "$(dirname "$0")/.."; P=${PYTHON:-python}; T=out/bigtest; rm -rf out/bigtest; mkdir -p $T
: "${NWC:?a built nwc}" "${MCCDIR:?the folder of mcc}"
export MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_THREADS="${NWC_THREADS:-6}" NWC_CACHE="${NWC_CACHE:-$PWD/out/cache}"
[ -n "${NOBUILD:-}" ] || sh build.sh bignet
fail() { echo "FAIL: $*"; exit 1; }
box() { "$P" tests/cubebox.py $T/$1 $2 $2 $2 14 $3 $4 $5 2; }
box a 136 -100 60 1; box b 136 60 -70 2; box v 136 70 220 3; printf '%s\n' $T/a $T/b > $T/l; echo $T/v > $T/vl
# 1. a box that is not ours is refused here too
cp -r $T/a $T/no; grep -v scroll $T/a/box.txt > $T/no/box.txt; echo $T/no > $T/nl
if out/bignet dump $T/nl $T/d 1 --side 64 > $T/no.log 2>&1; then fail "took a box without a scroll line"; fi; grep -q "not a synthetic box" $T/no.log || fail "refused for another reason"
# 2. windows as training sees them: the truth stays true, also where nothing can be read; the same again for the same seed
out/bignet dump $T/l $T/d1 8 --side 96 --hot .5 | tee $T/d1.log; out/bignet dump $T/l $T/d2 8 --side 96 --hot .5 > /dev/null; diff -r $T/d1 $T/d2 || fail "not the same windows again"
"$P" - $T/d1 << 'EOF'
import sys, numpy as np
D = sys.argv[1]; H = 48; w = 0; b = 0; C = [[], []]; kinds = set()
for i in range(8):
    g = lambda k, t, s: np.fromfile(f"{D}/w{i:02d}.{k}", t).reshape(s); t = g("t.f32", "f4", (H,) * 3); n = g("n.i8", "i1", (H,) * 3 + (3,)) / 127.; p = g("pap.u8", "u1", (H,) * 3) > 0; h = g("hot.u8", "u1", (H,) * 3)
    c = g("ct.u8", "u1", (2 * H,) * 3).reshape(H, 2, H, 2, H, 2).mean((1, 3, 5)); L = g("lab.u8", "u1", (11,) + (H,) * 3); G = np.stack(np.gradient(t), -1); k = p.copy(); kinds |= set(np.unique(h))
    for a in range(3): k &= np.roll(p, 1, a) & np.roll(p, -1, a)
    k[[0, -1]] = 0; k[:, [0, -1]] = 0; k[:, :, [0, -1]] = 0; r = (G * n).sum(-1)[k] / np.linalg.norm(G, axis=-1)[k]; w = max(w, 1 - np.percentile(r, 1)); b = max(b, abs(G[k]).max())
    q = (L[5:].astype(float) - 1) / 127 - 1; m = np.stack([n[..., 0] ** 2, n[..., 1] ** 2, n[..., 2] ** 2, n[..., 0] * n[..., 1], n[..., 0] * n[..., 2], n[..., 1] * n[..., 2]]); assert abs(q - m)[:, p].max() < .03, "Q is not n n'"
    s = c > 0; C[0].append(c[p & (h == 0) & s].mean() - c[~p & (h == 0) & s].mean())
    for v in (1, 2, 3):
        if ((h == v) & p).sum() > 300 and ((h == v) & ~p).sum() > 300: C[1].append(c[p & (h == v) & s].mean() - c[~p & (h == v) & s].mean())
    assert (L[0][c == 0] == 0).all(), "an empty place counts"
print(f"windows: the turn grows along the normal to within {np.degrees(np.arccos(1 - w)):.1f} degrees, at most {b:.2f} a cell; papyrus over gaps: {np.min(C[0]):.0f} greys, in unreadable places {np.max(np.abs(C[1])):.0f} at most ({len(C[1])} of them)")
assert w < .02 and b < .3 and min(C[0]) > 50 and len(C[1]) > 3 and max(map(abs, C[1])) < 25 and kinds == {0, 1, 2, 3}
EOF
# 2b. a window that serves several steps: each use another turn of the same one, its turns and normals turned along
out/bignet dump $T/l $T/d3 2 --side 96 --serve 9 > /dev/null
"$P" - $T/d3 << 'EOF'
import sys, itertools, numpy as np
D = sys.argv[1]; H = 48; E = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
def rd(i, c):
    c = str(c) if c else ""; return np.fromfile(f"{D}/w{i:02d}.ct{c}.u8", "u1").reshape((2 * H,) * 3), np.fromfile(f"{D}/w{i:02d}.t{c}.f32", "f4").reshape((H,) * 3), np.fromfile(f"{D}/w{i:02d}.lab{c}.u8", "u1").reshape((11,) + (H,) * 3)
for i in range(2):
    u, t, L = rd(i, 0); seen = set()
    for c in range(1, 9):
        U, T, M = rd(i, c); hit = []
        for p in itertools.permutations(range(3)):
            for f in itertools.product((0, 1), repeat=3):
                turn = lambda x: np.flip(x.transpose(p), [a for a in range(3) if f[a]])
                if (turn(u) == U).all():
                    hit.append((p, f)); assert (turn(t) == T).all() and all((turn(L[k]) == M[k]).all() for k in range(5)), "the labels are not turned as the scan is"
                    for k, (a, b) in enumerate(E):
                        q = turn(L[5 + E.index(tuple(sorted((p[a], p[b]))))]).astype(int); assert ((256 - q if f[a] != f[b] else q) == M[5 + k]).all(), "Q is not turned as the scan is"
        assert len(hit) == 1, "not a turn of the window"; seen.add(hit[0])
    assert len(seen) == 8 and ((0, 1, 2), (0, 0, 0)) not in seen, "a turn twice"
print("windows that serve again: 16 uses, each another turn, scan, turns and normals alike")
EOF
# 3. from random weights: learns wound sheets, and one it has not seen; both kinds of bottom
N="--w 8,16,24,32 --enc 0,1,1,1 --dec 0,1,1 --lr 2e-3 --warmup 20 --workers 2"
for k in "att --side 96 --att 2 --attw 48" "rb --side 64 --att 0 --rb 2 --serve 4"; do
  n=${k%% *}
  # shellcheck disable=SC2086
  out/bignet train $T/l $T/$n $N ${k#* } --steps 600 --val $T/vl --val-n 2 --val-every 600 > $T/$n.log 2>&1 || { tail -5 $T/$n.log; fail "train $n"; }
  grep "^val 600 net " $T/$n.log; awk '/^val 600 net / { for (i = 1; i <= NF; i++) if ($i == "right") { ok = $(i + 1) > .95; exit } } END { exit !ok }' $T/$n.log || fail "$n: the next sheet is not found"
done
# shellcheck disable=SC2086
out/bignet train $T/l $T/att $N --side 96 --att 2 --attw 48 --steps 602 > $T/on.log 2>&1; grep -q "from step 600 of 602" $T/on.log || fail "does not go on from last.nwc"
# shellcheck disable=SC2086
out/bignet train $T/l $T/rb $N --side 64 --att 0 --rb 2 --serve 4 --steps 650 > $T/on2.log 2>&1; grep -q "^step 650" $T/on2.log || fail "does not go on in the middle of a block of served windows"
# 4. tiles as cube tiles writes them, from windows that hold several, one that reaches past the box, and turned about
out/bignet tiles $T/att/net.nwc $T/v/ct.u8 136 136 136 $T/vt --tile 64 --overlap 16 --margin 16 | tee $T/tiles.log
[ "$(wc -c < $T/vt/t0000000.bin)" = 131072 ] || fail "a tile's size"; [ "$(ls $T/vt/*.bin | wc -l)" = 27 ] || fail "not all tiles"; "$P" tools/score.py tiles $T/v net=$T/vt | tee $T/score.txt
awk '/^0.12 mm/ { for (i = 1; i <= NF; i++) if ($i == "net") ok = substr($(i + 1), 1, 6) > .9 } END { exit !ok }' $T/score.txt || fail "the tiles are not the net's answer"
cp -r $T/v $T/s; head -c $((80 * 136 * 136)) $T/v/ct.u8 > $T/s/ct.u8; for f in "T.f32 4" "ph.f32 4" "n.i8 3" "m.u8 1" "see.u8 1"; do head -c $((40 * 68 * 68 * ${f#* })) $T/v/${f% *} > $T/s/${f% *}; done; sed -i 's/^n .*/n 80 136 136/' $T/s/box.txt
out/bignet tiles $T/att/net.nwc $T/s/ct.u8 80 136 136 $T/vw --tile 64 --overlap 16 --margin 16 --tta 0,13 > $T/tiles2.log; grep "^bignet tiles: 36 tiles" $T/tiles2.log || fail "a window past the box"
"$P" tools/score.py tiles $T/s net=$T/vw turned=$T/vw/t13 | tee $T/score2.txt; awk '/^0.12 mm/ { for (i = 1; i <= NF; i++) if ($i == "net" || $i == "turned") n += substr($(i + 1), 1, 6) > .85 } END { exit n != 2 }' $T/score2.txt || fail "past the box, or turned about"
# 5. the tests of the window run and count: distance knows a plain spiral
out/bignet window $T/att/net.nwc $T/vl $T/w.tsv --sides 96,128 --n 1 --rad 24 > $T/w.log 2>&1 || { tail -3 $T/w.log; fail window; }
out/bignet far $T/att/net.nwc $T/l $T/f.tsv --side 128 --n 1 --rad 24 > $T/f.log 2>&1 || { tail -3 $T/f.log; fail far; }
awk -F'\t' 'NR > 1 && $4 ~ /^distance/ { n++; bad += $11 } NR > 1 && $4 == "net" { m++; p += $5 } END { print n " places, " m " answers"; exit !(n == 8 && m == 8 && p > 1000 && bad == 0) }' $T/w.tsv || fail "the window's table"
out/bignet window $T/att/net.nwc $T/vl $T/e.tsv --sides 64,96 --outer 128 --empty 1 --n 1 --rad 24 > $T/e.log 2>&1 || { tail -3 $T/e.log; fail "window --empty"; }
"$P" tools/bigscore.py att=$T/w.tsv att=$T/e.tsv | tee $T/bs.txt; [ "$(grep -c '^att emptied 64' $T/bs.txt)" = 4 ] || fail bigscore.py
out/bignet hard $T/vl --side 128 | tee $T/hard.txt; awk -F'\t' '{ split($4, c, ","); ok = $1 < .01 && $2 > 1000; for (i = 1; i < 4; i++) ok = ok && c[i] == c[i] + 0 } END { exit !(NR == 1 && ok) }' $T/hard.txt || fail "a plain spiral is no hard place"
echo "tests/bignet.sh: ok"
