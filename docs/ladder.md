# The ladder: five real boxes

Every unrolling net is judged on the same five boxes of real CT, easy to hard. They were chosen from pictures of the CT (24 December 2026), without looking at a net's result on them. Boxes and rule were not fixed before every training: small trial nets had been trained by then, and one had been scored on `r1-0139` before the rule was written down. The rule below was mended once more on 25 December (point 3). **From here on it is frozen: nothing in it changes once the first canary has started.**
They judge only: no net learns from them, neither the unroller nor the painter (`paint train` refuses their scrolls), and no style is fitted to rungs 2 to 5. Two slips, both mended: the renderer's first default greys had been set by eye on PHerc0841 (the defaults are now the middles of other scrolls' fitted styles), and the shape table of docs/style-measured.md takes in ladder scrolls (without them the figures the crush is tuned to are the same within a tenth). PHerc0332 is not among them; it is the last test. Nothing comes from the thirteen Grand Prize scrolls.

| rung | scroll | voxel um | what makes it hard | proof |
|---|---|---|---|---|
| `r1-0139` | PHerc0139 | 9.362 | little: loose upright sheets | fibres; windings 24 - 59 followed by people |
| `r2-1667` | PHerc1667 | 9.596 (its 2.4 um scan averaged) | wide gaps between clusters of touching sheets | fibres; windings 11, 12, 28 - 41 followed by people |
| `r3-0009B` | PHerc0009B | 8.640 | a slab of tightly pressed sheets | fibres |
| `r4-0814` | PHerc0814 | 9.362 | folded and crushed | fibres |
| `r5-0841` | PHerc0841 | 9.366 | the sheets lie flat, the roll pressed to a band | fibres |

Places and scan names: `data/ladder.tsv`. Each box is 384 x 768 x 768 voxels, 3.6 x 7.2 x 7.2 mm.

**Kept out of all fitting:** PHerc0841, PHerc0814, PHerc0009B, PHerc1667. PHerc0139 has a style fitted, and is never painted from. Which scan may be used for what: `data/real.tsv`; the painter's boxes: `data/painter.tsv`.

## What is known of them

- **Traced fibres.** Two points of one papyrus fibre lie on one sheet, whatever lies between. The traces are Qual's AFV V2 as run and published by SharpMeow (huggingface.co, `SCROLL-afv-fibers`, CC BY-NC 4.0). They are
  a network's work, not a person's: some jump from sheet to sheet, so no net can reach 0, and differences between nets count for more than the figures themselves. That network did not see ours, nor ours it.
  - *How far they can be trusted (26 December 2026):* a second fibre beside the first parts from it by over half a spacing in about a fifth of the ways of 120 voxels. By both traces at once WSM v3 is wrong in about 2 % of them, by one in 10 to 15 (docs/runs-december.md, "The judge errs far more than v3 does"). So a good net cannot get much under v3's figure here, whatever it does; differences between nets on the same ways stay good.
- **Windings.** The published segments of PHerc0139 and PHerc1667 (Vesuvius Challenge open data), traced and mended by people, give two points on *different* sheets their true number of turns apart. That is the only
  proof against a phase that is right on each sheet and wrong between them. Three segments of PHerc1667 (w013, w018, w023) go round several times under one number and are left out.

Neither is in this repo. `tools/ladder.py prep` fetches them; `tools/realbox.py ladder` fetches the CT through `tools/vcbox.py`, which refuses every reserved scan.

## The rule

A net gives each tile of 192 voxels (overlap 38, from the box's corner, the same tiles for all) its phase, a turn from one sheet to the next (max's `wsm tiles` files; `cube tiles` writes the same). Inside each tile:

1. **One sheet.** Two points of one fibre, 60 and 120 voxels apart along it. *Wrong* when their phases differ by more than half a turn. Fibres round the scroll (H) and along it (V) are counted apart.
2. **Two sheets** (rungs 1 and 2). Points on two windings 1 to 6 turns apart and 20 to 110 voxels from each other. *Wrong* when the phase's difference is not within half a turn of the true one; one sign a tile, the better one, since a phase has no outside.
3. **Turns kept.** The phase's own turns over the true ones (rungs 1, 2), or, on rungs 3 to 5, the net advance over a way of 64 voxels along the CT's own normal, over 64 / the usual spacing (`spacing` of `data/ladder.tsv`). A phase that runs up and down again keeps none; its mere step, which was used at first, called it nearly whole. A phase pressed flat is right on every fibre: **a net below .8 of WSM v3's figure on a rung has lost that rung,** whatever its share of wrong pairs.

**The second reading, always beside the first** (added 26 December 2026, after the reduced test of docs/runs-december.md showed that a flat phase passes for a good one, and before the next net was scored; the rule above and its verdict stay as they are). Point 3 catches a phase pressed very flat, but one that keeps .8 of the turns still gains on one sheet by being flat. So `ladder.py score` prints for every net, WSM v3 too: the turns it counts from one traced fibre to the next that runs the same way (truly 1; `tools/turns.py`), and under each one-sheet line the same line **with equal turns**, every net's phase stretched until that count is 1. No one-sheet figure is given without the count beside it. After each verdict stands the same verdict with equal turns. It decides nothing; a rung won by the rule and not with equal turns is reported as that. (The stretch's own error, .02 to .08 of a turn, is not in the errors printed.)

**Errors** come from drawing blocks of 2 x 2 neighbouring tiles anew, 1000 times, 27 blocks a box; tiles overlap and a sheet runs through many, so single pairs would make them far too small. A difference between two nets is resampled as a pair.
One net beats another on a rung when the difference is more than twice its own error in the 120-voxel lines of H and V, and it is not worse by that much in any other line. The ladder is won with more rungs won than lost, and none lost by more than a quarter of v3's figure. `ladder.py score` prints the verdict by this rule; `ladder.py verdict out.json` prints it again.

**Yardsticks,** always beside the net: WSM v3 (it learned from real scrolls, whose labels may include some of these: a yardstick, no even match); the same net trained as long on the old generator's scrolls; and *distance*: the way along the CT's own normal over the box's usual spacing, which any useful phase must beat.

**After the whole box is made one** (max's `uw`): faults a centimetre, max's `tools/bench/faults.py`: how far a sheet can be followed before its surface has a gap, jumps to another number or ends in a dislocation. Errors by the same blocks. It judges the unroller's rounding along
with the net, so it comes second, for nets that did not lose the rule above.

    sh build.sh ctbox
    python tools/realbox.py ladder DIR            # 1.1 GB
    python tools/ladder.py prep DIR
    python tools/ladder.py score DIR v3=TILES/v3 new=TILES/new old=TILES/old --json out.json
    sh tools/canary.sh OUT LIST                   # all of it, training included

**Other uses of the ladder's boxes** (none fits anything to them): measured beside drawn boxes to see where those differ (docs/render.md, docs/nets.md); 26 December 2026: reduced to where papyrus and air are and read by the nets that have been scored, to tell the look from the shape (docs/runs-december.md, "reduced"); the same day: twenty places where our nets leave a sheet and WSM v3 does not, looked at to see what kind of place it is (docs/runs-december.md, "steps"). No dial, no net and no choice of a recipe's numbers comes from that; it only says which of two kinds of work goes first.

**A use to come: gate R of the full 2.4 um run** (written down on 26 December 2026, before any net of that run exists; docs/bignet.md, "The full run"). Once, after the 512^3 stage and before the 1024^3 one, that stage's one net is run on `r3`, `r4` and `r5`, for scoring only.

- **What counts:** the share of wrong ways of 120 voxels along traced fibres (one sheet), each net brought to equal turns first, mean of the three boxes; the same ways and cubes as in docs/runs-december.md, "The view", where WSM v3 has 15.3 +- .6 % with as wide a view (1.23 mm) and our 9.6 um nets 35 to 38.
- **How it is measured:** `tools/hold.py prep`, `run`, `read`: 120 cubes a box of 128 voxels of the scan, 10,413 ways, a window of the net about the middle of each. WSM v3 scored again with it gives 15.4 +- .7 % (8, 15, 24 on the three boxes; 14 13 14 14 14 by fifths), as before.
- **What follows:** 25 % or less: the 1024^3 stage runs. Over 30 %: the run stops there. Between: it is decided by hand, and the reason is written here.
- **Shown beside it, deciding nothing:** the same by fifths of how grey the fainter seam stays (open to solid), the turns counted, WSM v3 and distance.
- It picks no dial, no arm and no step of the net, and it is no try at the ladder: the rule above and its verdict stay as they are, and the finished net is judged by them. But a run that was let go on because of these boxes proves less on them; the sealed box is there for that. The day it is used is added here.

## Where WSM v3 stands (24 December 2026)

Share of pairs wrong, in %, 75 tiles a rung; `distance` in brackets.

| rung | round, 60 | round, 120 | along, 60 | along, 120 | two sheets | turns kept |
|---|---|---|---|---|---|---|
| `r1-0139` | 1.2 +- .1 (28) | 2.1 +- .3 (60) | 5.2 +- .3 (30) | 7.4 +- .5 (66) | 28.7 +- 3.4 (62) | .95 |
| `r2-1667` | 1.6 +- .2 (23) | 3.0 +- .4 (60) | 6.9 +- .7 (51) | 8.9 +- .9 (79) | 38.2 +- 5.0 (60) | 1.04 |
| `r3-0009B` | 4.5 +- .4 (49) | 7.1 +- .8 (77) | 5.2 +- .4 (47) | 7.0 +- .5 (75) | | 1.14 |
| `r4-0814` | 10.9 +- .8 (42) | 16.1 +- 1.3 (74) | 10.4 +- .6 (41) | 18.1 +- 1.4 (74) | | .85 |
| `r5-0841` | 9.6 +- .8 (57) | 15.7 +- 1.4 (80) | 12.7 +- 1.7 (59) | 16.8 +- 2.4 (80) | | .68 |

The two pressed rolls are the two hard ones, as meant. Even on loose sheets v3 miscounts the turns between two sheets in a quarter of the pairs or more: that is where most is to be won.
Not run yet: the old generator's net (`tools/canary.sh` trains it) and the faults a centimetre, which need the box unrolled as a whole.

## Three rungs in the new reconstruction (27 December 2026)

PHerc0139, PHerc0009B and PHerc0814 have a newer reconstruction of the same scan (vctomo). `r1`, `r3` and `r4` were cut from it at the same places, moved by whole voxels only (nothing resampled; what is left over bends by at most half a voxel), and read by three nets beside the old boxes: the copy of quality 8 the ladder was frozen on, and the old scan as it is.

One sheet at 120 voxels, equal turns, the mean of round and along, % wrong:

| | quality 8 | old scan as it is | new |
|---|---|---|---|
| WSM v3 on `r1`, `r3`, `r4` | 3.9, 5.7, 16.7 | 3.9, 5.8, 16.0 | 4.1, 5.9, 15.6 |
| `blurm-1` | 7.7, 19.8, 34.9 | 7.7, 20.3, 35.2 | 7.4, 19.8, 33.7 |
| `fibre-1` | 9.8, 18.1, 36.0 | 9.7, 18.6, 36.1 | 9.4, 17.7, 35.8 |

- **Quality 8 explains nothing** of what our nets lose on real boxes: without it they are .1 to .5 points worse, not better.
- **The new reconstruction changes nothing either:** at most 1.3 points for any net on any rung, v3 even with itself by the rule on all three, the order of the nets the same. Single measures move by up to two points (paired errors .3 to .7), up as often as down.
- **From here on the ladder is read on the new boxes** for these three rungs; `r2` and `r5` stay as they are (their scans have no new reconstruction). `data/ladder.tsv` names the places in both. Scores from before stand on the old boxes; whoever compares across takes a difference under 2 points for none.

## What was learnt from the boxes on 25 December 2026

`r3-0009B`, `r4-0814` and `r5-0841` were looked at closely after the first two arms had been scored, to find out why the frayed arm loses them. The boxes stay the judge and the rule stays as it is, but **from here on what is built is built knowing this**, so a win on them proves less than it would have; the sealed box below is there for that.

- **What was seen:** the net trained on frayed boxes counts each of a pressed sheet's two fibre layers as a sheet. Turns counted from one traced fibre to the next that runs the same way, truly 1 (`tools/turns.py`): `r3` 1.69 +- .08, `r4` 1.58 +- .09, `r5` 1.91 +- .13; `r1` .97, `r2` .91; WSM v3 .88 to 1.11. On unseen drawn boxes the same net gets 97.7 % of next sheets right where sheets touch on both sides: it learnt what it was shown.
- **The old generator's net does it too** (`old-1`, scored afterwards; `simple-1` in brackets): `r3` 1.55 +- .04 (1.15), `r4` 1.80 +- .11 (1.41), `r5` 1.42 +- .13 (1.16), `r1` 1.31, `r2` 1.00. Every drawing so far overcounts in pressed boxes, `simple` the least, so this is not a fault of the frayed drawing alone, and the arm `pressed` (docs/runs-december.md) is the test that matters.
- **It is not the seed:** `frayed-2`, the same arm from another seed, is even with `frayed-1` on all five boxes by the rule, and overcounts alike: `r3` 1.87 +- .07 (`frayed-1` 1.69), `r4` 1.56 +- .13 (1.58), `r5` 2.00 +- .11 (1.91), `r1` 1.00, `r2` .82. The differences seen between drawings on `r1`, `r2` and `r5` are larger than that. So far this is known for the frayed arm only; the others have one seed.
- **A part of these nets is dead:** in `simple-1`, `frayed-1` and `frayed-2` nothing the net finds in cells of 8 and 16 voxels reaches its fine half, but for one number a cell (docs/nets.md, "The dead way up"). `old-1` does not have this fault, and overcounts all the same.
- **What differs:** how dark the line inside a sheet is against the line to the next touching sheet, in shares of papyrus less air: drawn boxes .22 / .72, `r1` .34 / .72, `r4` .41 / .46, `r3` .43 / .33. That this is the cause is a guess that the next arm tests.
- **The fibres' direction is there to be read, and is not used** (26 December, `tools/fibreway.py`): across the pile the layers run round, along, round, along, and one turn is one pair, however dark the lines are. At the traced fibres the direction reads right in 91, 90, 81, 92 and 75 % of places (`r1` to `r5`; chance 50; the traces sit where fibres can be seen, so elsewhere it may be worse). In 17 real boxes of 2.4 um, 5 of them of `r1`'s scroll and none of `r3`'s or `r5`'s, 98 % of the clear layers keep their direction when averaged to 9.6 um: **that voxel does not hide it.** Drawn boxes have it about as strongly. But with both layers of 48 unseen pressed boxes drawn the same way, the labels unchanged, `simple-1` still gets 93.6 % of next sheets right (94.2 as drawn), `frayed-1` 88.7 (88.4), `pressed-1` 96.6 (96.8).
- **The scroll's axes are no help on the pressed rolls:** the fibres lie 29 and 32 degrees off round and along on `r4`, 26 and 54 on `r5` (4 to 7 on the others), and the sheets of `r5` lean 62 degrees in the middle. The two layers stay 83 to 85 degrees to each other on all five.
- **Rule:** no dial is set by these figures. The drawing's targets come from scrolls that are not on the ladder.

## The sealed box

**`s1-0500P2`: PHerc0500P2, scan 20250820143440 (9.362 um), level 0, z 5248, y 1664, x 1536, 384 x 768 x 768.** Nobody looks at its CT and no net runs on it before the work on the drawing is over; then every net on the ladder is run on it once.

- **How it was picked** (no CT was read): eleven of the thirteen wraps the Vesuvius Challenge has published for this scroll one after another (`0500P2-wrap01` to `wrap13`) run through it, 12.8 voxels from one to the next in the middle. It is the most tightly wound of the 455 places with seven wraps and more, among those that overlap none of the painter's boxes of that scan (whether one of its 2.2 um boxes reaches into it was not checked).
- **The seal was broken once, by oversight** (27 December 2026, 07:43 to 08:44 UTC; reported by the one who did it). The 2.4 um winding net's list of real training ground lacked this box among what is forbidden. WSM v3 read four cubes of 288 voxels that overlap it (first corners 5234 1698 1621, 5313 1976 1833, 5538 1798 2241, 5454 2015 2094); three of them became training boxes, and the net learned for 650 steps with them in its list. Those weights are deleted, the boxes are out, and the scroll is barred in that program. Nobody has seen a picture, a score or a figure of the box; one picture that was looked at shows a place 2 mm beside it. No net of the ladder and no dial of the drawing was touched by it, so for these the box is as good as before. **For that winding net it counts only if its training began anew without the scroll.** Every report on the box says this.
  - Four more of those boxes lay within 3 mm of it (first corners 5639 1717 1509, 4862 1793 1527, 5350 1927 1155, 4869 1803 1719), and of two places that overlap it the scan alone was fetched, for no net (5228 2064 2057, 5572 2007 1523). All boxes and labels of the scroll were deleted unread at 08:50 UTC.
  - **Greys were measured inside it on the 2.2 um scan** (20250526151718) on the same morning, about 05:15 UTC, by a program that asks how far published surfaces lie from their sheets' middles; no net ran. Of its 94 cubes of 1.23 mm there, laid over the 9.4 um scan by the published transform (coordinates only, the scan was not opened for this), three that were read reach into the box, by 2, 16 and 23 % of their volume (first corners at 2.2 um: 19200 9856 6912, 19200 10112 9600, 21248 9472 9472); two more reach into it but were refused before anything was read, and ten that were read lie within 3 mm. What came of it is one figure for all cubes together, seen by the one who ran it: the surfaces sit well, but too many of them contradict each other, so that source was never learnt from.
  - Since then PHerc0500P2 is barred whole, in every scan, in the one file of forbidden places that `bignet train --real 1` does not start without (docs/bignet.md, `--forbidden`).
- **How it will be judged:** the wraps give both proofs. Two points of one wrap, 60 and 120 voxels apart, are wrong when their phases differ by over half a turn; two points on wraps 1 to 6 apart, 20 to 110 voxels from each other, when the phase's difference is not within half a turn of the true one. Errors by the ladder's blocks. It has no part in the ladder's verdict; it says whether a win there holds on a pressed scroll that was not looked at.
- **Its stain:** the scroll is not unseen by the drawing. Every report calls it **an unseen place of a scroll used for styles**, not an unseen scroll. Three styles are fitted to it, its raw 2.2 um scan was among those the ribbons' dials were set on, and six of its boxes in each of three sets are on the painter's list. From 25 December on it is used for nothing: no dial, no new style, and the painter trains without it. No scroll that is allowed is both traced in numbered wraps and wholly unused.
