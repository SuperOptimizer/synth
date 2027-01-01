# The unrolling nets

They start from random weights and learn on our own boxes alone. No real scan, no answer of another net (WSM v3 is a yardstick, never a teacher).

## The cube net (`src/cube.c`)

A cube of CT in (192^3 voxels at first), out at half resolution:

| | what | trained against |
|---|---|---|
| ph | the sheet phase in turns, one real number that runs on through the box, up to one constant and one sign | its differences 2, 6, 16 and 40 cells apart, itself less its mean; later in the run its cos and sin up to one constant |
| band | on a sheet's middle | exp(-(d / .15)^2), d the true distance from the middle in turns |
| sheet | papyrus or air | the mark |
| Q | the direction, as n n' (no sign) | the normal |
| sure | that its own steps 12 voxels on are right to .3 of a turn | whether they are; where `see` is low the wanted answer is no: "cannot tell" |

- **The net.** 2^3 voxels made channels, then a U-Net of 32, 64, 128 and 256 channels at 1/2, 1/4, 1/8 and 1/16 with six transformer blocks (288 wide, 12^3 cells, places by RoPE) at the bottom, so every cell sees the whole
  box from the first layer down there. (Whether that reaches the answer: "The dead way up", below.) The phase is a sum of three maps, coarse to fine. 12.55 M parameters.
- **The sign.** Which way the phase grows is the net's to choose, but a net that starts from nothing would choose differently in every box and learn nothing. For the first 15 % of the steps the sign in which turns grow along one fixed
  slanting line is made cheaper, the more so the clearer that is; after that the better sign counts, as in max's `wsmtrain`.
- **What counts.** Papyrus fully, times `--touch` where it touches the next sheet, half where crushed, gaps by `--gap`, everything times `see` / 255. Half of the windows are the one of four with the most contact.
- **The winding's start line.** `ph` steps by one there. The loader follows T - ph (an angle, which turns slowly) from cell to cell and takes the step out. Boxes round the winding's axis, where no such numbers exist, are drawn again.
- **Changes in training.** Flips, the six orders of the axes, scale .8 - 1.25, a grey curve, noise, blur, slow light. A window is standardised by its own voxels over 0, in training and in use.
- **Refused:** a box whose `box.txt` has no `scroll` and `seed` line, says `real`, names a PHerc or Paris scroll, or lacks the exact turns.

## Commands

    cube train LIST OUT --val LIST ...        # LIST: box folders, or "scr FILE.scr um options" (render draws boxes while the net trains)
    cube check OUT/net.nwc LIST               # figures on boxes, beside plain distance
    cube judge LIST TILES                     # the same figures of answers already written (wsm tiles, cube tiles), no card
    cube part LIST                            # part.u8 into each box, for `train --part`
    cube field OUT/net.nwc LIST               # how far it sees
    cube mean NEW/net.nwc A/net.nwc B/net.nwc # the plain mean of the weights of several saves
    cube tiles OUT/net.nwc CT NZ NY NX TILES  # max's `wsm tiles` files; then max's uw sync, field, sheets, join, turns
    python tools/score.py tiles BOX a=TILES b=TILES    # tiles against exact turns; also field, nodes, real
    sh tools/canary.sh OUT NEW                # the arms and the ladder
    sh tests/cube.sh                          # CPU, 4 minutes

**Plain distance,** the yardstick beside every figure, is the way between two places along the mean of their two *true* normals, over the box's own best spacing. It fails only where the spacing changes.

## Measured so far (one laptop GPU, 16 GB)

A first run to see that it learns, not a net to use: 12,000 steps of one 192^3 window, on boxes of three scrolls of the OLD generator (16 boxes of one scroll at the start, 40 of three at the end). Judged on 16 windows of **one** scroll it had
not seen, of the same generator; the last checkpoint, not the best.

| share more than half a turn off | 12 voxels | 32 | 64 | 128 | next sheet right |
|---|---|---|---|---|---|
| net | .203 | .469 | .655 | .786 | .477 |
| plain distance | .252 | .530 | .715 | .843 | .325 |

- The gain stopped at about step 7,500 (validation .200 to .229 at 12 voxels since) while the training loss went on falling: too few scrolls.
- **On tiles of two boxes of that scroll,** next sheet at .12 mm: .425 and .539, WSM v3 .438 and .230, distance .186 and **.715**: on the second box distance is still better there. The net knew this generator's look, v3 did not.
- **On the real rung r1-0139** (the net at step 6,000): it loses. Two sheets, wrong: v3 .282, net .633, distance .612; one sheet, round, 60: .012, .334, .288.
- **On boxes of the new generator, not yet crushed:** next sheet right .914; distance 1.000, so such boxes cannot tell a good net from a ruler. Train and judge on crushed ones.
- **How far it sees** (`cube field`, 12 windows of the unseen scroll, all beyond R voxels of the middle replaced by another box): the change of the middle's phase steps over their own size is 1.0 at R = 32, .84 at 64, .72 at 80; blended in
  over 16 voxels .96, .78, .48. The band's: .87, .31, .12. So the phase hangs on the whole window. That is dependence, not proof that the far part helps: a foreign box is also a shock. Whether 256^3 is better is to be tried.

**Reading the ladder's table:** a net that says nothing (a flat phase) looks excellent in the one-sheet rows: after 60 steps ours had .018 wrong there, and .977 wrong between two sheets, with .08 of the turns kept. Read the two-sheet row and
"turns kept" first.

## The dead way up (found on 25 December 2026, after four arms had been trained)

In every net trained for 60,000 steps on this program's scrolls (`simple-1`, `frayed-1`, `frayed-2`) the block that brings the coarse levels' findings back up to 1/8 had stopped learning: 99.7 to 99.9 % of its weights had a gradient under 1e-7
(root of Adam's second moment). With its output set to zero, `simple-1` and `frayed-1` score the same to the last printed digit. So what these nets see over the whole window reached the answer only through the coarse phase, one number a cell of
16 voxels. `old-1` (the old generator's boxes) kept 82 % of that block alive, and gets worse without it.

- **Why:** what the attention adds grows without bound (root mean square 15 to 31, where the way down carries about 1), and `u3` made of it -50 to -75 in every channel. Added to the way down and put through a silu, that is exactly zero, and no
  gradient comes back. The training loss goes on falling, through the fine levels alone.
- **When:** early. On the frayed boxes 7 % of the block's weights were dead at step 1,500, 29 % at 2,000, 80 % at 2,500.
- **The mend, `--bridge 1`:** what comes up from a coarser level is normalised (group norm, 8 groups, no parameters) before it is added. Adam's eps of 1e-15 instead of 1e-8 does not help by itself: 76 % dead at step 2,500.

| 3,000 steps on the frayed boxes, seed 1; 24 windows of unseen ones | block at 1/8 dead at step 2,500 | next sheet right | the same with the way up cut out | over half a turn off at 12 voxels | cut out |
|---|---|---|---|---|---|
| as it was | 80 % | .784 | .784 | .069 | .069 |
| `--eps 1e-15` | 76 % | .742 | .742 | .075 | .075 |
| `--bridge 1` | 0 % | .828 | .745 | .052 | .066 |

With both, `--bridge 1 --eps 1e-15`, to step 4,434: 0 % dead, next sheet right .871, .794 with the way up cut out. This is what the arms `frayedm` and `pressedm` are trained with (docs/runs-december.md). In the attention some 15 % of the weights stay under 1e-7 either way, most of them in the last blocks' feed-forward layers; with the small eps
they still move.

One seed, and a twentieth of a run: it shows that the way up lives and is used, not yet how much a whole run gains. `--bridge` is off unless asked for, so that the arms of 25 December stay comparable.
**Every save now prints a line `dead STEP:`** with the share of weights under 1e-7 by level, and says `IS DEAD` for a level over half dead. Read it in the first 5,000 steps.

## The fibres' direction (`--way`)

`--way .5` adds a head that learns which way the fibres run in the layer at hand, as a line in space (f f', six numbers, no sign), on papyrus only. The truth comes from `uv.f32` and `w.f32`: on a sheet's inner side the fibres run along u, on the outer along v; the one of the two that stays the same along a fibre gives the direction by its slope. It is no answer to "round or along": windows are turned onto all three axes, and in the ladder's pressed rolls the fibres lie far off the scroll's axes. Places within .06 of the sheet's middle, at cracks and steps are not asked. The head is made last, so all other weights start as without it, and nothing but `train` and `check` uses it. `check` and the validation then print how far off the direction is, in degrees (45 for a guess within the sheet).

## The nets lay turns down like a ruler (26 December 2026)

`cube field --blank 1`, 48 unseen pressed boxes: everything beyond R voxels of the window's middle blanked (or taken from another box); the share of next sheets told right in the middle 24 voxels. The net is `pressedm-1`, 60,000 steps, no dead part.

| beyond R | 24 | 32 | 48 | 64 | 80 | nothing replaced |
|---|---|---|---|---|---|---|
| blank | .06 | .01 | .30 | .48 | .82 | .95 |
| another box | .36 | .44 | .52 | .79 | .94 | .95 |

`pressed-1`, `frayed-1` and `simple-1` give the same picture with another box beyond R. So these nets need the whole window to count: from near by alone they do not know how far the next sheet is, and take the rate of turns from what lies around. On real boxes that rate is often wrong: on `r1` `pressedm-1` counts .54 turns between fibres one turn and 11 to 13 voxels apart, 1.09 where they are 24 to 28 apart, WSM v3 .99 to 1.03 from 11 to 17 voxels. A blanked window is foreign to the net: read the size, not the figure.

**WSM v3 beside them** (24 of the same boxes, their middle 192^3 as one window, blank beyond R; the next sheet right in the middle 24 voxels):

| beyond R | 24 | 32 | 48 | 64 | 80 | 96 (nothing) |
|---|---|---|---|---|---|---|
| WSM v3 | .37 | .58 | .52 | .65 | .75 | .77 |
| `pressedm-1` | .03 | .02 | .11 | .31 | .75 | 1.00 |
| `simple-1` | .23 | .30 | .34 | .50 | .85 | .87 |

v3 has three quarters of what it can do from 32 voxels around a place, our nets hardly anything.

**On drawn boxes they are more than a ruler.** `odd`, printed by `check` and the validation: from papyrus straight along the normal to where the turn has changed by one, only where that way is over 1.3 times the window's mean spacing (`wide`) or under 1/1.3 of it (`tight`), the share told to within half a turn. 48 pressed boxes: distance alone .56 (wide .40, tight .94), `frayed-1` .76, `pressed-1` .93, `pressedm-1` .93. So with the whole window before them they follow a changing spacing in boxes of their own kind; on real CT, by the traced fibres of `r1`, they do not.

**How even is the spacing?** `tools/evenness.py`, windows of 192^3, straight lines along the phase's slope. L2 / L1: one spacing over the one before; halves: the middle spacing of one half of a window over the other's; ruler: single turns told to half a turn by the window's own best rate.

| | L2 / L1, 10/50/90 % | halves, 50/90 % | ruler |
|---|---|---|---|
| pressed, by its exact turns (48) | .69 / 1.05 / 1.73 | 1.18 / 1.36 | .82 |
| frayed, by its exact turns (48) | .70 / 1.05 / 1.69 | 1.20 / 1.42 | .83 |
| by WSM v3: pressed (14) | .71 / 1.01 / 1.45 | 1.10 / 1.35 | .91 |
| frayed (24) | .69 / 1.02 / 1.48 | 1.13 / 1.35 | .89 |
| the old generator's (24) | .60 / .98 / 1.60 | 1.22 / 1.55 | .86 |
| real scrolls off the ladder, 8 to 10 um (69) | .55 / .94 / 1.54 | 1.21 / 1.74 | .83 |
| the ladder's `r1`, `r2` | .47 / .94 / 1.87, .41 / .92 / 2.10 | 1.25 / 1.44, 1.25 / 1.71 | .79, .72 |

Ours are more even than real ones, by the only measure both have: a sheet much closer than the one before is rarer, and the two halves of a window differ less. The difference is moderate, and v3's mistakes on real CT would look the same as uneven spacing: the real figures are an upper bound.

The old generator's by its exact turns (48): .52 / .97 / 1.82, halves 1.23 / 1.54.

**`--warp W`** bends each training window by a smooth map of its own when it is loaded: one to one, CT and labels together. Along the sheets' mean normal it is stretched by exp(g), g random with a spread of W, within 1/1.7 and 1.7, in waves of 30 to 200 voxels along the normal and of 150 to 500 along the sheets. No place moves further than the box has room for, which holds up to a half of the windows back; the smallest `--scale` is then .86. Before, the loader only turned and mirrored windows and scaled them as a whole, by .8 to 1.25. 24 windows of `pressed` as training sees them:

| | L2 / L1 by the exact turns | halves | a turn's width where sheets touch, voxels | L2 / L1 by WSM v3 | halves |
|---|---|---|---|---|---|
| without | .72 / 1.04 / 1.61 | 1.15 / 1.24 | 9.0 / 15.3 / 26.6 | .69 / 1.01 / 1.48 | 1.22 / 1.39 |
| `--warp .5` | .64 / 1.04 / 1.76 | 1.17 / 1.28 | 8.5 / 15.3 / 29.4 | .67 / 1.01 / 1.59 | 1.18 / 1.32 |
| real scrolls | | | | .55 / .94 / 1.54 | 1.21 / 1.74 |

That reaches the real spread on the wide side, not on the narrow one, and does little for the halves: a stretch within 1.7 cannot make the single wide gaps and tight packs side by side that real rolls have. More would make papyrus thicker and thinner than real. The rest is the crush's to do.

**`--near P`** shows the net only a part of that share of its training windows: within 20 to 80 voxels of a random point (a cube or a ball); beyond there is nothing or another window's CT, with a hard rim or one of 2 to 16 voxels, and nothing is asked for there. Without it the windows and the losses are the same to the last digit written.

## Grain or sheet (26 December 2026)

*The grain* is the picture's own direction across its layers (the main direction of the grey steps, smoothed with 8 voxels). Where strands and shades run along their sheet, it is the sheet's normal. In real solid papyrus they lead off, and a net that follows them goes from one sheet
into the next. **Our nets follow the grain by about three quarters, and nothing in their training told them otherwise.**

**What the loss on the turns pays for,** worked out on 24 boxes of rolls 203 and 216 for made-up answers and for the nets' own. An even ladder is one rate of turns over the window, along given directions; it takes its rate, its sign and the sheets' directions from the labels, so it is a yardstick and nothing a net can do:

| | loss as drawn | of pairs in one sheet 80 voxels apart, over half a turn wrong | loss, layers askew by 100 um a mm | the same |
|---|---|---|---|---|
| a constant (48 boxes) | 3.46 | | | |
| even ladder along the sheets | .27 | .2 % | .27 | .2 % |
| **even ladder along the grain** | **.30** | .4 % | **.49** | **20 %** |
| `redrawnm-1`, `blurm-1`, `pressedm-1` | .88, .81, 1.10 | 6 % | 1.10, .99, 1.25 | 35 to 37 % |
| `proof-1` (taught with askew layers) | .43 | 1 % | .56 | 21 % |
| WSM v3 | .88 | 4 % | .70 | 10 % |

- Without askew layers grain and sheet are one, and following the grain costs .03. With them it costs .22, two thirds of that in the level and the pairs 80 voxels apart; only 12 % of the weight at 80 voxels lies on pairs in one sheet. The loss of the normals takes the square of the angle: 7 degrees come to about .03 a cell.
- One rate a window earns nine tenths of what there is to earn. Solid ground is not neglected: 29 % of the weight for 28 % of the papyrus.
- The score watched in training could not see it: on the simple rolls plain distance along the true normals gets 96.3 % of the next sheets right. **No net is judged by that score alone any more;** `val` lines carry plain distance beside it, and two figures more:

**"One sheet, 80 voxels on, wrong"** is the share of such pairs the net has over half a turn apart. **"Follows the grain"** sets the net's error on them against what the grain gains on the true normals along the straight way between the two, all pairs of all windows together: 0 the sheet, 1 the
grain, +- over windows. `cube judge` gives both for any net's stored tiles. Checked in `tests/cube.sh` on stripes 8 degrees off their sheets: the true answer 0.00, the picture's own .98; plain distance along the true normals has -.02 +- .02 below.

| layers askew by 100 um a mm, four rolls, 24 boxes each | `redrawnm-1` | `blurm-1` | `fibre-1` | `proof-1` | WSM v3 |
|---|---|---|---|---|---|
| follows the grain: roll 203 | 1.04 | 1.01 | .93 | .64 | .31 |
| 216 | .76 | .70 | .73 | .56 | .23 |
| 222 | .62 | .65 | .68 | .50 | .27 |
| 226 | .69 | .72 | .62 | .27 | .13 |
| **mean, error by rolls** | **.78 +- .09** | **.77 +- .08** | **.74 +- .07** | **.49 +- .08** | **.24 +- .04** |
| one sheet, 80 voxels on, wrong | 27 % | 28 % | 26 % | 18 % | 8 % |

Rolls differ by more than the line's own "+-" says, which knows windows only; the first table here stood on 203 and 216 taken together and gave our nets about 1.0. v3 is lowest and `proof-1` second on every roll; the other three cannot be told apart. So compare two nets on the same rolls, and never a figure from one set of
rolls with one from another. It needs windows where the two part: on the boxes as drawn they hardly do, and the line says so.

**Options against it, all off by default and not yet tried on a training:** `--same K`: pairs in one sheet by the labels (turns under .25 apart) count K times at 32 and 80 voxels. `--qroot 1`: the error of the normals by its root, not its square. `--part P`: that share of the windows is the best of four places
by how far the grain leaves the sheet there (`cube part LIST` first). They can only make a net use what the picture holds.

## Boxes drawn while training

`render` needs about 3 s for a 256^3 box alone on that GPU, 9 s beside a training net. Training does not wait for it: when drawing is slow, boxes are used more often than `--fresh` says. The first step and the end wait for a `--round`.
A run that is killed leaves its boxes (`cube-PID-N`) in CUBE_TMP, and its render finishes the round.

## A real run

    NWC=.. MCCDIR=.. MAX=.. V3=.. sh tools/canary.sh OUT NEW      # 60,000 steps, side 192, batch 2, w 32, the arms, then the ladder

Side 192, batch 2 took 5.4 GB and .17 s a step on a laptop's RTX 5080 (300 steps on 24 simple and painted boxes of `make.sh`, loss 4.28 to 3.25, 25 December): 2.8 h an arm. **A 5090 has not been run.** The whole plan: docs/runs-december.md.

## A start taught by the scans alone (`--self`, 28 December 2026)

`cube train LIST OUT --side 224 --self 192 --ema .996` learns no label. Out of each window drawn it cuts two of 192^3, each moved by whole cells of 77 um by itself. The teacher, the running mean of the weights, sees the first whole; the net sees the
second in another look with 65 % of it hidden, in cubes of 154 to 307 um. For every hidden cell it has to name which of 4,096 learnt kinds the teacher makes of that ground (the head of `selfloss()` in src/cube.c). This is iBOT, the part of DINOVOL that
hides patches, rebuilt here and begun on random weights; no weights of the team's are in it. The way down, the blocks and the first step up are taught; `--from` takes them, and the rest of the new net starts at random. The log's `known`, over 0, says how much more
than the plain mix of kinds the net knows of a hidden cell; `in its window` the same beyond its own window's mix, which a net that only tells scans apart does not have. Test: tests/cubeself.sh.

**The question.** Does the cube net learn the turns better from such a start than from random weights?

**The rule, written before any net of this test was read on turns:**

- One self-taught run S: 30,000 steps of two windows (60,000 windows) on 400 packed boxes of real scans at 9.6 um, `forbid.py` asked under `wind` by the loader for each. Its settings may still be changed by its own figures (kinds in use, `known`, spread),
  never by a reading of turns. It stops if after 10,000 steps fewer than 410 of the 4,096 kinds are in use, or `known` is under .1.
- Four runs on turns, 10,000 steps of two windows on the same 400 boxes, saves at 2,500, 5,000 and 10,000: A1, A2 begin on S, N1, N2 on random weights. The digit is the seed, so A1 and N1 see the same windows in the same order.
- The reading: the middle window of the 34 held-back boxes, share of pairs over half a turn off at .23, .61 and 1.23 mm. A box's difference A less N is averaged over the two seeds, then over each scroll's boxes; the error is the spread of the scrolls.
- **It helps** if at 10,000 steps, at .61 mm, A is better than N by at least 3 points and by two errors, in both seeds, and at 1.23 mm not worse by more than one error. If the error is over 1.5 points and the gain under four errors: not decided.
  Anything else: it does not help.
- **It pays** only if A also beats a net from random weights that was given the whole card time of S and A together, on the same 400 boxes, by two errors at .61 mm. That run (NL) is made only if the start helps. v3 labels any box we like, so labels are not
  what we lack, card time is.
- The saves at 2,500 and 5,000 are told beside it and decide nothing. A null here speaks for this net (12.6 M weights, 9.6 um) and this much teaching, not for a larger one.

*What came out* (28 December, 10:25 UTC; S ran its 30,000 steps with 3,900 to 4,020 kinds in use from step 1,000 on; `known` rose to 2.25 between steps 10,000 and 12,500 and fell to 1.92 at the end, means of 2,500 steps; A and N took the same windows; all begun on random weights, none of the team's):

| over half a turn off at .23 / .61 / 1.23 mm, % | 2,500 steps | 5,000 | 10,000 |
|---|---|---|---|
| N1, random start | 17.4 / 38.8 / 56.7 | 14.8 / 32.0 / 46.5 | 10.3 / 29.4 / 45.3 |
| N2, random start | 19.2 / 40.9 / 56.5 | 14.3 / 33.4 / 49.4 | 10.6 / 29.0 / 44.2 |
| A1, begun on S | 10.9 / 31.7 / 50.9 | 8.7 / 27.3 / 46.1 | 8.5 / 26.2 / 42.3 |
| A2, begun on S | 12.4 / 32.4 / 49.1 | 9.2 / 26.9 / 42.7 | 8.8 / 25.3 / 39.4 |
| A less N, both seeds, at .61 mm | -7.8 +- 3.0 | -5.6 +- 3.4 | **-3.5 +- 2.8** (-3.2 +- 3.0, -3.7 +- 2.7) |

- **By the rule: not decided.** The gain is over 3 points but 1.2 errors, where two were asked for and, with an error this large, four. That the start helps is not shown, so NL was not made, and that it pays is not shown either.
- *Not part of the rule, looked at afterwards:* nearly all of the gain is one scroll. Paris 4, two of the 34 boxes, goes from 49 to 32 %; the other five scrolls alone give -.8 +- 1.1 (`--sheets` below, read in the same way, -2.5 +- .7 without Paris 4).
- *What it costs:* S took 81 minutes of the card, a run on turns 26 to 30. The lead shrinks as both learn on, and A after 5,000 steps is not surely better than N after 10,000 (-2.1 +- 3.0), which costs a fraction of S. The `--sheets` stage, 5,000 steps on labels, ends 1.4 +- .6 points better than S's 30,000 at .61 mm.
- *So:* no such stage is run at 2.4 um on the strength of this. It speaks for this small net, 9.6 um, 400 boxes and 60,000 windows; a large net taught on many scrolls was not tried. Six scrolls with two to eleven boxes each are too few to tell 3 points from none: the next test of a start wants more held-back scrolls first.

## The scan at 2.4 um beside the picture at 9.6 (`--fine`, 28 December 2026)

`cube train .. --fine DIR` gives the net each window twice: at 9.6 um as before, 192^3, and the same ground from the scan itself at 2.4 um, 768^3 (1.84 mm a side). Two steps of 2 bring that down to 9.6 um, 8 and then 16 channels; from there on the net is the old one, and the
labels are the old ones. DIR/NAME.fine is box NAME's view (`boxpack fine`); a scan of 8 to 9 um has none, its picture is enlarged, so that one net reads both. `cube fine` says how well the views lie on the pictures: 0 of 14 windows out of place on real boxes, r .87 to .99.

- *Time, RTX 5070 Ti, two windows a step:* the small net (12.6 M weights) .07 s at 9.6 um alone, .13 to .19 with the view; a net of 72.9 M .515 s a window alone, .58 with it. So it is not the card that makes 2.4 um dear.
- *Making the windows is the brake:* a box's view is 1 GB to open (a second of a core), a window from it .16 s (it was .43 until the interpolation went by 32 voxels at a time; 96 % of the voxels are the same, the others one grey off).
  Boxes stay open, 22 of them (`--fine-keep`, 1.1 GB each): the windows come from 16 by turns, eight from each, an eighth of the boxes changes at a time, and the next ones are opened beforehand. .22 s a step on 8 cores that others use too, where it was .30 to .40, 1.2 at worst.
  The first loader went through 40 boxes with room for 22 and so opened a box anew for every window; it was read as "from .3 to 3 s a window" and not looked into for half a day.
- *The first run,* from random weights, 1,325 of its 3,112 real boxes with a view of their own, share of pairs over half a turn off at .61 mm on the 34 held-back boxes: 42.5 % after 5,000 windows, 34.4 after 10,000, 29.8 after 15,000. What the view itself gives is not to be seen yet: 34.4 with it, 34.8 with the picture enlarged in its place (9 of the 34 boxes have one).
- *A fault of 28 December, 06:20 to 08:10 UTC:* a plane or row of a view that falls on a whole voxel came out white (a weight of 128 in eight bits is -128). In training that was one row in 250; `cube middle`, which reads at the box's own size, got nothing but white views, and a net
  read through it looked as if the 2.4 um scan hurt it (34.5 % wrong on boxes it had learnt from, 19.5 once mended). `cube fine` now looks at such a window too. Readings of whole boxes at 2.4 um made in those two hours are void.
- `cube tiles` gives such a net the picture enlarged; it does not read a scan at 2.4 um yet.
- *A net can begin at 9.6 um and get the view later:* `cube grow OUT.nwc CKPT` gives a net that has learnt without it the three new layers, joined by weights of 0. It answers as before to the last bit until it is taught on with `--from OUT.nwc --fine DIR`. A window at 9.6 um alone costs less than half as much.
- *What the view costs* (a step's work on the card, two windows, a laptop's RTX 5080, each kernel's fastest run): 105 ms without it, 229 with it. Of the 124 ms more, 48 are the one 3^3 conv at 4.8 um, 384^3 cells of 8 numbers, forward and backward, and about as much the normalising and the activation of the maps at 4.8 and 9.6 um; joining it to the net is some 10.
  Without normalising at 4.8 um it is 110 more, at 4.8 and 9.6 um 91. **`--fine-lean 1`** goes from 4^3 voxels to 16 numbers in one step, with no conv at 4.8 um and no normalising before 19.2 um: 36 more, a third.
- **A pair to come, its rules written on 28 December, 15:35 UTC, before a step of it:** Z0's last save (below, 80,000 windows at 9.6 um), grown both ways, 10,000 steps more each, the rate from 2e-4 down to nothing; beside them the same net taught on without the view, the same windows. The lean view replaces the other unless it is worse by more than two paired errors at .61 mm on the
  unseen boxes that have a view of their own (16 boxes of 4 scrolls: a weak judge) or on the judge at 2.4 um (40 boxes, all with one). The view is worth its time if the better of the two beats the net without it by two paired errors on either and is not worse on the other.
  *Read beside it, written at 17:00 UTC, before a step of the pair:* the same judge at 2.4 um where fine detail must matter, since the whole may hide it: the pairs whose sheets lie under .1 mm apart (977 of 6,580, in 273 places of all 40 boxes; by the turns WSM v3 counts across .15 mm there), and the quarter whose gap is least clear in the scan. And both nets
  once more with the 9.6 um picture enlarged in the view's place: what they lose by that is what they read from the real detail. The net that had the view from its first step (80,000 windows) loses nothing by it: 10.6 with the view and 10.0 +- 1.1 without on the whole, 12.6 and 12.6 (0.0 +- .6) under .1 mm.

## The scroll's middle as a hint (`--centre`, 28 December 2026)

A window of 1.8 mm shows sheets, but not which way is out. `--centre` tells the net, on its cells of 16 voxels: the way outwards (three numbers), how strongly the turns bend there, how far out it is, and that it has been told. The six maps come in at two places,
right behind the first layer and at 1/16, by weights that are 0 at the start: with and without it a net of the same seed begins as the same net (tests/cube.sh, part 6).

- **It must not lean on it.** One window in seven is told nothing, and the middle is moved by 1.5 mm (a deviation) along y and x. A box whose scan has no line in the file is never told; the net reads both.
- **A line can be had from a scan alone:** the point that the sheets' directions in a slice point away from best. Where they fit badly (a flat piece has no middle) no line is given. On the boxes of twelve scrolls that got one, the way out and the direction
  across the sheets agree to a cosine of .5 to .84, .7 in the mean: crushed scrolls are not rings.
- **What it is measured against, written before the runs:** two nets from random weights, same seed, same lists, 40,000 windows each, with and without. It stays unless the told net is worse by more than 1 point at .61 mm on the 34 held-back boxes or on the judge's
  places. A gain under 1.4 points, the spread from save to save, is not called one.
- *Changed on 28 December, 14:15 UTC, before any net of it was trained:* one net instead of two, Z0 (below) told the middle: 9.6 um alone, 80,000 windows, the same list, seed and schedule, read at 30, 35 and 40 thousand steps against Z0's. With the 2.4 um view, as planned at first, a step takes more than twice as long.

## Which cells lie on one sheet, first (`--sheets`, 28 December 2026)

A net that learns turns has to say numbers from its first step on, and one that cannot tell sheet from sheet yet learns a spacing instead ("The nets lay turns down like a ruler"). `--sheets W` asks for less: every cell gets a direction in 16 numbers, and of two cells on sheets' middles, .06 to 1.2 mm apart, the
directions are to agree if the labels put them on one sheet and to part if not. No number, no order, no hand. With `--turns 0` nothing else about the turns is asked.

**The rule, written before any net of it was read:** W, 5,000 steps of that loss alone from random weights, on the same 400 boxes as the test above, seed 11; B1, B2, 10,000 steps on turns that begin on W, the same windows as N1 and N2 there. Read as there, and with the same thresholds: **it helps** if at 10,000 steps, at .61 mm, B is
better than N by at least 3 points and by two errors, in both seeds, and at 1.23 mm not worse by more than one; not decided if the error is over 1.5 points and the gain under four of them. **It pays** if B after 5,000 + 5,000 steps beats N after 10,000 by two errors.

*What came out* (small net, 9.6 um, 34 held-back boxes, share of pairs over half a turn off at .23 / .61 / 1.23 mm after 10,000 steps): N1 10.3 / 29.4 / 45.3 %, B1 8.0 / 24.4 / 41.2; N2 10.6 / 29.0 / 44.2, B2 8.4 / 24.4 / 38.6. At .61 mm that is -5.1 +- 2.2 and -4.6 +- 2.6:
the second seed misses two errors, so by the rule **not decided**. That it pays is not shown (-1.7 +- 3.0). The stage learns from the same labels, and B had 5,000 steps more than N: a part of the gain may be no more than that. The next section has the fair control.

## The nets know how dense the sheets lie and do not count them (28 December 2026)

The two nets of real boxes from random weights (12.6 M weights: 9.6 um alone, 320,000 windows; with the 2.4 um view, 80,000) were read on 46 boxes they had learnt from and on 46 of the same scrolls that they had not. Truth: WSM v3's dense turns.

| over half a turn off at .23 / .61 / 1.23 mm, % | taught boxes | unseen boxes |
|---|---|---|
| 9.6 um | 6.1 / 23.1 +- 1.3 / 37.7 | 6.6 / 20.9 +- 2.2 / 33.5 |
| with the 2.4 um view | 6.2 / 22.3 +- 1.5 / 36.8 | 6.1 / 22.3 +- 2.3 / 36.4 |

- **It is not variety that is missing:** they fail on their own boxes as much.
- *Eight boxes alone* the same net learns by heart: .1 % at .61 mm after 5,000 windows without turning and scaling; the 9.6 um net taught on with those eight, turned and scaled, 30 to 9 % in 10,000 windows.
- *Where:* along the sheets 9 % wrong at .61 mm, slanting 23, across them 39; under half a turn between the ends 6 %, over three turns 42. The turns counted are .998 of the true ones, too many as often as too few. The window's edge, tight or wide sheets, bends: little or nothing.
- *Does it see the single sheets?* Hardly. The net's own band, asked for with weight .5, says .51 on sheets' middles and .38 between them, a correlation of .23 with the labels' band (.17 where sheets lie under 130 um apart). With one constant for the window its running phase meets the turns modulo one to a mean cosine of
  .20 (that is the `--circ` term, weight .2). In blocks of .23 mm with a constant each it is .73; a plane through the true turns there, so density and direction without a sheet, has .90.

**`--phase W`:** two more maps, cos and sin of 2 pi times the turn, at every cell. A smooth slope gets nothing there. (Asked for by the coordinator of this work.)

**The arms, and the rule, written before any of them was read:** all from random weights, 9.6 um alone, the same list (3,112 real boxes with v3's labels, a tenth of the windows drawn ones), seed 1, the same windows in the same order, a cosine from 2e-4 over 160,000 steps, stopped at 40,000 (80,000 windows).
Z0: the net as it is. Z1: `--phase 1`. Z2: `--w 64`, four times the weights. A net's figure is the mean of its saves at 30,000, 35,000 and 40,000. What the long run gets is what has at .61 mm **on the taught boxes** at least 3 points and two paired errors less than Z0; Z2, whose steps cost more, against a small
net of the same card time. *The first stage once more:* W, `--sheets 1 --turns 0`, has saves at 5,000, 10,000, 20,000 and 40,000 steps; 10,000 steps on turns from each, and the same from Z0's saves at those steps, so that both had as many steps. It helps if it is better by the same measure at two of the four lengths next to each other.

**An arm more, added 28 December, 09:50 UTC, before it or any of the others had been read at its end: M, `--opt muon`** (asked for by the user). Z0's net, list, seed, windows and schedule, the matrices by Muon at .01, norms, offsets and the answers' last layers by AdamW at 2e-4, Z0's rate. Muon takes a step of one length in every
direction a matrix's gradient has, however weak it is; the settings are those the user's older 3D nets were trained with (github.com/SuperOptimizer/ufsm, DESIGN.md: .01 the best of three rates there from random weights, F1 .30 for AdamW's .20 after 6,000 steps, one seed each, another task). Nothing else is taken from there.
Before it: the eight boxes once more, to see that it learns at all and what a step costs; .003 if .01 is not steady. M is read against Z0 by the rule above and runs before Z2; if it wins, Z2 and the arms of the first stage go by Muon too.

*The eight boxes* (random weights, 5,000 windows, turned and scaled, one seed): 28.7 % over half a turn off at .61 mm by AdamW at 2e-4, 15.7 by Muon at .01, which ran steadily.

*Two things more, written at 10:05 UTC, before M, Z0 or Z1 had been read at their ends:*

- **Muon, or only the larger step?** AdamW's rate had never been compared on this net (4e-4 on drawn boxes, 2e-4 on real ones, never side by side). So the same eight boxes by AdamW at 6e-4 and at 1e-3. If one of them comes to 22.2 % or less, half of the way to Muon's 15.7, nothing is called a win of Muon's and AdamW's rate is
  looked into first.
- **At equal card time too:** a step's time is taken with the card to itself, and M has to win by the same rule at its saves nearest to the card time of Z0's 30, 35 and 40 thousand steps, as well as at equal windows. Z2 is held against the small net in the same way.

The optimiser that wins trains Z2, the arms of the first stage and both nets of the comparison with the scroll's middle.

**Read at 12:40 UTC** (means of the saves at 30,000, 35,000 and 40,000 steps, 80,000 windows; +- one error over the scrolls; differences by pairs of boxes):

| over half a turn off at .23 / .61 / 1.23 mm, % | taught boxes | less Z0 | unseen boxes | less Z0 |
|---|---|---|---|---|
| Z0 | 7.1 / 25.3 +- 1.5 / 42.5 | | 7.9 / 25.5 +- 2.4 / 40.0 | |
| Z1, `--phase 1` | 5.9 / 22.4 +- 1.4 / 38.5 | -1.2 +- .2 / -2.9 +- .7 / -4.0 +- 1.2 | 7.3 / 24.7 +- 2.5 / 40.1 | -.5 +- .5 / -.8 +- .9 / +.1 +- 1.4 |
| Z1, counted from its two maps | 7.4 / 22.0 +- 2.4 / 36.6 | +.3 +- .7 / -3.3 +- 1.9 / -5.9 +- 3.1 | 7.7 / 21.2 +- 2.8 / 35.2 | -.1 +- .8 / -4.3 +- 2.0 / -4.8 +- 3.0 |
| M, `--opt muon`, the same windows | 7.5 / 26.6 +- 1.7 / 42.9 | +.4 +- .4 / +1.3 +- 1.0 / +.4 +- 1.6 | 8.3 / 27.2 +- 2.6 / 42.9 | +.4 +- .5 / +1.6 +- 1.1 / +2.9 +- .8 |
| M, the same card time | 7.6 / 27.3 +- 1.8 / 43.7 | +.5 +- .4 / +2.0 +- 1.0 / +1.2 +- 1.7 | 8.5 / 27.6 +- 2.9 / 44.1 | +.6 +- .6 / +2.1 +- 1.1 / +4.0 +- .9 |
| Z2, `--w 64`, the same windows (16:34 UTC) | 7.1 / 25.3 +- 1.6 / 42.1 | +.1 +- .4 / +.0 +- .7 / -.3 +- .5 | 7.9 / 25.7 +- 2.4 / 40.5 | -.0 +- .3 / +.2 +- .7 / +.4 +- 1.3 |
| Z2, the same card time | 9.8 / 30.2 +- 1.9 / 47.8 | +2.7 +- .7 / +5.0 +- 1.2 / +5.3 +- 1.8 | 8.8 / 28.9 +- 2.4 / 44.6 | +.9 +- .4 / +3.3 +- .8 / +4.6 +- 1.1 |

Read in two more places. Places wrong on the judge at 2.4 um, 777 places in two scrolls that no net learns from (WSM v3 1.4 %): Z0 15.1 +- 1.4, Z1 13.8 (less Z0 -1.3 +- .7), M 20.9 (+5.8 +- 1.0), Z2 15.5 (+.4 +- .9), at Z0's card time 22.5 (+7.4 +- 1.1). The 34 held-back boxes, .23 / .61 / 1.23 mm: Z0 10.1 / 27.1 / 43.4, Z1 9.4 / 25.0 / 39.8, M 11.3 / 29.0 / 43.0.

- **Muon does not win on the whole list**, though it had on eight boxes, where AdamW's rate was not the reason (.61 mm: 28.5 % at 1e-4, 28.7 at 2e-4, 37.9 at 6e-4, 43.8 at 1e-3, Muon 15.7). It learns a few boxes by heart sooner; that is another thing. One rate and one seed, and all arms were read a quarter of the way down the cosine, at .85 of their full rates: what either would come to at the end of a run is not measured. Everything after goes by AdamW at 2e-4.
- **Four times the weights change nothing** at equal windows, on any of the judges, and lose clearly at equal card time. The size of the net is not what keeps it from counting, at least not at 80,000 windows.
- **The phase arm misses the rule by a tenth of a point** (2.9 where 3 were asked for, four errors) and on unseen boxes the gain in the running count is not to be told from nothing. It does do its work inside the net: the band says .51 on middles and .14 between them (Z0 .40 and .23), a correlation with the labels' of .65 (Z0 .42), and the
  maps meet the turns modulo one to a mean cosine of .65 (.59 where sheets lie pressed, .71 at 130 to 200 um, .58 where they lie loose). To see the single sheets better did little for the count.
- **The curve** (one save a point, places wrong on the judge at 2.4 um / pairs over half a turn off at .61 mm on the unseen boxes, %; WSM v3 1.4 on the first): Z0 after 5, 10, 20, 40 and 80 thousand windows 48.5 / 38.9, 27.7 / 30.8, 20.6 / 27.7, 18.0 / 26.6, 15.0 / 25.0. Where the rate goes down to nothing at the end it is
  lower: Z0's save at 10,000 windows and 20,000 more 16.1 / 25.9; the net with the 2.4 um view, 95,000 of 115,000 windows, 9.3 / 19.6; an older net at 9.6 um on another list, 320,000 windows, 7.5 / 20.9. To let the rate fall is worth as much as twice the windows, or more. From these three, which differ in more than their
  length, an error falls as windows to the power -.18 to -.32 on the first judge and about -.1 on the second: a million windows promise 5 to 6 / 18 to 19 %. That is carried on from a line, not measured, and v3's 1.4 is far down that line.
- **The first stage pays, and the longer it is the more** (W: `--sheets 1 --turns 0`, which cells lie on one sheet and nothing else; then 10,000 steps on turns, the rate from 2e-4 down to nothing; beside it Z0's save at the same step taught on in the same way, so both saw as many windows; one seed, one save a net). Pairs over half a turn off at .23 / .61 / 1.23 mm, %:

| first stage, steps | taught, Z0 alone | with W first | difference | unseen, difference |
|---|---|---|---|---|
| 5,000 | 7.9 / 27.4 / 44.6 | 7.5 / 26.2 / 42.2 | -.4 +- .2 / -1.2 +- .8 / -2.4 +- 1.3 | +.3 +- .6 / -.7 +- .8 / -3.0 +- 1.4 |
| 10,000 | 9.0 / 27.9 / 45.0 | 6.7 / 23.8 / 40.4 | -2.3 +- 1.1 / -4.1 +- 1.4 / -4.6 +- 1.2 | +.4 +- .8 / +.1 +- .8 / +.4 +- 1.8 |
| 20,000 | 7.5 / 26.0 / 43.3 | 5.9 / 21.2 / 36.9 | -1.6 +- .3 / -4.8 +- .8 / -6.4 +- .9 | -1.0 +- .5 / -2.6 +- .8 / -2.7 +- 2.2 |
| 40,000 | 6.3 / 23.3 / 39.5 | 4.0 / 15.7 / 28.5 | -2.3 +- .4 / -7.6 +- 1.9 / -11.0 +- 3.4 | -3.1 +- .8 / -6.9 +- 1.5 / -8.0 +- 2.6 |

  By the rule (3 points and two errors on the taught boxes at two neighbouring lengths) it helps, at 10, 20 and 40 thousand steps. After 100,000 windows in all the last net is under everything taught on turns alone, 320,000 windows included (23.1 taught, 20.9 unseen at .61 mm). The judge at 2.4 um says the same: places wrong
  16.1 without and 16.0 with, 14.9 and 14.4, 14.4 and 12.4, 13.3 and **7.5 +- 1.1** (-5.8 +- 1.3) after 5, 10, 20 and 40 thousand steps of it; where sheets lie under .1 mm apart 14.8 and 6.6 after the longest. WSM v3 has 1.4. The 34 held-back boxes at .61 mm: 27.1 and 21.0 (-5.6 +- 1.3). *Not known:* where the gain ends.
- **Paused on 28 December, 17:24 UTC.** Not run: the net told the scroll's middle, Muon's rate run down, the pair for the 2.4 um view, the long run. The long run had been planned on turns alone (a million windows at 9.6 um, the rate held high, then 200,000 with the view while it goes to nothing; 5 to 6 % expected on the judge at 2.4 um). After the table above it
  should begin with a first stage.
- *A step, batch 2, the card (RTX 5080; here stood 5070 Ti by mistake) to itself:* .065 s by AdamW, .072 by Muon; with `--w 64` .186 and .207; `--phase 1` adds 1.5 %. (Here stood for an hour that the 2.4 um view makes a step six times as long. That was timed while two stopped runs held 10 GB of the card, and the net kept a part of itself in the computer's memory. With the card to itself it was .13 to .19 s, above.)
- *The long run gets `--phase 1` all the same:* a choice, not a proven win. It was better than Z0 or level with it wherever it was read, and it costs next to nothing.
- *Added after the reading:* how does Muon end once its rate has run down? 10,000 steps more from both last saves, the rates going down to nothing, the same windows. The rule, written before: Muon is taken up again only if it then beats Z0 by two paired errors at .61 mm on the unseen boxes and is no worse on the 2.4 um judge. Otherwise it is closed for this net.
