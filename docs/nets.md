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
  box from the first layer down there. The phase is a sum of three maps, coarse to fine. 12.55 M parameters.
- **The sign.** Which way the phase grows is the net's to choose, but a net that starts from nothing would choose differently in every box and learn nothing. For the first 15 % of the steps the sign in which turns grow along one fixed
  slanting line is made cheaper, the more so the clearer that is; after that the better sign counts, as in max's `wsmtrain`.
- **What counts.** Papyrus fully, times `--touch` where it touches the next sheet, half where crushed, gaps by `--gap`, everything times `see` / 255. Half of the windows are the one of four with the most contact.
- **The winding's start line.** `ph` steps by one there. The loader follows T - ph (an angle, which turns slowly) from cell to cell and takes the step out. Boxes round the winding's axis, where no such numbers exist, are drawn again.
- **Changes in training.** Flips, the six orders of the axes, scale .8 - 1.25, a grey curve, noise, blur, slow light. A window is standardised by its own voxels over 0, in training and in use.
- **Refused:** a box whose `box.txt` has no `scroll` and `seed` line, says `real`, names a PHerc or Paris scroll, or lacks the exact turns.

## Commands

    cube train LIST OUT --val LIST ...        # LIST: box folders, or "scr FILE.scr um options" (render draws boxes while the net trains)
    cube check OUT/net.nwc LIST               # figures on boxes, beside plain distance
    cube field OUT/net.nwc LIST               # how far it sees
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

## Boxes drawn while training

`render` needs about 3 s for a 256^3 box alone on that GPU, 9 s beside a training net. Training does not wait for it: when drawing is slow, boxes are used more often than `--fresh` says. The first step and the end wait for a `--round`.
A run that is killed leaves its boxes (`cube-PID-N`) in CUBE_TMP, and its render finishes the round.

## A real run

    NWC=.. MCCDIR=.. MAX=.. V3=.. sh tools/canary.sh OUT NEW      # 60,000 steps, side 192, batch 2, w 32, the arms, then the ladder

Side 192, batch 2 took 5.4 GB and .17 s a step on a laptop's RTX 5080 (300 steps on 24 simple and painted boxes of `make.sh`, loss 4.28 to 3.25, 25 December): 2.8 h an arm. **A 5090 has not been run.** The whole plan: docs/next.md.
