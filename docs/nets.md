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
    sh tools/canary.sh OUT NEW                # both arms and the ladder
    sh tests/cube.sh                          # CPU, 4 minutes

**Plain distance,** the yardstick beside every figure, is the way between two places along the mean of their two *true* normals, over the box's own best spacing. It fails only where the spacing changes.
