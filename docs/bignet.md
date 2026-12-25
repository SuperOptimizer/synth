# The large-window net (`src/bignet.c`)

A cube net that sees 512^3 voxels at once (4.9 mm at 9.6 um), or 768^3 on a larger card, and is trained and tested on whether it *needs* what it sees. Boxes, answers, scores and tile files are `src/cube.c`'s (which it includes); it learns from synthetic boxes alone.
**Trial done (25 December, below): start small and grow.** From random weights at 512^3 it gets stuck; grown from a net trained at 128^3 it works, and 256^3 (2.5 mm) does as well as 512^3 (4.9 mm).

- **The net.** 2^3 voxels made channels; 16, 64, 128, 192, 320 channels at 1/2 to 1/32, and at 1/2 only an input and an output convolution, since that level holds most of the memory. At the bottom either `--att 8` attention blocks over the whole window or `--rb N` plain residual blocks. At 512^3, 8 attention blocks take 47 ms forward, backward and update, 6 plain ones 23 ms and 9 35 ms (alone, RTX 5080 laptop, medians of 3 rounds); so 12 plain ones are the like of 8. `--dec 1,1,1,1` gives the fine level a block of its own.
- **Norm.** Each cell by its own channels. A group norm would tie every answer to the window's size.
- **Loss.** cube's, and phase differences 128, 256 and 384 voxels apart (512 in a window of 768), each distance a mean of its own, so that the many near pairs do not outweigh the few far ones.
- **Places that cannot be read.** 8 % of the training volume (`--hot`) lies in blobs, 16 to 80 voxels in half axis, that are blanked, blurred or filled up, with the true turns still asked for and counted twice: only the surroundings give them. A fifth of the windows have a side cut off, as at the end of a scan.
- **Windows that serve again.** `--serve K` uses each window drawn in K steps, 8 steps apart, turned or mirrored another way each time, for machines whose cores draw more slowly than the card learns.

## Does the window help?

`bignet window` scores the same middle 96^3 voxels, on scrolls not seen, in windows of growing side round them: as they are, made unreadable in a ball, and at the most crushed places. A net is only itself at the side it was trained at (a small one trained at 64 fell from 1.00 to .65 next sheets right at 96), so nets are trained at each side
**with the same number of voxels a step and the same number of steps,** and each is run at its own side. `bignet far` keeps the net and changes what lies beyond R: another box, a smoothed copy, nothing.

## The trial (one RTX 5090, 32 training boxes of 8 crushed scrolls, not frayed; judged on 2 other scrolls)

Every arm saw 134 M voxels a step for 4,000 steps, each window drawn serving 4 steps; the last three rows went on to 9,000. **Batch sizes differ with the window** (64, 8, 1), and so do the numbers of different windows (64,000, 8,000, 1,000).
Share of next sheets wrong (pairs 12 voxels apart) in the middle 96^3, +- one error with places drawn anew. *Hard* places: `bignet hard`, by the truth alone, 16 where distance fails in scroll 32 and the 5 most crushed of scroll 31; picked against distance, so its row there is no fair judge of it.
*Blanked:* a ball of 64 voxels' radius unreadable; *filled:* its gaps filled with papyrus' grey. Distance is told the true mean spacing of the place.

| | hard, 32 | blanked, 32 | filled, 32 | hard, 31 | blanked, 31 | easy, both |
|---|---|---|---|---|---|---|
| this net, 128^3 | .17 +- .05 | .41 +- .08 | .26 +- .08 | .08 +- .02 | .28 +- .06 | .01 |
| 256^3 | .20 +- .06 | .25 +- .07 | .22 +- .08 | .10 +- .03 | .25 +- .03 | .01 |
| 512^3 | .78 +- .05 | .77 +- .05 | .77 +- .05 | .72 +- .04 | .72 +- .05 | .42 |
| 512^3, plain blocks for attention | .48 +- .07 | .59 +- .07 | .59 +- .07 | .40 +- .08 | .52 +- .07 | .37 |
| 512^3, a block at 1/2 | .78 +- .04 | .76 +- .05 | .76 +- .05 | .75 +- .06 | .75 +- .07 | .46 |
| 512^3 going on | .74 +- .05 | .73 +- .05 | .73 +- .05 | .69 +- .07 | .69 +- .08 | .39 |
| 128^3, then 512^3 | .17 +- .04 | .25 +- .07 | .19 +- .06 | .05 +- .02 | .20 +- .03 | .01 |
| **128^3, then 256^3** | .13 +- .04 | .24 +- .06 | .20 +- .06 | .06 +- .02 | .22 +- .02 | .01 |
| distance | .20 +- .03 | .21 +- .03 | .21 +- .03 | .14 | .15 | .02 |

- **From nothing at 512^3 it sticks:** 5,000 steps more changed nothing. That is the start, not the window: from the 128^3 net's weights the same window works.
- **More surroundings help where nothing can be read:** 256^3 over 128^3 by .16 +- .06 in scroll 32's blanked places. From 256^3 to 512^3 nothing more was seen there, at equal steps and voxels; balls of 1.2 mm, 21 places, one run an arm.
- **Two sheets and more:** 64 voxels apart in the hard places of scroll 32, .14 +- .05 wrong for the last net, .44 +- .07 for distance.
- **Attention or plain blocks** cannot be told from this: both arms were stuck.
- **Time on the 5090:** .20 s a step at any window, .24 with a block at 1/2; the present cube net .65 s for as many voxels. It was stopped at a third of its steps, so it has no fair row. Drawing one 512^3 window took some 20 seconds of a core.
- Not tested: a real scroll, frayed papyrus, the ladder.

## Memory and time of a training step

Batch 1, 16-bit storage. GB needed with nothing recomputed; the step's computed floor on a laptop's RTX 5080. Measured there: 512^3 .57 s (recomputing, 14.2 GB), 384^3 .22 s, the present cube net .07 s at 192^3 and .67 s at 384^3.

| | 384 | 512 | 640 | 768 |
|---|---|---|---|---|
| present cube net, made larger | 21.9, .46 s | 52, 1.3 s | 102, 3.1 s | 176, 6.9 s |
| **this net** | 8.5, .19 s | 20.5, .44 s | 41, .87 s | 72, 1.5 s |
| with a block at 1/2 | | 29, .52 s | | 101, 1.8 s |

768^3 plans to 31.9 GB with recomputing: too near the edge of a 32 GB card to count on.
`MCUDA_DRY=1 NWC_VRAM_CLAMP=0 NWC_VRAM=31000M out/bignet plan --side 768` prints such a line without touching the GPU. Test: `sh tests/bignet.sh`, CPU, 5 minutes.
