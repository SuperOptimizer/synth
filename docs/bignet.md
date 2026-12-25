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

**Wider places** (the last two nets, the same 21 hard places drawn again, 20 used; balls wider than the middle, so only pairs with both ends in the middle count; next sheets wrong, 512's difference paired):

| ball, mm wide | 1.2 | 2.0 | 2.5 | 3.0 | none |
|---|---|---|---|---|---|
| blanked, 256^3 | .23 | .42 | .60 | .87 | .10 |
| 512^3 | .23 | .50 | .69 | .82 | .13 |
| difference | .00 +- .02 | +.07 +- .02 | +.09 +- .02 | -.05 +- .03 | +.02 +- .02 |
| filled, 256^3 | .16 | .23 | .26 | .28 | |
| 512^3 | .16 | .18 | .18 | .19 | |
| difference | -.01 +- .01 | -.04 +- .02 | -.07 +- .03 | -.09 +- .03 | |

Distance has .18. So 4.9 mm pays where sheets are fused over 2 mm and more, and where a blank covers all of the smaller window; elsewhere it does not. In blanks over 2 mm both nets are far worse than distance: training had none much over 1.5 mm. A net that is to cross wide blanks has to be shown wide blanks (`--hotr`).

## Memory and time of a training step

Batch 1, 16-bit storage. GB needed with nothing recomputed; the step's computed floor on a laptop's RTX 5080. Measured there: 512^3 .57 s (recomputing, 14.2 GB), 384^3 .22 s, the present cube net .07 s at 192^3 and .67 s at 384^3.

| | 384 | 512 | 640 | 768 |
|---|---|---|---|---|
| present cube net, made larger | 21.9, .46 s | 52, 1.3 s | 102, 3.1 s | 176, 6.9 s |
| **this net** | 8.5, .19 s | 20.5, .44 s | 41, .87 s | 72, 1.5 s |
| with a block at 1/2 | | 29, .52 s | | 101, 1.8 s |

768^3 plans to 31.9 GB with recomputing: too near the edge of a 32 GB card to count on.
`MCUDA_DRY=1 NWC_VRAM_CLAMP=0 NWC_VRAM=31000M out/bignet plan --side 768` prints such a line without touching the GPU. Test: `sh tests/bignet.sh`, CPU, 5 minutes.

## At 2.4 um (`--cell 4`)

A window of 1024^3 voxels at 2.4 um is the trial's best, 2.46 mm. Every scan is brought to that voxel; labels and answers stay in cells of 9.6 um. Built and tested on the CPU; not yet trained.

- **The net:** one level more at the fine end: 8, 16, 64, 128, 192, 320 channels at 1/2 to 1/64, the two finest without blocks; answers come from 1/4. 9.6 um cells are half as wide as the trial's, so all pairs in the loss and the scores are twice as many cells apart (`scales()`).
- **Windows are made on the card** (`src/grid24.h`). The loader only reads a crop of a box. One gather with computed indices turns, mirrors, stretches and shifts it straight into the net's folded input; a place between two voxels takes one of them at random, by nearness, which is linear interpolation on average and leaves the scan's noise as strong as it was. Greys, noise, unreadable places, cut sides and all labels follow. A program of its own does it and leaves bytes on the card; within the net's own step the same window took 34 GB instead of 27.
- **Batches of crops** wait in `--slots`; each serves `--serve` steps, never twice alike, and the slots are replaced in turn.
- **Growing:** copy `last.nwc` into a new folder and train on with a larger `--side` and `--steps`; `--until N` stops a stage early while the learning rate keeps to `--steps`, so all stages share one curve.
- **`sure`** learns, for papyrus 12 cells on, whether the net's own count is right (over half likely: sure), and counts unreadable places in full. The scores say of how many next sheets the net is sure, how many of these are right, and how many when plain distance speaks for the rest; `tiles --sure 1` multiplies the mask by it.
- **The wide look** (`--look 256`, off): 256^3 voxels of 19.2 um, 4.9 mm, about the window's middle, through a small way down of its own into tokens at their true places beside the window's. The box brings it as `wide.u8` and a line `wide N` in `box.txt`; the renderer does not write that yet, and `tiles` does not take such a net.
- **Loss on differences only:** no term knows a turn's number, only how far apart two cells are, in turns, up to one sign for the window.
- **`boxpack BOX OUT.syn`:** a box as one file, read by crops: labels exact (the turn to 1/512, the normals to about 2 degrees), the picture at volcomp's step `--q`. The turn is stored unwound, so a box that holds the winding's axis is refused. A frayed box of 1088^3 (one box, volcomp's step 1): 1.55 GB to 111 MB, the picture off by .80 grey rms; at step 2 the picture is 50 MB instead of 73, off by 1.19. Reading a crop of 520^3 with its labels: .74 s on one thread.
- **`window --split 160,200`** adds rows for the pairs where the true way from one turn to the next is under 160 um (*pressed*: all three pressed boxes of the ladder lie there on average, 129 - 157), between, and over 200 (*loose*; the ladder's loose boxes: 173 - 177). It is fitted from the labels over cubes of .4 mm. In seven synthetic boxes of 1.4 to 2.6 mm it ran from 40 to 800 um; split at 140 and 180, plain distance got 34, 10 and 4 % of the next sheets wrong. `tools/bigscore.py` also gives the turns counted over the true ones: over 1, too many.
- **`tiles --um U`** takes a scan of any voxel: up to 2.4 um by the cubic of `src/up24.h` (the same file as in max), the answer back to the scan's cells of 2 voxels, all on the card. For a 2.4 um scan the tables count in half cells, as `wsm tiles`' readers do.

Memory and the step's computed floor on a laptop's RTX 5080 (a dry plan for a 32 GB card; a 5090 took .47 of that floor in the trial):

| | 256^3, batch 32 | 512^3, batch 8 | 1024^3 | 1024^3 and the wide look |
|---|---|---|---|---|
| the step, GB | 12.4 | 25.2 | 27.2 | 28.4 |
| floor, s | .27 | .54 | .56 | .62 |

Measured on the same laptop (6 boxes, one run of 150 steps each, times from its last 50):

| | a step | waiting for the loader | making the windows | the rest, the net |
|---|---|---|---|---|
| 256^3, batch 8 | .342 s | .164 | .067 | .11 |
| 512^3, batch 2 | .430 s | .074 | .136 | .22 |

So the windows cost over half as much as the net. **`--keep N`** makes one only every Nth step and turns it on the card for the others (two axes swapped, one mirrored; labels exact): at 512^3, batch 2, `--keep 3` took .24 s a step instead of .43 (two runs each, .237 - .247 and .427 - .435; windows .05 instead of .13, the loader never waited for). What it costs in learning has not been tried; it is off. Two cures were tried and left out: the loader putting a crop's axes in order (the gather stayed at 37 ms, 40 before), and fewer random fields and bounds (.11 s, but the test's toy net learnt worse with two seeds of two: next sheets right .78 and .84, against 1.00 and .97; not explained). 1024^3 has not been timed: it does not fit the laptop.

Test: `sh tests/bignet24.sh`, CPU, 4 minutes.
