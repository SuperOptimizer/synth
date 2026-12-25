# The large-window net (`src/bignet.c`)

A cube net that sees 512^3 voxels at once (4.9 mm at 9.6 um), or 768^3 on a larger card, and is trained and tested on whether it *needs* what it sees. Boxes, answers, scores and tile files are `src/cube.c`'s (which it includes); it learns from synthetic boxes alone.
**No result yet:** the trial against the present cube net is being run.

- **The net.** 2^3 voxels made channels; 16, 64, 128, 192, 320 channels at 1/2 to 1/32, and at 1/2 only an input and an output convolution, since that level holds most of the memory. At the bottom either `--att 8` attention blocks over the whole window or `--rb N` plain residual blocks. At 512^3, 8 attention blocks take 47 ms forward, backward and update, 6 plain ones 23 ms and 9 35 ms (alone, RTX 5080 laptop, medians of 3 rounds); so 12 plain ones are the like of 8. `--dec 1,1,1,1` gives the fine level a block of its own.
- **Norm.** Each cell by its own channels. A group norm would tie every answer to the window's size.
- **Loss.** cube's, and phase differences 128, 256 and 384 voxels apart (512 in a window of 768), each distance a mean of its own, so that the many near pairs do not outweigh the few far ones.
- **Places that cannot be read.** 8 % of the training volume (`--hot`) lies in blobs, 16 to 80 voxels in half axis, that are blanked, blurred or filled up, with the true turns still asked for and counted twice: only the surroundings give them. A fifth of the windows have a side cut off, as at the end of a scan.
- **Windows that serve again.** `--serve K` uses each window drawn in K steps, 8 steps apart, turned or mirrored another way each time, for machines whose cores draw more slowly than the card learns.

## Does the window help?

`bignet window` scores the same middle 96^3 voxels, on scrolls not seen, in windows of growing side round them: as they are, made unreadable in a ball, and at the most crushed places. A net is only itself at the side it was trained at (a small one trained at 64 fell from 1.00 to .65 next sheets right at 96), so nets are trained at each side
**with the same number of voxels a step and the same number of steps,** and each is run at its own side. `bignet far` keeps the net and changes what lies beyond R: another box, a smoothed copy, nothing.

## Memory and time of a training step

Batch 1, 16-bit storage. GB needed with nothing recomputed; the step's computed floor on a laptop's RTX 5080. Measured there: 512^3 .57 s (recomputing, 14.2 GB), 384^3 .22 s, the present cube net .07 s at 192^3 and .67 s at 384^3.

| | 384 | 512 | 640 | 768 |
|---|---|---|---|---|
| present cube net, made larger | 21.9, .46 s | 52, 1.3 s | 102, 3.1 s | 176, 6.9 s |
| **this net** | 8.5, .19 s | 20.5, .44 s | 41, .87 s | 72, 1.5 s |
| with a block at 1/2 | | 29, .52 s | | 101, 1.8 s |

768^3 plans to 31.9 GB with recomputing: too near the edge of a 32 GB card to count on.
`MCUDA_DRY=1 NWC_VRAM_CLAMP=0 NWC_VRAM=31000M out/bignet plan --side 768` prints such a line without touching the GPU. Test: `sh tests/bignet.sh`, CPU, 5 minutes.
