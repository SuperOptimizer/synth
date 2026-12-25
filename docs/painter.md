# The painter

`src/paint.c`: a 3D diffusion net on nwc that gives a simple render the look of real CT. `tools/paintcheck.py`: the test that it moved no sheet. `tests/paint.sh`: both, on the CPU, without real data.

It has only been trained for minutes so far, to see that it learns. What is measured below comes from that net; the real training is the next step.

## How it works

**Training needs no labels and no pairs.** Real CT is reduced by a fixed operator R to a coarse picture, and the net learns to draw CT given R(CT) and the style. In use it gets R(simple render).

R: grey to 0 (air) .. 1 (papyrus) by the scan's own two levels; clipped (so bright grains leave no trace); smoothed by .8 voxels; an S curve of steepness k about the middle grey, which flattens the inside of
sheets and the air; smoothed by s voxels; a little noise. In use s = 1.5, k = 3, noise .05. In training s is drawn from 1.2 .. 3, k from 0 .. 6, noise from 0 .. .2, and gain, offset and a slow change of gain
at random. The net is told s, k and the noise, so they are dials in use: less blur keeps narrow gaps better, more noise leaves more to the net's imagination.

**Diffusion:** the net predicts v = cos(p) noise - sin(p) picture. Predicting the noise fails at the noisy end and predicting the picture is weak at the clean end; v is sound at both, which few steps need.
Sampling is DDIM without new noise.

**Net:** a U-Net on pairs of voxels (2 x 2 x 2 folded into channels), widths 64 128 192 256, two residual blocks a level, two convolutions at whole voxels at the end; 26.9 M parameters, no attention.
Each voxel's channels are normalised alone: no figure is taken over a tile, so a tile's answer does not depend on how it was cut.

**Style:** scroll and scanner are two separate inputs, each left out one time in ten, so that they can be mixed: `--style PHerc0125_20250821_L0`, `--style SCROLL:SCANNER`, `--style any`. `paint styles FILE` lists them.

**Neighbours match:** noise is a function of (seed, place in the scroll), and tiles lie on a lattice fixed in the scroll. A tile lying whole in two boxes gives the same bytes in both. Nearer the boxes' faces they nearly agree.

**The server's scans are coded with loss in cubes of 16^3,** and at the cubes' faces the grey jumps by about 2 more than elsewhere (a third more than between other neighbours, in every scan looked at). Voxels on such
faces do not count in the training loss, so the net does not learn to draw them. The real scans the unrolling nets are tested on do have them.

## Training

    python tools/realbox.py painter 6 DATA                          # data/painter.tsv through vcbox.py's rule
    out/paint train --list data/painter.tsv --data DATA --out RUN --patch 96 --batch 8 --steps 40000 --lr 2e-4 --warm 1000 --save 1000 --threads 8

- **Data:** the list's boxes of 8 .. 10.5 um: 211 boxes of 384^3, 36 styles, 31 scrolls; 12 GB, all held in memory. `--ranks 2` takes a third of it. `--um 2,2.6` for the 2.4 um painter later.
- **Memory on the card:** measured 1.4 GB at 4 x 64^3 and 8.4 GB at 4 x 128^3; so about 7 GB at 8 x 96^3.
- **Time:** measured on a laptop's RTX 5080 shared with other work: 64 ms a step at 4 x 64^3, 410 - 445 ms at 4 x 128^3, that is 16 - 20 million voxels a second. 40,000 steps of 8 x 96^3 (283 billion voxels) would take
  4 - 5 hours there. A desktop 5090 should need about half; that is an estimate, not a measurement.
- Stopped runs go on from `RUN/state.nwc` when the same command is given again. `RUN/painter.net` is the averaged net, all that use needs. `--stop MIN` ends in good order. `RUN/loss.tsv`: step, loss, loss in four
  bands from clean to noisy, gradient, ms a step, ms waited for data.

## Use

    out/paint SIMPLEDIR OUTDIR --net RUN/painter.net --style STYLE --seed N --grey 52,112 [--whole 1] [--steps 8]
    out/paint many JOBS.txt --net RUN/painter.net --grey 52,112 --whole 1      # a line a box: SIMPLEDIR OUTDIR STYLE SEED
    python tools/paintcheck.py check SIMPLEDIR OUTDIR [SIMPLEDIR OUTDIR ..]    # exit 1: throw the failing ones out

`--grey`: air and papyrus in the simple render, as this program reads them (52,112 fits the renderer's default look). It has to be the same for all boxes of a scroll; without it each box is guessed by itself, with a warning.

**Lattice or whole.** Tiles of 128 overlap by 32, and small boxes pay for tiles that stick out: a box of 256^3 costs about 7 times its own volume. That is for painting stretches of a scroll that have to match. Boxes cut
out for training need no neighbours: `--whole 1` paints each as one tile (2.3 GB for 192 x 256 x 256).

**Cost,** at 8 steps on the shared laptop: with `--whole 1` 120 s a billion voxels in the net, 160 s in all, starting up included; on the lattice in small boxes 1050 s. At 160 s, 1000 training boxes of 256^3 (17 billion voxels)
take 45 minutes. A whole PHerc0332-size scroll at 9.6 um (about 130 billion voxels) would take 6 hours and is not needed for training. So no distilled net is needed for now: 16 steps cost twice as much and are still affordable.

## What was seen

A net trained for about 6000 steps of 4 x 64^3 (seven minutes) on 35 boxes, one a style:

| | |
|---|---|
| loss (v, mean over the bands) | 1 -> .25; at 4 x 128^3 only 100 steps were run (.98 -> .71) |
| sheets moved, 8 real boxes not trained on, painted from their own R (s = 2) | all pass: worst block .020 of a sheet's thickness (a quarter is allowed), middle move .1 - .2 voxels |
| the same on 2 overlapping boxes of a full-size rolled, uncrushed scroll from `render` | s = 2: one box of the two fails, 12 % of the seams in one block closed (10 % allowed). s = 1.5: both pass, worst block .018, at most 2 % of a block's seams closed. s was set to 1.5 by these same two boxes, so other boxes have to confirm it |
| planted faults (half a sheet's shift in a corner, a sheet removed, a sheet added) | all caught, on stand-in boxes and on a rendered one |
| two boxes that overlap by 112 voxels, on the lattice | differ by .24 grey rms 48 voxels in (the picture's deviation: 42), 2.5 within 16 voxels of a face; the same bytes where tiles are shared whole (tested on the CPU) |
| pattern of the net's own cells | 3 % more or less edge at a period of 8 or 16 voxels; the codec's in real scans is 30 % |
| told from the real box of the same place by a linear classifier on 32^3 pieces (AUC, .5: not at all) | .97 at 8 steps, .87 at 16 |
| rendered box against real boxes | .997 before painting, .997 after, **.993 after R** |

The last line says that R does not make the two alike yet. Part of that is shape: the boxes are of a rolled scroll that nothing has crushed, with far more open air, against crushed real ones. It has to be measured again
on crushed scrolls with fitted styles before anyone relies on it. Bright grains do not come out so far.

The check counts seams between sheets only (dips .3 to .75 of the way to the next sheet, by the labels). At first it also counted splits inside a sheet; the painter closes 1 - 3 % of those. For real boxes without labels it
finds sheets by itself, which is less sure.

## Not known yet

- How far the look gets with the real training. The figures above are from minutes of it.
- Whether what the net draws inside sheets (fibres, layers) is right where the simple render is plain: R of a plain sheet is plainer than R of any real one. More noise in R is the dial for it.
- 2.4 um: nothing run.
