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

    python tools/realbox.py painter --best 9 DATA --jobs 6     # data/painter.tsv through vcbox.py's rule: the open raw scans, what is not open there as volcomp copies of q 2 or finer (needs out/ctbox)
    out/paint train --list data/painter.tsv --data DATA --out RUN --patch 96 --batch 8 --steps 40000 --lr 2e-4 --warm 1000 --save 1000 --threads 8

- **Data:** the list's boxes of 7.8 .. 10.5 um (`--um 7.8,10.5`; the default, 8 .. 10.5, leaves PHerc0172 out): 253 boxes of 384^3, 43 styles, 39 scrolls; 14 GB, mapped, so that less memory only means more reading. `--ranks 2` takes a third of it. `--um 2,2.6` for the 2.4 um painter later.
- **Memory on the card:** measured 1.4 GB at 4 x 64^3 and 8.4 GB at 4 x 128^3; so about 7 GB at 8 x 96^3.
- **Time** at 8 x 96^3: .46 s a step on an RTX 5060 Ti, so 40,000 steps in 5 hours; .15 s on an RTX 5090 beside a training net. Before that, on a laptop's RTX 5080 shared with other work: 64 ms a step at 4 x 64^3, 410 - 445 ms at 4 x 128^3, that is 16 - 20 million voxels a second.
- Stopped runs go on from `RUN/state.nwc` when the same command is given again. `RUN/painter.net` is the averaged net, all that use needs. `--stop MIN` ends in good order. `RUN/loss.tsv`: step, loss, loss in four
  bands from clean to noisy, gradient, ms a step, ms waited for data.

## Use

    out/paint SIMPLEDIR OUTDIR --net RUN/painter.net --style STYLE [--seed N] [--grey AIR,PAPYRUS] [--whole 1] [--steps 16]
    out/paint many JOBS.txt --net RUN/painter.net --whole 1      # a line a box: SIMPLEDIR OUTDIR STYLE SEED
    python tools/paintcheck.py check SIMPLEDIR OUTDIR [SIMPLEDIR OUTDIR ..]    # exit 1: throw the failing ones out

**Greys** of air and papyrus are read from the `grey` line the renderer writes, the same in every box of a scroll (fitted to boxes of six styles; the painter's own reading of single boxes scatters about it by some 10). `--grey` overrules it; a box without the line is guessed by itself, with a warning.
**Seed:** the scroll's own unless `--seed` is given, so that boxes of a scroll match.
**The check writes its answer into the painted box:** `checked ok` or `checked FAILED`. `cube` takes no painted box without `checked ok`. A gap between two sheets filled over more than 30 cells of 2^3 voxels fails: 12 painted boxes had at most 20; 24 x 24 voxels of one gap filled gave 76. A patch of 16 x 16 gave 6 and is missed.

**Lattice or whole.** Tiles of 128 overlap by 32, and small boxes pay for tiles that stick out: a box of 256^3 costs about 7 times its own volume. That is for painting stretches of a scroll that have to match. Boxes cut
out for training need no neighbours: `--whole 1` paints each as one tile (2.3 GB for 192 x 256 x 256).

**Cost,** at 8 steps of first order (the default was that until 27 December 2026; now 16 of second) on the shared laptop: with `--whole 1` 120 s a billion voxels in the net, 160 s in all, starting up included; on the lattice in small boxes 1050 s. At 160 s, 1000 training boxes of 256^3 (17 billion voxels)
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

**On crushed, broken scrolls** (25 December, same trial net, fitted styles, `make.sh`): 12 of 12 painted boxes of two scrolls pass the check, worst block .195 of a sheet's thickness (a sheet two voxels thick), at most 10 % of a block's seams closed. Told from 8 real boxes: .999 before painting, .992 after, **.911 after R** (.993 above, uncrushed). So crushing brought R nearer, and it is still not alike.

The last line of the table says that R does not make the two alike yet. Part of that is shape: the boxes are of a rolled scroll that nothing has crushed, with far more open air, against crushed real ones. Bright grains do not come out so far.

The check counts seams between sheets only (dips .3 to .75 of the way to the next sheet, by the labels). At first it also counted splits inside a sheet; the painter closes 1 - 3 % of those. For real boxes without labels it
finds sheets by itself, which is less sure.

## The real training (26 December 2026)

Settings of docs/runs-december.md, 9.6 um, 8 x 96^3 a step on a 5060 Ti (.47 s). Ended by hand at step 24,000 of 40,000: the loss had been flat since step 18,000 (.226, .207, .197, .191, .187 over each 4,000 steps from 4,000 on, .188 at the end), and the boxes' likeness had not come nearer from 10,000 to 20,000.

23 boxes of two crushed rolls (131, 132), solid places among them, each painted in the look of the scan it was fitted to:

| | unpainted | step 10,000, R 1.5 / 3 / .05 | step 10,000, R 1.2 / 0 / .02 | step 20,000, R 1.2 / 0 / .02 |
|---|---|---|---|---|
| pass `paintcheck.py` | | 20 of 23 | 23 of 23 | 23 of 23 |
| WSM v3 loses by the paint: next sheet, points | | 6.1 | .7 | -.1 +- 1.8 |
| one sheet over 1.15 mm, points | | 8.3 | 3.2 | 3.6 +- 1.2 |
| `likeness.py`, .5 = not told from real: picture | .87 | | .90 | .94 |
| shapes | .70 | | .69 | .69 |
| grain | .69 | | .80 | .83 |
| greys | .66 | | .72 | .71 |
| air | .87 | | .86 | .81 |
| `shapes.py`, solid places: a layer .1 mm on along the sheet (real .21) | .45 | | | .47 |
| .4 mm on (real .05) | .14 | | | .15 |
| closed holes a mm^3 (real 48) | 8 | | | 10 |

R: smoothing in voxels / steepness of the S curve / noise; `--rs 1.2 --rk 0 --rn .02` is the setting to use. The critic's figures, trained afresh, are in docs/critic.md.

**The critic's word on the same 23 boxes** (trained afresh for each set, on scans and rolls it had not seen; .5 = cannot tell them from real, unpainted .895, in solid places .917):

| | all places | gain, paired | solid places | gain, paired |
|---|---|---|---|---|
| step 10,000, R 1.5 / 3 / .05 | .849 | -.046 +- .023 | .802 | -.115 +- .066 |
| step 10,000, R 1.2 / 0 / .02 | .881 | -.014 +- .011 | .872 | -.045 +- .053 |
| step 20,000, R 1.2 / 0 / .02 | .903 | +.008 +- .007 | .904 | -.013 +- .058 |

Only the first set gains, by two errors, and it is the one that failed `paintcheck.py` on 3 of 23 boxes and cost v3 6 to 8 points. At the setting that keeps the labels true the painter brings nothing that can be measured, and training on from 10,000 to 20,000 did not help. The errors do not hold what another start of the critic would change. 2 of its 16 trainings never began to learn and were repeated, by a rule set after the first of them was seen; as they first stood, both mild sets would have looked like a success (.773 and .818). No net was trained on painted boxes. Nor are the two measures independent for the 10,000-step set at the mild setting: the critic had been told its `likeness.py` figures four hours before it set that rule. The reading does not rest on the rule: on the parts where every critic learned at the first try, the change is -.017 at 10,000 steps (3 parts) and +.023 at 20,000 (3 parts).

**The painter keeps the shapes it is given, so it cannot mend them.** R carries what is wider than a voxel or two through unchanged, and that is what gives our boxes away: lines that run four times too far, too few holes, piles too parallel. After painting all of it stands as before. That is R's purpose, since the labels must stay true. So the painter's turn comes when the critic can no longer tell the drawings from real boxes by their shape (`shapes.py`, and `critic.py` on the reduced picture), not before.

## The second painter (marks written 27 December 2026, 02:35 UTC, before a step of it)

**Why.** Our nets hold a sheet on our own drawing and lose it on the real picture of the same sheets (4.6 against 26.0 % wrong, docs/runs-december.md, "shape or look?"). The first painter hands everything wider than a voxel or two through unchanged,
so it could mend none of that. The user's decision: more weight on painting; the sheets may shift a little; it should fool the critic.

**What is new**

- *R much coarser:* s is drawn evenly in its logarithm from 1.2 to 10 voxels (.09 mm), one net for the whole range. One patch in eight gets no R at all.
- *The turn of the sheets as a second input:* cos and sin of 2 pi ph, and where they are known. For real boxes from WSM v3's reading, where its overlapping cubes agree; for ours from the labels. Left out for a quarter of the patches. It always grows outwards, in real boxes as in ours, so the net can tell the written side from the other.
  v3 only says where sheets lie in the painter's pictures; no unrolling net learns from it.
- *The noisy end counts more.* With even angles all that is wide is settled in the first of 8 steps, before the net has seen anything of it, and comes out as a mean. Every other patch now has 8 times the noise, and in use the noise falls by the same factor each step.
- *Patches of 128^3, eight a step.* The net is the same (26.9 M).
- *How coarse in use:* what breaks our nets lies between 40 and 160 um (docs/runs-december.md, "what in the look?"). A blur of s voxels leaves half of a wave of 5.3 s: at s 1.5, the first painter's, all of 80 to 160 um went through; at s 6 a twelfth of the waves of 160 um is left. So s 6 is where the choice begins.
- *The two levels of a scan, mended at step 7,000.* Air is the lower peak of its smoothed histogram, papyrus the middle of what is over half way. Before, air was the lowest .3 %, which for ten of the new reconstructions was the smeared rim of masked ground: 1 to 7 instead of 41 to 48. Masked ground (blocks of 4^3 that are 0 throughout, and those beside them) is out of it; a lone 0 is dark air.
  By this rule solid ground, smoothed by 6 voxels, lies at 1.07 of the way from air to papyrus (51 scans, four of five within 1.03 to 1.16). The drawing's own line `grey` names papyrus without a pore, and its solid ground lies at .87 by it: the painter was told that solid papyrus is a sixth too thin. Its papyrus now counts as .81 of the way.
- *Out of the data:* 20 of the 517 boxes, looked at one by one: the scroll's case, foam packing, bare air, a masked corner with nothing but noise.
- *Data:* `data/painter.tsv` with 12 boxes a scan, the newest reconstruction where there is one, no copy coded coarser than q 2. Boxes 1 to 9 of a scan train, 10 to 12 only judge.

**Seen on the way (step 15,000 of 45,000):** a solid real place, painted from its own R and turn, against itself.

| | real | s 2 | s 5 | s 10 |
|---|---|---|---|---|
| power at 19 to 178 um, four bands | 1 | .90 to 1.09 | .86 to .99 | .91 to 1.01 |
| a streak's likeness with itself 8 and 16 voxels on | .22, .20 | .21, .20 | .18, .14 | .14, .11 |
| layers over 45 degrees off the sheet (this one place) | 28 % | 23 % | 8 % | 7 % |

- *Steps:* 16 of second order (`--order 2`). By 8, 16, 32 steps of first order detail of 19 to 90 um has .5, .7, .8 of its power; by 12 and 16 of second order .9 to 1.0.
- *Layers over 45 degrees off the sheet, over ten solid real places, one a scroll (step 17,000):* real 14 %, painted 12 % at s 2 and 7 % at s 5; of the real places 72 % are found again at s 2, 26 % at s 5 (chance 2 and 4). At s 5 the blurred picture has only a weak hint of them, so where they lie is lost by the blur; that there are half as many is the painter's own failing. Our own drawing gives back the same shares of its own such places, 73 and 25 % (16 boxes of set B). How many the drawing has against real papyrus is not settled by these figures: here the sheet's direction comes from v3's reading on real boxes and from the labels on drawn ones, and the real places were picked for being solid.
- *Streaks break off too soon and layers follow the sheet too well where R is coarse.* Both get better with training so far (at s 5, step 9,000: .16, .12). The error by noise level is the same on the 40 most solid boxes as on all, so no noise level is taught too little for solid ground.

**How it is judged,** on rolls and boxes no painter was trained or tuned on; s = 3, 6, 10 and no R at all. Which s, how many steps and how firmly the turn is followed is chosen on tuning rolls, once, before the judging rolls are painted.

| | now | aim |
|---|---|---|
| a critic trained afresh on real and painted boxes, by the agent that owns it, all places | .895 unpainted | **.70 or lower** |
| `blurm-1` and `proof-1` on painted solid places, wrong %, equal turns, judged by the labels | 4 to 8 on drawings, 25 on real | near the real figure: over 15 |
| WSM v3 on the painted box against our labels, one sheet at 120 voxels, solid places | 2 to 3 % wrong | **at most 10 points more than on the drawing**, by its error |
| a gap filled or a sheet emptied, by `tools/paintsame.py`: the picture blurred again against the one it was painted from | | **no box over .002 mm3**; each fault planted by hand must fail |
| layers that lead off the sheet by over half a turn in 1.15 mm, random places, `fibreway.py`'s rule | real 43 %, drawing 8 % | towards the real figure, with the labels where v3 has the sheets |

- *Changed on 27 December 2026, 05:05 UTC, before a net had read a painted box of the judging rolls:* the planted faults were to show in v3's reading. They do not: a sheet added in an open gap or taken out over 1.2 mm showed at 2 of 7 places, for v3 counts on evenly past such a patch. The blurred picture shows them all: planted .004 mm3 and more, as painted .0001 and less; 66 boxes of 8 rolls painted at s 2 and 5: worst .0007. Those 66 are set B's, the judging rolls, and the line of .002 was drawn with them in view (the planted ones are of tuning roll 225). So that set B passes proves little; the training boxes, painted later, are the first fresh trial of the line.
- *Decided the same day:* practice boxes are painted at blurs of 19 to 38 um to begin with (s 2 to 4), the tuning on its own rolls decides, none over 58 um (s 6). At s 10 v3 loses 19 points and streaks fail.
- *Changed on 27 December 2026, 06:30 UTC (coordinator; with the first scores known):* the aim of .70 falls and no other number takes its place. Critics of 3,000 steps had not finished learning at s 5 (.70 to .89); after 7,000 they tell it from real by .97, like s 2 (.96, step 17,000). Every table from here on has critics of 7,000 steps. **What decides is the unrolling net alone.**
- *Before any tuning:* real boxes no painter trained on (ranks 10 to 12), painted from their own blurred picture and v3's turn at s 2 and 4, against themselves. If critics cannot tell those apart but do tell the painted drawings, the drawing gives us away: it is mended and the painter is not tuned.
- *What a painter keeps and what it does not add (step 30,000):* of solid ground in ten real places 36 % has hardly any visible layers, painted from its own blurred picture 34 % at s 2 and 35 % at s 4, four fifths of it at the same places. Our drawing has 7 %, painted 7 % at s 2 and s 5. Long thin light layers, as in Paris 4, come out as short dashes at both blurs.
- *What critics hold on to at s 5 (step 17,000; finished critics on covered boxes, `tools/cover.py`):* the detail inside papyrus between blurs of 1.5 and 6 voxels (widths at half height), so waves of about 3.4 to 14 voxels. Without anything finer than a blur of 3 solid places fall from .955 to .692, finer than 12 to .529. Not the finest detail alone (.915), and not its direction: grain turned by 90 degrees costs no more than grain flipped (.863, .827).
  *But a finished critic is confused by a cover it has never seen, so these falls are an order, not amounts.* A fresh critic, 7,000 steps on boxes without anything finer than 3 (part 1 of 4; its twin with the grain left in has not run yet): solid .808 +- .045, layered .937 +- .026, all .923 +- .029, against .957, .983 and .978 with the grain. In solid places the grain is worth about half of what tells the two kinds apart; elsewhere other things give ours away too. A painter with the right grain will not pass a fresh critic by that alone.
- *Each scan has a grain of its own, and the painter learns it late.* Share of power across the layers at waves of 3 to 2.5 voxels (.33: no direction): real .23 (PHerc0608p) to .66 (Paris 3), painted .33 to .46. Slope of painted on real over ten places, waves of 4 to 3, 3 to 2.5, 2.5 to 2 voxels: step 9,000 .03, -.02, -.01; 17,000 .25, .01, .01; 30,000 .45, .22, .06. 32 and 64 steps of painting instead of 16 change nothing, so it is the net and not the sampling. The loss falls by only 1 % per 1,000 steps meanwhile and does not show it.
- *So the training goes on after step 45,000,* where the cosine had brought the learning rate to nothing: to 90,000 on a cosine of that length, every fourth patch at noises about 1.2 (`--grain`), where waves of 2.5 to 7 voxels are settled. The net of step 45,000 is kept, and what is painted with it is not changed.
- *It learns, slowly (27 December 2026, ten solid places painted from their own picture at blur 4 voxels).* How far the painted grain follows the scan's own (slope, 1: wholly), by the length of the wave, and how steep the sheets' faces are beside the real ones':

  | step | 4 to 3 voxels | 3 to 2.5 | 2.5 to 2 | faces |
  |---|---|---|---|---|
  | 30,000 | .45 | .22 | .06 | .95 |
  | 45,000 | .44 | .26 | .08 | .92 |
  | 50,000 (`--grain 1.2` from 45,000 on) | .49 | .31 | .08 | .97 |
  | 55,000 | .50 | .35 | .08 | .97 |
  | 60,000 | .55 | .40 | .12 | |
  | 65,000 | .57 | .43 | .12 | |
  | 70,000 | .59 | .47 | .14 | |
  | 75,000 | .60 | .46 | .15 | |

  The error on boxes kept back does not show it (.44 to .50 all along). The finest waves first move at 60,000. From step 54,000 on PHerc1451 is left out (`--skip`: its 18 boxes give no patch any more, its number stays), since other nets are to be judged there.
  **Stopped at 76,200 of 90,000 steps** (27 December, 11:50 UTC) by the rule set before, no gain from one save to the next: the falling rate was at 6 % of its top, so little was still to come. The state of step 76,000 is kept and can go on.
- *What the painter has met of the scrolls that judge the nets:* ground of all 20 scrolls of the 40 real boxes, and in 14 of the boxes the very voxels (docs/runs-december.md). The ladder's five scrolls and PHerc0500P2 it has never met.
- *What counts as a wrong sheet:* the seams and the turn field, never the layers inside a sheet: those are meant to lead off. A shift of under half a sheet's spacing is allowed.
- *Not harder by damage:* where `blurm-1` fails more, v3 must not. A box on which both fail alike is spoilt, not realistic.
- **What decides in the end:** a net trained on painted boxes against the same net, steps and seed trained on drawn ones, on the real boxes outside the ladder (solid places, two traces) and on the ladder. Better by over two paired errors.

## Real boxes from the new reconstructions (27 December 2026)

`data/painter.tsv` is drawn anew. Of the scans of 7.9 to 10.5 um, 18 are read in their new reconstruction (vctomo), 17 of them for the first time: it holds more of what is really there (PHerc0814 against its own 2.4 um scan: .56 instead of .43 of the waves of 19 to 23 um, .86 instead of .77 of those of 27 to 31 um). The old versions of these scans are out of the list.

- **12 boxes a scan instead of 6.** Ranks 1 to 9 are for training. **Ranks 10 to 12 are only for judging:** critics read them, no painter trains on them.
- **Places by chance** (`tools/places.py`): over the scan's whole height below its reserved third, at most one box a stretch of 1024 voxels, taken if a quarter of it is papyrus (from now on: three tenths of what is not masked). So solid and loose ground come as often as the scrolls have them. The wrapped pieces and PHercMAN5 keep their 6 boxes picked by eye.
- **20 of the 517 boxes are struck out,** 10 for training and 10 for judging, found by looking at all of them: the scroll's case, foam packing, bare air, or a masked corner with noise. Case and foam are as bright as papyrus, so the share alone let them through. What finds them once the turns are read: v3 sure of its sheets in under a fifth of the box. The other rows keep rank and order, so some scans have gaps in their ranks: 402 boxes train, 95 judge.
- **Never a coarse copy:** `--best` takes a scan raw where it is open and else a volcomp copy of q 2 or finer; it refuses q 8. The new reconstructions are copies of q 2.
- Single voxels of 0 in gaps and rims (1 to 3 %) are the new reconstruction's own, not the outside of the scan.
- `tools/sections.py`, `packs.py` and `pressed.py` read the raw scans of rank 1 in this list; their figures so far are from the list before (9517a55) and its old scans.

## Not known yet

- Whether what the net draws inside sheets (fibres, layers) is right where the simple render is plain: R of a plain sheet is plainer than R of any real one. More noise in R is the dial for it.
- 2.4 um: nothing run; the plan is below.

## All scrolls there are (26 December 2026)

`data/painter.tsv` has boxes of 37 scrolls, every one that may be used: 46 have a 3D scan, out stay PHerc0332, the ladder's five, PHerc0500P2 and PHerc1218, kept as a test scroll, and since 27 December 2026 PHerc0608p, whose scan was never cleared for use (6 boxes until then; painters, critics and looks dealt before that day may have them). New are the wrapped pieces PHerc0525, 1482p, 1585p, 1592p, 1756p and cass94snumero (boxes only where there is no wrapping), PHercMAN5 with its bright filler (under a third of a box), and PHerc0172 in one reconstruction. Six boxes a scan, drawn by chance among the places that hold papyrus. Every scroll gives the same share of the training patches, whatever number of scans it has.

`tools/looks.py` gives each drawn box a look of its own: every scroll as often as any other, in half of the boxes the papyrus of one scan and the scanner of another.

## A painter at 2.4 um: what it would take (a plan, nothing run)

**It is needed for 9 scrolls, not for 39.** The new nets work at 2.4 um and get every coarser scan enlarged to that. So a look of an 8 to 10 um scanner is painted at 9.6 um, by the painter there is, and enlarged as a real scan would be;
that costs a 64th. Only what comes from a scanner of 2.2 to 2.4 um needs painting at 2.4 um. Of the scrolls that may be used, 9 have such a scan: PHerc0343P, 0846A, 1299, 1451, PHercMAN5, MANB, MANBp, Paris 3 and Paris 4 (two scans).
Papyrus of the other 30 under such a scanner (`SCROLL:SCANNER`) would be a guess: the net never saw them so fine.

| | |
|---|---|
| data | 10 scans. Six boxes of 384^3 each, as now: 60 boxes, 3.4 billion voxels, 3.4 GB raw. A box is .9 mm wide there, 6 to 10 sheets, so 12 a scan are better: 6.8 GB. All ten are open as raw scans; PHercMAN5's boxes have to be picked at level 0 |
| patch, batch | 4 x 128^3: .31 mm, about two sheets and the gap between them. 96^3 would be .23 mm, a sheet and a half. About 9 GB on the card (7.3 GB measured at 8 x 96^3) |
| steps | 40,000, the net from nothing or, cheaper to try first, from the 9.6 um painter's weights for 15,000 |
| time | 1.2 times as many voxels a step as now: about .55 s on a 5060 Ti, .18 s on a 5090 beside other work. 40,000 steps: 6 hours or 2 hours |
| painting, 8 steps | measured at 9.6 um, `--whole 1`, beside a training: 530 s a billion voxels on a 5060 Ti, 175 s on a 5090. A box of 1024^3 has 1.07 billion and does not fit as one tile; tiles of 256 cost 1.5 times the voxels: 14 minutes a box on a 5060 Ti, 5 on a 5090. 100 boxes: 24 hours or 8 |

**So the painting is what costs, not the training.** Ways out, cheapest first: only the share of boxes that a 2.4 um scanner is to have made (a quarter, say); 4 steps in place of 8, if the likeness holds; boxes of 512^3; a net taught to do
it in one or two steps, which is work of its own.

**Reckoned anew with the second painter (27 December 2026), a box of 1088^3 at 2.4 um for the winding net:**

| way | time a box on a 5090 | 200 boxes | what it gives |
|---|---|---|---|
| painted at 9.6 um (272^3) and enlarged, as a real coarse scan is | 5 s | 17 min, $.15 | the look of a scan of 8 to 10.5 um: all looks but ten |
| the same, and below 40 um the drawing's own detail at 2.4 um | 5 s and the mixing | the same | a stand-in for a 2.4 um scanner. What our nets slide on lies between 40 and 160 um, and that part is painted. Detail finer than 40 um is drawn, not real |
| a painter of its own at 2.4 um, 12 steps of second order, 27 tiles of 384^3 (1.19 times the voxels) | 5 min | 17 h, $8.50 | the real thing for the nine scrolls that have such a scan; its training is 2 to 4 hours more, $1 to $2 |

Measured: 370 to 405 s a billion voxels at 12 steps beside a training that takes half the card, so about 190 with the card alone; tiles of 256 on a box of 320^3 cost 3.7 times that. 384^3 takes some 11 GB. *So the 9.6 um painter is of use at 2.4 um, and first:* most looks need nothing else, and the mixture can be tried before anything is trained.

**To settle first:** how wide R smooths. 1.5 voxels are 14 um at 9.6 um and 3.6 um at 2.4. The renderer draws fibres and cells at 2.4 um itself, so with 1.5 voxels the painter would only add grain and must trust the drawn fibres; with 6 it would
draw the fibres anew. Training draws the width from 1.2 to 3 voxels; for 2.4 um that should be 1.2 to 8, and the likeness test on 24 boxes says which is best.
**The check** needs its lengths looked at: `paintcheck.py` measures blocks of 40 voxels and shifts of at most 7, and a sheet is some 20 to 40 voxels thick at 2.4 um. Until that is done it is to be run on boxes made four times coarser.
