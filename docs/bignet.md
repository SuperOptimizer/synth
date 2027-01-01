# The large-window net (`src/bignet.c`)

A cube net that sees 512^3 voxels at once (4.9 mm at 9.6 um), or 768^3 on a larger card, and is trained and tested on whether it *needs* what it sees. Boxes, answers, scores and tile files are `src/cube.c`'s (which it includes); it learns from synthetic boxes alone.
**Trial done (25 December, below): start small and grow.** From random weights at 512^3 it got stuck; grown from a net trained at 128^3 it worked, and 256^3 (2.5 mm) did as well as 512^3 (4.9 mm). **Corrected the same night:** all nets with attention had a fault, at 512^3 a crippling one ([the way up died](#the-way-up-died)), so whether 4.9 mm is worth more than 2.5 is open again. Starting small stands: with the fault mended, a net begun at 512^3 sticks just the same.

- **The net.** 2^3 voxels made channels; 16, 64, 128, 192, 320 channels at 1/2 to 1/32, and at 1/2 only an input and an output convolution, since that level holds most of the memory. At the bottom either `--att 8` attention blocks over the whole window or `--rb N` plain residual blocks. At 512^3, 8 attention blocks take 47 ms forward, backward and update, 6 plain ones 23 ms and 9 35 ms (alone, RTX 5080 laptop, medians of 3 rounds); so 12 plain ones are the like of 8. `--dec 1,1,1,1` gives the fine level a block of its own.
- **Norm.** Each cell by its own channels. A group norm would tie every answer to the window's size.
- **Loss.** cube's, and phase differences 128, 256 and 384 voxels apart (512 in a window of 768), each distance a mean of its own, so that the many near pairs do not outweigh the few far ones.
- **Places that cannot be read.** 8 % of the training volume (`--hot`) lies in blobs, 16 to 80 voxels in half axis, that are blanked, blurred or filled up, with the true turns still asked for and counted twice: only the surroundings give them. A fifth of the windows have a side cut off, as at the end of a scan.
- **Windows that serve again.** `--serve K` uses each window drawn in K steps, 8 steps apart, turned or mirrored another way each time, for machines whose cores draw more slowly than the card learns.

## Does the window help?

`bignet window` scores the same middle 96^3 voxels, on scrolls not seen, in windows of growing side round them: as they are, made unreadable in a ball, and at the most crushed places. A net is only itself at the side it was trained at (a small one trained at 64 fell from 1.00 to .65 next sheets right at 96), so nets are trained at each side
**with the same number of voxels a step and the same number of steps,** and each is run at its own side. `bignet far` keeps the net and changes what lies beyond R: another box, a smoothed copy, nothing.

## The way up died

Found on 25 December from Adam's own averages in the trial's files, after the ink net and the cube net had shown the like: the way down and the attention learnt in every net, but at 512^3 the way up stood still. Share of the weights whose gradient lay under Adam's usual eps, 1e-8, %:

| | 128^3 | 256^3 | 128^3, then 256^3 | 512^3 | 512^3 going on | 512^3, a block at 1/2 | 128^3, then 512^3 | 512^3, plain blocks for attention |
|---|---|---|---|---|---|---|---|---|
| up to 1/16 (`up3`) | 0 | 0 | 0 | 1 | 7 | 2 | 0 | 0 |
| the block there (`d3`) | 0 | .7 | 0 | 32 | 50 | 37 | 25 | 0 |
| up to 1/8 (`up2`) | 0 | 0 | 0 | 56 | 60 | 65 | 6 | 0 |
| the block there (`d2`) | 0 | 0 | 0 | 12 | 21 | 26 | 0 | 0 |
| up to 1/4 (`up1`) | 0 | 0 | 0 | 41 | 36 | 43 | 0 | 0 |
| attention, its worst layer | 0 | 3.4 | 0 | .3 | 1.7 | 2.0 | .8 | - |
| the sum in front of `d3`: its size (its mean) | 9.8 (-8) | 13 (-12) | 12 (-10) | 27 (-14) | 32 (-18) | 34 (-22) | 22 (-19) | 3.5 (-1.5) |

What the attention blocks add grows with nothing to hold it, and there was no norm between them and the last layer: in the stuck net 1/32 left the attention at a size (rms) of 14, came up to 1/16 at 27 with a mean of -14, and met a way down of size .7. A silu passes next to nothing on from so far below zero, the way down's own findings drown in the sum, and the gradients fade until eps holds them. (Last row: one or two windows of training scrolls.) The sum lay below zero in the small nets as well: they did not stand still, but what they found at 1/32 may have come up through its phase map alone. The net with plain blocks at the bottom had none of it, and was the least stuck of the three that began at 512^3.

What that cost, by `bignet parts`: next sheets wrong with a part taken out (8 windows of the two unseen scrolls at 512^3, 16 at the smaller sides, every other one with unreadable blobs; the windows differ between the sides, so compare down a column, not across):

| | 128^3 | 128^3, then 256^3 | 128^3, then 512^3 | 512^3 | 512^3 going on |
|---|---|---|---|---|---|
| nothing taken out | .02 | .04 | .09 | .57 | .54 |
| the attention | .73 | .87 | .94 | .99 | 1.00 |
| the coarsest phase map (`p4`) | .73 | .89 | .94 | 1.00 | 1.00 |
| up to 1/16 | .16 | .23 | .17 | .57 | .54 |
| the way down's part at 1/16 | .03 | .04 | .11 | .57 | .54 |
| up to 1/8 | .34 | .18 | .21 | .57 | .54 |
| up to 1/4 | .03 | .05 | .10 | .58 | .54 |

In the two nets begun at 512^3 the whole way up was dead: all they said was the coarsest phase map. In the others it worked, but the way down's findings at 1/16 were drowned in every one. The attention was never the dead part. And in none did the turns need the levels at 1/4 and 1/2 (surfaces were not looked at).

The mend, on for every new net:
- **`--norms 5`:** each cell normalised by its own channels in front of every change of level on the way up (1), and behind the attention (4). A norm and a silu after the first layer (2) made no difference and costs 1.2 GB at 512^3. A net's `net.txt` says which it has; older files say nothing and have none.
- **`--eps 1e-15`** for Adam.
- **`--watch N`** writes `watch.tsv` every N steps: size and mean of the maps between all layers, and for every weight tensor the size of its gradient and itself, and the shares of it under 1e-7 and 1e-8. **`--flat .95`** stops a run (exit 4) whose turns' loss over 500 steps is still over .95 of a constant answer's, from 1,500 steps on.
- **`bignet parts NET LIST`** takes each part out in turn, the attention, each way up, each phase map, each block, each skip, and scores the rest. What costs nothing is dead, whatever its gradients say. It also prints where each map lies (size and mean) on two windows.

Short runs from random weights at 2.4 um (512^3, batch 1, six boxes, 850 steps, RTX 5080 laptop; means over the last 250 steps, two seeds; all arms of a seed see the same windows):

| | the turns' loss, of a constant answer's | the direction's loss |
|---|---|---|
| as it was | .96, .93 | .49, .29 |
| `--norms 1` | .81, .83 | .19, .18 |
| `--norms 3` | .81, .90 | .18, .15 |
| `--norms 5 --eps 1e-15` | .88, .83 | .17, .16 |

So the norms help from the start; which of them is best cannot be told from this. The fault itself takes longer to show. 3,000 steps, the same way, on an RTX 5060 Ti (6 boxes of 1152^3 from 3 rolls, 3 of them with pressed places):

| at step 3,000 | seed 1, mended | as it was | seed 2, mended | as it was |
|---|---|---|---|---|
| the block at 1/32 (`d4`), under 1e-8 (under 1e-7), % | 0 (17) | 13 (75) | 0 (12) | 22 (91) |
| the sum in front of it: size (mean) | 3.6 (.5) | 13 (-11) | 4.3 (.8) | 13 (-11) |
| the turns' loss, of a constant answer's, last 500 steps | .57 | .79 | .62 | .65 |
| the direction's loss | .15 | .20 | .15 | .24 |

The old net's block goes from about step 1,700 on. In the mended net everything keeps moving; the weakest are the first weights of the attention's feed-forward layers, of which up to 20 % lay under 1e-8 at one time in seed 1, 6 % in seed 2 and 8 % in a third run on the first six boxes. That is what `--eps 1e-15` is for.

**The trial's stuck arm once more** with the mend, the same 32 boxes, seed and settings, 4,000 steps on the laptop, beside three of the trial's nets on the same places of the two unseen scrolls (next sheets wrong, windows of the side each was trained at):

| | 12 hard places of scroll 32 | 7 fresh places |
|---|---|---|
| 512^3 from nothing, mended | .78 +- .04 | .47 +- .15 |
| 512^3 from nothing, the trial's | .78 +- .04 | .46 +- .13 |
| 128^3, then 512^3 | .14 +- .03 | .04 +- .04 |
| 128^3, then 256^3 | .10 +- .03 | .03 +- .03 |
| distance | .16 +- .01 | .04 +- .03 |

**So the mend does not cure the start.** The way up stayed alive to the end (no block over .1 % under 1e-8), the direction's loss is .06 against .32 and the turns' loss 15.8 against 16.7 over the last 500 steps, and still the net tells the sheets apart no better. By `bignet parts` it lives off its coarsest phase map: .51 wrong as it is, .99 without that map, .48 to .56 without any one of the finer parts. A falling loss and live gradients do not show that a net has learnt to count; the next sheets on unseen scrolls do. Why it sticks is open: this arm had batch 1 and 1,000 different windows, the one at 128^3 64,000.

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

- **From nothing at 512^3 it stuck:** 5,000 steps more changed nothing; from the 128^3 net's weights the same window worked. The dead way up is not the cause, or not the only one: mended, it sticks just the same (see above).
- **More surroundings help where nothing can be read:** 256^3 over 128^3 by .16 +- .06 in scroll 32's blanked places. From 256^3 to 512^3 nothing more was seen there, at equal steps and voxels; balls of 1.2 mm, 21 places, one run an arm. **Open again:** the net at 512^3 was losing its way up, the one at 256^3 was not.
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

Distance has .18. So 4.9 mm pays where sheets are fused over 2 mm and more, and where a blank covers all of the smaller window; elsewhere it did not, in a net that was ill (see above). In blanks over 2 mm both nets are far worse than distance: training had none much over 1.5 mm. A net that is to cross wide blanks has to be shown wide blanks (`--hotr`).

## The growing check (written down on 26 December 2026 before its start, about 04:35 UTC)

Does a net grow to 1024^3 at 2.4 um, and is the large window worth it? One RTX 5090, 5 hours at most; boxes of 1088^3, frayed, up to 22 from each of 8 rolls to train on, 12 from each of 2 others to be judged by. One learning rate's curve for all, seed 1, the mended net (`--norms 5 --eps 1e-15`) in every arm.

| | window | batch | steps |
|---|---|---|---|
| a, from random weights | 256^3 (.61 mm) | 32 | 3,000 |
| b, from a | 512^3 (1.23 mm) | 8 | to 8,000 |
| **big**, from b | 1024^3 (2.46 mm) | 1 | to 12,000 |
| **ctl**, from b | 512^3 | 8 | to 12,000 |

Passed if: 1. after each growth the next sheets are as right as before within 500 steps; 2. big beats ctl in unreadable places by more than twice the paired spread and is no worse in plain ones; 3. big gets worse when all outside its middle 512^3 is emptied; 4. it beats plain distance in crushed places; 5. it fits in 32 GB at .7 s a step or less.

- **Why it starts at 256^3 and not at 128^3 (.31 mm):** tried on the laptop first, batch 8, 3,000 steps from random weights, 3 boxes of one roll: on these boxes the net gets every next sheet right (1.00; distance .98), so it does learn to tell sheets apart from there. On the other roll it got .24 (distance .60): three boxes of one roll teach no more than that roll. The check has 8 rolls.
- **The gate:** a stuck net's loss falls too, so before b and again before big and ctl the net is scored on 16 windows of the two unseen rolls. It goes on if it gets no more next sheets wrong than distance does, or at most a quarter. (In the trial, on fresh places, nets that had learnt got .03 to .09 wrong, stuck ones .46 to .57.) Otherwise the check stops and keeps the net.
- **One repeat, added at 03:20 UTC on 26 December 2026, an hour before the start and before any of its nets existed:** if the gate says no after a, a trains once more for as long, on the same curve, to step 6,000, and the gate is asked again by the same marks. A second no ends the check. b then begins at 6,000 and still ends at 8,000. The net is scored the same way at 1,500, 3,000 and, if it repeats, 4,500 and 6,000, on the same places with distance beside it; only 3,000 and 6,000 decide. The slope is to tell whether steps were missing or something else. Beside each of these scores stands the same one on 16 boxes it was trained on, two of each roll: learnt by heart, or not learnt at all. It decides nothing.
  *Why:* six nets of this kind, trained that night to compare number formats (3,000 steps at 256^3 with batch 8, then 3,000 at 512^3 with batch 1; 16 boxes of 8 rolls, half of the boxes pressed), got .60 to .69 of the next sheets right on two rolls they had not seen. Distance got .87. Here a sees four times as many windows, from up to 176 boxes, but the same may happen. **So pass mark 4 is less likely than it was thought when it was written.** The marks stay as they are.
- **Afterwards**, beside every score: the places where the local spacing is over 30 % off the window's own mean, for net and distance alike (`window --uneven .3`); and the inner .38 mm with everything beyond .25, .5 and .75 mm of the middle emptied (`--empty 1 --mid 40`). The [cube nets lay turns down like a ruler](nets.md): they take one rate from the whole window. A net that does this fails in both.

### What came of it (26 December 2026, 04:21 to 07:16 UTC, 2 h 55 min)

142 training boxes of 8 rolls, 24 boxes of 2 others to be judged by; no stage had to be repeated. Seconds a step: .22 to .28 (256^3, batch 32), .44 (512^3, batch 8), .455 (1024^3, batch 1; .16 of it to make the window); 26.9 GB on the card at 1024^3.

Next sheets wrong, 16 places of the two unseen rolls, middle .92 mm, +- one error; in brackets pairs 64 voxels (154 um) apart that are over half a turn off:

| | 512^3 at 8,000 steps | **ctl**, 512^3 at 12,000 | **big**, 1024^3 at 12,000 | big less ctl, paired | plain distance |
|---|---|---|---|---|---|
| as it is | .062 +- .027 (.16) | .040 +- .021 (.07) | .050 +- .026 (.09) | +.010 +- .007 (+.022 +- .009) | .144 +- .039 (.59) |
| a ball of .61 mm radius blanked | .184 (.29) | .164 (.26) | .193 (.31) | +.029 +- .007 | .143 |
| ... blurred | .168 | .149 | .168 | +.019 +- .008 | .143 |
| ... gaps filled | .126 | .176 | .105 | -.071 +- .027 | .143 |
| a ball of 1 mm radius blanked | .956 (.77) | 1.000 (.82) | .352 (.52) | **-.648 +- .064** | .144 (.59) |
| ... blurred | .938 | .965 | .328 | **-.637 +- .082** | .144 |
| ... gaps filled | .573 | .631 | .122 | **-.510 +- .061** | .144 |

Plain distance takes its normals and its spacing from the truth, blanked or not, so in blanked places it is no fair opponent.

**The five marks.**
1. *After each growth as good as before within 500 steps:* **held** from 256^3 to 512^3, **failed** from 512^3 to 1024^3: .55 of the next sheets right at first, .89 after 500 steps, .98 after 1,000, as before after 1,500.
2. *big beats ctl in unreadable places and is no worse in plain ones:* **half met.** In places 2 mm across, by ten times the error; there a window of 1.23 mm sees nothing else. In places 1.2 mm across only where the gaps are filled; blanked and blurred it is a little worse. In plain places it is a little worse too (at 64 voxels by 2.4 errors). Both saw as much papyrus, but big saw 4,000 windows and ctl 32,000.
3. *big gets worse when all outside its middle 512^3 is emptied:* **met for long ways** (64 voxels: .092 to .231, +.139 +- .042), not for the next sheet (+.000 +- .003). Emptied outside 768^3 it loses little (+.018 +- .012).
4. *It beats plain distance in crushed places:* **not answered here,** these boxes have next to none (but at 32 voxels .07 off against .28). On pressed boxes of newer rolls it fails: see below.
5. *32 GB, .7 s a step:* **met.**

The nets stayed sound: what comes up at each level kept its size from the first save to the last, and no level had dead weights.

**Looked at once more, 07:42 to 07:54 UTC.** Next sheets wrong; the sizes of the emptied part are the radius left:

| | places | ctl, 512^3 | big, 1024^3 | big less ctl | distance |
|---|---|---|---|---|---|
| where the spacing is over 30 % off the window's mean | 16 | .169 +- .096 | .214 +- .107 | +.044 +- .018 | .545 +- .052 |
| nearer to it | 16 | .008 +- .005 | .010 +- .007 | +.002 +- .004 | .048 +- .017 |
| strongly pressed boxes of new rolls (201 - 209) | 16 | .278 +- .147 | .300 +- .145 | +.022 +- .031 | .017 +- .006 |
| boxes of the same rolls with next to nothing pressed | 16 | .022 +- .015 | .009 +- .007 | -.013 +- .009 | .054 +- .027 |

| all beyond this emptied | .25 mm | .5 mm | .75 mm | nothing |
|---|---|---|---|---|
| big: next sheet, then 32 voxels | .24, .35 | .04, .07 | .04, .04 | .04, .03 |
| ctl | .03, .12 | .00, .01 | | .00, .01 (whole window, .61 mm) |

- The nets do not lay turns down like a ruler: where the spacing changes they are far better than distance (.17 and .21 wrong against .55). But a fifth wrong is still a lot.
- Which sheet is next they read within half a millimetre; ways of 32 voxels (77 um) use up to .75 mm.
- **A wider window does not mend pressed papyrus.** WSM v3 says the same from the other side: on three real boxes it holds a sheet over 1.15 mm as well with a window of 1.23 mm as with 2.46 mm (15.3 +- .6 and 13.6 +- .7 % wrong; docs/runs-december.md, "The view"). What is lacking there has to be learnt from how the boxes are drawn.

So the large window does what it is for, it carries the count across what cannot be read, and it buys nothing where the sheets can be seen.

## Pressed papyrus (26 December 2026)

**What the nets do there.** Two rolls of the newer, uneven kind (203, held back, and 201), 19 boxes: where less than a twentieth is pressed the 512^3 net gets .995 of the next sheets right (distance .972), where over half is, .77 (distance .90). On 72 boxes of roll 203 pressed by .5 to 1 the 256^3 net gets .33 +- .06 of them wrong, distance .01. It counts too few: .26, .61 and .82 turns for one in the three worst boxes; the labels there are right to .01 turn. In pressed places the dark line between two sheets is nearly gone, and what is left to count by is that the fibres run round the scroll in one layer and along it in the next. Its training boxes had no pressed places at all.

**`--way W`** (off by default; .5 to try): one head more, which only training uses, learns the way the fibres run in each cell, as a line in space (f f', six numbers): round the scroll on a sheet's inner side, along it on the outer. An answer that is not sure lies between the two, so no output more is needed for that. The truth is the scroll's axis laid into the sheet: against the drawing's own `uv` it is off by 5 to 7 degrees in the middle and by 14 to 20 in nine of ten places (three boxes of roll 203). No answer is asked within .06 of a sheet's middle, where the sheet lies across the axis, or at unreadable places. The log says in how many cells the answer lies nearer to the right layer's direction than to the other's: .5 is chance, .64 after 1,500 steps from random weights (256^3, batch 8, 9 boxes of one roll).

**What boxes with pressed places in training do (26 December, 07:16 to 07:42 UTC).** The 256^3 net from random weights, 3,000 steps of batch 32, 15 minutes on an RTX 5090, as the check's first stage; but its 99 boxes come from the newer rolls (201 - 215 without 203), 46 of them strongly pressed. Scored on the same 72 boxes of roll 203, which it has not seen; next to it once more with `--way .5`. One run each.

| next sheets wrong, share | every sheet alike | every box alike, less distance | over half a turn off at 32 voxels | turns counted for one |
|---|---|---|---|---|
| trained on the old rolls, none pressed | .328 +- .064 | | .231 +- .031 | .75 |
| **with pressed boxes** | **.049 +- .023** | -.006 +- .014 | .140 +- .022 | 1.02 |
| with pressed boxes, `--way .5` | .064 +- .028 | +.002 +- .016 | .122 +- .019 | .96 |
| plain distance | .009 +- .005 | 0 | .072 +- .013 | .96 |

So the net can learn pressed papyrus: six sevenths of its faults go in a quarter of an hour. It is not yet as good as distance: level with it when every box counts alike, worse by .040 +- .022 when every sheet does (a few boxes, the worst with .45 wrong), and by .068 +- .026 of the pairs 32 voxels apart. Of `--way` nothing can be said but that it is no great help: +.015 +- .011 at the next sheet, -.018 +- .015 at 32 voxels; its own answer was right in .66 of the cells at the end. **None of this is a word about real scrolls:** these boxes are the ones whose lines are too good, see below.

**Is that sign there in real scans?** `tools/solid.py`, by the picture alone, at 2.4 um: ten places of Paris 4 and Paris 3 (chunks of 1.23 mm drawn by seed, those with under 8 % air at 9.6 um; two more of Paris 3 fell out, as their sheets lie across the axis) beside 8 pressed boxes of roll 203 with under 10 % air. Measured only; no net trains on them.

| middle (least - most) | Paris 4, 6 | Paris 3, 4 | drawn, 8 |
|---|---|---|---|
| change of the fibres' direction from layer to layer, rms of log2 | .54 (.44 - .68) | .58 (.48 - .62) | .69 (.45 - 1.53) |
| change of the grey across the pile, greys | 7.5 (7 - 9) | 9 (5 - 12) | **16 (11 - 23)** |
| a pattern of lines goes on round the scroll for 120 um, over chance, 0 .. 1 | .17 (.06 - .22) | .14 (.02 - .21) | **.40 (.34 - .53)** |
| the same, 240 um | .03 | .02 | .17 |

So the sign is there, by a factor of about 1.7 (the drawn ones: 1.6 to 5). But **drawn solid papyrus is too easy:** its lines are twice as strong and run on through the whole box, while the real gaps are short lenses between leaves that wave and merge. One drawn roll and two real scrolls.

**The newest drawing (f5df962) on that measure, 26 December, 08:04 UTC.** The same 12 places of roll 203, pressed by .55 to .95, with the same looks and press, before and after; middles, and least to most:

| | real, 10 | before | f5df962 |
|---|---|---|---|
| air, share of the box at 9.6 um | under .08 (so chosen) | .10 (.00 - .50) | **.34 (.21 - .68)** |
| the pattern goes on, 120 um | .16 | .44 | .24 (.14 - .53) |
| 240 um | .03 | .21 | .06 (.00 - .45) |
| the fibres' change, log2 | .54 - .58 | .67 | .53 (.21 - 1.16) |
| the grey's change, greys | 8 | 18 | **17** |

The lines go on about as far as real ones now, but the leaves have come apart: gaps of 20 to 60 um, wide and black, where real solid papyrus has few and thin ones and is otherwise grey in grey. None of the 12 places is solid any more. `tools/faint.py` says the same at 9.6 um: no faint seams left (docs/runs-december.md).

**The gate before the full run's boxes are drawn.** Air is read on fully pressed places only: 12 of at least 3 rolls, picked by the crushed sheets alone and not by any picture: `press` 1, and under 1 % of the place in gaps over 40 um, the least that `tools/presslist.py` lets pressing close (38 of 750 places in five rolls are such). Under .08 air in at least half of them. The rest on at least 16 strongly pressed boxes of at least 3 rolls, those 12 among them: the pattern after 120 um at .16 and after 240 um at .03, both within .05; the grey's change at 8, within 3; the fibres' at about .55 with no box over .7; faint seams by `tools/faint.py` as in real boxes (7 +- 2 %); and a critic's look beside it.

**The table above was unfair to the drawing's air.** All 12 of its places had gaps over 40 um in the crushed sheets themselves (.03 to .41 of the place, middle .16; .10 in gaps wider than that box's `press_gap`). On 12 fully pressed places of four rolls, the same for every drawing, middles:

| | wanted | f5df962 | 6e77c66 | d6ffff9 | c1c1561 |
|---|---|---|---|---|---|
| air at 9.6 um | under .08 in half | .16, none of 12 | .14, 2 of 12 | .09 (.04 - .16), 5 of 12 | .08 (.02 - .22), 5 of 12 |
| the pattern goes on, 120 um | .16 +- .05 | .11 | .11 | .21 | .21 |
| 240 um | .03 +- .05 | .01 | .02 | .06 | .03 |
| **the fibres' change, log2** | .55, none over .7 | .42 | **.15** | **.28** (.16 - .53) | .39 (.21 - 1.17), 2 over .7 |
| the grey's change, greys | 8 +- 3 | 15 | 11 | 13 | 15 |

What was furthest off before c1c1561 is the fibres' change, a sign of the sheets that every one of the ten real places shows.

**c1c1561 does not pass (26 December 2026, 12:05 UTC).** The rest of the gate, over those 12 places and 12 strongly pressed boxes more (rolls 203, 216, 222, by seed, `press` .5 to 1); the last column is the same places drawn once with `fibres 1.5` and `mottle .2` under every style. Lines and lumps are shares of the papyrus' grey less the air's.

| middle of 24 places | wanted | c1c1561 | with the two dials |
|---|---|---|---|
| the pattern goes on, 120 um | .16 +- .05 | .25 (.09 - .60) | .23 (.08 - .57) |
| 240 um | .03 +- .05 | .07 | .06 |
| the fibres' change | about .55, none over .7 | .45, 6 over | .59, 7 over |
| the grey's change | 8 +- 3 | 16.6 | 16.5 |
| lines, lumps | real .099, .057 | .105, .051 | .130, .037 |
| seams over .47, 36 boxes at 9.6 um | 7 +- 2 % | 7 +- 2 | 9 +- 3 |

- The 12 further boxes still hold open gaps (air .33 in the middle), so the 12 fully pressed places are the fairer reading of solid ground.
- The seams are met on these three rolls only: `drawnm-1`'s boxes, over more rolls, had 15 +- 3 % (docs/runs-december.md).
- **The two dials are not taken.** They bring the middle change to the real one with lines too strong and lumps too weak, and leave the spread.
- Four of the six places over .7 are all four with papyrus of PHerc1451, whose style had none of the newer dials and was filled up with `fibres 1.7` and no lumps. Without them the change is .41 and 2 of 20 lie over .7; this split was made after the numbers were seen. The styles have been completed since (9455b5a), and the gate has not been asked again: not of that, nor of the straighter sheets (150f174).
- The critic's look was not done.

**Asked again on 27 December 2026: nearer, and still not passed.** The same 12 fully pressed places of rolls 201, 204, 207 and 210, now with the finer waves and the leaning slits (docs/design.md) and the looks at 2.4 um fitted again (docs/style-measured.md):

| middle of 12 places (least - most) | wanted | looks as before | fitted again, `fibres` free | **fitted again, `fibres` set (landed)** |
|---|---|---|---|---|
| places with air under .08 | 6 of 12 | 12 | 9 | **8** |
| the pattern goes on, 120 um | .16 +- .05 | .16 | .16 | **.12** (.10 - .24) |
| 240 um | .03 +- .05 | .07 | .02 | **.02** |
| the fibres' change | about .55, none over .7 | .41 | .24 | **.49** (.29 - .75), **one over .7** |
| the grey's change | 8 +- 3 | 9.6 | 11.3 | **11.1** (7.7 - 22) |

- The first column was drawn with the old waves and slits, the other two with the new.
- The place with 22 greys has the look of MANBp, which is left out of sets; without it the grey's change is 10.6. The one over .7 (.75) has that of MANB.
- Seven real boxes, one a scan and not picked for being solid, have a fibres' change of .30 to .93, middle .61: the mark stands.
- **Not asked:** 16 boxes and more, the faint seams, the critic's look.
- By eye: the layers wave and part in lenses as real ones do. But real layers can be followed through the whole picture, while ours break up into strokes of a tenth of a millimetre or three.

## The full run: plan and price (26 December 2026, written before anything of it)

**Nothing of it starts before the drawing has passed the gate above,** and nothing of it is rented without a word. What it is for: a net that has seen only synthetic scrolls and follows the turns of a real one at 2.4 um in windows of 1024^3 (2.46 mm).

**Step times at 1024^3, batch 1, on the RTX 5090** (26 December, 07:54 to 08:09 UTC; two rounds of 100 steps an arm, arms in turn; the wait for data taken off):

| | weights, million | GB | s a step, round 1, 2 |
|---|---|---|---|
| last night's nwc (7e84689) | 30.1 | 25.6 | .40, .39 |
| nwc 4cada20, windows made faster | 30.1 | 21.5 | .29, .30 |
| **the same, bf16 maps** | 30.1 | 14.2 | **.25, .26** |
| **1.5 times as wide**, `--w 8,16,96,192,288,480`, bf16 maps | 56.5 | 16.1 | **.35, .36** |
| twice as wide at the coarse end, `--w 8,16,64,256,384,640`, bf16 maps | 91.8 | 15.1 | .36, .36 |
| 30.1 million, bf16 maps, each window for two steps (`--keep 2`) | 30.1 | 14.2 | .25, .23 |

Without `--keep` every arm waited .34 to .45 s more for data, since each window served only 8 steps; at 24 steps, as in the check, the wait was .02 of .455 s. 20 cores make a window in about 5.3 s, so 24 steps of .26 s just keep pace. `--keep 2` saves next to nothing now that windows are cheap: it stays off. Memory is less than in the dry plans below because nwc is newer.

| stage | what | hours on one 5090 |
|---|---|---|
| 0 | 560 boxes of 1088^3: 35 rolls, 16 each, half with pressed places, 63 of 100 as a coarser scanner sees them; 80 GB. Rolls 203, 216, 222, 226 and 239 only to be judged by, 40 strongly pressed boxes of 576^3 each, in both kinds of look, so that 256^3 and 512^3 are asked about the same places | 1.6 |
| a | 256^3, batch 32, 6,000 steps from random weights; three arms: the net as it is, with `--way .5`, 1.5 times as wide | 1.3 |
| **gate P** | the 200 pressed places in both kinds of look, each roll a group, by equal turns (`tools/pressgate.py`): next sheets and pairs 32 voxels apart no worse than plain distance, error of the difference under .05; and **by itself the net counts .9 to 1.1 turns for one, in each kind of look apart** | .1 |
| b | the arm that passed, 512^3, batch 8, to 18,000 steps | 1.5 (wide 2.0) |
| **gate P again, gate R** | R: see below | .3 |
| c | 1024^3, batch 1, 24,000 steps more | 2.0 (wide 2.6) |
| | the check's scores once more: holes of .6 and 1 mm, uneven places, emptied surroundings, pressed boxes | 1.0 |
| | setting up; 1.6 GB of rolls to upload, .5 to 1 hour at tonight's speed | 1.0 |
| **sum** | | **8.8, or 9.9 wide: $7 or $7.50** at $.75 an hour; stop at $12 |

- **Which arm goes on:** the net as it is, unless another beats it at gate P by more than twice the paired error. `--way` stays an arm: it brought nothing certain on boxes whose lines give the turn away, and mended boxes will not have those.
- **If only the count misses, and by a hair** (1.10 to 1.15 in one kind of look alone, all else passed), the run stops and asks instead of ending; nobody answers in 45 minutes: it ends. A net that counts too few turns (under .9) does not pass and is not asked about.
- **The cheapest cure for a count that is off in one kind of look:** give both kinds as many windows. 63 of 100 boxes are coarse ones; seven of ten fine boxes written into the list twice make it 63 : 63. That costs nothing, needs no box drawn anew and no line of code, and the net is still told nothing of the kind. It is taken only if gate P asks, from the next stage on, and gate P is then asked again after 512^3. Not before, because the 1.11 below may go by itself: it stands after 3,000 steps of batch 8 on 15 boxes, two thirds of them coarse, begun from a net that knew only fine ones; stage a gives a net 8 times as many windows (6,000 steps of batch 32) of 560 boxes, from random weights. Longer training is therefore in the plan already. Whether equal windows do mend it has not been measured.
- **Gate R (agreed on 26 December 2026; docs/ladder.md has it, the ladder's own rule is not touched):** the 512^3 net sees 1.23 mm, which is all WSM v3 needs. So after b, and before the dear stage, the same question on real scrolls as in docs/runs-december.md, "The view": one sheet over 1.15 mm on `r3` to `r5`, equal turns, by fifths of the seam's grey too, for scoring only. v3 has 15 % wrong there, our 9.6 um nets 35 to 38. Up to 25 %: go on to c. Over 30 %: stop, a larger window will not mend it. Between: it is decided by hand. It costs a look at real boxes, and the marks stand here before any net exists.
- **The machine:** 32 GB on the card, 48 cores, 128 GB of memory, 200 GB of disk. The one of last night ends on 26 December at 19:52 UTC and has 41 GB of disk free; it will not do.

**What must be there first**

1. The drawing past its gate.
2. Rolls: 17 of the 40 were crushed by 07:53 UTC, all good by their own measure, not quite two an hour. So the 40 are there at about 20:00 UTC on 26 December. The crushing does not hang on the drawing and is no waste.
3. Boxes in the looks of 8 to 9.4 um scans, enlarged to 2.4 um: **built on 26 December,** see below. 63 of 100 boxes are to be of this kind.
4. A yes to the cost.

**The scripts are in `fullrun/`,** each with its use at its head: `setup.sh` (a fresh machine), `lists.sh` (the boxes), `run.sh` (everything from the boxes to the scores), `home.sh` (gate R, read at home), `dry.sh` (the whole small, on a laptop). Nothing private is in them: how the machine is reached and where things lie at home stands in a `home.env` that git leaves alone.

**The boxes follow the rolls.** `lists.sh ROLLS OUT` makes all lists from whatever rolls folder it is given: every roll there that `rolls.tsv` calls good, as many boxes from each. Each number is a variable, set to the plan's: `PRESSED` (.92; .5 until 26 December, 16:00 UTC) the share of strongly pressed boxes, `HARD` (.7,1; before .4,1) what strongly means: so are the boxes that `docs/style.md`'s table was measured on, `SHARE` (.63) coarser looks, `BOXES` (630, more than the 560 above, since the drawing stops when its time is up), `HELD` the rolls that are only judged by (or a file `held.txt` among the rolls). It needs no card and says what came out. So rolls crushed another way, flatter and with corners, need a new folder and nothing else; which of them are held back must be said if they have other numbers.

The run was rehearsed small on a laptop on 26 December (3 + 2 rolls, windows of 128, 192 and 256), and again after the lists had become a script of their own: drawing, three arms, both looks at gate P, growing twice and the scores ran through. So were its setting up in an empty folder (all but the Linux compiler and packages) and the answering of gate R from home, on made-up answers (22.4 and 25.0 % go on, 30.1 stops, 27.1, 30.0 and a failed reading ask) and once with the real `tools/hold.py` over three drawn boxes of the ladder's sizes: 231 s from the net's being ready to the answer. The rehearsals found faults: `--cell 4` beside a net of other widths reset them (now a net's own `net.txt` counts), and `pressgate.py` broke off when an arm failed against distance, which would have ended the run though another arm passed. `tests/fullrun.sh` now goes through every verdict of gate P and every answer to both gates, without a card.

**What would make me not start it, though all that is there:** the small 9.6 um net trained on the mended drawing (`drawnm-1`, docs/runs-december.md) is no better in real solid places than those before it, by the 5 points set there. It asks the same question for a few dollars less, and v3 shows that 1.2 mm at 9.6 um is enough for the answer.

**So it is, and the run does not start on this drawing (26 December 2026).** `drawnm-1` has 42 % wrong with equal turns in the most solid fifth of the real places; `redrawnm-1` 42, `old-1` 42, v3 16 (docs/runs-december.md). Only `rollsm-1`, which the new rolls had spoiled, was worse there (53). c1c1561 misses its own gate too. Another drawing needs both again: the gate above, and a small net that is 5 points better in solid places.

**What may be trained now without waste:** only what does not hang on the drawing. One question of that kind is left: does a net get stuck from nothing at 512^3 because its windows are too large or because it sees too few different ones (512^3, batch 1, from random weights, many windows against few; a 5060 Ti will do)? If it is the number, stage a can go. The width and `--way` do hang on it and wait. So does every box and every stage above.

**What the run cannot do.** One run an arm, so differences between arms rest on places, not on repeats. Its scores on drawn boxes say nothing about real scrolls; only gate R and the ladder do. Papyrus damaged in ways that nobody has drawn stays unseen. And the window earns its keep only in holes of 2 mm and more; how often real scrolls have those has not been counted.

## Boxes as a coarser scanner sees them (26 December 2026)

Every scan is brought to 2.4 um before a net of `--cell 4` sees it. Of the 46 scrolls on the server that day 17 had a scan of 2.2 to 2.4 um, 29 only coarser ones: 10 of 8.64 um, 9 of 9.362, 8 of 8.139, one each of 7.91 and 4.32. So 63 of 100 boxes of the full run are to look like an enlarged scan.

    python tools/looks24.py LIST DIR1                  # a look for each box: 63 of 100 of a scan of 7.9 to 9.4 um, the rest of 2.2 to 2.4; every scroll alike within its kind
    python tools/presslist.py DIR1/list.txt DIR2       # as ever
    python tools/coarse.py SCROLL.scr DIR2/list.txt    # draws and packs them, two at a time

`coarse.py` draws such a box twice: its labels at 2.4 um, and its picture at the scan's own voxel with that scan's look. `bignet enlarge` brings the picture to 2.4 um with the weights `bignet tiles --um` uses for a real scan (cubic, `src/up24.h`), rounded and with empty places as there. `see`, what can be told at a place, is the lower of the two voxels' (mean 215 of 255 instead of 239 on three pressed boxes).

- **The same way as in use:** `bignet enlarge --check` lays it beside the net's own way, which runs as a program on the card: 11 of 2.1 million voxels differ, by one grey (ties in rounding).
- **At the right place:** against the same boxes drawn straight at 2.4 um the enlarged picture is off by .07 of a 2.4 um voxel at most (4 boxes); the labels are the same bytes.
- **Size and time:** a box of 1088^3 takes 98 MB instead of 205; drawn and packed in 26 s instead of 24 on a laptop's RTX 5080.

- **From a scan's own voxel on, as in use:** three places of roll 203 drawn at 9.362 um and read by `bignet tiles --um 9.362 --at` (eight 256^3 windows each, the net of the table below): 99.95, 99.5 and 96.8 % of next sheets right.

**What a net does with them** (26 December, laptop). 72 places of roll 203, half of them strongly pressed, f5df962's drawing, drawn twice at the same places with the same press: in looks of 2.4 um scans, and in looks of coarser ones, enlarged. The 256^3 net trained with pressed boxes, all in looks of 2.4 um scans ("Pressed papyrus" above); and the same net after 3,000 steps more (batch 8, 7 to 9 minutes on an RTX 5080) on 15 boxes of 1088^3 of eight other rolls, all in fine looks, or the same places with 10 of the 15 enlarged. One run each. "Even": the net's answer in each window multiplied to as many turns as there are (`window --turns 1`), as distance has the spacing that fits best.

| | fine looks: next sheets wrong | even | turns for one | enlarged: next sheets wrong | even | turns for one |
|---|---|---|---|---|---|---|
| before | .017 +- .008 | .003 | 1.03 | **.054 +- .019** | .005 | .91 |
| 3,000 steps on fine looks | .003 +- .001 | .001 | 1.01 | **.105 +- .031** | .003 | .76 |
| **3,000 steps on both** | .007 +- .004 | .002 | 1.11 | **.007 +- .004** | .002 | 1.03 |
| plain distance | | .009 +- .005 | .96 | | .009 +- .004 | .96 |

- **Without enlarged boxes in training a net miscounts on enlarged scans, and more so the longer it trains on fine ones.** With them it does not, after 3,000 steps. It pays a little on fine looks: 1.11 turns for one there, and pairs 32 voxels apart .073 +- .017 wrong instead of .017.
- **What fails is the count, not the sheets:** made even, all three hold the sheets better than distance in both kinds of look (32 voxels apart .001 to .015 wrong, distance .07).
- **So gate P by even turns alone is a low bar on this drawing:** a net of 15 minutes passes it. Since 26 December it therefore asks for the count too, .9 to 1.1 turns for one in each kind of look (`tools/pressgate.py`, set before the run). By that mark the first net above passes, the second does not (.76), and the third would be asked about (1.11).

The boxes of the growing check had looks of coarser scans drawn at 2.4 um without this step, much sharper than any such scan, so its figures say nothing about enlarged ones. On 204 cubes of real coarse scans, enlarged, its two nets of 512^3 and 1024^3 found only .13 and .19 of the turns WSM v3 finds there (docs/runs-december.md, "does a net at 2.4 um see the sheets"): **the next long run has enlarged coarse looks in well over half of its boxes, 63 of 100 as planned or more, beside true fine ones.** Most of the contest's scrolls exist only as coarse scans.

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
- **`--fall S,F`:** a stage with a curve of its own: the rate rises over `--warmup` from step S, then falls from `--lr` to F of it at `--steps`, half a cosine. `0,.02` is the old curve and the default. The log's step line ends with the rate.
- **`mean OUT NET NET ..`:** the mean of several saves' weights. `net.nwc` is already a mean over about 1 / (1 - `--ema`) steps, 1,000 by default; this one reaches further back.
- **`sure`** learns, for papyrus 12 cells on, whether the net's own count is right (over half likely: sure), and counts unreadable places in full. The scores say of how many next sheets the net is sure, how many of these are right, and how many when plain distance speaks for the rest; `tiles --sure 1` multiplies the mask by it.
- **The wide look** (`--look 256`, off): 256^3 voxels of 19.2 um, 4.9 mm, about the window's middle, through a small way down of its own into tokens at their true places beside the window's. The box brings it as `wide.u8` and a line `wide N` in `box.txt`; the renderer does not write that yet, and `tiles` does not take such a net.
- **Loss on differences only:** no term knows a turn's number, only how far apart two cells are, in turns, up to one sign for the window.
- **`boxpack BOX OUT.syn`:** a box as one file, read by crops: labels exact (the turn to 1/512, the normals to about 2 degrees), the picture at volcomp's step `--q`. The turn is stored unwound, so a box that holds the winding's axis is refused. A frayed box of 1088^3 (one box, volcomp's step 1): 1.55 GB to 111 MB, the picture off by .80 grey rms; at step 2 the picture is 50 MB instead of 73, off by 1.19. That box was an easy one: 41 boxes in the styles of many scans, at step 1, took 100 to 550 MB, .29 GB on average, the noisy scans most. So 40 rolls of 22 boxes need some 250 GB, not 100. Reading a crop of 520^3 with its labels: .74 s on one thread.
- **`window --split 160,200`** adds rows for the pairs where the true way from one turn to the next is under 160 um (*pressed*: all three pressed boxes of the ladder lie there on average, 129 - 157), between, and over 200 (*loose*; the ladder's loose boxes: 173 - 177). It is fitted from the labels over cubes of .4 mm. In seven synthetic boxes of 1.4 to 2.6 mm it ran from 40 to 800 um; split at 140 and 180, plain distance got 34, 10 and 4 % of the next sheets wrong. `tools/bigscore.py` also gives the turns counted over the true ones: over 1, too many.
- **`window --turns 1`** adds the rows "net, even": the net's answer in each window multiplied so that pairs 32 voxels and over a turn apart add up to as many turns as there are. Plain distance is given the spacing that fits best, so this is the fair comparison of who holds the sheets; how far the count itself is off stands in "turns counted" of the plain rows. `tools/pressgate.py` reads both.
- **`window --uneven .3`** adds rows for the pairs where the local way from turn to turn is under 70 %, within, and over 130 % of the window's own mean; `tools/bigscore.py` puts the first and last together as *uneven*. **`--mid N`** scores the middle N cells alone, `--rad 0` leaves the unreadable places out.
- **`--near P`** (training; off): in a share P of the windows the scan is seen only within a random distance, `--nearr 250,0` um (0: up to half the window), of a random place. Beyond it lies nothing, or another box, by equal chance, and no label counts there. The net cannot take its rate from far away, it has to count. The other box comes from a slot no loader is at; with `--serve 1` there is none, and all is blank. Checked against the same windows without it: the scan and labels within are the same, nothing beyond is learnt. A new net then begins with small random biases in its first layer: with none, an empty cell is 0 at every level, each norm on the way multiplies its gradient by up to 316, and the first step's was no number. Tried once, small (RTX 5080 laptop, 256^3, batch 8, 3,000 steps, 3 boxes of one roll, one seed; 15 windows of each roll): on the other roll .58 of the next sheets wrong with `--near .5 --nearr 120,0`, .53 without (difference .05 +- .11), on its own roll none either way. That says no more than that it does no plain harm.
- **Seen on the way, not mended:** empty cells (cut sides, air) make the same spikes in ordinary runs, only rarer. After step 300, .3 to 3 % of the steps had a gradient over five times the median one in nine runs, 4 and 7 % in the trial's net begun at 512^3 and its mended repeat, the largest there some 900 times the median. Every step's gradient is scaled to length 1, so in those steps few cells steer the net. What that costs is not known. At the start the same: steps 2 to 8 of a run at 256^3 had 170 to 860, with the random biases (and `--near .5`) 7 to 10.
- **`--inb V`** (off): the same random biases, of size V, for any new net. **Tried against the spikes, and no cure** (26 December 2026; an RTX 5080 laptop, 256^3, batch 8, 3,000 steps, three boxes of one roll, two seeds each):

  | | largest gradient, steps 2 - 20 | steps over 5 times the median, after step 300 | the largest there, in medians | whole loss, last 500 steps | next sheets right on another roll |
  |---|---|---|---|---|---|
  | none | 856, 1,780 | .7, .6 % | 31, 11 | .544, .534 | .37, .34 |
  | `--inb .1` | 10, 14 | .9, 1.0 % | 22, 46 | .551, .577 | .41, .42 |

  The biases calm the first steps and nothing after them. So the later spikes have another cause; most fall in the last thousand steps. They do little harm that can be seen: in no run was the turns' loss of the 20 steps after a spike higher than of the 20 before by twice its error. The other roll's score is higher in both seeds, but two seeds do not settle that, and distance alone gets .70 on the same places. It stays off, but for `--near`, whose first steps cannot do without it.
- **`tiles --at PLACES`** gives one tile about each place of a list, in the middle of a window of its own, instead of a grid (`tools/hold.py`, gate R).
- **`tiles --um U`** takes a scan of any voxel: up to 2.4 um by the cubic of `src/up24.h` (the same file as in max), the answer back to the scan's cells of 2 voxels, all on the card. For a 2.4 um scan the tables count in half cells, as `wsm tiles`' readers do.

Memory and the step's computed floor on a laptop's RTX 5080 (a dry plan for a 32 GB card; a 5090 took .47 of that floor in the trial):

| | 256^3, batch 32 | 512^3, batch 8 | 1024^3 | 1024^3 and the wide look |
|---|---|---|---|---|
| the step, GB | 12.4 | 25.2 | 27.2 | 28.4 |
| floor, s | .27 | .54 | .56 | .62 |

Room for a larger net at 1024^3, batch 1: dry plans for a 32 GB card, nothing run (26 December 2026, nwc 7e84689; the floor again a laptop's RTX 5080). *bf16 maps*: `NWC_STORE_BF16=40`, which has passed [its rule](formats.md).

| | weights, million | GB, floor | with bf16 maps |
|---|---|---|---|
| as it is: channels 8 16 64 128 192 320 | 30.1 | 25.6, .58 s | 17.3, .43 s |
| `--w 8,16,96,192,288,480` | 56.5 | 30.1, .83 s | 19.7, .65 s |
| `--w 8,16,64,256,384,640` | 91.8 | 28.7, .84 s | 18.7, .67 s |
| `--w 8,16,128,256,384,640` | 93.3 | recomputes, 1.17 s | 21.6, .94 s |
| twice the blocks: `--enc 0,0,2,4,4,4 --dec 0,0,2,2,2` | 50.3 | recomputes, .85 s | 23.3, .63 s |
| a block at 1/4 each way: `--enc 0,1,1,2,2,2 --dec 0,0,1,1,1` | 30.2 | | 21.3, .48 s |

Measured on the same laptop (6 boxes, one run of 150 steps each, times from its last 50):

| | a step | waiting for the loader | making the windows | the rest, the net |
|---|---|---|---|---|
| 256^3, batch 8 | .342 s | .164 | .067 | .11 |
| 512^3, batch 2 | .430 s | .074 | .136 | .22 |

So the windows cost over half as much as the net. **Since 25 December 2026** (nwc from 750924c on; the picture held as bytes between the passes; the same windows to the last bit) making them takes a fifth of that: on an RTX 5060 Ti at 512^3, batch 1, the kernels 14 ms instead of 66, the whole step .134 s instead of .200, and at 1024^3 their program needs 5.5 GB of memory instead of 22.7. **`--keep N`** makes one only every Nth step and turns it on the card for the others (two axes swapped, one mirrored; labels exact): at 512^3, batch 2, `--keep 3` took .24 s a step instead of .43 (two runs each, .237 - .247 and .427 - .435; windows .05 instead of .13, the loader never waited for). What it costs in learning has not been tried; it is off. Two cures were tried and left out: the loader putting a crop's axes in order (the gather stayed at 37 ms, 40 before), and fewer random fields and bounds (.11 s, but the test's toy net learnt worse with two seeds of two: next sheets right .78 and .84, against 1.00 and .97; not explained). 1024^3 has not been timed: it does not fit the laptop.

Test: `sh tests/bignet24.sh`, CPU, 4 minutes.

## Boxes from real unwraps, and a folder that fills (26 December 2026)

Until now this net saw drawn scrolls only. The user has lifted that for unwraps that exist already. Drawn boxes join the same net later.

- **`--real 1`** lets in boxes whose `box.txt` says `real`. Without it they are refused as before, so no run on drawn scrolls can take one by mistake. A run on real scans also needs the next option.
- **`--forbidden FILE`** (or `FORBIDDEN` in the environment): the one file of places that no net may learn from: test scrolls, boxes nets are judged on, reserved regions, and which scans somebody has looked at. Without it `train --real 1` does not start, nor with one that is cut short. Every box is asked about by its lines `real`, `at`, `n` and `step`, also those that come while the run goes on and those of `--mix` and `--val`; one on forbidden ground ends the run, or is left out of a stream. A box labelled by WSM v3 (`place v3 ..`) must be free for that too. With the file, a drawn box must say whose looks it wears (`looks SCROLL SCROLL`, papyrus and scanner, or `looks none`). The columns are in src/forbid.h; the file itself names the scrolls of a running contest and is not in this repository. `bignet forbidden FILE USE < LINES` answers for places (`scroll scan z y x z y x`).
- **`train DIR OUT ..`** with a folder in place of the list (only `--cell 4`): another program puts boxes there while the run goes on, each made elsewhere and then renamed into it. The run starts at `--least 8` boxes. A box that has given `--uses 2` crops gets a file `done`, and may then be deleted. While no fresh box is there, the run goes on with used ones; every 50 steps it says how many crops came from those. All boxes must have one size.
- **`--mix L1,L2,L3 --mixs .3,.2`** beside such a stream: so many of the crops come from the boxes of each list, which stay where they are, packed or not, and need not have the size of the stream's. For drawn boxes among real ones, or for boxes with a teacher's labels; the run says every 50 steps how many crops came from each.
- **`--scanner P`** (0): of that share of the crops the picture is changed to what another scanner might have seen, before the usual looks: white noise, a blur of .5 to 6 voxels (1 to 14 um), halos at edges, and a random rising grey curve. The labels stay. The test holds that nothing is shifted by it (.12 voxels at most) and that the same seed gives the same picture. It costs about 2 s of one processor a crop of 612^3, so such crops, like those of a stream, are made beside the slots and only copied in: loaders never wait for a slot with their hands empty.
- **`--each 1`** also prints every box's own score (`each STEP BOX ..`), so that a score of several scrolls can be taken apart. 16 boxes at most.
- **A net reads windows of the side it learnt with.** One of 256^3 read in windows of 512^3 counted a third of the turns (.35 kept; 57 % of pairs 32 cells apart wrong), and .97 with 17 % wrong on the same boxes in its own windows. A score at another side says nothing about the net.
- **`src/meshbox.c`** makes such a box from a scan's voxels and surfaces with counted turns. On a ray from sheet to sheet along the normal the turn is shared out evenly, if the two sheets are one turn apart. Where surfaces contradict each other, a way holds much more papyrus than one sheet, or no sheet follows, `see` is 0.

`tests/meshbox_check.py` holds it against a drawn box (.9 mm, 13 turns, partly pressed), whose labels are exact:

| the surface | papyrus with a turn | on a wrong turn | error of the rest, turns |
|---|---|---|---|
| on its sheet | .98 | .000 | .019 |
| 12 +- 12 um off | .92 | .000 | .14 |
| 25 +- 10 um off | .96 | .000 | .12 |
| +- 12 um off, 15 % of it missing | .65 | .000 | .11 |
| 25 +- 10 um off, each place moved to where the grey stands out (`--snap 14`) | .96 | **.067** | .18 |

Moving each place by itself (`--snap`) puts papyrus on the next sheet, so it is off; `--off V` moves all surfaces of a source by one distance, which `--measure 1` helps to find. `--clear F` leaves out what lies farther than F of a turn from a sheet, the ground halfway between two, where nothing shows which turn it belongs to. This is one box of one scroll: it shows that labels follow the surfaces, not that a given unwrap is right.
