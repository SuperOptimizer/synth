# The critic

`src/critic.c`: a small 3D net that says of every place of a CT box whether it is real papyrus or one of our drawings. `tools/critic.py`: its lists, scores with errors, and the pictures of the worst places.

It is there for three things: a **map** of what looks false, so that the drawing's next fault can be picked by looking; a **score** to follow from version to version; later perhaps the painter's opponent.
What decides whether a drawing is good stays the ladder (docs/ladder.md): a net trained on it and scored on real boxes. A critic that is fooled proves nothing about that.

The critic sees real CT, like the painter. **No unrolling net may ever learn from it, or start from its weights.**

## How it works

- **One answer a place.** The answer hangs on a cube round the place and on nothing else: .43 mm (45 voxels of 9.6 um) for the small net, 1.8 mm for the large one, which reads the box at 19.2 um. No layer takes a figure over a tile. `critic selftest` checks the reach on the net itself.
- **The same way in for both kinds.** Boxes of 384^3 at the scan's own voxel, ours drawn at that voxel too, in the style fitted to that scan. Cut at random places, turned, mirrored, and read at a random size (9.6 um +- 10 %, trilinear).
- **Only the organisers' raw scans.** The public copies are coded in cubes of 16^3, whose faces a net finds first.
- **Views** say by what: `ct` the picture; `shape` where papyrus is and where not, cut hard from the smoothed picture; `grain` the picture less its smoothed self, only where the whole cube is papyrus (.1 mm);
  `gap` whole sheets painted over with one grey, so that only the gaps and what hangs in them are seen; `body` those painted places alone, to compare `gap` with.
- **Never dead:** a norm in front of every layer, Adam's eps 1e-15, and the share of weights that no gradient reaches is printed at the end of every run.

## What must not decide, and what is done about it

| | guard |
|---|---|
| mean grey, contrast | each scan's own two levels made 0 and 1, by the same rule for both kinds; then gain, offset and a bent curve at random |
| scanner noise, sharpness | blur up to 1 voxel and noise of 3 to 15 % of the contrast, white or itself blurred, at random |
| how much of a place is papyrus | places are weighed so that both kinds count alike at every share of papyrus in the cube, in training and in the score |
| masks, box edges | a place counts only if its whole cube is in the box and off masked ground |
| voxel size, resampling | the same for both kinds, scan by scan |
| coder's faces, 16^3 | raw scans only |
| learning scans or rolls by heart | dealt into four parts by whole scrolls and whole rolls; each is judged by a net that saw nothing of it. The score on seen ones stands beside it |

## Fixed before any result was looked at (26 December 2026, 03:15 UTC)

**The score** is the mean over the four parts of the AUC on unseen places (.5: not told apart, 1: always). Its error: scans drawn anew 1000 times, a scan's real boxes and ours together, and our rolls drawn anew too (added 04:30 UTC, after the first score; it makes the error larger).
It is always given by a critic trained afresh on the version in question, with the same settings. An older critic on a newer drawing only says whether the old faults are gone.

**Tests of the guards,** real scans against real scans, dealt into two groups by chance:

1. *Nothing planted.* Must be .5 within two errors. This is the floor; three deals.
2. *Marks planted on one group:* another gain and offset (.8 and +22), noise of 4 greys, a blur, windows picked for much papyrus in one group and for little in the other. Without guards the critic must find them (over .8), else the test says nothing; with guards it may gain at most .05 over the same deal without marks. If it gains more, each mark is tried alone, and what cannot be guarded is named beside every score.
3. *A coder's steps between cubes of 16^3:* expected to be found with guards on. If so, that is why only raw scans may be used.

**The ceiling:** the real scans of one scanner setting (9.362 um, 113 keV) against those of another (8.640 um, 116 keV), scrolls in both groups being different ones. A drawing that is told from real scans no better than these two from each other is as good as this critic can say.

**What counts as an answer:** a version is told apart *by a cause* if that view's score lies over the ceiling of the same view by more than two errors of the difference. `gap` says something about what hangs in the gaps only as far as it beats `body`.

**Added later.** 03:25 UTC, before its result: 4. *Real volcomp coding* of one group, coded and decoded in memory as the public copies are (`--plant vc1`, `vc2`: step 1, 2). Where the score stays within .05 of the unplanted deal, scans that are open only as such copies may be used too.
04:45 UTC, after the first score: shares of papyrus are matched in steps of 5 % up to 95 % and then at 97, 99 and 99.9 % (they were matched in steps of 5 % throughout), and each score is given once more without the places over 95 % (`--share 0,.95`).

## Commands

    python tools/critic.py deal RUN/list --real REAL/*_r? --made OURS/*       # our folders are named SCAN_sROLL_N, drawn in that scan's style at its voxel; a roll goes with the scans of one part only (critic.py rolls)
    for k in 0 1 2 3; do out/critic train RUN/list --out RUN/$k --fold $k --steps 1500 --view ct; out/critic maps RUN/list RUN/maps --net RUN/$k/critic.net --fold $k; done
    python tools/critic.py score RUN; python tools/critic.py worst RUN OUT --by RUN-shape RUN-gap RUN-body RUN-grain
    python tools/critic.py inside --real REAL/*_r? --made OURS/*              # no net, some minutes: how uneven and how full of holes the inside of papyrus is, real beside ours
    sh tests/critic.sh                                                       # on the CPU, stand-in boxes, about four minutes

On an RTX 5060 Ti: 1500 steps of 32 x 64^3 in four minutes, 1.7 GB on the card; a map of a box of 384^3 in 1.5 s.

## First results, 9.6 um (26 December 2026, 04:35 UTC)

205 real boxes of 34 scans; 62 of ours, 4 rolls, drawn at d418291: before the uneven crush (f3e6f51), without litter in the gaps, with 31 fitted styles, 13 of which had far too little noise in the air. **The tests of the guards were not in yet when this was written down**, so .888 is not to be read as exact.

| | AUC |
|---|---|
| picture, .43 mm | **.888 +- .021**; by part .901 .902 .877 .872; on seen places .927 |
| under 60 % papyrus; 60 - 90 %; over 90 % | .78 - .83; .91; .95 - .96 |
| our boxes with press 0; to .3; .4 - 1 | .877; .876; .897 |

**What gives them away most is pressed papyrus.** 11 of the 20 places it is surest of lie in it. Ours is one even grey with long bright lines; real papyrus is full of dark slits and holes. In whole papyrus (over 95 % of the cube), median of 25 scans:

| | real | ours |
|---|---|---|
| voxels darker than half way to air | 6.4 % | 2.0 % |
| the darkest hundredth (air 0, papyrus 1) | .10 | .41 |
| unevenness: under 10 um, 10 - 19, 19 - 38, over 38 | .173 .155 .129 .153 | .142 .117 .098 .129 |
| cubes without one hole | .5 % | 11.6 % |

The other places are combs: five to nine sheets of one thickness side by side with one gap for over a millimetre. What each place lacks was judged by eye.

**A weak spot of the guard, since mended:** shares of papyrus were matched in steps of 5 %, and in the topmost step ours mostly had 100 %, real ones 95 to 99.
