# The critic

`src/critic.c`: a small 3D net that says of every place of a CT box whether it is real papyrus or one of our drawings. `tools/critic.py`: its lists, scores with errors, and the pictures of the worst places.
`tools/shapes.py`: what the shapes at a place are like, measured without any net, real beside ours: **the quick check of a drawing.** `tools/pressed.py`: how much of a scroll is pressed solid.

It is there for three things: a **map** of what looks false, so that the drawing's next fault can be picked by looking; a **score** to follow from version to version; later perhaps the painter's opponent.
What decides whether a drawing is good stays the ladder (docs/ladder.md): a net trained on it and scored on real boxes. A critic that is fooled proves nothing about that.

The critic sees real CT, like the painter. **No unrolling net may ever learn from it, or start from its weights.**

## Where it stands (paused 28 December 2026, 16:55 UTC)

**Settled**
- **Y2 is the drawing.** No leak of the turn into the greys on its 52 labelled boxes. Our two nets lose the sheet on 15.9 and 17.0 % of the touching ways, v3 on 1.3 %.
- A steady tilt of the layers at 150 is not taken: v3 loses 3.4 points more, 1.5 are allowed ("Where the layers lead off the sheet").
- A box drawn with labels and without is the same picture now (src/render.cu).

**Cut off, no result**
- *The tilt at 75:* 10 of 52 boxes drawn, no net has read it.
- *The refiner:* built and tested, no picture of it ever judged. Two starts were thrown away unread because the critics had learnt nothing. The third taught the critics alone for 657 of 2,500 steps (best scores .552 and .572, .5 is a guess) and is on the old boxes of Y2.
- *The second painter* as its rival: nothing read.
- *A roll of 3.9 million points:* the crush stands at step 179 of about 300 after some 3,230 s of the laptop's card, so 40 minutes are missed. Whether it ends without crossings is not known.

**Open:** real layers lead off their sheets more than ours do (middle .33 +- .08 against .17), and whether that is papyrus or the ruler.

**Next, when it goes on**
1. The refiner: the critics' lessons to 2,500 steps, 10,000 steps, then the judges below. About two and a half hours of the laptop's card up to the first judge.
2. The tilt at 75, one reading under the same rule. If it passes it is a candidate only: a spread of tilts from 0 to 75, half of the boxes at 0, against Y2 by two winding nets taught with the same steps, fewer wrong ways on real open boxes by two errors. Not priced yet.
3. The large roll from its saved step.

**Where things lie**
- *Branch `wip/tilt-and-lessons`:* the dial `askew_far` (src/render.cu, docs/style.md) and the stage `paint refine --teach` (src/refine.h, tests/refine.sh). The refiner's own test passes there; the whole suite has not been run on either. Where this page speaks of `--teach` or `askew_far`, it means that branch.
- *On the laptop, not in the repository,* in `out/` of the worktree `fray` (26 GB): the 52 drawn boxes with labels (`leak/D`, 1.8 GB), the readings, the tilted boxes, the refiner's training boxes and the measuring scripts (`RF`, 10.6 GB), 62 real boxes (`REAL4`, 5.1 GB), the rolls (`P` and `P2`, 3 GB), the large roll's save (`big`, .3 GB), all rules with their times and Y2's six critics (`TR`, 1 GB). The drawn boxes can be made again from the rolls and the styles, the real ones fetched again; the readings and the rules are the part to keep.

## How it works

- **One answer a place.** The answer hangs on a cube round the place and on nothing else: .43 mm (45 voxels of 9.6 um) for the small net, 1.8 mm for the large one, which reads the box at 19.2 um. No layer takes a figure over a tile. `critic selftest` checks the reach on the net itself.
- **The same way in for both kinds.** Boxes of 384^3 at the scan's own voxel, ours drawn at that voxel too, in the style fitted to that scan. Cut at random places, turned, mirrored, and read at a random size (9.6 um +- 10 %, trilinear).
- **Only the organisers' raw scans.** The public copies are coded in cubes of 16^3, whose faces a net finds first.
- **Views** say by what: `ct` the picture; `shape` where papyrus is and where not, cut hard from the smoothed picture; `grain` the picture less its smoothed self, only where the whole cube is papyrus (.1 mm);
  `gap` whole sheets painted over with one grey, so that only the gaps and what hangs in them are seen; `body` those painted places alone, to compare `gap` with;
  `coarse` what the painter is given, its R: this says what the painter cannot mend.
- **Never dead:** a norm in front of every layer, Adam's eps 1e-15, and the share of weights that no gradient reaches is printed at the end of every run.

## What must not decide, and what is done about it

| | guard |
|---|---|
| mean grey, contrast | the real scan's two levels made 0 and 1, for ours in its look too (until 26 December, 21:25 UTC, each kind's own: "A mistake found"); then gain, offset and a bent curve at random |
| scanner noise, sharpness | blur up to 1 voxel and noise of 3 to 15 % of the contrast, white or itself blurred, at random |
| how much of a place is papyrus | places are weighed so that both kinds count alike at every share of papyrus in the cube, in training and in the score; from 10 % on, emptier places say nothing of papyrus |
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

06:45 UTC, before its result: 5. *A guard that can fail.* The critics of test 1 never left the start (their loss stayed at .693), so their .484 proves less than it seems. Again, each started from the weights of a critic that has learned ours from real on the same parts (`--from`), and first with something planted that no guard hides: small shallow holes, 40 a mm^3, in one of the two groups (`--plant holes40`).
There it must reach .65, else the test says nothing and is given more holes until it does. Only then does .5 within two errors on the plain deal mean that these groups do not differ by anything a critic can learn from this many boxes.

**From 06:30 UTC on, the figure for the drawing is the score in solid places (over 95 % papyrus),** beside the overall one: there our unrolling nets hold a sheet in our boxes and lose it in real ones (docs/runs-december.md).

## Commands

The quick check, no net and no card, some 6 s a box; boxes of the same scans on both sides:

    python tools/shapes.py boxes OUT.tsv --real REAL/*_r? --made OURS/* --at .95,1.01     # solid places; without --at: from 10 % papyrus on
    python tools/shapes.py weigh OUT.tsv                                                   # each measure: real, ours, how well it alone tells them apart; then all together

Where the open ground lies and how flat the sheets run, on whole sections: `python tools/sections.py made OUT.tsv NAME=BOX --pics DIR`, a box of 128 layers at 19.2 um that holds the whole cross-section; `say` prints it beside the real ones of `data/ground-real.tsv`.

How much is solid: `python tools/pressed.py made OUT.tsv OURS/*`, to hold against the table below (`real` draws and measures the scans anew, some 20 minutes).

The critic:

    python tools/critic.py deal RUN/list --real REAL/*_r? --made OURS/*       # our folders are named SCAN_sROLL_N, drawn in that scan's style at its voxel; a roll goes with the scans of one part only (critic.py rolls)
    for k in 0 1 2 3; do out/critic train RUN/list --out RUN/$k --fold $k --steps 1500 --view ct; out/critic maps RUN/list RUN/maps --net RUN/$k/critic.net --fold $k; done
    python tools/critic.py score RUN; python tools/critic.py worst RUN OUT --by RUN-shape RUN-gap RUN-body RUN-grain
    python tools/critic.py inside --real REAL/*_r? --made OURS/*              # no net, some minutes: how uneven and how full of holes the inside of papyrus is, real beside ours
    python tools/shapes.py measure RUN OUT.tsv; python tools/shapes.py why OUT.tsv WORST.tsv # the same measures at the places of a critic's maps, and what stands out at its worst places
    sh tests/critic.sh                                                       # on the CPU, stand-in boxes, about four minutes

Does a drawing mark its seams, and what gives ours away at which depth of the sheet (drawn boxes with labels, `render --labels 1`):

    out/critic train RUN/list --ask seam --out RUN/$k --fold $k --least .95 --steps 1500      # seam or joint; RUN/list holds drawn boxes only, their ph.f32 beside ct.u8
    python tools/critic.py seam RUN --by PRESS.tsv                                            # roll by roll, and by how faint the seam is drawn
    out/critic at LIST POINTS OUT.tsv --net RUN/$k/critic.net --greys GREYS                   # the same net at given places, of real boxes too
    out/critic depth LIST PIECES OUT.tsv --net NET --fold $k [--ask seam]; python tools/critic.py depth OUT.tsv ..   # the picture changed at one depth of the sheet at a time

On an RTX 5060 Ti: 1500 steps of 32 x 64^3 in four minutes, 1.7 GB on the card; a map of a box of 384^3 in 1.5 s.

What does a trained critic go by? (`tools/covers.py`; its head says what each cover is and what it cannot say)

    out/critic levels LIST D/greys.txt
    python tools/covers.py cut LIST $k D --greys D/greys.txt                                    # D/NAME.$k.list for every cover, `none` among them; 2 real and 2 of ours a scan
    for n in none fine mid shave dark greys pores crumbs gap edge flat shape; do
        out/critic score D/$n.$k.list --net NET --out D/ans/$n.$k.1.f32 --tests 96 --greys D/greys.txt; done     # NET: one that never saw part k
    python tools/covers.py say D --less greys

## Results, 9.6 um

### First set (26 December 2026, 04:35 UTC)

205 real boxes of 34 scans; 62 of ours, 4 rolls, drawn at d418291: before the uneven crush (f3e6f51), without litter in the gaps, with 31 fitted styles, 13 of which had far too little noise in the air. 
| | AUC |
|---|---|
| picture, .43 mm | **.888 +- .021**; by part .901 .902 .877 .872; on seen places .927 |
| without the places over 95 % papyrus | .857 +- .026 |
| **real against real, nothing planted** (first deal of three) | **.484 +- .028**; by part .446 .494 .484 .510 (these critics never left the start: see test 5 and *The guards again*) |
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

**Two mistakes, since mended.** 32 of the real boxes had the holder's wall, foam or glue in them, which no drawing has (`data/critic-leave.txt`); without them the score is .887, so they had not carried it. And shares of papyrus were matched in steps of 5 %, and in the topmost step ours mostly had 100 %, real ones 95 to 99; the second line of the table is without them.

### Solid places (06:40 UTC)

Over 95 % papyrus the same critics reach **.974 +- .016** (real against real .474 +- .050), from 10 to 95 % .860 +- .027. The measures of `shapes.py` there, .43 mm cubes, 7258 places in 184 boxes of 34 scans, first set; both ends of the AUC count:

| | real | ours | AUC |
|---|---|---|---|
| how alike a layer is .1 mm on along the sheet | .22 | .49 | .958 +- .014 |
| .2 mm on | .11 | .35 | .943 +- .017 |
| .4 mm on | .05 | .21 | .900 +- .027 |
| faces that stand across the sheets: ends, breaks | .28 | .16 | .078 +- .024 |
| how regularly it repeats from sheet to sheet | .02 | .10 | .893 +- .025 |
| how parallel all sheets lie, 0 to 1 | .36 | .59 | .853 +- .037 |
| closed holes a mm^3 | 52 | 15 | .169 +- .028 |
| lines bright (up) or dark (down) | -.22 | .10 | .678 +- .039 |
| sheets' thickness, um | 135 | 111 | .363 +- .027 |
| spread of greys, 10th to 90th of a hundred | .96 | .84 | .377 +- .087 |

**Our lines run about four times too far:** a layer of ours is as alike .4 mm on as a real one .1 mm on. All measures together tell .992, more than the critic. Width of gaps, spacing, slits, thin strands, bend and the share of fine grain hardly differ.
Over all places from 10 % papyrus on the order is nearly the same and weaker (.874 for the first, .967 for all); there our sheets are also a little too even: thickness varies by .65 against .78 (sd of the logarithm), gaps by .63 against .73, and they lie .128 mm apart against .143.

### New drawings, by the measures alone (08:05 UTC)

One roll (1013, new crush), one box in each of 33 styles, old drawing (first set), 4da5465 (slits, lines along fibres, single contacts) and f5df962 (seams that waver, stop and go on), each against the same real boxes, only on scans that all have. Errors: scans drawn anew; the difference between rolls is not in them.

| over 95 % papyrus, 7 scans | real | old | 4da5465 | f5df962 | AUC old | 4da5465 | f5df962 |
|---|---|---|---|---|---|---|---|
| alike .1 mm on | .25 | .51 | .38 | .29 | .98 | .86 | .60 +- .07 |
| alike .4 mm on | .05 | .21 | .12 | .07 | .93 | .73 | .57 +- .03 |
| closed holes a mm^3 | 47 | 13 | 44 | 66 | .13 | .45 | .66 +- .09 |
| breaks across the sheets | .27 | .16 | .18 | .22 | .05 | .09 | .25 +- .07 |
| parallel | .39 | .58 | .53 | .45 | .87 | .83 | .66 +- .08 |
| repeats from sheet to sheet | .03 | .11 | .07 | .06 | .89 | .82 | .73 +- .05 |
| brightest 2 % over the middle grey | .61 | .60 | .80 | .77 | .51 | .81 | .72 +- .18 |
| all measures together | | | | | .997 | .970 | .82 |

| from 10 % papyrus on, 31 scans | real | old | 4da5465 | f5df962 | AUC f5df962 |
|---|---|---|---|---|---|
| alike .1 mm on | .40 | .60 | .48 | .40 | .47 +- .04 |
| breaks | .15 | .07 | .10 | .13 | .50 +- .04 |
| parallel | .51 | .68 | .59 | .53 | .48 +- .04 |
| **brightest 2 %** | 1.03 | 1.02 | 1.35 | 1.41 | **.76 +- .05** |
| **lines bright (+) or dark (-)** | .08 | .16 | .33 | .37 | **.70 +- .03** |
| two ways at right angles in the sheet's plane | .155 | .104 | .181 | .117 | .33 +- .05 |

The lines' length is mended. The bright lines came in with 4da5465 and are the clearest fault left. The weave seen from the flat side is faint in real papyrus at 9.6 um (.12 to .16 where a clean weave gives .9), so it weighs little here.

### How much is pressed solid (09:05 UTC)

`tools/pressed.py`: 48 cubes of 1.2 mm a scan, drawn by seed anywhere inside the scroll's outline, 23 raw scans of 8.6 to 9.4 um; places of .43 mm; the holder's foam and slag left out by their evenness; reserved parts read at no level. Real figures as in boxes laid round points of the sheet, which is how `out/boxes` lays ours:

| share of places with .. papyrus | mean papyrus | over 80 % | over 90 % | over 95 % |
|---|---|---|---|---|
| **real, median of the scans** | .69 | .45 | **.22** | .09 |
| real, a sixth lie below, above | .66, .72 | .36, .52 | .13, .30 | .04, .16 |
| real, a place anywhere inside | .69 | .37 | .17 | .07 |
| ours, old crush, rolls 1001 - 1004 | .56 | .27 | .24 | .21 |
| ours, 4da5465, roll 1013 (new crush) | .51 | .14 | .065 | .029 |
| ours, f5df962, roll 1013 | .50 | .11 | .039 | .016 |

Whole scrolls lie between .07 (1447) and .35 (0846B), their mean papyrus between .61 and .77. The scores above match shares of papyrus and so do not show this: it has to be watched by itself. The real boxes of `data/painter.tsv` were laid where papyrus is all round and hold more (28 % over 90 %).

### Where the open ground lies, and how flat the sheets run (11:00 UTC)

`tools/sections.py`, on whole cross-sections at 19 um: one slab of 2.4 mm a scan at a height drawn by seed, 30 raw scans (`data/ground-real.tsv`), against two sections each of roll 1002 (old crush) and 1014 (new crush), drawn by f5df962 in the looks of 0125 / 0490B. The sheet shows them all at one scale: gaps blue from 80 um, green 160, orange 320, red 640.

![all sections at one scale](ground-sections.jpg)

**Real scrolls gather their open ground in a few places and are tight elsewhere; ours were loose evenly.**

| | real, median (a sixth of the scans below, above) | 1014 | 1002 |
|---|---|---|---|
| part of the section in gaps over 80 um | **.18** (.15, .22) | .31 / .38 | .37 / .45 |
| over 160 um | **.08** (.05, .12) | .15 / .19 | .17 / .25 |
| over 320 um | .023 (.013, .049) | .040 / .035 | .040 / .049 |
| of the ground over 160 um, part in the tenth of the 1.2 mm blocks that hold most (even: .1) | **.51** (.44, .61) | .35 / .28 | .30 / .23 |
| papyrus in the loosest tenth of the blocks | .45 (.38, .49) | .36 / .34 | .39 / .28 |
| in the fullest tenth | **.90** (.86, .95) | .79 / .72 | .68 / .65 |
| papyrus, inner third of the way out, outer third | .64, .71 | .62, .59 / .53, .53 | .60, .54 / .47, .45 |
| a gap of 80 um stays open along the sheet, mm: median, longest tenth | .7, 3.7 | 1.2, 4.6 / 1.5, 5.5 | .6, 3.0 / 1.2, 3.9 |
| part still open 1.2 mm along the axis | .15 (.09, .26) | .21 / .31 | .13 / .43 |
| **way along a sheet until it has turned by 15 degrees, mm: median** | **3.0** (2.2, 4.0) | 2.4 / 3.1 | 1.8 / 2.1 |
| the longest tenth | **8.4** (6.1, 12.0) | 4.8 / 6.5 | 3.9 / 5.5 |
| bend of the sheets, outer half, 1/mm | .17 (.15, .19) | .22 / .21 | .24 / .26 |
| part bent tighter than a circle of 2 mm | .12 (.09, .14) | .16 / .19 | .17 / .26 |
| shortest width over longest | .70 (.51, .78) | .87 / .73 | .77 / .60 |
| widths, mm | 37, 54 | 25, 29 / 21, 28 | 25, 33 / 20, 34 |

Real sheets run straight and turn at few sharp creases, which go as one line through dozens of sheets; rows of small gaps stand on those lines. Cracks cut obliquely through whole packs. Our old rolls bend everywhere a little.

Limits: one height a scan, two sections a roll. Gaps under 40 um are not seen. A round roll of 25 mm has a median way of 4.4 mm by itself, so the ways of small rolls are held against larger scrolls here. Left out: 0343P (a fragment, one of its scans mostly foam), MAN5 (half filler), Paris 4's scan of 23 March (it sees a disc of 20 mm). The rule against foam goes by evenness and takes a little truly solid papyrus with it, most in 0268. In the first ten scans papyrus rose more clearly from the core outward (.56 to .72) than in all thirty (.64 to .71), and scrolls differ much at the core.

### The guards again (09:00 UTC)

Real against real from learned weights (test 5):

| planted in one of the two groups | unseen, part by part | |
|---|---|---|
| nothing | .54 .44 .61 .60 | **.547 +- .046**, on seen boxes .694 |
| nothing, reduced on both sides | .44 .46 .59 .44 | .479 +- .042 |
| 40 holes a mm^3 | .53 .45 | |
| 160 | .53 | |
| 640 | .60 .48 | |
| every line smeared by 3 voxels (`smear3`) | .64 .60 | |
| by 5 voxels | **.95 .96** | |

The critic learns from this many boxes and finds a changed length of lines at once; to small sparse holes it is nearly blind. The kind of mark was changed on the way, from holes to smears, since holes went on being missed. So .5 on real against real rules out a difference like a smear of 5 voxels, not every small one.

### Reduced on both sides (07:00 UTC, first set)

What the painter is given (`--view coarse`), critics started from the first ones: **.931 +- .018**, over 95 % papyrus .990 +- .008; real against real, reduced, .479 +- .042. These critics had twice the training of the first ones (.888), so the two do not compare yet. What gives ours away is in what the painter is given: the drawing must mend it.

### The drawing with faint seams (c1c1561): what counts (written 11:45 UTC, two of four parts seen)

The 62 boxes of the first set drawn again: same rolls 1001 to 1004, same places, same scans' looks, only the drawing differs. Critics trained afresh on them, from the same weights as those of the old drawing (v0f plain, r1f reduced), in the same four parts and with the same 1500 steps. The rule for stuck critics stands: under .6 on *seen* boxes, again with the next seed.

- Solid places (over 95 % papyrus) are the figure for the drawing, given first; then all places. Plain and reduced view count the same.
- **The starting weights know the old drawing, not the new one, and the reduced critic was still learning when it stopped** (part 1: loss .69 to .64, seen .65). So a low score may be a critic that is not done. Every critic of the new drawing therefore trains 3000 steps more. If its score on seen boxes rises by over .02, the longer-trained score is the one that counts. The old drawing's critics get no more steps (seen .98 and .96), which can only make the gain look smaller.
- A gain counts if it is over two errors of the paired difference.

### The drawing with faint seams (c1c1561): scored (13:30 UTC)

Training longer raised the scores on seen boxes by far more than .02 (plain .906 to .960, reduced .680 to .810), so by the rule above the longer-trained critics count. The first figures flattered us.

| | old drawing | new, 1500 steps | **new, 4500 steps** | gain, paired | its four parts |
|---|---|---|---|---|---|
| solid places, plain | .989 +- .008 | .824 +- .068 | **.895 +- .040** | -.089 +- .025 | .854 .834 .928 .966 |
| solid places, reduced | .990 +- .008 | .519 +- .057 | **.580 +- .079** | -.407 +- .051 | .684 .497 .697 .442 |
| all places, plain | .940 +- .023 | .797 +- .031 | **.895 +- .020** | -.039 +- .019 | .912 .906 .884 .879 |
| all places, reduced | .931 +- .018 | .551 +- .064 | **.710 +- .043** | -.216 +- .029 | .765 .706 .730 .637 |

Every gain is at or over two errors, all places in the plain view only just. No critic was stuck by the rule (lowest on seen boxes .612).

**Does the reduced score stay near its floor (.48)? Over all places no: .71.** In solid places it is .58, and that is not settled: two parts lie at .69, two at .47, and the reduced critics were still learning when they stopped (loss falling to the last step, .81 on seen boxes against .96 of the old drawing's). It may still rise. So the mark for part B is not met. The next comparison gives both drawings the same 4500 steps.

**What gives it away now.** In loose ground the places both views are surest of are rows of thin sheets that keep an even distance over the whole window. *Measured afterwards, that is a tail and not the rule:* at .3 to .5 papyrus, over the same scans, gaps are 76 um wide (real 68), vary by .83 (.81), and the way from sheet to sheet by .48 (.47); only the regular repeat of the picture is still too strong, .094 (real .070, old drawing .155; ours less real +.026 +- .008). Of our loose places (.1 to .5 papyrus) 13 % +- 2 are more regular than 95 % of the real ones, of the old drawing's 37 %; roll 1001 has 21 %, 1003 7 %, and eight boxes hold half of them. In whole sections open ground is too little gathered (.51 of it in the fullest tenth of the blocks, ours .28 to .35), measured on rolls without the second press. **The worst places show what can be wrong, not how often it is: count before anything is changed for them.** In solid ground: a sheet can still be followed across the window, soft grey seams where real ones have few, small, black, sharp holes, and fibres that swirl where real ones cross straight. Shapes of solid places all together: .986 to .873; over all places nearly every shape now lies on the real figure, but for fibres one way (.097, real .137) and the brightest papyrus (1.11, real 1.00).

How much is pressed solid, these 62 boxes: mean .54, over 80/90/95 % .18/.07/.03 (real .68 and .44/.22/.08). The rolls are those of the old crush.

One real box is not what it is taken for: in PHercMANB_20260323_L2_r4 the solid places are a bright even body, not papyrus. It is one of 161 and lies on the real side of both drawings alike.

### Rolls pressed twice and the drawing of 26 December, afternoon (9b66387): what counts (written 17:25 UTC, before a box is drawn)

- **Boxes:** 62 as before, two for each of the 31 scans, laid by `out/boxes` with the roll's seed. Two rolls a part, and of the scan's two boxes one from each: 205 and 209, 202 and 206, 211 and 215, 208 and 212. They are the first two of each part, but for 201, 207 and 210, on which the drawing was tuned, and 204, on which it was tried at 2.4 um. The held-back ones (203, 216, 222, 226, 239) are never read. `tools/presslist.py` with its defaults, seed = the roll's.
- **Compared with** c1c1561 on rolls 1001 to 1004. Rolls and drawing change together, so a gain is that of both; if there is one worth splitting, the new drawing on the old boxes says which of the two it is.
- **Critics** begin from the same weights (v0-ct) and take 1500 and then 3000 steps, plain and reduced, on the same real boxes and parts.
- **To the end:** a view goes on in rounds of 3000 steps, both sets alike, until its mean score on *seen* boxes rises by less than .02 in a round, three more rounds at most. Only scores after the last round are given. If the seen score still rises then, that is said beside the figure.
- **Given first:** solid places (over 95 % papyrus), then loose ones (under half), then all. A gain or a loss counts from two errors of the difference on, scans drawn anew.
- The rule for stuck critics stands: under .6 on seen boxes, again with the next seed.
- What it goes by: every shape measure of the same places, ours less real by scan, with how often a fault occurs and not from the worst places alone.

*Not trained to the end (20:45 UTC).* Two of the eight critics had their first 1500 steps; the drawing is about to change (docs/runs-december.md: our nets do not see the sheets in solid real papyrus), so the rest would have judged what is replaced. No score of this set is given. The boxes stay, for the reading below.

### Where in the sheet does a drawn solid place give itself away? (what counts, written 20:55 UTC, before a net has answered)

Our unrolling nets find the sheets in our solid ground by something real ground does not have. A critic cannot say what they go by, but it can say at which depth of the sheet ours looks drawn.

- **How:** an answer hangs on .43 mm, about three sheets, so a map of answers cannot part a seam from the inside of a sheet. So the picture is changed at one depth at a time, the same way at every depth, and the critic is asked again. Depth from the exact labels (`ph`): eight bands of an eighth of a turn, 0 the sheet's middle where its two layers of fibres join, 4 the seam. `critic depth`.
- **Changed:** `grain`: the picture's fine part goes, the grey smoothed within the sheet's plane (sd 56 um) stays. `shade`: that smoothed grey is brought to the grey all round (sd 112 um), the fine part stays. `both`. `up`, `down`: brighter or darker by a tenth of papyrus less air. Each in one band, and in all at once. *Added 21:50 UTC, before a net has answered:* also in the three bands round the seam together, and in the three round the joint; a test showed that a mark three bands wide stays when only one of them is evened. The rule below is asked of both, one by one and together; it holds if both say so.
- **Critics:** the four of c1c1561 after 4500 steps, plain, each on scans and rolls it never saw. They come from the drawing before; beside them, for parts 0 and 1, the two begun on this one.
- **Pieces:** of the 62 boxes of 9b66387 the 37 in which a cube of 192 voxels has over a fifth of its places solid; one piece a box, chosen by the picture alone. Only places over 95 % papyrus in the unaltered picture count, the same ones for every change. c1c1561's own boxes have next to no solid ground (6 of 62 pieces over a twentieth), so they are not read.
- **Nothing to read** if these critics do not tell the places from real solid ones: AUC under .75.
- **They go by the seams** if the answer falls more when `both` is done round the seam (bands 3 to 5) than round the joint (7, 0, 1), by over two errors (rolls and scans drawn anew) and 1.5 times or more, and still does when each fall is divided by how much grey was changed. **By the inside** the other way round. **Depth does not matter** if the difference with two errors to either side stays within a third of the mean fall. Else open.
- *What it cannot say:* a changed band is itself something no papyrus has, at every depth alike; so only the differences between depths count. And what gives ours away to a critic need not be what our unrolling nets hold on to: that is asked of the nets themselves (docs/runs-december.md, "both ends of it").

*Answer (22:18 UTC): nothing to read.* On the solid places of 9b66387 the four finished critics score **.736 +- .057** (parts .55, .81, .87, .72), under the .75 set before. They learned the drawing before this one, on whose solid places they score .895. Two of the four are over the mark; to read only those would be to choose after looking. So the critics there are do not say which part of a solid sheet looks drawn; one trained on the drawing in question is needed.

### A mistake found: whose air and papyrus (26 December 2026, 21:25 UTC)

Every scan is brought to air 0 and papyrus 1 by two greys found in its boxes. They were found for each kind in its own boxes, "by the same rule for both". But the two greys hang on how solid the boxes are: in solid ones the papyrus found is greyer or brighter than in open ones, and where there is no air at all the rule parts papyrus from papyrus. The boxes of 9b66387 are far more solid than the real ones of a scan; their two greys came out 1.26 times as far apart as the real scan's on average, from .5 to 2.3 by scan. So ours was shown to a critic with another contrast than it has, mostly less.

- **Mended:** ours is read by the two greys of the real scan whose look it has: `critic`, `shapes.py boxes`, `critic.py inside`. The critics on 9b66387 had been stopped before a score was given.
- **The scores up to c1c1561 stand.** There the two greys lay 1.03 times as far apart as the real scan's on average (.71 to 1.57 for the middle eight of ten scans). The 15 scans whose greys agreed best score .890, the other 15 .912; no measure of the gap goes with the score (rank ties -.17 to +.05, p over .3).
- **What was wrong is what was told of 9b66387 by the measures.** Solid places, 30 scans, air to papyrus = 1:

| | real | ours, as told | ours, right | right, less real |
|---|---|---|---|---|
| the darkest 2 %, below the middle grey | .94 | .76 | 1.01 | +.07 +- .04 |
| the brightest 2 %, above it | .66 | .70 | **.90** | **+.24 +- .03** |
| spread, 10th to 90th | .94 | .85 | 1.09 | +.15 +- .04 |
| lines bright (up) or dark | -.22 | | +.06 | +.27 +- .03 |
| fibres all one way | .10 | | .15 | +.05 +- .01 |
| air in slits | .014 | | .006 | -.008 +- .001 |

**Solid ground of ours is too bright as a whole too.** Mean grey over .43 mm, solid places, by the levels the drawing itself is given (air to papyrus = 1): ours over real by +.09 +- .01 in the middle scan, in 27 of 30 scans. (The one far outlier, PHercMANB, has the bright even body there that is not papyrus.) Nine tenths of it is one shift of every tone (the darkest 2 % +.07, the middle +.075); the rest is the bright end (+.12 at the 90th percentile, +.17 at the 98th), which by the labels lies in the middles of the layers. All seams and joints together take .020 off the mean, so darker seams would not mend it. In the style files' terms solid places have a density of .627 where real ones have .562; by scan, with the factor each needs (.75 to 1.03): `data/solid-grey.tsv`.

**Ours does not lack the darkest tones; its bright lines are too bright.** That row alone tells ours from real in .91 +- .02 of all pairs of places, more than any other, as a shift of nearly every place: only 8 % lie beyond what one real place in twenty is.

### Seam or joint? A meter for the mark our drawing leaves (what counts, written 21:20 UTC, before a step is trained)

`critic train --ask seam`: a small net sees .43 mm of our own solid ground and says whether its middle lies at the seam between two sheets or at the joint between the two layers of one. Turned and mirrored at random, a seam and a joint have the same layers round them, so the layers alone cannot tell it: whatever it finds is a mark. It learns from drawings alone, and judges drawings; no unrolling net learns from it.

- **Tested by formula** (`tests/critic.sh`): two layers a sheet, fibres one way and across. With a faint dark line at the seam .998, with nothing .500.
- **Pieces:** the 37 of the reading above (9b66387, 9.6 um), places over 95 % papyrus, within .08 of a turn of a seam or a joint by the exact labels. **Two nets,** one learning from rolls 202, 205, 206, 209, the other from 208, 211, 212, 215, each judged on the other's rolls and scans; so all eight rolls are judged unseen. From random weights, 1500 steps or as many as one turn of the card holds, both alike.
- **The figure** is the AUC of a roll, its mean over the eight rolls, and its error by drawing the rolls anew, not the cubes.
- **No mark within .43 mm:** the figure with two errors on top stays under .55, *and* the nets can find one: the same training with a faint line planted must find it, else it only did not learn. **A mark:** with two errors off it is over .55. Over .60 so, two more turns say what it is: one pair of nets sees only the fine part, one only the reduced picture.
- **Real papyrus is the aim, not .5.** The two layers of a sheet were made as one, two sheets were only pressed together, so a real seam may differ from a real joint. The same nets are read at real seams and joints, in solid ground, as traced fibres outside the ladder give them. *Ours says too much* if its figure lies over the real one by more than two errors of the difference (rolls on one side, scans on the other) and by .05 at least.
- *What pulls the real figure towards .5:* a traced place may be called wrong (a trace that changes layer, a sheet folded back). How often is estimated from places that two traces call, and given beside it.
- *By how faint the seam is drawn* (asked for by the agent that draws, 21:20 UTC): the figure piece by piece against the box's own dial (`press`'s second figure, 0 to .25), and the line through them at 0, where the seam is drawn at nothing. If it stays over .55 there by two errors, the mark is something else than the seam's dark line.
- *What it cannot see:* a net that learned from drawings knows only our marks. One that only real papyrus has goes unseen; that would take a second net, trained on real seams.

**Result (22:47 UTC).** Error: rolls drawn anew for ours, scrolls for real.

| read at | seam or joint, AUC | places |
|---|---|---|
| ours, all unseen places | .546 +- .013 | 126,964 in 8 rolls (.49 to .60) |
| ours, places spread as the real ones | .558 +- .009 | 12,075 |
| real, solid by the traces (seam's grey over .47) | **.475 +- .009** | 3,465 in 18 scrolls |
| real, over 95 % papyrus | .422 +- .034 | 359 in 6 scrolls |
| *control:* ours with a line of 5 hundredths planted at every seam, same training and steps | **.739 +- .072** (seen boxes .91) | 4 rolls, one net |
| ours without the thin pieces (below) | .571 +- .012 | 29 of the 37 pieces, 7 rolls |

- **The nets can find a mark, but not in thin sheets.** The planted line is found where a turn is 126 um or more, .65 to .95 by piece, .88 in the middle, and missed in the five pieces with 107 to 115 um, .48 to .61. So the trace is weak and not merely unlearnt; and the meter says nothing where a turn is under some 120 um (13 voxels of 9.36). Eight of our 37 pieces are so thin. Without them ours is at .571, the real places whose fibres lie 60 um apart or more at .466 +- .012. *This was seen after the figures; the rule was judged on all pieces.*
- **Open between "a mark" and "no mark"** by the rule: with two errors .52 to .57, and the line was .55. A weak trace, no more.
- **Ours says too much, by the rule:** .08 over real solid papyrus, over six errors. What our seams have more of, real seams have not; if anything it lies at real joints.
- **It is not the seam's dark line alone.** Boxes whose seams are drawn at nothing give .539 +- .029, those at .25 give .572; the slope is +.13 +- .18. The grey itself, no net: our seams are darker than our joints by .020 +- .003 of papyrus less air, in all eight rolls; real ones by -.009 +- .009. That alone tells .524.
- **It is not the bend.** In bent ground the way outward shows, and with it the order of the layers, which would give a seam away without a mark (the rule above had overlooked it). By the exact labels the figure is .543 where the sheets are flat, .562 and .542 where they bend most, the one way and the other.
- *Looked at afterwards, no rule for it:* the trace adds up. One mean over a whole piece of 1.8 mm puts seams over joints in 31 of our 37 pieces (.84 +- .07), in 8 of 26 real boxes. A net that sees far could use it in ours. Whether ours do is asked of them, not of this meter (docs/runs-december.md: evening the seams costs them little).
- *Read once more, on the altered copies of the agent that trains the short net* (docs/runs-december.md; roll 21, the layers' broad grey taken away; the same places in every copy, paired by box): plain .563, wholly taken away -.051 +- .019, partly -.037 +- .012 and -.018 +- .010 in solid places, and further down in loose ones (plain .673, -.180 +- .022, -.133 +- .019, -.061 +- .024). None says more than the plain one. A new kind of mark could go unseen: these nets know only the plain drawing's.
- *Not seen by it:* a mark that only real papyrus has; anything over .43 mm; sheets thinner than 120 um a turn.

### The next drawing: a lean plan (26 December 2026, 21:30 UTC; not begun)

Two critics in place of eight, at 2.4 um, where the unrolling nets work, and before them the meter above, which needs no real scan to learn from. It answers "is it told apart, and by what", not "by how much less than last time".

1. **Does the drawing mark its seams?** Seam or joint, two small nets, one turn of the card (8 minutes) a drawing. **While ours says more than real papyrus does, no critic is trained:** the drawing changes again anyway.
2. **Two critics, the plain picture only.** The critic may see nine scans of 2.2 to 2.4 um, of seven scrolls (0343P, 0846A, 1299, 1451, MANB, Paris 3, Paris 4). They are dealt into two halves by scroll; each critic learns from one half and is judged on the other. An answer sees 93 voxels, .22 mm, a turn and a half (`--levels 4`). Four boxes of 384^3 a scan and as many of ours in the same looks, from rolls that are not held back: 4 GB.
3. **Steps:** 3000 the first time, from nothing; 1500 for each later drawing, from those weights. A critic under .85 on boxes it has seen is not scored. No rounds to the end: the figure is the least a critic can tell, and two drawings compare only at the same steps.
4. **By what:** `critic depth` on both, one turn: at which depth of the sheet, fibres or shades, too bright or too dark. Beside it the measures without a net (`tools/shapes.py`, `inside`), on the processor.

| turns of 8 minutes | the first time | each drawing after |
|---|---|---|
| boxes drawn | 1 | 1 |
| seam or joint | 1 | 1 |
| two critics | 4 | 2 |
| by what | 1 | 1 |
| **together** | **7, under an hour** | **5, about 40 minutes** |

The eight critics would have taken 35 to 45 turns. (A step at 2.4 um is taken as twice one at 9.6, by its voxels; not measured.)

**What two critics can say.** In solid ground a critic's score at 9.6 um is good to +- .05 by its scans, and the four parts lie between .83 and .97. With two critics and fewer scans, expect +- .05 to .07. That is enough for "told apart" (.9) against "hardly" (.6), and for a step of .15 or so between two drawings. A smaller step it cannot show; then two more critics are trained, for that drawing alone.

**What is given up:** the reduced view, loose ground as a figure of its own, and the line of scores so far (.94, .895 at 9.6 um), which does not go on at 2.4.

### Does a critic that sees further see more? (.86 mm against .43 mm, 16:48 UTC)

The same drawing (c1c1561), boxes, parts and steps (1500 and 3000); the cube an answer hangs on is .86 mm wide in place of .43, read from voxels of 19.2 um. Paired, scans drawn anew:

| share of papyrus in the cube | .43 mm | .86 mm | difference |
|---|---|---|---|
| all places | .895 | .912 | +.017 +- .011 |
| under half | .878 | .915 | **+.037 +- .014** |
| half to 80 % | .901 | .921 | +.020 +- .014 |
| over 80 % | .908 | .901 | -.007 +- .016 |
| over 95 % | .896 | .855 | -.042 +- .072 |

**In solid ground the wider view adds nothing that can be measured,** so what gives ours away there lies within .43 mm. In loose ground it adds a little: how sheets and gaps lie over more than half a millimetre. The last line says next to nothing: only five of our boxes have a cube of .86 mm that is over 95 % papyrus. That takes the rolls pressed twice. (The real boxes were read from their middle 320^3, for room on the laptop's disk; the shares are those of each critic's own cube.) The .43 mm view stays the one that is followed.

A critic's part takes 3.5 minutes for 1500 steps on the laptop's RTX 5080, with reading and scoring; 12 such slots took 50 minutes of the card.

### Painted boxes (11:06 UTC)

23 of our boxes (drawing of 25 December), unpainted and painted by three painters (docs/painter.md), critics trained afresh on each. The gain is paired, box by box; its error comes from drawing boxes and scans anew and leaves out what another start of the critic would change.

| set | all places | gain | part by part (unpainted .842 .903 .904 .934) | solid places | gain |
|---|---|---|---|---|---|
| unpainted | .895 | | | .917 | |
| 10,000 steps, first setting | .849 | **-.046 +- .023** | .766 .782 .909 .893 | .802 | -.115 +- .066 |
| 10,000 steps, milder setting | .881 | -.014 +- .011 | .753 .904 .940 .937 | .872 | -.045 +- .053 |
| 20,000 steps, milder setting | .903 | +.008 +- .007 | .855 .873 .937 .956 | .904 | -.013 +- .058 |

Only the first setting makes our boxes harder to tell, by two errors. Longer training did not help.

**Critics trained again: 2 of 16.** A critic that scores under .6 on boxes it has *seen* never began to learn; it is trained again with the next seed. That hit part 4 of the second set (.500 on seen boxes) and part 2 of the third (.510). As they first stood, the sets would have scored .773 and .818, a success that is none. The rule was set after the first stuck critic was seen, before the second, and after the painter's own likeness figure for the second set (no better than unpainted) had been read. The result does not rest on it: over the parts that learned at the first try the second set changes by -.017, the third by +.023.

An old critic flatters a new version: those of the first set, which had never seen painted boxes, gave .838 to .717 on the first painter's. The painters had learned from the same real boxes.

### Does a critic of the old scans notice a new reconstruction? (what counts, written 27 December 2026, 02:50 UTC, before a box is scored)

New reconstructions of scans we have (vctomo) are to stand among the real patches that teach the painter. If a critic can tell them from the old ones, it might learn the reconstruction and not the papyrus.

- **Boxes:** the 25 boxes of 320^3 at 8.64 um that the critics know of six scrolls (0175B, 0343, 0343P, 0483A, 0490A, 0490B), and the same places of the new reconstruction. The other scrolls that have one are the prize's or the ladder's; `tools/vcbox.py` refuses them.
- **Two questions.** *Do they notice:* the four finished critics (c1c1561, 4500 steps), each on scans it never saw, new as "ours" against old as real; .5: no. *Can it be noticed:* two critics trained afresh, new against old, three scrolls each, judged on the other three.
- **A control for the codec:** the new boxes come coded with loss (volcomp, step 2), the old ones are raw. The same two figures for the old boxes against themselves coded so.
- **By scroll,** mean over the six, error by drawing the scrolls anew. *Not noticed:* within .05 of .5, two errors included. *Noticed:* over two errors and .05 from it, and beyond what the codec alone does.
- **What follows:** not noticed by the finished critics: the new boxes join the real side freely. Noticed: at most half of a scan's real patches are new ones, so that no critic can call a painted patch false for looking like the old reconstruction.

**Outcome (27 December).** New as "ours", old as real; .5: no difference seen; six scrolls, by scroll:

| critic | new against old | the codec alone |
|---|---|---|
| the finished ones, all places | **.419 ± .011** (.37 to .46) | .520 ± .012 |
| the finished ones, solid places | .33 ± .07 | .47 ± .06 |
| trained afresh on the question, all places | **.769 ± .014** (.72 to .83) | not run: the card was needed |
| the same, solid places | .74 ± .09 | |

- *Noticed, by the rule above.* The finished critics find the new reconstruction a little **more** real than the old, all six scrolls alike, and more so than the codec could make it (that goes the other way). A critic asked to can learn the difference on scrolls it never saw.
- *What follows is another thing than the rule above foresaw* (half and half): the painter knows every reconstruction as a look of its own, so painted and real patches are always shown in the **same** scan's **same** reconstruction, and the difference tells the kinds apart no more. `paint tune` takes the look of ours from the real patch beside it; the judge's boxes are named and read by the look they were painted in.
- *Drawings with looks fitted on the old scans* must not be judged against new boxes: up to .77 of the scale would be the reconstruction's.

## Part B: the critic as the painter's teacher

### As built (`paint tune`, src/tune.h), and what counts (written 27 December 2026, 02:49 UTC, before a tuned picture is scored)

The user's decision: more weight on painting; the sheets may shift a little; it should fool the critic. So part B starts now, not when the reduced score has reached its floor. The plan below stands but for this:

- **A step.** Two patches of 96^3 of our drawings are painted from noise alone, with the gradient through the last steps. (At first four steps of first order, all with the gradient; since 05:00 UTC, 27 December, the very 16 steps of second order that the painter is used with, the gradient through the last 8: see the trial below.) Two real patches of the same looks stand beside them. The teacher starts from a finished critic and goes on learning beside the painter, on both kinds, through the guards (blur, bend, gain, offset, noise; the change of size is left out for both). Places are weighed by their share of papyrus.
- **Lock 1** only at the s and k the painter is given. What is finer is free, and so are a gain and an offset as far as training draws them.
- **Lock 2 hangs on the field of turns,** not on faces: the picture's first wave over a turn (a cos 2 pi ph and a sin 2 pi ph, smoothed over 6 voxels, their mean taken off) against the drawing's, wherever the drawing shows one. No cost while their agreement is over .3 of the drawing's: a shift of a fifth of a spacing. A swap of sheet and seam costs most.
- **Lock 3** as planned: matter over half way to papyrus where nothing of ours lies within three voxels.
- **The anchor** as planned: the ordinary training loss on the real patches.
- **The critic's pull** is held at a share (`--push`, .5 to begin with) of what locks and anchor give together on the painter's last layer.

*Planted faults* (tests/tune_faults.py; a made-up spiral, spacing 21 voxels on average, in the last column 47; mean over patches of 96^3, s 3, k 3; in the loss lock 2 counts 10 times, lock 3 a hundred times):

| fault | lock 1 | lock 2 | lock 3 | lock 3, wide gaps |
|---|---|---|---|---|
| none | 0 | 0 | 0 | 0 |
| gain 1.12 and offset; detail of a voxel | .002 | 0 | 0 | 0 |
| every sheet moved by a tenth of a spacing | 5.2 | 0 | 0 | .06 |
| by a fifth | 15 | .007 | 0 | 1.6 |
| by half: sheet and seam have changed places | 36 | **1.6** | 0 | **8.1** |
| a sheet gone | **59** | .03 | 0 | 0 |
| a sheet more, between two | **10** | .004 | 0 | **2.3** |
| a clump of .1 mm in a gap | .09 | 0 | 0 | .0065 |

(Measured again at 04:15 UTC, when the drawing's papyrus was put at .81 of the way from its air to its papyrus without a pore, as solid ground lies in the scans: lock 3 weighs twice as much as before, the others as they did.)

*Digging.* Our tuning boxes are far more solid than real ones at random places (55 % against 3 % of places over 95 % papyrus), so the cheapest way to look real would be to dig gaps. Three things stand against it: places are weighed by the share of papyrus in the **drawing** the painter was given, not in what it painted; lock 1 (a tenth of a solid box dug out in holes of some .1 mm costs 6.3 at s 3 and 1.5 at s 6, where the anchor's loss is about .2); and the share of papyrus, painted against drawn, is told every 500 steps, solid places apart (in that box .910 against .996). Lock 2 does not see it, so without any R (`--rs 0`) digging is free.

*Like against like* (added 03:55 UTC, after the first 630 steps on the first painter, before any fresh critic). There the teacher rose to .85 by itself and fell to about .6 once it pulled, in some 200 steps, while lock 1 went from .29 to .02 and the anchor stayed. But in solid papyrus the painted layers had turned into a curly pattern without a direction, which the eye tells from real papyrus at once. My first thought, that solid ground is so rare among the real patches that the weights leave it out, is **wrong for that run**: the old boxes were picked in packed ground, and solid places had .3 to .45 of the critic's weight (36 patches, counted afterwards). It holds for the new boxes, whose places are taken by chance and are solid in 3 %. So for those each patch of ours meets a real one in the same look with about as much papyrus, the best of 64 places (`--match`); the curls are the first painter's own: its untuned boxes have them just as much (s 3 leaves no layers, and it is not told where the sheets run). Every 500 steps `tune` says how much of the critic's weight lies on solid places.

*A teacher that is outplayed teaches nothing* (04:10 UTC, seen on the tuned boxes, before their fresh critics). The teacher's loss stood at chance (.68 of .69), but tuned and untuned boxes look alike to the eye. So I expect the fresh critics to find little difference: the painter has found what this one critic does not see, and two patches a step are too few for it to learn again. For the second painter the critic takes further steps of its own for each of the painter's (`--extra`), on a store of the last painted patches and the real ones beside them (`--store`), each time under new guards; the store is kept in 8 bits, as boxes are, so nothing finer than a grey can be hidden.

*The two levels must agree on both sides.* Places are weighed so that both kinds count alike at every share of papyrus, and that share is read by the look's two levels: a scan's from its histogram, a drawing's from its line `grey`. In the made-up boxes of the test the two rules put half way 10 greys apart; ours then showed a tenth more papyrus everywhere, the shares never met, and the critic had nothing to learn from. On the scans the painter's rule matches both at solid ground. What tells of it in a run: a loss of 0, or little weight in the line every 500 steps.

*Scrolls that only one side shows* are left out of a judge (`critic.py deal --both 1`): a scroll that only the real boxes have would give the kinds away. So PHerc0172 (7.9 um, outside the painter's range) is out for the painted and the drawn boxes alike.

So at s 3 lock 1 alone holds every sheet, and hardly lets one shift. At s 6 a shift of a fifth costs .8 of lock 1, half a spacing 1.5, a sheet gone 48: there lock 2 is needed. A clump as small as the last row's costs little: it is what crumbs look like.

**Data.** *To tune:* 136 drawn boxes of 192^3 in 34 looks (rolls 201, 204, 207, 210, 213, 214, 217 to 221, 223 to 225) and, for the first painter, three real boxes of each old scan. *To judge:* 68 other drawn boxes of 320^3 (rolls 202, 205, 206, 208, 209, 211, 212, 215) and other real boxes: r4 to r6 of the old scans for the first painter; for the second, ranks 10 to 12 of `data/painter.tsv`, which nothing trains on.

*Lone zeros.* The new reconstructions are cut off at the scale's end: up to .4 % of their voxels are 0, singly, in dark air. Counted as masked ground they left no place for the critic in any new box; the dry run found it (the critic's loss was exactly 0). Masked is now only what lies in blocks of 4^3 that are 0 throughout, and the blocks beside them, as critic.c and the painter's own training have it; `tune` stops if the critic has nothing to compare for 200 steps.

**What counts.** Three kinds of the judging boxes: as drawn, painted by the painter before tuning, painted by the tuned one, at the same R and from the same noise. For each, critics trained afresh in four parts, tested on scrolls and rolls they never saw; solid places first, then all.

1. *Kept if* the score of the tuned painter's boxes lies more than two errors of the difference below the untuned painter's (scans and rolls drawn together for both).
2. *And* WSM v3 reads our labels on them at most 10 points worse than on the drawing.
3. *And* a net trained on them is no worse on real boxes than one trained on the untuned painter's. **This one decides.**

R, push, steps are chosen on the tuning boxes; the judging boxes are painted once by the version chosen.

*The first painter's tuning, a short trial of the method* (written 03:15 UTC, before a box is painted for it). That painter knows no R wider than s 3, so it cannot do what the second is for; the trial only has to show that tuning lowers a fresh critic's score at all. 2000 steps, push .5, the critic alone for the first 250. Untuned and tuned are painted at s 3, k 3, noise .05, from the same noise; the untuned one in 8 steps, as it is used, the tuned one in 4, as it was tuned. Two critics a kind, for parts 1 and 2: trained on painted boxes of set A whose looks are not of the part, against r4 to r6 of the old scans; tested on roll 205 or 206 of set B with the part's nine looks, and the real boxes of its scrolls. So neither roll nor scroll of the test was seen, but it is half a judge: two rolls, and the painter was tuned on the boxes the critics learn from (tuned and untuned alike). *It works* if the score falls by more than two errors of the difference.

**It did not: the score rose** (04:43 UTC, part 1 of 2; tuned for 628 steps, the critic pulling in 378 of them).

| fresh critics, unseen scans and roll 205 | untuned, 8 steps | tuned, 4 steps | difference |
|---|---|---|---|
| solid places | .990 | .999 | +.009 +- .006 |
| all places | .977 | .997 | **+.020 +- .009** |

*What gives the tuned boxes away* (seen afterwards, so a guess and no result; power in solid papyrus, mean over 11 looks, 60 to 65 windows of 64^3 a kind):

| waves of, voxels | 16-24 | 12-16 | 8-12 | 6-8 | 5-6 | 4-5 | 3.3-4 | 2.8-3.3 | 2.4-2.8 | 2-2.4 | under 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untuned over real | .88 | 1.00 | .78 | .82 | .75 | .65 | .57 | .63 | .73 | .64 | .64 |
| tuned over real | .68 | .79 | .64 | 1.04 | .93 | .64 | .46 | .44 | .46 | .49 | **1.28** |

The tuned painter lost grain at 2.4 to 4 voxels, where it was too weak before. The excess in the finest waves I first took for what gives the boxes away; **that is not shown, and it can hardly be the main thing.** Measured on the second painter's boxes (66 grey steps from air to papyrus), waves under 1.7 voxels hold some 3 grey steps squared, and the noise that every critic is given as a guard 4 to 97. A part of that noise is smoothed, by chance, so the finest waves show in about a third of the draws and are hidden in the rest. The untuned second painter has the same excess (1.6 to 1.7 times the real power). So what the fresh critic saw is not known. And two things differ between the kinds, the tuning and the number of steps, and this trial cannot part them. By the painter's own measure (docs/painter.md) 8 steps of first order leave half the power of detail of 19 to 90 um, and four must leave less: the critic pulled at a picture that was weak to begin with. So from here on the painter is tuned along the steps it is used with, and tuned and untuned boxes are painted alike. The second part was dropped with one critic of two done (untuned: .969 on all places).

### The second painter before any tuning (27 December 2026)

*On the way, step 17,000 of 45,000,* 66 boxes of set B (the middle 192^3) against 91 real ones of ranks 10 to 12, unseen scans and rolls:

| | critics' steps | parts | solid | layered (30 to 95 %) | all |
|---|---|---|---|---|---|
| blur 2 voxels | 3000 | 4 | .947 +- .023 | .966 +- .013 | .958 +- .012 |
| blur 5 | 3000 | 4 | .697 +- .063 | .825 +- .039 | .805 +- .040 |
| blur 5, the same critics trained on | 7000 | 3 | .953 +- .018 | .974 +- .010 | **.970 +- .009** |
| the plain drawing, no painter | 7000 | 2 | .992 +- .006 | .987 +- .009 | **.986 +- .008** |

**A mistake of the judging script, found by its own curves (06:29 UTC).** It stopped at 3000 steps, whatever the critic was doing; at blur 5 the critics were still climbing, and .805 looked like a success that was none. A coarse R makes the boxes slower to learn, not harder to tell. Since then every table takes 7000 steps, and `judge.sh` marks a critic that rose by over .02 in the last sixth of its training (unfinished ones: .033 and .035; finished ones: .001 to .013). Scores from fewer steps, those of the drawings above among them, are what they were always said to be: the least that a critic can tell. The aim of .70 for the painted boxes was set beside such a score and is dropped. Near 1 the score hardly moves, so results are also given as a *distance*, how far the two kinds lie apart in units of their own spread (.75: .95, .90: 1.81, .975: 2.77).

*Whose hand is it? What counts* (written 06:45 UTC, before a copy is painted). The real judging boxes are painted from their own R and turn by the finished net, at blurs of 2 and 4, and critics are trained afresh to tell copy from original; a place and its copy lie in the same part. 7000 steps, parts 0 and 1, all places.

1. *The copies pass* if the score is .60 or less. Then what gives painted drawings away is the drawing, and there is no tuning: its locks would forbid it to mend that.
2. *They are told apart* if it is .90 or more. Then the painter's hand shows, and it is named first.
3. *Between:* the two distances side by side say how much is whose, and both lists are made.

*What do the critics hold on to?* `tools/cover.py` covers or evens out one property at a time (air, bright specks, pores, grain inside sheets, their faces; how often each grey comes, the strength of detail by wave), and a finished critic judges again. The list is sorted by how far the distance falls. A finished critic never saw such boxes, so what comes out on top is asked again of a fresh one.

*Blur 5 at step 17,000, finished critics of parts 0 and 1* (27 December, 07:30 UTC; lower by, errors with scans and rolls drawn anew):

| covered in both kinds | solid | lower by | layered | all |
|---|---|---|---|---|
| nothing | .955 | | .976 | .974 |
| grain finer than 4 voxels, inside sheets | .514 | .441 +- .102 | .769 | .704 |
| all covers together | .610 | .345 +- .080 | .757 | .711 |
| pores | .915 | .040 +- .034 | .935 | .917 |
| the sheets' faces | .938 | .017 +- .034 | .924 | .924 |
| bright specks | .955 | .000 +- .008 | .979 | .976 |
| air | .954 | .001 +- .002 | .971 | .967 |
| *evened out in ours:* strength by wave | .873 | .082 +- .034 | .940 | .934 |
| *evened out in ours:* greys | .968 | -.013 +- .017 | .974 | .973 |
| detail finer than a blur of 1.5 voxels | .915 | .041 +- .019 | .969 | .963 |
| 1.5 to 3 | .847 | .108 +- .048 | .957 | .938 |
| 3 to 6 | .887 | .068 +- .025 | .956 | .935 |
| 6 to 12 | .949 | .006 +- .011 | .978 | .972 |
| all under 3 | .692 | .263 +- .093 | .908 | .865 |
| all under 12 | .529 | .426 +- .095 | .571 | .558 |
| grain flipped, cube by cube | .827 | .128 +- .069 | .930 | .911 |
| grain turned by 90 degrees | .863 | .092 +- .045 | .935 | .920 |

So these critics hold on to the detail inside sheets between about 1.5 and 6 voxels: more to its pattern than to its strength, and to no single band. Two guesses at the pattern did not hold. *Noise left at the end of the sampling:* the finest detail alone explains little. *Its direction:* turning costs no more than flipping, which keeps every direction. The painter does get the direction wrong, only that is not what gives it away: in the 18 real and 39 painted boxes with enough solid ground, the share of the grain's power that runs across the layers (.33: no direction) hangs on the scan in the real ones and hardly in ours (slope of ours on real .36 at waves of 4 to 3 voxels, .08 at 3 to 2.5, .00 at 2.5 to 2). What had been written down before that measure: the shares alone part the kinds at .80 or better (.96, .93 and .39 in three parts: not clearly), and real boxes near ours in it are taken for ours more often, rank correlation .4 or more (-.04: no). Flipping leaves seams at the cubes' faces, so its own fall does not prove that the link with the coarser picture matters.

*A fresh critic says: only in part* (07:49 UTC). Trained for 7000 steps on the boxes without the grain (part 1), it still tells them apart: solid .808 +- .045 (with the grain .957), layered .937 +- .026 (.983), all .923 +- .029 (.978). So much of the fall in the table above was the finished critics' confusion; its rows give an order, not amounts. In solid places the grain is worth about half the distance (1.2 against 2.4). One part of four, and its control, a fresh critic on the same cut boxes with the grain left in, is not trained yet.

*What that fresh critic uses instead* (all places, untouched .924): the sheets' faces .843, strength by wave .869, pores .874, air .877; greys .918 and specks .927 nothing. In solid places (.813): strength .689, pores .729, faces .751. Smoothing the faces or filling the pores of real boxes makes them look like ours: ours have too little of both.

*The plain drawing, finished critics, parts 0 and 1* (all places, untouched .988): bright specks .844, grain .845, pores .914, both evened out .916, greys .944, strength .946, faces .959, air .979. The first is mostly no fault of its shapes but of its grey scale: the middle grey of its papyrus lies at 1.29 where the real boxes have 1.08 (air 0, papyrus 1 of the look's levels, medians of 30 looks), so 8.6 % of it lies over the real top 2 %; with middle and width matched 3.6 %. Its score of .986 is therefore in part the scale's. The painter puts that right (1.07, .8 %).

*Dark places inside sheets* (under half way to papyrus after a blur of .7 voxels, more than 3 voxels inside what is papyrus once gaps of up to about 4 voxels are closed; so narrow gaps between pressed sheets count too): real 8.1 %, drawn 2.2 %, painted 4.4 %, medians of 30 looks. The drawing has fewer than the real boxes in all 30, the painted boxes in 28.

*Whose hand is it? The answer* (27 December, 10:15 UTC). Real judging boxes painted anew from their own blurred picture by the painter of step 45,000 (91 boxes a blur; little of the original is left below about 4 voxels at blur 2, likeness .10 and less, and below about 6 at blur 4):

| critics of 7000 steps, all places | part 1 | part 0 | mean |
|---|---|---|---|
| copies at blur 2, critics from scratch | .591 | .598 | .594 +- .017 |
| copies at blur 2, the critics that had learned at blur 3 | .761 | .645 | **.703** |
| copies at blur 3 | .807 | .664 | **.736 +- .014** |
| copies at blur 4 | .826 +- .024 | | |

No blur passes, none is told apart at .90: between the two marks, so both lists are made. *The .594 at blur 2 is no pass*, though it lies under .60: those critics had never found the painter's hand. (Written down before the check: over .65 by critics that know it from blur 3, and the pass is void.) The mark for unfinished critics did not see it, since a critic that never starts does not rise either. Where the two kinds lie this close, a score from scratch is only the least that can be told, those at blur 3 and 4 included; let a critic begin from one that knows the difference.

To see how much of the painted *drawings'* score is the painter's, the same critics have to judge drawings and copies by the same painter; those of step 17,000, part 1, all places (solid):

| | painted drawings | copies, step 17,000 | copies, step 45,000 |
|---|---|---|---|
| blur 2 | .979 (.976) | .619 (.836) | .540 (.721) |
| blur 5 | .978 (.957) | .901 (.959) | .767 (.849) |

At blur 2 it is mostly the drawing; at blur 5 mostly the painter's hand, in solid places all of it. The last column is too kind: these critics never learned the later painter (at blur 4 they gave .588 and .730 where a fresh one gives .826).

*What the hand does.* Covered for the critic of the copies at blur 4 (all places, untouched .827): pores .659, faces .693, grain .742, flipped grain .767, air .793; strength by wave, greys and specks nothing. Measured without a critic (`tools/faces.py`: each copy against its original, 44 boxes, 30 looks; 1: alike):

| | blur 2 | 3 | 4 | 5 | 5, step 17,000 |
|---|---|---|---|---|---|
| steepness of the sheets' faces | .93 | .89 | .85 | .83 | .81 |
| dark share inside sheets | .92 | .86 | .82 | .78 | .72 |
| number of dark places | 1.03 | 1.02 | 1.08 | 1.10 | 1.12 |
| grey in them (real .28) | 1.05 | 1.08 | 1.12 | 1.13 | 1.13 |

It paints too soft, the more so the wider the blur, and longer training mends that only slowly. The dark places are there in number, but too shallow.

*The new looks, and the painter at step 45,000* (27 December, 11:40 UTC). Set B drawn anew (cd03cda: looks fitted to the new reconstructions, slits in solid ground), painted at a blur of 3 voxels; 62 boxes against 85 real ones of the same scans, 32 and 41 of them in the two parts judged; fresh critics, 7000 steps, parts 0 and 1, all four done learning:

| | solid | layered | all | the old set, all |
|---|---|---|---|---|
| plain drawing | .979 +- .013 | .973 +- .011 | .969 +- .012 | .986 (parts 0 and 1) |
| painted | .883 +- .034 | .934 +- .013 | **.920 +- .017** | .970 (blur 5, step 17,000, three parts) |
| painted less plain | -.096 +- .034 | -.040 +- .014 | **-.049 +- .016** | |

For the first time the painter helps by about three errors. Looks, painter and blur changed together, so what each of them did cannot be told apart here. The copies at the same blur have .736, so a drawing without fault would still be told from real with this painter.

What is left, by the covers (part 1, all places; an order, not amounts):

| covered | plain drawing | painted |
|---|---|---|
| nothing | .973 | .932 |
| grain | .695 | .819 |
| faces | .946 | .859 |
| pores | .938 | .873 |
| strength by wave | .966 | .928 |
| air | .972 | .919 |

And by `tools/ground.py` (29 looks): dark places inside sheets real 8.1 %, drawn 6.1 % (before 2.2 %), painted 5.4 %; middle grey 1.08, 1.06 (before 1.28), 1.05; power in solid ground between 16 and 3 voxels .87 to 1.07 of real in the drawing, .67 to .87 painted.

*So nothing is tuned for now.* The locks hold the painter to what the drawing gives it, and both the drawing and the painter still have faults that can be named and mended directly: dark places in the drawing, softness in the painter. `paint tune` is built and its planted faults are caught (`tests/tune.sh`), it waits for the day when no such list is left. The one trial of it, on the first painter, made things worse.

*The decision over all this is not the critic's:* a winding net trained on painted against plain drawings, judged on real boxes. Boxes can fail the critic and still teach well.

### The plan it came from (26 December 2026)

**When.** Once the reduced score of our drawings has come near its floor (.48) while the plain picture still lies well above its own: then what is left is texture, the painter's part. Until then the drawing itself gives ours away, and the painter's locks forbid it to mend that.

**What a step is.** The painter as it is, tuned from its trained weights on our drawings, unpaired; the critic trained beside it from scratch.

1. *Paint.* Patches of our drawings, reduced by R as in use, in a style drawn as in training. Four sampling steps in place of eight, from a start drawn among the four; no gradient through the steps before the last one, so memory stays that of one pass.
2. *The painter's losses,* on the last step's picture:
   - the critic's answer, through the critic's own guards: the same gain, blur, noise and size at random, which are sums and products and let the gradient through;
   - **lock 1, what it was given:** the painted picture reduced again by R equals R of the drawing (squared difference, R's own scale);
   - **lock 2, no sheet moved:** the same after smoothing by a third of a sheet, only on the sheets' faces, where a shift shows first;
   - **lock 3, nothing in the gaps:** where the labels say air further than two voxels from any papyrus, crumb or strand, what lies over half way to papyrus after smoothing costs;
   - **the anchor:** the ordinary diffusion loss on a patch of real CT in every step, at full weight.
3. *The critic's step:* real patches and painted ones of the *same styles* in one batch, so that a painter that forgets a style loses. A cheap brake against it running ahead: its answer may change little when a little noise is added to its input (first-order, no second derivative needed, which nwc has not been asked for yet).

The critic's weight is raised from nothing to the point where its gradient on the painter's last layer is a quarter of the locks' and the anchor's together, and held there by measuring it every 100 steps.

**On nwc.** `src/paint.c` gets a command `tune` that includes the critic's net; both are plain `nt` graphs, two programs a step (painter's, critic's) that share the card's arena. R as a graph is two smoothings and an S curve: fixed convolutions. New code: some 300 lines and a CPU test that the locks catch a planted shift and a planted sheet.

**Cost of a step,** put together from measured pieces (painter: .46 s for 8 x 96^3 forward, backward and update, 7.3 GB; critic: .14 s for 32 x 64^3, 1.7 GB; both on a 5060 Ti; a 5090 has been three times as quick), at 4 painted + 4 real patches of 96^3:

| | 5060 Ti | 5090 |
|---|---|---|
| sampling steps without gradient, 1.5 on average | .12 s | .04 s |
| painter's last step and update | .23 s | .08 s |
| anchor | .23 s | .08 s |
| critic on the painted patches, locks | .09 s | .03 s |
| critic's own step, real and painted | .12 s | .04 s |
| **a step** | **.8 s** | **.27 s** |
| memory | about 9 GB of 16 | about 9 GB of 32 |
| 6000 steps | 1.3 h | .45 h |
| check and score of one run: 24 boxes painted and checked, 62 painted, a fresh critic in four parts | 1.2 h | .4 h |
| four runs (critic's weight .1, .25, .5 and the best again with another seed) | 10 h | 3.5 h |
| price at $.13 and $.46 an hour | **$1.3** | **$1.6** |

Half as much again for what goes wrong: **$2 to $2.5**, one night on the 5060 Ti or half a day on a 5090. These are sums of pieces, not a run: the first 100 steps say.

**What can go wrong, and how it shows**

| | shows in | then |
|---|---|---|
| sheets moved, joined, added | `paintcheck.py check` on 24 held-back boxes every 500 steps; one box failing more than before stops the run | back to the last good weights, lock 2 doubled |
| papyrus-like matter painted into gaps | lock 3's own figure on held-back boxes; critic's `gap` view getting better while `body` does not | lock 3 doubled |
| it hides R's trace: a picture that passes lock 1 by a faint pattern no eye sees | lock 1 after the picture is rounded to 8 bits and blurred by half a voxel is worse than before | that rounding and blur go into lock 1 |
| all boxes alike | difference of two seeds, and of two styles, in the same box: must not fall under .9 of the untuned painter's | critic's weight halved |
| it fools this critic only | a **fresh** critic, trained from nothing on the tuned painter's boxes, on unseen scans: the only score that counts; one that never saw R's voxel pattern | stop: more tuning only chases it |
| the look improves and the labels get worse | the ladder: a net trained on tuned boxes against one trained on untuned ones, on real boxes. **This decides** | the tuned painter is thrown away |

**Decided before it is run:** it is kept if, on unseen scans, a fresh critic's score falls by more than two errors of the difference, no more boxes fail the check than before, and the net trained on its boxes is no worse on the ladder.

### What the critic goes by, part by part (28 December 2026)

No net was trained for this. The six critics that tell the drawing of 27 December ("Y2", b20fd60) from vctomo's boxes were asked about parts they had never seen, 13 looks, once as the boxes are and once with a part covered in real and ours alike (`tools/covers.py`). *Closed:* the share of the gap between the two kinds' answers that the cover takes away; error by scans drawn anew.

| covered | solid places (10 looks) | all places (13) |
|---|---|---|
| all detail inside papyrus, faces alike, gaps plain | 106 % +- 8 | 84 +- 6 |
| all detail inside papyrus | 98 +- 10 | 69 +- 6 |
| detail finer than 3 voxels | 54 +- 6 | 45 +- 5 |
| detail from 3 voxels to 40 um (27 to 94 um long) | 52 +- 13 | 21 +- 6 |
| faces, 2.5 voxels to either side | 35 +- 6 | 39 +- 4 |
| closed hollows under 3000 voxels, filled | 34 +- 8 | 13 +- 2 |
| the darkest tenth held back | 16 +- 8 | 9 +- 3 |
| ours given the real look's greys by rank | 15 +- 11 | 17 +- 7 |
| the brightest tenth held back | 9 +- 7 | 3 +- 4 |
| inside of gaps; loose crumbs | 0; 0 | 5 +- 2; 0 |

**What gives us away is the pattern inside papyrus, then the faces; not how bright or dark it is, and not what lies in the gaps.** With papyrus flat, faces alike and gaps plain the critics fall from .92 to .60: the shapes of sheets and gaps are nearly right. Less what the ranks of grey close, paired: fine +39 +- 14, middle +38 +- 11, faces +21 +- 10, hollows +20 +- 15.

*Caution.* A covered picture is one these critics never learned from: trust the order of the rows, not the per cent. The rows overlap and do not add up. And a critic goes by what tells best; once that is mended, a new one may find something else.

*Bright lines were asked about without a net too.* The brightest 2.5 % of real papyrus lies next to gaps 1.18 times as often as papyrus does (ours 1.19), on layer faces .50 (.67), beside fine dark spots .23 (.19): it sits on none of them more than ours does. So no lines were drawn on faces or walls.

*One cause found.* Ours has 1.67 times as many closed hollows as real papyrus (153 and 91 a mm3; 3.5 errors), 1.8 times their volume (8.6 errors), 12 % too short and 9 % too thick. They are not its slits: they are the dark ends of three soft shades (`press_deep`, `muddle`, `cloud`).

### Where the layers lead off the sheet: the trial (rule written 28 December 2026, 15:24 UTC, before a net read it)

In pressed ground the layers one sees do not keep to the sheet. *Lead:* how far they lead off it over a way of 120 voxels, in turns; *off:* over half a turn. Real: ways along traced fibres that a second one accompanies, in the 14 boxes that forbid.py leaves open for aims (7 scrolls). Where layers lead off, our nets lose the sheet (the table below), and Y2 has too few such places:

| touching ways | middle | 90th percentile | off, % |
|---|---|---|---|
| real | .33 +- .08 | 1.45 +- .40 | 35 +- 12 |
| Y2 | .17 | .56 | 11 +- 3 |

**How the tilt lies in real CT** (1,344 ways of 240 voxels, the same boxes): along the scroll the layers only waver; 30 voxels on nothing is left of a slope. Round the scroll they lead off steadily, the same way over a whole box and another way in the next: the leads of two ways agree by .60 at 60 to 150 voxels from each other and by .33 at 220 to 320 (Y2: .20 and .10). The steady slope is 50 um a mm round the scroll (28 to 65) and 17 along it; Y2 has 21 and 9. So it is broad ground tilted one way, not short stretches here and there.

**The change:** `askew_far` (docs/style.md), a slow tilt by cells of 5 mm, two and a half times as long along the scroll. Set by the pictures of 12 boxes of the refiner's rolls, no net asked. One value, 150.

**What counts:** the leads within two errors of the real ones (middle .17 to .49, 90th percentile .65 to 2.25: wide, for seven scrolls are few; Y2 fails the second); the mean of `blurm-1` and `proof-1` in touching places at least 5 points over Y2's 16.4 % and by two paired errors; WSM v3 wrong on at most 1.5 points more than on Y2 and .95 of the turns counted. All three: it is the new drawing. The nets read it twice at most.

**First reading, 150: not taken.** Y2's 52 boxes with the tilt, 466 touching ways, errors by roll, the rise paired:

| | Y2 | tilt 150 | asked | |
|---|---|---|---|---|
| lead, middle and 90th percentile | .17, .55 | .26, .85 | .17 to .49, .65 to 2.25 | met |
| `blurm-1` wrong, % | 15.9 +- 3.1 | 32.4 (+16.5 +- 3.5) | mean of both +5, two errors | met |
| `proof-1` wrong, % | 17.0 +- 3.8 | 30.3 (+13.3 +- 4.4) | | |
| WSM v3 wrong, % | 1.3 +- .6 | 4.7 (+3.4 +- 1.3) | at most +1.5 | **missed** |
| v3's turns counted | .99 | .95 | .95 | just met |

16 of v3's 22 wrong ways are where the layers lead off. A second and last reading was fixed at 75 before it was drawn (without one extreme box the steady slope of real CT is 29, not 50, and that asks for about 75; seven scrolls cannot tell the two apart, and v3's answer to 150 was known by then). It was cut off after 10 of 52 boxes: **75 is not read.**

**A doubt about the ruler, open.** A lead is the angle between the layers one sees and a trace, or v3's sheets; either can be wrong.
- *For the doubt:* in the picture of PHerc1585p r3 (among the most tilted by v3's turns) v3's sheets cut through gaps one can see. There v3 is no ruler, and part of the tilt is its error.
- *Against it:* in the traced boxes v3 stays on the trace also where the layers lead off (middle change of turn .17 there, .09 elsewhere).
- *Why it matters:* if leads are partly the ruler's mistakes, a drawing that matches them teaches a net to pass over layers it can see.

*Looked at in real CT and dropped:* that fibres' lines keep to the sheet while broad greys tilt (they lead off as much); that rings about the scan's axis do it (rings are there, 1.05 to 1.2 times the ground in a slice, but in the one box compared by eye the layers do not run with them).

### The refiner (rule written 28 December 2026, 14:01 UTC, before a step of it)

The painter draws a box anew; the refiner (`paint refine`, src/refine.h) is given our drawing and only adds to it. Why, and why once more with a critic as the teacher: three drawings changed by hand each mended one property and broke another (docs/style-measured.md), and what our unrolling nets lose real sheets by lies between 40 and 160 um (docs/runs-december.md, "what in the look?"), which is what a small change can reach.

**What it is.** The painter's U-Net at half the width (6.7 M weights), from random weights: drawing, turn, noise and look in, one pass, out comes r. The refined picture is the drawing + r - r blurred by 3 voxels, |r| under .7 of the way from air to papyrus. The blur lets half of a wave of .15 mm through, so what is wider stays by construction; a net wild on purpose changes a box by 20 greys and by .12 after a blur of 8 voxels (tests/refine.sh). Locks 1 to 3 as for the painter.
- *Two critics,* both from random weights, each .43 mm wide, with the guards and the store of part B, two steps to one of the refiner's (three were planned: 1.0 s a step of the refiner on the laptop's RTX 5080, two .68; changed for the time alone, after 100 steps). One sees the pictures as they are. The other sees both kinds only after a blur that leaves half of a wave of 80 um, a third of 65 um and a tenth of 45 um: it can only be pleased by what is coarse.
- *Real boxes:* ranks 6 to 9 of 13 looks (41 boxes). *Drawn ones:* 79 boxes of 256^3 on rolls 201, 204, 207, 210, 213, 214, 220 and 221, in the same looks. The judges read other rolls (202, 205, 206, 208, 209, 211, 212, 215, 219, 225) and other real boxes (ranks 1 to 5) of the same scans.
- *One strength:* the critics' pull counts 1, the change's mean square 1, the locks 1, 10 and 100; 10,000 steps of 3 + 3 patches of 96^3, the critics' rate 5e-4.
- *The critics learn first (changed 14:54 UTC; nothing refined was read before).* At first they had 300 steps alone, 3 + 3 patches at a time. That start was stopped at step 967 and thrown away: they scored .57 and .51 and taught nothing, while the refiner had begun to change the picture. A second one at twice the rate gave the same answer for every place (.52 after 500 steps); the judges' own critics know that trap as well. So both are first taught as the judges' are, on 16 + 16 patches of 64^3 a step (`--teach 2500 --clr 1e-3`, the drawing as it is against real, no refiner); if the best score of the first is under .56 after 750 steps, the next seed is taken. Then come the 10,000 steps, the refiner at rest for the first 200.

**The judges, in this order; the first that says no ends it.**

1. *Do our nets lose their sheets on it?* `blurm-1` and `proof-1`, by `tools/paintsay.py`: ways of 120 voxels in one sheet on the 52 boxes of Y2, solid places, wrong over half a turn, equal turns. No net is trained for it.
   *The base, read before the rule was written* (466 solid ways of 10 rolls; wrong, %):

   | | Y2 | real |
   |---|---|---|
   | `blurm-1` | 15.9 +- 3.1 | 25.7 (40 boxes) |
   | `proof-1` | 17.0 +- 3.8 | 25.6 (120 cubes) |
   | WSM v3 | 1.3 +- .6 | 1.5 |

   The 4.6 % of docs/runs-december.md belongs to the drawing of 27 December laid on real sheets; Y2 is already harder for our nets. **It passes** if the mean of the two nets rises by 5 points or more, half the way to real, and by over two paired errors, while v3 is wrong on at most 1.5 points more than on Y2 and counts at least .95 of the turns (now .99). (First written as 3 points; made 1.5 at 14:18 UTC, before anything refined was read: real CT costs v3 1.5 % and Y2 1.3, and at 4.3 the refiner would be moving or closing sheets, not dressing them.) Loose ways stand beside it and decide nothing.
   *A rise alone is not likeness* (added before anything refined was read): a net gets worse on any strange texture. So it is asked where it goes wrong. `blurm-1`, equal turns; real: 14 boxes of 7 scrolls, those that forbid.py leaves open for aims, wrong by two traced fibres the same way:

   | | real: share of the ways, % | wrong, % | share of the errors, % | Y2: ways | wrong | errors |
   |---|---|---|---|---|---|---|
   | touching (seam over .47) | | 29.0 +- 7.5 | | | 15.9 +- 3.0 | |
   | - layers lead off the sheet | 35 | 51.1 +- 4.5 | 62 +- 9 | 13 | 22.6 +- 4.9 | 19 +- 5 |
   | - layers keep to it | 65 | 17.0 +- 5.4 | 38 +- 9 | 87 | 14.9 +- 3.4 | 81 +- 5 |
   | loose | | 25.7 +- 9.2 | | | 18.9 +- 3.4 | |
   | - layers lead off | 26 | 60.0 +- 17.7 | 61 +- 21 | 16 | 52.2 +- 5.6 | 45 +- 5 |
   | - layers keep | 74 | 13.5 +- 3.1 | 39 +- 21 | 84 | 12.5 +- 2.1 | 55 +- 5 |

   (A first table was made over 38 boxes; 24 of them lie in scrolls that judge the winding nets and may set no aim for the drawing, so it is gone: this one is of the open boxes alone. It says the same.)

   **What is missing in touching places is where the layers lead off the sheet:** Y2 has a third as many such ways, and they fool the net less than half as often. Where the layers keep to the sheet, ours are as hard as real ones, within the error. So a rise counts as likeness only if the lead-off ways' share of the errors rises by two paired errors above Y2's, and the ways where the layers keep stay under 28 % wrong (real and two errors). Else it does not count, whatever its size, and the fresh critics decide. If not: no critic is trained, no second run.
2. *`paintsame.py`:* no box over .002 mm3 filled or emptied.
3. *Fresh critics,* 7,000 steps, two starts, three parts, on Y2's boxes anew and on the refined ones: solid places lower by .05 and by two paired errors, all places lower by one, no group of looks easier by two.
4. *In the end* an unrolling net trained on refined boxes against one trained on Y2's.

**What it may do instead of getting better, and what would show it:**

| | shown by |
|---|---|
| a pattern too fine to see | the store is in 8 bits; critics asked again after a blur of half a voxel; power under 2.4 voxels against real |
| gaps dug in solid ground, sheets dimmed or doubled | share of papyrus, refined and drawn; judge 2; v3 |
| curls without direction | how alike waves of 40 to 80 and of 80 to 160 um are further along the fibres, 72 um on: real .334 and .492, Y2 .251 and .410 (13 looks, 6 and 5 errors); the eye |
| one texture for all | two seeds and two looks on one box: they must differ by at least .9 of what they do in the drawing |
| only the finest waves change | the same figures for waves of 80 to 160 um, beside every score; their strength is right in Y2 already (.079, real .078) |

*Beside it, a rival:* the second painter (step 76,000) on the same boxes at blurs of 2 and 3 voxels, read by judge 1 and by the critics that had learned Y2 from real. Those never saw paint and the painter learned from ranks 1 to 9, so they err in its favour: no better there means no rival; better means only that a fresh critic has to be asked.
