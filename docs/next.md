# Next: one rented RTX 5090

Three things, in this order: a full-size crush, the painter's real training, the canary with three arms. **Budget: at most $90 at $.75 an hour; the plan below is about $23, and stops at $37 if every step hits its limit** (a second seed of the canary: $7 more, $11 at its limit).

Nothing here has run on a 5090. Hours come from a laptop's RTX 5080 (16 GB), taken as they are: a 5090 should be quicker, but by how much is not known. **Look at the first ten minutes of every step and work the hours out again.**

## The machine

32 GB on the card (24 would do), 16 cores or more, 64 GB of memory, 120 GB of disk, Linux, fast network. Everything runs under `nohup`, one after another; every program goes on where it stopped when its command is given again.
Copy what a step leaves (last column) off the machine as soon as it ends.

    export MCCDIR=.. NWC=.. MAX=.. V3=$MAX/data/wsm3-enc.pt.zst PYTHON=python3 NWC_TUNE=0 NWC_SEARCH=0      # MAX: a checkout of max with out/wsm, out/uw, out/synscroll built. V3: WSM v3's weights, a yardstick only
    sh build.sh && sh tests/run.sh                                                                         # 15 minutes, all ok, or nothing below is started

## The steps

| | what | hours, plan (limit) | card | leaves |
|---|---|---|---|---|
| 0 | building, tests, fetching 12 GB + 1.1 GB of real boxes | 1 (2) | - | |
| 1 | full-size scroll | 3 (6) | 6 GB at first, more as contacts grow | S, C, B.scr: .63 GB each |
| 2 | painter, 40,000 steps | 5 (8) | about 7 GB, reckoned | painter.net .1 GB, loss.tsv |
| 3 | ten smaller scrolls, drawn and painted | 3 (6) | 1 GB; painting 3 GB | boxes, 1 GB a scroll or less |
| 4 | the old generator's boxes (CPU) | 2 (4) | - | boxes |
| 5 | canary, three arms | 9 (15) | 5.4 GB, measured | net.nwc of each arm, canary.txt |
| 6 | WSM v3 and three nets on the ladder | 1 (2) | 3 GB | arms.json |
| | **together** | **24: $18 (43: $32)**, and $5 of slack for disk and network | | |

Steps 1 and 2 fit on the card side by side; that saves hours only if neither slows much, so measure before relying on it.

### 1. A full-size scroll

    ROLL="--radius 24 --mm-high 200" STYLE=none sh make.sh /data/full 11

22 million points, 119 turns. On the laptop, shared with other work: rolled in 30 s, the exact test for crossings 3.6 minutes on the CPU (it runs twice, slower on a crushed scroll), the crush's first 12 of 239 steps at .54 s a round. The smaller crush below took 46 rounds a step: 11,000 rounds,
so 1.7 hours at that pace, more as contacts multiply. It saves itself every 20 steps.

**Stop when** `crush.txt` shows: not enough memory; a longest edge over 1.05; `map` under 1 for ten steps on end (steps being cut short); or step 80 not reached after two hours. **It has failed when** `cross` finds a crossing or `tests/crushstat.py S.scr C.scr --ok` fails. Then the canary goes on with
the smaller scrolls, which have crushed cleanly; it does not depend on this step.

### 2. The painter

    python3 tools/realbox.py check && python3 tools/realbox.py painter --raw 6 /data/paint $(grep -v '^#' data/painter.tsv | awk '$5 > 8 { print $11 }' | sort -u)
    out/paint train --list data/painter.tsv --data /data/paint --out /data/painter --codec 1 --patch 96 --batch 8 --steps 40000 --lr 2e-4 --warm 1000 --save 1000 --threads 8

`--raw`: the organisers' own scan (every box of the list is open there), not the volcomp copies, which lose detail under some 4 voxels at their quality of 8. Raw scans have no coder's faces (steps at 16^3 faces are 1.00 of the others), so `--codec 1` counts every voxel.

**Stop when** the loss is not under .4 by step 5,000 (the trial had .25 after 6,000 smaller steps), is not a number, or the mean over 2,000 steps has not fallen for 10,000. At steps 10,000 and 40,000 paint 24 boxes of a crushed scroll: `make.sh` with `NET`, step 3's command with one seed.
**It is good enough when** at least 9 of 10 boxes pass the check, and `paintcheck.py like` tells painted from real boxes less surely than simple ones by more than .05 of AUC (now: .992 against .999). If the first fails, `--rs 1.2`, and if that fails too, the painted arm is left out. If only the second fails,
the arm is run all the same: the canary decides, not the classifier.

### 3. Scrolls to train on

    for s in 21 22 23 24 25 26 27 28 31 32; do
      ROLL="--radius 16 --mm-high 80" UMS=9.6 BOXES=24 SIDE=256 NET=/data/painter/painter.net sh make.sh /data/s$s $s || echo "$s failed"
    done
    cat /data/s2?/boxes.txt | grep /simple-  > simple.txt;  cat /data/s2?/boxes.txt | grep /painted- > painted.txt;  cat /data/s3?/boxes.txt | grep /simple- > val.txt

Eight scrolls of 24 boxes, as many as the old generator's arm gets, and two to check on. One such scroll (3.5 million points) crushed in some 8 minutes of the laptop's card. Thickness and spacing are drawn by the seed. Every box's style is a fitted one of no ladder scroll.
**Stop when** more than two seeds fail, or painted.txt has under 170 boxes: then the arms are no longer alike; take the same boxes out of simple.txt.
**Before step 5:** `python3 tools/measure.py` on five boxes of each scroll against docs/style-measured.md, and a look at them. The leak test on crushed boxes: `python3 tools/leak.py simple.txt` (can the turn be read off the greys alone, beyond what the sheet's shape explains?). On 18 boxes of three small scrolls r was .14; .8 grey more a turn, planted, gave .33 and is caught.

### The first run, 25 December 2026: what was fixed before any arm trained

**What it is for:** the nets to come work at 2.4 um. This run, at 9.6 um and with a small net, says which synthetic scrolls teach a net something about real ones. It is a result about the scrolls, not about the net that will unroll them.

Order: `simple`, `frayed`, `old`, `painted`, each as soon as its boxes are there; if hours run out the last ones fall away. Then `frayed-2`, `pressed`, `pressedm`, `frayedm`. All train the same net from the same seed, with the code of tag `canary-1`.

- **simple:** ten scrolls (21-28 to train on, 31 and 32 to check on) made and drawn by `canary-1`. **old:** 8 scrolls of the old generator, 192 boxes.
- **frayed:** the same ten `B.scr` and the same box places, drawn anew by a renderer that parts sheets into leaves and strands, once it has passed its tests; its commit is written down with the result. Only the drawing differs from `simple`.
- **pressed** (added 25 December 2026, after `frayed-1` was scored and before a box of it was drawn): the frayed recipe with a renderer that has two things more, ribbons of fibres in each layer and pressed places, where touching sheets keep no darker line between them than inside them; the same scrolls, places and styles, seed 1, 60,000 steps. It goes before every second seed. **It counts as cured** if the turns counted to the next fibre of the same direction (`tools/turns.py`, its 25 tiles a box) lie between .8 and 1.25 on `r3-0009B` and on `r5-0841` (`frayed-1`: 1.69 +- .08 and 1.91 +- .13; WSM v3: 1.11 and .88), with `r1-0139` and `r2-1667` not worse than `frayed-1` by over two errors in any line of the ladder. The lower bound (added the same evening, before a box was drawn) is there because a net that counts too few turns would also get under 1.25; docs/ladder.md's rule on turns kept holds beside it. If it cures, which of the two things did it stays open; if it does not, the likeness of the drawn boxes to `r3-0009B` is tested first (the two lines' darkness, the spacing), not another arm.
  *As drawn (commit 9aaaa61, written down on 25 December 2026 before the arm trained):* **three** things differ from `frayed`, not two. Besides ribbons and pressing, the scroll files are **widened where their sheets lay too close**: `tools/spread.py` moves points outwards along the radius, up to 1.7 times the distance where sheets are closer than .13 mm and not at all where they are loose; sheets grow no thicker, and `out/cross` finds 0 crossings in all ten. A box keeps the papyrus in its middle, but covers another stretch around it. Widening everything 1.35 times was given up: loose places would have come out too wide. Half of a scroll's boxes are pressed (`press` .4 to 1), a quarter slightly (to .3), a quarter not (`tools/presslist.py`).
  Measured on 8 pressed boxes of scroll 27 against 5 frayed ones of the same places, by the labels, in voxels of 9.6 um: spacing where sheets touch on both sides 14.5 in the middle (frayed 9.2), 10 % under 9.7 (6.3); the line inside a sheet .26, the one to the next .32 (frayed .18 and .78). Boxes without pressing: next line .89. Loose places in unpressed boxes are 21 voxels apart in the middle (frayed 17.5): wider than meant.
  Over the whole set (every eighth training box, 24, against the frayed boxes of the same places): sheets touch on both sides at 44 % of places (16), 12.7 voxels apart there (7.8); of all places 28 % are under 10 voxels (41); the line inside .23, to the next .43 (.16, .65). Leak test on the 192: r .088 and .028, limit .3.
- **pressedm** and **frayedm** (added 25 December 2026, 23:05 UTC, before `pressed-1` was scored): the boxes of `pressed` and of `frayed`, seed 1, 60,000 steps, with `--bridge 1 --eps 1e-15`; everything else the same. The nets of all arms before had a dead way up (docs/nets.md). They take the place of the second seeds of `simple` and `old`, which are not run. `pressedm` goes first. Same rule for "cured", same stop rule as `frayed`.
- **pressed-1 is scored (26 December 2026, 00:23 UTC): not cured.** Turns to the next fibre of the same direction `r3` 1.24 +- .03, `r4` 1.17 +- .04, `r5` 1.37 +- .08, but `r1` .74 +- .04 and `r2` .83 +- .03: it wins `r3`, `r4` and `r5` from `frayed-1` and loses `r1` (two sheets 71.9 % wrong, 45.5 before; turns kept .57). On each box it counts at nearly one rate a distance, 25 voxels a turn on `r1`, 15 on `r3`, 10 on `r5`, whatever the lines look like; WSM v3 does not. Its way up is dead like the others'.
- **pressedm-1 is scored (26 December 2026, 01:43 UTC): not cured.** `r3` 1.26 +- .02, `r5` 1.28 +- .07, `r1` .80, `r2` .77; against `pressed-1` it is even on `r3` and `r5` and loses `r1`, `r2` and `r4`. No part of it is dead at the end, so the dead way up was not the cause. What was found on the way: docs/nets.md, "The nets lay turns down like a ruler".
- **even** and **evenway** (added 26 December 2026, 01:25 UTC, before `pressedm-1` was scored and before a box was drawn): the boxes of `pressed`, places and styles too, but **at pressed places the line inside a sheet and the line to the next one are drawn from one distribution, each by itself**, so that the inner one is the darker in about half. Loose places stay as they are. The strength of the fibres' direction is brought from .46 down to the real .35 (`tools/fibreway.py`). Why: the fibres run round, along, round, along across the pile, the one cue that is left where the two lines look alike; our boxes have it, but the nets hardly use it, as the darker line tells them enough (docs/ladder.md). `evenway` trains on the same boxes with `--way .5` more: a head that learns the fibres' direction. Both with `--bridge 1 --eps 1e-15`, seed 1, 60,000 steps.
  **Checked before they train:** at pressed places neither the darker, the wider nor the more uneven of the two lines may be the sheet's border in more than 55 % or less than 45 % of places. **They count as cured** if the turns to the next fibre of the same direction are between .8 and 1.25 on `r3`, `r5`, `r1` and `r2`, and the turns are kept as the ladder's rule asks. Stop rule as for `frayed`. After training, both layers drawn with their fibres the same way must make the next sheet harder for the net, or it does not use the cue.
- **near** (`nearm-1`; added 26 December 2026, 02:10 UTC, before it began): the boxes of `pressed`, with `--bridge 1 --eps 1e-15 --near .5`, seed 1, 60,000 steps: in half of the windows only what lies within 20 to 80 voxels of a random point is shown (docs/nets.md). **It counts as cured** if the turns to the next fibre of the same direction are between .8 and 1.25 on `r3`, `r5`, `r1` and `r2`, the turns are kept as the ladder's rule asks, and the next sheet is told right at 80 % of places or more with everything beyond 48 voxels blanked (`cube field --blank 1`; `pressedm-1`: 30 %). Stop rule as for `frayed`. It is compared with `pressedm-1`.
- **nearm-1 is scored (26 December 2026, 04:21 UTC): not cured, by one figure.** The turns to the next fibre of the same direction are in range on all five boxes, the first arm where they are: `r1` .92, `r2` .87, `r3` 1.22 +- .03, `r4` 1.07, `r5` 1.13 +- .05. With everything beyond 48 voxels blanked the next sheet is right in 96 % of places. But the turns kept on `r1` are .67, and the rule asks for .76 (.8 of v3's .95). Against `pressedm-1` it loses `r1` and `r2` and is even on the others; against v3 it loses all five. Wrong pairs did not fall: `r3` 38 % round and 35 % along at 120 voxels (`pressedm-1` 32 and 32). So the nets of the arms before did hang on the whole window, and curing that does not cure the errors on real scrolls: it was not their main cause. One seed.
- **even did not pass its check as first drawn (26 December 2026, 02:15 UTC); it has not trained.** On scroll 31 (24 boxes, commit 0a703a5) the next line is the darker in 66 % of the places where sheets touch (`pressed`: 67 %), and a straight rule finds the border in 80 % (79 %). Where sheets are firmly pressed there was no such cue in `pressed` either (46 %, rule 53 %); but only the boxes with `press` over .6, a third, are like that, the others show the border in 62 to 86 % of places. The 64 % that led to this arm was that mixture.
- **warp** (`warpm-1`; added 26 December 2026, 02:35 UTC, before it began): the boxes of `pressed`, with `--bridge 1 --eps 1e-15 --warp .5`, seed 1, 60,000 steps, on an RTX 5060 Ti: the spacing changes within a window, nearly as much as in real scrolls (docs/nets.md). **It counts as cured** if the turns to the next fibre of the same direction are between .8 and 1.25 on `r3`, `r5`, `r1` and `r2` and the turns are kept as the ladder's rule asks. Stop rule as for `frayed`. It is compared with `pressedm-1`. If `near` and `warp` both win, the next arm has both.
- **warpm-1 is scored (26 December 2026, 07:57 UTC): not cured, and no gain.** Turns to the next fibre 1.36 on `r3`, 1.32 on `r5`, .78 on `r1`, .72 on `r2`: outside .8 to 1.25 on all four (`pressedm-1` 1.26 1.28 .80 .77). Turns kept .59 .80 1.21 1.04 1.03. One sheet over 120 voxels, mean of `r3` to `r5`: plain 44.3 % (43.4), with equal turns 33.7 (34.7); `r1` and `r2` with equal turns 12.4 (11.3). By fifths, open to solid: 27 31 35 37 42 (33 33 34 36 43; v3 19 15 14 14 16). Against v3 it loses all five rungs by both readings, against `old-1` and `pressedm-1` `r1` and `r2` for too few turns, the rest is even. So a spacing that changes within the window is not what the nets lack, and `--warp` stays off.
- **rolls** (`rollsm-1`; added 26 December 2026, 04:32 UTC, before a box of it was drawn): the first ten good rolls of the new set (`tools/rolls.sh`: sizes, pads and loads of their own, an uneven crush whose spacing reaches the real one, halves included), 24 boxes of 256^3 at 9.6 um each; pressed by `presslist.py` with `press_gap` 40 to 90 um; every box in a look of its own by `looks.py`, half of them with another scan's scanner. Boxes with over 18 voxels of papyrus a turn are left out (`evenness.py thick 18`). `--bridge 1 --eps 1e-15`, seed 1, 60,000 steps, without `--near`. Stop rule as for `frayed`. **Mended 26 December 2026, 05:54 UTC, while the first roll's boxes were drawn and before any training:**
    - **Better rolls or more rolls?** This arm asks for better ones: ten new rolls alone against `pressedm-1`'s eight old ones, the same net, the same steps and the same number of boxes: 192 of those that pass, 19 or 20 a roll, drawn by seed 1. `--warp` stays off whatever `warpm-1` says. What still changes with the rolls: every box has a look of its own, half of them with another scan's scanner.
    - **What counts:** one sheet at 120 voxels with equal turns, the mean of `r3` to `r5`, against `pressedm-1` (34.7 %) and `old-1` (34.5 %). A gain counts from 5 points (29.7 or less against the first). A second seed if the first lands between 24.7 and 34.7. The ladder's rule, the turns kept and the two figures of `warp` are given beside it, and the gap to v3 plain and on the reduced boxes: if the shapes help, the gap must fall on both.
    - **By fifths too** (added 06:16 UTC, before it trained): its wrong share by how grey the fainter seam is, on drawn boxes beside the real ones ("steps" below). Does the new crush bring the most solid fifth of the real boxes (39 to 43 %) nearer to that of the drawn ones (16 to 23 %)? That is told by itself, also if the mean gains under 5 points.
    - **If it wins, the number of rolls:** the new ones with the eight old beside them, then 20 and 40 new ones, the number of boxes the same. If a doubling brings under 3 points, more rolls are not the way.
    - **If it ends near 35:** no third variation of the training. Then what the rolls lack is looked for first, damage before all: in the critic's list on reduced pictures and the table of the crush.
- **drawn** (`drawnm-1`; added 26 December 2026, 06:27 UTC, before a box of it was drawn): the same ten rolls, places and press as `rollsm-1`, in the newest drawing: slits and lines along the fibres inside papyrus, single neighbours that touch, 39 styles (4da5465), and seams that waver, stop and vanish, if they are ready by 08:00 UTC. `rollsm-1` keeps the drawing of 8daacf4, so one thing changes at a time: **`rollsm-1` against `pressedm-1` is the shape, `drawnm-1` against `rollsm-1` the drawing.** **Not quite so, seen 26 December 2026, 07:00 UTC, before `rollsm-1` began to train:** the boxes of `pressedm-1` were drawn at 9aaaa61, and up to 8daacf4 the drawing got crumbs and rolled strips in the gaps, `press_gap` from 40 to 90 um for every box, and looks that mix papyrus and scanner. So `rollsm-1` against `pressedm-1` is the shape *and* these. The arm `redrawnm-1` below tells the two apart. Net, steps, seed and the number of boxes are the same. Why: on drawn solid places our nets hold a sheet, on real ones they do not ("steps" below), and in 13 real boxes of 2.4 um from the painter's scrolls the line inside a sheet is about as dark as the line between two (.41 and .43 of the way to air), in ours it is not (.43 and .61).
    - **Before the card is spent:** a picture of solid places, the new drawing beside the old and real ones of the painter's scrolls, and the two lines' figures on what was really drawn. If they still stand at .43 and .61, the arm waits.
    - **A drawn test it has not seen:** rolls 131 and 132, 24 boxes each at the same places in the old drawing and in the new one, read by v3, `pressedm-1`, `rollsm-1` and `drawnm-1`. Are the new drawing's solid places harder for v3 and `pressedm-1` than the old one's? Then they come nearer to real ones (v3 16 % wrong there, `pressedm-1` 43).
    - **What counts:** as for `rollsm-1`, 5 points with equal turns on `r3` to `r5`, here against `rollsm-1`; by fifths; against v3 plain and reduced.
- **redrawn** (`redrawnm-1`; added 26 December 2026, 07:15 UTC, before a box of it was drawn): the eight old rolls, 21 to 28, drawn exactly as the new ones of `rollsm-1` are: the same program (8daacf4), looks, press and leaving out, with boxes at new places; 30 places a roll, 24 a roll drawn by seed 1 from those that pass, 192 in all. Net, steps and seed as `rollsm-1`. **`redrawnm-1` against `pressedm-1` is the drawing between 9aaaa61 and 8daacf4 (and other places), `rollsm-1` against `redrawnm-1` the rolls alone.** It tells how to read `rollsm-1`, whichever way that ends; it is no candidate itself. Figures: one sheet at 120 voxels with equal turns, mean of `r3` to `r5`, by fifths too; a difference counts from 5 points. On the 5090 before `drawnm-1`, which waits for its drawing.
- **redrawnm-1 is scored (26 December 2026, 09:22 UTC): the drawing between 9aaaa61 and 8daacf4 changed nothing.** With equal turns 36.1 % (`pressedm-1` 34.7, the mark was 5 points), plain 44.8 (43.4), `r1` and `r2` 10.0 (11.3); by fifths, open to solid 31 35 40 41 42 (33 33 34 36 43). Turns to the next fibre .83 .83 1.21 1.14 1.34. Against v3 lost; against `old-1` not won plain (`r2`, `r4`, `r5` won, `r1` lost for too few turns), with equal turns even on `r2` to `r5`. So what `rollsm-1` differs from `pressedm-1` by will be its rolls. A second seed runs, to know how far two seeds lie apart.
- **look** (a test, no arm; added 26 December 2026, 04:24 UTC, before a box of it was painted and before the painter had made its 10,000 steps): is it the look or the shape that our nets fail on in real scrolls? The boxes of two new rolls, seeds 131 and 132 (24 of 256^3 at 9.6 um; those with over 18 voxels of papyrus a turn left out: 132-007), as drawn, and painted by the net of step 10,000, each box in the look of the scan it was fitted to and in three drawn by chance, every scroll as likely. `pressed-1`, `pressedm-1`, `nearm-1` and v3 read the middle 192^3 of each. Only paintings that pass `paintcheck.py` count; a box without one is left out altogether.
    - **Two figures, by the exact labels:** *next sheet*, the share of places from which the net does not count one turn (within a half) to the next sheet along the exact normal; *one sheet*, the share of pairs at the same depth of one sheet, 110 to 130 voxels apart, whose phases differ by over half a turn: the ladder's 120-voxel line. Means over boxes; errors by drawing the boxes anew.
    - **D** = what our net's wrong share gains from unpainted to painted, less what v3's gains on the same boxes.
    - **The look is the cause** if D is 10 points or more, and over twice its error, in either figure for at least two of our three nets, and v3 itself loses no more than 5 points. Then the painted arm goes first.
    - **It is the shape or the damage** if D is under 5 points in both figures for all three. Then the painted arm can wait.
    - **Between the two:** part of each, said as a number. **If v3 loses more than 5 points,** the painting itself takes something away or is not real, and the test says nothing about the look.
    - **How real the painting is:** v3's gain, beside `likeness.py`. v3 learned from real scrolls, so a real look should not make it worse.
- **The look test at step 10,000 (26 December 2026, 05:05 UTC): no verdict, by its own marks.** v3 itself reads the paintings worse: one sheet 9.2 -> 15.0 % wrong (+5.8 +- 1.7), next sheet 11.1 -> 15.7 % (+4.6 +- 2.4). Ours hold: `pressed-1` +.9 and -1.7, `pressedm-1` +2.9 and +1.1, `nearm-1` -1.5 and -1.7, all within two errors. 83 of 92 paintings pass the check, in the boxes' own look 20 of 23. The paintings have the scans' greys, but lose the faint lines where sheets are pressed solid and have no bright grains: both are gone before the painter sees a box, by the reduction R.
- **dials** (a test; added 26 December 2026, 05:24 UTC, before a box was painted with them): the same 23 boxes in their own look, painted with R less severe: smoothing 1.2 voxels, k 1 or 0, noise .02 or 0, beside the old 1.5, 3, .05. Among the settings where 9 of 10 boxes pass `paintcheck.py`, the one stands where v3 loses least, both figures added. Chosen with the net of step 10,000, then judged once more with that of step 20,000 by the marks of `look`.
- **The dials (26 December 2026, 06:45 UTC): smoothing 1.2, k 0, noise .02 stands.** v3's loss with the net of step 10,000, next sheet and one sheet added: 14.4 points with the old setting (20 of 23 boxes pass), 5.0 with k 1, **3.9** with k 0 (23 of 23), 3.9 without noise. With the net of step 20,000: 23 of 23 pass, next sheet -.1 +- 1.8, one sheet +3.6 +- 1.2, so v3's mark of 5 points is kept now. The painter was then ended (docs/painter.md, "The real training"): it keeps the shapes it is given. What our nets lose there: see the next line.
- **The look test at step 20,000 (26 December 2026, 07:38 UTC): it is the shape or the damage, by its marks.** The 23 boxes in their own look, painted with that setting: v3 +3.3 points on one sheet and -.6 on the next sheet (under 5, so the test counts), `pressed-1` +.5 and -1.0, `pressedm-1` +.3 and -.5, `nearm-1` +.2 and +.6. D is under 5 points in both figures for all three nets. The painted arm can wait.
- **reduced** (a test; added 26 December 2026, 05:24 UTC, before a box of the ladder was reduced): the look taken out of the real boxes. The ladder's five boxes (volcomp) go through the painter's reduction R (smoothing 1.5, k 3, noise .05; air and papyrus read from each picture by itself, given out as 50 and 125) and all nets read them as they read the ladder. **The control:** rolls 131 and 132, 23 boxes, reduced the same way. Part of it is known already, from the look test: there R alone changes one sheet by -6.5, -3.9, -3.4 points for `pressed-1`, `pressedm-1`, `nearm-1` and by +2.5 for v3, and presses the turns flat (.77 to .82 of the true ones), which makes one-sheet errors look small. So two figures are needed:
    - **G**, one sheet: wrong at 120 voxels, our net's less v3's, round and along, the mean over `r3`, `r4`, `r5`. Plain: `pressed-1` 29.5 points, `pressedm-1` 29.9, `nearm-1` 28.9. **Fall** = what G loses by R, less what the same difference loses on the control.
    - **N**, the next fibre of the same way: the share of pairs not within half a turn of one (`turns.py`, `off`), our net's less v3's, the same three boxes; it does not reward a flat phase.
    - **It is the look** if for two of our three nets the fall is half of the plain G or more, over twice its error, and N does not rise by over 5 points beyond the control's.
    - **It is the shape or the damage** if the fall is under a quarter of the plain G for all three. **Between:** part of each, as a number.
    - **No verdict** if v3 loses over 15 points on the ladder by R: then the yardstick is gone.
- **The reduced test (26 December 2026, 05:29 to 05:40 UTC): between, by its marks; with the turns made equal nothing falls.** One sheet at 120 voxels, wrong %, the mean over `r3`, `r4`, `r5`, less v3's:

    | net | G plain -> R | control's change | fall | of the plain G | N, rise beyond the control's | with equal turns: plain -> R, fall beyond the control's |
    |---|---|---|---|---|---|---|
    | `pressed-1` | 29.5 -> 23.1 | -8.9 | -2.6 +- 3.1 | -.09 | -11.5 +- 7.2 | 19.3 -> 28.2, -10.6 |
    | `pressedm-1` | 29.9 -> 6.3 | -6.4 | 17.1 +- 2.5 | .57 | -1.6 +- 7.7 | 20.8 -> 21.9, +1.8 |
    | `nearm-1` | 28.9 -> 17.9 | -3.2 | 7.7 +- 3.4 | .27 | +3.7 +- 6.5 | 22.5 -> 28.3, +1.9 |

    Only one of three nets passes the mark for the look, one stays under the mark for the shape: between. But `pressedm-1` counts .63, .62 and .46 of the turns on `r3` to `r5` after R (1.14, 1.04, 1.06 before), more flattened than on the control, and a flat phase makes no one-sheet errors; N did not catch it. So a second reading, **thought of after the first was seen**: every net's phase stretched until it counts one turn from a fibre to the next of its way, plain and R each by its own figure. Then no net's gap to v3 falls by more than 2 points beyond the control (error about 4). **What we take from it:** the look, as far as R takes it away, is not shown to be the main cause, and at most about half the gap at two errors; what R leaves, shape and damage, still separates real boxes from ours.
    - v3 loses nothing on the real boxes by R (-.9 points on `r3` to `r5`; turns kept a tenth fewer): where papyrus is and where air is suffices to read them. On our drawn boxes it loses 3.3 points and 6.4 at the next sheet: ours have more places where the seam between two sheets is too faint to live through R.
- **All nets once more, with equal turns (26 December 2026, 05:48 UTC): none beats the old generator.** The second reading of docs/ladder.md over every net scored so far. One sheet at 120 voxels, wrong %, round and along together:

    | net | `r3` - `r5`, plain | with equal turns | less `old-1` | `r1`, `r2`, with equal turns |
    |---|---|---|---|---|
    | WSM v3 | 13.5 | 13.9 | -20.6 +- 1.0 | 4.8 |
    | `old-1` | 52.9 | 34.5 | | 10.5 |
    | `simple-1` | 52.5 | 44.2 | +9.7 +- 1.6 | 12.5 |
    | `frayed-1`, `frayed-2` | 56.4, 59.4 | 35.3, 37.3 | +.8, +2.8 +- 1.4 | 9.1, 11.9 |
    | `pressed-1` | 43.0 | 33.1 | -1.3 +- 1.2 | 10.0 |
    | `pressedm-1` | 43.4 | 34.7 | +.3 +- 1.1 | 11.3 |
    | `frayedm-1`, `nearm-1` | 57.9, 42.4 | 36.2, 36.4 | +1.7, +1.9 +- 1.2 | 12.2, 13.1 |
    | `warpm-1` | 44.3 | 33.7 | -.8 | 12.4 |
    | `redrawnm-1` | 44.8 | 36.1 | +1.6 | 10.0 |

    What the drawings, the mended net and `--near` changed on the pressed boxes is how many turns a net counts, not how well it stays on a sheet: there all but `simple-1` lie within 3 points of each other and 20 above v3. All of ours were trained on the same eight rolls (`old-1` on boxes of its own generator).
- **steps** (a look, no arm and no test; added 26 December 2026, 05:54 UTC, before a place was drawn): where do our nets step to a neighbouring sheet on `r3` to `r5` where v3 does not? Two points of one fibre, 120 voxels apart, over half a turn apart with equal turns for at least two of `pressed-1`, `pressedm-1`, `nearm-1` and not for v3; twenty of them by seed 1, 7, 7 and 6 a box, each from another place of the box (tiles of 2 x 2). A picture of each: the box, the fibre, our phase, v3's; sorted by eye into pressed solid, sheet broken, sheet splits, sheet ends, strongly bent, none of these. **To understand, not to fit:** no figure measured there goes into the generator; its figures come from the painter's list of scrolls (`data/painter.tsv`), never from the ladder.
- **The look at the steps (26 December 2026, 05:57 UTC).** By one eye, once, the nets' lines in the picture: **pressed solid 10** (1, 2, 3, 4, 7, 10, 11, 17, 19, 20), **sheet broken 5** (5, 6, 12, 15, 18), **strongly bent 3** (9, 13, 14), **sheet splits 1** (8), sheet ends 0, none of these 1 (16, at the box's edge). In most of them there is no step at all: our phase slides across the sheet over the whole way, slowly, while v3's lines keep to it.
    - **Against all pairs** (8,000 a box by seed; a count of kinds alone says nothing without what is usual there): wrong %, equal turns, by how grey the fainter of the two seams beside the sheet is, in fifths from open to solid: v3 19, 15, 15, 14, 16; `pressed-1` 25, 33, 37, 38, 39; `pressedm-1` 33, 33, 34, 36, 43; `nearm-1` 31, 37, 41, 40, 43; `old-1` 31, 35, 36, 37, 42. v3 does not mind a seam it cannot see, ours do; the gap to v3 is 6 to 13 points in the most open fifth and 23 to 28 in the most solid. This comes from `r3` and `r4`; on `r5` ours are as bad everywhere.
    - **Slide, not step:** where a net is wrong, the steepest 24 of the 120 voxels hold half of the change for ours (.51 to .54), .70 for v3.
    - The bend of the sheet could not be judged this way: the CT's own normal is too noisy place by place.
- **The same on drawn boxes (26 December 2026, 06:11 UTC): there our nets hold a sheet through solid places.** 23 boxes of the new rolls 131 and 132, which no net has seen; 400 ways of 120 voxels a box, along a sheet by the exact turns; the seam's grey measured as on the ladder and sorted into the ladder's fifths; equal turns. Wrong %, open to solid (drawn / `r3` to `r5`):

    | net | 1 (open) | 2 | 3 | 4 | 5 (solid) |
    |---|---|---|---|---|---|
    | WSM v3 | 4 / 19 | 17 / 15 | 13 / 15 | 13 / 14 | 14 / 16 |
    | `pressed-1` | 6 / 25 | 17 / 33 | 21 / 37 | 18 / 38 | 16 / 39 |
    | `pressedm-1` | 7 / 33 | 22 / 33 | 17 / 34 | 17 / 36 | 16 / 43 |
    | `nearm-1` | 12 / 31 | 23 / 37 | 25 / 41 | 22 / 40 | 23 / 43 |

    v3's tiles on the ladder are 192 voxels a side (its usual ones), as ours are. So on drawn solid places our nets are nearly as good as v3 with the same window, and only on real ones 23 to 27 points worse: **neither the window nor the kind of net is shown to be the limit there; what is drawn as solid is not what is solid in a scan.**
    - **How much of our boxes is that solid** (share of such ways in the ladder's fifths, 20 each there): 131 and 132 67, 5, 4, 5, 19 %; the pressed boxes the nets learned from 56, 6, 4, 9, 24 (`s21`), 52, 9, 10, 13, 16 (`s24`), 75, 10, 7, 5, 3 (`s27`); the first new roll 64, 6, 5, 9, 17 (`s201`); the old generator's 95, 4, 1, 0, 0. Solid places are there; the half open ones between are what is rare: 15 to 30 % where the ladder has 60.
    - **More of it is not shown to help:** `old-1` never saw a solid place and is as good on the most solid fifth of the real boxes (42 %) as those that did (39 to 43).
    - Not the same ruler on both sides: the ladder's ways are traced fibres, which are not found everywhere; the drawn ones start at any place of papyrus. Greys: air and papyrus known on the drawn boxes, the 3rd and 90th of a hundred on the ladder's.
- **view** (a look; added 26 December 2026, 06:16 UTC, before it was run): how much surrounding does a net need to hold a sheet through a solid place? On `r3` to `r5` 120 cubes a box, drawn by seed 1 about the middle of a traced way; WSM v3 reads each cut to 128, 160, 192 and 256 voxels, `pressed-1`, `pressedm-1` and `old-1` to 128, 160 and 192. Counted on the ways of 120 voxels that lie in the middle 128, the same ones at every size; equal turns, each size by its own count of turns; by the ladder's fifths of the seam's grey. **v3 lives on its surroundings** if its most solid fifth rises by 8 points or more from 192 to 128. At 256 it says little: it never saw such a window in training, and is known to lose turns there. Nothing is fitted to it.
- **The view (26 December 2026, 07:30 UTC): v3 does not live on its surroundings.** One sheet over 120 voxels with equal turns, mean of `r3` to `r5`, 10,413 ways in 360 cubes, by the side of the window; then the most solid fifth:

    | | 128 (1.23 mm) | 160 | 192 | 256 |
    |---|---|---|---|---|
    | v3 | 15.3 +- .6; 15 | 13.9; 10 | 14.5; 10 | 13.6; 10 |
    | `pressed-1` | 38.2 +- 1.3; 56 | 37.7; 56 | 37.5; 54 | |
    | `pressedm-1` | 35.0 +- 1.2; 49 | 35.0; 50 | 37.3; 54 | |
    | `old-1` | 37.9 +- 1.1; 50 | 34.9; 45 | 34.8; 41 | |

    What v3 knows and ours do not lies within 1.2 mm of a place. A wider window alone will not close the gap. (Nothing is said on counting over many turns.)
- **cues** (a look, no arm; added 26 December 2026, 09:24 UTC, before a box was altered): what does v3 read in a real solid place that ours do not? It needs 1.2 mm and no look ("The view", "reduced"). `r3` to `r5` altered by the picture's own normals and read again by v3, `pressedm-1` and `redrawnm-1`; the greys of the seams are taken from the unaltered boxes.
    - `plane3`, `plane6`: smoothed within the sheets' plane, sd 3 and 6 voxels (28 and 56 um), nothing across them. The texture of the fibres and the ends of lenses go, the stack of layers stays.
    - `cross1.5`: smoothed across the sheets only, sd 1.5 voxels (14 um). Thin lines go, all that lies in the plane stays.
    - **Marks:** v3's wrong share with equal turns in the two most solid fifths. 10 points more than unaltered: it reads what was taken away. Under 5: it does not need it. The same for our nets, to see whether they read the same thing worse or another thing.
    - What the alterations did, measured before a net read them (sd of the grey difference over 3 voxels, unaltered = 1, `r3` `r4` `r5`): in the plane `plane3` .37 .40 .40, `plane6` .27 .30 .29, `cross1.5` .71 .67 .72; across the sheets `plane3` .74 .79 .72, `plane6` .56 .62 .51, `cross1.5` .63 .55 .61. So the plane's smoothing does take contrast across the sheets, since sheets bend and normals err. `plane6` and `cross1.5` take about as much of it: the two against each other tell what the plane's texture is worth.
    - **Result** (09:31 UTC; wrong share over 120 voxels with equal turns, mean of `r3` to `r5`; in brackets the two most solid fifths, errors 1 for v3 and 2 for ours):

      | net | unaltered | `plane3` | `plane6` | `cross1.5` |
      |---|---|---|---|---|
      | v3 | 13.9 (14, 16) | 15.6 (15, 17) | 16.0 (15, 18) | 14.2 (13, 16) |
      | `pressedm-1` | 34.7 (36, 43) | 34.0 (37, 43) | 33.7 (35, 42) | 39.5 (40, 49) |
      | `redrawnm-1` | 36.1 (41, 42) | 32.7 (37, 41) | 30.8 (34, 39) | 48.7 (54, 61) |

      v3 stays under 5 points everywhere: it needs neither the texture in the plane nor the thin lines. Our nets read another thing. They lean on the thin lines, `redrawnm-1` by 12 to 19 points, and the texture in the plane misleads it a little (5 points better without).
    - **How coarse does v3 read?** Added 09:32 UTC, before these were made: `cross3` and `cross4.5`, smoothed across the sheets only, sd 3 and 4.5 voxels. A pattern of one sheet's period (14 to 18 voxels) keeps about half and a fifth of its height. Mark: the first of them where v3's two solid fifths lose 10 points is past the scale it reads at. If it holds at `cross3`, what counts in a solid place is how grey changes over a whole sheet, and none of our figures of lines measures that.
    - It tells what to look for in the painter's scrolls. No figure from here goes into the generator.
- **The gate of `drawnm-1`, before its boxes (26 December 2026, 07:45 UTC): the lines are right, the faint seams are gone.** f5df962 on rolls 131 and 132, 23 boxes, beside the painter's real boxes. *Lines inside a sheet and between two* (`tools/inner.py`, 2.4 um): .46 and .50 of the way to air, real .41 and .43, before .43 and .61. At 9.6 um .28 and .39, before .19 and .46. *`tools/shapes.py`* from 10 to 95 % papyrus: every figure of how far a layer runs is now as in real boxes (.1 mm on .41, real .42; .4 mm on .16, real .14; ends .14 and .14). *But `tools/faint.py`,* how grey the fainter seam beside a sheet stays over 1.15 mm: over .47 lie 7 +- 2 % of the ways in real boxes (70 boxes), 13 +- 4 % in the ten new rolls as drawn for `rollsm-1`, 21 +- 8 % in `pressedm-1`'s, and **0 % in 131 and 132 as f5df962 draws them** (4 +- 4 % in five boxes of roll 201). On the ladder's three hard boxes it is 40 %. So the places our nets fail on would hardly be in the arm at all, and the nets read this drawing more easily, not less: next sheet wrong for v3 8.6 % (old drawing 12.3), for `pressedm-1` 4.0 (7.2). The arm waits for faint seams with broken lines; `redrawnm-1` goes first.
- **painted:** the painter over the frayed boxes, or over the simple ones if there are none; it is to be compared with the arm it was painted from.
- **Judged** by docs/ladder.md's rule on the volcomp copies it was frozen for. The same scores on the raw scan are given beside them and decide nothing.
- **Compared:** every arm with `old`; `frayed` with `simple`; `painted` with its source. All checked on the simple boxes of 31 and 32.
- One seed an arm: the ladder's errors cover the choice of places, not another training run, so a small win is a hint until a second seed says the same. A win of `old` is a result like any other.

### 4 and 5. The canary

    VAL=val.txt PAINTED=painted.txt sh tools/canary.sh /data/canary simple.txt        # arms: new (simple), painted, old

It first makes the old generator's scrolls on the CPU, then trains the same net three times, 60,000 steps of two windows of 192^3 at 9.6 um from the same seed. Measured on the laptop: .17 s a step, 2.8 hours an arm. `SEEDS="1 2"` for a second seed, if the first leaves two arms within two errors of each other.

**Stop an arm when** its loss is not a number, when its share of wrong steps on `val.txt` has not fallen between 15,000 and 30,000, or when a step takes over .3 s. An arm that is stopped is reported so, not scored as if it had finished.

*Exception for the old generator's arms, both seeds, made on 25 December 2026 at 20:14 UTC, after `old-1` had met this rule and before any old arm was scored:* `val.txt` holds only boxes of the new generator, which these arms never train on. There the figure says how foreign the boxes are to the net, not whether it learns. For them the second condition is instead: the arm's own training loss, averaged over 1,000 steps, is higher at 30,000 than at 15,000. `old-1`: on `val.txt` 12.3 % of places over half a turn off at 12 voxels at step 15,000, 15.5 % at 30,000; its own loss 2.03, then 1.72. It was stopped at step 30,700 and went on from its checkpoint of step 30,000; the 700 steps done twice gave the same losses and gradient norms to the last digit written. The frayed arms train on other boxes than `val.txt` too, but `frayed-1` had not met the rule.

*The same rule for `frayed`, `pressed` and `painted`, all seeds, from 25 December 2026, 21:05 UTC (`frayed-1` was scored by then and had passed the first rule; `frayed-2` was at step 3,000, no other of these had begun):* `val.txt` holds only simple boxes, which are foreign to these nets too, and the figure jumps for them: `frayed-1` 1.0 % at step 10,000, 5.6 % at 15,000, 1.0 % at 30,000. Such an arm is stopped only if its own training loss, averaged over 1,000 steps, is higher at 30,000 than at 15,000. `simple` keeps `val.txt`, whose boxes are of its own kind. Not a number, or over .3 s a step, stops any arm as before.

### 6. The ladder

The same command goes on to fetch the five real boxes and score all arms and WSM v3 on them; `canary.txt` ends with the verdicts by docs/ladder.md's rule, which is **frozen from the moment step 5 starts.**

| what comes out | what it means | then |
|---|---|---|
| simple or painted beats old | the 3D scrolls are worth it | more scrolls (16, 64), longer, 256^3 windows |
| painted beats simple | the look matters | the painter's training goes on; else it is dropped |
| all three lose the turns | the nets fail on real CT whatever they learn from | docs/questions.md, H, in its order: first the synthetic boxes of `val.txt` |
| new loses to old | our shapes or damage are wrong | parted layers and strands first (docs/questions.md, "What still looks wrong") |
| any arm beats WSM v3 | not expected from 3 hours of a small net | a second seed before a word is said about it |

**For the next crushed scrolls:** the crush pressed sheets on each other at their bare thickness, so pressed places came out 93 to 102 um from sheet to sheet, against 132 to 165 in real ones, whose loosened papyrus takes up that room. Tonight's scrolls were widened afterwards (`tools/spread.py`). New ones are rolled and crushed as sheets 1.6 times as thick as their papyrus (`roll --pad 1.6`, `crush --pad 1.6`; `make.sh` does both), and written with the papyrus' own thickness; `docs/design.md`, "Pressed as loosened papyrus". They need no `spread.py`.

**What is likely to hold it back:** real sheets part into strands and ours do not; real scans are coded with loss in cubes of 16^3, whose faces show, and our boxes, painted ones too, have none; the .3 mm between points cannot carry the finest crinkles of real papyrus.

PHerc0332 is not touched in any of this.
