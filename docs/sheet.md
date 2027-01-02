# Made-up CT of flat sheets

`src/sheet.c`: a diffusion net that draws the CT of a flattened sheet with ink where it is asked for, in the look of a given scroll and scanner. Stage 2 of "From a text to a scroll" (docs/next.md). Everything it makes is marked as made: `made` in the file's name, "MADE UP" in the picture.

## What it is

- **A window:** 256 x 256 pixels of 9.362 um by 24 layers while it learns, whole pieces of 640 x 640 when it draws; papyrus first, the written face at layer 16 of 32.
- **What it is told:** the ink (the mean of three readers' maps, Reader V3, V4 and Studio; left out one time in ten, with holes in it .15 of the time), the sheet's own shape blurred by 1.5 to 12 voxels (left out .4 of the time), the scroll and the scanner (each left out now and then).
- **How a scan becomes another:** noise is put on the scan part of the way and taken off again while the net is told other ink. How far is the one dial, `FROM`: the noise over the picture. At .5 only the grain is drawn anew, at 4 little but broad shades of the scan is left, `inf` draws from nothing. With `INVERT 1` the noise is not drawn by lot but found, by walking the net's steps backwards with the scan's own ink.
- **Strength of the ink:** `GUIDE`, 1 as learnt, more for stronger; `G:X` besides leads away from the scan's own ink, X strong. Its faint end is to be held against real faint ink before it is used for teaching (docs/next.md).
- **The ground it learns from:** sheets of 16 free scrolls; never the reserved thirds, never the scrolls that ink or winding nets are tested on. PHerc0139 and PHerc0814 are closed to every painter, so they are its test.

`sheet.c`'s head has the commands; `tools/sheetjudge.py` reads and scores.

## The test, written on 1 January 2027, 21:05 UTC, after a trial of 300 steps that only showed that the program runs, before any number of a trained net

**Ground:** 24 windows each of PHerc0139 and PHerc0814, drawn by lot among the hundred of each with the most ink that the three readers agree on. Each window of the one is scan A for a window B of the other: 48 pairs, both ways. The net has never seen either scroll, so it is told the scanner and no scroll.

**Pieces:** for each pair A with B's ink at noise .5, 1, 2, 4 and from nothing; and at the middle step (2): A with its own ink, A told "no ink", A told nothing, and A with B's ink by found noise. All with the same seed rule, guide 1, no shape told.

*Changed on 1 January, 22:15 UTC, after looks at kept-back windows of the learning scrolls and before a window of the two test scrolls was made or read:*
- **The ladder is 4, 8, 16, 32 and from nothing.** At 4 the old ink still stands: strokes are fifty pixels wide, and their mean outlives much more noise than a pixel does.
- **The guidance has two dials,** `G:X`: how strongly B's ink is followed, and how strongly the net is led away from A's own, which it can be told since the readers' map of A is there. One dial for both either left A's strokes standing or carved them out below blank papyrus. *(the exact rule, written at 22:58 UTC, before the trained net was there: noise 8, 16 and 32, each with 4:1, 4:2, 6:1.5, 6:2.5, 8:2 and 8:3, on ten pairs of the learning scrolls' kept-back windows. Taken is the setting where V5 finds the asked ink best among those whose left of A lies between .46 and .54; if none does, the one nearest to .5. Two within .01: the lower noise.)* Both dials and the middle step are chosen on kept-back windows of the learning scrolls when the training has ended, and written here before the test, which is run once.
- **Two base arms stand beside it:** guidance 1, as first planned; and no net at all: the mean grey that ink adds in A's own scroll, layer by layer, pasted on for B's ink and taken off for A's. PHerc0139 and PHerc0814 are in no fit, so there the mean of all learning scrolls is pasted.
- **Marks 2 and 4 have a lower bound as well,** .45: a look at the learning scrolls gave .24, which the old wording would have passed.
- **The grey that made ink adds** is measured beside the readers' answers: the slope of the grey against the asked ink, layer by layer, less the same slope before the change, as a share of real ink's. Guidance over 1 could simply draw ink too strongly.

**Judges:** Reader V5, which gave no hint and teaches nothing here, decides. Our small 2D net is the second. Reader V3, V4 and Studio are reported and decide nothing: the net was taught their maps, so that they find them again is no proof.
Ink asked for: pixels where the three readers' mean on the real scan is .5 or more; blank: .3 or less; the rest does not count. *(First written as .1, and changed on 1 January, 21:45 UTC, before a trained net had made anything: the readers never say so little; on blank ground their mean is .24, and two thirds of all ground lie under .3.)* Numbers are AUC over the pixels of all pairs, spread by drawing pairs again.

**What is held against what:**

| | compared with |
|---|---|
| *asked*: a judge's map of the made piece against B's ink | *its ceiling*: the same judge's map of B's **real** scan against the same ink |
| | *turned*: the same map against B's ink turned by 180 degrees and shifted: chance |
| *left of A*: the map of the made piece against A's ink, only where B has none | *A on A*: the same on A's real scan |
| *level on ink*: the judge's mean answer on the asked ink | the same on B's real scan |

**Marks,** for V5, at one and the same step of the ladder:

1. **The asked ink is there:** *asked* at most .05 under *its ceiling*, and *turned* between .45 and .55.
2. **The old ink is gone:** *left of A* between .45 and .55. Under .45 the old strokes still show, as places that look less inked than blank papyrus.
3. **It is not plainer than real ink:** *level on ink* at most 1.15 times the real one (and the grey it adds, measured as below, is given beside it), and *asked* not more than .02 above *its ceiling*. Ink that is easier to find than real ink teaches a net nothing about finding more.
4. **The net did not just copy:** told "no ink", *left of A* between .45 and .55; told its own ink, *asked* within .05 of the ceiling.

All four at one step: the swap works on sheets of scrolls the net has not seen. One or two missing: said so, with the step where each holds. The ladder's two ends are there to show that the test can fail: at .5 the old ink should still be there, and from nothing nothing of A is left.

**A real one or a made one?** Then a small net is taught to tell real windows from made ones, on scrolls of the learning ground, and asked on PHerc0139 and PHerc0814: its AUC by scroll, and for the same scan at every step of the ladder. No mark: it says what gives the made ones away, and that decides what is mended next. Real windows go through the same cutting, layers and compression as made ones, or the critic learns that instead.

**What this test does not say:** whether made sheets help to find more ink in real scrolls. That is the deciding test of docs/next.md.

## The second way: only strokes are drawn anew (written on 2 January 2027, 00:33 UTC, before any number of it)

**Why.** Looks at kept-back windows show the first way's fault: at the noise that takes the old ink away, the long threads of the papyrus come back as short pieces. But only the strokes have to change. `sheet make --keep R` puts the scan back at every step everywhere but on the scan's own strokes, the asked ones and R pixels round them (R = 12, .11 mm); so the
net fills strokes in, in tune with what stands round them, and the rest is the scan to the last grain. From nothing (all noise) is allowed then: what lay under the old stroke is gone by construction.

**The trap, and decoys.** An ink net taught on such sheets could learn "redrawn ground is ink". So the strokes of a third window are redrawn as well and told blank, and so are A's own. The judge has one column more: *on decoys*, its map on decoys against ground of A that was left alone, neither inked nor asked.

**The choice,** by the same rule as above, on the same ten pairs: noise 16, 32 and from nothing, each with 1, 2, 3, 4 and 6 (and for 16 and 32 also 4:2 and 6:2.5); among those whose *left of A* lies between .46 and .54 and whose *on decoys* lies there too.

**The test:** the same 48 pairs, once; marks 1 to 4 as above, and

5. **Redrawing alone is not ink:** *on decoys* between .45 and .55.

**Which way the made ground of the deciding test is drawn:** the second, if it meets marks 2 and 5 and its *asked* is not more than .05 under the first way's; else the first. Settled here, before either is tested and before any ink net is taught.

**How far threads run** (`sheetjudge.py threads`): the papyrus under the written face, less all that is wider than 6 pixels, its likeness with itself 16, 48 and 128 pixels on along the threads; given for both ways and the real scans beside the results. No mark.

## The third way: as the second, each dial only where it has something to do (written on 2 January 2027, 01:46 UTC, after the second way's choice on the kept-back pairs and before any number of this way)

**Why.** The second way found no setting: on the kept-back pairs every guidance strong enough to bring out the asked ink left redrawn blank ground blanker than any papyrus (*on decoys* .14 to .33 at guidances of 3 and more). A strong G says "follow what you are told" everywhere, and blank ground is told blank. So: `G:X:B`, G on asked ink, X on the scan's own strokes where none is asked, B on all other ground.

**The choice:** the same ten pairs, `--keep 12` with decoys; from nothing 4, 6, 8 each with B .5, .75, 1; noise 32 with 6:2 and 8:2, each with B .75 and 1. The second way's rule: *left of A* and *on decoys* both in .46 to .54, of these the best *asked*; none: the one whose worse of the two is nearest to .5; two within .01: the lower noise.

**The test:** the same 48 pairs, once, marks 1 to 5. It is the third time that these pairs are asked, and nothing but this choice may be taken from them; a pass here counts as a pass on these two scrolls, no more.

**If it meets marks 2 and 5** and its *asked* is not more than .05 under the first way's, the deciding test gets a third arm, real and made ground of this way, two seeds, same recipe, held against the same real arm.

## Results

**The choice for the first way** (written on 2 January 2027, 01:06 UTC, before a number of the test was looked at). The net after its 60,000 steps; ten kept-back pairs of the learning scrolls, 18 settings, four of them with the old ink at chance. By the rule: **noise 32, dials 8:2**. There V5 finds the asked ink at .988 (the same ink in its own real scan: .988), A's ink at .469, and its answer on the ink is as strong as on real ink (.488 and .488).
Halfway through the training no setting had come near this (.906 and .464 at noise 16). At noise 16 with the same dials: .977 and .517.
*(Found afterwards: for these pairs the net was told neither scroll nor scanner, a file with their names was missing. In the test it is told the scanner, and no scroll. Nothing was chosen anew for it.)*

**The two-sided test, first way** (run once; read on 2 January 2027, 01:28 UTC; 48 pairs of PHerc0139 and PHerc0814, which the net has never seen). V5's answers:

| noise | asked (ceiling .986) | turned | left of A (on A itself .985) | level on ink (real .569) |
|---|---|---|---|---|
| 4 | .611 | .482 | .814 | .311 |
| 8 | .782 | .490 | .644 | .322 |
| 16 | .893 | .495 | .486 | .353 |
| **32, the chosen one** | **.935** | .513 | **.392** | .369 |
| from nothing | .917 | .503 | .475 | .348 |
| 32, told its own ink | .945 | | | .372 |
| 32, told "no ink" | .490 | | .328 | .251 |
| 32, told nothing | .502 | | .585 | .279 |

| mark | asked for | got | |
|---|---|---|---|
| 1 the asked ink is there | at most .05 under the ceiling; turned .45 to .55 | .051 under; .513 | missed by .001 |
| 2 the old ink is gone | .45 to .55 | .392 | **missed**: the old strokes are taken out too deeply and look less inked than blank papyrus |
| 3 not plainer than real ink | level at most 1.15 x real | .65 x | met; but the made ink is fainter than real |
| 4 it did not just copy | told none: .45 to .55; told its own: at most .05 under | .328; .041 under | half missed, for the same reason as 2 |

**So the swap does not pass on scrolls that the net has never seen.** What was asked is drawn, and on PHerc0814 nearly as well as real ink (.968), on PHerc0139 less well (.899). On the scrolls it has learnt from, kept-back windows, the same setting gave .988 and .469, with ink as strong as real: most of the gap is the strange scroll, not the setting.
The small net says the same (.959, .364); Studio, which had taught it, less (.832). That leading away from A's ink costs more on a strange scroll was not foreseen: one dial chosen for all scrolls is too strong for some.

**Beside it, the same 48 pairs:**

| | asked | left of A |
|---|---|---|
| the net, the chosen dials, noise 32 | .935 | .392 |
| the net, guidance 1, noise 32 | .642 | .612 |
| no net: real ink's mean grey pasted on twice as strongly, A's taken off | .582 | .973 |

- So the two dials do nearly all of it, and a mean profile does nearly nothing: what the readers see is not a brighter layer alone.
- **Grey:** the chosen setting adds 1.29 times as much grey as real ink has (from nothing: 3.5 times). Ink that is brighter than real and still harder to find: another sign that its grain is not yet right on a strange scroll.
- **Threads** (likeness with itself 16, 48 and 128 pixels on): real .184, .092, .035; noise 16 .103, .039, .018; noise 32 .079, .024, .014; from nothing .056, .017, .013. The first way cuts the threads, as the pictures show.

**The second way's choice** (19 settings on the ten kept-back pairs): none had both the old ink and the decoys at chance. Nearest: from nothing, guidance 1, *asked* .668, *left of A* .386, *on decoys* .451; at guidance 6 *asked* .946, .290, .214. By the rule written before, this setting goes into the test, and the made ground of the deciding test is drawn the first way unless it passes there.

**The second way's test** (from nothing, guidance 1; 48 pairs, run once): asked .632, left of A .419, on decoys .373, level on ink .295. Marks 1, 2, 4 and 5 missed: **not passed**, as the choice had let one expect. Made ground is drawn the first way.

**The third way's choice** (written at 01:57 UTC, before its test was read; 13 settings on the ten kept-back pairs): from nothing, dials **8:0:.5**: *asked* .946, *left of A* .455, *on decoys* .473, level on ink .485 (real .488). None had both in .46 to .54; this one is nearest. A gentle hand on blank ground does what it was meant to: with the same 6 everywhere the decoys stood at .214.

**The third way's test** (48 pairs, run once, read at 02:29 UTC; V5):

| mark | wanted | got | |
|---|---|---|---|
| 1 the asked ink is there | at most .05 under .986; turned .45 to .55 | .906, .080 under; .503 | missed |
| 2 the old ink is gone | .45 to .55 | .471 | met |
| 3 not plainer than real ink | level at most 1.15 x real | .67 x | met; fainter than real |
| 4 it did not just copy | told none: .45 to .55; told its own: at most .05 under | .448; .058 under | both missed by a little |
| 5 redrawing alone is not ink | .45 to .55 | .456 | met, **but only in the mean of the two scrolls**: PHerc0139 .586, PHerc0814 .322 |

**Not passed either,** though nearer than the others: nothing of the old ink, and the scan round the strokes untouched. Mark 5 hides two errors that cancel: on the one scroll redrawn blank ground looks a little inked, on the other too empty. The net does not know these two scrolls, and its picture of their blank papyrus is off, to either side.
By the rule written before (marks 2 and 5, *asked* within .05 of the first way's .935) the deciding test gets its third arm. These pairs have now been asked three times; a fourth way would need two other scrolls.

**Threads, third way:** .091, .028, .014 (first way .079, .024, .014; real .184, .092, .035): hardly better. With the scan's old strokes, the asked ones, the decoys and their rims some three fifths of a window are redrawn, and there the threads are as short as before. What the second and third way were meant to save they do not save; that needs a net that sees farther along a thread.
