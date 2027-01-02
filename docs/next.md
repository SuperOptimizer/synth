# Next

## The goal, and the judge that decides (1 January 2027, written before any number of it)

**Synthetic scrolls and synthetic ink are to be real enough that nets trained on them reveal more ink in the real scrolls.** That a painted sheet looks real, and that today's ink nets read it, are steps on the way and decide nothing.

**The judge is an ink net.** The same small flat net (2.8 M numbers, random start weights) is taught twice over: on real ground alone, and on the same real ground with made ground added. Same steps, same rate plan, two seeds each. Both are read on ink that was drawn by hand or photographed, on eight scrolls that neither this net nor any net that made the ground (painter, stroke net) ever saw:
PHerc0841, 0009B, 1667, 0500P2, 0172, 0846A, 0846B and Paris 4. **These eight are therefore closed to the painter and to the stroke net too**, plain as the writing on some of them is, and so are their looks: no made sheet wears the style of one.

| | measured | the mark |
|---|---|---|
| A, all places | AUC of drawn ink against the written face's blank, mean over the eight scrolls. One run's error is about .007, so the difference of two means of two seeds has about .007 as well | a gain of .014 or more, and up on at least 6 of 8 |
| **B, weak places** | the same, but only squares where the mean of today's three readers stays under the cut that marks a tenth of the blank; ink **and** blank are taken from such squares alone, so a net that knows no more than the readers' "nothing here" gets .5 | a gain over the real-ground net of two standard errors over the scrolls, while A does not fall by more than .007 |

- **B is the one the goal asks for.** B reached: made ground shows ink that today's nets miss. A alone: more of what they see already. Neither: this made ground teaches nothing, and that is what will be said.
- Taking blank from weak squares too is what keeps B honest: if only the ink were picked by the readers' misses, any net that merely disagrees with them at random would seem to gain.
- How many weak squares each scroll has is counted before any net is trained. A scroll with fewer than 30 of ink does not vote in B; if fewer than five scrolls vote, B cannot decide and that is said before the run, not after it.
- **Counted on 1 January, 22:20 UTC,** before any net: squares of 16 pixels (.15 mm) in the middle of each bench slab; ink if half of it is drawn ink, blank if nine tenths of it is the written face's blank. Weak ink / all ink: 0841 285 / 1137, 0009B 176 / 1223, 1667 788 / 1443, 0500P2 568 / 856, 0172 344 / 1269, 0846A 250 / 406, Paris 4 149 / 1469, 0846B 16 / 286. So seven scrolls vote in B, 0846B does not. The size of .15 mm stands from here on.
- If B is reached, one control before it is believed: the same share of made ground with the ink drawn at full strength only. It says whether the faint ink did it.

**The first run, written on 1 January, 22:30 UTC, before any made ground or any of its nets exists:**

| | |
|---|---|
| net | the small flat net, 2.8 M numbers, random start weights, 17 layers; 20,000 steps of 16 windows of 256, rate 1e-3 falling by a cosine, two seeds an arm |
| arm *real* | the painter's own learning ground: 16 scrolls and pieces, some 1,200 cm2, taught with the mean of Reader V3, V4 and Studio |
| arm *real + made* | the same, and made windows as every third window. A made window: a real scan from that learning ground, with the ink of a window of another scroll of it, in the settings that the two-sided test chose. Taught is the ink that was asked for, at full strength |
| the dial | the guidance of each made window is drawn by lot, from so weak that V5 hardly finds the ink up to the chosen strength. What is taught stays the same, so the net must learn to answer on faint ink |
| read | the bench's slabs, one view, by the same program for all four nets |

- As many steps in both arms, so *real + made* sees a third less real ground. If that alone costs it A, this shows.
- The painter's hints came from the three readers, and so does the ink that is asked for. So no letter in the made ground is one that the readers could not read in some scan; new is only the ground it lies on and how faint it is.
- This run tests the whole chain once. A "no" here says: not with this painter, this much ground, this recipe.

**The trap.** A net that learns ink only where today's readers mark it makes ink that they can see already, and teaches nothing new. Two ways out, both to be tested:

1. *Ink known without a net that reads scans.* Fragments with infrared photographs, and hand-drawn labels, as the hint for a part of the painter's training: there the scan also shows ink that the readers miss. Only what the tables of forbidden ground and of the ink nets' hold-outs leave free, and none of the bench's squares.
2. *A dial for the ink's strength.* We know where we put the ink, so the same letters can be made fainter step by step until today's nets lose them, in the look of scrolls that show little. The faint end is held against real faint ink (photographed or drawn ink at which the readers' answer is weak) in numbers: how far the greys and the grain of inked papyrus lie from bare papyrus beside it, by depth. Not by eye.

**What may be the seed.** As the scan a made sheet starts from, and as the ink put into it: all our published unwraps, all our maps by Reader V3, V4, Studio and the small net, drawn labels that are free to learn from, and sheets with photographs. Reader V5 stays the judge, so its maps are never a hint. Out of made ground that is meant for training, as scan, as ink and as look: the prize's reserved thirds, PHerc0332, 0343, 1218 and 0175A, whatever the ink nets' hold-outs name, and the judge's eight scrolls. They may be looked at in a test that teaches nothing; anything more would carry them into an ink net by the back door.

**Limits.** Small test nets may learn from made ground for this judge. They and their maps stay private and are named "taught on made-up ground". The 3D ink net for the prize takes none of it. Everything made up says so in its file name and in the picture.

## From a text to a scroll

A book, one of the Odyssey say, goes through four stages. Each hands on files, so that any stage can be replaced, and each is judged by itself before the next one is built on it. Formats: docs/interfaces.md, "From a text to a scroll".

| | stage | program | hands on | until it is there |
|---|---|---|---|---|
| 1 | real Greek text, set in columns, in the hand of a scribe and worn like a scroll's | `src/ink2d.c` (a line of work of its own) | a strip's ink, the same strokes before wear, a table of the letters | real ink maps of free scrolls stand in |
| 2 | that ink in the CT of a flat sheet, in a scroll's look | `src/sheet.c` | flat windows as the ink nets read them; the sheet's own texture | |
| 3 | the strip laid on a sheet of its length and height, rolled and crushed | `roll`, `crush`, `breakup`, as they are | a scroll file whose points know their place on the strip | |
| 4 | boxes or the whole scroll drawn and painted, ink carried along | `render`, `paint` | CT, winding volume and **ink volume**, the same box, voxels and axes | |

- **Flat sheets first,** because the judge above is a flat net. Stage 4 is for the 3D ink net later and for the winding net now (the second part of this page).
- **Ink in stage 4 is looked up, not simulated:** every voxel of papyrus knows its place on the flat sheet and its depth in it (`uv.f32`, `w.f32`), so the strip's ink at that place gives the ink volume exactly, through every fold. What is open is how the ink gets into the *picture* there: the 3D painter told of the ink as `sheet` is, or the flat sheet's texture carried over. The first is tried first, since touching sheets and the gaps are then drawn in one go.
- **What it costs is settled before it is run.** A metre of strip 20 cm high is 5,500 flat windows of 6 mm. A whole scroll of 20 cm by 5 cm is some 450 billion voxels of 9.6 um, at 160 s a billion 20 hours of a card. So the first scroll through all four stages is a slice 2 to 3 cm high, which holds four or five lines of every column.


*(The plan below this line is the one of 25 December 2026 for a rented RTX 5090. It is being replaced step by step today.)*

## Whole scrolls for the winding net: the plan (1 January 2027)

**What for.** The winding net (`src/wind96.c` of SuperOptimizer/max) reads 9.6 um and is taught by real unwraps, whose count nobody can vouch for to the last turn. It counts 7 % too few turns on one scroll held back and some 10 % too many on a part of another: most likely it takes the spacing it is used to for the spacing that is there. A made scroll knows its count exactly and can be had at any spacing. So made scrolls are its test first, and its teacher only if the test shows a fault that they can teach away.

**In this order;** a step is begun when the one before it has met its mark or has failed it in writing.

| | step | mark |
|---|---|---|
| 1 | All programs build with today's compiler (mcc 4beda54, nwc 47b0eb4) on Windows and Linux, and the suite passes. *1 January: `bignet` and `meshbox` no longer built, since `cube.c`, which they share, had moved on; mended. The suite on Linux: 0 failed.* | `tests/run.sh`: 0 failed |
| 2 | **Twelve crushed rolls for a test of the count,** 9.6 um, some 40 turns, 20 mm high. Four shapes; each crushed, then widened or narrowed (`tools/spread.py`) to three spacings: .7, 1 and 1.4 of the middle of real scrolls. Breaks and lost sheets by `breakup`, a tenth of the sheet at least in half of them. *Changed on 1 January, 24:05 UTC, before any count: six spacings in place of three, since the net's errors on real scrolls are mostly one wrong scale for a whole scroll: two shapes at 110, 157 and 220 um, two at 130, 190 and 260* | `cross`: no crossing. Over the twelve, the middle spacing of 1 mm stretches covers the real scrolls' 10th to 90th percentile; share of touching neighbours and lean inside the real range of docs/style-measured.md |
| 3 | **The winding volume in `wind96`'s own form:** turns x 256 on cells of 2 voxels, their kinds (read, filled, outside), the centre line, the grey from which a voxel is papyrus. From `T.f32` and `m.u8`, which are exact | a made volume scored against itself gives no error; one shifted by a turn outside a cut is found |
| 4 | **The test:** the newest winding net on the painted rolls. Turns along 200 straight ways a roll from the core outwards, counted by the net against the true ones, by spacing | said either way: the error at each spacing. *It counts by habit* if the error's slope over the spacings (net turns over true ones against the logarithm of the spacing, from 110 to 220 um) is over 5 % and two errors of the four shapes. *It counts what it sees* if every one is under 3 %. Besides: how far its turn distances are off over steps of .6 mm straight across the sheets, by the true distance there, 90 to 240 um |
| 5 | Only if it counts by habit: made rolls as a tenth, then a third of its lessons, against the same lessons without them; judged on the two real scrolls it gets wrong, and on real ones it gets right | the two faults halved, nothing else worse by over two errors |
| 6 | **The look.** What gives our drawing away (docs/critic.md): the pattern inside papyrus, then the faces; layers that lead off the sheet; solid places. The painter goes before new drawing rules, and sheets may move a little if that makes the pictures pass | the critic's AUC on solid places from .9 to .75 or less, and the shift of sheet middles in `paintcheck.py` under a third of a sheet |
| 7 | **The ink in it:** stages 3 and 4 above, on a slice 2 to 3 cm high | the strip read back out of the crushed roll, letter by letter, with no net; then by the ink net. *1 January: `tools/rollflat.py` unrolls a made roll by its own surface; marks laid on a crushed and broken roll come back like the strip by .985, 99.1 % of them inked and .4 % of the blank. The ink net's turn comes when such a roll is painted* |

- **What is painted with what.** The second painter (docs/painter.md) as it stands; rolls are also shown unpainted to the net, so that a fault of the painter is not taken for one of the net.
- **Where things run:** rolls and crushes on a card of our own, short turns; painting of whole rolls and any training on a rented one, within the hourly limit.
- **Held back:** PHerc0175A is the net's test and is not learnt from, neither by painter nor by looks. The ladder's scrolls and the reserved thirds stay closed (`tools/boxes.py` asks).
- **Kept from before:** a good look at the first ten minutes of every run; marks before numbers; a second seed before a claim; boxes of 9.6 um with the same origin lattice, so that parts of a roll fit together.

The runs of December 2026 and what each said: [docs/runs-december.md](runs-december.md).
