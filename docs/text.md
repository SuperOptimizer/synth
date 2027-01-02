# Text to ink: a made-up page in a scribe's style

Greek text in, out the picture of its ink on a strip of papyrus, 18.724 um a pixel, as our ink maps show real writing; the same ink before any loss; and a table of which letter stands where. Any length, any part of it. The next stage turns such a picture into the CT of a sheet and rolls it up.
**Everything here is made up: no real scroll says it.** Pictures say so in their margin and in their file names.

## Use

    sh build.sh script strip inkmap ink2d
    sh tools/text/strip.sh TEXT OUT --style NAME --net ink2d.net --set SET --letters data/text/hands [--seed N] [--verse 1] [--cols A,B] [--wear .. --grain .. --loose ..] [--height .. --gap .. --line .. --slant .. --pen .. --feet ..]

writes `OUT.ink` (worn, as an ink map shows it), `OUT.pen` (the same strokes whole), `OUT.letters` (which letter stands where) and `OUT.txt`, as docs/interfaces.md has them for the next stage. TEXT is Greek in Unicode or Beta Code. `--style A:2,B:1` is a blend: measures in between, and the letters of both hands. `--letters` names the folder with scribes' letters; the table says which scribe writes for which style, and without the folder our own plain letters are used. `--plain 1`
draws without a net. `strip look` makes a picture of a strip, or of a piece of it, with the line in its margin that says it is made up. Everything is C and shell.

## The parts

| | program | what it does |
|---|---|---|
| text and layout | `script lay` | Beta Code or Unicode to capitals as written at the time; columns, lines, margins after a table of measured hands (`data/text/hands.tsv`) |
| letters | `data/text/letters.txt` | pen paths for every letter, two or three forms each, drawn by us; a hand bends them in its own lasting way, each single letter a little more. `data/text/hands`: letters of ten scribes, traced out of photographs of papyri (AL-PUB v2), in the same form |
| strokes to ink | `ink2d` | a 2D diffusion net. Real ink maps are thinned to bare lines and the net learns to draw the real map back, given the lines, how strong the ink stands along them, and other places of the same scroll. Needs no reading of letters |
| wear | `strip wear` | which strokes are lost: patches from .5 mm to 2 cm, longer along the lines than across; the same seed with another wear has the same letters |
| measures | `inkmap`, `tools/text/measure.sh`, `fit.sh` | line distance, letter height, slant, stroke width and columns of a real scroll, without reading a letter; spacing and wear by drawing pages until they measure like the real map |
| judges | `ink2d judge`, `ink2d reader`, `strip score`, `tools/text/judgeset.sh` | a classifier of hands, a critic, a reader of letters |

## What style is, and how it is matched

All our ink maps were made by the same ink nets, so their grain is nearly the same in every scroll. What differs from scroll to scroll is the size and shape of letters, their spacing, the distance of lines, and how much is lost. So a style is a line of measures, a set of letters, and, last
and least, a sample for the net.

**Measures** are checked on pages of our own with known measures (tests/text.sh): lines come back within .02 mm, slant within 3 degrees, columns and gaps of prose within 2 mm. A line distance counts only where two ways of finding it agree. Line distance over the height of a line's hump is 2.3 to
3.6 in six scrolls and 4.6 to 5.8 in five, with none between; those five are taken for every second line and halved, which is an assumption (`line:half` in the table).

**Letter height cannot be measured on our maps.** Strokes are broken there, and small letters with little lost look like tall ones with much lost; a search left to itself finds small ones and fits well. So the height is a rule, two fifths of the line distance: what 0172 has, the one scroll here whose
letters are whole enough for a ruler.

**Letter width, spacing, wear and how fine the wear is** are searched for together (`fit.sh`): pages are drawn until eight measures agree with the real map's. Tried on two pages of ours whose dials were known, the pages found were alike within 4 and 5 %, but the dials not all the same: width 1.49
for 1.45 and 1.16 for 1, gap .92 for .75 and .29 for .35, wear .06 for .25 and .33 for .45. Loose writing and lost ink look alike. So a fitted page looks like the scroll, but its wear is no measurement of how much ink a scroll has lost.

**Letters** come from ten papyrus scribes, allotted by lot. They look much nearer to a real page than our plain ones, and they are not the scroll's own.

**What did not work, and is not used:**

- *The scribes' own letters out of our maps.* A letter reader taught on papyrus photographs finds letters on our maps but is sure of too few: of 13 scrolls one gave two letter forms, one gave one, the rest none. So there is no net that is told letters instead of lines: nothing to teach it with.
  The reader itself is good (98 of 100 letters right on hands it never saw); so the likeliest reason is that strokes on the maps are too broken.
- *The nearest papyrus hand by likeness*. On pages of ours it never saw it finds the right one of 142 hands 94 times in 100. On real maps it fails: the nearest hand is hardly nearer than the middle one. Half a scroll finds its own other half first among 13 in 5 of 13 cases (by lot: 1).
- *More drawing steps.* 48 instead of 16 change nothing.

## Marks, written before any number (1 January 2027)

Places for judging lie apart from the places learnt from (other 50 cm of the strip; for scrolls matched from a sample: the whole scroll).

| | asked | mark |
|---|---|---|
| T1 | a reader of letters that never saw net A or B gets the text back from the whole strokes | 90 of 100 letters |
| T2 | the same from the drawn ink without wear | 80 of 100; each style is given on its own |
| T3 | the same from worn ink | no mark: it has to fall in step with the ink that is lost, and the number is given |
| S1 | a classifier taught on real places of the scrolls takes a made page in the style of X for X | at least .7 of its score on real places of X that it never saw, mean over the styles |
| S2 | the same for a hand matched only from a sample | at least half of its score on real places, and three times chance |
| R | a fresh critic, real or made, on pieces of 9.6 mm | an area under the curve of .75 at most (.5: cannot tell) |
| J | seams | where two tiles meet, the step in grey is no larger than elsewhere |
| E | the owner's eye, real and made side by side | pictures early and often |

The reader of T1 to T3 is taught on letters of papyri photographed by others and on our own strokes, never on what nets A or B drew. T1 alone proves little, since both sides come from our letter shapes; what a reader loses from T1 to T2 is the nets' doing.

### Marks for the net with the wider window, written before it was taught (1 January 2027)

The old net sees 9.6 mm and decides each tile for itself. The new one sees 19 mm by 57 mm (three to four lines, nearly a column) and has attention along rows and columns (src/blocks.h). It starts from nothing, and learns neither from 0125 nor from 1203, which the old one still did. Old design and new get the same card time. The old net is measured with the same judges.

| | asked | mark |
|---|---|---|
| N1 | a fresh critic on real places and the same places drawn back from their own lines, 9.6 mm wide | .85 at most |
| N2 | the same at half size, 19 mm wide (`inkmap smaller`) | .85 at most, and not above the old design's |
| N3 | real places drawn back from their lines alone, no strength told: how alike strength and breadth of the ink are 2.4, 4.8, 9.6 and 19 mm apart (`inkmap hold`) | each within .05 of the real places', spread within 10 % |
| N4 | S, R and J above, on pages made from a text | as above; and better than the old design's |
| N5 | the lines let go of early (`--loose`), so that strokes may bend, join and break as the hand's do | no mark: R and T2 are given for each setting; letters must not be lost for a better R |

**A change of the judges after the first numbers, said openly.** What gave drawn places away at once were not strokes but the unwrap's own seams and the crumbs beside its holes: jumps from one pixel to the next, on 4 to 18 of 100 pixels of our scrolls' maps and none on the two opened fragments. Without them the drawn maps are as rough as the real ones (mean square difference from the two neighbours .068 against .089, in 1/10,000; with them .068 against .69). Since 23:50 on 1 January `inkmap jumps` takes them out on both sides, real and drawn, in the same places, before any critic looks; the new net is taught without them too. The marks stay. Numbers from before and after are kept apart.

What the deciding judge is, stands in docs/next.md: does such ground teach an ink net to see more in real scrolls.
