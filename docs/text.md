# Text to ink: a made-up page in a scribe's style

Greek text in, out the picture of its ink on a strip of papyrus, 18.724 um a pixel, as our ink maps show real writing; the same ink before any loss; and a table of which letter stands where. Any length, any part of it. The next stage turns such a picture into the CT of a sheet and rolls it up.
**Everything here is made up: no real scroll says it.** Pictures say so in their margin and in their file names.

## The parts

| | program | what it does |
|---|---|---|
| text and layout | `script lay` | Beta Code or Unicode to capitals as written at the time; columns, lines, margins after a table of measured hands (`data/text/hands.tsv`) |
| letters, first form | `data/text/letters.txt` | pen paths for every letter, two or three forms each, drawn by us; a hand bends them in its own lasting way, each single letter a little more |
| net A, strokes to ink | `ink2d` | a 2D diffusion net. Real ink maps are thinned to bare lines and the net learns to draw the real map back, given the lines and other places of the same scroll. Needs no reading of letters |
| net B, letters in the scribe's own shapes | `ink2d` | the same net, given which letter stands where instead of the lines, and a sample of the hand |
| wear | `wear` | what a strip has lost: fading over centimetres, cracks, fibres flaked off; kept apart from the writing, so that the whole stroke stays known |

Style is told to the nets by a sample: pieces of ink map from other places of the same scroll, read by an encoder. A scroll's name stands for samples kept beside the net; a hand that the net never learnt from is matched by giving a picture of it; two samples can be blended.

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

What the deciding judge is, stands in docs/next.md: does such ground teach an ink net to see more in real scrolls.
