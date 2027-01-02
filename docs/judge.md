# Judges: real or made?

`src/judge.c`. Small nets and a judge without a net that say how far a made sheet (`src/sheet.c`) is from a real one, **and where one sees it**. They are asked by the painter's builders; they decide nothing about whether made ground teaches an ink net (docs/next.md does that).

No judge, and nothing made up, may teach a net that is kept. A judge counts as a painter's critic in the table of forbidden ground (`paint`).

## Three questions, three nets

| | the question | real side | made side | how it is kept honest |
|---|---|---|---|---|
| **papyrus** | is this surface real? | windows of real sheets | the same windows, drawn by the painter with the same ink asked for | both through `sheet make`, the real ones with FROM 0: same layers, masks, holes, rounding, coding |
| **joins** | does a border between two drawn pieces run here? | windows from the middle of one piece | windows across a border of two or four pieces, blended as the painter blends them | both sides drawn by the same painter in the same setting, so "drawn" does not help; and real windows, which must look like the middles |
| **ink** | is this ink the scan's own or added? | real strokes, drawn anew as themselves | asked strokes, drawn into ground that was blank | the trap: seeing the redrawn patch in place of the ink. So only places that were redrawn alike are held against one another: added strokes against real strokes redrawn as themselves, and decoys (redrawn, told blank) as a third kind that the judge must call neither |

Why three: one net asked all at once answers with whatever is easiest. Today that is the papyrus, and nothing would be learnt of ink or joins.

## The judge without a net

`judge simple`: 190 numbers a window (grey by layer; tails of the grey; power along rows and along columns from 1 to 64 pixels; likeness with itself 16, 48, 200 and 500 pixels on; what is left of thin lines averaged along themselves over 8 to 400 pixels; likeness from layer to layer; lean and tails of detail), less their scroll's mean, in one linear fit. Taught on all scrolls but one, asked on that one, each in turn. Beside the whole fit, each group of numbers by itself and each number by itself: what stands on top is the cheapest thing for the painter to mend.

## The net for papyrus

- **In:** the 24 layers the painter draws as channels, and where they are known. Windows of 256 to 640 pixels (2.4 to 6 mm) while it learns; it is convolutional, so any size when it is asked.
- **Answers at five reaches,** each a map with an answer for every patch: about .2, .5, 1.3, 3 mm round the place, and the last with long kernels (15 cells of 16 pixels) along rows and along columns, 8 mm. Each map hangs on no more than its reach: no norm takes a figure over the window. So the reach at which a fake is found says what gives it away: grain, threads or broad shades.
- **Random start, some 2 to 3 M numbers.** Windows mirrored along rows and columns, never turned: the two ways of the papyrus differ. Gain, offset and a bent curve of the grey by lot, a little, so that it does not hang on one scroll's levels; levels are the simple judge's business.
- **Larger reaches,** 1,024 pixels and 4 cm of a strip at a tenth of the detail: when the new painter draws such pieces. Today's draws 640 pixels at most in one piece, and its pages are joined.

## Ground

Scrolls dealt by whole scrolls into three parts, a scanner's scrolls spread over the parts; every scroll is judged by a net that has seen nothing of it.
Every unwrap's strip.json, README and lists of places kept from training were read on 1 January 2027; every window was asked anew of the table of forbidden ground for `paint` (`judge ask`): all free. Nothing of a reserved upper third.

| part | scrolls, and cm2 in the pool (at most 330 windows of 6 mm each) |
|---|---|
| 1 | PHerc0211 95, 0826 100, 0842 75, 1585p 79, MANB 94 |
| 2 | PHerc0257 100, 1545 100, 1212 77, 1592p 95, cass. 94 s.n. 87 |
| 3 | PHerc0358 97, 0483A 88, 1447 95, 1756p 79 |

1,260 cm2 in all, six scanner settings. **Out whole:** PHerc0125 and 1203 (their strips: no painter of synthetic scrolls), 0332, 0343, 1218, 0175A, the eight scrolls of the small ink net's bench, and PHerc0139 and 0814, which the table closes to painters: the painter is tested there, and judges may be asked there, never taught.
The windows that judges are scored on are those the painter's own training kept back (30 a scroll); they learn from others.

## Controls with a known answer, beside every result

| | must give |
|---|---|
| real against real, the two sides dealt by lot within each scroll, three deals | .50 within two errors |
| real coded once more against real | .50 within .05; what is over it is the packing, and is said beside every score |
| the grey 2 higher | found by the simple judge; the net, which is told not to care, may miss it |
| a blur of half a pixel | .80 or more |
| everything narrower than 32 pixels with lost phases, the same spectrum | .80 or more |
| one layer in the next one's place | .80 or more |
| the mean profile of ink pasted on | reported; it is the ink judge's (came out .571 +- .013, in pairs .750: the simple judge hardly sees ink) |
| for the map: half of a window real, half drawn, cut hard | patches over 1 mm from the cut, and from the window's edge, told apart as well as whole windows are, within .05 |

A judge that misses a control is called blind for that fault, and no "not told apart" of it counts there.

## Marks (written on 1 January 2027, 22:56 CST, before any number of a made window; of the controls only one deal of real against real and its .44 +- .04 had been seen)

The number is the AUC within a scroll, mean over the scrolls, windows of 6 mm, two seeds; its error from drawing scrolls and windows anew.

1. **Told apart no better than .60** by the simple judge and by the net on scrolls that they have not seen: this ground passes as real for these judges.
2. **.60 to .75:** near. **Over .9:** not near; then only the order of the numbers and the reaches is of use.
3. **One way is nearer than another** if the net's scores differ by more than two errors, in the same direction with both seeds, and the judge was taught on both ways alike or on neither.
4. **A setting no judge was taught on** is scored beside those it was: if the score falls by more than .1 there, the judge has learnt this painter's habits and not what is false.
5. Learning scrolls by heart: the score on other windows of the scrolls it learnt from stands beside the one on strange ones.

Later, if a judge becomes a loss in the painter's training, another judge scores, taught afresh, which the painter never saw.

## Results

**A change before any made window was scored** (1 January 2027, 22:58 CST). The control "coded once more" gave .570 +- .011 for the whole fit, more than the .05 allowed, and .703 for the mean greys alone: one coding more lowers every layer's mean by about .1 grey, the same way in all 14 scrolls, and 24 means together show it. So every grey number now gets a third of a grey of noise before the fit (`--tol .3`). What is smaller than that is not held against the painter.

**Two changes to the way of asking** (1 January 2027, 23:14 CST, after looks at four scrolls drawn from nothing; the scores so far are marked preliminary):
- *Sound places* (`--sound .1 --win 256`): many real windows hold gaps and torn edges, and that alone tells them apart. So the question is asked a second time only where both sides, real and made, are papyrus: at most a tenth of their cells without it.
- *Equal greys* (`--match 1`): a third time with the made place given the real one's greys, layer by layer. The first form of this took the greys of the whole window and so put the air of a gap beside the place into the made papyrus; its numbers were thrown away before they went to anybody.
- *In pairs:* of one place as it is and as it was drawn, how often does the made one score higher? This finds very small things: coding once more gives .61 in pairs, and real windows that went through `sheet make` against those that did not .74 (.59 unpaired). Those are the floors.

**The chain was not the same on both sides** (1 January 2027, found at 23:16 CST on the lead's question). Real windows were coded twice (in the painter's bank, and again after `sheet make`), drawn ones once. All scores before this hour are of that kind and are asked again. Now a drawn bank is read as NAME+pack, coded once more, and a list that forgets it is refused. Written before the new numbers:
- through `sheet make` against not through it but coded as often (`../data/X-val+pack`): .50 within .05;
- coded three times on both sides, the last time on a grid moved by 5 pixels (`+off`): .50 within .05;
- what still lies outside that is dropped from the fit, by name.

**A number for long threads** (group `lines`, same hour, before it had seen a made window). The old ones looked at exactly the same row further on; real threads drift sideways. Now the profile across 48 pixels is sought again .5, 1, 2 and 4 mm on, at the best shift sideways, less what such a search finds beside it where nothing is shared; and ridges are followed step by step until they fade. Mark: threads along rows cut every 2 mm and moved by 8 to 24 pixels (`+cut:214`) must be found by this group alone at .80 or more. Threads along columns must then not show it more than the coding does.

**What came of it** (1 January 2027, 23:27 CST; 12 to 16 windows a scroll, 14 scrolls):
| control | unpaired | in pairs |
|---|---|---|
| through `sheet make` against not through it, both coded with the outer layers empty | .520 +- .026 | .571; every number of structure exactly .500, the same bytes: the rest is the noise put on the greys |
| coded as real ones are (once whole, once with the outer layers empty) against coded as drawn ones are (twice with them empty) | .520 +- .024 | .526 |
| the same, before likenesses and logarithms got noise too | .518 +- .021 | .542, but likeness between layers .988 |
| a third coding on a moved grid, on one side against the old grid on the other | .620 +- .017 | .923: **the mark was missed, and the test was badly put**: on the same grid another coding changes next to nothing, on a moved one it does, so the two sides were not alike |
| threads along rows cut every 2 mm | `lines` .681 +- .030, `strong` .641 +- .027, all .755 | .746, .786, .906 |

So the earlier .59 was no change made by the painter's program: it empties the outer layers, and the coder answers to that. No number was dropped: likenesses get noise of .005, logarithms .01, some ten times what the coding moves them. The **mark for threads (.80 by `lines` alone) was missed**. `strong` (the strongest straight lines, slopes allowed, that one place in 10 and one in 100 reaches) was added after that, and it misses the mark as well: real windows differ much among themselves in their threads. Both see a cut thread, neither sees it in every window.

