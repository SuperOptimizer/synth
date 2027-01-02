# synth

Full-size, fully 3D synthetic Herculaneum scrolls with exact labels.

**Goal: unwrap a real scroll with networks trained on nothing but these.** The unrolling networks never see a real scan, trace or unwrap in training. Real scans are used for three things: to measure what
papyrus and scanners look like, to train the painter (a diffusion network that gives a simulated scroll the look of real CT, and that has no part in unrolling), and to test.

A real sheet of papyrus is modelled flat, rolled up, crushed, carbonised and broken by simulation, and then scanned by a simulated scanner. Every point keeps its place on the flat sheet
throughout, so the labels are exact. There is no ink in here.

## One command

    MCCDIR=.. NWC=.. sh build.sh                       # mcc and mcuda: github.com/SuperOptimizer/microc; the nets also need a built nwc (github.com/SuperOptimizer/nwc)
    sh make.sh OUT SEED                                # roll, crush, test for crossings, break, test again, draw boxes at 9.6 and 2.4 um; paint them too with NET=painter.net
    MCCDIR=.. NWC=.. PYTHON=.. sh tests/run.sh         # every quick test, CPU only: 17 minutes on 6 threads

`make.sh` goes on where it stopped; its first lines list the settings (size, boxes, style). The default size is a whole roll, 48 mm across and 200 mm high, and takes a card hours; a small one takes a minute:

    ROLL="--turns 12 --mm-high 24" BOXES=6 sh make.sh out/small 1

## State, 25 December 2026

| part | works | not yet |
|---|---|---|
| roll | full size (22 million points, 119 turns, 9.8 m) in 30 s, no crossings | |
| crush | 3.5 million points (69 turns, 84 mm high, thickness .115 mm) without a crossing, area kept to .2 %; some 8 minutes on a laptop's RTX 5080 | full size begun and stopped: no more than its first 12 of 239 steps have run. In the slice it bends half as much as real papyrus |
| breakup | cracks, holes, parted layers, fused sheets, flakes | real sheets part into many thin strands, ours hardly: the plainest difference to real CT |
| render | exact labels, tested against formulas; 256^3 at 9.6 um in 1 - 1.6 s on the laptop | |
| paint | trains, draws, moves no sheet in 12 of 12 crushed boxes | trained for minutes only; its pictures are still told from real ones at once |
| critic | tells ours from real CT place by place, shows the worst places and scores versions: .89 now, .5 would be not at all | its guards not tested to the end; 2.4 um |
| sheet | draws the CT of a flat sheet with ink where it is asked for; in training | its test (docs/sheet.md) has not been run |
| text | Greek text, Unicode or Beta Code, to the ink of a strip in the look of ten scrolls, with a table of which letter stands where; any length, no joins to be found (docs/text.md). Made up, all of it | a critic tells it from real ink maps nearly always, and a classifier of scrolls takes it for the right one in a quarter of the places, real ones in six of ten |
| rollvol, rollink | a roll as one picture and one winding volume, and a strip of ink laid on its written face, both checked on a perfect spiral | read back out of a crushed roll |
| cube net | trains on these boxes, .17 s a step; writes the tiles max's unroller reads | no real training on crushed scrolls yet, so **nothing here has unwrapped anything real** |
| slice net | | not begun |
| ladder | five real boxes, a frozen rule, WSM v3's figures | our nets' figures |

What comes next, with the marks it is held to: [docs/next.md](docs/next.md). The runs of December 2026: [docs/runs-december.md](docs/runs-december.md). Made-up CT of flat sheets with ink: [docs/sheet.md](docs/sheet.md).

[docs/design.md](docs/design.md) is the design, [docs/questions.md](docs/questions.md) every open question, how it gets settled, and what still looks wrong, [docs/interfaces.md](docs/interfaces.md) the files and programs, [docs/ladder.md](docs/ladder.md) how nets are judged,
[docs/painter.md](docs/painter.md) and [docs/nets.md](docs/nets.md) the nets, [docs/style.md](docs/style.md) and [docs/style-measured.md](docs/style-measured.md) the look and what real scrolls measure.

MIT licence.
