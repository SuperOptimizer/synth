# synth

Full-size, fully 3D synthetic Herculaneum scrolls with exact labels.

**Goal: unwrap a real scroll with networks trained on nothing but these.** The unrolling networks never see a real scan, trace or unwrap in training. Real scans are used for three things: to measure what
papyrus and scanners look like, to train the painter (a diffusion network that gives a simulated scroll the look of real CT, and that has no part in unrolling), and to test.

A real sheet of papyrus is modelled flat, rolled up, crushed, carbonised and broken by simulation, and then scanned by a simulated scanner. Every point keeps its place on the flat sheet
throughout, so the labels are exact. There is no ink in here.

State: being built. [docs/design.md](docs/design.md) is the design, [docs/questions.md](docs/questions.md) every open question and how it gets settled, [docs/interfaces.md](docs/interfaces.md) the files and programs.

MIT licence.
