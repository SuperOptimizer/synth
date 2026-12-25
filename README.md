# synth

Full-size, fully 3D synthetic Herculaneum scrolls with exact labels.

**Goal: unwrap a real scroll with networks trained on nothing but these.** No real scan, trace or unwrap goes into their training. Real scans are used to measure what papyrus and scanners
look like, and to test.

A real sheet of papyrus is modelled flat, rolled up, crushed, carbonised and broken by simulation, and then scanned by a simulated scanner. Every point keeps its place on the flat sheet
throughout, so the labels are exact. There is no ink in here.

State: design only, no code yet. [docs/design.md](docs/design.md) is the design, [docs/questions.md](docs/questions.md) every open question and how it gets settled.

MIT licence.
