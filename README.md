# RH Offline

[![CI](https://github.com/tysely/rh-offline/actions/workflows/tests.yml/badge.svg)](https://github.com/tysely/rh-offline/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/rh-offline)](https://pypi.org/project/rh-offline/)
[![Downloads](https://img.shields.io/pypi/dm/rh-offline)](https://pypi.org/project/rh-offline/)
[![License: MIT](https://img.shields.io/github/license/tysely/rh-offline)](LICENSE)

RH Offline reduces a finished rhinestone design onto a fixed board **without
scaling the stones**: stone size stays fixed (SS10, 3.1 mm holes) and the
structure is re-stoned at the target pitch. Usable boards are 375 × 275 mm
("small") or 575 × 375 mm ("big").

It works the way a designer builds a pattern, not as a flat point cloud:

```
capture -> read -> plan (recipe) -> build -> audit -> export -> inspect (by eye) -> gate
```

- **Read** recovers the construction: courses, loops, fills, bands, repeats
  (exact rigid copies, proved station-by-station) and arrangements.
- **Plan** is an editable recipe: you change a structure's action (build or
  drop), a band's rows, a unit's size or a fill's row spacing — never the
  board by hand — then rebuild.
- **Build** re-stones at fixed hole size: strong contours first, fills give
  way first, every repeat rebuilt once and stamped exactly. Every
  simplification is a *named change* in the audit, never silent.
- **Audit** checks the physical rules independently: every source stone
  owned exactly once, no hole outside the board, minimum centre distance,
  copies stamped exactly.
- **Inspect/Gate** generates true-size tiles beside the source plus an
  `INSPECTION.md` form; a board is deliverable only when a person (or model)
  has looked at every tile and the gate passes. A built board is a
  **candidate** until then — no audit number counts as acceptance.

Also included: recovery of a design from a catalogue-card picture
(PNG/JPG, light or dark panel) into an editable exact-circle master and
both board candidates, and a PySide6 GUI (`python -m rhoffline gui`).

## Demo

The synthetic example design (`examples/make_example.py`: four flower
repeats plus a curved three-row band), reduced with
`python -m rhoffline reduce --design examples\example.svg --board small`.
Source beside the reduced board — the flowers are proved repeats, built
once and stamped exactly; the band is re-stoned course by course:

![Source beside reduced board](docs/assets/demo-source-board.png)

One repeated unit from the board, enlarged:

![Board detail: one flower unit](docs/assets/demo-board-detail.png)

## Physical rules (fixed, not options)

| rule | value |
|---|---|
| hole diameter | 3.1 mm (SS10) |
| target pitch | 4.1 mm (1.0 mm bridge between hole edges) |
| accepted bridge | 0.9–1.2 mm without asking; 1.2–1.3 mm shown for confirmation |
| inspection gate floor | 3.9 mm centre-to-centre (0.8 mm bridge) |
| fills | adaptive contour rows by default; grids only where the source is a grid |
| boards | 375 × 275 mm or 575 × 375 mm usable area |

Designs whose source path is in a `2in1` folder are excluded from all work
(those are already-reduced copies). Source designs are never modified.

## Install

Requires Python ≥ 3.12.

```powershell
pip install rh-offline
```

Or from a clone:

```powershell
python -m venv .venv
.venv\Scripts\pip install .
```

## Quick start

Generate a synthetic example design (no catalogue needed), then reduce it:

```powershell
python examples\make_example.py
python -m rhoffline reduce --design examples\example.svg --board small --out runs\example
```

Main commands:

```powershell
python -m rhoffline gui                                   # desktop app
python -m rhoffline reduce --design NAME --board small    # full pipeline (catalogue name or SVG path)
python -m rhoffline read --design NAME --out recipe.json  # reading + default plan, no build
python -m rhoffline build --recipe recipe.json            # rebuild from an edited recipe
python -m rhoffline inspect --board runs\example\r1       # true-size tiles + INSPECTION.md form
python -m rhoffline gate --board runs\example\r1          # delivery gate
python -m rhoffline search TEXT                           # list catalogue designs
python -m rhoffline png CARD.png                          # picture card -> master SVG + both boards
```

## Catalogue input

A *catalogue* is a folder of exact-circle SVGs whose header records the
stone count, hole size and source path:

```html
<!-- rhinestone template | {"stones": 1234, "hole_mm": 3.1, "source_cdr": "artist\series\1.cdr"} -->
<svg ...><circle cx="10.0" cy="20.0" r="1.55"/>...</svg>
```

Point the tool at it with the `RH_VECTOR_SVG` environment variable
(default `./vector_svg`). Designs are then referred to by their source
path (`artist\series\1`), by catalogue file name, or directly by SVG path.
An optional exclusion list (one catalogue file name per line, first TSV
column) can be given with `RH_EXCLUDED_2IN1`.

Other environment variables: `RH_PHYSINSPECT` (inspection tool folder;
default the bundled copy in `rhoffline/physinspect/`), `RH_RULINGS`
(deviation rulings table for build records), `RHSTUDIO3_WORKSPACE`
(runtime workspace; default `~/.rhstudio3/offline`).

Run outputs (revisions `r1`, `r2`, …) contain the stones CSV/SVG, fit,
recipe, audit, build record and previews. Runtime state lives in the
workspace folder, never inside the package tree.

## Tests

```powershell
pip install .[test]
pytest tests/ -x -q        # synthetic designs; no catalogue needed
```

Headless: set `QT_QPA_PLATFORM=offscreen`. See `CONTRIBUTING.md`.

## Status

v0.1.0. The reduction engine, catalogue-card recovery and the physical
inspection gate are usable; recipe editing in the GUI is the main surface
for correcting a reading by hand. Boards produced are candidates until
inspected — see "Inspect/Gate" above.

## License

MIT — see `LICENSE`.
