# Contributing

Issues and pull requests are welcome. Please keep changes focused and say
what physical behaviour changed — in this project the rules (hole size,
pitch band, gate floor, board sizes) are contract, not tuning.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install .[test]
```

## Tests

```powershell
pytest tests/ -x -q
```

Headless: set `QT_QPA_PLATFORM=offscreen` before running pytest.
The test suite is synthetic (no private design catalogue needed).

## Ground rules

- Never weaken a physical check to make a build pass. Report the failure
  and fix the construction instead.
- Every simplification of a design (dropped repeat, dropped course,
  shortened stroke) must be a *named change* in the output audit — never
  silent.
- Do not commit private design files, catalogue exports, or run outputs.
  Use synthetic fixtures for tests and examples.
