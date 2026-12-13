# Changelog

All notable changes to RH Offline are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
releases are published to GitHub and PyPI (`pip install rh-offline`).

## [Unreleased]

## [0.1.0] - 2026-12-13

First public release.

### Added

- Construction reading from exact-circle source SVGs: courses, loops,
  fills, bands, arrangements and proved exact repeats
- Recipe-based building at fixed SS10 stone size (3.1 mm holes) on
  375 × 275 mm / 575 × 375 mm boards; every simplification is a named
  audit change
- Catalogue-card picture recovery (PNG/JPG) to an editable master
  plus both board candidates
- Bundled physical-inspection gate: true-size tiles, `INSPECTION.md`
  form, hard checks (ownership, containment, 3.9 mm centre floor)
- CLI (`python -m rhoffline ...`) and PySide6 GUI
- Synthetic example (`examples/make_example.py`) and CI-tested
  synthetic test suite (108 tests)
- PyPI trusted-publishing workflow (OIDC); GitHub Releases publish
  to PyPI automatically
