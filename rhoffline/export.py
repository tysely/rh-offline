"""Write a board folder in the formats the project's inspection tools read.

final_stones_by_part.csv, final_stones.csv, final_board.svg (usable-board page, 3.1 mm circles), fit.json
(inspect_board.py form), build_record.json (BUILD_RECORD_SPEC.md via physinspect.build_record), audit.json,
recipe.json (reading + plan: what a person edits), README.md (named changes), and preview pictures.
"""
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from . import config, render
from .geom import apply


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(type(o))


def write_recipe(path, reading, plan):
    Path(path).write_text(json.dumps({'reading': reading, 'plan': plan}, default=_jsonable), encoding='utf-8')


def read_recipe(path):
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    return d['reading'], d['plan']


def export(folder, src, reading, plan, result, audit, revision='r1'):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    P = np.asarray(result['stones'], float).reshape(-1, 2)
    parts = result['parts']
    W, H = result['fit']['board']
    with open(folder / 'final_stones_by_part.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['part', 'x_mm', 'y_mm'])
        for (x, y), p in zip(P, parts):
            w.writerow([p, f'{x:.4f}', f'{y:.4f}'])
    with open(folder / 'final_stones.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['x_mm', 'y_mm'])
        for x, y in P:
            w.writerow([f'{x:.4f}', f'{y:.4f}'])
    lines = [f'<?xml version="1.0" encoding="UTF-8"?>',
             f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.4f}mm" height="{H:.4f}mm" '
             f'viewBox="0 0 {W:.4f} {H:.4f}">',
             f'<!-- RH Offline board | design {reading["design"]} | {len(P)} holes {config.HOLE} mm -->',
             '<g fill="none" stroke="#000000" stroke-width="0.1">']
    lines += [f'  <circle cx="{x:.4f}" cy="{y:.4f}" r="{config.RADIUS:.4f}"/>' for x, y in P]
    lines += ['</g>', '</svg>', '']
    (folder / 'final_board.svg').write_text('\n'.join(lines), encoding='utf-8')
    A = np.asarray(result['fit']['matrix'])
    s = result['fit']['scale']
    fitj = {'scale': s, 'matrix': (A[:2, :2] / s).tolist(), 'src_origin': [0.0, 0.0],
            'board_origin': A[:2, 2].tolist()}
    (folder / 'fit.json').write_text(json.dumps(fitj, indent=1), encoding='utf-8')
    (folder / 'audit.json').write_text(json.dumps(audit, indent=1, default=_jsonable), encoding='utf-8')
    write_recipe(folder / 'recipe.json', reading, plan)
    record_errors = _record(folder, reading, result, revision)
    # pictures
    px = 3.0
    board_im = render.board_image(P, (W, H), px)
    board_im.save(folder / 'final_board.png')
    S = apply(A, src.points)
    src_im = render.source_on_board_image(S, src.hole * s, (W, H), px)
    render.side_by_side(src_im, board_im).save(folder / 'source_final.png')
    _readme(folder, src, reading, plan, result, audit, revision, record_errors)
    return folder


def _record(folder, reading, result, revision):
    sys.path.insert(0, str(config.PHYSINSPECT))
    try:
        import build_record as BR
    except ImportError:
        return ['physinspect/build_record.py not found: no build record written']
    rec = BR.Record(design=reading['design'], revision=revision,
                    written_by=result.get('written_by', 'rhoffline/build.py'))
    for part, spec in result['part_info'].items():
        kw = {'source': spec['source']}
        if 'copy_of' in spec:
            kw.update(copy_of=spec['copy_of'], relation=spec['relation'], transform=spec['transform'])
        rec.part(part, spec['kind'], spec['construction'], **kw)
    try:
        return rec.save(str(folder), strict=False) or []
    except Exception as exc:          # noqa: BLE001 - report, never hide
        return [f'build record not written: {exc}']


def _readme(folder, src, reading, plan, result, audit, revision, record_errors):
    rep = result['report']
    L = [f'# {reading["design"]} - RH Offline board {revision}', '',
         f'Generated {datetime.date.today().isoformat()} by rhoffline. **Status: candidate.** Physical inspection '
         f'(every true-size tile beside the source, INSPECTION.md, gate.py PASS) and the owner\'s review are still '
         f'required. No check result or audit counts as acceptance.', '',
         '## Board', '',
         f'- {audit["stones"]} holes at {config.HOLE} mm on {result["fit"]["board"][0]:.0f} x '
         f'{result["fit"]["board"][1]:.0f} mm (source {audit["source_stones"]} stones).',
         f'- Layout scale {result["fit"]["scale"]:.4f}, rotation {result["fit"]["rotation"]} deg. Stone size and '
         f'pitch are not scaled.',
         f'- Minimum centre distance {audit.get("min_centre", 0):.3f} mm (bridge {audit.get("min_bridge", 0):.3f} mm).',
         f'- Hole extent {audit.get("hole_extent", [0, 0])[0]:.1f} x {audit.get("hole_extent", [0, 0])[1]:.1f} mm.',
         f'- Copies checked: {audit["copies_checked"]}, largest deviation {audit["copy_max_deviation"]:.4f} mm.',
         f'- Source ownership exact: {audit["ownership_exact"]}.', '']
    if audit['hard_failures']:
        L += ['**Hard failures:**', ''] + [f'- {h}' for h in audit['hard_failures']] + ['']
    L += ['## Nearest-neighbour bridges', '']
    for k, v in audit.get('nearest_bridge_bands', {}).items():
        L.append(f'- {k}: {v}')
    L += ['', '## Structures and named changes', '',
          '| structure | kind | construction | source stones x copies | board stones | named changes |',
          '|---|---|---|---:|---:|---|']
    for sid, row in sorted(rep.items(), key=lambda kv: -kv[1]['source_stones'] * kv[1]['copies']):
        notes = '; '.join(row['notes']) or ''
        L.append(f'| {sid} | {row["kind"]} | {row["construction"]} | {row["source_stones"]} x {row["copies"]} | '
                 f'{row["board_stones"]} | {notes} |')
    if record_errors:
        L += ['', '## Build record messages', ''] + [f'- {e}' for e in record_errors]
    command = plan.get('png_reproduce_command')
    if command:
        command = '.\\' + command
    else:
        command = f'.venv\\Scripts\\python.exe -m rhoffline build --recipe "{folder / "recipe.json"}" --out "{folder}"'
    L += ['', '## Reproduce', '', '```powershell', command,
          '```', '',
          '## Inspect (mandatory before delivery)', '', '```powershell',
          f'.venv\\Scripts\\python.exe -m rhoffline inspect --board "{folder}"', '```', '']
    (folder / 'README.md').write_text('\n'.join(L), encoding='utf-8')
