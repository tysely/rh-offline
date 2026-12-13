"""The whole run in one place: capture -> read -> plan -> build -> audit -> export -> inspect -> gate.

Used by both the CLI and the GUI. Every stage writes what it decided, so a person can correct the recipe and
rebuild; the board itself is never edited by hand.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

from . import audit as AU
from . import build as BU
from . import catalogue, config, export as EX, plan as PL, source
from .read import reading as RD


def slug(name):
    return re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_').lower() or 'design'


def open_design(name_or_path, log=print):
    path, name = catalogue.resolve(name_or_path)
    src = source.load(path)
    log(f'source: {src.name}  ({path.name}, {src.checks["stones"]} stones, hole {src.hole} mm, '
        f'pitch {src.checks["pitch_median"]:.2f} mm)')
    for p in src.checks['problems']:
        log(f'  source check: {p}')
    if src.checks.get('excluded_2in1'):
        raise PermissionError('2in1 designs are excluded from all work')
    return src


def read(src, log=print, time_limit=60.0):
    log('reading the construction ...')
    return RD.read(src, log=log, time_limit=time_limit)


def default_plan(reading, board='small'):
    return PL.defaults(reading, board)


def build(src, reading, plan, log=print):
    log('building ...')
    result = BU.build(src, reading, plan, log=log)
    au = AU.audit(result, reading)
    log(f'  audit: {au["stones"]} stones, min centre {au.get("min_centre", 0):.3f} mm, '
        f'{len(au["named_changes"])} named changes, hard failures: {len(au["hard_failures"])}')
    return result, au


def next_revision(design_dir):
    design_dir = Path(design_dir)
    n = 1
    while (design_dir / f'r{n}').exists():
        n += 1
    return f'r{n}'


def save(src, reading, plan, result, au, out=None, revision=None, log=print):
    base = Path(out) if out else config.workspace() / slug(reading['design'])
    if revision is None:
        revision = next_revision(base)
    folder = base / revision
    EX.export(folder, src, reading, plan, result, au, revision)
    log(f'saved {folder}')
    return folder


def inspect(folder, log=print, symmetry='none'):
    """Run the project's inspect_board.py on a saved board: true-size tiles, markers and the INSPECTION.md form.
    The form is filled only by someone who looked at every tile."""
    folder = Path(folder)
    recipe = json.loads((folder / 'recipe.json').read_text(encoding='utf-8'))
    reading = recipe['reading']
    out = folder / 'inspection'
    cmd = [sys.executable, str(config.PHYSINSPECT / 'inspect_board.py'),
           '--board', str(folder / 'final_stones_by_part.csv'), '--out', str(out),
           '--source', reading['source'], '--fit', str(folder / 'fit.json'),
           '--design', reading['design'], '--round', folder.name, '--source-hole', str(reading['hole']),
           '--symmetry', symmetry]
    fit = recipe['plan'].get('global', {})
    board = config.BOARDS.get(fit.get('board', 'small'), (375.0, 275.0))
    cmd += ['--board-size', str(board[0]), str(board[1])]
    for name in ('edge-parts', 'sparse-parts', 'exempt-parts', 'tile', 'overlap'):
        value = recipe['plan'].get('inspection', {}).get(name)
        if value is not None:
            cmd += ['--' + name, str(value)]
    log('inspecting: ' + ' '.join(f'"{c}"' if ' ' in c else c for c in cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(config.REPO))
    for line in (proc.stdout + proc.stderr).splitlines()[-25:]:
        log('  ' + line)
    return out, proc.returncode


def gate(folder, log=print):
    folder = Path(folder)
    cmd = [sys.executable, str(config.PHYSINSPECT / 'gate.py'), '--inspection', str(folder / 'inspection'),
           '--final', str(folder)]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(config.REPO))
    for line in (proc.stdout + proc.stderr).splitlines()[-30:]:
        log('  ' + line)
    return proc.returncode


def fill_form(folder, answers_path, log=print):
    folder = Path(folder)
    cmd = [sys.executable, str(config.PHYSINSPECT / 'fill_form.py'), '--form',
           str(folder / 'inspection' / 'INSPECTION.md'), '--answers', str(answers_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(config.REPO))
    for line in (proc.stdout + proc.stderr).splitlines()[-10:]:
        log('  ' + line)
    return proc.returncode
