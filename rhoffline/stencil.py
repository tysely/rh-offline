"""Stencil output per stone type, and palette-order sorting (after the stencil and finishing tools of commercial bling
digitizers; research/sierra_hotfix_era/STUDY_NOTES.md section 8).

A multi-colour board (for example two-colour Mega KK cards) is cut as one stencil per stone type. ``split`` reads a
board folder (``final_stones_by_part.csv`` with a colour column, ``build_summary.json`` with ``board_mm``) and writes
one board folder per stone type, each a normal CDR-ready board (``final_stones.csv``, ``final_board.svg``,
``build_summary.json``), so ``card_workflow.corel`` exports and verifies each one. All stencils share the page and
the coordinates of the board, so they register on top of each other.

Options:
  palette      the stone-type order (default: the order of first appearance); stones are sorted by it
  margin_mm    per-stone margin: the cut hole is HOLE + margin (default 0, the fixed 3.1 mm hole)
  serpentine   inside each stone type, order the stones in boustrophedon rows (row height 4.1 mm), the order a hand
               setter or a machine walks
  frame_mm     also write ``stencil_framed.svg`` with a cut frame this far around the stones (not used for the CDR,
               whose export expects circles only)

  python -m rhoffline.stencil BOARD_DIR OUT_DIR [--palette dark,red] [--margin 0.0] [--frame 5]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import config


def read_board(folder):
    folder = Path(folder)
    rows = list(csv.DictReader(open(folder / 'final_stones_by_part.csv', encoding='utf-8')))
    X = np.array([(float(r['x_mm']), float(r['y_mm'])) for r in rows])
    col = [r.get('colour') or 'stone' for r in rows]
    part = [r.get('part', '') for r in rows]
    summ = json.loads((folder / 'build_summary.json').read_text(encoding='utf-8'))
    return X, col, part, summ


def palette_order(colours, palette=None):
    seen = []
    for c in colours:
        if c not in seen:
            seen.append(c)
    if palette:
        missing = [c for c in seen if c not in palette]
        if missing:
            raise ValueError('stone types not in the palette: %s' % missing)
        return [c for c in palette if c in seen]
    return seen


def serpentine(X, row=config.PITCH):
    """indices of X in boustrophedon order: rows of height ``row`` top to bottom, alternating direction"""
    if not len(X):
        return np.zeros(0, int)
    r = np.floor((X[:, 1] - X[:, 1].min()) / row).astype(int)
    key = np.where(r % 2 == 0, X[:, 0], -X[:, 0])
    return np.lexsort((key, r))


def sort_by_palette(X, colours, palette=None, snake=True):
    """indices that sort the stones by stone type (palette order), each type in serpentine order"""
    order = palette_order(colours, palette)
    col = np.array(colours)
    idx = []
    for c in order:
        m = np.flatnonzero(col == c)
        idx.append(m[serpentine(X[m])] if snake else m)
    return np.concatenate(idx) if idx else np.zeros(0, int)


def _svg(X, W, H, title, r, frame=None):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:g}mm" height="{H:g}mm" viewBox="0 0 {W:g} {H:g}">',
           f'<title>{title}</title>']
    if frame is not None:
        x0, y0, x1, y1 = frame
        out.append(f'<rect id="frame" x="{x0:.4f}" y="{y0:.4f}" width="{x1 - x0:.4f}" height="{y1 - y0:.4f}" '
                   f'fill="none" stroke="#000" stroke-width="0.2"/>')
    out += ['<g id="stones">', '<g id="stone" fill="#323335">']
    out += [f'<circle cx="{x:.4f}" cy="{y:.4f}" r="{r:.4f}"/>' for x, y in X]
    out += ['</g>', '</g>', '</svg>', '']
    return '\n'.join(out)


def split(board_dir, out_dir, palette=None, margin_mm=0.0, snake=True, frame_mm=None):
    """write one CDR-ready board folder per stone type under out_dir; returns a summary dict"""
    X, col, part, summ = read_board(board_dir)
    W, H = summ['board_mm']
    order = palette_order(col, palette)
    idx = sort_by_palette(X, col, order, snake)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = (config.HOLE + margin_mm) / 2
    lo, hi = X.min(0) - r, X.max(0) + r
    frame = None
    if frame_mm is not None:
        frame = (max(0.0, lo[0] - frame_mm), max(0.0, lo[1] - frame_mm), min(W, hi[0] + frame_mm), min(H, hi[1] + frame_mm))
    res = {'board': str(board_dir), 'palette': order, 'margin_mm': margin_mm, 'hole_mm': round(2 * r, 3),
           'serpentine': snake, 'stencils': []}
    col_a, part_a = np.array(col), np.array(part)
    for k, c in enumerate(order, 1):
        sel = idx[col_a[idx] == c]
        name = f'{k:02d}_{c}'
        f = out_dir / name
        f.mkdir(exist_ok=True)
        with open(f / 'final_stones.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['x_mm', 'y_mm'])
            for x, y in X[sel]:
                w.writerow([f'{x:.4f}', f'{y:.4f}'])
        with open(f / 'final_stones_by_part.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['part', 'x_mm', 'y_mm', 'colour', 'order'])
            for n, i in enumerate(sel):
                w.writerow([part_a[i], f'{X[i, 0]:.4f}', f'{X[i, 1]:.4f}', c, n])
        title = f'{summ.get("design", "board")} {summ.get("board", "")} stencil {k}/{len(order)}: {c}'
        (f / 'final_board.svg').write_text(_svg(X[sel], W, H, title, r), encoding='utf-8')
        if frame is not None:
            (f / 'stencil_framed.svg').write_text(_svg(X[sel], W, H, title + ' (framed)', r, frame), encoding='utf-8')
        s = {'design': summ.get('design'), 'board': summ.get('board'), 'board_mm': [W, H], 'stencil_of': str(board_dir),
             'stone_type': c, 'palette_index': k, 'stones': int(len(sel)), 'hole_mm': round(2 * r, 3),
             'owner_visual_acceptance': summ.get('owner_visual_acceptance', 'PENDING')}
        (f / 'build_summary.json').write_text(json.dumps(s, indent=1), encoding='utf-8')
        res['stencils'].append({'folder': name, 'stone_type': c, 'stones': int(len(sel))})
    (out_dir / 'stencils.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('board')
    ap.add_argument('out')
    ap.add_argument('--palette', help='stone-type order, comma separated (default: order of appearance)')
    ap.add_argument('--margin', type=float, default=0.0, help='per-stone margin added to the 3.1 mm hole, mm')
    ap.add_argument('--no-serpentine', action='store_true')
    ap.add_argument('--frame', type=float, help='also write stencil_framed.svg with a frame this far out, mm')
    a = ap.parse_args(argv)
    res = split(a.board, a.out, palette=a.palette.split(',') if a.palette else None, margin_mm=a.margin,
                snake=not a.no_serpentine, frame_mm=a.frame)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
