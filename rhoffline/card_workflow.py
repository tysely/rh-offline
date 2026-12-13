"""`rhoffline card CARD.jpg`: catalogue card -> editable master -> both SS10 boards -> files to inspect.

  recover   card_source: centres + colour classes, overlay, editable source.svg, printed-count comparison
  read      card_read: pieces, proved repeat classes, elements per master, mirror axis, ownership of every stone
  natural   every centre kept, the median spacing mapped to 4.1 mm (reference only)
  boards    card_build for big and small, both orientations; the larger layout scale is the candidate, the other is kept
            under trials/ with its numbers
  pictures  the original card pixels warped into board millimetres beside each board
  inspect   physinspect/inspect_board.py with settings derived from the reading (tiles + INSPECTION.md form); the tile
            verdicts are never filled here: a person or a model that can see must open every tile
  corel     (--corel) SVG -> CDR, the CDR reopened and measured, the documents LEFT OPEN (owner ruling r053)
A board from here is a candidate: physical inspection and the owner's eye decide.
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import card_build, card_read, card_source, config

PHYS = config.PHYSINSPECT


def add_arguments(p):
    p.add_argument('--review-ornaments', type=int, metavar='N',
                   help='group the master into N visually counted ornaments and stop before board fitting')
    p.add_argument('card', help='catalogue card image (JPEG or PNG)')
    p.add_argument('--name', help='short design name for folders and titles')
    p.add_argument('--count', type=int, help='printed stone quantity, for comparison only')
    p.add_argument('--out', help='run folder (default: workspace/offline/card_<name>/r<N>)')
    p.add_argument('--boards', nargs='+', default=['big', 'small'], choices=['big', 'small'])
    p.add_argument('--crop', nargs=4, type=int, help='panel LEFT TOP RIGHT BOTTOM in card px (default: found)')
    p.add_argument('--no-inspect', action='store_true')
    p.add_argument('--corel', action='store_true', help='export CDRs with CorelDRAW, reopen, measure, leave open')
    p.add_argument('--keep-opening', choices=['centre', 'stone'], default='centre',
                   help="hollow units (rings): 'centre' keeps courses while any white centre remains (construction "
                        "first, default); 'stone' keeps a stone-sized opening, dropping inner courses (outline rings)")


def _next_run(base):
    base.mkdir(parents=True, exist_ok=True)
    n = 1
    while (base / f'r{n}').exists():
        n += 1
    return base / f'r{n}'


def warp_source(card_png, fit, box, px):
    card = Image.open(card_png).convert('RGB')
    M, s = np.array(fit['matrix']), fit['scale']
    o, b = np.array(fit['src_origin']), np.array(fit['board_origin'])
    Minv = np.linalg.inv(M)
    x0, y0, x1, y1 = box
    W, H = int(round((x1 - x0) * px)), int(round((y1 - y0) * px))
    A = Minv / (s * px)
    c = Minv @ (np.array([x0, y0]) - b) / s + o
    return card.transform((W, H), Image.AFFINE, (A[0, 0], A[0, 1], c[0], A[1, 0], A[1, 1], c[1]),
                          resample=Image.BICUBIC, fillcolor=(255, 255, 255))


def compare_picture(folder, card_png, palette, px=2.4, box=None, name='compare_source_board.png', title=''):
    folder = Path(folder)
    fit = json.loads((folder / 'fit.json').read_text())
    size = fit['board_size_mm']
    box = box or [0, 0, size[0], size[1]]
    left = warp_source(card_png, fit, box, px)
    right = Image.new('RGB', left.size, '#393a3c' if 'light' in palette else 'white')
    d = ImageDraw.Draw(right)
    r = 1.55 * px
    for row in csv.DictReader(open(folder / 'final_stones_by_part.csv')):
        X, Y = (float(row['x_mm']) - box[0]) * px, (float(row['y_mm']) - box[1]) * px
        if -5 < X < right.width + 5 and -5 < Y < right.height + 5:
            d.ellipse((X - r, Y - r, X + r, Y + r), fill=palette.get(row['colour'], '#222222'))
    out = Image.new('RGB', (left.width * 2 + 20, left.height + 34), 'white')
    out.paste(left, (0, 34))
    out.paste(right, (left.width + 20, 34))
    dd = ImageDraw.Draw(out)
    dd.rectangle((0, 34, left.width - 1, out.height - 1), outline=(160, 160, 160))
    dd.rectangle((left.width + 20, 34, out.width - 1, out.height - 1), outline=(160, 160, 160))
    dd.text((6, 6), (title or f'{folder.name}: original card warped into board mm (left) | SS10 board, 3.1 mm holes (right)') +
            f'  [{box[0]:.0f},{box[1]:.0f} - {box[2]:.0f},{box[3]:.0f} mm, {px:g} px/mm]', fill='black')
    out.save(folder / name)
    return folder / name


def reading_picture(out, card_png, reading, rows):
    img = Image.open(card_png).convert('RGB')
    W, H = img.size
    im = Image.new('RGB', (W * 2, H * 2), 'white')
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(3)
    for c in reading['classes']:
        colr = tuple(int(v) for v in rng.integers(40, 220, 3))
        M = np.array(c['master_stones_px']) - np.array(c['origin_px'])
        for p in c['poses']:
            X = M @ np.array(p['R']).T + np.array(p['centre_px'])
            for x, y in X:
                d.ellipse((2 * x - 4, 2 * y - 4, 2 * x + 4, 2 * y + 4), fill=colr)
            cx, cy = p['centre_px']
            d.text((2 * cx - 10, 2 * cy - 6), c['id'], fill='black')
    xs = [r['x_px'] for r in rows]
    ys = [r['y_px'] for r in rows]
    im.crop((int(2 * min(xs)) - 30, int(2 * min(ys)) - 30, int(2 * max(xs)) + 30, int(2 * max(ys)) + 30)).save(out / 'reading.png')


def natural_reference(out, rows, palette, pitch):
    KN = 4.1 / pitch
    P = np.array([[r['x_px'], r['y_px']] for r in rows]) * KN
    P -= P.min(0) - 11.55
    W, H = np.ceil(P.max(0) + 11.55)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:g}mm" height="{H:g}mm" viewBox="0 0 {W:g} {H:g}">',
             f'<title>natural SS10 reference: all {len(P)} recovered centres, median spacing 4.1 mm</title>']
    for cname, hexv in palette.items():
        lines.append(f'<g id="{cname}" fill="{hexv}">')
        lines += [f'<circle id="{r["id"]}" cx="{x:.4f}" cy="{y:.4f}" r="1.55"/>' for r, (x, y) in zip(rows, P) if r['colour'] == cname]
        lines.append('</g>')
    (out / 'natural').mkdir(exist_ok=True)
    (out / 'natural' / 'natural_ss10.svg').write_text('\n'.join(lines + ['</svg>', '']))
    from scipy.spatial import cKDTree
    d = cKDTree(P).query(P, k=2)[0][:, 1]
    lo, hi = P.min(0) - 1.55, P.max(0) + 1.55
    info = {'stones': len(P), 'mm_per_source_px': KN, 'occupied_with_holes_mm': (hi - lo).round(2).tolist(),
            'min_centre_mm': float(d.min()), 'pairs_below_4_1_mm': int(len(cKDTree(P).query_pairs(4.1 - 1e-9))),
            'fits': {b: bool(min((s[0] - (hi - lo)[0]), (s[1] - (hi - lo)[1])) >= 0 or
                             min((s[0] - (hi - lo)[1]), (s[1] - (hi - lo)[0])) >= 0) for b, s in card_build.BOARDS.items()}}
    (out / 'natural' / 'natural.json').write_text(json.dumps(info, indent=1))
    return info


def inspect(folder, reading, summary, design):
    folder = Path(folder)
    W, H = summary['board_mm']
    args = [sys.executable, str(PHYS / 'inspect_board.py'), '--board', str(folder / 'final_stones_by_part.csv'),
            '--out', str(folder / 'inspection'), '--source', str(folder / 'source_px.npy'), '--fit', str(folder / 'fit.json'),
            '--design', design, '--round', folder.name, '--board-size', str(W), str(H)]
    if summary['axis_line_mm']:
        (x0, y0), (x1, y1) = summary['axis_line_mm']
        if abs(y0 - y1) < 1e-6:
            args += ['--symmetry', 'mirror-y', '--sym-centre', f'{W / 2}', f'{y0}']
        else:
            args += ['--symmetry', 'mirror-x', '--sym-centre', f'{x0}', f'{H / 2}']
    single_loops = [c['id'] for c in reading['classes'] if c['copies'] == 1 and
                    set(k.split('/')[0] for k in c['element_summary']) == {'loop'}]
    small = [c['id'] for c in reading['classes'] if c['stones_per_copy'] <= 20]
    if single_loops:
        args += ['--edge-parts', ','.join(f'{cid}_00' for cid in single_loops)]
    rays = [c['id'] for c in reading['classes'] if not c.get('skeleton') and any(e['kind'] == 'chain' for e in c['elements'])]
    ex = [f'{cid}_*' for cid in small] + [f'{cid}_*R' for cid in rays if cid not in small]
    if ex:
        args += ['--exempt-parts', ','.join(ex)]
    dot = json.loads((folder.parent / 'recovery.json').read_text()).get('equivalent_dot_diameter_px')
    if dot:
        args += ['--source-hole', f'{dot:.2f}']
    (folder / 'inspect_command.txt').write_text(subprocess.list2cmdline(args))
    res = subprocess.run(args, capture_output=True, text=True, cwd=str(config.REPO))
    (folder / 'inspect_stdout.txt').write_text(res.stdout + res.stderr)
    acc = json.loads((folder / 'inspection' / 'acceptance.json').read_text()) if (folder / 'inspection' / 'acceptance.json').exists() else {}
    return {'returncode': res.returncode, 'counts': acc.get('counts'), 'markers': acc.get('markers'),
            'fingerprint_flags': len((acc.get('fingerprints') or {}).get('flags', []))}


def tile_sheets(folder, per=4):
    """inspection tiles four to a sheet at native resolution (inspection/sheets/sheet_NN.png), in row/column order;
    a helper for the person or model who must open every tile. Returns [(sheet path, [tile names])]."""
    folder = Path(folder)
    tiles = sorted((folder / 'inspection' / 'tiles').glob('r*c*.png'),
                   key=lambda f: (int(f.stem[1:].split('c')[0]), int(f.stem.split('c')[1])))
    out = folder / 'inspection' / 'sheets'
    out.mkdir(exist_ok=True)
    made = []
    for k in range(0, len(tiles), per):
        chunk = tiles[k:k + per]
        ims = [Image.open(t) for t in chunk]
        w, h = max(i.width for i in ims), max(i.height for i in ims)
        rows = (len(ims) + 1) // 2  # two per row; a sheet holds every tile of its chunk (per > 4 used to drop tiles 5+)
        sheet = Image.new('RGB', (2 * w + 10, rows * (h + 10) - 10), (128, 128, 128))
        for j, im in enumerate(ims):
            sheet.paste(im, ((j % 2) * (w + 10), (j // 2) * (h + 10)))
        p = out / f'sheet_{k // per:02d}.png'
        sheet.save(p)
        made.append((p, [t.stem for t in chunk]))
    return made


def corel(out, boards):
    ps = Path(__file__).with_name('card_corel.ps1')
    for b in boards:
        res = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(ps), '-RunDirectory',
                              str(out), '-Board', b], capture_output=True, text=True)
        print(res.stdout.strip())
        if res.returncode != 0:
            raise OSError(f'CorelDRAW export failed for {b}: {res.stderr.strip()[:400]}')
    from scipy.spatial import cKDTree
    results = {}
    for b in boards:
        f = Path(out) / b
        meta = json.loads((f / 'corel_reopen.json').read_text(encoding='utf-8-sig'))
        rows = list(csv.DictReader(open(f / 'reopened_cdr_stones.csv', encoding='utf-8-sig')))
        P = np.array([[float(r['x_mm']), float(r['y_mm'])] for r in rows])
        D = np.array([[float(r['width_mm']), float(r['height_mm'])] for r in rows])
        ref = np.array([[float(r['x_mm']), float(r['y_mm'])] for r in csv.DictReader(open(f / 'final_stones.csv'))])
        dist, idx = cKDTree(ref).query(P)
        W, H = meta['page_mm']
        d = cKDTree(P).query(P, k=2)[0][:, 1]
        lo, hi = P.min(0) - 1.55, P.max(0) + 1.55
        m = {'page_mm': [W, H], 'circles': len(P), 'svg_stones': len(ref),
             'one_to_one': bool(len(set(idx.tolist())) == len(ref) == len(P)), 'max_centre_delta_mm': float(dist.max()),
             'diameter_mm_min_max': [float(D.min()), float(D.max())], 'min_bridge_mm': float(d.min() - 3.1),
             'edge_clearance_ltrb_mm': [float(lo[0]), float(lo[1]), float(W - hi[0]), float(H - hi[1])],
             'holes_outside_page': int(((lo < -1e-6).any()) or ((hi > np.array([W, H]) + 1e-6).any()))}
        meta['measured'] = m
        (f / 'corel_reopen.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
        results[b] = m
    return results


def run(a):
    review = getattr(a, 'review_ornaments', None)
    if review is not None and (review < 2 or a.corel):
        raise ValueError('ornament review requires at least two ornaments and cannot export Corel boards')
    card = Path(a.card)
    name = a.name or card.stem[:24]
    out = Path(a.out) if a.out else _next_run(config.workspace() / f'card_{name}')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'inputs').mkdir(exist_ok=True)
    image, rows, info = card_source.recover(card, a.crop)
    png = out / 'inputs' / 'card_decoded_lossless.png'
    image.save(png)
    shutil.copy2(card, out / 'inputs' / ('card_original' + card.suffix.lower()))
    info = card_source.write_source(out, image, rows, info, card, a.count)
    print(f"recovered {info['count']} centres" + (f" (printed {a.count})" if a.count else '') +
          f", colours {info['colour_counts']}, detector B {info['detector_b_count']}")
    if review is not None:
        from .card_ornaments import export
        export(out, review)
        print('Source review only, run folder:', out)
        return 0
    reading = card_read.read(rows, log=print)
    print(card_read.summary(reading))
    slim = json.loads(json.dumps(reading, default=float))
    (out / 'reading.json').write_text(json.dumps(slim, indent=1))
    with open(out / 'source_ownership.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['source_id', 'x_px', 'y_px', 'colour', 'class', 'copy'])
        own = {}
        for c in reading['classes']:
            for j, p in enumerate(c['poses']):
                for i in p['stones']:
                    own[i] = (c['id'], j)
        for i, r in enumerate(rows):
            w.writerow([r['id'], r['x_px'], r['y_px'], r['colour'], *own[i]])
    reading_picture(out, png, reading, rows)
    nat = natural_reference(out, rows, info['palette'], reading['pitch_px'])
    source_pts = np.array([[r['x_px'], r['y_px']] for r in rows])
    design = f'{name} ({card.name})'
    report = {'card': str(card), 'name': name, 'recovery': {k: info[k] for k in ('count', 'printed_count', 'colour_counts',
                                                                               'detector_b_count', 'pitch_median_px')},
              'reading': card_read.summary(reading), 'natural': nat, 'boards': {}}
    for b in a.boards:
        tried = {}
        for orient in (90, 0):
            best_b = None
            for straddle in (False, True):
                builder = card_build.CardBuilder(json.loads(json.dumps(slim)), b, orient, straddle=straddle,
                                                 opening=a.keep_opening).build()
                lost = sum(1 for ch in builder.changes for _ in [0] if 'dropped' in ch['board'] + ch['why'])
                key = (builder.measure()['passes_job'], -lost, builder.measure()['count'])
                if best_b is None or key > best_b[0]:
                    best_b = (key, builder, straddle)
            builder = best_b[1]
            builder.changes.append({'structure': 'SK axis crossings', 'source': 'lines crossing the mirror axis',
                                    'board': 'straddle the axis (no stone on it)' if best_b[2] else 'a stone on the axis',
                                    'why': 'both treatments built; this one kept more of the units'})
            tried[orient] = builder
        best = max(tried, key=lambda o: (tried[o].measure()['passes_job'], tried[o].s))
        for orient, builder in tried.items():
            folder = out / b if orient == best else out / 'trials' / f'{b}_o{orient}'
            s = builder.write(folder, info['palette'], design, source_pts)
            compare_picture(folder, png, info['palette'])
            report['boards'].setdefault(b, {})[f'o{orient}'] = {'folder': str(folder), 'stones': s['stones'],
                                                               'layout_scale': s['layout_scale_of_natural'],
                                                               'geometry': s['geometry'], 'named_changes': s['named_changes']}
            print(f"{b} o{orient}: scale {s['layout_scale_of_natural']:.3f}, {s['stones']} stones, min bridge "
                  f"{s['geometry']['min_bridge_mm']:.4f} mm, passes {s['geometry']['passes_job']}" + ('  <- candidate' if orient == best else ''))
        if not a.no_inspect:
            s = json.loads((out / b / 'build_summary.json').read_text())
            report['boards'][b]['inspection'] = inspect(out / b, slim, s, design)
            print(f"{b} inspection: {report['boards'][b]['inspection']['counts']}")
    if a.corel:
        report['corel'] = corel(out, a.boards)
    (out / 'card_report.json').write_text(json.dumps(report, indent=1, default=float))
    print('run folder:', out)
    return 0
