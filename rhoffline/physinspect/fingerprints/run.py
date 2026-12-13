"""Construction fingerprints F1-F4 on one board (SPEC_F1_F4.md 0.3 / 0.6). A fingerprint flags, it never accepts: a board with
no FLAG is reported as 'no fingerprint flags', never as clean or correct.

usage (same arguments as inspect_board.py, plus --fp-hints):
  python run.py --board board/r8/stones.csv --out inspection [--source src/source_full.npy --fit fit.json]
      [--fp-hints fp_hints.json] [--only F1,F3,F4] [--f2-mirror-axis]  (F2 parked: --only F2 runs it, uncalibrated) [--tile 70] [--px 6]
      (--design --round --symmetry --sym-centre --board-size --edge-parts --sparse-parts --exempt-parts --src-white
       --source-hole --overlap are accepted and ignored, so one command line serves both tools)

writes into --out:
  fingerprints.jsonl   one record per region: fp, region, part, centre_mm, radius_mm, value, source_value, threshold, status, auto, note
  fp_tiles/            a true-size tile (source shrunk as a picture | board) for every FLAG / FLAG-weak
status: FLAG / FLAG-weak (F3 only: lattice but chains agree) / OK / NA / UNCALIBRATED (no frozen threshold for that fingerprint)"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import consts as K                      # noqa: E402
import loader                           # noqa: E402
import f1_unit_shape as f1              # noqa: E402
import f2_seams as f2                   # noqa: E402
import f3_fill_rows as f3               # noqa: E402
import f4_rings as f4                   # noqa: E402


def _clean(rec):
    out = {}
    for k, v in rec.items():
        if k.startswith('_'):
            continue
        if isinstance(v, (np.floating,)):
            v = float(v)
        elif isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, np.ndarray):
            v = v.tolist()
        out[k] = v
    return out


DEFAULT = ('F1', 'F3', 'F4')      # F2 is parked (SPEC 0.8 C): run it only with --only F2 (code kept, no threshold)


def run_all(ctx, only=DEFAULT, mirror_line='pairs'):
    recs = []
    if 'F1' in only:
        recs += f1.run(ctx)
    if 'F2' in only:
        recs += f2.run(ctx, mirror_line=mirror_line)
    if 'F3' in only:
        recs += f3.run(ctx)
    if 'F4' in only:
        recs += f4.run(ctx)
    return recs


def write_tile(path, ctx, rec, half=None, px=6.0, scale=None):
    from PIL import Image, ImageDraw
    c = np.array(rec['centre_mm'], float)
    r = float(rec.get('radius_mm') or 15.0)
    h = half or max(r + 12.0, 30.0)
    box = (c[0] - h, c[1] - h, c[0] + h, c[1] + h)
    col = [(25, 25, 25)] * len(ctx.P)
    idx = rec.get('_idx')
    if idx is not None and len(idx):
        col = [(25, 25, 25)] * len(ctx.P)
        for i in idx:
            col[i] = (200, 30, 30)
    imb = K.draw_true(ctx.P, box, px, colours=col)
    if ctx.SB is not None:
        ims = K.draw_true(ctx.SB, box, px, hole=K.HOLE * (scale or 1.0))
    else:
        ims = Image.new('RGB', imb.size, 'white')
    W = imb.width * 2 + 8; H = imb.height + 22
    im = Image.new('RGB', (W, H), 'white'); im.paste(ims, (0, 22)); im.paste(imb, (imb.width + 8, 22))
    d = ImageDraw.Draw(im)
    d.text((4, 4), 'source (shrunk as a picture)', fill=(0, 0, 0))
    d.text((imb.width + 12, 4), '%s %s %s value %s  [%s]' % (rec['fp'], rec['region'], rec['status'], rec.get('value'), rec.get('note', '')[:70]), fill=(0, 0, 0))
    im.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--board', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--source'); ap.add_argument('--fit'); ap.add_argument('--fp-hints', dest='fp_hints')
    ap.add_argument('--only', default=','.join(DEFAULT), help='F2 is parked and not in the default set'); ap.add_argument('--f2-mirror-axis', action='store_true')
    ap.add_argument('--tile', type=float, default=70.0); ap.add_argument('--px', type=float, default=6.0)
    ap.add_argument('--design', default=''); ap.add_argument('--round', default='')
    ap.add_argument('--symmetry', default='none'); ap.add_argument('--sym-centre', nargs=2, type=float)
    ap.add_argument('--board-size', nargs=2, type=float, default=[375.0, 275.0])
    ap.add_argument('--edge-parts', default=''); ap.add_argument('--sparse-parts', default=''); ap.add_argument('--exempt-parts', default='')
    ap.add_argument('--src-white', type=float, default=2.5); ap.add_argument('--source-hole', type=float, default=3.1)
    ap.add_argument('--overlap', type=float, default=10.0)
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, 'fp_tiles'), exist_ok=True)
    hp = a.fp_hints
    if not hp and a.fit:
        cand = os.path.join(os.path.dirname(os.path.abspath(a.fit)), 'fp_hints.json')
        hp = cand if os.path.exists(cand) else None
    ctx = loader.load_ctx(a.board, a.source, a.fit, hints_path=hp)
    scale = float(K.read_json(a.fit, {}).get('scale', 1.0)) if a.fit else 1.0
    only = tuple(x.strip().upper() for x in a.only.split(',') if x.strip())
    recs = run_all(ctx, only, 'axis' if a.f2_mirror_axis else 'pairs')
    # a plain x,y board: say so (SPEC 0.1)
    plain = not ctx.has_parts
    with open(os.path.join(a.out, 'fingerprints.jsonl'), 'w', encoding='utf-8') as f:
        for r in recs:
            c = _clean(r)
            if plain and r['status'] != 'NA':
                c['note'] = (c.get('note', '') + ' [no part names: automatic regions]').strip()
            f.write(json.dumps(c) + '\n')
    flags = [r for r in recs if r['status'] in ('FLAG', 'FLAG-weak')]
    for k, r in enumerate(flags):
        if r.get('centre_mm') is None:
            continue
        name = re.sub(r'[^A-Za-z0-9_.+-]', '_', '%s_%s_%d' % (r['fp'], r['region'], k)) + '.png'
        write_tile(os.path.join(a.out, 'fp_tiles', name), ctx, r, px=a.px, scale=scale)
    n = {s: sum(1 for r in recs if r['status'] == s) for s in ('FLAG', 'FLAG-weak', 'OK', 'NA', 'UNCALIBRATED')}
    print('fingerprints: ' + ', '.join('%d %s' % (v, k) for k, v in n.items() if v))
    if not flags:
        print('no fingerprint flags (this is not a statement that the board is clean or correct)')
    else:
        for r in flags:
            print('  %s %s %s at %s: %s' % (r['status'], r['fp'], r['region'], r['centre_mm'], r.get('note', '')))
    return recs


if __name__ == '__main__':
    main()
