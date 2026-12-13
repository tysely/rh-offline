"""Physical inspection of a board, for any model or person: automatic acceptance checks + true-size pictures +
an INSPECTION.md form that must be filled in tile by tile. Run it after every build round; the gate
(gate.py) refuses a delivery whose inspection is missing, stale or unresolved.

usage:
  python -m rhoffline inspect --board board/r8/stones.csv \\
      [--source src/source_full.npy --fit fit.json] [--design "artist\\series\\1"] [--round r8] \\
      [--symmetry none|rot180|mirror-x|mirror-y] [--sym-centre X Y] [--board-size 375 275] \\
      [--edge-parts EDGE] [--sparse-parts FIELD,DOT] [--exempt-parts 'LEAF*'] [--tile 70] [--px 6] [--fp-hints fp_hints.json]

writes into --out:
  acceptance.json      every check value and every numbered marker (D1, D2 ...) with its place and tile
  defects_full.png     the board at true hole size with the markers drawn and numbered
  compare_full.png     source shrunk as a picture (holes x scale) | board at true 3.1 mm holes, same mm per pixel
  tiles/rRcC.png       overlapping tiles at true size: source (shrunk as a picture) | board (+ numbered markers)
  contact.png          an index of the tiles
  fingerprints.jsonl   (with --source and --fit) construction fingerprints F1, F3, F4, one record per region (F2 is parked)
  fp_tiles/            a true-size tile for every fingerprint FLAG
  INSPECTION.md        the form to fill (kept between runs while the board is unchanged); section 3b lists every
                       fingerprint FLAG, and each needs a resolution (FIXED, or EXPLAINED: reason of 5+ words)"""
import argparse
import hashlib
import json
import os
import contextlib
import io
import re
import subprocess
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MIN_D, SRC_WHITE, apply_fit, draw_true, load_board, load_source, read_json, sym_map   # noqa: E402
import checks                                                                            # noqa: E402
import build_record as BRC                                                               # noqa: E402
import record_checks as RC                                                               # noqa: E402

COL = {'ORPHAN_DOT': (220, 0, 220), 'ORPHAN_LINE': (255, 140, 0), 'HOLE': (230, 0, 0), 'WIDE_GAP': (230, 90, 90),
       'EDGE_END': (0, 120, 255), 'SYMMETRY': (0, 170, 0)}


FP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fingerprints')
FP_SET = ['F1', 'F3', 'F4']
FP_HEAD = ['## 3b. Construction fingerprints (L2)']
REC_HEAD = ['## 3c. Build record']


def run_fingerprints(board, source, fit, out, hints):
    """Run the fingerprint package in-process (F1, F3, F4; F2 is parked). Returns the acceptance.json block."""
    if not (source and fit):
        return {'run': False, 'reason': 'no source or fit given'}
    if FP_DIR not in sys.path:
        sys.path.insert(0, FP_DIR)
    import run as fp_run                                    # physinspect/fingerprints/run.py
    argv = ['--board', board, '--out', out, '--source', source, '--fit', fit, '--only', ','.join(FP_SET)]
    if hints:
        argv += ['--fp-hints', hints]
    with contextlib.redirect_stdout(io.StringIO()):         # run.py prints its own summary; ours follows
        recs = fp_run.main(argv)
    flags = []
    for k, r in enumerate([r for r in recs if r['status'] in ('FLAG', 'FLAG-weak')]):
        tile = None
        if r.get('centre_mm') is not None:                  # the tile name run.py writes
            name = re.sub(r'[^A-Za-z0-9_.+-]', '_', '%s_%s_%d' % (r['fp'], r['region'], k)) + '.png'
            if os.path.exists(os.path.join(out, 'fp_tiles', name)):
                tile = 'fp_tiles/' + name
        flags.append({'id': 'L2-%d' % (k + 1), 'fp': r['fp'], 'region': r['region'], 'status': r['status'],
                      'centre_mm': [round(float(v), 1) for v in r['centre_mm']] if r.get('centre_mm') is not None else None,
                      'value': r.get('value'), 'threshold': r.get('threshold'), 'note': r.get('note', ''), 'tile': tile})
    th = read_json(os.path.join(FP_DIR, 'thresholds.json'), {})
    return {'run': True, 'set': list(FP_SET), 'thresholds_date': th.get('date'), 'flags': flags,
            'ok': sum(1 for r in recs if r['status'] == 'OK'), 'na': sum(1 for r in recs if r['status'] == 'NA')}


def fp_section(fp):
    """the lines of form section 3b (without the heading)"""
    if not fp.get('run'):
        return ['- not run: %s | resolution: ' % fp.get('reason', 'unknown')]
    if not fp['flags']:
        return ['- none (no fingerprint flags; this is not a statement that the board is clean or correct)']
    out = []
    for f in fp['flags']:
        where = ' at (%.1f, %.1f)' % tuple(f['centre_mm']) if f['centre_mm'] else ''
        out.append('- %s %s %s%s: %s | tile %s | resolution: ' % (f['id'], f['fp'], f['region'], where, f['note'].replace('|', '/'), f['tile'] or '-'))
    return out


def merge_section(old_lines, new_lines):
    """keep an inspector's resolutions from a form kept between runs (same board): match on the text before 'resolution:'"""
    keep = {}
    for l in old_lines:
        if '| resolution:' in l:
            h, r = l.rsplit('| resolution:', 1)
            if r.strip():
                keep[h.strip()] = r.strip()
    out = []
    for l in new_lines:
        if '| resolution:' in l:
            h, _ = l.rsplit('| resolution:', 1)
            if h.strip() in keep:
                l = h + '| resolution: ' + keep[h.strip()]
        out.append(l)
    return out


def run_record(board, source, fit, hints, out, fp):
    """Build-record checks (BUILD_RECORD_SPEC.md): validity, F5 forced axis (a FLAG joins section 3b as an L2 flag), F9 copies and
    F6 density (INFO), the A2 fill-ruling contradictions. Returns the acceptance.json['record'] block (with the F5 flags'
    ids and tiles). A board with no record behaves exactly as before."""
    import datetime
    mt = datetime.date.fromtimestamp(os.path.getmtime(board)).isoformat() if os.path.exists(board) else None
    required = bool(mt and mt >= BRC.RECORD_START_DATE)
    res = RC.run_record_checks(board, source, fit, hints)
    block = RC.acceptance_block(res)
    block.update(board_date=mt, required=required, record_start_date=BRC.RECORD_START_DATE)
    k0 = len(fp.get('flags', [])) if fp.get('run') else 0
    n = 0
    for r in res.get('f5', []):
        if r['status'] != 'FLAG':
            continue
        n += 1
        fid = 'L2-%d' % (k0 + n)
        tile = None
        ctx = res.get('ctx')
        if ctx is not None and r.get('centre_mm') is not None:
            import run as fp_run
            os.makedirs(os.path.join(out, 'fp_tiles'), exist_ok=True)
            name = re.sub(r'[^A-Za-z0-9_.+-]', '_', 'F5_%s_%d' % (r['region'], n)) + '.png'
            sc = float(read_json(fit, {}).get('scale', 1.0)) if fit else 1.0
            fp_run.write_tile(os.path.join(out, 'fp_tiles', name), ctx, r, px=6.0, scale=sc)
            tile = 'fp_tiles/' + name
        fl = {'id': fid, 'fp': 'F5', 'region': r['region'], 'status': 'FLAG', 'centre_mm': r['centre_mm'], 'value': r['value'],
              'threshold': r['threshold'], 'note': r['note'], 'tile': tile}
        block.setdefault('f5_flags', []).append(fl)
        if fp.get('run'):
            fp['flags'].append(fl)
    block.setdefault('f5_flags', [])
    if fp.get('run'):
        fp['record_set'] = ['F5', 'F9', 'F6']
    return block


def board_hash(P):
    return hashlib.sha1(np.round(np.asarray(P), 2).tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--board', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--source'); ap.add_argument('--fit'); ap.add_argument('--fp-hints', dest='fp_hints')
    ap.add_argument('--design', default=''); ap.add_argument('--round', default='')
    ap.add_argument('--symmetry', default='none'); ap.add_argument('--sym-centre', nargs=2, type=float)
    ap.add_argument('--board-size', nargs=2, type=float, default=[375.0, 275.0])
    ap.add_argument('--edge-parts', default=''); ap.add_argument('--sparse-parts', default='')
    ap.add_argument('--exempt-parts', default='', help='glob patterns of parts built from designed short strokes or dots (e.g. LEAF*)')
    ap.add_argument('--src-white', type=float, default=SRC_WHITE, help='an island where the source is white too (nearest source stone >= this) is designed')
    ap.add_argument('--source-hole', type=float, default=3.1, help='hole diameter in the source frame (SS6 source = 2.1); the source is drawn shrunk as a picture at this hole x scale')
    ap.add_argument('--tile', type=float, default=70.0); ap.add_argument('--overlap', type=float, default=10.0)
    ap.add_argument('--px', type=float, default=6.0)
    a = ap.parse_args()
    W, H = a.board_size; os.makedirs(os.path.join(a.out, 'tiles'), exist_ok=True)
    P, parts = load_board(a.board)
    edge = [x for x in a.edge_parts.split(',') if x]; sparse = [x for x in a.sparse_parts.split(',') if x]
    exempt = [x for x in a.exempt_parts.split(',') if x]
    centre = a.sym_centre or [W / 2, H / 2]; smap = sym_map(a.symmetry, centre)
    SB = None; s_hole = 3.1
    if a.source:
        fit = read_json(a.fit, {}) if a.fit else {}
        SB = apply_fit(load_source(a.source), fit, base=os.path.dirname(os.path.abspath(a.fit))) if fit else load_source(a.source)
        s_hole = a.source_hole * float(fit.get('scale', 1.0))       # the source shrunk as a picture

    # ---- checks -----------------------------------------------------------------------------------------
    phys = checks.physical(P, W, H)
    sym = checks.symmetry(P, smap)
    dots, stubs = checks.orphans(P, parts, sparse + exempt)
    isl = checks.islands(P, parts, sparse + exempt, W, H, source=SB, src_white=a.src_white)
    ends = checks.edge_ends(P, parts, edge)
    markers = []
    def add(t, xy, detail):
        markers.append({'id': 'D%d' % (len(markers) + 1), 'type': t, 'x': round(float(xy[0]), 1), 'y': round(float(xy[1]), 1), 'detail': detail})
    for i in dots: add('ORPHAN_DOT', P[i], 'part %s' % parts[i])
    for c in stubs: add('ORPHAN_LINE', P[c].mean(0), '%d stones, part %s' % (len(c), parts[c[0]]))
    sparse_islands = 0
    for xy, m, area, designed in isl:
        if designed: sparse_islands += 1; continue
        add('HOLE' if m >= MIN_D else 'WIDE_GAP', xy, 'emptiest %.2f mm from stones, %.0f mm2' % (m, area))
    if ends is not None:
        for i in ends: add('EDGE_END', P[i], 'part %s' % parts[i])
    # tiles
    lo = np.maximum(P.min(0) - 3, 0.0); hi = np.minimum(P.max(0) + 3, (W, H))
    x0, y0 = float(lo[0]), float(lo[1]); x1, y1 = float(hi[0]), float(hi[1]); T_, O_ = a.tile, a.overlap
    nx = max(1, int(np.ceil((x1 - x0 - O_) / (T_ - O_)))); ny = max(1, int(np.ceil((y1 - y0 - O_) / (T_ - O_))))
    tiles = []
    for r in range(ny):
        for c in range(nx):
            # align the last column/row to the far edge so no tile reaches past the board
            bx0 = min(x0 + c * (T_ - O_), x1 - T_) if x1 - x0 > T_ else x0
            by0 = min(y0 + r * (T_ - O_), y1 - T_) if y1 - y0 > T_ else y0
            box = (bx0, by0, bx0 + T_, by0 + T_)
            # keep a tile only if some stone lies in its core (the tile minus half the overlap on each side)
            h = O_ / 2; core = (box[0] + (h if c else 0), box[1] + (h if r else 0), box[2] - (h if c < nx - 1 else 0), box[3] - (h if r < ny - 1 else 0))
            inside = ((P[:, 0] >= core[0]) & (P[:, 0] <= core[2]) & (P[:, 1] >= core[1]) & (P[:, 1] <= core[3])).sum()
            if inside == 0: continue
            tiles.append(('r%dc%d' % (r + 1, c + 1), box))
    for m_ in markers:
        m_['tiles'] = [n for n, b in tiles if b[0] <= m_['x'] <= b[2] and b[1] <= m_['y'] <= b[3]]
    counts = {t: sum(1 for m_ in markers if m_['type'] == t) for t in COL}
    cmd = 'python ' + subprocess.list2cmdline(sys.argv)   # to rebuild this record
    res = {'design': a.design, 'board_file': a.board, 'round': a.round, 'board_hash': board_hash(P), 'command': cmd,
           'board_size_mm': [W, H], 'symmetry': a.symmetry, 'symmetry_mismatch_mm': sym,
           'physical': phys, 'pieces_at_5mm': checks.pieces(P, 5.0), 'pieces_at_6mm': checks.pieces(P, 6.0),
           'edge_parts': edge, 'sparse_parts': sparse, 'exempt_parts': exempt, 'designed_white_islands': sparse_islands,
           'counts': counts, 'markers': markers, 'tiles': [{'id': n, 'box': [round(v, 1) for v in b]} for n, b in tiles],
           'parts': {p: int((parts == p).sum()) for p in np.unique(parts)}}
    hp = a.fp_hints
    if not hp and a.fit:
        cand = os.path.join(os.path.dirname(os.path.abspath(a.fit)), 'fp_hints.json')
        hp = cand if os.path.exists(cand) else None
    fp = run_fingerprints(a.board, a.source, a.fit, a.out, hp)
    res['fingerprints'] = fp
    rcb = run_record(a.board, a.source, a.fit, hp, a.out, fp)
    res['record'] = rcb
    json.dump(res, open(os.path.join(a.out, 'acceptance.json'), 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('build record: %s%s' % (rcb['status'], ' (REQUIRED, board dated %s)' % rcb['board_date'] if rcb['required'] and rcb['status'] == 'none' else ''))
    if not fp['run']:
        print('fingerprints: not run (%s)' % fp['reason'])
    else:
        print('fingerprints: %d FLAG, %d OK, %d NA' % (len(fp['flags']), fp['ok'], fp['na']))
        if not fp['flags']:
            print('no fingerprint flags (this is not a statement that the board is clean or correct)')

    # ---- pictures ---------------------------------------------------------------------------------------
    from PIL import Image, ImageDraw
    def mark(im, box, px):
        d = ImageDraw.Draw(im)
        for m_ in markers:
            X, Y = (m_['x'] - box[0]) * px, (m_['y'] - box[1]) * px
            if -20 < X < im.width + 20 and -20 < Y < im.height + 20:
                R = 3.4 * px; d.ellipse([X - R, Y - R, X + R, Y + R], outline=COL[m_['type']], width=max(2, int(px / 2)))
                d.text((X + R, Y - R), m_['id'], fill=COL[m_['type']])
        return im
    full = draw_true(P, (0, 0, W, H), 4.0); ImageDraw.Draw(full).rectangle([0, 0, full.width - 1, full.height - 1], outline=(200, 200, 200))
    mark(full, (0, 0, W, H), 4.0).save(os.path.join(a.out, 'defects_full.png'))
    if SB is not None:
        A_ = draw_true(SB, (0, 0, W, H), 2.6, hole=s_hole); B_ = draw_true(P, (0, 0, W, H), 2.6)
        im = Image.new('RGB', (A_.width * 2 + 12, A_.height), (190, 190, 190)); im.paste(A_, (0, 0)); im.paste(B_, (A_.width + 12, 0))
        im.save(os.path.join(a.out, 'compare_full.png'))
        # the fair view: the source at board scale with TRUE holes shows how much white plain scaling would close,
        # i.e. where the board had to open white; judge density against it, the pattern against compare_full
        F_ = draw_true(SB, (0, 0, W, H), 2.6)
        im = Image.new('RGB', (A_.width * 2 + 12, A_.height), (190, 190, 190)); im.paste(F_, (0, 0)); im.paste(B_, (A_.width + 12, 0))
        im.save(os.path.join(a.out, 'compare_fair.png'))
    thumbs = []
    for n, box in tiles:
        Bp = mark(draw_true(P, box, a.px), box, a.px)
        if SB is not None:
            Sp = draw_true(SB, box, a.px, hole=s_hole); im = Image.new('RGB', (Sp.width * 2 + 12, Sp.height), (190, 190, 190))
            im.paste(Sp, (0, 0)); im.paste(Bp, (Sp.width + 12, 0))
        else:
            im = Bp
        ImageDraw.Draw(im).text((4, 4), n, fill=(0, 90, 200))
        im.save(os.path.join(a.out, 'tiles', n + '.png')); thumbs.append((n, im))
    if thumbs:
        tw = 260; th = int(thumbs[0][1].height * tw / thumbs[0][1].width); cols = 4
        sheet = Image.new('RGB', (cols * tw, ((len(thumbs) + cols - 1) // cols) * (th + 14)), 'white'); d = ImageDraw.Draw(sheet)
        for k, (n, im) in enumerate(thumbs):
            X, Y = (k % cols) * tw, (k // cols) * (th + 14)
            sheet.paste(im.resize((tw, th)), (X, Y + 14)); d.text((X + 4, Y + 1), n, fill=(0, 0, 0))
        sheet.save(os.path.join(a.out, 'contact.png'))

    # ---- the form ---------------------------------------------------------------------------------------
    form = os.path.join(a.out, 'INSPECTION.md')
    old = open(form, encoding='utf-8').read() if os.path.exists(form) else ''
    if old and res['board_hash'] not in old:
        os.replace(form, os.path.join(a.out, 'INSPECTION_previous_board.md')); old = ''
    auto = ['<!-- AUTO-START (written by inspect_board.py; do not edit) -->',
            '| check | value | rule |', '|---|---|---|',
            '| stones | %d | |' % phys['stones'],
            '| min centre-to-centre | %.3f mm | >= %.1f (hard) |' % (phys['min_c2c'], MIN_D),
            '| holes outside the board | %d | 0 (hard) |' % phys['holes_outside_board'],
            '| symmetry (%s) mismatch | %s | <= 0.05 mm when declared (hard) |' % (a.symmetry, '-' if sym is None else '%.4f mm' % sym),
            '| orphan dots | %d | 0, or waived as designed |' % counts['ORPHAN_DOT'],
            '| orphan lines (stubs) | %d | 0, or waived |' % counts['ORPHAN_LINE'],
            '| holes (a stone fits) | %d | 0, or waived |' % counts['HOLE'],
            '| wide gaps (3.6-%.1f mm) | %d | 0, or waived |' % (MIN_D, counts['WIDE_GAP']),
            '| outline course ends | %s | 0 on closed outlines; tips waived |' % ('not measured (no --edge-parts)' if ends is None else counts['EDGE_END']),
            '| nearest neighbour median / max | %.2f / %.2f mm | centres %.1f-4.2 (bridges %.1f-1.1) accepted |' % (phys['nn_median'], phys['nn_max'], MIN_D, MIN_D - 3.1),
            '| pieces (5 mm links) | %d | as designed |' % res['pieces_at_5mm'],
            '| designed white islands (source white there too, or sparse ground) | %d | information |' % sparse_islands,
            '', 'Markers (open the tile named for each):', '']
    auto += ['- %s %s at (%.1f, %.1f), tile %s: %s' % (m_['id'], m_['type'], m_['x'], m_['y'], ','.join(m_['tiles']) or '-', m_['detail']) for m_ in markers] or ['- none']
    auto += ['', 'Command (run from `%s`): `%s`' % (os.getcwd(), cmd), '<!-- AUTO-END -->']
    sec3b = fp_section(fp)
    if not fp.get('run'):
        for f in rcb.get('f5_flags', []):
            sec3b.append('- %s F5 %s at (%.1f, %.1f): %s | tile %s | resolution: ' % (f['id'], f['region'], f['centre_mm'][0], f['centre_mm'][1], f['note'].replace('|', '/'), f['tile'] or '-'))
    sec3c = RC.section_3c(rcb, rcb['required'], rcb['board_date'])
    if old:
        s0, s1 = old.index('<!-- AUTO-START'), old.index('<!-- AUTO-END -->') + len('<!-- AUTO-END -->')
        txt = old[:s0] + '\n'.join(auto) + old[s1:]
        if '## 3b.' in txt:
            b0 = txt.index('## 3b.'); b1 = txt.index('## 4.', b0)
            body = txt[b0:b1].split('\n')[1:]
            txt = txt[:b0] + '\n'.join(FP_HEAD + merge_section(body, sec3b) + ['', '']) + txt[b1:]
        else:
            b1 = txt.index('## 4.')
            txt = txt[:b1] + '\n'.join(FP_HEAD + sec3b + ['', '']) + txt[b1:]
        known = set(l.split('|')[1].strip() for l in txt.splitlines() if l.startswith('| r'))
        extra = ['| %s | tiles/%s.png | %s | | |' % (n, n, ','.join(m_['id'] for m_ in markers if n in m_['tiles'])) for n, _ in tiles if n not in known]
        if extra: txt = txt.rstrip('\n') + '\n' + '\n'.join(extra) + '\n'
    else:
        rows = ['| %s | tiles/%s.png | %s | | |' % (n, n, ','.join(m_['id'] for m_ in markers if n in m_['tiles'])) for n, _ in tiles]
        txt = '\n'.join([
            '# Physical inspection: %s' % (a.design or a.board),
            'Board file: `%s`  Round: %s  Board hash: %s' % (a.board, a.round or '-', res['board_hash']),
            'Inspector (model or person): ',
            'Date: ',
            '',
            '## 1. Automatic checks',
            *auto,
            '',
            '## 2. Whole-board look (open compare_full.png and defects_full.png; one honest sentence each)',
            '- Silhouette and composition match the source: ',
            '- Centre / hero motif reads as designed: ',
            '- Edges are clean, continuous and follow the designer\'s construction: ',
            '- Fills are uniform (no white islands, no jitter, rows keep their rhythm): ',
            '- No orphan dots, no stub lines: ',
            '- Symmetry as designed: ',
            '- One concrete difference from the source (there always is one): ',
            '',
            '## 3. Waivers (a flagged marker that is a designed feature: ids, then the reason)',
            '- ',
            '',
            *FP_HEAD, *sec3b, '',
            *REC_HEAD, *sec3c, '',
            '## 4. Tile by tile (open EVERY tile at true size; verdict PASS, FIX or WAIVE; say what you saw)',
            '| tile | image | markers | verdict | what I saw |',
            '|---|---|---|---|---|',
            *rows, ''])
    open(form, 'w', encoding='utf-8').write(txt)
    print(json.dumps({'board_hash': res['board_hash'], 'physical': phys, 'symmetry_mismatch_mm': sym, 'counts': counts,
                      'tiles': len(tiles), 'out': a.out}, indent=1))


if __name__ == '__main__':
    main()
