"""F2 doubled seam rows (SPEC_F1_F4.md): at a join between repeated or mirrored units, the board should keep as many
seam rows as the source has (usually one shared row). value = board seam rows - source seam rows."""
import numpy as np

import consts as K
from consts import PITCH
import regions as R


# numeric slack on the clip to the join's extent: the end stones of a row sit exactly on the extent of the close pairs
TPAD = 0.3


def seam_rows(Q, point, tangent, tmin, tmax, pitch):
    """rows of Q along a join line, every length in `pitch`. Returns (rows, seam_rows):
    rows = list of dicts {d (mean signed offset), n, text (t-extent)} that cover >= FP_ROW_SPAN x L;
    seam_rows = those with mean |d| <= 0.75 pitch."""
    L = tmax - tmin
    n = np.array([-tangent[1], tangent[0]])
    rel = Q - point
    t = rel @ tangent; d = rel @ n
    band = K.FP_JOIN_BAND * pitch
    m = (np.abs(d) <= band) & (t >= tmin - TPAD) & (t <= tmax + TPAD)
    if not m.any():
        return [], []
    t, d = t[m], d[m]
    order = np.argsort(d)
    ds = d[order]; ts = t[order]
    cuts = np.where(np.diff(ds) > K.FP_ROW_GAP * pitch)[0] + 1
    rows = []
    for gd, gt in zip(np.split(ds, cuts), np.split(ts, cuts)):
        ext = float(gt.max() - gt.min()) if len(gt) > 1 else 0.0
        if ext >= K.FP_ROW_SPAN * L:
            rows.append({'d': float(gd.mean()), 'n': int(len(gd)), 'text': ext})
    seam = [r for r in rows if abs(r['d']) <= 0.75 * pitch]
    return rows, seam


def run(ctx, force_threshold=None, mirror_line='pairs'):
    thr = K.thresholds().get('F2') or {}
    T = force_threshold if force_threshold is not None else thr.get('threshold')
    out = []
    for j in R.find_joins(ctx, mirror_line):
        rec = {'fp': 'F2', 'region': j['label'], 'part': j['a'] + ('|' + j['b'] if j['b'] else ''), 'centre_mm': None,
               'radius_mm': None, 'value': None, 'source_value': None, 'threshold': T, 'status': 'NA',
               'auto': j['auto'], 'kind': j['kind'], 'note': '', 'provisional': bool(thr.get('provisional'))}
        out.append(rec)
        if j['na']:
            rec['note'] = j['na']; continue
        p, t = j['point'], j['tangent']
        L = j['tmax'] - j['tmin']
        mid = p + t * (j['tmin'] + j['tmax']) / 2
        rec['centre_mm'] = [round(float(mid[0]), 1), round(float(mid[1]), 1)]; rec['radius_mm'] = round(L / 2 + 2 * PITCH, 1)
        rec['join_len_mm'] = round(L, 1)
        if L < 2 * PITCH:
            rec['note'] = 'corner contact shorter than 2 x PITCH (%.1f mm), not a seam' % L; continue
        if ctx.ts is None:
            rec['note'] = 'no source: cannot form board minus source'; continue
        brows, bseam = seam_rows(ctx.P, p, t, j['tmin'], j['tmax'], PITCH)
        srows, sseam = seam_rows(ctx.SB, p, t, j['tmin'], j['tmax'], ctx.ps)
        if not srows:
            rec['note'] = 'no matching source region at the join'; continue
        value = len(bseam) - len(sseam)
        rec['value'] = value; rec['source_value'] = len(sseam); rec['board_seam_rows'] = len(bseam)
        rec['rows_board'] = [(round(r['d'], 2), r['n']) for r in brows]
        rec['rows_source'] = [(round(r['d'], 2), r['n']) for r in srows]
        if value >= 1 and len(bseam) >= 2:
            ds = sorted(r['d'] for r in bseam)
            rec['inner_separation_mm'] = round(float(min(np.diff(ds))), 2)
        if T is None:
            rec['status'] = 'UNCALIBRATED'
        elif value >= T:
            rec['status'] = 'FLAG'
            rec['note'] = 'two edge rows at the join; source has %d shared row%s' % (len(sseam), '' if len(sseam) == 1 else 's')
        else:
            rec['status'] = 'OK'
    return out
