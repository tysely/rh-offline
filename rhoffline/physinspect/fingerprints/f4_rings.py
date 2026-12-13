"""F4 ring continuity (SPEC_F1_F4.md): every ring of a unit is judged for roughness (stones off the circle) and
breaks (share of the circle lost to gaps); value = max over rings of max(brk, rough) + off, board minus source."""
import numpy as np

import consts as K
from consts import PITCH
import regions as R
import f1_unit_shape as F1


def ring_table(Q, c, pitch, rc=0.5, groups=None):
    """rings of Q about c. Returns list of dicts (outermost last): n, R, rough, brk, judged (False for rings under
    1.5 x pitch in radius or with fewer than 3 stones: counted, not measured), idx (into Q)."""
    if groups is None:
        groups, _, r = R.radial_info(Q, c, pitch, rc)
    else:
        r = np.hypot(*(Q - c).T)
    d = Q - c
    th = np.arctan2(d[:, 1], d[:, 0])
    out = []
    for g in groups:
        Ri = float(r[g].mean()); n = len(g)
        rough = float(np.sqrt(np.mean((r[g] - Ri) ** 2)) / pitch)
        brk = 0.0
        if n >= 2:
            t = np.sort(np.mod(th[g], 2 * np.pi))
            gaps = np.diff(np.r_[t, t[0] + 2 * np.pi])
            brk = float(np.sum(np.maximum(0.0, gaps - 1.5 * pitch / Ri)) / (2 * np.pi))
        else:
            brk = 1.0
        judged = (n >= 3) and (Ri >= 1.5 * pitch)
        out.append({'n': n, 'R': Ri, 'rough': rough, 'brk': brk, 'judged': judged, 'idx': g,
                    'maxgap': (float(gaps.max()) * Ri / pitch if n >= 2 else 2 * np.pi * Ri / pitch)})
    return out


def table_value(rows):
    """max over judged rings of max(brk, rough), and the ring that gives it (None if no ring is judged)"""
    best, who = 0.0, None
    for i, rw in enumerate(rows):
        if rw['judged']:
            v = max(rw['brk'], rw['rough'])
            if v > best:
                best, who = v, i
    return best, who


def off_share(brows, srows, n_window):
    """share of window stones in board rings of 1-2 stones that match no source ring. Board and source rings are
    paired from the outside in; a small board ring matches only a source ring that is itself small (1-2 stones)."""
    if n_window == 0:
        return 0.0
    bo = brows[::-1]; so = srows[::-1] if srows else []
    off = 0
    for j, rw in enumerate(bo):
        if rw['n'] <= 2:
            if not (j < len(so) and so[j]['n'] <= 2):
                off += rw['n']
    return off / n_window


def _hint_stones(ctx, c, radii):
    """board stone indices inside the annuli of a rings hint: within FP_RING_SPLIT (board) of a hinted radius"""
    r = np.hypot(*(ctx.P - c).T)
    rad = np.asarray(radii, float)
    near = np.min(np.abs(r[:, None] - rad[None, :]), axis=1)
    return np.where(near <= K.FP_RING_SPLIT * PITCH)[0], r


def _regions(ctx):
    """list of {label, centre, rmax, Qb (board stones), idx, route, auto, annuli (hint radii or None)}"""
    out = []
    for u in R.find_units(ctx):
        out.append({'label': u['label'], 'centre': np.asarray(u['centre']), 'idx': u['idx'], 'rmax': u['rmax'],
                    'route': u['route'], 'auto': u['auto'], 'radii': None, 'part': u['part']})
    for k, h in enumerate(ctx.hints.get('rings') or []):     # ring systems that are not compact units
        c = np.array(h['centre_mm'], float)
        idx, r = _hint_stones(ctx, c, h['radii_mm'])
        if h.get('parts'):          # optional: only these parts are members of the ring system (board side)
            idx = idx[np.isin(ctx.parts[idx], h['parts'])]
        out.append({'label': h.get('label', 'RINGS#%d' % (k + 1)), 'centre': c, 'idx': idx, 'rmax': float(max(h['radii_mm'])),
                    'route': 'hint-rings', 'auto': False, 'radii': list(h['radii_mm']), 'part': h.get('label', 'RINGS')})
    return out


def _describe(rows, who, kind='board'):
    if who is None:
        return ''
    rw = rows[who]
    u = 'mm'
    if rw['brk'] >= rw['rough']:
        return 'ring %d (R %.2f %s, %d stones) is broken: covers %.0f%%, largest gap %.1f pitches' % (
            who + 1, rw['R'], u, rw['n'], 100 * (1 - rw['brk']), rw['maxgap'])
    lo, hi = None, None
    return 'ring %d (R %.2f %s, %d stones) is not round (rough %.3f)' % (who + 1, rw['R'], u, rw['n'], rw['rough'])


def run(ctx, force_threshold=None):
    T = force_threshold if force_threshold is not None else (K.thresholds().get('F4') or {}).get('threshold')
    out = []
    for u in _regions(ctx):
        c = u['centre']; idx = u['idx']
        Q = ctx.P[idx] if len(idx) else np.zeros((0, 2))
        rec = {'fp': 'F4', 'region': u['label'], 'part': u['part'], 'centre_mm': [round(float(c[0]), 1), round(float(c[1]), 1)],
               'radius_mm': round(float(u['rmax']), 1), 'value': None, 'source_value': None, 'threshold': T,
               'status': 'NA', 'auto': u['auto'], 'route': u['route'], 'note': '', '_idx': idx}
        out.append(rec)
        if len(Q) < K.FP_MIN_STONES:
            rec['note'] = 'fewer than %d board stones in the region' % K.FP_MIN_STONES; continue
        rmax = float(np.hypot(*(Q - c).T).max())
        rec['radius_mm'] = round(rmax, 1)
        if rmax < 1.5 * PITCH:
            rec['note'] = 'outer radius %.1f mm is below 1.5 x PITCH: judged by count only' % rmax; continue
        if ctx.ts is None:
            rec['note'] = 'no source: cannot form board minus source'; continue
        brows = ring_table(Q, c, PITCH)
        bval, bwho = table_value(brows)
        # ---- source side ----
        if u['radii'] is not None:
            r = np.hypot(*(ctx.SB - c).T)
            rad = np.asarray(u['radii'], float)
            near = np.min(np.abs(r[:, None] - rad[None, :]), axis=1)
            sidx = np.where(near <= K.FP_RING_SPLIT * PITCH)[0]
            cs = c
        else:
            cs, r_est, sidx, sround = F1.source_window(ctx, c, rmax)
            rec['src_round'] = round(sround, 4)
            if sround >= K.FP_SRC_ROUND:
                rec['note'] = 'not a round unit in the source (src_round %.2f >= %.2f)' % (sround, K.FP_SRC_ROUND); continue
        if len(sidx) < 4:
            rec['note'] = 'no matching source region'; continue
        Qs = ctx.SB[sidx]
        srows = ring_table(Qs, cs, ctx.ps, rc=0.5 * ctx.ps / PITCH)
        sval, swho = table_value(srows)
        n_window = int(np.sum(np.hypot(*(Q - c).T) >= 0.5))
        off = off_share(brows, srows, n_window)
        value = bval + off
        rec['value'] = round(value, 4); rec['source_value'] = round(sval, 4)
        rec['diff'] = round(value - sval, 4); rec['off'] = round(off, 4)
        rec['rings_board'] = [(round(rw['R'], 2), rw['n']) for rw in brows]
        rec['rings_source'] = [(round(rw['R'], 2), rw['n']) for rw in srows]
        if u['radii'] is not None:
            # hinted ring system: the source rings cannot be isolated at the hinted radii (the source annuli are full of other
            # stones: source_value 0.84 on WB 545 MD), so the board-minus-source test has no usable baseline here
            rec['status'] = 'NA'
            rec['note'] = 'ring-system hint: source rings not isolable at the hinted radii (source_value %.2f); board value %.3f is for the eye only' % (sval, value)
        elif T is None:
            rec['status'] = 'UNCALIBRATED'
        elif value - sval > T:
            rec['status'] = 'FLAG'
            rec['note'] = _describe(brows, bwho) + ('; stray stones %.0f%%' % (100 * off) if off else '')
        else:
            rec['status'] = 'OK'
    return out
