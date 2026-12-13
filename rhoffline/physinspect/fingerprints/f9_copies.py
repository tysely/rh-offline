"""F9 copy consistency (BUILD_RECORD_SPEC.md 3.2, amendment A1): for each part with `copy_of`, apply the declared
transform to the master's stones and compare with the copy, outside the named trims.

It runs only where a build record exists. It is INFO: it reports the per-copy deviation and never gates, until an owner
`copy_mismatch` FIX exists on disk (thresholds.json F9.gating). Its tolerance (thresholds.json F9.tolerance_mm) is the
largest deviation measured on the accepted copy boards plus 0.5 mm, with those fixtures named there (measure_accepted()
recomputes it). It is NOT the AGENTS 0.2 mm "don't over-engineer" line: accepted copies are spread dynamically.

Deviation of a copy = the largest of
  - the distance from each (non-exempt) master stone, mapped by the transform, to the nearest stone of the copy;
  - the distance from each (non-exempt) copy stone to the nearest mapped master stone.
Exempt stones: those inside a named trim of the copy (copy frame) or of the master (mapped through the transform), and,
for a mirror copy, stones on the axis (their own twin).

Trims are regions in the part's own frame (build_record.py TRIM_KINDS): strip, disc, polygon, source_absent (no source
stone within r: "a copy keeps a stone only where the source continues"), near_part (within r of another part: hidden
behind it), board_edge."""
import fnmatch

import numpy as np
from scipy.spatial import cKDTree

import consts as K

AXIS_SELF = 0.3        # mm: a stone this close to a mirror axis is its own twin
DEFAULT_BOARD = (375.0, 275.0)


# ------------------------------------------------------------------ geometry
def mirror_matrix(p0, p1):
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    n = float(np.hypot(dx, dy)); dx, dy = dx / n, dy / n
    a, b = dx * dx - dy * dy, 2 * dx * dy
    return np.array([[a, b, x0 - (a * x0 + b * y0)], [b, -a, y0 - (b * x0 - a * y0)]])


def apply_m(M, P):
    return np.asarray(P, float) @ M[:, :2].T + M[:, 2]


def invert_m(M):
    L = M[:, :2]; Li = np.linalg.inv(L)
    return np.c_[Li, -Li @ M[:, 2]]


def part_matrix(rec, name):
    """2x3 matrix master -> copy of a declared copy"""
    spec = rec['parts'][name]
    if 'transform' in spec:
        return np.array(spec['transform'], float)
    ax = next(a for a in rec.get('axes', []) if a['name'] == spec['axis'])
    return mirror_matrix(*ax['line_mm'])


def axis_line(rec, name):
    ax = next(a for a in rec.get('axes', []) if a['name'] == name)
    return np.array(ax['line_mm'], float)


def _seg_dist(P, a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); v = b - a
    t = np.clip(((P - a) @ v) / float(v @ v), 0, 1)
    return np.hypot(*(P - (a + t[:, None] * v)).T)


def in_regions(regions, P, ctx):
    """boolean mask of the points P (board mm) lying in any of the regions"""
    P = np.asarray(P, float)
    m = np.zeros(len(P), bool)
    if not len(P):
        return m
    for r in regions or []:
        k = r['kind']
        if k == 'strip':
            m |= _seg_dist(P, r['from_mm'], r['to_mm']) <= r['half_width_mm']
        elif k == 'disc':
            m |= np.hypot(*(P - np.array(r['centre_mm'])).T) <= r['radius_mm']
        elif k == 'polygon':
            from shapely import contains_xy
            from shapely.geometry import Polygon
            m |= contains_xy(Polygon(r['points_mm']), P[:, 0], P[:, 1])
        elif k == 'source_absent':
            if ctx.ts is not None:
                m |= ctx.ts.query(P)[0] >= r['within_mm']
        elif k == 'near_part':
            idx = ctx.part_idx(r['part'])
            if len(idx):
                m |= cKDTree(ctx.P[idx]).query(P)[0] <= r['within_mm']
        elif k == 'board_edge':
            W, H = r.get('board_mm', DEFAULT_BOARD); g = r['margin_mm']
            m |= (P[:, 0] < g) | (P[:, 0] > W - g) | (P[:, 1] < g) | (P[:, 1] > H - g)
    return m


# ------------------------------------------------------------------ the check
def copy_deviation(ctx, rec, name):
    """-> dict with the deviation of one declared copy against its master, outside the trims"""
    spec = rec['parts'][name]; mname = spec['copy_of']
    M = part_matrix(rec, name); Mi = invert_m(M)
    ib, ia = ctx.part_idx(name), ctx.part_idx(mname)
    out = {'copy': name, 'master': mname, 'relation': spec['relation'], 'n_master': int(len(ia)), 'n_copy': int(len(ib))}
    if len(ia) == 0 or len(ib) == 0:
        out.update(value=None, n_exempt=0, unmatched=[], note='master or copy has no stones'); return out
    A0 = ctx.P[ia]; A = apply_m(M, A0); B = ctx.P[ib]
    ex_a = in_regions(spec.get('trim'), A, ctx) | in_regions(rec['parts'][mname].get('trim'), A0, ctx)
    ex_b = in_regions(spec.get('trim'), B, ctx) | in_regions(rec['parts'][mname].get('trim'), apply_m(Mi, B), ctx)
    if spec['relation'] == 'mirror' and spec.get('axis'):
        p0, p1 = axis_line(rec, spec['axis'])
        ex_a |= _seg_dist(A0, p0 - 1e4 * (p1 - p0), p0 + 1e4 * (p1 - p0)) <= AXIS_SELF
        ex_b |= _seg_dist(B, p0 - 1e4 * (p1 - p0), p0 + 1e4 * (p1 - p0)) <= AXIS_SELF
    da = cKDTree(B).query(A)[0]; db = cKDTree(A).query(B)[0]
    da_ = np.where(ex_a, 0.0, da); db_ = np.where(ex_b, 0.0, db)
    value = float(max(da_.max(), db_.max()))
    out.update(value=round(value, 4), n_exempt=int(ex_a.sum() + ex_b.sum()),
               dev_master_to_copy=round(float(da_.max()), 4), dev_copy_to_master=round(float(db_.max()), 4),
               _A=A, _B=B, _da=da_, _db=db_, _ia=ia, _ib=ib)
    return out


def tolerance():
    t = K.thresholds().get('F9') or {}
    return t.get('tolerance_mm'), bool(t.get('gating', False))


def run(ctx, rec):
    """one record per declared copy (the shape of the other fingerprints' records)"""
    tol, gating = tolerance()
    recs = []
    for name, spec in rec['parts'].items():
        if spec.get('copy_of') is None:
            continue
        d = copy_deviation(ctx, rec, name)
        idx = ctx.part_idx(name)
        c = ctx.P[idx].mean(0) if len(idx) else np.zeros(2)
        r = {'fp': 'F9', 'region': name, 'part': name, 'centre_mm': [round(float(c[0]), 1), round(float(c[1]), 1)],
             'radius_mm': round(float(np.hypot(*(ctx.P[idx] - c).T).max()), 1) if len(idx) else 0.0,
             'value': d['value'], 'source_value': None, 'threshold': tol, 'status': 'NA', 'auto': False, 'note': '',
             'master': d['master'], 'relation': d['relation'], 'n_exempt': d.get('n_exempt', 0), '_idx': idx}
        recs.append(r)
        if d['value'] is None:
            r['note'] = d['note']; continue
        unmatched = []
        if tol is not None:
            for P_, dv, ex in ((d['_A'], d['_da'], None), (d['_B'], d['_db'], None)):
                for q, v in zip(P_, dv):
                    if v > tol:
                        unmatched.append((round(float(q[0]), 1), round(float(q[1]), 1), round(float(v), 2)))
        r['unmatched'] = unmatched[:12]; r['n_unmatched'] = len(unmatched)
        r['exceeds'] = bool(tol is not None and d['value'] > tol)
        r['status'] = ('FLAG' if gating and r['exceeds'] else 'INFO') if tol is not None else 'UNCALIBRATED'
        if r['exceeds']:
            r['note'] = '%s is %s of %s (%s); deviation %.2f mm > tolerance %.2f mm outside the trims; %d stones unmatched, first at %s' % (
                name, 'a copy', d['master'], d['relation'], d['value'], tol, len(unmatched), unmatched[0][:2] if unmatched else '-')
        else:
            r['note'] = 'copy of %s (%s): deviation %.3f mm outside the trims (tolerance %s)' % (d['master'], d['relation'], d['value'], tol)
    return recs


def measure(ctx, rec):
    """{copy: deviation} of every declared copy (calibration of the tolerance)"""
    return {n: copy_deviation(ctx, rec, n)['value'] for n, s in rec['parts'].items() if s.get('copy_of') is not None}


# Calibration boards: designs whose build record declares copies, used to derive
# F9.tolerance_mm (measure_accepted below). Empty in this distribution; add your
# own (design, revision) pairs under your holistic/designs folder to recalibrate.
ACCEPTED_COPY_BOARDS = []
MARGIN_MM = 0.5


def measure_accepted(holistic=None):
    """({'design/rev': largest deviation}, tolerance = largest + MARGIN_MM): how thresholds.json F9.tolerance_mm is made"""
    import os
    import loader
    import build_record as BR
    base = holistic or loader.HOLISTIC
    out = {}
    for d, rev in ACCEPTED_COPY_BOARDS:
        folder = os.path.join(base, 'opus', d, rev)
        rec = BR.load(folder)
        if rec is None:
            continue
        s, f, hp = loader.design_paths(d)
        ctx = loader.load_ctx(os.path.join(folder, 'final_stones_by_part.csv'), s if os.path.exists(s) else None, f if os.path.exists(s) else None)
        vals = [v for v in measure(ctx, rec).values() if v is not None]
        out['%s/%s' % (d, rev)] = max(vals) if vals else None
    if not out:
        raise ValueError('ACCEPTED_COPY_BOARDS is empty: no calibration boards configured')
    top = max(v for v in out.values() if v is not None)
    return out, round(top + MARGIN_MM, 4)
