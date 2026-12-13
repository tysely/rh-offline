"""F5 forced axis (BUILD_RECORD_SPEC.md 3.1, amendment A3): a straight run of stones laid on a declared mirror axis
inside a fill built as closed contour loops.

Runs only where a build record exists, and judges ONLY the axes the record declares (a mirror axis with line_mm).
Applies to a part of kind `fill` whose construction is `loops` (or `contour_rows`: courses that follow the outline and
wrap the tip are the same construction for this check, spec 3.1). Not judged: `rows` regions, where a row on the
axis is the construction itself.

Region of a part = the part, its declared copies (the mirror half) and the parts that are region_of it; the hull of
those stones. Every board stone of any part inside that hull counts.
Rule: the longest run of consecutive stones within 0.25 x PITCH of a declared axis line, consecutive spacing <= LINK,
is FLAGged when longer than n_loops + 1, n_loops = floor(rows across / 2) (rows across as SPEC_F1_F4 0.8 B). In a loop
fill each closed loop meets the axis only at its turn, so the run is at most about one stone per loop; a row laid along
the axis runs the region's length. The bound follows from the construction, it is not fitted. F5 stays PROVISIONAL
(one owner FIX, v0058).

A part declared `added` that lies on an axis inside any fill is always reported for the eye (INFO)."""
import fnmatch

import numpy as np
from scipy.spatial import cKDTree

import consts as K
from consts import LINK, PITCH
import f3_fill_rows as f3

ON_AXIS = 0.25 * PITCH
FILL_CONSTRUCTIONS = ('loops', 'contour_rows')


def _axes(rec):
    return [a for a in rec.get('axes') or [] if a.get('kind') == 'mirror' and a.get('line_mm')]


def _copies(rec, name):
    """name and every part that is a copy of it (transitively)"""
    out = [name]
    for n, s in rec['parts'].items():
        if s.get('copy_of') in out and n not in out:
            out.append(n)
    return out


def region_parts(rec, name):
    """(fill parts, child parts) of a loops fill: the part with its copies, and the parts that sit in them"""
    own = _copies(rec, name)
    kids = [n for n, s in rec['parts'].items() if s.get('region_of') in own and n not in own]
    return own, kids


def axis_distance(P, line):
    p0, p1 = np.array(line, float); v = p1 - p0; v /= np.hypot(*v)
    d = P - p0
    return np.abs(d[:, 0] * v[1] - d[:, 1] * v[0]), d @ v


def longest_run(P, line, link=LINK, tol=ON_AXIS):
    """(longest run of consecutive on-axis stones, indices into P of that run)"""
    if not len(P):
        return 0, np.zeros(0, int)
    dist, t = axis_distance(P, line)
    idx = np.nonzero(dist <= tol)[0]
    if not len(idx):
        return 0, idx
    idx = idx[np.argsort(t[idx])]
    gaps = np.diff(t[idx])
    cuts = np.nonzero(gaps > link)[0] + 1
    runs = np.split(idx, cuts)
    best = max(runs, key=len)
    return len(best), best


def run(ctx, rec):
    from shapely import contains_xy
    from shapely.geometry import MultiPoint
    out = []
    axes = _axes(rec)
    hulls = []
    for name, spec in rec['parts'].items():
        if not ((spec.get('construction') == 'loops') or (spec.get('kind') == 'fill' and spec.get('construction') == 'contour_rows')) or spec.get('copy_of') is not None:
            continue
        own, kids = region_parts(rec, name)
        idx = np.concatenate([ctx.part_idx(n) for n in own + kids]) if (own + kids) else np.zeros(0, int)
        r = {'fp': 'F5', 'region': name, 'part': name, 'centre_mm': None, 'radius_mm': None, 'value': None,
             'source_value': None, 'threshold': None, 'status': 'NA', 'auto': False, 'note': '', '_idx': idx,
             'provisional': True}
        out.append(r)
        if len(idx) < K.FP_MIN_STONES:
            r['note'] = 'fewer than %d stones' % K.FP_MIN_STONES; continue
        Q = ctx.P[idx]; c = Q.mean(0)
        r['centre_mm'] = [round(float(c[0]), 1), round(float(c[1]), 1)]; r['radius_mm'] = round(float(np.hypot(*(Q - c).T).max()), 1)
        # the region is the union of the hulls of its parts (the part, its mirror half, its children), not one hull over
        # all of them: the hull of two mirror petals would sweep in the stones of the petal between them
        from shapely.ops import unary_union
        # a region is one connected piece of the part's stones (link LINK): the hull of two mirror petals, or of every
        # flower of a part, would sweep in stones of other shapes
        import regions as RG
        nc, lab = RG.components(Q, LINK)
        pieces = []
        for k in range(nc):
            Qk = Q[lab == k]; Ik = idx[lab == k]
            if len(Qk) < K.FP_MIN_STONES:
                continue
            hull = MultiPoint([tuple(q) for q in Qk]).convex_hull.buffer(0.05)
            hulls.append((name, hull))
            pieces.append((Qk, Ik, hull))
        if not axes:
            r['note'] = 'no declared axis (F5 judges only declared axes)'; continue
        if not pieces:
            r['note'] = 'no connected piece of %d stones or more' % K.FP_MIN_STONES; continue
        worst = None
        for Qk, Ik, hull in pieces:
            rows = f3.rows_across(Qk); n_loops = int(np.floor(rows / 2)); bound = n_loops + 1
            inside = contains_xy(hull, ctx.P[:, 0], ctx.P[:, 1])
            Pin = ctx.P[inside]; Iin = np.nonzero(inside)[0]
            best = (0, None, None)
            for a in axes:
                n, run_i = longest_run(Pin, a['line_mm'])
                if n > best[0]:
                    best = (n, a['name'], Iin[run_i])
            cand = (best[0] - bound, best, rows, n_loops, bound)
            if worst is None or cand[0] > worst[0]:
                worst = cand
        _, best, rows, n_loops, bound = worst
        r.update(value=best[0], threshold=bound, rows_across=rows, n_loops=n_loops, axis=best[1], pieces=len(pieces))
        if best[0] > bound:
            r['status'] = 'FLAG'; r['_idx'] = best[2]
            cc = ctx.P[best[2]].mean(0); r['centre_mm'] = [round(float(cc[0]), 1), round(float(cc[1]), 1)]
            r['note'] = ('%d stones in a straight run on the declared axis %r inside %s, built as %s '
                         '(%.1f rows across, so at most %d on the axis); a row laid on the axis through a loop fill' %
                         (best[0], best[1], name, spec['construction'], rows, bound))
        else:
            r['status'] = 'OK'
            r['note'] = 'longest on-axis run %d <= %d (%.1f rows across)' % (best[0], bound, rows)
    # parts declared `added` that lie on a declared axis inside any fill region: always for the eye
    for name, spec in rec['parts'].items():
        if 'added' not in spec or not axes:
            continue
        idx = ctx.part_idx(name)
        if not len(idx):
            continue
        for fname, hull in hulls:
            if fname == name:
                continue
            inh = contains_xy(hull, ctx.P[idx, 0], ctx.P[idx, 1])
            for a in axes:
                dist, _ = axis_distance(ctx.P[idx], a['line_mm'])
                on = idx[inh & (dist <= ON_AXIS)]
                if len(on):
                    cc = ctx.P[on].mean(0)
                    out.append({'fp': 'F5', 'region': '%s in %s' % (name, fname), 'part': name,
                                'centre_mm': [round(float(cc[0]), 1), round(float(cc[1]), 1)], 'radius_mm': 10.0,
                                'value': int(len(on)), 'threshold': None, 'status': 'INFO', 'auto': False, '_idx': on,
                                'note': 'added part %s (%s) has %d stones on the declared axis %r inside the fill %s: look' %
                                        (name, spec['added'], len(on), a['name'], fname)})
    return out
