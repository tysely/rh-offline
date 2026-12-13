"""Named fill rules for stone construction, after the fill vocabulary of commercial bling digitizers (Sierra Hotfix Era
manual, research/sierra_hotfix_era/STUDY_NOTES.md). Each function takes a geometry (mm) and explicit, named
parameters, and returns ``(stones, spec)``: the stone centres (N x 2, mm) and a spec dict that names the rule and its
parameters, so a build summary can say how every part was made.

Rules
  path_stones   stones along a line. Fitting mode:
                  'path'            stones at both ends, whole equal steps along the whole length
                  'reference'       stones only on the given nodes
                  'path_reference'  stones on every node, whole equal steps between consecutive nodes
                  'path_corners'    stones on every corner (turn > corner_deg) and end, whole steps between
                Variable spacing: pitch_end ramps the step linearly from pitch (start) to pitch_end (end).
  ring_fill     rows that follow the outline inward (adaptive contour), driven by a ring pattern: a string of
                'R' (a row) and '-' (a skipped row step, i.e. a white gap), applied from the outline inward;
                repeat=True repeats it until the shape is used up.
  flat_fill     a grid of rows along a direction: row step, row-to-row offset (0, 0.25, 1/3, 0.5 ...), border
                clipping ('inside' = the whole hole inside the shape, 'centre' = the centre inside) and tolerance.
  uniform_fill  an even cover of an area: 'hexagon' (a hex grid, independent of the shape) or 'radial' (the grid relaxed
                until neighbours sit near the pitch, so it follows the shape: smart fit). border=True adds the
                outline row first (auto-border: one object, a body fill and a border fill).
  fill_gaps     position tolerance for any fill: adds stones where the strict spacing leaves a gap. tolerance 0 adds
                only stones that keep the full pitch; 1 lets them come down to the gate floor.

Paths and rings keep the builder floor (config.FLOOR, 4.0 mm) between all their stones: a stone that would come
closer (e.g. across a sharp tip) is dropped and counted in the spec ('dropped_below_floor'). Steps of path rules stay
inside [min_step, max_step] where the geometry allows; the spec reports the actual range. fill_gaps alone may go down
to the gate floor (config.GATE_FLOOR, 3.9 mm), and only as far as its tolerance allows.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.prepared import prep

from . import config

MODES = ('path', 'reference', 'path_reference', 'path_corners')


# ------------------------------------------------------------------ geometry helpers
def _arclen(Q):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]


def _turns(Q, closed):
    """turning angle (degrees) at every vertex of a polyline"""
    n = len(Q)
    t = np.zeros(n)
    rng = range(n) if closed else range(1, n - 1)
    for k in rng:
        u, v = Q[k] - Q[k - 1], Q[(k + 1) % n] - Q[k]
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu > 1e-9 and nv > 1e-9:
            t[k] = math.degrees(math.acos(float(np.clip(u @ v / (nu * nv), -1, 1))))
    return t


def smooth_ring(xy, sigma=2.0, step=0.25):
    """closed ring resampled every ``step`` mm and smoothed with a circular Gaussian of ``sigma`` mm (no splines)"""
    xy = np.asarray(xy, float)
    Q = np.vstack([xy, xy[:1]])
    sl = _arclen(Q)
    L = sl[-1]
    n = max(12, int(L / step))
    t = np.linspace(0, L, n, endpoint=False)
    R = np.c_[np.interp(t, sl, Q[:, 0]), np.interp(t, sl, Q[:, 1])]
    if sigma > 0:
        sg = max(0.5, sigma / (L / n))
        R = np.c_[gaussian_filter1d(R[:, 0], sg, mode='wrap'), gaussian_filter1d(R[:, 1], sg, mode='wrap')]
    return R


def _corner_indices(Q, closed, corner_deg, window=1.5):
    """indices of corners: vertices where the direction turns more than corner_deg over +-window mm"""
    QQ = np.vstack([Q, Q[:1]]) if closed else Q
    sl = _arclen(QQ)
    L = sl[-1]
    n = len(Q)

    def at(s):                                         # point at arc length s (wrapped when closed)
        s = s % L if closed else min(max(s, 0.0), L)
        return np.array([np.interp(s, sl, QQ[:, 0]), np.interp(s, sl, QQ[:, 1])])
    out = []
    for i in range(n):
        if not closed and (i == 0 or i == n - 1):
            continue
        w = window
        if not closed:
            w = min(window, sl[i], L - sl[i])
            if w < 1e-6:
                continue
        a, b = at(sl[i] - w), at(sl[i] + w)
        u, v = Q[i] - a, b - Q[i]
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu < 1e-9 or nv < 1e-9:
            continue
        ang = math.degrees(math.acos(float(np.clip(u @ v / (nu * nv), -1, 1))))
        if ang > corner_deg:
            out.append((ang, i))
    keep = []
    for ang, i in sorted(out, reverse=True):
        d = [min(abs(sl[i] - sl[j]), L - abs(sl[i] - sl[j])) if closed else abs(sl[i] - sl[j]) for j in keep]
        if all(x > 2 * window for x in d):
            keep.append(i)
    return sorted(keep)


def _ramp_positions(L, p0, p1, n):
    """n steps over length L whose lengths ramp linearly from p0 to p1 (scaled to sum to L); returns n+1 positions"""
    if n <= 0:
        return np.array([0.0, L])
    w = np.linspace(p0, p1, n)
    w = w / w.sum() * L
    return np.r_[0.0, np.cumsum(w)]


def _steps_for(L, pitch, min_step, max_step):
    """whole number of steps over L closest to pitch, kept inside [min_step, max_step] where possible"""
    n = max(1, int(round(L / pitch)))
    while n > 1 and L / n < min_step:
        n -= 1
    while L / n > max_step and L / (n + 1) >= min_step:
        n += 1
    return n


def _divide(D, pitch, pitch_end, min_step, max_step):
    """stones at both ends of dense polyline D and whole steps between (ramped if pitch_end is set)"""
    sl = _arclen(D)
    L = sl[-1]
    if L < 1e-6:
        return D[:1].copy()
    n = _ramp_steps(L, pitch, pitch_end, min_step, max_step)
    t = _ramp_positions(L, pitch, pitch if pitch_end is None else pitch_end, n)
    return np.c_[np.interp(t, sl, D[:, 0]), np.interp(t, sl, D[:, 1])]


def _ramp_steps(L, pitch, pitch_end, min_step, max_step):
    """whole steps over L; with a ramp, fewer steps until the smallest scaled step keeps min(min_step, pitch)"""
    if pitch_end is None:
        return _steps_for(L, pitch, min(min_step, pitch), max(max_step, pitch))
    pm = 0.5 * (pitch + pitch_end)
    n = _steps_for(L, pm, min(min_step, pm), max(max_step, pm, pitch_end))
    lo = min(min_step, pitch, pitch_end)
    while n > 1:
        w = np.linspace(pitch, pitch_end, n)
        if (w / w.sum() * L).min() >= lo - 1e-9:
            break
        n -= 1
    return n


def _dense(Q, step=0.1):
    out = [Q[:1]]
    for a, b in zip(Q[:-1], Q[1:]):
        n = max(1, int(math.ceil(np.hypot(*(b - a)) / step)))
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + (b - a) * t)
    return np.vstack(out)


def _dedupe(X, floor):
    """drop stones closer than floor to an earlier stone (keeps order)"""
    keep = []
    for q in X:
        if all(math.hypot(*(q - k)) >= floor - 1e-9 for k in keep):
            keep.append(q)
    return np.array(keep) if keep else np.zeros((0, 2))


def _step_range(X, closed):
    if len(X) < 2:
        return None
    d = np.hypot(*np.diff(np.vstack([X, X[:1]]) if closed else X, axis=0).T)
    return [round(float(d.min()), 3), round(float(d.max()), 3)]


# ------------------------------------------------------------------ path
def path_stones(nodes, mode='path_corners', closed=False, pitch=config.PITCH, pitch_end=None,
                min_step=config.FLOOR, max_step=config.PITCH_MAX, corner_deg=40.0, floor=config.FLOOR):
    """stones along a line through ``nodes`` (mm, ordered); see the module doc for the fitting modes"""
    if mode not in MODES:
        raise ValueError('mode must be one of %s' % (MODES,))
    Q = np.asarray(nodes, float)
    if closed and len(Q) > 2 and np.hypot(*(Q[0] - Q[-1])) < 1e-6:
        Q = Q[:-1]
    if mode == 'reference':
        X = _dedupe(Q, floor)
        return X, {'rule': 'path', 'fitting_mode': mode, 'closed': bool(closed), 'stones': int(len(X)),
                   'step_mm': _step_range(X, closed)}
    if mode == 'path':
        cuts = [] if closed else [0, len(Q) - 1]
    elif mode == 'path_reference':
        cuts = list(range(len(Q)))
    else:
        cuts = _corner_indices(Q, closed, corner_deg)
        if not closed:
            cuts = sorted(set([0, len(Q) - 1] + cuts))
    QQ = np.vstack([Q, Q[:1]]) if closed else Q
    if closed and not cuts:
        D = _dense(QQ)
        sl = _arclen(D)
        L = sl[-1]
        n = max(3, _ramp_steps(L, pitch, pitch_end, min_step, max_step))
        t = _ramp_positions(L, pitch, pitch if pitch_end is None else pitch_end, n)[:-1]
        X = np.c_[np.interp(t, sl, D[:, 0]), np.interp(t, sl, D[:, 1])]
    else:
        if closed:
            cuts = cuts + [cuts[0] + len(Q)]
        segs = []
        total = _arclen(_dense(QQ))[-1]
        done = 0.0
        for a, b in zip(cuts[:-1], cuts[1:]):
            idx = [i % len(Q) for i in range(a, b + 1)]
            D = _dense(Q[idx])
            Ls = _arclen(D)[-1]
            if pitch_end is None:
                p0 = p1 = pitch
            else:                                    # the ramp runs over the whole line, piece by piece
                p0 = pitch + (pitch_end - pitch) * done / total
                p1 = pitch + (pitch_end - pitch) * (done + Ls) / total
            done += Ls
            A = _divide(D, p0, None if pitch_end is None else p1, min_step, max_step)
            segs.append(A if not segs else A[1:])
        X = np.vstack(segs)
        if closed and len(X) > 1 and np.hypot(*(X[0] - X[-1])) < 1e-6:
            X = X[:-1]
    n0 = len(X)
    X = _dedupe(X, floor)
    spec = {'rule': 'path', 'fitting_mode': mode, 'closed': bool(closed), 'pitch_mm': pitch,
            'pitch_end_mm': pitch_end, 'stones': int(len(X)), 'step_mm': _step_range(X, closed),
            'dropped_below_floor': int(n0 - len(X))}
    if mode == 'path_corners':
        spec['corners'] = int(len(cuts) - (1 if closed else 0))
    return X, spec


# ------------------------------------------------------------------ rings (adaptive contour)
def _poly_parts(g):
    if g.is_empty:
        return []
    return list(g.geoms) if g.geom_type in ('MultiPolygon', 'GeometryCollection') else [g]


def smooth_polygon(poly, sigma=3.0, min_area=2.0):
    """outline and holes of every part smoothed along their length with a Gaussian of ``sigma`` mm: removes the
    stone-scale notches of an outline traced through stone centres, keeps features longer than a few sigma"""
    from shapely.ops import unary_union
    out = []
    for q in _poly_parts(poly):
        if q.area < min_area:
            continue
        ext = smooth_ring(np.array(q.exterior.coords)[:-1], sigma=sigma)
        holes = [smooth_ring(np.array(h.coords)[:-1], sigma=min(sigma, 0.15 * h.length)) for h in q.interiors
                 if Polygon(h).area >= min_area]
        g = Polygon(ext, holes).buffer(0)
        if not g.is_empty:
            out.append(g)
    return unary_union(out) if out else poly


def auto_row_step(poly, pitch=config.PITCH, lo=3.95, hi=4.5, cell=0.5):
    """row step for rings that meet cleanly in the middle of a band: the typical half-thickness r of the shape (median
    distance to the border along its ridge) is split so that the innermost rows from opposite sides sit one step apart,
    r = (k + 0.5) * step. Falls back to ``pitch`` when that step leaves [lo, hi]. Returns (step, info)."""
    minx, miny, maxx, maxy = poly.bounds
    gx, gy = np.meshgrid(np.arange(minx, maxx, cell), np.arange(miny, maxy, cell))
    pr = prep(poly)
    inside = np.fromiter((pr.contains(Point(x, y)) for x, y in zip(gx.ravel(), gy.ravel())), bool, gx.size).reshape(gx.shape)
    if inside.sum() < 9:
        return pitch, {'half_thickness_mm': None, 'used': 'pitch'}
    bd = poly.boundary
    D = np.zeros(gx.shape)
    for i, j in zip(*np.nonzero(inside)):
        D[i, j] = bd.distance(Point(gx[i, j], gy[i, j]))
    from scipy.ndimage import maximum_filter
    ridge = inside & (D >= maximum_filter(D, size=3) - 1e-9) & (D > cell)
    if not ridge.any():
        return pitch, {'half_thickness_mm': None, 'used': 'pitch'}
    r = float(np.median(D[ridge]))
    k = max(0, int(round(r / pitch - 0.5)))
    step = r / (k + 0.5)
    if not lo <= step <= hi:
        return pitch, {'half_thickness_mm': round(r, 2), 'used': 'pitch'}
    return step, {'half_thickness_mm': round(r, 2), 'rows_per_side': k + 1, 'used': 'auto'}


def _ring_phased(sm, pitch, placed, floor, phases=8):
    """stones at whole even steps around closed ring ``sm``, the phase chosen so the most stones clear ``placed`` (the
    rows already laid), then the largest clearance: neighbouring rows stagger like a hex pack"""
    Q = np.vstack([sm, sm[:1]])
    sl = _arclen(Q)
    L = sl[-1]
    n = max(3, _steps_for(L, pitch, config.FLOOR, config.PITCH_MAX))
    T = cKDTree(placed) if len(placed) else None
    best = None
    for f in np.arange(phases) / phases:
        t = (np.arange(n) + f) * L / n
        X = np.c_[np.interp(t, sl, Q[:, 0]), np.interp(t, sl, Q[:, 1])]
        d = T.query(X)[0] if T is not None else np.full(len(X), 99.0)
        key = (int((d >= floor - 1e-9).sum()), float(d.min()))
        if best is None or key > best[0]:
            best = (key, X, d)
    _, X, d = best
    return X[d >= floor - 1e-9], int((d < floor - 1e-9).sum())


def ring_fill(poly, pattern='R', repeat=True, row_step=config.PITCH, pitch=config.PITCH, smooth=2.0,
              corner_deg=60.0, floor=config.FLOOR, max_rings=60, stagger=True):
    """rows following the outline (and every hole) inward, per ring pattern (see module doc). ``poly`` is the outline
    through the outer stone centres (shapely Polygon, mm). row_step='auto' splits the shape's typical thickness so
    the rows from opposite sides meet one step apart. stagger=True phases each inner row against the rows already
    laid, as a hex pack does, which lets rows sit as close as pitch*sqrt(3)/2 while stones keep the floor."""
    if not pattern or set(pattern) - {'R', '-'}:
        raise ValueError("pattern is a string of 'R' (row) and '-' (gap)")
    poly = Polygon(poly) if not hasattr(poly, 'buffer') else poly
    auto = None
    if row_step == 'auto':
        row_step, auto = auto_row_step(poly, pitch, lo=pitch * math.sqrt(3) / 2 if stagger else 3.95)
    placed = np.zeros((0, 2))
    placed_rows, dropped, k = [], 0, 0
    seq = pattern
    while k < max_rings:
        tok = seq[k % len(seq)] if repeat else (seq[k] if k < len(seq) else None)
        if tok is None:
            break
        g = poly if k == 0 else poly.buffer(-row_step * k, join_style=1).buffer(-0.8, join_style=1).buffer(0.8, join_style=1)
        parts = [q for q in _poly_parts(g) if q.area > 0.5]
        if not parts:
            break
        if tok == 'R':
            for q in parts:
                for ring in [q.exterior] + list(q.interiors):
                    xy = np.array(ring.coords)[:-1]
                    if len(xy) < 3:
                        continue
                    L = ring.length
                    if L < 2.5 * pitch:                  # too small for a ring: one stone at its centre
                        c = np.array(q.centroid.coords)
                        if not len(placed) or cKDTree(placed).query(c)[0][0] >= floor:
                            placed = np.vstack([placed, c])
                        continue
                    sm = smooth_ring(xy, sigma=smooth if L > 30 else smooth / 2)
                    if k == 0 or not stagger:
                        X, _ = path_stones(sm, mode='path_corners', closed=True, pitch=pitch, corner_deg=corner_deg,
                                           floor=floor)
                        if len(placed):
                            d = cKDTree(placed).query(X)[0]
                            dropped += int((d < floor - 1e-9).sum())
                            X = X[d >= floor - 1e-9]
                    else:
                        X, dr = _ring_phased(sm, pitch, placed, floor)
                        dropped += dr
                    placed = np.vstack([placed, X]) if len(X) else placed
            placed_rows.append(k)
        k += 1
    X = _dedupe(placed, floor) if len(placed) else np.zeros((0, 2))
    dropped += int(len(placed) - len(X))
    return X, {'rule': 'rings', 'dropped_below_floor': dropped, 'pattern': pattern, 'repeat': bool(repeat),
               'row_step_mm': round(float(row_step), 3), 'auto_step': auto, 'stagger': bool(stagger),
               'pitch_mm': pitch, 'rows': len(placed_rows), 'row_index': placed_rows, 'stones': int(len(X))}


# ------------------------------------------------------------------ row fill (the card's own fill structure)
def _row_curves(poly, h, smooth, max_rows=60):
    """closed row curves: the outline and every hole offset inward by k*h, smoothed (a list per row index)"""
    rows = []
    for k in range(max_rows):
        g = poly if k == 0 else poly.buffer(-h * k, join_style=1).buffer(-0.6, join_style=1).buffer(0.6, join_style=1)
        parts = [q for q in _poly_parts(g) if q.area > 0.3]
        if not parts:
            break
        cur = []
        for q in parts:
            for ring in [q.exterior] + list(q.interiors):
                xy = np.array(ring.coords)[:-1]
                if len(xy) < 3:
                    continue
                cur.append(smooth_ring(xy, sigma=smooth if ring.length > 25 else smooth / 2, step=0.2))
        rows.append(cur)
    return rows


def row_fill(poly, pitch=config.PITCH, along=4.35, row_step='auto', floor=config.FLOOR, smooth=1.5, iters=120,
             border_along=None, others=None):
    """the fill structure of hand-set stone cards (measured on Mega KK card 544): rows that follow the border (outline
    and holes) inward, a row step under one pitch, stones staggered against the neighbouring rows, the nearest
    neighbours at about one pitch and stones along a row a little looser (card: 1.0 / 1.05-1.1 pitch; density about
    0.9 of a hexagonal pack).
      1. row curves: the outline offset inward by k*h (h = 'auto': the band's half-thickness split into whole steps
         between pitch*0.85 and pitch)
      2. stones evenly along each row at ``along`` (the border row at ``border_along``, default ``pitch``)
      3. row-constrained relaxation: every stone slides only ALONG its own row, pushed by the stones of its own and the
         neighbouring rows, so the rows stay crisp and the stones settle into a stagger
      4. a stone still closer than ``floor`` to another (where rows converge at a tip) is removed from the shorter
         row; a gap longer than 1.6 x along in a row gets a stone; then a short re-relaxation
    ``others``: stones already built nearby (outline lines); they push but do not move."""
    poly = Polygon(poly) if not hasattr(poly, 'buffer') else poly
    border_along = pitch if border_along is None else border_along
    info = {}
    if row_step == 'auto':
        lo_h = pitch * 0.85
        h, info = auto_row_step(poly, pitch, lo=lo_h, hi=pitch)
        if info.get('used') != 'auto':
            h = 0.9 * pitch
    else:
        h = float(row_step)
    rows = _row_curves(poly, h, smooth)
    curves = []                                  # (row index, dense closed curve, arclen table)
    for k, cur in enumerate(rows):
        for c in cur:
            Q = np.vstack([c, c[:1]])
            sl = _arclen(Q)
            if sl[-1] < 0.5:
                continue
            curves.append((k, Q, sl))
    # initial stones
    S_curve, S_s = [], []
    for ci, (k, Q, sl) in enumerate(curves):
        L = sl[-1]
        a = border_along if k == 0 else along
        if L < 2.2 * pitch:                     # a tiny row: one stone at its middle
            n = 1
        else:
            n = max(3, int(round(L / a)))
        for j in range(n):
            S_curve.append(ci)
            S_s.append((j + (0.5 if k % 2 else 0.0)) * L / n)
    S_curve = np.array(S_curve, int)
    S_s = np.array(S_s, float)
    O = np.asarray(others, float).reshape(-1, 2) if others is not None and len(others) else np.zeros((0, 2))

    def pos(ci, s):
        k, Q, sl = curves[ci]
        s = s % sl[-1]
        return np.array([np.interp(s, sl, Q[:, 0]), np.interp(s, sl, Q[:, 1])])

    def positions():
        return np.array([pos(c, s) for c, s in zip(S_curve, S_s)]) if len(S_s) else np.zeros((0, 2))

    def tangent(ci, s, eps=0.3):
        t = pos(ci, s + eps) - pos(ci, s - eps)
        n_ = np.linalg.norm(t)
        return t / n_ if n_ > 1e-9 else np.array([1.0, 0.0])

    target = 1.02 * pitch

    def relax(n_it):
        nonlocal S_s
        for it in range(n_it):
            X = positions()
            A = np.vstack([X, O]) if len(O) else X
            T = cKDTree(A)
            F = np.zeros(len(X))
            pairs = T.query_pairs(target * 1.15, output_type='ndarray')
            for i, j in pairs:
                if i >= len(X) and j >= len(X):
                    continue
                v = A[i] - A[j]
                d = math.hypot(*v)
                if d < 1e-9:
                    continue
                same_row = i < len(X) and j < len(X) and S_curve[i] == S_curve[j]
                want = (along if curves[S_curve[i]][0] else border_along) if same_row else target
                if d >= want:
                    continue
                f = (want - d) / d * v
                if i < len(X):
                    F[i] += f @ tangent(S_curve[i], S_s[i])
                if j < len(X):
                    F[j] -= f @ tangent(S_curve[j], S_s[j])
            S_s = S_s + 0.35 * np.clip(F, -0.8, 0.8)
            if np.abs(F).max() < 0.02:
                break

    relax(iters)
    removed = inserted = 0
    for _round in range(4):
        X = positions()
        A = np.vstack([X, O]) if len(O) else X
        d, j = cKDTree(A).query(X, k=2)
        bad = [i for i in range(len(X)) if d[i, 1] < floor - 1e-9]
        drop = set()
        for i in bad:
            o = j[i, 1]
            if o >= len(X):
                drop.add(i)
                continue
            if i in drop or o in drop:
                continue
            # remove from the shorter row (the inner one at a tip)
            Li, Lo = curves[S_curve[i]][2][-1], curves[S_curve[o]][2][-1]
            drop.add(i if (Li, i) < (Lo, o) else o)
        keep = np.array([i not in drop for i in range(len(X))], bool)
        removed += int((~keep).sum())
        S_curve, S_s = S_curve[keep], S_s[keep]
        # gaps along rows
        add_c, add_s = [], []
        for ci in np.unique(S_curve):
            L = curves[ci][2][-1]
            ss = np.sort(S_s[S_curve == ci] % L)
            if len(ss) < 2:
                continue
            gaps = np.diff(np.r_[ss, ss[0] + L])
            a = along if curves[ci][0] else border_along
            for g0, gl in zip(ss, gaps):
                if gl > 1.6 * a:
                    m = int(round(gl / a)) - 1
                    for t in range(1, m + 1):
                        add_c.append(ci)
                        add_s.append(g0 + gl * t / (m + 1))
        if add_c:
            inserted += len(add_c)
            S_curve = np.r_[S_curve, add_c].astype(int)
            S_s = np.r_[S_s, add_s]
        if not len(drop) and not add_c:
            break
        relax(iters // 3)
    X = positions()
    if len(O) and len(X):                       # final clearance against the outline lines
        dd = cKDTree(O).query(X)[0]
        removed += int((dd < floor - 1e-9).sum())
        X = X[dd >= floor - 1e-9]
    X = _dedupe(X, floor) if len(X) else X
    nn = cKDTree(X).query(X, k=2)[0][:, 1] if len(X) > 1 else np.zeros(0)
    return X, {'rule': 'rows', 'row_step_mm': round(float(h), 3), 'along_mm': along, 'border_along_mm': border_along,
               'rows': len(rows), 'removed_at_tips': removed, 'inserted_in_gaps': inserted, 'auto_step': info,
               'stones': int(len(X)), 'step_mm': [round(float(nn.min()), 3), round(float(np.median(nn)), 3)] if len(nn) else None}


# ------------------------------------------------------------------ packed fill (relaxed, card density)
def pack_fill(poly, pitch=config.PITCH, spacing=4.35, floor=config.FLOOR, border=True, smooth=1.5, iters=400,
              seed=0, others=None, n_target=None):
    """an even packing of the area at a chosen density, as a uniform radial bling fill does it properly: the border
    rows (outline and every hole, evenly stoned at ``pitch``) are fixed, the interior stones start at random and
    relax under a soft repulsion until neighbours sit near ``spacing``. Against the fixed border the packing layers
    into rows that follow the outline, and in wide parts it becomes a near-hexagonal pack with natural defects, the
    texture of hand-set stone cards (measured on Mega KK card 544: neighbours at 1.0-1.1 pitch, density about 0.9 of
    a hexagonal pack at pitch, i.e. a hexagonal-equivalent spacing of about 1.06 pitch = 4.35 mm).
    n_target: the total stone count (border + interior); default from ``spacing``.
    others: stones built nearby (outline lines); they push but do not move."""
    rng = np.random.default_rng(seed)
    poly = Polygon(poly) if not hasattr(poly, 'buffer') else poly
    Bd = []
    if border:
        for q in _poly_parts(poly):
            for ring in [q.exterior] + list(q.interiors):
                xy = np.array(ring.coords)[:-1]
                if len(xy) < 3 or ring.length < 2.5 * pitch:
                    continue
                X, _ = path_stones(smooth_ring(xy, sigma=smooth if ring.length > 25 else smooth / 2), mode='path',
                                   closed=True, pitch=pitch, floor=floor)
                Bd.append(X)
    B = _dedupe(np.vstack(Bd), floor) if Bd else np.zeros((0, 2))
    O = np.asarray(others, float).reshape(-1, 2) if others is not None and len(others) else np.zeros((0, 2))
    Fix = np.vstack([B, O]) if len(O) else B
    inner = poly.buffer(-(pitch * 0.8 if border else 0.0), join_style=1)
    if inner.is_empty or inner.area < 1.0:
        return B, {'rule': 'pack', 'border_stones': int(len(B)), 'interior_stones': 0, 'stones': int(len(B))}
    # stones whose centres cover a region of area A and perimeter P at hexagonal-equivalent spacing s:
    # A / (0.866 s^2) + P / (2 s) + 1 (the border row sits on the outline)
    n_est = int(round(poly.area / (math.sqrt(3) / 2 * spacing ** 2) + poly.length / (2 * spacing) + 1))
    n_all = min(n_target, n_est) if n_target is not None else n_est
    n_int = max(0, n_all - len(B))
    pin = prep(inner)
    minx, miny, maxx, maxy = inner.bounds
    pts = []
    while len(pts) < n_int:
        cand = rng.uniform([minx, miny], [maxx, maxy], (max(50, 4 * n_int), 2))
        pts += [p for p in cand if pin.contains(Point(p))]
    X = np.array(pts[:n_int]) if n_int else np.zeros((0, 2))
    walls = poly.buffer(-0.35 * pitch, join_style=1)
    pw = prep(walls)
    wall_ring = walls.boundary

    def relax(X, n_it, r0, temp0):
        for it in range(n_it):
            if not len(X):
                break
            A = np.vstack([X, Fix]) if len(Fix) else X
            pr = cKDTree(A).query_pairs(r0, output_type='ndarray')
            F = np.zeros_like(X)
            if len(pr):
                i, j = pr[:, 0], pr[:, 1]
                v = A[i] - A[j]
                d = np.hypot(*v.T)
                ok = d > 1e-9
                i, j, v, d = i[ok], j[ok], v[ok], d[ok]
                f = ((r0 - d) / d)[:, None] * v
                mi, mj = i < len(X), j < len(X)
                np.add.at(F, i[mi], f[mi])
                np.add.at(F, j[mj], -f[mj])
            temp = max(0.0, temp0 * (1 - it / (0.6 * n_it)))
            Xn = X + 0.4 * np.clip(F, -1.0, 1.0) + (rng.normal(0, temp, X.shape) if temp > 0 else 0)
            out = np.flatnonzero([not pw.contains(Point(q)) for q in Xn])
            for k_ in out:
                q = wall_ring.interpolate(wall_ring.project(Point(Xn[k_])))
                Xn[k_] = np.array(q.coords[0])
            X = Xn
        return X

    def prune(X):
        A = np.vstack([X, Fix]) if len(Fix) else X
        d, j = cKDTree(A).query(X, k=2)
        bad = np.flatnonzero(d[:, 1] < floor - 1e-9)
        drop = set()
        for k_ in bad[np.argsort(d[bad, 1])]:
            o = j[k_, 1]
            if k_ in drop or (o < len(X) and o in drop):
                continue
            drop.add(k_)
        return X[[k_ not in drop for k_ in range(len(X))]], len(drop)

    removed = added_total = 0
    X = relax(X, iters, spacing, 0.25)
    for cycle in range(4):                         # prune crowders, close gaps, relax again until it holds
        X, rm = prune(X)
        removed += rm
        X, ad = fill_gaps(X, inner, tolerance=0.0, pitch=spacing * 0.98, floor=floor, others=Fix) if len(X) else (X, 0)
        added_total += ad
        if not rm and not ad:
            break
        X = relax(X, iters // 3, spacing, 0.05)
    X, rm = prune(X)
    removed += rm
    X2, added = X, added_total
    allX = np.vstack([B, X2]) if len(X2) else B
    nn = cKDTree(allX).query(allX, k=2)[0][:, 1] if len(allX) > 1 else np.zeros(0)
    return allX, {'rule': 'pack', 'spacing_mm': spacing, 'border_stones': int(len(B)), 'interior_stones': int(len(X2)),
                  'removed': int(removed), 'gap_added': int(added), 'stones': int(len(allX)),
                  'step_mm': [round(float(nn.min()), 3), round(float(np.median(nn)), 3)] if len(nn) else None}


# ------------------------------------------------------------------ front fill (rows grown from the border)
def _signed_area(X):
    x, y = X[:, 0], X[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _soft_relax(X, Fix, r0, n_it, walls, step=0.4):
    """moving stones X push apart (and off the fixed ones) wherever closer than r0; kept inside ``walls``"""
    if not len(X) or n_it <= 0:
        return X
    pw = prep(walls)
    ring = walls.boundary
    nX = len(X)
    for _ in range(n_it):
        A = np.vstack([X, Fix]) if len(Fix) else X
        pr = cKDTree(A).query_pairs(r0, output_type='ndarray')
        if not len(pr):
            break
        i, j = pr[:, 0], pr[:, 1]
        v = A[i] - A[j]
        d = np.hypot(*v.T)
        ok = d > 1e-9
        i, j, v, d = i[ok], j[ok], v[ok], d[ok]
        f = ((r0 - d) / d)[:, None] * v
        F = np.zeros_like(X)
        mi, mj = i < nX, j < nX
        np.add.at(F, i[mi], f[mi])
        np.add.at(F, j[mj], -f[mj])
        X = X + step * np.clip(F, -0.8, 0.8)
        for k in range(nX):
            if not pw.contains(Point(X[k])):
                X[k] = np.array(ring.interpolate(ring.project(Point(X[k]))).coords[0])
    return X


def _prune_floor(X, Fix, floor):
    """drop moving stones closer than the floor to another stone, the most crowded first"""
    if not len(X):
        return X, 0
    A = np.vstack([X, Fix]) if len(Fix) else X
    d, j = cKDTree(A).query(X, k=2)
    bad = np.flatnonzero(d[:, 1] < floor - 1e-9)
    drop = set()
    for k in bad[np.argsort(d[bad, 1])]:
        o = j[k, 1]
        if k in drop or (o < len(X) and o in drop):
            continue
        drop.add(k)
    return X[[k not in drop for k in range(len(X))]], len(drop)


def front_fill(poly, pitch=config.PITCH, spacing=4.15, floor=config.FLOOR, smooth=1.5, others=None, max_rows=80,
               gap_fill=True, settle_rounds=3, settle_iters=40, row_step=3.6, adaptive=True):
    """rows grown inward from the border, stone by stone, as a hand setter lays a card fill: the outline row (and a row
    round every hole or notch) is set at ``pitch``; each next row puts one stone in every gap of the row before it, at
    ``spacing`` from both stones of the gap (a staggered, near-hexagonal row that follows the outline). Where a row
    bends inward its stones crowd and two merge into one; where it opens, a stone is added; rows coming from opposite
    sides meet in a seam. Gaps left in the seam are filled last. others: stones of nearby lines; they block, never move.
    Returns (stones, spec)."""
    from shapely.geometry.polygon import orient
    poly = Polygon(poly) if not hasattr(poly, 'buffer') else poly
    parts = [orient(q, 1.0) for q in _poly_parts(poly)]
    O = np.asarray(others, float).reshape(-1, 2) if others is not None and len(others) else np.zeros((0, 2))
    region = prep(poly.buffer(0.2, join_style=1))
    placed = [p for p in O]
    n_fixed = len(placed)
    chains = []
    border = []
    for q in parts:
        for ring in [q.exterior] + list(q.interiors):
            xy = np.array(ring.coords)[:-1]
            if len(xy) < 3 or ring.length < 2.5 * pitch:
                continue
            sa_ring = _signed_area(xy)
            X, _ = path_stones(smooth_ring(xy, sigma=smooth if ring.length > 25 else smooth / 2), mode='path',
                               closed=True, pitch=pitch, floor=floor)
            if len(X) < 3:
                continue
            if np.sign(_signed_area(X)) != np.sign(sa_ring):
                X = X[::-1]
            keep = []
            T = cKDTree(np.array(placed)) if placed else None
            for p in X:                                    # rings of touching parts must not overlap
                if T is not None and T.query(p)[0] < floor - 1e-9:
                    continue
                if keep and min(np.hypot(*(np.array(keep) - p).T)) < floor - 1e-9:
                    continue
                keep.append(p)
            placed += keep
            border += keep
            chains.append((np.array(keep), True))

    def fits(p, tree, extra, skip=None):
        if not region.contains(Point(p)):
            return False
        if tree is not None and tree.query(p)[0] < floor - 1e-9:
            return False
        for k, e in enumerate(extra):
            if k != skip and math.hypot(p[0] - e[0], p[1] - e[1]) < floor - 1e-9:
                return False
        return True

    def settle(p, tree, extra, skip=None):
        """push p out of anything closer than the floor (three tries)"""
        p = np.array(p, float)
        for _ in range(3):
            near = []
            if tree is not None:
                d, j = tree.query(p, k=3, distance_upper_bound=floor)
                near += [tree.data[jj] for dd, jj in zip(np.atleast_1d(d), np.atleast_1d(j)) if np.isfinite(dd)]
            near += [e for k, e in enumerate(extra) if k != skip and math.hypot(*(p - e)) < floor]
            if not near:
                break
            q = min(near, key=lambda e: math.hypot(*(p - e)))
            v = p - q
            dv = math.hypot(*v)
            if dv < 1e-9:
                return None
            p = q + v / dv * (floor + 0.02)
        return p if fits(p, tree, extra, skip) else None

    bnd = poly.boundary
    rows = 0
    merged = added_in_rows = 0
    while chains and rows < max_rows:
        tree = cKDTree(np.array(placed)) if placed else None
        # 1. every gap of every chain proposes one stone of the next row
        cands = []                                         # (point, chain index, order along the chain)
        for ci, (C, closed) in enumerate(chains):
            n = len(C)
            if n < 2:
                continue
            pairs = [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if closed and n > 2 else [])
            for oi, (i, j) in enumerate(pairs):
                a, b = C[i], C[j]
                g = math.hypot(*(b - a))
                if g > 1.75 * spacing or g < 1e-6:
                    continue
                t = (b - a) / g
                nrm = np.array([-t[1], t[0]])
                h = math.sqrt(max(spacing ** 2 - (g / 2) ** 2, (0.55 * spacing) ** 2))
                m0 = (a + b) / 2
                if adaptive:
                    # the row step adapts to the local width: the distance across to the opposite outline is divided
                    # into whole row steps, so rows from both sides meet evenly instead of leaving a ragged seam
                    hit = LineString([m0 + 0.4 * nrm, m0 + 80.0 * nrm]).intersection(bnd)
                    if not hit.is_empty:
                        pts_ = [hit] if hit.geom_type == 'Point' else [g_ for g_ in getattr(hit, 'geoms', [hit])
                                                                       if g_.geom_type == 'Point']
                        if pts_:
                            D = min(math.hypot(q.x - m0[0], q.y - m0[1]) for q in pts_)
                            k = int(round(D / row_step))
                            if k <= 1:
                                continue
                            h_min = math.sqrt(max(floor ** 2 - (g / 2) ** 2, 0.0)) + 0.02
                            h = min(max(D / k, h_min, 0.55 * spacing), 1.08 * spacing)
                c = m0 + h * nrm
                if not region.contains(Point(c)) or (tree is not None and tree.query(c)[0] < floor - 1e-9):
                    continue
                cands.append((c, ci, oi))
        if not cands:
            break
        rank = {ci: r for r, ci in enumerate(sorted(range(len(chains)), key=lambda q: -len(chains[q][0])))}
        cands.sort(key=lambda t: (rank[t[1]], t[2]))
        # 2. each chain's proposals form the next row. Where the row bends inward its proposals crowd: the run is
        #    re-spaced evenly along its own curve at the pitch (the row keeps its length, it loses only what it must);
        #    elsewhere the proposals stay exactly staggered. Rows meeting from two sides are resolved in step 3.
        clusters = []                                      # [point, 1, chain, order]
        for ci in sorted(set(t[1] for t in cands), key=lambda q: rank[q]):
            C, closed = chains[ci]
            npairs = len(C) if closed and len(C) > 2 else len(C) - 1
            mine = [(c, oi) for c, cj, oi in cands if cj == ci]
            runs, cur = [], [mine[0]]
            for (c, oi) in mine[1:]:
                if oi == cur[-1][1] + 1 and math.hypot(*(c - cur[-1][0])) < 2.0 * spacing:
                    cur.append((c, oi))
                else:
                    runs.append(cur)
                    cur = [(c, oi)]
            runs.append(cur)
            loop = (closed and len(runs) == 1 and len(runs[0]) == npairs and npairs > 2
                    and math.hypot(*(runs[0][0][0] - runs[0][-1][0])) < 2.0 * spacing)
            if closed and len(runs) > 1 and runs[0][0][1] == 0 and runs[-1][-1][1] == npairs - 1 and                     math.hypot(*(runs[0][0][0] - runs[-1][-1][0])) < 2.0 * spacing:
                runs[0] = runs[-1] + runs[0]               # the run wrapping round the start of a closed chain
                runs.pop()
            for run in runs:
                R = np.array([c for c, _ in run])
                if len(R) >= 2:
                    Rc = np.vstack([R, R[:1]]) if loop else R
                    seg = np.hypot(*np.diff(Rc, axis=0).T)
                    med = float(np.median(seg))
                    crowd = med < floor or med > 1.25 * spacing   # bent inward (crowded) or outward (opened)
                else:
                    crowd = False
                if crowd:
                    sl = np.r_[0, np.cumsum(seg)]
                    L = sl[-1]
                    m = int(round(L / pitch))
                    while m > 1 and L / m < floor:
                        m -= 1
                    if loop:
                        m = max(3, m)
                        tt = L * np.arange(m) / m
                    else:
                        m = max(1, m)
                        tt = np.linspace(0, L, m + 1)
                    R = np.c_[np.interp(tt, sl, Rc[:, 0]), np.interp(tt, sl, Rc[:, 1])]
                    merged += len(run) - len(R)
                for q_i, q in enumerate(R):
                    clusters.append([q, 1, ci, run[0][1] + q_i * 1e-3 + q_i])
        cent = np.array([cl[0] for cl in clusters]) if clusters else np.zeros((0, 2))
        # 3. keep what holds the floor (pushed clear when it can be), in chain order
        new_all, owner_ = [], []
        for k in np.lexsort((np.array([cl[3] for cl in clusters]), np.array([rank[cl[2]] for cl in clusters]))):
            p = settle(cent[k], tree, new_all)
            if p is not None:
                new_all.append(p)
                owner_.append(clusters[k][2])
        if not new_all:
            break
        new_chains = []
        for ci, (C, closed) in enumerate(chains):
            row = [k for k, o in enumerate(owner_) if o == ci]
            fixed_row = []
            for k_i, k in enumerate(row):                  # a stone where the row opened wider than the spacing allows
                fixed_row.append(k)
                if k_i + 1 < len(row) or (closed and len(row) > 2):
                    k2 = row[(k_i + 1) % len(row)]
                    g = math.hypot(*(new_all[k2] - new_all[k]))
                    if 1.6 * spacing < g < 2.6 * spacing:
                        m = settle((new_all[k] + new_all[k2]) / 2, tree, new_all)
                        if m is not None:
                            new_all.append(m)
                            fixed_row.append(len(new_all) - 1)
                            added_in_rows += 1
            if len(fixed_row) >= 2:
                new_chains.append((fixed_row, closed))
        placed += new_all
        chains = [(np.array([new_all[k] for k in r]), cl) for r, cl in new_chains]
        rows += 1
    X = np.array(placed[n_fixed:]) if len(placed) > n_fixed else np.zeros((0, 2))
    gap_added = 0
    if gap_fill and len(X):
        inner = poly.buffer(-0.5 * pitch, join_style=1)
        if not inner.is_empty:
            # the seam: close its gaps down to the floor, then let the inner stones settle evenly against the fixed
            # border row (soft repulsion at the spacing), keep the floor and close what opened
            Bn = np.array(border) if border else np.zeros((0, 2))
            nb = len(Bn)
            In = X[nb:]
            Fix = np.vstack([Bn, O]) if len(O) else Bn
            In, a1 = fill_gaps(In, inner, tolerance=0.6, pitch=spacing, floor=floor, others=Fix)
            walls = poly.buffer(-0.45 * pitch, join_style=1)
            for _ in range(settle_rounds):
                In = _soft_relax(In, Fix, spacing, settle_iters, walls)
                In, rm = _prune_floor(In, Fix, floor)
                In, a2 = fill_gaps(In, inner, tolerance=0.6, pitch=spacing, floor=floor, others=Fix)
                a1 += a2
                if not rm and not a2:
                    break
            gap_added = a1
            X = np.vstack([Bn, In])
    nn = cKDTree(X).query(X, k=2)[0][:, 1] if len(X) > 1 else np.zeros(0)
    return X, {'rule': 'front', 'pitch_mm': pitch, 'spacing_mm': spacing, 'border_stones': len(border),
               'rows': rows, 'merged': merged, 'added_in_rows': added_in_rows, 'gap_added': int(gap_added),
               'stones': int(len(X)),
               'step_mm': [round(float(nn.min()), 3), round(float(np.median(nn)), 3)] if len(nn) else None}


# ------------------------------------------------------------------ band fill (rows evenly across the local width)
def _spine(inside, xs, ys, cell):
    """the spine of a shape: the longest path through its medial axis (its spurs dropped), smoothed, as an x, y
    polyline (None if the skeleton is empty)"""
    import networkx as nx
    from skimage import morphology as _morph
    sk = _morph.skeletonize(inside)
    pts = np.argwhere(sk)
    if len(pts) < 2:
        return None
    idx = {tuple(p): k for k, p in enumerate(pts)}
    G = nx.Graph()
    for k, (i, j) in enumerate(pts):
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if (di or dj) and (i + di, j + dj) in idx:
                    G.add_edge(k, idx[(i + di, j + dj)], weight=math.hypot(di, dj))
    if not G.number_of_nodes():
        return None
    comp = max(nx.connected_components(G), key=len)
    H_ = G.subgraph(comp)
    a = next(iter(comp))
    da = nx.single_source_dijkstra_path_length(H_, a)
    b = max(da, key=da.get)
    db, paths = nx.single_source_dijkstra(H_, b)
    c = max(db, key=db.get)
    xy = np.array([(xs[0] + pts[k][1] * cell, ys[0] + pts[k][0] * cell) for k in paths[c]])
    if len(xy) > 7:
        sm = np.c_[gaussian_filter1d(xy[:, 0], 4, mode='nearest'), gaussian_filter1d(xy[:, 1], 4, mode='nearest')]
        sm[0], sm[-1] = xy[0], xy[-1]
        xy = sm
    return xy


def band_fill(poly, pitch=config.PITCH, row_step=3.65, along=4.2, floor=config.FLOOR, cell=0.25, iters=150,
              others=None, smooth=1.2):
    """rows that follow BOTH sides of a band, evenly across its local width, as on hand-set stone cards (a petal: rows
    parallel to the outline and to the white vein, nested round the vein's end).
    A normalised coordinate t = d_out / (d_out + d_core) runs from 0 on the outline to 1 on the core: the holes when
    the shape has any, else its medial axis. Rows are the level sets t = k / (n - 1), n = the band width / row_step + 1,
    so rows never collide where the band narrows: they draw together evenly. Stones go evenly along each row, then
    slide only along their row until they stagger against the neighbouring rows; crowders at the tips are removed
    from the shorter row and long gaps get a stone."""
    from scipy import ndimage as _ndi
    from skimage import measure as _measure, morphology as _morph
    poly = Polygon(poly) if not hasattr(poly, 'buffer') else poly
    minx, miny, maxx, maxy = poly.bounds
    pad = 2 * cell
    xs = np.arange(minx - pad, maxx + pad, cell)
    ys = np.arange(miny - pad, maxy + pad, cell)
    gx, gy = np.meshgrid(xs, ys)
    pr = prep(poly)
    inside = np.fromiter((pr.contains(Point(x, y)) for x, y in zip(gx.ravel(), gy.ravel())), bool, gx.size).reshape(gx.shape)
    if inside.sum() < 20:
        return np.zeros((0, 2)), {'rule': 'band', 'stones': 0}
    parts = _poly_parts(poly)
    has_holes = any(len(q.interiors) for q in parts)
    ext_mask = np.zeros_like(inside)                 # pixels on the exterior rings
    core_mask = np.zeros_like(inside)
    def burn(ring, M):
        xy = np.array(ring.coords)
        L = ring.length
        t = np.linspace(0, L, max(8, int(L / (cell / 2))))
        for d in t:
            p = ring.interpolate(d)
            j, i = int(round((p.x - xs[0]) / cell)), int(round((p.y - ys[0]) / cell))
            if 0 <= i < M.shape[0] and 0 <= j < M.shape[1]:
                M[i, j] = True
    for q in parts:
        burn(q.exterior, ext_mask)
        for h in q.interiors:
            burn(h, core_mask)
    spine = None
    if not has_holes:
        spine = _spine(inside, xs, ys, cell)
        if spine is not None and len(spine) >= 2:
            # the medial axis runs into the corners of the shape: trim the spine by about a half-width at each end,
            # so the rows wrap round its ends as nested loops instead of crowding into the corner
            Ls = LineString(spine)
            hw = float(np.median(_ndi.distance_transform_edt(inside)[inside])) * cell * 1.6
            cut = min(hw, 0.3 * Ls.length)
            if Ls.length > 2 * cut + cell:
                from shapely.ops import substring
                Ls = substring(Ls, cut, Ls.length - cut)
            burn(Ls, core_mask)
        else:
            core_mask = _morph.skeletonize(inside)
    d_out = _ndi.distance_transform_edt(~ext_mask) * cell
    d_core = _ndi.distance_transform_edt(~core_mask) * cell
    w = d_out + d_core
    t = np.where(inside, d_out / np.maximum(w, 1e-6), 0.0)
    W = float(np.median(w[inside & (np.abs(t - 0.5) < 0.1)])) if (inside & (np.abs(t - 0.5) < 0.1)).any() else float(np.median(w[inside]))
    if has_holes:
        n = max(2, int(round(W / row_step)) + 1)
        levels = [k / (n - 1) for k in range(n)]
    else:
        # W is the half-width here: rows from the outline at 0, h, 2h ... ; a row along the spine only when the
        # rows from the two sides would leave more than 1.5 h between them
        # the innermost rows of the two sides sit one step apart across the spine: W = (m + 0.5) h'; a single spine
        # row instead when that fits better (W = m h')
        best = None
        for m in range(0, 12):
            for spine_row in (False, True):
                hh = W / m if spine_row and m else W / (m + 0.5)
                if spine_row and not m:
                    continue
                if hh < pitch * math.sqrt(3) / 2 - 1e-6:
                    continue
                err = abs(hh - row_step)
                if best is None or err < best[0]:
                    best = (err, m, spine_row, hh)
        _, m, spine_row, hh = best if best else (0, 0, False, W)
        levels = [k * hh / W for k in range(m + 1)]
        if spine_row:
            levels[-1] = 0.97
    curves = []
    for li, lv in enumerate(levels):
        if li == 0:
            for q in parts:
                curves.append((li, smooth_ring(np.array(q.exterior.coords)[:-1], sigma=smooth), True))
            continue
        if has_holes and li == len(levels) - 1:
            for q in parts:
                for h in q.interiors:
                    curves.append((li, smooth_ring(np.array(h.coords)[:-1], sigma=smooth), True))
            continue
        tt = np.where(inside, t, -1.0)
        for c in _measure.find_contours(tt, lv):
            if len(c) < 6:
                continue
            xy = np.c_[xs[0] + c[:, 1] * cell, ys[0] + c[:, 0] * cell]
            closed = np.hypot(*(xy[0] - xy[-1])) < 2 * cell
            L = float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))
            if L < 1.0:
                continue
            if closed:
                xy = smooth_ring(xy[:-1], sigma=smooth)
            curves.append((li, xy, closed))
    # stones on rows, then along-row relaxation (open rows keep their ends)
    tabs = []
    for li, xy, closed in curves:
        Q = np.vstack([xy, xy[:1]]) if closed else xy
        tabs.append((li, Q, _arclen(Q), closed))
    S_c, S_s = [], []
    for ci, (li, Q, sl, closed) in enumerate(tabs):
        L = sl[-1]
        a = pitch if li == 0 or (has_holes and li == len(levels) - 1) else along
        if L < 0.6 * a:
            S_c.append(ci); S_s.append(L / 2)
            continue
        n_ = max(1, int(round(L / a))) if closed else max(1, int(round(L / a)))
        for j in range(n_ if closed else n_ + 1):
            S_c.append(ci)
            S_s.append(((j + 0.5 * (li % 2)) * L / n_) if closed else j * L / n_)
    S_c, S_s = np.array(S_c, int), np.array(S_s, float)
    O = np.asarray(others, float).reshape(-1, 2) if others is not None and len(others) else np.zeros((0, 2))
    fixed_row = lambda ci: tabs[ci][0] == 0 or (has_holes and tabs[ci][0] == len(levels) - 1)

    def pos_all():
        out = np.zeros((len(S_s), 2))
        for ci in np.unique(S_c):
            li, Q, sl, closed = tabs[ci]
            m = S_c == ci
            ss = S_s[m] % sl[-1] if closed else np.clip(S_s[m], 0, sl[-1])
            out[m] = np.c_[np.interp(ss, sl, Q[:, 0]), np.interp(ss, sl, Q[:, 1])]
        return out

    def relax(n_it):
        nonlocal S_s
        r0 = floor + 0.08                        # neighbouring rows only push where they would come under the floor
        for _ in range(n_it):
            X = pos_all()
            X2 = pos_all_shift(0.3)
            Tn = X2 - X
            Tn /= np.maximum(np.linalg.norm(Tn, axis=1), 1e-9)[:, None]
            A = np.vstack([X, O]) if len(O) else X
            pairs = cKDTree(A).query_pairs(r0 * 1.1, output_type='ndarray')
            F = np.zeros(len(X))
            for i, j in pairs:
                v = A[i] - A[j]
                d = math.hypot(*v)
                if d < 1e-9:
                    continue
                same = i < len(X) and j < len(X) and S_c[i] == S_c[j]
                want = (pitch if fixed_row(S_c[i]) else along) if same else r0
                if d >= want:
                    continue
                f = (want - d) / d * v
                if i < len(X):
                    F[i] += f @ Tn[i]
                if j < len(X):
                    F[j] -= f @ Tn[j]
            S_s = S_s + 0.35 * np.clip(F, -0.8, 0.8)
            for ci in np.unique(S_c):                # open rows: ends stay at the ends
                if not tabs[ci][3]:
                    m = np.flatnonzero(S_c == ci)
                    if len(m) >= 2:
                        o = m[np.argsort(S_s[m])]
                        S_s[o[0]] = 0.0
                        S_s[o[-1]] = tabs[ci][2][-1]
            if np.abs(F).max() < 0.02:
                break

    def pos_all_shift(eps):
        nonlocal S_s
        S_s += eps
        X = pos_all()
        S_s -= eps
        return X

    relax(iters)
    removed = inserted = 0
    for _ in range(4):
        X = pos_all()
        A = np.vstack([X, O]) if len(O) else X
        d, j = cKDTree(A).query(X, k=2)
        drop = set()
        for i in np.flatnonzero(d[:, 1] < floor - 1e-9)[np.argsort(d[d[:, 1] < floor - 1e-9, 1])]:
            o = j[i, 1]
            if i in drop or (o < len(X) and o in drop):
                continue
            if o >= len(X):
                drop.add(i)
                continue
            fi, fo = fixed_row(S_c[i]), fixed_row(S_c[o])
            if fi != fo:
                drop.add(o if fi else i)
            else:
                drop.add(i if tabs[S_c[i]][2][-1] < tabs[S_c[o]][2][-1] else o)
        keep = np.array([i not in drop for i in range(len(X))])
        removed += int((~keep).sum())
        S_c, S_s = S_c[keep], S_s[keep]
        add_c, add_s = [], []
        for ci in np.unique(S_c):
            li, Q, sl, closed = tabs[ci]
            L = sl[-1]
            ss = np.sort(S_s[S_c == ci] % L if closed else S_s[S_c == ci])
            gaps = np.diff(np.r_[ss, ss[0] + L]) if closed else np.diff(ss)
            a = pitch if fixed_row(ci) else along
            for g0, gl in zip(ss, gaps):
                if gl > 1.7 * a:
                    k_ = int(round(gl / a)) - 1
                    for tq in range(1, k_ + 1):
                        add_c.append(ci); add_s.append(g0 + gl * tq / (k_ + 1))
        if add_c:
            inserted += len(add_c)
            S_c = np.r_[S_c, add_c].astype(int)
            S_s = np.r_[S_s, add_s]
        if not drop and not add_c:
            break
        relax(iters // 3)
    X = pos_all()
    if len(O) and len(X):
        X = X[cKDTree(O).query(X)[0] >= floor - 1e-9]
    X = _dedupe(X, floor) if len(X) else X
    nn = cKDTree(X).query(X, k=2)[0][:, 1] if len(X) > 1 else np.zeros(0)
    return X, {'rule': 'band', 'core': 'holes' if has_holes else 'medial axis', 'band_width_mm': round(W, 2),
               'rows': len(levels), 'row_step_mm': row_step, 'along_mm': along, 'removed_at_tips': removed,
               'inserted_in_gaps': inserted, 'stones': int(len(X)),
               'step_mm': [round(float(nn.min()), 3), round(float(np.median(nn)), 3)] if len(nn) else None}


# ------------------------------------------------------------------ flat grid
def flat_fill(poly, angle_deg=0.0, pitch=config.PITCH, row_step=None, offset=0.5, clip='inside', margin=0.0,
              tolerance=0.0, floor=config.GATE_FLOOR, phases=6):
    """a grid of rows inside ``poly``; the row phase is searched for the most stones. Hexagonal when row_step is
    pitch*sqrt(3)/2 and offset 0.5 (the default)."""
    if clip not in ('inside', 'centre'):
        raise ValueError("clip is 'inside' (whole hole inside) or 'centre'")
    poly = Polygon(poly) if not hasattr(poly, 'buffer') else poly
    row_step = pitch * math.sqrt(3) / 2 if row_step is None else row_step
    inner = poly.buffer(-(margin + (config.RADIUS if clip == 'inside' else 0.0)), join_style=2)
    if inner.is_empty:
        return np.zeros((0, 2)), {'rule': 'flat', 'stones': 0}
    pin = prep(inner)
    a = math.radians(angle_deg)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.array(poly.centroid.coords[0])
    R = math.hypot(*(np.array(poly.bounds[2:]) - poly.bounds[:2]))
    nu, nv = int(R / pitch) + 2, int(R / row_step) + 2
    ii, jj = np.meshgrid(np.arange(-nu, nu + 1), np.arange(-nv, nv + 1))
    ii, jj = ii.ravel(), jj.ravel()
    best = np.zeros((0, 2))
    for pu in range(phases):
        for pv in range(phases):
            base = c + (pu / phases) * pitch * u + (pv / phases) * row_step * v
            G = base + ((ii + (jj * offset) % 1.0) * pitch)[:, None] * u + (jj * row_step)[:, None] * v
            m = np.fromiter((pin.contains(Point(p)) for p in G), bool, len(G))
            if m.sum() > len(best):
                best = G[m]
    X = best
    added = 0
    if tolerance > 0 and len(X):
        X, added = fill_gaps(X, inner, tolerance=tolerance, pitch=pitch, floor=floor)
    return X, {'rule': 'flat', 'angle_deg': angle_deg, 'pitch_mm': pitch, 'row_step_mm': round(row_step, 3),
               'offset': offset, 'clip': clip, 'margin_mm': margin, 'tolerance': tolerance, 'tolerance_added': added,
               'stones': int(len(X))}


# ------------------------------------------------------------------ uniform (radial) fill
def _relax(X, fixed, region, pitch, iters, step=0.35):
    """repulsion-only relaxation: free stones push apart toward ``pitch`` from each other and from fixed stones, and
    stay inside ``region``"""
    if not len(X):
        return X
    pr = prep(region)
    for _ in range(iters):
        A = np.vstack([X, fixed]) if len(fixed) else X
        T = cKDTree(A)
        F = np.zeros_like(X)
        for i, p in enumerate(X):
            for j in T.query_ball_point(p, pitch * 1.02):
                if j == i:
                    continue
                v = p - A[j]
                d = math.hypot(*v)
                if 1e-9 < d < pitch:
                    F[i] += v / d * (pitch - d)
        Xn = X + step * F
        for i, q in enumerate(Xn):                     # keep inside: fall back toward the old position
            if not pr.contains(Point(q)):
                Xn[i] = X[i]
        X = Xn
    return X


def uniform_fill(poly, pitch=config.PITCH, layout='radial', border=True, margin=0.0, iters=30, rounds=3,
                 smooth=2.0, floor=config.FLOOR, angles=12):
    """stones covering an area evenly. layout 'hexagon': a hexagonal grid (orientation and phase searched), independent
    of the shape. layout 'radial': the grid is relaxed until neighbours sit near ``pitch`` and it follows the shape
    (smart fit); gaps the relaxation opens are filled and relaxed again. border=True adds an outline row (auto-border)
    on the outline and on every hole, and the body starts one row inside it."""
    if layout not in ('radial', 'hexagon'):
        raise ValueError("layout is 'radial' or 'hexagon'")
    poly = Polygon(poly) if not hasattr(poly, 'buffer') else poly
    edge = poly.buffer(-margin, join_style=1) if margin else poly
    B = np.zeros((0, 2))
    if border:
        rows = []
        for p in _poly_parts(edge):
            for ring in [p.exterior] + list(p.interiors):
                xy = np.array(ring.coords)[:-1]
                if len(xy) < 3 or ring.length < 2.5 * pitch:
                    continue
                X, _ = path_stones(smooth_ring(xy, sigma=smooth if ring.length > 30 else smooth / 2), mode='path_corners',
                                   closed=True, pitch=pitch, corner_deg=60.0, floor=floor)
                rows.append(X)
        B = _dedupe(np.vstack(rows), floor) if rows else B
        body = edge.buffer(-pitch * 0.95, join_style=1)
    else:
        body = edge
    best = np.zeros((0, 2))
    if not body.is_empty and body.area > 1.0:
        for k in range(angles):                        # hexagonal grid: orientation over 60 degrees
            G, _ = flat_fill(body, angle_deg=60.0 * k / angles, pitch=pitch, clip='centre', phases=4)
            if len(B) and len(G):
                G = G[cKDTree(B).query(G)[0] >= floor]
            if len(G) > len(best):
                best = G
    X = best
    added = 0
    if layout == 'radial' and len(X):
        for _ in range(rounds):
            X = _relax(X, B, body, pitch, iters)
            X2, a = fill_gaps(X, body, tolerance=0.0, pitch=pitch, floor=floor, others=B)
            added += a
            X = X2
            if not a:
                break
        X = _relax(X, B, body, pitch, iters // 2)
    allX = np.vstack([B, X]) if len(B) else X
    n0 = len(allX)
    allX = _dedupe(allX, floor)
    nn = cKDTree(allX).query(allX, k=2)[0][:, 1] if len(allX) > 1 else np.zeros(0)
    return allX, {'rule': 'uniform', 'layout': layout, 'border': bool(border), 'pitch_mm': pitch, 'margin_mm': margin,
                  'border_stones': int(len(B)), 'body_stones': int(len(allX) - len(B)), 'gap_added': int(added),
                  'dropped_below_floor': int(n0 - len(allX)), 'stones': int(len(allX)),
                  'step_mm': [round(float(nn.min()), 3), round(float(np.median(nn)), 3)] if len(nn) else None}


# ------------------------------------------------------------------ position tolerance
def fill_gaps(stones, region, tolerance=0.5, pitch=config.PITCH, floor=config.GATE_FLOOR, others=None, cell=0.25):
    """add stones inside ``region`` (shapely geometry for the allowed centres) where the strict spacing leaves a gap.
    A new stone needs ``need = pitch - tolerance * (pitch - floor)`` to every stone (and to ``others``): tolerance 0
    keeps the full pitch, 1 goes down to the floor. The emptiest spots are filled first. Returns (stones, added)."""
    X = np.asarray(stones, float).reshape(-1, 2)
    need = pitch - float(np.clip(tolerance, 0, 1)) * (pitch - floor)
    O = np.asarray(others, float).reshape(-1, 2) if others is not None and len(others) else np.zeros((0, 2))
    minx, miny, maxx, maxy = region.bounds
    gx, gy = np.meshgrid(np.arange(minx, maxx + cell, cell), np.arange(miny, maxy + cell, cell))
    G = np.c_[gx.ravel(), gy.ravel()]
    pr = prep(region)
    G = G[np.fromiter((pr.contains(Point(p)) for p in G), bool, len(G))]
    if not len(G):
        return X, 0
    added = []
    allp = np.vstack([X, O]) if len(O) else X
    while True:
        A = np.vstack([allp] + ([np.array(added)] if added else [])) if len(allp) or added else np.zeros((0, 2))
        if not len(A):
            break
        d = cKDTree(A).query(G)[0]
        k = int(np.argmax(d))
        if d[k] < need:
            break
        added.append(G[k])
    if added:
        X = np.vstack([X, np.array(added)])
    return X, len(added)


# ------------------------------------------------------------------ record
CONSTRUCTION_OF = {'path': 'chain', 'rings': 'contour_rows', 'flat': 'lattice', 'uniform': 'contour_rows'}


def record_args(spec):
    """kwargs for physinspect build_record.Record.part from a fill spec: the construction and the spacing range"""
    out = {'construction': CONSTRUCTION_OF.get(spec.get('rule'), 'single')}
    if spec.get('step_mm'):
        out['spacing'] = tuple(spec['step_mm'])
    return out
