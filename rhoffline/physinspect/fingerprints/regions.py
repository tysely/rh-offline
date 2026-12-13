"""Shared region finding for F1-F4 (SPEC_F1_F4.md sections 0.1, 0.4, F1-F4 'Regions')."""
import fnmatch
import re

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import consts as K
from consts import PITCH, LINK


# outer ring must cover 300 degrees; a 1 + 6 floret covers exactly 300 up to rounding, so allow 1 degree of slack
COVER_MIN = 299.0


class Ctx:
    """one board (+ optional source on the board frame) and its hints"""

    def __init__(self, P, parts, SB=None, hints=None, name=''):
        self.P = np.asarray(P, float)
        self.parts = np.asarray(parts)
        self.has_parts = bool(len(self.parts)) and len(set(self.parts.tolist())) > 1
        self.SB = None if SB is None else np.asarray(SB, float)
        self.hints = hints or {}
        self.name = name
        self.tb = cKDTree(self.P)
        self.ts = cKDTree(self.SB) if self.SB is not None else None
        self.ps = float(np.median(self.ts.query(self.SB, 2)[0][:, 1])) if self.ts is not None else None
        self.bnn = float(np.median(self.tb.query(self.P, 2)[0][:, 1])) if len(self.P) > 1 else PITCH
        self._axis = False

    def part_idx(self, name):
        return np.where(self.parts == name)[0]

    def part_names(self):
        seen = []
        for n in self.parts.tolist():
            if n not in seen:
                seen.append(n)
        return seen


def frame_check(ctx, limit=1.5):
    """spec 0.7: board stones overlap source structures: median nearest-source distance under `limit` mm"""
    if ctx.ts is None:
        return None
    d = ctx.ts.query(ctx.P)[0]
    return float(np.median(d)), bool(np.median(d) < limit)


def components(Q, link):
    if len(Q) == 0:
        return 0, np.zeros(0, int)
    t = cKDTree(Q)
    g = t.sparse_distance_matrix(t, link)
    return connected_components(g, directed=False)


def split_rings(r, split):
    """indices (into r) grouped into rings: sorted radii closer than `split` belong to one ring.
    Each stone belongs to its own ring only. Rings come ordered by radius."""
    r = np.asarray(r, float)
    if len(r) == 0:
        return []
    order = np.argsort(r)
    cuts = np.where(np.diff(r[order]) > split)[0] + 1
    return [g for g in np.split(order, cuts)]


def max_angle_gap(theta):
    """largest gap (radians) between consecutive angles on the circle"""
    if len(theta) == 0:
        return 2 * np.pi
    t = np.sort(np.mod(theta, 2 * np.pi))
    g = np.diff(np.r_[t, t[0] + 2 * np.pi])
    return float(g.max())


def radial_info(Q, c, pitch, rc=0.5):
    """rings of a stone set about c: (rings as index arrays into Q excluding the centre stone (r < rc),
    has_centre, radii). Rings are split at FP_RING_SPLIT x pitch."""
    d = Q - c
    r = np.hypot(d[:, 0], d[:, 1])
    nc = np.where(r >= rc)[0]
    groups = split_rings(r[nc], K.FP_RING_SPLIT * pitch)
    return [nc[g] for g in groups], bool((r < rc).any()), r


# ---------------------------------------------------------------- hints
def load_hints(path):
    return K.read_json(path, {}) if path else {}


def match_any(name, pats):
    return any(fnmatch.fnmatchcase(name, p) for p in pats)


# ---------------------------------------------------------------- mirror axis
def mirror_axis(ctx):
    """(point on axis, unit normal) of the board's mirror axis from X / Xm parts of equal size, or None"""
    if ctx._axis is not False:
        return ctx._axis
    names = set(ctx.part_names()); pairs = []
    for n in names:
        if n.endswith('m') and n[:-1] in names:
            a, b = ctx.part_idx(n[:-1]), ctx.part_idx(n)
            if len(a) >= 20 and len(a) == len(b):
                pairs.append((ctx.P[a].mean(0), ctx.P[b].mean(0)))
    ctx._axis = None
    nv = []
    for ca, cb in pairs:
        v = cb - ca; l = float(np.hypot(*v))
        if l >= 1.0:
            nv.append(v / l)
    if nv:
        ref = nv[0]
        nv = np.array([v if v @ ref >= 0 else -v for v in nv]); n = np.median(nv, 0); n /= np.hypot(*n)
        off = [n @ (ca + cb) / 2 for ca, cb in pairs if np.hypot(*(cb - ca)) >= 1.0]
        ctx._axis = (n * float(np.median(off)), n)
    return ctx._axis


def axis_dist(ctx, c):
    ax = mirror_axis(ctx)
    if ax is None:
        return None
    p0, n = ax
    return float(abs((np.asarray(c) - p0) @ n))


# ---------------------------------------------------------------- F1/F4 units
def unit_descriptor(Q, pitch):
    """centre (centroid), outer radius, ring count and outer-ring coverage of a stone set Q, or None when not unit-like"""
    c = Q.mean(0)
    rings, has_c, r = radial_info(Q, c, pitch)
    peaks = len(rings) + (1 if has_c else 0)
    if peaks < 2 or not rings:
        return None
    rmax = float(r.max())
    # a ring unit: every ring (radial group) has at least 6 stones and runs all round; this keeps blobs cut out of a
    # fill, petals and other part fragments from counting as units
    cover = 360.0
    for g in rings:
        if len(g) < 6:
            cover = 0.0; break
        dd = Q[g] - c
        cover = min(cover, 360.0 - np.degrees(max_angle_gap(np.arctan2(dd[:, 1], dd[:, 0]))))
    return {'centre': c, 'rmax': rmax, 'peaks': peaks, 'cover_deg': cover, 'n': len(Q)}


def _dominant_part(ctx, idx):
    names, cnt = np.unique(ctx.parts[idx], return_counts=True)
    part = str(names[np.argmax(cnt)])
    return part, idx[ctx.parts[idx] == part]


def find_units(ctx):
    """F1/F4 units: list of dicts {idx, centre, rmax, label, part, route, auto}.
    hints (units) replace everything; otherwise source components, then board parts."""
    units = []
    hu = ctx.hints.get('units')
    if hu:
        for u in hu:
            c = np.array(u['centre_mm'], float); R = float(u['r_mm'])
            idx = np.where(np.hypot(*(ctx.P - c).T) <= K.FP_UNIT_PAD * R)[0]
            part = ''
            if len(idx):
                part, idx = _dominant_part(ctx, idx)
            units.append({'idx': idx, 'centre': c, 'rmax': R, 'label': u.get('label', 'UNIT'),
                          'part': part, 'route': 'hint', 'auto': False})
        return units
    if ctx.ts is not None:
        n, lab = components(ctx.SB, K.FP_LINK_SRC * ctx.ps)
        cnt = np.bincount(lab)
        for k in np.where((cnt >= K.FP_MIN_STONES) & (cnt <= 200))[0]:
            Q = ctx.SB[lab == k]
            d = unit_descriptor(Q, ctx.ps)
            if d is None or d['cover_deg'] < COVER_MIN or not (1.5 * ctx.ps <= d['rmax'] <= 8 * ctx.ps):
                continue
            c = d['centre']; R = d['rmax']
            idx = np.where(np.hypot(*(ctx.P - c).T) <= K.FP_UNIT_PAD * R)[0]
            if len(idx) < K.FP_MIN_STONES:
                continue
            part, idx = _dominant_part(ctx, idx)
            units.append({'idx': idx, 'centre': c, 'rmax': R, 'label': '%s#S%d' % (part, len(units) + 1),
                          'part': part, 'route': 'source', 'auto': True, 'src_centre': c, 'src_rmax': R})
    if ctx.has_parts:
        units += _board_units(ctx, units)
    return units


def _board_units(ctx, existing):
    names = ctx.part_names(); nameset = set(names); out = []
    link = K.FP_LINK_SRC * ctx.bnn
    groups = []
    for n in names:
        if n.endswith('m') and n[:-1] in nameset:
            continue                      # handled with its base part
        mir = n + 'm'
        groups.append((n, [n, mir] if mir in nameset else [n]))
    for base, plist in groups:
        cand = []
        solo = [(p, ctx.part_idx(p)) for p in plist]
        if len(plist) == 2:
            idx = np.concatenate([i for _, i in solo])
            if len(idx) <= 80:
                nc, lab = components(ctx.P[idx], link)
                if nc == 1:
                    ad = axis_dist(ctx, ctx.P[idx].mean(0))
                    if ad is not None and ad <= PITCH:
                        cand.append((base + '+' + base + 'm', idx))
        if not cand:
            for p, idx in solo:
                if len(idx) < K.FP_MIN_STONES:
                    continue
                nc, lab = components(ctx.P[idx], link)
                cnt = np.bincount(lab)
                for k in range(nc):
                    if K.FP_MIN_STONES <= cnt[k] <= 80:
                        cand.append((p if nc == 1 else '%s.%d' % (p, k + 1), idx[lab == k]))
        for label, idx in cand:
            d = unit_descriptor(ctx.P[idx], PITCH)
            if d is None or d['cover_deg'] < COVER_MIN:
                continue
            if any(np.hypot(*(d['centre'] - e['centre'])) < PITCH for e in existing):
                continue
            out.append({'idx': idx, 'centre': d['centre'], 'rmax': d['rmax'], 'label': label,
                        'part': label, 'route': 'board', 'auto': True})
    return out


# ---------------------------------------------------------------- F2 joins
_num = re.compile(r'^(.*?)(-?\d+)$')


def _repeat_pair(a, b, names):
    """b is the mirror of a ('X'/'Xm'), or same letters with different numbers ('U1'/'U2')"""
    if b == a + 'm' and a in names:
        return 'mirror'
    ma, mb = _num.match(a), _num.match(b)
    if ma and mb and ma.group(1) == mb.group(1) and ma.group(1) != '' and ma.group(2) != mb.group(2):
        return 'repeat'
    return None


def _tls_line(M):
    c = M.mean(0)
    u, s, vt = np.linalg.svd(M - c)
    return c, vt[0]


def find_joins(ctx, mirror_line='pairs'):
    """F2 joins: list of {label, a, b, kind, point, tangent, tmin, tmax, auto, na}. na = reason when not applicable.
    mirror_line: 'pairs' (spec: total-least-squares line through the midpoints of the close pairs) or 'axis' (variant,
    not the spec: for mirror pairs the line is the board's mirror axis when one is found)"""
    joins = []
    hj = ctx.hints.get('joins')
    names = ctx.part_names(); nameset = set(names)
    if hj:
        for j in hj:
            if 'line_mm' in j:
                p, q = np.array(j['line_mm'][0], float), np.array(j['line_mm'][1], float)
                t = q - p; L = float(np.hypot(*t)); t = t / L
                joins.append({'label': j.get('label', 'JOIN'), 'a': '', 'b': '', 'kind': 'hint', 'point': p, 'tangent': t,
                              'tmin': 0.0, 'tmax': L, 'auto': False, 'na': None})
            else:
                joins += _pair_join(ctx, j['a'], j['b'], 'hint', False, 'pairs', min_pairs=3)
        return joins
    if not ctx.has_parts:
        return [{'label': 'BOARD', 'a': '', 'b': '', 'kind': 'none', 'point': None, 'tangent': None, 'tmin': 0, 'tmax': 0,
                 'auto': True, 'na': 'no part names: give joins in hints'}]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for x, y in ((a, b), (b, a)):
                kind = _repeat_pair(x, y, nameset)
                if kind:
                    joins += _pair_join(ctx, x, y, kind, True, mirror_line)
                    break
    return joins


def _pair_join(ctx, a, b, kind, auto, mirror_line='pairs', min_pairs=5):
    ia, ib = ctx.part_idx(a), ctx.part_idx(b)
    if len(ia) == 0 or len(ib) == 0:
        return []
    ta, tb = cKDTree(ctx.P[ia]), cKDTree(ctx.P[ib])
    pairs = ta.query_ball_tree(tb, LINK)
    mids = [(ctx.P[ia[i]] + ctx.P[ib[j]]) / 2 for i, js in enumerate(pairs) for j in js]
    if len(mids) < min_pairs:
        return []
    M = np.array(mids)
    c, t = _tls_line(M)
    if kind == 'mirror' and mirror_line == 'axis':
        ax = mirror_axis(ctx)
        if ax is not None:
            p0, nrm = ax
            t = np.array([-nrm[1], nrm[0]]); c = p0 + t * ((M.mean(0) - p0) @ t)
    ts = (M - c) @ t
    rec = {'label': '%s|%s' % (a, b), 'a': a, 'b': b, 'kind': kind, 'point': c, 'tangent': t,
           'tmin': float(ts.min()), 'tmax': float(ts.max()), 'auto': auto, 'na': None, 'npairs': len(mids)}
    if rec['tmax'] - rec['tmin'] < 2 * PITCH:
        rec['na'] = 'corner contact shorter than 2 x PITCH (%.1f mm), not a seam' % (rec['tmax'] - rec['tmin'])
    return [rec]


# ---------------------------------------------------------------- F3 fills
def interior_share(ctx, idx):
    """share of the stones idx having at least FP_FILL_MIN_NB neighbours (any board stone) within LINK"""
    if getattr(ctx, '_nb', None) is None:
        ctx._nb = np.array([len(x) - 1 for x in ctx.tb.query_ball_point(ctx.P, LINK)])
    return float((ctx._nb[idx] >= K.FP_FILL_MIN_NB).mean())


def find_fills(ctx):
    """F3 regions: list of {label, idx, auto}"""
    out = []
    hf = ctx.hints.get('fills')
    if hf and ctx.has_parts:
        for n in ctx.part_names():
            if match_any(n, hf):
                out.append({'label': n, 'idx': ctx.part_idx(n), 'auto': False})
        return out
    if ctx.has_parts:
        for n in ctx.part_names():
            idx = ctx.part_idx(n)
            if len(idx) >= K.FP_MIN_STONES and interior_share(ctx, idx) >= K.FP_FILL_INTERIOR:
                out.append({'label': n, 'idx': idx, 'auto': True})
        return out
    nb = np.array([len(x) - 1 for x in ctx.tb.query_ball_point(ctx.P, LINK)])
    inter = np.where(nb >= K.FP_FILL_MIN_NB)[0]
    nc, lab = components(ctx.P[inter], LINK)
    for k in range(nc):
        idx = inter[lab == k]
        if len(idx) >= K.FP_MIN_STONES:
            out.append({'label': 'FILL#%d' % (len(out) + 1), 'idx': idx, 'auto': True})
    return out
