"""Rebuild a read card at SS10 on a fixed board (3.1 mm holes, >= 4.1 mm centres: 1.0 mm bridge).

Layout strategy, in order:

  layout   the whole design scaled into the usable board (0 or 90 degrees, both tried; the larger scale wins)
  order    one-copy pieces first (frames, lines, bands: the skeleton), then repeat classes by size; small accents last
  master   each class is rebuilt ONCE at its unit scale u (mm per source px) and stamped at every proved pose:
             outline loop    the master's outer course scaled by u, corners pinned, equal chords >= 4.1005 mm
             offset loop     the parent loop's polygon offset inward by 4.1005 mm per source step (mitre corners)
             scaled loop     its own course scaled by u (lines far from the loop around them)
             chain           its own course scaled by u, stoned from its free end; gives way at its attached end
             point           kept when it clears 4.1 mm
           a master with a mirror symmetry is symmetrised first, and its loops start on its axis
  fit      the largest u (1.15 to 0.55 of the layout) at which every copy clears everything placed, each copy allowed a
           small move (<= 1.5 mm; axis copies only along the axis); if none, the innermost course is dropped and the
           search repeats; copies that still fail fall back to the outline alone, then are dropped. Every change is named.
  mirror   with a design axis, left and axis copies are built and the right copies are their exact mirror images
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon

HOLE, R = 3.1, 1.55
PITCH = 4.1
FLOOR = 4.1005
BOARDS = {'big': (575.0, 375.0), 'small': (375.0, 275.0)}


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def min_cross(a, b):
    if not len(a) or not len(b):
        return np.inf
    return float(cKDTree(b).query(a)[0].min())


def internal_ok(pts, floor=FLOOR):
    if len(pts) < 2:
        return True
    return float(cKDTree(pts).query(pts, k=2)[0][:, 1].min()) >= floor - 1e-9


# --------------------------------------------------------------------------------------------- course geometry
def corners_of(pts, closed, thresh=60.0):
    """indices of sharp turns (local maxima of the turning angle over +-3 stations, >= thresh degrees)"""
    n = len(pts)
    if n < 7:
        return []
    ang = np.zeros(n)
    for i in range(n):
        if not closed and (i < 3 or i > n - 4):
            continue
        a, b, c = pts[(i - 3) % n], pts[i], pts[(i + 3) % n]
        v1, v2 = b - a, c - b
        cosv = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
        ang[i] = np.degrees(np.arccos(np.clip(cosv, -1, 1)))
    out = []
    for i in range(n):
        if ang[i] >= thresh and ang[i] >= ang[(i - 1) % n] and ang[i] >= ang[(i + 1) % n] and \
                (not out or (i - out[-1]) > 2):
            out.append(i)
    if closed and len(out) > 1 and (out[0] + n - out[-1]) <= 2:
        out.pop()
    return out


def smooth_closed(poly, harmonics=6, samples=240):
    """low-pass a closed course with no corners: keep the first Fourier harmonics of its outline (complex form)"""
    pts = np.asarray(poly, float)
    if len(pts) < 8:
        return pts
    ring = np.r_[pts, pts[:1]]
    d = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    s = np.r_[0, np.cumsum(d)]
    t = np.linspace(0, s[-1], samples, endpoint=False)
    z = np.interp(t, s, ring[:, 0]) + 1j * np.interp(t, s, ring[:, 1])
    Z = np.fft.fft(z)
    k = np.fft.fftfreq(samples, 1.0 / samples)
    Z[np.abs(k) > harmonics] = 0
    zs = np.fft.ifft(Z)
    return np.c_[zs.real, zs.imag]


def _divide(seg, step=FLOOR, include_end=False):
    """equal chords along a polyline, ends pinned; returns stations (end excluded unless include_end)"""
    seg = np.asarray(seg)
    d = np.linalg.norm(np.diff(seg, axis=0), axis=1)
    s = np.r_[0, np.cumsum(d)]
    L = s[-1]
    n = max(1, int(np.floor(L / step + 1e-9)))
    while n >= 1:
        t = np.linspace(0, L, n + 1)
        st = np.c_[np.interp(t, s, seg[:, 0]), np.interp(t, s, seg[:, 1])]
        if n == 1 or np.linalg.norm(np.diff(st, axis=0), axis=1).min() >= step - 1e-9:
            return st if include_end else st[:-1]
        n -= 1
    return seg[:1]


def _divide_parity(seg, odd):
    """equal chords with the interval count forced odd (straddle the midpoint) or even (a stone on it)"""
    seg = np.asarray(seg)
    d = np.linalg.norm(np.diff(seg, axis=0), axis=1)
    s = np.r_[0, np.cumsum(d)]
    L = s[-1]
    n = max(1, int(np.floor(L / FLOOR + 1e-9)))
    while n >= 1:
        if (n % 2 == 1) == odd:
            t = np.linspace(0, L, n + 1)
            st = np.c_[np.interp(t, s, seg[:, 0]), np.interp(t, s, seg[:, 1])]
            if n == 1 or np.linalg.norm(np.diff(st, axis=0), axis=1).min() >= FLOOR - 1e-9:
                return st[:-1]
        n -= 1
    return seg[:1]


def _symmetric_segment(seg, axis_x):
    """True when a polyline segment crosses x = axis_x and its ends mirror each other"""
    a, b = seg[0], seg[-1]
    return (min(a[0], b[0]) < axis_x < max(a[0], b[0]) and abs((a[0] + b[0]) / 2 - axis_x) < 0.3 and abs(a[1] - b[1]) < 0.3)


def stations_closed(poly, start_pt, corner_idx, straddle=None, axis_x=0.0):
    """stations on a closed polygon: corners pinned, equal chords per segment, starting at start_pt.
    straddle (True/False/None): for a segment symmetric about x = axis_x, force no stone / a stone on the axis."""
    pts = np.asarray(poly)
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    n = len(pts)
    if not corner_idx:
        k = int(np.argmin(np.linalg.norm(pts - start_pt, axis=1)))
        ring = np.r_[pts[k:], pts[:k], pts[k:k + 1]]
        L = np.linalg.norm(np.diff(ring, axis=0), axis=1).sum()
        m = int(np.floor(L / FLOOR + 1e-9))
        while m >= 3:
            st = _divide_n(ring, m)
            if internal_ok(st):
                return st
            m -= 1
        return np.zeros((0, 2))
    cs = sorted(corner_idx)
    out = []
    for a, b in zip(cs, cs[1:] + [cs[0] + n]):
        seg = np.array([pts[i % n] for i in range(a, b + 1)])
        if straddle is not None and _symmetric_segment(seg, axis_x):
            out.append(_divide_parity(seg, odd=straddle))
        else:
            out.append(_divide(seg))
    return np.vstack(out)


def _divide_n(ring, m):
    d = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    s = np.r_[0, np.cumsum(d)]
    t = np.arange(m) * s[-1] / m
    return np.c_[np.interp(t, s, ring[:, 0]), np.interp(t, s, ring[:, 1])]


def stations_open(line, corner_idx, straddle=None, axis_x=0.0):
    pts = np.asarray(line)
    if len(pts) == 1:
        return pts.copy()
    cs = [0] + [c for c in corner_idx if 0 < c < len(pts) - 1] + [len(pts) - 1]
    out = []
    for a, b in zip(cs, cs[1:]):
        seg = pts[a:b + 1]
        if straddle is not None and _symmetric_segment(seg, axis_x):
            out.append(_divide_parity(seg, odd=straddle))
        else:
            out.append(_divide(seg))
    out.append(pts[-1:])
    return np.vstack(out)


# --------------------------------------------------------------------------------------------- master symmetry
def master_mirror(M, pitch):
    """mirror axis (angle) of a master about its centroid, or None"""
    tree = cKDTree(M)
    best = None
    for phi in np.radians(np.arange(0, 180, 0.5)):
        u = np.array([np.cos(phi), np.sin(phi)])
        m = 2 * np.outer(M @ u, u) - M
        d = tree.query(m)[0]
        e = float(np.max(d))
        if best is None or e < best[0]:
            best = (e, phi)
    if best[0] < 0.45 * pitch:
        return best[1]
    return None


def symmetrise(M, phi):
    u = np.array([np.cos(phi), np.sin(phi)])
    m = 2 * np.outer(M @ u, u) - M
    j = cKDTree(M).query(m)[1]
    return (M + (2 * np.outer(M[j] @ u, u) - M[j])) / 2


# --------------------------------------------------------------------------------------------- builder
class CardBuilder:
    def __init__(self, reading, board, orient, log=print, straddle=None, opening='centre'):
        self.rd, self.board, self.orient, self.log = reading, board, orient, log
        self.straddle = straddle
        # 'centre': an inner course goes only when no white centre at all would be left (construction first);
        # 'stone':  an inner course goes when the opening inside it would be smaller than a stone (contours first:
        #           rings keep their outline course and a clear opening, fills give way)
        self.opening = opening
        P = np.vstack([np.array(c['master_stones_px']) for c in reading['classes']])
        allp = []
        for c in reading['classes']:
            for p in c['poses']:
                allp.append(np.array(p['centre_px']))
        self.pitch = reading['pitch_px']
        self.KN = PITCH / self.pitch
        lo, hi = self._extent()
        self.ext = hi - lo
        ax = reading['axis_x_px']
        self.c0 = np.array([ax if ax is not None else (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2])
        self.Mb = np.eye(2) if orient == 0 else np.array([[0., 1.], [-1., 0.]])
        if board == 'natural':
            self.s = 1.0
            span = np.abs(self.Mb) @ (self.ext * self.KN) + HOLE
            self.size = tuple(float(np.ceil(v + 20)) for v in span)
        else:
            W, H = BOARDS[board]
            span = np.abs(self.Mb) @ (self.ext * self.KN)
            self.s = float(min((W - HOLE - 0.2) / span[0], (H - HOLE - 0.2) / span[1]))
            self.size = (W, H)
        self.k = self.KN * self.s
        self.bc = np.array(self.size) / 2
        self.parts = {}
        self.changes = []
        self.mirror_of = {}
        self.class_info = {}

    def _extent(self):
        pts = []
        for c in self.rd['classes']:
            for p in c['poses']:
                pts.append(np.array([[0, 0]]) + 0)
        allst = []
        for c in self.rd['classes']:
            M = np.array(c['master_stones_px']) - np.array(c['origin_px'])
            for p in c['poses']:
                allst.append(M @ np.array(p['R']).T + np.array(p['centre_px']))
        A = np.vstack(allst)
        return A.min(0), A.max(0)

    # ---- frames
    def L(self, p):
        return ((np.asarray(p, float) - self.c0) * self.k) @ self.Mb.T + self.bc

    def axis_line(self):
        ax = self.rd['axis_x_px']
        return self.L([ax, 0.0]), self.L([ax, 100.0])

    def mirror(self, P):
        P = np.asarray(P, float)
        a0, a1 = self.axis_line()
        u = (a1 - a0) / np.linalg.norm(a1 - a0)
        q = P - a0
        return 2 * np.outer(q @ u, u) - q + a0

    def placed(self, exclude=()):
        arr = [v[0] for k, v in self.parts.items() if k not in exclude and len(v[0])]
        return np.vstack(arr) if arr else np.zeros((0, 2))

    # ---- master
    def master_geometry(self, c):
        M = np.array(c['master_stones_px']) - np.array(c['origin_px'])
        phi = master_mirror(M, self.pitch) if len(M) >= 3 else None
        if phi is not None:
            M = symmetrise(M, phi)
        # does the source unit have an empty centre (a ring, a teardrop) rather than a filled core?
        c['_hollow'] = False
        loops = [e for e in c['elements'] if e['kind'] == 'loop' and len(e['idx']) >= 3]
        if loops and not c.get('skeleton'):
            inner = max(loops, key=lambda e: e['layer'])
            poly = Polygon(M[np.asarray(inner['idx'], int)]).buffer(0)
            if not poly.is_empty:
                from shapely.geometry import Point as _P
                inside = sum(poly.contains(_P(q)) for q in M)
                inr = poly.buffer(-0.8 * self.pitch)
                c['_hollow'] = bool(inside == 0 and not inr.is_empty)
        return M, phi

    def build_master(self, c, u, drop_inner=0, outline_only=False):
        """stations in the master's local mm frame. Returns (stations, colours, element ids, status) or None."""
        M, phi = c['_geom']
        els = c['elements']
        loops = [e for e in els if e['kind'] == 'loop']
        max_layer = max([e['layer'] for e in loops], default=0)
        st_all, col_all, el_all = [], [], []
        polys = {}
        status = {}
        axis_dir = None if phi is None else np.array([np.cos(phi), np.sin(phi)])

        def start_on_axis(poly):
            if axis_dir is None:
                return poly[0]
            line = LineString([-1e4 * axis_dir, 1e4 * axis_dir])
            inter = Polygon(poly).exterior.intersection(line) if len(poly) >= 3 else None
            pts = []
            if inter is not None and not inter.is_empty:
                geoms = getattr(inter, 'geoms', [inter])
                pts = [np.array(g.coords[0]) for g in geoms if g.geom_type == 'Point']
            if not pts:
                return poly[0]
            return max(pts, key=lambda q: np.linalg.norm(q))

        chain_ids = [i for i, e in enumerate(els) if e['kind'] == 'chain' and len(e['idx']) >= 2]
        skip_chains = set(getattr(self, '_skip_chains', {}).get(c['id'], ()))
        order = sorted(range(len(els)), key=lambda i: (
            {'loop': 0, 'chain': 1, 'point': 2}[els[i]['kind']], els[i]['layer'],
            {'outline': 0, 'offset': 1, 'scaled': 2}.get(els[i].get('relation', 'scaled'), 2)))
        skeleton = bool(c.get('skeleton')) and self.rd['axis_x_px'] is not None
        for i in order:
            e = els[i]
            if skeleton and e.get('side') == 'R':
                status[i] = 'built as the mirror of its left twin'
                continue
            if i in skip_chains:
                status[i] = 'dropped (alternate ray kept whole instead of stubs)'
                continue
            if outline_only and not (e['kind'] == 'loop' and e.get('relation') == 'outline'):
                status[i] = 'dropped (outline-only form)'
                continue
            if e['kind'] == 'loop' and e.get('relation') == 'offset' and e['layer'] > max_layer - drop_inner and drop_inner:
                status[i] = 'dropped (inner course)'
                continue
            if not e['idx']:
                status[i] = 'empty'
                continue
            if e['kind'] == 'chain' and len(e['idx']) < 3 and not skeleton:
                status[i] = 'dropped (remnant of fewer than 3 stones)'
                continue
            pts = M[np.asarray(e['idx'], int)] * u
            if e['kind'] == 'loop':
                if e.get('relation') == 'offset' and e.get('parent') is not None and e['parent'] not in polys                         and str(status.get(e['parent'], '')).startswith('dropped'):
                    # the course outside it was dropped (opening, no room): a course inside it would refill the
                    # opening the drop was made for
                    status[i] = 'dropped with the course outside it'
                    continue
                if e.get('relation') == 'offset' and e.get('parent') in polys:
                    g = Polygon(polys[e['parent']]).buffer(-FLOOR * e['steps'], join_style='mitre', mitre_limit=10.0)
                    collapsed = g.is_empty or (g.length < 3 * FLOOR)
                    if collapsed:
                        # a small innermost core (<= 4 source stones) becomes one centre stone when it clears 4.1 mm
                        ctr = np.asarray(Polygon(polys[e['parent']]).centroid.coords[0])
                        if len(e['idx']) <= 4 and (not st_all or min_cross(ctr[None], np.vstack(st_all)) >= FLOOR - 1e-9):
                            st_all.append(ctr[None])
                            col_all.append(e['colour'])
                            el_all.append(i)
                            status[i] = 'core of %d stones rebuilt as one centre stone' % len(e['idx'])
                            continue
                        status[i] = 'dropped (no room for the course)'
                        continue
                    if g.geom_type != 'Polygon':
                        g = max(g.geoms, key=lambda q: q.area)
                    # 'stone': the clear opening inside the course must be wider than one pitch, else a small inner
                    # course (6 stones round a hole) reads as a floret, not as a ring
                    keep_white = (R + 0.6) if self.opening == 'centre' else (FLOOR + R)
                    if c.get('_hollow') and g.buffer(-keep_white).is_empty:
                        # 'centre': construction outranks white gaps (ruling 2026-11-10), a course goes only when no
                        # white centre at all would be left; 'stone': the opening must hold a stone-sized white
                        status[i] = ('dropped to keep a white centre' if self.opening == 'centre'
                                     else 'dropped to keep a stone-sized opening (outline course kept)')
                        continue
                    ring = np.asarray(g.exterior.coords)[:-1]
                    poly = ring
                else:
                    poly = pts
                    if not Polygon(poly).is_valid:
                        poly = np.asarray(Polygon(poly).buffer(0).exterior.coords)[:-1] if not Polygon(poly).buffer(0).is_empty else poly
                polys[i] = poly
                cidx = corners_of(poly, True) if e.get('relation') != 'offset' else corners_of(poly, True, 50.0)
                if len(cidx) < 3:
                    cidx = []                      # one or two 'corners' on a closed course are noise (a ray root)
                if not cidx and e.get('relation') != 'offset' and not skeleton:
                    poly = smooth_closed(poly)
                    polys[i] = poly
                st = stations_closed(poly, start_on_axis(poly), cidx,
                                     straddle=self.straddle if skeleton else None, axis_x=0.0)
                if len(st) < 3:
                    status[i] = 'dropped (fewer than 3 stations)'
                    continue
                if not internal_ok(st):
                    return None
                if st_all and min_cross(st, np.vstack(st_all)) < FLOOR - 1e-9:
                    if e.get('relation') == 'outline' and e['layer'] == 0:
                        return None
                    status[i] = 'dropped (conflicts with an outer course)'
                    continue
            elif e['kind'] == 'chain':
                cidx = corners_of(pts, False)
                if skeleton:
                    st = stations_open(pts, cidx, straddle=self.straddle, axis_x=0.0)
                else:
                    # a ray: stones from its free end at 4.1 mm steps along it (no stretched gaps)
                    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
                    sarc = np.r_[0, np.cumsum(seg)]
                    t = np.arange(0, sarc[-1] + 1e-9, FLOOR + 0.002)
                    st = np.c_[np.interp(t, sarc, pts[:, 0]), np.interp(t, sarc, pts[:, 1])] if len(pts) > 1 else pts.copy()
                if not skeleton and polys:
                    # ray roots under the unit's own outline (a ray that runs into its ring) are not part of the ray
                    outer = max(polys.values(), key=lambda q: Polygon(q).buffer(0).area)
                    zone = Polygon(outer).buffer(0).buffer(FLOOR - 0.05)
                    from shapely.geometry import Point as _Pt
                    inside = np.array([zone.contains(_Pt(q)) for q in st])
                    if inside.any() and not inside.all():
                        st = st[~inside]
                        status[i] = 'built (root under the ring omitted)'
                if st_all and not skeleton:
                    # a ray that collides with its own unit slides outward along itself before anything is trimmed
                    prev = np.vstack(st_all)
                    if cKDTree(prev).query(st)[0].min() < FLOOR - 1e-9 and len(st) >= 2:
                        far, near = (st[0], st[-1]) if np.linalg.norm(st[0]) > np.linalg.norm(st[-1]) else (st[-1], st[0])
                        dvec = far - near
                        dvec = dvec / (np.linalg.norm(dvec) + 1e-12)
                        for push in np.arange(0.25, FLOOR + 1e-9, 0.25):
                            cand = st + dvec * push
                            if cKDTree(prev).query(cand)[0].min() >= FLOOR - 1e-9:
                                st = cand
                                status[i] = f'moved out {push:.2f} mm along itself'
                                break
                if st_all:
                    prev = np.vstack(st_all)
                    d = cKDTree(prev).query(st)[0]
                    keep = d >= FLOOR - 1e-9
                    if not keep.all():
                        st = st[keep]
                if len(st) and not internal_ok(st):
                    # self-conflict on a tight chain: thin from the attached end
                    while len(st) > 1 and not internal_ok(st):
                        st = st[:-1]
                if len(st) < max(1, int(0.5 * len(e['idx']) * min(1.0, u / self.k))) and len(e['idx']) > 2:
                    status[i] = f'dropped (chain kept only {len(st)} stones)'
                    continue
                if not skeleton and len(e['idx']) >= 3 and len(st) < 3:
                    status[i] = f'dropped (would be a {len(st)}-stone stub)'
                    continue
                if len(st) < len(_divide(pts, include_end=True)):
                    status[i] = 'shortened at its attached end'
                elif i not in status:
                    status[i] = 'built'
            else:
                st = pts
                if st_all and min_cross(st, np.vstack(st_all)) < FLOOR - 1e-9:
                    status[i] = 'dropped (no room)'
                    continue
            st_all.append(st)
            col_all += [e['colour']] * len(st)
            el_all += [i] * len(st)
            if skeleton and e.get('side') == 'L':
                mst = st * [-1.0, 1.0]
                if min_cross(mst, np.vstack(st_all)) < FLOOR - 1e-9:
                    st_all.pop()
                    del col_all[-len(st):]
                    del el_all[-len(st):]
                    status[i] = 'dropped (its mirror twin would conflict)'
                    continue
                st_all.append(mst)
                col_all += [e['colour']] * len(mst)
                el_all += [i] * len(mst)
            status.setdefault(i, 'built')
        if not st_all:
            return None
        lost_outline = [i for i, e in enumerate(els) if e['kind'] == 'loop' and e.get('relation') == 'outline'
                        and e['layer'] == 0 and status.get(i, '').startswith('dropped') and not outline_only]
        if lost_outline and not c.get('skeleton'):
            return None
        S = np.vstack(st_all)
        if not internal_ok(S):
            return None
        return S, col_all, el_all, status

    # ---- placing copies
    def pose_matrix(self, p, phi):
        Rm = np.array(p['R'])
        G = self.Mb @ Rm
        centre = np.array(p['centre_px'], float)
        if p['side'] == 'axis' and self.rd['axis_x_px'] is not None:
            centre[0] = self.rd['axis_x_px']
            if phi is not None:
                # turn so the master's own mirror axis lies on the design axis
                a = np.array([np.cos(phi), np.sin(phi)])
                v = G @ a
                a0, a1 = self.axis_line()
                ad = (a1 - a0) / np.linalg.norm(a1 - a0)
                ang = np.arctan2(v[0] * ad[1] - v[1] * ad[0], v @ ad)
                for cand in (ang, ang - np.pi, ang + np.pi):
                    if abs(cand) <= np.pi / 2 + 1e-9:
                        G = rot(cand) @ G
                        break
        return G, self.L(centre)

    def fan_thinning(self, c, u):
        """if chains are cut short at size u, choose alternate chains (by angle) so that the kept ones stay whole"""
        M = c['_geom'][0]
        chains = [i for i, e in enumerate(c['elements']) if e['kind'] == 'chain' and len(e['idx']) >= 3 and not c.get('skeleton')]
        if len(chains) < 4:
            return set()
        self._skip_chains = getattr(self, '_skip_chains', {})
        self._skip_chains[c['id']] = ()
        m = self.build_master(c, u)
        if m is None:
            return set()
        status = m[3]
        cut = [i for i in chains if status.get(i, '').startswith(('shortened', 'dropped', 'moved'))]
        if not cut:
            return set()
        ang = {i: np.arctan2(*M[np.asarray(c['elements'][i]['idx'], int)].mean(0)[::-1]) for i in chains}
        ordered = sorted(chains, key=lambda i: ang[i])
        best = set()
        for keep_every in (2, 3):
            for phase in range(keep_every):
                skip = {i for k, i in enumerate(ordered) if k % keep_every != phase}
                self._skip_chains[c['id']] = tuple(skip)
                m2 = self.build_master(c, u)
                if m2 is None:
                    continue
                st = m2[3]
                if not any(st.get(i, '').startswith(('shortened', 'dropped')) for i in chains if i not in skip):
                    self._skip_chains[c['id']] = ()
                    return skip
        self._skip_chains[c['id']] = ()
        return best

    def place_class(self, c, cid, todo_override=None, tier=1):
        sides = [p['side'] for p in c['poses']]
        todo = [j for j, p in enumerate(c['poses']) if p['side'] != 'R' or self.rd['axis_x_px'] is None or
                c['poses'][p['twin']]['side'] != 'L']
        if todo_override is not None:
            todo = list(todo_override)
        small = c['stones_per_copy'] <= 20
        single = c['copies'] == 1
        u_hi = self.k * (1.0 if single else (1.6 if small else 1.15))
        if self.opening == 'stone' and not single and not small:
            u_hi = self.k * 1.0          # contours first: units never grow past the layout, the white between them stays
        u_lo = self.k * (0.9 if single else 0.55)
        fixed = self.placed()
        n_off = sum(1 for e in c['elements'] if e['kind'] == 'loop' and e.get('relation') == 'offset')
        layers_off = sorted({e['layer'] for e in c['elements'] if e['kind'] == 'loop' and e.get('relation') == 'offset'})
        attempts = [(d, False) for d in range(0, len(layers_off) + 1)] + [(0, True)]
        maxshift = 0 if single else (3.0 if small else 1.5)
        ftree = cKDTree(fixed) if len(fixed) else None

        def feasible(u, drop, outline_only):
            self._skip_chains = getattr(self, '_skip_chains', {})
            self._skip_chains[c['id']] = tuple(self.fan_thinning(c, u)) if not outline_only else ()
            m = self.build_master(c, u, drop, outline_only)
            if m is None:
                return None
            placed = self._place_copies(c, m[0], todo, fixed, maxshift, require_all=True, ftree=ftree, cols=m[1], els=m[2])
            return None if placed is None else (m, placed)

        if tier == 1 and len(todo) >= 5:
            coarse = 0.04 * self.k
            u80 = u100 = None
            for u in np.arange(u_hi, u_lo - 1e-9, -coarse):
                m = self.build_master(c, u, 0, False)
                if m is None:
                    continue
                pl = self._place_copies(c, m[0], todo, fixed, maxshift, require_all=False, ftree=ftree, cols=m[1], els=m[2])
                if u80 is None and len(pl) >= 0.8 * len(todo):
                    u80, m80, pl80 = u, m, pl
                if len(pl) == len(todo):
                    u100 = u
                    break
            if u80 is not None and (u100 is None or u100 < 0.9 * u80):
                rest = [j for j in todo if j not in pl80]
                S, cols, els, status = m80
                self._commit(c, cid, pl80, cols, els, status, u80, 0, False, [])
                self.log(f'  {cid}: {len(pl80)} copies at {u80 / self.k:.2f} of the layout; {len(rest)} tight copies get a smaller variant')
                self.place_class(c, cid, todo_override=rest, tier=2)
                return
        for drop, outline_only in attempts:
            coarse = 0.04 * self.k
            hit = None
            for u in np.arange(u_hi, u_lo - 1e-9, -coarse):
                r = feasible(u, drop, outline_only)
                if r is not None:
                    hit = (u, r)
                    break
            if hit is None:
                continue
            u0, best = hit
            for u in np.arange(min(u_hi, u0 + coarse) - 0.01 * self.k, u0 + 1e-9, -0.01 * self.k):
                if u <= u0 + 1e-9:
                    break
                r = feasible(u, drop, outline_only)
                if r is not None:
                    u0, best = u, r
                    break
            if small and not outline_only:
                n0 = len(best[0][0])
                u = u0 - 0.02 * self.k
                while u >= u_lo:
                    r = feasible(u, drop, outline_only)
                    if r is None or len(r[0][0]) != n0:
                        break
                    u0, best = u, r
                    u -= 0.02 * self.k
            (S, cols, els, status), placed = best
            self._commit(c, cid, placed, cols, els, status, u0, drop, outline_only, [])
            return
        # per-copy fallback at the best master size: full form where it fits, else outline, else dropped
        for u in np.arange(u_hi, u_lo - 1e-9, -0.01 * self.k):
            m = self.build_master(c, u, 0, False)
            if m is not None:
                break
        if m is None:
            self.changes.append({'structure': cid, 'source': f"{c['copies']} x {c['stones_per_copy']} stones",
                                 'board': 'dropped', 'why': 'no legal master at any unit size'})
            return
        S, cols, els, status = m
        mo = self.build_master(c, u, 0, True)
        if c['stones_per_copy'] <= 20:
            M = c['_geom'][0]
            outline = [e for e in c['elements'] if e['kind'] == 'loop' and e.get('relation') == 'outline']
            if outline:
                pts = M[np.asarray(outline[0]['idx'], int)]
                kk = 4 if len(corners_of(pts, True)) == 4 else 3
                r = FLOOR / (2 * np.sin(np.pi / kk))
                a0 = np.arctan2(*(pts[0] - pts.mean(0))[::-1])
                mini = np.array([[r * np.cos(a0 + 2 * np.pi * q / kk), r * np.sin(a0 + 2 * np.pi * q / kk)] for q in range(kk)])
                mo = (mini, [outline[0]['colour']] * kk, [0] * kk, {'mini': f'one-colour {kk}-point form'})
        placed = self._place_copies(c, S, todo, fixed, maxshift, require_all=False, alt=mo, ftree=ftree, cols=cols, els=els)
        lost = [j for j in todo if j not in placed]
        if lost and small and mo is not None:
            self._retry = getattr(self, '_retry', [])
            self._retry.append((c, cid, lost, mo))
        self._commit(c, cid, placed, cols, els, status, u, 0, False, lost, alt=mo)

    def _place_copies(self, c, S, todo, fixed, maxshift, require_all, alt=None, ftree=None, cols=None, els=None):
        phi = c['_geom'][1]
        placed = {}
        mine = []
        mtree = [None, 0]                     # tree over `mine`, rebuilt only when mine grows

        def clear(X, extra=None):
            if ftree is not None and ftree.query(X)[0].min() < FLOOR + 0.02:
                return False
            if mine:
                if mtree[1] != len(mine):
                    mtree[0] = cKDTree(np.vstack(mine))
                    mtree[1] = len(mine)
                if mtree[0].query(X)[0].min() < FLOOR + 0.02:
                    return False
            if extra is not None and min_cross(X, extra) < FLOOR + 0.02:
                return False
            return True
        shifts = [np.zeros(2)]
        if maxshift:
            g = np.arange(-maxshift, maxshift + 1e-9, 0.25)
            shifts += sorted([np.array([x, y]) for x in g for y in g if 0 < np.hypot(x, y) <= maxshift],
                             key=lambda v: np.hypot(*v))
        a0, a1 = self.axis_line() if self.rd['axis_x_px'] is not None else (None, None)
        ad = None if a0 is None else (a1 - a0) / np.linalg.norm(a1 - a0)
        for j in todo:
            p = c['poses'][j]
            G, pos = self.pose_matrix(p, phi)
            ok = False
            turns = [0.0] if (p['side'] == 'axis' or len(S) > 20 or not maxshift) else [0.0, 5, -5, 10, -10, 15, -15]
            for form, base in (('full', S), ('reduced', None if alt is None else alt[0])):
                if base is None:
                    continue
                bc = list(cols) if form == 'full' and cols is not None else (list(alt[1]) if alt is not None else [None] * len(base))
                be = list(els) if form == 'full' and els is not None else (list(alt[2]) if alt is not None else [0] * len(base))
                for tw in turns:
                  if ok:
                      break
                  B = base @ (rot(np.radians(tw)) @ G).T + pos
                  for sh in shifts:
                      if p['side'] == 'axis' and ad is not None:
                          sh = ad * (sh @ ad)
                      X = B + sh
                      if not clear(X):
                          continue
                      if p['side'] == 'L' and ad is not None:
                          twin_pts = self.mirror(X)
                          if not clear(twin_pts, X):
                              continue
                          mine.append(twin_pts)
                      if p['side'] == 'axis' and ad is not None:
                          mm = self.mirror(X)
                          dd = cKDTree(X).query(mm)[0]
                          if dd.max() > 0.05:
                              # symmetrise this axis copy by halves: one side + stones on the axis, mirrored
                              a0, _ = self.axis_line()
                              nrm = np.array([-ad[1], ad[0]])
                              sd = (X - a0) @ nrm
                              cands = []
                              for sgn in (1.0, -1.0):
                                  keep = sgn * sd >= 0.6
                                  on = np.abs(sd) < 0.6
                                  half = X[keep]
                                  onp = X[on] - np.outer((X[on] - a0) @ nrm, nrm)
                                  X2 = np.r_[half, onp, self.mirror(half)]
                                  order = list(np.flatnonzero(keep)) + list(np.flatnonzero(on)) + list(np.flatnonzero(keep))
                                  if internal_ok(X2) and clear(X2):
                                      cands.append((X2, order))
                              if not cands:
                                  continue
                              X, order = max(cands, key=lambda t: len(t[0]))
                              bc = [bc[k] for k in order]
                              be = [be[k] for k in order]
                              self.axis_variants = getattr(self, 'axis_variants', {})
                              self.axis_variants[f"{c['id']}_{j:02d}"] = 'axis copy symmetrised by halves'
                      mine.append(X)
                      placed[j] = (X, form, float(np.hypot(*sh)) + (0.001 * abs(tw) if tw else 0.0), bc, be)
                      ok = True
                      break
                if ok or require_all:
                    break
            if not ok and require_all:
                return None
        return placed

    def _commit(self, c, cid, placed, cols, els, status, u, drop, outline_only, lost, alt=None):
        moved = {}
        forms = {}
        chain_ids = {i for i, e in enumerate(c['elements']) if e['kind'] == 'chain'} if not c.get('skeleton') else set()
        for j, (X, form, sh, cc0, ee0) in placed.items():
            name = f'{cid}_{j:02d}'
            cc, ee = cc0, ee0
            isray = np.array([k in chain_ids for k in ee]) if form == 'full' else np.zeros(len(X), bool)
            self.parts[name] = (X[~isray], [q for q, r in zip(cc, isray) if not r], cid)
            if isray.any():
                self.parts[name + 'R'] = (X[isray], [q for q, r in zip(cc, isray) if r], cid)
            forms[j] = form
            if sh > 0.05:
                moved[name] = round(sh, 2)
            p = c['poses'][j]
            if p['side'] == 'L' and self.rd['axis_x_px'] is not None:
                tw = p['twin']
                tname = f'{cid}_{tw:02d}'
                self.parts[tname] = (self.mirror(X[~isray]), [q for q, r in zip(cc, isray) if not r], cid)
                self.mirror_of[tname] = name
                if isray.any():
                    self.parts[tname + 'R'] = (self.mirror(X[isray]), [q for q, r in zip(cc, isray) if r], cid)
                    self.mirror_of[tname + 'R'] = name + 'R'
        dropped_names = []
        for j in lost:
            dropped_names.append(f'{cid}_{j:02d}')
            p = c['poses'][j]
            if p['side'] == 'L' and self.rd['axis_x_px'] is not None:
                dropped_names.append(f"{cid}_{p['twin']:02d}")
        el_status = {f"{c['elements'][i]['kind']}{i}": s for i, s in status.items()}
        stones = len(next(iter(placed.values()))[0]) if placed else 0
        info = {'unit_mm_per_px': u, 'unit_over_layout': u / self.k, 'inner_courses_dropped': drop,
                'outline_only': outline_only, 'stones_per_copy': stones, 'element_status': el_status,
                'copies_outline_form': sorted(f'{cid}_{j:02d}' for j, f in forms.items() if f != 'full'),
                'copies_dropped': dropped_names, 'moved_mm': moved}
        if cid in self.class_info:
            prev = self.class_info[cid]
            prev.setdefault('variants', []).append(info)
            prev['copies_dropped'] = prev.get('copies_dropped', []) + info['copies_dropped']
            prev['copies_outline_form'] = prev.get('copies_outline_form', []) + info['copies_outline_form']
            info = prev
        else:
            info['variant_copies'] = sorted(f'{cid}_{j:02d}' for j in placed)
        self.class_info[cid] = info
        changed = [s for s in status.values() if s != 'built']
        board_desc = f"{stones} stones per copy at {u / self.k:.3f} of the layout"
        if changed or drop or outline_only or dropped_names or info['copies_outline_form'] or abs(u / self.k - 1) > 0.02:
            self.changes.append({'structure': cid, 'source': f"{c['copies']} x {c['stones_per_copy']} stones "
                                                            f"({c['element_summary']})",
                                 'board': board_desc + (f"; outline form at {info['copies_outline_form']}" if info['copies_outline_form'] else '')
                                 + (f"; dropped {dropped_names}" if dropped_names else ''),
                                 'why': '; '.join(sorted(set(changed))) or 'unit size fitted to clear its neighbours'})

    def build(self, refits=4):
        """build; if the stones overflow the usable page, shrink the layout by the overflow and build again"""
        for _ in range(refits + 1):
            self._build_once()
            if self.board == 'natural':
                return self
            occ = self.measure()['occupied_mm']
            W, H = self.size
            f = min((W - 0.1) / occ[0], (H - 0.1) / occ[1])
            if f >= 1.0:
                return self
            self.s *= f * 0.999
            self.k = self.KN * self.s
            self.parts, self.changes, self.mirror_of, self.class_info = {}, [], {}, {}
            self.log(f'  {self.board} o{self.orient}: stones overflowed the page; layout scale -> {self.s:.4f}')
        return self

    def _build_once(self):
        classes = self.rd['classes']
        for c in classes:
            c['_geom'] = self.master_geometry(c)
        order = sorted(range(len(classes)), key=lambda i: (classes[i]['copies'] > 1,
                                                           -classes[i]['stones_per_copy'] * (1 if classes[i]['copies'] > 1 else 1000)))
        self._retry = []
        for i in order:
            c = classes[i]
            self.place_class(c, c['id'])
        self.retry_dropped()
        self.fill_unrepresented()
        self.recentre()
        return self

    def fill_unrepresented(self, far=6.0):
        """source detail with no board stone near it (merged into another unit and dropped there) gets the reduced
        form of the small unit class of its colour, when it clears 4.1 mm; every such stone is named"""
        smalls = [c for c in self.rd['classes'] if c['stones_per_copy'] <= 20 and not c.get('skeleton')
                  and any(e['kind'] == 'loop' for e in c['elements'])]
        if not smalls:
            return
        src, cols = [], []
        for c in self.rd['classes']:
            M = np.array(c['master_stones_px']) - np.array(c['origin_px'])
            for p in c['poses']:
                src.append(M @ np.array(p['R']).T + np.array(p['centre_px']))
                cols += list(c['master_colours'])
        src = np.vstack(src)
        cols = np.array(cols)
        B = self.L(src)
        board = self.placed()
        d = cKDTree(board).query(B)[0]
        lone = np.flatnonzero(d > far)
        if not len(lone):
            return
        from scipy.sparse.csgraph import connected_components
        from scipy.sparse import coo_matrix
        pr = cKDTree(B[lone]).query_pairs(1.6 * self.pitch * self.k, output_type='ndarray')
        n = len(lone)
        if len(pr):
            k, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)), directed=False)
        else:
            k, lab = n, np.arange(n)
        added = 0
        for q in range(k):
            grp = lone[lab == q]
            if len(grp) < 4:
                continue
            colour = max(set(cols[grp].tolist()), key=cols[grp].tolist().count)
            cand = [c for c in smalls if c['elements'][0]['colour'] == colour or
                    max(set(c['master_colours']), key=c['master_colours'].count) == colour]
            if not cand:
                continue
            c = max(cand, key=lambda c: c['copies'])
            kk = 3
            r = FLOOR / (2 * np.sin(np.pi / kk))
            ctr = B[grp].mean(0)
            sym = self.rd['axis_x_px'] is not None
            if sym:
                a0, a1 = self.axis_line()
                ad = (a1 - a0) / np.linalg.norm(a1 - a0)
                nrm = np.array([-ad[1], ad[0]])
                sd = (ctr - a0) @ nrm
                lref = (self.L([self.rd['axis_x_px'] - 50, 0.0]) - a0) @ nrm   # sign of the left side
                if abs(sd) < 6.0 or np.sign(sd) != np.sign(lref):
                    continue                     # right-side clusters come from their left twin; skip axis ones
            board = self.placed()
            bt = cKDTree(board)
            for sh in [np.zeros(2)] + [np.array([x, y]) for x in np.arange(-3, 3.01, 0.5) for y in np.arange(-3, 3.01, 0.5)]:
                for a0 in np.radians([0, 20, 40, 60, 80, 100]):
                    X = ctr + sh + np.array([[r * np.cos(a0 + 2 * np.pi * t / kk), r * np.sin(a0 + 2 * np.pi * t / kk)] for t in range(kk)])
                    if bt.query(X)[0].min() >= FLOOR + 0.02:
                        if sym:
                            T = self.mirror(X)
                            if bt.query(T)[0].min() < FLOOR + 0.02 or min_cross(T, X) < FLOOR + 0.02:
                                continue
                        name = f"{c['id']}_F{added:02d}"
                        self.parts[name] = (X, [colour] * kk, c['id'])
                        if sym:
                            self.parts[name + 'm'] = (self.mirror(X), [colour] * kk, c['id'])
                            self.mirror_of[name + 'm'] = name
                        added += 1
                        break
                else:
                    continue
                break
        if added:
            self.changes.append({'structure': 'unrepresented source detail', 'source': 'stones read into another unit and dropped there',
                                 'board': f'{added} one-colour 3-point forms of the nearest small unit placed where the source has them',
                                 'why': 'source detail with no board stone within 6 mm'})

    def retry_dropped(self, maxshift=6.0):
        """dropped copies of small units try their reduced form again within maxshift mm of their pose (named moves)"""
        for c, cid, lost, mo in self._retry:
            fixed = self.placed()
            got = self._place_copies(c, mo[0], lost, fixed, maxshift, require_all=False, ftree=cKDTree(fixed),
                                     cols=mo[1], els=mo[2])
            if not got:
                continue
            info = self.class_info.get(cid, {})
            for j, (X, form, sh, cc, ee) in got.items():
                name = f'{cid}_{j:02d}'
                self.parts[name] = (X, list(cc), cid)
                p = c['poses'][j]
                names = [name]
                if p['side'] == 'L' and self.rd['axis_x_px'] is not None:
                    tname = f"{cid}_{p['twin']:02d}"
                    self.parts[tname] = (self.mirror(X), list(cc), cid)
                    self.mirror_of[tname] = name
                    names.append(tname)
                for n in names:
                    if n in info.get('copies_dropped', []):
                        info['copies_dropped'].remove(n)
                    info.setdefault('copies_outline_form', []).append(n)
                    info.setdefault('moved_mm', {})[n] = round(sh, 2)
            self.changes.append({'structure': cid, 'source': 'copies dropped at their own place',
                                 'board': f'{len(got)} copies (and mirrors) placed in their reduced form up to {maxshift} mm away',
                                 'why': 'a free place close by holds the reduced form'})

    def recentre(self):
        allp = self.placed()
        lo, hi = allp.min(0) - R, allp.max(0) + R
        shift = self.bc - (lo + hi) / 2
        for k, (p, c, s) in self.parts.items():
            self.parts[k] = (p + shift, c, s)
        self.shift = shift

    # ---- output
    def rows(self):
        out = []
        for name in sorted(self.parts):
            p, cols, cid = self.parts[name]
            for (x, y), cc in zip(p, cols):
                out.append((name, round(float(x), 4), round(float(y), 4), cc))
        return out

    def measure(self):
        rows = self.rows()
        P = np.array([[r[1], r[2]] for r in rows])
        d, j = cKDTree(P).query(P, k=2)
        i = int(np.argmin(d[:, 1]))
        lo, hi = P.min(0) - R, P.max(0) + R
        return {'count': len(P), 'min_centre_mm': float(d[i, 1]), 'min_bridge_mm': float(d[i, 1] - HOLE),
                'limiting_pair_mm': [P[i].tolist(), P[j[i, 1]].tolist()],
                'pairs_below_4_1': int(len(cKDTree(P).query_pairs(PITCH - 1e-9))),
                'occupied_mm': (hi - lo).tolist(),
                'edge_clearance_ltrb_mm': [float(lo[0]), float(lo[1]), float(self.size[0] - hi[0]), float(self.size[1] - hi[1])],
                'holes_outside': int(np.sum(np.any((P - R < -1e-9) | (P + R > np.asarray(self.size) + 1e-9), axis=1))),
                'passes_job': bool(d[i, 1] >= PITCH - 1e-9 and lo.min() >= -1e-9 and
                                   (np.asarray(self.size) - hi).min() >= -1e-9)}

    def write(self, out, palette, design, source_points_px, written_by=__file__):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        rows = self.rows()
        with open(out / 'final_stones_by_part.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['part', 'x_mm', 'y_mm', 'colour'])
            w.writerows(rows)
        with open(out / 'final_stones.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['x_mm', 'y_mm'])
            w.writerows([[r[1], r[2]] for r in rows])
        W, H = self.size
        lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:g}mm" height="{H:g}mm" viewBox="0 0 {W:g} {H:g}">',
                 f'<title>{design} SS10 {self.board} board candidate (owner visual acceptance PENDING)</title>', '<g id="stones">']
        for cname, hexv in palette.items():
            lines.append(f'<g id="{cname}" fill="{hexv}">')
            lines += [f'<circle cx="{r[1]:.4f}" cy="{r[2]:.4f}" r="1.55"/>' for r in rows if r[3] == cname]
            lines.append('</g>')
        lines += ['</g>', '</svg>', '']
        (out / 'final_board.svg').write_text('\n'.join(lines), encoding='utf-8')
        fit = {'scale': self.k, 'matrix': self.Mb.tolist(), 'src_origin': self.c0.tolist(),
               'board_origin': (self.bc + self.shift).tolist(), 'source_units': 'full-card px', 'board_size_mm': list(self.size)}
        (out / 'fit.json').write_text(json.dumps(fit, indent=1))
        np.save(out / 'source_px.npy', np.asarray(source_points_px))
        geo = self.measure()
        axis = None
        if self.rd['axis_x_px'] is not None:
            a0, a1 = self.axis_line()
            axis = [(a0 + self.shift).tolist(), (a1 + self.shift).tolist()]
        summary = {'design': design, 'board': self.board, 'orientation_deg': self.orient, 'board_mm': list(self.size),
                   'layout_scale_of_natural': self.s, 'board_mm_per_source_px': self.k, 'axis_line_mm': axis,
                   'stones': len(rows), 'by_colour': {cname: sum(r[3] == cname for r in rows) for cname in palette},
                   'classes': self.class_info, 'named_changes': self.changes, 'geometry': geo,
                   'owner_visual_acceptance': 'PENDING'}
        (out / 'build_summary.json').write_text(json.dumps(summary, indent=1))
        self._record(out, design, axis, written_by)
        return summary

    def _record(self, out, design, axis, written_by):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().with_name('physinspect')))
        from build_record import Record
        rec = Record(design=design, revision=f'card {self.board} o{self.orient}', written_by=written_by)
        if axis:
            rec.axis('mirror', kind='mirror', line=axis)
        byid = {c['id']: c for c in self.rd['classes']}
        for name, (pts, cols, cid) in self.parts.items():
            c = byid[cid]
            kinds = c['element_summary']
            single = c['copies'] == 1
            if single and all(k.startswith('chain') for k in kinds):
                kind, cons = 'line', 'chain'
            elif single:
                kind, cons = 'course', 'outline'
            else:
                kind, cons = 'unit', ('rings' if any('offset' in k for k in kinds) else 'loops' if any(k.startswith('loop') for k in kinds) else 'chain')
            kw = dict(kind=kind, construction=cons, source=f'source class {cid} copy {name.split("_")[1]} ({kinds})')
            if name.endswith('R'):
                kw = dict(kind='line', construction='chain', source=f'rays of source class {cid} copy {name.split("_")[1][:-1]}',
                          region_of=name[:-1] if name[:-1] in self.parts else None)
            if name in self.mirror_of:
                kw.update(copy_of=self.mirror_of[name], relation='mirror', axis='mirror')
            rec.part(name, **kw)
        rec.save(str(out))
