"""Build the board from the recipe: masters first, copies stamped exactly; strong structures first, fills give way.

Order (owner rulings and accepted boards): units (identity anchors, true size) -> outlines of filled shapes ->
closed lines -> row families -> open lines -> fill interiors -> loose dots. Each repeat group (proved copies of a
piece and proved repeats of a structure inside a piece) is built ONCE: its master is stoned against everything
already placed around every copy (pulled back into the master's frame) and against its own copies, then stamped
with the measured transforms. Nothing is deleted from a finished course to make room; a structure that does not
fit gives way at its ends or by fewer rows/rings, and every such change is named in the report.
"""
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon

from . import config
from . import geom as G
from .plan import fit_from_plan
from .read.structure import list_to_poly

STUB_MIN = 1               # flow fills: stubs (1-2 stones) allowed in wedges when snug
HOLE_AT = None             # flow fills: a hole gets a stone when this free (None: spacing + 0.25)

PHASES = ('unit', 'region_outline', 'line_closed', 'band', 'line_open', 'region_fill', 'dot')


def _phases_of(s):
    if s['kind'] == 'unit':
        return ['unit']
    if s['kind'] == 'region':
        if s['construction'] == 'contour_rows' or (s['construction'] == 'flow_rows' and s.get('outline')):
            return ['region_outline', 'region_fill']
        return ['region_fill']
    if s['kind'] == 'band':
        return ['band']
    if s['kind'] == 'line':
        return ['line_closed' if s.get('closed') else 'line_open']
    return ['dot']


class Builder:
    def __init__(self, src, reading, plan, log=print):
        self.src, self.reading, self.plan, self.log = src, reading, plan, log
        self.g = plan['global']
        self.fit = fit_from_plan(reading, plan, src.points)
        self.A = np.array(self.fit['matrix'])
        self.Ainv = np.linalg.inv(self.A)
        self.s = self.fit['scale']
        self.R = self.A[:2, :2] / self.s
        self.board = tuple(self.fit['board'])
        self.floor = float(self.g.get('floor', config.FLOOR))
        self.pitch = float(self.g.get('pitch', config.PITCH))
        self.placed = []                # rows: (x, y, part)
        self.placed_xy = np.zeros((0, 2))
        self.tree = None
        self.report = {}
        self.parts = {}
        self.groups = self._groups()

    # ------------------------------------------------------------------ groups
    def _groups(self):
        P = self.src.points
        groups = []
        for cls in self.reading['classes']:
            Q = P[np.asarray(cls['stations'])]
            piece_T = [np.eye(3)] + [G.affine(cp['matrix']) for cp in cls['copies']]
            # copies of a tiny piece (a dot, a pair) carry no construction worth stamping: each is placed on its
            # own, so one crowded copy cannot remove all of them
            tiny = len(cls['stations']) <= 3
            for m in cls['structures']:
                if 'repeat_of' in m:
                    continue
                reps = [(m, np.eye(3))] + [(s, G.affine(s['repeat_matrix'])) for s in cls['structures']
                                           if s.get('repeat_of') == m['id']]
                members = []
                for sx, Ts in reps:
                    for k, Tp in enumerate(piece_T):
                        T = Tp @ Ts
                        members.append({'struct': sx, 'copy': k, 'T': T, 'Tb': self.A @ T @ self.Ainv})
                if tiny:
                    for mb in members:
                        groups.append({'master': m, 'Q': Q, 'cls': cls, 'members': [mb], 'single': True})
                else:
                    groups.append({'master': m, 'Q': Q, 'cls': cls, 'members': members})
        return groups

    def _occupancy(self, group, master_pts_board):
        lo = master_pts_board.min(0) - 3 * config.PITCH
        hi = master_pts_board.max(0) + 3 * config.PITCH
        corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
        Tbs = [mb['Tb'] for mb in group['members']]
        boxes = []
        base = []
        for Tb in Tbs:
            c = G.apply(Tb, corners)
            blo, bhi = c.min(0), c.max(0)
            boxes.append((blo, bhi))
            if len(self.placed_xy):
                sel = np.all((self.placed_xy >= blo) & (self.placed_xy <= bhi), axis=1)
                if sel.any():
                    base.append(G.apply(np.linalg.inv(Tb), self.placed_xy[sel]))
        images = []
        if len(Tbs) > 1:
            for k, (alo, ahi) in enumerate(boxes):
                for j, (blo, bhi) in enumerate(boxes):
                    if j != k and np.all(alo <= bhi) and np.all(blo <= ahi):
                        images.append(np.linalg.inv(Tbs[k]) @ Tbs[j])
        base = np.vstack(base) if base else None
        return G.Occupancy(base, images, Tbs, self.board, self.floor)

    def _stamp(self, group, part_suffix, pts, kind, construction):
        pts = np.asarray(pts, float).reshape(-1, 2)
        if not len(pts):
            return 0
        new = []
        master_id = group['master']['id']
        for mb in group['members']:
            sid = mb['struct']['id']
            part = sid.replace('.', '_') + part_suffix + (f'_c{mb["copy"]}' if mb['copy'] else '')
            Y = G.apply(mb['Tb'], pts)
            new.append(Y)
            self.placed.extend((float(x), float(y), part) for x, y in Y)
            info = {'kind': kind, 'construction': construction, 'source': sid, 'structure': sid}
            if part not in self.parts:
                first = master_id.replace('.', '_') + part_suffix
                if part != first and not group.get('single'):
                    rel = 'translate'
                    L = mb['T'][:2, :2]
                    if np.linalg.det(L) < 0:
                        rel = 'mirror' if abs(L[0, 1]) < 1e-6 and abs(L[1, 0]) < 1e-6 else 'rotate+mirror'
                    elif not np.allclose(L, np.eye(2), atol=1e-6):
                        rel = 'rotate'
                    info.update(copy_of=first, relation=rel, transform=np.round(mb['Tb'][:2], 6).tolist())
                self.parts[part] = info
        self.placed_xy = np.vstack([self.placed_xy] + new)
        return len(pts)

    def _note(self, sid, text):
        self.report[sid]['notes'].append(text)

    # ------------------------------------------------------------------ run
    def run(self):
        t0 = time.time()
        for g in self.groups:
            m = g['master']
            n_members = len(g['members'])
            for mb in g['members']:
                sid = mb['struct']['id']
                if sid not in self.report:
                    self.report[sid] = {'kind': mb['struct']['kind'], 'construction': mb['struct']['construction'],
                                        'source_stones': len(mb['struct']['stones']), 'copies': 0,
                                        'board_stones': 0, 'notes': [], 'master': m['id']}
                self.report[sid]['copies'] += 1
            if n_members > 1:
                self._note(m['id'], f'built once, stamped {n_members} times (proved copies)')
        order = {ph: k for k, ph in enumerate(PHASES)}
        tasks = []
        for sequence, g in enumerate(self.groups):
            for ph in _phases_of(g['master']):
                size = len(g['master']['stones']) * len(g['members'])
                tasks.append((order[ph], -size, sequence, ph, g))
        tasks.sort(key=lambda t: t[:3])
        for _, _, _, ph, g in tasks:
            p = self.plan['structures'].get(g['master']['id'], {'action': 'build'})
            if p.get('action') == 'drop':
                self._note(g['master']['id'], 'dropped by the plan (named sacrifice)')
                continue
            getattr(self, '_build_' + ph)(self._member_frame(g), p)
        self.log(f'  built {len(self.placed)} stones in {time.time() - t0:.1f} s')
        for row in self.report.values():
            row['board_stones'] = 0
        for x, y, part in self.placed:
            sid = self.parts[part]['structure']
            self.report[sid]['board_stones'] += 1
        return self.result()

    def result(self):
        return {'fit': self.fit, 'stones': [[x, y] for x, y, _ in self.placed],
                'parts': [p for _, _, p in self.placed], 'part_info': self.parts, 'report': self.report,
                'floor': self.floor, 'pitch': self.pitch}

    # ------------------------------------------------------------------ helpers
    def _board_pts(self, g, idx):
        return G.apply(self.A, g['Q'][np.asarray(idx, int)])

    def _member_frame(self, g):
        """for a group of one placed copy, build in that copy's place and stamp it with the identity"""
        if g.get('single') and g['members'][0]['copy']:
            mb = g['members'][0]
            g = dict(g)
            g['Q'] = G.apply(mb['T'], g['Q'])
            g['members'] = [dict(mb, Tb=np.eye(3), T=np.eye(3), place=mb['Tb'])]
            g['frameT'] = mb['T']
        return g

    def _course(self, g, occ, guide, closed, sid):
        """stone one course; returns stones (may be empty)"""
        length = float(np.sum(np.hypot(*np.diff(guide, axis=0).T))) if len(guide) > 1 else 0.0
        if closed:
            q = G.closed_course(guide, occ, self.pitch)
            if q is not None:
                return q
            ring = np.vstack([guide, guide[:1]])
            best = G.open_course(ring, occ, self.pitch, min_count=2)
            if best is not None:
                self._note(sid, 'closed course could not close legally: opened')
                return best[1]
            return np.zeros((0, 2))
        if length < 0.75 * self.floor:
            q = G.single_station(guide, occ)
            if q is not None and len(guide) > 1:
                self._note(sid, f'short course ({len(guide)} source stones) reduced to one stone')
            return q if q is not None else np.zeros((0, 2))
        best = G.open_course(guide, occ, self.pitch, min_count=2, shifts=(0.0, 0.3, -0.3))
        if best is None:
            q = G.single_station(guide, occ)
            if q is not None:
                self._note(sid, 'no legal run along a course: one stone kept')
                return q
            self._note(sid, 'course could not be placed (no room)')
            return np.zeros((0, 2))
        r0, r1 = best[2]
        if max(r0, r1) > 2.5:
            self._note(sid, f'course ends retreat {r0:.1f} / {r1:.1f} mm to clear neighbours')
        return best[1]

    # ------------------------------------------------------------------ units
    def _build_unit(self, g, p):
        m = g['master']
        sid = m['id']
        pts_src = g['Q'][np.asarray(m['stones'], int)]
        c = G.apply(g.get('frameT', np.eye(3)), np.asarray(m.get('centre', pts_src.mean(0)))[None])[0]
        bc = G.apply(self.A, c[None])[0]
        if len(pts_src) > 1:
            d = cKDTree(pts_src).query(pts_src, k=2)[0][:, 1]
            p_unit = float(np.median(d))
        else:
            p_unit = self.src.pitch
        u_true = self.pitch / p_unit
        occ = self._occupancy(g, G.apply(self.A, pts_src))
        sizes = [self.s] if p.get('size') == 'layout' else list(np.linspace(u_true, min(u_true, self.s), 7))
        for u in sizes:
            pts = bc + (u * (pts_src - c)) @ self.R.T
            if occ.legal(pts).all() and G._self_ok(pts, self.floor) and not occ.self_images_clash(pts).any():
                if abs(u - u_true) > 1e-6:
                    self._note(sid, f'unit shrunk to {u / u_true:.0%} of true size to fit')
                self._stamp(g, '', pts, 'unit', 'rings' if m['construction'] == 'rings' else 'stamp')
                return
        # re-solve: rebuild the unit's own courses (re-pitched, rings recounted) at the largest scale that fits,
        # from true size down to the layout scale; the unit keeps its construction, never a random subset
        courses = m.get('courses') or [{'indices': m['stones'], 'closed': False}]
        cen = c
        pos = {i: k for k, i in enumerate(m['stones'])}
        best = None
        for u in np.linspace(u_true, self.s, 6):
            trial = G.Occupancy(occ.base, occ.images, occ.transforms, occ.board, occ.floor)
            got = []
            for c in sorted(courses, key=lambda c: -len(c['indices'])):
                idx = [pos[i] for i in c['indices']]
                guide = bc + (u * (pts_src[idx] - cen)) @ self.R.T
                if len(guide) == 1:
                    ok = trial.legal(guide).all() and not trial.self_images_clash(guide).any()
                    q = guide if ok else np.zeros((0, 2))
                elif c['closed'] and len(guide) >= 4:
                    q = G.closed_course(guide, trial, self.pitch, sigma=0.3)
                    if q is None:
                        q, _ = G.walk_course(np.vstack([guide, guide[:1]]), trial, self.pitch)
                else:
                    q, _ = G.walk_course(guide, trial, self.pitch)
                if len(q):
                    trial.add(q)
                    got.append(q)
            pts = np.vstack(got) if got else np.zeros((0, 2))
            # how much of the unit's line-work survived at this scale (stations along its courses)
            want = sum(max(1.0, u * _length(pts_src[[pos[i] for i in c['indices']]]) / self.pitch
                           + (0 if c['closed'] else 1)) for c in courses)
            score = len(pts) / max(want, 1)
            if best is None or score > best[0] + 0.05:
                best = (score, pts, u)
            if score >= 0.9:
                break
        score, pts, u = best
        self._note(sid, f'unit rebuilt from its courses at {u / u_true:.0%} of true size '
                        f'({score:.0%} of its course stations placed)')
        self._stamp(g, '', pts, 'unit', 'rings' if m['construction'] == 'rings' else 'stamp')

    # ------------------------------------------------------------------ lines
    def _build_line(self, g, p):
        m = g['master']
        guide = self._board_pts(g, m['courses'][0]['indices'])
        occ = self._occupancy(g, guide)
        q = self._course(g, occ, guide, bool(m.get('closed')), m['id'])
        self._stamp(g, '', q, 'line' if not m.get('closed') else 'course',
                    'outline' if m.get('closed') else 'chain')

    _build_line_closed = _build_line
    _build_line_open = _build_line

    def _build_dot(self, g, p):
        m = g['master']
        pt = self._board_pts(g, m['stones'])
        occ = self._occupancy(g, pt)
        if occ.legal(pt).all() and not occ.self_images_clash(pt).any():
            self._stamp(g, '', pt, 'dot', 'single')
        else:
            self._note(m['id'], 'dot dropped: no room (named sacrifice)')

    # ------------------------------------------------------------------ bands
    def _build_band(self, g, p):
        m = g['master']
        sid = m['id']
        rows = [self._board_pts(g, c['indices']) for c in m['courses']]
        occ = self._occupancy(g, np.vstack(rows))
        K = len(rows)
        gap = float(self.g.get('band_gap', 0.88 * self.pitch))
        widen_max = float(self.g.get('band_max_widen', 2.0))
        want = p.get('rows', 'auto')
        if isinstance(want, int) or (isinstance(want, str) and want.isdigit()):
            counts = [max(1, min(K, int(want)))]
        elif want in ('all', 'source'):
            counts = [K]
        else:
            counts = list(range(K, 0, -1))
        oriented = _orient(rows)
        seam = m.get('seam', [False, False])
        # a seam row (an edge row running along a neighbouring band) stays put; the band opens on its free side
        anchor = 'first' if seam[0] and not seam[1] else 'last' if seam[1] and not seam[0] else None

        def make(k2):
            gd = _blend(oriented, k2)
            if want == 'source':
                return gd, 0.0
            spread = (K - 1) / max(k2 - 1, 1)
            return _push_apart(gd, gap, self.pitch, self.s * self.src.pitch * spread, anchor=anchor)

        chosen = None
        for k2 in counts:
            guides, widen = make(k2)
            chosen = (k2, guides, widen)
            if widen <= widen_max:
                break
        rho = float(m.get('spacing', self.src.pitch)) / self.src.pitch
        if want == 'auto' and rho < 1.15 and K >= 3:
            # a packed family (a fill made of rows): never fewer rows than the source's density supports. Where
            # it narrows, rows end or break locally (fills give way) instead of every row being dropped because
            # of one tight place
            k_density = int(np.clip(int(round((K - 1) * self.s * float(m['spacing']) / gap)) + 1, 1, K))
            if k_density > chosen[0]:
                guides, widen = make(k_density)
                chosen = (k_density, guides, widen)
        k2, guides, widen = chosen
        if k2 < K:
            self._note(sid, f'rows {K} -> {k2} (rows at least {gap:.2f} mm apart; band may open {widen_max} mm)')
        if widen > 0.3:
            self._note(sid, f'rows pushed apart by up to {widen:.1f} mm where the band was tight')
        order = sorted(range(len(guides)), key=lambda j: (abs(j - (len(guides) - 1) / 2), j))
        if anchor == 'first':
            order = list(range(len(guides)))                  # the seam row is stoned first
        elif anchor == 'last':
            order = list(range(len(guides) - 1, -1, -1))
        if anchor:
            self._note(sid, 'seam row kept where it meets the neighbouring band; the band opens on its free side')
        out, breaks, missing = [], 0, 0
        for j in order:
            q, br = self._row(occ, guides[j])
            if len(q) == 0:
                missing += 1
                continue
            breaks += br
            occ.add(q)
            out.append(q)
        if breaks:
            self._note(sid, f'{breaks} row breaks where neighbours left no legal station')
        if missing:
            self._note(sid, f'{missing} rows found no legal station')
        pts = np.vstack(out) if out else np.zeros((0, 2))
        self._stamp(g, '', pts, 'fill' if K >= 3 else 'line', 'rows')

    def _row(self, occ, guide):
        """a row of a band: grown stone by stone so it can stagger against its neighbours"""
        length = float(np.sum(np.hypot(*np.diff(guide, axis=0).T))) if len(guide) > 1 else 0.0
        if length < 0.75 * self.floor:
            q = G.single_station(guide, occ)
            return (q if q is not None else np.zeros((0, 2))), 0
        return G.walk_course(guide, occ, self.pitch, max_jump=6 * self.pitch)

    # ------------------------------------------------------------------ regions
    def _region_poly(self, g):
        """the region's shape on the board and the line its outline course runs on (cached per group: the
        outline and fill phases both need it; simplified to 0.15 mm, far below anything visible, because a
        union of hundreds of discs makes buffering slow)"""
        key = (id(g.get('cls')), g['master']['id'], tuple(np.round(g.get('frameT', np.eye(3)).ravel(), 6)))
        cache = self.__dict__.setdefault('_poly_cache', {})
        if key not in cache:
            m = g['master']
            poly = list_to_poly(m['polygon'])
            a = self.A
            poly_b = affinity.affine_transform(poly, [a[0, 0], a[0, 1], a[1, 0], a[1, 1], a[0, 2], a[1, 2]])
            poly_b = poly_b.simplify(0.15)
            if not poly_b.is_valid:
                poly_b = poly_b.buffer(0)
            r_out = 0.62 * self.src.pitch * self.s
            cache[key] = (poly_b, poly_b.buffer(-r_out, 16))
        return cache[key]

    def _build_region_outline(self, g, p):
        m = g['master']
        _, outline = self._region_poly(g)
        occ = self._occupancy(g, self._board_pts(g, m['stones']))
        out = []
        for ring in _rings(outline):
            q = self._course(g, occ, ring, True, m['id'])
            occ.add(q)
            out.append(q)
        pts = np.vstack(out) if out else np.zeros((0, 2))
        self._stamp(g, '_OUT', pts, 'course', 'outline')

    def _build_region_fill(self, g, p):
        m = g['master']
        sid = m['id']
        region, outline = self._region_poly(g)
        occ = self._occupancy(g, self._board_pts(g, m['stones']))
        out = []
        if m['construction'] == 'lattice':
            out = self._lattice(g, m, outline, occ)
            kind, cons = 'fill', 'lattice'
        elif m['construction'] == 'flow_rows':
            out = self._flow_fill(g, m, p, outline, occ)
            kind, cons = 'fill', 'rows'
        else:
            gap = float(p.get('gap', self.pitch))
            level = outline.buffer(-gap, 16)
            n_levels = 0
            while not level.is_empty and n_levels < 60:
                for ring in _rings(level):
                    if len(ring) < 3:
                        continue
                    q = self._course(g, occ, ring, True, sid)
                    occ.add(q)
                    out.append(q)
                level = level.buffer(-gap, 16)
                n_levels += 1
            extra = _residual(outline.buffer(-0.45 * gap), occ, gap)
            if len(extra):
                out.append(extra)
                self._note(sid, f'{len(extra)} stones complete the core where rows left white wider than the fill spacing')
            self._note(sid, f'contour rows: {n_levels} inset levels at {gap:.2f} mm inside the outline')
            kind, cons = 'fill', 'contour_rows'
        pts = np.vstack(out) if out else np.zeros((0, 2))
        self._stamp(g, '', pts, kind, cons)

    # ------------------------------------------------------------------ solid fills along the designer's rows
    def _field(self, g, m):
        """Row direction at any board point, from the tangents of the region's own source courses (doubled-angle
        average of the nearest stations, so a row has no head or tail). None where no course is near or where
        the directions disagree (a crossing): rows stop there."""
        P, D = [], []
        for c in m['courses']:
            idx = c['indices']
            if len(idx) < 2:
                continue
            X = self._board_pts(g, idx)
            T = (np.roll(X, -1, 0) - np.roll(X, 1, 0)) if (c['closed'] and len(X) >= 3) else np.gradient(X, axis=0)
            P.append(X)
            D.append(T / (np.hypot(*T.T)[:, None] + 1e-12))
        if not P:
            return None
        P, D = np.vstack(P), np.vstack(D)
        Z = np.exp(2j * np.arctan2(D[:, 1], D[:, 0]))
        tree = cKDTree(P)
        sig = 0.8 * self.src.pitch * self.s
        kk = min(8, len(P))

        def f(X):
            X = np.asarray(X, float).reshape(-1, 2)
            d, k = tree.query(X, k=kk, distance_upper_bound=3.0 * sig)
            d, k = d.reshape(len(X), kk), k.reshape(len(X), kk)
            ok = np.isfinite(d)
            w = np.where(ok, np.exp(-(np.where(ok, d, 0) / sig) ** 2), 0.0)
            z = np.sum(w * Z[np.where(ok, k, 0)], axis=1)
            good = np.abs(z) >= 0.25 * np.maximum(w.sum(1), 1e-12)
            good &= ok.any(1)
            a = np.angle(z) / 2
            out = np.c_[np.cos(a), np.sin(a)]
            out[~good] = np.nan
            return out

        return f

    def _flow_fill(self, g, m, p, outline, occ):
        """One solid fill for a shape whose source rows run in several directions. Rows are grown stone by stone
        along the source's row directions (so columns stay columns and arching rows keep their arch), each new
        row seeded one staggered row-step beside a finished one (evenly spaced streamlines). Rows stop where
        the direction turns sharply (a seam: herringbone halves meet there) or
        where neighbours leave no legal station. Holes wider than the fill spacing are closed only by stones
        that join existing neighbours (no orphan dots)."""
        from shapely import contains_xy
        sid = m['id']
        field = self._field(g, m)
        if field is None:
            self._note(sid, 'no row directions inside the shape: left empty')
            return []
        gap = float(p.get('gap', self.pitch))
        # fill floor: fills may spread dynamically within 3.9-4.2; a recipe setting
        floor = float(p.get('floor', self.floor))
        occ.floor = floor
        # row step of a staggered fill: neighbouring rows' stones a little above the floor apart
        sep = float(np.sqrt(max((floor + 0.1) ** 2 - (gap / 2) ** 2, (0.8 * gap) ** 2)))
        pmax = max(gap + 0.2, config.PITCH_MAX)
        CH = np.arange(floor + 0.01, pmax + 1e-9, 0.05)
        LAT = np.linspace(-0.6, 0.6, 9)
        CHg, LATg = [a.ravel() for a in np.meshgrid(CH, LAT, indexing='ij')]
        # a station prefers the field line and the fill spacing, and sits snug against the neighbouring row
        # (stones fall into the stagger slots instead of the row drifting away from its neighbour)
        base_cost = LATg ** 2 + 0.6 * (CHg - gap) ** 2
        snug_at = floor + 0.15
        area = outline.buffer(-0.6, 16) if m.get('outline') else outline.buffer(0.3, 16)
        if area.is_empty:
            return []
        cos_turn = np.cos(np.radians(32))
        OFF = np.array([[a, b] for a in np.linspace(-0.45, 0.45, 7) for b in np.linspace(-0.45, 0.45, 7)])
        OFF = OFF[np.argsort(np.hypot(*OFF.T))]

        def inside(X):
            X = np.asarray(X, float).reshape(-1, 2)
            return contains_xy(area, X[:, 0], X[:, 1])

        def walk(x, d, mine):
            out = []
            mine = [np.asarray(v, float) for v in mine]
            for _ in range(600):
                fm = field(x + 0.5 * gap * d)[0]
                if not np.isfinite(fm[0]):
                    break
                if fm @ d < 0:
                    fm = -fm
                if fm @ d < cos_turn:
                    break
                nrm = np.array([-fm[1], fm[0]])
                C = x + CHg[:, None] * fm + LATg[:, None] * nrm
                dist = occ.dist(C)
                ok = inside(C) & (dist >= floor) & occ.inside(C)
                M = np.asarray(mine[-12:])
                ok &= np.min(np.hypot(C[:, None, 0] - M[None, :, 0], C[:, None, 1] - M[None, :, 1]), axis=1) \
                    >= floor - 1e-9
                if not ok.any():
                    break
                cost = base_cost + 0.4 * np.clip(dist - snug_at, 0, 1.5)
                k = int(np.argmin(np.where(ok, cost, np.inf)))
                nxt = C[k]
                d = (nxt - x) / np.hypot(*(nxt - x))
                x = nxt
                out.append(nxt)
                mine.append(nxt)
            return out

        rows = []

        def slot(c):
            """the legal position nearest a wanted seed point (within 0.45 mm), or None"""
            C = c + OFF
            ok = inside(C) & occ.legal(C)
            return C[int(np.flatnonzero(ok)[0])] if ok.any() else None

        def snug(row):
            """a stub of 1-2 stones is kept only where it sits snug among at least three placed stones (a wedge
            between rows that drift apart), never as an orphan"""
            for x in row:
                nb = 0
                if occ.dyn_tree is not None:
                    nb += len(occ.dyn_tree.query_ball_point(x, gap + 0.6))
                if occ.base_tree is not None:
                    nb += len(occ.base_tree.query_ball_point(x, gap + 0.6))
                if nb < 3:
                    return False
            return True

        def seed(c, hint, min_len):
            c = slot(np.asarray(c, float))
            if c is None:
                return None
            f0 = field(c)[0]
            if not np.isfinite(f0[0]):
                return None
            if hint is not None and f0 @ hint < 0:
                f0 = -f0
            fwd = walk(c, f0, [c])
            bwd = walk(c, -f0, [c] + fwd)
            row = np.array(bwd[::-1] + [c] + fwd)
            row = row[~occ.self_images_clash(row)]
            if len(row) < min_len:
                return None
            if len(row) < 3 and not snug(row):
                return None
            occ.add(row)
            rows.append(row)
            return row

        # grid of the fill area: start points and hole finding
        minx, miny, maxx, maxy = area.bounds
        xs, ys = np.arange(minx, maxx + 0.7, 0.7), np.arange(miny, maxy + 0.7, 0.7)
        Xg, Yg = np.meshgrid(xs, ys)
        grid = np.c_[Xg.ravel(), Yg.ravel()]
        grid = grid[inside(grid)]
        if not len(grid):
            return []
        depth = cKDTree(np.vstack([_dense(r, 0.5) for r in _rings(area)])).query(grid)[0]

        def spread(row, min_len):
            queue = [row]
            while queue:
                r = queue.pop(0)
                T = np.gradient(r, axis=0) if len(r) > 1 else field(r)
                T = T / (np.hypot(*T.T)[:, None] + 1e-12)
                for x, t in zip(r, T):
                    nrm = np.array([-t[1], t[0]])
                    for side in (1, -1):
                        for stag in (0.5, -0.5):
                            got = seed(x + side * sep * nrm + stag * gap * t, t, min_len)
                            if got is not None:
                                queue.append(got)
                                break

        # rows are spaced from the outline inwards (outline to outline), so any misfit lands in
        # the middle of the fill, never as a white channel along the edge
        from shapely.geometry import LineString
        for ring in _rings(outline):
            if len(ring) < 3:
                continue
            line = LineString(np.vstack([ring, ring[:1]]))
            edge = None
            if m.get('outline') and occ.base is not None and len(occ.base):
                dense = _dense(ring, 0.3)
                dd, at = cKDTree(dense).query(occ.base)
                sel = dd < 1.2
                if sel.sum() >= 3:
                    edge = occ.base[sel][np.argsort(at[sel])]       # outline stones in order along the ring
            if edge is not None:
                spread(edge, 3)
                continue
            # no outline course in the source: the row ends make the edge, so rows start on it
            for x in np.array([line.interpolate(t).coords[0] for t in np.arange(0, line.length, gap)]):
                r = seed(x, None, 3)
                if r is not None:
                    spread(r, 3)
        n_starts = 0
        for _ in range(40):
            free = occ.dist(grid)
            score = np.where(free >= 2.0 * sep, depth + 0.01 * free, -1)
            k = int(np.argmax(score))
            if score[k] < 0:
                break
            r = seed(grid[k], None, 3)
            if r is None:
                grid = np.delete(grid, k, 0)
                depth = np.delete(depth, k, 0)
                if not len(grid):
                    break
                continue
            n_starts += 1
            spread(r, 3)
        # wedges: where rows drift apart the room between them holds only a stub; fill it with stubs that sit snug
        n_long = len(rows)
        for r in list(rows):
            spread(r, STUB_MIN)
        stubs = len(rows) - n_long
        n = sum(len(r) for r in rows)
        F = np.vstack(rows) if rows else np.zeros((0, 2))
        # dynamic spread (vary the minimum gap for a proper dynamic spread): where rows meet
        # the outline or each other at a misfit, a white channel too narrow for a row is left; put a stone in it
        # and push the fill stones round it apart (outline and everything else fixed, each fill stone moves at
        # most max_move, floor kept). An insert that cannot be made legal is taken out again.
        F, added, moved = _spread_fill(rows, occ, inside, grid, floor, gap, hole_at=HOLE_AT)
        short = sum(1 for r in rows if len(r) <= 3)
        self._note(sid, f'solid fill: {len(rows)} rows ({n} stones) grown along the source row directions, '
                        f'{sep:.2f} mm row step at {gap:.2f} mm spacing'
                        + (f'; dynamic spread: rows moved sideways up to {moved:.1f} mm to share the white evenly'
                           if moved > 0.05 else '')
                        + (f'; {stubs} stubs fill wedges where rows drift apart' if stubs else '')
                        + (f'; {added} stones close holes between rows' if added else '')
                        + (f'; fill floor {floor:.2f} mm (owner ruling 2026-10-25: fills may spread within 3.9-4.2)'
                           if floor < self.floor - 1e-9 else '')
                        + (f'; {short} short rows (3 stones) where the shape narrows' if short else ''))
        return [F]

    def _lattice(self, g, m, outline, occ):
        b = np.asarray(m['basis'], float)
        step = np.hypot(*b[0])
        L = (b / step * self.pitch) @ self.R.T          # board-frame basis at board pitch
        o = G.apply(self.A, np.asarray(m['origin'])[None])[0]
        area = outline.buffer(0.15 * self.pitch)
        minx, miny, maxx, maxy = area.bounds
        span = int(np.ceil(max(maxx - minx, maxy - miny) / self.pitch)) + 4
        ii, jj = np.meshgrid(np.arange(-span, span + 1), np.arange(-span, span + 1))
        cand = o + ii.reshape(-1, 1) * L[0] + jj.reshape(-1, 1) * L[1]
        centre = np.array([(minx + maxx) / 2, (miny + maxy) / 2])
        # recentre the lattice index range on the region
        k = np.linalg.solve(L.T, centre - o)
        cand = cand + np.round(k[0]) * L[0] + np.round(k[1]) * L[1]
        from shapely import contains_xy
        cand = cand[contains_xy(area, cand[:, 0], cand[:, 1])]
        if not len(cand):
            return []
        ok = occ.legal(cand)
        cand = cand[ok]
        clash = occ.self_images_clash(cand)
        cand = cand[~clash]
        self._note(m['id'], f'lattice re-pitched to {self.pitch} mm in the source orientation')
        return [cand]


# ---------------------------------------------------------------------- band geometry
def _length(P):
    P = np.asarray(P, float)
    return float(np.sum(np.hypot(*np.diff(P, axis=0).T))) if len(P) > 1 else 0.0


def _resample(P, n):
    P = np.asarray(P, float)
    if len(P) == 1:
        return np.repeat(P, n, axis=0)
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    t = np.linspace(0, L[-1], n)
    return np.c_[np.interp(t, L, P[:, 0]), np.interp(t, L, P[:, 1])]


def _orient(rows):
    out = [np.asarray(rows[0], float)]
    for r in rows[1:]:
        r = np.asarray(r, float)
        prev = out[-1]
        same = np.hypot(*(r[0] - prev[0])) + np.hypot(*(r[-1] - prev[-1]))
        flip = np.hypot(*(r[0] - prev[-1])) + np.hypot(*(r[-1] - prev[0]))
        out.append(r[::-1] if flip < same else r)
    return out


def _blend(rows, k2):
    """k2 rows at evenly spaced ranks between the traced source rows (normalised arclength), the 618 method.
    k2 == len(rows) returns the source rows themselves."""
    K = len(rows)
    n = max(60, int(max(len(r) for r in rows) * 6))
    R = np.array([_resample(r, n) for r in rows])
    if k2 == K:
        return [rr for rr in R]
    ranks = np.linspace(0, K - 1, k2) if k2 > 1 else np.array([(K - 1) / 2])
    out = []
    for r in ranks:
        lo, hi = int(np.floor(r)), int(np.ceil(r))
        m = r - lo
        out.append(R[lo] * (1 - m) + R[hi] * m)
    return out


def _push_apart(rows, gap, pitch=4.1, src_pitch_on_board=None, iters=3, anchor=None):
    """From the middle row outwards, push each row away from its inner neighbour where the two run closer than
    the required gap. The gap is local: where the source rows are packed (no white between them) it is ``gap``
    (staggered rows); where the source shows white between the rows, that white is kept (up to 1.25 pitch).
    Where rows converge to a point (a fan apex) they are not pushed: the later row ends there instead.
    anchor='first' / 'last' keeps that edge row fixed (a seam with a neighbouring band) and pushes away from it.
    Returns the rows and the largest displacement of an edge row (how much the band opened)."""
    rows = [np.array(r, float) for r in rows]
    k2 = len(rows)
    if k2 < 2:
        return rows, 0.0
    orig = [r.copy() for r in rows]
    if anchor == 'first':
        order = [(j, j - 1) for j in range(1, k2)]
    elif anchor == 'last':
        order = [(j, j + 1) for j in range(k2 - 2, -1, -1)]
    else:
        mid = (k2 - 1) // 2
        order = [(j, j - 1) for j in range(mid + 1, k2)] + [(j, j + 1) for j in range(mid - 1, -1, -1)]
    req_all = {}
    for j, ref in order:
        rr0 = _resample(orig[ref], max(200, 4 * len(orig[ref])))
        d0 = cKDTree(rr0).query(orig[j])[0]
        if src_pitch_on_board:
            rho = d0 / src_pitch_on_board          # source spacing in source pitches
            req = np.where(rho < 1.15, gap, np.minimum(rho, 1.25) * pitch)
            req = np.maximum(req, gap)
        else:
            req = np.full(len(d0), gap)
        req_all[j] = (req, d0)
    for j, ref in order:
        r = rows[j]
        req, d0 = req_all[j]
        for _ in range(iters):
            rr = _resample(rows[ref], max(200, 4 * len(rows[ref])))
            d, idx = cKDTree(rr).query(r)
            need = np.clip(req - d, 0, None)
            need[d0 < 0.45 * gap] = 0.0
            if need.max() < 0.02:
                break
            away = (r - rr[idx]) / np.maximum(d, 1e-9)[:, None]
            disp = need[:, None] * away
            disp = gaussian_filter1d(disp, max(1.0, len(r) / 40), axis=0, mode='nearest')
            r = r + disp
        rows[j] = r
    widen = 0.0
    for j in (0, k2 - 1):
        widen = max(widen, float(np.max(np.hypot(*(rows[j] - orig[j]).T))))
    return rows, widen


# ---------------------------------------------------------------------- region helpers
def _rings(geom):
    polys = [geom] if isinstance(geom, Polygon) else list(getattr(geom, 'geoms', []))
    out = []
    for pg in polys:
        if not isinstance(pg, Polygon) or pg.is_empty or pg.area < 1.0:
            continue
        out.append(np.asarray(pg.exterior.coords)[:-1])
        for h in pg.interiors:
            out.append(np.asarray(h.coords)[:-1])
    return out


def _dense(ring, step):
    """points every ``step`` mm along a closed ring, in order"""
    R = np.vstack([ring, ring[:1]])
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(R, axis=0).T))]
    t = np.arange(0, L[-1], step)
    return np.c_[np.interp(t, L, R[:, 0]), np.interp(t, L, R[:, 1])]


def _side_gaps(rows, fixed, floor, gap, reach=9.0):
    """For every stone of every row: distance to the nearest stone of another row (or a fixed stone) on each side
    of its row, measured inside a cone round the row normal. A side with nothing in reach counts as neutral."""
    allF = np.vstack(rows)
    rid = np.concatenate([np.full(len(r), k) for k, r in enumerate(rows)])
    pts = np.vstack([allF, fixed]) if len(fixed) else allF
    lab = np.r_[rid, np.full(len(fixed), -1)]
    tree = cKDTree(pts)
    out = []
    for k, r in enumerate(rows):
        T = np.gradient(r, axis=0) if len(r) > 1 else np.array([[1.0, 0.0]])
        T = T / (np.hypot(*T.T)[:, None] + 1e-12)
        N = np.c_[-T[:, 1], T[:, 0]]
        dp = np.full(len(r), gap)
        dm = np.full(len(r), gap)
        for i, (x, t, nn) in enumerate(zip(r, T, N)):
            nb = [j for j in tree.query_ball_point(x, reach) if lab[j] != k]
            if not nb:
                continue
            V = pts[nb] - x
            s = V @ nn
            lat = np.abs(V @ t)
            d = np.hypot(*V.T)
            cone = lat <= 0.75 * np.abs(s) + 0.55 * gap
            pos, neg = cone & (s > 0.3), cone & (s < -0.3)
            if pos.any():
                dp[i] = d[pos].min()
            if neg.any():
                dm[i] = d[neg].min()
        out.append((N, dp, dm))
    return out


def _spread_fill(rows, occ, inside, grid, floor, gap, max_move=1.5, iters=14, hole_at=None):
    """Dynamic spread of a row fill: each row moves sideways (smoothly along its length) toward its wider side,
    so the white between rows is shared evenly and no channel is left against the outline. Fixed stones (the
    outline and everything placed before) never move; a stone that would come under the floor or leave the fill
    area keeps its last legal position. Then holes still wider than the spacing get a stone only where it joins
    two neighbours (no orphan dots). Returns (stones, stones added, largest move)."""
    rows = [np.array(r, float) for r in rows if len(r)]
    if not rows:
        return np.zeros((0, 2)), 0, 0.0
    fixed = occ.base if occ.base is not None else np.zeros((0, 2))
    orig = [r.copy() for r in rows]
    for _ in range(iters):
        sides = _side_gaps(rows, fixed, floor, gap)
        cand = []
        for r, r0, (N, dp, dm) in zip(rows, orig, sides):
            want = 0.45 * (dp - dm) / 2
            want = gaussian_filter1d(want, 1.2, mode='nearest') if len(r) > 2 else want
            nr = r + want[:, None] * N
            off = nr - r0
            big = np.hypot(*off.T)
            scale = np.minimum(1.0, max_move / np.maximum(big, 1e-9))
            cand.append(r0 + off * scale[:, None])
        C = np.vstack(cand)
        P = np.vstack(rows)
        imgs = [G.apply(M, C) for M in occ.images]
        ok = inside(C)
        if len(fixed):
            ok &= cKDTree(fixed).query(C)[0] >= floor
        tree = cKDTree(np.vstack([C] + imgs))
        for a, b in tree.query_pairs(floor - 1e-6):
            n = len(C)
            for j in (a, b):
                if j < n:
                    ok[j] = False
        newP = np.where(ok[:, None], C, P)
        # a reverted stone may now clash with a moved neighbour: revert those neighbours too, until none clash
        # (the previous positions were legal, so this always ends)
        for _ in range(len(P) + 1):
            tree = cKDTree(np.vstack([newP] + [G.apply(M, newP) for M in occ.images]))
            bad = set()
            for a, b in tree.query_pairs(floor - 1e-6):
                for j in (a, b):
                    if j < len(newP):
                        bad.add(j)
            if not bad:
                break
            bad = np.array(sorted(bad))
            newP[bad] = P[bad]
        step = float(np.max(np.hypot(*(newP - P).T))) if len(P) else 0.0
        k = 0
        for i, r in enumerate(rows):
            rows[i] = newP[k:k + len(r)]
            k += len(r)
        if step < 0.03:
            break
    F = np.vstack(rows)
    moved = float(np.max(np.hypot(*(F - np.vstack(orig)).T)))
    # holes still wider than the spacing: one stone, only where it joins two neighbours
    work = G.Occupancy(fixed, occ.images, occ.transforms, occ.board, floor)
    work.add(F)
    extra = []
    g = grid.copy()
    free = work.dist(g)
    for _ in range(300):
        if not len(g):
            break
        k = int(np.argmax(free))
        if free[k] < (gap + 0.25 if hole_at is None else hole_at):
            break
        x = g[k]
        nb = len(work.dyn_tree.query_ball_point(x, gap + 0.7)) + \
            (len(work.base_tree.query_ball_point(x, gap + 0.7)) if work.base_tree is not None else 0)
        if nb < 2 or not work.inside(x[None]).all() or work.self_images_clash(x[None]).any() \
                or work.dist(x[None])[0] < floor:
            free[k] = 0.0
            continue
        work.add(x[None])
        extra.append(x)
        for Y in [x[None]] + [G.apply(M, x[None]) for M in occ.images]:
            free = np.minimum(free, np.hypot(*(g - Y[0]).T))
    if extra:
        F = np.vstack([F, np.array(extra)])
    return F, len(extra), moved


def _residual(area, occ, gap, step=0.5, limit=400):
    """Stones where the rows left white wider than the fill spacing (snug completion, never in designed white:
    only inside the fill area)."""
    if area.is_empty:
        return np.zeros((0, 2))
    from shapely import contains_xy
    minx, miny, maxx, maxy = area.bounds
    xs = np.arange(minx, maxx + step, step)
    ys = np.arange(miny, maxy + step, step)
    X, Y = np.meshgrid(xs, ys)
    cand = np.c_[X.ravel(), Y.ravel()]
    cand = cand[contains_xy(area, cand[:, 0], cand[:, 1])]
    if not len(cand):
        return np.zeros((0, 2))
    added = []
    d = occ.dist(cand)
    for _ in range(limit):
        k = int(np.argmax(d))
        if d[k] < gap * 0.98:
            break
        x = cand[k]
        if not occ.inside(x[None]).all() or occ.self_images_clash(x[None]).any():
            d[k] = 0
            continue
        added.append(x)
        occ.add(x[None])
        d = np.minimum(d, np.hypot(*(cand - x).T))
    return np.array(added).reshape(-1, 2)


def build(src, reading, plan, log=print):
    return Builder(src, reading, plan, log).run()
