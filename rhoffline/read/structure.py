"""Structures: the designer's elements, read from the traced courses, with exact stone ownership.

Kinds (each source stone is owned by exactly one structure):

- ``unit``   small rigid element: an isolated small piece, or concentric rings round one centre (disc, rosette,
             ring-and-dot). Rebuilt at true size where it fits (accepted-board lesson: units keep true size).
- ``region`` a packed 2-D area that is a shape of its own (its courses stay inside it). Construction is read:
             ``contour_rows`` (closed nested rows: the owner's default fill), ``lattice`` (the source is a grid) or
             ``flow_rows`` (a solid shape filled with open rows running in several directions, e.g. columns meeting
             arching rows, or herringbone halves meeting at a spine: rebuilt as one fill along the source's row
             directions, never as separately thinned row families).
- ``band``   an ordered family of side-by-side courses (rails, rows of a band, nested arcs, fan rays). Rebuilt by
             rank interpolation between the traced source courses with a minimum row gap (618 / WB 042 method),
             keeping as many rows as the width supports.
- ``line``   one open or closed course, re-pitched along its smoothed path.
- ``dot``    a single stone that belongs to no course.

Order matters and follows the designer's hierarchy: units, then shapes (regions), then row families, then lines.
"""
from collections import Counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

SMALL_PIECE = 24          # a separate piece this small is always one unit
COMPACT_PIECE = (60, 9.0) # ...and up to this many stones when it spans at most this many pitches
UNIT_MAX_R = 4.5          # concentric unit outer radius, in source pitches
REGION_MIN = 20           # stones in a packed region
SOLID_MIN = 0.72          # flow_rows needs a solid fill (stones per area against a staggered packing)
CORE_LINK = 1.25         # packed stones join one region only when this close: a white groove between petals splits it


def _angles_gap(vecs):
    a = np.sort(np.arctan2(vecs[:, 1], vecs[:, 0]))
    gaps = np.diff(np.r_[a, a[0] + 2 * np.pi])
    return gaps.max()


def _course_info(Q, idx):
    pts = Q[idx]
    cen = pts.mean(0)
    r = np.hypot(*(pts - cen).T)
    mr = float(r.mean())
    return cen, mr, float(r.std() / mr) if mr > 0 else 1.0


def region_polygon(pts, pitch, disc=0.62):
    """Shape covered by stones: union of discs that closes the packing interstices, smoothed.
    Interior white openings wider than about a stone stay as holes."""
    geom = unary_union([Point(p).buffer(disc * pitch, 12) for p in pts])
    geom = geom.buffer(0.3 * pitch, 12).buffer(-0.3 * pitch, 12)
    polys = [geom] if isinstance(geom, Polygon) else list(getattr(geom, 'geoms', []))
    out = []
    for g in polys:
        holes = [h for h in g.interiors if Polygon(h).area > (1.3 * pitch) ** 2]
        out.append(Polygon(g.exterior, holes))
    out = [p.simplify(0.03 * pitch) for p in out]           # well under a tenth of a stone; keeps buffering fast
    out = [p if p.is_valid else p.buffer(0) for p in out]
    return out[0] if len(out) == 1 else unary_union(out)


def _lattice_coherence(pts, pitch):
    pairs = cKDTree(pts).query_pairs(1.2 * pitch, output_type='ndarray')
    if len(pairs) < 20:
        return 0.0, 0.0
    v = pts[pairs[:, 1]] - pts[pairs[:, 0]]
    th = np.arctan2(v[:, 1], v[:, 0])
    return float(abs(np.mean(np.exp(6j * th)))), float(abs(np.mean(np.exp(4j * th))))


def _lattice_basis(pts, pitch, fold):
    pairs = cKDTree(pts).query_pairs(1.2 * pitch, output_type='ndarray')
    v = pts[pairs[:, 1]] - pts[pairs[:, 0]]
    th = np.arctan2(v[:, 1], v[:, 0])
    base = np.angle(np.mean(np.exp(1j * fold * th))) / fold
    step = float(np.median(np.hypot(*v.T)))
    a2 = base + (np.pi / 3 if fold == 6 else np.pi / 2)
    return [[step * np.cos(base), step * np.sin(base)], [step * np.cos(a2), step * np.sin(a2)]], step


def _runs(course, free):
    """maximal runs of a course over stones still free (closed courses wrap)."""
    idx = course['indices']
    mask = np.array([free[i] for i in idx])
    if mask.all():
        return [(list(idx), course['closed'])]
    if not mask.any():
        return []
    if course['closed']:
        k = int(np.flatnonzero(~mask)[0])
        idx = idx[k:] + idx[:k]
        mask = np.r_[mask[k:], mask[:k]]
    out, cur = [], []
    for i, m in zip(idx, mask):
        if m:
            cur.append(i)
        elif cur:
            out.append((cur, False))
            cur = []
    if cur:
        out.append((cur, False))
    return out


def signed_offsets(ref, pts):
    """signed normal offset and arclength position of points against a reference polyline"""
    seg = np.diff(ref, axis=0)
    L = np.r_[0, np.cumsum(np.hypot(*seg.T))]
    best = np.full(len(pts), np.inf)
    off = np.zeros(len(pts))
    pos = np.zeros(len(pts))
    for k in range(len(seg)):
        a, d = ref[k], seg[k]
        ll = max(float(np.dot(d, d)), 1e-12)
        t = np.clip(((pts - a) @ d) / ll, 0, 1)
        proj = a + t[:, None] * d
        dist = np.hypot(*(pts - proj).T)
        better = dist < best - 1e-12
        best[better] = dist[better]
        cross = d[0] * (pts[:, 1] - a[1]) - d[1] * (pts[:, 0] - a[0])
        off[better] = np.where(cross[better] >= 0, 1.0, -1.0) * dist[better]
        pos[better] = L[k] + t[better] * np.sqrt(ll)
    return off, pos


def _tangents(pts):
    if len(pts) < 2:
        return np.array([[1.0, 0.0]])
    t = np.gradient(pts, axis=0)
    return t / (np.hypot(*t.T)[:, None] + 1e-12)


def row_families(Q, runs, pitch, max_gap=3.2):
    """Ordered families of side-by-side courses. runs: list of index lists (open). Returns list of families,
    each a list of run numbers ordered across the family, plus the median row spacing per family."""
    m = len(runs)
    if m < 2:
        return []
    ids = np.concatenate([np.full(len(r), k) for k, r in enumerate(runs)])
    pts = np.concatenate([Q[r] for r in runs])
    tan = np.concatenate([_tangents(Q[r]) for r in runs])
    nrm = np.c_[-tan[:, 1], tan[:, 0]]
    tree = cKDTree(pts)
    cos_side = np.cos(np.radians(40))
    cos_par = np.cos(np.radians(30))
    seen = {}                  # (run, side) -> Counter of neighbour runs, and their distances
    start = 0
    for k, r in enumerate(runs):
        sl = slice(start, start + len(r))
        start += len(r)
        P0, N0, T0 = pts[sl], nrm[sl], tan[sl]
        cands = tree.query_ball_point(P0, max_gap * pitch)
        for side in (1, -1):
            hits, dists = Counter(), {}
            for q, lst in enumerate(cands):
                best = None
                for j in lst:
                    if ids[j] == k:
                        continue
                    d = pts[j] - P0[q]
                    dist = float(np.hypot(*d))
                    if dist < 0.5 * pitch:
                        continue
                    if side * float(d @ N0[q]) / dist < cos_side:
                        continue
                    if abs(float(tan[j] @ T0[q])) < cos_par:
                        continue
                    if best is None or dist < best[0]:
                        best = (dist, int(ids[j]))
                if best:
                    hits[best[1]] += 1
                    dists.setdefault(best[1], []).append(best[0])
            seen[(k, side)] = (hits, dists)
    # an edge needs both rows to run beside each other over most of their length
    cand_edges = {}
    for (k, side), (hits, dists) in seen.items():
        for b, c in hits.items():
            fa = c / len(runs[k])
            back = max(seen[(b, s2)][0].get(k, 0) for s2 in (1, -1)) / len(runs[b])
            score = min(fa, back)
            if c >= 3 and score >= 0.45:
                key = (k, side)
                if key not in cand_edges or score > cand_edges[key][1]:
                    cand_edges[key] = (b, score, float(np.median(dists[b])))
    edges = {}
    for (k, side), (b, score, dist) in cand_edges.items():
        # mutual: b's best on some side is k
        if any(cand_edges.get((b, s2), (None,))[0] == k for s2 in (1, -1)):
            edges[(min(k, b), max(k, b))] = dist
    if not edges:
        return []
    e = np.array(sorted(edges))
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(m, m))
    _, lab = connected_components(g, directed=False)
    fams = []
    for comp in range(lab.max() + 1):
        mem = [int(k) for k in np.flatnonzero(lab == comp)]
        if len(mem) < 2:
            continue
        spac = [d for (a, b), d in edges.items() if a in mem]
        fams.append((mem, float(np.median(spac)) if spac else pitch))
    return fams


def read_piece(Q, courses, pitch, log=print):
    """Structures of one piece master. Q: (n,2) piece stones (source mm); courses: traced over Q (local ids)."""
    n = len(Q)
    free = np.ones(n, bool)
    structures = []

    def add(kind, construction, stones, **kw):
        stones = [int(i) for i in stones]
        assert free[stones].all(), 'stone owned twice'
        free[stones] = False
        s = {'kind': kind, 'construction': construction, 'stones': stones}
        s.update(kw)
        structures.append(s)
        return s

    # 1. a small separate piece is one unit
    span = float(np.max(np.ptp(Q, axis=0))) if n > 1 else 0.0
    if n <= SMALL_PIECE or (n <= COMPACT_PIECE[0] and span <= COMPACT_PIECE[1] * pitch):
        add('unit', 'cluster', range(n), centre=Q.mean(0).tolist(), hollow=False,
            courses=[{'indices': c['indices'], 'closed': c['closed']} for c in courses])
        return structures

    # 2. concentric units: round closed courses nested round one centre (+ an optional centre stone)
    rings = []
    for c in courses:
        if c['closed'] and len(c['indices']) >= 4:
            cen, mr, rnd = _course_info(Q, c['indices'])
            if rnd < 0.22 and mr <= UNIT_MAX_R * pitch:
                rings.append((mr, cen, c))
    rings.sort(key=lambda t: t[0])
    groups = []
    for mr, cen, c in rings:
        for g in groups:
            if np.hypot(*(g['centre'] - cen)) < 0.6 * pitch and mr > g['radii'][-1] + 0.5 * pitch:
                g['rings'].append(c)
                g['radii'].append(mr)
                break
        else:
            groups.append({'centre': cen, 'rings': [c], 'radii': [mr]})
    singles = [c for c in courses if len(c['indices']) == 1]
    for g in groups:
        centre_stone = [c for c in singles if np.hypot(*(Q[c['indices'][0]] - g['centre'])) < 0.6 * pitch]
        nring = len(g['rings'])
        if not (nring >= 2 or centre_stone or len(g['rings'][0]['indices']) <= 16):
            continue
        stones = [i for c in g['rings'] for i in c['indices']] + [i for c in centre_stone[:1] for i in c['indices']]
        outer = max(g['radii'])
        inside = np.flatnonzero(np.hypot(*(Q - g['centre']).T) < outer + 0.3 * pitch)
        if len(set(inside.tolist()) - set(stones)) > 0.25 * len(stones) or not free[stones].all():
            continue
        add('unit', 'rings', stones, centre=g['centre'].tolist(), radii=[float(r) for r in g['radii']],
            hollow=not centre_stone,
            courses=[{'indices': c['indices'], 'closed': True} for c in g['rings']] +
                    [{'indices': c['indices'], 'closed': False} for c in centre_stone[:1]])

    # 3. packed regions that are shapes of their own (their courses stay inside)
    course_of = np.full(n, -1)
    for k, c in enumerate(courses):
        course_of[c['indices']] = k
    rem = np.flatnonzero(free)
    if len(rem) >= REGION_MIN:
        rtree = cKDTree(Q[rem])
        nb = rtree.query_ball_point(Q[rem], 1.5 * pitch)
        packed = np.zeros(len(rem), bool)
        for k, lst in enumerate(nb):
            others = [j for j in lst if j != k]
            if len(others) >= 6 and _angles_gap(Q[rem[others]] - Q[rem[k]]) <= np.radians(100):
                packed[k] = True
        pk = np.flatnonzero(packed)
        if len(pk) >= 6:
            sub = cKDTree(Q[rem[pk]]).query_pairs(CORE_LINK * pitch, output_type='ndarray')
            mm = len(pk)
            g = coo_matrix((np.ones(len(sub)), (sub[:, 0], sub[:, 1])), shape=(mm, mm)) if len(sub) else \
                coo_matrix((mm, mm))
            _, lab = connected_components(g, directed=False)
            for comp in range(lab.max() + 1):
                core = rem[pk[lab == comp]]
                if len(core) < 6:
                    continue
                ring = set()
                for lst in rtree.query_ball_point(Q[core], 1.3 * pitch):
                    ring.update(int(rem[j]) for j in lst)
                members = sorted(set(core.tolist()) | {i for i in ring if free[i]})
                if len(members) < REGION_MIN:
                    continue
                _try_region(Q, courses, course_of, members, free, pitch, add)

        _absorb_tips(Q, courses, structures, free, pitch)

    # 4. families of side-by-side open courses; 5. lines and dots
    runs = [(idx, closed) for c in courses for idx, closed in _runs(c, free)]
    open_runs = [r for r in runs if not r[1] and len(r[0]) >= 3]
    fams = row_families(Q, [r[0] for r in open_runs], pitch)
    used = set()
    for mem, spacing in fams:
        members = [open_runs[k][0] for k in mem]
        _add_band(Q, members, spacing, add)
        used.update(mem)
    _mark_seams(Q, structures, pitch)
    for k, (idx, closed) in enumerate(runs):
        idx = [i for i in idx if free[i]]
        if not idx:
            continue
        if len(idx) == 1:
            add('dot', 'single', idx)
        else:
            add('line', 'outline' if closed else 'chain', idx, closed=bool(closed),
                courses=[{'indices': idx, 'closed': bool(closed)}])
    for i in np.flatnonzero(free):
        add('dot', 'single', [i])
    return structures


def _own(courses, course_of, members, free):
    """the parts of the courses that lie inside a member set, and how many course stones lie in / out"""
    mset = set(members)
    inside_n, outside_n = 0, 0
    own = []
    for k in set(course_of[members].tolist()):
        idx = courses[k]['indices']
        ins = [i for i in idx if i in mset]
        out = [i for i in idx if i not in mset and free[i]]
        inside_n += len(ins)
        outside_n += len(out)
        if ins:
            own.append({'indices': ins, 'closed': courses[k]['closed'] and not out and len(ins) == len(idx)})
    return own, inside_n, outside_n


def _with_hugging_courses(Q, courses, members, free, pitch):
    """members plus every free course that hugs them (at least 80 % of its stones within 1.3 pitch): the outline
    course a designer runs round a fill sits one layer outside the packed core"""
    tree = cKDTree(Q[members])
    mset = set(members)
    ext = list(members)
    for c in courses:
        idx = [i for i in c['indices'] if i not in mset and free[i]]
        if len(idx) < 4:
            continue
        d = tree.query(Q[idx])[0]
        if np.mean(d <= 1.3 * pitch) >= 0.8:
            ext.extend(idx)
            mset.update(idx)
    return sorted(set(ext))


def _try_region(Q, courses, course_of, members, free, pitch, add):
    own, inside_n, outside_n = _own(courses, course_of, members, free)
    if outside_n > 0.35 * inside_n:
        return None          # courses run through: a crossing of lines or part of a band, not a shape
    pts = Q[members]
    r6, r4 = _lattice_coherence(pts, pitch)
    closed_share = sum(len(c['indices']) for c in own if c['closed']) / max(1, inside_n)
    spacing = float(np.median(cKDTree(pts).query(pts, k=2)[0][:, 1]))
    poly = region_polygon(pts, pitch)
    kw = dict(polygon=_poly_to_list(poly), courses=own, spacing=spacing, coherence=[r6, r4])
    if len(pts) >= 30 and max(r6, r4) > 0.86:
        fold = 6 if r6 >= r4 else 4
        basis, _ = _lattice_basis(pts, pitch, fold)
        return add('region', 'lattice', members, fold=fold, basis=basis, origin=pts[0].tolist(), **kw)
    if closed_share >= 0.4:
        return add('region', 'contour_rows', members, **kw)
    # Open rows inside. One family of side-by-side rows is a band (618 / WB 042 method: rows blended by rank).
    # Several families meeting inside one solid shape (waist columns, arching end rows and side
    # arcs; herringbone halves meeting at a spine) is ONE solid fill: read per family it comes back as
    # separately thinned row sets with white between them. The fill keeps the designer's row directions.
    runs = [c['indices'] for c in own if len(c['indices']) >= 3]
    fams = row_families(Q, runs, pitch)
    biggest = max((sum(len(runs[k]) for k in mem) for mem, _ in fams), default=0)
    solid = _solidity(pts, poly, spacing)
    # A filled element is a shape plus its fill: the designer ran an outline course round it. A packed area of
    # several row families with no outline is a composition of row bands (WB 075's fan petals), read as bands.
    if len(pts) >= 60 and biggest < 0.6 * inside_n and solid >= SOLID_MIN:
        ext = _with_hugging_courses(Q, courses, members, free, pitch)
        own_x, _, _ = _own(courses, course_of, ext, free)
        poly_x = region_polygon(Q[ext], pitch)
        if _has_outline(Q, ext, own_x, poly_x, pitch) and _inner_white(Q[ext], poly_x, spacing) < WHITE_MAX:
            kw.update(polygon=_poly_to_list(poly_x), courses=own_x)
            return add('region', 'flow_rows', ext, outline=True, families=len(fams), solidity=solid, **kw)
    return None              # one row family inside, or no outline: read as bands and lines


TIP_MAX = 6               # a leftover run this short that touches a region belongs to it (a corner tip)


def _absorb_tips(Q, courses, structures, free, pitch):
    """Short leftover runs lying against a filled shape are its tips (shape corners): give each to the
    nearest region, so the shape keeps its full outline instead of losing its corners to stray chains and dots."""
    regions = [s for s in structures if s['kind'] == 'region']
    if not regions:
        return
    mem = np.concatenate([s['stones'] for s in regions])
    lab = np.concatenate([np.full(len(s['stones']), k) for k, s in enumerate(regions)])
    tree = cKDTree(Q[mem])
    gained = {}
    for c in courses:
        for idx, _ in _runs(c, free):
            if len(idx) > TIP_MAX:
                continue
            d, j = tree.query(Q[idx])
            if d.max() > 1.3 * pitch:
                continue
            k = Counter(lab[j].tolist()).most_common(1)[0][0]
            gained.setdefault(k, []).append(idx)
    for k, runs in gained.items():
        s = regions[k]
        add = [i for r in runs for i in r]
        free[add] = False
        s['stones'] = s['stones'] + [int(i) for i in add]
        s['courses'] = s['courses'] + [{'indices': [int(i) for i in r], 'closed': False} for r in runs]
        s['polygon'] = _poly_to_list(region_polygon(Q[s['stones']], pitch))
        s['tips'] = len(add)


WHITE_MAX = 1.0           # designed white inside a flow_rows shape, in spacing^2 (WB 075 petal channels: 3.3)


def _inner_white(pts, poly, spacing):
    """Area of the source's own white inside a shape (points farther than 0.75 spacing from every stone, away
    from the edge), in spacing^2. A channel between petals shows here; a solid fill has almost none
    (single digits per thousand square spacings in practice)."""
    from scipy.ndimage import label
    from shapely import contains_xy
    inner = poly.buffer(-0.35 * spacing)
    if inner.is_empty:
        return 0.0
    st = 0.25 * spacing
    minx, miny, maxx, maxy = inner.bounds
    X, Y = np.meshgrid(np.arange(minx, maxx + st, st), np.arange(miny, maxy + st, st))
    g = np.c_[X.ravel(), Y.ravel()]
    ins = contains_xy(inner, g[:, 0], g[:, 1])
    if not ins.any():
        return 0.0
    white = np.zeros(len(g), bool)
    white[ins] = cKDTree(pts).query(g[ins])[0] > 0.75 * spacing
    # only connected patches count (a channel); single spots where rows meet are no designed white
    lab, n = label(white.reshape(X.shape))
    if not n:
        return 0.0
    sizes = np.bincount(lab.ravel())[1:]
    return float(sizes[sizes >= 4].sum() * st * st / spacing ** 2)


def _solidity(pts, poly, spacing):
    """stones per area against a staggered (hex) packing at the measured spacing; about 1 for a solid fill,
    well below for lace or rows with white between them"""
    area = poly.area if poly is not None and not poly.is_empty else 0.0
    if area <= 0:
        return 0.0
    return float(len(pts) * spacing ** 2 * np.sqrt(3) / 2 / area)


def _has_outline(Q, members, own, poly, pitch):
    """True when the designer ran a course along the shape's edge (most stones on the edge belong to courses that
    stay on the edge). Then the board gets an outline course; otherwise the row ends make the edge."""
    edge = poly.boundary
    from shapely import distance as sdist, points as spoints
    d = sdist(edge, spoints(Q[members]))
    on_edge = {i for i, dd in zip(members, d) if dd < 0.9 * pitch}
    if not on_edge:
        return False
    along = 0
    for c in own:
        idx = c['indices']
        if len(idx) < 4:
            continue
        e = [i for i in idx if i in on_edge]
        if len(e) >= 0.7 * len(idx):
            along += len(e)
    return along >= 0.5 * len(on_edge)


def _mark_seams(Q, structures, pitch):
    """A band edge row that runs along another band is a seam (herringbone halves meeting at the spine, rows of
    one feather meeting the next): seam = [first row is a seam, last row is a seam]. The builder keeps a seam row
    where it is and lets the band open only on its free side, so neighbouring bands never squeeze each other."""
    bands = [s for s in structures if s['kind'] == 'band']
    if len(bands) < 2:
        return

    def axis(idx):
        P = Q[idx] - Q[idx].mean(0)
        w, v = np.linalg.eigh(P.T @ P)
        return v[:, -1]

    for k, b in enumerate(bands):
        owner = [(j, ci) for j, o in enumerate(bands) if j != k for ci, c in enumerate(o['courses'])
                 for _ in c['indices']]
        others = [i for j, o in enumerate(bands) if j != k for c in o['courses'] for i in c['indices']]
        if not others:
            continue
        tree = cKDTree(Q[others])
        seam = []
        for c in (b['courses'][0], b['courses'][-1]):
            d, jj = tree.query(Q[c['indices']])
            near = d <= 1.35 * pitch
            ok = False
            if np.mean(near) >= 0.5 and len(c['indices']) >= 3:
                j, ci = Counter(owner[t] for t in jj[near]).most_common(1)[0][0]
                other = bands[j]['courses'][ci]['indices']
                if len(other) >= 3:
                    ang = np.degrees(np.arccos(min(1.0, abs(float(axis(c['indices']) @ axis(other))))))
                    ok = 8.0 <= ang <= 70.0      # rows converging on a spine; parallel neighbours are no seam
            seam.append(bool(ok))
        b['seam'] = seam


def _add_band(Q, members, spacing, add):
    """members: list of index lists. Ordered across the family against the longest course."""
    members = sorted(members, key=lambda r: -len(r))
    ref = Q[members[0]]
    offs = [float(np.median(signed_offsets(ref, Q[idx])[0])) for idx in members]
    order = np.argsort(offs)
    rows = [members[k] for k in order]
    o = np.array(offs)[order]
    stones = [i for idx in rows for i in idx]
    add('band', 'rows', stones, courses=[{'indices': idx, 'closed': False} for idx in rows],
        offsets=o.tolist(), width=float(o[-1] - o[0]), spacing=spacing)


def _poly_to_list(geom):
    polys = [geom] if isinstance(geom, Polygon) else list(geom.geoms)
    return [{'exterior': np.asarray(p.exterior.coords).tolist(),
             'holes': [np.asarray(h.coords).tolist() for h in p.interiors]} for p in polys]


def list_to_poly(data):
    polys = [Polygon(d['exterior'], d['holes']) for d in data]
    polys = [p if p.is_valid else p.buffer(0) for p in polys]
    return unary_union(polys)
