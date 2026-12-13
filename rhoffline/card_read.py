"""Read a recovered card the way its maker built it: pieces, proved repeat classes, and each master's elements.

No colour or shape rule of any particular card is assumed:

  pieces   stones that touch (link 1.25 pitch)
  classes  pieces that are exact rigid copies (rotation, optional mirror, translation) proved one-to-one over every
           station with rhoffline.read.repeats.match (card tolerance 0.35 pitch: JPEG centres), colours compared
  elements each master is decomposed, outside in:
             chain  an open course found by stripping free ends (rays, fringes, open lines); ordered from its free end
             loop   a closed course: the boundary layer of what remains (union of 0.75-pitch discs, its outline)
             point  a lone stone left in the middle
           a loop about one pitch inside the loop around it is an OFFSET course of that loop (teardrop courses,
           ring stacks, lattice rings); otherwise it is SCALED with the layout (frame lines, band lines)
  symmetry the best vertical mirror axis and how many stones it explains
Every stone has exactly one owner (class, copy, element). Nothing here is a verdict.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union

from .read.repeats import match

LINK = 1.25          # pitches: stones closer than this touch
TOL = 0.35           # pitches: rigid-copy tolerance for JPEG-recovered centres
ULINK = 1.45         # pitches: link inside one unit (courses spread at tight turns)


def components(P, th):
    n = len(P)
    pairs = cKDTree(P).query_pairs(th, output_type='ndarray')
    if len(pairs) == 0:
        return n, np.arange(n)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)


def mirror_axis(P, lo=None, hi=None):
    """vertical mirror axis x0 maximising the stones within 0.25 pitch of their mirror"""
    tree = cKDTree(P)
    pitch = float(np.median(tree.query(P, k=2)[0][:, 1]))
    mid = (P[:, 0].min() + P[:, 0].max()) / 2
    best = None
    for x0 in np.arange(mid - 3 * pitch, mid + 3 * pitch, 0.05):
        m = P.copy()
        m[:, 0] = 2 * x0 - m[:, 0]
        d = tree.query(m)[0]
        score = np.median(d)
        if best is None or score < best[0]:
            best = (score, x0, d)
    _, x0, d = best
    return {'axis_x_px': float(x0), 'within_0p25_pitch': int(np.sum(d < 0.25 * pitch)),
            'within_0p35_pitch': int(np.sum(d < 0.35 * pitch)), 'max_px': float(d.max()), 'stones': len(P),
            'symmetric': bool(np.mean(d < 0.35 * pitch) > 0.95)}


def _order_chain(Q, idx, pitch, away_from=None):
    """order stones of an open chain from one end to the other (start: the end farthest from `away_from`)"""
    idx = list(idx)
    if len(idx) <= 1:
        return idx
    pts = Q[idx]
    tree = cKDTree(pts)
    nb = [set(tree.query_ball_point(p, ULINK * pitch)) - {k} for k, p in enumerate(pts)]
    ends = [k for k in range(len(idx)) if len(nb[k]) <= 1] or [int(np.argmax(np.linalg.norm(pts - pts.mean(0), axis=1)))]
    ref = pts.mean(0) if away_from is None else np.asarray(away_from)
    start = max(ends, key=lambda k: np.linalg.norm(pts[k] - ref))
    order, used = [start], {start}
    while len(order) < len(idx):
        cur = order[-1]
        nxt = [k for k in nb[cur] if k not in used]
        if not nxt:
            nxt = [k for k in range(len(idx)) if k not in used]
        k = min(nxt, key=lambda k: np.linalg.norm(pts[k] - pts[cur]))
        order.append(k)
        used.add(k)
    return [idx[k] for k in order]


def _strip(Q, alive, pitch):
    """remove free ends repeatedly (k-core with k = 2); returns the removed stone ids"""
    ids = np.flatnonzero(alive)
    tree = cKDTree(Q[ids])
    nb = {int(ids[k]): set(int(ids[j]) for j in tree.query_ball_point(Q[ids[k]], ULINK * pitch)) - {int(ids[k])}
          for k in range(len(ids))}
    deg = {i: len(v) for i, v in nb.items()}
    stack = [i for i, d in deg.items() if d <= 1]
    removed = []
    gone = set()
    while stack:
        i = stack.pop()
        if i in gone:
            continue
        gone.add(i)
        removed.append(i)
        for j in nb[i]:
            if j not in gone:
                deg[j] -= 1
                if deg[j] <= 1:
                    stack.append(j)
    alive[removed] = False
    return removed


def decompose(Q, pitch):
    """elements of one piece (stones Q, source px). Returns list of dicts (kind, idx ordered, layer, parent, relation)."""
    n = len(Q)
    alive = np.ones(n, bool)
    elements = []
    layer = 0
    loops_by_layer = []
    while alive.any():
        # 1. strip free ends repeatedly: the stripped stones form chains
        core_centre = Q[alive].mean(0)
        stripped = _strip(Q, alive, pitch)
        if stripped:
            sp = np.array(stripped)
            k, lab = components(Q[sp], ULINK * pitch)
            for c in range(k):
                grp = sp[lab == c]
                if len(grp) == 1 and not alive.any():
                    elements.append({'kind': 'point', 'idx': grp.tolist(), 'layer': layer})
                    continue
                elements.append({'kind': 'chain', 'idx': _order_chain(Q, grp, pitch, core_centre), 'layer': layer})
        ids = np.flatnonzero(alive)
        if len(ids) == 0:
            break
        if len(ids) <= 2:
            for i in ids:
                elements.append({'kind': 'point', 'idx': [int(i)], 'layer': layer})
            alive[ids] = False
            break
        # 2. peel the boundary layer: stones on the outline of the union of 0.75-pitch discs
        shape = unary_union([Point(p).buffer(0.75 * pitch, 16) for p in Q[ids]])
        polys = [shape] if shape.geom_type == 'Polygon' else list(shape.geoms)
        new_loops = []
        alive_ids = np.flatnonzero(alive)
        atree = cKDTree(Q[alive_ids])
        for poly in polys:
            ext = poly.exterior
            # boundary layer = the stones nearest to samples along the outline (not everything within a distance:
            # at converging tips an inner course comes close to the outline and must stay in its own course)
            L = ext.length
            ts = np.arange(0, L, 0.2 * pitch)
            samples = np.array([ext.interpolate(t).coords[0] for t in ts])
            d, j = atree.query(samples)
            hit = {}
            for t, dd, jj in zip(ts, d, j):
                if dd < 1.3 * pitch:
                    i = int(alive_ids[jj])
                    hit.setdefault(i, t)
            ring_ids = sorted(hit, key=lambda i: hit[i])
            if not ring_ids:
                continue
            pts = Q[ring_ids]
            gaps = np.linalg.norm(np.diff(np.r_[pts, pts[:1]], axis=0), axis=1)
            closed = gaps.max() < 2.0 * pitch and len(ring_ids) >= 3
            if not closed:
                cut = int(np.argmax(gaps)) + 1
                ring_ids = ring_ids[cut:] + ring_ids[:cut]
            el = {'kind': 'loop' if closed else 'chain', 'idx': ring_ids, 'layer': layer}
            elements.append(el)
            new_loops.append(el)
            alive[ring_ids] = False
        loops_by_layer.append(new_loops)
        layer += 1
        if layer > 200:
            raise RuntimeError('decomposition did not converge')
    # 3. a unit with rays AND loops (a ring with its fan) is re-read with the course tracer of the accepted 618
    #    board: closed courses are its loops, open courses its rays (peeling walks the outline down the rays)
    has_ray = any(e['kind'] == 'chain' and len(e['idx']) >= 3 for e in elements)
    has_loop = any(e['kind'] == 'loop' for e in elements)
    if has_ray and has_loop and len(Q) <= 400:
        from .read.courses import trace
        try:
            cs = trace(Q, pitch, log=lambda *a: None, time_limit=20.0)
        except Exception:
            cs = []
        closed = [k for k in cs if k['closed'] and len(k['indices']) >= 3]
        opened = [k for k in cs if not k['closed']]
        rays = [k for k in opened if len(k['indices']) >= 3]
        if closed and rays and sum(len(k['indices']) for k in cs) == len(Q):
            polys = {id(k): Polygon(Q[k['indices']]).buffer(0) for k in closed}
            new = []
            for k in closed:
                depth = sum(1 for o in closed if o is not k and polys[id(o)].contains(Point(Q[k['indices']].mean(0)))
                            and polys[id(o)].area > polys[id(k)].area)
                new.append({'kind': 'loop', 'idx': list(k['indices']), 'layer': depth})
            ctr = Q.mean(0)
            for k in opened:
                new.append({'kind': 'chain', 'idx': _order_chain(Q, k['indices'], pitch, ctr), 'layer': 0})
            elements = new
    # 4. relation of each loop to the loop around it
    loops = [e for e in elements if e['kind'] == 'loop']
    for e in loops:
        e['parent'], e['relation'], e['steps'] = None, 'outline', 0
        poly_e = Polygon(Q[e['idx']])
        best = None
        for p in loops:
            if p is e or p['layer'] >= e['layer']:
                continue
            pp = Polygon(Q[p['idx']])
            if not pp.is_valid:
                pp = pp.buffer(0)
            if pp.contains(Point(Q[e['idx']].mean(0))) and pp.area > poly_e.area:
                d = np.mean([pp.exterior.distance(Point(q)) for q in Q[e['idx']]])
                if best is None or p['layer'] > best[0]['layer']:
                    best = (p, d)
        if best is not None:
            p, d = best
            steps = d / pitch
            e['parent'] = elements.index(p)
            spread = np.std([Polygon(Q[p['idx']]).buffer(0).exterior.distance(Point(q)) for q in Q[e['idx']]]) / pitch
            if abs(steps - round(steps)) < 0.3 and 1 <= round(steps) <= 3 and spread < 0.3:
                e['relation'], e['steps'] = 'offset', int(round(steps))
            else:
                e['relation'] = 'scaled'
    for e in elements:
        if e['kind'] != 'loop':
            e.setdefault('parent', None)
            e.setdefault('relation', 'scaled')
            e.setdefault('steps', 0)
    return elements


def _pose_fit(A, Q, tol, rot0, t0):
    """refine a rigid pose of A (local, centred) onto points Q by ICP; one-to-one check"""
    tree = cKDTree(Q)
    R, t = rot0, t0
    for _ in range(12):
        X = A @ R.T + t
        _, j = tree.query(X)
        B = Q[j]
        cb = B.mean(0)
        H = A.T @ (B - cb)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        t = cb
    X = A @ R.T + t
    d, j = tree.query(X)
    if d.max() > tol or len(set(j.tolist())) != len(A):
        return None
    return R, t, j, d


def _rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def read(rows, pitch=None, log=print, max_unit=600):
    P = np.array([[r['x_px'], r['y_px']] for r in rows], float)
    col = np.array([r['colour'] for r in rows])
    tree = cKDTree(P)
    if pitch is None:
        pitch = float(np.median(tree.query(P, k=2)[0][:, 1]))
    tol = TOL * pitch
    npieces, lab = components(P, LINK * pitch)
    members = [np.flatnonzero(lab == k) for k in range(npieces)]
    order = sorted(range(npieces), key=lambda k: -len(members[k]))
    sym = mirror_axis(P)
    axis_x = sym['axis_x_px'] if sym['symmetric'] else None
    # 1. classes among whole pieces (units up to max_unit stones)
    classes = []
    for k in order:
        A = P[members[k]]
        placed = False
        if len(A) <= max_unit:
            for c in classes:
                m = c['copies'][0]['mapping']
                if len(m) != len(A):
                    continue
                res = match(P[m], A, tol)
                if res is None:
                    continue
                mapped = members[k][res['mapping']]
                agree = float(np.mean(col[m] == col[mapped]))
                if agree < 0.97:
                    continue
                c['copies'].append({'piece': k, 'mapping': mapped.tolist(), 'colour_agreement': agree, 'how': 'piece'})
                placed = True
                break
        if not placed:
            classes.append({'copies': [{'piece': k, 'mapping': members[k].tolist(), 'colour_agreement': 1.0,
                                        'how': 'piece'}], 'merged_piece': len(A) > max_unit})
    owned = np.zeros(len(P), bool)
    owner_size = np.zeros(len(P), int)          # stones per copy of the class owning a stone (0 = free)
    unit_classes = [c for c in classes if not c['merged_piece'] and len(c['copies'][0]['mapping']) >= 3
                    and len(c['copies']) >= 2]
    for c in unit_classes:
        for cp in c['copies']:
            owned[cp['mapping']] = True
            owner_size[cp['mapping']] = len(cp['mapping'])
    # 2. copies inside merged pieces, found from a recurring colour sub-piece of the master and confirmed by a
    #    one-to-one fit of the whole master
    def colour_groups(link):
        out = {}
        for cname in set(col.tolist()):
            ids = np.flatnonzero(col == cname)
            kk, ll = components(P[ids], link * pitch)
            out[cname] = [ids[ll == q] for q in range(kk)]
        return out

    colour_pieces = colour_groups(LINK)

    def seed_search(m, free, max_seeds=4):
        """copies of master stones m among stones where free is True; returns list of stone arrays (master order)"""
        A = P[m]
        ca = A.mean(0)
        mset = set(m.tolist())
        seeds = []
        for cname, groups in colour_pieces.items():
            for g in groups:
                if len(g) >= 3 and set(g.tolist()) <= mset:
                    same = sum(1 for h in groups if len(h) == len(g) and free[h].all())
                    seeds.append((same, len(g), g))
        seeds.sort(key=lambda t: (-t[0], -t[1]))
        found = []
        rad = np.linalg.norm(A - ca, axis=1).max() + 2 * pitch
        for _, _, seed in seeds[:max_seeds]:
            sc = col[seed[0]]
            S0 = P[seed]
            for g in colour_pieces[sc]:
                if len(g) != len(seed) or not free[g].all():
                    continue
                res = match(S0, P[g], tol)
                if res is None:
                    continue
                M = np.array(res['matrix'])
                cand_idx = np.array([i for i in tree.query_ball_point(P[g].mean(0), rad) if free[i]])
                if len(cand_idx) < len(m):
                    continue
                Q = P[cand_idx]
                L = M[:, :2]
                t0 = L @ ca + M[:, 2]
                sc0 = P[g].mean(0)
                fit = None
                for extra in np.radians(np.arange(0, 360, 15)):
                    rot0 = _rot(extra) @ L
                    t_try = _rot(extra) @ (t0 - sc0) + sc0
                    F = np.diag([1.0, -1.0])
                    tries = [((A - ca), rot0, t_try)] if np.linalg.det(rot0) > 0 else [((A - ca) @ F.T, rot0 @ F, t_try)]
                    for A_, R_, t_ in tries:
                        f = _pose_fit(A_, Q, tol, R_, t_)
                        if f is not None:
                            mapped = cand_idx[f[2]]
                            if float(np.mean(col[m] == col[mapped])) >= 0.97:
                                fit = mapped
                                break
                    if fit is not None:
                        break
                if fit is None:
                    continue
                free[fit] = False
                found.append(fit)
        return found

    # 2a. composites: a class whose master is tiled completely by copies of smaller classes (two touching teardrops,
    #     a teardrop and a square, two florets) is dissolved; a unit with parts of its own (a ring with its rays) stays
    unit_classes.sort(key=lambda c: len(c['copies'][0]['mapping']))
    keep = []
    for c in unit_classes:
        m = np.array(c['copies'][0]['mapping'])
        free = np.zeros(len(P), bool)
        free[m] = True
        for sm in keep:
            sm_m = np.array(sm['copies'][0]['mapping'])
            if len(sm_m) >= len(m):
                continue
            seed_search(sm_m, free)
        covered = 1.0 - free[m].mean()
        if not free[m].any() or (len(c['copies']) <= 2 and covered >= 0.5):
            for cp in c['copies']:
                owned[cp['mapping']] = False
            log(f"  {len(c['copies'])} x {len(m)}-stone composite dissolved ({covered:.0%} tiled by smaller units)")
        else:
            keep.append(c)
    unit_classes = keep
    # 2b. more copies of every unit, largest first
    for c in sorted(unit_classes, key=lambda c: -len(c['copies'][0]['mapping'])):
        m = np.array(c['copies'][0]['mapping'])
        free = ~owned
        fits = seed_search(m, free)
        for fit in fits:
            owned[fit] = True
            c['copies'].append({'piece': int(lab[fit[0]]), 'mapping': fit.tolist(), 'colour_agreement':
                                float(np.mean(col[m] == col[fit])), 'how': 'seeded inside a merged piece'})
        log(f'  {len(m)}-stone unit: {len(fits)} more copies inside merged pieces')
    # 2c. repeated colour sub-pieces among what is left (units that never stand alone, such as squares between
    #     band lines), at a tighter link so that touching sub-pieces separate
    tight = {}
    for cname in set(col.tolist()):
        ids = np.flatnonzero((col == cname) & ~owned)
        if len(ids) < 4:
            continue
        kk, ll = components(P[ids], 1.15 * pitch)
        tight[cname] = [ids[ll == q] for q in range(kk)]
    new_classes = []
    for cname, groups in tight.items():
        for g in sorted(groups, key=len):
            if len(g) < 4 or len(g) > max_unit or owned[g].any():
                continue
            placed = False
            for c in new_classes:
                cm = c['copies'][0]['mapping']
                if len(cm) == len(g) and col[cm[0]] == cname:
                    res = match(P[cm], P[g], tol)
                    if res is not None:
                        c['copies'].append({'piece': int(lab[g[0]]), 'mapping': g[res['mapping']].tolist(),
                                            'colour_agreement': 1.0, 'how': 'repeated colour sub-piece'})
                        placed = True
                        break
            if not placed:
                new_classes.append({'copies': [{'piece': int(lab[g[0]]), 'mapping': g.tolist(), 'colour_agreement': 1.0,
                                                'how': 'repeated colour sub-piece'}], 'merged_piece': False})
    for c in new_classes:
        cm = np.array(c['copies'][0]['mapping'])
        has_loop = any(e['kind'] == 'loop' for e in decompose(P[cm], pitch))
        if len(c['copies']) >= 3 and has_loop:
            for cp in c['copies']:
                owned[cp['mapping']] = True
            unit_classes.append(c)
            log(f"  {len(c['copies'])} x {len(c['copies'][0]['mapping'])}-stone repeated colour sub-piece taken as a unit")
    # 3. the rest: remaining stones split into pieces again (frames, lines, bands, unmatched units)
    rest = np.flatnonzero(~owned)
    final_classes = [c for c in unit_classes]
    if len(rest):
        kk, ll = components(P[rest], LINK * pitch)
        for q in sorted(range(kk), key=lambda q: -np.sum(ll == q)):
            g = rest[ll == q]
            placed = False
            for c in final_classes:
                m = c['copies'][0]['mapping']
                if len(m) == len(g) and len(g) <= max_unit:
                    res = match(P[m], P[g], tol)
                    if res is not None:
                        mapped = g[res['mapping']]
                        agree = float(np.mean(col[m] == col[mapped]))
                        if agree >= 0.97:
                            c['copies'].append({'piece': int(lab[g[0]]), 'mapping': mapped.tolist(),
                                                'colour_agreement': agree, 'how': 'piece after extraction'})
                            placed = True
                            break
            if not placed:
                final_classes.append({'copies': [{'piece': int(lab[g[0]]), 'mapping': g.tolist(), 'colour_agreement': 1.0,
                                                  'how': 'remainder'}], 'merged_piece': False})
    # attachments: when every copy of class A touches a copy of class B in the same relative pose (a ray fan on its
    # ring), A and its partners are one unit; the merged unit joins an identical existing class where there is one
    def stones_of(cp):
        return np.array(cp['mapping'])

    def frame_of(cp, base):
        """rigid frame (R, t) mapping the class master stones to this copy"""
        A = P[base]
        B = P[stones_of(cp)]
        ca, cb = A.mean(0), B.mean(0)
        H = (A - ca).T @ (B - cb)
        U, _, Vt = np.linalg.svd(H)
        Rm = Vt.T @ U.T
        return Rm, cb - Rm @ ca

    multi = [c for c in final_classes if len(c['copies']) >= 2]
    changed = True
    while changed:
        changed = False
        for a in sorted(multi, key=lambda c: len(c['copies'])):
            for b in multi:
                if b is a or len(b['copies']) < len(a['copies']):
                    continue
                bt = [cKDTree(P[stones_of(cp)]) for cp in b['copies']]
                base_a = stones_of(a['copies'][0])
                pairs = []
                for cpa in a['copies']:
                    Sa = P[stones_of(cpa)]
                    hit = [k for k, t in enumerate(bt) if t.query(Sa)[0].min() < LINK * pitch]
                    if len(hit) != 1:
                        pairs = None
                        break
                    pairs.append(hit[0])
                if not pairs or len(set(pairs)) != len(pairs):
                    continue
                # consistent relative pose: partner centroid expressed in A's own frame must agree for every pair
                rel = []
                for cpa, k in zip(a['copies'], pairs):
                    Rm, t = frame_of(cpa, base_a)
                    rel.append(Rm.T @ (P[stones_of(b['copies'][k])].mean(0) - t))
                rel = np.array(rel)
                if np.max(np.linalg.norm(rel - rel.mean(0), axis=1)) > TOL * pitch * 2:
                    continue
                merged = {'copies': [], 'merged_piece': False}
                for cpa, k in zip(a['copies'], pairs):
                    st = np.r_[stones_of(cpa), stones_of(b['copies'][k])]
                    merged['copies'].append({'piece': cpa['piece'], 'mapping': st.tolist(), 'colour_agreement': 1.0,
                                             'how': 'unit joined with its attached partner'})
                b['copies'] = [cp for k, cp in enumerate(b['copies']) if k not in set(pairs)]
                multi.remove(a)
                if len(b['copies']) < 2:
                    for cp in b['copies']:
                        final_classes.append({'copies': [cp], 'merged_piece': False})
                    multi.remove(b)
                # join an identical existing class (same size, rigid match) if any
                m0 = stones_of(merged['copies'][0])
                joined = False
                for c in multi:
                    cm = stones_of(c['copies'][0])
                    if len(cm) == len(m0):
                        res = match(P[cm], P[m0], tol)
                        if res is not None:
                            for cp in merged['copies']:
                                rr = match(P[cm], P[stones_of(cp)], tol)
                                if rr is None:
                                    break
                                c['copies'].append({'piece': cp['piece'], 'mapping': stones_of(cp)[rr['mapping']].tolist(),
                                                    'colour_agreement': 1.0, 'how': 'unit joined with its attached partner'})
                            else:
                                joined = True
                                break
                if not joined:
                    # re-order every merged copy into the first copy's station order
                    first = stones_of(merged['copies'][0])
                    for cp in merged['copies'][1:]:
                        rr = match(P[first], P[stones_of(cp)], tol)
                        if rr is not None:
                            cp['mapping'] = stones_of(cp)[rr['mapping']].tolist()
                    multi.append(merged)
                log(f"  {len(merged['copies'])} copies of a {len(base_a)}-stone unit joined with their attached partner"
                    + (' (matched an existing class)' if joined else ''))
                changed = True
                break
            if changed:
                break
    final_classes = multi + [c for c in final_classes if len(c['copies']) < 2]
    classes = [c for c in final_classes if len(c['copies']) >= 2]
    singles = [c for c in final_classes if len(c['copies']) < 2]
    skeleton = None
    if singles:
        sk = np.concatenate([np.array(c['copies'][0]['mapping']) for c in singles])
        Sp, Sc = P[sk].copy(), col[sk].copy()
        sym_note = 'as recovered'
        if axis_x is not None:
            left = Sp[:, 0] < axis_x - 0.25 * pitch
            on = np.abs(Sp[:, 0] - axis_x) <= 0.25 * pitch
            Lp, Lc = Sp[left], Sc[left]
            Ap, Ac = Sp[on].copy(), Sc[on]
            Ap[:, 0] = axis_x
            Mp = Lp.copy()
            Mp[:, 0] = 2 * axis_x - Mp[:, 0]
            Sp = np.r_[Lp, Ap, Mp]
            Sc = np.r_[Lc, Ac, Lc]
            sym_note = (f'symmetrised from the left half: {int(left.sum())} left + {int(on.sum())} on-axis stones mirrored; '
                        f'{len(sk) - int(left.sum()) - int(on.sum())} right-half source stones replaced by their mirror')
        els = decompose(Sp, pitch)
        for e in els:
            xs = Sp[e['idx'], 0]
            e['colour'] = max(set(Sc[e['idx']].tolist()), key=Sc[e['idx']].tolist().count)
            if axis_x is None:
                e['side'] = 'none'
            elif xs.max() < axis_x - 0.25 * pitch:
                e['side'] = 'L'
            elif xs.min() > axis_x + 0.25 * pitch:
                e['side'] = 'R'
            else:
                e['side'] = 'axis'
        origin = np.array([axis_x if axis_x is not None else Sp[:, 0].mean(), Sp[:, 1].mean()])
        kinds = {}
        for e in els:
            key = e['kind'] + ('' if e['kind'] != 'loop' else '/' + e['relation'])
            kinds[key] = kinds.get(key, 0) + 1
        skeleton = {'id': 'SK', 'stones_per_copy': len(Sp), 'copies': 1, 'origin_px': origin.tolist(),
                    'master_stones_px': Sp.tolist(), 'master_colours': Sc.tolist(), 'elements': els,
                    'element_summary': kinds, 'skeleton': True, 'symmetrisation': sym_note,
                    'source_stones': sk.tolist(),
                    'poses': [{'piece': -1, 'how': 'skeleton', 'R': [[1, 0], [0, 1]], 'reflect': False,
                               'centre_px': origin.tolist(), 'max_residual_px': 0.0, 'side': 'skeleton',
                               'colour_agreement': 1.0, 'stones': sk.tolist(), 'twin': 0, 'twin_distance_px': 0.0}],
                    'max_residual_px': 0.0}
    # choose each class's master: the copy nearest the axis (or the design centre), re-express the poses
    centre = P.mean(0) if axis_x is None else np.array([axis_x, P[:, 1].mean()])
    out = []
    owner = np.full(len(P), -1)
    for ci, c in enumerate(sorted(classes, key=lambda c: -len(c['copies'][0]['mapping']) * len(c['copies']))):
        n = len(c['copies'][0]['mapping'])
        # stones of each copy, in master station order
        copies = c['copies']
        mi = min(range(len(copies)), key=lambda j: np.linalg.norm(P[copies[j]['mapping']].mean(0) - centre))
        base = np.array(copies[mi]['mapping'])
        Mpts = P[base]
        origin = Mpts.mean(0)
        elements = decompose(Mpts, pitch)
        for e in elements:
            e['colour'] = max(set(col[base[e['idx']]].tolist()), key=col[base[e['idx']]].tolist().count)
            e['colours'] = col[base[e['idx']]].tolist()
        poses = []
        for cp in copies:
            tgt = np.array(cp['mapping'])
            # rigid map master stations -> this copy (re-fit from the correspondences)
            A0, B0 = Mpts - origin, P[tgt]
            cb = B0.mean(0)
            H = A0.T @ (B0 - cb)
            U, _, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            res = np.linalg.norm(A0 @ R.T + cb - B0, axis=1)
            side = 'none'
            if axis_x is not None:
                dx = cb[0] - axis_x
                side = 'axis' if abs(dx) < 0.5 * pitch else ('L' if dx < 0 else 'R')
            poses.append({'piece': int(cp['piece']), 'how': cp.get('how', ''), 'R': R.tolist(), 'reflect': bool(np.linalg.det(R) < 0),
                          'centre_px': cb.tolist(), 'max_residual_px': float(res.max()), 'side': side,
                          'colour_agreement': cp['colour_agreement'], 'stones': tgt.tolist()})
            owner[tgt] = ci
        cid = f'U{ci:02d}'
        kinds = {}
        for e in elements:
            kinds[e['kind'] + ('' if e['kind'] != 'loop' else '/' + e['relation'])] = kinds.get(
                e['kind'] + ('' if e['kind'] != 'loop' else '/' + e['relation']), 0) + 1
        out.append({'id': cid, 'stones_per_copy': n, 'copies': len(poses), 'origin_px': origin.tolist(),
                    'master_stones_px': Mpts.tolist(), 'master_colours': col[base].tolist(),
                    'elements': elements, 'element_summary': kinds, 'poses': poses,
                    'max_residual_px': max(p['max_residual_px'] for p in poses)})
    # mirror twins for every pose
    if axis_x is not None:
        for c in out:
            for p in c['poses']:
                m = np.array([2 * axis_x - p['centre_px'][0], p['centre_px'][1]])
                twin = min(range(len(c['poses'])), key=lambda j: np.linalg.norm(np.array(c['poses'][j]['centre_px']) - m))
                p['twin'] = twin
                p['twin_distance_px'] = float(np.linalg.norm(np.array(c['poses'][twin]['centre_px']) - m))
    if skeleton is not None:
        owner[skeleton['source_stones']] = len(out)
        out.insert(0, skeleton)
    assert (owner >= 0).all()
    return {'pitch_px': pitch, 'stones': len(P), 'pieces': npieces, 'symmetry': sym, 'axis_x_px': axis_x,
            'classes': out, 'colours': sorted(set(col.tolist()))}


def summary(reading):
    lines = [f"{reading['stones']} stones, {reading['pieces']} pieces, {len(reading['classes'])} classes; "
             f"mirror axis {reading['symmetry']['axis_x_px']:.2f} px ({reading['symmetry']['within_0p35_pitch']} stones "
             f"within 0.35 pitch)"]
    for c in reading['classes']:
        lines.append(f"  {c['id']}: {c['copies']} x {c['stones_per_copy']} stones, residual <= {c['max_residual_px']:.2f} px, "
                     f"elements {c['element_summary']}, colours "
                     f"{[e['colour'] for e in c['elements']][:8]}")
    return '\n'.join(lines)
