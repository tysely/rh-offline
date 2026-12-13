"""Repeats proved by rigid correspondence over every station (Astra / Sol rule).

A copy is accepted only when one rigid transform (rotation, optionally a reflection, and a translation) maps every
station of the master onto a distinct station of the copy within a small tolerance. Matching centroids or a few
stations is not proof. Copies are later built exactly from the finished master.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def _procrustes(A, B):
    """rotation R (no reflection) and t minimising |R A + t - B| for paired rows"""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, cb - R @ ca


def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _icp(A, B, R, t, tree, iters=12):
    for _ in range(iters):
        X = A @ R.T + t
        _, j = tree.query(X)
        R, t = _procrustes(A, B[j])
    X = A @ R.T + t
    d, j = tree.query(X)
    return R, t, d, j


def match(A, B, tol):
    """Rigid map of A onto B. Returns dict(matrix 2x3, reflect, residual, mapping) or None.
    The mapping is one-to-one (every station of B used exactly once)."""
    if len(A) != len(B) or len(A) == 0:
        return None
    n = len(A)
    ca, cb = A.mean(0), B.mean(0)
    A0, B0 = A - ca, B - cb
    # quick reject: sorted radial signature must agree
    ra, rb = np.sort(np.hypot(*A0.T)), np.sort(np.hypot(*B0.T))
    if np.max(np.abs(ra - rb)) > 3 * tol:
        return None
    if n == 1:
        M = np.c_[np.eye(2), B[0] - A[0]]
        return {'matrix': M.tolist(), 'reflect': False, 'residual': 0.0, 'mapping': [0]}
    tree = cKDTree(B0)
    best = None
    for reflect in (False, True):
        F = np.diag([1.0, -1.0]) if reflect else np.eye(2)
        Af = A0 @ F.T
        ev_a, vec_a = np.linalg.eigh(np.cov(Af.T))
        ev_b, vec_b = np.linalg.eigh(np.cov(B0.T))
        aniso = (ev_a[1] - ev_a[0]) / max(ev_a[1], 1e-9)
        if aniso > 0.15:
            base = np.arctan2(vec_b[1, 1], vec_b[0, 1]) - np.arctan2(vec_a[1, 1], vec_a[0, 1])
            angles = [base, base + np.pi]
        else:
            angles = np.radians(np.arange(0, 360, 3.0))
        scored = []
        for a in angles:
            d, _ = tree.query(Af @ _rot(a).T)
            scored.append((float(np.mean(d)), a))
        scored.sort()
        for _, a in scored[:4]:
            R, t, d, j = _icp(Af, B0, _rot(a), np.zeros(2), tree)
            if best is None or d.max() < best[0]:
                best = (float(d.max()), R @ F, t, j, reflect, d)
    if best is None or best[0] > tol:
        return None
    resid, L, t, j, reflect, d = best
    if len(set(j.tolist())) != n:
        # resolve ties with an assignment on the transformed stations
        X = A0 @ L.T + t
        cost = np.linalg.norm(X[:, None, :] - B0[None, :, :], axis=2) if n <= 1500 else None
        if cost is None:
            return None
        r, c = linear_sum_assignment(cost)
        j = c[np.argsort(r)]
        resid = float(cost[np.arange(n), j].max())
        if resid > tol:
            return None
    # full transform in the original frames: B = L (A - ca) + t + cb
    tt = t + cb - L @ ca
    M = np.c_[L, tt]
    return {'matrix': M.tolist(), 'reflect': bool(reflect), 'residual': float(resid), 'mapping': j.tolist()}


def apply(M, P):
    M = np.asarray(M, float)
    return P @ M[:, :2].T + M[:, 2]


def piece_classes(P, labels, pitch, tol_factor=0.08):
    """Group pieces into classes of exact rigid copies.

    Returns list of classes: {'master': piece id, 'copies': [{'piece', 'matrix', 'reflect', 'residual',
    'mapping'}]} where mapping[i] = index (within the copy's stations, in id order) matched to master station i.
    """
    tol = tol_factor * pitch
    ids = np.unique(labels)
    members = {int(k): np.flatnonzero(labels == k) for k in ids}
    classes = []
    for k in ids:
        k = int(k)
        A = P[members[k]]
        placed = False
        for cls in classes:
            m = members[cls['master']]
            if len(m) != len(A):
                continue
            res = match(P[m], A, tol)
            if res is not None:
                res['piece'] = k
                cls['copies'].append(res)
                placed = True
                break
        if not placed:
            classes.append({'master': k, 'copies': []})
    return classes


def self_symmetry(A, pitch, tol_factor=0.06, max_fold=24):
    """Symmetries of one piece about its centroid: rotation order n and mirror axes (angles, radians).
    Proved over every station like a copy."""
    tol = tol_factor * pitch
    c = A.mean(0)
    A0 = A - c
    tree = cKDTree(A0)
    fold = 1
    for n in range(max_fold, 1, -1):
        d, j = tree.query(A0 @ _rot(2 * np.pi / n).T)
        if d.max() < tol and len(set(j.tolist())) == len(A0):
            fold = n
            break
    mirrors = []
    for deg in np.arange(0, 180, 0.5):
        a = np.radians(deg)
        u = np.array([np.cos(a), np.sin(a)])
        X = 2 * np.outer(A0 @ u, u) - A0
        d, j = tree.query(X)
        if d.max() < tol and len(set(j.tolist())) == len(A0):
            if not mirrors or abs(np.degrees(a - mirrors[-1])) > 2:
                mirrors.append(float(a))
    return {'centre': c.tolist(), 'fold': fold, 'mirrors': mirrors}

def approximate_mirror(points, pitch):
    """Review only. Require reciprocal pairs across a principal axis."""
    if len(points) < 12:
        return
    centre = points.mean(0)
    q = points - centre
    values, axes = np.linalg.eigh(np.cov(q.T))
    if values[1] <= 1.05 * values[0] or values[0] < pitch**2:
        return
    tree = cKDTree(q)
    ids = np.arange(len(q))
    candidates = []
    for normal in axes.T:
        offset = q @ normal
        error, partner = tree.query(q - 2 * np.outer(offset, normal))
        if error.max() > .15 * pitch or not np.array_equal(partner[partner], ids):
            continue
        left = ids[offset < 0]
        left = left[partner[left] != left]
        if len(left) < 5 or np.any(offset[partner[left]] <= 0):
            continue
        candidates.append(dict(kind='approximate_mirror', status='REVIEW',
                               centre_mm=centre.tolist(), normal=normal.tolist(),
                               pairs=np.column_stack((left, partner[left])).tolist(),
                               axis_stations=ids[partner == ids].tolist(),
                               max_error_mm=float(error.max()),
                               pair_errors_mm=error[left].tolist()))
    if candidates:
        return min(candidates, key=lambda h: h['max_error_mm'])


def partial_mirrors(points, pitch):
    """Report reciprocal matches and exceptions. Never change self_symmetry."""
    if len(points) < 32:
        return []
    values, axes = np.linalg.eigh(np.cov(points.T))
    if values[1] < 1.05*values[0] or values[0] < pitch**2:
        return []
    tree = cKDTree(points)
    indices = np.arange(len(points))
    result = []
    for normal in axes.T:
        intercept = float(points.mean(0) @ normal)
        for _ in range(3):
            delta = points @ normal - intercept
            d, partner = tree.query(points-2*np.outer(delta, normal))
            good = (d < .35*pitch) & (partner[partner] == indices)
            if good.sum() < .8*len(points):
                break
            # In a mirror pair the displacement is normal to the axis.
            vectors = points[good]-points[partner[good]]
            if np.linalg.norm(vectors) < pitch:
                break
            normal = np.linalg.eigh(vectors.T @ vectors)[1][:, -1]
            intercept = float(np.median((points[good]+points[partner[good]]) @ normal)/2)
        else:
            delta = points @ normal - intercept
            d, partner = tree.query(points-2*np.outer(delta,normal))
            good = (d <= .15*pitch) & (partner[partner] == indices)
            good &= (partner == indices) | (delta*delta[partner] < 0)
            left = indices[good & (delta < 0) & (partner != indices)]
            if good.sum() < .95*len(points) or len(left) < 12:
                continue
            result.append(dict(kind='partial_mirror', status='REVIEW',
                               normal=normal.tolist(), intercept_mm=intercept,
                               pairs=np.column_stack((left,partner[left])).tolist(),
                               axis_stations=indices[good & (partner == indices)].tolist(),
                               unmatched=indices[~good].tolist(), max_error_mm=float(d[good].max())))
    return result


def mirrored_courses(courses, mirror):
    """Match complete course order under reciprocal reflection, including cyclic shifts."""
    partners = {i: i for i in mirror['axis_stations']}
    for i, j in mirror['pairs']:
        partners[i] = j
        partners[j] = i
    lookup = {frozenset(c['indices']): k for k,c in enumerate(courses) if len(c['indices']) >= 5}
    matches = []
    for i in lookup.values():
        source = courses[i]
        mapped = [partners.get(k, -1) for k in source['indices']]
        j = lookup.get(frozenset(mapped))
        if j is None or j <= i or courses[j]['closed'] != source['closed']:
            continue
        target = courses[j]['indices']
        offset = target.index(mapped[0])
        for step in (1,-1):
            if not source['closed'] and offset != (0 if step == 1 else len(mapped)-1):
                continue
            if all(target[(offset+step*k) % len(target)] == station for k,station in enumerate(mapped)):
                matches.append(dict(source=i, target=j, offset=offset, reversed=step == -1))
                break
    return matches


def strict_course_mirrors(points, symmetry, courses):
    """Recover course order for the axes already verified by self_symmetry."""
    if not symmetry['mirrors'] or sum(len(c['indices']) >= 5 for c in courses) < 2:
        return
    tree = cKDTree(points)
    ids = np.arange(len(points))
    for angle in symmetry['mirrors']:
        normal = np.array([-np.sin(angle), np.cos(angle)])
        offset = (points-symmetry['centre']) @ normal
        error, partner = tree.query(points-2*np.outer(offset, normal))
        if not np.array_equal(partner[partner], ids):
            continue
        left = ids[partner > ids]
        h = dict(kind='course_mirror', status='REVIEW', axis_rad=angle,
                 pairs=np.column_stack((left,partner[left])).tolist(),
                 axis_stations=ids[partner==ids].tolist(), max_error_mm=float(error.max()))
        h['course_pairs'] = mirrored_courses(courses, h)
        if h['course_pairs']:
            yield h
