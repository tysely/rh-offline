"""Look for repeated neighbourhoods even when course tracing splits one copy."""
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .pieces import pieces
from .repeats import _procrustes


def _seeds(points, courses, pitch, blocked):
    """Only search curved open runs supported by multiple traces."""
    buckets = defaultdict(list)
    for c in courses:
        ids = c['indices']
        if c['closed'] or len(ids) < 10 or blocked.intersection(ids):
            continue
        p = points[ids]
        if np.linalg.eigvalsh(np.cov(p.T))[0] < (.55*pitch)**2:
            continue
        # Invariant to reversal, rotation and reflection.
        signature = np.sort(np.linalg.norm(p - p.mean(0), axis=1))
        for samples in buckets[len(ids)]:
            if np.max(abs(samples[0][0] - signature)) < .16*pitch:
                samples.append((signature, ids))
                break
        else:
            buckets[len(ids)].append([(signature, ids)])
    for n in sorted(buckets, reverse=True):
        for samples in buckets[n]:
            if len(samples) >= 3:
                yield samples[0][1]


def _poses(seed, points, tree, pitch):
    """Propose rigid maps from directed chords, then check every seed station."""
    tol = .08*pitch
    delta = seed - seed[0]
    radii = np.linalg.norm(delta, axis=1)
    anchor = int(np.argmin(abs(radii - 4*pitch)))
    length = radii[anchor]
    if length < 2*pitch or length > 6*pitch:
        return
    pairs = tree.query_pairs(length + 2*tol, output_type='ndarray')
    vectors = points[pairs[:, 1]] - points[pairs[:, 0]]
    pairs = pairs[np.linalg.norm(vectors, axis=1) >= length - 2*tol]
    pairs = np.vstack((pairs, pairs[:, ::-1]))
    direction = points[pairs[:, 1]] - points[pairs[:, 0]]
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    x, y = delta[anchor] / length
    basis = np.array([[x, y], [-y, x]])
    local = delta @ basis.T
    # Use leverage near the anchor before testing more distant points.
    probes = np.argsort(-abs(local[:, 1]) / (pitch + radii))
    found = {}
    for sign in (1, -1):
        axes = np.stack((direction, sign*np.c_[-direction[:, 1], direction[:, 0]]), axis=1)
        active = np.arange(len(pairs))
        for k in probes:
            if not len(active):
                break
            projected = local[k] @ axes[active] + points[pairs[active, 0]]
            limit = min(.44*pitch, 2*tol*(1 + radii[k]/length))
            active = active[tree.query(projected)[0] <= limit]
        for pos in active:
            target = local @ axes[pos] + points[pairs[pos, 0]]
            ids = tree.query(target)[1]
            key = tuple(sorted(ids.tolist()))
            if len(set(key)) != len(seed):
                continue
            flip = np.diag([1., sign])
            rotation, shift = _procrustes(seed @ flip, points[ids])
            matrix = rotation @ flip
            error = np.linalg.norm(seed @ matrix.T + shift - points[ids], axis=1).max()
            if error <= tol:
                if key in found and not np.array_equal(ids, found[key][0]):
                    return []  # a symmetric seed does not establish orientation
                found[key] = (ids, matrix, shift)
    return list(found.values())


def _grow(points, tree, seed, poses, pitch):
    # Restrict the search to the vicinity of the seed. Keep only stations
    # which have a counterpart in every instance under the same transform.
    extent = np.linalg.norm(np.ptp(points[seed], axis=0))
    near = np.flatnonzero(cKDTree(points[seed]).query(points)[0] <= extent)
    maps, errors = [], []
    for _, matrix, shift in poses:
        d, j = tree.query(points[near] @ matrix.T + shift)
        maps.append(j)
        errors.append(d)
    maps, errors = np.asarray(maps), np.asarray(errors)
    supported = np.max(errors, axis=0) <= .08*pitch
    counts = np.bincount(maps[:, supported].ravel(), minlength=len(points))
    # Avoid assigning a seam to either neighbour. Do not grow through it.
    keep = np.flatnonzero(supported & (counts[maps] == 1).all(axis=0))
    if not set(seed).issubset(near[keep]):
        return
    labels = pieces(points[near[keep]], pitch, link=1.3)
    keep = keep[labels == labels[np.searchsorted(near[keep], seed[0])]]
    if len(keep) < len(seed) + 4 or not set(seed).issubset(near[keep]):
        return
    # A rigid fit alone does not prove a connected patch at the target.
    if any(pieces(points[row], pitch, link=1.3).max() for row in maps[:, keep]):
        return
    seams = []
    # A repeated seam must project to the same physical records from both
    # neighbours. A collision alone never establishes a shared course.
    contact = supported & (counts[maps] == 2).any(axis=0)
    contacts = defaultdict(list)
    for col in np.flatnonzero(contact):
        for station in np.unique(maps[:, col]):
            pair = np.flatnonzero(maps[:, col] == station)
            if len(pair) == 2 and counts[station] == 2:
                contacts[tuple(pair.tolist())].append((col, int(station)))
    for pair, hits in contacts.items():
        if len(hits) < 5:
            continue
        cols, ids = np.array(hits).T
        path = points[ids]
        centre = path.mean(0)
        axis = np.linalg.eigh(np.cov(path.T))[1][:, -1]
        along = (path-centre) @ axis
        order = np.argsort(along)
        deviation = np.linalg.norm(path-centre-np.outer(along, axis), axis=1)
        if deviation.max() > .1*pitch or np.diff(along[order]).max() > 2*pitch:
            continue
        if any(cKDTree(points[maps[j, keep]]).query(path)[0].max() > 1.5*pitch for j in pair):
            continue
        seams.append(dict(between=list(pair), stations=ids[order].tolist(),
                          max_error_mm=float(errors[list(pair)][:, cols].max())))
    return near[keep], maps[:, keep], errors[:, keep], seams


def neighbourhoods(points, courses, pitch, blocked=()):
    """Return disjoint REVIEW hypotheses. Indices are local to the piece."""
    taken = set(blocked)
    results = []
    for seed in _seeds(points, courses, pitch, taken):
        if taken.intersection(seed):
            continue
        available = np.array(sorted(set(range(len(points))) - taken))
        q = points[available]
        tree = cKDTree(q)
        local = np.searchsorted(available, seed)
        poses = _poses(points[seed], q, tree, pitch)
        if len(poses) < 3 or not any(np.array_equal(ids, local) for ids, _, _ in poses):
            continue
        poses.sort(key=lambda item: (not np.array_equal(item[0], local), int(item[0].min())))
        grown = _grow(q, tree, local, poses, pitch)
        if grown is None:
            continue
        master, maps, errors, seams = grown
        for seam in seams:
            seam['stations'] = available[seam['stations']].tolist()
            taken.update(seam['stations'])
        instances = []
        for (_, matrix, shift), row, err in zip(poses, maps, errors):
            instances.append(dict(stations=available[row].tolist(), matrix=np.c_[matrix, shift].tolist(),
                                  reflect=bool(np.linalg.det(matrix) < 0), max_error_mm=float(err.max())))
        results.append(dict(kind='repeated_neighbourhood', status='REVIEW',
                            seed_positions=np.searchsorted(master, local).tolist(),
                            instances=instances, seams=seams))
        taken.update(available[maps].ravel().tolist())
    return results
