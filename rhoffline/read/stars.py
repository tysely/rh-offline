"""Find filled pointed motifs even when surrounding strokes split the outlines."""
from itertools import permutations

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from shapely import Polygon, contains_xy

from .pieces import pieces


def _fit(source, target):
    # Both handednesses are valid. Do not force a reflection into a rotation.
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((target-b).T @ (source-a))
    matrix = u @ vt
    return matrix, b-matrix@a


def _align(seed, target, tree, pitch):
    """Use a central triangle as a proposal only, then fit the dense patch."""
    points = tree.data
    a = points[tree.query(seed.mean(0), k=3)[1]]
    b = points[tree.query(target.mean(0), k=3)[1]]
    best = None
    for order in permutations(range(3)):
        matrix, shift = _fit(a,b[list(order)])
        for _ in range(2):
            d, ids = tree.query(seed@matrix.T+shift)
            good = d < .12*pitch
            if good.sum() < .6*len(seed) or len(np.unique(ids[good])) != good.sum():
                break
            matrix, shift = _fit(seed[good],points[ids[good]])
        else:
            d, ids = tree.query(seed@matrix.T+shift)
            support = d < .08*pitch
            if (support.sum() >= .85*len(seed) and
                    np.linalg.norm((seed@matrix.T+shift).mean(0)-target.mean(0)) < 1.5*pitch):
                score = (int(support.sum()), -float(np.median(d)))
                if best is None or score > best[0]:
                    best = score, matrix, shift
    return best


def _shape(points, pitch):
    local = points-points.mean(0)
    if np.linalg.eigvalsh(np.cov(local.T))[0] < pitch**2:
        return
    hull = ConvexHull(local).vertices
    n = len(hull)
    if not 4 <= n <= 12:
        return
    radii = np.linalg.norm(local,axis=1)
    angles = np.arctan2(local[:,1],local[:,0])
    tips = hull[np.argsort(angles[hull])]
    intervals = np.diff(np.r_[angles[tips],angles[tips[0]]+2*np.pi])
    if np.ptp(radii[tips]) > .25*pitch or abs(intervals-2*np.pi/n).max() > .07:
        return
    valleys = []
    for angle, step in zip(angles[tips], intervals):
        delta = np.angle(np.exp(1j*(angles-angle-step/2)))
        sector = np.flatnonzero(abs(delta)<step/8)
        if not len(sector):
            return
        inner = sector[radii[sector].argmax()]
        if not .2*radii[tips].mean() < radii[inner] < .72*radii[tips].mean():
            return
        valleys.append(int(inner))
    return dict(tips=tips.tolist(), valley_samples=valleys, centre_mm=points.mean(0).tolist())


def _common(tree, seed, poses, pitch):
    # Require support at every placement before taking the connected part.
    p = tree.data
    radius = np.linalg.norm(seed-seed.mean(0), axis=1).max() + 3*pitch
    near = np.array(sorted(tree.query_ball_point(seed.mean(0),radius)))
    maps, errors = [], []
    for matrix, shift in poses:
        d, ids = tree.query(p[near]@matrix.T+shift)
        maps.append(ids)
        errors.append(d)
    maps, errors = np.asarray(maps), np.asarray(errors)
    select = np.flatnonzero(errors.max(0) <= .08*pitch)
    if len(select) < .85*len(seed):
        return
    labels = pieces(p[near[select]],pitch,link=1.32)
    keep = select[labels==0]
    members = maps[:,keep]
    if len(keep) < .85*len(seed) or len(np.unique(members)) != members.size:
        return
    result = []
    for (matrix, shift), ids, d in zip(poses,members,errors[:,keep]):
        shape = _shape(p[ids],pitch)
        if not shape or pieces(p[ids],pitch,link=1.32).max():
            return
        result.append(dict(stations=ids.tolist(), matrix=np.c_[matrix,shift].tolist(),
                           max_error_mm=float(d.max()),**shape))
    if len({len(cp['tips']) for cp in result}) != 1:
        return
    # A disconnected hub may sit inside the innermost contour. Require
    # every interior station and the same correspondence at every copy.
    center_sets = []
    for cp in result:
        centre = np.array(cp['centre_mm'])
        radius = np.linalg.norm(p[cp['stations']]-centre, axis=1).min()
        center_sets.append(set(tree.query_ball_point(centre, radius-.15*pitch)))
    master = sorted(center_sets[0])
    if any(center_sets):
        if not master:
            return
        for cp, inside in zip(result, center_sets):
            transform = np.asarray(cp['matrix'])
            error, targets = tree.query(p[master]@transform[:,:2].T+transform[:,2])
            if set(targets.tolist()) != inside or len(inside)!=len(master) or error.max()>.08*pitch:
                return
            cp['hub_stations'] = targets.tolist()
            cp['max_error_mm'] = max(cp['max_error_mm'],float(error.max()))
    # A damaged instance must not silently remove an internal station
    # from all the others. Outside the tip/valley polygon the surrounding
    # strokes are ambiguous and remain with their own interpretation.
    for cp in result:
        ids = np.array(cp['stations'])
        boundary = np.c_[cp['tips'],cp['valley_samples']].ravel()
        polygon = Polygon(p[ids[boundary]])
        inside = set(np.flatnonzero(contains_xy(polygon,*p.T)))
        if not polygon.is_valid or inside-set(ids)-set(cp.get('hub_stations', [])):
            return
    return result


def repeated_stars(points,pitch):
    if len(points) < 72:
        return []
    tree = cKDTree(points)
    dense = points[tree.query(points,k=4)[0][:,3] < 1.13*pitch]
    if len(dense)<72:
        return []
    labels = pieces(dense,pitch,link=1.4)
    regions = []
    for k,n in enumerate(np.bincount(labels)):
        if n < 24:
            continue
        patch = dense[labels==k]
        low,high = np.linalg.eigvalsh(np.cov(patch.T))
        if low > .4*high:
            regions.append(patch)
    result, used = [], set()
    for i,seed in enumerate(regions):
        if i in used:
            continue
        poses = [(np.eye(2),np.zeros(2))]
        group = [i]
        for j in range(i+1,len(regions)):
            target = regions[j]
            if j in used or len(target) < .85*len(seed):
                continue
            fit = _align(seed,target,tree,pitch)
            if fit:
                poses.append(fit[1:])
                group.append(j)
        if len(group)<3:
            continue
        matched = _common(tree,seed,poses,pitch)
        if matched:
            result.append(dict(kind='repeated_star',status='REVIEW',instances=matched))
            used.update(group)
    return result
