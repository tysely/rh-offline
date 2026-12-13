"""Repeated small ornaments distributed around a centre and sparse square fields."""
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .pieces import pieces
from .repeats import match


def radial_groups(points, free, pitch):
    """Require congruent components, a complete circuit and consistent orientation."""
    if len(free) < 24:
        return []
    ids = np.asarray(sorted(free))
    labels = pieces(points[ids], pitch, link=1.25)
    buckets = defaultdict(list)
    for k, n in enumerate(np.bincount(labels)):
        if 4 <= n <= 64:
            buckets[n].append(ids[labels == k])
    result = []
    for group in buckets.values():
        if len(group) < 6:
            continue
        # A rotation-invariant radial signature cheaply filters candidates.
        families = []
        for row in group:
            p = points[row]
            key = np.sort(np.linalg.norm(p-p.mean(0),axis=1))
            for sample, members in families:
                if np.max(abs(sample-key)) <= .16*pitch:
                    members.append(row)
                    break
            else:
                families.append((key,[row]))
        for _, members in families:
            if len(members) < 6:
                continue
            centres = np.array([points[row].mean(0) for row in members])
            origin = centres.mean(0)
            vectors = centres-origin
            radii = np.linalg.norm(vectors,axis=1)
            if radii.mean() < 3*pitch or np.ptp(radii) > .6*pitch:
                continue
            angles = np.arctan2(vectors[:,1], vectors[:,0])
            order = np.argsort(angles)
            intervals = np.diff(np.r_[angles[order], angles[order[0]]+2*np.pi])
            if np.max(abs(intervals/intervals.mean()-1)) > .15:
                continue
            instances = []
            for k in order:
                row = members[k]
                fit = match(points[members[order[0]]], points[row], .08*pitch)
                if not fit:
                    break
                major = np.linalg.eigh(np.cov(points[row].T))[1][:,-1]
                alignment = abs(major @ vectors[k])/radii[k]
                instances.append(dict(stations=row[fit['mapping']].tolist(), centre_mm=centres[k].tolist(),
                                      axis_cosine=float(alignment), max_error_mm=fit['residual'],
                                      matrix=fit['matrix']))
            else:
                if np.ptp([i['axis_cosine'] for i in instances]) <= .1:
                    result.append(dict(kind='radial_group', status='REVIEW', instances=instances,
                                       centre_mm=origin.tolist(), radii_mm=radii[order].tolist(),
                                       intervals_deg=np.degrees(intervals).tolist()))
    return result


def sparse_lattice(points, free, pitch):
    """Estimate a dominant square lattice from isolated stations and verify site membership."""
    if len(free) < 16:
        return
    ids = np.asarray(sorted(free))
    q = points[ids]
    d, j = cKDTree(q).query(q,k=2)
    sparse = d[:,1] > 1.5*pitch
    if sparse.sum() < 16:
        return
    step = np.median(d[sparse,1])
    agree = abs(d[:,1]-step) < .05*pitch
    if agree.sum() < 12:
        return
    v = (q[j[:,1]]-q)[agree]
    # Four equivalent headings vote together even across the angular cut.
    heading = np.exp(4j*np.arctan2(v[:,1],v[:,0])).mean()
    if abs(heading) < .9:
        return
    theta = np.angle(heading)/4
    direction = np.exp(1j*theta)
    basis = step*np.array([[direction.real,direction.imag],[-direction.imag,direction.real]])
    q = q[sparse]
    ids = ids[sparse]
    raw = (q-q.mean(0)) @ np.linalg.inv(basis)
    phase = np.angle(np.exp(2j*np.pi*raw).mean(axis=0))/(2*np.pi)
    sites = np.rint(raw-phase).astype(int)
    origin = q.mean(0) + phase @ basis
    for tol in (.25, .1, .05):
        error = np.linalg.norm(q-origin-sites@basis,axis=1)
        keep = error <= tol*pitch
        if keep.sum() < 16:
            return
        z = sites[keep]
        a, b = z-z.mean(0), q[keep]-q[keep].mean(0)
        denom = (a*a).sum()
        if np.linalg.matrix_rank(a) != 2:
            return
        x = (a*b).sum()/denom
        y = (a[:,0]@b[:,1]-a[:,1]@b[:,0])/denom
        basis = np.array([[x,y],[-y,x]])
        origin = q[keep].mean(0)-z.mean(0)@basis
    lookup = {tuple(site) for site in z}
    if len(lookup) != len(z):
        return
    # Require direct neighbours along both axes. Do not invent missing sites.
    links = [sum(tuple(site+axis) in lookup for site in z) for axis in np.eye(2,dtype=int)]
    if min(links) < 4:
        return
    error = np.linalg.norm(q[keep]-origin-z@basis,axis=1)
    if error.max() > .05*pitch:
        return
    return dict(kind='sparse_lattice',status='REVIEW',stations=ids[keep].tolist(),sites=z.tolist(),
                origin_mm=origin.tolist(),basis_mm=basis.tolist(),max_error_mm=float(error.max()))


def mirrored_clusters(points, classes, free, pitch):
    """Group only non-collinear residual patches with complete reflected membership.

    Axes must come from the main piece. Isolated stations, straight fragments
    and unmatched variations remain unresolved. Each patch is referenced once.
    """
    result = []
    for cls in classes:
        mirrors = [h for h in cls.get('construction_hypotheses', ())
                   if h['kind'] in ('partial_mirror','approximate_mirror','course_mirror')]
        if not mirrors:
            continue
        bounds = points[cls['stations']]
        ids = np.array(sorted(free), int)
        p = points[ids]
        inside = ((p >= bounds.min(0)-pitch) & (p <= bounds.max(0)+pitch)).all(axis=1)
        ids = ids[inside]
        accepted = set()
        for link in (1.3, 1.9):
            if len(ids) < 6:
                break
            p = points[ids]
            labels = pieces(p, pitch, link=link)
            tree = cKDTree(p)
            sizes = np.bincount(labels)
            islands = {}
            for k in np.flatnonzero(sizes >= 3):
                row = np.flatnonzero(labels == k)
                if np.linalg.eigvalsh(np.cov(p[row].T))[0] < (.25*pitch)**2:
                    continue
                if link > 1.3 and (len(row) < 8 or np.median(tree.query(p[row],k=2)[0][:,1]) < 1.2*pitch):
                    continue
                islands[k] = row
            for mirror in mirrors:
                if 'axis_rad' in mirror:
                    angle = mirror['axis_rad']
                    normal = np.array([-np.sin(angle), np.cos(angle)])
                    intercept = normal @ bounds.mean(0)
                else:
                    normal = np.array(mirror['normal'])
                    intercept = mirror.get('intercept_mm', normal @ bounds.mean(0))
                offsets = p @ normal-intercept
                d, partner = tree.query(p-2*np.outer(offsets,normal))
                for k, row in islands.items():
                    target = partner[row]
                    j = labels[target[0]]
                    if j not in islands or j <= k or sizes[j] != sizes[k] or not np.all(labels[target] == j):
                        continue
                    if not np.array_equal(partner[target], row) or d[row].max() > .15*pitch:
                        continue
                    if not (np.all(offsets[row] < 0) or np.all(offsets[row] > 0)):
                        continue
                    stations = np.r_[ids[row], ids[target]].tolist()
                    if accepted.intersection(stations):
                        continue
                    accepted.update(stations)
                    result.append(dict(kind='mirrored_cluster', status='REVIEW', axis_class=cls['id'],
                                       normal=normal.tolist(), intercept_mm=float(intercept),
                                       master=ids[row].tolist(), copy=ids[target].tolist(),
                                       link_pitch=link, max_error_mm=float(d[row].max())))
            ids = np.array([i for i in ids if i not in accepted],int)
        free = free-accepted
    return result
