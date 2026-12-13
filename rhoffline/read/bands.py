"""Recover small regular rosettes between paired open or closed courses."""
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree
from shapely import LineString, Point, Polygon, STRtree, distance, points as sites


def _rosettes(points, ids, pitch):
    """Require a hub, a complete regular polygon and a distinct gap to its neighbours."""
    if len(ids) < 6:
        return []
    p = points[ids]
    d, j = cKDTree(p).query(p, k=10)
    found = []
    for n in range(4, 9):
        possible = ((d[:, 1] >= .8*pitch) & (d[:, n] <= 1.4*pitch)
                    & (d[:, n]-d[:, 1] < .12*pitch) & (d[:, n+1]-d[:, n] > .35*pitch))
        for i in np.flatnonzero(possible):
            ring = j[i, 1:n+1]
            v = p[ring]-p[i]
            angles = np.arctan2(v[:, 1], v[:, 0])
            order = np.argsort(angles)
            base = np.arange(n)*2*np.pi/n
            phase = np.angle(np.exp(1j*(angles[order]-base)).mean())
            radius = d[i, 1:n+1].mean()
            target = radius*np.c_[np.cos(base+phase), np.sin(base+phase)]
            error = np.linalg.norm(v[order]-target, axis=1).max()
            if error <= .065*pitch:
                found.append(dict(hub=int(ids[i]), ring=ids[ring[order]].tolist(),
                                  radius_mm=float(radius), max_error_mm=float(error)))
    uses = Counter(i for m in found for i in [m['hub'], *m['ring']])
    return [m for m in found if all(uses[i] == 1 for i in [m['hub'], *m['ring']])]


def _pairs(points, classes, free, pitch):
    """Only isolated pairs of simple curves, with spacing checked in both directions."""
    curves, rows = [], []
    for cls in classes:
        for course in cls['courses']:
            if len(course['indices']) < 10:
                continue
            for cp in [cls, *cls['copies']]:
                row = [cp['stations'][k] for k in course['indices']]
                if not free.issuperset(row):
                    continue
                line = LineString(points[row+[row[0]] if course['closed'] else row])
                steps = np.linalg.norm(np.diff(np.asarray(line.coords),axis=0),axis=1)
                if line.is_simple and steps.min() >= .78*pitch and steps.max() <= 1.25*pitch:
                    curves.append(line)
                    rows.append(row)
    tree = STRtree(curves)
    partners = defaultdict(list)
    for i, a in enumerate(curves):
        for j in tree.query(a, predicate='dwithin', distance=1.3*pitch):
            j = int(j)
            b = curves[j]
            if j <= i or a.is_ring != b.is_ring or a.distance(b) < .72*pitch:
                continue
            if max(distance(a,sites(b.coords)).max(),distance(b,sites(a.coords)).max()) > 1.3*pitch:
                continue
            if a.is_ring and not (Polygon(a).contains(Polygon(b)) or Polygon(b).contains(Polygon(a))):
                continue
            partners[i].append(j)
            partners[j].append(i)
    pairs = []
    for i, matches in partners.items():
        if len(matches) != 1:
            continue
        j = matches[0]
        if j > i and partners[j] == [i]:
            pairs.append((i,j))
    return curves, rows, pairs


def paired_bands(points, classes, free, pitch):
    """Use opposite-side projections to order repeated ornaments along real source rows."""
    curves, rows, pairs = _pairs(points, classes, free, pitch)
    if len(pairs) < 2:
        return []
    paired = {i for pair in pairs for i in pair}
    tree = STRtree(curves)
    flowers = _rosettes(points, np.array(sorted(free)), pitch)
    groups = defaultdict(list)
    centres = {}
    for flower in flowers:
        hub = Point(points[flower['hub']])
        close = []
        for idx in tree.query(hub, predicate='dwithin', distance=3.2*pitch):
            i = int(idx)
            if i in paired:
                close.append((hub.distance(curves[i]),i))
        close.sort()
        if len(close) < 2:
            continue
        (d1,i),(d2,j) = close[:2]
        if (min(i,j),max(i,j)) in pairs:
            if curves[i].is_ring and Polygon(curves[i]).contains(hub):
                centre = np.asarray(Polygon(curves[i]).centroid.coords)[0]
                if np.linalg.norm(centre-points[flower['hub']]) < .15*pitch:
                    centres[i] = flower
            continue
        if d1 < 1.55*pitch or d2-d1 > .55*pitch or curves[i].is_ring != curves[j].is_ring:
            continue
        i,j = sorted((i,j))
        a,b = curves[i],curves[j]
        ta,tb = a.project(hub),b.project(hub)
        if a.interpolate(ta).distance(b.interpolate(tb)) < .95*(d1+d2):
            continue
        groups[i,j].append((ta,tb,flower))
    result = []
    for (i,j), members in groups.items():
        if len(members) < 4 or len({len(m[2]['ring']) for m in members}) != 1:
            continue
        members.sort(key=lambda m:m[0])
        a,b = curves[i],curves[j]
        first, second, flowers = zip(*members)
        # The order must be the same on both courses, allowing reversal
        # and cyclic changes of the starting station on a ring.
        steps = np.diff(np.r_[first, first[0]+a.length] if a.is_ring else first)
        reverse = np.diff(np.r_[second, second[0]] if b.is_ring else second)
        if b.is_ring:
            reverse = (reverse + b.length/2) % b.length - b.length/2
        if not (np.all(reverse > 0) or np.all(reverse < 0)):
            continue
        if steps.min() < 2*pitch or steps.max() > 1.55*np.median(steps):
            continue
        rails = [next(pair for pair in pairs if k in pair) for k in (i,j)]
        if any({m['hub'],*m['ring']}.intersection(rows[k]) for m in flowers for pair in rails for k in pair):
            continue
        result.append(dict(kind='rosette_band', status='REVIEW', closed=a.is_ring,
                           borders=[[rows[k],rows[next(x for x in pair if x != k)]] for k,pair in zip((i,j),rails)],
                           rosettes=list(flowers), intervals_mm=steps.tolist(),
                           centre_rosettes=[centres[k] for pair in rails for k in pair if k in centres]))
    return result
