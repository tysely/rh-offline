"""Ordered fans of measured courses with optional sparse rows in the gaps."""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _chains(points, rows, pitch):
    # Each node has an orientation: the last station is the spreading end.
    oriented = [ids for row in rows for ids in (row, row[::-1])]
    ends = points[[row[-1] for row in oriented]]
    vectors = ends - points[[row[0] for row in oriented]]
    lengths = np.linalg.norm(vectors, axis=1)
    unit = vectors / lengths[:, None]
    options = defaultdict(list)
    for a, b in sorted(cKDTree(ends).query_pairs(12*pitch)):
        angle = np.degrees(np.arctan2(_cross(unit[a], unit[b]), unit[a] @ unit[b]))
        if not 1.5 <= abs(angle) <= 18:
            continue
        if angle < 0:
            a, b = b, a
        delta = ends[b] - ends[a]
        normal = unit[a] + unit[b]
        normal /= np.linalg.norm(normal)
        span = _cross(normal, delta)
        if span < 1.5*pitch or abs(delta @ normal) > .75*span:
            continue
        # At the start of the common length the lines must be closer and
        # still in the same order. No assumption of a common origin.
        common = min(lengths[a], lengths[b])
        inner = _cross(normal, delta - common*(unit[b] - unit[a]))
        if not .4*pitch < inner < .9*span:
            continue
        options[a, 1].append((span, b))
        options[b, -1].append((span, a))
    links = {}
    for (a, sign), choices in options.items():
        if sign == 1:
            b = min(choices)[1]
            if min(options[b, -1])[1] == a:
                links[a] = b
    for a in sorted(set(links)-set(links.values())):
        chain = [a]
        while chain[-1] in links and links[chain[-1]] not in chain:
            chain.append(links[chain[-1]])
        if len(chain) >= 5 and len({i//2 for i in chain}) == len(chain):
            yield [oriented[i] for i in chain]


def _between(points, tree, available, first, second, pitch):
    ends = np.array([first[-1], second[-1]])
    mid = ends.mean(0)
    width = np.linalg.norm(ends[0]-ends[1])
    axis = ends - [first[0], second[0]]
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    inward = -axis.mean(0)
    inward /= np.linalg.norm(inward)
    def candidates(origin, radius):
        ids = available[tree.query_ball_point(origin, radius)]
        v = points[ids] - ends[0]
        w = points[ids] - ends[1]
        return ids[(_cross(axis[0], v) > .6*pitch) & (_cross(axis[1], w) < -.6*pitch)]
    seeds = candidates(mid, .36*width)
    paths = []
    for start in seeds:
        path = [int(start)]
        direction = inward
        step = None
        while True:
            current = points[path[-1]]
            ids = candidates(current, 2.55*pitch)
            v = points[ids]-current
            distance = np.linalg.norm(v, axis=1)
            valid = (distance > 1.35*pitch) & (v @ direction > .98*distance)
            if step is not None:
                valid &= (abs(distance-step) < .08*pitch) & (v @ direction > .993*distance)
            if valid.sum() != 1:
                break
            j = int(ids[valid][0])
            if j in path:
                break
            path.append(j)
            step = distance[valid][0]
            direction = v[valid][0] / step
        if len(path) >= 8:
            paths.append(path)
    if not paths:
        return []
    best = max(paths, key=len)
    if any(not set(path).issubset(best) for path in paths):
        return []
    return best[::-1]


def fans(points, classes, pitch, reserved=()):
    rows = []
    traces = {}
    for cls in classes:
        for course in cls['courses']:
            if course['closed'] or len(course['indices']) < 7:
                continue
            for cp in [cls, *cls['copies']]:
                ids = [cp['stations'][i] for i in course['indices']]
                p = points[ids]
                core = ids
                if np.linalg.norm(p-np.linspace(p[0], p[-1], len(p)), axis=1).max() > .1*pitch:
                    # Preserve bent ends in the source trace. Use only the
                    # verified straight run for ordering and spacing.
                    diff = np.diff(p, axis=0)
                    angles = np.unwrap(np.arctan2(diff[:, 1], diff[:, 0]))
                    cuts = np.flatnonzero(abs(np.diff(angles)) > np.radians(3)) + 1
                    run = max(np.split(np.arange(len(diff)), cuts), key=len)
                    core = ids[run[0]:run[-1]+2]
                    if len(core) < max(7, len(ids)/2):
                        continue
                    p = points[core]
                    if np.linalg.norm(p-np.linspace(p[0], p[-1], len(p)), axis=1).max() > .1*pitch:
                        continue
                step = np.linalg.norm(p[-1]-p[0])/(len(p)-1)
                if .8*pitch <= step <= 1.25*pitch:
                    rows.append(core)
                    traces[core[0]] = ids
                    traces[core[-1]] = ids[::-1]
    occupied = set(reserved)
    rows = [row for row in rows if not occupied.intersection(row)]
    available = np.array(sorted({i for cls in classes for cp in [cls, *cls['copies']]
                                 for i in cp['stations']} - occupied - {i for row in rows for i in row}), int)
    tree = cKDTree(points[available])
    result = []
    for chain in _chains(points, rows, pitch):
        primary = {i for row in chain for i in row}
        if occupied.intersection(primary):
            continue
        gaps = [_between(points, tree, available, points[a], points[b], pitch)
                for a,b in zip(chain, chain[1:])]
        extra = [i for row in gaps for i in row]
        if len(set(extra)) != len(extra) or occupied.intersection(extra):
            continue
        occupied.update(primary)
        occupied.update(extra)
        result.append(dict(kind='fan', status='REVIEW', rows=chain, between=gaps,
                           traced_rows=[traces[row[0]] for row in chain]))
    for fan in result:
        active = np.asarray(sorted(set(available.tolist()) - occupied | {row[-1] for row in fan['rows']}), int)
        groups = terminals(points, fan, active, pitch)
        extensions = [i for group in groups for cp in group for i in cp['stations'][1:]]
        if len(extensions) == len(set(extensions)) and not occupied.intersection(extensions):
            fan['terminal_groups'] = groups
            occupied.update(extensions)
            if groups:
                matched = {cp['row'] for group in groups for cp in group}
                fan['unconfirmed_terminal_rows'] = sorted(set(range(len(fan['rows']))) - matched)
        elif groups:
            fan['terminal_conflict'] = True
            fan['unconfirmed_terminal_rows'] = list(range(len(fan['rows'])))
    return result


def _terminal(points, tree, active, row, pitch):
    """Follow both sides of a symmetric terminal from the last shaft station."""
    base = points[row[-1]]
    axis = base - points[row[0]]
    axis /= np.linalg.norm(axis)
    ids = active[tree.query_ball_point(base, 6.5*pitch)]
    local = (points[ids]-base) @ np.array([axis, [-axis[1], axis[0]]]).T / pitch
    x, y = local.T
    on_axis = np.flatnonzero((x > .35) & (abs(y) < .15))
    if not len(on_axis):
        return
    end = on_axis[x[on_axis].argmin()]
    if x[end] < 1.6:
        return
    middle = (x > .2) & (x < x[end]-.2) & (abs(y) < min(2., .5*x[end]))
    sides = []
    for sign in [1, -1]:
        indices = np.flatnonzero(middle & (sign*y > .15))
        sides.append(indices[np.argsort(x[indices])])
    left, right = sides
    if len(left) < 2 or len(left) != len(right):
        return
    if np.max(np.linalg.norm(local[left]-local[right]*[1,-1], axis=1)) > .12:
        return
    loop = np.r_[np.flatnonzero(ids == row[-1]), left, end, right[::-1]]
    polygon = local[loop]
    edges = np.roll(polygon, -1, axis=0)-polygon
    chords = np.linalg.norm(edges, axis=1)
    if chords.min() < .8 or chords.max() > 1.25:
        return
    if np.any(_cross(edges, np.roll(edges, -1, axis=0)) >= 0):
        return
    return ids[loop], polygon


def terminals(points, fan, active, pitch):
    """Require agreement across neighbouring rays and keep the shaft join once."""
    tree = cKDTree(points[active])
    fits = [_terminal(points, tree, active, row, pitch) for row in fan['rows']]
    result = []
    used = set()
    for k, fit in enumerate(fits):
        if fit is None or k in used:
            continue
        _, prototype = fit
        members = []
        for j, other in enumerate(fits):
            if other is None or j in used or len(other[0]) != len(prototype):
                continue
            error = np.linalg.norm(other[1]-prototype, axis=1).max()
            if error <= .08:
                members.append(dict(row=j, stations=other[0].tolist(), max_error_mm=float(error*pitch)))
        if len(members) >= 3:
            used.update(m['row'] for m in members)
            result.append(members)
    return result
