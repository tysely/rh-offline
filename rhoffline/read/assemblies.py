"""Design-level relationships across pieces. All indices here are source indices."""
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from shapely import Polygon, contains_xy

from .repeats import apply


def framed_repeats(points, classes, pitch):
    """A complete interior class must explain each surrounding course too."""
    interiors = {}
    for cls in classes:
        if not cls['copies'] or len(cls['stations']) < 5:
            continue
        for instance in [cls, *cls['copies']]:
            interiors[frozenset(instance['stations'])] = cls['id']
    if not interiors:
        return []
    active = np.array([i for cls in classes for cp in [cls, *cls['copies']] for i in cp['stations']])
    tree = cKDTree(points[active])
    frames = defaultdict(list)
    for cls in classes:
        for trace in cls['courses']:
            if len(trace['indices']) < 10:
                continue
            for cp in [cls, *cls['copies']]:
                ids = np.asarray(cp['stations'])[trace['indices']]
                ring = points[ids]
                gaps = np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1)
                if gaps.min() < .8*pitch or gaps.max() > 1.25*pitch:
                    continue
                poly = Polygon(ring)
                if not poly.is_valid:
                    continue
                centre = ring.mean(0)
                candidates = active[tree.query_ball_point(centre, np.linalg.norm(ring-centre, axis=1).max())]
                inside = frozenset(candidates[contains_xy(poly, *points[candidates].T)])
                if inside in interiors and interiors[inside] != cls['id']:
                    frames[inside].append((ids, trace['closed']))
    result = []
    for cls in classes:
        instances = [cls, *cls['copies']]
        keys = [frozenset(cp['stations']) for cp in instances]
        if not all(len(frames.get(key, [])) == 1 for key in keys):
            continue
        base = points[frames[keys[0]][0][0]]
        members = []
        for key, cp in zip(keys, instances):
            ids, closed = frames[key][0]
            if len(ids) != len(base):
                break
            expected = base if cp is cls else apply(cp['matrix'], base)
            error, order = cKDTree(points[ids]).query(expected)
            # Require the same cyclic neighbours, including at the inferred join.
            steps = np.diff(np.r_[order, order[0]]) % len(ids)
            if error.max() > .08*pitch or not (np.all(steps == 1) or np.all(steps == len(ids)-1)):
                break
            members.append(dict(outline=ids[order].tolist(), interior=cp['stations'],
                                inferred_closure=not closed, source_ends=ids[[0,-1]].tolist(),
                                max_outline_error_mm=float(error.max())))
        else:
            result.append(dict(kind='framed_repeat', status='REVIEW', interior_class=cls['id'],
                               instances=members))
    return result


def linked_trims(points, classes, groups, pitch):
    """Associate detached ornaments with a strip only under its full repeat transform."""
    fields = [g for g in groups if g['kind'] == 'translated_field']
    for group in fields:
        matches = []
        for cls in classes:
            for pattern in cls.get('construction_hypotheses', []):
                if pattern['kind'] != 'translated_strip':
                    continue
                for copy, cp in enumerate([cls,*cls['copies']]):
                    step = np.array(pattern['step_mm'])
                    if copy:
                        step = np.array(cp['matrix'])[:,:2] @ step
                    count = len(pattern['units'])
                    if any(len(path) != count for path in group['paths']):
                        continue
                    paths = np.array(group['paths'])
                    if step @ group['step_mm'] < 0:
                        paths = paths[:,::-1]
                    expected = points[paths[:, :1]] + np.outer(np.arange(count),step)
                    error = np.linalg.norm(points[paths]-expected,axis=2).max()
                    if error > .08*pitch:
                        continue
                    units = [np.asarray(cp['stations'])[row] for row in pattern['units']]
                    # Each ornament must sit within or close to its own unit.
                    # This excludes separate distant trims with the same step.
                    near = [cKDTree(points[u]).query(points[a])[0] for u,a in zip(units,paths.T)]
                    if np.max(near) > 4*pitch:
                        continue
                    matches.append(dict(strip_class=cls['id'], copy=copy,
                                        companions=paths.T.tolist(), max_error_mm=float(error)))
        if len(matches) == 1:
            group['linked_strip'] = matches[0]
