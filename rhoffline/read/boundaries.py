"""Identify long continuous dividers and exposed convex or concave edges."""
import numpy as np
from scipy.spatial import cKDTree


def continuous_courses(points, classes, active, pitch):
    if not active:
        return []
    tree = cKDTree(points[sorted(active)])
    result, interior = [], []
    for cls in classes:
        for trace in cls['courses']:
            if trace['closed'] or len(trace['indices']) < 20:
                continue
            for cp in [cls, *cls['copies']]:
                ids = [cp['stations'][i] for i in trace['indices']]
                if not active.issuperset(ids):
                    continue
                q = points[ids]
                v = np.diff(q, axis=0)
                steps = np.linalg.norm(v, axis=1)
                if steps.min() < .8*pitch or steps.max() > 1.25*pitch:
                    continue
                unit = v/steps[:, None]
                turn = np.degrees(np.diff(np.unwrap(np.arctan2(unit[:,1],unit[:,0]))))
                if np.linalg.norm(q-np.linspace(q[0],q[-1],len(q)), axis=1).max() < .2*pitch:
                    kind = 'straight_course'
                elif (45 <= abs(turn.sum()) <= 205 and abs(turn).max() <= 15 and
                      abs(turn.sum()) >= .95*abs(turn).sum()):
                    kind = 'curved_edge'
                else:
                    continue
                test = (q[:-1]+q[1:])/2
                normal = unit[:, ::-1]*[-1,1]
                occupied = [float(np.mean(tree.query(test+sign*normal*pitch)[0] < .96*pitch))
                            for sign in [-1,1]]
                record = dict(kind=kind, status='REVIEW', stations=ids, turn_deg=float(turn.sum()),
                              side_occupancy=occupied)
                if kind == 'curved_edge' and (min(occupied) > .05 or max(occupied) < .4):
                    interior.append(record)
                else:
                    result.append(record)
    _parallel_edges(points, result, interior, pitch)
    return result


def _parallel_edges(points, result, interior, pitch):
    from shapely import LineString, points as sites, distance
    for edge in [r for r in result if r['kind']=='curved_edge']:
        current = edge
        while interior:
            choices = []
            a = points[current['stations']]
            for index, other in enumerate(interior):
                if abs(abs(other['turn_deg'])-abs(current['turn_deg'])) > 10:
                    continue
                b = points[other['stations']]
                direct = np.linalg.norm(a[[0,-1]]-b[[0,-1]],axis=1).max()
                reverse = np.linalg.norm(a[[0,-1]]-b[[-1,0]],axis=1).max()
                if min(direct,reverse) > 1.4*pitch:
                    continue
                gap = np.r_[distance(LineString(a),sites(b)),distance(LineString(b),sites(a))]
                if gap.min() >= .75*pitch and gap.max() <= 1.25*pitch and np.ptp(gap) <= .22*pitch:
                    choices.append((index,reverse<direct,float(gap.mean())))
            if len(choices)!=1:
                break
            index, reverse, gap = choices[0]
            other = interior.pop(index)
            if reverse:
                other['stations'].reverse()
                other['side_occupancy'].reverse()
                other['turn_deg'] *= -1
            other['parallel_to_start'] = current['stations'][0]
            other['mean_offset_mm'] = gap
            other['kind'] = 'parallel_edge'
            result.append(other)
            current = other


def residual_lines(points, free, pitch):
    # After removing complete motifs, straight attachments can be shorter
    # than a full course. Require a family of similarly directed runs.
    from .pieces import pieces
    if len(free) < 20:
        return []
    ids = np.array(sorted(free))
    labels = pieces(points[ids],pitch,link=1.27)
    rows = []
    for k in np.flatnonzero(np.bincount(labels) >= 5):
        line = ids[labels==k]
        a = points[line]
        axis = np.linalg.eigh(np.cov(a.T))[1][:,-1]
        order = np.argsort(a @ axis)
        p = a[order]
        residual = np.linalg.norm(p-np.linspace(p[0],p[-1],len(p)),axis=1).max()
        if residual <= .1*pitch and np.linalg.norm(p[-1]-p[0]) >= .8*pitch*(len(p)-1):
            rows.append((axis,line[order].tolist(),float(residual)))
    result = []
    for axis, row, error in rows:
        if sum(abs(axis@direction) > .9998 for direction,_,_ in rows) >= 4:
            result.append(dict(kind='straight_course',status='REVIEW',stations=row,
                               max_error_mm=error, after_motif_separation=True))
    return result
