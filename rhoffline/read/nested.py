"""Nested paths within a whole piece. Geometric containment does not close an open row."""
import numpy as np
from shapely import Polygon, contains_xy


def _inspect(q, courses, pitch):
    remaining = set(range(len(q)))
    parent = None
    rows = []
    for trace in sorted(courses, key=lambda t:-len(t['indices'])):
        ids = trace['indices']
        if len(ids) < 12 or not remaining.issuperset(ids):
            break
        p = q[ids]
        lengths = np.linalg.norm(np.diff(p,axis=0),axis=1)
        gap = float(np.linalg.norm(p[0]-p[-1]))
        if lengths.min()<.8*pitch or lengths.max()>1.25*pitch or gap > 2.5*pitch:
            break
        if trace['closed'] and not .8*pitch <= gap <= 1.25*pitch:
            break
        # Use a chord only for the containment query. Never emit a new edge.
        polygon = Polygon(p)
        if not polygon.is_valid or (parent is not None and (
                not parent.contains(polygon) or parent.boundary.distance(polygon.boundary)<.55*pitch)):
            break
        if set(np.flatnonzero(contains_xy(polygon,*q.T))) != remaining-set(ids):
            break
        rows.append(dict(stations=ids,closed=bool(trace['closed']),end_gap_mm=gap,
                         source_ends=[ids[0],ids[-1]]))
        remaining.difference_update(ids)
        parent = polygon
    if len(rows)<3 or len(remaining)>.25*len(q):
        return
    return rows,sorted(remaining)


def nested_piece(points, cls, pitch):
    """Verify the same ordered rows on every proved copy."""
    gaps = []
    for cp in [cls,*cls['copies']]:
        result = _inspect(points[cp['stations']],cls['courses'],pitch)
        if not result:
            return
        rows, interior = result
        if not gaps:
            master = rows
            core = interior
        elif interior != core:
            return
        gaps.append([row['end_gap_mm'] for row in rows])
    return dict(kind='nested_paths',status='REVIEW',rows=master,interior=core,instance_end_gaps_mm=gaps)


def measured_rings(q,pitch):
    """Allow nonuniform angles only when every ring has measured radial and chord support."""
    if len(q)<6:
        return
    centre = q.mean(0)
    d = np.linalg.norm(q-centre,axis=1)
    ids = np.argsort(d)
    if d[ids[0]]>.1*pitch:
        return
    groups = np.split(ids[1:],np.flatnonzero(np.diff(d[ids[1:]])>.5*pitch)+1)
    rows = []
    for members in groups:
        if len(members)<5 or np.ptp(d[members])>.12*pitch:
            return
        offset = q[members]-centre
        order = members[np.argsort(np.arctan2(offset[:,1],offset[:,0]))]
        chord = np.linalg.norm(q[order]-q[np.roll(order,1)],axis=1)
        if chord.min()<.8*pitch or chord.max()>1.25*pitch:
            return
        rows.append(dict(stations=order.tolist(),radius_mm=float(d[members].mean()),
                         min_chord_mm=float(chord.min()),max_chord_mm=float(chord.max())))
    return dict(centre_mm=centre.tolist(),centre_station=int(ids[0]),rings=rows)
