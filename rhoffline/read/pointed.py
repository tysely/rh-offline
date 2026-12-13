"""Recover pointed nested outlines without editing the original course partition."""
import numpy as np
from shapely import contains_xy
from shapely.geometry import Polygon

from . import repeats
from .concentric import concentric


def _outline(points, course, pitch):
    ids = np.asarray(course['indices'], int)
    if len(ids) < 12:
        return
    p = points[ids]
    edges = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < .8*pitch or lengths.max() > 1.25*pitch:
        return
    unit = edges / lengths[:, None]
    cosine = (-np.roll(unit, 1, axis=0) * unit).sum(axis=1)
    angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    tip = int(angles.argmin())
    if angles[tip] > 100 or np.partition(angles, 1)[1] < 130:
        return
    if not course['closed'] and tip not in (0, len(ids)-1):
        return
    poly = Polygon(p)
    if not poly.is_valid or poly.area <= 0:
        return
    direction = p[tip] - p.mean(axis=0)
    if np.linalg.norm(direction) < pitch:
        return
    # Reject inward notches. The tip must project beyond the rest of the row.
    if (p @ direction).argmax() != tip:
        return
    row = dict(stations=np.roll(ids, -tip).tolist(), tip_angle_deg=float(angles[tip]),
               source_ends=ids[[0, -1]].tolist(), inferred_closure=not course['closed'],
               end_gap_mm=float(lengths[-1]))
    return poly, direction / np.linalg.norm(direction), row


def pointed_motifs(points, courses, pitch):
    candidates = []
    for course in courses:
        outline = _outline(points, course, pitch)
        if outline:
            candidates.append(outline)
    candidates.sort(key=lambda item: -item[0].area)
    used = set()
    motifs = []
    for outer, axis, first in candidates:
        if first['stations'][0] in used:
            continue
        rows = [first]
        inner = outer
        for poly, direction, row in candidates:
            if poly.area >= inner.area or axis @ direction < .96:
                continue
            if not inner.contains(poly) or inner.boundary.distance(poly.boundary) < .5*pitch:
                continue
            rows.append(row)
            inner = poly
        if len(rows) < 3:
            continue
        inside = np.flatnonzero(contains_xy(inner, *points.T))
        core = concentric(points[inside], pitch)
        if not core:
            continue
        ids = [i for row in rows for i in row['stations']] + inside.tolist()
        # No orphan stations or competing contours between the selected rows.
        if (len(set(ids)) != len(ids) or used.intersection(ids) or
                set(np.flatnonzero(contains_xy(outer, *points.T))) != set(ids[len(first['stations']):])):
            continue
        used.update(ids)
        motif = dict(kind='pointed_motif', status='REVIEW', outlines=rows, stations=ids,
                     core_stations=inside.tolist(), core=core)
        for master in motifs:
            if 'master_tip' in master:
                continue
            match = repeats.match(points[master['stations']], points[ids], .08*pitch)
            if match:
                motif.update(master_tip=master['stations'][0], correspondence=match)
                break
        motifs.append(motif)
    return motifs
