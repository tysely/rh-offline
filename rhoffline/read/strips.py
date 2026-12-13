"""Recover a repeated translation across an entire elongated piece."""
import numpy as np
from scipy.spatial import cKDTree


def strip_repeat(points, pitch):
    """Use one extreme station to propose steps, then verify all translated paths."""
    if len(points) < 24:
        return
    values, axes = np.linalg.eigh(np.cov(points.T))
    if values[1] < 9 * values[0]:
        return
    axis = axes[:, 1]
    if axis[np.argmax(abs(axis))] < 0:
        axis = -axis
    along = points @ axis
    width = np.ptp(points @ axes[:, 0])
    if width < 1.5 * pitch:
        return
    tree = cKDTree(points)
    origin = points[along.argmin()]
    # Each path has at least three members. Probe a spread of interior
    # stations before paying for a full match on long strips.
    span = np.ptp(along)
    probes = points[np.argsort(along)[:len(points)//2]]
    probes = probes[::max(1, len(probes)//24)]
    for idx in np.argsort(along):
        step = points[idx] - origin
        length = step @ axis
        if length < 0.8 * pitch:
            continue
        if length > span / 2 + .2 * pitch:
            break
        if np.any(tree.query(probes + step)[0] > .32 * pitch):
            continue
        distances, targets = tree.query(points + step)
        valid = distances <= .32 * pitch
        if valid.sum() < 2 * len(points) / 3:
            continue
        step = np.median(points[targets[valid]] - points[valid], axis=0)
        distances, targets = tree.query(points + step)
        starts = np.flatnonzero(distances <= .15 * pitch)
        ends = targets[starts]
        if len(np.unique(ends)) != len(ends):
            continue
        links = dict(zip(starts.tolist(), ends.tolist()))
        roots = sorted(set(range(len(points))) - set(links.values()), key=along.__getitem__)
        if not roots:
            continue
        paths = []
        for root in roots:
            path = [root]
            while path[-1] in links:
                path.append(links[path[-1]])
            paths.append(path)
        count = min(map(len, paths))
        if count < 3 or max(map(len, paths)) > count + 1:
            continue
        # Only boundary stations may participate in one extra translation.
        shared = [path for path in paths if len(path) > count]
        # Interlocking units may overlap in projection. Require equal
        # path lengths there so the seam does not become ambiguous.
        overlap = float(np.ptp(along[roots]) - step @ axis)
        if overlap > .15*pitch and shared:
            continue
        if any(along[path[0]] > along.min() + .15 * pitch or
               along[path[-1]] < along.max() - .15 * pitch for path in shared):
            continue
        if sum(map(len, paths)) != len(points):
            continue
        # Check accumulated error against the master, including the last end.
        residual = max(np.linalg.norm(points[path] - points[path[0]] -
                                      np.outer(np.arange(len(path)), step), axis=1).max()
                       for path in paths)
        if residual > .15 * pitch:
            continue
        if len(roots) < 8:
            return  # Trivial row or grid period. Avoid promoting a multiple.
        units = [[path[i] for path in paths] + [path[i+1] for path in shared]
                 for i in range(count)]
        projection = points[units[0]] @ (step / np.linalg.norm(step))
        projected_overlap = max(0., float(np.ptp(projection) - np.linalg.norm(step)))
        return dict(kind='translated_strip', status='REVIEW', step_mm=step.tolist(),
                    units=units, projected_overlap_mm=projected_overlap,
                    shared_stations=[path[1:-1] for path in shared],
                    max_error_mm=float(residual))

