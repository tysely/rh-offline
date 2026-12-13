"""Review evidence for separate concentric motifs and their placement."""
import numpy as np


def concentric(points, pitch):
    """Require a complete regular polygon on every radial layer."""
    if len(points) < 8:
        return
    centre = points.mean(axis=0)
    delta = points - centre
    radii = np.linalg.norm(delta, axis=1)
    order = np.argsort(radii)
    groups = np.split(order, np.flatnonzero(np.diff(radii[order]) > .45 * pitch) + 1)
    hub = None
    tol = .1 * pitch
    if radii[order[0]] <= tol and len(groups[0]) == 1:
        hub = int(groups.pop(0)[0])
    if len(groups) < 2 or any(len(g) < 4 for g in groups):
        return
    rings = []
    for group in groups:
        radius = radii[group].mean()
        angles = np.arctan2(delta[group, 1], delta[group, 0])
        ids = group[np.argsort(angles)]
        offsets = np.arange(len(ids)) * (2 * np.pi / len(ids))
        phase = np.angle(np.exp(1j * (np.sort(angles) - offsets)).mean())
        ideal = radius * np.column_stack((np.cos(phase + offsets), np.sin(phase + offsets)))
        error = np.linalg.norm(delta[ids] - ideal, axis=1).max()
        if error > tol:
            return
        rings.append(dict(stations=ids.tolist(), radius_mm=float(radius),
                          phase_rad=float(phase), max_error_mm=float(error)))
    return dict(centre_mm=centre.tolist(), centre_station=hub, rings=rings)


def arc(centres, pitch):
    """Fit an open circular arc. Preserve the measured intervals, including variation."""
    if len(centres) < 5:
        return
    mean = centres.mean(axis=0)
    q = centres - mean
    fit, _, rank, _ = np.linalg.lstsq(np.c_[2*q, np.ones(len(q))],
                                      (q*q).sum(axis=1), rcond=None)
    if rank != 3:
        return
    delta = q - fit[:2]
    distances = np.linalg.norm(delta, axis=1)
    radius = distances.mean()
    error = np.max(abs(distances - radius))
    if error > .1 * pitch or radius < pitch:
        return
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    order = np.argsort(angles)
    gaps = np.diff(np.r_[angles[order], angles[order[0]] + 2*np.pi])
    cut = int(gaps.argmax())
    intervals = np.roll(gaps, -cut-1)[:-1]
    if (gaps[cut] < 2 * intervals.max() or intervals.sum() < np.pi / 4
            or np.max(abs(intervals / intervals.mean() - 1)) > .05):
        return
    return dict(centre_mm=(mean + fit[:2]).tolist(), radius_mm=float(radius),
                max_radial_error_mm=float(error), instance_order=np.roll(order, -cut-1).tolist(),
                intervals_deg=np.degrees(intervals).tolist())


def interpret(instances, pitch):
    """Inputs follow the piece class order, master first, then mapped copies."""
    motifs = []
    for points in instances:
        motif = concentric(points, pitch)
        if not motif:
            return
        if motifs and (motif['centre_station'] != motifs[0]['centre_station'] or
                       [set(r['stations']) for r in motif['rings']] != membership):
            return
        membership = [set(r['stations']) for r in motif['rings']]
        motifs.append(motif)
    result = dict(kind='concentric_motif', status='REVIEW', instances=motifs)
    layout = arc(np.array([m['centre_mm'] for m in motifs]), pitch)
    if layout:
        result['arc'] = layout
    return result
