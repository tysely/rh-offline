"""Find repeated material between verified ornaments along an arc."""
import numpy as np
from scipy.spatial import cKDTree

from .pieces import pieces
from .repeats import _procrustes, _rot


def _align(seed, target, angle, pitch):
    tree = cKDTree(target)
    matrix = _rot(angle)
    shift = target.mean(0) - matrix @ seed.mean(0)
    for tolerance in (.45, .35, .25, .15, .08):
        error, index = tree.query(seed @ matrix.T + shift)
        good = error <= tolerance*pitch
        if good.sum() < .8*len(seed) or len(set(index[good])) != good.sum():
            return
        matrix, shift = _procrustes(seed[good], target[index[good]])
    error, index = tree.query(seed @ matrix.T + shift)
    return matrix, shift, error, index


def _between(points, islands, motif, pitch):
    arc = motif['arc']
    origin = np.array(arc['centre_mm'])
    radius = arc['radius_mm']
    directions = np.array([motif['instances'][k]['centre_mm'] for k in arc['instance_order']])-origin
    angles = np.unwrap(np.arctan2(directions[:,1], directions[:,0]))
    groups = []
    for start, end in zip(angles, angles[1:]):
        mid = (start + end)/2
        choices = []
        for ids in islands:
            delta = points[ids].mean(0)-origin
            if not .6*radius < np.linalg.norm(delta) < 1.4*radius:
                continue
            diff = np.arctan2(delta[1],delta[0])-mid
            if abs(np.angle(np.exp(1j*diff))) < .2*(end-start):
                choices.append(ids)
        if len(choices) != 1:
            return
        groups.append(choices[0])
    ref = len(groups)//2
    seed = points[groups[ref]]
    fits = []
    for ids in groups:
        if not .8*len(seed) <= len(ids) <= 1.2*len(seed):
            return
        delta = points[ids].mean(0)-origin
        base = seed.mean(0)-origin
        theta = np.arctan2(delta[1],delta[0])-np.arctan2(base[1],base[0])
        fit = _align(seed, points[ids], theta, pitch)
        if fit is None:
            return
        fits.append(fit)
    common = np.max([fit[2] for fit in fits],axis=0) <= .08*pitch
    if common.sum() < .75*len(seed):
        return
    members = []
    for ids, (matrix, shift, error, index) in zip(groups, fits):
        matched = ids[index[common]].tolist()
        if len(set(matched)) != len(matched):
            return
        members.append(dict(stations=matched, unmatched=sorted(set(ids.tolist())-set(matched)),
                            matrix=np.c_[matrix,shift].tolist(), max_error_mm=float(error[common].max())))
    return dict(kind='interleaved_arc', status='REVIEW', reference=ref, instances=members)


def interleaved(points, classes, available, pitch):
    motifs = [(cls['id'], h) for cls in classes for h in cls.get('construction_hypotheses', [])
              if h['kind'] == 'concentric_motif' and 'arc' in h]
    if not motifs or len(available) < 48:
        return []
    ids = np.array(sorted(available))
    labels = pieces(points[ids], pitch, link=1.26)
    islands = [ids[labels == k] for k, n in enumerate(np.bincount(labels)) if n >= 12]
    result = []
    for parent, motif in motifs:
        group = _between(points, islands, motif, pitch)
        if group:
            group['ornament_class'] = parent
            result.append(group)
    return result
