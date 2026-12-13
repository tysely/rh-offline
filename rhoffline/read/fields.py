"""Recover repeated translations within partial fields, without inventing end stations."""
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree

from .pieces import pieces


def _steps(points, pitch):
    # Quantised votes propose vectors only. All accepted paths use measured positions.
    # Bound vote memory for large point clouds and keep sampling deterministic.
    ordered = np.lexsort((points[:, 1], points[:, 0]))
    anchors = ordered[np.linspace(0, len(points)-1, min(160, len(points)), dtype=int)]
    votes = Counter()
    width = .04*pitch
    for start in range(0, len(points), 1000):
        delta = (points[start:start+1000, None, :] - points[anchors]).reshape(-1, 2)
        delta = delta[np.linalg.norm(delta, axis=1) >= 3*pitch]
        delta[delta[:, 0] < 0] *= -1
        grid = np.rint(delta/width).astype(np.int64)
        # One-dimensional sorting avoids sorting records by Python tuples.
        packed = grid[:, 0] * (1 << 32) + grid[:, 1] + (1 << 31)
        keys, counts = np.unique(packed, return_counts=True)
        bins = np.c_[keys >> 32, (keys % (1 << 32)) - (1 << 31)]
        for key, count in zip(bins[counts>=2], counts[counts>=2]):
            votes[tuple(key)] += int(count)
    for key, n in votes.most_common(32):
        if n >= 6:
            yield np.array(key)*width


def _paths(points, tree, candidate, pitch):
    d, targets = tree.query(points + candidate)
    support = d <= .04*pitch
    if support.sum() < 16:
        return
    step = np.median(points[targets[support]] - points[support], axis=0)
    d, targets = tree.query(points + step)
    # Tight tolerance distinguishes true repeats from interleaved half steps.
    starts = np.flatnonzero(d < .02*pitch)
    if len(np.unique(targets[starts])) != len(starts):
        return
    links = dict(zip(starts.tolist(), targets[starts].tolist()))
    paths = []
    pairs = []
    residuals = []
    for root in sorted(set(links)-set(links.values())):
        path = [root]
        while path[-1] in links:
            path.append(links[path[-1]])
        if len(path) < 3:
            pairs.append(path)
            continue
        error = np.linalg.norm(points[path]-points[root]-np.outer(np.arange(len(path)), step), axis=1)
        if error.max() <= .04*pitch:
            paths.append(path)
            residuals.append(float(error.max()))
    if len(paths) < 8:
        return
    roots = points[[path[0] for path in paths]]
    # Subsampling straight runs at a multiple of their pitch can create
    # many spurious paths. Require local two-dimensional support.
    labels = pieces(roots, pitch, link=2.6)
    if not any(np.linalg.eigvalsh(np.cov(roots[labels == k].T))[0] > (.35*pitch)**2
               for k, size in enumerate(np.bincount(labels)) if size >= 8):
        return
    if np.mean(tree.query(roots + step * pitch/np.linalg.norm(step))[0] < .2*pitch) > .6:
        return
    normal = np.array([-step[1], step[0]]) / np.linalg.norm(step)
    if np.ptp(points[[path[0] for path in paths]] @ normal) < 2*pitch:
        return
    # Two-station paths are weaker evidence. Admit only clusters sharing
    # this already established step, preserving the distinction in the recipe.
    if len(pairs) >= 4:
        labels = pieces(points[np.array(pairs)[:, 0]], pitch, link=2.5)
        sizes = np.bincount(labels)
        for pair, label in zip(pairs, labels):
            if sizes[label] >= 4:
                paths.append(pair)
                residuals.append(float(d[pair[0]]))
    return paths, step, max(residuals)


def fields(points, source_ids, pitch):
    if len(source_ids) < 24:
        return []
    ids = np.asarray(source_ids)
    p = points[ids]
    tree = cKDTree(p)
    candidates = []
    for vote in _steps(p, pitch):
        fit = _paths(p, tree, vote, pitch)
        if fit:
            paths, step, error = fit
            candidates.append((sum(len(row)-1 for row in paths), paths, step, error))
    result = []
    used = set()
    for _, paths, step, error in sorted(candidates, key=lambda item: -item[0]):
        taken = {i for path in paths for i in path}
        if taken & used:
            continue
        used.update(taken)
        result.append(dict(kind='translated_field', status='REVIEW', step_mm=step.tolist(),
                           paths=[ids[path].tolist() for path in paths], max_error_mm=error))
    return result
