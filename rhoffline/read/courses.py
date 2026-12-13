"""Course recovery: every stone joins exactly one ordered course.

Method: each stone chooses
zero, one or two neighbours, both ends of every chosen link must agree, and a mixed-integer program prefers long,
smooth courses at the source pitch. The result partitions all stones into open and closed courses, which is the
designer's line-work as drawn (not a nearest-neighbour guess that joins neighbouring heads into cross-lines).
"""
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array
from scipy.spatial import cKDTree


def trace(P, pitch, reach=1.30, max_bend_deg=65.0, time_limit=60.0, log=print):
    """Ordered courses over points P (source frame). Returns list of {'indices': [...], 'closed': bool}."""
    n = len(P)
    if n == 0:
        return []
    if n == 1:
        return [{'indices': [0], 'closed': False}]
    pairs = cKDTree(P).query_pairs(reach * pitch, output_type='ndarray')
    if len(pairs) == 0:
        return [{'indices': [i], 'closed': False} for i in range(n)]
    length = np.linalg.norm(P[pairs[:, 1]] - P[pairs[:, 0]], axis=1)
    nbrs = [[] for _ in range(n)]
    for e, (a, b) in enumerate(pairs):
        nbrs[a].append((b, e, 1))
        nbrs[b].append((a, e, -1))
    max_bend = np.radians(max_bend_deg)
    choices, costs, rows, cols, vals = [], [], [], [], []
    for i, opts in enumerate(nbrs):
        # keep the nearest 8 options: dense clusters otherwise explode the program
        opts = sorted(opts, key=lambda o: length[o[1]])[:8]
        for arms in [(), *((o,) for o in opts), *combinations(opts, 2)]:
            score = (2.2, 1.15, 0.0)[len(arms)]
            for _, e, _ in arms:
                score += 0.5 * (abs(length[e] - pitch) / (0.18 * pitch)) ** 1.6
            if len(arms) == 2:
                v = np.array([P[j] - P[i] for j, _, _ in arms])
                cos = np.dot(v[0], v[1]) / (np.linalg.norm(v[0]) * np.linalg.norm(v[1]))
                bend = np.arccos(np.clip(-cos, -1, 1))
                if bend > max_bend:
                    continue
                score += (bend / 0.72) ** 2
            col = len(choices)
            choices.append((i, arms))
            costs.append(score)
            rows.append(i)
            cols.append(col)
            vals.append(1)
            for _, e, sign in arms:
                rows.append(n + e)
                cols.append(col)
                vals.append(sign)
    A = coo_array((vals, (rows, cols)), shape=(n + len(pairs), len(choices))).tocsc()
    rhs = np.r_[np.ones(n), np.zeros(len(pairs))]
    graph = None
    try:
        res = milp(costs, integrality=np.ones(len(choices)), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(A, rhs, rhs),
                   options={'time_limit': time_limit, 'mip_rel_gap': 1e-3})
        if res.x is not None and np.allclose(A @ np.rint(res.x), rhs):
            graph = {i: [j for j, _, _ in arms] for x, (i, arms) in zip(res.x, choices) if x > 0.5}
            log(f'    courses: MILP {res.message.split(".")[0]} ({len(choices)} choices)')
    except Exception as exc:          # noqa: BLE001 - fall back below, and say so
        log(f'    courses: MILP failed ({exc}); greedy tracing used')
    if graph is None:
        graph = _greedy(P, pairs, length, pitch, max_bend)
        log('    courses: greedy tracing (MILP gave no solution in time)')
    return _walk(graph, n)


def _greedy(P, pairs, length, pitch, max_bend):
    order = np.argsort(np.abs(length - pitch))
    graph = {i: [] for i in range(len(P))}

    def ok(i, j):
        if len(graph[i]) >= 2:
            return False
        if len(graph[i]) == 1:
            k = graph[i][0]
            v1, v2 = P[k] - P[i], P[j] - P[i]
            cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            return np.arccos(np.clip(-cos, -1, 1)) <= max_bend
        return True

    for e in order:
        a, b = pairs[e]
        if ok(a, b) and ok(b, a):
            graph[a].append(int(b))
            graph[b].append(int(a))
    return graph


def _walk(graph, n):
    unseen = set(range(n))
    paths = []
    for first in sorted(range(n), key=lambda i: (len(graph.get(i, [])) == 2, i)):
        if first not in unseen:
            continue
        path, here = [], first
        while here is not None:
            unseen.discard(here)
            path.append(int(here))
            here = next((j for j in graph.get(here, []) if j in unseen), None)
        closed = len(path) > 2 and first in graph.get(path[-1], [])
        paths.append({'indices': path, 'closed': bool(closed)})
    return sorted(paths, key=lambda p: (-len(p['indices']), min(p['indices'])))
