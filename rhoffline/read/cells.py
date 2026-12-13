"""Infer corner-linked square motifs independently of course tracing."""
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree


def _blocks(adj):
    """Iterative biconnected decomposition. A junction belongs to both blocks."""
    seen, low, edges = {}, {}, []
    for root in adj:
        if root in seen:
            continue
        seen[root] = low[root] = len(seen)
        stack = [(root, None, iter(adj[root]))]
        while stack:
            u, parent, children = stack[-1]
            v = next(children, None)
            if v is None:
                stack.pop()
                if parent is None:
                    continue
                low[parent] = min(low[parent], low[u])
                if low[u] >= seen[parent]:
                    block = set()
                    while True:
                        edge = edges.pop()
                        block.update(edge)
                        if edge == (parent, u):
                            break
                    if len(block) >= 8:
                        yield sorted(block)
            elif v not in seen:
                seen[v] = low[v] = len(seen)
                edges.append((u, v))
                stack.append((v, u, iter(adj[v])))
            elif v != parent and seen[v] < seen[u]:
                edges.append((u, v))
                low[u] = min(low[u], seen[v])


def _square(points, ids, pitch):
    p = points[ids]
    # Opposite corners define both axes. Verify every site in that frame.
    a = p[np.argmax(np.linalg.norm(p - p.mean(0), axis=1))]
    diagonal = (p - a)[np.argmax(np.linalg.norm(p - a, axis=1))]
    x, y = diagonal / 2
    basis = np.array([[x+y, y-x], [x-y, x+y]])
    side = np.linalg.norm(basis[0])
    # A small difference from the design-wide pitch accumulates over long edges.
    counts = {len(ids) // 4, int(np.sqrt(len(ids))) - 1}
    feasible = [k for k in counts if k >= 2 and len(ids) in (4*k, (k+1)**2)
                and abs(side / k - pitch) <= .12 * pitch]
    if len(feasible) != 1:
        return
    n, = feasible
    coords = np.rint((p-a) @ basis.T * n / side**2).astype(int)
    error = np.linalg.norm(p - a - coords @ basis / n, axis=1).max()
    if error > .15*pitch or coords.min() < 0 or coords.max() > n:
        return
    sites = dict(zip(map(tuple, coords), ids))
    if len(sites) != len(ids):
        return
    outline = len(ids) == 4*n
    if outline and any(0 < i < n and 0 < j < n for i, j in sites):
        return
    return dict(construction='outline' if outline else 'square_lattice',
                corners=[sites[k] for k in [(0,0), (n,0), (n,n), (0,n)]],
                stones=ids, intervals=n, pitch_mm=float(side/n), max_error_mm=float(error))


def chains(points, pitch):
    adj = defaultdict(list)
    for a, b in cKDTree(points).query_pairs(1.18*pitch, output_type='ndarray').tolist():
        adj[a].append(b)
        adj[b].append(a)
    cells = []
    at = defaultdict(list)
    for ids in _blocks(adj):
        cell = _square(points, ids, pitch)
        if cell:
            for i in cell['corners']:
                at[i].append(len(cells))
            cells.append(cell)
    links = [dict() for _ in cells]
    for station, group in at.items():
        for i in group:
            for j in group:
                if i != j:
                    links[i][j] = station
    result = []
    visited = set()
    for start in sorted(range(len(cells)), key=lambda i: tuple(points[cells[i]['stones']].mean(0))):
        if start in visited or len(links[start]) != 1:
            continue
        order, joins = [], []
        prev, cur = None, start
        while cur not in visited and len(links[cur]) <= 2:
            visited.add(cur)
            order.append(cells[cur])
            following = [i for i in links[cur] if i != prev]
            if not following:
                if len(order) >= 2:
                    result.append(dict(kind='shared_corner_chain', status='REVIEW',
                                       cells=order, shared_stations=joins))
                break
            joins.append(links[cur][following[0]])
            prev, cur = cur, following[0]
    return result


def rectangular_lattice(points, structures, pitch):
    """Validate the structure reader's lattice proposal across the complete piece."""
    if len(structures) != 1 or structures[0]['construction'] != 'lattice':
        return
    hint = structures[0]
    if hint.get('fold') != 4 or hint.get('basis') is None:
        return
    basis = np.asarray(hint['basis'])
    if basis.shape != (2,2) or abs(np.linalg.det(basis)) < .5*pitch**2:
        return
    sites = np.rint((points-hint['origin']) @ np.linalg.inv(basis)).astype(int)
    sites -= sites.min(0)
    shape = sites.max(0)+1
    if shape.min() < 3 or np.prod(shape) != len(points) or len(set(map(tuple,sites))) != len(points):
        return
    design = np.c_[sites, np.ones(len(points))]
    fit = np.linalg.lstsq(design,points,rcond=None)[0]
    error = np.linalg.norm(design@fit-points,axis=1).max()
    if error > .08*pitch or abs(fit[0] @ fit[1]) > .03*pitch**2:
        return
    return dict(kind='rectangular_lattice',status='REVIEW',sites=sites.tolist(),
                shape=shape.tolist(),basis_mm=fit[:2].tolist(),origin_mm=fit[2].tolist(),
                max_error_mm=float(error))
