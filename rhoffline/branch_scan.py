"""Find paired side branches along a source spine. Proposals require visual review."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .return_course import read


def detect(points, link):
    """Return ordered spines and arms, indexed into the supplied point array."""
    p = np.asarray(points, float)
    if (p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all()
            or len(np.unique(p, axis=0)) != len(p) or not 0 < link < np.inf):
        raise ValueError('expected distinct finite centres and positive link')
    adj = [set(row) - {i} for i, row in enumerate(cKDTree(p).query_ball_point(p, link))]

    def follow(start, blocked):
        path = [start]
        while len(adj[path[-1]] - blocked) == 1:
            nxt, = adj[path[-1]] - blocked
            if nxt in path:
                return []
            blocked = {path[-1]}
            path.append(nxt)
        return path

    forks = {}
    for i, neighbours in enumerate(adj):
        for j in sorted(neighbours):
            if i >= j:
                continue
            sides = neighbours & adj[j]
            if len(sides) != 2:
                continue
            arms = [follow(k, {i, j}) for k in sorted(sides)]
            if any(len(a) < 2 or len(adj[a[-1]]) != 1 for a in arms):
                continue
            for a, b in ((i,j),(j,i)):
                axis = p[b]-p[a]
                def cross(k):
                    v = p[k]-p[a]
                    return axis[0]*v[1]-axis[1]*v[0]
                if cross(arms[0][0])*cross(arms[1][0]) >= 0:
                    continue
                left,right = sorted(arms,key=lambda arm:cross(arm[0]))
                forks.setdefault(a,[]).append((b,left,right))

    results = []
    for base, options in forks.items():
        # A root abuts several outline stones or is free. A middle station
        # has exactly one incoming link in addition to the fork.
        if len(options)!=1 or len(adj[base])==4:
            continue
        current = base
        used = set()
        levels = []
        while current in forks and len(forks[current])==1:
            forward,left,right = forks[current][0]
            axis = follow(forward,{current,left[0],right[0]})
            if len(axis)<2:
                break
            stations = [current,*axis[:-1],*left,*right]
            if len(set(stations))!=len(stations) or used.intersection(stations):
                break
            used.update(stations)
            current = axis[-1]
            if current in used:
                break
            levels.append(dict(spine=[stations[0],*axis],left=left,right=right))
            if current not in forks:
                if len(levels)>=2 and len(adj[current])>=3:
                    results.append(levels)
                break
    return results


def run(source, output, link):
    rows = read(Path(source))
    ids = [r['source_id'] for r in rows]
    if not ids or len(set(ids))!=len(ids):
        raise ValueError('expected unique source IDs')
    points = [[float(r['x_px']),float(r['y_px'])] for r in rows]
    proposals = []
    for levels in detect(points,link):
        indices = {i for level in levels for course in level.values() for i in course}
        if len({rows[i]['ornament'] for i in indices})!=1:
            continue
        paths = []
        for level in levels:
            start = level['spine'][0]
            paths.append({key:[ids[i] for i in (path if key=='spine' else [start,*path])]
                          for key,path in level.items()})
        proposals.append(dict(ornament=rows[start]['ornament'],levels=paths))
    with Path(output).open('x') as f:
        json.dump(dict(link_px=link,source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                       proposals=proposals),f,indent=2)
    print(len(proposals),'candidate spines. Review their order, sides and attachments.')
    return 0
