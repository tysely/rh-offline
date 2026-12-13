"""Find missing curved returns where a short source link bypasses an unused chain."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .return_course import read, trace


def detours(points, route, unused, link):
    """Keep only unbranched paths whose ends both touch one skipped edge."""
    off = np.flatnonzero(unused)
    tree = cKDTree(points[off])
    graph = [set() for _ in off]
    for a,b in tree.query_pairs(link):
        graph[a].add(b)
        graph[b].add(a)
    attachments = tree.query_ball_point(points[route],link)
    positions = defaultdict(set)
    for k,near in enumerate(attachments):
        for i in near:
            positions[i].add(k)
    visited = set()
    for first,near in enumerate(graph):
        if len(near)!=1 or first in visited or first not in positions:
            continue
        chain = [first]
        while True:
            nxt = graph[chain[-1]] - set(chain[-2:])
            if len(nxt)!=1:
                break
            chain.append(next(iter(nxt)))
        if len(graph[chain[-1]])!=1 or len(chain)<5:
            continue
        visited.update(chain)
        for a in sorted(positions[first]):
            for b in sorted(positions[chain[-1]]):
                if abs(a-b)!=1:
                    continue
                order = off[chain if a<b else chain[::-1]].tolist()
                k = min(a,b)
                arc = points[[route[k],*order,route[k+1]]]
                steps = np.diff(arc,axis=0)
                unit = steps/np.linalg.norm(steps,axis=1)[:,None]
                # A continuous turn must not reverse at an interior station.
                if np.min((unit[1:]*unit[:-1]).sum(axis=1))<=0:
                    continue
                yield k,order


def scan(px, groups, rows, matrix, link):
    """Scan ordered parts, with board coordinates in mm and a registered source."""
    xy = np.array([[float(r['x_mm']),float(r['y_mm'])] for r in rows])
    projected = np.c_[px,np.ones(len(px))] @ np.asarray(matrix).T
    distance = cKDTree(xy).query(projected)[0]
    source = cKDTree(projected)
    parts = defaultdict(list)
    for i,row in enumerate(rows):
        parts[row['part']].append(i)
    for name,indices in parts.items():
        rail = xy[indices]
        if len(rail)<3 or np.linalg.norm(rail[0]-rail[-1])<=4.4:
            continue
        gaps = np.linalg.norm(np.diff(rail,axis=0),axis=1)
        if gaps.min()<4.1-1e-8 or gaps.max()>4.4:
            continue
        error,(a,b) = source.query(rail[[-1,0]])
        if error.max()>3 or groups[a]!=groups[b] or a==b:
            continue
        member = np.flatnonzero(groups==groups[a])
        try:
            route = trace(px[member],np.searchsorted(member,[a,b]).tolist(),link)
        except ValueError:
            continue
        route = member[route].tolist()
        unused = (groups==groups[a]) & (distance>2.2)
        unused[route] = False
        paths = list(detours(px,route,unused,link))
        if len(paths)!=1:
            continue
        k,extra = paths[0]
        path = route[:k+1]+extra+route[k+1:]
        yield name,path,extra


def run(config, output):
    """Write review evidence and a proposed recipe only for unambiguous jobs."""
    config, output = Path(config), Path(output)
    spec = json.loads(config.read_text())
    source = (config.parent/spec['source']).resolve()
    src = read(source)
    ids = [r['source_id'] for r in src]
    groups = np.array([r['ornament'] for r in src])
    px = np.array([[float(r['x_px']),float(r['y_px'])] for r in src])
    if not len(src) or len(set(ids))!=len(src) or len(np.unique(px,axis=0))!=len(src):
        raise ValueError('expected distinct source stations and IDs')
    link = float(spec['link_px'])
    if not np.isfinite(link) or link<=0 or not spec['jobs']:
        raise ValueError('expected positive source link and board jobs')
    findings = {}
    jobs = {}
    for size,job in spec['jobs'].items():
        if size not in ('big','small'):
            raise ValueError('expected big or small job')
        board = (config.parent/job['board']).resolve()
        rows = read(board)
        matrix = np.asarray(job['px_to_mm'],float)
        if not rows or matrix.shape!=(2,3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix[:,:2])!=2:
            raise ValueError('expected a nonempty board and valid registration')
        proposals = []
        for part,path,extra in scan(px,groups,rows,matrix,link):
            proposals.append(dict(part=part,ornament=str(groups[path[0]]),
                                  source_ids=[ids[i] for i in path],
                                  skipped_by_shortcut=[ids[i] for i in extra]))
        findings[size] = proposals
        print(size,len(proposals),'candidate returns')
        if len(proposals)==1:
            item=proposals[0]
            jobs[size]=dict(board=str(board),part=item['part'],start=item['source_ids'],end=[],
                            page_mm=job['page_mm'],px_to_mm=job['px_to_mm'],shared=job.get('shared',{}))
    output.mkdir(parents=True,exist_ok=False)
    (output/'findings.json').write_text(json.dumps(findings,indent=2))
    if len(jobs)==len(findings):
        proposal=dict(source=str(source),link_px=link,anchors=[],jobs=jobs)
        (output/'proposal.json').write_text(json.dumps(proposal,indent=2))
        print('Review proposal.json and confirm shared stations before running close-return.')
    else:
        print('No unique proposal across jobs. Missing or ambiguous results require review.')
    return 0
