"""Trace a missing return through source anchors and close an ordered board contour."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree


def trace(points, anchors, link):
    """Follow local source neighbours. Never bridge an unsupported gap."""
    if len(anchors)<2 or len(set(anchors))!=len(anchors) or not np.isfinite(link) or link<=0:
        raise ValueError('need distinct anchors and a positive link distance')
    pairs = cKDTree(points).query_pairs(link, output_type='ndarray')
    lengths = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    graph = csr_matrix((lengths, pairs.T), shape=(len(points), len(points)))
    path = [anchors[0]]
    for a, b in zip(anchors, anchors[1:]):
        dist, prev = shortest_path(graph, directed=False, indices=a, return_predecessors=True)
        if not np.isfinite(dist[b]):
            raise ValueError(f'unsupported source span between {a} and {b}')
        leg = []
        while b != a:
            leg.append(int(b))
            b = prev[b]
        path.extend(reversed(leg))
    if len(set(path)) != len(path):
        raise ValueError('source trace doubles back, refine anchors')
    return path


def fit(curve, fixed, floor=4.1, max_step=4.4, tolerance=2.5):
    """Distribute integer stations along a curve with locked ends and fixed neighbours."""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    if not 0 < floor < max_step or arc[-1] < floor or tolerance <= 0:
        raise ValueError('invalid course dimensions')
    if arc[-1] <= max_step and np.linalg.norm(curve[0]-curve[-1]) >= floor:
        return curve[[0,-1]].copy()
    target = floor + min(.04, (max_step-floor)/2)
    tree = cKDTree(fixed)
    candidates = []
    count = round(arc[-1]/target)
    for n in range(max(2,count-3), count+2):
        seed = np.column_stack([np.interp(np.linspace(0,arc[-1],n+1),arc,col) for col in curve.T])
        a,b = np.triu_indices(n+1,2)
        idx = np.array([(i,j) for i,pt in enumerate(seed[1:-1],1)
                        for j in tree.query_ball_point(pt,floor+tolerance+.1)], dtype=int).reshape(-1,2)
        u,v = idx.T

        def loss(x):
            q = seed.copy()
            q[1:-1] = x.reshape(-1,2)
            grad = q-seed
            cost = np.sum(grad**2)/2
            for i,j,other,weight,step,consecutive in (
                    (np.arange(n),np.arange(1,n+1),q,15,target,True),
                    (a,b,q,5000,floor+.003,False),(u,v,fixed,5000,floor+.003,False)):
                delta = q[i]-other[j]
                length = np.linalg.norm(delta,axis=1)
                err = length-step

                if not consecutive:
                    err = np.minimum(err,0)
                else:
                    extra = length-np.clip(length,floor+.003,max_step-.003)
                    cost += 2500*(extra@extra)
                cost += weight*(err@err)/2
                force = weight*err
                if consecutive:
                    force += 5000*extra
                g = delta*(force/np.maximum(length,1e-9))[:,None]
                np.add.at(grad,i,g)
                if other is q:
                    np.add.at(grad,j,-g)
            return cost,grad[1:-1].ravel()

        result = minimize(loss,seed[1:-1].ravel(),jac=True,method='L-BFGS-B',
                          options={'maxiter':600})
        q = seed.copy()
        q[1:-1] = result.x.reshape(-1,2)
        q = q.round(4)
        gap = np.linalg.norm(np.diff(q,axis=0),axis=1)
        if (gap.max() <= max_step and cKDTree(q).query(q,k=2)[0][:,1].min() >= floor
                and tree.query(q[1:-1])[0].min() >= floor
                and np.linalg.norm(q-seed,axis=1).max() <= tolerance):
            candidates.append((result.fun/n,q))
    if not candidates:
        raise ValueError('no legal return within the allowed deviation')
    return min(candidates,key=lambda item:item[0])[1]


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def run(recipe, out):
    spec = json.loads(recipe.read_text())
    root = recipe.parent
    src = read(root/spec['source'])
    ids = [r['source_id'] for r in src]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate source IDs')
    px = np.array([[float(r['x_px']),float(r['y_px'])] for r in src])
    if not spec['jobs']:
        raise ValueError('no board jobs')

    for size,job in spec['jobs'].items():
        if size not in ('big','small'):
            raise ValueError('expected big or small job')
        anchors = job['start'] + spec['anchors'] + job['end']
        path = trace(px,[ids.index(k) for k in anchors],spec['link_px'])
        if len({src[i]['ornament'] for i in path}) != 1:
            raise ValueError('trace crosses ornaments')
        rows = read(root/job['board'])
        xy = np.array([[float(r['x_mm']),float(r['y_mm'])] for r in rows])
        rail = xy[[r['part']==job['part'] for r in rows]]
        if len(rail)<2:
            raise ValueError('missing ordered rail')
        matrix = np.array(job['px_to_mm'])
        curve = np.c_[px[path],np.ones(len(path))]@matrix.T
        if max(np.linalg.norm(curve[[0,-1]]-rail[[-1,0]],axis=1))>3:
            raise ValueError('source endpoints do not match the board rail')
        curve[[0,-1]] = rail[[-1,0]]
        joins = [(0,rail[-1])]
        for sid,point in job.get('shared',{}).items():
            if np.sum(np.all(xy==point,axis=1))!=1:
                raise ValueError('missing or duplicated shared point')
            index = path.index(ids.index(sid))
            if index <= joins[-1][0] or index >= len(path)-1:
                raise ValueError('shared stations must follow the source order')
            if np.linalg.norm(curve[index]-point)>3:
                raise ValueError('shared point too far from source')
            joins.append((index,point))
        joins.append((len(path)-1,rail[0]))
        added, contour = [], list(rail)
        for (a,start),(b,end) in zip(joins,joins[1:]):
            segment = curve[a:b+1].copy()
            segment[[0,-1]] = start,end
            q = fit(segment,np.vstack([xy,*added]))
            added.extend(q[1:-1])
            contour.extend(q[1:])
        contour = np.array(contour[:-1])
        from shapely.geometry import LinearRing
        if not LinearRing(contour).is_simple:
            raise ValueError('outline crosses itself')
        board = np.vstack([xy,*added])
        gap = np.linalg.norm(contour-np.roll(contour,1,axis=0),axis=1)
        if (not np.isfinite(board).all() or np.min(np.minimum(board,job['page_mm']-board))<1.55
                or cKDTree(board).query(board,k=2)[0][:,1].min()<4.1-1e-9
                or gap.max()>4.4 or gap.min()<4.1-1e-9):
            raise ValueError('board or closure check failed')
        dest=out/size
        dest.mkdir(parents=True,exist_ok=False)
        with (dest/'draft.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['part','x_mm','y_mm'])
            writer.writeheader()
            writer.writerows(rows)
            for x,y in added:
                writer.writerow(dict(part=job['part']+'_return',x_mm=x,y_mm=y))
        plan=dict(floor_mm=4.1,courses={'outline':dict(stations_mm=contour.tolist(),closed=True,max_gap_mm=4.4)})
        (dest/'plan.json').write_text(json.dumps(plan,indent=2))
        (dest/'trace.json').write_text(json.dumps(dict(source_ids=[ids[i] for i in path],added=len(added),
            shared=job.get('shared',{}),minimum=float(gap.min()),maximum=float(gap.max())),indent=2))
        print(size,len(path),'source stations',len(added),'added',len(contour),'closed outline stations')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.recipe,args.out)


