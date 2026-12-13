"""Jointly re-fit ordered fringe courses against source shapes and fixed supports."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, LineString

from .return_course import read


def align(source, existing):
    """Resample a closed source with the phase and winding of the emitted course."""
    q=np.vstack((source,source[0]))
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    sample=np.linspace(0,arc[-1],4*len(existing),endpoint=False)
    ring=np.column_stack([np.interp(sample,arc,v) for v in q.T])
    return min((np.roll(r,i,axis=0)[::4] for r in (ring,ring[::-1]) for i in range(len(r))),
               key=lambda p:np.sum((p-existing)**2))


def solve(seed, goal, fixed, loops, page, separation=5.4, chains=()):
    """Keep stripe stations rigid and allow outline stations to share the available space."""
    if not np.isfinite(separation) or separation < 4.1:
        raise ValueError('invalid separation target')
    n=len(seed)
    group=np.zeros(n,int)
    variables=np.arange(n)
    first,second=[],[]
    for k,(outline,stripe,support) in enumerate(loops):
        group[outline]=group[stripe]=k
        if stripe.size:
            variables[stripe]=stripe[0]
        first.extend(outline)
        second.extend(np.roll(outline,-1))
        if support is not None:
            first.append(outline[0])
            second.append(n+support)
    for chain in chains:
        first.extend(chain[:-1])
        second.extend(chain[1:])
    _,variable=np.unique(variables,return_inverse=True)
    edges=np.array(first),np.array(second)
    pairs=cKDTree(np.vstack((seed,fixed))).query_pairs(16,output_type='ndarray')
    i,j=pairs[pairs[:,0]<n].T
    separate=(j<n)&(group[i]!=group[np.minimum(j,n-1)])
    x=np.zeros((variable.max()+1)*2)

    def objective(x):
        move=x.reshape(-1,2)[variable]
        pts=np.vstack((seed+move,fixed))
        grad=np.zeros_like(pts)
        error=pts[:n]-goal
        cost=np.sum(error**2)*.5
        grad[:n]=error
        for a,b,course in [(i,j,False),(*edges,True)]:
            delta=pts[a]-pts[b]
            length=np.linalg.norm(delta,axis=1)
            residual=length-np.clip(length,4.107,4.386 if course else np.inf)
            soft=length-4.17 if course else np.minimum(length-separation,0)*separate
            weight=6 if course else 1.8
            cost+=.5*(penalty*(residual@residual)+weight*(soft@soft))
            mult=(penalty*residual+weight*soft)/np.maximum(length,1e-9)
            force=mult[:,None]*delta
            np.add.at(grad,a,force)
            np.add.at(grad,b,-force)
        g=np.zeros_like(x.reshape(-1,2))
        np.add.at(g,variable,grad[:n])
        return cost,g.ravel()

    lower=np.maximum(-3.5,1.555-seed)
    upper=np.minimum(3.5,page-1.555-seed)
    lo=np.full_like(x.reshape(-1,2),-np.inf)
    hi=-lo
    np.maximum.at(lo,variable,lower)
    np.minimum.at(hi,variable,upper)
    for penalty in (30,500,12000):
        result=minimize(objective,x,jac=True,method='L-BFGS-B',
                        bounds=list(zip(lo.ravel(),hi.ravel())),options={'maxiter':600,'ftol':1e-10})
        x=result.x
    points=np.round(seed+x.reshape(-1,2)[variable],4)
    allpts=np.vstack((points,fixed))
    gaps=np.linalg.norm(allpts[edges[0]]-allpts[edges[1]],axis=1)
    minimum=cKDTree(allpts).query(allpts,k=2)[0][:,1].min()
    if not np.isfinite(allpts).all() or minimum<4.1-1e-9 or gaps.max()>4.4 or np.minimum(allpts,page-allpts).min()<1.55:
        raise ValueError(f'joint fit unresolved: minimum {minimum}, longest chord {gaps.max()}')
    polygons=[]
    for outline,stripe,_ in loops:
        poly=Polygon(points[outline])
        if not poly.is_valid or any(poly.intersects(other) for other in polygons):
            raise ValueError('crossed or nested fringe outline')
        if stripe.size and not poly.contains(LineString(points[stripe])):
            raise ValueError('stripe outside its loop')
        polygons.append(poly)
    return points


def run(recipe,out,trial=True):
    recipe=Path(recipe)
    root=recipe.parent
    spec=json.loads(recipe.read_text())
    records=read(root/spec['source'])
    source={int(r['source_id'][1:]):[float(r['x_px']),float(r['y_px'])] for r in records}
    if len(source)!=len(records):
        raise ValueError('duplicate source IDs')
    jobs=json.loads((root/spec['registration']).read_text())['jobs']
    chosen=spec['trial'] if trial else list(range(len(spec['loops'])))
    if not jobs or not chosen or chosen!=sorted(set(chosen)) or min(chosen)<0:
        raise ValueError('expected ordered loop indices and registered boards')
    membership={}
    for k in chosen:
        name,shape,stroke=spec['loops'][k]
        for role,ids in [('outline',shape),('stripe',stroke)]:
            if not ids and role=='stripe':
                continue
            pts=np.array([source[i] for i in ids])
            if len(ids)<(3 if role=='outline' else 2):
                raise ValueError('incomplete source course')
            chords=np.diff(np.vstack((pts,pts[0])) if role=='outline' else pts,axis=0)
            if np.max(np.linalg.norm(chords,axis=1))>spec['source_link_px']:
                raise ValueError(f'unsupported source span in {name}')
            for i in ids:
                if i in membership:
                    raise ValueError('duplicate source course membership')
                membership[i]=(name,role)
    for size,job in jobs.items():
        if size not in ('big','small'):
            raise ValueError('unknown page')
        rows=read(root/spec['boards'][size])
        for label,point in spec.get('added_stations',{}).get(size,{}).items():
            if any(r['part']==label for r in rows):
                raise ValueError('duplicate added station label')
            rows.append(dict(part=label,x_mm=point[0],y_mm=point[1]))
        parts=np.array([r['part'] for r in rows])
        xy=np.array([[float(r['x_mm']),float(r['y_mm'])] for r in rows])
        transform=np.array(job['px_to_mm'])
        indices,targets,loops,names=[],[],[],[]
        for k in chosen:
            name,shape,stroke=spec['loops'][k]
            names.append(name)
            oi=np.flatnonzero(parts==(name+'_outline' if stroke else name))
            si=np.flatnonzero(parts==name+'_stripe')
            if len(oi)<3 or bool(stroke)!=bool(len(si)):
                raise ValueError(f'incomplete loop {name}')
            label=spec['supports'][size][k]
            support=np.flatnonzero(parts==label) if label else oi[:1]
            ends=np.array([oi[0],oi[-1]]) if not stroke else oi[:1]
            dist=np.linalg.norm(xy[ends,None]-xy[support],axis=2)
            u,v=np.unravel_index(dist.argmin(),dist.shape)
            if dist[u,v]>6:
                raise ValueError(f'unconfirmed support {name}')
            if u:
                oi=oi[::-1]
            start=len(indices)
            indices.extend(oi)
            indices.extend(si)
            rng=np.arange(start,len(indices))
            loops.append((rng[:len(oi)],rng[len(oi):],support[v] if label else None))
            def project(ids):
                return np.c_[[source[i] for i in ids],np.ones(len(ids))]@transform.T
            targets.extend(align(project(shape),xy[oi]))
            if stroke:
                targets.extend(xy[si]+project(stroke).mean(axis=0)-xy[si].mean(axis=0))
        if len(indices)!=len(set(indices)):
            raise ValueError('overlapping course ownership')
        fixed=np.setdiff1d(np.arange(len(rows)),indices)
        local=[(o,s,int(np.where(fixed==j)[0][0]) if j is not None else None) for o,s,j in loops]
        lookup={int(j):i for i,j in enumerate(np.r_[indices,fixed])}
        chains={}
        for key,refs in spec.get('chains',{}).get(size,{}).items():
            guide=spec['source_chains'][key]
            guide_px=np.array([source[i] for i in guide])
            if len(guide)<2 or len(set(guide))!=len(guide) or np.max(np.linalg.norm(np.diff(guide_px,axis=0),axis=1))>spec['source_link_px']:
                raise ValueError(f'unsupported source chain {key}')
            if any(not np.any(parts==part) for part,_ in refs):
                raise ValueError('missing chain part')
            chain=[int(np.flatnonzero(parts==part)[index]) for part,index in refs]
            if len(set(chain))!=len(chain) or len(chain)<2:
                raise ValueError('invalid chain')
            chains[key]=chain
        for k,(o,s,j) in zip(chosen,loops):
            if j is not None and j in indices:
                raise ValueError('moving support must use a shared chain')
            if j is not None:
                continue
            ring_tree=cKDTree([source[i] for i in spec['loops'][k][1]])
            if not any(set(np.array(indices)[o]).intersection(c)
                    and ring_tree.query([source[i] for i in spec['source_chains'][key]])[0].min()<=spec['source_link_px']
                    for key,c in chains.items()):
                raise ValueError('no shared root')
        connections=[[lookup[i] for i in chain] for chain in chains.values()]
        xy[indices]=solve(xy[indices],np.array(targets),xy[fixed],local,np.array(job['page_mm']),spec.get('separation_mm',{}).get(size,5.4),connections)
        courses={}
        for key,chain in chains.items():
            courses[key]=dict(stations_mm=xy[chain].tolist(),closed=False,max_gap_mm=4.4)
        for name,(o,s,j) in zip(names,loops):
            ring=xy[np.array(indices)[o]]
            courses[name]=dict(stations_mm=ring.tolist(),closed=True,max_gap_mm=4.4)
            if j is not None:
                courses[name+'_join']=dict(stations_mm=[xy[j].tolist(),ring[0].tolist()],closed=False,max_gap_mm=4.4)
            if len(s):
                courses[name+'_stripe']=dict(stations_mm=xy[np.array(indices)[s]].tolist(),closed=False,
                                             max_gap_mm=4.4,max_straight_deviation_mm=.01)
        dest=Path(out)/size
        dest.mkdir(parents=True,exist_ok=False)
        for i in indices:
            rows[i].update(x_mm=xy[i,0],y_mm=xy[i,1])
        with (dest/'draft.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (dest/'plan.json').write_text(json.dumps(dict(floor_mm=4.1,courses=courses),indent=1))
        with (dest/'source_courses.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['source_id','loop','role'])
            for row in records:
                writer.writerow([row['source_id'],*membership.get(int(row['source_id'][1:]),('',''))])
        print(size,len(indices),'stations',len(courses),'courses')

