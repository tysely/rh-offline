"""Fit manually traced, connected source courses and retain source-supported sparse accents."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from .joint_fringe import solve
from .return_course import read


def sample(a, count=None):
    if len(a)<2 or (count is not None and (type(count)!=int or count<1)):
        raise ValueError('expected at least two anchors and a positive interval count')
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
    if np.any(np.diff(arc)<1e-5):
        raise ValueError('repeated guide station')
    fine=CubicSpline(arc,a,bc_type='natural')(np.linspace(0,arc[-1],max(60,len(a)*10)))
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(fine,axis=0),axis=1))]
    n=count or max(1,round(t[-1]/4.21))
    return np.column_stack([np.interp(np.linspace(0,t[-1],n+1),t,f) for f in fine.T])


def model(guide,size,p,page):
    spec={**guide,**guide.get(size,{})}
    if spec.get('row_step',4.22)<4.1 or spec.get('clearance',5.5)<4.1:
        raise ValueError('spacing below the trace profile')
    points=[]
    names=[]
    paths={}
    nodes={}
    def add(point,name):
        points.append(point)
        names.append(name)
        return len(points)-1
    for name,ids,count in spec.get('rings',[]):
        center=p[ids].mean(0)
        if count==1:
            add(center,name)
            continue
        angles=np.arange(count)*2*np.pi/count
        ring=center+4.17/(2*np.sin(np.pi/count))*np.c_[np.cos(angles),np.sin(angles)]
        paths[name]=[add(x,name) for x in ring]
        paths[name].append(paths[name][0])
        for i in ids:
            nodes.setdefault(i,paths[name][np.linalg.norm(ring-p[i],axis=1).argmin()])
    for name,ring,ids in spec.get("rays",[]):
        indices=paths[ring][:-1]
        center=np.mean([points[i] for i in indices],axis=0)
        for k,i in enumerate(ids):
            delta=p[i]-center
            root=min(indices,key=lambda x:np.linalg.norm(points[x]-p[i]))
            pos=points[root]+4.2*delta/np.linalg.norm(delta)
            paths[f"{name}_{k}"]=[root,add(pos,name)]
    for name,ids in spec["lines"].items():
        if name in spec.get('omit',[]):continue
        targets=p[ids].copy()
        for a in [0,-1]:
            if ids[a] in nodes:targets[a]=points[nodes[ids[a]]]
        samples=sample(targets,spec.get('counts',{}).get(name))
        chain=[]
        for j,x in enumerate(samples):
            anchor=ids[0] if j==0 else ids[-1] if j==len(samples)-1 else None
            if anchor in nodes:
                index=nodes[anchor]
            else:
                index=add(x,name)
                if anchor is not None:nodes[anchor]=index
            chain.append(index)
        paths[name]=chain
    from shapely.geometry import Polygon
    for name,depth in spec.get("offsets",{}).items():
        poly=Polygon([points[i] for i in paths[name]])
        if not poly.is_valid:
            raise ValueError("invalid fill boundary")
        for step in range(depth):
            poly=poly.buffer(-spec.get("row_step",4.22))
            if poly.is_empty or poly.geom_type!="Polygon":break
            boundary=poly.exterior
            count=int(boundary.length/4.3)
            if count<4:
                add(np.asarray(poly.centroid.coords[0]),name+"_core")
                break
            key=name+"_offset"+str(step)
            ring=[add(np.asarray(boundary.interpolate(i/count,normalized=True).coords[0]),key) for i in range(count)]
            paths[key]=ring+[ring[0]]
    seed=np.array(points)
    fitted=solve(seed,seed,np.empty((0,2)),[],page,chains=list(paths.values()))
    kept=[]
    for kind in ("dense","scatter"):
        limit=spec.get("clearance",5.5) if kind=="scatter" else 4.12
        radius=spec.get("shift",0)
        polar=np.linspace(0,2*np.pi,24,endpoint=False)
        offsets=np.vstack([np.zeros((1,2))]+[r*np.c_[np.cos(polar),np.sin(polar)] for r in np.arange(.25,radius+.01,.25)])
        for i in dict.fromkeys(spec.get(kind,[])):
            candidates=np.round(p[i]+offsets,4)
            valid=np.flatnonzero(cKDTree(fitted).query(candidates)[0]>=limit)
            if len(valid):
                fitted=np.vstack((fitted,candidates[valid[0]]))
                names.append(kind)
                kept.append(i)
    return fitted,names,paths,kept


def relax_field(xy, names, field):
    """Keep a declared sparse field inside its rim without adding stations."""
    from scipy.optimize import minimize
    from shapely.geometry import Point, Polygon
    mask=np.array([name in field['parts'] for name in names])
    rim=xy[np.array(names)==field['rim']]
    if not mask.any() or len(rim)<3 or set(field['parts'])-set(names):
        raise ValueError('missing field or rim')
    poly=Polygon(rim)
    seed=xy[mask]
    if not poly.is_valid or not all(poly.contains(Point(t)) for t in seed):
        raise ValueError('field outside its outline')
    a,b=np.triu_indices(len(seed),1)
    def loss(x):
        pts=x.reshape(-1,2)
        v=pts[a]-pts[b]
        d=np.linalg.norm(v,axis=1)
        w=pts[:,None]-rim
        e=np.linalg.norm(w,axis=2)
        r=np.minimum(d-field['pitch'],0)
        gap=np.minimum(e-field['clearance'],0)
        grad=(pts-seed)*.16
        grad+=np.sum((gap/np.maximum(e,1e-9))[:,:,None]*w,axis=1)
        z=(r/np.maximum(d,1e-9))[:,None]*v
        np.add.at(grad,a,z)
        np.add.at(grad,b,-z)
        return .5*((r*r).sum()+(gap*gap).sum()+.16*((pts-seed)**2).sum()),grad.ravel()
    result=minimize(loss,seed.ravel(),jac=True,method='L-BFGS-B',
                    bounds=[(x-2.5,x+2.5) for x in seed.ravel()])
    pts=result.x.reshape(-1,2).round(4)
    if not all(poly.contains(Point(t)) for t in pts):
        raise ValueError('adjustment moved a station outside the rim')
    xy[mask]=pts


def run(recipe,out):
    recipe=Path(recipe)
    root=recipe.parent
    spec=json.loads(recipe.read_text())
    src=read(root/spec['source'])
    if hashlib.sha256((root/spec['source']).read_bytes()).hexdigest()!=spec['source_sha256']:
        raise ValueError('source order or geometry changed since tracing')
    px=np.array([[float(r['x_px']),float(r['y_px'])] for r in src])
    labels=np.array([r['ornament'] for r in src])
    jobs=json.loads((root/spec['registration']).read_text())['jobs']
    if not jobs or not set(jobs)<= {'big','small'} or not spec['parts'] or not set(spec['parts'])<=set(labels):
        raise ValueError('invalid boards or ornament selection')
    for size,job in jobs.items():
        matrix=np.array(job['px_to_mm'])
        page=np.asarray(job['page_mm'])
        old=read(root/spec['boards'][size])
        q=np.array([[float(r['x_mm']),float(r['y_mm'])] for r in old])
        local=(q-matrix[:,2])@np.linalg.inv(matrix[:,:2]).T
        groups=labels[cKDTree(px).query(local)[1]]
        if not set(spec['parts'])<=set(groups):
            raise ValueError('missing input ornament')
        rows=[r for r,k in zip(old,groups) if k not in spec['parts']]
        courses={}
        changes={}
        for group,file in spec['parts'].items():
            guide=json.loads((root/file).read_text())
            part=px[labels==group]
            p=np.c_[part,np.ones(len(part))]@matrix.T
            fitted,names,paths,kept=model(guide,size,p,page)
            prefix='orn'+group+'_'
            changes[group]=dict(source=len(p),before=int(sum(groups==group)),after=len(fitted),scatter_kept=kept)
            for name,path in paths.items():
                closed=path[0]==path[-1]
                courses[prefix+name]=dict(stations_mm=fitted[path[:-1] if closed else path].tolist(),closed=closed,max_gap_mm=4.4)
            rows.extend(dict(part=prefix+name,x_mm=x,y_mm=y) for name,(x,y) in zip(names,fitted))
        xy=np.array([[float(r['x_mm']),float(r['y_mm'])] for r in rows])
        for field in spec.get('fields',{}).get(size,[]):
            relax_field(xy,[r['part'] for r in rows],field)
            for row,(x,y) in zip(rows,xy):
                row.update(x_mm=x,y_mm=y)
        mind=cKDTree(xy).query(xy,k=2)[0][:,1].min()
        if not np.isfinite(xy).all() or mind<4.1-1e-9 or np.minimum(xy,page-xy).min()<1.55:
            raise ValueError(f'board clearance failure {mind}')
        dest=Path(out)/size
        dest.mkdir(parents=True,exist_ok=False)
        with (dest/'draft.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (dest/'plan.json').write_text(json.dumps(dict(floor_mm=4.1,courses=courses),indent=1))
        (dest/'changes.json').write_text(json.dumps(changes,indent=1))
        print(size,len(rows),mind)





