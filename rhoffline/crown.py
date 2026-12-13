"""Fit a guided mirrored crown sector and check its neighbours before replication."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .radial import rotation
from .return_course import read


def crown(n,job):
    half=np.pi/n
    sides=job['sides']
    turns=job['turns']
    inner=job['rings'][-1][1]
    t=np.linspace(0,1,sides+1)
    x=np.interp(t,[0,.35,.75,1],job['widths'])
    y=np.linspace(inner+3.9,job['tip'],sides+1)
    q=np.c_[x,y]
    q=np.vstack([q,np.linspace(q[-1],[0,job['notch']],turns+1)[1:]])
    if "root_angle" in job:
        rad=np.radians(job["root_angle"])
        q[0]=(inner+4.11)*np.array([np.sin(rad),np.cos(rad)])
    seed=q.copy()
    count=job['rings'][-1][0]
    phase=np.radians(job.get('ring_phase',0))
    offsets=np.arange(count)*2*np.pi/count+phase
    roots=offsets[None,:]-np.arange(n)[:,None]*2*np.pi/n
    base=inner*np.stack((np.sin(roots),np.cos(roots)),axis=-1)
    fixed=np.array([[0.,r] for r in job['axis']]+[[r*np.sin(half),r*np.cos(half)] for r in job['between']]).reshape(-1,2)
    i,j=np.triu_indices(len(q),1)

    def limits(v):
        a=v.reshape(-1,2)
        x,y=a[:-1].T
        joins=np.linalg.norm(base[:,None,:,:]-a[0]*np.array([[1,1],[-1,1]])[:,None,:],axis=-1).min(axis=-1)
        return np.r_[4.398-joins.ravel(),np.linalg.norm(a[i]-a[j],axis=1)-4.108,
                     4.32-np.linalg.norm(np.diff(a,axis=0),axis=1),
                     x-2.055,y*np.sin(half)-x*np.cos(half)-2.055,
                     np.linalg.norm(a,axis=1)-inner-4.108,
                     np.linalg.norm(a[:,None,:]-fixed,axis=2).ravel()-4.108,
                     np.diff(a[:sides+1,1]),-np.diff(a[sides:,0])]

    def loss(v):
        a=v.reshape(-1,2)
        return np.sum((a-seed)**2)+8*np.sum((np.linalg.norm(np.diff(a,axis=0),axis=1)-4.15)**2)+.4*np.sum(np.diff(a[:sides+1],n=2,axis=0)**2)
    bounds=[(v-3,v+3) for v in q.ravel()]
    if "root_angle" in job:
        bounds[:2]=[(v,v) for v in q[0]]
    bounds[-2]=(0,0)
    res=minimize(loss,q.ravel(),bounds=bounds,method='SLSQP',constraints={'type':'ineq','fun':limits},options={'maxiter':350})
    if not res.success or limits(res.x).min() < -1e-5:
        raise ValueError(f'no legal crown sector: {res.message}, residual {limits(res.x).min()}')
    a=res.x.reshape(-1,2)
    return np.vstack([a,a[-2::-1]*[-1,1]])


def run(recipe,out,trial=True):
    recipe=Path(recipe)
    root=recipe.parent
    spec=json.loads(recipe.read_text())
    reading=json.loads((root/spec['scan']).read_text())[spec['ornament']]
    n=reading['order']
    source=root/spec['source']
    if reading['source_sha256']!=hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError('source has changed since radial scan')
    if n!=spec['expected_order'] or n<4:
        raise ValueError('repeat order differs from the reviewed crown')
    src=read(source)
    original=np.array([[float(r['x_px']),float(r['y_px'])] for r in src])
    selected=np.array([r['ornament']==spec['ornament'] for r in src])
    if not np.array_equal(np.linalg.norm(original-reading['centre_px'],axis=1)<spec['isolation_px'],selected):
        raise ValueError('isolation circle does not match the source ornament')
    jobs=json.loads((root/spec['registration']).read_text())['jobs']
    for size,job in spec['sizes'].items():
        if size not in ('big','small'):
            raise ValueError('unknown sheet')
        reg=jobs[size]
        M=np.asarray(reg['px_to_mm'])
        centre=M@np.r_[reading['centre_px'],1]
        rows=read(root/job['board'])
        xy=np.array([[float(r['x_mm']),float(r['y_mm'])] for r in rows])
        local=(xy-M[:,2])@np.linalg.inv(M[:,:2]).T
        dist=np.linalg.norm(local-reading['centre_px'],axis=1)
        if np.min(abs(dist-spec['isolation_px']))<5:
            raise ValueError('unclear ornament boundary')
        if not np.array_equal(selected[cKDTree(original).query(local)[1]],dist<spec['isolation_px']):
            raise ValueError('replacement would cross a source ornament boundary')
        keep=[r for r,d in zip(rows,dist) if d>spec['isolation_px']]
        plan={}
        def emit(name,positions,closed=False,straight=False):
            pts=(centre+positions[:,::-1]).round(4)
            if len(pts)>1:
                line=np.vstack([pts,pts[0]]) if closed else pts
                if np.linalg.norm(np.diff(line,axis=0),axis=1).max()>4.4:
                    raise ValueError(f'wide gap in {name}')
                plan[name]=dict(stations_mm=pts.tolist(),closed=closed,max_gap_mm=4.4)
                if straight:
                    plan[name]['max_straight_deviation_mm']=.01
            keep.extend(dict(part=name,x_mm=x,y_mm=y) for x,y in pts)
        emit('centre',np.zeros((1,2)))
        for k,(count,radius) in enumerate(job['rings']):
            a=np.arange(count)*2*np.pi/count
            if k==len(job['rings'])-1:
                a+=np.radians(job.get('ring_phase',0)+spec['phase_deg'])
            emit(f'ring_{k}',radius*np.c_[np.sin(a),np.cos(a)],True)
        support=np.array(plan[f'ring_{k}']['stations_mm'])
        sector=crown(n,job)
        for k in ([-1,0,1] if trial else range(n)):
            angle=k*2*np.pi/n+np.radians(spec['phase_deg'])
            emit(f'crown_{k}',sector@rotation(-angle))
            for side in (0,-1):
                end=np.array(plan[f'crown_{k}']['stations_mm'][side])
                d=np.linalg.norm(support-end,axis=1)
                if d.min()>4.4:
                    raise ValueError('unsupported petal root')
                plan[f'root_{k}_{side}']=dict(stations_mm=[end.tolist(),support[d.argmin()].tolist()],
                                              closed=False,max_gap_mm=4.4)
            for role,offset in [('between',np.pi/n),('axis',0)]:
                radii=job[role]
                if radii:
                    emit(f'{role}_{k}',np.c_[np.zeros(len(radii)),radii]@rotation(-angle-offset),straight=True)
        pts=np.array([[float(r['x_mm']),float(r['y_mm'])] for r in keep])
        mind=cKDTree(pts).query(pts,k=2)[0][:,1].min()
        if mind<4.1-1e-9 or np.minimum(pts,reg['page_mm']-pts).min()<1.55:
            raise ValueError(f'board failure, minimum {mind}')
        dest=Path(out)/size
        dest.mkdir(parents=True,exist_ok=False)
        with (dest/'draft.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(keep[0]))
            w.writeheader()
            w.writerows(keep)
        (dest/'plan.json').write_text(json.dumps(dict(floor_mm=4.1,courses=plan),indent=1))
        print(size,len(pts),mind,'trial' if trial else 'full')

