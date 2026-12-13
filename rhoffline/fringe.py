"""Fit a striped pendant between fixed neighbours at SS10 pitch."""
import numpy as np
from scipy.spatial import cKDTree


def pendant(steps,cap,pointed,pitch):
    """Build one closed outline and a centre stroke in the local axial frame."""
    if cap==2:
        # Stagger the stripe by half a step where the neighbours limit width.
        w=pitch*np.sqrt(.75)
        x=np.arange(steps+1)*pitch
        side=np.c_[x,np.full_like(x,w)]
        root=np.array([-pitch/2,0.])
        if pointed:
            shoulder=-np.sqrt(pitch**2-(w-pitch/2)**2)
            side=np.vstack(([shoulder,pitch/2],side))
            root[0]=shoulder-w
        outline=np.vstack((root,side,[x[-1]+pitch/2,0],side[::-1]*[1,-1]))
        stripe=np.c_[x[:-1]+pitch/2,np.zeros(steps)]
        return outline-root,stripe-root
    radius=pitch/(2*np.sin(np.pi/(2*cap)))
    widths=pitch+(radius-pitch)*np.sin(np.linspace(0,np.pi/2,steps+1))**2
    axial=np.r_[0,np.cumsum(np.sqrt(pitch**2-np.diff(widths)**2))]
    side=np.c_[axial,widths]
    if pointed:
        side=np.vstack(([-pitch*np.sqrt(.75),pitch/2],side))
        root=np.array([-pitch*np.sqrt(3),0.])
    else:
        root=np.zeros(2)
    angles=np.linspace(0,np.pi,cap+1)[1:-1]
    arc=np.c_[axial[-1]+radius*np.sin(angles),radius*np.cos(angles)]
    outline=np.vstack((root,side,arc,side[::-1]*[1,-1]))
    stripe=np.c_[np.arange(steps+1)*pitch,np.zeros(steps+1)]
    if not pointed:
        stripe=stripe[1:]
    return outline-root,stripe-root


def fit_loop(base,tip,pointed,fixed,page):
    """Search integer counts and rigid poses, requiring a real attachment at the base."""
    length=np.linalg.norm(tip-base)
    theta=np.arctan2(*(tip-base)[::-1])
    tree=cKDTree(fixed)
    offsets=np.arange(-3.,3.01,.25)
    dx,dy=np.meshgrid(offsets,offsets)
    shifts=np.c_[dx.ravel(),dy.ravel()]
    shifts=shifts[np.linalg.norm(shifts,axis=1)<=3.]
    origins=base+shifts
    attach=tree.query(origins)[0]
    origins=origins[(attach>=4.101)&(attach<=4.39)]
    best=None
    for cap in (2,3,4,5,6):
        for pitch in (4.13,4.19,4.26):
            for steps in range(2,round(length/pitch)+1):
                outline,stripe=pendant(steps,cap,pointed,pitch)
                local=np.vstack((outline,stripe))
                span=local[:,0].max()
                if abs(span-length)>5 or cKDTree(local).query(local,k=2)[0][:,1].min()<4.101:
                    continue
                for turn in (0,-2,2,-4,4,-6,6):
                    a=theta+np.radians(turn)
                    c,s=np.cos(a),np.sin(a)
                    rotated=local@np.array([[c,s],[-s,c]])
                    poses=origins[:,None,:]+rotated
                    ok=(np.minimum(poses,page-poses)>=1.551).all(axis=(1,2))
                    ok &= (tree.query(poses,distance_upper_bound=4.101)[0]>=4.101).all(axis=1)
                    if not ok.any():
                        continue
                    poses=poses[ok]
                    errors=np.linalg.norm(poses[:,0]-base,axis=1)**2+np.linalg.norm(poses[:,0]+span*np.array([c,s])-tip,axis=1)**2
                    score=errors+5*(.18*length-local[:,1].max())**2+abs(pitch-4.13)
                    i=score.argmin()
                    if best is None or score[i]<best[0]:
                        best=(score[i],poses[i].round(4),len(outline))
    if best is None:
        return flex_loop(base,tip,pointed,fixed,page)
    if best[0]>5:
        try:
            return flex_loop(base,tip,pointed,fixed,page)
        except ValueError:
            pass
    _,pts,n=best
    return pts[:n],pts[n:]


def flex_loop(base,tip,pointed,fixed,page):
    """Fit the two sides around a straight stripe when a rigid loop cannot fit."""
    from scipy.optimize import minimize
    from shapely.geometry import Polygon, LineString
    length=np.linalg.norm(tip-base)
    u=(tip-base)/length
    rotation=np.array([u,[-u[1],u[0]]])
    near=fixed[np.linalg.norm(fixed-base,axis=1)<length+12]
    best=None
    for cap in (3,4,5,2):
        for steps in range(2,round(length/4.1)+1):
            outline,stripe=pendant(steps,cap,pointed,4.16)
            seed=np.vstack((outline,stripe))
            span=seed[:,0].max()
            if abs(span-length)>4.6:
                continue
            seed=base+seed@rotation
            n=len(outline)
            m=len(seed)
            # Stripe stations translate together, with order and pitch fixed.
            jac=np.vstack((np.eye(n+1),np.tile(np.eye(n+1)[-1],(m-n-1,1))))
            i,j=np.triu_indices(m,1)
            a,b=np.where(np.linalg.norm(seed[:,None]-near,axis=2)<10)
            k=np.arange(n)
            l=np.roll(k,1)
            first=np.r_[i,a,k,0]
            second=np.r_[j,b+m,l,m+np.linalg.norm(near-base,axis=1).argmin()]
            sign=np.r_[np.ones(len(i)+len(a)),-np.ones(n+1)]
            limits=np.where(sign>0,4.105,4.385)**2
            weights=np.vstack((jac,np.zeros((len(near),n+1))))
            diff=weights[first]-weights[second]

            def constraints(x):
                pts=np.vstack((seed+jac@x.reshape(-1,2),near))
                v=pts[first]-pts[second]
                return sign*((v*v).sum(axis=1)-limits)

            def derivative(x):
                pts=np.vstack((seed+jac@x.reshape(-1,2),near))
                v=pts[first]-pts[second]
                return (2*sign[:,None,None]*diff[:,:,None]*v[:,None,:]).reshape(len(first),-1)

            start=np.zeros((n+1)*2)
            result=minimize(lambda x:x@x,start,jac=lambda x:2*x,method='SLSQP',
                bounds=[(-2.9,2.9)]*len(start),options={'maxiter':80,'ftol':1e-6},
                constraints={'type':'ineq','fun':constraints,'jac':derivative})
            if constraints(result.x).min() < -1e-5:
                continue
            pts=(seed+jac@result.x.reshape(-1,2)).round(4)
            poly=Polygon(pts[:n])
            if not poly.is_valid or not poly.contains(LineString(pts[n:])):
                continue
            if np.minimum(pts,page-pts).min()<1.55 or cKDTree(fixed).query(pts)[0].min()<4.1:
                continue
            score=result.fun/m+(span-length)**2+6*(max(5.6,.18*length)-outline[:,1].max())**2
            if best is None or score<best[0]:
                best=(score,pts[:n],pts[n:])
    if best is None:
        raise ValueError('no flexible loop fits')
    return best[1:]



def build(recipe,out,trial=True):
    """Replace labelled striped loops only. Keep the neighbouring plain loops fixed."""
    import csv,json
    from pathlib import Path
    from .return_course import read
    recipe=Path(recipe)
    spec=json.loads(recipe.read_text())
    jobs=json.loads((recipe.parent/spec['registration']).read_text())['jobs']
    if not jobs or not set(jobs)<= {'big','small'}:
        raise ValueError('expected a big or small board registration')
    loops=spec['loops']
    if trial:
        loops=[loops[spec['trial_index']]]
    selected={loop[0] for loop in loops}
    if not loops or len(selected)!=len(loops):
        raise ValueError('duplicate loop label')
    for size,job in jobs.items():
        matrix=np.asarray(job['px_to_mm'])
        page=np.asarray(job['page_mm'])
        rows=read(recipe.parent/spec['boards'][size])
        if not selected.issubset({r['part'] for r in rows}):
            raise ValueError('missing loop label')
        keep=[r for r in rows if r['part'] not in selected]
        fixed=np.array([[float(r['x_mm']),float(r['y_mm'])] for r in keep])
        courses={}
        changes=[]
        for name,b,t,pointed in loops:
            base,tip=np.c_[[b,t],np.ones(2)]@matrix.T
            if not isinstance(pointed,bool) or not np.isfinite([base,tip]).all() or np.linalg.norm(base-tip)<8.2:
                raise ValueError('invalid fringe axis or root type')
            # A fixed station already at the root supports the next station along the axis.
            if cKDTree(fixed).query(base)[0]<1.55:
                base=base+4.15*(tip-base)/np.linalg.norm(tip-base)
            outline,stripe=fit_loop(base,tip,pointed,fixed,page)
            # Leave the rounded end readable, especially on a narrow pendant.
            if len(stripe)>=4:
                stripe=stripe[1:-1] if 5<=len(stripe)<=6 else stripe[:-1]
            distance,index=cKDTree(fixed).query(outline[0])
            if not 4.1<=distance<=4.4:
                raise ValueError('unsupported attachment')
            if keep[index]['part'] not in spec['supports'][size][name]:
                raise ValueError(f'{name} meets an undeclared support')
            from shapely.geometry import Polygon, LineString
            polygon=Polygon(outline)
            if not polygon.is_valid or not polygon.contains(LineString(stripe)):
                raise ValueError('invalid loop or stripe outside outline')
            for suffix,points in [('outline',outline),('stripe',stripe),('join',np.array([fixed[index],outline[0]]))]:
                key=name+'_'+suffix
                courses[key]=dict(stations_mm=points.tolist(),closed=suffix=='outline',max_gap_mm=4.4)
                if suffix=='stripe':
                    courses[key]['max_straight_deviation_mm']=.01
                if suffix!='join':
                    keep.extend(dict(part=key,x_mm=x,y_mm=y) for x,y in points)
            changes.append(dict(part=name,previous=sum(r['part']==name for r in rows),
                outline=len(outline),stripe=len(stripe),adjacent=keep[index]['part'],gap=float(distance)))
            fixed=np.vstack((fixed,outline,stripe))
        minimum=cKDTree(fixed).query(fixed,k=2)[0][:,1].min()
        if minimum<4.1-1e-9 or np.min(np.minimum(fixed,page-fixed))<1.55:
            raise ValueError('spacing or containment failure')
        dest=Path(out)/size
        dest.mkdir(parents=True,exist_ok=False)
        with (dest/'draft.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['part','x_mm','y_mm'])
            writer.writeheader()
            writer.writerows(keep)
        (dest/'plan.json').write_text(json.dumps(dict(floor_mm=4.1,courses=courses),indent=1))
        (dest/'changes.json').write_text(json.dumps(changes,indent=1))
        print(size,len(fixed),minimum,changes)



