"""Find cyclic repeats independently of concentric rings, retaining per-station evidence."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .return_course import read


def rotation(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,s],[-s,c]])


def detect(points,tolerance=2.,max_order=24):
    """Keep closed permutations only. Test every turn against the original coordinates."""
    p=np.asarray(points,float)
    if len(p)<6 or len(np.unique(p,axis=0))!=len(p) or not 0<tolerance<np.inf:
        return None
    centre=p.mean(0)
    b=p-centre
    tree=cKDTree(b)
    radius=np.linalg.norm(b,axis=1)
    outer=radius>.5*radius.max()
    for n in range(min(max_order,len(p)//2),2,-1):
        step=tree.query(b@rotation(2*np.pi/n))[1]
        dest=np.arange(len(b))
        ok=np.ones(len(b),bool)
        worst=np.zeros(len(b))
        for k in range(1,n+1):
            dest=step[dest]
            d,j=tree.query(b@rotation(k*2*np.pi/n))
            worst=np.maximum(worst,d)
            ok &= (dest==j)&(d<=tolerance)&(np.bincount(j,minlength=len(p))[j]==1)
            if k<n:
                ok &= dest!=np.arange(len(b))
            if np.mean(ok[outer])<.85:
                break
        else:
            for _ in range(n):
                ok &= ok[step]
            if np.mean(ok[outer])<.85:
                continue
            phase=np.angle(np.mean(np.exp(1j*n*np.arctan2(b[ok,0],-b[ok,1]))))/n
            return dict(order=n,centre_px=centre.tolist(),phase_deg=float(np.degrees(phase)),
                        matched=int(ok.sum()),mask=ok,successor=step,worst=worst)
    return None


def scan(source,out,tolerance):
    rows=read(Path(source))
    if not rows or not 0<tolerance<np.inf or len({r['source_id'] for r in rows})!=len(rows):
        raise ValueError('expected unique source stations and a positive tolerance')
    dest=Path(out)
    dest.mkdir(parents=True,exist_ok=False)
    report={}
    with (dest/'orbits.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['ornament','source_id','next_id','worst_px','matched'])
        for group in sorted({r['ornament'] for r in rows}):
            part=[r for r in rows if r['ornament']==group]
            result=detect([[float(r['x_px']),float(r['y_px'])] for r in part],tolerance)
            if result is None:
                continue
            for r,j,d,ok in zip(part,result.pop('successor'),result.pop('worst'),result.pop('mask')):
                w.writerow([group,r['source_id'],part[j]['source_id'] if ok else '',round(d,4),bool(ok)])
            report[group]=dict(result,total=len(part),tolerance_px=tolerance,
                               source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest())
    (dest/'scan.json').write_text(json.dumps(report,indent=2))
    print(report)
    return 0
