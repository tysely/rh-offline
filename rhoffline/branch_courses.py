"""Re-stone source-guided branching courses, emitting each junction once."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from shapely.geometry import LineString
from .joint_fringe import solve
from .return_course import read


def fit_branches(source, courses, size, fixed, page):
    junctions={}
    seed=[]
    paths={}
    for name,(ids,big,small) in courses.items():
        count=big if size=='big' else small
        if count<1 or len(ids)<2 or len(set(ids))!=len(ids):
            raise ValueError('invalid branch')
        pts=np.array([source[i] for i in ids])
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        sampled=np.column_stack([np.interp(np.linspace(0,arc[-1],count+1),arc,col) for col in pts.T])
        path=[]
        for i,point in enumerate(sampled):
            key=ids[0] if i==0 else ids[-1] if i==count else None
            if key is not None and key in junctions:
                path.append(junctions[key])
            else:
                if key is not None:
                    junctions[key]=len(seed)
                path.append(len(seed))
                seed.append(point)
        paths[name]=path
    seed=np.array(seed)
    result=solve(seed,seed,fixed,[],page,chains=list(paths.values()))
    for name,path in paths.items():
        line=LineString(result[path])
        if not line.is_simple:
            raise ValueError('crossed branch')
        for other,q in paths.items():
            if other>=name:continue
            hit=line.intersection(LineString(result[q]))
            if not hit.is_empty and (hit.geom_type!='Point' or not set(path).intersection(q)):
                raise ValueError('unplanned branch crossing')
    return result,paths


def run(recipe,out):
    recipe=Path(recipe)
    root=recipe.parent
    spec=json.loads(recipe.read_text())
    if 'scan' in spec:
        scan=json.loads((root/spec['scan']).read_text())
        if scan['source_sha256']!=hashlib.sha256((root/spec['source']).read_bytes()).hexdigest():
            raise ValueError('source changed since scan')
        if 'courses' in spec or len(scan['proposals'])!=1:
            raise ValueError('expected one reviewed scan and no manual courses')
        levels=scan['proposals'][0]['levels']
        if len(levels)!=len(spec['intervals']):
            raise ValueError('interval counts do not match detected forks')
        spec['source_link_px']=scan['link_px']
        spec['courses']={}
        for k,(level,counts) in enumerate(zip(levels,spec['intervals'])):
            for role in ('spine','left','right'):
                ids=[int(key[1:]) for key in level[role]]
                spec['courses'][f'fork{k+1}_{role}']=[ids,*counts[role]]
    src=read(root/spec['source'])
    px={int(r['source_id'][1:]):[float(r['x_px']),float(r['y_px'])] for r in src}
    groups={int(r['source_id'][1:]):r['ornament'] for r in src}
    link=float(spec['source_link_px'])
    if len(px)!=len(src) or not np.isfinite(link) or link<=0 or not spec['replace']:
        raise ValueError('invalid source or replacement list')
    membership={}
    ends=set()
    interior=set()
    for name,(ids,_,_) in spec['courses'].items():
        if len(ids)<2 or len(set(ids))!=len(ids):
            raise ValueError('invalid source path')
        points=np.array([px[i] for i in ids])
        if not np.isfinite(points).all() or np.linalg.norm(np.diff(points,axis=0),axis=1).max()>link:
            raise ValueError(f'unsupported source span in {name}')
        if interior.intersection(ids) or ends.intersection(ids[1:-1]):
            raise ValueError('split courses at each shared junction')
        interior.update(ids[1:-1])
        ends.update([ids[0],ids[-1]])
        for i in ids:
            membership.setdefault(i,[]).append(name)
    if len({groups[i] for i in membership})!=1:
        raise ValueError('expected one source ornament')
    jobs=json.loads((root/spec['registration']).read_text())['jobs']
    if not jobs or not set(jobs)<= {'big','small'}:
        raise ValueError('invalid registered boards')
    for size,job in jobs.items():
        matrix=np.array(job['px_to_mm'])
        source={k:matrix@np.r_[v,1] for k,v in px.items()}
        rows=read(root/spec['boards'][size])
        if not set(spec['replace'])<={r['part'] for r in rows}:
            raise ValueError('missing input course')
        kept=[r for r in rows if r['part'] not in spec['replace']]
        fixed=np.array([[float(r['x_mm']),float(r['y_mm'])] for r in kept])
        points,paths=fit_branches(source,spec['courses'],size,fixed,np.array(job['page_mm']))
        plan={k:dict(stations_mm=points[v].tolist(),closed=False,max_gap_mm=4.4) for k,v in paths.items()}
        for i,(x,y) in enumerate(points):
            members=[k for k,v in paths.items() if i in v]
            kept.append(dict(part='vein_'+'_'.join(members),x_mm=x,y_mm=y))
        dest=Path(out)/size
        dest.mkdir(parents=True,exist_ok=False)
        with (dest/'draft.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(kept)
        (dest/'plan.json').write_text(json.dumps(dict(floor_mm=4.1,courses=plan),indent=1))
        with (dest/'source_courses.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['source_id','branch_membership'])
            for r in src:
                writer.writerow([r['source_id'],' '.join(membership.get(int(r['source_id'][1:]),[]))])
        print(size,len(points),'vein stations',len(kept),'total')
