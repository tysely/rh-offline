"""Measured placement rules for revision guides (tapered rows, terminals, stems)."""

from itertools import combinations
import json

import numpy as np
from scipy.spatial import cKDTree
from shapely import MultiPoint, contains_xy

from . import geom, guided_courses as guided
from .png_source import write_json


def compact_shape(source, occupancy, axis, count_range):
    """Fit tapered rows inside the observed support, with fewer holes at the tip."""
    hull = MultiPoint(source).convex_hull
    centre = source.mean(0)
    axis = axis / max(float(np.linalg.norm(axis)), .01)
    lateral = np.array([-axis[1],axis[0]])
    support = hull.buffer(.72)
    pitch = occupancy.floor + .015
    patterns = {3:[(2,1)],4:[(1,2,1)],5:[(2,2,1),(1,3,1)],
                6:[(2,3,1),(1,2,2,1)],7:[(1,2,3,1),(2,2,2,1)],
                8:[(2,3,2,1)]}
    for count in count_range:
        trials = []
        for rows in patterns[count]:
            for phase in (0.,.5):
                sites = []
                for index,n in enumerate(rows):
                    offset = (index%2-.5)*pitch*.5 if phase else 0
                    for j in range(n):
                        sites.append(((index-(len(rows)-1)/2)*pitch*np.sqrt(3)/2,
                                      (j-(n-1)/2)*pitch+offset))
                points = np.asarray(sites)@np.vstack([axis,lateral])
                for along in (-1.4,-.7,0,.7,1.4):
                    for across in (-.9,-.45,0,.45,.9):
                        trials.append(points+centre+along*axis+across*lateral)
        if not trials:
            continue
        candidates = np.asarray(trials)
        inside = contains_xy(support,*np.moveaxis(candidates,-1,0)).all(axis=1)
        legal = occupancy.legal(candidates).all(axis=1)
        for q in candidates[inside&legal]:
            if geom._self_ok(q,occupancy.floor):
                return q
    # For a small berry keep a source-supported triangle rather than isolated scraps.
    available = source[occupancy.legal(source)]
    for count in (4,3):
        if count not in count_range:
            continue
        candidates = [np.array(q) for q in combinations(available,count)
                      if geom._self_ok(np.asarray(q),occupancy.floor)]
        usable = [q for q in candidates if MultiPoint(q).convex_hull.area >= .20*hull.area
                  and (cKDTree(q).query(q,k=2)[0][:,1] <= 5.8).all()]
        if usable:
            return max(usable,key=lambda q:MultiPoint(q).convex_hull.area)
    return None


def add_claim(claims, indices, owner, note):
    for i in indices:
        if i in claims and claims[i][0]!=owner:
            raise ValueError(f'Overlapping revision 4 source claims for {owner}.')
        claims[int(i)]=(owner,note)


def berry_units(builder, guide, claims, units=None):
    P=geom.apply(builder.A,builder.src.points)
    index=guide['index']
    rows=[]
    big=builder.board[0]==575
    if units is None:
        units=guide['spec']['r4']['berry_units']
    for unit in units:
        owner=unit['name']
        owned=[index[s] for s in unit['owners']]
        add_claim(claims,owned,owner,'named source remainder outside reconstructed berry or stem')
        record={'part':owner,'terminals':[],'routes':[]}
        routes=[[index[s] for s in route] for route in unit['routes']]
        tips=[]
        notes=[]
        def occupancy():
            return geom.Occupancy(builder.placed_xy,board=builder.board,floor=builder.floor)
        for j,source_ids in enumerate(unit['terminals'],1):
            ids=[index[s] for s in source_ids]
            cloud=P[ids]
            ends=P[[path[end] for path in routes for end in (0,-1)]]
            vector=cloud.mean(0)-ends[np.linalg.norm(ends-cloud.mean(0),axis=1).argmin()]
            q=compact_shape(cloud,occupancy(),vector,range(7,2,-1) if big else range(4,2,-1))
            if q is None:
                notes.append(f'Berry {j} is omitted as a whole where the measured terminal cannot hold three holes.')
                record['terminals'].append({'ordinal':j,'source_ids':source_ids,'status':'omitted'})
                continue
            guided.add_part(builder,f'{owner}_BERRY_{j}',q,'unit','stamp','Measured filled terminal berry',owner)
            add_claim(claims,ids,owner,'filled source terminal restoned as a smaller whole')
            tips.append(q)
            record['terminals'].append({'ordinal':j,'source_ids':source_ids,'stones':np.round(q,4).tolist()})
        for j,route in enumerate(routes,1):
            q,short=measured_open_route(P[route],occupancy(),4.5 if big else 4.8)
            if q is None:
                notes.append(f'Stem segment {j} is unresolved at the source crossing or approach.')
                record['routes'].append({'ordinal':j,'status':'unresolved','source_ids':
                                          unit['routes'][j-1]})
                continue
            guided.add_part(builder,f'{owner}_STEM_{j}',q,'course','chain','Measured source stem route',owner)
            add_claim(claims,route,owner,'source stem routed between retained terminals or crossings')
            gaps=[round(float(cKDTree(terminal).query(q[[0,-1]])[0].min()),4) for terminal in tips]
            if short:
                notes.append(f'Stem {j} keeps a shortened source run beside the terminal or crossing.')
            record['routes'].append({'ordinal':j,'stones':np.round(q,4).tolist(),
                                     'shortened':short,'terminal_distances_mm':gaps})
        builder.report[owner]={'kind':'unit','construction':'chain','source_stones':len(owned),
            'copies':1,'board_stones':0,
            'notes':['Seeded each supported terminal before approaching stems. The filled berry masses use fewer stones.']+notes}
        rows.append(record)
    return rows


def circle(centre, count, radius, phase):
    angle=phase+2*np.pi*np.arange(count)/count
    return centre+radius*np.column_stack((np.cos(angle),np.sin(angle)))


def ring_pair(centre, occupancy):
    """Fit both ring treatments in a common window."""
    result=[]
    for count in (6,7):
        radius=(occupancy.floor+.008)/(2*np.sin(np.pi/count))
        rows=[]
        for phase in np.linspace(0,2*np.pi/count,84,endpoint=False):
            q=circle(centre,count,radius,phase)
            if count==6:
                q=np.vstack([centre,q])
            if guided.legal(occupancy,q):
                rows.append(q)
        if not rows:
            return None
        result.append(max(rows,key=lambda q:float(occupancy.dist(q).min())))
    return result


def sweep_pair(P, tracks, rings, builder):
    """Fit three source tracks with clearance for either ring treatment."""
    centres=P[[row[0] for row in rings]]
    base=geom.Occupancy(builder.placed_xy,board=builder.board,floor=builder.floor)
    centre_tree=cKDTree(centres)
    for adjustment in (.8,1.15,1.45,1.8,2.15):
        through=[]
        for track in (0,3):
            source=P[tracks[track][0]]
            dist, ids=centre_tree.query(source)
            away=(source-centres[ids])/dist[:,None]
            pressure=np.clip((12.-dist)/3.,0,1)
            changed=source+adjustment*pressure[:,None]*away
            courses=guided.spaced_courses(changed,base,retreat=1.7,max_gap=5.35)
            through.append(courses[:22])
        for a in through[0]:
            for b in through[1]:
                if not geom._self_ok(np.vstack([a,b]),builder.floor):
                    continue
                occupancy=geom.Occupancy(np.vstack([base.base,a,b]),board=builder.board,floor=builder.floor)
                paired=[]
                for centre in centres:
                    options=ring_pair(centre,occupancy)
                    if options is None:
                        break
                    occupancy.add(np.vstack(options))
                    paired.append(options)
                if len(paired)!=len(centres):
                    continue
                samples=[geom.smooth_guide(c,False,sigma=.12,step=.13)[0] for c in (a,b)]
                tree=[cKDTree(s) for s in samples]
                middle=[]
                for segment in tracks[1]:
                    original=P[segment]
                    centreline=(samples[0][tree[0].query(original)[1]]+samples[1][tree[1].query(original)[1]])/2
                    # Keep the source start and stop windows and move only within the band.
                    proposal=.22*original+.78*centreline
                    ranked=guided.spaced_courses(proposal,occupancy,retreat=2.45,max_gap=5.5)
                    run=ranked[0] if ranked else guided.flexible_course(proposal,occupancy,retreat=2.8,max_gap=5.6)
                    if run is None:
                        break
                    occupancy.add(run)
                    middle.append(run)
                if len(middle)==len(tracks[1]):
                    return {0:[a],1:middle,3:[b]},paired,adjustment
    return None


def measured_open_route(source, occupancy, retreat):
    path=guided.flexible_course(source,occupancy,retreat=retreat,max_gap=5.65)
    if path is None:
        runs=guided.spaced_courses(source,occupancy,retreat=retreat,max_gap=5.65)
        path=runs[0] if runs else None
    if path is None:
        middle=source.mean(0)
        anchor=np.linalg.norm(source-middle,axis=1).argmin()
        # The two cropped approaches are separate trials with an explicit loss.
        trials=[guided.flexible_course(p,occupancy,retreat=retreat,max_gap=5.5)
                for p in (source[:anchor+1],source[anchor:]) if len(p)>=2]
        candidates=[q for q in trials if q is not None and len(q)>=2]
        return (max(candidates,key=len),True) if candidates else (None,True)
    return path,False


def small_buds(builder, guide, claims):
    P=geom.apply(builder.A,builder.src.points)
    index=guide['index']
    spec=guide['spec']['bud_groups']
    output=[]
    for side,key in enumerate(('positive','opposite'),1):
        owner=f'SMALL_BUDS_{side}'
        ids=[index[s] for s in spec['owners'][side-1]]
        add_claim(claims,ids,owner,'short fill rows and fork tips sacrificed at small size')
        notes=[]; pieces=[]
        for j,row in enumerate(spec['courses'][:9],1):
            path=[index[s] for s in row[key]]
            occ=geom.Occupancy(builder.placed_xy,board=builder.board,floor=builder.floor)
            q,short=measured_open_route(P[path],occ,5.1 if j<=3 else 3.3)
            role='stem' if j<=3 else 'half outline'
            if q is None:
                notes.append(f'{role.title()} {j} has no readable legal run.')
                pieces.append({'role':role,'ordinal':j,'status':'unresolved'})
                continue
            if short:
                notes.append(f'{role.title()} {j} gives up one end near a crossing.')
            guided.add_part(builder,f'{owner}_{j}',q,'course','chain',f'Measured bud {role}',owner)
            add_claim(claims,path,owner,f'source {role} restoned at small scale')
            pieces.append({'ordinal':j,'role':role,'shortened':short,'points':np.round(q,4).tolist()})
        builder.report[owner]={'kind':'unit','construction':'outline','source_stones':len(ids),
            'copies':1,'board_stones':0,
            'notes':['Separate open halves define each split bud. The intervening stem is a measured source course.',
                     'Named sacrifice of short interior fill rows and tiny fork tips.']+notes}
        output.append({'side':key,'courses':pieces})
    return output


def small_diagonal_sprig(builder,guide,claims):
    P=geom.apply(builder.A,builder.src.points)
    index=guide['index']
    spec=guide['spec']['terminal_groups'][0]
    choices={}
    output=[]
    for side,key in enumerate(('positive','opposite'),1):
        owner=f'SMALL_DIAGONAL_{side}'
        ids=[index[s] for s in spec['owners'][side-1]]
        add_claim(claims,ids,owner,'named small-board diagonal sprig sacrifice')
        stem=[index[s] for s in spec['stems'][0][key]]
        occ=geom.Occupancy(builder.placed_xy,board=builder.board,floor=builder.floor)
        chain,short=measured_open_route(P[stem],occ,4.9)
        if chain is not None:
            guided.add_part(builder,owner+'_STEM',chain,'course','chain','Measured diagonal sprig stem',owner)
            add_claim(claims,stem,owner,'source diagonal stem restoned at small scale')
        note=['Continuous diagonal stem follows the source.'] if chain is not None and not short else [
              'The diagonal stem needs a shortened run at the small fit.']
        choices[key]=(owner,chain,stem,note)
        builder.report[owner]={'kind':'unit','construction':'chain','source_stones':len(ids),
                               'copies':1,'board_stones':0,'notes':note}
    for j,leaf in enumerate(spec['leaves'],1):
        resolved=[]
        for key in ('positive','opposite'):
            owner,stem,source_stem,notes=choices[key]
            ids=[index[s] for s in leaf[key]]
            outline=P[ids]
            if stem is None:
                continue
            occ=geom.Occupancy(builder.placed_xy,board=builder.board,floor=builder.floor)
            root=P[source_stem][np.linalg.norm(P[source_stem]-outline.mean(0),axis=1).argmin()]
            filled=j in guide['spec']['r4']['filled_diagonal_leaves']
            hull=MultiPoint(outline).convex_hull
            q=(compact_shape(outline,occ,outline.mean(0)-root,range(4,2,-1)) if filled else
               geom.closed_course(np.array(hull.exterior.coords[:-1]),occ,pitch=4.16,sigma=.15,pmax=5.85))
            mode='compact filled leaf' if filled else 'pointed hollow outline'
            if q is None or cKDTree(stem).query(q)[0].min()>6.6:
                sites=outline[occ.legal(outline)]
                found=[np.array([a,b]) for a,b in combinations(sites,2)
                       if builder.floor<=np.linalg.norm(a-b)<=5.8
                       and cKDTree(stem).query([a,b])[0].min()<=6.6]
                axis=outline.mean(0)-root
                q=max(found,key=lambda p:abs((p[1]-p[0])@axis)) if found else None
                mode='two-stone angled spur'
            if q is not None:
                resolved.append((key,owner,q,mode,ids,stem))
        if len(resolved)!=2:
            for owner,_,_,notes in choices.values():
                notes.append(f'Leaf {j} omitted on both halves where a source-supported attachment could not fit.')
            output.append({'leaf':j,'status':'omitted as a pair'})
            continue
        entry={'leaf':j}
        for key,owner,q,mode,ids,stem in resolved:
            guided.add_part(builder,f'{owner}_LEAF_{j:02}',q,
                            'unit' if mode=='compact filled leaf' else 'course',
                            'stamp' if mode=='compact filled leaf' else ('outline' if mode=='pointed hollow outline' else 'chain'),
                            'Measured small diagonal leaf or spur',owner)
            add_claim(claims,ids,owner,f'small {mode}')
            entry[key]={'mode':mode,'stones':np.round(q,4).tolist(),
                        'stem_distance_mm':float(cKDTree(stem).query(q)[0].min())}
        output.append(entry)
    return output


def star_bursts(builder,guide,claims):
    P=geom.apply(builder.A,builder.src.points)
    index=guide['index']
    spec=guide['spec']['r4']
    records=[]
    for j,(hub,paths) in enumerate(zip(spec['star_hubs'],spec['star_rays'],strict=True),1):
        owner=f'SMALL_STAR_{j}'
        ids=[index[s] for s in hub]
        ray_ids=[[index[s] for s in row] for row in paths]
        add_claim(claims,ids+[i for row in ray_ids for i in row],owner,'named starburst source station reduction')
        centre=P[ids].mean(0)
        notes=[]; data={'part':owner,'rays':[]}
        occ=geom.Occupancy(builder.placed_xy,board=builder.board,floor=builder.floor)
        hub_cloud=None
        for count in (6,5,4):
            options=[np.vstack([centre,circle(centre,count,builder.floor+.012,angle)])
                     for angle in np.linspace(0,2*np.pi/count,36,endpoint=False)]
            legal=[q for q in options if guided.legal(occ,q)]
            if legal:
                hub_cloud=max(legal,key=lambda q:float(occ.dist(q).min()))
                break
        if hub_cloud is None:
            notes.append('Compact star hub is omitted at the measured footprint because another course occupies it.')
        else:
            guided.add_part(builder,owner+'_HUB',hub_cloud,'unit','rings','Small compact source hub',owner)
            data['hub']=np.round(hub_cloud,4).tolist()
        for n,ray in enumerate(ray_ids,1):
            occ=geom.Occupancy(builder.placed_xy,board=builder.board,floor=builder.floor)
            source_ray=P[ray]
            run=guided.flexible_course(source_ray,occ,retreat=2.4,max_gap=5.25)
            if hub_cloud is not None:
                hub_tree=cKDTree(hub_cloud)
                axis=source_ray[0]-centre
                axis/=np.linalg.norm(axis)
                for extension in (.45,.9,1.35,1.8,2.25):
                    start=source_ray[0]-extension*axis
                    if not occ.legal(start[None])[0] or hub_tree.query(start)[0]>4.7:
                        continue
                    proposals=guided.spaced_courses(np.vstack([start,source_ray]),occ,
                                                    retreat=.55,max_gap=5.40)
                    rooted=[q for q in proposals if hub_tree.query(q[0])[0]<=4.7]
                    if rooted:
                        run=rooted[0]
                        break
            if run is None or hub_cloud is None or cKDTree(hub_cloud).query(run)[0].min()>6.6:
                notes.append(f'Source ray {n} omitted as a whole because the compact hub or adjacent course blocks its approach.')
                continue
            guided.add_part(builder,f'{owner}_RAY_{n}',run,'course','chain','Measured source ray near compact hub',owner)
            data['rays'].append({'ordinal':n,'stones':np.round(run,4).tolist(),
                                 'hub_distance_mm':float(cKDTree(hub_cloud).query(run)[0].min())})
        builder.report[owner]={'kind':'unit','construction':'chain','source_stones':len(ids)+sum(map(len,ray_ids)),
            'copies':1,'board_stones':0,'notes':['Compact hub and retained rays were fitted at small scale.']+notes}
        records.append(data)
    return records


def trefoil_trial(builder,guide,claims):
    points=geom.apply(builder.A,builder.src.points)
    spec=guide['spec']['terminal_groups'][1]
    proposed=np.asarray(guide['spec']['r4']['trefoil_trials'],float)
    index=guide['index']
    evidence=[]
    ids=[]
    for i,q in enumerate(proposed):
        side='positive' if i<4 else 'opposite'
        number=0 if i%4<2 else 2
        pool=[index[s] for s in spec['leaves'][number][side]]
        if number==0:
            pool += [index[s] for s in spec['stems'][0][side][:5]]
            # One proposal lies on a recovered interior notch station that was
            # outside the r3 selected stem and lobe traces.
            pool += [index[s] for s in spec['unresolved_ids'][i>=4]]
        d,j=cKDTree(points[pool]).query(q)
        ids.append(pool[j])
        evidence.append({'xy_mm':q.tolist(),'lobe':number+1,'side':side,
                         'source_id':list(index)[pool[j]],'source_distance_mm':float(d)})
    occ=geom.Occupancy(builder.placed_xy,board=builder.board,floor=builder.floor)
    distances=occ.dist(proposed)
    supported=max(row['source_distance_mm'] for row in evidence)<=1.20
    legal=guided.legal(occ,proposed)
    for row,d in zip(evidence,distances,strict=True):
        row['bridge_to_existing_mm']=float(d-3.1)
    if supported and legal:
        for i,(q,idx) in enumerate(zip(proposed,ids,strict=True),1):
            guided.add_part(builder,f'CURLED_TERMINAL_NOTCH_{i}',[q],'dot','single',
                            'Source-supported trefoil rim or adjoining notch station','CURLED_TERMINAL')
            claims[idx]=('CURLED_TERMINAL','retained source station in verified 5/8/6 trefoil trial')
    return {'part':'CURLED_TERMINAL_5_8_6','disposition':'placed' if supported and legal else 'trial rejected',
            'source_supported':supported,'legal_at_placement':legal,'proposed':evidence}


def diagonal_tip_and_stem(stem, tip, occupancy):
    """Give the terminal cap before the stem a chance to retain the pointed end."""
    hull=MultiPoint(tip).convex_hull
    wall=np.asarray(hull.exterior.coords[:-1])
    candidates=[]
    outline=geom.closed_course(wall,occupancy,pitch=4.18,sigma=.12,pmax=5.55)
    if outline is not None:
        candidates.append(outline)
    q=compact_shape(tip,occupancy,tip.mean(0)-stem[0],range(4,2,-1))
    if q is not None:
        polygon=MultiPoint(q).convex_hull
        wall=np.asarray(polygon.exterior.coords[:-1])
        if len(wall)==len(q) and np.linalg.norm(wall-np.roll(wall,1,axis=0),axis=1).max()<=5.4:
            candidates.append(wall)
    for cap in candidates:
        occ=geom.Occupancy(np.vstack([occupancy.base,cap]),transforms=occupancy.transforms,
                           board=occupancy.board,floor=occupancy.floor)
        chain=guided.flexible_course(stem,occ,retreat=6.5,max_gap=5.4)
        if chain is not None and cKDTree(cap).query(chain[0])[0]<=6.0:
            return chain,cap
    return None


def seed_field(builder,guide,claims):
    ids=[guide['index'][s] for s in guide['spec']['r4']['small_field']]
    P=geom.apply(builder.A,builder.src.points)
    add_claim(claims,ids,'FIELD','r3 fitted field station retained during ring comparison')
    builder.report['FIELD']={'kind':'ground','construction':'scatter','source_stones':len(ids),
        'copies':1,'board_stones':0,'notes':['Kept the 210 emitted r3 field stations at their exact fitted positions.']}
    for i in sorted(ids):
        guided.add_part(builder,f'FIELD_{i:04}',P[i:i+1],'ground','scatter','Measured r3 field station','FIELD')


def free_rings(builder,guide,claims):
    index=guide['index']
    P=geom.apply(builder.A,builder.src.points)
    result=[]
    for j,source in enumerate(guide['spec']['r4']['free_rings'],1):
        centre=index[source['centre']]
        outer=[index[s] for s in source['outer']]
        name=f'FREE_RING_{j}'
        add_claim(claims,[centre,*outer],name,'freestanding source circle restoned in a common ring window')
        occ=geom.Occupancy(builder.placed_xy,board=builder.board,floor=builder.floor)
        options=ring_pair(P[centre],occ)
        if options is None:
            raise ValueError('Both free-standing ring options require a common legal window.')
        regular,hollow=options
        guided.add_part(builder,name,regular[1:],'course','rings','Measured free-standing ring',name)
        guided.add_part(builder,name+'_DOT',regular[:1],'dot','single','Measured source centre',name)
        builder.placed_xy=np.vstack([builder.placed_xy,hollow])
        builder.report[name]={'kind':'unit','construction':'rings','source_stones':len(outer)+1,'copies':1,
                              'board_stones':0,'notes':['Reserved clearance for either ring treatment.']}
        result.append({'part':name,'centre_source_id':source['centre'],
                       'centre':np.round(regular,4).tolist(),'hollow':np.round(hollow,4).tolist()})
    return result


def use_hollow_rings(builder,guide,claims,out):
    sweeps=json.loads((out/'sweep_tracks.json').read_text(encoding='utf-8'))
    free=json.loads((out/'free_ring_options.json').read_text(encoding='utf-8'))
    replacements={}
    for side,row in enumerate(sweeps,1):
        for j,q in enumerate(row['hollow_rings'],1):
            replacements[f'SWEEP_{side}_RING_{j}']=q[1:]
            key='positive' if side==1 else 'opposite'
            i=guide['index'][guide['spec']['rings'][j-1][key][0]]
            claims[i]=(f'SWEEP_{side}','source centre dot sacrificed to open the seven-stone ring')
        row['rings']=row['hollow_rings']
    for row in free:
        name=row['part']
        replacements[name]=row['hollow']
        i=guide['index'][row['centre_source_id']]
        claims[i]=(name,'source centre dot sacrificed to open the seven-stone ring')
    dots={name+'_DOT' for name in replacements}
    builder.placed=[t for t in builder.placed if t[2] not in replacements and t[2] not in dots]
    for name in dots:
        del builder.parts[name]
    for name,stations in replacements.items():
        builder.placed.extend((float(x),float(y),name) for x,y in stations)
    write_json(out/'sweep_tracks.json',sweeps)
