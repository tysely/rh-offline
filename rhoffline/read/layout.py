"""Composition evidence. References identify existing motifs, never new stone owners."""
from collections import defaultdict

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from .concentric import arc


def staggered(centres, pitch):
    """Two parallel rows with a strictly alternating projected order."""
    if len(centres) < 6:
        return
    # With two rows one of the first three centres shares a row with
    # another. Also test the longest candidate chords to reduce noise.
    starts = centres[:3]
    vectors = (centres[:, None] - starts).reshape(-1,2)
    for k in np.argsort(-np.linalg.norm(vectors,axis=1)):
        u = vectors[k]
        if np.linalg.norm(u) < pitch:
            continue
        u = u/np.linalg.norm(u)
        if u[np.argmax(abs(u))] < 0:
            u = -u
        v = np.array([-u[1],u[0]])
        y = centres @ v
        if np.ptp(y) < 2*pitch:
            continue
        mask = y > (y.min()+y.max())/2
        if min(mask.sum(), (~mask).sum()) < 3:
            continue
        if max(np.ptp(y[mask]), np.ptp(y[~mask])) > .15*pitch:
            continue
        x = centres @ u
        order = np.argsort(x)
        if np.any(np.diff(x[order]) < pitch) or np.any(mask[order][1:] == mask[order][:-1]):
            continue
        rows = []
        for side in [False, True]:
            ids = order[mask[order] == side]
            intervals = np.diff(x[ids])
            if np.ptp(intervals) > .2*np.median(intervals):
                break
            rows.append(dict(instance_order=ids.tolist(), intervals_mm=intervals.tolist()))
        else:
            return dict(direction=u.tolist(),rows=rows, interleaved_order=order.tolist(),
                        separation_mm=float(y[mask].mean()-y[~mask].mean()))


def _flanks(q, centres, origin, group, pitch):
    """Only record a pair when both sides have unambiguous, comparable neighbours."""
    if len(group['instances']) != 2*len(centres):
        return
    positions = np.array([q[m['stations']].mean(0) for m in group['instances']])
    d, j = cKDTree(centres).query(positions,k=2)
    if (np.any(d[:,1]-d[:,0] < pitch) or np.ptp(d[:,0]) > pitch or
            not np.all(np.bincount(j[:,0],minlength=len(centres)) == 2)):
        return
    result = []
    for k, centre in enumerate(centres):
        ids = np.flatnonzero(j[:,0]==k)
        u = centre-origin
        v = positions[ids]-centre
        side = v @ np.array([-u[1],u[0]])/np.linalg.norm(u)
        if side.min() >= -pitch or side.max() <= pitch:
            return
        result.append(ids[np.argsort(side)].tolist())
    return result


def arrangements(points, reading):
    pitch = reading['pitch']
    result = []
    arcs = []
    for cls in reading['classes']:
        q = points[cls['stations']]
        hypotheses = cls['construction_hypotheses']
        families = defaultdict(list)
        for i,h in enumerate(hypotheses):
            if h['kind']=='repeated_neighbourhood':
                centres = np.array([q[member['stations']].mean(0) for member in h['instances']])
                sequence = curved_order(centres)
                if sequence:
                    gaps = ornament_gaps(points, reading['classes'], centres, sequence['instance_order'], pitch)
                    result.append(dict(kind='curved_sequence', status='REVIEW',piece_class=cls['id'],
                                       hypothesis_index=i,layout=sequence,ornaments=gaps))
            if h['kind']=='translated_strip':
                strips = strip_layout(points, cls, h, pitch)
                if strips:
                    result.append(strips)
            if h['kind']=='pointed_motif':
                families[h.get('master_tip', h['stations'][0])].append(i)
            if h['kind']=='concentric_motif' and 'arc' in h:
                arcs.append((cls['id'],i,h['arc']))
        for ids in families.values():
            centres = np.array([hypotheses[i]['core']['centre_mm'] for i in ids])
            layout = arc(centres,pitch)
            if not layout:
                continue
            origin = np.array(layout['centre_mm'])
            tips = q[[hypotheses[i]['stations'][0] for i in ids]]
            radial = centres-origin
            heading = tips-centres
            angle = np.arctan2(radial[:,0]*heading[:,1]-radial[:,1]*heading[:,0],
                               (radial*heading).sum(axis=1))
            record = dict(kind='pointed_arc',status='REVIEW',piece_class=cls['id'],
                          hypothesis_indices=ids, layout=layout, tip_offsets_deg=np.degrees(angle).tolist())
            for j,h in enumerate(hypotheses):
                if h['kind']=='repeated_neighbourhood':
                    flanks = _flanks(q,centres,origin,h,pitch)
                    if flanks:
                        record['neighbours'] = dict(hypothesis_index=j, flanking_instances=flanks)
            result.append(record)
    for record in result:
        if record['kind'] != 'pointed_arc':
            continue
        layout = record['layout']
        for label, i, other in arcs:
            distance = float(np.linalg.norm(np.subtract(layout['centre_mm'],other['centre_mm'])))
            if distance <= .1*pitch and abs(layout['radius_mm']-other['radius_mm']) >= pitch:
                record.setdefault('concentric_arcs',[]).append(dict(piece_class=label,
                                  hypothesis_index=i, centre_difference_mm=distance))
    for i,g in enumerate(reading['assemblies']):
        if g['kind'] == 'framed_repeat':
            centres = np.array([points[cp['interior']].mean(0) for cp in g['instances']])
            layout = staggered(centres,pitch)
            if layout:
                result.append(dict(kind='staggered_rows',status='REVIEW',assembly_index=i,layout=layout))
    return result


def piece_array(points, cls, pitch):
    """Prove translation at every mapped station, including detached pieces."""
    if len(cls['copies']) < 2 or len(cls['stations']) < 5:
        return
    members = [cls,*cls['copies']]
    centres = np.array([points[cp['stations']].mean(0) for cp in members])
    u = np.linalg.eigh(np.cov(centres.T))[1][:,-1]
    if u[np.argmax(abs(u))] < 0:
        u = -u
    order = np.argsort(centres @ u)
    step = (centres[order[-1]]-centres[order[0]])/(len(order)-1)
    if np.linalg.norm(step) < pitch:
        return
    initial = points[members[order[0]]['stations']]
    errors = []
    for k,i in enumerate(order):
        measured = points[members[i]['stations']]
        error = np.linalg.norm(measured-initial-k*step,axis=1).max()
        if error > .08*pitch:
            return
        errors.append(float(error))
    return dict(kind='piece_array',status='REVIEW',instance_order=order.tolist(),
                step_mm=step.tolist(),max_error_mm=max(errors))


def coordinated_trims(points, classes, pitch):
    """Relate adjacent repeat runs with the same step. Do not infer a physical join."""
    runs = []
    for cls in classes:
        for h in cls['construction_hypotheses']:
            if h['kind']=='piece_array':
                members = [cls,*cls['copies']]
                units = [members[k]['stations'] for k in h['instance_order']]
            elif h['kind']=='translated_strip' and not cls['copies']:
                units = [np.asarray(cls['stations'])[u] for u in h['units']]
            else:
                continue
            runs.append((cls['id'],units,np.array(h['step_mm'])))
    result = []
    for k,(name,units,step) in enumerate(runs):
        direction = step/np.linalg.norm(step)
        for other,neighbours,delta in runs[k+1:]:
            if len(units)!=len(neighbours) or np.linalg.norm(step-delta)*len(units) > .15*pitch:
                continue
            offsets, gaps = [], []
            for ids,jds in zip(units,neighbours):
                a,b = points[ids],points[jds]
                offsets.append(b.mean(0)-a.mean(0))
                gaps.append(float(cKDTree(a).query(b)[0].min()))
            if max(gaps) > 3*pitch or np.ptp(offsets,axis=0).max() > .15*pitch:
                continue
            offset = np.mean(offsets,axis=0)
            result.append(dict(kind='coordinated_trims',status='REVIEW',classes=[name,other],
                               repeats=len(units),offset_mm=offset.tolist(),
                               along_mm=float(offset@direction), nearest_intervals_mm=gaps))
    return result


def strip_layout(points, cls, strip, pitch):
    """Measure every instance in its own source frame. Preserve the two ends."""
    members = [cls,*cls['copies']]
    step = np.asarray(strip['step_mm'])
    direction = step/np.linalg.norm(step)
    across = np.array([-direction[1],direction[0]])
    records = []
    for index, cp in enumerate(members):
        local = points[cp['stations']]
        unit = strip['units']
        vector = (local[unit[-1]] - local[unit[0]]).mean(0)/(len(unit)-1)
        forward = vector / np.linalg.norm(vector)
        along = local @ forward
        # Use the actual axis of translation even when the principal axis
        # is tilted by the unequal shapes of the two ends.
        projections = [float(along[left].max()-along[right].min()) for left,right in zip(unit,unit[1:])]
        residual = max(np.linalg.norm(local[row]-local[unit[0]]-k*vector,axis=1).max()
                       for k,row in enumerate(unit))
        if residual > .15*pitch:
            return
        contacts = []
        for left,right in zip(unit,unit[1:]):
            shared = sorted(set(left)&set(right))
            a = np.asarray([i for i in left if i not in shared])
            b = np.asarray([i for i in right if i not in shared])
            if not len(a) or not len(b):
                return
            d, j = cKDTree(local[b]).query(local[a])
            closest = int(d.argmin())
            contacts.append(dict(shared=shared, closest_distinct=[int(a[closest]),int(b[j[closest]])],
                                 interval_mm=float(d[closest])))
        records.append(dict(instance=index, reflected=bool(cp.get('reflect',False)),
                            centre_mm=local.mean(0).tolist(),step_mm=vector.tolist(),
                            first_origin_mm=local[unit[0]].mean(0).tolist(),
                            last_origin_mm=local[unit[-1]].mean(0).tolist(),
                            projected_overlap_mm=projections, max_error_mm=float(residual),contacts=contacts))
    centres = np.array([m['centre_mm'] for m in records])
    result = dict(kind='strip_layout',status='REVIEW',piece_class=cls['id'],instances=records)
    if len(records)>=2 and all(abs(np.dot(m['step_mm'],across)) <= .1*pitch for m in records):
        order = np.argsort(centres @ across)
        gaps = np.diff(centres[order] @ across)
        if gaps.min() > pitch:
            result['instance_order'] = order.tolist()
            result['separation_mm'] = gaps.tolist()
            result['relative_starts_mm'] = np.diff(np.array([records[i]['first_origin_mm'] for i in order]) @ direction).tolist()
            result['alternating_reflection'] = all(records[i]['reflected'] != records[j]['reflected']
                                                   for i,j in zip(order,order[1:]))
    return result


def curved_order(centres):
    """Infer a simple turning sequence from local neighbours, without a circle fit."""
    if len(centres) < 5:
        return
    tree = cKDTree(centres)
    step = np.median(tree.query(centres,k=2)[0][:,1])
    if step <= 0:
        return
    links = tree.query_ball_point(centres, 1.3*step)
    ends = [k for k,row in enumerate(links) if len(row)==2]
    if len(ends)!=2 or any(len(row) not in (2,3) for row in links):
        return
    order = [min(ends,key=lambda i:tuple(centres[i]))]
    visited = set(order)
    while len(order)<len(centres):
        choices = set(links[order[-1]])-visited
        if len(choices)!=1:
            return
        order.extend(choices)
        visited.update(choices)
    v = np.diff(centres[order],axis=0)
    intervals = np.linalg.norm(v,axis=1)
    turns = np.degrees(np.diff(np.unwrap(np.arctan2(v[:,1],v[:,0]))))
    if intervals.min() < .75*step or abs(turns).max() > 45 or abs(turns.sum()) < 30:
        return
    if not (np.all(turns>0) or np.all(turns<0)):
        return
    return dict(instance_order=order, intervals_mm=intervals.tolist(), turns_deg=turns.tolist())


def ornament_gaps(points, classes, centres, order, pitch):
    """Associate complete repeated piece classes with distinct gaps. Never fill an empty gap."""
    path = centres[order]
    midpoints = (path[:-1]+path[1:])/2
    steps = np.linalg.norm(np.diff(path,axis=0),axis=1)
    tree = cKDTree(midpoints)
    groups = []
    for cls in classes:
        instances = [cls,*cls['copies']]
        if not 3 <= len(instances) <= len(steps) or len(cls['stations']) < 3:
            continue
        centres_cp = np.array([points[cp['stations']].mean(0) for cp in instances])
        error, indices = tree.query(centres_cp)
        if len(set(indices.tolist())) != len(instances) or np.any(error > .15*steps[indices]):
            continue
        slots = [None]*len(steps)
        for i,k in enumerate(indices):
            slots[k] = i
        group = dict(piece_class=cls['id'],instances_in_gaps=slots,
                     midpoint_distances_mm=error.tolist())
        frames = []
        for cp in instances:
            ids = np.asarray(cp['stations'])
            q = points[ids]
            if len(q)<6 or np.linalg.matrix_rank(q-q.mean(0))!=2:
                break
            hull = ConvexHull(q).vertices
            if len(hull)<5 or len(hull)==len(q):
                break
            edges = np.linalg.norm(q[hull]-q[np.roll(hull,1)],axis=1)
            if edges.min()<.8*pitch or edges.max()>1.25*pitch:
                break
            if frames and set(hull)!=set(frames[0]['local']):
                break
            frames.append(dict(local=hull.tolist(),outline=ids[hull].tolist(),
                               interior=sorted(set(ids.tolist())-set(ids[hull].tolist()))))
        else:
            group['frames'] = frames
        groups.append(group)
    return groups



def detached_orbits(points, classes, pitch):
    """Test concentric placement around an independently measured ring centre."""
    result = []
    for parent in classes:
        if parent['copies']:
            continue
        anchor = next((h for h in parent['construction_hypotheses']
                       if h['kind'] in ('concentric_motif','measured_rings')),None)
        if not anchor:
            continue
        o = np.array(anchor['instances'][0]['centre_mm'])
        for cls in classes:
            if len(cls['copies']) < 5 or len(cls['stations']) < 3:
                continue
            instances = [cls,*cls['copies']]
            vectors = np.array([points[cp['stations']].mean(0) for cp in instances])-o
            radii = np.linalg.norm(vectors,axis=1)
            order = np.argsort(radii)
            for ids in np.split(order,np.flatnonzero(np.diff(radii[order])>.5*pitch)+1):
                if len(ids)<6 or np.ptp(radii[ids])>.2*pitch:
                    continue
                angles = np.arctan2(vectors[:,1],vectors[:,0])
                indices = ids[np.argsort(angles[ids])]
                intervals = np.diff(np.r_[angles[indices],angles[indices[0]]+2*np.pi])
                if np.max(abs(intervals/intervals.mean()-1)) > .08:
                    continue
                result.append(dict(kind='detached_orbit',status='REVIEW',centre_class=parent['id'],
                                   orbit_class=cls['id'],instance_order=indices.tolist(),
                                   radius_mm=float(radii[ids].mean()),intervals_deg=np.degrees(intervals).tolist()))
    return result
