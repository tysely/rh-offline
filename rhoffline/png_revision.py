"""Apply a measured revision guide to the standard offline builder."""

import csv
from itertools import combinations, product
import json

import numpy as np
from scipy.spatial import cKDTree
from shapely import MultiPoint, Polygon, contains_xy

from . import geom, guided_courses as guided, plan, png_flower, png_revision_rules as r4
from .png_source import write_json


def guide_factory(src, reading, records, flower_guide, spec):
    """Resolve every guide station from the preserved master IDs."""
    index = {sid: i for i, sid in enumerate(records)}
    pixels = np.array([row['xy'] for row in records.values()])
    flower = png_flower.prepare(src, reading, records, flower_guide)
    centre = np.asarray(flower_guide['centre_px'])
    tree = cKDTree(pixels)
    primary = flower['primary'] | flower['inner']
    interiors = []
    for k in range(10):
        ring = np.r_[flower['spokes'][k-1][:-1], flower['rims'][k][:-1], flower['spokes'][k][::-1]]
        inside = set(np.flatnonzero(contains_xy(Polygon(np.vstack([pixels[ring], centre])), *pixels.T)))
        interiors.append(inside - primary)

    def orbit(template, owned):
        sectors, residuals = [], []
        for k in range(10):
            a = k * np.pi / 5
            R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            d, ids = tree.query((pixels[template]-centre) @ R + centre)
            if len(set(ids)) != len(template) or d.max() > .26 or not set(ids) <= owned[k]:
                raise ValueError(f'Sector {k+1} failed the source support check.')
            sectors.append(ids)
            residuals.append(float(d.max()))
        return np.array(sectors), residuals

    decoration, deco_error = orbit(sorted(interiors[0]), interiors)
    # This narrow petal between two main lobes was measured on the card.
    secondary_ids = [index[sid] for sid in spec['secondary_leaf_template']]
    secondary, leaf_error = orbit(secondary_ids, [flower['decoration']] * 10)
    resolved = primary | set(decoration.ravel()) | set(secondary.ravel())
    unresolved = flower['flower'] | set().union(*interiors)
    unresolved -= resolved
    paired = [*spec['rings'], *spec['spray_edges'], spec['sprig_stem'],
              *(segment for track in spec['tracks'] for segment in track),
              *spec.get('bud_groups', {}).get('courses', []),
              *(part for group in spec.get('terminal_groups', []) for part in
                [*group['stems'], *group['leaves']])]
    evidence = []
    for row in paired:
        missing = set(row['unresolved_expected'])
        a = [index[s] for s in row['positive'] if s not in missing]
        b = [index[s] for s in row['opposite']]
        if len(a) != len(b) or len(set(a)) != len(a) or len(set(b)) != len(b):
            raise ValueError('The counterparts lack unique ordered source support.')
        evidence.append(pixels[a]+pixels[b])
    half_turn_sum = np.median(np.vstack(evidence), axis=0)
    pair_residual = max(float(np.linalg.norm(xy-half_turn_sum,axis=1).max()) for xy in evidence)
    if pair_residual > .32:
        raise ValueError('The guide is outside its measured half-turn correspondence.')
    return {'index': index, 'pixels': pixels, 'flower': flower,
            'decoration': decoration, 'secondary': secondary, 'unresolved_flower': unresolved,
            'decoration_residuals_px': deco_error, 'secondary_residuals_px': leaf_error, 'spec': spec,
            'half_turn_sum_px': half_turn_sum.tolist(), 'max_counterpart_residual_px': pair_residual}


def add_claims(claims, indices, owner, note):
    for i in indices:
        i = int(i)
        if i in claims:
            raise ValueError(f'Revision guide assigned source station {i} twice.')
        claims[i] = (owner, note)


def automatic_overlay_trace(folder, src, auto, shape, guide, records):
    """Trace r1 visible groups back to source members, keeping inferred matches explicit."""
    result = {}
    for cls in auto['classes']:
        for k, mapping in enumerate([cls['stations']] + [c['stations'] for c in cls['copies']]):
            for part in cls['structures']:
                sid = part['id'].replace('.', '_') + (f'_c{k}' if k else '')
                result[sid] = [mapping[i] for i in part['stones']]
    fit = json.loads((folder/'fit.json').read_text(encoding='utf-8'))
    P = (src.points @ np.asarray(fit['matrix']).T) * fit['scale'] + fit['board_origin']
    Ppx = guide['pixels']
    ids = list(records)
    owners = {i: ('petal decoration', k+1) for k, row in enumerate(guide['decoration']) for i in row}
    owners.update({i: ('secondary leaf', k+1) for k, row in enumerate(guide['secondary']) for i in row})
    owners.update({i: ('unresolved flower-region mark', None) for i in guide['unresolved_flower']})
    owners.update({i: ('primary contour or centre', None) for i in guide['flower']['primary'] | guide['flower']['inner']})
    traced = []
    with (folder/'final_stones_by_part.csv').open(newline='', encoding='utf-8') as inp:
        for row in csv.DictReader(inp):
            xy = np.array([float(row['x_mm']), float(row['y_mm'])])
            member = next((i+1 for i, polygon in enumerate(shape) if contains_xy(polygon, *xy)), None)
            part = row['part']
            if member is None or part.startswith('FLOWER_'):
                continue
            # Standard exports append copy numbers and construction suffixes.
            lookup = part
            if lookup not in result:
                for suffix in ('_outline', '_fill', '_edge'):
                    lookup = lookup.replace(suffix, '')
            possible = result.get(lookup, [])
            matches = sorted(possible, key=lambda i: np.linalg.norm(P[i]-xy))
            traced.append({'sector': member, 'board_xy_mm': xy.tolist(), 'r1_emitted_part': part,
                           'source_group': [{'id': ids[i], 'card_xy_px': Ppx[i].tolist(),
                                             'classification': owners.get(i, ('neighbouring construction', None))[0],
                                             'fitted_distance_mm': float(np.linalg.norm(P[i]-xy))}
                                            for i in matches]})
    return traced


def flower_plan(builder, guide, out, master):
    big = builder.board[0] == 575
    flower = guide['flower']
    P = geom.apply(builder.A, builder.src.points)
    claims = {}
    add_claims(claims, flower['primary'] | flower['inner'], 'FLOWER', 'guided outer course or centre')
    add_claims(claims, guide['decoration'].ravel(), 'FLOWER', 'named sacrifice of a decorative station')
    add_claims(claims, guide['secondary'].ravel(), 'FLOWER', 'whole narrow secondary leaves sacrificed')
    add_claims(claims, guide['unresolved_flower'], 'FLOWER', 'unresolved local mark omitted from the guided flower')
    flower['flower'] = set(claims)
    chains = png_flower.seed(builder, flower)
    shapes = [Polygon(chain) for chain in chains]
    if big:
        r1 = automatic_overlay_trace(master/'big', builder.src, builder.reading, shapes, guide,
                                     guide['index'])
        write_json(out/'r1_petal_trace.json', r1)
    treatment = guide['decoration']
    # Select one consistent set from the sixteen verified source placements.
    # Every selected station must fit all ten rims and the fixed centre.
    occ = geom.Occupancy(builder.placed_xy, board=builder.board, floor=builder.floor)
    candidates = P[treatment]
    usable = occ.legal(candidates).all(0)
    for shape, row in zip(shapes, candidates, strict=True):
        usable &= contains_xy(shape, *row.T)
    chosen = ()
    available = np.flatnonzero(usable)
    limit = len(available) if big else min(3, len(available))
    for count in range(limit, 0, -1):
        fits = [slots for slots in combinations(available, count)
                if geom._self_ok(candidates[:, slots].reshape(-1, 2), builder.floor)]
        if fits:
            # Prefer source-supported decoration spanning the length of the petal.
            chosen = max(fits, key=lambda slots: np.ptp(np.linalg.norm(candidates[0, slots]-
                          P[flower['centre_index']], axis=1)))
            break
    for sector, row in enumerate(treatment):
        if chosen:
            guided.add_part(builder, f'FLOWER_DECOR_{sector+1:02}', P[row[list(chosen)]], 'ground', 'scatter',
                            f'Sector {sector+1} source petal decoration', 'FLOWER')
        for position in chosen:
            claims[int(row[position])] = ('FLOWER', f'petal {sector+1} source decoration retained')
    report = builder.report['FLOWER']
    report['notes'] = [n for n in report['notes'] if 'Ten main' not in n and 'Secondary' not in n]
    report['notes'] += ['Petal closure and shared tip and attachment checks are in flower_continuity.json.',
                        f'Retained {len(chosen)} of 16 corresponding decoration stations in every main petal.',
                        'Omitted each complete narrow secondary leaf to keep the main outlines clear.',
                        f'Omitted {len(guide["unresolved_flower"])} nearby source marks with unresolved role.']
    write_json(out/'flower_source_support.json', {
        'petals': [{'sector': k+1, 'decoration_ids': [list(guide['index'])[i] for i in row],
                    'max_decoration_residual_px': guide['decoration_residuals_px'][k],
                    'max_secondary_residual_px': guide['secondary_residuals_px'][k]}
                   for k, row in enumerate(treatment)],
        'selected_decoration_slots': [int(i) for i in chosen],
        'unresolved_ids': [list(guide['index'])[i] for i in sorted(guide['unresolved_flower'])]})
    return claims, chains


def ring_choices(P, ids, occ, count=6, radius=None):
    centre = P[ids[0]]
    angle_step = 2*np.pi/count
    phase = np.linspace(0, angle_step, 60, endpoint=False)
    angles = phase[:, None] + np.arange(count) * angle_step
    points = centre + (radius if radius is not None else occ.floor + .018) * np.stack(
        [np.cos(angles), np.sin(angles)], axis=-1)
    ok = occ.legal(points).all(1) & bool(occ.legal(centre[None])[0])
    return [np.vstack([centre, q]) for q in points[ok]]


def sweep_side(P, tracks, rings, kept, builder):
    """Fit uninterrupted tracks together with the closed ring units first."""
    bare = geom.Occupancy(builder.placed_xy, board=builder.board, floor=builder.floor)
    outer = guided.spaced_courses(P[tracks[0][0]], bare, retreat=1.5, max_gap=5.25)
    inner = guided.spaced_courses(P[tracks[3][0]], bare, retreat=1.4, max_gap=5.25)
    if not outer or not inner:
        raise ValueError('The recovered outside sweep tracks cannot stay continuous.')
    best = None
    # The two through tracks never cross. Search their tightest phase first.
    for a in outer[:18]:
        for b in inner[:25]:
            occ = geom.Occupancy(np.vstack([bare.base, a, b]), board=builder.board, floor=builder.floor)
            variants = [ring_choices(P, ids, occ) for ids in rings]
            if not all(variants):
                continue
            picked = [max(q, key=lambda v: float(occ.dist(v).min())) for q in variants]
            around = geom.Occupancy(np.vstack([occ.base, *picked]), board=builder.board, floor=builder.floor)
            tracks_out = {0:[a], 3:[b]}
            evidence = []
            for k in kept:
                if k in (0, 3):
                    continue
                runs = []
                for segment in tracks[k]:
                    span = guided.spaced_courses(P[segment], around, retreat=2.15, max_gap=5.25)
                    run = span[0] if span else guided.flexible_course(P[segment], around, retreat=2.15)
                    if run is None:
                        evidence.append({'track': k+1, 'source_stations': len(segment), 'status': 'whole section omitted'})
                    else:
                        around.add(run)
                        runs.append(run)
                tracks_out[k] = runs
            score = (len(evidence), -sum(len(q) for runs in tracks_out.values() for q in runs))
            if best is None or score < best[0]:
                best = (score, tracks_out, picked, evidence)
            if best[0][0] == 0:
                return best[1:]
    if best is None:
        raise ValueError('No ring phase clears both continuous sweep tracks.')
    return best[1:]


def big_sweep_side(P, tracks, rings, builder):
    """The big-board arc pitch has room to retain the measured source stations."""
    occ = geom.Occupancy(builder.placed_xy, board=builder.board, floor=builder.floor)
    placed = {k:[P[q] for q in segments] for k, segments in enumerate(tracks)}
    stations = np.vstack([row for segments in placed.values() for row in segments])
    if not guided.legal(occ, stations):
        raise ValueError('Big-board sweep stations cannot keep their source spacing.')
    occ.add(stations)
    radii = [float(np.median(np.linalg.norm(P[ids[1:]]-P[ids[0]],axis=1))) for ids in rings]
    for n in (8, 7, 6):
        circles = []
        for ids, nominal in zip(rings,radii,strict=True):
            chosen = None
            offsets = sorted(np.arange(-.58, .23, .02), key=abs)
            for shift in offsets:
                radius = nominal+shift
                if 2*radius*np.sin(np.pi/n) < occ.floor:
                    continue
                candidates = ring_choices(P, ids, occ, n, radius)
                if candidates:
                    chosen = max(candidates,key=lambda q:float(occ.dist(q).min()))
                    break
            if chosen is None:
                break
            circles.append(chosen)
        if len(circles) == len(rings):
            return placed, circles, []
    raise ValueError('Big-board inset rings cannot close at a consistent count near the measured radii.')


def guided_sweeps(builder, guide, claims, option):
    index, spec = guide['index'], guide['spec']
    P = geom.apply(builder.A, builder.src.points)
    summary = []
    big = builder.board[0] == 575
    retained = (0, 1, 2, 3) if big or option == 'four' else (0, 1, 3)
    for side, key in enumerate(('positive', 'opposite')):
        owner = f'SWEEP_{side+1}'
        tracks = [[[index[s] for s in segment[key]] for segment in track] for track in spec['tracks']]
        rings = [[index[s] for s in ring[key]] for ring in spec['rings']]
        alternatives = []
        moved = None
        if not big and 'r4' in spec:
            dual = r4.sweep_pair(P, tracks, rings, builder)
            if dual is None:
                raise ValueError('The small sweep has no common window for both ring treatments.')
            placed, pairs, moved = dual
            circles = [centre for centre, _ in pairs]
            alternatives = [np.vstack([q[0],hollow]) for q,hollow in pairs]
            changes = []
        else:
            placed, circles, changes = (big_sweep_side(P, tracks, rings, builder) if big
                                        else sweep_side(P, tracks, rings, retained, builder))
        for k, track in enumerate(tracks):
            for segment in track:
                add_claims(claims, segment, owner, 'whole track omitted' if k not in retained else 'source sweep course resampled')
        for k, (ring, cloud) in enumerate(zip(rings, circles, strict=True)):
            add_claims(claims, ring, owner, f'ring of 12 restoned as {len(cloud)-1} with original centre')
            guided.add_part(builder, f'{owner}_RING_{k+1}', cloud[1:], 'course', 'rings', 'Source inset ring', owner)
            guided.add_part(builder, f'{owner}_RING_{k+1}_DOT', cloud[:1], 'dot', 'single', 'Source inset ring centre', owner)
        for k, rows in placed.items():
            for j, row in enumerate(rows):
                guided.add_part(builder, f'{owner}_TRACK_{k+1}_{j+1}', row, 'course', 'chain', 'Measured source sweep track', owner)
        builder.report[owner] = {'kind': 'band', 'construction': 'rows', 'source_stones':
                                 sum(len(s) for track in tracks for s in track) + sum(map(len, rings)),
                                 'copies': 1, 'board_stones': 0,
                                 'notes': ['Tracks 1 and 4 continue past the five inset rings.',
                                           'The source has five interruptions in each middle track for the rings.',
                                           'Each inset ring keeps its centre and a closed outer course.']
                                          + (['The complete third track is omitted.'] if 2 not in retained else [])
                                          + [f'Track {row["track"]} has one omitted section.' for row in changes]}
        summary.append({'side': key, 'source_tracks': [[len(q) for q in track] for track in tracks],
                        'output_tracks': {str(k+1): [np.round(q,4).tolist() for q in rows] for k, rows in placed.items()},
                        'omitted_segments': changes, 'rings': [np.round(c,4).tolist() for c in circles],
                        'half_turn_sum_px': guide['half_turn_sum_px'],
                        'max_counterpart_residual_px': guide['max_counterpart_residual_px']})
        if alternatives:
            builder.placed_xy = np.vstack([builder.placed_xy,*[q[1:] for q in alternatives]])
            summary[-1]['hollow_rings']=[np.round(q,4).tolist() for q in alternatives]
            summary[-1]['through_track_adjustment_upper_bound_mm']=moved
            builder.report[owner]['notes'].append('Shifted the middle course toward the space between the two through courses, and reserved clearance for both ring treatments.')
    return summary


def sprig_loop(points, stem, source_stem, occ, *, big=False):
    """Find a closed pointed leaf with a shared emitted stem station."""
    if len(points) < 3:
        return []
    centre = points.mean(0)
    source_root = source_stem[np.linalg.norm(source_stem-centre, axis=1).argmin()]
    roots = np.argsort(np.linalg.norm(stem-source_root, axis=1))[:3]
    exact = points[occ.legal(points)]
    choices = []
    for root in stem[roots]:
        side = exact[np.linalg.norm(exact-root, axis=1) <= 9.5]
        for count in (3, 2):
            for ix in combinations(range(len(side)), count):
                local = np.vstack([root, side[list(ix)]])
                if not geom._self_ok(local, occ.floor):
                    continue
                vec = local - local.mean(0)
                seq = np.argsort(np.arctan2(vec[:,1],vec[:,0]))
                seq = np.roll(seq, -int(np.flatnonzero(seq == 0)[0]))
                loop = local[seq]
                step = np.linalg.norm(np.roll(loop, -1, axis=0)-loop, axis=1)
                area = Polygon(loop).area
                if step.max() <= 5.25 and area > 6:
                    choices.append((area, loop))
    outline = MultiPoint(points).convex_hull.buffer(1.05)
    if big:
        for root in stem[roots]:
            hull = MultiPoint(np.vstack([root,points])).convex_hull
            if hull.geom_type != 'Polygon':
                continue
            wall = np.array(hull.exterior.coords[:-1])
            j = np.linalg.norm(wall-root,axis=1).argmin()
            if np.linalg.norm(wall[j]-root)> .25:
                continue
            wall = np.roll(wall,-j,axis=0)
            wall[0] = root
            curve, span = geom.smooth_guide(wall, True, sigma=.16,step=.09)
            for n in range(4, int(span[-1]/occ.floor)+1):
                trial = geom.at(np.linspace(0,span[-1],n,endpoint=False),curve,span)
                trial[0] = root
                gap = np.linalg.norm(np.roll(trial,-1,axis=0)-trial,axis=1)
                if gap.min() >= occ.floor and gap.max() <= 5.4 and guided.legal(occ,trial[1:]):
                    choices.append((Polygon(trial).area, trial))
    for root in stem[roots]:
        axis = centre - root
        direction = axis / max(np.linalg.norm(axis), .01)
        want = float(np.max((points-root) @ direction))
        for angle in np.radians([0, -8, 8, -15, 15]):
            c, s = np.cos(angle), np.sin(angle)
            step = np.array([[c, -s], [s, c]]) @ direction
            normal = np.array([-step[1], step[0]])
            for length in np.unique(np.clip(want + np.array([-.65, -.25, 0., .35, .7]), 7.25, 9.6)):
                for offset in (0., -.40, .40):
                    mid = root + step * (length/2+offset)
                    for half_width in (2.055, 2.15, 2.25):
                        loop = np.array([root, mid + normal*half_width, root+step*length,
                                         mid-normal*half_width])
                        if not contains_xy(outline,*loop[1:].T).all() or not guided.legal(occ,loop[1:]):
                            continue
                        gap = np.linalg.norm(np.roll(loop,-1,axis=0)-loop,axis=1)
                        if gap.min() >= occ.floor and gap.max() <= 5.25:
                            drift = cKDTree(points).query(loop[1:])[0].mean()
                            choices.append((Polygon(loop).area - 2 * drift, loop))
    return [loop for _, loop in sorted(choices, key=lambda row: -row[0])[:36]]


def guided_sprays(builder, guide, claims):
    spec, index = guide['spec'], guide['index']
    P = geom.apply(builder.A, builder.src.points)
    notes = []
    stems, source_stems = [], []
    blade_evidence = []
    def occ():
        return geom.Occupancy(builder.placed_xy, board=builder.board, floor=builder.floor)

    for side, key in enumerate(('positive', 'opposite')):
        owner = f'SPRAY_{side+1}'
        owned = [index[s] for s in spec['spray_owners'][side]]
        add_claims(claims, owned, owner, 'source pointed spray rebuilt as a whole contour')
        a, b = [P[[index[s] for s in edge[key]]] for edge in spec['spray_edges']]
        outer = guided.flexible_course(a, occ(), max_gap=5.65)
        if outer is None:
            raise ValueError(f'{owner} cannot follow the full outside edge.')
        guided.add_part(builder, owner+'_OUT', outer, 'course', 'outline', 'Measured serrated outside edge', owner)
        inner = None
        for stop in range(len(b)-7, 26, -2):
            for start in range(6, 14, 2):
                fit = guided.flexible_course(b[start:stop], occ(), retreat=3.2, max_gap=5.45)
                if fit is not None and (inner is None or len(fit) > len(inner)):
                    inner = fit
        if inner is not None:
            guided.add_part(builder, owner+'_RETURN', inner, 'course', 'chain', 'Measured serrated return edge', owner)
        blade_evidence.append({'side': key, 'outer': np.round(outer, 4).tolist(),
                               'return': np.round(inner, 4).tolist() if inner is not None else [],
                               'source_missing_counterpart_stations': sorted(s for edge in spec['spray_edges']
                                                                              for s in edge['unresolved_expected'])})
        builder.report[owner] = {'kind': 'unit', 'construction': 'outline', 'source_stones': len(owned),
                                 'copies': 1, 'board_stones': 0,
                                 'notes': ['Outside edge restoned over the full supported reach.',
                                           'Return shortened where the source rails converge at both ends.',
                                           'Whole sparse inside decoration sacrificed so the tooth profile remains readable.']}
        sprig = f'SPRIG_{side+1}'
        stem_ids = [index[s] for s in spec['sprig_stem'][key]]
        owned = [index[s] for s in spec['sprig_owners'][side]]
        add_claims(claims, owned, sprig, 'sacrifice within outlined leaf group unless retained below')
        chain = guided.flexible_course(P[stem_ids], occ(), retreat=3.0, max_gap=5.45)
        if chain is None:
            raise ValueError(f'{sprig} cannot preserve the measured stem.')
        guided.add_part(builder, sprig+'_STEM', chain, 'course', 'chain', 'Measured diagonal leaf stem', sprig)
        for j in stem_ids:
            claims[j] = (sprig, 'whole stem resampled')
        stems.append(chain)
        samples, _ = geom.smooth_guide(P[stem_ids], False, sigma=0, step=.15)
        source_stems.append(samples)
        builder.report[sprig] = {'kind': 'unit', 'construction': 'outline', 'source_stones': len(owned),
                                 'copies': 1, 'board_stones': 0, 'notes': []}
    leaves = [[[index[s] for s in leaf] for leaf in side] for side in spec['sprig_leaf_sources']]
    big = builder.board[0] == 575
    for i, (left, right) in enumerate(zip(*leaves, strict=True)):
        local = [sprig_loop(P[p], stem, original, occ(), big=big) for p, stem, original in
                 zip((left,right), stems, source_stems)]
        # Both corresponding leaves receive the same simplification. Compare
        # discrete point support on both sides before claiming a matching loop.
        viable = None
        if all(local):
            turn = np.median(P[[index[s] for s in spec['sprig_stem']['positive']]] +
                             P[[index[s] for s in spec['sprig_stem']['opposite']]], axis=0)
            for a in local[0]:
                for b in local[1]:
                    if len(a) == len(b) and cKDTree(b).query(turn-a)[0].max() < 1.6:
                        viable = a, b
                        break
                if viable:
                    break
        entry = {'leaf': i+1, 'retained': viable is not None}
        for side, owned in enumerate((left,right)):
            name = f'SPRIG_{side+1}'
            if viable:
                loop = viable[side]
                guided.add_part(builder, f'{name}_LEAF_{i+1:02}', loop[1:], 'course', 'outline',
                                'Source leaf with shared stem root', name)
                for j in owned:
                    claims[j] = (name, 'source leaf retained as paired shared-root outline')
                entry[('positive','opposite')[side]] = np.round(loop,4).tolist()
            else:
                builder.report[name]['notes'].append(f'Omitted whole leaf {i+1} on both sprigs to avoid a loose tip.')
        notes.append(entry)
    return {'pointed_sprays': blade_evidence, 'attached_leaves': notes}


def big_buds(builder, guide, claims):
    """Keep the six paired split bud contours and the stems that pass through them."""
    spec, index = guide['spec']['bud_groups'], guide['index']
    P = geom.apply(builder.A, builder.src.points)
    evidence = []
    designs = []
    for side, key in enumerate(('positive','opposite')):
        owner = f'BUDS_{side+1}'
        indices = [index[s] for s in spec['owners'][side]]
        add_claims(claims, indices, owner, 'whole short bud fill or terminal fork omitted')
        courses = [[index[s] for s in row[key]] for row in spec['courses']]
        pieces = []
        for j, path in enumerate(courses[:9]):
            occ = geom.Occupancy(builder.placed_xy, board=builder.board, floor=builder.floor)
            retreat = (5.8, 9.0, 5.8)[j] if j < 3 else 4.6
            run = guided.flexible_course(P[path],occ,retreat=retreat,max_gap=5.4)
            if run is None:
                raise ValueError(f'{owner} course {j+1} could not retain its open shape.')
            spec_name = 'stem' if j<3 else 'measured half of a split bud'
            guided.add_part(builder,f'{owner}_COURSE_{j+1:02}',run,'course','chain',spec_name,owner)
            for i in path:
                claims[i] = (owner, f'{spec_name} resampled over complete supported span')
            pieces.append({'emitted': np.round(run,4).tolist(),
                           'endpoint_shifts_mm': np.round(np.linalg.norm(run[[0,-1]]-P[path][[0,-1]],axis=1),4).tolist()})
        builder.report[owner] = {'kind':'unit','construction':'outline','source_stones':len(indices),
                                 'copies':1,'board_stones':0,
                                 'notes':['Kept each of the three stems and both open halves of each bud. The stem still runs between the two halves.',
                                          'Named sacrifice of the tiny fork tips in each bud treatment.']}
        evidence.append({'side':key,'emitted_courses':pieces,'interior_rows':[]})
        designs.append((owner, courses))
    # Restore corresponding short rows in pairs. A half-bud with only one
    # surviving flank reads as an uneven centre, so reserve space for both.
    for j in (9, 11, 13):
        selected = []
        for side, (owner, courses) in enumerate(designs):
            occ = geom.Occupancy(builder.placed_xy,board=builder.board,floor=builder.floor)
            stem = P[courses[{9:1,11:2,13:0}[j]]]
            for path in courses[j:j+2]:
                row = P[path]
                centre = row.mean(0)
                anchor = stem[np.linalg.norm(stem-centre,axis=1).argmin()]
                normal = (centre-anchor) / max(np.linalg.norm(centre-anchor), .01)
                built = None
                for shift in (0.,.25,.5,.75,.95):
                    candidates = guided.spaced_courses(row + shift*normal,occ,retreat=2.05,max_gap=5.25)
                    built = next((q for q in candidates if len(q)==3),None)
                    if built is not None:
                        break
                if built is None:
                    break
                occ.add(built)
                selected.append((side,owner,path,built))
        if len(selected) != 4:
            for owner,_ in designs:
                builder.report[owner]['notes'].append(f'Omitted both short decoration rows in bud {(j-7)//2}.')
            continue
        for side, owner, path, row in selected:
            label = f'{owner}_DECOR_{len(evidence[side]["interior_rows"])+1}'
            guided.add_part(builder,label,row,'course','chain','Measured short interior bud row',owner)
            evidence[side]['interior_rows'].append(np.round(row,4).tolist())
            for i in path:
                claims[i] = (owner,'paired three-station bud decoration row retained')
    return evidence


def curled_terminal_plan(parts, points, index, turn, builder):
    """Reserve the measured lobes together, then fit the adjoining stems."""
    half_turn = geom.affine(np.column_stack([-np.eye(2), turn]))
    base = np.vstack([builder.placed_xy, turn-builder.placed_xy])
    occupancy = geom.Occupancy(base, transforms=[np.eye(3), half_turn],
                               board=builder.board, floor=builder.floor)
    traced = [(points[[index[s] for s in row['positive']]] +
               turn-points[[index[s] for s in row['opposite']]])/2
              for row in [*parts['stems'], *parts['leaves']]]
    choices = []
    for core in traced[3:]:
        hull = MultiPoint(core).convex_hull
        outline = np.array(hull.exterior.coords[:-1])
        full = geom.closed_course(outline, occupancy, pitch=4.2, sigma=.18, pmax=5.35)
        # Keep the visible tip and breadth in a reduced outline. These candidates
        # use recovered points from both copies, within the measured lobe boundary.
        compact = []
        for count in (3, 4):
            for slots in combinations(core[occupancy.legal(core)], count):
                polygon = MultiPoint(slots).convex_hull
                if polygon.geom_type != 'Polygon' or polygon.area < .30*hull.area:
                    continue
                loop = np.array(polygon.exterior.coords[:-1])
                if len(loop) != count or not geom._self_ok(loop, builder.floor):
                    continue
                gaps = np.linalg.norm(loop-np.roll(loop,1,axis=0),axis=1)
                if gaps.max() <= 6.15:
                    compact.append((polygon.area-.7*float(np.linalg.norm(loop.mean(0)-core.mean(0))),
                                    loop))
        # Resample inside the measured silhouette when the discrete source
        # stations cannot form a compact SS10 contour at their original phase.
        boundary = hull.buffer(.55)
        x0,y0,x1,y1 = boundary.bounds
        lattice = np.array(np.meshgrid(np.arange(x0,x1,.52),np.arange(y0,y1,.52))).reshape(2,-1).T
        sites = lattice[contains_xy(boundary,*lattice.T)&occupancy.legal(lattice)]
        if len(sites):
            pairs = cKDTree(sites).query_pairs(6.7,output_type='ndarray')
            for i,j in pairs:
                width = np.linalg.norm(sites[i]-sites[j])
                if width < builder.floor:
                    continue
                di = np.linalg.norm(sites-sites[i],axis=1)
                dj = np.linalg.norm(sites-sites[j],axis=1)
                acceptable = (di>=builder.floor)&(dj>=builder.floor)&(di<=6.7)&(dj<=6.7)
                for k in np.flatnonzero(acceptable & (np.arange(len(sites))>j)):
                    triangle = sites[[i,j,k]]
                    area = .5*abs(np.linalg.det(triangle[1:]-triangle[0]))
                    if area >= .31*hull.area:
                        compact.append((area - 2*float(np.linalg.norm(triangle.mean(0)-core.mean(0))),triangle))
        ranked = []
        for _,shape in sorted(compact,key=lambda row:row[0],reverse=True):
            if all(np.linalg.norm(shape.mean(0)-other.mean(0))>.65 for other in ranked):
                ranked.append(shape)
            if len(ranked)==4:
                break
        choices.append(([full] if full is not None else [])+ranked)
    diagnostics = {'candidate_counts':list(map(len,choices)), 'clear_lobe_sets':0,
                   'feasible_stems':0,'nearest_terminal_gap_mm':None}
    best = None
    for lobes in product(*choices):
        added = np.vstack(lobes)
        if not geom._self_ok(added,builder.floor):
            continue
        diagnostics['clear_lobe_sets'] += 1
        stems = {}
        for order in ((0,1,2),(1,2,0),(2,0,1)):
            here = geom.Occupancy(np.vstack([base,added,turn-added]),
                                  transforms=[np.eye(3),half_turn],board=builder.board,floor=builder.floor)
            stems = {}
            for k in order:
                run = guided.flexible_course(traced[k],here,retreat=8.8,max_gap=5.45)
                if run is None:
                    break
                stems[k] = run
                here.add(run)
            if len(stems)==3:
                break
        if len(stems)!=3:
            continue
        diagnostics['feasible_stems'] += 1
        terminal_gaps = [cKDTree(np.vstack(lobes[:3])).query(stems[0][0])[0],
                         cKDTree(lobes[3]).query(stems[1][-1])[0]]
        old_gap = diagnostics['nearest_terminal_gap_mm']
        if old_gap is None or max(terminal_gaps)<old_gap:
            diagnostics['nearest_terminal_gap_mm'] = float(max(terminal_gaps))
        if max(terminal_gaps) > 6.6:
            continue
        score = sum(len(loop)>=5 for loop in lobes), -max(terminal_gaps)
        if best is None or score > best[0]:
            best = score, [*(stems[i] for i in range(3)),*lobes], terminal_gaps
    return best, diagnostics


def restore_terminal_centres(builder, spec, index, points, groups, claims):
    """Restore paired source-supported fill inside the larger repaired lobes."""
    owner = 'CURLED_TERMINAL'
    occupancy = geom.Occupancy(builder.placed_xy, board=builder.board, floor=builder.floor)
    for row in groups:
        if not row.get('closed') or not row.get('joint_terminal_plan') or len(row['copies'][0]) < 7:
            continue
        part = spec['leaves'][int(row['part'].rsplit('_',1)[1])-1]
        stations = []
        restored = []
        for key,outline in zip(('positive','opposite'),row['copies'],strict=True):
            ids = [index[label] for label in part[key]]
            boundary = Polygon(outline)
            a,b,c,d = boundary.bounds
            lattice = np.array(np.meshgrid(np.arange(a,c,.07),np.arange(b,d,.07))).reshape(2,-1).T
            source_distance, nearest = cKDTree(points[ids]).query(lattice)
            mask = contains_xy(boundary,*lattice.T)&(source_distance<=1.35)&occupancy.legal(lattice)
            if not mask.any():
                break
            sites = lattice[mask]
            choice = (occupancy.dist(sites)-.20*source_distance[mask]).argmax()
            stations.append(sites[choice])
            restored.append(ids[int(nearest[mask][choice])])
        if len(stations)!=2:
            continue
        for side,(position,source_id) in enumerate(zip(stations,restored,strict=True),1):
            guided.add_part(builder,f'{row["part"]}_CENTRE_{side}',[position],'dot','single',
                            'Source fill within repaired terminal outline',owner)
            claims[source_id] = (owner,'retained interior source station in the repaired terminal')
        occupancy.add(stations)
        row['restored_interior'] = np.round(stations,4).tolist()


def big_terminal_groups(builder, guide, claims):
    """Restone each measured outline as a unit, with clearance in both copies."""
    points = geom.apply(builder.A, builder.src.points)
    index = guide['index']
    groups = []
    for spec in guide['spec'].get('terminal_groups', []):
        name = spec['name'].upper()
        owners = [[index[key] for key in ids] for ids in spec['owners']]
        for ids in owners:
            add_claims(claims, ids, name, 'named whole-detail sacrifice when there is no legal contour')
        for keys in spec['unresolved_ids']:
            for key in keys:
                claims[index[key]] = (name, 'unresolved source singleton near a stem or terminal')
        paired_parts = [*spec['stems'], *spec['leaves']]
        sums = [points[[index[s] for s in part['positive']]] +
                points[[index[s] for s in part['opposite']]] for part in paired_parts]
        turn = np.median(np.vstack(sums), axis=0)
        half_turn = geom.affine(np.column_stack([-np.eye(2), turn]))
        receipts, notes = [], []
        joint = None
        diagonal_plan = None
        if spec['name']=='curled_terminal':
            joint, diagnostics = curled_terminal_plan(spec,points,index,turn,builder)
            groups.append({'part':'CURLED_TERMINAL', 'disposition':'joint search',
                           'joint_diagnostics':diagnostics})
        if spec['name']=='diagonal_sprig' and guide['spec'].get('r4'):
            pair = []
            for part in (spec['stems'][0],spec['leaves'][0]):
                a,b = [points[[index[s] for s in part[side]]] for side in ('positive','opposite')]
                pair.append((a+turn-b)/2)
            reserved = np.vstack([builder.placed_xy,turn-builder.placed_xy])
            occ = geom.Occupancy(reserved,transforms=[np.eye(3),half_turn],
                                  board=builder.board,floor=builder.floor)
            diagonal_plan = r4.diagonal_tip_and_stem(*pair,occ)
            if diagonal_plan:
                notes.append('Reserved the pointed stem tip before routing its approach.')
        if joint:
            notes.append('Trefoil lobes and curl cap placed together before the adjoining stems were restoned.')
        trial_index = 0
        for kind, components in [('STEM', spec['stems']), ('LEAF', spec['leaves'])]:
            for number, part in enumerate(components, 1):
                ids = [[index[s] for s in part[side]] for side in ('positive', 'opposite')]
                traced = (points[ids[0]] + turn - points[ids[1]]) / 2
                reserved = np.vstack([builder.placed_xy, turn - builder.placed_xy])
                occ = geom.Occupancy(reserved, transforms=[np.eye(3), half_turn],
                                     board=builder.board, floor=builder.floor)
                filled = (spec['name']=='diagonal_sprig' and kind=='LEAF' and
                          number in guide['spec'].get('r4',{}).get('filled_diagonal_leaves',[]))
                restored_fill = False
                if joint:
                    run = joint[1][trial_index]
                    trial_index += 1
                elif diagonal_plan and number==1:
                    run = diagonal_plan[kind=='LEAF']
                elif kind == 'STEM':
                    run = guided.flexible_course(traced, occ, retreat=4.6)
                else:
                    hull = MultiPoint(traced).convex_hull
                    outline = np.array(hull.exterior.coords[:-1])
                    if filled:
                        shaft = points[[index[s] for s in spec['stems'][0]['positive']]]
                        root = shaft[np.linalg.norm(shaft-traced.mean(0),axis=1).argmin()]
                        run = r4.compact_shape(traced,occ,traced.mean(0)-root,range(8,3,-1))
                        restored_fill = run is not None
                        if not restored_fill:
                            notes.append(f'Filled leaf {number} retains a hollow outline where the stem limits fill.')
                    else:
                        run = None
                    if run is None:
                        run = geom.closed_course(outline, occ, pitch=4.2, sigma=.18, pmax=5.35)
                    if run is None:
                        # A bounded inward offset can restore the whole pointed
                        # unit where its source edge sits beside the thicker stem.
                        centre = np.asarray(hull.centroid.coords[0])
                        radius = float(np.linalg.norm(outline-centre, axis=1).max())
                        for inset in (.35, .70, 1.05):
                            candidate = centre + (outline-centre) * (1-inset/radius)
                            run = geom.closed_course(candidate, occ, pitch=4.2, sigma=.18, pmax=5.35)
                            if run is not None:
                                break
                prefix = f'{name}_{kind}_{number:02}'
                if run is None or not guided.legal(
                        geom.Occupancy(builder.placed_xy, board=builder.board, floor=builder.floor),
                        np.vstack([run, turn-run])):
                    notes.append(f'{kind.title()} {number} omitted as a whole in both copies.')
                    receipts.append({'part':prefix, 'disposition':'whole detail omitted'})
                    continue
                construction = 'stamp' if restored_fill else ('outline' if kind == 'LEAF' else 'chain')
                for side, stations in enumerate((run, turn-run)):
                    guided.add_part(builder, f'{prefix}_{side + 1}', stations, 'unit' if restored_fill else 'course', construction,
                                    'Measured paired terminal leaf or stem', name)
                    for i in ids[side]:
                        claims[i] = (name, f'source {kind.lower()} resampled as a whole')
                receipts.append({'part':prefix, 'disposition':'placed', 'closed':kind=='LEAF' and not restored_fill,
                                 'source_filled':filled, 'filled_teardrop':restored_fill,
                                 'joint_terminal_plan':bool(joint),
                                 'terminal_gaps_mm':list(map(float,joint[2])) if joint else [],
                                 'copies':[np.round(run,4).tolist(),np.round(turn-run,4).tolist()]})
        if joint:
            restore_terminal_centres(builder,spec,index,points,receipts,claims)
            if guide['spec'].get('r4'):
                receipts.append(r4.trefoil_trial(builder,guide,claims))
        builder.report[name] = {'kind':'unit', 'construction':'outline',
                                'source_stones':sum(map(len,owners)), 'copies':1, 'board_stones':0,
                                'notes':['Dense leaf interiors give way to individual outlines.'] + notes}
        groups.extend(receipts)
    return groups


def seed(builder, guide, out, master, sweep_option):
    claims, petals = flower_plan(builder, guide, out, master)
    revision=guide['spec'].get('r4')
    small=builder.board[0]==375
    if revision and small:
        r4.seed_field(builder,guide,claims)
    sweeps = guided_sweeps(builder, guide, claims, sweep_option)
    if revision and small:
        write_json(out/'free_ring_options.json',r4.free_rings(builder,guide,claims))
    sprays = guided_sprays(builder, guide, claims)
    write_json(out/'sweep_tracks.json', sweeps)
    write_json(out/'spray_construction.json', sprays)
    if builder.board[0] == 575 and 'bud_groups' in guide['spec']:
        write_json(out/'bud_construction.json',big_buds(builder, guide, claims))
    if builder.board[0] == 575 and guide['spec'].get('terminal_groups'):
        write_json(out/'terminal_construction.json',big_terminal_groups(builder, guide, claims))
    if revision:
        if small:
            write_json(out/'star_construction.json',r4.star_bursts(builder,guide,claims))
            write_json(out/'bud_construction.json',r4.small_buds(builder,guide,claims))
            write_json(out/'small_diagonal_construction.json',r4.small_diagonal_sprig(builder,guide,claims))
            write_json(out/'small_curled_construction.json',r4.berry_units(builder,guide,claims,revision['small_curled']))
        write_json(out/'berry_construction.json',r4.berry_units(builder,guide,claims))
    fit = plan.fit(builder.src.points, 'small')
    small = geom.apply(np.asarray(fit['matrix']), builder.src.points)
    rank = np.rint((small[:,1]-17.922)/7.716).astype(int)
    x_anchor = 21.45 + (rank % 2)*7.76
    x_error = np.abs((small[:,0]-x_anchor+7.72) % 15.44-7.72)
    y_error = np.abs(small[:,1]-17.922-rank*7.716)
    singleton = np.array([sid.startswith('P27.') for sid, *_ in builder.reading['ownership']])
    field = set(np.flatnonzero(singleton & (rank >= 0)&(x_error < .18)&(y_error < .16))) - claims.keys()
    if revision and builder.board[0]==375:
        r4.add_claim(claims,field,'FIELD','named field omissions inherited from the r3 fidelity comparison')
        builder.report['FIELD']['source_stones'] += len(field)
        builder.report['FIELD']['notes'].append(
            f'{len(field)} source field stations retain the named omissions from the r3 comparison.')
        field=set()
    add_claims(claims, field, 'FIELD', 'scattered field stone retained when its own position clears')
    guided.take_source(builder, claims)
    return petals, claims, field


def build(builder, guide, out, master, sweep_option):
    petals, claims, field = seed(builder, guide, out, master, sweep_option)
    builder.run()
    xy = geom.apply(builder.A, builder.src.points)
    for owner, indices in [('FIELD', field), ('RESIDUAL', {i for i, row in claims.items() if row[0] == 'RESIDUAL'})]:
        if not indices:
            continue
        placed = 0
        for i in sorted(indices):
            occ = geom.Occupancy(builder.placed_xy, board=builder.board, floor=builder.floor)
            if owner == 'FIELD' and occ.legal(xy[i:i+1])[0]:
                guided.add_part(builder, f'FIELD_{i:04}', xy[i:i+1], 'ground', 'scatter', 'Measured staggered ground', owner)
                placed += 1
            else:
                claims[i] = (owner, 'named field sacrifice beside rebuilt construction' if owner == 'FIELD'
                             else 'unresolved source mark from partly reassigned automatic group')
        builder.report[owner] = {'kind': 'ground', 'construction': 'scatter', 'source_stones': len(indices),
                                 'copies': 1, 'board_stones': placed,
                                 'notes': [f'{len(indices)-placed} source stations omitted beside guided construction.']}
    if builder.board[0]==375 and guide['spec'].get('r4',{}).get('small_ring_style')=='hollow':
        r4.use_hollow_rings(builder,guide,claims,out)
    result = builder.result()
    result['source_dispositions'] = {i: label for i, (_, label) in claims.items()}
    result['written_by'] = 'rhoffline/png_revision.py and rhoffline/build.py'
    return result, petals


def verify_petals(folder, petals, tips, *, big):
    with (folder/'final_stones_by_part.csv').open(newline='', encoding='utf-8') as inp:
        points = np.array([[float(r['x_mm']), float(r['y_mm'])] for r in csv.DictReader(inp)
                           if r['part'] in ('FLOWER_OUTLINE','FLOWER_OUTER_RING')])
    rows = []
    for k, chain in enumerate(petals):
        max_gap = 5.35 if big else 5.90
        receipt = guided.closed_chain_receipt(chain, points, max_gap=max_gap)
        previous = petals[k-1]
        a = set(map(tuple, np.round(chain, 4)))
        b = set(map(tuple, np.round(previous,4)))
        shared = a & b
        tip_present = tuple(np.round(tips[k],4)) in a
        receipt.update(sector=k+1, maximum_checked_gap_mm=max_gap,
                       shared_attachment_stations=len(shared), tip_present=bool(tip_present))
        receipt['retained'] &= len(shared) > 2 and tip_present
        rows.append(receipt)
    write_json(folder/'flower_continuity.json', rows)


def verify_guided_courses(folder, key):
    with (folder/'final_stones_by_part.csv').open(newline='', encoding='utf-8') as inp:
        rows = list(csv.DictReader(inp))
    emitted = np.array([[float(r['x_mm']), float(r['y_mm'])] for r in rows])
    parts = np.array([r['part'] for r in rows])
    result = {}
    sweeps = json.loads((folder/'sweep_tracks.json').read_text(encoding='utf-8'))
    sprays = json.loads((folder/'spray_construction.json').read_text(encoding='utf-8'))
    tree = cKDTree(emitted)
    for row in sweeps:
        tracks = []
        for track_id, chunks in row['output_tracks'].items():
            for k, xy in enumerate(chunks):
                d, ids = tree.query(xy)
                step = np.linalg.norm(np.diff(emitted[ids], axis=0), axis=1)
                tracks.append({'track': int(track_id), 'output_section': k+1, 'count': len(ids),
                               'emitted': bool(d.max()<1e-7 and len(set(ids)) == len(ids)),
                               'max_gap_mm': float(step.max()) if len(step) else None})
        result[row['side']] = {'track_sections': tracks,
                               'ring_seams': [guided.closed_chain_receipt(q[1:], emitted, max_gap=5.25 if key=='big' else 4.25)
                                              for q in row['rings']]}
    result['pointed_spray_runs'] = []
    for side in sprays['pointed_sprays']:
        entry = {'side': side['side']}
        for label in ('outer', 'return'):
            d, ids = tree.query(np.array(side[label]).reshape(-1, 2))
            steps = np.linalg.norm(np.diff(emitted[ids], axis=0), axis=1)
            entry[label] = {'count': len(ids), 'exact_emitted_membership': bool(len(ids) and
                            d.max() < 1e-7 and len(set(ids)) == len(ids)),
                            'max_gap_mm': float(steps.max()) if len(steps) else None}
        result['pointed_spray_runs'].append(entry)
    result['leaf_loops'] = []
    stems = [cKDTree(emitted[parts == f'SPRIG_{k}_STEM']) for k in (1, 2)]
    for row in sprays['attached_leaves']:
        if not row['retained']:
            continue
        entry = {'leaf': row['leaf']}
        for side, stem in zip(('positive', 'opposite'), stems, strict=True):
            receipt = guided.closed_chain_receipt(row[side], emitted, max_gap=5.4 if key=='big' else 5.25)
            attached = bool(stem.query(row[side][0])[0] < 1e-7)
            receipt['shared_emitted_stem_root'] = attached
            receipt['retained'] &= attached
            entry[side] = receipt
        result['leaf_loops'].append(entry)
    terminals = folder/'terminal_construction.json'
    if terminals.exists():
        designs = json.loads(terminals.read_text(encoding='utf-8'))
        result['terminal_leaves'] = [
            {'part': row['part'],
             'copies': [guided.closed_chain_receipt(copy, emitted,
                        max_gap=6.7 if row.get('joint_terminal_plan') and len(copy)<=4 else 5.4)
                        for copy in row['copies']]}
            for row in designs if row.get('closed')]
    write_json(folder/f'{key}_course_continuity.json', result)
