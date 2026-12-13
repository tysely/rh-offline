"""One reading per design: pieces, piece classes (proved copies), courses and structures, with exact ownership."""
import time

import numpy as np

from . import accents, assemblies, bands, boundaries, cells, concentric, evidence, fans, fields, interleaved
from . import layout, neighbourhoods, nested, pointed, stars, strips
from . import courses as C
from . import pieces as PC
from . import repeats as RP
from . import structure as ST

LETTER = {'unit': 'U', 'region': 'R', 'band': 'B', 'line': 'L', 'dot': 'D'}


def read(src, log=print, time_limit=60.0):
    t0 = time.time()
    keep, alias = merge_coincident(src.points, src.hole)
    if alias:
        log(f'  {len(alias)} near-coincident source records merged into their survivor (owned with it)')
    P = src.points[keep]
    pitch = src.pitch
    labels = PC.pieces(P, pitch)
    npieces = int(labels.max()) + 1
    log(f'  pieces: {npieces}')
    classes = RP.piece_classes(P, labels, pitch)
    ncopies = sum(len(c['copies']) for c in classes)
    log(f'  piece classes: {len(classes)} ({ncopies} proved copies)')
    out_classes = []
    for ci, cls in enumerate(classes):
        stations = np.flatnonzero(labels == cls['master'])
        Q = P[stations]
        log(f'  class P{ci}: {len(Q)} stones x {1 + len(cls["copies"])}')
        crs = C.trace(Q, pitch, time_limit=time_limit, log=log) if len(Q) > ST.SMALL_PIECE else \
            C.trace(Q, pitch, time_limit=10, log=lambda *_: None)
        sym = RP.self_symmetry(Q, pitch) if len(Q) >= 8 else {'centre': Q.mean(0).tolist(), 'fold': 1,
                                                              'mirrors': []}
        structs = ST.read_piece(Q, crs, pitch, log=log)
        grid = cells.rectangular_lattice(Q, structs, pitch)
        if grid:
            log(f"    REVIEW complete rectangular lattice {grid['shape']}")
            hypotheses = [grid]
        else:
            hypotheses = _piece_hypotheses(Q, crs, sym, pitch, log)
        counters = {}
        for s in structs:
            k = LETTER[s['kind']]
            counters[k] = counters.get(k, 0) + 1
            s['id'] = f'P{ci}.{k}{counters[k]}'
        nrep = structure_repeats(Q, structs, pitch)
        if nrep:
            log(f'    {nrep} structures are proved repeats of a master structure (built once, stamped)')
        copies = []
        for cp in cls['copies']:
            cst = np.flatnonzero(labels == cp['piece'])
            copies.append({'piece': int(cp['piece']), 'matrix': cp['matrix'], 'reflect': cp['reflect'],
                           'residual': cp['residual'],
                           'stations': keep[cst[np.asarray(cp['mapping'], int)]].tolist()})
        if len(Q) >= 8:
            instances = (src.points[ids] for ids in [keep[stations], *(cp['stations'] for cp in copies)])
            motif = concentric.interpret(instances, pitch)
            if motif:
                hypotheses.append(motif)
                counts = [len(r['stations']) for r in motif['instances'][0]['rings']]
                arc_note = ' on a circular arc' if 'arc' in motif else ''
                log(f'    REVIEW concentric rings {counts} in {1 + len(copies)} instances{arc_note}')
        out_classes.append({'id': f'P{ci}', 'master': int(cls['master']), 'stations': keep[stations].tolist(),
                            'copies': copies, 'symmetry': sym, 'courses': crs, 'structures': structs,
                            'construction_hypotheses': hypotheses})
        strip = next((h for h in hypotheses if h['kind']=='translated_strip'), None)
        if strip and layout.strip_layout(src.points, out_classes[-1], strip, pitch) is None:
            hypotheses.remove(strip)
            log('    Strip interpretation withheld after checking every mapped copy')
        array = layout.piece_array(src.points, out_classes[-1], pitch)
        if array:
            log(f"    REVIEW {len(array['instance_order'])} detached translated units of {len(Q)} stones")
            hypotheses.append(array)
    reading = {
        'design': src.name, 'source': src.path, 'source_sha256': src.sha256, 'checks': src.checks,
        'pitch': pitch, 'hole': src.hole, 'classes': out_classes,
        'merged': {str(k): int(v) for k, v in alias.items()},
    }
    reading['ownership'] = ownership(reading, len(src.points))
    _interpret_layout(src, reading, log)
    log(f'  reading done in {time.time() - t0:.1f} s')
    return reading


def _piece_hypotheses(Q, crs, sym, pitch, log):
    """Piece-local evidence stays separate from the builder's partition."""
    hypotheses = cells.chains(Q, pitch)
    for chain in hypotheses:
        log(f"    REVIEW shared-corner chain of {len(chain['cells'])} cells, "
            f"local junctions {chain['shared_stations']}")
    nested = pointed.pointed_motifs(Q, crs, pitch)
    if nested:
        hypotheses.extend(nested)
        log(f"    REVIEW {len(nested)} pointed motifs with nested outlines and ring cores")
    strip = strips.strip_repeat(Q, pitch)
    if strip:
        hypotheses.append(strip)
        log(f"    REVIEW {len(strip['units'])} translated units of "
            f"{len(strip['units'][0])} stations, maximum error {strip['max_error_mm']:.3f} mm")
    else:
        protected = {i for motif in nested for i in motif['stations']}
        protected.update(i for chain in hypotheses if chain['kind'] == 'shared_corner_chain'
                         for cell in chain['cells'] for i in cell['stones'])
        for group in stars.repeated_stars(Q,pitch):
            ids = [i for cp in group['instances'] for i in cp['stations']+cp.get('hub_stations',[])]
            if protected.intersection(ids) or len(ids) != len(set(ids)):
                continue
            protected.update(ids)
            hypotheses.append(group)
            first = group['instances'][0]
            log(f"    REVIEW {len(group['instances'])} stars with {len(first['tips'])} tips, "
                f"{len(first['stations'])} body and {len(first.get('hub_stations',[]))} hub stations each")
        for group in neighbourhoods.neighbourhoods(Q, crs, pitch, protected):
            hypotheses.append(group)
            log(f"    REVIEW {len(group['instances'])} repeated neighbourhoods of "
                f"{len(group['instances'][0]['stations'])} stones")
    if sym['mirrors']:
        hypotheses.extend(RP.strict_course_mirrors(Q, sym, crs))
    else:
        mirror = RP.approximate_mirror(Q, pitch)
        if mirror:
            hypotheses.append(mirror)
            log(f"    REVIEW approximate mirror with {len(mirror['pairs'])} pairs, "
                f"maximum error {mirror['max_error_mm']:.3f} mm")
        else:
            for partial in RP.partial_mirrors(Q, pitch):
                hypotheses.append(partial)
                log(f"    REVIEW partial mirror with {len(partial['pairs'])} pairs and "
                    f"{len(partial['unmatched'])} exceptions")
    for mirror in hypotheses:
        if mirror['kind'] in ('approximate_mirror', 'partial_mirror'):
            mirror['course_pairs'] = RP.mirrored_courses(crs, mirror)
            if mirror['course_pairs']:
                log(f"    REVIEW {len(mirror['course_pairs'])} matched course pairs in source order")
    return hypotheses


def _interpret_layout(src, reading, log):
    """Project local groups before searching the remaining source stations."""
    out_classes = reading['classes']
    pitch = reading['pitch']
    reading['assemblies'] = assemblies.framed_repeats(src.points, out_classes, pitch)
    for group in reading['assemblies']:
        log(f"  REVIEW {len(group['instances'])} repeated outlines enclosing {group['interior_class']}")
    reserved = set().union(*evidence.layers(reading, include_reflections=False, include_arrays=False).values())
    for fan in fans.fans(src.points, out_classes, pitch, reserved):
        reading['assemblies'].append(fan)
        log(f"  REVIEW fan of {len(fan['rows'])} primary rows with {sum(map(bool, fan['between']))} sparse rows")
        for group in fan.get('terminal_groups', []):
            log(f"    REVIEW {len(group)} closed fan ends of {len(group[0]['stations'])} stations including join")
        if fan.get('unconfirmed_terminal_rows'):
            log(f"    REVIEW unconfirmed fan ends on rows {fan['unconfirmed_terminal_rows']}")
    free = set(evidence.coverage(reading, include_reflections=False, include_arrays=False)['unclassified'])
    active = set(range(len(src.points))) - set(map(int, reading['merged']))
    for band in bands.paired_bands(src.points, out_classes, free, pitch):
        reading['assemblies'].append(band)
        for border in band['borders']:
            for row in border:
                free.difference_update(row)
        for flower in band['rosettes'] + band['centre_rosettes']:
            free.difference_update([flower['hub'], *flower['ring']])
        log(f"  REVIEW paired borders with {len(band['rosettes'])} rosettes")
    for course in boundaries.continuous_courses(src.points, out_classes, active, pitch):
        if free.issuperset(course['stations']):
            reading['assemblies'].append(course)
            free.difference_update(course['stations'])
            log(f"  REVIEW {course['kind']} of {len(course['stations'])} stations")
    lines = boundaries.residual_lines(src.points, free, pitch)
    if lines:
        reading['assemblies'].extend(lines)
        for line in lines:
            free.difference_update(line['stations'])
        log(f"  REVIEW {len(lines)} parallel straight runs after separating motifs")
    for group in interleaved.interleaved(src.points, out_classes, free, pitch):
        reading['assemblies'].append(group)
        for cp in group['instances']:
            free.difference_update(cp['stations'] + cp['unmatched'])
        log(f"  REVIEW {len(group['instances'])} interleaved motifs with "
            f"{len(group['instances'][0]['stations'])} matching stations each")
    free.difference_update(evidence.layers(reading,include_reflections=False).get('piece_array',set()))
    for field in fields.fields(src.points, sorted(free), pitch):
        reading['assemblies'].append(field)
        log(f"  REVIEW {len(field['paths'])} translated station paths")
    assemblies.linked_trims(src.points, out_classes, reading['assemblies'], pitch)
    for group in reading['assemblies']:
        if 'linked_strip' in group:
            link = group['linked_strip']
            log(f"  REVIEW {len(link['companions'][0])} companion stations per unit of {link['strip_class']}")
    remaining = set(evidence.coverage(reading)['unclassified'])
    for ring in accents.radial_groups(src.points, remaining, pitch):
        reading['assemblies'].append(ring)
        for member in ring['instances']:
            remaining.difference_update(member['stations'])
        log(f"  REVIEW circular arrangement of {len(ring['instances'])} matching components")
    singles = [cp['stations'][0] for cls in out_classes if len(cls['stations']) == 1
               for cp in [cls, *cls['copies']] if cp['stations'][0] in remaining]
    lattice = accents.sparse_lattice(src.points, singles, pitch)
    if lattice:
        reading['assemblies'].append(lattice)
        log(f"  REVIEW sparse square lattice of {len(lattice['stations'])} stations")
        remaining.difference_update(lattice['stations'])
    for cls in out_classes:
        instances = [cls,*cls['copies']]
        if not any(remaining.intersection(cp['stations']) for cp in instances):
            continue
        rings = [nested.measured_rings(src.points[cp['stations']],pitch) for cp in instances]
        if all(rings) and all(m['centre_station'] == rings[0]['centre_station'] and
                              [set(t['stations']) for t in m['rings']] ==
                              [set(t['stations']) for t in rings[0]['rings']] for m in rings[1:]):
            cls['construction_hypotheses'].append(dict(kind='measured_rings',status='REVIEW',instances=rings))
            log(f"  REVIEW {len(rings[0]['rings'])} measured rings in {cls['id']}")
        else:
            paths = nested.nested_piece(src.points,cls,pitch)
            if paths:
                cls['construction_hypotheses'].append(paths)
                log(f"  REVIEW {len(paths['rows'])} nested paths in {len(instances)} pieces")
    reading['arrangements'] = layout.arrangements(src.points, reading)
    reading['arrangements'].extend(layout.detached_orbits(src.points,out_classes,pitch))
    remaining = set(evidence.coverage(reading)['unclassified'])
    clusters = accents.mirrored_clusters(src.points, out_classes, remaining, pitch)
    if clusters:
        reading['assemblies'].extend(clusters)
        log(f"  REVIEW {len(clusters)} reflected pairs of residual clusters")
    reading['arrangements'].extend(layout.coordinated_trims(src.points, out_classes, pitch))
    for relation in reading['arrangements']:
        if relation['kind'] == 'strip_layout' and relation.get('alternating_reflection'):
            log(f"  REVIEW alternating strip orientation in {len(relation['instances'])} pieces")
        log(f"  REVIEW layout {relation['kind']}")
    stats = reading['construction_coverage'] = evidence.coverage(reading)
    log(f"  REVIEW construction hypotheses cover {stats['covered']} of {stats['unique_stations']} "
        f"unique stations, {len(stats['unclassified'])} unclassified")


def _straight(pts, pitch):
    if len(pts) < 3:
        return True
    c = pts - pts.mean(0)
    ev = np.linalg.eigvalsh(np.cov(c.T))
    return np.sqrt(max(ev[0], 0)) < 0.15 * pitch


def structure_repeats(Q, structs, pitch, tol_factor=0.08):
    """Structures inside one piece that are rigid copies of each other (wings of a butterfly, diamonds of a band,
    petals of a flower). Each copy gets repeat_of / repeat_matrix (source frame, master -> copy) / repeat_mapping.
    Short straight lines are left alone: their congruence is trivial and says nothing about the design."""
    tol = tol_factor * pitch
    cand = []
    for s in structs:
        if s['kind'] == 'dot':
            continue
        if s['kind'] == 'line' and (len(s['stones']) < 6 or _straight(Q[s['stones']], pitch)):
            continue
        cand.append(s)
    by_key = {}
    for s in cand:
        by_key.setdefault((s['kind'], s['construction'], len(s['stones'])), []).append(s)
    count = 0
    for group in by_key.values():
        masters = []
        for s in group:
            for m in masters:
                res = RP.match(Q[m['stones']], Q[s['stones']], tol)
                if res is not None:
                    s['repeat_of'] = m['id']
                    s['repeat_matrix'] = res['matrix']
                    s['repeat_mapping'] = res['mapping']
                    count += 1
                    break
            else:
                masters.append(s)
    return count


def merge_coincident(P, hole):
    """Indices kept after merging records closer than 0.6 hole (one physical stone recorded twice), and the
    alias map dropped -> survivor."""
    from scipy.spatial import cKDTree
    pairs = sorted(cKDTree(P).query_pairs(0.6 * hole))
    alias = {}
    for a, b in pairs:
        a = alias.get(a, a)
        if b not in alias and a != b:
            alias[b] = a
    keep = np.array([i for i in range(len(P)) if i not in alias], int)
    return keep, alias


def ownership(reading, n):
    """Every source index -> exactly one (structure id, copy number). Raises if any stone is unowned or doubled.
    A merged duplicate record is owned with its survivor."""
    owner = [None] * n
    for cls in reading['classes']:
        st = cls['stations']
        maps = [st] + [cp['stations'] for cp in cls['copies']]
        for s in cls['structures']:
            for k, m in enumerate(maps):
                for i in s['stones']:
                    g = m[i]
                    if owner[g] is not None:
                        raise AssertionError(f'stone {g} owned twice ({owner[g]} and {s["id"]})')
                    owner[g] = [s['id'], k]
    for dropped, survivor in reading.get('merged', {}).items():
        owner[int(dropped)] = owner[int(survivor)] + ['merged']
    missing = [i for i, o in enumerate(owner) if o is None]
    if missing:
        raise AssertionError(f'{len(missing)} source stones unowned, e.g. {missing[:5]}')
    return owner


def summary(reading):
    rows = []
    for cls in reading['classes']:
        ncopy = 1 + len(cls['copies'])
        for s in cls['structures']:
            rows.append({'id': s['id'], 'kind': s['kind'], 'construction': s['construction'],
                         'stones': len(s['stones']), 'copies': ncopy})
    return rows

