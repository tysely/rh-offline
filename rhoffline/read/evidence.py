"""Project construction evidence onto source IDs without changing builder ownership."""
from collections import defaultdict


def layers(reading, include_reflections=True, include_arrays=True):
    result = defaultdict(set)
    reflected = set()
    arrays = set()
    secondary = defaultdict(set)
    for cls in reading['classes']:
        for h in cls.get('construction_hypotheses', []):
            kind = h['kind']
            for cp in [cls, *cls['copies']]:
                stations = cp['stations']
                if kind in ('partial_mirror', 'approximate_mirror', 'course_mirror'):
                    for pair in h.get('course_pairs', []):
                        for k in (pair['source'], pair['target']):
                            reflected.update(stations[i] for i in cls['courses'][k]['indices'])
                elif kind == 'piece_array':
                    arrays.update(stations)
                elif kind in ('translated_strip', 'rectangular_lattice'):
                    result[kind].update(stations)
                elif kind == 'shared_corner_chain':
                    result[kind].update(stations[i] for cell in h['cells'] for i in cell['stones'])
                elif kind == 'concentric_motif':
                    result[kind].update(stations)
                elif kind == 'repeated_star':
                    for star in h['instances']:
                        result[kind].update(stations[i] for i in star['stations']+star.get('hub_stations',[]))
                elif kind == 'measured_rings':
                    secondary[kind].update(stations)
                elif kind == 'nested_paths':
                    secondary[kind].update(stations[i] for row in h['rows'] for i in row['stations'])
                elif kind == 'pointed_motif':
                    result[kind].update(stations[i] for i in h['stations'])
                elif kind == 'repeated_neighbourhood':
                    result[kind].update(stations[i] for m in h['instances'] for i in m['stations'])
                    for seam in h.get('seams', []):
                        result['shared_seam'].update(stations[i] for i in seam['stations'])
    for group in reading.get('assemblies', []):
        if group['kind'] == 'framed_repeat':
            for cp in group['instances']:
                result['frame'].update(cp['outline'])
                result['interior'].update(cp['interior'])
        elif group['kind'] == 'mirrored_cluster':
            result['mirrored_cluster'].update(group['master']+group['copy'])
        elif group['kind'] == 'translated_field':
            result['translated_field'].update(i for row in group['paths'] for i in row)
        elif group['kind'] in ('straight_course', 'curved_edge', 'parallel_edge', 'sparse_lattice'):
            result[group['kind']].update(group['stations'])
        elif group['kind'] in ('interleaved_arc', 'radial_group'):
            result[group['kind']].update(i for cp in group['instances'] for i in cp['stations'])
        elif group['kind'] == 'rosette_band':
            result['paired_border'].update(i for pair in group['borders'] for row in pair for i in row)
            for flower in group['rosettes'] + group['centre_rosettes']:
                result['rosette'].update([flower['hub'], *flower['ring']])
        elif group['kind'] == 'fan':
            for terminal in group.get('terminal_groups', []):
                result['terminal'].update(i for cp in terminal for i in cp['stations'][1:])
            result['fan'].update(i for row in group['rows'] for i in row)
            result['between'].update(i for row in group['between'] for i in row)
    if arrays and include_arrays:
        result['piece_array'] = arrays - set().union(*result.values())
    for kind,ids in secondary.items():
        result[kind].update(ids-set().union(*result.values()))
    for relation in reading.get('arrangements', []):
        if relation['kind']=='detached_orbit':
            cls = next(c for c in reading['classes'] if c['id']==relation['orbit_class'])
            copies = [cls,*cls['copies']]
            ids = {i for k in relation['instance_order'] for i in copies[k]['stations']}
            result['detached_orbit'].update(ids-set().union(*result.values()))
        for ornament in relation.get('ornaments', []):
            for frame in ornament.get('frames', []):
                ids = set(frame['outline']+frame['interior'])
                # The more specific outline interpretation supersedes the
                # mirrored-cluster display. Both remain in the recipe.
                if ids <= result.get('mirrored_cluster',set()):
                    result['mirrored_cluster'].difference_update(ids)
                    result['gap_ornament'].update(ids)
    # Reflection is an additional relationship. Show it only where no
    # more specific construction has been identified.
    if reflected and include_reflections:
        result['mirrored_course'] = reflected - set().union(*result.values())
    return result


def coverage(reading, include_reflections=True, include_arrays=True):
    evidence = layers(reading, include_reflections, include_arrays)
    claimed = set()
    multiple = set()
    for ids in evidence.values():
        multiple.update(claimed & ids)
        claimed.update(ids)
    merged = set(map(int, reading.get('merged', {})))
    all_ids = set(range(len(reading['ownership']))) - merged
    if not claimed <= all_ids:
        raise AssertionError('Construction reference outside active source stations')
    mirror = evidence.get('mirrored_course',set()) | evidence.get('mirrored_cluster',set())
    other = set().union(*(ids for key,ids in evidence.items()
                          if key not in ('mirrored_course','mirrored_cluster')))
    return dict(status='REVIEW', unique_stations=len(all_ids), covered=len(claimed),
                reflection_only=len(mirror-other), merged_records=len(merged),
                overlapping_layers=sorted(multiple), unclassified=sorted(all_ids-claimed))
