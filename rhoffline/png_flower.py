"""Rebuild one source-supported radial flower with shared contour junctions."""

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree, distance

from . import geom


def prepare(src, reading, records, guide):
    """Prove every spoke and rim station in every sector against a distinct source centre."""
    centre = np.asarray(guide['centre_px'])
    card = np.array([r['xy'] for r in records.values()])
    index = {key: i for i, key in enumerate(records)}
    radial = np.linalg.norm(card - centre, axis=1)
    tree = cKDTree(card)
    paths = []
    used = set()
    for name in ('spoke_station_ids', 'rim_station_ids'):
        if any(key not in index for key in guide[name]):
            raise ValueError(f'Flower {name} refers to a missing stone. Check the guide against the corrected SVG.')
        template = [index[key] for key in guide[name]]
        support = []
        for sector in range(10):
            a = sector * np.pi / 5
            rotation = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            d, ids = tree.query((card[template] - centre) @ rotation + centre)
            if d.max() > .26 or len(set(ids)) != len(template):
                raise ValueError(f'Flower {name} lacks unique evidence in sector {sector + 1}.')
            support.append(ids)
            used.update(ids)
        paths.append(support)
    spokes, rims = paths
    for k in range(10):
        if rims[k][0] != spokes[k-1][-1] or rims[k][-1] != spokes[k][-1]:
            raise ValueError('Reproduced flower rim and spoke do not share their measured junction.')
    owner = reading['ownership'][spokes[0][0]][0].split('.')[0]
    flower = {i for i, o in enumerate(reading['ownership']) if o[0].startswith(owner + '.')}
    inner = set(np.flatnonzero(radial < 6.0))
    ring = set(np.flatnonzero((radial > 12.6) & (radial < 13.1)))
    if len(inner) != 13 or len(ring) != 30 or not used <= flower or not ring <= flower:
        raise ValueError('Flower guide does not match the recovered two rings and outline.')
    return {'points': src.points, 'spokes': spokes, 'rims': rims, 'tip_index': guide['tip_index'],
            'centre_index': int(radial.argmin()), 'inner': inner, 'outer': ring,
            'primary': used | ring, 'flower': flower | inner, 'decoration': flower - used - ring}


def seed(builder, flower):
    """Place intact contour spans before incidental fills and the scattered ground."""
    P = geom.apply(builder.A, flower['points'])
    centre = P[flower['centre_index']]
    floor = builder.floor
    occ = geom.Occupancy(board=builder.board, floor=floor)
    parts = defaultdict(list)
    notes = []

    def place(name, pts):
        pts = np.asarray(pts).reshape(-1, 2)
        if not occ.legal(pts).all() or (len(pts) > 1 and distance.pdist(pts).min() < floor):
            raise ValueError(f'Flower {name} is too tight at the selected board fit.')
        if len(pts):
            occ.add(pts)
            parts[name].extend(pts)

    def circle(radius, count, phase):
        angles = phase + np.arange(count) * 2 * np.pi / count
        return centre + radius * np.c_[np.cos(angles), np.sin(angles)]

    spokes, rims = flower['spokes'], flower['rims']
    tip = flower['tip_index']
    phase_vector = P[spokes[0][0]] - centre
    phase = np.arctan2(phase_vector[1], phase_vector[0])
    outer_radius = float(np.mean(np.linalg.norm(P[list(flower['outer'])] - centre, axis=1)))
    legal_counts = [n for n in (10, 20, 30) if 2 * outer_radius * np.sin(np.pi / n) >= floor]
    if not legal_counts:
        raise ValueError('The flower cannot fit a ten-station outer ring at this board scale.')
    n_outer = max(legal_counts)
    outer = circle(outer_radius, n_outer, phase)
    place('FLOWER_OUTER_RING', outer)
    inner_radius = max(floor + .04, float(np.median(np.linalg.norm(P[list(flower['inner'])] - centre, axis=1))))
    n_inner = max(n for n in range(3, 13) if 2 * inner_radius * np.sin(np.pi / n) >= floor)
    place('FLOWER_CENTRE', [centre])
    place('FLOWER_INNER_RING', circle(inner_radius, n_inner, phase))
    place('FLOWER_OUTLINE', [P[s[-1]] for s in spokes] + [P[r[tip]] for r in rims])

    def span(path, source_a, source_b):
        guide = P[path].copy()
        guide[0], guide[-1] = source_a, source_b
        length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(guide, axis=0), axis=1))]
        for n in range(int(length[-1] / floor), 0, -1):
            stations = np.linspace(0, length[-1], n + 1)[1:-1]
            pts = np.c_[np.interp(stations, length, guide[:, 0]), np.interp(stations, length, guide[:, 1])]
            if not occ.legal(pts).all() or (len(pts) > 1 and distance.pdist(pts).min() < floor):
                continue
            gaps = np.linalg.norm(np.diff(np.vstack([source_a, pts, source_b]), axis=0), axis=1)
            if gaps.max() > 5.0:
                notes.append(f'Contour span near ({source_b[0]:.1f}, {source_b[1]:.1f}) mm has a {gaps.max():.2f} mm station gap.')
            place('FLOWER_OUTLINE', pts)
            return np.vstack([source_a, pts, source_b])

    emitted_spokes, emitted_rims = [], []
    for k, (spoke, rim) in enumerate(zip(spokes, rims, strict=True)):
        spoke_run = span(spoke, outer[k * (n_outer // 10)], P[spoke[-1]])
        left_run = span(rim[:tip+1], P[rim[0]], P[rim[tip]])
        right_run = span(rim[tip:], P[rim[tip]], P[rim[-1]])
        if any(run is None for run in (spoke_run, left_run, right_run)):
            raise ValueError(f'Could not connect the flower contour in sector {k + 1}.')
        emitted_spokes.append(spoke_run)
        emitted_rims.append(np.vstack([left_run[:-1], right_run]))

    notes += [f'Outer ring re-spaced from 30 to {n_outer} stations.',
              f'Inner ring re-spaced from 12 to {n_inner} stations around the retained centre dot.',
              'Ten main petal outlines and their shared junctions were retained.',
              'Secondary leaves and interior dots assigned to the flower were omitted to preserve its primary outlines.']
    for part, points in parts.items():
        builder.placed.extend((float(x), float(y), part) for x, y in points)
        spec = ('dot', 'single') if part.endswith('_CENTRE') else (
            ('course', 'rings') if part.endswith('_RING') else ('course', 'outline'))
        builder.parts[part] = {'kind': spec[0], 'construction': spec[1],
                               'source': 'Central flower, traced full-card centres', 'structure': 'FLOWER'}
    builder.placed_xy = np.array([(x, y) for x, y, _ in builder.placed])
    builder.report['FLOWER'] = {'kind': 'unit', 'construction': 'outline', 'source_stones': len(flower['flower']),
                                'copies': 1, 'board_stones': 0, 'notes': notes}
    stride = n_outer // 10
    petals = []
    for k, rim in enumerate(emitted_rims):
        ring_indices = (k*stride - np.arange(1, stride)) % n_outer
        petals.append(np.vstack([emitted_spokes[k-1][:-1], rim[:-1], emitted_spokes[k][::-1],
                                 outer[ring_indices]]))
    return petals


def seed_builder(builder, reading, flower):
    flower_indices = flower['flower']
    # The inner ring and the primary flower are separate pieces in the automatic
    # reading. Remove their tasks, including the separate literal centre dot.
    remaining = []
    for group in builder.groups:
        cls = group['cls']
        stations = [cls['stations']] + [copy['stations'] for copy in cls['copies']]
        for member in group['members']:
            owned = {stations[member['copy']][i] for i in member['struct']['stones']}
            overlap = owned & flower_indices
            if overlap and owned != overlap:
                raise ValueError('Guided flower crosses an automatic construction boundary.')
            if overlap:
                break
        else:
            remaining.append(group)
    builder.groups = remaining
    reading['ownership'] = [['FLOWER', 0] if i in flower_indices else owner
                            for i, owner in enumerate(reading['ownership'])]
    seed(builder, flower)
