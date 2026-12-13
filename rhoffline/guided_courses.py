"""Placement and source accounting for explicitly traced course guides."""

import csv
import hashlib
import json
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import geom
from .config import RADIUS


def legal(occ, xy):
    return bool(occ.legal(xy).all() and geom._self_ok(xy, occ.floor))


def spaced_courses(guide, occ, *, retreat=1.25, max_gap=5.25):
    """Try complete, uniformly spaced runs with bounded endpoint retreat."""
    xy, length = geom.smooth_guide(guide, False, sigma=0, step=.06)
    total = length[-1]
    if total < occ.floor:
        station = geom.at(np.array([total / 2]), xy, length)
        return [station] if total < max_gap and legal(occ, station) else []
    end_offsets = np.unique(np.r_[np.arange(0., retreat, .22), retreat])
    endpoints = [(a, total-b) for a in end_offsets for b in end_offsets if total-a-b >= occ.floor]
    if not endpoints:
        return []
    endpoints = np.asarray(endpoints)
    runs = []
    for n in range(int(total/max_gap)+1, int(total/occ.floor)+2):
        if n < 2:
            continue
        stations = endpoints[:, :1] + np.diff(endpoints, axis=1) * np.linspace(0, 1, n)
        trial = geom.at(stations.ravel(), xy, length).reshape(-1, n, 2)
        chords = np.linalg.norm(np.diff(trial, axis=1), axis=2)
        ok = np.all((chords >= occ.floor) & (chords <= max_gap), axis=1) & occ.legal(trial).all(1)
        for run, step, ends in zip(trial[ok], chords[ok], endpoints[ok]):
            if geom._self_ok(run, occ.floor):
                score = (ends[0] + total - ends[1], float(np.mean((step-4.18)**2)))
                runs.append((score, run))
    return [xy for _, xy in sorted(runs, key=lambda row: row[0])]


def flexible_course(guide, occ, *, retreat=2.2, max_gap=5.35):
    """Fit one continuous run using variable legal chords along a measured guide."""
    xy, length = geom.smooth_guide(guide, False, sigma=.12, step=.13)
    if length[-1] <= occ.floor:
        return None
    ok = occ.legal(xy)
    value = np.full(len(xy), np.inf)
    prev = np.full(len(xy), -1, int)
    histories = {}
    close = cKDTree(xy).query_ball_point(xy, occ.floor-1e-10)
    for j in np.flatnonzero(ok):
        if length[j] <= retreat:
            value[j] = length[j]*.80
            histories[j] = {j}
        start = np.searchsorted(length, length[j]-max_gap*1.8)
        ii = np.arange(start, j)
        chord = np.linalg.norm(xy[ii]-xy[j], axis=1)
        reachable = (chord >= occ.floor) & (chord <= max_gap) & np.isfinite(value[ii])
        if reachable.any():
            ii, chord = ii[reachable], chord[reachable]
            score = value[ii] + (chord-4.23)**2 + .12*(length[j]-length[ii]-chord)**2
            near = set(close[j])
            for best in np.argsort(score):
                if score[best] >= value[j]:
                    break
                before = int(ii[best])
                if not near & histories[before]:
                    value[j], prev[j] = score[best], before
                    histories[j] = histories[before] | {j}
                    break
    ends = np.flatnonzero(np.isfinite(value) & (length >= length[-1]-retreat))
    for last in sorted(ends, key=lambda j: value[j]+.80*(length[-1]-length[j])):
        indices = [last]
        while prev[indices[-1]] >= 0:
            indices.append(prev[indices[-1]])
        run = xy[indices[::-1]]
        if len(run) >= 2 and legal(occ, run):
            return run
    return None


def add_part(builder, part, xy, kind, construction, origin, owner):
    xy = np.asarray(xy, float).reshape(-1, 2)
    if not len(xy):
        return
    occ = geom.Occupancy(builder.placed_xy, board=builder.board, floor=builder.floor)
    if not legal(occ, xy):
        raise ValueError(f'{part} has an illegal station or collision.')
    builder.parts[part] = {'kind': kind, 'construction': construction, 'source': origin, 'structure': owner}
    builder.placed.extend((float(x), float(y), part) for x, y in xy)
    builder.placed_xy = np.vstack([builder.placed_xy, xy])


def take_source(builder, claims):
    """Remove guided source members from automatic tasks without losing the residual ledger."""
    remaining = []
    for group in builder.groups:
        cls = group['cls']
        maps = [cls['stations']] + [copy['stations'] for copy in cls['copies']]
        keep = []
        affected = []
        for member in group['members']:
            owned = {maps[member['copy']][i] for i in member['struct']['stones']}
            if owned & claims.keys():
                affected.append((member, owned))
            else:
                keep.append(member)
        if not affected:
            remaining.append(group)
            continue
        # Preserve the existing copy recipe where its actual master still stands.
        master_survives = any(m['copy'] == 0 and m['struct'] is group['master'] for m in keep)
        if keep and master_survives:
            remaining.append(dict(group, members=keep))
        else:
            affected += [(m, {maps[m['copy']][i] for i in m['struct']['stones']}) for m in keep]
        for _, indices in affected:
            for i in indices - claims.keys():
                claims[i] = ('RESIDUAL', 'unresolved residual of partly reassigned automatic group')
    builder.groups = remaining
    for i, (owner, _) in claims.items():
        builder.reading['ownership'][i] = [owner, 0]


def ordered_course_receipt(expected, emitted, *, closed, max_gap, floor=4.1, max_straight_deviation=None):
    """Check one declared run, including any shared endpoints, on saved centres."""
    expected = np.round(np.asarray(expected, dtype=float), 4)
    emitted = np.asarray(emitted, dtype=float).reshape(-1, 2)
    if (expected.ndim != 2 or expected.shape[1] != 2 or len(expected) < (3 if closed else 2)
            or not np.isfinite(expected).all()):
        raise ValueError('A course needs at least two finite stations, or three for a closed course.')
    if not np.isfinite([floor, max_gap]).all() or not 0 < floor <= max_gap:
        raise ValueError('Course spacing limits must be positive and in order.')
    if max_straight_deviation is not None:
        max_straight_deviation = float(max_straight_deviation)
        if closed or not np.isfinite(max_straight_deviation) or max_straight_deviation < 0:
            raise ValueError('A straightness limit requires an open course and a finite nonnegative tolerance.')

    hits = cKDTree(np.round(emitted, 4)).query_ball_point(expected, 1e-7)
    missing = [i for i, match in enumerate(hits) if not match]
    ambiguous = [i for i, match in enumerate(hits) if len(match) > 1]
    station_ids = [match[0] for match in hits if len(match) == 1]
    confirmed = not missing and not ambiguous and len(set(station_ids)) == len(expected)
    report = {'station_count': len(expected), 'exact_emitted_membership': confirmed,
              'missing_station_indices': missing, 'ambiguous_station_indices': ambiguous,
              'duplicate_planned_stations': len(set(map(tuple, expected))) != len(expected),
              'min_consecutive_mm': None, 'max_consecutive_mm': None, 'closing_gap_mm': None,
              'out_of_range_chords': [], 'retained': False}
    if max_straight_deviation is not None:
        report['max_straight_deviation_mm'] = None
        report['straight_order'] = None
    if confirmed:
        points = emitted[station_ids]
        end_points = np.vstack((points, points[0])) if closed else points
        spacing = np.linalg.norm(np.diff(end_points, axis=0), axis=1)
        violations = [
            {'from_index': i, 'to_index': (i + 1) % len(points), 'mm': float(length)}
            for i, length in enumerate(spacing) if length < floor - 1e-10 or length > max_gap + 1e-10
        ]
        report.update(min_consecutive_mm=float(spacing.min()), max_consecutive_mm=float(spacing.max()),
                      closing_gap_mm=float(spacing[-1]) if closed else None,
                      out_of_range_chords=violations, retained=not violations)
        if max_straight_deviation is not None:
            axis = points[-1] - points[0]
            direction = axis / np.linalg.norm(axis)
            offsets = points - points[0]
            deviation = float(np.abs(offsets @ [-direction[1], direction[0]]).max())
            in_order = bool(np.all(np.diff(offsets @ direction) > 0))
            report.update(max_straight_deviation_mm=deviation, straight_order=in_order,
                          retained=report['retained'] and in_order and deviation <= max_straight_deviation + 1e-10)
    return report


def closed_chain_receipt(expected, emitted, *, max_gap):
    """Check the ordered closed course against the serialized station set."""
    return ordered_course_receipt(expected, emitted, closed=True, max_gap=max_gap)


def part_groups(check, labels):
    groups, missing = [], []
    for field in ('left_parts', 'right_parts'):
        patterns = check[field]
        if not isinstance(patterns, list) or not patterns or not all(isinstance(p, str) and p for p in patterns):
            raise ValueError(f'{field} must contain one or more part names or patterns.')
        group = set()
        for pattern in patterns:
            matches = [i for i, label in enumerate(labels) if fnmatchcase(label, pattern)]
            if not matches:
                missing.append({'side': field, 'pattern': pattern})
            group.update(matches)
        groups.append(sorted(group))
    left, right = groups
    if set(left).intersection(right):
        raise ValueError('Left and right groups must use distinct emitted parts.')
    return left, right, missing


def neighbour_receipt(check, labels, emitted, floor):
    """Measure the limiting emitted pair between two separate families."""
    ceiling = check.get('max_nearest_mm')
    if ceiling is not None:
        ceiling = float(ceiling)
        if not np.isfinite(ceiling) or ceiling < floor:
            raise ValueError('The maximum nearest spacing must be at least the floor.')
    left, right, missing = part_groups(check, labels)
    result = {'left_count': len(left), 'right_count': len(right), 'missing_parts': missing,
              'min_centre_mm': None, 'limiting_pair': None, 'retained': False}
    if not missing:
        distances, matches = cKDTree(emitted[right]).query(emitted[left])
        index = int(np.argmin(distances))
        a, b = left[index], right[int(matches[index])]
        gap = float(distances[index])
        result.update(min_centre_mm=gap,
                      limiting_pair=[{'part': labels[i], 'xy_mm': emitted[i].tolist()} for i in (a, b)],
                      retained=gap >= floor - 1e-10 and (ceiling is None or gap <= ceiling + 1e-10))
    return result


def shared_station_receipt(check, courses, reports):
    """Verify a source-declared common run exists in all incident courses."""
    names = check['courses']
    count = check['station_count']
    if (not isinstance(names, list) or len(names) < 2 or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names) or any(n not in courses for n in names)
            or type(count) is not int or count < 1):
        raise ValueError('A shared join needs distinct declared courses and a positive station count.')
    common = set.intersection(*(set(map(tuple, np.round(courses[n]['stations_mm'], 4))) for n in names))
    return {'shared_stations_mm': sorted(common), 'expected_count': count,
            'retained': len(common) == count and all(reports[n]['exact_emitted_membership'] for n in names)}


def parallel_trim_receipt(check, labels, emitted):
    """Verify the order and two relative end insets of source-paired trims."""
    axis = check['across_axis']
    limits = np.asarray(check['right_end_insets_mm'], dtype=float)
    if axis not in ('x', 'y', '-x', '-y'):
        raise ValueError('A parallel trim check needs an across axis of x, y, -x or -y.')
    if (limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] > limits[1]):
        raise ValueError('Trim end insets need two finite, ascending limits.')
    left, right, missing = part_groups(check, labels)
    report = {'missing_parts': missing, 'left_to_right': None, 'right_end_insets_mm': None, 'retained': False}
    if not missing:
        across = 0 if axis.endswith('x') else 1
        sign = -1 if axis.startswith('-') else 1
        a, b = emitted[left], emitted[right]
        insets = np.array([b[:, 1-across].min() - a[:, 1-across].min(),
                           a[:, 1-across].max() - b[:, 1-across].max()])
        in_order = bool((a[:, across]*sign).max() < (b[:, across]*sign).min())
        report.update(left_to_right=in_order, right_end_insets_mm=insets.tolist(),
                      retained=in_order and bool(((limits[0] - 1e-10 <= insets)
                                                 & (insets <= limits[1] + 1e-10)).all()))
    return report


def check_saved_courses(board, plan):
    """Compare source-guided courses with the board CSV used for inspection."""
    courses = plan['courses']
    if not isinstance(courses, dict) or not courses:
        raise ValueError('The course plan must contain at least one named course.')
    board = Path(board)
    board_bytes = board.read_bytes()
    reader = csv.DictReader(board_bytes.decode('utf-8-sig').splitlines())
    if not {'x_mm', 'y_mm'} <= set(reader.fieldnames or ()):
        raise ValueError('The saved board must contain x_mm and y_mm columns.')
    rows = list(reader)
    emitted = np.array([(float(row['x_mm']), float(row['y_mm'])) for row in rows], dtype=float)
    floor = float(plan['floor_mm'])
    result = {}
    for name, course in courses.items():
        if not isinstance(course.get('closed'), bool):
            raise ValueError(f'{name} must declare whether it is closed.')
        result[name] = ordered_course_receipt(
            course['stations_mm'], emitted, closed=course['closed'],
            floor=floor, max_gap=float(course['max_gap_mm']),
            max_straight_deviation=course.get('max_straight_deviation_mm'),
        )
    receipt = {'board_sha256': hashlib.sha256(board_bytes).hexdigest(), 'courses': result,
               'failed': [name for name, report in result.items() if not report['retained']]}
    if 'neighbour_checks' in plan:
        checks = plan['neighbour_checks']
        if not isinstance(checks, dict) or 'part' not in reader.fieldnames:
            raise ValueError('Neighbour checks need named declarations and a part column.')
        labels = [row['part'] or '' for row in rows]
        neighbours = {name: neighbour_receipt(check, labels, emitted, floor) for name, check in checks.items()}
        receipt['neighbours'] = neighbours
        receipt['failed'].extend(f'neighbour:{name}' for name, report in neighbours.items() if not report['retained'])
    if 'shared_station_checks' in plan:
        checks = plan['shared_station_checks']
        if not isinstance(checks, dict):
            raise ValueError('Shared station checks need named declarations.')
        joins = {name: shared_station_receipt(check, courses, result)
                 for name, check in checks.items()}
        receipt['shared_stations'] = joins
        receipt['failed'].extend(f'shared:{name}' for name, report in joins.items() if not report['retained'])
    if 'parallel_trim_checks' in plan:
        checks = plan['parallel_trim_checks']
        if not isinstance(checks, dict) or 'part' not in reader.fieldnames:
            raise ValueError('Parallel trim checks need named declarations and a part column.')
        labels = [row['part'] or '' for row in rows]
        trims = {name: parallel_trim_receipt(check, labels, emitted) for name, check in checks.items()}
        receipt['parallel_trims'] = trims
        receipt['failed'].extend(f'parallel:{name}' for name, report in trims.items() if not report['retained'])
    return receipt


def check_from_files(board, plan, out):
    plan = Path(plan)
    plan_bytes = plan.read_bytes()
    receipt = check_saved_courses(board, json.loads(plan_bytes))
    receipt['plan_sha256'] = hashlib.sha256(plan_bytes).hexdigest()
    with Path(out).open('x', encoding='utf-8') as fp:
        json.dump(receipt, fp, indent=2, allow_nan=False)
        fp.write('\n')
    return receipt


def place_source_dots(occupied, sites, *, board, floor, max_shift):
    """Keep exact source sites first, then retry blocked dots close to their own site."""
    if not np.isfinite([floor, max_shift]).all() or floor <= 0 or max_shift < 0:
        raise ValueError('The spacing floor must be positive and the shift limit nonnegative.')
    upper = np.asarray(board, dtype=float) - RADIUS
    filled = list(np.asarray(occupied, dtype=float).reshape(-1, 2))
    placed, blocked, moved, omitted = [], [], [], []
    for source_id, coordinate in sites:
        point = np.asarray(coordinate, dtype=float)
        if (np.any(point < RADIUS) or np.any(point > upper)
                or (filled and np.linalg.norm(np.asarray(filled) - point, axis=1).min() < floor)):
            blocked.append((source_id, point))
            continue
        filled.append(point)
        placed.append((source_id, point))

    radii = np.arange(.05, max_shift + .01, .05)
    radii = np.minimum(radii, max_shift)
    if max_shift > 0:
        radii = np.unique(np.r_[radii, max_shift])
    angles = np.arange(48) * np.pi / 24
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    offsets = (radii[:, None, None] * directions).reshape(-1, 2)
    for source_id, point in blocked:
        tree = cKDTree(np.asarray(filled).reshape(-1, 2))
        options = point + offsets
        if (len(filled) == 0 or tree.query(point)[0] >= floor - max_shift) and len(options):
            legal_options = ((options >= RADIUS) & (options <= upper)).all(1) & (tree.query(options)[0] >= floor)
            if legal_options.any():
                choice = options[np.flatnonzero(legal_options)[0]]
                moved.append([source_id, *point, *choice, float(np.linalg.norm(choice - point))])
                filled.append(choice)
                placed.append((source_id, choice))
                continue
        omitted.append((source_id, *point))
    return placed, moved, omitted
