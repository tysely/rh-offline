"""PNG to editable master and two independently rebuilt SS10 board candidates."""

import base64
import csv
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

# Nominal stone-size hole diameters (mm). Only SS6 is referenced by this workflow.
SS_TABLE = {'SS6': 2.2, 'SS10': 3.1, 'SS16': 4.1}

from . import audit, config, export, pipeline, plan, png_flower, png_revision, render, source
from .build import Builder
from .geom import apply
from .png_source import apply_edits, compare_crop, digest, open_rgb, recover, write_json, write_source_svg

JOB_PITCH = 4.1
BUILD_FLOOR = JOB_PITCH + 0.0003  # Rounding allowance for the four-decimal board export.


def apparent_diameter(image, points):
    """Grey-level area of isolated dots, assuming white artwork over the panel."""
    grey = np.asarray(image.convert('L'), float)
    nn = cKDTree(points).query(points, k=2)[0][:, 1]
    half_width = max(2, int(np.median(nn) * .72))
    area = []
    for x, y in np.floor(points[nn > (2 * half_width + 1)]).astype(int):
        patch = grey[max(0, y-half_width):y+half_width+1, max(0, x-half_width):x+half_width+1]
        if patch.shape == (2*half_width+1, 2*half_width+1):
            background = np.median(patch)
            if background < 245:
                area.append(float((patch - background).sum() / (255 - background)))
    if len(area) >= 8 and np.median(area) > 0:
        return float(2 * np.sqrt(np.median(area) / np.pi)), len(area)
    return None, len(area)


def review_files(out, card, image, crop, base, records, issues, edits, name):
    preview = image.crop(crop)
    preview.resize((preview.width * 4, preview.height * 4), Image.Resampling.LANCZOS).save(out / 'enlarged.png')
    original = image.resize((image.width*2, image.height*2), Image.Resampling.NEAREST)
    marked = original.copy()
    draw = ImageDraw.Draw(marked)
    draw.rectangle(tuple(2 * np.asarray(crop)), outline='#74f3b8')
    for row in records.values():
        x, y = 2 * np.asarray(row['xy'])
        draw.ellipse((x-1.7, y-1.7, x+1.7, y+1.7), outline='#49edfe')
    for row in issues:
        x, y = 2 * np.asarray(row['xy'])
        draw.ellipse((x-5, y-5, x+5, y+5), outline='#ffa150', width=2)
    render.side_by_side(original, marked, titles=('Original card', 'Centres and review locations')).save(out / 'overlay.png')
    viewer = Path(__file__).with_name('png_review.html').read_text(encoding='utf-8')
    pixels = BytesIO()
    image.save(pixels, format='PNG')
    data = {'image': 'data:image/png;base64,' + base64.b64encode(pixels.getvalue()).decode('ascii'),
            'size': list(image.size), 'crop': crop, 'sha256': digest(card), 'name': name,
            'base': list(base.values()), 'issues': [row for row in issues if 'id' not in row],
            'edits': edits.get('edits', []), 'resolved_issues': edits.get('resolved_issues', [])}
    (out / 'review.html').write_text(viewer.replace('__REVIEW_DATA__', json.dumps(data).replace('<', '\\u003c')),
                                     encoding='utf-8')


def board_measurements(points, size):
    points = np.asarray(points)
    if not len(points):
        return {'count': 0, 'passes': False}
    lo, hi = points.min(0) - config.RADIUS, points.max(0) + config.RADIUS
    if len(points) > 1:
        distances, indices = cKDTree(points).query(points, k=2)
        i = int(distances[:, 1].argmin())
        j = int(indices[i, 1])
        near = float(distances[i, 1])
        pair = points[[i, j]].tolist()
    else:
        near, pair = None, None
    edges = np.r_[lo, np.asarray(size) - hi]
    return {'count': len(points), 'occupied_mm': (hi - lo).tolist(), 'hole_bounds_mm': [lo.tolist(), hi.tolist()],
            'edge_clearance_left_top_right_bottom_mm': edges.tolist(),
            'outside_holes': int(np.count_nonzero(np.any((points < config.RADIUS - 1e-10) |
                               (points > np.asarray(size) - config.RADIUS + 1e-10), axis=1))),
            'min_centre_mm': near, 'min_bridge_mm': near - config.HOLE if near is not None else None,
            'limiting_pair_mm': pair,
            'pairs_below_4_1_mm': len(cKDTree(points).query_pairs(JOB_PITCH - 1e-10)),
            'passes': bool(edges.min() >= -1e-10 and (near is None or near >= JOB_PITCH - 1e-10))}


def verify_serialized(folder, size):
    ns = '{http://www.w3.org/2000/svg}'
    root = ET.parse(folder / 'final_board.svg').getroot()
    circles = list(root.iter(ns + 'circle'))
    points = np.array([(float(c.attrib['cx']), float(c.attrib['cy'])) for c in circles]).reshape(-1, 2)
    with (folder / 'final_stones_by_part.csv').open(newline='', encoding='utf-8') as inp:
        rows = list(csv.DictReader(inp))
    csv_points = np.array([(float(row['x_mm']), float(row['y_mm'])) for row in rows]).reshape(-1, 2)
    expected_viewbox = [0., 0., *size]
    actual_viewbox = list(map(float, root.attrib['viewBox'].split()))
    page = [root.attrib.get('width', ''), root.attrib.get('height', '')]
    units_ok = all(value.endswith('mm') for value in page)
    sizes_ok = units_ok and [float(value[:-2]) for value in page] == list(size)
    geometry = board_measurements(points, size)
    geometry.update(svg_sha256=digest(folder / 'final_board.svg'), svg_csv_equal=bool(np.array_equal(points, csv_points)),
                    units_and_page_correct=bool(sizes_ok and actual_viewbox == expected_viewbox),
                    fixed_holes=all(float(c.attrib['r']) == config.RADIUS for c in circles),
                    owner_visual_acceptance='PENDING')
    geometry['passes'] &= geometry['svg_csv_equal'] and geometry['units_and_page_correct'] and geometry['fixed_holes']
    write_json(folder / 'job_geometry.json', geometry)
    return geometry


def natural_fit(src, scale, size, rotation):
    return plan.fit(src.points, size, scale=scale, rotation=rotation, margin=0)


def structure_ledger(folder, reading, src, ids, result):
    transform = np.asarray(result['fit']['matrix'])
    mapped = apply(transform, src.points)
    parts, rpt = result['part_info'], result['report']
    device = {}
    for name in result['parts']:
        owner = parts[name]['structure']
        device[owner] = device.get(owner, 0) + 1
    locations = {}
    with (folder / 'source_ownership.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        writer.writerow(['source_id', 'structure', 'instance', 'source_frame_x_mm', 'source_frame_y_mm',
                         'fit_x_mm', 'fit_y_mm', 'construction_disposition'])
        explicit = result.get('source_dispositions', {})
        for i, (sid, owner, pt, target) in enumerate(zip(ids, reading['ownership'], src.points, mapped, strict=True)):
            structure, copy, *merged = owner
            status = 'source alias retained in accounting' if merged else (
                'resampled as a group' if device.get(structure) else 'omitted construction')
            writer.writerow([sid, structure, copy, *np.round(pt, 5), *np.round(target, 5), explicit.get(i, status)])
            locations.setdefault(structure, []).append(target)
    rows = []
    for sid, change in rpt.items():
        n = int(change['source_stones'] * change['copies'])
        have = device.get(sid, 0)
        if have == n and not change['notes']:
            continue
        xy = np.array(locations[sid])
        rows.append({'structure': sid, 'source_count': n, 'board_count': have,
                     'board_fit_box_mm': np.round([*xy.min(0), *xy.max(0)], 3).tolist(),
                     'reasons': change['notes'] or ['Fixed-pitch re-spacing changed the number of stations.']})
    write_json(folder / 'construction_changes.json', rows)


def keep_natural(src, reading, fit):
    parts = [owner[0] for owner in reading['ownership']]
    info, report = {}, {}
    for cls in reading['classes']:
        for spec in cls['structures']:
            sid = spec['id']
            kind = {'band': 'course', 'line': 'course', 'region': 'fill'}.get(spec['kind'], spec['kind'])
            construction = {'chain': 'chain', 'rows': 'rows', 'lattice': 'lattice',
                            'contour_rows': 'contour_rows', 'flow_rows': 'rows',
                            'rings': 'rings', 'cluster': 'stamp', 'single': 'single'}.get(spec['construction'], 'stamp')
            info[sid] = {'kind': kind, 'construction': construction, 'source': sid, 'structure': sid}
            n, copies = len(spec['stones']), len(cls['copies'])+1
            report[sid] = {'kind': spec['kind'], 'construction': construction, 'source_stones': n,
                           'copies': copies, 'board_stones': n*copies, 'notes': []}
    return {'fit': fit, 'stones': apply(np.asarray(fit['matrix']), src.points), 'parts': parts, 'part_info': info,
            'report': report, 'floor': JOB_PITCH, 'pitch': JOB_PITCH,
            'written_by': 'rhoffline/png_workflow.py'}


def build_boards(out, src, records, natural_scale, guide, command, revision=None, master=None,
                 sweep_option='four', board='both'):
    master_reading = pipeline.read(src)
    flower = png_flower.prepare(src, master_reading, records, guide) if guide else None
    revised = png_revision.guide_factory(src, master_reading, records, guide, revision) if revision else None
    results = {}
    for key in (('big', 'small') if board == 'both' else (board,)):
        reading = deepcopy(master_reading) if flower else master_reading
        size = config.BOARDS[key]
        recipe = pipeline.default_plan(reading, key)
        recipe['png_reproduce_command'] = command
        recipe['inspection'] = {'tile': 100, 'overlap': 15}
        if revised:
            recipe['inspection'].update({'sparse-parts': 'FIELD_*'})
        recipe['global'].update(floor=BUILD_FLOOR, pitch=4.13)
        for item in recipe['structures'].values():
            if 'floor' in item:
                item['floor'] = BUILD_FLOOR
        trials = {}
        same = None
        for rotation in (0, 90):
            fit = natural_fit(src, natural_scale, size, rotation)
            trial = board_measurements(np.round(apply(np.asarray(fit['matrix']), src.points), 4), size)
            trials[str(rotation)] = trial
            if trial['passes'] and same is None:
                same = fit
        folder = out / key
        chains = None
        if revised:
            folder.mkdir()
            builder = Builder(src, reading, recipe)
            result, chains = png_revision.build(builder, revised, folder, master, sweep_option)
            au = audit.audit(result, reading)
        elif same:
            result = keep_natural(src, reading, same)
            au = audit.audit(result, reading)
        elif flower:
            builder = Builder(src, reading, recipe)
            png_flower.seed_builder(builder, reading, flower)
            result = builder.run()
            result['written_by'] = 'rhoffline/png_flower.py and rhoffline/build.py'
            result['source_dispositions'] = {
                i: 'named sacrifice, secondary leaf contour or petal decoration' for i in flower['decoration']}
            au = audit.audit(result, reading)
        else:
            result, au = pipeline.build(src, reading, recipe)
        export.export(folder, src, reading, recipe, result, au, key + '-candidate')
        geometry = verify_serialized(folder, size)
        if chains:
            tip_indices = [r[flower['tip_index']] for r in flower['rims']]
            tips = apply(np.asarray(result['fit']['matrix']), src.points[tip_indices])
            png_revision.verify_petals(folder, chains, tips, big=(key == 'big'))
            png_revision.verify_guided_courses(folder, key)
        structure_ledger(folder, reading, src, list(records), result)
        write_json(folder / 'natural_fit_attempts.json', trials)
        inspection, inspection_rc = pipeline.inspect(folder)
        gate_rc = pipeline.gate(folder, log=lambda *_: None) if not inspection_rc else None
        print(f'{key}: {geometry["count"]} SS10 holes. Job geometry {"passes" if geometry["passes"] else "fails"}. '
              f'Inspection files at {inspection}.')
        results[key] = {'method': 'natural' if same and not revised else 're-stoned from master',
                        'rotation_deg': result['fit']['rotation'], 'geometry': geometry,
                        'inspection': str(inspection), 'inspection_command_exit': inspection_rc,
                        'initial_gate_exit': gate_rc, 'owner_visual_acceptance': 'PENDING'}
    return results


def run_revision(args, card, name, out):
    master = Path(args.master).resolve()
    if not (args.flower_guide and args.revision_guide):
        raise ValueError('The preserved master needs both source-specific guides.')
    flower = json.loads(Path(args.flower_guide).read_text(encoding='utf-8'))
    revised = json.loads(Path(args.revision_guide).read_text(encoding='utf-8'))
    if args.ring_style:
        if 'r4' not in revised or args.board!='small':
            raise ValueError('The ring treatment switch is available for the guided r4 small board.')
        revised['r4']['small_ring_style']=args.ring_style
    if 'r4' in revised and args.board=='small' and args.sweep_option!='three':
        raise ValueError('The revision 4 small-board guide uses the three-track sweep.')
    evidence = json.loads((master/'source_evidence.json').read_text(encoding='utf-8'))
    if len({digest(card), evidence['card_sha256'], flower['card_sha256'], revised['card_sha256']}) != 1:
        raise ValueError('The revision guide and master must refer to the same source card.')
    if digest(master/'source.svg') != revised['source_sha256']:
        raise ValueError('The revision guide does not identify this recovered SVG.')
    if (args.crop or args.corrections or args.measure or args.reference_crop or
            args.catalogue_count is not None or args.recover_only):
        raise ValueError('Revision mode takes the existing crop, centres and scale from --master.')
    records = {s['id']: s for s in evidence['centres']}
    root = ET.parse(master/'source.svg').getroot()
    translation = np.asarray(evidence['source_svg_to_card_translation_px'])
    for circle, row in zip(root.iter('{http://www.w3.org/2000/svg}circle'), records.values(), strict=True):
        xy = np.array([float(circle.attrib[k]) for k in ('cx','cy')]) + translation
        if circle.attrib['id'] != row['id'] or not np.allclose(xy, row['xy'], atol=1e-6, rtol=0):
            raise ValueError('Source evidence diverges from the editable master circles.')
    out.mkdir(parents=True, exist_ok=True)
    for name_ in ('source.svg','source_ss6_mm.svg','source_evidence.json','calibration.json',
                  'review.html','overlay.png','enlarged.png','natural_ss10.svg','natural_ss10.png'):
        shutil.copyfile(master/name_, out/name_)
    calibration = json.loads((out/'calibration.json').read_text(encoding='utf-8'))
    src = source.load(out/'source_ss6_mm.svg')
    expected = (np.array([row['xy'] for row in records.values()])-translation)*calibration['ss6_mm_per_px']
    if src.points.shape != expected.shape or not np.allclose(src.points, expected, rtol=0, atol=1e-6):
        raise ValueError('The preserved millimetre view diverges from the master and estimate.')
    src.meta['source_cdr'] = name
    board = args.board or 'big'
    arguments = ['RHOffline.cmd','png',str(card),'--name',name,
                                       '--master',str(master),'--flower-guide',str(Path(args.flower_guide).resolve()),
                                       '--revision-guide',str(Path(args.revision_guide).resolve()),
                                       '--sweep-option',args.sweep_option,'--board',board]
    if args.ring_style:
        arguments.extend(['--ring-style',args.ring_style])
    command = subprocess.list2cmdline(arguments)
    boards = build_boards(out, src, records, calibration['natural_scale_from_ss6_estimate'], flower, command,
                          revised, master, args.sweep_option, board)
    write_json(out/'results.json', boards)
    return 0 if all(b['geometry']['passes'] and not b['inspection_command_exit'] for b in boards.values()) else 2


def run(args):
    card = Path(args.card).resolve()
    if card.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
        raise ValueError('The dark-panel catalogue source must be a PNG or JPEG.')
    name = args.name or card.stem
    base = config.workspace() / pipeline.slug(name + '-png')
    out = Path(args.out).resolve() if args.out else base / pipeline.next_revision(base)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Choose a fresh --out directory so earlier review remains available.')
    if args.master:
        return run_revision(args, card, name, out)
    if args.revision_guide:
        raise ValueError('--revision-guide requires --master.')
    edits = json.loads(Path(args.corrections).read_text(encoding='utf-8')) if args.corrections else {}
    guide = json.loads(Path(args.flower_guide).read_text(encoding='utf-8')) if args.flower_guide else None
    sha = digest(card)
    if args.corrections and edits.get('card_sha256') != sha:
        raise ValueError('Corrections belong to another card or card revision.')
    if guide and guide['card_sha256'] != sha:
        raise ValueError('The flower guide belongs to another card.')
    crop = args.crop or edits.get('crop')
    image, crop, automatic, issues, _, excluded = recover(card, crop)
    records, issues = apply_edits(automatic, issues, edits, image)
    if len(records) < 2:
        raise ValueError('At least two recovered centres are needed.')
    if any(not (crop[0] <= r['xy'][0] < crop[2] and crop[1] <= r['xy'][1] < crop[3]) for r in records.values()):
        raise ValueError('A corrected centre falls outside the selected panel.')
    points = np.array([r['xy'] for r in records.values()])
    pitch_px = float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))
    if pitch_px <= 0 or cKDTree(points).query_pairs(.05):
        raise ValueError('Corrected master contains coincident centres. Review the local edits.')
    diameter_px, isolated = apparent_diameter(image, points)
    radius_px = diameter_px / 2 if diameter_px else pitch_px / 3
    out.mkdir(parents=True, exist_ok=True)
    write_source_svg(out / 'source.svg', records, crop, radius_px, name=name)
    review_files(out, card, image, crop, automatic, records, issues, edits, name)
    evidence = {'card': str(card), 'card_sha256': sha, 'crop_in_card_pixels': crop,
                'source_svg_to_card_translation_px': crop[:2], 'orientation': 'portrait' if crop[3]-crop[1] > crop[2]-crop[0] else 'landscape',
                'automatic_count': len(automatic), 'count': len(records), 'catalogue_count': args.catalogue_count,
                'count_minus_catalogue': len(records)-args.catalogue_count if args.catalogue_count is not None else None,
                'excluded_peak_candidates': len(excluded), 'pitch_median_px': pitch_px,
                'apparent_diameter_px': diameter_px, 'isolated_measurements': isolated,
                'source_svg_circle_radius_px': radius_px,
                'review_locations': issues, 'centres': list(records.values())}
    if args.reference_crop:
        evidence['crop_registration'] = compare_crop(image, open_rgb(args.reference_crop))
    write_json(out / 'source_evidence.json', evidence)
    print(f'Editable source: {len(records)} centres at {out / "source.svg"}')
    if args.recover_only:
        return 0
    hole = args.ss6_hole
    if not np.isfinite(hole) or hole <= 0:
        raise ValueError('SS6 diameter must be positive and finite.')
    if args.measure:
        px, mm = args.measure
        if not (np.isfinite([px, mm]).all() and px > 0 and mm > 0):
            raise ValueError('Measurement requires positive finite PIXELS and MM.')
        mm_per_px = mm / px
        basis = 'User-supplied corresponding centre span in pixels and millimetres.'
    elif diameter_px:
        mm_per_px = hole / diameter_px
        basis = 'Estimated from isolated rendered dot area and nominal SS6 hole diameter.'
    else:
        mm_per_px = (hole + 1.0) / pitch_px
        basis = 'Estimated by mapping median nearest-centre spacing to nominal SS6 hole plus 1 mm.'
    nominal_natural_mm_per_px = JOB_PITCH / pitch_px
    natural_scale = nominal_natural_mm_per_px / mm_per_px
    calibrated_path = out / 'source_ss6_mm.svg'
    write_source_svg(calibrated_path, records, crop, hole / 2, mm_per_px=mm_per_px, name=name)
    src = source.load(calibrated_path)
    src.meta['source_cdr'] = name
    native = (points - np.min(points, axis=0)) * nominal_natural_mm_per_px + config.RADIUS
    natural_extent = np.ptp(native, axis=0) + config.HOLE
    native_records = {sid: {'xy': xy.tolist()} for sid, xy in zip(records, native)}
    write_source_svg(out / 'natural_ss10.svg', native_records,
                     [0, 0, *natural_extent], config.RADIUS, mm_per_px=1., name=f'{name}, natural SS10 reference')
    render.board_image(native, natural_extent, 2.0).save(out / 'natural_ss10.png')
    calibration = {'estimated': args.measure is None, 'basis': basis, 'ss6_hole_mm': hole, 'ss6_mm_per_px': mm_per_px,
                   'ss6_occupied_mm': (np.ptp(points, axis=0)*mm_per_px+hole).tolist(),
                   'natural_basis': 'Median recovered nearest-neighbour spacing mapped to 4.1 mm. All centres retained.',
                   'natural_scale_from_ss6_estimate': natural_scale, 'natural_mm_per_px': nominal_natural_mm_per_px,
                   'natural_orientation': evidence['orientation'],
                   'natural': board_measurements(native, natural_extent),
                   'rigid_scale_mm_per_px_for_minimum_4_1': JOB_PITCH / cKDTree(points).query(points, k=2)[0][:, 1].min()}
    write_json(out / 'calibration.json', calibration)
    command = ['RHOffline.cmd', 'png', str(card), '--name', name, '--ss6-hole', str(hole)]
    for field, option in [('reference_crop', '--reference-crop'), ('flower_guide', '--flower-guide'),
                          ('corrections', '--corrections')]:
        value = getattr(args, field)
        if value:
            command.extend([option, str(Path(value).resolve())])
    if args.catalogue_count is not None:
        command.extend(['--catalogue-count', str(args.catalogue_count)])
    if args.measure:
        command.extend(['--measure', *map(str, args.measure)])
    if args.crop:
        command.extend(['--crop', *map(str, args.crop)])
    if args.board:
        command.extend(['--board', args.board])
    boards = build_boards(out, src, records, natural_scale, guide, subprocess.list2cmdline(command),
                          board=args.board or 'both')
    write_json(out / 'results.json', boards)
    return 0 if all(b['geometry']['passes'] and not b['inspection_command_exit'] for b in boards.values()) else 2


def add_arguments(parser):
    parser.add_argument('card', help='the full dark-panel catalogue card (PNG or JPEG)')
    parser.add_argument('--out', help='fresh output directory (default: a new RH Offline workspace revision)')
    parser.add_argument('--name', help='design name printed on the card')
    parser.add_argument('--crop', nargs=4, type=int, metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'))
    parser.add_argument('--corrections', help='JSON saved by the offline review page')
    parser.add_argument('--reference-crop', help='optional comparison image, used only for registration evidence')
    parser.add_argument('--catalogue-count', type=int, help='printed count, used only for reporting')
    parser.add_argument('--measure', nargs=2, type=float, metavar=('PIXELS', 'MM'), help='one known physical centre span')
    parser.add_argument('--ss6-hole', type=float, default=SS_TABLE['SS6'], help='SS6 nominal reference diameter in mm')
    parser.add_argument('--recover-only', action='store_true', help='write the master and review files only')
    parser.add_argument('--flower-guide', help='optional source-verified ten-petal outline guide')
    parser.add_argument('--master', help='preserved RH Offline source revision folder')
    parser.add_argument('--revision-guide', help='source-specific contour and sweep guide for a preserved master')
    parser.add_argument('--sweep-option', choices=('four','three'), default='four')
    parser.add_argument('--ring-style', choices=('centre','hollow'),
                        help='select a reserved ring treatment on the guided r4 small board')
    parser.add_argument('--board', choices=('big','small'), help='build only the requested SS10 board')
