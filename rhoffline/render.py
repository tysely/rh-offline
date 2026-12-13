"""Pictures: the reading (structures coloured), the board at true hole size, and source / board comparisons."""
import colorsys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config

KIND_RGB = {
    'unit': (200, 60, 160), 'region': (40, 120, 220), 'band': (230, 130, 20), 'line': (30, 150, 70),
    'dot': (210, 30, 30),
}


def _font(size=14):
    try:
        return ImageFont.truetype('arial.ttf', size)
    except OSError:
        return ImageFont.load_default()


def _palette(k, n):
    h = (k * 0.61803) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.85)
    return int(r * 255), int(g * 255), int(b * 255)


def reading_image(src, reading, px=3.0, by='kind'):
    """Source stones coloured by structure kind (by='kind') or one colour per structure (by='structure'),
    courses drawn as polylines."""
    P = src.points
    lo = P.min(0) - 5
    hi = P.max(0) + 5
    W, H = int((hi[0] - lo[0]) * px), int((hi[1] - lo[1]) * px)
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    r = src.hole / 2 * px
    k = 0
    for cls in reading['classes']:
        maps = [cls['stations']] + [cp['stations'] for cp in cls['copies']]
        for s in cls['structures']:
            col = KIND_RGB[s['kind']] if by == 'kind' else _palette(k, 0)
            k += 1
            for m in maps:
                m = np.asarray(m)
                for c in s.get('courses', []):
                    idx = [m[i] for i in c['indices']]
                    if len(idx) > 1:
                        pts = [tuple((P[i] - lo) * px) for i in idx]
                        if c['closed']:
                            pts.append(pts[0])
                        d.line(pts, fill=tuple(int(v * 0.6) for v in col), width=max(1, int(px * 0.5)))
                for i in s['stones']:
                    x, y = (P[m[i]] - lo) * px
                    d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=max(1, int(px * 0.45)))
    return im


def source_image(src, px=2.0):
    """the source as drawn (true source holes)"""
    P = src.points
    lo = P.min(0) - 5
    hi = P.max(0) + 5
    im = Image.new('RGB', (int((hi[0] - lo[0]) * px), int((hi[1] - lo[1]) * px)), 'white')
    d = ImageDraw.Draw(im)
    r = src.hole / 2 * px
    for x, y in (P - lo) * px:
        d.ellipse([x - r, y - r, x + r, y + r], fill=(25, 25, 25))
    return im


def board_image(stones, board_size, px=3.0, parts=None, colour_by_kind=None, marks=None):
    W, H = board_size
    im = Image.new('RGB', (int(W * px), int(H * px)), 'white')
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width - 1, im.height - 1], outline=(180, 180, 180))
    r = config.HOLE / 2 * px
    for i, (x, y) in enumerate(stones):
        col = (25, 25, 25)
        if colour_by_kind is not None:
            col = KIND_RGB.get(colour_by_kind[i], col)
        X, Y = x * px, y * px
        d.ellipse([X - r, Y - r, X + r, Y + r], fill=col)
    for (x, y), label in (marks or []):
        X, Y = x * px, y * px
        d.ellipse([X - 4 * px, Y - 4 * px, X + 4 * px, Y + 4 * px], outline=(230, 0, 0), width=2)
    return im


def source_on_board_image(src_on_board, hole_scaled, board_size, px=3.0):
    W, H = board_size
    im = Image.new('RGB', (int(W * px), int(H * px)), 'white')
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width - 1, im.height - 1], outline=(180, 180, 180))
    r = hole_scaled / 2 * px
    for x, y in src_on_board:
        X, Y = x * px, y * px
        d.ellipse([X - r, Y - r, X + r, Y + r], fill=(25, 25, 25))
    return im


def side_by_side(left, right, titles=('source (scaled picture)', 'board (true 3.1 mm holes)')):
    f = _font(18)
    gap = 20
    W = left.width + right.width + gap
    H = max(left.height, right.height) + 30
    im = Image.new('RGB', (W, H), 'white')
    im.paste(left, (0, 30))
    im.paste(right, (left.width + gap, 30))
    d = ImageDraw.Draw(im)
    d.text((5, 5), titles[0], fill=(0, 0, 0), font=f)
    d.text((left.width + gap + 5, 5), titles[1], fill=(0, 0, 0), font=f)
    return im


CONSTRUCTION_COLOURS = {
    'rectangular_lattice': ('Rectangular grid', '#165276'),
    'piece_array': ('Detached repeats', '#13776a'),
    'translated_strip': ('Trim repeat', '#4268a8'),
    'shared_corner_chain': ('Linked cells', '#a84263'),
    'repeated_star': ('Repeated star', '#c66625'),
    'pointed_motif': ('Pointed motif', '#145578'),
    'repeated_neighbourhood': ('Repeated group', '#0e8979'),
    'mirrored_cluster': ('Mirrored cluster', '#946483'),
    'mirrored_course': ('Mirrored course', '#687596'),
    'paired_border': ('Paired border', '#15546f'),
    'rosette': ('Rosette', '#b94d28'),
    'radial_group': ('Circular group', '#cc7224'),
    'sparse_lattice': ('Sparse lattice', '#93702c'),
    'shared_seam': ('Shared seam', '#c54164'),
    'nested_paths': ('Nested paths', '#155678'),
    'detached_orbit': ('Circular repeats', '#198473'),
    'measured_rings': ('Measured rings', '#b3521d'),
    'concentric_motif': ('Ring motif', '#cb610a'),
    'gap_ornament': ('Gap ornament', '#b7325d'),
    'frame': ('Outline', '#133d60'),
    'interior': ('Interior', '#138678'),
    'terminal': ('Fan loop ends', '#ba5130'),
    'fan': ('Fan row', '#85458d'),
    'between': ('Sparse row', '#cd6126'),
    'translated_field': ('Repeated field', '#7c548e'),
    'straight_course': ('Straight course', '#0b3745'),
    'parallel_edge': ('Parallel edge', '#792356'),
    'curved_edge': ('Curved edge', '#9f2c69'),
    'interleaved_arc': ('Interleaved motif', '#884893'),
    'overlap': ('Multiple readings', '#c12347'),
    'unknown': ('Unclassified', '#9099a6'),
}

def construction_layers(reading):
    """Resolve overlaps once before offering individual layers for review."""
    from .read.evidence import coverage, layers

    stats = coverage(reading)
    groups = layers(reading)
    overlap = set(stats['overlapping_layers'])
    groups['unknown'].update(stats['unclassified'])
    groups['overlap'] = overlap
    visible = {key: groups[key] if key == 'overlap' else groups[key]-overlap
               for key in CONSTRUCTION_COLOURS}
    return stats, {key: ids for key, ids in visible.items() if ids}


def construction_image(src, reading, px=3.0, focus=None):
    """Source positions and review evidence, counted once per surviving station."""
    stats, groups = construction_layers(reading)
    lo = src.points.min(0) - 5
    width, height = np.ceil((src.points.max(0) + 5 - lo)*px).astype(int)
    legend = list(groups.items()) if focus is None else [(focus, groups[focus])]
    width = max(510, int(width))
    cols = width // 250
    offset = 80 + 25*((len(legend)+cols-1)//cols)
    im = Image.new('RGB', (width, int(height)+offset), 'white')
    draw = ImageDraw.Draw(im)
    draw.text((12, 9), 'Construction review', font=_font(18), fill='#163044')
    draw.text((12, 32), f"{stats['covered']:,} of {stats['unique_stations']:,} unique source stations in hypotheses",
              font=_font(14), fill='#405567')
    draw.text((12,52), f"{stats['reflection_only']:,} by reflection only    "
              f"{len(stats['unclassified']):,} unclassified    {stats['merged_records']:,} merged records",
              font=_font(14), fill='#405567')
    r = src.hole*px/2
    if focus is not None:
        for x,y in (src.points-lo)*px:
            y += offset
            draw.ellipse((x-r,y-r,x+r,y+r),fill='#e7eaee')
    for k, (key, ids) in enumerate(legend):
        label, colour = CONSTRUCTION_COLOURS[key]
        if focus == 'unknown':
            colour = '#b02050'
        x, y = 14 + k%cols*250, 81 + k//cols*25
        draw.ellipse((x,y,x+11,y+11), fill=colour)
        draw.text((x+18,y-3), f'{label}  {len(ids):,}', font=_font(14), fill='#183248')
        for i in ids:
            x, y = (src.points[i]-lo)*px
            y += offset
            draw.ellipse((x-r,y-r,x+r,y+r), fill=colour)
    return im

def trim_image(src, reading, px=3.0):
    """Alternate measured units while keeping the rest of the source visible."""
    im = source_image(src,px)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0,0,im.width,im.height),fill='white')
    colours = {}
    for cls in reading['classes']:
        for h in cls.get('construction_hypotheses', []):
            if h['kind'] == 'translated_strip':
                runs = [[[cp['stations'][i] for i in row] for row in h['units']]
                        for cp in [cls,*cls['copies']]]
            elif h['kind']=='piece_array' and not any(
                    other['kind']=='translated_strip' for other in cls['construction_hypotheses']):
                members = [cls,*cls['copies']]
                runs = [[members[i]['stations'] for i in h['instance_order']]]
            else:
                continue
            for units in runs:
                for k,unit in enumerate(units):
                    for i in unit:
                        colours[i] = '#bf145c' if i in colours else ('#106b77','#c45d21')[k%2]
    for g in reading.get('assemblies',[]):
        if 'linked_strip' in g:
            for k,companions in enumerate(g['linked_strip']['companions']):
                for i in companions:
                    colours[i] = ('#106b77','#c45d21')[k%2]
    r = src.hole*px/2
    for i,(x,y) in enumerate((src.points-src.points.min(0)+5)*px):
        if str(i) not in reading.get('merged',{}):
            draw.ellipse((x-r,y-r,x+r,y+r),fill=colours.get(i,'#dce1e7'))
    panel = Image.new('RGB',(max(im.width,510),im.height+60),'white')
    panel.paste(im,(0,60))
    labels = ImageDraw.Draw(panel)
    labels.text((12,8),'Trim repeats',font=_font(18),fill='#173448')
    labels.text((12,32),'Teal and orange alternate units. Pink marks shared stations.',
                font=_font(14),fill='#405567')
    return panel
