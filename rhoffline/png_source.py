"""Recover bright stone centres from a dark catalogue panel, in full-card pixels."""

import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def open_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def panel(rgb, crop=None):
    """Find the largest neutral dark panel. Round corners stay masked."""
    h, w = rgb.shape[:2]
    if crop is None:
        neutral = (np.ptp(rgb, axis=2) <= 24) & (rgb.mean(2) < 155)
        connected, _ = ndi.label(ndi.binary_closing(neutral, iterations=2))
        sizes = np.bincount(connected.ravel())
        sizes[0] = 0
        if sizes.max() < w * h * .15:
            raise ValueError('No dark neutral panel found. Supply --crop LEFT TOP RIGHT BOTTOM.')
        yy, xx = np.where(connected == sizes.argmax())
        crop = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
    left, top, right, bottom = crop
    if not (0 <= left < right <= w and 0 <= top < bottom <= h and min(right-left, bottom-top) >= 11):
        raise ValueError('Crop must be inside the full image and at least 11 pixels on each side.')
    rgb = rgb[top:bottom, left:right]
    neutral = (np.ptp(rgb, axis=2) <= 24) & (rgb.mean(2) < 155)
    labels, _ = ndi.label(ndi.binary_closing(np.pad(neutral, 2, mode='edge'), iterations=2)[2:-2, 2:-2])
    sizes = np.bincount(labels.ravel(), minlength=2)
    sizes[0] = 0
    if not sizes.max():
        raise ValueError('Crop contains no dark neutral panel.')
    mask = ndi.binary_fill_holes(labels == sizes.argmax())
    return list(crop), rgb, mask


def maxima(contrast, rgb, mask, order):
    """Sample the reconstructed luminance surface, then refine each peak locally."""
    zoom = 4
    up = ndi.zoom(contrast, zoom, order=order)
    noise = 1.4826 * np.median(np.abs(contrast[mask] - np.median(contrast[mask])))
    threshold = max(18.0, 8 * noise, 0.24 * np.percentile(contrast[mask], 99))
    y, x = np.where((up == ndi.maximum_filter(up, size=5)) & (up >= threshold))
    peaks = up[y, x]
    y_edge, x_edge = np.array(contrast.shape) - 1
    uy, ux = np.array(up.shape) - 1
    iy, ix = np.rint(y * y_edge / uy).astype(int), np.rint(x * x_edge / ux).astype(int)
    keep = mask[iy, ix] & (np.ptp(rgb[iy, ix], axis=1) <= 24)
    # Quadratic peak position within half an oversampled cell.
    centre = up[y, x]
    def offset(lo, hi):
        curvature = 2 * centre - lo - hi
        return np.clip(np.divide(hi - lo, 2 * curvature, out=np.zeros_like(lo), where=curvature > 0), -.5, .5)
    dy = offset(up[np.maximum(y-1, 0), x], up[np.minimum(y+1, uy), x])
    dx = offset(up[y, np.maximum(x-1, 0)], up[y, np.minimum(x+1, ux)])
    coords = np.c_[(x + dx) * x_edge / ux + .5, (y + dy) * y_edge / uy + .5]
    return coords[keep], peaks[keep], coords[~keep]


def resolved_blobs(contrast, pixels, mask):
    """Use bright-component centroids when a dot spans several native pixels."""
    valid = mask & (np.ptp(pixels, axis=2) <= 24)
    bright = .63 * np.percentile(contrast[valid], 99)
    labels, count = ndi.label((contrast >= bright) & valid)
    areas = np.bincount(labels.ravel())[1:]
    if not count or np.median(areas) < 7:
        return None
    median = float(np.median(areas))
    ids = np.flatnonzero(areas >= max(2, int(median * .22))) + 1
    centres = np.array(ndi.center_of_mass(np.maximum(contrast, 0), labels, ids))[:, ::-1] + .5
    peaks = np.asarray(ndi.maximum(contrast, labels, ids))
    ambiguous = centres[areas[ids - 1] > 1.75 * median]
    rejected_ids = np.setdiff1d(np.arange(1, count + 1), ids, assume_unique=True)
    rejected = np.array(ndi.center_of_mass(np.maximum(contrast, 0), labels, rejected_ids)).reshape(-1, 2)[:, ::-1] + .5
    return centres, peaks, ambiguous, rejected


def recover(card, crop=None):
    image = open_rgb(card)
    rgb = np.asarray(image, dtype=float)
    box, pixels, mask = panel(rgb, crop)
    luminance = pixels.mean(2)
    # Low percentile rejects the bright dots while tracking gradual background changes.
    contrast = luminance - ndi.percentile_filter(luminance, 35, size=11)
    blob = resolved_blobs(contrast, pixels, mask)
    origin = np.array(box[:2])
    if blob is None:
        points, peaks, rejected = maxima(contrast, pixels, mask, 3)
        other, _, _ = maxima(contrast, pixels, mask, 5)
        possible_merges = []
    else:
        points, peaks, possible_merges, rejected = blob
        other = points.copy()
    if len(points) < 2:
        raise ValueError('Fewer than two supported stone centres in the crop.')
    points += origin
    other += origin
    rejected += origin
    tree = cKDTree(points)
    nn = tree.query(points, k=2)[0][:, 1]
    pitch = float(np.median(nn))
    issues = [{'kind': 'inspect possible merged bright components', 'xy': (xy + origin).tolist()}
              for xy in possible_merges]
    for i, j in sorted(tree.query_pairs(.85 * pitch)):
        issues.append({'kind': 'inspect possible split or close pair', 'xy': ((points[i]+points[j])/2).tolist()})
    if len(other):
        for xy in other[tree.query(other)[0] > .32 * pitch]:
            issues.append({'kind': 'possible missing dot or interpolation artifact', 'xy': xy.tolist()})
        other_dist = cKDTree(other).query(points)[0]
    else:
        other_dist = np.full(len(points), np.inf)
    for i in np.flatnonzero((peaks < .68 * np.median(peaks)) | (other_dist > .32 * pitch)):
        issues.append({'kind': 'weak peak or possible false split', 'xy': points[i].tolist()})
    # Nearby lobes below the detector threshold can be flagged by a supplied local
    # review record. Neither this nor the alternate interpolator can mint a stone.
    records = {}
    for p, peak in zip(points, peaks):
        x, y = np.floor(p).astype(int)
        sid = f'p{y:05d}-{x:05d}'
        if sid in records:
            sid += f'-{round(p[0]*100):d}-{round(p[1]*100):d}'
        records[sid] = {'id': sid, 'xy': np.round(p, 4).tolist(), 'peak': round(float(peak), 2)}
    return image, box, records, issues, pitch, rejected


def apply_edits(records, issues, edits, image):
    """Apply evidence-bound edits to stable full-card IDs."""
    result = records.copy()
    size = image.size
    grey = np.array(image.convert('L'), dtype=float) if edits.get('edits') else None
    resolved = set(edits.get('resolved_issues', []))
    issues = [issue for i, issue in enumerate(issues) if i not in resolved]
    for edit in edits.get('edits', []):
        action, sid = edit['action'], edit['id']
        if action not in ('remove', 'move', 'add', 'unresolved'):
            raise ValueError(f'Unknown correction action {action!r}')
        if not str(edit.get('reason', '')).strip():
            raise ValueError(f'Correction {sid} requires a reason tied to the original pixels.')
        if action in ('remove', 'move') and sid not in result:
            raise ValueError(f'Correction refers to unknown stone {sid!r}')
        if action == 'remove':
            del result[sid]
            continue
        xy = list(map(float, edit['xy']))
        if not (0 <= xy[0] < size[0] and 0 <= xy[1] < size[1]):
            raise ValueError(f'Correction {sid} is outside Picture A.')
        if action == 'unresolved':
            issues.append({'kind': edit['reason'], 'xy': xy, 'id': sid})
        else:
            if action == 'add' and (sid in result or not sid.startswith('manual-')):
                raise ValueError(f'Added ID must start with manual- and be unique: {sid!r}')
            x, y = map(int, xy)
            patch = grey[max(0, y-3):y+4, max(0, x-3):x+4]
            local = grey[max(0, y-1):y+2, max(0, x-1):x+2]
            support = float(local.max() - np.percentile(patch, 35))
            if support < 18:
                raise ValueError(f'Correction {sid} has no local bright-pixel support. Save an unresolved location.')
            result[sid] = {'id': sid, 'xy': xy, 'reason': edit['reason'], 'action': action,
                           'local_contrast': round(support, 2)}
    return result, issues


def compare_crop(full, reference):
    """Independently register a reference crop by integer translation."""
    a, b = [np.asarray(im.convert('L'), float) for im in (full, reference)]
    if np.any(np.array(b.shape) > a.shape) or min(b.shape) < 12:
        raise ValueError('Reference crop must fit the full image at its original scale.')
    inset = min(20, min(b.shape) // 5)
    kernel = b[inset:-inset, inset:-inset]
    centred = kernel - kernel.mean()
    heat = fftconvolve(a, centred[::-1, ::-1], mode='valid')
    inside = heat[inset:inset + a.shape[0]-b.shape[0]+1, inset:inset + a.shape[1]-b.shape[1]+1]
    y, x = np.unravel_index(inside.argmax(), inside.shape)
    aligned = np.asarray(full)[y:y+b.shape[0], x:x+b.shape[1]].astype(float)
    ref = np.asarray(reference, float)
    return {'reference_origin_in_full_card_px': [int(x), int(y)],
            'reference_size_px': list(reference.size), 'equal_pixel_fraction': float(np.mean(np.all(aligned == ref, 2))),
            'mean_absolute_channel_error': float(np.abs(aligned - ref).mean())}


def write_source_svg(path, records, box, radius, *, mm_per_px=None, name='catalogue PNG'):
    left, top, right, bottom = box
    scale = mm_per_px if mm_per_px is not None else 1.0
    unit = 'mm' if mm_per_px is not None else 'px'
    w, h = (right-left)*scale, (bottom-top)*scale
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.6f}{unit}" height="{h:.6f}{unit}" viewBox="0 0 {w:.6f} {h:.6f}">',
             f'<title>{escape(name)}</title>', '<g fill="#111111">']
    for sid, row in records.items():
        x, y = (np.asarray(row['xy']) - [left, top]) * scale
        lines.append(f'<circle id={quoteattr(sid)} cx="{x:.6f}" cy="{y:.6f}" r="{radius:.6f}"/>')
    Path(path).write_text('\n'.join(lines + ['</g>', '</svg>', '']), encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
