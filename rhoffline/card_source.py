"""Catalogue card (JPEG or PNG, light or dark panel) -> stone centres with a colour class.

No count target is assumed: any printed total on the card is only compared afterwards.

  ink = 255 - min(R, G, B)   every coloured dot reads as ink, the white panel reads as 0
  dark panels use positive contrast above the background in each channel
  panel: largest connected near-white or neutral dark region, eroded
  detector A: 4x bicubic, disk matched filter, peaks >= 0.62 pitch apart, ink-weighted centroid, duplicate merge
  detector B: distance-transform peaks of the thresholded ink (independent; used only to flag disagreements)
  colour classes: k-means on the dot cores' RGB, k chosen by separation (1-3 classes), named by hue
The JPEG is decoded once to a lossless PNG on the same pixel grid (full-card px map 1:1).
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def open_card(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def find_panel(rgb, margin=6):
    """Return the dominant panel's bounding box and full-card mask."""
    lo, hi = rgb.min(axis=2), rgb.max(axis=2)
    largest = 0
    region = None
    for mask in (lo > 225, (hi < 100) & (hi - lo < 30)):
        lab, n = ndi.label(mask)
        if not n:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        k = int(sizes.argmax())
        if sizes[k] > largest:
            largest = sizes[k]
            region = lab == k + 1
    if region is None:
        raise ValueError('no light or dark panel found, specify a crop')
    region = ndi.binary_fill_holes(region)
    if margin:
        region = ndi.binary_erosion(region, iterations=margin)
    if not region.any():
        raise ValueError('panel too small, specify a crop')
    yy, xx = np.nonzero(region)
    return [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1], region


def _pitch_guess(ink, mask):
    """median nearest-neighbour distance of coarse ink blobs (one pass, threshold 50 %)"""
    lab, n = ndi.label((ink > 128) & mask)
    if n < 10:
        raise ValueError('fewer than ten dots found on the panel')
    c = np.array(ndi.center_of_mass(ink > 128, lab, range(1, n + 1)))
    d = cKDTree(c).query(c, k=2)[0][:, 1]
    return float(np.median(d))


def _detect_a(ink, pitch, up=4):
    big = ndi.zoom(ink, up, order=3)
    r = 0.33 * pitch                     # dot radius ~ a third of the pitch on these cards
    rr = int(np.ceil(1.6 * r * up))
    yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
    disk = (np.hypot(xx, yy) <= r * up).astype(float)
    kern = (disk - disk.mean()) / disk.sum()
    resp = ndi.correlate(big, kern, mode='nearest')
    size = int(round(0.62 * pitch * up)) | 1
    peaks = (resp == ndi.maximum_filter(resp, size=size)) & (resp > 0.33 * np.percentile(resp, 99.7))
    y, x = np.nonzero(peaks)
    return np.c_[(x + .5) / up, (y + .5) / up], resp[y, x]


def _refine(ink, pts, r):
    pad = 12
    ink = np.pad(ink, pad)
    out = []
    w0 = int(np.ceil(r)) + 2
    for x, y in pts + pad:
        x0, y0 = int(np.floor(x)) - w0, int(np.floor(y)) - w0
        patch = ink[y0:y0 + 2 * w0 + 1, x0:x0 + 2 * w0 + 1]
        gy, gx = np.mgrid[y0:y0 + 2 * w0 + 1, x0:x0 + 2 * w0 + 1] + .5
        w = patch * (np.hypot(gx - x, gy - y) <= r)
        out.append(((w * gx).sum() / w.sum(), (w * gy).sum() / w.sum()) if w.sum() > 0 else (x, y))
    return np.array(out) - pad


def _detect_b(ink, mask):
    m = (ink > 128) & mask
    dist = ndi.distance_transform_edt(m)
    pk = (dist == ndi.maximum_filter(dist, size=3)) & (dist >= 1.0)
    lab, n = ndi.label(pk)
    if n == 0:
        return np.zeros((0, 2))
    return np.array(ndi.center_of_mass(pk, lab, range(1, n + 1)))[:, ::-1] + .5


def _colours(rgb, pts):
    """k-means (k <= 3) on core colours; returns labels and named classes"""
    cores = []
    for x, y in pts:
        xi, yi = int(x), int(y)
        cores.append(rgb[yi - 1:yi + 2, xi - 1:xi + 2].reshape(-1, 3).mean(0))
    C = np.array(cores)
    best = (np.zeros(len(C), int), C.mean(0, keepdims=True))
    for k in (2, 3):
        rng = np.random.default_rng(0)
        cent = C[rng.choice(len(C), k, replace=False)]
        for _ in range(30):
            lab = np.argmin(((C[:, None] - cent[None]) ** 2).sum(2), 1)
            cent = np.array([C[lab == j].mean(0) if np.any(lab == j) else cent[j] for j in range(k)])
        sep = min(np.linalg.norm(cent[a] - cent[b]) for a in range(k) for b in range(a + 1, k))
        if sep > 60 and min(np.bincount(lab, minlength=k)) > 0.01 * len(C):
            best = (lab, cent)
    lab, cent = best
    names = []
    for c in cent:
        r, g, b = c
        if max(c) - min(c) < 45:
            names.append('dark' if c.mean() < 140 else 'light')
        elif r >= g and r >= b:
            names.append('red')
        elif g >= b:
            names.append('green')
        else:
            names.append('blue')
    # unique names
    seen = {}
    for i, n in enumerate(names):
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[i] = f'{n}{seen[n]}'
    hexes = ['#%02x%02x%02x' % tuple(int(v) for v in c) for c in cent]
    return [names[i] for i in lab], dict(zip(names, hexes))


def recover(card, crop=None):
    image = open_card(card)
    rgb = np.asarray(image, float)
    if crop is None:
        box, region = find_panel(rgb)
    else:
        box = list(crop)
        region = np.zeros(rgb.shape[:2], bool)
        region[box[1]:box[3], box[0]:box[2]] = True
    if not region.any():
        raise ValueError('empty panel crop')
    background = np.median(rgb[region], axis=0)
    dark = background.max() < 100
    if dark:
        ink = np.maximum(0, ((rgb - background) * (255 / (255 - background))).max(axis=2))
    else:
        ink = 255.0 - rgb.min(axis=2)
    ink[~region] = 0
    L, T, R, B = box
    sub, msk = ink[T:B, L:R], region[T:B, L:R]
    pitch0 = _pitch_guess(sub, msk)
    pts, strength = _detect_a(sub, pitch0)
    inside = msk[np.clip(pts[:, 1].astype(int), 0, msk.shape[0] - 1), np.clip(pts[:, 0].astype(int), 0, msk.shape[1] - 1)]
    keep = inside & (sub[np.clip(pts[:, 1].astype(int), 0, sub.shape[0] - 1),
                         np.clip(pts[:, 0].astype(int), 0, sub.shape[1] - 1)] > 60)
    pts, strength = _refine(sub, pts[keep], 0.27 * pitch0 + 0.0), strength[keep]
    order = np.argsort(-strength)
    taken = np.zeros(len(pts), bool)
    kept = []
    t0 = cKDTree(pts)
    for i in order:
        if taken[i]:
            continue
        for j in t0.query_ball_point(pts[i], 0.4 * pitch0):
            taken[j] = True
        kept.append(i)
    kept = np.sort(kept)
    pts, strength = pts[kept], strength[kept]
    tree = cKDTree(pts)
    nn = tree.query(pts, k=2)[0][:, 1]
    pitch = float(np.median(nn))
    other = _detect_b(sub, msk)
    d_ab = cKDTree(other).query(pts)[0] if len(other) else np.full(len(pts), np.inf)
    d_ba, nearest = tree.query(other)
    votes = np.bincount(nearest[d_ba <= .5 * pitch], minlength=len(pts))
    issues = []
    for i in np.flatnonzero(votes != 1):
        issues.append({'kind': f'{votes[i]} detector B peaks assigned to centre',
                       'xy': (pts[i] + [L, T]).round(2).tolist()})
    for i in np.flatnonzero(nn < .72 * pitch):
        j = tree.query(pts[i], k=2)[1][1]
        if i < j:
            issues.append({'kind': 'close pair (< 0.72 pitch)', 'xy': ((pts[i] + pts[j]) / 2 + [L, T]).round(2).tolist()})
    for i in np.flatnonzero(strength < .45 * np.median(strength)):
        issues.append({'kind': 'weak response', 'xy': (pts[i] + [L, T]).round(2).tolist()})
    for xy in other[d_ba > .5 * pitch]:
        issues.append({'kind': 'detector B dot with no centre', 'xy': (xy + [L, T]).round(2).tolist()})
    full = pts + [L, T]
    colours, palette = _colours(rgb, full)
    ink_area = sub[msk]
    pk = np.percentile(ink_area[ink_area > 12], 95) if np.any(ink_area > 12) else 1.0
    clean = sub.copy()
    clean[clean < 12] = 0
    dot_diam = float(2 * np.sqrt(clean.sum() / pk / max(len(full), 1) / np.pi))
    rows = [{'id': f's{k:05d}', 'x_px': round(float(x), 3), 'y_px': round(float(y), 3), 'colour': c,
             'response': round(float(s), 2), 'detB_dist_px': round(float(d), 3)}
            for k, ((x, y), c, s, d) in enumerate(zip(full, colours, strength, d_ab))]
    info = {'panel_ltrb_px': box, 'count': len(rows), 'pitch_median_px': pitch,
            'nn_px_percentiles_1_5_50_95_99': np.percentile(nn, [1, 5, 50, 95, 99]).round(3).tolist(),
            'colour_counts': {c: colours.count(c) for c in palette}, 'palette': palette,
            'detector_b_count': int(len(other)), 'detector_b_unmatched': int(np.sum(d_ba > .5 * pitch)),
            'equivalent_dot_diameter_px': dot_diam, 'issues': issues}
    info['panel_polarity'] = 'dark' if dark else 'light'
    return image, rows, info


def write_source(out, image, rows, info, card, printed=None):
    """source_centres.csv, source.svg (one circle per stone, groups by colour, panel origin), overlay, enlarged, recovery.json"""
    import csv
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'source_centres.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    L, T, R, B = info['panel_ltrb_px']
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{R - L}px" height="{B - T}px" viewBox="0 0 {R - L} {B - T}">',
             f'<title>recovered stone centres (pixel space; add panel origin {L},{T} for full-card px)</title>']
    if info.get('panel_polarity') == 'dark':
        lines.append('<style>svg { background-color: #393a3c }</style>')
    for name, hexv in info['palette'].items():
        lines.append(f'<g id="{name}" fill="{hexv}">')
        for r in rows:
            if r['colour'] == name:
                lines.append(f'<circle id="{r["id"]}" cx="{r["x_px"] - L:.3f}" cy="{r["y_px"] - T:.3f}" '
                             f'r="{info["equivalent_dot_diameter_px"] / 2:.3f}"/>')
        lines.append('</g>')
    (out / 'source.svg').write_text('\n'.join(lines + ['</svg>', '']))
    pan = image.crop((L, T, R, B))
    big = pan.resize((pan.width * 2, pan.height * 2), Image.Resampling.LANCZOS)
    marked = big.copy()
    d = ImageDraw.Draw(marked)
    ring = {n: c for n, c in zip(info['palette'], ['#00c853', '#00b7ff', '#ff9100'])}
    for r in rows:
        X, Y = 2 * (r['x_px'] - L), 2 * (r['y_px'] - T)
        d.ellipse((X - 2.6, Y - 2.6, X + 2.6, Y + 2.6), outline=ring[r['colour']], width=1)
    for iss in info['issues']:
        X, Y = 2 * (iss['xy'][0] - L), 2 * (iss['xy'][1] - T)
        d.ellipse((X - 8, Y - 8, X + 8, Y + 8), outline='#ff1744', width=2)
    ov = Image.new('RGB', (big.width * 2 + 24, big.height + 40), 'white')
    ov.paste(big, (0, 40))
    ov.paste(marked, (big.width + 24, 40))
    dd = ImageDraw.Draw(ov)
    dd.text((10, 10), f'Original card {Path(card).name}, panel {info["panel_ltrb_px"]} px, 2x', fill='black')
    legend = ', '.join(f'{ring[n]} ring = {n}' for n in info['palette'])
    dd.text((big.width + 34, 10), f'{len(rows)} recovered centres' + (f' (printed {printed})' if printed else '') +
            f'; {legend}; red circles = review locations', fill='black')
    ov.save(out / 'overlay.png')
    pan.resize((pan.width * 4, pan.height * 4), Image.Resampling.LANCZOS).save(out / 'enlarged.png')
    info = dict(info, card=str(card), printed_count=printed,
                printed_count_agrees=(printed == len(rows)) if printed else None)
    (out / 'recovery.json').write_text(json.dumps(info, indent=1))
    return info
