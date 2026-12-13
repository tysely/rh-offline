"""Shared helpers for physical inspection: loading boards and sources, the source-to-board fit, symmetry maps,
and true-size drawing. Units are mm; board frame origin top-left, y down (as in final_stones.csv)."""
import csv
import json
import os
import re

import numpy as np
from scipy.spatial import cKDTree

HOLE = 3.1          # hole diameter (fixed)
MIN_D = 3.9         # minimum centre-to-centre distance (mm)
LINK = 4.7          # two stones closer than this "touch" visually (bridge <= 1.6 mm)
WHITE = 2.6         # a point farther than this from every stone centre is white space wider than a bridge
SRC_WHITE = 2.5     # an island where the source is white too (nearest source stone >= this) is designed, not a defect
PITCH = 4.1         # standard centre-to-centre spacing (bridge 1.0 mm + hole 3.1; AGENTS.md bridge rule)


def load_board(path):
    """board stones: final_stones_by_part.csv (part,x_mm,y_mm), final_stones.csv (x_mm,y_mm), .npy, or .svg.
    Returns (P (N,2) float, parts (N,) str)."""
    if path.endswith('.npy'):
        P = np.load(path); return P, np.array(['STONE'] * len(P))
    if path.endswith('.svg'):
        txt = open(path, encoding='utf-8').read()
        pts = [(float(a), float(b)) for a, b in re.findall(r'<circle[^>]*?cx="([-\d.]+)"[^>]*?cy="([-\d.]+)"', txt)]
        P = np.array(pts); return P, np.array(['STONE'] * len(P))
    rows = list(csv.reader(open(path, encoding='utf-8')))
    head = [h.strip().lower() for h in rows[0]]
    if 'part' in head:
        ip, ix, iy = head.index('part'), head.index('x_mm'), head.index('y_mm')
        parts = np.array([r[ip] for r in rows[1:]]); P = np.array([[float(r[ix]), float(r[iy])] for r in rows[1:]])
    else:
        P = np.array([[float(r[0]), float(r[1])] for r in rows[1:]]); parts = np.array(['STONE'] * len(P))
    return P, parts


def load_source(path):
    """source stone centres (mm, source frame): .npy (N,2), .csv (x,y with header), or .svg"""
    if path.endswith('.npy'):
        return np.load(path)
    return load_board(path)[0]


def apply_fit(S, fit, base=None):
    """source -> board. fit.json forms:
       {"scale": s, "matrix": [[a,b],[c,d]], "src_origin": [x,y], "board_origin": [x,y]}  board = M((S-o)s) + b
       {"scale": s, "offset": [dx, dy]}                                                    board = S*s + offset
       {"source_on_board": "file.npy"}                                                     already on the board
    base: the folder holding fit.json. A relative source_on_board path that does not exist from the working directory
    is resolved against it (the opus design folders write it relative to the design folder)."""
    if 'source_on_board' in fit:
        p = fit['source_on_board']
        if base and not os.path.isabs(p) and not os.path.exists(p): p = os.path.join(base, p)
        return np.load(p)
    s = float(fit['scale'])
    if 'offset' in fit:
        return S * s + np.array(fit['offset'], float)
    M = np.array(fit.get('matrix', [[1, 0], [0, 1]]), float)
    o = np.array(fit.get('src_origin', [0, 0]), float); b = np.array(fit.get('board_origin', [0, 0]), float)
    return ((S - o) * s) @ M.T + b


def sym_map(kind, centre):
    """the declared symmetry as a point map (None for no symmetry)"""
    c = np.asarray(centre, float)
    if kind in (None, '', 'none'):
        return None
    if kind == 'rot180':
        return lambda P: 2 * c - P
    if kind == 'mirror-x':        # mirror about the vertical line x = c[0]
        return lambda P: np.c_[2 * c[0] - P[..., 0], P[..., 1]] if np.ndim(P) == 2 else np.array([2 * c[0] - P[0], P[1]])
    if kind == 'mirror-y':        # mirror about the horizontal line y = c[1]
        return lambda P: np.c_[P[..., 0], 2 * c[1] - P[..., 1]] if np.ndim(P) == 2 else np.array([P[0], 2 * c[1] - P[1]])
    raise ValueError('symmetry must be none, rot180, mirror-x or mirror-y')


def draw_true(P, box, px, colours=None, bg='white', hole=HOLE):
    """stones drawn at hole size `hole` (default the TRUE 3.1 mm) inside box (x0,y0,x1,y1) at px pixels per mm.
    For the source shown beside a board, pass hole = 3.1 * scale: the source shrunk as a picture (true 3.1 mm holes
    at board scale overlap into a solid mass and hide the pattern)."""
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = box
    im = Image.new('RGB', (max(1, int((x1 - x0) * px)), max(1, int((y1 - y0) * px))), bg); d = ImageDraw.Draw(im)
    r = hole / 2 * px
    for i, (x, y) in enumerate(P):
        X, Y = (x - x0) * px, (y - y0) * px
        if -r < X < im.width + r and -r < Y < im.height + r:
            d.ellipse([X - r, Y - r, X + r, Y + r], fill=(colours[i] if colours is not None else (25, 25, 25)))
    return im


def read_json(path, default=None):
    return json.load(open(path, encoding='utf-8')) if os.path.exists(path) else default
