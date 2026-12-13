"""The plan half of the recipe: board fit and one decision per structure.

Defaults follow the accepted boards: the layout scales to the board, stone size and pitch never do; counts are
re-solved per structure (stations along a course, rows across a band, rings in a unit). Every default is a
visible field that a person may change; changing a field and rebuilding is the only way to change the board.
"""
import numpy as np

from . import config
from .geom import similarity

UNIT_SIZES = ('true', 'layout')
BAND_ROWS = ('auto', 'all', 'source')


def fit(src_points, board='small', scale=None, rotation=None, margin=1.5):
    """Similarity source -> board that fits the whole design (centres + hole) inside the usable board."""
    W, H = config.BOARDS[board] if isinstance(board, str) else board
    lo, hi = src_points.min(0), src_points.max(0)
    w, h = hi - lo
    avail_w, avail_h = W - config.HOLE - 2 * margin, H - config.HOLE - 2 * margin
    options = []
    for rot in ((0, 90) if rotation is None else (rotation,)):
        ww, hh = (w, h) if rot in (0, 180) else (h, w)
        s = min(avail_w / ww, avail_h / hh)
        options.append((s, rot))
    s_best, rot = max(options)
    s = float(scale) if scale else float(s_best)
    M = similarity(s, np.radians(rot), (lo + hi) / 2, (W / 2, H / 2))
    return {'board': [W, H], 'scale': s, 'rotation': rot, 'matrix': M.tolist(), 'max_scale': float(s_best)}


def defaults(reading, board='small'):
    pitch_src = reading['pitch']
    g = {'board': board, 'scale': None, 'rotation': None, 'floor': config.FLOOR, 'pitch': config.PITCH,
         'band_max_widen': 1.5}
    per = {}
    for cls in reading['classes']:
        for s in cls['structures']:
            p = {'action': 'build'}
            if s['kind'] == 'unit':
                p['size'] = 'true'
            elif s['kind'] == 'region':
                bridge = s.get('spacing', pitch_src) - reading['hole']
                p['gap'] = float(np.clip(config.HOLE + bridge, config.FILL_BAND[0], config.FILL_BAND[1]))
                p['construction'] = s['construction']
                if s['construction'] == 'flow_rows':
                    # the builder floor by default (owner 2026-11-24: "Default back to 4.0"); a recipe may lower it
                    # to the gate floor 3.9 under the ruling of 2026-10-25 (fills may spread within 3.9-4.2)
                    p['floor'] = config.FLOOR
            elif s['kind'] == 'band':
                p['rows'] = 'auto'
            per[s['id']] = p
    return {'global': g, 'structures': per}


def fit_from_plan(reading, plan, src_points):
    g = plan['global']
    return fit(src_points, g.get('board', 'small'), g.get('scale'), g.get('rotation'))
