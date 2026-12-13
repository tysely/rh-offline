"""F6 density (BUILD_RECORD_SPEC.md 3.4): INFO only, no threshold, no FLAG.

For each `intended_matches` entry of the record (regions the builder means to read alike), count the board stones in a
10 mm circle (radius 5 mm, the owner's measure, SPEC_F5_F6_F9 F6) centred on every stone of each region; take each
region's median and report the ratio smallest / largest. Parts named in `deviations` are skipped. No owner verdict on a
board whose record declared the match before the verdict exists yet, so no threshold is frozen (it will be set by the
SPEC_F1_F4 0.5 rule when one does)."""
import fnmatch

import numpy as np
from scipy.spatial import cKDTree

R10 = 5.0


def _expand(patterns, names):
    out = []
    for p in patterns:
        out += [n for n in names if fnmatch.fnmatchcase(n, p) and n not in out]
    return out


def run(ctx, rec):
    out = []
    names = list(rec['parts'])
    skip = set()
    for dv in rec.get('deviations') or []:
        skip |= set(_expand(dv.get('parts') or [], names))
    for m in rec.get('intended_matches') or []:
        if m.get('measure', 'stones_per_10mm') != 'stones_per_10mm':
            continue
        meds = {}
        for pat in m['regions']:
            parts = [n for n in _expand([pat], names) if n not in skip]
            idx = np.concatenate([ctx.part_idx(n) for n in parts]) if parts else np.zeros(0, int)
            if not len(idx):
                continue
            cnt = np.array([len(x) for x in ctx.tb.query_ball_point(ctx.P[idx], R10)])
            meds[pat] = float(np.median(cnt))
        r = {'fp': 'F6', 'region': ' ~ '.join(m['regions']), 'part': ' ~ '.join(m['regions']), 'centre_mm': None,
             'radius_mm': None, 'value': None, 'source_value': None, 'threshold': None, 'status': 'NA', 'auto': False,
             'note': '', 'medians': meds}
        if len(meds) >= 2 and max(meds.values()) > 0:
            r['value'] = round(min(meds.values()) / max(meds.values()), 3)
            r['status'] = 'INFO'
            r['note'] = 'stones per 10 mm circle, median per region: %s; ratio smallest/largest %.2f (information, no threshold)' % (
                ', '.join('%s %.1f' % kv for kv in meds.items()), r['value'])
        else:
            r['note'] = 'fewer than two declared regions found stones'
        out.append(r)
    return out
