"""Independent audit of a built board: physical rules, copies, ownership and every named change.

The audit measures the emitted coordinates and recipe independently of the builder's placement checks.
It never approves a board: only the owner's eye does (AGENTS.md).
"""
import numpy as np
from scipy.spatial import cKDTree

from . import config


def audit(result, reading):
    P = np.asarray(result['stones'], float).reshape(-1, 2)
    parts = np.asarray(result['parts'])
    W, H = result['fit']['board']
    out = {'stones': int(len(P)), 'source_stones': int(reading['checks']['stones']),
           'scale': result['fit']['scale'], 'rotation': result['fit']['rotation'], 'spacing_pairs': []}
    hard = []
    if len(P) >= 2:
        tree = cKDTree(P)
        d, _ = tree.query(P, k=2)
        nn = d[:, 1]
        out['min_centre'] = float(nn.min())
        out['min_bridge'] = float(nn.min() - config.HOLE)
        sub_gate = tree.query_pairs(config.GATE_FLOOR - 1e-9)
        sub_floor = tree.query_pairs(result.get('floor', config.FLOOR) - 1e-6)
        dup = tree.query_pairs(0.01)
        out['pairs_below_gate_floor'] = len(sub_gate)
        out['pairs_below_build_floor'] = len(sub_floor)
        out['duplicates'] = len(dup)
        for i, j in sorted(sub_gate | sub_floor):
            distance = float(np.linalg.norm(P[i] - P[j]))
            out['spacing_pairs'].append({
                'stone_indices': [i, j], 'parts': [str(parts[i]), str(parts[j])],
                'centres_mm': P[[i, j]].tolist(), 'distance_mm': distance,
                'bridge_mm': distance - config.HOLE, 'below_gate_floor': (i, j) in sub_gate,
                'below_build_floor': (i, j) in sub_floor,
            })
        out['spacing_pairs'].sort(key=lambda pair: pair['distance_mm'])
        if sub_gate:
            hard.append(f'{len(sub_gate)} pairs closer than the gate floor {config.GATE_FLOOR} mm')
        if dup:
            hard.append(f'{len(dup)} duplicate stones')
        bridge = nn - config.HOLE
        bands = {
            'below_0.8 (not manufacturable)': int(np.sum(bridge < config.GATE_FLOOR - config.HOLE - 1e-9)),
            '0.8-0.9 (gate floor, below standard)': int(np.sum((bridge >= 0.8 - 1e-9) & (bridge < 0.9))),
            '0.9-1.2 (accepted)': int(np.sum((bridge >= 0.9) & (bridge <= 1.2))),
            '1.2-1.3 (shown for confirmation)': int(np.sum((bridge > 1.2) & (bridge <= 1.3))),
            'over_1.3 (visible deviation or designed white)': int(np.sum(bridge > 1.3)),
        }
        out['nearest_bridge_bands'] = bands
        lone = np.sum(nn > config.LINK)
        out['stones_with_no_touching_neighbour'] = int(lone)
    r = config.RADIUS
    outside = np.sum((P[:, 0] < r) | (P[:, 0] > W - r) | (P[:, 1] < r) | (P[:, 1] > H - r)) if len(P) else 0
    out['outside_board'] = int(outside)
    if outside:
        hard.append(f'{outside} holes outside the usable board')
    if len(P):
        lo, hi = P.min(0) - r, P.max(0) + r
        out['hole_extent'] = [float(hi[0] - lo[0]), float(hi[1] - lo[1])]
    # copies: every declared copy must equal its master under the transform
    info = result['part_info']
    copy_rows = []
    for part, spec in info.items():
        if 'copy_of' not in spec:
            continue
        m = P[parts == spec['copy_of']]
        c = P[parts == part]
        if len(m) != len(c):
            copy_rows.append((part, spec['copy_of'], len(m), len(c), None))
            hard.append(f'copy {part} has {len(c)} stones, master {spec["copy_of"]} has {len(m)}')
            continue
        if not len(m):
            continue
        T = np.asarray(spec['transform'], float)
        Y = m @ T[:, :2].T + T[:, 2]
        # the transform maps the master's board stones onto the copy
        dd = cKDTree(c).query(Y)[0]
        copy_rows.append((part, spec['copy_of'], len(m), len(c), float(dd.max())))
        if dd.max() > 0.05:
            hard.append(f'copy {part} deviates {dd.max():.3f} mm from its master {spec["copy_of"]}')
    out['copies_checked'] = len(copy_rows)
    out['copy_max_deviation'] = max([r[4] for r in copy_rows if r[4] is not None], default=0.0)
    # ownership: every source stone owned exactly once (checked again here)
    own = reading['ownership']
    out['ownership_exact'] = len(own) == reading['checks']['stones'] and all(o is not None for o in own)
    if not out['ownership_exact']:
        hard.append('source ownership is not exact')
    # named changes
    named = []
    for sid, row in result['report'].items():
        for n in row['notes']:
            named.append({'structure': sid, 'change': n})
    out['named_changes'] = named
    by_kind = {}
    for sid, row in result['report'].items():
        k = row['kind']
        a = by_kind.setdefault(k, {'structures': 0, 'source_stones': 0, 'board_stones': 0})
        a['structures'] += 1
        a['source_stones'] += row['source_stones'] * row['copies']
        a['board_stones'] += row['board_stones']
    out['by_kind'] = by_kind
    lost = [sid for sid, row in result['report'].items() if row['board_stones'] == 0]
    out['structures_with_no_stones'] = lost
    out['hard_failures'] = hard
    out['verdict'] = 'NOT DELIVERABLE (hard failure)' if hard else \
        'PHYSICALLY LEGAL - needs the mandatory tile inspection and the owner\'s review; not accepted'
    return out
