"""RH Offline: contract tests on synthetic designs (no catalogue needed).

Physical rules are contract: every board must keep the floor, stay inside the board, stamp copies exactly and own
every source stone exactly once.
"""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from rhoffline import audit as AU, build as BU, config, geom as G, plan as PL
from rhoffline.read import courses as C, reading as RD, repeats as RP
from rhoffline.source import Source, verify


def _line(p0, p1, step):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = int(round(np.hypot(*(p1 - p0)) / step))
    return p0 + np.outer(np.linspace(0, 1, n + 1), p1 - p0)


def _ring(c, r, step):
    n = max(6, int(round(2 * np.pi * r / step)))
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]


def _flower(c, step=4.3):
    """a ring of 18 with an inner ring and a centre stone, plus two stalk lines"""
    return np.vstack([_ring(c, 12.0, step), _ring(c, 6.0, step), [c],
                      _line((c[0] + 15, c[1]), (c[0] + 60, c[1] + 10), step)])


def _design():
    pts = [_flower((60, 60)), _flower((200, 60)), _flower((60, 200)), _flower((200, 200))]
    # a band of three parallel curved rows
    t = np.linspace(0, 1, 60)
    for k in range(3):
        y = 300 + 4.3 * 0.87 * k
        pts.append(np.c_[20 + 260 * t, y + 15 * np.sin(np.pi * t)][::1])
    P = np.vstack(pts)
    src = Source('synthetic', P, 3.2, {'source_cdr': 'synthetic\\test.cdr', 'stones': len(P)}, 'x')
    src.checks = verify(src)
    return src


def test_course_trace_partitions_every_stone():
    P = np.vstack([_line((0, 0), (80, 0), 4.3), _line((0, 9), (80, 9), 4.3), _ring((150, 50), 20, 4.3)])
    crs = C.trace(P, 4.3, log=lambda *a: None)
    ids = sorted(i for c in crs for i in c['indices'])
    assert ids == list(range(len(P)))
    assert any(c['closed'] for c in crs)


def test_repeat_match_is_exact_and_refuses_non_copies():
    A = _flower((0, 0))
    th = np.radians(37)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    B = A @ R.T + [100, 40]
    res = RP.match(A, B, 0.3)
    assert res is not None and res['residual'] < 1e-6
    Bm = B * [1, -1]
    assert RP.match(A, Bm, 0.3)['reflect'] is True
    Bad = B.copy()
    Bad[3] += [2.0, 0]
    assert RP.match(A, Bad, 0.3) is None


def test_reading_owns_every_stone_once_and_finds_copies():
    src = _design()
    rd = RD.read(src, log=lambda *a: None)
    assert len(rd['ownership']) == len(src.points)
    assert all(o is not None for o in rd['ownership'])
    assert sum(len(c['copies']) for c in rd['classes']) >= 3       # the four flowers are one master + 3 copies


@pytest.mark.parametrize('board', ['small', 'big'])
def test_board_is_legal_inside_and_copies_exact(board):
    src = _design()
    rd = RD.read(src, log=lambda *a: None)
    plan = PL.defaults(rd, board)
    res = BU.build(src, rd, plan, log=lambda *a: None)
    au = AU.audit(res, rd)
    P = np.asarray(res['stones'])
    assert len(P) > 50
    assert au['hard_failures'] == []
    assert cKDTree(P).query(P, k=2)[0][:, 1].min() >= config.FLOOR - 1e-6
    W, H = config.BOARDS[board]
    assert (P >= config.RADIUS).all() and (P[:, 0] <= W - config.RADIUS).all() and (P[:, 1] <= H - config.RADIUS).all()
    assert au['copies_checked'] > 0 and au['copy_max_deviation'] < 0.01


def test_dropping_a_structure_is_named():
    src = _design()
    rd = RD.read(src, log=lambda *a: None)
    plan = PL.defaults(rd)
    sid = next(iter(plan['structures']))
    plan['structures'][sid]['action'] = 'drop'
    res = BU.build(src, rd, plan, log=lambda *a: None)
    assert any('dropped by the plan' in n for n in res['report'][sid]['notes'])


def test_spacing_review_locates_pairs_and_keeps_the_two_floors_distinct():
    result = {
        'stones': [[10, 10], [13.8, 10], [30, 10], [33.95, 10], [50, 10], [54, 10]],
        'parts': ['outline', 'fill', 'left', 'right', 'legal', 'legal'],
        'fit': {'board': config.BOARDS['small'], 'scale': 1, 'rotation': 0},
        'part_info': {}, 'report': {}, 'floor': config.FLOOR,
    }
    reading = {'checks': {'stones': 6}, 'ownership': ['owner'] * 6}
    audit = AU.audit(result, reading)
    assert audit['pairs_below_gate_floor'] == 1
    assert audit['pairs_below_build_floor'] == 2
    hard, advisory = audit['spacing_pairs']
    assert hard['stone_indices'] == [0, 1]
    assert hard['parts'] == ['outline', 'fill']
    assert hard['centres_mm'] == result['stones'][:2]
    assert hard['bridge_mm'] == pytest.approx(0.7)
    assert hard['below_gate_floor'] and hard['below_build_floor']
    assert advisory['stone_indices'] == [2, 3]
    assert advisory['bridge_mm'] == pytest.approx(0.85)
    assert advisory['below_build_floor'] and not advisory['below_gate_floor']

    result['floor'] = config.GATE_FLOOR
    assert AU.audit(result, reading)['spacing_pairs'] == [hard]


def test_walk_course_never_breaks_the_floor():
    guide =np.c_[np.linspace(10, 150, 300), 100 + 0 * np.linspace(0, 1, 300)]
    occ2 = G.Occupancy(np.array([[50.0, 101.0], [80.0, 98.5]]), board=(375, 275))
    q, _ = G.walk_course(guide, occ2)
    assert len(q) > 25
    d = cKDTree(q).query(q, k=2)[0][:, 1]
    assert d.min() >= config.FLOOR - 1e-9
    assert occ2.dist(q).min() >= config.FLOOR - 1e-9


def _two_family_fill(step=4.3):
    """a rectangle with an outline course, filled with two families of curved rows meeting at the middle (the
    left half's rows arch over a low centre, the right half's rows are near-vertical arcs): one solid shape whose
    rows run in several directions, like an hourglass shape"""
    from shapely import contains_xy
    from shapely.geometry import box
    W, H = 110.0, 70.0
    shape = box(14, 14, W - 14, H - 14).buffer(14, 32)            # a rounded rectangle: one closed outline course
    ring = np.asarray(shape.exterior.coords)
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(ring, axis=0).T))]
    t = np.arange(0, L[-1] - 0.5 * step, step)
    pts = [np.c_[np.interp(t, L, ring[:, 0]), np.interp(t, L, ring[:, 1])]]
    inner = shape.buffer(-0.7 * step)                      # the fill packs up to its outline
    along, across = 0.93 * step, 0.95 * step          # rows tighter along than across, as drawn
    for centre, half in (((W / 4, -70.0), 'left'), ((W + 70.0, H / 2), 'right')):
        c = np.asarray(centre)
        for k in range(60):
            r = 60.0 + k * across
            n = int(2 * np.pi * r / along)
            t = np.linspace(0, 2 * np.pi, n, endpoint=False) + (k % 2) * np.pi / n
            g = c + r * np.c_[np.cos(t), np.sin(t)]
            keep = contains_xy(inner, g[:, 0], g[:, 1])
            keep &= (g[:, 0] < W / 2 - 0.6) if half == 'left' else (g[:, 0] > W / 2 + 0.6)
            pts.append(g[keep])
    P = np.vstack(pts)
    keep = []
    for i, p in enumerate(P):                       # no two stones closer than a packed bridge
        if all(np.hypot(*(p - P[j])) >= 0.86 * step for j in keep):
            keep.append(i)
    P = P[keep]
    # pack the gaps where the two families meet, as a designer would (a solid fill has no designed white)
    X, Y = np.meshgrid(np.arange(0, W, 0.5), np.arange(0, H, 0.5))
    g = np.c_[X.ravel(), Y.ravel()]
    g = g[contains_xy(inner, g[:, 0], g[:, 1])]
    d = cKDTree(P).query(g)[0]
    extra = []
    while len(g):
        k = int(np.argmax(d))
        if d[k] < 0.72 * step:
            break
        extra.append(g[k])
        d = np.minimum(d, np.hypot(*(g - g[k]).T))
    P = np.vstack([P] + ([np.array(extra)] if extra else [])) + 20.0
    src = Source('two families', P, 3.2, {'source_cdr': 'synthetic\\hb.cdr', 'stones': len(P)}, 'x')
    src.checks = verify(src)
    return src


def test_solid_fill_of_several_row_families_is_one_region_and_stays_solid():
    src = _two_family_fill()
    rd = RD.read(src, log=lambda *a: None)
    regions = [s for c in rd['classes'] for s in c['structures'] if s['kind'] == 'region']
    owned = sum(len(s['stones']) for s in regions if s['construction'] == 'flow_rows')
    assert owned >= 0.8 * len(src.points)
    plan = PL.defaults(rd, 'small')
    plan['global']['scale'] = 0.75                 # a reduction, as on every real board (never densify)
    res = BU.build(src, rd, plan, log=lambda *a: None)
    au = AU.audit(res, rd)
    assert au['hard_failures'] == []
    P = np.asarray(res['stones'])
    parts = res['parts']
    tree = cKDTree(P)
    d = tree.query(P, k=7)[0]
    fill = np.array(['_R' in p and '_OUT' not in p for p in parts])
    # solid fills keep the builder floor by default (owner 2026-11-24: "Default back to 4.0")
    assert plan['structures'][next(s['id'] for s in regions if s['construction'] == 'flow_rows')]['floor'] == \
        config.FLOOR
    assert d[:, 1].min() >= config.FLOOR - 1e-6
    assert fill.sum() > 60
    assert any('solid fill' in n for r in res['report'].values() for n in r['notes'])
    # solid: most fill stones touch at least three neighbours at fill spacing (rows staggered, not lace)
    assert np.mean((d[fill, 1:] < 4.7).sum(1) >= 3) >= 0.6


def test_fill_floor_may_be_lowered_to_the_gate_floor_for_the_fill_only():
    src = _two_family_fill()
    rd = RD.read(src, log=lambda *a: None)
    plan = PL.defaults(rd, 'small')
    plan['global']['scale'] = 0.75
    for p in plan['structures'].values():
        if 'floor' in p:
            p['floor'] = config.GATE_FLOOR             # owner ruling 2026-10-25: fills may spread within 3.9-4.2
    res = BU.build(src, rd, plan, log=lambda *a: None)
    P = np.asarray(res['stones'])
    fill = np.array(['_R' in p and '_OUT' not in p for p in res['parts']])
    tree = cKDTree(P)
    assert tree.query(P, k=2)[0][:, 1].min() >= config.GATE_FLOOR - 1e-6
    for a, b in tree.query_pairs(config.FLOOR - 1e-6):
        assert fill[a] or fill[b]                      # every other pair keeps the builder floor
    assert any('fill floor 3.90' in n for r in res['report'].values() for n in r['notes'])
