"""Named fill rules (rhoffline.fills) and per-stone-type stencils (rhoffline.stencil)."""
import json
import math

import numpy as np
import pytest
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

from rhoffline import config, fills, stencil


def nn(X):
    return cKDTree(X).query(X, k=2)[0][:, 1]


def steps(X, closed=False):
    Y = np.vstack([X, X[:1]]) if closed else X
    return np.hypot(*np.diff(Y, axis=0).T)


L_SHAPE = np.array([[0, 0], [40, 0], [40, 30]], float)        # an L: one 90 degree corner


def test_path_mode_ends_and_even_steps():
    X, spec = fills.path_stones(L_SHAPE, mode='path')
    assert np.allclose(X[0], [0, 0]) and np.allclose(X[-1], [40, 30])
    d = steps(X)
    assert d.min() >= config.GATE_FLOOR - 1e-9
    assert spec['fitting_mode'] == 'path'


def test_path_corners_puts_a_stone_on_the_corner():
    X, spec = fills.path_stones(L_SHAPE, mode='path_corners')
    assert np.min(np.hypot(*(X - [40, 0]).T)) < 1e-6
    assert spec['corners'] == 3                                # two ends + the corner
    d = steps(X)
    assert d.min() >= config.FLOOR - 1e-6 and d.max() <= config.PITCH_MAX + 1e-6


def test_reference_uses_only_the_nodes():
    X, _ = fills.path_stones(L_SHAPE, mode='reference')
    assert len(X) == 3


def test_path_reference_hits_every_node():
    nodes = np.array([[0, 0], [10, 0], [22, 5], [30, 20]], float)
    X, _ = fills.path_stones(nodes, mode='path_reference')
    for p in nodes:
        assert np.min(np.hypot(*(X - p).T)) < 1e-6


def test_variable_spacing_ramps():
    line = np.array([[0, 0], [100, 0]], float)
    X, spec = fills.path_stones(line, mode='path', pitch=4.1, pitch_end=8.0, max_step=10)
    d = steps(X)
    assert d[0] < d[-1] and abs(d[0] - 4.1) < 0.6 and abs(d[-1] - 8.0) < 0.9
    assert spec['pitch_end_mm'] == 8.0


def test_closed_circle_even():
    t = np.linspace(0, 2 * math.pi, 200, endpoint=False)
    circ = 20 * np.c_[np.cos(t), np.sin(t)]
    X, _ = fills.path_stones(circ, mode='path', closed=True)
    d = steps(X, closed=True)
    assert d.max() - d.min() < 0.05 and d.min() >= config.FLOOR - 1e-6


def test_ring_pattern_gap_leaves_white():
    sq = Polygon([(0, 0), (40, 0), (40, 40), (0, 40)])
    full, s_full = fills.ring_fill(sq, pattern='R')
    gap, s_gap = fills.ring_fill(sq, pattern='R-')
    assert s_full['rows'] > s_gap['rows'] >= 2
    assert len(gap) < len(full)
    assert nn(full).min() >= config.GATE_FLOOR - 1e-6
    once, s_once = fills.ring_fill(sq, pattern='RR', repeat=False)
    assert s_once['rows'] == 2


def test_flat_fill_inside_clip_and_tolerance():
    poly = Polygon([(0, 0), (37, 0), (37, 23), (0, 23)])
    X, spec = fills.flat_fill(poly)
    inner = poly.buffer(-config.RADIUS)
    assert all(inner.buffer(1e-6).contains(Point(p)) for p in X)
    assert nn(X).min() >= config.PITCH - 1e-6
    Y, spec2 = fills.flat_fill(poly, tolerance=1.0)
    assert len(Y) >= len(X) and nn(Y).min() >= config.GATE_FLOOR - 1e-6
    assert spec2['tolerance_added'] == len(Y) - len(X)


def test_fill_gaps_strict_adds_only_full_pitch_stones():
    region = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
    X = np.array([[2, 2]], float)
    Y, added = fills.fill_gaps(X, region, tolerance=0.0)
    assert added > 0 and nn(Y).min() >= config.PITCH - 1e-6


def test_record_args():
    _, spec = fills.path_stones(L_SHAPE, mode='path_corners')
    a = fills.record_args(spec)
    assert a['construction'] == 'chain' and len(a['spacing']) == 2


def test_stencil_split(tmp_path):
    b = tmp_path / 'board'
    b.mkdir()
    rows = [('p', 10, 10, 'dark'), ('p', 20, 10, 'red'), ('p', 14.1, 10, 'dark'), ('p', 24.1, 14, 'red'),
            ('q', 10, 30, 'dark')]
    with open(b / 'final_stones_by_part.csv', 'w') as f:
        f.write('part,x_mm,y_mm,colour\n' + ''.join(f'{p},{x},{y},{c}\n' for p, x, y, c in rows))
    (b / 'build_summary.json').write_text(json.dumps({'design': 't', 'board': 'small', 'board_mm': [375, 275]}))
    res = stencil.split(b, tmp_path / 'out', palette=['red', 'dark'], margin_mm=0.2, frame_mm=5)
    assert [s['stone_type'] for s in res['stencils']] == ['red', 'dark']
    assert [s['stones'] for s in res['stencils']] == [2, 3]
    svg = (tmp_path / 'out' / '02_dark' / 'final_board.svg').read_text()
    assert svg.count('<circle') == 3 and 'r="1.6500"' in svg
    assert (tmp_path / 'out' / '01_red' / 'stencil_framed.svg').exists()
    with pytest.raises(ValueError):
        stencil.split(b, tmp_path / 'out2', palette=['red'])


def test_serpentine_order():
    X = np.array([[0, 0], [10, 0], [20, 0], [0, 5], [10, 5], [20, 5]], float)
    o = stencil.serpentine(X)
    assert list(o) == [0, 1, 2, 5, 4, 3]


def test_uniform_fill_radial_and_hexagon():
    blob = Point(0, 0).buffer(14, 32)
    H, sh = fills.uniform_fill(blob, layout='hexagon')
    R, sr = fills.uniform_fill(blob, layout='radial')
    for X in (H, R):
        assert nn(X).min() >= config.FLOOR - 1e-6
        assert all(blob.buffer(1e-6).contains(Point(p)) for p in X)
    assert sr['border_stones'] > 10 and sr['body_stones'] > 10
    assert len(R) >= len(H) - 2
    d = nn(R)
    assert np.median(d) < config.PITCH_MAX


def test_front_fill_rows_hold_floor_and_cover():
    """front_fill: rows grown from the outline keep the floor and cover a petal-like band without large holes"""
    from shapely.geometry import Point
    from rhoffline import fills as FL
    import numpy as np
    from scipy.spatial import cKDTree
    poly = Point(0, 0).buffer(30, 64).difference(Point(0, 0).buffer(14, 64))
    X, spec = FL.front_fill(poly, spacing=4.15)
    nn = cKDTree(X).query(X, k=2)[0][:, 1]
    assert nn.min() >= 4.0 - 1e-6
    assert spec['rule'] == 'front' and spec['rows'] >= 1
    # density near the hexagonal pack at the spacing (centres cover the area plus half the perimeter)
    n_est = poly.area / (0.866 * 4.15 ** 2) + poly.length / (2 * 4.15)
    assert 0.8 * n_est <= len(X) <= 1.1 * n_est
