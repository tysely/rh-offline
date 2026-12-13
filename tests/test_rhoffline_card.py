"""Synthetic checks for the catalogue-card reader and builder (rhoffline.card_read / card_build).

A design of ring units (three concentric courses, dark / red / red) placed at mirror-symmetric poses, plus one open
line across the axis. The reader must prove one repeat class with three offset courses and a skeleton line; the
builder must give a board with every centre >= 4.1 mm apart, every hole inside the page and exact mirror symmetry.
"""
import numpy as np
import pytest

from rhoffline import card_build, card_read

PITCH = 6.0


def ring(n, r, colour, centre):
    a = np.pi / 2 + np.arange(n) * 2 * np.pi / n      # start at the top: mirror-symmetric for any n
    return [(centre[0] + r * np.cos(t), centre[1] + r * np.sin(t), colour) for t in a]


def unit(centre):
    pts = []
    for k, (colour) in enumerate(('dark', 'red', 'red')):
        r = 3 * PITCH - k * PITCH
        n = int(round(2 * np.pi * r / PITCH))
        pts += ring(n, r, colour, centre)
    return pts


@pytest.fixture(scope='module')
def design():
    axis = 500.0
    pts = []
    for dx, y in ((-120, 300), (-60, 380), (-160, 420)):
        pts += unit((axis + dx, y))
        pts += unit((axis - dx, y))
    pts += unit((axis, 470))
    # a line across the axis
    xs = np.arange(axis - 150, axis + 150 + 1e-9, PITCH)
    pts += [(x, 220.0, 'dark') for x in xs]
    rows = [{'id': f's{i:05d}', 'x_px': x, 'y_px': y, 'colour': c} for i, (x, y, c) in enumerate(pts)]
    return rows


def test_reader_proves_the_ring_class(design):
    rd = card_read.read(design, log=lambda *a: None)
    assert rd['symmetry']['symmetric']
    units = [c for c in rd['classes'] if not c.get('skeleton')]
    assert len(units) == 1 and units[0]['copies'] == 7
    kinds = units[0]['element_summary']
    assert kinds.get('loop/outline') == 1 and kinds.get('loop/offset') == 2
    sk = [c for c in rd['classes'] if c.get('skeleton')]
    assert sk and sk[0]['element_summary'] == {'chain': 1}


def test_builder_gives_a_legal_symmetric_board(design):
    rd = card_read.read(design, log=lambda *a: None)
    b = card_build.CardBuilder(rd, 'small', 0, log=lambda *a: None).build()
    geo = b.measure()
    assert geo['passes_job'] and geo['pairs_below_4_1'] == 0 and geo['holes_outside'] == 0
    P = np.array([[r[1], r[2]] for r in b.rows()])
    M = b.mirror(P - b.shift) + b.shift
    from scipy.spatial import cKDTree
    assert cKDTree(P).query(M)[0].max() < 0.05
