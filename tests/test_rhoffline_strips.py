import numpy as np
import pytest

from rhoffline.read.strips import strip_repeat


def strip(shared=True):
    unit = [(0,0),(1,1),(2,1),(3,0),(4,-1),(5,-1),(6,0),(7,0)]
    pts = [(x+8*k,y) for k in range(5) for x,y in unit]
    if shared:
        pts.append((40,0))
    return np.array(pts, float)*4.1


@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('angle', [0, 1.15, 2.8])
def test_strip(shared, angle):
    p = strip(shared)
    rng = np.random.default_rng(44)
    rng.shuffle(p)
    s, c = np.sin(angle), np.cos(angle)
    p = p @ [[c,s],[-s,c]] + rng.normal(0,.02,p.shape)
    h = strip_repeat(p, 4.1)
    assert h['status'] == 'REVIEW'
    units = h['units']
    assert len(units) == 5
    assert len(units[0]) == 8 + shared
    assert set.union(*map(set, units)) == set(range(len(p)))
    for a,b in zip(units,units[1:]):
        assert len(set(a) & set(b)) == int(shared)
        np.testing.assert_allclose(p[b]-p[a], np.tile(h['step_mm'],(len(a),1)), atol=.2)


def test_no_broken_or_trivial_repeat():
    p = strip()
    assert strip_repeat(np.delete(p, 13, axis=0), 4.1) is None
    p[13,1] += 1.7
    assert strip_repeat(p, 4.1) is None
    grid = np.array([(x,y) for x in range(40) for y in range(3)])*4.1
    assert strip_repeat(grid, 4.1) is None


def test_alternating_strip_order_and_source_joins():
    from rhoffline.read.layout import strip_layout
    p = strip()
    h = strip_repeat(p,4.1)
    n = len(p)
    cl = dict(id='P0',stations=list(range(n)),copies=[
        dict(stations=list(range(n,2*n)),reflect=True),
        dict(stations=list(range(2*n,3*n)),reflect=False)])
    points = np.vstack([p,p*[1,-1]+[0,30],p+[0,63]])
    layout = strip_layout(points,cl,h,4.1)
    assert layout['alternating_reflection']
    assert layout['instance_order']==[0,1,2]
    np.testing.assert_allclose(layout['separation_mm'],[30,33])
    for cp in layout['instances']:
        assert all(len(c['shared'])==1 for c in cp['contacts'])
        assert all(c['interval_mm']>0 for c in cp['contacts'])
    points[n+10,1] += 1.5
    assert strip_layout(points,cl,h,4.1) is None
