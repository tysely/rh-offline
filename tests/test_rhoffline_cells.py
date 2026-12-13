import json

import numpy as np
import pytest

from rhoffline.read.cells import chains
from rhoffline.read.reading import read
from rhoffline.source import Source


def squares(origins, filled, n=4):
    sites = {(x+i, y+j) for x,y in origins for i in range(n+1) for j in range(n+1)
             if filled or i in (0,n) or j in (0,n)}
    return np.array(sorted(sites), float) * 4.1


@pytest.mark.parametrize('filled', [True, False])
@pytest.mark.parametrize('angle', [0, np.pi/4, 1.24])
def test_chain_reading(filled, angle):
    rng = np.random.default_rng(82)
    p = squares([(0,0),(4,4),(8,8)], filled)
    rng.shuffle(p)
    c, s = np.cos(angle), np.sin(angle)
    p = p @ [[c,s],[-s,c]] + rng.normal(0,.035,p.shape) + 53
    reading = read(Source('unknown', p, 3.1, checks={'pitch_median':4.1}))
    cls, = reading['classes']
    hypotheses = json.loads(json.dumps(cls['construction_hypotheses']))
    chain, = [h for h in hypotheses if h['kind'] == 'shared_corner_chain']
    assert chain['status'] == 'REVIEW'
    cells = chain['cells']
    assert len(cells) == 3
    assert all(cell['construction'] == ('square_lattice' if filled else 'outline') for cell in cells)
    assert len(chain['shared_stations']) == 2
    for left, right, i in zip(cells, cells[1:], chain['shared_stations']):
        assert set(left['stones']) & set(right['stones']) == {i}
        assert i in left['corners'] and i in right['corners']
    assert len(reading['ownership']) == len(p)
    assert set.union(*(set(cell['stones']) for cell in cells)) == set(range(len(p)))


def test_no_invented_chains():
    for origins in [[(0,0)], [(0,0),(4,0)], [(0,0),(5,5)], [(0,0),(4,4),(8,8),(8,0)]]:
        assert not chains(squares(origins, True), 4.1)
    p = squares([(0,0),(4,4)], False)
    assert not chains(np.delete(p, 2, axis=0), 4.1)
    assert not chains(p * [1,1.25], 4.1)


@pytest.mark.parametrize('filled', [True, False])
def test_local_pitch_over_long_edges(filled):
    p = squares([(0,0),(12,12)], filled, n=12)
    chain, = chains(p, 4.35)
    assert [cell['intervals'] for cell in chain['cells']] == [12,12]

