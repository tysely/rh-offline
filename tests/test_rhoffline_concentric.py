import json

import numpy as np
import pytest

from rhoffline.read.concentric import interpret
from rhoffline.read.repeats import approximate_mirror, self_symmetry


def ornaments():
    units = []
    for angle in np.radians([130, 160, 190, 220, 250]):
        centre = 120 * np.array([np.cos(angle), np.sin(angle)])
        rows = [centre[None, :]]
        for n, radius in [(6, 4), (12, 8), (18, 12)]:
            t = np.arange(n) * 2*np.pi/n + angle
            rows.append(centre + radius * np.c_[np.cos(t), np.sin(t)])
        units.append(np.vstack(rows))
    return units


def test_concentric_arc_wrap_and_order():
    units = ornaments()
    h = json.loads(json.dumps(interpret([units[i] for i in [3,1,2,4,0]], 4)))
    assert h['arc']['instance_order'] == [4,1,2,0,3]
    assert h['arc']['radius_mm'] == pytest.approx(120)
    for instance in h['instances']:
        assert instance['centre_station'] == 0
        assert [len(r['stations']) for r in instance['rings']] == [6,12,18]
        assert sorted(i for r in instance['rings'] for i in r['stations']) == list(range(1,37))


def test_irregular_layout_keeps_only_individual_motifs():
    units = ornaments()
    units[2] += [3,5]
    assert 'arc' not in interpret(units, 4)
    units[3][5] += [1,0]
    assert interpret(units, 4) is None
    assert interpret([ornaments()[0][:-1]], 4) is None


def test_review_does_not_promote_approximate_mirror():
    half = np.array([[10,0],[12,5],[20,5],[28,13],[8,17],[18,25]], float)
    p = np.vstack([half, half*[-1,1], [[0,0],[0,10]]])
    p[2,0] += .4
    assert not self_symmetry(p,4)['mirrors']
    h = approximate_mirror(p,4)
    assert h['status'] == 'REVIEW'
    assert h['axis_stations'] == [12,13]
    assert sorted(i for pair in h['pairs'] for i in pair) == list(range(12))
    p[2,0] += 2
    assert approximate_mirror(p,4) is None
