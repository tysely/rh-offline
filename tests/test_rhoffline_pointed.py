"""Pointed contours with a tangent on each side of a circular back."""
import json
import numpy as np
import pytest

from rhoffline.read.pointed import pointed_motifs


def sample():
    points, courses = [], []
    for r in (20, 16, 12):
        start = len(points)
        n = round(r/4)
        tip = [np.sqrt(2)*r, 0]
        tangent = np.array([1, 1])*r/np.sqrt(2)
        angles = np.linspace(np.pi/4, 7*np.pi/4, round(1.5*np.pi*r/4)+1)
        points.extend(np.linspace(tip, tangent, n, endpoint=False))
        points.extend(r*np.c_[np.cos(angles), np.sin(angles)])
        points.extend(np.linspace(tangent*[1,-1], tip, n+1)[1:-1])
        courses.append(dict(indices=list(range(start, len(points))), closed=False))
    for count, r in [(6,4), (12,8)]:
        t = np.arange(count)*2*np.pi/count
        points.extend(r*np.c_[np.cos(t),np.sin(t)])
    return np.array(points), courses


def test_recover_nested_reversed_and_rotated():
    p, courses = sample()
    other = [dict(indices=[i+len(p) for i in reversed(c['indices'])], closed=False)
             for c in courses]
    q = np.vstack([p, p[:, ::-1]+[100,0]])
    master, copy = json.loads(json.dumps(pointed_motifs(q, courses+other, 4)))
    assert copy['master_tip'] == master['stations'][0]
    assert copy['correspondence']['residual'] < 1e-8
    assert sorted(copy['correspondence']['mapping']) == list(range(len(p)))
    assert len(master['outlines']) == 3
    assert all(r['inferred_closure'] for r in master['outlines'])
    assert set(master['stations']).isdisjoint(copy['stations'])
    assert set(master['stations']+copy['stations']) == set(range(len(q)))
    assert all(not c['closed'] for c in courses)


@pytest.mark.parametrize('damage', ['missing_end', 'broken_core', 'extra', 'cut_elsewhere'])
def test_ambiguous_nested_shapes(damage):
    p, courses = sample()
    if damage == 'missing_end':
        courses[0]['indices'].pop()
    elif damage == 'broken_core':
        p = p[:-1]
    elif damage == 'extra':
        p = np.vstack([p,[19,0]])
    else:
        courses[0]['indices'] = np.roll(courses[0]['indices'], 5).tolist()
    assert not pointed_motifs(p, courses, 4)
