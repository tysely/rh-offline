import numpy as np
import pytest
from rhoffline.branch_scan import detect


def example():
    spine=[[i,0] for i in range(9)]
    arms=[[k+.5,s*y] for k in (0,4) for s in (-1,1) for y in (.87,1.87)]
    return np.array(spine+arms+[[8,1],[8,-1]],float)


def test_fork_orientation_and_reordered_input():
    p=example()
    order=np.random.default_rng(32).permutation(len(p))
    levels,=detect(p[order]@np.array([[0,1],[-1,0]])+20,1.1)
    assert len(levels)==2
    assert order[levels[0]['spine']].tolist()==[0,1,2,3,4]
    assert order[levels[1]['spine']].tolist()==[4,5,6,7,8]
    assert order[levels[1]['left']].tolist()==[13,14]
    assert order[levels[1]['right']].tolist()==[15,16]


def test_incomplete_or_duplicate():
    p=example()
    assert detect(np.delete(p,13,axis=0),1.1)==[]
    assert detect(p,.9)==[]
    with pytest.raises(ValueError):
        detect(np.vstack([p,p[0]]),1.1)
