import numpy as np
import pytest
from rhoffline.branch_courses import fit_branches


def test_shared_fork():
    src={1:[20,20],2:[28.3,20],3:[20,28.3],4:[11.7,20]}
    courses={str(i):([1,i],2,2) for i in [2,3,4]}
    pts,paths=fit_branches(src,courses,'small',np.array([[5.,5.]]),np.array([50,50]))
    assert len(pts)==7
    assert len({v[0] for v in paths.values()})==1


def test_reject_unplanned_crossing():
    src={1:[10,10],2:[14.2,14.2],3:[10,14.2],4:[14.2,10]}
    courses={'a':([1,2],1,1),'b':([3,4],1,1)}
    with pytest.raises(ValueError):
        fit_branches(src,courses,'small',np.array([[35.,35.]]),np.array([50,50]))
