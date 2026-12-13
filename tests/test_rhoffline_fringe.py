import numpy as np
import pytest
from scipy.spatial import cKDTree
from shapely.geometry import Polygon,LineString

from rhoffline.fringe import pendant,fit_loop


@pytest.mark.parametrize('pointed',[True,False])
@pytest.mark.parametrize('cap',[2,3,4,5,6])
def test_pendant(pointed,cap):
    outline,stripe=pendant(6,cap,pointed,4.15)
    poly=Polygon(outline)
    assert poly.is_valid and poly.contains(LineString(stripe))
    assert np.allclose(stripe[:,1],0)
    assert np.allclose(np.diff(stripe[:,0]),4.15)
    assert np.allclose(np.linalg.norm(outline-np.roll(outline,1,axis=0),axis=1),4.15)
    assert cKDTree(np.vstack((outline,stripe))).query(np.vstack((outline,stripe)),k=2)[0][:,1].min()>=4.1


def test_attached_loop_respects_neighbours():
    fixed=np.array([[20.,20.],[35.,29.],[35.,11.]])
    outline,stripe=fit_loop(np.array([24.2,20.]),np.array([51.,20.]),True,fixed,np.array([80.,50.]))
    assert 4.1<=cKDTree(fixed).query(outline[0])[0]<=4.4
    assert cKDTree(fixed).query(np.vstack((outline,stripe)))[0].min()>=4.1
    assert Polygon(outline).contains(LineString(stripe))
