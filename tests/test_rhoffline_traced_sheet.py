import numpy as np
import pytest
from scipy.spatial import cKDTree

from rhoffline.traced_sheet import model, sample, relax_field


def test_shared_branch_with_scatter():
    guide={'lines':{'main':[0,1],'turn':[1,2]},'scatter':[3,4]}
    p=np.array([[10.,10],[22.6,10],[22.6,22.6],[16,20],[22,11]])
    pts,names,paths,kept=model(guide,'small',p,np.array([50,50]))
    assert paths['main'][-1]==paths['turn'][0]
    assert kept==[3] and names.count('scatter')==1
    assert cKDTree(pts).query(pts,k=2)[0][:,1].min()>=4.1


def test_bad_input():
    with pytest.raises(ValueError):
        sample(np.zeros((2,2)))
    with pytest.raises(ValueError):
        sample(np.eye(2),-1)


def test_field_inside_rim_only():
    p=np.array([[0.,0],[20,0],[20,20],[0,20],[8,10],[11,10]])
    spec=dict(parts=['dots'],rim='rim',pitch=5.5,clearance=5)
    names=['rim']*4+['dots']*2
    original=p.copy()
    relax_field(p,names,spec)
    assert np.array_equal(p[:4],original[:4])
    assert np.linalg.norm(p[-2]-p[-1])>5
    p[-1]=[-1,-1]
    with pytest.raises(ValueError):
        relax_field(p,names,spec)
