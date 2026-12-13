import numpy as np
import pytest
from rhoffline.joint_fringe import align,solve


def test_winding_and_phase():
    q=np.array([[0,0],[4,0],[4,4],[0,4]],float)
    assert np.allclose(align(q,np.roll(q[::-1],1,axis=0)),np.roll(q[::-1],1,axis=0))


def test_shared_chain_keeps_both_rings_and_end_station():
    a=np.array([[10,10],[10,14.2],[14.2,14.2],[14.2,10]])
    seed=np.vstack((a,a+[9.7,0]))
    fixed=np.array([[5.8,10]])
    loops=[(np.arange(i,i+4),np.array([],int),None) for i in (0,4)]
    q=solve(seed,seed,fixed,loops,np.array([40,40]),5.4,[[8,0,3,4]])
    z=np.vstack((q,fixed))
    d=np.linalg.norm(np.diff(z[[8,0,3,4]],axis=0),axis=1)
    assert np.all((d>=4.1)&(d<=4.4))
    assert len(np.unique(z,axis=0))==9
    with pytest.raises(ValueError,match='separation'):
        solve(seed,seed,fixed,loops,np.array([40,40]),3.5)
