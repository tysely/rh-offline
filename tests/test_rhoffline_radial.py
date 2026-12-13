import numpy as np
from rhoffline.radial import detect,rotation
from rhoffline.crown import crown
from scipy.spatial import cKDTree


def test_rotation_excludes_centre_and_handles_shuffle():
    unit=np.array([[20,0],[23,1],[27,-2],[29,1]])
    pts=np.vstack([unit@rotation(i*np.pi/3) for i in range(6)]+[np.zeros((1,2))])
    pts=np.random.default_rng(7).permutation(pts)+[42,53]
    result=detect(pts,.1)
    assert result['order']==6 and result['matched']==24
    assert np.allclose(result['centre_px'],[42,53])
    assert detect(np.random.default_rng(9).normal(size=(50,2)),.001) is None


def test_full_crown_clearance_and_joins():
    job=dict(sides=5,turns=2,rings=[[24,16]],widths=[2.65,3.6,5.5,7.5],tip=40,
             notch=35,axis=[],between=[],root_angle=7.5,ring_phase=7.5)
    q=crown(12,job)
    ring=np.array([[0.,16.]@rotation(-np.radians(7.5+i*15)) for i in range(24)])
    petals=np.array([q@rotation(i*np.pi/6) for i in range(12)])
    pts=np.vstack((ring,petals.reshape(-1,2)))
    assert cKDTree(pts).query(pts,k=2)[0][:,1].min()>=4.1
    assert cKDTree(ring).query(petals[:,[0,-1]])[0].max()<=4.4
