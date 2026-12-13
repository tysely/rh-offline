"""Synthetic open rail with a regular octagonal turn bypassed by one edge."""
import numpy as np

from rhoffline.return_scan import scan


def example():
    pitch = 4.15
    # Source path starts at (0,0), loops above the gap, and returns to (pitch,0).
    angles = np.arange(1,8)*np.pi/4
    steps = pitch*np.column_stack((-np.cos(angles),np.sin(angles)))
    turn = np.vstack(([0,0],np.cumsum(steps,axis=0)))
    rail = pitch*np.array([[2,0],[2,-1],[1,-1],[0,-1],[-1,-1],[-1,0]])
    points = np.vstack((rail,turn))
    return points, np.zeros(len(points),int), rail


def find(points, groups, rail):
    rows = [dict(part='line',x_mm=x,y_mm=y) for x,y in rail]
    return list(scan(points,groups,rows,np.eye(2,3),4.3))


def test_detector_and_repaired_negative():
    px,groups,rail = example()
    result = find(px,groups,rail)
    assert len(result)==1
    assert result[0][2]==list(range(7,13))
    assert find(px,groups,np.vstack((rail,px[6:])))==[]


def test_missing_support_and_wrong_ornament():
    px,groups,rail = example()
    groups[9]=1
    assert not find(px,groups,rail)
    groups[9]=0
    px[9]+=100
    assert not find(px,groups,rail)


def test_no_proposal_for_a_branch_or_unordered_rail():
    px,groups,rail = example()
    assert not find(px,groups,rail[[0,3,1,2,4,5]])
    branch=px[9]+[0,4.1]
    assert not find(np.vstack((px,branch)),np.r_[groups,0],rail)
