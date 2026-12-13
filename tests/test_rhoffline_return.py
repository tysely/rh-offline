import csv
import json

import numpy as np
import pytest

from rhoffline.return_course import trace, fit, run


def test_guided_turn_avoids_shortcut():
    p = np.array([[0,0],[1,0],[2,0],[2,1],[1,1],[0,1]],float)
    assert trace(p,[0,5],1.1)==[0,5]
    assert trace(p,[0,2,3,5],1.1)==list(range(6))
    with pytest.raises(ValueError,match='unsupported'):
        trace(p,[0,2],.9)
    with pytest.raises(ValueError,match='doubles back'):
        trace(p,[0,2,1],1.1)


def test_locked_endpoints_and_blocked_path():
    curve=np.array([[0.,0.],[4.15,0.],[8.3,0.]])
    assert np.allclose(fit(curve,curve[[0,2]]),curve)
    with pytest.raises(ValueError,match='no legal'):
        fit(curve,curve)


def test_shared_station(tmp_path):
    # A rectangular rail missing its bottom edge, already carrying a shared dot.
    (tmp_path/'src.csv').write_text('source_id,ornament,x_px,y_px\na,0,10.3,6.15\nb,0,6.15,6.15\nc,0,2,6.15\n')
    (tmp_path/'board.csv').write_text('part,x_mm,y_mm\nr,2,6.15\nr,2,2\nr,6.15,2\nr,10.3,2\nr,10.3,6.15\ns,6.15,6.15\n')
    job=dict(board='board.csv',part='r',page_mm=[375,275],start=[],end=[],
             px_to_mm=[[1,0,0],[0,1,0]],shared={'b':[6.15,6.15]})
    recipe=tmp_path/'job.json'
    recipe.write_text(json.dumps(dict(source='src.csv',link_px=4.2,anchors=['a','b','c'],jobs={'small':job})))
    run(recipe,tmp_path/'out')
    folder=tmp_path/'out'/'small'
    with (folder/'draft.csv').open() as f:
        assert len(list(csv.DictReader(f))) == 6
    plan=json.loads((folder/'plan.json').read_text())
    assert plan['courses']['outline']['stations_mm'].count([6.15,6.15]) == 1
    job['shared']['b']=[6.16,6.15]
    recipe.write_text(json.dumps(dict(source='src.csv',link_px=4.2,anchors=['a','b','c'],jobs={'small':job})))
    with pytest.raises(ValueError,match='missing or duplicated'):
        run(recipe,tmp_path/'invalid')
