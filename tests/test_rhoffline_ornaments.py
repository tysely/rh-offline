import numpy as np
import pytest

from rhoffline.card_ornaments import partition


def test_partition_preserves_detached_fill_and_distinct_pieces():
    p = [[0,0],[0,2],[2,2],[2,0],[1,1],[10,0],[10,1]]
    labels, low, high = partition(p,2)
    assert labels.tolist() == [0]*5+[1]*2
    assert low == pytest.approx(2**.5)
    assert high == 8


def test_collinear():
    labels, low, high = partition([[3,0],[0,0],[4,0],[1,0]],2)
    assert labels.tolist() == [0,1,0,1]
    assert (low,high) == (1,2)


@pytest.mark.parametrize('points', [[[0,0],[1,0],[2,0]],[[0,0],[1,0],[1,0]]])
def test_ambiguous_or_duplicate(points):
    with pytest.raises(ValueError):
        partition(points,2)


def test_card_review_only(tmp_path):
    from argparse import ArgumentParser
    import csv
    from PIL import Image, ImageDraw
    from rhoffline import card_workflow
    im = Image.new('RGB',(170,100),'#393a3c')
    draw = ImageDraw.Draw(im)
    for x in [20,30,40,50,110,120,130,140]:
        for y in range(20,81,10):
            draw.ellipse((x-3,y-3,x+3,y+3),fill='white')
    path = tmp_path/'source.png'
    im.save(path)
    parser = ArgumentParser()
    card_workflow.add_arguments(parser)
    out = tmp_path/'run'
    args = parser.parse_args([str(path),'--out',str(out),'--review-ornaments','2'])
    assert card_workflow.run(args) == 0
    with (out/'ornaments.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len({r['source_id'] for r in rows}) == len(rows) == 56
    assert {r['ornament'] for r in rows} == {'0','1'}
    assert (out/'ornaments.png').exists() and not (out/'big').exists()
