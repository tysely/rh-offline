"""Panel polarity, header exclusion and centre accuracy for the offline reader."""
import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from rhoffline.card_source import recover, find_panel


@pytest.mark.parametrize('dark,crop', [(True, None), (False, None), (True, (12, 32, 108, 108))])
def test_panel(tmp_path, dark, crop):
    im = Image.new('RGB', (120, 120), '#ce3027')
    draw = ImageDraw.Draw(im)
    draw.rectangle((5, 4, 114, 20), fill='white' if dark else 'black')
    draw.rectangle((6, 26, 113, 113), fill='#393a3c' if dark else 'white')
    expected = []
    for x in range(23, 100, 9):
        for y in range(43, 100, 9):
            draw.ellipse((x-2, y-2, x+2, y+2), fill='white' if dark else 'black')
            expected.append((x+.5, y+.5))
    path = tmp_path / 'card.jpg'
    im.save(path, quality=93)
    _, rows, info = recover(path, crop)
    assert info['panel_polarity'] == ('dark' if dark else 'light')
    assert len(rows) == len(expected)
    assert cKDTree([(r['x_px'], r['y_px']) for r in rows]).query(expected)[0].max() < .6


def test_no_panel():
    with pytest.raises(ValueError, match='specify a crop'):
        find_panel(np.full((80, 80, 3), 150))


def test_detector_disagreement_even_when_totals_match(tmp_path, monkeypatch):
    import rhoffline.card_source as reader
    im = Image.new('RGB', (90, 90), 'black')
    draw = ImageDraw.Draw(im)
    for x in range(15, 76, 10):
        for y in range(15, 76, 10):
            draw.ellipse((x-3, y-3, x+3, y+3), fill='white')
    path = tmp_path / 'dots.png'
    im.save(path)
    detect = reader._detect_b

    def duplicate(ink, mask):
        peaks = detect(ink, mask)
        peaks[0] = peaks[1]
        return peaks

    monkeypatch.setattr(reader, '_detect_b', duplicate)
    _, rows, info = recover(path)
    assert len(rows) == info['detector_b_count'] == 49
    assert sorted(issue['kind'][0] for issue in info['issues']) == ['0', '2']
