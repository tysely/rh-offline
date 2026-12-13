"""Constants of the construction fingerprints F1-F4 (SPEC_F1_F4.md section 0.2) and the frozen thresholds.
common.py is imported, never copied or edited."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PHYS = os.path.dirname(HERE)
for _p in (HERE, PHYS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import HOLE, MIN_D, LINK, WHITE, PITCH, apply_fit, load_board, load_source, draw_true, read_json   # noqa: E402,F401

FP_ROW_GAP = 0.5        # x pitch
FP_ROW_SPAN = 0.6       # fraction of the join length a row must cover
FP_JOIN_BAND = 1.5      # x pitch, half-width of the examined band
FP_RING_SPLIT = 0.5     # x pitch
FP_LAT_TOL = 7.0        # degrees
FP_FILL_MIN_NB = 4
FP_UNIT_PAD = 1.15
FP_MIN_STONES = 7
FP_CHAIN_TURN = 30.0    # degrees per step (F3 chains)
FP_CHAIN_MIN = 4        # stones
FP_SRC_ROUND = 0.10     # SPEC 0.8 A: a unit is judged only if its source rings have RMS(r-R)/ps below this
FP_F3_MIN_ROWS = 4.0    # SPEC 0.8 B: F3 judges a region only if it is at least this many rows wide
FP_LINK_SRC = 1.4       # x ps: source bond / link distance
FP_FILL_INTERIOR = 0.60 # share of a part's stones that must be interior for it to count as a fill

THRESHOLDS_PATH = os.path.join(HERE, 'thresholds.json')


def thresholds():
    """frozen thresholds (thresholds.json) or {} when none is frozen yet"""
    return read_json(THRESHOLDS_PATH, {}) or {}


def threshold(fp, key='value'):
    t = thresholds().get(fp)
    if not t:
        return None
    return t.get(key if key in t else 'threshold')
