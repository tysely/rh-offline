"""Load a board + source (+ hints) into a Ctx, the way inspect_board.py does (common.py helpers only)."""
import os

import consts as K
from consts import apply_fit, load_board, load_source, read_json
import regions as R

HOLISTIC = os.path.dirname(os.path.dirname(K.HERE))


def design_paths(design):
    """opus/<design> folder -> (source path, fit path, hints path or None)"""
    base = os.path.join(HOLISTIC, 'opus', design)
    hp = os.path.join(base, 'fp_hints.json')
    return os.path.join(base, 'src', 'source_full.npy'), os.path.join(base, 'fit.json'), (hp if os.path.exists(hp) else None)


def load_ctx(board, source=None, fit=None, hints_path=None, hints=None, name=''):
    P, parts = load_board(board)
    SB = None
    if source and fit:
        f = read_json(fit, {})
        S = load_source(source)
        SB = apply_fit(S, f, base=os.path.dirname(os.path.abspath(fit))) if f else S
    elif source:
        SB = load_source(source)
    h = hints if hints is not None else (R.load_hints(hints_path) if hints_path else {})
    return R.Ctx(P, parts, SB, h, name or os.path.basename(os.path.dirname(board)))


def load_fixture(design, rev, hints=None, board=None):
    """board = opus/<design>/<rev>/final_stones_by_part.csv (or an explicit path, e.g. a synthetic board)"""
    s, f, hp = design_paths(design)
    b = board or os.path.join(HOLISTIC, 'opus', design, rev, 'final_stones_by_part.csv')
    return load_ctx(b, s, f, hints_path=hp if hints is None else None, hints=hints, name='%s/%s' % (design, rev))
