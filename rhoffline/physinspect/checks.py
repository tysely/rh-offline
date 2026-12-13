"""The automatic acceptance checks. Each check returns numbers plus MARKERS (numbered places on the board) that a
person or model must look at before accepting a board.

  physical      min centre-to-centre >= MIN_D (3.9 mm); every hole inside the board (hard, never waived)
  symmetry      if declared: max distance from a mirrored stone to its partner            (hard when declared)
  ORPHAN_DOT    a stone with no neighbour within LINK (4.7 mm), or an isolated pair
  ORPHAN_LINE   2-4 stones in a line that touch the rest at one point or not at all (a stub)
  HOLE          an enclosed white island inside the pattern where one more stone would fit (>= MIN_D, 3.9 mm, from all)
  WIDE_GAP      an enclosed white island a little wider than a bridge but too small for a stone (3.6 mm to MIN_D, 3.9 mm)
  EDGE_END      a stone of an outline course (--edge-parts) whose course stops there (closed outlines: none)
Stones of --sparse-parts (designed dotted grounds, scattered dots) are exempt from ORPHAN_DOT, and islands that
lie among them are reported as designed sparse ground, not holes."""
import fnmatch

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from common import LINK, MIN_D, SRC_WHITE, WHITE


def physical(P, W, H):
    d = cKDTree(P).query(P, 2)[0][:, 1]
    out = (P[:, 0] - 1.55 < -1e-9) | (P[:, 0] + 1.55 > W + 1e-9) | (P[:, 1] - 1.55 < -1e-9) | (P[:, 1] + 1.55 > H + 1e-9)
    return {'stones': int(len(P)), 'min_c2c': round(float(d.min()), 3), 'floor_mm': MIN_D,
            'stones_below_floor': int((d < MIN_D - 1e-9).sum()), 'stones_below_4.0': int((d < 4.0 - 1e-9).sum()),
            'holes_outside_board': int(out.sum()), 'nn_median': round(float(np.median(d)), 3), 'nn_p90': round(float(np.percentile(d, 90)), 3),
            'nn_max': round(float(d.max()), 3),
            'nn_share_4.0_4.3_accepted': round(float(((d >= 4.0) & (d <= 4.3)).mean()), 3),
            'nn_share_4.3_4.4_confirm': round(float(((d > 4.3) & (d <= 4.4)).mean()), 3),
            'nn_share_over_4.4': round(float((d > 4.4).mean()), 3)}


def symmetry(P, smap):
    if smap is None:
        return None
    return round(float(cKDTree(P).query(smap(P))[0].max()), 4)


def match(parts, patterns):
    """parts matching any glob pattern (LEAF*, FIELD ...)"""
    pats = [p for p in patterns if p]
    return np.array([any(fnmatch.fnmatchcase(str(x), q) for q in pats) for x in parts], bool) if pats else np.zeros(len(parts), bool)


def orphans(P, parts, sparse):
    T = cKDTree(P); N = [set(T.query_ball_point(p, LINK)) - {i} for i, p in enumerate(P)]
    deg = np.array([len(x) for x in N]); exempt = match(parts, sparse)
    dots = [i for i in range(len(P)) if not exempt[i] and (deg[i] == 0 or (deg[i] == 1 and len(N[list(N[i])[0]] - {i}) == 0))]
    low = set(np.nonzero((deg <= 2) & ~exempt)[0]); seen = set(); stubs = []
    for i in low:
        if i in seen: continue
        comp = []; st = [i]; seen.add(i)
        while st:
            a = st.pop(); comp.append(a)
            for b in N[a]:
                if b in low and b not in seen: seen.add(b); st.append(b)
        if 2 <= len(comp) <= 4 and len(set().union(*[N[a] for a in comp]) - set(comp)) <= 1:
            stubs.append(sorted(comp))
    return dots, stubs


def islands(P, parts, sparse, W, H, grid=0.5, max_area=400.0, source=None, src_white=SRC_WHITE):
    """enclosed white islands: (centre xy, emptiest distance, area mm2, designed)
    designed = the island lies among designed sparse stones, or the source (on the board) is white there too
    (nearest source stone >= src_white mm: a lace hole, a designed opening)"""
    xs, ys = np.meshgrid(np.arange(0, W, grid), np.arange(0, H, grid)); G = np.c_[xs.ravel(), ys.ravel()]
    T = cKDTree(P); dd, nn = T.query(G); dd = dd.reshape(xs.shape); nn = nn.reshape(xs.shape)
    white = dd > WHITE
    lab, n = ndimage.label(white)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) | {0}
    sp = match(parts, sparse); TS = cKDTree(source) if source is not None and len(source) else None
    out = []
    for l in range(1, n + 1):
        if l in border: continue
        sel = lab == l; area = sel.sum() * grid * grid
        if area > max_area: continue
        m = float(dd[sel].max())
        if m < 3.6: continue                     # narrower than 7.2 mm between centres: just a wide bridge
        iy, ix = np.unravel_index(np.argmax(np.where(sel, dd, -1)), dd.shape)
        around = nn[sel]; designed = bool(sp[around].mean() > 0.5) if len(around) else False
        c = np.array([xs[iy, ix], ys[iy, ix]])
        if TS is not None and TS.query(c)[0] >= src_white: designed = True
        out.append((c, m, area, designed))
    return out


def edge_ends(P, parts, edge_parts, link=LINK):
    if not edge_parts:
        return None
    sel = np.nonzero(np.isin(parts, list(edge_parts)))[0]
    if len(sel) < 3:
        return []
    E = P[sel]; d = cKDTree(E).query(E, 3)[0]
    return [int(sel[i]) for i in np.nonzero(d[:, 2] > link)[0]]


def pieces(P, link):
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix
    pr = np.array(list(cKDTree(P).query_pairs(link)))
    if len(pr) == 0:
        return len(P)
    A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P)))
    return int(connected_components(A, directed=False)[0])
