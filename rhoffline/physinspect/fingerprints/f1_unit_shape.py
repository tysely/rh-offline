"""F1 unit shape (SPEC_F1_F4.md): the 6th Fourier harmonic of the outer ring's radius r(theta), board minus source.
A hex-19 unit has an outer course alternating between two radii (about 0.07); a round ring gives about 0."""
import numpy as np

import consts as K
from consts import PITCH
import regions as R


def h_n(r, th, n=6):
    """|sum r_k e^{i n theta_k}| / sum r_k"""
    if len(r) == 0:
        return float('nan')
    return float(abs(np.sum(r * np.exp(1j * n * th))) / np.sum(r))


def outer_ring(Q, c, rmax=None):
    """stones farther than 0.7 x the maximum radius from c: (r, theta)"""
    d = Q - c
    r = np.hypot(d[:, 0], d[:, 1])
    if rmax is None:
        rmax = r.max() if len(r) else 0.0
    m = r > 0.7 * rmax
    return r[m], np.arctan2(d[m, 1], d[m, 0])


def _src_round(ctx, c, r_src):
    """largest per-ring RMS(r - R)/ps over the rings of >= 5 stones within r_src of c; 9 when fewer than two such rings"""
    idx = ctx.ts.query_ball_point(c, r_src)
    if len(idx) < 10:
        return 9.0, np.array(idx, int)
    r = np.hypot(*(ctx.SB[idx] - c).T)
    rings = [g for g in R.split_rings(r, K.FP_RING_SPLIT * ctx.ps) if len(g) >= 5]
    if len(rings) < 2:
        return 9.0, np.array(idx, int)
    return max(float(np.sqrt(np.mean((r[g] - r[g].mean()) ** 2)) / ctx.ps) for g in rings), np.array(idx, int)


def source_window(ctx, c, rmax_board):
    """SPEC 0.8 A. The source unit's own centre: among the source stones within max(0.5 R_board, 2 ps) of the board centroid c,
    the candidate with the lowest src_round (largest per-ring RMS/ps over rings of >= 5 stones inside R_src = R_board x ps / PITCH
    x 1.15). Returns (source centre, r_est = R_src / 1.15, indices of the source window, src_round)."""
    r_est = rmax_board * ctx.ps / PITCH
    r_src = K.FP_UNIT_PAD * r_est
    cand = ctx.ts.query_ball_point(np.asarray(c, float), max(0.5 * rmax_board, 2 * ctx.ps))
    best = (9.0, None, None)
    for j in cand:
        v, idx = _src_round(ctx, ctx.SB[j], r_src)
        if v < best[0] or best[1] is None:
            best = (v, ctx.SB[j], idx)
    if best[1] is None:
        return np.asarray(c, float), r_est, np.zeros(0, int), 9.0
    return best[1], r_est, best[2], best[0]


def run(ctx, thr=None, force_threshold=None):
    """one record per unit. thr: threshold dict or None"""
    T = force_threshold if force_threshold is not None else (K.thresholds().get('F1') or {}).get('threshold')
    out = []
    for u in R.find_units(ctx):
        c = np.asarray(u['centre']); idx = u['idx']
        rec = {'fp': 'F1', 'region': u['label'], 'part': u['part'], 'centre_mm': [round(float(c[0]), 1), round(float(c[1]), 1)],
               'radius_mm': round(float(u['rmax']), 1), 'value': None, 'source_value': None, 'threshold': T,
               'status': 'NA', 'auto': u['auto'], 'route': u['route'], 'note': '', '_idx': idx}
        out.append(rec)
        Q = ctx.P[idx] if len(idx) else np.zeros((0, 2))
        if len(Q) < K.FP_MIN_STONES:
            rec['note'] = 'fewer than %d board stones in the unit' % K.FP_MIN_STONES; continue
        rmax = float(np.hypot(*(Q - c).T).max())
        rec['radius_mm'] = round(rmax, 1)
        if rmax < 1.5 * PITCH:
            rec['note'] = 'outer radius %.1f mm is below 1.5 x PITCH: judged by count only' % rmax; continue
        r, th = outer_ring(Q, c, rmax)
        hb = h_n(r, th)
        rec['board_h6'] = round(hb, 4); rec['n_outer_board'] = int(len(r))
        if ctx.ts is None:
            rec['note'] = 'no source: cannot form board minus source'; continue
        cs, r_est, sidx, sround = source_window(ctx, c, rmax)
        rec['src_round'] = round(sround, 4)
        if len(sidx) < 4:
            rec['note'] = 'no matching source region'; continue
        if sround >= K.FP_SRC_ROUND:
            rec['note'] = 'not a round unit in the source (src_round %.2f >= %.2f)' % (sround, K.FP_SRC_ROUND); continue
        rs, ths = outer_ring(ctx.SB[sidx], cs, r_est)
        if len(rs) < 6:
            rec['note'] = 'source outer ring has %d stones (no matching ring)' % len(rs); continue
        hs = h_n(rs, ths)
        rec['source_h6'] = round(hs, 4); rec['n_outer_source'] = int(len(rs))
        rec['value'] = round(hb - hs, 4); rec['source_value'] = round(hs, 4)
        if T is None:
            rec['status'] = 'UNCALIBRATED'
        elif rec['value'] > T:
            rec['status'] = 'FLAG'
            rec['note'] = 'outer ring has six radius peaks (hex); source ring h6 %.3f' % hs
        else:
            rec['status'] = 'OK'
    return out
