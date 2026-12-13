"""F3 fill construction (SPEC_F1_F4.md): do the fill's bonds sit on a lattice (three directions 60 deg apart) where the
source's do not?  value = lat_board - lat_source, per region (never pooled); a FLAG also needs the stone-by-stone chain
directions to disagree with the source's (chain_disagree)."""
import math

import numpy as np
from scipy.spatial import cKDTree

import consts as K
from consts import LINK
import regions as R


# ------------------------------------------------------------------ lattice signature
def bond_angles(Q, link):
    """angles (degrees, mod 60) of all bonds (pairs closer than `link`) of the stone set Q, and the bond count"""
    if len(Q) < 2:
        return np.zeros(0)
    pairs = cKDTree(Q).query_pairs(link, output_type='ndarray')
    if len(pairs) == 0:
        return np.zeros(0)
    d = Q[pairs[:, 1]] - Q[pairs[:, 0]]
    return np.mod(np.degrees(np.arctan2(d[:, 1], d[:, 0])), 60.0)


def lattice_signature(ang, tol=K.FP_LAT_TOL):
    """best share of bond angles (mod 60) within `tol` of one lattice orientation a0 (a0 from 0 to 59 in 1 deg steps)
    -> (lat, a0). Within tol of a0, a0+60 or a0+120 as angles mod 180 is the same as within tol of a0 mod 60."""
    if len(ang) == 0:
        return float('nan'), float('nan')
    best, ba = -1.0, 0.0
    for a0 in range(60):
        dd = np.abs(((ang - a0) + 30.0) % 60.0 - 30.0)
        f = float(np.mean(dd <= tol))
        if f > best:
            best, ba = f, float(a0)
    return best, ba


# ------------------------------------------------------------------ chains
def chain_tangents(Q, link, maxturn=K.FP_CHAIN_TURN, minlen=K.FP_CHAIN_MIN, cap=60):
    """for every stone of Q the direction (radians, mod pi) of the longest chain through it, or NaN.
    Chain: from a stone step to the neighbour (within `link`) that best continues the direction, turns <= maxturn per
    step, in both directions; counted in stones (>= minlen). Ties in length go to the straighter chain."""
    n = len(Q)
    out = np.full(n, np.nan)
    if n < minlen:
        return out
    nb = cKDTree(Q).query_ball_point(Q, link)
    X = Q[:, 0].tolist(); Y = Q[:, 1].tolist()
    # Source extractions can contain coincident stations. They are not chain
    # edges and must not create a zero-length tangent division.
    nbr = [sorted(j for j in x if j != i and math.hypot(X[j] - X[i], Y[j] - Y[i]) > 1e-9)
           for i, x in enumerate(nb)]
    cosmax = math.cos(math.radians(maxturn))

    def step(i, j):
        """extend i->j forward: returns (steps, turning sum, first-step direction vector)"""
        seen = {i, j}
        ux, uy = X[j] - X[i], Y[j] - Y[i]
        l = math.hypot(ux, uy); ux /= l; uy /= l
        cur = j; steps = 1; turn = 0.0
        while steps < cap:
            best = None; bc = cosmax
            for k in nbr[cur]:
                if k in seen:
                    continue
                vx, vy = X[k] - X[cur], Y[k] - Y[cur]
                lv = math.hypot(vx, vy)
                c = (ux * vx + uy * vy) / lv
                if c >= bc:
                    bc = c; best = (k, vx / lv, vy / lv)
            if best is None:
                break
            k, ux, uy = best
            turn += math.acos(min(1.0, bc)); seen.add(k); cur = k; steps += 1
        return steps, turn

    for i in range(n):
        best = None   # (total stones, -turn, tangent angle)
        fw = {j: step(i, j) for j in nbr[i]}
        for j in nbr[i]:
            # backward: neighbour whose direction best continues the opposite of i->j
            dx, dy = X[i] - X[j], Y[i] - Y[j]; ld = math.hypot(dx, dy)
            kb = None; bc = cosmax
            for k in nbr[i]:
                if k == j:
                    continue
                vx, vy = X[k] - X[i], Y[k] - Y[i]
                c = (vx * dx + vy * dy) / (math.hypot(vx, vy) * ld)
                if c >= bc:
                    bc = c; kb = k
            stf, tf = fw[j]
            if kb is None:
                stb, tb = 0, 0.0
                tx, ty = X[j] - X[i], Y[j] - Y[i]
            else:
                stb, tb = fw[kb]
                # the chain runs from kb through i to j: its tangent at i is the kb->j direction
                tx, ty = X[j] - X[kb], Y[j] - Y[kb]
            total = 1 + stf + stb
            key = (total, -(tf + tb))
            if best is None or key > best[0]:
                best = (key, math.atan2(ty, tx))
        if best is not None and best[0][0] >= minlen:
            out[i] = best[1] % math.pi
    return out


def _fold90(a):
    """angle difference mod pi folded to 0..90 degrees"""
    a = np.mod(a, np.pi)
    return np.degrees(np.minimum(a, np.pi - a))


def chain_disagree(Qb, Qs, link_b, link_s):
    """median |phi_board - phi_source| (degrees, 0-90); phi_source from the 5 nearest source stones with chains
    (circular mean of 2 phi). None when the source has no chains of 4 or more stones."""
    pb = chain_tangents(Qb, link_b)
    ps_ = chain_tangents(Qs, link_s)
    ok = ~np.isnan(ps_)
    if ok.sum() < 3:
        return None, int((~np.isnan(pb)).sum())
    Qk = Qs[ok]; ph = ps_[ok]
    tree = cKDTree(Qk)
    kk = min(5, len(Qk))
    _, nn = tree.query(Qb, k=kk)
    nn = nn.reshape(len(Qb), -1)
    z = np.exp(2j * ph[nn]).sum(axis=1)
    phi_s = np.angle(z) / 2
    m = ~np.isnan(pb)
    if m.sum() == 0:
        return None, 0
    delta = _fold90(pb[m] - phi_s[m])
    return float(np.median(delta)), int(m.sum())


# ------------------------------------------------------------------ width (SPEC 0.8 B)
def rows_across(Q, grid=0.25):
    """stones as discs of radius PITCH/2 on a 0.25 mm grid, closed 4 iterations, holes filled; W = 2 x max distance transform (mm);
    rows across = (W - HOLE) / PITCH + 1 to one decimal"""
    from scipy import ndimage as ndi
    from consts import PITCH, HOLE
    pad = PITCH
    lo = Q.min(0) - pad; hi = Q.max(0) + pad
    nx, ny = int(np.ceil((hi[0] - lo[0]) / grid)) + 1, int(np.ceil((hi[1] - lo[1]) / grid)) + 1
    m = np.zeros((ny, nx), bool)
    r = PITCH / 2; rc = int(np.ceil(r / grid))
    yy, xx = np.mgrid[-rc:rc + 1, -rc:rc + 1]
    disc = (xx ** 2 + yy ** 2) * grid ** 2 <= r ** 2
    for x, y in Q:
        cx, cy = int(round((x - lo[0]) / grid)), int(round((y - lo[1]) / grid))
        m[cy - rc:cy + rc + 1, cx - rc:cx + rc + 1] |= disc
    m = ndi.binary_closing(np.pad(m, 8), iterations=4)
    m = ndi.binary_fill_holes(m)
    W = 2 * float(ndi.distance_transform_edt(m).max()) * grid
    return round((W - HOLE) / PITCH + 1, 1)


# ------------------------------------------------------------------ run
def run(ctx, force_chain=False, force_threshold=None, force_chain_threshold=None):
    thr = K.thresholds().get('F3') or {}
    T = force_threshold if force_threshold is not None else thr.get('threshold')
    TC = force_chain_threshold if force_chain_threshold is not None else thr.get('chain_threshold')   # None: the chain condition does not gate (no separating value was frozen)
    out = []
    for g in R.find_fills(ctx):
        idx = g['idx']; Q = ctx.P[idx]
        c = Q.mean(0)
        rec = {'fp': 'F3', 'region': g['label'], 'part': g['label'], 'centre_mm': [round(float(c[0]), 1), round(float(c[1]), 1)],
               'radius_mm': round(float(np.hypot(*(Q - c).T).max()), 1), 'value': None, 'source_value': None, 'threshold': T,
               'status': 'NA', 'auto': g['auto'], 'note': '', '_idx': idx}
        out.append(rec)
        if len(Q) < K.FP_MIN_STONES:
            rec['note'] = 'fewer than %d board stones' % K.FP_MIN_STONES; continue
        if ctx.ts is None:
            rec['note'] = 'no source: cannot form board minus source'; continue
        rows = rows_across(Q)
        rec['rows_across'] = rows
        if rows < K.FP_F3_MIN_ROWS:
            rec['note'] = 'too narrow to tell rows from a lattice (%.1f rows across, needs %.1f)' % (rows, K.FP_F3_MIN_ROWS); continue
        angb = bond_angles(Q, LINK)
        # source stones within 2.0 mm of a board stone of the region
        d, _ = cKDTree(Q).query(ctx.SB)
        sidx = np.where(d <= 2.0)[0]
        Qs = ctx.SB[sidx]
        angs = bond_angles(Qs, K.FP_LINK_SRC * ctx.ps)
        rec['bonds_board'] = int(len(angb)); rec['bonds_source'] = int(len(angs))
        if len(angb) < 6 or len(angs) < 6:
            rec['note'] = 'fewer than 6 bonds (board %d, source %d)' % (len(angb), len(angs)); continue
        latb, ab = lattice_signature(angb); lats, as_ = lattice_signature(angs)
        value = latb - lats
        rec['lat_board'] = round(latb, 4); rec['lat_source'] = round(lats, 4)
        rec['value'] = round(value, 4); rec['source_value'] = round(lats, 4)
        rec['lat_angle'] = ab
        need_chain = force_chain or T is None or value > T
        if need_chain:
            # chains on the source use every source stone within 6 mm of the region, so edge stones keep their chains
            d6 = np.where(d <= 6.0)[0]
            cd, nchain = chain_disagree(Q, ctx.SB[d6], LINK, K.FP_LINK_SRC * ctx.ps)
            rec['chain_disagree'] = None if cd is None else round(cd, 2)
            rec['n_chain'] = nchain
        if T is None:
            rec['status'] = 'UNCALIBRATED'
        elif value > T:
            cd = rec.get('chain_disagree')
            if cd is None:
                rec['status'] = 'NA'; rec['note'] = 'source has no row direction'
            elif TC is None or cd > TC:
                rec['status'] = 'FLAG'
                rec['note'] = 'built on a lattice (bonds %.0f%% on three directions; source %.0f%%); chains disagree %.0f deg' % (100 * latb, 100 * lats, cd)
            else:
                rec['status'] = 'FLAG-weak'
                rec['note'] = 'lattice signature %.0f%% vs source %.0f%% but chains agree with the source (%.0f deg): look' % (100 * latb, 100 * lats, cd)
        else:
            rec['status'] = 'OK'
    return out
