"""Stoning geometry: re-pitch a smooth course by Euclidean centre distance, against what is already placed.

The course routines sample a smoothed guide, step stations by true chord length, search phase and pitch inside
the accepted band, and keep the run that is legal against every placed stone. A closed course is solved for a whole
number of stations with a legal seam. Nothing is deleted from the middle of a course to make room.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree, distance

from . import config


# --- affine helpers (3x3) ---------------------------------------------------------------------------------------
def affine(M2x3):
    M = np.eye(3)
    M[:2] = np.asarray(M2x3, float)
    return M


def apply(M, P):
    P = np.asarray(P, float)
    if P.size == 0:
        return P.reshape(0, 2)
    return P @ M[:2, :2].T + M[:2, 2]


def similarity(scale, theta, src_centre, board_centre):
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]]) * scale
    M = np.eye(3)
    M[:2, :2] = R
    M[:2, 2] = np.asarray(board_centre) - R @ np.asarray(src_centre)
    return M


# --- occupancy ---------------------------------------------------------------------------------------------------
class Occupancy:
    """Stones already placed, seen from the frame of the master being built.

    ``base``: fixed stones (pulled back from every copy's surroundings). ``images``: relative copy transforms; every
    stone added to the master is also added under each image, so copies never collide with each other.
    ``transforms``: where the master is stamped; a station is inside the board only if every stamped copy is.
    """

    def __init__(self, base=None, images=(), transforms=(np.eye(3),), board=(375.0, 275.0), floor=config.FLOOR):
        self.base = np.asarray(base, float).reshape(-1, 2) if base is not None else np.zeros((0, 2))
        self.base_tree = cKDTree(self.base) if len(self.base) else None
        self.images = list(images)
        self.transforms = list(transforms)
        self.board = board
        self.floor = floor
        self.dyn = np.zeros((0, 2))
        self.dyn_tree = None

    def add(self, P):
        P = np.asarray(P, float).reshape(-1, 2)
        if not len(P):
            return
        extra = [P] + [apply(M, P) for M in self.images]
        self.dyn = np.vstack([self.dyn] + extra)
        self.dyn_tree = cKDTree(self.dyn)

    def dist(self, X):
        X = np.asarray(X, float)
        shape = X.shape[:-1]
        X2 = X.reshape(-1, 2)
        d = np.full(len(X2), np.inf)
        if self.base_tree is not None:
            d = np.minimum(d, self.base_tree.query(X2)[0])
        if self.dyn_tree is not None:
            d = np.minimum(d, self.dyn_tree.query(X2)[0])
        return d.reshape(shape)

    def inside(self, X):
        X = np.asarray(X, float)
        shape = X.shape[:-1]
        X2 = X.reshape(-1, 2)
        ok = np.ones(len(X2), bool)
        W, H = self.board
        r = config.RADIUS + 0.05
        for M in self.transforms:
            Y = apply(M, X2)
            ok &= (Y[:, 0] >= r) & (Y[:, 0] <= W - r) & (Y[:, 1] >= r) & (Y[:, 1] <= H - r)
        return ok.reshape(shape)

    def legal(self, X):
        return (self.dist(X) >= self.floor) & self.inside(X)

    def self_images_clash(self, X):
        """stations of one new course that clash with their own images (a copy touching another copy)"""
        if not self.images or not len(X):
            return np.zeros(len(X), bool)
        tree = cKDTree(np.vstack([apply(M, X) for M in self.images]))
        return tree.query(X)[0] < self.floor


# --- guides ------------------------------------------------------------------------------------------------------
def smooth_guide(points, closed, sigma=0.5, step=0.1):
    points = np.asarray(points, dtype=float)
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
    points = points[keep]
    if closed:
        if len(points) > 1 and np.linalg.norm(points[0] - points[-1]) < 1e-6:
            points = points[:-1]
        points = np.vstack([points, points[0]])
    lengths = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if len(points) < 2 or lengths[-1] <= step:
        return points[:1], np.zeros(1)
    st = np.linspace(0, lengths[-1], max(2, int(np.ceil(lengths[-1] / step))), endpoint=not closed)
    samples = np.column_stack([np.interp(st, lengths, a) for a in points.T])
    if sigma:
        samples = gaussian_filter1d(samples, sigma / step, axis=0, mode='wrap' if closed else 'nearest')
    if closed:
        samples = np.vstack([samples, samples[0]])
    return samples, np.r_[0, np.linalg.norm(np.diff(samples, axis=0), axis=1).cumsum()]


def at(stations, samples, lengths):
    return np.stack([np.interp(stations, lengths, a) for a in samples.T], axis=-1)


def advance(stations, pitch, samples, lengths, repeat=False):
    start = at(stations % lengths[-1] if repeat else stations, samples, lengths)
    nxt = stations + pitch
    for _ in range(7):
        end = at(nxt % lengths[-1] if repeat else nxt, samples, lengths)
        nxt = nxt + np.clip(pitch - np.linalg.norm(end - start, axis=-1), 0, 1.1)
    return nxt


def _self_ok(q, floor):
    return len(q) < 2 or distance.pdist(q).min() >= floor - 1e-9


# --- courses -----------------------------------------------------------------------------------------------------
def closed_course(guide, occ, pitch=config.PITCH, sigma=0.55, phases=24, pmax=config.PITCH_MAX):
    """A whole number of stations round a closed guide, legal against occ, with a legal seam. None if impossible."""
    samples, lengths = smooth_guide(guide, True, sigma)
    total = lengths[-1]
    floor = occ.floor
    if total < 3 * floor:
        return None
    expected = int(round(total / pitch))
    best = None
    # fast path: equal arc length stations. On a smooth ring the chords then differ by hundredths of a mm; such a
    # ring is accepted only if every chord is within 0.1 mm of the others and inside [floor, pmax]. Otherwise the
    # exact chord solver below runs (it takes seconds on a long outline).
    for n in (expected, expected - 1, expected + 1):
        if n < 3 or not floor <= total / n <= pmax:
            continue
        stp = total / n
        st0 = np.linspace(0, stp, phases, endpoint=False)
        S = (st0[:, None] + stp * np.arange(n)[None, :]) % total
        Qs = at(S, samples, lengths)                                   # (phases, n, 2)
        ch = np.hypot(*(np.roll(Qs, -1, axis=1) - Qs).transpose(2, 0, 1))
        good = (ch.min(1) >= floor) & (ch.max(1) <= pmax) & (ch.max(1) - ch.min(1) <= 0.1)
        for k in np.flatnonzero(good):
            q = Qs[k]
            if not occ.legal(q).all() or not _self_ok(q, floor) or occ.self_images_clash(q).any():
                continue
            pp = float(ch[k].mean())
            clearance = np.minimum(occ.dist(q) - floor, 0.8).mean()
            score = abs(pp - pitch) - 0.08 * clearance
            if best is None or score < best[0]:
                best = (score, q)
        if best is not None:
            return best[1]
    for n in range(max(3, expected - 4), expected + 2):
        if not n * floor * 0.98 <= total <= n * pmax + min(12, 1 + n * 0.12):
            continue
        start = np.linspace(0, total if n < 10 else min(total, 34.0), phases, endpoint=False)
        lo = np.full(len(start), floor)
        hi = np.full(len(start), pmax)
        for _ in range(12):
            p = (lo + hi) / 2
            st = start.copy()
            for _ in range(n):
                st = advance(st, p, samples, lengths, True)
            over = st >= start + total
            hi = np.where(over, p, hi)
            lo = np.where(over, lo, p)
        p = (lo + hi) / 2
        st = start.copy()
        alls = [st]
        for _ in range(n - 1):
            st = advance(st, p, samples, lengths, True)
            alls.append(st)
        cands = at(np.array(alls).T % total, samples, lengths)
        for pp, q in zip(p, cands):
            seam = np.linalg.norm(q[0] - q[-1])
            if not floor <= seam <= pmax + 0.05 or abs(seam - pp) > 0.2:
                continue
            if not occ.legal(q).all() or not _self_ok(q, floor) or occ.self_images_clash(q).any():
                continue
            clearance = np.minimum(occ.dist(q) - floor, 0.8).mean()
            score = abs(pp - pitch) + 0.3 * abs(seam - pp) - 0.08 * clearance
            if best is None or score < best[0]:
                best = (score, q)
    return None if best is None else best[1]


def open_course(guide, occ, pitch=config.PITCH, min_count=2, sigma=0.45, shifts=(0.0,), require_full=False,
                pitches=None):
    """Best legal run along an open guide: (cost, stones, (retreat_start, retreat_end)) or None.
    Ends retreat to the nearest legal station; the middle is never thinned."""
    floor = occ.floor
    if pitches is None:
        pitches = np.array([floor + 0.02, 4.05, 4.08, 4.1, 4.13, 4.16, 4.2, 4.25, config.PITCH_MAX - 0.01])
    pitches = np.repeat(pitches, 15)
    phase = pitches * np.tile(np.arange(15) / 15, len(pitches) // 15)
    best = None
    base_samples, base_len = smooth_guide(guide, False, sigma)
    for shift in shifts:
        samples, lengths = base_samples.copy(), base_len
        if shift and len(samples) > 1:
            tg = np.gradient(samples, axis=0)
            nm = tg[:, [1, 0]] * [-1, 1]
            samples = samples + shift * nm / (np.linalg.norm(nm, axis=1)[:, None] + 1e-12)
            lengths = np.r_[0, np.linalg.norm(np.diff(samples, axis=0), axis=1).cumsum()]
        total = lengths[-1]
        if total < (min_count - 1) * floor:
            continue
        stations = [phase]
        while np.any(stations[-1] + pitches <= total):
            stations.append(advance(stations[-1], pitches, samples, lengths))
        alls = np.array(stations).T
        coords = at(alls, samples, lengths)
        ok = (alls <= total + 1e-9) & occ.legal(coords)
        for pp, s, q, mask in zip(pitches, alls, coords, ok):
            ch = np.diff(np.r_[False, mask, False].astype(int))
            for a, b in zip(np.flatnonzero(ch == 1), np.flatnonzero(ch == -1)):
                if b - a < min_count:
                    continue
                retreat = np.array([s[a], total - s[b - 1]])
                if require_full and retreat.max() > 4.5:
                    continue
                q2 = q[a:b]
                if not _self_ok(q2, floor) or occ.self_images_clash(q2).any():
                    continue
                cost = retreat.sum() + 0.18 * abs(retreat[0] - retreat[1]) + 5 * abs(pp - pitch) + 2.5 * abs(shift)
                if best is None or cost < best[0]:
                    best = (cost, q2, (float(retreat[0]), float(retreat[1])))
    return best


def walk_course(guide, occ, pitch=config.PITCH, pmax=config.PITCH_MAX, sigma=0.45, step=0.1, max_jump=None):
    """Grow a course stone by stone (rows grown stone-by-stone): each next stone sits at the
    legal station whose chord to the last stone is closest to the pitch inside [floor, pmax]. Where neighbours
    block the course, it jumps to the next legal station (a named break) instead of giving up. Both directions are
    tried. Returns (stones, breaks)."""
    samples, L = smooth_guide(guide, False, sigma, step)
    floor = occ.floor
    n = len(samples)
    if n < 2:
        ok = occ.legal(samples[:1])
        return (samples[:1], 0) if ok.all() else (np.zeros((0, 2)), 0)
    legal = occ.legal(samples)
    win = int(np.ceil(pmax * 1.15 / step)) + 2
    jump = int(np.ceil((max_jump if max_jump is not None else 1e9) / step))

    def run(order):
        pts = samples[order]
        lg = legal[order]
        starts = np.flatnonzero(lg[:int(np.ceil(pitch / step)) + 1])
        best = None
        for st in starts[::3][:6]:
            chosen = [int(st)]
            breaks = 0
            i = int(st)
            while True:
                j0, j1 = i + 1, min(n, i + win)
                if j0 >= n:
                    break
                d = np.hypot(*(pts[j0:j1] - pts[i]).T)
                okm = lg[j0:j1] & (d >= floor) & (d <= pmax)
                cand = np.flatnonzero(okm)
                nxt = None
                if len(cand):
                    for c in cand[np.argsort(np.abs(d[cand] - pitch))]:
                        j = j0 + int(c)
                        if np.min(np.hypot(*(pts[chosen] - pts[j]).T)) >= floor - 1e-9:
                            nxt = j
                            break
                if nxt is None:
                    far = np.flatnonzero(lg[j1:min(n, j1 + jump)])
                    found = None
                    for c in far:
                        j = j1 + int(c)
                        if np.min(np.hypot(*(pts[chosen] - pts[j]).T)) >= floor - 1e-9:
                            found = j
                            break
                    if found is None:
                        break
                    nxt = found
                    breaks += 1
                chosen.append(nxt)
                i = nxt
            q = pts[chosen]
            score = len(chosen) - 1.5 * breaks
            if best is None or score > best[0]:
                best = (score, q, breaks)
        return best

    a = run(np.arange(n))
    b = run(np.arange(n)[::-1])
    cands = [r for r in (a, b) if r is not None]
    if not cands:
        return np.zeros((0, 2)), 0
    _, q, breaks = max(cands, key=lambda r: r[0])
    clash = occ.self_images_clash(q)
    if clash.any():
        q = q[~clash]
    return q, breaks


def single_station(points, occ):
    """One stone at the legal point nearest the middle of a short course (named simplification)."""
    pts = np.asarray(points, float)
    mid = pts.mean(0)
    cand = np.vstack([mid, pts])
    ok = occ.legal(cand)
    if not ok.any():
        return None
    k = int(np.flatnonzero(ok)[0])
    return cand[k:k + 1]
