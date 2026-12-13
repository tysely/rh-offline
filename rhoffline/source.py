"""Capture: load an exact-circle source and verify it before anything is built.

The input is proved complete first (circle count against the catalogue header, duplicate and
near-coincident records, hole size, real stone extent instead of the page). A board built on an
incomplete source cannot be right, so problems are reported here, not discovered at inspection.
"""
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

_CIRCLE = re.compile(r'<circle\b[^>]*?\bcx="([-\d.eE+]+)"[^>]*?\bcy="([-\d.eE+]+)"(?:[^>]*?\br="([-\d.eE+]+)")?')
_HEADER = re.compile(r'<!--\s*rhinestone template\s*\|\s*(\{.*?\})\s*-->', re.S)


@dataclass
class Source:
    path: str
    points: np.ndarray                 # (N, 2) stone centres, source mm, y down
    hole: float                        # source hole diameter, mm
    meta: dict = field(default_factory=dict)
    sha256: str = ''
    checks: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        """The design's source path as recorded in its header, without drive prefix or .cdr suffix."""
        cdr = self.meta.get('source_cdr', '')
        cdr = re.sub(r'^[a-z]:\\', '', cdr.replace('/', '\\'), flags=re.I)
        return re.sub(r'\.cdr$', '', cdr, flags=re.I) or Path(self.path).stem

    @property
    def pitch(self) -> float:
        return float(self.checks.get('pitch_median', 4.3))


def load(path) -> Source:
    path = str(path)
    if path.lower().endswith('.npy'):
        pts = np.load(path).astype(float)
        src = Source(path, pts, 3.2, {}, hashlib.sha256(Path(path).read_bytes()).hexdigest())
    else:
        raw = Path(path).read_bytes()
        text = raw.decode('utf-8', errors='replace')
        meta = {}
        m = _HEADER.search(text[:4000])
        if m:
            try:
                meta = json.loads(m.group(1))
            except json.JSONDecodeError:
                meta = {}
        rows = _CIRCLE.findall(text)
        if not rows:
            raise ValueError(f'no <circle> records in {path}')
        pts = np.array([(float(x), float(y)) for x, y, _ in rows])
        radii = [float(r) for _, _, r in rows if r]
        hole = float(meta.get('hole_mm') or (2 * np.median(radii) if radii else 3.2))
        src = Source(path, pts, hole, meta, hashlib.sha256(raw).hexdigest())
    src.checks = verify(src)
    return src


def verify(src: Source) -> dict:
    """Completeness and geometry facts. Problems are listed, never silently fixed."""
    P = src.points
    tree = cKDTree(P)
    d, _ = tree.query(P, k=2)
    nn = d[:, 1]
    dup = tree.query_pairs(0.05)
    near = tree.query_pairs(0.6 * src.hole)
    problems = []
    declared = src.meta.get('stones')
    if declared is not None and int(declared) != len(P):
        problems.append(f'header declares {declared} stones, file has {len(P)}')
    if dup:
        problems.append(f'{len(dup)} duplicate records (< 0.05 mm apart)')
    if len(near) > len(dup):
        problems.append(f'{len(near) - len(dup)} near-coincident pairs (< {0.6 * src.hole:.2f} mm)')
    lo, hi = P.min(0), P.max(0)
    out = {
        'stones': int(len(P)),
        'declared_stones': declared,
        'hole': src.hole,
        'pitch_median': float(np.median(nn)),
        'pitch_p25': float(np.percentile(nn, 25)),
        'pitch_p75': float(np.percentile(nn, 75)),
        'centre_extent': [float(hi[0] - lo[0]), float(hi[1] - lo[1])],
        'centre_min': [float(lo[0]), float(lo[1])],
        'duplicates': len(dup),
        'near_coincident': len(near) - len(dup),
        'problems': problems,
        'excluded_2in1': '\\2in1\\' in src.meta.get('source_cdr', '').lower().replace('/', '\\'),
    }
    if out['excluded_2in1']:
        problems.append('source path is in a 2in1 folder: excluded from all work')
    return out


def dedupe(src: Source) -> np.ndarray:
    """Indices that survive merging duplicate records (< 0.05 mm). The ledger keeps the merged ids as owned by
    the survivor, so ownership stays exact."""
    tree = cKDTree(src.points)
    keep = np.ones(len(src.points), bool)
    for a, b in sorted(tree.query_pairs(0.05)):
        if keep[a]:
            keep[b] = False
    return np.flatnonzero(keep)
