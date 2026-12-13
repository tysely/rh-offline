"""Record-based checks: what the build record adds to inspect_board.py (BUILD_RECORD_SPEC.md + amendments A1-A3).

A record ADDS checks; it never removes one. Without a record every check behaves as before.

  run_record_checks(board_csv, source=None, fit=None)  -> dict for acceptance.json["record"]
  contradictions_for_folder(folder, rec)               -> A2 findings (used by build_record.py --check)
  section_3c(result)                                   -> the lines of INSPECTION.md section 3c
  F5 forced axis, F9 copies (INFO), F6 density (INFO): physinspect/fingerprints/f5_*.py, f9_*.py, f6_*.py

Amendment A2: a part of kind fill (or scatter) declared rows, lattice, columns or scatter is valid only with
  (a) source evidence that the source there is that construction (computed here and recorded), or
  (b) a `deviation` entry citing that design's rulings.tsv id.
Otherwise: "declared construction contradicts the fill ruling (AGENTS: adaptive contour unless the source is a grid)"."""
import fnmatch
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FP_DIR = os.path.join(HERE, 'fingerprints')
for _p in (HERE, FP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_record as BR   # noqa: E402

CONTRADICTION = 'declared construction contradicts the fill ruling (AGENTS: adaptive contour unless the source is a grid)'

# Source-evidence cut-offs live in fingerprints/thresholds.json under "A2_evidence" (with the boards they were set from).
# They are NOT frozen on owner verdicts: they mark "this source is plainly that construction".
#   lattice          share of the source's bonds on three directions 60 deg apart (F3 hex fraction)
#   rows / columns   share of the source's bonds within 7 deg of two perpendicular directions (best pair by histogram)
#   scatter          share of source stones in no chain of 4 or more
#   unit_round       F1's source gate: src_round < FP_SRC_ROUND (0.10) for a unit declared lattice or rows
DEFAULT_EVIDENCE = {'lattice': 0.53, 'rows_columns': 0.43, 'scatter': 0.50, 'weak_margin': 0.10}


def evidence_cutoffs():
    import consts as K
    t = dict(DEFAULT_EVIDENCE)
    for k, v in (K.thresholds().get('A2_evidence') or {}).get('cutoffs', {}).items():
        t[k] = v
    return t


def _cut(kind):
    c = evidence_cutoffs()
    return c['rows_columns'] if kind in ('rows', 'columns') else c[kind]


WEAK = 'weak evidence (one example of this construction so far)'


def _fp_modules():
    import consts as K            # noqa: F401
    import loader, regions as RG, f3_fill_rows as f3
    return loader, RG, f3


def design_context(folder):
    """Ctx for a board folder: the source on the board when the design folder (parent) holds fit.json and src/source_full.npy"""
    loader, RG, f3 = _fp_modules()
    board = os.path.join(folder, BR.BOARD_FILE)
    base = os.path.dirname(os.path.abspath(folder))
    src, fit = os.path.join(base, 'src', 'source_full.npy'), os.path.join(base, 'fit.json')
    hp = os.path.join(base, 'fp_hints.json')
    if os.path.exists(src) and os.path.exists(fit):
        return loader.load_ctx(board, src, fit, hints_path=hp if os.path.exists(hp) else None)
    return loader.load_ctx(board)


def perpendicular_fraction(Q, link, tol=7.0):
    """share of the bonds (pairs closer than link) within tol degrees of one of two perpendicular directions: the best pair
    by 1-degree histogram steps. (share, bonds)"""
    from scipy.spatial import cKDTree
    pr = cKDTree(Q).query_pairs(link, output_type='ndarray')
    if len(pr) < 6:
        return None, int(len(pr))
    v = Q[pr[:, 1]] - Q[pr[:, 0]]
    a = np.mod(np.degrees(np.arctan2(v[:, 1], v[:, 0])), 90.0)
    return max(float(np.mean(np.abs(((a - a0) + 45) % 90 - 45) <= tol)) for a0 in range(90)), int(len(pr))


def source_evidence(ctx, part_names, kind):
    """measured evidence that the source around the stones of `part_names` is `kind` (lattice, rows, columns, scatter):
    {'value': share, 'min': cut-off, 'ok': bool, 'weak': bool, 'n_source': n, 'what': text} or None when there is no source.
    weak: the value passes but lies within weak_margin of its cut-off."""
    if ctx.ts is None:
        return None
    from scipy.spatial import cKDTree
    import f3_fill_rows as f3
    import consts as K
    idx = np.concatenate([ctx.part_idx(n) for n in part_names]) if part_names else np.zeros(0, int)
    if not len(idx):
        return None
    Q = ctx.P[idx]
    d, _ = cKDTree(Q).query(ctx.SB)
    Qs = ctx.SB[d <= 2.0]
    cut = _cut(kind); margin = evidence_cutoffs()['weak_margin']
    if len(Qs) < 6:
        return {'value': None, 'min': cut, 'ok': False, 'weak': False, 'n_source': int(len(Qs)), 'what': 'fewer than 6 source stones near the part'}
    link = K.FP_LINK_SRC * ctx.ps
    if kind == 'lattice':
        ang = f3.bond_angles(Qs, link)
        if len(ang) < 6:
            return {'value': None, 'min': cut, 'ok': False, 'weak': False, 'n_source': int(len(Qs)), 'what': 'fewer than 6 source bonds'}
        v, _ = f3.lattice_signature(ang)
        what = 'source lattice fraction (bonds on three directions 60 deg apart, F3)'
    elif kind in ('rows', 'columns'):
        v, nb = perpendicular_fraction(Qs, link)
        if v is None:
            return {'value': None, 'min': cut, 'ok': False, 'weak': False, 'n_source': int(len(Qs)), 'what': 'fewer than 6 source bonds'}
        what = 'share of source bonds within 7 deg of two perpendicular directions'
    else:
        d6 = cKDTree(Q).query(ctx.SB)[0] <= 6.0
        ph = f3.chain_tangents(ctx.SB[d6], link)
        near = cKDTree(Q).query(ctx.SB[d6])[0] <= 2.0
        ph = ph[near]
        v = float(np.isnan(ph).mean()) if len(ph) else 0.0
        what = 'share of source stones in no chain of 4 or more stones'
    ok = bool(v >= cut)
    return {'value': round(float(v), 3), 'min': cut, 'ok': ok, 'weak': bool(ok and abs(v - cut) < margin), 'n_source': int(len(Qs)), 'what': what}


def unit_findings(rec, ctx):
    """A2 for units: a part of kind unit declared lattice or rows, where F1's source gate (SPEC_F1_F4 0.8 A, src_round < FP_SRC_ROUND:
    the same concentric search) finds a round source unit, differs from the source."""
    if ctx.ts is None:
        return []
    import consts as K
    import regions as RG
    import f1_unit_shape as f1
    from consts import PITCH
    out = []
    for n, p in rec['parts'].items():
        if p.get('kind') != 'unit' or p.get('construction') not in ('lattice', 'rows'):
            continue
        idx = ctx.part_idx(n)
        if len(idx) < K.FP_MIN_STONES:
            continue
        nc, lab = RG.components(ctx.P[idx], K.FP_LINK_SRC * ctx.bnn)
        worst = None
        for k in range(nc):
            Qk = ctx.P[idx[lab == k]]
            if len(Qk) < K.FP_MIN_STONES:
                continue
            c = Qk.mean(0); rmax = float(np.hypot(*(Qk - c).T).max())
            if rmax < 1.5 * PITCH:
                continue
            cs, r_est, sidx, sround = f1.source_window(ctx, c, rmax)
            if len(sidx) >= 4 and sround < K.FP_SRC_ROUND and (worst is None or sround < worst[0]):
                worst = (sround, c)
        if worst:
            out.append({'part': n, 'construction': p['construction'], 'unit': True, 'evidence': {'src_round': round(float(worst[0]), 4), 'max': K.FP_SRC_ROUND},
                        'note': '%s (unit) declared %s: declared construction differs from a round source unit (src_round %.3f < %.2f at (%.1f, %.1f))' % (
                            n, p['construction'], worst[0], K.FP_SRC_ROUND, worst[1][0], worst[1][1])})
    return out


def contradictions(rec, ctx):
    """A2 findings: [{'part', 'construction', 'note', 'evidence'}]. A fill (or scatter) part declared rows / lattice / columns /
    scatter needs source evidence or a deviation citing this design's ruling."""
    names = list(rec['parts'])
    dev_parts = set()
    for dv in rec.get('deviations') or []:
        dev_parts |= set(BR.expand(dv.get('parts') or [], names))
    out = []
    for n, p in rec['parts'].items():
        if p.get('kind') not in ('fill', 'scatter') or p.get('construction') in BR.FILL_RULING_OK:
            continue
        con = p['construction']
        if n in dev_parts:
            continue
        kind = con if con in ('lattice', 'rows', 'columns', 'scatter') else None
        ev = source_evidence(ctx, [n], kind) if kind else None
        if ev and ev['ok']:
            if ev['weak']:
                out.append({'part': n, 'construction': con, 'evidence': ev, 'weak': True,
                            'note': '%s declared %s: %s: %s %.3f against a cut-off of %.3f' % (n, con, WEAK, ev['what'], ev['value'], ev['min'])})
            continue
        why = ('no source evidence (%s %s, needs >= %.2f)' % (ev['what'], ev['value'], ev['min'])) if ev else 'no source to measure and no deviation'
        out.append({'part': n, 'construction': con, 'evidence': ev,
                    'note': '%s declared %s: %s; %s' % (n, con, CONTRADICTION, why)})
    out += unit_findings(rec, ctx)
    return out


def contradictions_for_folder(folder, rec):
    return contradictions(rec, design_context(folder))


def evidence_table(rec, ctx):
    """the source evidence behind every non-contour fill part that passes by (a), recorded in the record-check output"""
    names = list(rec['parts']); out = []
    for n, p in rec['parts'].items():
        if p.get('kind') in ('fill', 'scatter') and p.get('construction') in ('lattice', 'rows', 'columns', 'scatter'):
            ev = source_evidence(ctx, [n], p['construction'])
            out.append({'part': n, 'construction': p['construction'], 'evidence': ev})
    return out


def run_record_checks(board_csv, source=None, fit=None, hints=None):
    """-> {'status', 'errors', 'path', 'sha256', 'f5': [...], 'f9': [...], 'f6': [...], 'contradictions': [...], 'evidence': [...],
           'added': [...], 'deviations': [...], 'copies': [...], 'partners': [...], 'parts': {...}}"""
    folder = os.path.dirname(os.path.abspath(board_csv))
    st, errs, rec = BR.status(folder)
    res = {'status': st, 'errors': errs, 'path': os.path.join(folder, BR.RECORD_FILE) if rec else None}
    if rec is None or st in ('invalid', 'stale'):
        return res
    import loader, f5_forced_axis as F5, f9_copies as F9, f6_density as F6
    ctx = loader.load_ctx(board_csv, source, fit, hints_path=hints) if (source and fit) else design_context(folder)   # no source given: the design folder's own, when it has one
    f5 = F5.run(ctx, rec); f9 = F9.run(ctx, rec); f6 = F6.run(ctx, rec)
    res['ctx'] = ctx
    res['f5'], res['f9'], res['f6'] = f5, f9, f6
    res['contradictions'] = contradictions(rec, ctx)
    res['evidence'] = evidence_table(rec, ctx)
    res['record'] = rec
    return res


def _flag_dict(r):
    return {k: v for k, v in r.items() if not k.startswith('_') and k not in ('unmatched',)} | \
        ({'unmatched': r['unmatched']} if r.get('unmatched') else {})


def acceptance_block(res):
    """the JSON-safe block written to acceptance.json['record']"""
    out = {'status': res['status'], 'errors': res['errors'], 'path': res.get('path')}
    rec = res.get('record')
    if rec is not None:
        out.update(design=rec.get('design'), revision=rec.get('revision'), backfilled=rec.get('backfilled'),
                   board_sha256=rec.get('board_sha256'), parts=len(rec['parts']))
        out['added'] = [{'part': n, 'why': p['added']} for n, p in rec['parts'].items() if 'added' in p]
        out['deviations'] = rec.get('deviations') or []
        out['copies'] = [{'part': n, 'copy_of': p['copy_of'], 'relation': p['relation']} for n, p in rec['parts'].items() if p.get('copy_of')]
        out['partners'] = rec.get('partners') or []
        out['intended_matches'] = rec.get('intended_matches') or []
        out['f5'] = [_flag_dict(r) for r in res['f5']]
        out['f9'] = [_flag_dict(r) for r in res['f9']]
        out['f6'] = [_flag_dict(r) for r in res['f6']]
        out['contradictions'] = [{'part': c['part'], 'construction': c['construction'], 'note': c['note'], 'weak': bool(c.get('weak')), 'unit': bool(c.get('unit'))} for c in res['contradictions']]
        out['evidence'] = res['evidence']
    return out


def section_3c(block, required=False, board_date=None):
    """lines of INSPECTION.md section 3c (without the heading). Lines with `| resolution:` need FIXED / EXPLAINED (gate)."""
    st = block.get('status', 'none')
    L = []
    if st == 'none':
        if required:
            L.append('- record: none (board built on or after %s must carry build_record.json) | resolution: ' % BR.RECORD_START_DATE)
        else:
            L.append('- no build record (board dated %s is older than %s: exempt)' % (board_date or 'unknown', BR.RECORD_START_DATE))
        return L
    if st in ('invalid', 'stale'):
        L.append('- record: %s: %s | resolution: ' % (st, '; '.join(block.get('errors', []))[:400].replace('|', '/')))
        return L
    L.append('- record: valid, %d parts, design %s %s%s' % (block['parts'], block['design'], block['revision'], ' (back-filled)' if block.get('backfilled') else ''))
    for a in block.get('added', []):
        L.append('- added part %s: %s (look: is it one the owner would accept)' % (a['part'], a['why'].replace('|', '/')))
    for d in block.get('deviations', []):
        L.append('- deviation %s: %s (%s)' % (', '.join(d['parts']), d['what'].replace('|', '/'), d['ruling']))
    for c in block.get('copies', [])[:0]:
        pass
    if block.get('copies'):
        L.append('- declared copies: %d (F9, information)' % len(block['copies']))
    for g in block.get('partners', []):
        L.append('- partners: %s with %s (%s)' % (', '.join(g['parts']), ', '.join(g['with']), g.get('note', '')))
    for m in block.get('intended_matches', []):
        L.append('- intended match: %s (%s)' % (' ~ '.join(m['regions']), m.get('measure')))
    for f in block.get('f9', []):
        if f.get('exceeds'):
            L.append('- F9 INFO: %s' % f['note'].replace('|', '/'))
    for f in block.get('f6', []):
        if f.get('status') == 'INFO':
            L.append('- F6 INFO: %s' % f['note'].replace('|', '/'))
    for f in block.get('f5', []):
        if f.get('status') == 'INFO':
            L.append('- F5 INFO: %s' % f['note'].replace('|', '/'))
    for k, c in enumerate(block.get('contradictions', [])):
        if required:
            L.append('- R-%d %s | resolution: ' % (k + 1, c['note'].replace('|', '/')))
        else:
            L.append('- R-%d %s (older board: shown for the eye, no resolution needed)' % (k + 1, c['note'].replace('|', '/')))
    if len(L) == 1:
        L.append('- nothing for the eye beyond the tiles')
    return L
