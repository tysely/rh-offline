"""Delivery gate: a board may be delivered (final/) only when its physical inspection is complete and resolved.

usage: python physinspect/gate.py --inspection inspection/ [--final final/]

PASS needs all of:
  1. hard checks: min centre-to-centre >= MIN_D (common.py: 3.9 mm), no hole outside
     the board, declared symmetry within 0.05 mm;
  2. INSPECTION.md belongs to the inspected board (same board hash) and names the inspector and date;
  3. every whole-board question in section 2 is answered;
  4. every tile in section 4 has verdict PASS or WAIVE (a WAIVE needs a note); none is FIX or empty;
  5. every marker (D1, D2 ...) is either gone or listed in section 3 with a reason;
  6. construction fingerprints (L2, W4): acceptance.json has the "fingerprints" key (an older inspection is refused);
     when they ran, every flag id (L2-1 ...) is in section 3b with `FIXED` or `EXPLAINED: <reason of 5+ words>`;
     when they did not run (no --source/--fit), section 3b holds an `EXPLAINED:` reason of 5+ words. A fingerprint
     flags, it never accepts: the explanation is shown to the owner in GATE.json;
  6b. build record (BUILD_RECORD_SPEC.md): a board built on or after build_record.RECORD_START_DATE needs a valid
     build_record.json beside its CSV (the hash is re-checked here), or a section 3c line `- record: ... | resolution:
     EXPLAINED: <5+ words>`; an A2 fill-ruling contradiction (3c, R-n) needs the same. An older board is exempt;
  7. with --final: final/final_stones.csv is the inspected board (max deviation 0.01 mm) and final_board.svg has
     the same stones.
Writes GATE.json next to INSPECTION.md and exits 1 on FAIL."""
import argparse
import json
import os
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MIN_D, load_board   # noqa: E402
import build_record as BRC             # noqa: E402


def _resolution(text):
    """-> 'FIXED' | the reason of an EXPLAINED resolution (5+ words) | None"""
    t = text.strip()
    if re.fullmatch(r'FIXED\.?', t, re.I): return 'FIXED'
    m = re.match(r'EXPLAINED:\s*(.*)$', t, re.I | re.S)
    if m and len(re.findall(r'\w+', m.group(1))) >= 5: return 'EXPLAINED: ' + m.group(1).strip()
    return None


def fingerprint_checks(acc, txt, fails):
    """W4: construction fingerprints must have run, and every flag must be fixed or explained. Returns the GATE.json block."""
    fp = acc.get('fingerprints')
    if fp is None:
        fails.append('inspection predates W4 (no fingerprints in acceptance.json); re-run inspect_board.py')
        return {'run': None}
    sec = ''
    if '## 3b.' in txt:
        sec = txt.split('## 3b.', 1)[1].split('## 4.')[0].split('## 3c.')[0]
    lines = {}                                   # id or 'not run' -> resolution text
    for l in sec.splitlines():
        if '| resolution:' not in l: continue
        head, res_ = l.rsplit('| resolution:', 1)
        m = re.match(r'-\s+(L2-\d+)', head)
        lines[m.group(1) if m else ('not run' if head.startswith('- not run') else head)] = res_.strip()
    out = {'run': bool(fp.get('run')), 'thresholds_date': fp.get('thresholds_date'), 'flags': len(fp.get('flags', [])),
           'flags_explained': 0, 'explained': []}
    if not fp.get('run'):
        out['reason'] = fp.get('reason')
        r = _resolution(lines.get('not run', ''))
        if r is None or r == 'FIXED':
            fails.append('fingerprints not run and not explained (section 3b needs `EXPLAINED:` and a reason of 5+ words)')
        else:
            out['flags_explained'] = 1; out['explained'].append({'id': 'not run', 'reason': r})
        for f in (acc.get('record') or {}).get('f5_flags', []):
            r = _resolution(lines.get(f['id'], ''))
            if r is None: fails.append('%s (%s %s) unexplained' % (f['id'], f['fp'], f['region']))
            else: out['flags_explained'] += 1; out['explained'].append({'id': f['id'], 'fp': f['fp'], 'region': f['region'], 'note': f.get('note'), 'reason': r})
        return out
    extra = [f for f in (acc.get('record') or {}).get('f5_flags', []) if not fp.get('run')]   # F5 flags when F1/F3/F4 did not run
    out['flags'] += len(extra)
    for f in list(fp.get('flags', [])) + extra:
        r = _resolution(lines.get(f['id'], ''))
        if r is None:
            fails.append('%s (%s %s) unexplained' % (f['id'], f['fp'], f['region']))
        else:
            out['flags_explained'] += 1
            out['explained'].append({'id': f['id'], 'fp': f['fp'], 'region': f['region'], 'note': f.get('note'), 'reason': r})
    return out


def record_checks(acc, txt, fails):
    """build record (BUILD_RECORD_SPEC.md section 5, amendment A2): a board built on or after the start date must carry a valid
    record, unless section 3c explains why in 5+ words; a stale hash, an invalid record or an A2 fill-ruling contradiction
    needs the same. An older board is exempt (a record, if present, must validate). Fail-closed."""
    import datetime
    rc = acc.get('record')
    sec = ''
    if '## 3c.' in txt:
        sec = txt.split('## 3c.', 1)[1].split('## 4.')[0]
    lines = {}
    for l in sec.splitlines():
        if '| resolution:' not in l: continue
        head, res_ = l.rsplit('| resolution:', 1)
        m = re.match(r'-\s+(R-\d+)', head)
        lines[m.group(1) if m else ('record' if head.startswith('- record:') else head)] = res_.strip()
    out = {'status': None}
    if rc is None:                                   # an inspection written before build records existed
        bf = acc.get('board_file')
        d = datetime.date.fromtimestamp(os.path.getmtime(bf)).isoformat() if bf and os.path.exists(bf) else None
        if d and d >= BRC.RECORD_START_DATE:
            fails.append('inspection predates build records and the board is dated %s (on or after %s); re-run inspect_board.py' % (d, BRC.RECORD_START_DATE))
        out['status'] = 'older inspection'
        return out
    st = rc.get('status'); required = bool(rc.get('required')); errors = rc.get('errors', [])
    if rc.get('path') and os.path.exists(rc['path']):          # the hash is re-checked at gate time: an edited board makes the record stale
        st2, errors2, _ = BRC.status(os.path.dirname(rc['path']))
        if st2 != st:
            st, errors = st2, errors2
    out.update(status=st, required=required, board_date=rc.get('board_date'))
    if st == 'none' and not required:
        out['exempt'] = 'board older than %s' % BRC.RECORD_START_DATE
        return out
    if st != 'valid':
        r = _resolution(lines.get('record', ''))
        what = {'none': 'no build record (board dated %s)' % rc.get('board_date'), 'stale': 'stale build record (hash does not match the board)',
                'invalid': 'invalid build record: ' + '; '.join(errors)[:200]}.get(st, st)
        if r is None or r == 'FIXED':
            fails.append('%s and not explained (section 3c needs `EXPLAINED:` and a reason of 5+ words)' % what)
        else:
            out['explained'] = [{'id': 'record', 'what': what, 'reason': r}]
        return out
    out.update(design=rc.get('design'), revision=rc.get('revision'), backfilled=rc.get('backfilled'), added=rc.get('added', []),
               deviations=rc.get('deviations', []), contradictions=len(rc.get('contradictions', [])), weak=[c['part'] for c in rc.get('contradictions', []) if c.get('weak')], explained=[])
    for k, c in enumerate(rc.get('contradictions', [])):
        if not required: continue                       # an older board: shown in 3c, not required
        rid = 'R-%d' % (k + 1)
        r = _resolution(lines.get(rid, ''))
        if r is None: fails.append('%s (%s) unexplained: %s' % (rid, c['part'], c['note'][:140]))
        else: out['explained'].append({'id': rid, 'part': c['part'], 'reason': r})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--inspection', required=True); ap.add_argument('--final')
    a = ap.parse_args()
    acc = json.load(open(os.path.join(a.inspection, 'acceptance.json'), encoding='utf-8'))
    txt = open(os.path.join(a.inspection, 'INSPECTION.md'), encoding='utf-8').read()
    fails, notes = [], []
    ph = acc['physical']
    if ph['min_c2c'] < MIN_D - 1e-9: fails.append('min centre-to-centre %.3f < %.1f' % (ph['min_c2c'], MIN_D))
    if ph['holes_outside_board']: fails.append('%d holes outside the board' % ph['holes_outside_board'])
    if acc.get('symmetry') not in (None, 'none') and (acc.get('symmetry_mismatch_mm') or 0) > 0.05:
        fails.append('declared %s symmetry broken by %.3f mm' % (acc['symmetry'], acc['symmetry_mismatch_mm']))
    if acc['board_hash'] not in txt: fails.append('INSPECTION.md is for a different board (hash %s); re-run inspect_board.py and inspect again' % acc['board_hash'])
    m = re.search(r'^Inspector \(model or person\):[ \t]*(\S.*)$', txt, re.M)
    if not m: fails.append('inspector not named')
    m = re.search(r'^Date:[ \t]*(\S.*)$', txt, re.M)
    if not m: fails.append('date missing')
    sec2 = txt.split('## 2.')[1].split('## 3.')[0] if '## 2.' in txt else ''
    for line in sec2.splitlines():
        if line.startswith('- ') and ':' in line and not line.split(':', 1)[1].strip():
            fails.append('whole-board question unanswered: ' + line[2:].split(':')[0])
    sec3 = txt.split('## 3.')[1].split('## 4.')[0].split('## 3b.')[0] if '## 3.' in txt else ''
    waived = set(re.findall(r'\bD\d+\b', sec3))
    for mk in acc['markers']:
        if mk['id'] not in waived: fails.append('marker %s (%s at %.1f, %.1f) neither fixed nor waived' % (mk['id'], mk['type'], mk['x'], mk['y']))
    rows = [l for l in txt.split('## 4.')[1].splitlines() if l.startswith('| r')] if '## 4.' in txt else []
    tile_ids = {t['id'] for t in acc['tiles']}; seen = set()
    for l in rows:
        c = [x.strip() for x in l.strip().strip('|').split('|')]
        tid, verdict, note = c[0], (c[3] if len(c) > 3 else '').upper(), (c[4] if len(c) > 4 else '')
        seen.add(tid)
        if verdict not in ('PASS', 'WAIVE'): fails.append('tile %s verdict "%s" (needs PASS or WAIVE)' % (tid, verdict or 'empty'))
        elif not note: fails.append('tile %s has no note of what was seen' % tid)
    for t in sorted(tile_ids - seen): fails.append('tile %s not reviewed' % t)
    fpres = fingerprint_checks(acc, txt, fails)
    recres = record_checks(acc, txt, fails)
    if a.final:
        F, _ = load_board(os.path.join(a.final, 'final_stones.csv'))
        B, _ = load_board(acc['board_file']) if os.path.exists(acc['board_file']) else (None, None)
        if B is None: notes.append('inspected board file not found; final/ compared by hash only')
        else:
            if len(F) != len(B) or cKDTree(B).query(F)[0].max() > 0.01: fails.append('final/final_stones.csv is not the inspected board')
        svg = os.path.join(a.final, 'final_board.svg')
        if os.path.exists(svg):
            S, _ = load_board(svg)
            if len(S) != len(F) or cKDTree(F).query(S)[0].max() > 0.01: fails.append('final_board.svg differs from final_stones.csv')
        else: fails.append('final_board.svg missing')
    res = {'verdict': 'PASS' if not fails else 'FAIL', 'failures': fails, 'notes': notes, 'board_hash': acc['board_hash'],
           'markers': len(acc['markers']), 'tiles': len(tile_ids), 'fingerprints': fpres, 'record': recres}
    json.dump(res, open(os.path.join(a.inspection, 'GATE.json'), 'w'), indent=1)
    print(res['verdict']); [print('  -', f) for f in fails]
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
