"""Build record (BUILD_RECORD_SPEC.md): what each part of a board is meant to be, written by the builder.

A record is regions and intent only, never a verdict. It sits beside final_stones_by_part.csv as build_record.json,
bound to that CSV by its sha256 (an edited board makes its record stale).

Builder side (call where the parts are created):

    from build_record import Record
    rec = Record(design="NUMB\\WB 075", revision="rev 4", written_by=__file__)
    rec.axis("mirror", kind="mirror", line=[(0, 137.57), (400, 137.57)])
    rec.part("F7", kind="fill", construction="loops", source="centre petal", spacing=(4.02, 4.3))
    rec.part("F7m", kind="fill", construction="loops", source="centre petal (mirror)",
             copy_of="F7", relation="mirror", axis="mirror")
    rec.partners(["D0", "OUT0", "OB0_*"], ["D1", "OUT1", "OB1_*"], note="the two swans")
    rec.deviation(["SC"], ruling="r024", what="scatter where the feather lines meet the body")
    rec.save(folder)       # hash of folder/final_stones_by_part.csv, then validate (raises on errors)

A part name may be a glob ("W*"); it is expanded against the CSV when saving (an exact declaration wins).
Back-filled records (written after the build, from the builder's own code and LOG) pass backfilled=True and
backfill_sources=[...] to Record().

Check a folder:   python build_record.py --check <folder>
Refusals (errors): a CSV part with no declaration or a declared part missing from the CSV; an unknown kind,
construction, relation or key; a copy_of / region_of / axis / partner name that does not exist; a deviation ruling that is
not in verdicts/rulings.tsv or belongs to another design; a hash that does not match the CSV; backfilled with no sources;
a part with neither `source` nor `added`. The fill-ruling contradiction of amendment A2 (a fill declared rows / lattice /
columns / scatter with no source evidence and no deviation) needs the source, so it is reported by record_checks.py
(and shown by --check when the design folder holds fit.json and src/source_full.npy)."""
import argparse
import csv
import fnmatch
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Deviation rulings table (id, design, scope, text). Default: the bundled rulings.tsv
# (header only); point RH_RULINGS at your own table to cite rulings.
RULINGS = os.environ.get('RH_RULINGS', os.path.join(HERE, 'rulings.tsv'))

RECORD_VERSION = 1
RECORD_FILE = 'build_record.json'
BOARD_FILE = 'final_stones_by_part.csv'
# Boards built on or after this date must carry a valid record (gate.py). The lead sets it when merging the helper.
RECORD_START_DATE = '2026-11-11'

KINDS = ('unit', 'fill', 'line', 'course', 'dot', 'scatter', 'ground', 'text')
CONSTRUCTIONS = ('loops', 'rows', 'contour_rows', 'lattice', 'columns', 'rings', 'spine', 'axis', 'outline', 'chain',
                 'stamp', 'scatter', 'single')
FILL_RULING_OK = ('contour_rows', 'loops', 'rings')       # constructions a fill may declare without evidence (AGENTS: adaptive contour)
RELATIONS = ('translate', 'rotate', 'mirror', 'rotate+mirror')
AXIS_KINDS = ('mirror', 'rotation')
PART_KEYS = ('kind', 'construction', 'source', 'added', 'region_of', 'copy_of', 'relation', 'transform', 'axis', 'trim',
             'spacing_mm')
TOP_KEYS = ('record_version', 'design', 'revision', 'board', 'board_sha256', 'written_by', 'backfilled', 'backfill_sources',
            'axes', 'parts', 'partners', 'intended_matches', 'deviations')
TRIM_KINDS = {'strip': ('from_mm', 'to_mm', 'half_width_mm'), 'disc': ('centre_mm', 'radius_mm'),
              'polygon': ('points_mm',), 'source_absent': ('within_mm',), 'near_part': ('part', 'within_mm'),
              'board_edge': ('margin_mm',)}
TRIM_OPTIONAL = ('name', 'board_mm')


class RecordError(ValueError):
    pass


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def csv_parts(csv_path):
    """part names of final_stones_by_part.csv in first-seen order"""
    seen = []
    with open(csv_path, encoding='utf-8', newline='') as f:
        rd = csv.reader(f)
        head = [h.strip().lower() for h in next(rd)]
        ip = head.index('part')
        for r in rd:
            if r and r[ip] not in seen:
                seen.append(r[ip])
    return seen


def norm_design(d):
    return str(d).replace('/', '\\').strip().casefold()


def load_rulings(path=RULINGS):
    out = {}
    with open(path, encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            out[r['id']] = r
    return out


def rotation(deg, about):
    """2x3 matrix of a rotation by `deg` degrees (x' = c x - s y, y' = s x + c y, in board coordinates) about a point"""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    ax, ay = float(about[0]), float(about[1])
    return [[round(c, 10), round(-s, 10), round(ax - c * ax + s * ay, 6)],
            [round(s, 10), round(c, 10), round(ay - s * ax - c * ay, 6)]]


def translation(dx, dy):
    return [[1.0, 0.0, round(float(dx), 6)], [0.0, 1.0, round(float(dy), 6)]]


def mirror_matrix(p0, p1):
    """2x3 matrix of the reflection in the line through p0 and p1"""
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    n = math.hypot(dx, dy)
    dx, dy = dx / n, dy / n
    a, b = dx * dx - dy * dy, 2 * dx * dy              # reflection about a line with direction (dx, dy) through the origin
    tx = x0 - (a * x0 + b * y0)
    ty = y0 - (b * x0 - a * y0)
    return [[a, b, tx], [b, -a, ty]]


def axis_matrix(axis):
    """the reflection of a declared mirror axis (line_mm)"""
    p0, p1 = axis['line_mm']
    return mirror_matrix(p0, p1)


class Record:
    def __init__(self, design, revision, written_by, backfilled=False, backfill_sources=None, board=BOARD_FILE):
        self.d = {'record_version': RECORD_VERSION, 'design': design, 'revision': revision, 'board': board,
                  'board_sha256': '', 'written_by': os.path.basename(str(written_by)) if written_by else '',
                  'backfilled': bool(backfilled), 'backfill_sources': list(backfill_sources or []),
                  'axes': [], 'parts': {}, 'partners': [], 'intended_matches': [], 'deviations': []}
        self._globs = []                                 # (pattern, spec): expanded at save time

    # ------------------------------------------------------------------ declarations
    def axis(self, name, kind, line=None, centre=None, fold=None):
        a = {'name': name, 'kind': kind}
        if line is not None:
            a['line_mm'] = [[float(p[0]), float(p[1])] for p in line]
        if centre is not None:
            a['centre_mm'] = [float(centre[0]), float(centre[1])]
        if fold is not None:
            a['fold'] = int(fold)
        self.d['axes'].append(a)

    def part(self, name, kind, construction, source=None, added=None, region_of=None, copy_of=None, relation=None,
             transform=None, axis=None, trim=None, spacing=None):
        spec = {'kind': kind, 'construction': construction}
        for k, v in (('source', source), ('added', added), ('region_of', region_of), ('copy_of', copy_of),
                     ('relation', relation), ('transform', transform), ('axis', axis), ('trim', trim)):
            if v is not None:
                spec[k] = v
        if spacing is not None:
            spec['spacing_mm'] = [float(spacing[0]), float(spacing[1])]
        if any(c in name for c in '*?['):
            self._globs.append((name, spec))
        else:
            self.d['parts'][name] = spec

    def partners(self, parts, with_, relation='pair', note=''):
        self.d['partners'].append({'parts': list(parts), 'with': list(with_), 'relation': relation, 'note': note})

    def match(self, regions, measure='stones_per_10mm'):
        self.d['intended_matches'].append({'regions': list(regions), 'measure': measure})

    def deviation(self, parts, ruling, what):
        self.d['deviations'].append({'parts': list(parts), 'ruling': ruling, 'what': what})

    # ------------------------------------------------------------------ output
    def save(self, folder, strict=True):
        """expand globs against the CSV, bind the record to the CSV by hash, validate, write build_record.json.
        strict: raise RecordError on any validation error (default). A back-fill that leaves a part undeclared passes
        strict=False and gets the errors back."""
        csv_path = os.path.join(folder, self.d['board'])
        names = csv_parts(csv_path)
        for pat, spec in self._globs:
            for n in names:
                if fnmatch.fnmatchcase(n, pat) and n not in self.d['parts']:
                    self.d['parts'][n] = json.loads(json.dumps(spec))
        self.d['parts'] = {n: self.d['parts'][n] for n in names if n in self.d['parts']} | \
            {n: s for n, s in self.d['parts'].items() if n not in names}
        self.d['board_sha256'] = file_sha256(csv_path)
        errors = validate(self.d, folder)
        if errors and strict:
            raise RecordError('; '.join(errors))
        with open(os.path.join(folder, RECORD_FILE), 'w', encoding='utf-8', newline='\n') as f:
            json.dump(self.d, f, indent=1)
            f.write('\n')
        return errors


# ---------------------------------------------------------------------- reading and validating
def load(folder):
    """the record dict of a board folder, or None when there is none"""
    p = os.path.join(folder, RECORD_FILE)
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def expand(patterns, names):
    out = []
    for p in patterns:
        out += [n for n in names if fnmatch.fnmatchcase(n, p) and n not in out]
    return out


def _check_trim(where, trims, names, errors):
    if not isinstance(trims, list):
        errors.append('%s: trim must be a list of regions' % where)
        return
    for t in trims:
        k = t.get('kind') if isinstance(t, dict) else None
        if k not in TRIM_KINDS:
            errors.append('%s: unknown trim kind %r (allowed: %s)' % (where, k, ', '.join(TRIM_KINDS)))
            continue
        need = TRIM_KINDS[k]
        for key in need:
            if key not in t:
                errors.append('%s: trim %s needs %s' % (where, k, key))
        for key in t:
            if key not in need and key != 'kind' and key not in TRIM_OPTIONAL:
                errors.append('%s: trim %s has unknown key %s' % (where, k, key))
        if k == 'near_part' and t.get('part') not in names:
            errors.append('%s: trim near_part names a part that does not exist: %s' % (where, t.get('part')))


def validate(rec, folder=None, csv_names=None, rulings=None):
    """the structural refusals of the spec section 2. Returns a list of error strings (empty = valid)."""
    errors = []
    for k in rec:
        if k not in TOP_KEYS:
            errors.append('unknown key %r (a record holds regions and intent only: no verdicts, no expected values)' % k)
    if rec.get('record_version') != RECORD_VERSION:
        errors.append('record_version must be %d' % RECORD_VERSION)
    for k in ('design', 'revision', 'board', 'board_sha256', 'written_by', 'backfilled', 'backfill_sources', 'parts'):
        if k not in rec:
            errors.append('missing field %s' % k)
    if rec.get('backfilled') and not rec.get('backfill_sources'):
        errors.append('backfilled is true but backfill_sources is empty (name the files and LOG rows used)')
    parts = rec.get('parts') or {}
    # 5. the hash
    if folder is not None:
        csv_path = os.path.join(folder, rec.get('board') or BOARD_FILE)
        if not os.path.exists(csv_path):
            errors.append('board file %s not found' % csv_path)
        else:
            if csv_names is None:
                csv_names = csv_parts(csv_path)
            if rec.get('board_sha256') != file_sha256(csv_path):
                errors.append('hash mismatch: the record describes a different board (stale record; edit the board and the record must be rewritten)')
    if csv_names is not None:
        # 1. coverage both ways
        for n in csv_names:
            if n not in parts:
                errors.append('part %s is in the board but has no declaration' % n)
        for n in parts:
            if n not in csv_names:
                errors.append('part %s is declared but is not in the board' % n)
    names = set(parts)
    axes = {}
    for a in rec.get('axes') or []:
        if a.get('kind') not in AXIS_KINDS:
            errors.append('axis %s: kind must be one of %s' % (a.get('name'), ', '.join(AXIS_KINDS)))
        elif a['kind'] == 'mirror' and 'line_mm' not in a:
            errors.append('axis %s: a mirror axis needs line_mm' % a.get('name'))
        elif a['kind'] == 'rotation' and 'centre_mm' not in a:
            errors.append('axis %s: a rotation axis needs centre_mm' % a.get('name'))
        for key in a:
            if key not in ('name', 'kind', 'line_mm', 'centre_mm', 'fold'):
                errors.append('axis %s: unknown key %s' % (a.get('name'), key))
        axes[a.get('name')] = a
    for n, p in parts.items():
        # 2. keys, kind, construction
        for k in p:
            if k not in PART_KEYS:
                errors.append('part %s: unknown key %r' % (n, k))
        if p.get('kind') not in KINDS:
            errors.append('part %s: unknown kind %r (allowed: %s)' % (n, p.get('kind'), ', '.join(KINDS)))
        if p.get('construction') not in CONSTRUCTIONS:
            errors.append('part %s: unknown construction %r (allowed: %s)' % (n, p.get('construction'), ', '.join(CONSTRUCTIONS)))
        if ('source' in p) == ('added' in p):
            errors.append('part %s: needs exactly one of `source` (the source structure it rebuilds) or `added` (why it was added)' % n)
        if 'spacing_mm' in p:
            sp = p['spacing_mm']
            if not (isinstance(sp, list) and len(sp) == 2 and 0 < sp[0] <= sp[1]):
                errors.append('part %s: spacing_mm must be [low, high]' % n)
        # 3. names
        if p.get('region_of') is not None and p['region_of'] not in names:
            errors.append('part %s: region_of names a part that does not exist: %s' % (n, p['region_of']))
        if p.get('copy_of') is not None:
            if p['copy_of'] not in names:
                errors.append('part %s: copy_of names a part that does not exist: %s' % (n, p['copy_of']))
            elif p['copy_of'] == n:
                errors.append('part %s: copy_of itself' % n)
            rel = p.get('relation')
            if rel not in RELATIONS:
                errors.append('part %s: copy_of needs relation in %s' % (n, ', '.join(RELATIONS)))
            elif rel == 'mirror' and 'transform' not in p and p.get('axis') is None:
                errors.append('part %s: a mirror copy needs `axis` (a declared mirror axis) or a transform' % n)
            elif rel != 'mirror' and 'transform' not in p:
                errors.append('part %s: a %s copy needs `transform` (2x3 matrix)' % (n, rel))
        elif p.get('relation') is not None or 'transform' in p:
            errors.append('part %s: relation / transform without copy_of' % n)
        if 'transform' in p:
            t = p['transform']
            if not (isinstance(t, list) and len(t) == 2 and all(isinstance(r, list) and len(r) == 3 for r in t)):
                errors.append('part %s: transform must be a 2x3 matrix' % n)
        if p.get('axis') is not None and (p['axis'] not in axes or axes[p['axis']].get('kind') != 'mirror'):
            errors.append('part %s: axis %r is not a declared mirror axis' % (n, p.get('axis')))
        if 'trim' in p:
            _check_trim('part %s' % n, p['trim'], names, errors)
    # copy chains must not loop
    for n in parts:
        seen, c = set(), n
        while parts.get(c, {}).get('copy_of') is not None:
            if c in seen:
                errors.append('part %s: copy_of chain loops' % n)
                break
            seen.add(c); c = parts[c]['copy_of']
    for g in rec.get('partners') or []:
        for key in g:
            if key not in ('parts', 'with', 'relation', 'note'):
                errors.append('partners: unknown key %s' % key)
        for side in ('parts', 'with'):
            for pat in g.get(side) or []:
                if not expand([pat], list(names)):
                    errors.append('partners: %r (%s) matches no part' % (pat, side))
        if not g.get('parts') or not g.get('with'):
            errors.append('partners: both `parts` and `with` are needed')
    for m in rec.get('intended_matches') or []:
        for key in m:
            if key not in ('regions', 'measure'):
                errors.append('intended_matches: unknown key %s' % key)
        for pat in m.get('regions') or []:
            if not expand([pat], list(names)):
                errors.append('intended_matches: region %r matches no part' % pat)
    # 4. deviations: a ruling of this design
    if rulings is None:
        try:
            rulings = load_rulings()
        except OSError:
            rulings = {}
    for dv in rec.get('deviations') or []:
        for key in dv:
            if key not in ('parts', 'ruling', 'what'):
                errors.append('deviations: unknown key %s' % key)
        rid = dv.get('ruling')
        r = rulings.get(rid)
        if r is None:
            errors.append('deviation cites %r, which is not in the rulings table (RH_RULINGS)' % rid)
        elif r.get('scope') == 'general' or norm_design(r['design']) != norm_design(rec.get('design', '')):
            errors.append('deviation cites %s, a ruling for %s, not for this design (%s)' % (rid, r['design'], rec.get('design')))
        for pat in dv.get('parts') or []:
            if not expand([pat], list(names)):
                errors.append('deviations: %r matches no part' % pat)
    return errors


def status(folder):
    """('none' | 'valid' | 'invalid' | 'stale', errors, record) for a board folder"""
    rec = load(folder)
    if rec is None:
        return 'none', [], None
    errs = validate(rec, folder)
    stale = [e for e in errs if e.startswith('hash mismatch')]
    if stale:
        return 'stale', errs, rec
    return ('invalid' if errs else 'valid'), errs, rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--check', required=True, metavar='FOLDER', help='a board folder holding final_stones_by_part.csv and build_record.json')
    a = ap.parse_args(argv)
    st, errs, rec = status(a.check)
    if st == 'none':
        print('no build_record.json in %s' % a.check)
        return 2
    print('%s: %s (%d parts, backfilled=%s)' % (a.check, st.upper(), len(rec.get('parts', {})), rec.get('backfilled')))
    for e in errs:
        print('  - ' + e)
    if st in ('valid', 'invalid'):
        sys.path.insert(0, HERE)
        try:
            import record_checks as RC
            for f in RC.contradictions_for_folder(a.check, rec):
                print('  - REPORT (A2): %s' % f['note'])
        except Exception as e:                           # no source for this design: the A2 evidence cannot be computed
            print('  (fill-ruling evidence not computed: %s)' % e)
    return 1 if errs else 0


if __name__ == '__main__':
    sys.exit(main())
