"""Name <-> file index for the exact-circle catalogue.

A design is referred to by its source path as recorded in the SVG header (for example
``artist\\series\\618``), without the drive prefix or the ``.cdr`` suffix. The index is
built from each SVG's header and cached in the workspace. Designs in a ``2in1`` folder
are listed but marked excluded.
"""
import json
import re
from pathlib import Path

from . import config

_HEADER = re.compile(r'<!--\s*rhinestone template\s*\|\s*(\{.*?\})\s*-->', re.S)


def _excluded_files():
    out = set()
    if config.EXCLUDED_2IN1.exists():
        for line in config.EXCLUDED_2IN1.read_text(encoding='utf-8').splitlines():
            if line and not line.startswith('#'):
                out.add(line.split('\t')[0].strip())
    return out


def build_index(folder=None):
    folder = Path(folder or config.VECTOR_SVG)
    excluded = _excluded_files()
    rows = []
    for svg in sorted(folder.glob('*.svg')):
        with open(svg, 'rb') as fh:
            head = fh.read(2000).decode('utf-8', errors='replace')
        m = _HEADER.search(head)
        meta = {}
        if m:
            try:
                meta = json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
        cdr = meta.get('source_cdr', '')
        name = re.sub(r'\.cdr$', '', re.sub(r'^[a-z]:\\', '', cdr.replace('/', '\\')), flags=re.I)
        rows.append({
            'name': name, 'file': svg.name, 'stones': meta.get('stones'), 'hole': meta.get('hole_mm'),
            'source_cdr': cdr,
            'excluded': svg.name in excluded or '\\2in1\\' in cdr.lower(),
        })
    return rows


def index(refresh=False):
    cache = config.workspace() / 'catalogue_index.json'
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding='utf-8'))
    rows = build_index()
    cache.write_text(json.dumps(rows, indent=0), encoding='utf-8')
    return rows


def resolve(name_or_path):
    """A design name, a catalogue file name or a path -> (svg path, name). Raises if excluded or unknown."""
    p = Path(name_or_path)
    if p.suffix.lower() in ('.svg', '.npy') and p.exists():
        return p, None
    key = str(name_or_path).strip().lower().replace('/', '\\')
    key = re.sub(r'^[a-z]:\\', '', key)
    key = re.sub(r'\.cdr$', '', key)
    rows = index()
    hits = [r for r in rows if r['name'].lower() == key or r['file'].lower() == key
            or r['file'].lower() == key + '.svg']
    if not hits:
        raise KeyError(f'design not in the catalogue: {name_or_path}')
    row = hits[0]
    if row['excluded']:
        raise PermissionError(f'{row["name"]} is in a 2in1 folder: excluded from all work')
    return config.VECTOR_SVG / row['file'], row['name']


def search(text, limit=200):
    text = text.lower().strip()
    rows = [r for r in index() if not r['excluded']]
    if text:
        words = text.replace('/', '\\').split()
        rows = [r for r in rows if all(w in r['name'].lower() or w in r['file'].lower() for w in words)]
    return rows[:limit]
