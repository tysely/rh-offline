"""Write an inspection's answers into INSPECTION.md from a JSON file, so no one hand-edits the tables.
The answers must come from actually looking at the pictures; this only types them in.

usage: python physinspect/fill_form.py --form inspection/INSPECTION.md --answers answers.json

answers.json:
{"inspector": "model or person", "date": "YYYY-MM-DD",
 "board": {"Silhouette": "...", "Centre": "...", "Edges": "...", "Fills": "...", "No orphan": "...",
           "Symmetry": "...", "One concrete difference": "..."},     # key = the start of the question
 "waivers": ["D2, D4: ...", "..."],
 "l2": {"L2-1": "EXPLAINED: reason of at least 5 words", "not run": "EXPLAINED: ..."},   # section 3b; only what you were given
 "l3c": {"R-1": "EXPLAINED: reason of at least 5 words", "record": "EXPLAINED: ..."},   # section 3c (build record); only what you were given
 "tiles": {"r1c1": ["PASS", "what I saw"], "r1c4": ["WAIVE", "..."]}}
Existing answers are replaced; a resolution is typed only for an id you give (l2, l3c): none is ever invented. Run gate.py afterwards."""
import argparse
import json
import re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--form', required=True); ap.add_argument('--answers', required=True)
    a = ap.parse_args()
    s = open(a.form, encoding='utf-8').read(); ans = json.load(open(a.answers, encoding='utf-8'))
    s = re.sub(r'(?m)^Inspector \(model or person\):.*$', 'Inspector (model or person): ' + ans['inspector'], s)
    s = re.sub(r'(?m)^Date:.*$', 'Date: ' + ans['date'], s)
    lines = s.split('\n'); out = []; sec = None; waived = False
    for ln in lines:
        if ln.startswith('## '):
            sec = ln[3:5]
        if sec == '2.' and ln.startswith('- ') and ':' in ln:
            q = ln[2:ln.index(':')]
            for k, v in ans.get('board', {}).items():
                if q.startswith(k):
                    ln = '- %s: %s' % (q, v)
        elif sec == '3.' and ln.startswith('- '):
            if waived:
                continue                       # drop the old waiver lines; the new list was written once
            out += ['- ' + w for w in ans.get('waivers', [])] or ['- none']
            waived = True
            continue
        elif sec == '3b' and ln.startswith('- ') and '| resolution:' in ln:
            head = ln.rsplit('| resolution:', 1)[0]
            key = (re.match(r'- (L2-\d+)', head) or [None, 'not run' if head.startswith('- not run') else None])[1]
            if key in ans.get('l2', {}):
                ln = head + '| resolution: ' + str(ans['l2'][key]).replace('|', '/')
        elif sec == '3c' and ln.startswith('- ') and '| resolution:' in ln:
            head = ln.rsplit('| resolution:', 1)[0]
            key = (re.match(r'- (R-\d+)', head) or [None, 'record' if head.startswith('- record:') else None])[1]
            if key in ans.get('l3c', {}):
                ln = head + '| resolution: ' + str(ans['l3c'][key]).replace('|', '/')
        elif sec == '4.' and ln.startswith('| r'):
            c = [x.strip() for x in ln.strip().strip('|').split('|')]
            if c[0] in ans.get('tiles', {}):
                v, note = ans['tiles'][c[0]]
                ln = '| %s | %s | %s | %s | %s |' % (c[0], c[1], c[2], v, note.replace('|', '/'))
        out.append(ln)
    open(a.form, 'w', encoding='utf-8').write('\n'.join(out))
    missing = [t for t in re.findall(r'(?m)^\| (r\d+c\d+) ', s) if t not in ans.get('tiles', {})]
    print('filled %s; tiles without an answer: %s' % (a.form, ', '.join(missing) or 'none'))


if __name__ == '__main__':
    main()
