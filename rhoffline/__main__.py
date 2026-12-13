"""RH Offline command line.

  python -m rhoffline gui
  python -m rhoffline reduce --design "artist\\series\\618" [--board small|big] [--scale S] [--out DIR]
  python -m rhoffline read   --design NAME --out recipe.json        (reading + default plan, no build)
  python -m rhoffline build  --recipe recipe.json --out DIR          (rebuild from an edited recipe)
  python -m rhoffline inspect --board DIR                            (tiles + INSPECTION.md form)
  python -m rhoffline check-courses --board FILE --plan FILE --out FILE (emitted courses and attachments)
  python -m rhoffline gate   --board DIR
  python -m rhoffline search TEXT
  python -m rhoffline png CARD.png|CARD.jpg [--out DIR]                (dark-panel editable master + SS10 candidates)
  python -m rhoffline card CARD.jpg [--count N] [--name NAME] [--corel] (light-panel catalogue card: master, units, both boards)
"""
import argparse
import sys
from pathlib import Path

from . import catalogue, pipeline as PL, source
from .export import read_recipe, write_recipe


def main(argv=None):
    ap = argparse.ArgumentParser(prog='rhoffline', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd')
    sub.add_parser('gui')
    r = sub.add_parser('reduce')
    r.add_argument('--design', required=True)
    r.add_argument('--board', default='small', choices=['small', 'big'])
    r.add_argument('--scale', type=float)
    r.add_argument('--rotation', type=int, choices=[0, 90])
    r.add_argument('--out')
    r.add_argument('--revision')
    r.add_argument('--inspect', action='store_true', help='also write the inspection tiles and form')
    rd = sub.add_parser('read')
    rd.add_argument('--design', required=True)
    rd.add_argument('--board', default='small', choices=['small', 'big'])
    rd.add_argument('--out', required=True)
    rd.add_argument('--construction', help='optional source interpretation map (PNG)')
    b = sub.add_parser('build')
    b.add_argument('--recipe', required=True)
    b.add_argument('--out')
    b.add_argument('--revision')
    i = sub.add_parser('inspect')
    i.add_argument('--board', required=True)
    i.add_argument('--symmetry', default='none')
    cc = sub.add_parser('check-courses', help='check declared ordered courses on a saved board CSV')
    cc.add_argument('--board', required=True)
    cc.add_argument('--plan', required=True)
    cc.add_argument('--out', required=True)
    gt = sub.add_parser('gate')
    gt.add_argument('--board', required=True)
    s = sub.add_parser('search')
    s.add_argument('text', nargs='*')
    from . import png_workflow
    png_workflow.add_arguments(sub.add_parser('png', help='recover a dark-panel PNG or JPEG and build both SS10 boards'))
    from . import card_workflow
    card_workflow.add_arguments(sub.add_parser('card', help='catalogue card: master, ornament review or both SS10 boards'))
    traced = sub.add_parser('fit-traces', help='fit connected courses and sparse fields from reviewed ornament guides')
    traced.add_argument('recipe')
    traced.add_argument('out')
    radial = sub.add_parser('scan-radial', help='measure rotational repeats in recovered ornaments')
    radial.add_argument('source')
    radial.add_argument('out')
    radial.add_argument('--tolerance-px',type=float,default=2.)
    crown = sub.add_parser('fit-crown',help='fit a guided mirrored crown to a detected repeat')
    crown.add_argument('recipe')
    crown.add_argument('out')
    crown.add_argument('--full',action='store_true')
    scan = sub.add_parser('scan-branches', help='find paired forks on a recovered source')
    scan.add_argument('source')
    scan.add_argument('output')
    scan.add_argument('--link-px',type=float,required=True)
    branch = sub.add_parser('fit-branches', help='re-stone connected courses with shared forks')
    branch.add_argument('recipe')
    branch.add_argument('out')
    fringe = sub.add_parser('fit-fringe', help='fit striped loops between fixed neighbours')
    fringe.add_argument('recipe')
    fringe.add_argument('out')
    fringe.add_argument('--all-loops', action='store_true', help='apply after reviewing the trial loop')
    fringe.add_argument('--joint', action='store_true', help='fit existing plain and striped loops together from ordered source courses')
    rs = sub.add_parser('scan-returns', help='find source turns bypassed by open board rails')
    rs.add_argument('config')
    rs.add_argument('out')
    rc = sub.add_parser('close-return', help='trace a guided source return and close an ordered rail')
    rc.add_argument('recipe')
    rc.add_argument('out')
    a = ap.parse_args(argv)

    if a.cmd == 'fit-traces':
        from .traced_sheet import run as fit_traces
        try:
            fit_traces(a.recipe,a.out)
        except (ValueError,OSError,KeyError,IndexError) as exc:
            print(exc,file=sys.stderr)
            return 2
        return 0
    if a.cmd in ('scan-radial','fit-crown'):
        from . import radial, crown
        try:
            if a.cmd=='scan-radial':
                return radial.scan(a.source,a.out,a.tolerance_px)
            crown.run(a.recipe,a.out,trial=not a.full)
            return 0
        except (ValueError,OSError,KeyError,IndexError) as exc:
            print(exc,file=sys.stderr)
            return 2
    if a.cmd == 'scan-branches':
        from .branch_scan import run as scan_branches
        try:
            return scan_branches(a.source,a.output,a.link_px)
        except (ValueError, OSError, KeyError) as exc:
            print(exc, file=sys.stderr)
            return 2
    if a.cmd == 'fit-branches':
        from .branch_courses import run as build_branches
        try:
            build_branches(a.recipe, a.out)
        except (ValueError, OSError, KeyError, IndexError) as exc:
            print(exc, file=sys.stderr)
            return 2
        return 0
    if a.cmd == 'fit-fringe':
        if a.joint:
            from .joint_fringe import run as build_fringe
        else:
            from .fringe import build as build_fringe
        try:
            build_fringe(a.recipe, a.out, trial=not a.all_loops)
        except (ValueError, OSError, KeyError, IndexError) as exc:
            print(exc, file=sys.stderr)
            return 2
        return 0
    if a.cmd == 'scan-returns':
        from .return_scan import run as scan_returns
        try:
            return scan_returns(a.config, a.out)
        except (ValueError, OSError, KeyError, IndexError) as exc:
            print(exc, file=sys.stderr)
            return 2

    if a.cmd == 'close-return':
        from .return_course import run
        try:
            run(Path(a.recipe), Path(a.out))
        except (ValueError, OSError, KeyError, IndexError) as exc:
            print(exc, file=sys.stderr)
            return 2
        return 0

    if a.cmd in (None, 'gui'):
        from .gui import run
        return run()
    if a.cmd == 'png':
        try:
            return png_workflow.run(a)
        except (ValueError, OSError) as exc:
            print(exc, file=sys.stderr)
            return 2
    if a.cmd == 'card':
        try:
            return card_workflow.run(a)
        except (ValueError, OSError) as exc:
            print(exc, file=sys.stderr)
            return 2
    if a.cmd == 'search':
        for row in catalogue.search(' '.join(a.text)):
            print(f'{row["name"]:<50} {row["file"]}  {row["stones"]} stones')
        return 0
    if a.cmd == 'reduce':
        src = PL.open_design(a.design)
        reading = PL.read(src)
        plan = PL.default_plan(reading, a.board)
        if a.scale:
            plan['global']['scale'] = a.scale
        if a.rotation is not None:
            plan['global']['rotation'] = a.rotation
        result, au = PL.build(src, reading, plan)
        folder = PL.save(src, reading, plan, result, au, a.out, a.revision)
        if a.inspect:
            PL.inspect(folder)
        print(au['verdict'])
        return 0 if not au['hard_failures'] else 2
    if a.cmd == 'read':
        src = PL.open_design(a.design)
        if a.construction:
            target = Path(a.construction).resolve()
            if target in (Path(src.path).resolve(), Path(a.out).resolve()) or target.suffix.lower() != '.png':
                ap.error('--construction requires a separate PNG output path')
        reading = PL.read(src)
        write_recipe(a.out, reading, PL.default_plan(reading, a.board))
        if a.construction:
            from .render import construction_image
            construction_image(src, reading).save(a.construction, format='PNG')
        print('recipe written:', a.out)
        return 0
    if a.cmd == 'build':
        reading, plan = read_recipe(a.recipe)
        if plan.get('png_reproduce_command'):
            print('Rebuild the two candidates from the same PNG master using the command in the board README.', file=sys.stderr)
            return 2
        src = source.load(reading['source'])
        if src.sha256 != reading['source_sha256']:
            print('source file changed since the reading: read it again', file=sys.stderr)
            return 3
        result, au = PL.build(src, reading, plan)
        out = a.out
        if out and Path(out).name == Path(a.recipe).parent.name:
            out = str(Path(out).parent)
        folder = PL.save(src, reading, plan, result, au, out, a.revision)
        print(au['verdict'])
        return 0 if not au['hard_failures'] else 2
    if a.cmd == 'inspect':
        _, code = PL.inspect(a.board, symmetry=a.symmetry)
        return code
    if a.cmd == 'check-courses':
        from .guided_courses import check_from_files
        try:
            receipt = check_from_files(a.board, a.plan, a.out)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            print(exc, file=sys.stderr)
            return 2
        failed = receipt['failed']
        if failed:
            print('Course checks failed: ' + ', '.join(failed), file=sys.stderr)
        else:
            print(f"Course checks retained {len(receipt['courses'])} declared courses.")
            if receipt.get('neighbours'):
                print(f"Neighbour checks retained {len(receipt['neighbours'])} declared clearances.")
        return 2 if failed else 0
    if a.cmd == 'gate':
        return PL.gate(a.board)
    return 1


if __name__ == '__main__':
    sys.exit(main())

